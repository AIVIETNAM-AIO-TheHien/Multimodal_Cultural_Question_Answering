"""Compact CLIP ViT-B/32 image embedding pipeline with SQLite caching."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from pathlib import Path
import random
import sqlite3
import sys
import tempfile
import time
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image, ImageOps
if TYPE_CHECKING:
    import torch
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

MODEL_ID = "openai/clip-vit-base-patch32"
MODEL_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
EXPECTED_WEIGHTS_SHA256 = "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f"
EMBEDDING_DIM = 512
NORM_TOLERANCE = 1e-3
PILOT_SEED = 42
PILOT_SIZE = 32
SPLIT_MEMBERS = {"train": "labeled", "dev": "labeled", "devtest": "devtest"}
OK_SOURCE_STATUSES = frozenset({"ok", "decoded"})
HEX_CHARS = frozenset("0123456789abcdef")
PREPROC_SETTINGS = {
    "color_mode": "RGB",
    "dim": EMBEDDING_DIM,
    "dtype": "float32",
    "exif_transpose": True,
    "image_size": 224,
    "normalization": "l2",
    "processor": "CLIPImageProcessor",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _resolve_image_path(data_root: Path, image: str) -> Path:
    parts = image.split("/")
    if (len(parts) != 2 or parts[0] != "images" or parts[1] in {"", ".", ".."}
            or "\\" in image or ":" in image):
        raise ValueError(f"Unsafe image path: {image!r}")
    images = (data_root / "images").resolve()
    cand = (images / parts[1]).resolve()
    if cand.parent != images:
        raise ValueError(f"Image path escapes root: {image!r}")
    return cand


def _decode_and_validate_vector(blob: Any) -> np.ndarray:
    if not isinstance(blob, (bytes, bytearray, memoryview)) or len(blob) != EMBEDDING_DIM * 4:
        raise ValueError("Invalid vector blob length")
    vec = np.frombuffer(blob, dtype="<f4").astype(np.float32, copy=True)
    if vec.shape != (EMBEDDING_DIM,) or not np.all(np.isfinite(vec)):
        raise ValueError("Vector contains non-finite values or wrong shape")
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or abs(norm - 1.0) > NORM_TOLERANCE:
        raise ValueError(f"Vector is not L2-normalized (norm={norm:.6f})")
    return vec


def _open_cache(db_path: Path, *, read_only: bool = False) -> sqlite3.Connection:
    if read_only:
        if not db_path.is_file():
            raise FileNotFoundError(f"Embedding cache not found: {db_path}")
        return sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS embeddings ("
        "model_signature TEXT NOT NULL, sha256 TEXT NOT NULL, vector BLOB NOT NULL, "
        "PRIMARY KEY (model_signature, sha256))"
    )
    conn.commit()
    return conn


def _fetch_cached(
    conn: sqlite3.Connection, signature: str, hashes: list[str]
) -> dict[str, bytes]:
    found: dict[str, bytes] = {}
    for i in range(0, len(hashes), 500):
        chunk = hashes[i : i + 500]
        marks = ",".join("?" * len(chunk))
        rows = conn.execute(
            f"SELECT sha256, vector FROM embeddings WHERE model_signature = ? AND sha256 IN ({marks})",
            [signature, *chunk],
        ).fetchall()
        for sha, blob in rows:
            found[sha] = bytes(blob)
    return found


def _validate_and_sign_model(model_path: Path) -> str:
    weights_path = model_path / "pytorch_model.bin"
    config_path = model_path / "config.json"
    preproc_path = model_path / "preprocessor_config.json"
    for p in (weights_path, config_path, preproc_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required checkpoint file: {p}")
    weights_sha = _sha256_file(weights_path)
    if weights_sha != EXPECTED_WEIGHTS_SHA256:
        raise ValueError(
            f"Checkpoint SHA-256 mismatch: expected {EXPECTED_WEIGHTS_SHA256}, got {weights_sha}"
        )
    sig_payload = {
        "config_sha256": _sha256_file(config_path),
        "model_id": MODEL_ID,
        "preprocessing": PREPROC_SETTINGS,
        "preprocessor_config_sha256": _sha256_file(preproc_path),
        "revision": MODEL_REVISION,
        "weights_sha256": weights_sha,
    }
    return hashlib.sha256(
        json.dumps(sig_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _resolve_device(device: str) -> torch.device:
    import torch

    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        return torch.device("cpu")
    if device == "cuda" or device.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA device {device!r} requested but CUDA is unavailable")
        return torch.device(device)
    raise ValueError(f"Unsupported device: {device!r}")


def _load_vision_model(
    model_path: Path, device: torch.device
) -> tuple[CLIPVisionModelWithProjection, CLIPImageProcessor]:
    import torch
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

    model, info = CLIPVisionModelWithProjection.from_pretrained(
        model_path, local_files_only=True, output_loading_info=True
    )
    missing = info.get("missing_keys") or []
    mismatched = info.get("mismatched_keys") or []
    error_msgs = info.get("error_msgs") or []
    bad_unexpected = [
        k
        for k in (info.get("unexpected_keys") or [])
        if not k.startswith(("text_model.", "text_projection.")) and k != "logit_scale"
    ]
    if missing or mismatched or error_msgs or bad_unexpected:
        raise RuntimeError(
            f"Vision weight integrity check failed: missing={missing}, "
            f"mismatched={mismatched}, unexpected={bad_unexpected}, errors={error_msgs}"
        )
    processor = CLIPImageProcessor.from_pretrained(model_path, local_files_only=True)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = model.to(device=device, dtype=dtype).eval()
    return model, processor


def _read_split_csv(output_root: Path, split: str) -> list[dict[str, str]]:
    csv_path = output_root / SPLIT_MEMBERS[split] / "tables" / f"{split}_images.csv"
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _is_valid_sha(sha: str) -> bool:
    return len(sha) == 64 and all(c in HEX_CHARS for c in sha)


def _row_eligible(row: dict[str, str]) -> tuple[bool, str, str, str]:
    image = (row.get("image") or "").strip()
    sha = (row.get("sha256") or "").strip().lower()
    src_status = (row.get("status") or "").strip()
    ok = src_status.lower() in OK_SOURCE_STATUSES and _is_valid_sha(sha) and bool(image)
    return ok, image, sha, src_status


def _decode_batch(
    data_root: Path, items: list[tuple[str, str]]
) -> tuple[list[tuple[str, Image.Image]], dict[str, str]]:
    decoded: list[tuple[str, Image.Image]] = []
    errors: dict[str, str] = {}
    for sha, image in items:
        try:
            path = _resolve_image_path(data_root, image)
            raw = path.read_bytes()
            actual = hashlib.sha256(raw).hexdigest()
            if actual != sha:
                raise ValueError(f"SHA-256 mismatch for {image}: expected {sha}, got {actual}")
            with Image.open(io.BytesIO(raw)) as img:
                transposed = ImageOps.exif_transpose(img)
                try:
                    rgb = transposed.convert("RGB")
                finally:
                    if transposed is not img:
                        transposed.close()
            decoded.append((sha, rgb))
        except Exception as exc:
            errors[sha] = f"{type(exc).__name__}: {exc}"
    return decoded, errors


def _embed_batch(
    model: CLIPVisionModelWithProjection,
    processor: CLIPImageProcessor,
    images: list[Image.Image],
    device: torch.device,
) -> np.ndarray:
    import torch

    dtype = torch.float16 if device.type == "cuda" else torch.float32
    inputs = processor(images=images, return_tensors="pt")
    pixel_values = inputs["pixel_values"]
    if tuple(pixel_values.shape[-2:]) != (224, 224):
        raise ValueError(f"Expected 224x224 inputs, got {tuple(pixel_values.shape[-2:])}")
    pixel_values = pixel_values.to(device=device, dtype=dtype, non_blocking=device.type == "cuda")
    with torch.inference_mode():
        embeds = model(pixel_values=pixel_values).image_embeds.detach().to(torch.float32)
    if embeds.ndim != 2 or embeds.shape[1] != EMBEDDING_DIM:
        raise ValueError(f"Unexpected embedding shape: {tuple(embeds.shape)}")
    norms = embeds.norm(dim=-1, keepdim=True)
    if not torch.all(torch.isfinite(norms)) or torch.any(norms <= 0):
        raise ValueError("Non-finite or zero-norm embedding produced")
    arr = (embeds / norms).cpu().numpy().astype("<f4", copy=False)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return arr


def _is_oom(exc: BaseException) -> bool:
    import torch

    oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _process_split(
    *,
    data_root: Path,
    output_root: Path,
    split: str,
    manifest_name: str,
    mode: str,
    rows: list[dict[str, str]],
    conn: sqlite3.Connection,
    signature: str,
    model: CLIPVisionModelWithProjection,
    processor: CLIPImageProcessor,
    device: torch.device,
    batch_size: int,
) -> tuple[dict[str, Any], torch.device, int]:
    import torch

    rep_image: dict[str, str] = {}
    for row in rows:
        ok, image, sha, _ = _row_eligible(row)
        if ok and sha not in rep_image:
            rep_image[sha] = image

    cached_ok: set[str] = set()
    for sha, blob in _fetch_cached(conn, signature, list(rep_image)).items():
        try:
            _decode_and_validate_vector(blob)
            cached_ok.add(sha)
        except ValueError:
            pass

    pending = [(sha, img) for sha, img in rep_image.items() if sha not in cached_ok]
    newly_embedded: set[str] = set()
    errors: dict[str, str] = {}
    cur_device, cur_bs = device, batch_size
    infer_sec, idx, batch_idx, last_log = 0.0, 0, 0, time.perf_counter()

    while idx < len(pending):
        chunk = pending[idx : idx + cur_bs]
        decoded, dec_errors = _decode_batch(data_root, chunk)
        try:
            if decoded:
                t0 = time.perf_counter()
                vecs = _embed_batch(model, processor, [im for _, im in decoded], cur_device)
                batch_sec = time.perf_counter() - t0
                infer_sec += batch_sec
                to_insert = []
                for (sha, _), vec in zip(decoded, vecs, strict=True):
                    blob = vec.tobytes()
                    _decode_and_validate_vector(blob)
                    to_insert.append((signature, sha, sqlite3.Binary(blob)))
                with conn:
                    conn.executemany(
                        "INSERT OR REPLACE INTO embeddings (model_signature, sha256, vector) "
                        "VALUES (?, ?, ?)",
                        to_insert,
                    )
                newly_embedded.update(sha for sha, _ in decoded)
            else:
                batch_sec = 0.0
            errors.update(dec_errors)
            idx += len(chunk)
            batch_idx += 1
            now = time.perf_counter()
            if batch_idx == 1 or idx >= len(pending) or batch_idx % 10 == 0 or (now - last_log) >= 5.0:
                print(
                    f"[embeddings:{manifest_name}] {idx}/{len(pending)} new={len(newly_embedded)} "
                    f"err={len(errors)} bs={cur_bs} dev={cur_device} batch={batch_sec:.2f}s",
                    file=sys.stderr,
                )
                last_log = now
        except Exception as exc:
            if not _is_oom(exc):
                raise
            if cur_device.type == "cuda":
                torch.cuda.empty_cache()
                if cur_bs > 1:
                    cur_bs = max(1, cur_bs // 2)
                else:
                    cur_device = torch.device("cpu")
                    model.to(device=cur_device, dtype=torch.float32)
                print(
                    f"[embeddings:{manifest_name}] CUDA OOM; retrying with bs={cur_bs} dev={cur_device}",
                    file=sys.stderr,
                )
            else:
                raise
        finally:
            for _, im in decoded:
                im.close()

    member = SPLIT_MEMBERS[split]
    seen_rep: set[str] = set()
    manifest_rows: list[dict[str, Any]] = []
    failed_rows = 0
    for row in rows:
        ok, image, sha, src_status = _row_eligible(row)
        if not ok:
            reason = f"source_status={src_status or 'empty'}" if _is_valid_sha(sha) else "invalid_sha256"
            manifest_rows.append(
                {
                    "image": image,
                    "sha256": sha,
                    "status": "error",
                    "source_status": src_status,
                    "member": member,
                    "is_unique_representative": False,
                    "error": reason,
                }
            )
            failed_rows += 1
            continue
        err = errors.get(sha)
        if err is None and (sha in cached_ok or image != rep_image[sha]):
            try:
                if _sha256_file(_resolve_image_path(data_root, image)) != sha:
                    err = "image SHA-256 changed since inspection"
            except (OSError, ValueError) as exc:
                err = str(exc)
        row_status = "error" if err is not None else "ok"
        is_rep = row_status == "ok" and sha not in seen_rep
        if is_rep:
            seen_rep.add(sha)
        if row_status != "ok":
            failed_rows += 1
        manifest_rows.append(
            {
                "image": image,
                "sha256": sha,
                "status": row_status,
                "source_status": src_status,
                "member": member,
                "is_unique_representative": is_rep,
                "error": err,
            }
        )

    manifest_path = output_root / "embeddings" / f"{manifest_name}_manifest.json"
    _write_json_atomic(
        manifest_path,
        {
            "mode": mode,
            "status": "complete",
            "split": split,
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "model_signature": signature,
            "rows": manifest_rows,
        },
    )
    stats = {
        "member": member,
        "manifest": manifest_path.relative_to(output_root).as_posix(),
        "rows": len(manifest_rows),
        "distinct_hashes": len(rep_image),
        "new": len(newly_embedded),
        "cached": len(cached_ok),
        "error": len(errors),
        "failed_rows": failed_rows,
        "inference_seconds": round(infer_sec, 4),
    }
    return stats, cur_device, cur_bs


def run(
    data_root: Path,
    output_root: Path,
    model_path: Path,
    *,
    mode: str = "pilot",
    device: str = "auto",
    batch_size: int = 8,
) -> dict[str, Any]:
    import torch
    import transformers

    if mode not in ("pilot", "full"):
        raise ValueError(f"Unsupported mode: {mode!r}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    data_root, output_root, model_path = Path(data_root), Path(output_root), Path(model_path)

    t_start = time.perf_counter()
    signature = _validate_and_sign_model(model_path)
    init_device = _resolve_device(device)
    cuda_device = init_device if init_device.type == "cuda" else None
    if cuda_device is not None:
        torch.cuda.reset_peak_memory_stats(cuda_device)
    model, processor = _load_vision_model(model_path, init_device)

    all_distinct: set[str] = set()
    loaded_splits: dict[str, list[dict[str, str]]] = {}
    for split in ("train", "dev", "devtest"):
        csv_path = output_root / SPLIT_MEMBERS[split] / "tables" / f"{split}_images.csv"
        if mode == "full" or split == "train" or csv_path.is_file():
            rows = _read_split_csv(output_root, split)
            loaded_splits[split] = rows
            for row in rows:
                ok, _, sha, _ = _row_eligible(row)
                if ok:
                    all_distinct.add(sha)

    if mode == "pilot":
        train_hashes = sorted(
            {sha for r in loaded_splits["train"] for ok, _, sha, _ in [_row_eligible(r)] if ok}
        )
        random.Random(PILOT_SEED).shuffle(train_hashes)
        selected = set(train_hashes[:PILOT_SIZE])
        pilot_rows = [
            r for r in loaded_splits["train"] if (r.get("sha256") or "").strip().lower() in selected
        ]
        plan = [("train", "pilot", pilot_rows)]
    else:
        plan = [(s, s, loaded_splits[s]) for s in ("train", "dev", "devtest")]

    cur_device, cur_bs = init_device, batch_size
    split_summaries: dict[str, Any] = {}
    conn = _open_cache(output_root / "embeddings" / "clip.sqlite3")
    try:
        for split, manifest_name, rows in plan:
            stats, cur_device, cur_bs = _process_split(
                data_root=data_root,
                output_root=output_root,
                split=split,
                manifest_name=manifest_name,
                mode=mode,
                rows=rows,
                conn=conn,
                signature=signature,
                model=model,
                processor=processor,
                device=cur_device,
                batch_size=cur_bs,
            )
            split_summaries[split] = stats
        cached_all = len(_fetch_cached(conn, signature, list(all_distinct)))
    finally:
        conn.close()

    wall_sec = time.perf_counter() - t_start
    total_infer = sum(s["inference_seconds"] for s in split_summaries.values())
    total_new = sum(s["new"] for s in split_summaries.values())
    throughput = total_new / total_infer if total_infer > 0 else 0.0
    remaining = max(0, len(all_distinct) - cached_all)
    est_remaining = (remaining / throughput) if throughput > 0 else (0.0 if remaining == 0 else None)
    peak_alloc = int(torch.cuda.max_memory_allocated(cuda_device)) if cuda_device is not None else 0
    peak_res = int(torch.cuda.max_memory_reserved(cuda_device)) if cuda_device is not None else 0

    summary = {
        "mode": mode,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "model_signature": signature,
        "device": str(cur_device),
        "initial_device": str(init_device),
        "batch_size": batch_size,
        "final_batch_size": cur_bs,
        "wall_seconds": round(wall_sec, 4),
        "inference_seconds": round(total_infer, 4),
        "inference_throughput_hashes_per_sec": round(throughput, 4),
        "all_distinct_hashes": len(all_distinct),
        "cached_distinct_hashes": cached_all,
        "remaining_distinct_hashes": remaining,
        "expected_remaining_seconds": round(est_remaining, 4) if est_remaining is not None else None,
        "counts": {
            "rows": sum(s["rows"] for s in split_summaries.values()),
            "distinct_hashes": sum(s["distinct_hashes"] for s in split_summaries.values()),
            "new": total_new,
            "cached": sum(s["cached"] for s in split_summaries.values()),
            "error": sum(s["error"] for s in split_summaries.values()),
            "failed_rows": sum(s["failed_rows"] for s in split_summaries.values()),
        },
        "cuda_memory": {"peak_allocated_bytes": peak_alloc, "peak_reserved_bytes": peak_res},
        "config": {
            "preprocessing": PREPROC_SETTINGS,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
        },
        "splits": split_summaries,
    }
    _write_json_atomic(output_root / "embeddings" / f"{mode}_summary.json", summary)
    return summary


def load_manifest(output_root: Path, split: str) -> dict[str, Any]:
    if split not in (*SPLIT_MEMBERS, "pilot"):
        raise ValueError(f"Unknown split {split!r}")
    path = Path(output_root) / "embeddings" / f"{split}_manifest.json"
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    required = {"mode", "status", "split", "model_signature", "rows"}
    if not isinstance(data, dict) or not required.issubset(data) or not isinstance(data["rows"], list):
        raise ValueError(f"Malformed manifest: {path}")
    expected_mode, expected_split = ("pilot", "train") if split == "pilot" else ("full", split)
    if (data["mode"], data["split"], data["status"]) != (expected_mode, expected_split, "complete"):
        raise ValueError(f"Incomplete or mismatched embedding manifest: {path}")
    if not isinstance(data["model_signature"], str) or not _is_valid_sha(data["model_signature"]):
        raise ValueError(f"Invalid model signature: {path}")
    return data


def load_split(output_root: Path, split: str) -> tuple[list[dict[str, Any]], np.ndarray]:
    output_root = Path(output_root)
    manifest = load_manifest(output_root, split)
    if manifest["status"] != "complete":
        raise ValueError(f"Manifest for {split!r} is incomplete (status={manifest['status']!r})")
    if split != "pilot" and manifest["split"] != split:
        raise ValueError(f"Manifest split mismatch: expected {split!r}, got {manifest['split']!r}")

    reps = [r for r in manifest["rows"] if r.get("is_unique_representative")]
    seen: set[str] = set()
    hashes: list[str] = []
    for r in reps:
        sha = (r.get("sha256") or "").strip().lower()
        if r.get("status") != "ok" or not _is_valid_sha(sha) or sha in seen:
            raise ValueError(f"Invalid or incomplete representative row in {split!r}: {r!r}")
        seen.add(sha)
        hashes.append(sha)

    conn = _open_cache(output_root / "embeddings" / "clip.sqlite3", read_only=True)
    try:
        blobs = _fetch_cached(conn, manifest["model_signature"], hashes)
    finally:
        conn.close()

    if len(blobs) != len(hashes):
        missing = [h for h in hashes if h not in blobs]
        raise ValueError(f"Unmatched vectors in cache for {split!r}: {len(missing)} missing")
    if not hashes:
        return [], np.empty((0, EMBEDDING_DIM), dtype=np.float32)
    vectors = np.stack([_decode_and_validate_vector(blobs[h]) for h in hashes], axis=0)
    return reps, vectors
