"""Isolated one-model-per-process GPU inference worker for the Dev-only paired pipeline.

Reuses src.data_loader.PROMPT, src.data_loader.load_image, src.model_loader.load_model,
and src.model_loader.generate exactly. Writes durable per-sample checkpoints and a
separate error journal, tracks CUDA-synchronized latency and peak VRAM, rejects
manifest/config/prompt drift and duplicates, and retries failed samples without
duplicating already-succeeded checkpoints.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping

from .artifacts import append_record, atomic_json
from .data_loader import PROMPT, SEED, load_image
from .dev_pair_manifest import (
    DEV_PAIR_MAX_NEW_TOKENS,
    DEV_PAIR_SEED,
    DEV_PAIR_SPLIT,
    PROMPT_SHA256,
    ManifestDriftError,
    assert_dev_only_split,
    assert_dev_only_stage,
    enforce_manifest,
    strict_json_loads,
    validate_inference_samples_no_leakage,
)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_checkpoint_journal(
    path: Path,
    *,
    valid_ids: set[str],
    expected_model_manifest_sha256: str,
    expected_model_id: str,
    expected_model_revision: str,
) -> dict[str, dict[str, Any]]:
    """Load durable per-sample prediction checkpoints, repairing ONLY a torn tail.

    Rejects corrupted committed records, unknown IDs, duplicate IDs, non-finite or
    negative latencies, and any manifest/model drift.
    """
    if not path.exists():
        return {}
    records: dict[str, dict[str, Any]] = {}
    with path.open("r+b") as stream:
        while True:
            offset = stream.tell()
            raw = stream.readline()
            if not raw:
                break
            if not raw.endswith(b"\n"):
                # Torn tail from an interrupted write: truncate only the uncommitted trailing line.
                stream.truncate(offset)
                stream.flush()
                os.fsync(stream.fileno())
                break
            try:
                line = strict_json_loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as exc:
                raise ManifestDriftError(
                    f"{path}: corrupted checkpoint JSON at byte {offset}: {exc}"
                ) from exc
            if not isinstance(line, dict):
                raise ManifestDriftError(f"{path}: checkpoint line at byte {offset} is not a JSON object")
            sample_id = line.get("id")
            if not isinstance(sample_id, str) or sample_id not in valid_ids:
                raise ManifestDriftError(f"{path}: unknown or invalid sample ID at byte {offset}")
            if sample_id in records:
                raise ManifestDriftError(f"{path}: duplicate sample ID at byte {offset}")
            answer = line.get("answer")
            if not isinstance(answer, str):
                raise ManifestDriftError(f"{path}: non-string answer at byte {offset}")
            latency_ms = line.get("latency_ms")
            if (
                not isinstance(latency_ms, (int, float))
                or isinstance(latency_ms, bool)
                or not math.isfinite(latency_ms)
                or latency_ms < 0
            ):
                raise ManifestDriftError(f"{path}: invalid latency_ms at byte {offset}")
            if line.get("model_manifest_sha256") != expected_model_manifest_sha256:
                raise ManifestDriftError(
                    f"{path}: checkpoint model_manifest_sha256 drift at byte {offset}"
                )
            if line.get("model_id") != expected_model_id:
                raise ManifestDriftError(f"{path}: checkpoint model_id drift at byte {offset}")
            if line.get("model_revision") != expected_model_revision:
                raise ManifestDriftError(f"{path}: checkpoint model_revision drift at byte {offset}")
            records[sample_id] = line
    return records


def _append_error_journal(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        append_record(stream, dict(record))


def _summarize_latencies(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"avg_latency_ms": None, "p95_latency_ms": None}
    latencies = sorted(float(r["latency_ms"]) for r in records)
    p95_idx = max(0, math.ceil(len(latencies) * 0.95) - 1)
    return {
        "avg_latency_ms": round(statistics.mean(latencies), 3),
        "p95_latency_ms": round(latencies[p95_idx], 3),
    }


def _default_runtime_backend() -> dict[str, Callable[..., Any]]:
    import torch
    from transformers import set_seed

    from .model_loader import generate, load_model

    def ensure_single_gpu() -> None:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Exactly one CUDA GPU must be visible to the isolated worker")

    def sync_device() -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def reset_peak() -> None:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def peak_memory_gib() -> tuple[float, float]:
        if not torch.cuda.is_available():
            return 0.0, 0.0
        return (
            torch.cuda.max_memory_allocated() / 2**30,
            torch.cuda.max_memory_reserved() / 2**30,
        )

    def empty_cache() -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "ensure_single_gpu": ensure_single_gpu,
        "set_seed": set_seed,
        "sync_device": sync_device,
        "reset_peak": reset_peak,
        "peak_memory_gib": peak_memory_gib,
        "empty_cache": empty_cache,
        "load_model": load_model,
        "generate": generate,
        "load_image": load_image,
        "oom_error_type": torch.cuda.OutOfMemoryError,
    }


def run_worker_request(
    request: Mapping[str, Any],
    *,
    runtime_backend: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute one isolated model worker request with durable per-sample checkpoints."""
    assert_dev_only_split(request.get("split", ""))
    stage, _ = assert_dev_only_stage(request.get("stage", ""))
    if request.get("max_new_tokens") != DEV_PAIR_MAX_NEW_TOKENS:
        raise ManifestDriftError(
            f"Worker max_new_tokens must be {DEV_PAIR_MAX_NEW_TOKENS}, got {request.get('max_new_tokens')!r}"
        )
    if request.get("seed") != DEV_PAIR_SEED or DEV_PAIR_SEED != SEED:
        raise ManifestDriftError(f"Worker seed must be {DEV_PAIR_SEED}, got {request.get('seed')!r}")
    if request.get("prompt") != PROMPT or request.get("prompt_sha256") != PROMPT_SHA256:
        raise ManifestDriftError("Worker prompt/prompt_sha256 drifted from src.data_loader.PROMPT")

    model_dir = Path(request["directory"])
    model_dir.mkdir(parents=True, exist_ok=True)
    model_manifest = enforce_manifest(
        model_dir / "manifest.json",
        request["model_manifest"],
        model_level=True,
    )
    spec = model_manifest["model"]
    model_manifest_sha256 = model_manifest["model_manifest_sha256"]

    samples = list(request["samples"])
    validate_inference_samples_no_leakage(samples)
    valid_ids = set(request["valid_ids"])
    target_ids = [row["id"] for row in samples]
    if not set(target_ids).issubset(valid_ids):
        raise ManifestDriftError("Worker request samples contain IDs outside manifest valid_ids")

    journal_path = model_dir / "predictions.jsonl"
    errors_path = model_dir / "errors.jsonl"
    telemetry_path = model_dir / f"telemetry_{stage}.json"
    checkpoint_state_path = model_dir / "checkpoint_state.json"

    known = load_checkpoint_journal(
        journal_path,
        valid_ids=valid_ids,
        expected_model_manifest_sha256=model_manifest_sha256,
        expected_model_id=spec["id"],
        expected_model_revision=spec["revision"],
    )
    remaining = [row for row in samples if row["id"] not in known]
    reused_count = len(samples) - len(remaining)
    max_sample_retries = int(request.get("max_sample_retries", 1))
    if max_sample_retries < 0:
        raise ValueError("max_sample_retries must be >= 0")

    prior_telemetry = (
        strict_json_loads(telemetry_path.read_text(encoding="utf-8"))
        if telemetry_path.exists()
        else {}
    )
    evidence: dict[str, Any] = {
        "schema_version": "dev_pair_telemetry_v1",
        "split": DEV_PAIR_SPLIT,
        "stage": stage,
        "model_id": spec["id"],
        "model_revision": spec["revision"],
        "precision": spec["precision"],
        "compute_dtype": spec["dtype"],
        "max_new_tokens": DEV_PAIR_MAX_NEW_TOKENS,
        "seed": DEV_PAIR_SEED,
        "pair_manifest_sha256": model_manifest["pair_manifest_sha256"],
        "model_manifest_sha256": model_manifest_sha256,
        "config_sha256": model_manifest["config_sha256"],
        "prompt_sha256": model_manifest["prompt_sha256"],
        "expected": len(samples),
        "reused_checkpoint_count": reused_count,
        "new_calls_this_run": 0,
        "retry_attempts_this_run": 0,
        "failed_ids": [],
        "failures": [],
        "cuda_synchronized": True,
        "load_peak_allocated_gib": float(prior_telemetry.get("load_peak_allocated_gib", 0.0)),
        "load_peak_reserved_gib": float(prior_telemetry.get("load_peak_reserved_gib", 0.0)),
        "max_sample_peak_allocated_gib": float(
            prior_telemetry.get("max_sample_peak_allocated_gib", 0.0)
        ),
        "max_sample_peak_reserved_gib": float(
            prior_telemetry.get("max_sample_peak_reserved_gib", 0.0)
        ),
        "peak_allocated_gib": float(prior_telemetry.get("peak_allocated_gib", 0.0)),
        "peak_reserved_gib": float(prior_telemetry.get("peak_reserved_gib", 0.0)),
        "load_seconds": float(prior_telemetry.get("load_seconds", 0.0)),
        "worker_seconds": float(prior_telemetry.get("worker_seconds", 0.0)),
    }

    def _write_checkpoint_state(last_id: str | None) -> None:
        stage_done = sum(1 for sid in target_ids if sid in known)
        atomic_json(
            checkpoint_state_path,
            {
                "schema_version": "dev_pair_checkpoint_state_v1",
                "split": DEV_PAIR_SPLIT,
                "stage": stage,
                "model_id": spec["id"],
                "model_manifest_sha256": model_manifest_sha256,
                "completed_stage_count": stage_done,
                "expected_stage_count": len(samples),
                "remaining_stage_count": len(samples) - stage_done,
                "total_journal_count": len(known),
                "failed_count": len(evidence["failed_ids"]),
                "last_completed_id": last_id,
                "updated_utc": _utc_now(),
            },
        )

    if not remaining:
        selected_records = [known[sid] for sid in target_ids]
        nonempty = sum(1 for r in selected_records if r["answer"].strip())
        evidence.update(
            status="complete",
            completed=len(selected_records),
            coverage=nonempty / len(selected_records),
            empty_answer_count=len(selected_records) - nonempty,
            **_summarize_latencies(selected_records),
            updated_utc=_utc_now(),
        )
        _write_checkpoint_state(target_ids[-1] if target_ids else None)
        atomic_json(telemetry_path, evidence)
        print(
            f"{spec['id']} [{stage}]: all {len(samples)} checkpoints already saved "
            f"(reused={reused_count}, new_calls=0).",
            flush=True,
        )
        return evidence

    backend = dict(runtime_backend) if runtime_backend is not None else _default_runtime_backend()
    oom_error_type = backend["oom_error_type"]
    media_root = Path(request["media"])
    start = time.perf_counter()
    model = processor = None
    phase = "load"
    active_id: str | None = None
    last_completed_id: str | None = None

    try:
        backend["ensure_single_gpu"]()
        backend["set_seed"](DEV_PAIR_SEED)
        backend["reset_peak"]()
        print(
            f"{spec['id']} [{stage}]: loading model "
            f"(reused={reused_count}/{len(samples)}, remaining={len(remaining)})",
            flush=True,
        )
        model, processor, loaded_info = backend["load_model"](spec)
        backend["sync_device"]()
        load_seconds = time.perf_counter() - start
        load_alloc, load_res = backend["peak_memory_gib"]()
        evidence["loaded_info"] = loaded_info
        evidence["load_seconds"] = max(load_seconds, evidence["load_seconds"])
        evidence["load_peak_allocated_gib"] = round(
            max(load_alloc, evidence["load_peak_allocated_gib"]), 4
        )
        evidence["load_peak_reserved_gib"] = round(
            max(load_res, evidence["load_peak_reserved_gib"]), 4
        )
        evidence["peak_allocated_gib"] = round(
            max(load_alloc, evidence["peak_allocated_gib"]), 4
        )
        evidence["peak_reserved_gib"] = round(
            max(load_res, evidence["peak_reserved_gib"]), 4
        )
        print(
            f"{spec['id']} [{stage}]: loaded in {load_seconds:.1f}s; generating {len(remaining)} samples",
            flush=True,
        )

        phase = "inference"
        with journal_path.open("a", encoding="utf-8", newline="\n") as stream:
            for index, row in enumerate(remaining, start=1):
                active_id = row["id"]
                if active_id in known:
                    raise ManifestDriftError("Duplicate ID encountered during worker loop")
                succeeded = False
                last_failure_entry: dict[str, Any] | None = None
                for attempt in range(1, max_sample_retries + 2):
                    if attempt > 1:
                        evidence["retry_attempts_this_run"] += 1
                    attempt_began = time.perf_counter()
                    try:
                        image = backend["load_image"](media_root / row["image"])
                        backend["sync_device"]()
                        backend["reset_peak"]()
                        began = time.perf_counter()
                        answer = backend["generate"](
                            model,
                            processor,
                            spec,
                            image,
                            row["question"],
                            PROMPT,
                            DEV_PAIR_MAX_NEW_TOKENS,
                        )
                        backend["sync_device"]()
                        latency_ms = (time.perf_counter() - began) * 1000.0
                        sample_alloc, sample_res = backend["peak_memory_gib"]()
                        evidence["max_sample_peak_allocated_gib"] = round(
                            max(sample_alloc, evidence["max_sample_peak_allocated_gib"]), 4
                        )
                        evidence["max_sample_peak_reserved_gib"] = round(
                            max(sample_res, evidence["max_sample_peak_reserved_gib"]), 4
                        )
                        evidence["peak_allocated_gib"] = round(
                            max(sample_alloc, evidence["peak_allocated_gib"]), 4
                        )
                        evidence["peak_reserved_gib"] = round(
                            max(sample_res, evidence["peak_reserved_gib"]), 4
                        )
                        if not isinstance(answer, str):
                            raise TypeError(f"generate() returned non-string type {type(answer).__name__}")
                        if not math.isfinite(latency_ms) or latency_ms < 0:
                            raise ValueError("Non-finite or negative sample latency")
                        record = {
                            "id": active_id,
                            "status": "ok",
                            "answer": answer,
                            "latency_ms": round(latency_ms, 3),
                            "sample_peak_allocated_gib": round(sample_alloc, 4),
                            "sample_peak_reserved_gib": round(sample_res, 4),
                            "attempt": attempt,
                            "model_manifest_sha256": model_manifest_sha256,
                            "model_id": spec["id"],
                            "model_revision": spec["revision"],
                            "timestamp_utc": _utc_now(),
                        }
                        append_record(stream, record)
                        known[active_id] = record
                        evidence["new_calls_this_run"] += 1
                        last_completed_id = active_id
                        _write_checkpoint_state(last_completed_id)
                        succeeded = True
                        break
                    except oom_error_type as exc:
                        elapsed_ms = round((time.perf_counter() - attempt_began) * 1000.0, 3)
                        peak_alloc, peak_res = backend["peak_memory_gib"]()
                        evidence["max_sample_peak_allocated_gib"] = round(
                            max(peak_alloc, evidence["max_sample_peak_allocated_gib"]), 4
                        )
                        evidence["max_sample_peak_reserved_gib"] = round(
                            max(peak_res, evidence["max_sample_peak_reserved_gib"]), 4
                        )
                        evidence["peak_allocated_gib"] = round(
                            max(peak_alloc, evidence["peak_allocated_gib"]), 4
                        )
                        evidence["peak_reserved_gib"] = round(
                            max(peak_res, evidence["peak_reserved_gib"]), 4
                        )
                        _append_error_journal(
                            errors_path,
                            {
                                "id": active_id,
                                "status": "oom",
                                "phase": phase,
                                "attempt": attempt,
                                "elapsed_ms": elapsed_ms,
                                "error_type": type(exc).__name__,
                                "error": str(exc)[:500],
                                "sample_peak_allocated_gib": round(peak_alloc, 4),
                                "sample_peak_reserved_gib": round(peak_res, 4),
                                "model_manifest_sha256": model_manifest_sha256,
                                "model_id": spec["id"],
                                "timestamp_utc": _utc_now(),
                            },
                        )
                        evidence["failures"].append(
                            {
                                "id": active_id,
                                "status": "oom",
                                "elapsed_ms": elapsed_ms,
                                "attempt": attempt,
                                "error_type": type(exc).__name__,
                            }
                        )
                        raise
                    except Exception as exc:
                        elapsed_ms = round((time.perf_counter() - attempt_began) * 1000.0, 3)
                        peak_alloc, peak_res = backend["peak_memory_gib"]()
                        evidence["max_sample_peak_allocated_gib"] = round(
                            max(peak_alloc, evidence["max_sample_peak_allocated_gib"]), 4
                        )
                        evidence["max_sample_peak_reserved_gib"] = round(
                            max(peak_res, evidence["max_sample_peak_reserved_gib"]), 4
                        )
                        evidence["peak_allocated_gib"] = round(
                            max(peak_alloc, evidence["peak_allocated_gib"]), 4
                        )
                        evidence["peak_reserved_gib"] = round(
                            max(peak_res, evidence["peak_reserved_gib"]), 4
                        )
                        _append_error_journal(
                            errors_path,
                            {
                                "id": active_id,
                                "status": "failed",
                                "phase": phase,
                                "attempt": attempt,
                                "elapsed_ms": elapsed_ms,
                                "error_type": type(exc).__name__,
                                "error": str(exc)[:500],
                                "sample_peak_allocated_gib": round(peak_alloc, 4),
                                "sample_peak_reserved_gib": round(peak_res, 4),
                                "model_manifest_sha256": model_manifest_sha256,
                                "model_id": spec["id"],
                                "timestamp_utc": _utc_now(),
                            },
                        )
                        last_failure_entry = {
                            "id": active_id,
                            "status": "failed",
                            "elapsed_ms": elapsed_ms,
                            "attempt": attempt,
                            "error_type": type(exc).__name__,
                        }
                        if active_id in known:
                            # Record was already durably committed before a post-write failure (e.g. checkpoint_state.json).
                            succeeded = True
                            break
                if not succeeded:
                    evidence["failed_ids"].append(active_id)
                    if last_failure_entry is not None:
                        evidence["failures"].append(last_failure_entry)
                    _write_checkpoint_state(last_completed_id)
                if index == 1 or index % 20 == 0 or index == len(remaining):
                    stage_done = sum(1 for sid in target_ids if sid in known)
                    print(
                        f"{spec['id']} [{stage}]: {stage_done}/{len(samples)} saved "
                        f"(reused={reused_count}, new={evidence['new_calls_this_run']}, "
                        f"failed={len(evidence['failed_ids'])})",
                        flush=True,
                    )

        if evidence["failed_ids"]:
            evidence["status"] = "partial_with_errors"
            evidence["error"] = f"{len(evidence['failed_ids'])} sample(s) failed after retries"
        else:
            evidence["status"] = "complete"
    except oom_error_type as exc:
        evidence["status"] = "oom"
        evidence["error"] = f"{phase}: {type(exc).__name__}"
        if phase == "load":
            peak_alloc, peak_res = backend["peak_memory_gib"]()
            _append_error_journal(
                errors_path,
                {
                    "id": active_id,
                    "phase": phase,
                    "attempt": 1,
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:500],
                    "peak_allocated_gib": round(peak_alloc, 4),
                    "peak_reserved_gib": round(peak_res, 4),
                    "model_manifest_sha256": model_manifest_sha256,
                    "model_id": spec["id"],
                    "timestamp_utc": _utc_now(),
                },
            )
    except Exception as exc:
        evidence["status"] = "failed"
        evidence["error"] = f"{phase}: {type(exc).__name__}: {str(exc)[:300]}"
        peak_alloc, peak_res = backend["peak_memory_gib"]()
        _append_error_journal(
            errors_path,
            {
                "id": active_id,
                "phase": phase,
                "attempt": 1,
                "error_type": type(exc).__name__,
                "error": str(exc)[:500],
                "peak_allocated_gib": round(peak_alloc, 4),
                "peak_reserved_gib": round(peak_res, 4),
                "model_manifest_sha256": model_manifest_sha256,
                "model_id": spec["id"],
                "timestamp_utc": _utc_now(),
            },
        )
    finally:
        peak_alloc, peak_res = backend["peak_memory_gib"]()
        evidence["peak_allocated_gib"] = round(
            max(peak_alloc, evidence["peak_allocated_gib"]), 4
        )
        evidence["peak_reserved_gib"] = round(
            max(peak_res, evidence["peak_reserved_gib"]), 4
        )
        evidence["worker_seconds"] = round(
            evidence["worker_seconds"] + (time.perf_counter() - start), 3
        )
        selected_records = [known[sid] for sid in target_ids if sid in known]
        nonempty = sum(1 for r in selected_records if r["answer"].strip())
        evidence["completed"] = len(selected_records)
        evidence["coverage"] = nonempty / len(samples) if samples else 0.0
        evidence["empty_answer_count"] = len(selected_records) - nonempty
        evidence.update(_summarize_latencies(selected_records))
        evidence["updated_utc"] = _utc_now()
        del model, processor
        gc.collect()
        backend["empty_cache"]()
        _write_checkpoint_state(last_completed_id)
        atomic_json(telemetry_path, evidence)

    return evidence


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path, help="Path to worker request JSON")
    args = parser.parse_args(argv)
    request = strict_json_loads(args.request.read_text(encoding="utf-8"))
    evidence = run_worker_request(request)
    return 0 if evidence.get("status") == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
