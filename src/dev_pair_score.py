"""Separate CPU per-ID BERTScore F1 scoring CLI for the Dev-only paired pipeline.

Uses src.evaluation.OFFICIAL_REVISION clean pinned organizer checkout in a separate
CPU Python environment, calling the organizer's scorer/score.py and scorer/backbone.py
interfaces directly:
  - score.pin_weights(backbone.HUB_REVISION)  [c5955035435e2bf121cde7f3c8863ef52ff35d82]
  - backbone.read_submission(...)
  - backbone.parse_predictions(..., "en", ...)
  - backbone._clean(...)
  - sorted gold IDs
  - backbone.get_scorer().score(..., verbose=False, batch_size=backbone.BATCH_SIZE)
  - blank answers score 0.0
Requires matching export manifest (rows_sha256, ordered_ids_sha256, model_id,
model_revision, config_sha256, prompt_sha256, source_code_sha256, decoding/L4/128),
rejects impossible metric values outside [0.0, 1.0], and has zero PyYAML dependency.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import importlib.util
import io
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import pyarrow.parquet as pq

from .artifacts import atomic_json, atomic_write
from .dev_pair_manifest import (
    DEV_IDS_LF_SHA256,
    DEV_PAIR_COMPUTE_DTYPE,
    DEV_PAIR_DECODING,
    DEV_PAIR_GPU,
    DEV_PAIR_MAX_NEW_TOKENS,
    DEV_PAIR_PRECISION,
    DEV_PAIR_SEED,
    DEV_PAIR_SPLIT,
    DEV_PAIR_STAGES,
    DEV_PARQUET_SHA256,
    DEV_ROW_COUNT,
    EXPECTED_BERTSCORE_HUB_MODEL,
    EXPECTED_BERTSCORE_HUB_REVISION,
    EXPECTED_DEV_PAIR_CONFIG_SHA256,
    EXPECTED_PROMPT_SHA256,
    REPO_ROOT,
    DataIntegrityError,
    DevPairError,
    ManifestDriftError,
    assert_dev_only_split,
    assert_dev_only_stage,
    assert_l4_gpu_name,
    canonical_json,
    compute_expected_pair_and_model_manifests,
    compute_source_code_sha256,
    order_dev_samples,
    project_inference_rows,
    sha256_file,
    sha256_ids_lf,
    sha256_text,
    strict_json_loads,
    verify_dev_parquet,
)
from .evaluation import OFFICIAL_REVISION

SCORE_SCHEMA_VERSION = "dev_pair_per_id_scores_v1"
METRIC_FLOAT32_EPS = 1e-5
REQUIRED_OFFICIAL_FILES: tuple[str, ...] = (
    "scorer/score.py",
    "scorer/backbone.py",
    "format_checker/check_format.py",
    "requirements.txt",
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ScorerProvenanceError(DevPairError):
    """Raised when organizer checkout, scorer environment, or score provenance fails verification."""


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _assert_metric_in_bounds(
    name: str,
    value: Any,
    context: str,
    *,
    allow_float32_eps: bool = True,
) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ScorerProvenanceError(f"{context}: {name} must be a number, got {type(value).__name__}")
    val = float(value)
    eps = METRIC_FLOAT32_EPS if allow_float32_eps else 0.0
    if not math.isfinite(val) or val < -eps or val > 1.0 + eps:
        raise ScorerProvenanceError(
            f"{context}: impossible {name}={val!r} "
            f"(must be finite and within [{-eps}, {1.0 + eps}])"
        )
    return val


def verify_clean_official_checkout(
    official_dir: Path,
    *,
    expected_revision: str = OFFICIAL_REVISION,
) -> dict[str, Any]:
    """Verify a clean organizer checkout pinned at src.evaluation.OFFICIAL_REVISION."""
    root = Path(official_dir).resolve()
    if not root.is_dir():
        raise ScorerProvenanceError(f"Organizer checkout directory not found: {root}")
    for rel in REQUIRED_OFFICIAL_FILES:
        if not (root / rel).is_file():
            raise ScorerProvenanceError(f"Organizer checkout missing required file: {root / rel}")

    rev_proc = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if rev_proc.returncode != 0:
        raise ScorerProvenanceError(
            f"Organizer checkout {root} is not a valid git repository: {rev_proc.stderr.strip()}"
        )
    actual_revision = rev_proc.stdout.strip()
    if actual_revision != expected_revision:
        raise ScorerProvenanceError(
            f"Organizer checkout revision mismatch at {root}: "
            f"HEAD={actual_revision}, expected={expected_revision}"
        )

    status_proc = subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "status",
            "--porcelain",
            "--",
            "scorer",
            "format_checker",
            "requirements.txt",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if status_proc.returncode != 0:
        raise ScorerProvenanceError(
            f"Failed to check git status of {root}: {status_proc.stderr.strip()}"
        )
    if status_proc.stdout.strip():
        raise ScorerProvenanceError(
            f"Organizer checkout at {root} has dirty scorer/format_checker/requirements files"
        )

    return {
        "official_dir": str(root),
        "official_revision": actual_revision,
        "score_py_sha256": sha256_file(root / "scorer" / "score.py"),
        "backbone_py_sha256": sha256_file(root / "scorer" / "backbone.py"),
    }


def _load_official_scorer_modules(official_dir: Path) -> tuple[Any, Any]:
    """Import backbone.py and score.py strictly from the verified organizer checkout without writing bytecode."""
    scorer_dir = Path(official_dir).resolve() / "scorer"
    backbone_path = scorer_dir / "backbone.py"
    score_path = scorer_dir / "score.py"

    scorer_str = str(scorer_dir)
    old_sys_path = list(sys.path)
    old_dont_write = sys.dont_write_bytecode
    old_backbone = sys.modules.pop("backbone", None)
    old_score = sys.modules.pop("_mmcqa_official_score", None)
    try:
        sys.dont_write_bytecode = True
        sys.path.insert(0, scorer_str)
        backbone_spec = importlib.util.spec_from_file_location("backbone", backbone_path)
        if backbone_spec is None or backbone_spec.loader is None:
            raise ScorerProvenanceError(f"Unable to load module spec for {backbone_path}")
        backbone_mod = importlib.util.module_from_spec(backbone_spec)
        sys.modules["backbone"] = backbone_mod
        backbone_spec.loader.exec_module(backbone_mod)

        score_spec = importlib.util.spec_from_file_location("_mmcqa_official_score", score_path)
        if score_spec is None or score_spec.loader is None:
            raise ScorerProvenanceError(f"Unable to load module spec for {score_path}")
        score_mod = importlib.util.module_from_spec(score_spec)
        sys.modules["_mmcqa_official_score"] = score_mod
        score_spec.loader.exec_module(score_mod)
        return score_mod, backbone_mod
    finally:
        sys.dont_write_bytecode = old_dont_write
        sys.path[:] = old_sys_path
        if old_backbone is not None:
            sys.modules["backbone"] = old_backbone
        else:
            sys.modules.pop("backbone", None)
        if old_score is not None:
            sys.modules["_mmcqa_official_score"] = old_score
        else:
            sys.modules.pop("_mmcqa_official_score", None)


def _assert_cpu_only_runtime() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES", "") != "":
        raise ScorerProvenanceError(
            "CPU scoring requires CUDA_VISIBLE_DEVICES='' to prevent accidental GPU use"
        )
    if "torch" in sys.modules:
        torch_mod = sys.modules["torch"]
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and callable(getattr(cuda, "is_available", None)) and cuda.is_available():
            raise ScorerProvenanceError("CPU scoring refuses to run with an active CUDA device")


def _load_gold_answers(
    parquet_path: Path,
    *,
    stage: str,
    expected_parquet_sha256: str | None = DEV_PARQUET_SHA256,
    expected_ids_lf_sha256: str | None = DEV_IDS_LF_SHA256,
    expected_row_count: int | None = DEV_ROW_COUNT,
    stage_size_override: int | None = None,
) -> tuple[dict[str, str], dict[str, Any], list[str], str]:
    """Verify Dev parquet schema/hashes and return ({id: answer}, parquet_info, full_ordered_ids, stage_ordered_ids_sha256)."""
    _, default_size = assert_dev_only_stage(stage)
    parquet_info = verify_dev_parquet(
        parquet_path,
        expected_parquet_sha256=expected_parquet_sha256,
        expected_ids_lf_sha256=expected_ids_lf_sha256,
        expected_row_count=expected_row_count,
    )
    projected, _ = project_inference_rows(
        parquet_path,
        parquet_path.parent,
        check_media=False,
        expected_parquet_sha256=expected_parquet_sha256,
        expected_ids_lf_sha256=expected_ids_lf_sha256,
        expected_row_count=expected_row_count,
    )
    ordered = order_dev_samples(projected)
    full_ordered_ids = [row["id"] for row in ordered]
    target_size = (
        len(ordered)
        if (stage == "full-dev" and stage_size_override is None)
        else (default_size if stage_size_override is None else stage_size_override)
    )
    if len(ordered) < target_size:
        raise DataIntegrityError(
            f"Stage {stage!r} requires {target_size} rows, found {len(ordered)}"
        )
    stage_ordered_ids = full_ordered_ids[:target_size]
    expected_ordered_ids_sha256 = sha256_ids_lf(stage_ordered_ids)

    table = pq.read_table(parquet_path, columns=["id", "answer"])
    all_answers = {row["id"]: row["answer"] for row in table.to_pylist()}
    gold_map = {sample_id: all_answers[sample_id] for sample_id in stage_ordered_ids}
    return gold_map, parquet_info, full_ordered_ids, expected_ordered_ids_sha256


def score_predictions_in_process(
    *,
    official_dir: Path,
    parquet_path: Path,
    prediction_path: Path,
    output_json: Path,
    prediction_manifest_path: Path,
    stage: str = "full-dev",
    model_id: str | None = None,
    model_revision: str | None = None,
    expected_official_revision: str = OFFICIAL_REVISION,
    expected_parquet_sha256: str | None = DEV_PARQUET_SHA256,
    expected_ids_lf_sha256: str | None = DEV_IDS_LF_SHA256,
    expected_row_count: int | None = DEV_ROW_COUNT,
    stage_size_override: int | None = None,
    smoke_count_override: int | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Run exact organizer per-ID BERTScore F1 scoring on CPU and save verifiable provenance."""
    _assert_cpu_only_runtime()
    assert_dev_only_stage(stage)
    official_info = verify_clean_official_checkout(
        official_dir, expected_revision=expected_official_revision
    )
    gold_map, parquet_info, full_ordered_ids, expected_ordered_ids_sha256 = _load_gold_answers(
        parquet_path,
        stage=stage,
        expected_parquet_sha256=expected_parquet_sha256,
        expected_ids_lf_sha256=expected_ids_lf_sha256,
        expected_row_count=expected_row_count,
        stage_size_override=stage_size_override,
    )

    pred_file = Path(os.path.abspath(str(prediction_path)))
    if not pred_file.is_file():
        raise FileNotFoundError(f"Prediction file not found: {pred_file}")
    pred_sha256 = sha256_file(pred_file)

    if prediction_manifest_path is None:
        raise ScorerProvenanceError(
            "Production scoring requires --prediction-manifest with matching rows_sha256, "
            "ordered_ids_sha256, model_id, model_revision, config_sha256, prompt_sha256, "
            "source_code_sha256, pair/model manifest digests, and observed L4 GPU metadata."
        )

    manifest_file = Path(os.path.abspath(str(prediction_manifest_path)))
    if not manifest_file.is_file():
        raise FileNotFoundError(f"Prediction manifest not found: {manifest_file}")
    pred_manifest = strict_json_loads(manifest_file.read_text(encoding="utf-8"))
    assert_dev_only_split(pred_manifest.get("split", ""))
    if pred_manifest.get("stage") != stage:
        raise ManifestDriftError(
            f"Prediction manifest stage {pred_manifest.get('stage')!r} != {stage!r}"
        )
    if pred_manifest.get("parquet_sha256") != parquet_info["parquet_sha256"]:
        raise ManifestDriftError("Prediction manifest parquet_sha256 does not match Dev parquet")
    if pred_manifest.get("parquet_ids_lf_sha256") != parquet_info["parquet_ids_lf_sha256"]:
        raise ManifestDriftError("Prediction manifest parquet_ids_lf_sha256 mismatch")
    if pred_manifest.get("prompt_sha256") != EXPECTED_PROMPT_SHA256:
        raise ManifestDriftError(
            f"Prediction manifest prompt_sha256 drift: {pred_manifest.get('prompt_sha256')!r}"
        )
    if pred_manifest.get("gpu") != DEV_PAIR_GPU:
        raise ManifestDriftError(
            f"Prediction manifest gpu must be {DEV_PAIR_GPU!r}, got {pred_manifest.get('gpu')!r}"
        )
    # Observed L4 device name is REQUIRED in production outputs.
    verified_gpu_name = assert_l4_gpu_name(str(pred_manifest.get("gpu_device_name") or ""))
    if pred_manifest.get("precision") != DEV_PAIR_PRECISION:
        raise ManifestDriftError(
            f"Prediction manifest precision must be {DEV_PAIR_PRECISION!r}, got {pred_manifest.get('precision')!r}"
        )
    if pred_manifest.get("compute_dtype") != DEV_PAIR_COMPUTE_DTYPE:
        raise ManifestDriftError(
            f"Prediction manifest compute_dtype must be {DEV_PAIR_COMPUTE_DTYPE!r}, got {pred_manifest.get('compute_dtype')!r}"
        )
    if pred_manifest.get("max_new_tokens") != DEV_PAIR_MAX_NEW_TOKENS:
        raise ManifestDriftError(
            f"Prediction manifest max_new_tokens must be {DEV_PAIR_MAX_NEW_TOKENS}, got {pred_manifest.get('max_new_tokens')!r}"
        )
    if pred_manifest.get("seed") != DEV_PAIR_SEED:
        raise ManifestDriftError(
            f"Prediction manifest seed must be {DEV_PAIR_SEED}, got {pred_manifest.get('seed')!r}"
        )
    if pred_manifest.get("decoding") != DEV_PAIR_DECODING:
        raise ManifestDriftError("Prediction manifest decoding settings drifted from pinned recipe")
    for req_key in (
        "model_id",
        "model_revision",
        "config_sha256",
        "pair_manifest_sha256",
        "model_manifest_sha256",
        "source_code_sha256",
        "ordered_ids_sha256",
        "rows_sha256",
    ):
        val = pred_manifest.get(req_key)
        if not isinstance(val, str) or not val.strip():
            raise ManifestDriftError(f"Prediction manifest missing required field {req_key!r}")
    for sha_key in (
        "config_sha256",
        "pair_manifest_sha256",
        "model_manifest_sha256",
        "source_code_sha256",
        "ordered_ids_sha256",
        "rows_sha256",
    ):
        if not _SHA256_RE.fullmatch(pred_manifest[sha_key]):
            raise ManifestDriftError(f"Prediction manifest has invalid SHA-256 for {sha_key!r}")

    # Verify actual LF-normalized source code lock and pinned config SHA-256 (zero PyYAML).
    actual_source_code_sha = compute_source_code_sha256(repo_root)
    if pred_manifest["source_code_sha256"] != actual_source_code_sha:
        raise ManifestDriftError(
            f"Prediction manifest source_code_sha256 mismatch against runtime code lock: "
            f"manifest={pred_manifest['source_code_sha256']}, actual={actual_source_code_sha}"
        )
    if pred_manifest["config_sha256"] != EXPECTED_DEV_PAIR_CONFIG_SHA256:
        raise ManifestDriftError(
            f"Prediction manifest config_sha256 mismatch against pinned expected SHA: "
            f"manifest={pred_manifest['config_sha256']}, expected={EXPECTED_DEV_PAIR_CONFIG_SHA256}"
        )

    # Recompute deterministic pair and model manifest digests from Dev order + pinned config.
    expected_smoke = DEV_PAIR_STAGES["smoke"] if smoke_count_override is None else smoke_count_override
    expected_pair_man, expected_model_mans = compute_expected_pair_and_model_manifests(
        full_ordered_ids=full_ordered_ids,
        parquet_info=parquet_info,
        smoke_count=expected_smoke,
        repo_root=repo_root,
    )
    if pred_manifest["model_id"] not in expected_model_mans:
        raise ManifestDriftError(
            f"Prediction manifest model_id {pred_manifest['model_id']!r} is not a pinned dev_pair model"
        )
    expected_model_man = expected_model_mans[pred_manifest["model_id"]]
    if pred_manifest["model_revision"] != expected_model_man["model"]["revision"]:
        raise ManifestDriftError(
            f"Prediction manifest model_revision drifted for {pred_manifest['model_id']!r}"
        )
    if pred_manifest["pair_manifest_sha256"] != expected_pair_man["manifest_sha256"]:
        raise ManifestDriftError(
            f"Prediction manifest pair_manifest_sha256 mismatch against recomputed digest: "
            f"manifest={pred_manifest['pair_manifest_sha256']}, expected={expected_pair_man['manifest_sha256']}"
        )
    if pred_manifest["model_manifest_sha256"] != expected_model_man["model_manifest_sha256"]:
        raise ManifestDriftError(
            f"Prediction manifest model_manifest_sha256 mismatch against recomputed digest: "
            f"manifest={pred_manifest['model_manifest_sha256']}, expected={expected_model_man['model_manifest_sha256']}"
        )

    if pred_manifest["ordered_ids_sha256"] != expected_ordered_ids_sha256:
        raise ManifestDriftError(
            "Prediction manifest ordered_ids_sha256 does not match deterministic baseline Dev order"
        )
    if model_id is not None and pred_manifest["model_id"] != model_id:
        raise ManifestDriftError(
            f"Prediction manifest model_id ({pred_manifest['model_id']!r}) != requested ({model_id!r})"
        )
    if model_revision is not None and pred_manifest["model_revision"] != model_revision:
        raise ManifestDriftError(
            f"Prediction manifest model_revision ({pred_manifest['model_revision']!r}) != requested ({model_revision!r})"
        )

    score_mod, backbone_mod = _load_official_scorer_modules(official_dir)

    hub_model = getattr(backbone_mod, "HUB_MODEL", None)
    hub_revision = getattr(backbone_mod, "HUB_REVISION", None)
    if hub_model != EXPECTED_BERTSCORE_HUB_MODEL:
        raise ScorerProvenanceError(
            f"Unexpected backbone.HUB_MODEL={hub_model!r}; expected {EXPECTED_BERTSCORE_HUB_MODEL!r}"
        )
    if hub_revision != EXPECTED_BERTSCORE_HUB_REVISION:
        raise ScorerProvenanceError(
            f"Unexpected backbone.HUB_REVISION={hub_revision!r}; expected {EXPECTED_BERTSCORE_HUB_REVISION!r}"
        )

    # Never allow an ambient MMCQA_MODEL_DIR to bypass pinned revision verification.
    os.environ.pop("MMCQA_MODEL_DIR", None)
    score_mod.pin_weights(backbone_mod.HUB_REVISION)

    rows, fname = backbone_mod.read_submission(str(pred_file))
    actual_row_ids_sha = sha256_ids_lf([str(r["id"]) for r in rows])
    if pred_manifest:
        actual_rows_sha = sha256_text(canonical_json(rows))
        if actual_rows_sha != pred_manifest["rows_sha256"]:
            raise ManifestDriftError(
                f"Prediction rows_sha256 mismatch against export manifest: "
                f"actual={actual_rows_sha}, manifest={pred_manifest['rows_sha256']}"
            )
        if actual_row_ids_sha != pred_manifest["ordered_ids_sha256"]:
            raise ManifestDriftError("Prediction row ID order disagrees with export manifest")

    lang, preds = backbone_mod.parse_predictions(rows, set(gold_map.keys()), "en", fname)
    if lang != "en":
        raise ScorerProvenanceError(f"Expected language 'en', got {lang!r}")

    ids = sorted(gold_map.keys())
    cands = [preds[sample_id] for sample_id in ids]
    refs = [backbone_mod._clean(gold_map[sample_id]) for sample_id in ids]
    if any(not ref for ref in refs):
        raise DataIntegrityError("Cleaned English reference answer is empty for at least one Dev item")

    p_scores = [0.0] * len(ids)
    r_scores = [0.0] * len(ids)
    f_scores = [0.0] * len(ids)
    nonzero_indices = [idx for idx, cand in enumerate(cands) if cand]
    if nonzero_indices:
        scorer = backbone_mod.get_scorer()
        p_out, r_out, f_out = scorer.score(
            [cands[idx] for idx in nonzero_indices],
            [refs[idx] for idx in nonzero_indices],
            verbose=False,
            batch_size=backbone_mod.BATCH_SIZE,
        )
        if not (len(p_out) == len(r_out) == len(f_out) == len(nonzero_indices)):
            raise ScorerProvenanceError("BERTScorer returned unexpected score length")
        for pos, idx in enumerate(nonzero_indices):
            pv = _assert_metric_in_bounds("bert_score_p", float(p_out[pos]), "BERTScorer output")
            rv = _assert_metric_in_bounds("bert_score_r", float(r_out[pos]), "BERTScorer output")
            fv = _assert_metric_in_bounds("bert_score_f1", float(f_out[pos]), "BERTScorer output")
            p_scores[idx], r_scores[idx], f_scores[idx] = pv, rv, fv

    per_id: list[dict[str, Any]] = [
        {
            "id": sample_id,
            "bert_score_f1": f_scores[idx],
            "bert_score_p": p_scores[idx],
            "bert_score_r": r_scores[idx],
            "is_empty": not bool(cands[idx]),
        }
        for idx, sample_id in enumerate(ids)
    ]

    n_items = len(ids)
    n_nonempty = len(nonzero_indices)
    summary = {
        "n_items": n_items,
        "n_nonempty": n_nonempty,
        "n_empty": n_items - n_nonempty,
        "coverage": round(n_nonempty / n_items, 6),
        "bert_score_f1": round(sum(f_scores) / n_items, 6),
        "bert_score_p": round(sum(p_scores) / n_items, 6),
        "bert_score_r": round(sum(r_scores) / n_items, 6),
    }

    resolved_model_id = model_id or pred_manifest.get("model_id") or "unspecified"
    resolved_model_rev = model_revision or pred_manifest.get("model_revision") or "unspecified"

    provenance: dict[str, Any] = {
        "schema_version": SCORE_SCHEMA_VERSION,
        "split": DEV_PAIR_SPLIT,
        "stage": stage,
        "lang": "en",
        "device": "cpu",
        "model_id": pred_manifest["model_id"],
        "model_revision": pred_manifest["model_revision"],
        "gpu": pred_manifest["gpu"],
        "gpu_device_name": verified_gpu_name,
        "precision": pred_manifest["precision"],
        "compute_dtype": pred_manifest["compute_dtype"],
        "max_new_tokens": pred_manifest["max_new_tokens"],
        "seed": pred_manifest["seed"],
        "decoding": pred_manifest["decoding"],
        "official_revision": official_info["official_revision"],
        "score_py_sha256": official_info["score_py_sha256"],
        "backbone_py_sha256": official_info["backbone_py_sha256"],
        "hub_model": hub_model,
        "hub_revision": hub_revision,
        "num_layers": getattr(backbone_mod, "NUM_LAYERS", 17),
        "batch_size": int(getattr(backbone_mod, "BATCH_SIZE", 64)),
        "parquet_sha256": parquet_info["parquet_sha256"],
        "parquet_ids_lf_sha256": parquet_info["parquet_ids_lf_sha256"],
        "prediction_filename": pred_file.name,
        "prediction_sha256": pred_sha256,
        "prediction_rows_sha256": pred_manifest.get("rows_sha256") or sha256_text(canonical_json(rows)),
        "prediction_ordered_ids_sha256": pred_manifest.get("ordered_ids_sha256") or actual_row_ids_sha,
        "pair_manifest_sha256": pred_manifest.get("pair_manifest_sha256"),
        "model_manifest_sha256": pred_manifest.get("model_manifest_sha256"),
        "config_sha256": pred_manifest.get("config_sha256"),
        "prompt_sha256": pred_manifest.get("prompt_sha256"),
        "source_code_sha256": pred_manifest.get("source_code_sha256"),
        "scored_ids_sha256": sha256_ids_lf(ids),
        "per_id_scores_sha256": sha256_text(canonical_json(per_id)),
        "scorer_python": os.path.abspath(sys.executable),
        "scored_utc": _utc_now(),
    }

    payload = {
        "provenance": provenance,
        "summary": summary,
        "per_id": per_id,
    }

    out_json = Path(output_json)
    atomic_json(out_json, payload)

    out_csv = out_json.with_suffix(".csv")
    csv_buf = io.StringIO(newline="")
    writer = csv.DictWriter(
        csv_buf,
        fieldnames=("id", "bert_score_f1", "bert_score_p", "bert_score_r", "is_empty"),
    )
    writer.writeheader()
    writer.writerows(per_id)
    atomic_write(out_csv, csv_buf.getvalue())

    return payload


def verify_score_provenance(
    score_json_path: Path,
    *,
    expected_official_revision: str = OFFICIAL_REVISION,
    expected_hub_revision: str = EXPECTED_BERTSCORE_HUB_REVISION,
    expected_parquet_sha256: str | None = None,
    expected_parquet_ids_lf_sha256: str | None = None,
    expected_prediction_path: Path | None = None,
    expected_model_id: str | None = None,
    expected_stage: str | None = None,
    expected_source_code_sha256: str | None = None,
    expected_config_sha256: str | None = EXPECTED_DEV_PAIR_CONFIG_SHA256,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Strictly verify a saved per-ID score JSON file, float32-tolerant metric bounds, and provenance locks."""
    path = Path(score_json_path)
    if not path.is_file():
        raise FileNotFoundError(f"Score JSON not found: {path}")
    data = strict_json_loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ScorerProvenanceError(f"{path}: top-level JSON must be an object")

    prov = data.get("provenance")
    per_id = data.get("per_id")
    summary = data.get("summary")
    if not isinstance(prov, dict) or not isinstance(per_id, list) or not isinstance(summary, dict):
        raise ScorerProvenanceError(f"{path}: missing provenance, summary, or per_id")

    if prov.get("schema_version") != SCORE_SCHEMA_VERSION:
        raise ScorerProvenanceError(f"{path}: unsupported schema_version {prov.get('schema_version')!r}")
    assert_dev_only_split(prov.get("split", ""))
    assert_dev_only_stage(prov.get("stage", ""))
    if expected_stage is not None and prov.get("stage") != expected_stage:
        raise ScorerProvenanceError(
            f"{path}: stage mismatch ({prov.get('stage')!r} != {expected_stage!r})"
        )
    if prov.get("lang") != "en":
        raise ScorerProvenanceError(f"{path}: expected lang='en', got {prov.get('lang')!r}")
    if prov.get("device") != "cpu":
        raise ScorerProvenanceError(f"{path}: expected CPU scoring provenance, got {prov.get('device')!r}")
    if prov.get("gpu") != DEV_PAIR_GPU:
        raise ScorerProvenanceError(f"{path}: expected gpu={DEV_PAIR_GPU!r}, got {prov.get('gpu')!r}")
    try:
        assert_l4_gpu_name(str(prov.get("gpu_device_name") or ""))
    except ManifestDriftError as exc:
        raise ScorerProvenanceError(f"{path}: {exc}") from exc
    if prov.get("prompt_sha256") != EXPECTED_PROMPT_SHA256:
        raise ScorerProvenanceError(f"{path}: prompt_sha256 mismatch")
    if prov.get("decoding") != DEV_PAIR_DECODING or prov.get("max_new_tokens") != DEV_PAIR_MAX_NEW_TOKENS or prov.get("seed") != DEV_PAIR_SEED:
        raise ScorerProvenanceError(f"{path}: decoding/token/seed settings drifted")

    target_code_sha = (
        expected_source_code_sha256
        if expected_source_code_sha256 is not None
        else compute_source_code_sha256(repo_root)
    )
    if prov.get("source_code_sha256") != target_code_sha:
        raise ScorerProvenanceError(
            f"{path}: source_code_sha256 mismatch ({prov.get('source_code_sha256')!r} != {target_code_sha!r})"
        )
    if expected_config_sha256 is not None and prov.get("config_sha256") != expected_config_sha256:
        raise ScorerProvenanceError(
            f"{path}: config_sha256 mismatch ({prov.get('config_sha256')!r} != {expected_config_sha256!r})"
        )
    if prov.get("official_revision") != expected_official_revision:
        raise ScorerProvenanceError(
            f"{path}: official_revision mismatch ({prov.get('official_revision')!r} != {expected_official_revision!r})"
        )
    if prov.get("hub_model") != EXPECTED_BERTSCORE_HUB_MODEL:
        raise ScorerProvenanceError(f"{path}: unexpected hub_model {prov.get('hub_model')!r}")
    if prov.get("hub_revision") != expected_hub_revision:
        raise ScorerProvenanceError(
            f"{path}: hub_revision mismatch ({prov.get('hub_revision')!r} != {expected_hub_revision!r})"
        )
    if expected_parquet_sha256 is not None and prov.get("parquet_sha256") != expected_parquet_sha256:
        raise ScorerProvenanceError(f"{path}: parquet_sha256 mismatch")
    if (
        expected_parquet_ids_lf_sha256 is not None
        and prov.get("parquet_ids_lf_sha256") != expected_parquet_ids_lf_sha256
    ):
        raise ScorerProvenanceError(f"{path}: parquet_ids_lf_sha256 mismatch")
    if expected_model_id is not None and prov.get("model_id") != expected_model_id:
        raise ScorerProvenanceError(
            f"{path}: model_id mismatch ({prov.get('model_id')!r} != {expected_model_id!r})"
        )
    if expected_prediction_path is not None:
        actual_pred_sha = sha256_file(Path(expected_prediction_path))
        if prov.get("prediction_sha256") != actual_pred_sha:
            raise ScorerProvenanceError(
                f"{path}: prediction_sha256 mismatch with {Path(expected_prediction_path).name}"
            )

    if not per_id:
        raise ScorerProvenanceError(f"{path}: per_id list is empty")

    ids: list[str] = []
    seen: set[str] = set()
    f1_sum = 0.0
    p_sum = 0.0
    r_sum = 0.0
    empty_count = 0
    for idx, row in enumerate(per_id):
        if not isinstance(row, dict):
            raise ScorerProvenanceError(f"{path}: per_id[{idx}] must be an object")
        sample_id = row.get("id")
        if not isinstance(sample_id, str) or not sample_id.strip() or sample_id != sample_id.strip():
            raise ScorerProvenanceError(f"{path}: invalid ID at per_id[{idx}]")
        if sample_id in seen:
            raise ScorerProvenanceError(f"{path}: duplicate ID at per_id[{idx}]")
        seen.add(sample_id)
        ids.append(sample_id)
        fv = _assert_metric_in_bounds("bert_score_f1", row.get("bert_score_f1"), f"{path}:per_id[{idx}]")
        pv = _assert_metric_in_bounds("bert_score_p", row.get("bert_score_p"), f"{path}:per_id[{idx}]")
        rv = _assert_metric_in_bounds("bert_score_r", row.get("bert_score_r"), f"{path}:per_id[{idx}]")
        if not isinstance(row.get("is_empty"), bool):
            raise ScorerProvenanceError(f"{path}: non-bool is_empty at per_id[{idx}]")
        if row["is_empty"]:
            empty_count += 1
            if fv != 0.0 or pv != 0.0 or rv != 0.0:
                raise ScorerProvenanceError(f"{path}: empty answer at per_id[{idx}] must score 0.0")
        f1_sum += fv
        p_sum += pv
        r_sum += rv

    if ids != sorted(ids):
        raise ScorerProvenanceError(f"{path}: per_id entries must be sorted by gold ID")
    if sha256_ids_lf(ids) != prov.get("scored_ids_sha256"):
        raise ScorerProvenanceError(f"{path}: scored_ids_sha256 mismatch")
    if sha256_text(canonical_json(per_id)) != prov.get("per_id_scores_sha256"):
        raise ScorerProvenanceError(f"{path}: per_id_scores_sha256 mismatch")

    n_items = len(per_id)
    if summary.get("n_items") != n_items:
        raise ScorerProvenanceError(f"{path}: summary.n_items mismatch")
    if summary.get("n_empty") != empty_count or summary.get("n_nonempty") != (n_items - empty_count):
        raise ScorerProvenanceError(f"{path}: summary empty/nonempty counts disagree with per_id")

    for key, expected_val, eps_allowed in (
        ("bert_score_f1", round(f1_sum / n_items, 6), True),
        ("bert_score_p", round(p_sum / n_items, 6), True),
        ("bert_score_r", round(r_sum / n_items, 6), True),
        ("coverage", round((n_items - empty_count) / n_items, 6), False),
    ):
        actual_val = _assert_metric_in_bounds(
            key, summary.get(key), f"{path}:summary", allow_float32_eps=eps_allowed
        )
        if abs(actual_val - expected_val) > 1e-5:
            raise ScorerProvenanceError(f"{path}: summary.{key} disagrees with per_id values")

    return data


def run_isolated_cpu_scorer(
    *,
    scorer_python: Path,
    official_dir: Path,
    parquet_path: Path,
    prediction_path: Path,
    prediction_manifest_path: Path,
    output_json: Path,
    stage: str = "full-dev",
    model_id: str | None = None,
    model_revision: str | None = None,
    require_separate_env: bool = True,
) -> dict[str, Any]:
    """Launch this module inside the separate CPU scorer Python environment.

    Preserves venv symlink path via os.path.abspath (never .resolve()), sets
    PYTHONDONTWRITEBYTECODE=1, and strips MMCQA_MODEL_DIR so pinned HUB_REVISION
    cannot be bypassed. No synthetic bypass flags exist on the production path.
    """
    py_abs = Path(os.path.abspath(str(scorer_python)))
    if not py_abs.exists():
        raise FileNotFoundError(f"Scorer Python executable not found: {py_abs}")
    current_abs = Path(os.path.abspath(sys.executable))
    if require_separate_env and py_abs == current_abs:
        raise ScorerProvenanceError(
            "Separate scorer environment required: --scorer-python matches current Python executable."
        )

    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "MPLBACKEND": "Agg",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    env.pop("MMCQA_MODEL_DIR", None)

    cmd = [
        str(py_abs),
        "-m",
        "src.dev_pair_score",
        "score",
        "--in-scorer-env",
        "--official",
        os.path.abspath(str(official_dir)),
        "--parquet",
        os.path.abspath(str(parquet_path)),
        "--pred",
        os.path.abspath(str(prediction_path)),
        "--prediction-manifest",
        os.path.abspath(str(prediction_manifest_path)),
        "--out",
        os.path.abspath(str(output_json)),
        "--stage",
        stage,
    ]
    if model_id:
        cmd.extend(["--model-id", model_id])
    if model_revision:
        cmd.extend(["--model-revision", model_revision])

    completed = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if completed.returncode != 0:
        raise ScorerProvenanceError(
            f"Isolated CPU scorer failed (exit {completed.returncode}):\n"
            f"{completed.stderr.strip() or completed.stdout.strip()}"
        )
    return verify_score_provenance(
        output_json,
        expected_parquet_sha256=DEV_PARQUET_SHA256,
        expected_parquet_ids_lf_sha256=DEV_IDS_LF_SHA256,
        expected_prediction_path=prediction_path,
        expected_model_id=model_id,
        expected_stage=stage,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)

    p_score = sub.add_parser("score", help="Score Dev predictions on CPU and save per-ID F1.")
    p_score.add_argument("--official", type=Path, required=True, help="Clean pinned organizer checkout.")
    p_score.add_argument("--parquet", type=Path, required=True, help="Verified Dev English parquet file.")
    p_score.add_argument("--pred", type=Path, required=True, help="Prediction JSON/JSONL/ZIP.")
    p_score.add_argument(
        "--prediction-manifest",
        type=Path,
        required=True,
        help="Required export sidecar manifest binding rows_sha256, ordered IDs, code hash, and decoding.",
    )
    p_score.add_argument("--out", type=Path, required=True, help="Output per-ID scores JSON path.")
    p_score.add_argument("--stage", choices=("smoke", "full-dev"), default="full-dev")
    p_score.add_argument("--model-id", default=None)
    p_score.add_argument("--model-revision", default=None)
    p_score.add_argument("--scorer-python", type=Path, default=None, help="Isolated scorer venv Python.")
    p_score.add_argument("--in-scorer-env", action="store_true", help="Already inside isolated CPU scorer env.")

    p_verify = sub.add_parser("verify", help="Verify saved per-ID score JSON and provenance.")
    p_verify.add_argument("--scores", type=Path, required=True)
    p_verify.add_argument("--pred", type=Path, default=None)
    p_verify.add_argument("--parquet-sha256", default=DEV_PARQUET_SHA256)
    p_verify.add_argument("--parquet-ids-lf-sha256", default=DEV_IDS_LF_SHA256)
    p_verify.add_argument("--model-id", default=None)
    p_verify.add_argument("--stage", choices=("smoke", "full-dev"), default=None)

    args = parser.parse_args(argv)
    if args.command == "verify":
        data = verify_score_provenance(
            args.scores,
            expected_parquet_sha256=args.parquet_sha256,
            expected_parquet_ids_lf_sha256=args.parquet_ids_lf_sha256,
            expected_prediction_path=args.pred,
            expected_model_id=args.model_id,
            expected_stage=args.stage,
        )
        print(
            json.dumps(
                {
                    "verified": True,
                    "summary": data["summary"],
                    "provenance": data["provenance"],
                },
                indent=2,
            )
        )
        return 0

    if not args.in_scorer_env:
        if args.scorer_python is None:
            parser.error("Pass --scorer-python <isolated_cpu_python> (or --in-scorer-env inside that env).")
        data = run_isolated_cpu_scorer(
            scorer_python=args.scorer_python,
            official_dir=args.official,
            parquet_path=args.parquet,
            prediction_path=args.pred,
            prediction_manifest_path=args.prediction_manifest,
            output_json=args.out,
            stage=args.stage,
            model_id=args.model_id,
            model_revision=args.model_revision,
        )
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["MPLBACKEND"] = "Agg"
        os.environ.pop("MMCQA_MODEL_DIR", None)
        data = score_predictions_in_process(
            official_dir=args.official,
            parquet_path=args.parquet,
            prediction_path=args.pred,
            prediction_manifest_path=args.prediction_manifest,
            output_json=args.out,
            stage=args.stage,
            model_id=args.model_id,
            model_revision=args.model_revision,
            expected_parquet_sha256=DEV_PARQUET_SHA256,
            expected_ids_lf_sha256=DEV_IDS_LF_SHA256,
            expected_row_count=DEV_ROW_COUNT,
        )

    print(
        json.dumps(
            {
                "status": "scored",
                "output_json": str(args.out),
                "output_csv": str(args.out.with_suffix(".csv")),
                "summary": data["summary"],
                "provenance": data["provenance"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
