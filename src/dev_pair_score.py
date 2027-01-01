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
Saves per-ID F1 (plus P, R, coverage) with full verifiable provenance.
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
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import pyarrow.parquet as pq

from .artifacts import atomic_json, atomic_write
from .dev_pair_manifest import (
    DEV_IDS_LF_SHA256,
    DEV_PAIR_SPLIT,
    DEV_PARQUET_SHA256,
    DEV_ROW_COUNT,
    EXPECTED_BERTSCORE_HUB_MODEL,
    EXPECTED_BERTSCORE_HUB_REVISION,
    EXPECTED_PROMPT_SHA256,
    DataIntegrityError,
    DevPairError,
    ManifestDriftError,
    assert_dev_only_split,
    assert_dev_only_stage,
    canonical_json,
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
REQUIRED_OFFICIAL_FILES: tuple[str, ...] = (
    "scorer/score.py",
    "scorer/backbone.py",
    "format_checker/check_format.py",
    "requirements.txt",
)


class ScorerProvenanceError(DevPairError):
    """Raised when organizer checkout, scorer environment, or score provenance fails verification."""


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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
    """Import backbone.py and score.py strictly from the verified organizer checkout."""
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
) -> tuple[dict[str, str], dict[str, Any]]:
    """Verify Dev parquet schema/hashes and return {id: reference_answer} for the requested Dev stage."""
    _, default_size = assert_dev_only_stage(stage)
    parquet_info = verify_dev_parquet(
        parquet_path,
        expected_parquet_sha256=expected_parquet_sha256,
        expected_ids_lf_sha256=expected_ids_lf_sha256,
        expected_row_count=expected_row_count,
    )
    table = pq.read_table(parquet_path, columns=["id", "answer"])
    all_answers = {row["id"]: row["answer"] for row in table.to_pylist()}

    target_size = default_size if stage_size_override is None else stage_size_override
    if stage == "full-dev" and stage_size_override is None:
        selected_ids = set(all_answers.keys())
    else:
        projected, _ = project_inference_rows(
            parquet_path,
            parquet_path.parent,
            check_media=False,
            expected_parquet_sha256=expected_parquet_sha256,
            expected_ids_lf_sha256=expected_ids_lf_sha256,
            expected_row_count=expected_row_count,
        )
        ordered = order_dev_samples(projected)
        if len(ordered) < target_size:
            raise DataIntegrityError(
                f"Stage {stage!r} requires {target_size} rows, found {len(ordered)}"
            )
        selected_ids = {row["id"] for row in ordered[:target_size]}

    gold_map = {sample_id: all_answers[sample_id] for sample_id in selected_ids}
    return gold_map, parquet_info


def score_predictions_in_process(
    *,
    official_dir: Path,
    parquet_path: Path,
    prediction_path: Path,
    output_json: Path,
    stage: str = "full-dev",
    model_id: str | None = None,
    model_revision: str | None = None,
    prediction_manifest_path: Path | None = None,
    require_prediction_manifest: bool = True,
    expected_official_revision: str = OFFICIAL_REVISION,
    expected_parquet_sha256: str | None = DEV_PARQUET_SHA256,
    expected_ids_lf_sha256: str | None = DEV_IDS_LF_SHA256,
    expected_row_count: int | None = DEV_ROW_COUNT,
    stage_size_override: int | None = None,
) -> dict[str, Any]:
    """Run exact organizer per-ID BERTScore F1 scoring on CPU and save verifiable provenance."""
    _assert_cpu_only_runtime()
    assert_dev_only_stage(stage)
    official_info = verify_clean_official_checkout(
        official_dir, expected_revision=expected_official_revision
    )
    gold_map, parquet_info = _load_gold_answers(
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

    if require_prediction_manifest and prediction_manifest_path is None:
        raise ScorerProvenanceError(
            "Production scoring requires --prediction-manifest with matching rows_sha256, "
            "model_id, model_revision, config_sha256, and prompt_sha256."
        )

    pred_manifest: dict[str, Any] = {}
    if prediction_manifest_path is not None:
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
        for req_key in ("model_id", "model_revision", "config_sha256", "pair_manifest_sha256", "model_manifest_sha256", "rows_sha256"):
            if not isinstance(pred_manifest.get(req_key), str) or not pred_manifest[req_key].strip():
                raise ManifestDriftError(f"Prediction manifest missing required field {req_key!r}")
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
    if pred_manifest:
        actual_rows_sha = sha256_text(canonical_json(rows))
        if actual_rows_sha != pred_manifest["rows_sha256"]:
            raise ManifestDriftError(
                f"Prediction rows_sha256 mismatch against export manifest: "
                f"actual={actual_rows_sha}, manifest={pred_manifest['rows_sha256']}"
            )
        if pred_manifest.get("ordered_ids_sha256") is not None:
            actual_row_ids_sha = sha256_ids_lf([str(r["id"]) for r in rows])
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
            pv, rv, fv = float(p_out[pos]), float(r_out[pos]), float(f_out[pos])
            if not (math.isfinite(pv) and math.isfinite(rv) and math.isfinite(fv)):
                raise ScorerProvenanceError("BERTScorer returned non-finite score value")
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
        "model_id": resolved_model_id,
        "model_revision": resolved_model_rev,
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
        "pair_manifest_sha256": pred_manifest.get("pair_manifest_sha256"),
        "model_manifest_sha256": pred_manifest.get("model_manifest_sha256"),
        "config_sha256": pred_manifest.get("config_sha256"),
        "prompt_sha256": pred_manifest.get("prompt_sha256"),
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
    expected_prediction_path: Path | None = None,
    expected_model_id: str | None = None,
) -> dict[str, Any]:
    """Strictly verify a saved per-ID score JSON file and its embedded provenance hashes."""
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
    if prov.get("lang") != "en":
        raise ScorerProvenanceError(f"{path}: expected lang='en', got {prov.get('lang')!r}")
    if prov.get("device") != "cpu":
        raise ScorerProvenanceError(f"{path}: expected CPU scoring provenance, got {prov.get('device')!r}")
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
        for metric_key in ("bert_score_f1", "bert_score_p", "bert_score_r"):
            val = row.get(metric_key)
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
                raise ScorerProvenanceError(f"{path}: non-finite {metric_key} at per_id[{idx}]")
        if not isinstance(row.get("is_empty"), bool):
            raise ScorerProvenanceError(f"{path}: non-bool is_empty at per_id[{idx}]")
        if row["is_empty"] and (row["bert_score_f1"] != 0.0 or row["bert_score_p"] != 0.0 or row["bert_score_r"] != 0.0):
            raise ScorerProvenanceError(f"{path}: empty answer at per_id[{idx}] must score 0.0")
        f1_sum += float(row["bert_score_f1"])

    if ids != sorted(ids):
        raise ScorerProvenanceError(f"{path}: per_id entries must be sorted by gold ID")
    if sha256_ids_lf(ids) != prov.get("scored_ids_sha256"):
        raise ScorerProvenanceError(f"{path}: scored_ids_sha256 mismatch")
    if sha256_text(canonical_json(per_id)) != prov.get("per_id_scores_sha256"):
        raise ScorerProvenanceError(f"{path}: per_id_scores_sha256 mismatch")
    if summary.get("n_items") != len(per_id):
        raise ScorerProvenanceError(f"{path}: summary.n_items mismatch")
    recomputed_mean_f1 = round(f1_sum / len(per_id), 6)
    if abs(float(summary.get("bert_score_f1", -1.0)) - recomputed_mean_f1) > 1e-5:
        raise ScorerProvenanceError(f"{path}: summary.bert_score_f1 disagrees with per_id mean")

    return data


def run_isolated_cpu_scorer(
    *,
    scorer_python: Path,
    official_dir: Path,
    parquet_path: Path,
    prediction_path: Path,
    output_json: Path,
    stage: str = "full-dev",
    model_id: str | None = None,
    model_revision: str | None = None,
    prediction_manifest_path: Path | None = None,
    require_separate_env: bool = True,
    allow_synthetic_parquet: bool = False,
    stage_size_override: int | None = None,
) -> dict[str, Any]:
    """Launch this module inside the separate CPU scorer Python environment.

    Preserves venv symlink path via os.path.abspath (never .resolve()), and strips
    MMCQA_MODEL_DIR so pinned HUB_REVISION cannot be bypassed.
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
        "--out",
        os.path.abspath(str(output_json)),
        "--stage",
        stage,
    ]
    if model_id:
        cmd.extend(["--model-id", model_id])
    if model_revision:
        cmd.extend(["--model-revision", model_revision])
    if prediction_manifest_path is not None:
        cmd.extend(["--prediction-manifest", os.path.abspath(str(prediction_manifest_path))])
    if allow_synthetic_parquet:
        cmd.append("--allow-synthetic-parquet")
    if stage_size_override is not None:
        cmd.extend(["--stage-size-override", str(stage_size_override)])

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
        expected_prediction_path=prediction_path,
        expected_model_id=model_id,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)

    p_score = sub.add_parser("score", help="Score Dev predictions on CPU and save per-ID F1.")
    p_score.add_argument("--official", type=Path, required=True, help="Clean pinned organizer checkout.")
    p_score.add_argument("--parquet", type=Path, required=True, help="Dev English parquet file.")
    p_score.add_argument("--pred", type=Path, required=True, help="Prediction JSON/JSONL/ZIP.")
    p_score.add_argument("--out", type=Path, required=True, help="Output per-ID scores JSON path.")
    p_score.add_argument("--stage", choices=("smoke", "full-dev"), default="full-dev")
    p_score.add_argument("--model-id", default=None)
    p_score.add_argument("--model-revision", default=None)
    p_score.add_argument("--prediction-manifest", type=Path, default=None)
    p_score.add_argument("--scorer-python", type=Path, default=None, help="Isolated scorer venv Python.")
    p_score.add_argument("--in-scorer-env", action="store_true", help="Already inside isolated CPU scorer env.")
    p_score.add_argument("--allow-synthetic-parquet", action="store_true", help="Offline test only.")
    p_score.add_argument("--stage-size-override", type=int, default=None, help="Offline test only.")

    p_verify = sub.add_parser("verify", help="Verify saved per-ID score JSON and provenance.")
    p_verify.add_argument("--scores", type=Path, required=True)
    p_verify.add_argument("--pred", type=Path, default=None)
    p_verify.add_argument("--parquet-sha256", default=None)
    p_verify.add_argument("--model-id", default=None)

    args = parser.parse_args(argv)
    if args.command == "verify":
        data = verify_score_provenance(
            args.scores,
            expected_parquet_sha256=args.parquet_sha256,
            expected_prediction_path=args.pred,
            expected_model_id=args.model_id,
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
            output_json=args.out,
            stage=args.stage,
            model_id=args.model_id,
            model_revision=args.model_revision,
            prediction_manifest_path=args.prediction_manifest,
            allow_synthetic_parquet=args.allow_synthetic_parquet,
            stage_size_override=args.stage_size_override,
        )
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["MPLBACKEND"] = "Agg"
        os.environ.pop("MMCQA_MODEL_DIR", None)
        data = score_predictions_in_process(
            official_dir=args.official,
            parquet_path=args.parquet,
            prediction_path=args.pred,
            output_json=args.out,
            stage=args.stage,
            model_id=args.model_id,
            model_revision=args.model_revision,
            prediction_manifest_path=args.prediction_manifest,
            require_prediction_manifest=not args.allow_synthetic_parquet,
            expected_parquet_sha256=None if args.allow_synthetic_parquet else DEV_PARQUET_SHA256,
            expected_ids_lf_sha256=None if args.allow_synthetic_parquet else DEV_IDS_LF_SHA256,
            expected_row_count=None if args.allow_synthetic_parquet else DEV_ROW_COUNT,
            stage_size_override=args.stage_size_override,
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
