"""Orchestrator for the Dev-only paired L4 BF16 NF4 128-token pipeline.

Workflow per fixed model (Qwen/Qwen3-VL-4B-Instruct control A, Qwen/Qwen3-VL-8B-Instruct main B):
1. Run smoke (20 ordered Dev IDs) in an isolated model subprocess.
2. Verify smoke completion (20/20 non-blank saved, zero smoke errors in the run,
   valid checkpoints, L4 GPU verified). Stop before full-dev if ANY smoke error
   occurred (even if recovered via in-run retry).
3. Automatically run full-dev (1000 ordered Dev IDs) in a fresh isolated model
   subprocess sharing the same per-model HF cache (no repeat downloads), reusing
   the 20 successful smoke checkpoints so only 980 new calls are executed.
No 200-item screening stage. No Devtest. No Train.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable, Mapping, Sequence

from filelock import FileLock

from .artifacts import atomic_json, submission_rows
from .data_loader import PROMPT
from .dev_pair_manifest import (
    DEFAULT_DEV_PAIR_CONFIG,
    DEV_IDS_LF_SHA256,
    DEV_PAIR_DECODING,
    DEV_PAIR_GPU,
    DEV_PAIR_MAX_NEW_TOKENS,
    DEV_PAIR_SEED,
    DEV_PAIR_SPLIT,
    DEV_PAIR_STAGES,
    DEV_PARQUET_SHA256,
    DEV_ROW_COUNT,
    EXPECTED_DEV_PAIR_CONFIG_SHA256,
    EXPECTED_MODEL_ORDER,
    PROMPT_SHA256,
    REPO_ROOT,
    DevPairError,
    ManifestDriftError,
    SplitBoundaryError,
    assert_dev_only_stage,
    assert_l4_gpu_name,
    build_model_manifest,
    build_pair_manifest,
    canonical_json,
    compute_source_code_sha256,
    enforce_manifest,
    load_dev_pair_config,
    order_dev_samples,
    project_inference_rows,
    resolve_dev_layout,
    sha256_bytes,
    sha256_file,
    sha256_ids_lf,
    sha256_text,
    strict_json_loads,
)
from .dev_pair_worker import load_checkpoint_journal
from .worker_output import run_worker

ALLOWED_WORKFLOW_MODES: tuple[str, ...] = ("smoke_then_full", "smoke")
DEFAULT_SOURCE_ZIP_NAME: str = "mmqa_dev_pair_8b_4b.zip"

_LOCAL_ZIP_INCLUDE_FILES: tuple[str, ...] = (
    "requirements.txt",
    "configs/t4.yaml",
    "configs/dev_pair_l4.yaml",
    "src/__init__.py",
    "src/artifacts.py",
    "src/benchmark.py",
    "src/data_loader.py",
    "src/evaluation.py",
    "src/inference.py",
    "src/model_loader.py",
    "src/worker_env.py",
    "src/worker_output.py",
    "src/dev_pair_manifest.py",
    "src/dev_pair_worker.py",
    "src/dev_pair_runner.py",
    "src/dev_pair_score.py",
    "src/dev_pair_analyze.py",
)


class OptInRequiredError(DevPairError):
    """Raised when live Colab/GPU execution is attempted without explicit opt-in."""


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def package_local_source_zip(
    repo_root: Path = REPO_ROOT,
    output_zip: Path = Path(DEFAULT_SOURCE_ZIP_NAME),
) -> dict[str, Any]:
    """Package minimal code/config files into a verified local zip for Colab without git push.

    Locks per-file raw SHA-256, portable LF-normalized source_code_sha256, pinned pair
    models (4B control A, 8B main B), and normalized config_sha256. Excludes configs/l4.yaml,
    raw data, results, checkpoints, credentials, and .git history.
    """
    root = Path(repo_root).resolve()
    out = Path(output_zip).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    _, config_sha256 = load_dev_pair_config(root / "configs" / "dev_pair_l4.yaml", repo_root=root)
    source_code_sha256 = compute_source_code_sha256(root)

    file_hashes: dict[str, str] = {}
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in _LOCAL_ZIP_INCLUDE_FILES:
            src_path = root / rel
            if not src_path.is_file():
                raise FileNotFoundError(f"Required source file missing for zip bundle: {src_path}")
            data = src_path.read_bytes()
            file_hashes[rel] = sha256_bytes(data)
            zf.writestr(rel, data)
        bundle_manifest = {
            "schema_version": "dev_pair_source_bundle_v2",
            "created_utc": _utc_now(),
            "pair_models": list(EXPECTED_MODEL_ORDER),
            "config_sha256": config_sha256,
            "file_count": len(file_hashes),
            "source_code_sha256": source_code_sha256,
            "files": file_hashes,
        }
        zf.writestr("bundle_manifest.json", canonical_json(bundle_manifest) + "\n")

    return {
        "zip_path": str(out),
        "zip_sha256": sha256_file(out),
        "source_code_sha256": source_code_sha256,
        "config_sha256": config_sha256,
        "pair_models": list(EXPECTED_MODEL_ORDER),
        "file_count": len(file_hashes),
    }


def unpack_local_source_zip(zip_path: Path, dest_dir: Path) -> Path:
    """Unpack a local source zip on Colab and verify pair/config locks, file SHA-256s, and source_code_sha256."""
    archive = Path(zip_path)
    if not archive.is_file():
        raise FileNotFoundError(f"Local source zip not found: {archive}")
    target = Path(dest_dir).resolve()
    target.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(archive, "r") as zf:
        names = set(zf.namelist())
        if "bundle_manifest.json" not in names:
            raise ManifestDriftError(f"{archive} is missing bundle_manifest.json")
        manifest = strict_json_loads(zf.read("bundle_manifest.json").decode("utf-8"))
        if manifest.get("pair_models") != list(EXPECTED_MODEL_ORDER):
            raise ManifestDriftError(
                f"Source zip pair_models mismatch (refusing old/other pair bundle): "
                f"actual={manifest.get('pair_models')!r}, expected={list(EXPECTED_MODEL_ORDER)!r}"
            )
        if manifest.get("config_sha256") != EXPECTED_DEV_PAIR_CONFIG_SHA256:
            raise ManifestDriftError(
                f"Source zip config_sha256 mismatch (refusing old/drifted bundle): "
                f"actual={manifest.get('config_sha256')!r}, expected={EXPECTED_DEV_PAIR_CONFIG_SHA256!r}"
            )
        files = manifest.get("files")
        expected_code_sha = manifest.get("source_code_sha256")
        if not isinstance(files, dict) or not files or not isinstance(expected_code_sha, str):
            raise ManifestDriftError(f"{archive} has invalid bundle_manifest.json")
        if "configs/l4.yaml" in files or "configs/l4.yaml" in names:
            raise ManifestDriftError(f"{archive} unexpectedly includes legacy configs/l4.yaml")
        for rel, expected_sha in files.items():
            rel_path = Path(rel)
            if rel_path.is_absolute() or ".." in rel_path.parts:
                raise ManifestDriftError(f"Unsafe path in source zip: {rel!r}")
            if rel not in names:
                raise ManifestDriftError(f"Source zip missing declared file: {rel}")
            raw = zf.read(rel)
            actual_sha = sha256_bytes(raw)
            if actual_sha != expected_sha:
                raise ManifestDriftError(
                    f"Source zip checksum mismatch for {rel}: actual={actual_sha}, expected={expected_sha}"
                )
            out_file = (target / rel_path).resolve()
            if not out_file.is_relative_to(target):
                raise ManifestDriftError(f"Path escape detected for {rel!r}")
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_bytes(raw)

    actual_code_sha = compute_source_code_sha256(target)
    if actual_code_sha != expected_code_sha:
        raise ManifestDriftError(
            f"Unpacked source_code_sha256 mismatch: actual={actual_code_sha}, expected={expected_code_sha}"
        )
    load_dev_pair_config(target / "configs" / "dev_pair_l4.yaml", repo_root=target)
    return target


def _export_stage_predictions(
    *,
    output_dir: Path,
    spec: Mapping[str, Any],
    stage: str,
    stage_ids: Sequence[str],
    records: Mapping[str, Mapping[str, Any]],
    model_manifest: Mapping[str, Any],
    gpu_device_name: str | None,
    gpu_total_gib: float | None,
) -> tuple[Path, Path, dict[str, Any]]:
    verified_gpu_name = assert_l4_gpu_name(str(gpu_device_name or ""))
    exports_dir = output_dir / "predictions"
    exports_dir.mkdir(parents=True, exist_ok=True)
    slug = spec["slug"]
    pred_path = exports_dir / f"prediction_{slug}_dev_{stage}_L4_128.json"
    manifest_path = exports_dir / f"prediction_{slug}_dev_{stage}_L4_128.manifest.json"

    rows = submission_rows(list(stage_ids), dict(records))
    rows_sha256 = sha256_text(canonical_json(rows))
    empty_count = sum(1 for row in rows if not row["answer"].strip())
    export_meta = {
        "schema_version": "dev_pair_prediction_export_v1",
        "split": DEV_PAIR_SPLIT,
        "stage": stage,
        "lang": "en",
        "model_id": spec["id"],
        "model_revision": spec["revision"],
        "model_slug": slug,
        "gpu": DEV_PAIR_GPU,
        "gpu_device_name": verified_gpu_name,
        "gpu_total_gib": gpu_total_gib,
        "precision": spec["precision"],
        "compute_dtype": spec["dtype"],
        "max_new_tokens": DEV_PAIR_MAX_NEW_TOKENS,
        "seed": DEV_PAIR_SEED,
        "decoding": model_manifest["decoding"],
        "sample_count": len(rows),
        "empty_answer_count": empty_count,
        "ordered_ids_sha256": sha256_ids_lf(list(stage_ids)),
        "pair_manifest_sha256": model_manifest["pair_manifest_sha256"],
        "model_manifest_sha256": model_manifest["model_manifest_sha256"],
        "config_sha256": model_manifest["config_sha256"],
        "prompt_sha256": model_manifest["prompt_sha256"],
        "source_code_sha256": model_manifest["source_code_sha256"],
        "parquet_sha256": model_manifest["parquet_sha256"],
        "parquet_ids_lf_sha256": model_manifest["parquet_ids_lf_sha256"],
        "rows_sha256": rows_sha256,
    }

    if manifest_path.exists():
        existing_meta = strict_json_loads(manifest_path.read_text(encoding="utf-8"))
        if existing_meta != export_meta:
            raise ManifestDriftError(
                f"Existing export manifest {manifest_path} belongs to a different run/config."
            )
    if pred_path.exists():
        existing_rows = strict_json_loads(pred_path.read_text(encoding="utf-8"))
        if existing_rows != rows:
            raise ManifestDriftError(
                f"Existing prediction file {pred_path} differs from current run outputs."
            )

    atomic_json(pred_path, rows)
    atomic_json(manifest_path, export_meta)
    return pred_path, manifest_path, export_meta


def _invoke_isolated_subprocess(
    request_path: Path,
    worker_python: Path,
    *,
    hf_hub_cache: Path | None = None,
) -> int:
    env = dict(os.environ)
    if env.get("MMCQA_MODEL_CACHE"):
        env["HF_HUB_CACHE"] = env["MMCQA_MODEL_CACHE"]
    elif hf_hub_cache is not None:
        env["HF_HUB_CACHE"] = str(hf_hub_cache)
    else:
        env["HF_HUB_CACHE"] = str(request_path.parent / "hf_hub_cache")
    return run_worker(
        [str(worker_python), "-u", "-m", "src.dev_pair_worker", str(request_path)],
        env,
    )


def run_dev_pair(
    *,
    data_root: Path,
    output_dir: Path,
    config_path: Path = DEFAULT_DEV_PAIR_CONFIG,
    repo_root: Path = REPO_ROOT,
    parquet_override: Path | None = None,
    mode: str = "smoke_then_full",
    models: Sequence[str] | None = None,
    require_opt_in: bool = True,
    allow_live_run: bool = False,
    max_sample_retries: int = 1,
    require_nonempty_smoke: bool = True,
    stop_on_failure: bool = True,
    worker_python: Path | None = None,
    worker_executor: Callable[..., int] | None = None,
    expected_parquet_sha256: str | None = DEV_PARQUET_SHA256,
    expected_ids_lf_sha256: str | None = DEV_IDS_LF_SHA256,
    expected_row_count: int | None = DEV_ROW_COUNT,
    smoke_count_override: int | None = None,
) -> dict[str, Any]:
    """Run the Dev-only paired pipeline: smoke (20) -> automatic full-dev (1000).

    Reuses the 20 successful smoke checkpoints (980 new calls) and one shared HF cache
    per model across smoke and full-dev. Stops before full-dev if ANY smoke error occurs
    (including blank answers or errors recovered on in-run retry).
    """
    if require_opt_in and not allow_live_run:
        raise OptInRequiredError(
            "Explicit opt-in required before running GPU inference "
            "(set allow_live_run=True / --allow-live-run)."
        )
    if mode not in ALLOWED_WORKFLOW_MODES:
        raise SplitBoundaryError(
            f"Unsupported workflow mode {mode!r}. Allowed modes: {ALLOWED_WORKFLOW_MODES} "
            "(screening, devtest, and train are prohibited)."
        )

    config, config_sha256 = load_dev_pair_config(config_path, repo_root=repo_root)
    source_code_sha256 = compute_source_code_sha256(repo_root)
    parquet_path, media_root = resolve_dev_layout(data_root, parquet_override=parquet_override)
    projected_rows, parquet_info = project_inference_rows(
        parquet_path,
        media_root,
        check_media=True,
        expected_parquet_sha256=expected_parquet_sha256,
        expected_ids_lf_sha256=expected_ids_lf_sha256,
        expected_row_count=expected_row_count,
    )
    full_samples = order_dev_samples(projected_rows)
    full_ids = [row["id"] for row in full_samples]
    smoke_count = DEV_PAIR_STAGES["smoke"] if smoke_count_override is None else smoke_count_override
    smoke_samples = full_samples[:smoke_count]
    smoke_ids = [row["id"] for row in smoke_samples]

    pair_manifest = build_pair_manifest(
        config=config,
        config_sha256=config_sha256,
        full_ordered_ids=full_ids,
        parquet_info=parquet_info,
        smoke_count=smoke_count,
        source_code_sha256=source_code_sha256,
        repo_root=repo_root,
    )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    python_bin = Path(worker_python) if worker_python is not None else Path(sys.executable)

    selected_specs = list(config["models"])
    if models is not None:
        known_ids = {m["id"] for m in selected_specs}
        unknown = set(models) - known_ids
        if unknown:
            raise ManifestDriftError(f"Unknown model IDs requested: {sorted(unknown)}")
        wanted = set(models)
        selected_specs = [m for m in selected_specs if m["id"] in wanted]

    with FileLock(str(out / ".dev_pair.lock"), timeout=0):
        enforced_pair = enforce_manifest(out / "manifest.json", pair_manifest, model_level=False)
        model_results: list[dict[str, Any]] = []
        pipeline_halted = False

        for spec in selected_specs:
            slug = spec["slug"]
            model_dir = out / "runs" / slug
            model_dir.mkdir(parents=True, exist_ok=True)
            model_manifest = enforce_manifest(
                model_dir / "manifest.json",
                build_model_manifest(enforced_pair, spec),
                model_level=True,
            )

            stage_outcomes: dict[str, dict[str, Any]] = {}
            stages_to_run = ("smoke", "full-dev") if mode == "smoke_then_full" else ("smoke",)
            smoke_passed = False

            # One shared HF runtime cache across smoke and full-dev for this model (no repeat download).
            with TemporaryDirectory(prefix=f"dev_pair_hf_cache_{slug}_") as model_cache_dir:
                shared_hf_cache = Path(model_cache_dir)

                for stage in stages_to_run:
                    assert_dev_only_stage(stage)
                    stage_samples = smoke_samples if stage == "smoke" else full_samples
                    stage_ids = smoke_ids if stage == "smoke" else full_ids

                    if stage == "full-dev" and not smoke_passed:
                        blocked = {
                            "model_id": spec["id"],
                            "model_slug": slug,
                            "stage": "full-dev",
                            "status": "blocked_by_smoke_failure",
                            "expected": len(stage_ids),
                            "completed": 0,
                            "reused_checkpoint_count": 0,
                            "new_calls_this_run": 0,
                            "error": "Smoke gate failed or had smoke error(s); refusing to launch full-dev.",
                        }
                        atomic_json(model_dir / "summary_full-dev.json", blocked)
                        stage_outcomes["full-dev"] = blocked
                        continue

                    request = {
                        "split": DEV_PAIR_SPLIT,
                        "stage": stage,
                        "directory": str(model_dir),
                        "media": str(media_root),
                        "samples": stage_samples,
                        "valid_ids": full_ids,
                        "prompt": PROMPT,
                        "prompt_sha256": PROMPT_SHA256,
                        "max_new_tokens": DEV_PAIR_MAX_NEW_TOKENS,
                        "seed": DEV_PAIR_SEED,
                        "max_sample_retries": max_sample_retries,
                        "require_nonempty_smoke": require_nonempty_smoke,
                        "hf_hub_cache": str(shared_hf_cache),
                        "model_manifest": model_manifest,
                    }

                    with TemporaryDirectory(prefix=f"dev_pair_{slug}_{stage}_") as req_tmp:
                        req_path = Path(req_tmp) / "worker_request.json"
                        atomic_json(req_path, request)
                        if worker_executor is not None:
                            returncode = worker_executor(req_path, python_bin)
                        else:
                            returncode = _invoke_isolated_subprocess(
                                req_path, python_bin, hf_hub_cache=shared_hf_cache
                            )

                    telemetry_path = model_dir / f"telemetry_{stage}.json"
                    telemetry = (
                        strict_json_loads(telemetry_path.read_text(encoding="utf-8"))
                        if telemetry_path.exists()
                        else {"status": "failed", "error": f"Worker exited {returncode} without telemetry"}
                    )

                    journal_records = load_checkpoint_journal(
                        model_dir / "predictions.jsonl",
                        valid_ids=set(full_ids),
                        expected_model_manifest_sha256=model_manifest["model_manifest_sha256"],
                        expected_model_id=spec["id"],
                        expected_model_revision=spec["revision"],
                    )
                    stage_records = {
                        sid: journal_records[sid] for sid in stage_ids if sid in journal_records
                    }
                    nonempty = sum(1 for r in stage_records.values() if r["answer"].strip())
                    coverage = nonempty / len(stage_ids) if stage_ids else 0.0
                    blank_failed_n = len(telemetry.get("blank_failed_ids", []))
                    empty_answer_count = blank_failed_n + (len(stage_records) - nonempty)
                    gpu_device_name = telemetry.get("gpu_device_name")
                    gpu_total_gib = telemetry.get("gpu_total_gib")
                    if gpu_device_name is not None:
                        assert_l4_gpu_name(str(gpu_device_name))

                    stage_summary: dict[str, Any] = {
                        "model_id": spec["id"],
                        "model_revision": spec["revision"],
                        "model_slug": slug,
                        "split": DEV_PAIR_SPLIT,
                        "stage": stage,
                        "gpu": DEV_PAIR_GPU,
                        "gpu_device_name": gpu_device_name,
                        "gpu_total_gib": gpu_total_gib,
                        "worker_returncode": returncode,
                        "status": telemetry.get("status", "failed"),
                        "expected": len(stage_ids),
                        "completed": len(stage_records),
                        "coverage": coverage,
                        "empty_answer_count": empty_answer_count,
                        "reused_checkpoint_count": telemetry.get("reused_checkpoint_count", 0),
                        "legacy_blank_pruned_count": len(telemetry.get("legacy_blank_pruned_ids", [])),
                        "new_calls_this_run": telemetry.get("new_calls_this_run", 0),
                        "retry_attempts_this_run": telemetry.get("retry_attempts_this_run", 0),
                        "smoke_error_events": telemetry.get("smoke_error_events", 0),
                        "had_smoke_error_this_run": bool(telemetry.get("had_smoke_error_this_run", False)),
                        "failed_ids_count": len(telemetry.get("failed_ids", [])),
                        "failures": telemetry.get("failures", []),
                        "avg_latency_ms": telemetry.get("avg_latency_ms"),
                        "p95_latency_ms": telemetry.get("p95_latency_ms"),
                        "load_peak_allocated_gib": telemetry.get("load_peak_allocated_gib"),
                        "max_sample_peak_allocated_gib": telemetry.get("max_sample_peak_allocated_gib"),
                        "peak_allocated_gib": telemetry.get("peak_allocated_gib"),
                        "peak_reserved_gib": telemetry.get("peak_reserved_gib"),
                        "worker_seconds": telemetry.get("worker_seconds"),
                        "pair_manifest_sha256": enforced_pair["manifest_sha256"],
                        "model_manifest_sha256": model_manifest["model_manifest_sha256"],
                        "config_sha256": config_sha256,
                        "prompt_sha256": PROMPT_SHA256,
                        "source_code_sha256": source_code_sha256,
                        "decoding": DEV_PAIR_DECODING,
                        "updated_utc": _utc_now(),
                    }
                    if telemetry.get("error"):
                        stage_summary["error"] = telemetry["error"]

                    stage_ok = (
                        returncode == 0
                        and telemetry.get("status") == "complete"
                        and len(stage_records) == len(stage_ids)
                        and not telemetry.get("failed_ids")
                    )

                    if stage == "smoke":
                        had_any_smoke_error = bool(
                            telemetry.get("unacknowledged_smoke_error", False)
                            or telemetry.get("had_smoke_error_this_run", False)
                            or telemetry.get("smoke_error_events", 0) > 0
                            or telemetry.get("retry_attempts_this_run", 0) > 0
                            or telemetry.get("failed_ids")
                            or telemetry.get("failures")
                        )
                        if stage_ok and require_nonempty_smoke and (coverage < 1.0 or empty_answer_count > 0):
                            stage_ok = False
                            stage_summary["status"] = "smoke_coverage_failed"
                            stage_summary["error"] = (
                                f"Smoke coverage {coverage:.3f} < 1.000 ({empty_answer_count} empty)"
                            )
                        elif stage_ok and had_any_smoke_error:
                            # Do NOT automatically promote to full-dev after ANY smoke error even if recovered on retry.
                            stage_ok = False
                            stage_summary["status"] = "smoke_recovered_requires_review"
                            stage_summary["error"] = (
                                "Smoke encountered error(s) and recovered on in-run retry; "
                                "automatic full-dev promotion is blocked pending review and clean re-run."
                            )

                    if stage_ok:
                        pred_path, export_manifest_path, export_meta = _export_stage_predictions(
                            output_dir=out,
                            spec=spec,
                            stage=stage,
                            stage_ids=stage_ids,
                            records=stage_records,
                            model_manifest=model_manifest,
                            gpu_device_name=gpu_device_name,
                            gpu_total_gib=gpu_total_gib,
                        )
                        stage_summary["status"] = "complete"
                        stage_summary["prediction_path"] = str(pred_path.relative_to(out))
                        stage_summary["prediction_manifest_path"] = str(export_manifest_path.relative_to(out))
                        stage_summary["rows_sha256"] = export_meta["rows_sha256"]
                        if stage == "smoke":
                            smoke_passed = True
                    else:
                        if stage_summary["status"] == "complete":
                            stage_summary["status"] = "failed"
                            stage_summary["error"] = (
                                f"Worker returned {returncode} or incomplete checkpoints "
                                f"({len(stage_records)}/{len(stage_ids)})"
                            )

                    atomic_json(model_dir / f"summary_{stage}.json", stage_summary)
                    if (
                        stage == "smoke"
                        and not stage_ok
                        and telemetry_path.exists()
                        and telemetry.get("status") != "in_progress"
                        and telemetry.get("unacknowledged_smoke_error")
                    ):
                        # Acknowledge outstanding smoke error ONLY AFTER blocked/failed summary_smoke.json
                        # is atomically committed on disk.
                        atomic_json(
                            telemetry_path,
                            {
                                **telemetry,
                                "unacknowledged_smoke_error": False,
                                "smoke_error_acknowledged_utc": _utc_now(),
                            },
                        )
                    stage_outcomes[stage] = stage_summary

            model_complete = all(
                stage_outcomes[s]["status"] == "complete" for s in stages_to_run
            )
            model_results.append(
                {
                    "model_id": spec["id"],
                    "model_slug": slug,
                    "status": "complete" if model_complete else "failed",
                    "stages": stage_outcomes,
                }
            )
            if not model_complete and stop_on_failure:
                pipeline_halted = True
                break

        overall = {
            "schema_version": "dev_pair_run_summary_v1",
            "split": DEV_PAIR_SPLIT,
            "mode": mode,
            "status": (
                "complete"
                if (
                    not pipeline_halted
                    and len(model_results) == len(selected_specs)
                    and all(m["status"] == "complete" for m in model_results)
                )
                else "failed"
            ),
            "pair_manifest_sha256": enforced_pair["manifest_sha256"],
            "config_sha256": config_sha256,
            "prompt_sha256": PROMPT_SHA256,
            "source_code_sha256": source_code_sha256,
            "parquet_sha256": parquet_info["parquet_sha256"],
            "parquet_ids_lf_sha256": parquet_info["parquet_ids_lf_sha256"],
            "models": model_results,
            "updated_utc": _utc_now(),
        }
        atomic_json(out / f"pair_summary_{mode}.json", overall)
        return overall


def generate_dev_manifest_offline(
    *,
    data_root: Path,
    manifest_output: Path,
    config_path: Path = DEFAULT_DEV_PAIR_CONFIG,
    repo_root: Path = REPO_ROOT,
    parquet_override: Path | None = None,
    check_media: bool = False,
) -> dict[str, Any]:
    """Generate and enforce Dev pair manifest offline via input-only projection (no model load)."""
    config, config_sha256 = load_dev_pair_config(config_path, repo_root=repo_root)
    source_code_sha256 = compute_source_code_sha256(repo_root)
    parquet_path, media_root = resolve_dev_layout(data_root, parquet_override=parquet_override)
    projected_rows, parquet_info = project_inference_rows(
        parquet_path,
        media_root,
        check_media=check_media,
        expected_parquet_sha256=DEV_PARQUET_SHA256,
        expected_ids_lf_sha256=DEV_IDS_LF_SHA256,
        expected_row_count=DEV_ROW_COUNT,
    )
    full_samples = order_dev_samples(projected_rows)
    full_ids = [row["id"] for row in full_samples]
    pair_manifest = build_pair_manifest(
        config=config,
        config_sha256=config_sha256,
        full_ordered_ids=full_ids,
        parquet_info=parquet_info,
        smoke_count=DEV_PAIR_STAGES["smoke"],
        source_code_sha256=source_code_sha256,
        repo_root=repo_root,
    )
    enforced = enforce_manifest(manifest_output, pair_manifest, model_level=False)
    return {
        "manifest_path": str(Path(manifest_output)),
        "split": enforced["split"],
        "workflow": enforced["workflow"],
        "smoke_count": enforced["smoke_count"],
        "full_count": enforced["full_count"],
        "manifest_sha256": enforced["manifest_sha256"],
        "config_sha256": enforced["config_sha256"],
        "prompt_sha256": enforced["prompt_sha256"],
        "source_code_sha256": enforced["source_code_sha256"],
        "parquet_sha256": enforced["parquet_sha256"],
        "parquet_ids_lf_sha256": enforced["parquet_ids_lf_sha256"],
        "smoke_ids_sha256": enforced["smoke_ids_sha256"],
        "ordered_ids_sha256": enforced["ordered_ids_sha256"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)

    p_zip = sub.add_parser("package-zip", help="Create local Colab source zip without git push.")
    p_zip.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    p_zip.add_argument("--output", type=Path, default=Path(DEFAULT_SOURCE_ZIP_NAME))

    p_man = sub.add_parser("generate-manifest", help="Generate Dev manifest offline via projection only.")
    p_man.add_argument("--data-root", type=Path, required=True)
    p_man.add_argument("--output", type=Path, required=True)
    p_man.add_argument("--config", type=Path, default=DEFAULT_DEV_PAIR_CONFIG)
    p_man.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    p_man.add_argument("--parquet", type=Path, default=None)
    p_man.add_argument("--check-media", action="store_true")

    p_run = sub.add_parser("run", help="Run Dev-only paired smoke (20) -> full-dev (1000) pipeline.")
    p_run.add_argument("--data-root", type=Path, required=True)
    p_run.add_argument("--output-dir", type=Path, required=True)
    p_run.add_argument("--config", type=Path, default=DEFAULT_DEV_PAIR_CONFIG)
    p_run.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    p_run.add_argument("--parquet", type=Path, default=None)
    p_run.add_argument("--mode", choices=ALLOWED_WORKFLOW_MODES, default="smoke_then_full")
    p_run.add_argument("--model", action="append", default=None)
    p_run.add_argument("--max-sample-retries", type=int, default=1)
    p_run.add_argument("--allow-live-run", action="store_true", help="Explicit opt-in for GPU inference.")

    args = parser.parse_args(argv)
    if args.command == "package-zip":
        info = package_local_source_zip(repo_root=args.repo_root, output_zip=args.output)
        print(json.dumps(info, indent=2))
        return 0
    if args.command == "generate-manifest":
        info = generate_dev_manifest_offline(
            data_root=args.data_root,
            manifest_output=args.output,
            config_path=args.config,
            repo_root=args.repo_root,
            parquet_override=args.parquet,
            check_media=args.check_media,
        )
        print(json.dumps(info, indent=2))
        return 0

    summary = run_dev_pair(
        data_root=args.data_root,
        output_dir=args.output_dir,
        config_path=args.config,
        repo_root=args.repo_root,
        parquet_override=args.parquet,
        mode=args.mode,
        models=args.model,
        require_opt_in=True,
        allow_live_run=args.allow_live_run,
        max_sample_retries=args.max_sample_retries,
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
