"""Shared Colab entry point for smoke, screening, full-dev and devtest."""
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock

from .artifacts import (atomic_json, fingerprint, load_journal, publish_submission,
                        rebuild_leaderboard, submission_rows)
from .data_loader import (DATASET_ID, DATASET_REVISION, MAX_NEW_TOKENS, MAX_PIXELS,
                          PROMPT, SEED, STAGES, prepare_split, read_rows, select_samples)
from .evaluation import OFFICIAL_REVISION, check_submission, score_dev
from .worker_env import inspect_worker_packages, verify_worker_packages
from .worker_output import run_worker, resume_identity

SUPPORTED_PRECISIONS = {"nf4", "int8", "bf16", "fp16"}


def gpu_info(expected: str):
    raw = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                   "--format=csv,noheader,nounits"], text=True)
    devices = [line.split(",") for line in raw.splitlines() if line.strip()]
    if len(devices) != 1:
        raise RuntimeError(f"Expected one {expected}; nvidia-smi returned {len(devices)} GPUs")
    name, memory, driver = (value.strip() for value in devices[0])
    if not re.search(rf"\b{re.escape(expected)}\b", name, re.I):
        raise RuntimeError(f"This notebook targets {expected}; Colab assigned {name}")
    return {"gpu": name, "gpu_gib": round(int(memory) / 1024, 2), "driver": driver}


def profile(config: Path, gpu: dict, models, overrides: dict):
    import yaml

    definitions = yaml.safe_load(config.read_text(encoding="utf-8"))
    known = {spec["id"] for spec in definitions["models"]}
    unknown = (set(models or ()) | set(overrides)) - known
    if unknown:
        raise ValueError(f"Unknown model IDs: {sorted(unknown)}")
    for original in definitions["models"]:
        spec = original.copy()
        explicit_only = bool(spec.pop("explicit_only", False))
        if models is None and explicit_only:
            continue
        if models is not None and spec["id"] not in models:
            continue
        large = spec.pop("precision_80gb", spec["precision"])
        default = large if gpu["gpu_gib"] >= 75 else spec["precision"]
        spec["precision"] = overrides.get(spec["id"], default)
        if spec["precision"] not in SUPPORTED_PRECISIONS:
            raise ValueError(f"Unsupported precision: {spec['precision']}")
        native = definitions["gpu"] != "T4"
        spec["dtype"] = (spec["precision"] if spec["precision"] in {"bf16", "fp16"}
                         else "bf16" if native else "fp16")
        yield spec


def compatibility(spec: dict, gpu: dict):
    if spec["dtype"] == "bf16" and re.search(r"\bT4\b", gpu["gpu"]):
        return "T4 has no native BF16 support. Use FP16 compute."
    total = spec["parameter_billions"] * 1e9
    bits = {"nf4": 4, "int8": 8, "bf16": 16, "fp16": 16}[spec["precision"]]
    fused = spec.get("fused_expert_parameters", 0)
    # On-the-fly bitsandbytes only replaces linear modules; fused expert tensors stay 16-bit.
    floor = (fused * 2 + (total - fused) * bits / 8) / 2**30
    if spec["family"] == "omni":
        # The publisher's parameter count includes talker components excluded by the baseline.
        floor = 0
    if floor >= gpu["gpu_gib"]:
        return (f"{spec['precision']} weight lower bound {floor:.1f} GiB exceeds "
                f"{gpu['gpu_gib']:.1f} GiB before runtime overhead "
                f"({fused / 1e9:.1f}B fused expert parameters stay 16-bit).")
    return None


def provenance():
    def package_version(package):
        try:
            return version(package)
        except PackageNotFoundError:
            return "missing"

    names = ("torch", "torchvision", "transformers", "accelerate", "bitsandbytes", "Pillow", "librosa")
    package_versions = {package: package_version(package) for package in names}
    source_files = ("benchmark.py", "data_loader.py", "inference.py", "model_loader.py",
                    "artifacts.py", "evaluation.py", "worker_env.py")
    directory = Path(__file__).resolve().parent
    source = fingerprint({name: (directory / name).read_text(encoding="utf-8") for name in source_files})
    git = subprocess.run(["git", "rev-parse", "HEAD"], text=True, capture_output=True, check=False)
    revision = git.stdout.strip() if git.returncode == 0 else ""
    return package_versions, source, revision or "source snapshot"


def _sample_metrics(records, total):
    if not records:
        return {"coverage": 0.0}
    latencies = sorted(row["latency_ms"] for row in records)
    return {"coverage": sum(bool(row["answer"].strip()) for row in records) / total,
            "avg_latency_ms": statistics.mean(latencies),
            "p95_latency_ms": latencies[math.ceil(len(latencies) * .95) - 1]}


def _export_name(spec, results, run_id, explicit_precision, tag):
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", spec["id"].rsplit("/", 1)[-1])
    marker = results / "predictions" / f"prediction_{slug}.manifest.json"
    collision = marker.exists() and json.loads(marker.read_text(encoding="utf-8"))["run_id"] != run_id
    if explicit_precision or collision:
        slug += "_" + spec["precision"]
    return slug + ("_" + tag if tag else "")


def _has_matching_smoke(existing, smoke_run_id: str, protocol_id: str) -> bool:
    expected = STAGES["smoke"][1]
    return any(
        row.get("stage") == "smoke"
        and row.get("status") == "complete"
        and row.get("run_id") == smoke_run_id
        and row.get("protocol_id") == protocol_id
        and row.get("completed") == expected
        and row.get("sample_count") == expected
        and row.get("coverage") == 1.0
        for row in existing
    )


def _run_one(*, results, base, spec, stage, ids, samples, rows, media, parquet, existing,
             official, scorer_python, download, rate, remaining_cu, explicit_precision, tag,
             worker_python=None, require_full_coverage=False):
    split = STAGES[stage][0]
    identity = resume_identity(results, {**base, "split": split, "model": spec})
    run_id = fingerprint(identity)
    directory = results / "runs" / run_id
    directory.mkdir(parents=True, exist_ok=True)
    atomic_json(directory / "manifest.json", identity)
    summary_path = directory / f"summary_{stage}.json"
    summary = {"run_id": run_id, "stage": stage, "sample_count": len(ids), "completed": 0,
               "split": split, "model_id": spec["id"], "model_revision": spec["revision"],
               "precision": spec["precision"], "compute_dtype": spec["dtype"],
               "gpu": base["gpu"]["gpu"], "gpu_gib": base["gpu"]["gpu_gib"],
               **{key: base[key] for key in ("dataset_revision", "scorer_revision",
                                             "code_revision", "protocol_id")}}
    reason = compatibility(spec, base["gpu"])
    if reason:
        summary.update(status="unsupported", error=reason)
        atomic_json(summary_path, summary)
        print(f"{spec['id']}: {reason}")
        return summary

    telemetry = directory / "gpu.json"
    valid_ids = {row["id"] for row in rows}
    predictions = load_journal(directory / "predictions.jsonl", valid_ids)
    missing = len(set(ids) - predictions.keys())
    smoke_identity = resume_identity(results, {**base, "split": "dev", "model": spec})
    smoke = next((row for row in existing if row["stage"] == "smoke"
                  and row["status"] == "complete"
                  and row["run_id"] == fingerprint(smoke_identity)), None)
    if rate and missing and smoke:
        gpu_data = results / "runs" / smoke["run_id"] / "gpu.json"
        load_seconds = (
            json.loads(gpu_data.read_text(encoding="utf-8")).get("load_seconds", 0)
            if gpu_data.exists() else 0
        )
        estimate = rate * (load_seconds + missing * smoke["avg_latency_ms"] / 1000) / 3600
        print(f"{spec['id']}: estimate {estimate:.1f} CU, remaining {remaining_cu:.1f} CU")
        if estimate > remaining_cu:
            summary.update(status="budget_deferred", completed=len(ids) - missing,
                           error=f"Projected {estimate:.2f} CU exceeds {remaining_cu:.2f} CU remaining")
            atomic_json(summary_path, summary)
            return summary
    if rate and remaining_cu <= 0 and missing:
        summary.update(status="budget_deferred", completed=len(ids) - missing,
                       error="No remaining compute units in the configured budget")
        atomic_json(summary_path, summary)
        return summary

    evidence = {}
    if missing:
        print(f"{spec['id']} {stage}: {len(ids) - missing}/{len(ids)} saved. Starting worker.",
              flush=True)
        request = {"directory": str(directory), "samples": samples, "valid_ids": sorted(valid_ids),
                   "spec": spec, "media": str(media),
                   "deadline": time.time() + remaining_cu * 3600 / rate if rate else None}
        with TemporaryDirectory() as local:
            request_path = Path(local) / "request.json"
            atomic_json(request_path, request)
            # A dedicated temporary HF cache bounds local disk use to one checkpoint.
            worker_env = dict(os.environ)
            if not worker_env.get("MMCQA_MODEL_CACHE"):
                worker_env["HF_HUB_CACHE"] = str(Path(local) / "hub")
            else:
                worker_env["HF_HUB_CACHE"] = worker_env["MMCQA_MODEL_CACHE"]
            returncode = run_worker(
                [str(worker_python or sys.executable), "-u", "-m", "src.inference", str(request_path)],
                worker_env,
            )
        if returncode:
            evidence = {"status": "failed", "error": f"Worker exited {returncode}"}
        predictions = load_journal(directory / "predictions.jsonl", valid_ids)
    if telemetry.exists():
        evidence = {**json.loads(telemetry.read_text(encoding="utf-8")), **evidence}
    selected = {key: predictions[key] for key in ids if key in predictions}
    summary.update({key: value for key, value in evidence.items()
                    if key not in {"stopped_id", "load_seconds"}})
    summary.update(status=evidence.get("status", "incomplete"), completed=len(selected),
                   **_sample_metrics(list(selected.values()), len(ids)))
    if evidence.get("stopped_id"):
        summary["error"] = f"{summary.get('error', '')} (sample {evidence['stopped_id']})".strip()

    if len(selected) == len(ids):
        output = submission_rows(ids, selected)
        summary.pop("error", None)
        try:
            if require_full_coverage and summary["coverage"] != 1.0:
                raise ValueError(
                    f"Incomplete non-empty answer coverage ({summary['coverage']:.3f} != 1.000)"
                )
            if stage == "devtest":
                slug = _export_name(spec, results, run_id, explicit_precision, tag)
                prediction = publish_submission(
                    results, slug, run_id, output,
                    lambda path: check_submission(official, parquet, path))
            else:
                prediction = directory / f"prediction_{stage}.json"
                atomic_json(prediction, output)
                score_path = directory / f"score_{stage}.json"
                if scorer_python is None:
                    raise ValueError("An isolated official scorer Python is required for labelled dev")
                summary.update(score_dev(official, scorer_python, parquet, ids, prediction, score_path, stage))
                summary.update(scored_count=len(ids), score_path=str(score_path.relative_to(results)))
            summary.update(status="complete", prediction_path=str(prediction.relative_to(results)))
        except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
            summary.update(status="finalization_failed", error=str(exc))
        else:
            if stage == "devtest":
                print(f"Validated {len(ids)} predictions: {prediction}")
                if download is not None:
                    try:
                        download(str(prediction))
                    except Exception as exc:
                        summary["error"] = f"Browser download failed. Download from Drive: {exc}"
    atomic_json(summary_path, summary)
    print(f"{spec['id']} {stage}: {summary['status']} ({summary['completed']}/{len(ids)})")
    return summary


def run_benchmark(config: Path, stage: str, results: Path, media: Path, official: Path,
                  scorer_python: Path | None, *, models=None, precision_overrides=None,
                  download=None, rate_cu_per_hour=None, budget_cu=300.0, prior_cu=0.0,
                  export_tag="", worker_pythons=None, require_smoke_for_devtest=None):
    import yaml

    if (not math.isfinite(budget_cu) or budget_cu <= 0 or not math.isfinite(prior_cu)
            or prior_cu < 0 or rate_cu_per_hour is not None
            and (not math.isfinite(rate_cu_per_hour) or rate_cu_per_hour <= 0)):
        raise ValueError("Budget/rate must be positive and prior spend nonnegative")
    if export_tag and not re.fullmatch(r"[A-Za-z0-9._-]+", export_tag):
        raise ValueError("Export tag must be a filename component")
    phase_start = time.monotonic()
    config_data = yaml.safe_load(config.read_text(encoding="utf-8"))
    expected_gpu = config_data["gpu"]
    if require_smoke_for_devtest is None:
        require_smoke = bool(config_data.get("require_smoke_for_devtest", False))
    else:
        require_smoke = bool(require_smoke_for_devtest)
    gpu = gpu_info(expected_gpu)
    overrides = precision_overrides or {}
    specs = list(profile(config, gpu, models, overrides))
    packages, source, revision = provenance()
    split, _ = STAGES[stage]
    protocol = {"dataset": DATASET_ID, "dataset_revision": DATASET_REVISION,
                "scorer_revision": OFFICIAL_REVISION, "seed": SEED, "prompt": PROMPT,
                "max_pixels": MAX_PIXELS, "max_new_tokens": MAX_NEW_TOKENS, "sampling": "greedy"}
    base = {**protocol, "gpu": gpu, "packages": packages, "source_sha": source,
            "code_revision": revision, "protocol_id": fingerprint(protocol)}
    configured_workers = worker_pythons or {}
    worker_package_cache = {}

    def _resolve_worker(spec):
        env_name = spec.get("worker_env")
        if not env_name:
            return Path(sys.executable), base["packages"]
        python = configured_workers.get(env_name)
        if python is None:
            raise ValueError(
                f"{spec['id']} requires isolated worker environment {env_name!r}; "
                "pass worker_pythons with its prepared interpreter."
            )
        python_path = Path(python)
        if env_name not in worker_package_cache:
            worker_package_cache[env_name] = verify_worker_packages(
                inspect_worker_packages(python_path, env_name), env_name
            )
        return python_path, worker_package_cache[env_name]

    results.mkdir(parents=True, exist_ok=True)
    with FileLock(str(results / ".phase1.lock"), timeout=0):
        ledger = results / "compute_sessions.json"
        sessions = json.loads(ledger.read_text(encoding="utf-8")) if ledger.exists() else []
        recorded = sum(row["estimated_cu"] for row in sessions)
        available = budget_cu - prior_cu - recorded
        if rate_cu_per_hour is None:
            print("CU rate omitted. This session has no CU-based stop estimate.")
        parquet = prepare_split(media, split)
        rows = read_rows(parquet, split, media)
        samples = select_samples(rows, stage)
        ids = [row["id"] for row in samples]
        existing = rebuild_leaderboard(results)
        if stage == "devtest" and models is None and not overrides and not export_tag:
            complete = {row["model_id"] for row in existing
                        if row["stage"] == "devtest" and row["status"] == "complete"
                        and (results / row["prediction_path"]).is_file()
                        and row["protocol_id"] == base["protocol_id"]}
            for spec in specs:
                if spec["id"] in complete:
                    print(f"{spec['id']}: complete devtest export already exists on Drive")
            specs = [spec for spec in specs if spec["id"] not in complete]
        if stage == "devtest" and require_smoke:
            missing_smoke = []
            for spec in specs:
                _, spec_packages = _resolve_worker(spec)
                spec_base = base if spec_packages is base["packages"] else {**base, "packages": spec_packages}
                smoke_identity = resume_identity(results, {**spec_base, "split": "dev", "model": spec})
                if not _has_matching_smoke(existing, fingerprint(smoke_identity), base["protocol_id"]):
                    missing_smoke.append(spec["id"])
            if missing_smoke:
                raise ValueError(
                    "Devtest requires complete matching-protocol smoke evidence for: "
                    + ", ".join(missing_smoke)
                    + ". Run STAGE='smoke' first or restrict MODELS to smoke-verified models."
                )
        if stage == "full-dev":
            scores = {row["run_id"]: row["bert_score_f1"] for row in existing
                      if row["stage"] == "screening" and row["status"] == "complete"}
            ranked = []
            for spec in specs:
                _, spec_packages = _resolve_worker(spec)
                spec_base = base if spec_packages is base["packages"] else {**base, "packages": spec_packages}
                ranked.append((scores.get(fingerprint(resume_identity(
                    results, {**spec_base, "split": "dev", "model": spec}))), spec))
            for score, spec in ranked:
                if score is None:
                    print(f"{spec['id']}: complete screening for this configuration before full-dev")
            specs = [spec for _, spec in sorted((pair for pair in ranked if pair[0] is not None),
                                                key=lambda pair: pair[0], reverse=True)]
        summaries = []
        elapsed_accounted = 0.0
        try:
            for spec in specs:
                worker_python, spec_packages = _resolve_worker(spec)
                spec_base = base if spec_packages is base["packages"] else {**base, "packages": spec_packages}
                elapsed = time.monotonic() - phase_start
                cu_elapsed = (rate_cu_per_hour or 0) * elapsed / 3600
                summaries.append(_run_one(
                    results=results, base=spec_base, spec=spec, stage=stage, ids=ids, samples=samples,
                    rows=rows, media=media, parquet=parquet, existing=existing, official=official,
                    scorer_python=scorer_python, download=download, rate=rate_cu_per_hour,
                    remaining_cu=available - cu_elapsed, explicit_precision=spec["id"] in overrides,
                    tag=export_tag, worker_python=worker_python,
                    require_full_coverage=require_smoke))
                elapsed_accounted = _record_session(ledger, sessions, stage, gpu, phase_start,
                                                    elapsed_accounted, rate_cu_per_hour)
                rebuild_leaderboard(results)
        finally:
            _record_session(ledger, sessions, stage, gpu, phase_start, elapsed_accounted,
                            rate_cu_per_hour)
        return summaries


def _record_session(path, sessions, stage, gpu, start, accounted, rate):
    elapsed = time.monotonic() - start
    if rate:
        delta = elapsed - accounted
        sessions.append({"stage": stage, "gpu": gpu["gpu"], "ended_unix": time.time(),
                         "seconds": delta, "cu_per_hour": rate, "estimated_cu": rate * delta / 3600})
        atomic_json(path, sessions)
    return elapsed
