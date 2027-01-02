"""Offline synthetic tests for Dev-only paired config, manifest, worker, resume, zip, and notebook."""

from __future__ import annotations

import ast
import json
import zipfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from src.data_loader import PROMPT, SEED, select_samples
from src.dev_pair_manifest import (
    DEFAULT_DEV_PAIR_CONFIG,
    DEV_IDS_LF_SHA256,
    DEV_PAIR_MAX_NEW_TOKENS,
    DEV_PARQUET_SHA256,
    EXPECTED_DEV_PAIR_CONFIG_SHA256,
    EXPECTED_PROMPT_SHA256,
    PROMPT_SHA256,
    REPO_ROOT,
    DataIntegrityError,
    LeakageError,
    ManifestDriftError,
    SplitBoundaryError,
    assert_dev_only_split,
    assert_dev_only_stage,
    compute_source_code_sha256,
    load_dev_pair_config,
    order_dev_samples,
    project_inference_rows,
    resolve_dev_layout,
    select_dev_stage,
    sha256_file,
    sha256_ids_lf,
    validate_inference_samples_no_leakage,
    verify_dev_parquet,
)
from src.dev_pair_runner import (
    DEFAULT_SOURCE_ZIP_NAME,
    OptInRequiredError,
    package_local_source_zip,
    run_dev_pair,
    unpack_local_source_zip,
)
from src.dev_pair_worker import load_checkpoint_journal, run_worker_request


def _make_synthetic_dev_dataset(
    root: Path,
    *,
    count: int = 1000,
    layout: str = "repo",
) -> tuple[Path, str, str]:
    images_dir = root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    img_rel = "images/synth_0000.png"
    Image.new("RGB", (16, 16), color=(120, 140, 160)).save(root / img_rel)

    ids = [f"synth_dev_{i:04d}" for i in range(count)]
    table = pa.table(
        {
            "id": pa.array(ids, type=pa.string()),
            "image": pa.array([img_rel] * count, type=pa.string()),
            "question": pa.array([f"Synthetic question {i}?" for i in range(count)], type=pa.string()),
            "answer": pa.array([f"Synthetic reference answer {i}." for i in range(count)], type=pa.string()),
        }
    )
    if layout == "repo":
        parquet = root / "rows" / "qa_mena_dev_en.parquet"
    elif layout == "colab":
        parquet = root / "qa" / "mena" / "dev_en.parquet"
    else:
        raise ValueError(layout)
    parquet.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, parquet)
    return parquet, sha256_file(parquet), sha256_ids_lf(ids)


class _FakeOOMError(RuntimeError):
    pass


def _make_fake_backend(
    *,
    call_log: list[dict],
    fail_plan: dict[tuple[str, str], list[Exception]] | None = None,
    empty_plan: dict[tuple[str, str], list[bool]] | None = None,
    empty_for_ids: set[str] | None = None,
    gpu_device_name: str = "NVIDIA L4",
    gpu_total_gib: float = 22.5,
) -> dict:
    fail_plan = fail_plan or {}
    empty_plan = empty_plan or {}
    empty_for_ids = empty_for_ids or set()
    sync_calls = {"count": 0}
    reset_calls = {"count": 0}
    current_peak = {"alloc": 0.0, "res": 0.0}

    def ensure_single_gpu():
        return {"gpu_device_name": gpu_device_name, "gpu_total_gib": gpu_total_gib}

    def set_seed(val: int):
        assert val == SEED == 42

    def sync_device():
        sync_calls["count"] += 1

    def reset_peak():
        reset_calls["count"] += 1
        current_peak["alloc"] = 0.0
        current_peak["res"] = 0.0

    def peak_memory_gib():
        return current_peak["alloc"], current_peak["res"]

    def empty_cache():
        return None

    def load_model(spec):
        current_peak["alloc"] = 10.5
        current_peak["res"] = 12.0
        return {"model_id": spec["id"]}, {"processor": True}, {"compute_dtype": spec["dtype"], "quantized_layers": 64}

    def load_image_fn(path: Path):
        assert path.is_file()
        return Image.new("RGB", (8, 8))

    def generate(model, processor, spec, image, question, instruction, max_new_tokens):
        assert instruction == PROMPT
        assert max_new_tokens == DEV_PAIR_MAX_NEW_TOKENS == 128
        assert "Synthetic reference answer" not in question
        idx_num = int(question.split()[-1].rstrip("?"))
        current_peak["alloc"] = round(11.0 + (idx_num % 5) * 0.25, 4)
        current_peak["res"] = round(13.0 + (idx_num % 5) * 0.25, 4)
        call_log.append(
            {
                "model_id": spec["id"],
                "dtype": spec["dtype"],
                "precision": spec["precision"],
                "question": question,
                "sync_calls": sync_calls["count"],
                "reset_calls": reset_calls["count"],
            }
        )
        key_id = f"synth_dev_{idx_num:04d}"
        queue = fail_plan.get((spec["id"], key_id))
        if queue:
            exc = queue.pop(0)
            raise exc
        equeue = empty_plan.get((spec["id"], key_id))
        if equeue and equeue.pop(0):
            return "   "
        if key_id in empty_for_ids:
            return ""
        return f"Predicted answer by {spec['slug']} for {key_id}"

    return {
        "ensure_single_gpu": ensure_single_gpu,
        "set_seed": set_seed,
        "sync_device": sync_device,
        "reset_peak": reset_peak,
        "peak_memory_gib": peak_memory_gib,
        "empty_cache": empty_cache,
        "load_model": load_model,
        "generate": generate,
        "load_image": load_image_fn,
        "oom_error_type": _FakeOOMError,
    }


def test_config_pins_and_drift_rejection(tmp_path):
    cfg, cfg_sha = load_dev_pair_config(DEFAULT_DEV_PAIR_CONFIG, repo_root=REPO_ROOT)
    assert cfg["split"] == "dev"
    assert cfg["gpu"] == "L4"
    assert cfg["compute_dtype"] == "bf16"
    assert cfg["precision"] == "nf4"
    assert cfg["max_new_tokens"] == 128
    assert cfg["seed"] == 42
    assert PROMPT_SHA256 == EXPECTED_PROMPT_SHA256 == "20f0848494c73dfed871c89aff360da94d1d60136824254b51065281e8354c0e"
    assert cfg["prompt_sha256"] == EXPECTED_PROMPT_SHA256
    assert cfg["stages"] == {"smoke": 20, "full-dev": 1000}
    assert "screening" not in cfg["stages"]
    assert len(cfg_sha) == 64
    assert [m["id"] for m in cfg["models"]] == [
        "Qwen/Qwen3-VL-4B-Instruct",
        "Qwen/Qwen3-VL-8B-Instruct",
    ]
    assert cfg["models"][0]["revision"] == "ebb281ec70b05090aa6165b016eac8ec08e71b17"
    assert cfg["models"][1]["revision"] == "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
    assert cfg["models"][1]["family"] == "qwen"
    assert cfg["models"][1]["parameter_billions"] == 8.767
    assert all(m["source_config"] == "configs/t4.yaml" for m in cfg["models"])
    assert cfg_sha == EXPECTED_DEV_PAIR_CONFIG_SHA256
    raw_cfg_text = DEFAULT_DEV_PAIR_CONFIG.read_text(encoding="utf-8")
    assert "configs/l4.yaml" not in raw_cfg_text
    assert "27B" not in raw_cfg_text

    bad_cfg = tmp_path / "bad_dev_pair.yaml"
    bad_text = raw_cfg_text.replace(
        "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
        "0" * 40,
    )
    bad_cfg.write_text(bad_text, encoding="utf-8")
    with pytest.raises(ManifestDriftError, match="revision"):
        load_dev_pair_config(bad_cfg, repo_root=REPO_ROOT)


def test_dev_only_layouts_hashes_and_forbidden_splits(tmp_path):
    repo_root = tmp_path / "repo_data"
    p_repo, sha_repo, ids_sha_repo = _make_synthetic_dev_dataset(repo_root, count=30, layout="repo")
    resolved_repo, _ = resolve_dev_layout(repo_root)
    assert resolved_repo == p_repo
    info = verify_dev_parquet(
        p_repo,
        expected_parquet_sha256=sha_repo,
        expected_ids_lf_sha256=ids_sha_repo,
        expected_row_count=30,
    )
    assert info["row_count"] == 30

    colab_root = tmp_path / "colab_data"
    p_colab, sha_colab, ids_sha_colab = _make_synthetic_dev_dataset(colab_root, count=30, layout="colab")
    resolved_colab, _ = resolve_dev_layout(colab_root)
    assert resolved_colab == p_colab
    verify_dev_parquet(
        p_colab,
        expected_parquet_sha256=sha_colab,
        expected_ids_lf_sha256=ids_sha_colab,
        expected_row_count=30,
    )

    with pytest.raises(DataIntegrityError, match="SHA-256"):
        verify_dev_parquet(
            p_repo,
            expected_parquet_sha256="a" * 64,
            expected_ids_lf_sha256=ids_sha_repo,
            expected_row_count=30,
        )

    for forbidden in ("devtest", "train", "test"):
        with pytest.raises(SplitBoundaryError):
            assert_dev_only_split(forbidden)
    for bad_stage in ("screening", "devtest", "train"):
        with pytest.raises(SplitBoundaryError):
            assert_dev_only_stage(bad_stage)
    with pytest.raises(SplitBoundaryError):
        resolve_dev_layout(repo_root, parquet_override=tmp_path / "qa_mena_devtest_en.parquet")
    with pytest.raises(SplitBoundaryError):
        resolve_dev_layout(repo_root, parquet_override=tmp_path / "qa_mena_train_en.parquet")

    real_dev = REPO_ROOT / "data" / "mmcqa" / "rows" / "qa_mena_dev_en.parquet"
    if real_dev.is_file():
        real_info = verify_dev_parquet(
            real_dev,
            expected_parquet_sha256=DEV_PARQUET_SHA256,
            expected_ids_lf_sha256=DEV_IDS_LF_SHA256,
            expected_row_count=1000,
        )
        assert real_info["row_count"] == 1000
        assert real_info["parquet_sha256"] == DEV_PARQUET_SHA256
        assert real_info["parquet_ids_lf_sha256"] == DEV_IDS_LF_SHA256


def test_nested_order_matches_baseline_and_no_leakage(tmp_path):
    parquet, fsha, isha = _make_synthetic_dev_dataset(tmp_path, count=1000, layout="repo")
    projected, _ = project_inference_rows(
        parquet,
        tmp_path,
        expected_parquet_sha256=fsha,
        expected_ids_lf_sha256=isha,
        expected_row_count=1000,
    )
    assert len(projected) == 1000
    assert all(set(row.keys()) == {"id", "image", "question"} for row in projected)
    assert all("answer" not in row for row in projected)

    smoke = select_dev_stage(projected, "smoke")
    full = select_dev_stage(projected, "full-dev")
    assert len(smoke) == 20
    assert len(full) == 1000
    assert smoke == full[:20]
    assert smoke == select_samples(projected, "smoke")
    assert full == select_samples(projected, "full-dev")
    assert order_dev_samples(list(reversed(projected))) == full

    with pytest.raises(LeakageError, match="boundary violation"):
        validate_inference_samples_no_leakage([{**projected[0], "answer": "gold"}])
    with pytest.raises(LeakageError, match="boundary violation"):
        validate_inference_samples_no_leakage([{**projected[0], "other_model_pred": "foo"}])


def test_smoke_then_full_reuses_20_checkpoints_and_shared_cache_only_980_new_calls(tmp_path):
    data_root = tmp_path / "data"
    out_dir = tmp_path / "out"
    _, fsha, isha = _make_synthetic_dev_dataset(data_root, count=1000, layout="repo")

    with pytest.raises(OptInRequiredError):
        run_dev_pair(
            data_root=data_root,
            output_dir=out_dir,
            require_opt_in=True,
            allow_live_run=False,
            expected_parquet_sha256=fsha,
            expected_ids_lf_sha256=isha,
            expected_row_count=1000,
        )

    with pytest.raises(SplitBoundaryError):
        run_dev_pair(
            data_root=data_root,
            output_dir=out_dir,
            mode="screening",
            require_opt_in=True,
            allow_live_run=True,
            expected_parquet_sha256=fsha,
            expected_ids_lf_sha256=isha,
            expected_row_count=1000,
        )

    call_log: list[dict] = []
    backend = _make_fake_backend(call_log=call_log)
    worker_invocations: list[tuple[str, str, str]] = []

    def fake_executor(req_path: Path, _python: Path) -> int:
        req = json.loads(req_path.read_text(encoding="utf-8"))
        assert all(set(s.keys()) == {"id", "image", "question"} for s in req["samples"])
        worker_invocations.append((req["model_manifest"]["model"]["id"], req["stage"], req["hf_hub_cache"]))
        evidence = run_worker_request(req, runtime_backend=backend)
        return 0 if evidence["status"] == "complete" else 1

    summary = run_dev_pair(
        data_root=data_root,
        output_dir=out_dir,
        mode="smoke_then_full",
        require_opt_in=True,
        allow_live_run=True,
        worker_executor=fake_executor,
        expected_parquet_sha256=fsha,
        expected_ids_lf_sha256=isha,
        expected_row_count=1000,
    )

    assert summary["status"] == "complete"
    assert [(m, s) for m, s, _ in worker_invocations] == [
        ("Qwen/Qwen3-VL-4B-Instruct", "smoke"),
        ("Qwen/Qwen3-VL-4B-Instruct", "full-dev"),
        ("Qwen/Qwen3-VL-8B-Instruct", "smoke"),
        ("Qwen/Qwen3-VL-8B-Instruct", "full-dev"),
    ]
    # Single runtime cache per model shared across smoke and full-dev (no repeat downloads)
    assert worker_invocations[0][2] == worker_invocations[1][2]
    assert worker_invocations[2][2] == worker_invocations[3][2]
    assert worker_invocations[0][2] != worker_invocations[2][2]
    assert len(call_log) == 2000

    for model_entry in summary["models"]:
        smoke_s = model_entry["stages"]["smoke"]
        full_s = model_entry["stages"]["full-dev"]
        assert smoke_s["status"] == "complete"
        assert smoke_s["completed"] == 20
        assert smoke_s["reused_checkpoint_count"] == 0
        assert smoke_s["new_calls_this_run"] == 20
        assert smoke_s["gpu_device_name"] == "NVIDIA L4"

        assert full_s["status"] == "complete"
        assert full_s["completed"] == 1000
        assert full_s["reused_checkpoint_count"] == 20
        assert full_s["new_calls_this_run"] == 980
        assert full_s["load_peak_allocated_gib"] == 10.5
        assert full_s["max_sample_peak_allocated_gib"] == 12.0
        assert full_s["peak_allocated_gib"] == 12.0
        assert full_s["peak_reserved_gib"] == 14.0
        assert full_s["source_code_sha256"] == compute_source_code_sha256(REPO_ROOT)

        journal_path = out_dir / "runs" / model_entry["model_slug"] / "predictions.jsonl"
        first_rec = json.loads(journal_path.read_text(encoding="utf-8").splitlines()[0])
        assert first_rec["status"] == "ok"
        assert first_rec["sample_peak_allocated_gib"] >= 11.0
        assert first_rec["sample_peak_reserved_gib"] >= 13.0

        pred_file = out_dir / full_s["prediction_path"]
        rows = json.loads(pred_file.read_text(encoding="utf-8"))
        assert len(rows) == 1000
        assert len({r["id"] for r in rows}) == 1000

    assert call_log[-1]["reset_calls"] >= 2000

    calls_before_rerun = len(call_log)
    rerun = run_dev_pair(
        data_root=data_root,
        output_dir=out_dir,
        mode="smoke_then_full",
        require_opt_in=True,
        allow_live_run=True,
        worker_executor=fake_executor,
        expected_parquet_sha256=fsha,
        expected_ids_lf_sha256=isha,
        expected_row_count=1000,
    )
    assert rerun["status"] == "complete"
    assert len(call_log) == calls_before_rerun


def test_blank_smoke_answer_not_persisted_preserves_19_coverage_095_and_retries_only_failed_id(tmp_path):
    """Regression: blank smoke answer must NOT persist as a success; keep 19/20 coverage=0.95 & empty_answer_count=1."""
    data_root = tmp_path / "data"
    out_dir = tmp_path / "out"
    parquet, fsha, isha = _make_synthetic_dev_dataset(data_root, count=40, layout="repo")
    projected, _ = project_inference_rows(
        parquet,
        data_root,
        expected_parquet_sha256=fsha,
        expected_ids_lf_sha256=isha,
        expected_row_count=40,
    )
    smoke_ids = [r["id"] for r in order_dev_samples(projected)[:20]]
    blank_id = smoke_ids[7]

    call_log: list[dict] = []
    # Returns blank on initial attempt + in-run retry (2 blank attempts)
    backend = _make_fake_backend(
        call_log=call_log,
        empty_plan={("Qwen/Qwen3-VL-4B-Instruct", blank_id): [True, True]},
    )
    launched: list[tuple[str, str]] = []

    def fake_executor(req_path: Path, _py: Path) -> int:
        req = json.loads(req_path.read_text(encoding="utf-8"))
        launched.append((req["model_manifest"]["model"]["id"], req["stage"]))
        ev = run_worker_request(req, runtime_backend=backend)
        return 0 if ev["status"] == "complete" else 1

    res = run_dev_pair(
        data_root=data_root,
        output_dir=out_dir,
        mode="smoke_then_full",
        models=["Qwen/Qwen3-VL-4B-Instruct"],
        require_opt_in=True,
        allow_live_run=True,
        max_sample_retries=1,
        worker_executor=fake_executor,
        expected_parquet_sha256=fsha,
        expected_ids_lf_sha256=isha,
        expected_row_count=40,
        smoke_count_override=20,
    )
    assert res["status"] == "failed"
    assert launched == [("Qwen/Qwen3-VL-4B-Instruct", "smoke")]
    smoke_s = res["models"][0]["stages"]["smoke"]
    full_s = res["models"][0]["stages"]["full-dev"]
    assert smoke_s["status"] == "smoke_blank_answer"
    assert smoke_s["completed"] == 19
    assert smoke_s["coverage"] == pytest.approx(0.95)
    assert smoke_s["empty_answer_count"] == 1
    assert full_s["status"] == "blocked_by_smoke_failure"

    # Journal holds ONLY the 19 valid non-blank successes (blank_id NOT persisted!)
    journal_path = out_dir / "runs" / "Qwen3-VL-4B-Instruct" / "predictions.jsonl"
    saved_ids = [json.loads(ln)["id"] for ln in journal_path.read_text(encoding="utf-8").splitlines()]
    assert len(saved_ids) == 19
    assert blank_id not in saved_ids

    # On resume (now returning non-blank for blank_id): reuses 19 successes, makes ONLY 1 new smoke call, then 20 full-dev calls!
    resumed = run_dev_pair(
        data_root=data_root,
        output_dir=out_dir,
        mode="smoke_then_full",
        models=["Qwen/Qwen3-VL-4B-Instruct"],
        require_opt_in=True,
        allow_live_run=True,
        max_sample_retries=1,
        worker_executor=fake_executor,
        expected_parquet_sha256=fsha,
        expected_ids_lf_sha256=isha,
        expected_row_count=40,
        smoke_count_override=20,
    )
    assert resumed["status"] == "complete"
    assert resumed["models"][0]["stages"]["smoke"]["reused_checkpoint_count"] == 19
    assert resumed["models"][0]["stages"]["smoke"]["new_calls_this_run"] == 1
    assert resumed["models"][0]["stages"]["full-dev"]["reused_checkpoint_count"] == 20
    assert resumed["models"][0]["stages"]["full-dev"]["new_calls_this_run"] == 20


def test_legacy_blank_smoke_checkpoint_repaired_resumes_19_only(tmp_path):
    """Regression: legacy blank smoke record already in predictions.jsonl is pruned, reusing 19 valid rows only."""
    data_root = tmp_path / "data"
    out_dir = tmp_path / "out"
    parquet, fsha, isha = _make_synthetic_dev_dataset(data_root, count=30, layout="repo")
    projected, _ = project_inference_rows(
        parquet,
        data_root,
        expected_parquet_sha256=fsha,
        expected_ids_lf_sha256=isha,
        expected_row_count=30,
    )
    smoke_ids = [r["id"] for r in order_dev_samples(projected)[:20]]
    legacy_blank_id = smoke_ids[3]

    call_log: list[dict] = []
    backend = _make_fake_backend(call_log=call_log)

    def fake_executor(req_path: Path, _py: Path) -> int:
        req = json.loads(req_path.read_text(encoding="utf-8"))
        ev = run_worker_request(req, runtime_backend=backend)
        return 0 if ev["status"] == "complete" else 1

    # First run smoke cleanly so manifest + 20 checkpoints exist, then corrupt 1 checkpoint to legacy blank.
    first = run_dev_pair(
        data_root=data_root,
        output_dir=out_dir,
        mode="smoke",
        models=["Qwen/Qwen3-VL-4B-Instruct"],
        require_opt_in=True,
        allow_live_run=True,
        worker_executor=fake_executor,
        expected_parquet_sha256=fsha,
        expected_ids_lf_sha256=isha,
        expected_row_count=30,
        smoke_count_override=20,
    )
    assert first["status"] == "complete"
    journal_path = out_dir / "runs" / "Qwen3-VL-4B-Instruct" / "predictions.jsonl"
    recs = [json.loads(ln) for ln in journal_path.read_text(encoding="utf-8").splitlines()]
    for r in recs:
        if r["id"] == legacy_blank_id:
            r["answer"] = ""
    journal_path.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    # Remove exported smoke prediction to simulate interrupted legacy smoke before export.
    (out_dir / first["models"][0]["stages"]["smoke"]["prediction_path"]).unlink()
    (out_dir / first["models"][0]["stages"]["smoke"]["prediction_manifest_path"]).unlink()

    calls_before = len(call_log)
    resumed = run_dev_pair(
        data_root=data_root,
        output_dir=out_dir,
        mode="smoke",
        models=["Qwen/Qwen3-VL-4B-Instruct"],
        require_opt_in=True,
        allow_live_run=True,
        worker_executor=fake_executor,
        expected_parquet_sha256=fsha,
        expected_ids_lf_sha256=isha,
        expected_row_count=30,
        smoke_count_override=20,
    )
    assert resumed["status"] == "complete"
    s = resumed["models"][0]["stages"]["smoke"]
    assert s["reused_checkpoint_count"] == 19
    assert s["legacy_blank_pruned_count"] == 1
    assert s["new_calls_this_run"] == 1
    assert len(call_log) - calls_before == 1
    repaired_recs = [json.loads(ln) for ln in journal_path.read_text(encoding="utf-8").splitlines()]
    assert len(repaired_recs) == 20 and len({r["id"] for r in repaired_recs}) == 20
    assert all(r["answer"].strip() for r in repaired_recs)


def test_smoke_error_recovered_on_retry_blocks_auto_full(tmp_path):
    """Regression: ANY smoke error — even if recovered on in-run retry — MUST NOT auto-promote to full-dev."""
    data_root = tmp_path / "data"
    out_dir = tmp_path / "out"
    parquet, fsha, isha = _make_synthetic_dev_dataset(data_root, count=30, layout="repo")
    projected, _ = project_inference_rows(
        parquet,
        data_root,
        expected_parquet_sha256=fsha,
        expected_ids_lf_sha256=isha,
        expected_row_count=30,
    )
    flaky_id = order_dev_samples(projected)[2]["id"]

    call_log: list[dict] = []
    # Fails ONCE on attempt 1, succeeds on attempt 2 (in-run retry)
    backend = _make_fake_backend(
        call_log=call_log,
        fail_plan={("Qwen/Qwen3-VL-4B-Instruct", flaky_id): [RuntimeError("transient smoke error")]},
    )
    launched: list[str] = []

    def fake_executor(req_path: Path, _py: Path) -> int:
        req = json.loads(req_path.read_text(encoding="utf-8"))
        launched.append(req["stage"])
        ev = run_worker_request(req, runtime_backend=backend)
        return 0 if ev["status"] == "complete" else 1

    res = run_dev_pair(
        data_root=data_root,
        output_dir=out_dir,
        mode="smoke_then_full",
        models=["Qwen/Qwen3-VL-4B-Instruct"],
        require_opt_in=True,
        allow_live_run=True,
        max_sample_retries=1,
        worker_executor=fake_executor,
        expected_parquet_sha256=fsha,
        expected_ids_lf_sha256=isha,
        expected_row_count=30,
        smoke_count_override=5,
    )
    assert res["status"] == "failed"
    assert launched == ["smoke"]  # full-dev was NOT auto-launched!
    assert res["models"][0]["stages"]["smoke"]["completed"] == 5
    assert res["models"][0]["stages"]["smoke"]["retry_attempts_this_run"] == 1
    assert res["models"][0]["stages"]["smoke"]["status"] == "smoke_recovered_requires_review"
    assert res["models"][0]["stages"]["full-dev"]["status"] == "blocked_by_smoke_failure"

    # Explicit clean re-run after review reuses all 5 valid smoke checkpoints (0 errors) and completes full-dev!
    clean_rerun = run_dev_pair(
        data_root=data_root,
        output_dir=out_dir,
        mode="smoke_then_full",
        models=["Qwen/Qwen3-VL-4B-Instruct"],
        require_opt_in=True,
        allow_live_run=True,
        max_sample_retries=1,
        worker_executor=fake_executor,
        expected_parquet_sha256=fsha,
        expected_ids_lf_sha256=isha,
        expected_row_count=30,
        smoke_count_override=5,
    )
    assert clean_rerun["status"] == "complete"
    assert clean_rerun["models"][0]["stages"]["smoke"]["reused_checkpoint_count"] == 5
    assert clean_rerun["models"][0]["stages"]["smoke"]["new_calls_this_run"] == 0
    assert clean_rerun["models"][0]["stages"]["full-dev"]["reused_checkpoint_count"] == 5
    assert clean_rerun["models"][0]["stages"]["full-dev"]["new_calls_this_run"] == 25


def test_non_l4_gpu_rejected(tmp_path):
    data_root = tmp_path / "data"
    out_dir = tmp_path / "out"
    _, fsha, isha = _make_synthetic_dev_dataset(data_root, count=10, layout="repo")

    call_log: list[dict] = []
    t4_backend = _make_fake_backend(call_log=call_log, gpu_device_name="Tesla T4", gpu_total_gib=15.0)

    def fake_executor(req_path: Path, _py: Path) -> int:
        req = json.loads(req_path.read_text(encoding="utf-8"))
        ev = run_worker_request(req, runtime_backend=t4_backend)
        return 0 if ev["status"] == "complete" else 1

    res = run_dev_pair(
        data_root=data_root,
        output_dir=out_dir,
        mode="smoke_then_full",
        models=["Qwen/Qwen3-VL-4B-Instruct"],
        require_opt_in=True,
        allow_live_run=True,
        worker_executor=fake_executor,
        expected_parquet_sha256=fsha,
        expected_ids_lf_sha256=isha,
        expected_row_count=10,
        smoke_count_override=3,
    )
    assert res["status"] == "failed"
    assert res["models"][0]["stages"]["smoke"]["status"] == "failed"
    assert "L4" in res["models"][0]["stages"]["smoke"]["error"]
    assert res["models"][0]["stages"]["full-dev"]["status"] == "blocked_by_smoke_failure"
    assert len(call_log) == 0


def test_torn_tail_duplicate_and_drift_rejection(tmp_path):
    journal = tmp_path / "predictions.jsonl"
    sha = "a" * 64
    valid_rec = {
        "id": "id_1",
        "answer": "ok",
        "latency_ms": 12.5,
        "attempt": 1,
        "model_manifest_sha256": sha,
        "model_id": "Qwen/Qwen3-VL-4B-Instruct",
        "model_revision": "ebb281ec70b05090aa6165b016eac8ec08e71b17",
        "timestamp_utc": "2027-01-01T00:00:00Z",
    }
    good_bytes = (json.dumps(valid_rec) + "\n").encode("utf-8")

    journal.write_bytes(good_bytes + b'{"id": "id_2", "answer": "partial')
    loaded = load_checkpoint_journal(
        journal,
        valid_ids={"id_1", "id_2"},
        expected_model_manifest_sha256=sha,
        expected_model_id=valid_rec["model_id"],
        expected_model_revision=valid_rec["model_revision"],
    )
    assert list(loaded.keys()) == ["id_1"]
    assert journal.read_bytes() == good_bytes

    journal.write_bytes(good_bytes * 2)
    with pytest.raises(ManifestDriftError, match="duplicate"):
        load_checkpoint_journal(
            journal,
            valid_ids={"id_1", "id_2"},
            expected_model_manifest_sha256=sha,
            expected_model_id=valid_rec["model_id"],
            expected_model_revision=valid_rec["model_revision"],
        )

    journal.write_bytes(good_bytes)
    with pytest.raises(ManifestDriftError, match="model_manifest_sha256 drift"):
        load_checkpoint_journal(
            journal,
            valid_ids={"id_1", "id_2"},
            expected_model_manifest_sha256="b" * 64,
            expected_model_id=valid_rec["model_id"],
            expected_model_revision=valid_rec["model_revision"],
        )


def test_resume_after_failed_checkpoint_state_write_no_duplicate_generation(tmp_path, monkeypatch):
    import src.dev_pair_worker as worker_mod

    data_root = tmp_path / "data"
    out_dir = tmp_path / "out"
    _, fsha, isha = _make_synthetic_dev_dataset(data_root, count=10, layout="repo")

    call_log: list[dict] = []
    backend = _make_fake_backend(call_log=call_log)
    real_atomic_json = worker_mod.atomic_json
    failed_once = {"done": False}

    def flaky_atomic_json(path: Path, data):
        if path.name == "checkpoint_state.json" and not failed_once["done"]:
            failed_once["done"] = True
            raise OSError("Simulated transient checkpoint_state write failure")
        return real_atomic_json(path, data)

    monkeypatch.setattr(worker_mod, "atomic_json", flaky_atomic_json)

    def fake_executor(req_path: Path, _python: Path) -> int:
        req = json.loads(req_path.read_text(encoding="utf-8"))
        evidence = run_worker_request(req, runtime_backend=backend)
        return 0 if evidence["status"] == "complete" else 1

    res = run_dev_pair(
        data_root=data_root,
        output_dir=out_dir,
        mode="smoke",
        models=["Qwen/Qwen3-VL-4B-Instruct"],
        require_opt_in=True,
        allow_live_run=True,
        worker_executor=fake_executor,
        expected_parquet_sha256=fsha,
        expected_ids_lf_sha256=isha,
        expected_row_count=10,
        smoke_count_override=4,
    )
    assert len(call_log) == 4
    journal = out_dir / "runs" / "Qwen3-VL-4B-Instruct" / "predictions.jsonl"
    ids = [json.loads(ln)["id"] for ln in journal.read_text(encoding="utf-8").splitlines()]
    assert len(ids) == 4 and len(set(ids)) == 4
    # Because an error occurred during smoke, status requires review before auto-full.
    assert res["models"][0]["stages"]["smoke"]["status"] == "smoke_recovered_requires_review"


def test_interruption_after_final_append_resumes_zero_calls_and_valid_export(tmp_path, monkeypatch):
    """Regression (bbf9bb567): hard crash after final prediction append before final telemetry write.

    Observed L4 provenance is atomically persisted in telemetry_<stage>.json BEFORE the first
    prediction for both smoke and full-dev, so resuming after an abrupt interruption at the
    final append makes 0 new calls and produces valid exports with observed L4 provenance.
    """
    import src.dev_pair_worker as worker_mod

    data_root = tmp_path / "data"
    out_dir = tmp_path / "out"
    _, fsha, isha = _make_synthetic_dev_dataset(data_root, count=12, layout="repo")

    call_log: list[dict] = []
    backend = _make_fake_backend(call_log=call_log, gpu_device_name="NVIDIA L4", gpu_total_gib=22.5)
    real_atomic_json = worker_mod.atomic_json
    real_append_record = worker_mod.append_record

    class _SimulatedHardCrash(BaseException):
        """Simulates SIGKILL/disconnect immediately after final predictions.jsonl append."""

    crash_state = {"armed_stage": "smoke", "appends_in_stage": 0, "crash_at_append": 4, "crashed": False}

    def crashing_append(stream, record):
        real_append_record(stream, record)
        if crash_state["armed_stage"] is not None:
            crash_state["appends_in_stage"] += 1
            if crash_state["appends_in_stage"] == crash_state["crash_at_append"]:
                crash_state["crashed"] = True
                # Verify manifest-bound observed L4 telemetry was ALREADY persisted before this append!
                tel_path = out_dir / "runs" / "Qwen3-VL-4B-Instruct" / f"telemetry_{crash_state['armed_stage']}.json"
                assert tel_path.is_file()
                tel = json.loads(tel_path.read_text(encoding="utf-8"))
                assert tel["status"] == "in_progress"
                assert tel["gpu_device_name"] == "NVIDIA L4"
                raise _SimulatedHardCrash("Simulated SIGKILL immediately after final append")

    def skip_final_telemetry_on_crash(path: Path, data):
        if crash_state["crashed"] and path.name.startswith("telemetry_"):
            return
        return real_atomic_json(path, data)

    monkeypatch.setattr(worker_mod, "append_record", crashing_append)
    monkeypatch.setattr(worker_mod, "atomic_json", skip_final_telemetry_on_crash)

    def executor_catching_hard_crash(req_path: Path, _py: Path) -> int:
        req = json.loads(req_path.read_text(encoding="utf-8"))
        try:
            ev = run_worker_request(req, runtime_backend=backend)
            return 0 if ev["status"] == "complete" else 1
        except _SimulatedHardCrash:
            # Emulate SIGKILL exiting worker non-zero without running finally telemetry write.
            return 137

    # 1. Crash immediately after final (4th) smoke prediction append.
    first_smoke = run_dev_pair(
        data_root=data_root,
        output_dir=out_dir,
        mode="smoke_then_full",
        models=["Qwen/Qwen3-VL-4B-Instruct"],
        require_opt_in=True,
        allow_live_run=True,
        worker_executor=executor_catching_hard_crash,
        expected_parquet_sha256=fsha,
        expected_ids_lf_sha256=isha,
        expected_row_count=12,
        smoke_count_override=4,
    )
    assert first_smoke["status"] == "failed"
    assert len(call_log) == 4
    assert first_smoke["models"][0]["stages"]["smoke"]["status"] == "in_progress"
    assert first_smoke["models"][0]["stages"]["full-dev"]["status"] == "blocked_by_smoke_failure"

    # 2. Resume after smoke hard crash, and arm a SECOND hard crash right after final (8th new) full-dev append!
    crash_state.update(armed_stage="full-dev", appends_in_stage=0, crash_at_append=8, crashed=False)
    second_run = run_dev_pair(
        data_root=data_root,
        output_dir=out_dir,
        mode="smoke_then_full",
        models=["Qwen/Qwen3-VL-4B-Instruct"],
        require_opt_in=True,
        allow_live_run=True,
        worker_executor=executor_catching_hard_crash,
        expected_parquet_sha256=fsha,
        expected_ids_lf_sha256=isha,
        expected_row_count=12,
        smoke_count_override=4,
    )
    # Smoke resumed with ZERO new calls and exported cleanly with observed L4!
    assert second_run["models"][0]["stages"]["smoke"]["status"] == "complete"
    assert second_run["models"][0]["stages"]["smoke"]["reused_checkpoint_count"] == 4
    assert second_run["models"][0]["stages"]["smoke"]["new_calls_this_run"] == 0
    assert second_run["models"][0]["stages"]["smoke"]["gpu_device_name"] == "NVIDIA L4"
    # Full-dev ran the 8 remaining calls (total calls = 4 + 8 = 12) then crashed right after final append.
    assert second_run["status"] == "failed"
    assert len(call_log) == 12
    assert second_run["models"][0]["stages"]["full-dev"]["status"] == "in_progress"

    # 3. Resume after full-dev hard crash: ZERO new calls for both smoke and full-dev, valid export!
    crash_state.update(armed_stage=None, crashed=False)
    final_run = run_dev_pair(
        data_root=data_root,
        output_dir=out_dir,
        mode="smoke_then_full",
        models=["Qwen/Qwen3-VL-4B-Instruct"],
        require_opt_in=True,
        allow_live_run=True,
        worker_executor=executor_catching_hard_crash,
        expected_parquet_sha256=fsha,
        expected_ids_lf_sha256=isha,
        expected_row_count=12,
        smoke_count_override=4,
    )
    assert final_run["status"] == "complete"
    assert len(call_log) == 12  # ZERO new calls on resume!
    full_stage = final_run["models"][0]["stages"]["full-dev"]
    assert full_stage["status"] == "complete"
    assert full_stage["reused_checkpoint_count"] == 12
    assert full_stage["new_calls_this_run"] == 0
    assert full_stage["gpu_device_name"] == "NVIDIA L4"
    # Peak sample allocated/reserved maxima reconstructed from predictions.jsonl even with 0 new calls!
    assert full_stage["max_sample_peak_allocated_gib"] == 12.0
    assert full_stage["peak_allocated_gib"] == 12.0
    assert full_stage["peak_reserved_gib"] == 14.0
    export_man = json.loads((out_dir / full_stage["prediction_manifest_path"]).read_text(encoding="utf-8"))
    assert export_man["gpu_device_name"] == "NVIDIA L4"


def test_smoke_item20_retry_then_crash_blocks_full_on_first_resume_and_reconstructs_peaks(
    tmp_path, monkeypatch
):
    """Regression (6ec6eb5ee): smoke item 20 fails attempt 1, succeeds on retry, then crashes before terminal telemetry.

    Error evidence must be persisted durably BEFORE retry; first resume must make 0 new calls,
    reconstruct peak sample VRAM from predictions.jsonl, surface the recovered error, and BLOCK
    full-dev. A subsequent clean manual restart then promotes cleanly to full-dev.
    """
    import src.dev_pair_worker as worker_mod

    data_root = tmp_path / "data"
    out_dir = tmp_path / "out"
    parquet, fsha, isha = _make_synthetic_dev_dataset(data_root, count=30, layout="repo")
    projected, _ = project_inference_rows(
        parquet,
        data_root,
        expected_parquet_sha256=fsha,
        expected_ids_lf_sha256=isha,
        expected_row_count=30,
    )
    smoke_ids = [r["id"] for r in order_dev_samples(projected)[:20]]
    item_20_id = smoke_ids[19]

    call_log: list[dict] = []
    # Smoke item 20 fails ONCE on attempt 1, succeeds on attempt 2 (in-run retry)
    backend = _make_fake_backend(
        call_log=call_log,
        fail_plan={("Qwen/Qwen3-VL-4B-Instruct", item_20_id): [RuntimeError("item 20 transient fail")]},
    )

    real_atomic_json = worker_mod.atomic_json
    real_append_record = worker_mod.append_record
    tel_path = out_dir / "runs" / "Qwen3-VL-4B-Instruct" / "telemetry_smoke.json"

    class _SimulatedHardCrash(BaseException):
        pass

    crash_state = {"armed": True, "crashed": False, "saw_durable_error_before_retry": False}
    orig_generate = backend["generate"]

    def checking_generate(model, processor, spec, image, question, instruction, max_new_tokens):
        idx_num = int(question.split()[-1].rstrip("?"))
        if f"synth_dev_{idx_num:04d}" == item_20_id and tel_path.is_file():
            tel = json.loads(tel_path.read_text(encoding="utf-8"))
            if tel.get("had_smoke_error_this_run") and tel.get("smoke_error_events", 0) >= 1:
                crash_state["saw_durable_error_before_retry"] = True
        return orig_generate(model, processor, spec, image, question, instruction, max_new_tokens)

    backend["generate"] = checking_generate

    def crashing_append(stream, record):
        real_append_record(stream, record)
        if crash_state["armed"] and record.get("status") == "ok" and record["id"] == item_20_id:
            crash_state["crashed"] = True
            raise _SimulatedHardCrash("Simulated SIGKILL right after retried item 20 append")

    def skip_final_tel(path: Path, data):
        if crash_state["crashed"] and path.name == "telemetry_smoke.json":
            return
        return real_atomic_json(path, data)

    monkeypatch.setattr(worker_mod, "append_record", crashing_append)
    monkeypatch.setattr(worker_mod, "atomic_json", skip_final_tel)

    def exec_run(req_path: Path, _py: Path) -> int:
        req = json.loads(req_path.read_text(encoding="utf-8"))
        try:
            ev = run_worker_request(req, runtime_backend=backend)
            return 0 if ev["status"] == "complete" else 1
        except _SimulatedHardCrash:
            return 137

    # Run 1: item 20 fails attempt 1 -> error persisted BEFORE retry -> succeeds attempt 2 -> SIGKILL before finally!
    run1 = run_dev_pair(
        data_root=data_root,
        output_dir=out_dir,
        mode="smoke_then_full",
        models=["Qwen/Qwen3-VL-4B-Instruct"],
        require_opt_in=True,
        allow_live_run=True,
        max_sample_retries=1,
        worker_executor=exec_run,
        expected_parquet_sha256=fsha,
        expected_ids_lf_sha256=isha,
        expected_row_count=30,
        smoke_count_override=20,
    )
    assert crash_state["saw_durable_error_before_retry"] is True
    assert run1["status"] == "failed"
    assert run1["models"][0]["stages"]["full-dev"]["status"] == "blocked_by_smoke_failure"
    # Verify on-disk telemetry_smoke.json stayed in_progress with durable error marker
    mid_tel = json.loads(tel_path.read_text(encoding="utf-8"))
    assert mid_tel["status"] == "in_progress"
    assert mid_tel["had_smoke_error_this_run"] is True
    assert mid_tel["smoke_error_events"] >= 1

    # Resume 1 (first resume after crash): MUST make 0 new calls, reconstruct peaks, surface error, and BLOCK full-dev!
    crash_state.update(armed=False, crashed=False)
    calls_before_resume1 = len(call_log)
    resume1 = run_dev_pair(
        data_root=data_root,
        output_dir=out_dir,
        mode="smoke_then_full",
        models=["Qwen/Qwen3-VL-4B-Instruct"],
        require_opt_in=True,
        allow_live_run=True,
        max_sample_retries=1,
        worker_executor=exec_run,
        expected_parquet_sha256=fsha,
        expected_ids_lf_sha256=isha,
        expected_row_count=30,
        smoke_count_override=20,
    )
    assert len(call_log) == calls_before_resume1  # ZERO new calls!
    assert resume1["status"] == "failed"
    s1 = resume1["models"][0]["stages"]["smoke"]
    assert s1["completed"] == 20
    assert s1["reused_checkpoint_count"] == 20
    assert s1["new_calls_this_run"] == 0
    assert s1["had_smoke_error_this_run"] is True
    assert s1["smoke_error_events"] >= 1
    assert s1["status"] == "smoke_recovered_requires_review"
    assert s1["max_sample_peak_allocated_gib"] == 12.0
    assert s1["peak_allocated_gib"] == 12.0
    assert s1["peak_reserved_gib"] == 14.0
    assert resume1["models"][0]["stages"]["full-dev"]["status"] == "blocked_by_smoke_failure"

    # Resume 2 (clean manual restart after reviewing the surfaced error): 0 smoke calls + 10 full-dev calls -> complete!
    resume2 = run_dev_pair(
        data_root=data_root,
        output_dir=out_dir,
        mode="smoke_then_full",
        models=["Qwen/Qwen3-VL-4B-Instruct"],
        require_opt_in=True,
        allow_live_run=True,
        max_sample_retries=1,
        worker_executor=exec_run,
        expected_parquet_sha256=fsha,
        expected_ids_lf_sha256=isha,
        expected_row_count=30,
        smoke_count_override=20,
    )
    assert resume2["status"] == "complete"
    assert resume2["models"][0]["stages"]["smoke"]["new_calls_this_run"] == 0
    assert resume2["models"][0]["stages"]["full-dev"]["reused_checkpoint_count"] == 20
    assert resume2["models"][0]["stages"]["full-dev"]["new_calls_this_run"] == 10


def test_partial_smoke_retry_then_crash_blocks_full_on_first_resume(tmp_path, monkeypatch):
    """Regression (6ec6eb5ee): partial smoke crash (item 5 retried, crash at item 10) blocks full on first resume."""
    import src.dev_pair_worker as worker_mod

    data_root = tmp_path / "data"
    out_dir = tmp_path / "out"
    parquet, fsha, isha = _make_synthetic_dev_dataset(data_root, count=25, layout="repo")
    projected, _ = project_inference_rows(
        parquet,
        data_root,
        expected_parquet_sha256=fsha,
        expected_ids_lf_sha256=isha,
        expected_row_count=25,
    )
    smoke_ids = [r["id"] for r in order_dev_samples(projected)[:20]]
    item_5_id = smoke_ids[4]
    item_10_id = smoke_ids[9]

    call_log: list[dict] = []
    backend = _make_fake_backend(
        call_log=call_log,
        fail_plan={("Qwen/Qwen3-VL-4B-Instruct", item_5_id): [RuntimeError("item 5 transient fail")]},
    )

    real_atomic_json = worker_mod.atomic_json
    real_append_record = worker_mod.append_record

    class _SimulatedHardCrash(BaseException):
        pass

    crash_state = {"armed": True, "crashed": False}

    def crashing_append(stream, record):
        real_append_record(stream, record)
        if crash_state["armed"] and record.get("status") == "ok" and record["id"] == item_10_id:
            crash_state["crashed"] = True
            raise _SimulatedHardCrash("Simulated SIGKILL at smoke item 10")

    def skip_final_tel(path: Path, data):
        if crash_state["crashed"] and path.name == "telemetry_smoke.json":
            return
        return real_atomic_json(path, data)

    monkeypatch.setattr(worker_mod, "append_record", crashing_append)
    monkeypatch.setattr(worker_mod, "atomic_json", skip_final_tel)

    def exec_run(req_path: Path, _py: Path) -> int:
        req = json.loads(req_path.read_text(encoding="utf-8"))
        try:
            ev = run_worker_request(req, runtime_backend=backend)
            return 0 if ev["status"] == "complete" else 1
        except _SimulatedHardCrash:
            return 137

    # Run 1: item 5 fails & retries cleanly, crashes at item 10 before terminal telemetry
    run1 = run_dev_pair(
        data_root=data_root,
        output_dir=out_dir,
        mode="smoke_then_full",
        models=["Qwen/Qwen3-VL-4B-Instruct"],
        require_opt_in=True,
        allow_live_run=True,
        max_sample_retries=1,
        worker_executor=exec_run,
        expected_parquet_sha256=fsha,
        expected_ids_lf_sha256=isha,
        expected_row_count=25,
        smoke_count_override=20,
    )
    assert run1["status"] == "failed"
    assert run1["models"][0]["stages"]["smoke"]["completed"] == 10

    # Resume 1: finishes remaining 10 smoke items cleanly, STILL surfaces prior interrupted smoke error and BLOCKS full-dev!
    crash_state.update(armed=False, crashed=False)
    resume1 = run_dev_pair(
        data_root=data_root,
        output_dir=out_dir,
        mode="smoke_then_full",
        models=["Qwen/Qwen3-VL-4B-Instruct"],
        require_opt_in=True,
        allow_live_run=True,
        max_sample_retries=1,
        worker_executor=exec_run,
        expected_parquet_sha256=fsha,
        expected_ids_lf_sha256=isha,
        expected_row_count=25,
        smoke_count_override=20,
    )
    assert resume1["status"] == "failed"
    s1 = resume1["models"][0]["stages"]["smoke"]
    assert s1["reused_checkpoint_count"] == 10
    assert s1["new_calls_this_run"] == 10
    assert s1["completed"] == 20
    assert s1["had_smoke_error_this_run"] is True
    assert s1["status"] == "smoke_recovered_requires_review"
    assert resume1["models"][0]["stages"]["full-dev"]["status"] == "blocked_by_smoke_failure"

    # Resume 2 (clean manual restart after review): 0 smoke calls + 5 full-dev calls -> complete!
    resume2 = run_dev_pair(
        data_root=data_root,
        output_dir=out_dir,
        mode="smoke_then_full",
        models=["Qwen/Qwen3-VL-4B-Instruct"],
        require_opt_in=True,
        allow_live_run=True,
        max_sample_retries=1,
        worker_executor=exec_run,
        expected_parquet_sha256=fsha,
        expected_ids_lf_sha256=isha,
        expected_row_count=25,
        smoke_count_override=20,
    )
    assert resume2["status"] == "complete"
    assert resume2["models"][0]["stages"]["smoke"]["new_calls_this_run"] == 0
    assert resume2["models"][0]["stages"]["full-dev"]["reused_checkpoint_count"] == 20
    assert resume2["models"][0]["stages"]["full-dev"]["new_calls_this_run"] == 5


def test_repeated_interruption_before_summary_and_before_ack_still_blocks_full(tmp_path, monkeypatch):
    """Regression (d4cdc5f): repeated crashes before summary_smoke write AND before telemetry ack keep blocking full."""
    import src.dev_pair_runner as runner_mod
    import src.dev_pair_worker as worker_mod

    data_root = tmp_path / "data"
    out_dir = tmp_path / "out"
    parquet, fsha, isha = _make_synthetic_dev_dataset(data_root, count=26, layout="repo")
    projected, _ = project_inference_rows(
        parquet,
        data_root,
        expected_parquet_sha256=fsha,
        expected_ids_lf_sha256=isha,
        expected_row_count=26,
    )
    smoke_ids = [r["id"] for r in order_dev_samples(projected)[:20]]
    item_20_id = smoke_ids[19]

    call_log: list[dict] = []
    backend = _make_fake_backend(
        call_log=call_log,
        fail_plan={("Qwen/Qwen3-VL-4B-Instruct", item_20_id): [RuntimeError("item 20 transient fail")]},
    )

    real_worker_atomic = worker_mod.atomic_json
    real_runner_atomic = runner_mod.atomic_json
    real_append = worker_mod.append_record
    tel_path = out_dir / "runs" / "Qwen3-VL-4B-Instruct" / "telemetry_smoke.json"
    summary_smoke_path = out_dir / "runs" / "Qwen3-VL-4B-Instruct" / "summary_smoke.json"

    class _HardCrash(BaseException):
        pass

    state = {"mode": "crash_after_item20_append", "worker_crashed": False}

    def hooked_append(stream, record):
        real_append(stream, record)
        if state["mode"] == "crash_after_item20_append" and record.get("status") == "ok" and record["id"] == item_20_id:
            state["worker_crashed"] = True
            raise _HardCrash("Crash 1: right after retried item 20 append")

    def hooked_worker_atomic(path: Path, data):
        if state["worker_crashed"] and path.name == "telemetry_smoke.json":
            return
        return real_worker_atomic(path, data)

    def hooked_runner_atomic(path: Path, data):
        if state["mode"] == "crash_before_summary_smoke" and path.name == "summary_smoke.json":
            raise _HardCrash("Crash 2: runner killed after terminal telemetry before summary_smoke write")
        if state["mode"] == "crash_before_telemetry_ack" and path.name == "telemetry_smoke.json":
            raise _HardCrash("Crash 3: runner killed after summary_smoke write before telemetry ack")
        return real_runner_atomic(path, data)

    monkeypatch.setattr(worker_mod, "append_record", hooked_append)
    monkeypatch.setattr(worker_mod, "atomic_json", hooked_worker_atomic)
    monkeypatch.setattr(runner_mod, "atomic_json", hooked_runner_atomic)

    def exec_run(req_path: Path, _py: Path) -> int:
        req = json.loads(req_path.read_text(encoding="utf-8"))
        try:
            ev = run_worker_request(req, runtime_backend=backend)
            return 0 if ev["status"] == "complete" else 1
        except _HardCrash:
            return 137

    def invoke_pair():
        return run_dev_pair(
            data_root=data_root,
            output_dir=out_dir,
            mode="smoke_then_full",
            models=["Qwen/Qwen3-VL-4B-Instruct"],
            require_opt_in=True,
            allow_live_run=True,
            max_sample_retries=1,
            worker_executor=exec_run,
            expected_parquet_sha256=fsha,
            expected_ids_lf_sha256=isha,
            expected_row_count=26,
            smoke_count_override=20,
        )

    # Crash 1: item 20 fails attempt 1, succeeds on retry, SIGKILL before terminal telemetry.
    r1 = invoke_pair()
    assert r1["status"] == "failed"
    t1 = json.loads(tel_path.read_text(encoding="utf-8"))
    assert t1["status"] == "in_progress" and t1["unacknowledged_smoke_error"] is True

    # Crash 2: worker writes terminal telemetry (status=complete, unacknowledged_smoke_error=True),
    # then runner crashes BEFORE writing summary_smoke.json!
    calls_after_r1 = len(call_log)
    state.update(mode="crash_before_summary_smoke", worker_crashed=False)
    with pytest.raises(_HardCrash, match="Crash 2"):
        invoke_pair()
    assert len(call_log) == calls_after_r1  # 0 new calls
    t2 = json.loads(tel_path.read_text(encoding="utf-8"))
    assert t2["status"] == "complete" and t2["unacknowledged_smoke_error"] is True
    assert not (out_dir / "runs" / "Qwen3-VL-4B-Instruct" / "summary_full-dev.json").exists() or (
        json.loads((out_dir / "runs" / "Qwen3-VL-4B-Instruct" / "summary_full-dev.json").read_text(encoding="utf-8"))["status"]
        == "blocked_by_smoke_failure"
    )

    # Crash 3: repeated restart after Crash 2 writes summary_smoke.json (smoke_recovered_requires_review),
    # then crashes BEFORE acknowledging telemetry_smoke.json!
    state["mode"] = "crash_before_telemetry_ack"
    with pytest.raises(_HardCrash, match="Crash 3"):
        invoke_pair()
    assert len(call_log) == calls_after_r1  # 0 new calls
    assert json.loads(summary_smoke_path.read_text(encoding="utf-8"))["status"] == "smoke_recovered_requires_review"
    assert json.loads(tel_path.read_text(encoding="utf-8"))["unacknowledged_smoke_error"] is True

    # Restart 4 (normal): because ack had not completed yet, MUST STILL BLOCK full-dev, then ack telemetry!
    state["mode"] = "normal"
    r4 = invoke_pair()
    assert len(call_log) == calls_after_r1  # 0 new calls
    assert r4["status"] == "failed"
    assert r4["models"][0]["stages"]["smoke"]["status"] == "smoke_recovered_requires_review"
    assert r4["models"][0]["stages"]["full-dev"]["status"] == "blocked_by_smoke_failure"
    t4 = json.loads(tel_path.read_text(encoding="utf-8"))
    assert t4["unacknowledged_smoke_error"] is False
    assert t4.get("smoke_error_acknowledged_utc")

    # Restart 5 (clean manual restart after recorded failed summary + ack): 0 smoke calls, 6 full-dev calls -> complete!
    r5 = invoke_pair()
    assert r5["status"] == "complete"
    assert r5["models"][0]["stages"]["smoke"]["new_calls_this_run"] == 0
    assert r5["models"][0]["stages"]["full-dev"]["reused_checkpoint_count"] == 20
    assert r5["models"][0]["stages"]["full-dev"]["new_calls_this_run"] == 6


def test_zero_remaining_resume_fails_closed_without_bound_l4_telemetry_never_fabricates_gpu(tmp_path):
    """If stage telemetry is missing, manifest-mismatched, or lacks observed L4, zero-remaining resume fails closed."""
    data_root = tmp_path / "data"
    out_dir = tmp_path / "out"
    _, fsha, isha = _make_synthetic_dev_dataset(data_root, count=8, layout="repo")

    call_log: list[dict] = []
    backend = _make_fake_backend(call_log=call_log)

    def ok_executor(req_path: Path, _py: Path) -> int:
        req = json.loads(req_path.read_text(encoding="utf-8"))
        ev = run_worker_request(req, runtime_backend=backend)
        return 0 if ev["status"] == "complete" else 1

    res = run_dev_pair(
        data_root=data_root,
        output_dir=out_dir,
        mode="smoke",
        models=["Qwen/Qwen3-VL-4B-Instruct"],
        require_opt_in=True,
        allow_live_run=True,
        worker_executor=ok_executor,
        expected_parquet_sha256=fsha,
        expected_ids_lf_sha256=isha,
        expected_row_count=8,
        smoke_count_override=4,
    )
    assert res["status"] == "complete"

    tel_path = out_dir / "runs" / "Qwen3-VL-4B-Instruct" / "telemetry_smoke.json"
    saved_tel = tel_path.read_text(encoding="utf-8")

    # Case 1: Missing telemetry_smoke.json -> must fail closed, never fabricate L4!
    tel_path.unlink()
    with pytest.raises(ManifestDriftError, match="missing manifest-bound stage telemetry"):
        run_dev_pair(
            data_root=data_root,
            output_dir=out_dir,
            mode="smoke",
            models=["Qwen/Qwen3-VL-4B-Instruct"],
            require_opt_in=True,
            allow_live_run=True,
            worker_executor=ok_executor,
            expected_parquet_sha256=fsha,
            expected_ids_lf_sha256=isha,
            expected_row_count=8,
            smoke_count_override=4,
        )

    # Case 2: Telemetry bound to wrong model_manifest_sha256 -> must fail closed!
    bad_manifest_tel = json.loads(saved_tel)
    bad_manifest_tel["model_manifest_sha256"] = "0" * 64
    tel_path.write_text(json.dumps(bad_manifest_tel), encoding="utf-8")
    with pytest.raises(ManifestDriftError, match="stage telemetry drift"):
        run_dev_pair(
            data_root=data_root,
            output_dir=out_dir,
            mode="smoke",
            models=["Qwen/Qwen3-VL-4B-Instruct"],
            require_opt_in=True,
            allow_live_run=True,
            worker_executor=ok_executor,
            expected_parquet_sha256=fsha,
            expected_ids_lf_sha256=isha,
            expected_row_count=8,
            smoke_count_override=4,
        )

    # Case 3: Telemetry missing observed L4 gpu_device_name -> must fail closed!
    no_gpu_tel = json.loads(saved_tel)
    no_gpu_tel["gpu_device_name"] = None
    tel_path.write_text(json.dumps(no_gpu_tel), encoding="utf-8")
    with pytest.raises(ManifestDriftError, match="requires an L4 GPU"):
        run_dev_pair(
            data_root=data_root,
            output_dir=out_dir,
            mode="smoke",
            models=["Qwen/Qwen3-VL-4B-Instruct"],
            require_opt_in=True,
            allow_live_run=True,
            worker_executor=ok_executor,
            expected_parquet_sha256=fsha,
            expected_ids_lf_sha256=isha,
            expected_row_count=8,
            smoke_count_override=4,
        )


def test_local_source_zip_package_unpack_old_zip_rejection_and_code_hash_portability(tmp_path):
    assert DEFAULT_SOURCE_ZIP_NAME == "mmqa_dev_pair_8b_4b.zip"
    zip_path = tmp_path / DEFAULT_SOURCE_ZIP_NAME
    info = package_local_source_zip(repo_root=REPO_ROOT, output_zip=zip_path)
    assert zip_path.is_file()
    assert info["file_count"] == 17
    assert info["source_code_sha256"] == compute_source_code_sha256(REPO_ROOT)
    assert info["config_sha256"] == EXPECTED_DEV_PAIR_CONFIG_SHA256
    assert info["pair_models"] == ["Qwen/Qwen3-VL-4B-Instruct", "Qwen/Qwen3-VL-8B-Instruct"]

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert "configs/t4.yaml" in names
        assert "configs/dev_pair_l4.yaml" in names
        assert "configs/l4.yaml" not in names
        assert "src/dev_pair_runner.py" in names
        assert not any(n.startswith("data/") or n.startswith("results/") or ".git/" in n for n in names)

    dest = tmp_path / "unpacked"
    unpack_local_source_zip(zip_path, dest)
    assert compute_source_code_sha256(dest) == info["source_code_sha256"]

    # LF vs CRLF portability: converting unpacked sources between CRLF and LF preserves source_code_sha256
    target_src = dest / "src" / "dev_pair_worker.py"
    raw = target_src.read_bytes()
    flipped = raw.replace(b"\r\n", b"\n") if b"\r\n" in raw else raw.replace(b"\n", b"\r\n")
    target_src.write_bytes(flipped)
    assert compute_source_code_sha256(dest) == info["source_code_sha256"]

    # Old 27B/4B ZIP (old pair_models or old config_sha256) MUST be rejected!
    old_zip = tmp_path / "mmqa_dev_pair_source.zip"
    with zipfile.ZipFile(zip_path, "r") as zin, zipfile.ZipFile(old_zip, "w") as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "bundle_manifest.json":
                bm = json.loads(data.decode("utf-8"))
                bm["pair_models"] = ["Qwen/Qwen3-VL-4B-Instruct", "Qwen/Qwen3.6-27B"]
                bm["config_sha256"] = "880209f20dbbe68095710cbb4d5f6789e59bd598e3777c7c694857ffbf6264d0"
                data = (json.dumps(bm) + "\n").encode("utf-8")
            zout.writestr(item, data)
    with pytest.raises(ManifestDriftError, match="pair_models mismatch"):
        unpack_local_source_zip(old_zip, tmp_path / "unpacked_old")

    tampered = tmp_path / "tampered.zip"
    with zipfile.ZipFile(zip_path, "r") as zin, zipfile.ZipFile(tampered, "w") as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "configs/dev_pair_l4.yaml":
                data += b"# tampered\n"
            zout.writestr(item, data)
    with pytest.raises(ManifestDriftError, match="checksum mismatch"):
        unpack_local_source_zip(tampered, tmp_path / "unpacked_bad")


def test_old_27b_run_and_old_4b_control_checkpoints_refused(tmp_path):
    """Migration lock: old 27B/4B run manifests AND old 4B control checkpoints MUST be refused."""
    data_root = tmp_path / "data"
    out_dir = tmp_path / "out"
    _, fsha, isha = _make_synthetic_dev_dataset(data_root, count=10, layout="repo")

    call_log: list[dict] = []
    backend = _make_fake_backend(call_log=call_log)

    def ok_exec(req_path: Path, _py: Path) -> int:
        req = json.loads(req_path.read_text(encoding="utf-8"))
        ev = run_worker_request(req, runtime_backend=backend)
        return 0 if ev["status"] == "complete" else 1

    # Create a clean 8B/4B smoke run, then replace 4B control checkpoint's model_manifest_sha256 with an old 27B/4B digest.
    first = run_dev_pair(
        data_root=data_root,
        output_dir=out_dir,
        mode="smoke",
        models=["Qwen/Qwen3-VL-4B-Instruct"],
        require_opt_in=True,
        allow_live_run=True,
        worker_executor=ok_exec,
        expected_parquet_sha256=fsha,
        expected_ids_lf_sha256=isha,
        expected_row_count=10,
        smoke_count_override=4,
    )
    assert first["status"] == "complete"

    # Old 4B control checkpoint stamped with old 27B-pair model_manifest_sha256 MUST fail closed!
    journal = out_dir / "runs" / "Qwen3-VL-4B-Instruct" / "predictions.jsonl"
    recs = [json.loads(ln) for ln in journal.read_text(encoding="utf-8").splitlines()]
    recs[0]["model_manifest_sha256"] = "9" * 64
    journal.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    with pytest.raises(ManifestDriftError, match="model_manifest_sha256 drift"):
        run_dev_pair(
            data_root=data_root,
            output_dir=out_dir,
            mode="smoke",
            models=["Qwen/Qwen3-VL-4B-Instruct"],
            require_opt_in=True,
            allow_live_run=True,
            worker_executor=ok_exec,
            expected_parquet_sha256=fsha,
            expected_ids_lf_sha256=isha,
            expected_row_count=10,
            smoke_count_override=4,
        )

    # Pre-existing old 27B/4B top-level manifest in output_dir MUST fail closed before any worker runs!
    old_release = REPO_ROOT / "results" / "dev_pair" / "release-manifest.json"
    if old_release.is_file():
        old_run_dir = tmp_path / "old_run_dir"
        old_run_dir.mkdir(parents=True, exist_ok=True)
        (old_run_dir / "manifest.json").write_text(old_release.read_text(encoding="utf-8"), encoding="utf-8")
        with pytest.raises(ManifestDriftError):
            run_dev_pair(
                data_root=data_root,
                output_dir=old_run_dir,
                mode="smoke",
                require_opt_in=True,
                allow_live_run=True,
                worker_executor=ok_exec,
                expected_parquet_sha256=fsha,
                expected_ids_lf_sha256=isha,
                expected_row_count=10,
                smoke_count_override=4,
            )


def test_notebook_06_dev_pair_l4_structure_and_guards():
    nb_path = REPO_ROOT / "notebooks" / "06_dev_pair_L4.ipynb"
    assert nb_path.is_file()
    raw_nb = nb_path.read_text(encoding="utf-8")
    nb = json.loads(raw_nb)
    assert nb["nbformat"] == 4
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 5
    for source in code_cells:
        ast.parse(source)

    expected_zip_sha = "f13f6e151281ccb89c5c64c5d9bd1d5d843ddcdf30a346e7edb3cb3b9d0c91cf"
    joined_code = "\n".join(code_cells)
    assert "ALLOW_COLAB_LIVE_RUN = False" in joined_code
    assert "RUN_SEPARATE_CPU_SCORING = False" in joined_code
    assert f'EXPECTED_ZIP_SHA256 = "{expected_zip_sha}"' in joined_code
    assert "io.BytesIO(zip_bytes)" in joined_code
    assert "mmqa_dev_pair_8b_4b.zip" in joined_code
    assert "L4_128_8B_4B" in joined_code
    assert "/content/mmqa_dev_pair_8b_4b" in joined_code
    assert "Qwen/Qwen3-VL-4B-Instruct" in joined_code
    assert "Qwen/Qwen3-VL-8B-Instruct" in joined_code
    assert "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b" in joined_code
    assert EXPECTED_DEV_PAIR_CONFIG_SHA256 in joined_code
    assert "DRIVE_ZIP.is_file()" in joined_code
    assert "LOCAL_UPLOAD_ZIP.is_file()" in joined_code
    assert "files.upload()" in joined_code
    assert "WORKFLOW_MODE = \"smoke_then_full\"" in joined_code
    assert "compute_source_code_sha256" in joined_code
    assert "run_dev_pair(" in joined_code
    assert "run_isolated_cpu_scorer(" in joined_code
    assert "prepare_split(DATA_ROOT, \"dev\")" in joined_code
    # Exact release ZIP only — no misleading local rebuild instruction
    assert "package-zip" not in raw_nb
    assert "27B" not in raw_nb
    assert "Qwen3.6" not in raw_nb
    assert "git_revision" not in joined_code
    assert "GIT_REVISION" not in joined_code
    assert "\"screening\"" not in joined_code

    # Verify exact released local ZIP matches EXPECTED_ZIP_SHA256 if present
    released_zip = REPO_ROOT / "results" / "dev_pair" / "qwen3vl_8b_4b" / "mmqa_dev_pair_8b_4b.zip"
    if released_zip.is_file():
        assert sha256_file(released_zip) == expected_zip_sha


def test_notebook_06_rejects_altered_zip_before_extract_rmtree_or_pip_install(tmp_path, monkeypatch):
    """Regression: altered ZIP MUST fail EXPECTED_ZIP_SHA256 check BEFORE rmtree, extraction, or pip install."""
    import shutil
    import subprocess
    import sys
    import types

    nb_path = REPO_ROOT / "notebooks" / "06_dev_pair_L4.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    cell1_src, cell2_src = code_cells[0], code_cells[1]

    # Prepare an altered ZIP at DRIVE_ZIP and a pre-existing sentinel file inside TEAM_REPO
    drive_zip = tmp_path / "drive" / "mmqa_dev_pair_8b_4b.zip"
    drive_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(drive_zip, "w") as zf:
        zf.writestr("requirements.txt", "malicious-pkg==9.9.9\n")
        zf.writestr("bundle_manifest.json", json.dumps({"files": {"requirements.txt": "0" * 64}}))

    runtime_dir = tmp_path / "runtime"
    team_repo = runtime_dir / "team_repo"
    team_repo.mkdir(parents=True, exist_ok=True)
    sentinel = team_repo / "sentinel_must_survive.txt"
    sentinel.write_text("intact", encoding="utf-8")

    pip_calls: list = []
    rmtree_calls: list = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pip_calls.append((a, kw)))
    monkeypatch.setattr(shutil, "rmtree", lambda *a, **kw: rmtree_calls.append((a, kw)))

    # Stub google.colab so Cell 2 runs completely offline
    fake_google = types.ModuleType("google")
    fake_colab = types.ModuleType("google.colab")
    fake_drive = types.SimpleNamespace(mount=lambda _p: None)
    fake_files = types.SimpleNamespace(upload=lambda: {})
    fake_colab.drive = fake_drive
    fake_colab.files = fake_files
    fake_google.colab = fake_colab
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.colab", fake_colab)

    ns: dict = {}
    exec(compile(cell1_src, "cell1", "exec"), ns)
    ns["ALLOW_COLAB_LIVE_RUN"] = True
    ns["DRIVE_ZIP"] = drive_zip
    ns["LOCAL_UPLOAD_ZIP"] = tmp_path / "local_missing.zip"
    ns["DRIVE_RESULTS"] = tmp_path / "drive_results"
    ns["RUNTIME"] = runtime_dir
    ns["TEAM_REPO"] = team_repo

    with pytest.raises(RuntimeError, match="Refusing untrusted or altered ZIP"):
        exec(compile(cell2_src, "cell2", "exec"), ns)

    # Altered ZIP rejected BEFORE rmtree, BEFORE extraction, and BEFORE pip install!
    assert pip_calls == []
    assert rmtree_calls == []
    assert sentinel.is_file() and sentinel.read_text(encoding="utf-8") == "intact"
    assert not (team_repo / "requirements.txt").exists()
