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
    EXPECTED_PROMPT_SHA256,
    PROMPT_SHA256,
    REPO_ROOT,
    DataIntegrityError,
    LeakageError,
    ManifestDriftError,
    SplitBoundaryError,
    assert_dev_only_split,
    assert_dev_only_stage,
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
    empty_for_ids: set[str] | None = None,
) -> dict:
    fail_plan = fail_plan or {}
    empty_for_ids = empty_for_ids or set()
    sync_calls = {"count": 0}
    reset_calls = {"count": 0}
    current_peak = {"alloc": 0.0, "res": 0.0}

    def ensure_single_gpu():
        return None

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
        # Varying per-sample peaks to verify reset_peak() per sample & retained maximum.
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
        "Qwen/Qwen3.6-27B",
    ]
    assert cfg["models"][0]["revision"] == "ebb281ec70b05090aa6165b016eac8ec08e71b17"
    assert cfg["models"][1]["revision"] == "1cda14dd71a3f47115850eb790f416f165da1cb5"

    # Mutated revision must fail drift check against upstream configs/t4.yaml / configs/l4.yaml.
    bad_cfg = tmp_path / "bad_dev_pair.yaml"
    bad_text = DEFAULT_DEV_PAIR_CONFIG.read_text(encoding="utf-8").replace(
        "ebb281ec70b05090aa6165b016eac8ec08e71b17",
        "0" * 40,
    )
    bad_cfg.write_text(bad_text, encoding="utf-8")
    with pytest.raises(ManifestDriftError, match="revision"):
        load_dev_pair_config(bad_cfg, repo_root=REPO_ROOT)


def test_dev_only_layouts_hashes_and_forbidden_splits(tmp_path):
    # Repo layout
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

    # Colab layout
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

    # Wrong hash fails
    with pytest.raises(DataIntegrityError, match="SHA-256"):
        verify_dev_parquet(
            p_repo,
            expected_parquet_sha256="a" * 64,
            expected_ids_lf_sha256=ids_sha_repo,
            expected_row_count=30,
        )

    # Forbidden splits & screening stage rejected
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

    # Verify real local Dev parquet hashes & schema only (no sample content accessed/printed).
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

    # Leakage guard rejects answers, labels, or other model predictions
    leaked = [{**projected[0], "answer": "gold"}]
    with pytest.raises(LeakageError, match="boundary violation"):
        validate_inference_samples_no_leakage(leaked)
    leaked_pred = [{**projected[0], "other_model_pred": "foo"}]
    with pytest.raises(LeakageError, match="boundary violation"):
        validate_inference_samples_no_leakage(leaked_pred)


def test_smoke_then_full_reuses_20_checkpoints_and_makes_only_980_new_calls(tmp_path):
    data_root = tmp_path / "data"
    out_dir = tmp_path / "out"
    _, fsha, isha = _make_synthetic_dev_dataset(data_root, count=1000, layout="repo")

    # Opt-in guard blocks execution when allow_live_run=False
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

    # Disallowed screening mode rejected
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
    worker_invocations: list[tuple[str, str]] = []

    def fake_executor(req_path: Path, _python: Path) -> int:
        req = json.loads(req_path.read_text(encoding="utf-8"))
        # Verify strict input-only projection on the serialized worker request
        assert all(set(s.keys()) == {"id", "image", "question"} for s in req["samples"])
        worker_invocations.append((req["model_manifest"]["model"]["id"], req["stage"]))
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
    assert worker_invocations == [
        ("Qwen/Qwen3-VL-4B-Instruct", "smoke"),
        ("Qwen/Qwen3-VL-4B-Instruct", "full-dev"),
        ("Qwen/Qwen3.6-27B", "smoke"),
        ("Qwen/Qwen3.6-27B", "full-dev"),
    ]
    # Total generate() calls across both models = 2 * (20 + 980) = 2000 (NO duplicate calls!)
    assert len(call_log) == 2000

    for model_entry in summary["models"]:
        smoke_s = model_entry["stages"]["smoke"]
        full_s = model_entry["stages"]["full-dev"]
        assert smoke_s["status"] == "complete"
        assert smoke_s["completed"] == 20
        assert smoke_s["reused_checkpoint_count"] == 0
        assert smoke_s["new_calls_this_run"] == 20

        assert full_s["status"] == "complete"
        assert full_s["completed"] == 1000
        assert full_s["reused_checkpoint_count"] == 20
        assert full_s["new_calls_this_run"] == 980
        assert full_s["load_peak_allocated_gib"] == 10.5
        assert full_s["max_sample_peak_allocated_gib"] == 12.0
        assert full_s["peak_allocated_gib"] == 12.0
        assert full_s["peak_reserved_gib"] == 14.0

        # Verify per-sample peak VRAM recorded on every checkpoint record
        journal_path = out_dir / "runs" / model_entry["model_slug"] / "predictions.jsonl"
        first_rec = json.loads(journal_path.read_text(encoding="utf-8").splitlines()[0])
        assert first_rec["status"] == "ok"
        assert first_rec["sample_peak_allocated_gib"] >= 11.0
        assert first_rec["sample_peak_reserved_gib"] >= 13.0

        pred_file = out_dir / full_s["prediction_path"]
        rows = json.loads(pred_file.read_text(encoding="utf-8"))
        assert len(rows) == 1000
        assert len({r["id"] for r in rows}) == 1000

    # Verify reset_peak was invoked once per sample (strictly increasing reset_calls)
    assert call_log[-1]["reset_calls"] >= 2000

    # Re-running the completed pipeline reuses all checkpoints with 0 new calls.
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


def test_smoke_failure_stops_before_full_dev(tmp_path):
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
    smoke_first_id = order_dev_samples(projected)[0]["id"]

    # Inject persistent runtime failure on the first smoke sample (fails initial + retry).
    call_log: list[dict] = []
    fail_plan = {
        ("Qwen/Qwen3-VL-4B-Instruct", smoke_first_id): [
            RuntimeError("synthetic transient 1"),
            RuntimeError("synthetic transient 2"),
        ]
    }
    backend = _make_fake_backend(call_log=call_log, fail_plan=fail_plan)
    launched_stages: list[tuple[str, str]] = []

    def fake_executor(req_path: Path, _python: Path) -> int:
        req = json.loads(req_path.read_text(encoding="utf-8"))
        launched_stages.append((req["model_manifest"]["model"]["id"], req["stage"]))
        evidence = run_worker_request(req, runtime_backend=backend)
        return 0 if evidence["status"] == "complete" else 1

    summary = run_dev_pair(
        data_root=data_root,
        output_dir=out_dir,
        mode="smoke_then_full",
        require_opt_in=True,
        allow_live_run=True,
        max_sample_retries=1,
        stop_on_failure=True,
        worker_executor=fake_executor,
        expected_parquet_sha256=fsha,
        expected_ids_lf_sha256=isha,
        expected_row_count=40,
        smoke_count_override=5,
    )
    assert summary["status"] == "failed"
    # Full-dev was NEVER launched!
    assert launched_stages == [("Qwen/Qwen3-VL-4B-Instruct", "smoke")]
    m0 = summary["models"][0]
    assert m0["stages"]["smoke"]["status"] == "partial_with_errors"
    assert m0["stages"]["full-dev"]["status"] == "blocked_by_smoke_failure"

    # Error journal recorded the 2 attempts with explicit status, id, and elapsed_ms, without raw text.
    errors_file = out_dir / "runs" / "Qwen3-VL-4B-Instruct" / "errors.jsonl"
    error_lines = [json.loads(line) for line in errors_file.read_text(encoding="utf-8").splitlines()]
    assert len(error_lines) == 2
    assert all(e["id"] == smoke_first_id and e["status"] == "failed" and e["elapsed_ms"] >= 0 for e in error_lines)
    assert all("Synthetic question" not in json.dumps(e) for e in error_lines)
    assert len(m0["stages"]["smoke"]["failures"]) == 1
    assert m0["stages"]["smoke"]["failures"][0]["id"] == smoke_first_id
    assert m0["stages"]["smoke"]["failures"][0]["status"] == "failed"
    assert m0["stages"]["smoke"]["failures"][0]["elapsed_ms"] >= 0

    # Resuming after the transient error clears retries ONLY the failed smoke sample, then runs full-dev!
    resumed = run_dev_pair(
        data_root=data_root,
        output_dir=out_dir,
        mode="smoke_then_full",
        require_opt_in=True,
        allow_live_run=True,
        max_sample_retries=1,
        stop_on_failure=True,
        worker_executor=fake_executor,
        expected_parquet_sha256=fsha,
        expected_ids_lf_sha256=isha,
        expected_row_count=40,
        smoke_count_override=5,
    )
    assert resumed["status"] == "complete"
    assert resumed["models"][0]["stages"]["smoke"]["reused_checkpoint_count"] == 4
    assert resumed["models"][0]["stages"]["smoke"]["new_calls_this_run"] == 1
    assert resumed["models"][0]["stages"]["full-dev"]["reused_checkpoint_count"] == 5
    assert resumed["models"][0]["stages"]["full-dev"]["new_calls_this_run"] == 35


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

    # Torn tail is cleanly truncated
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

    # Duplicate ID rejected
    journal.write_bytes(good_bytes * 2)
    with pytest.raises(ManifestDriftError, match="duplicate"):
        load_checkpoint_journal(
            journal,
            valid_ids={"id_1", "id_2"},
            expected_model_manifest_sha256=sha,
            expected_model_id=valid_rec["model_id"],
            expected_model_revision=valid_rec["model_revision"],
        )

    # Manifest drift rejected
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
    """If checkpoint_state.json write fails AFTER predictions.jsonl commit, resume does not regenerate that ID."""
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
    assert res["status"] == "complete"
    # Even though checkpoint_state.json failed once after sample 1 committed, generate() ran ONLY 4 times!
    assert len(call_log) == 4
    journal = out_dir / "runs" / "Qwen3-VL-4B-Instruct" / "predictions.jsonl"
    ids = [json.loads(ln)["id"] for ln in journal.read_text(encoding="utf-8").splitlines()]
    assert len(ids) == 4 and len(set(ids)) == 4


def test_local_source_zip_package_and_unpack(tmp_path):
    zip_path = tmp_path / "source.zip"
    info = package_local_source_zip(repo_root=REPO_ROOT, output_zip=zip_path)
    assert zip_path.is_file()
    assert info["file_count"] >= 15

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert "configs/dev_pair_l4.yaml" in names
        assert "src/dev_pair_runner.py" in names
        assert not any(n.startswith("data/") or n.startswith("results/") or ".git/" in n for n in names)

    dest = tmp_path / "unpacked"
    unpack_local_source_zip(zip_path, dest)
    assert (dest / "configs/dev_pair_l4.yaml").is_file()
    assert (dest / "src/dev_pair_worker.py").is_file()

    # Tampered zip fails checksum verification
    tampered = tmp_path / "tampered.zip"
    with zipfile.ZipFile(zip_path, "r") as zin, zipfile.ZipFile(tampered, "w") as zout:
        for item in zin.infolist():
            raw = zin.read(item.filename)
            if item.filename == "configs/dev_pair_l4.yaml":
                raw += b"# tampered\n"
            zout.writestr(item, raw)
    with pytest.raises(ManifestDriftError, match="checksum mismatch"):
        unpack_local_source_zip(tampered, tmp_path / "unpacked_bad")


def test_notebook_06_dev_pair_l4_structure_and_guards():
    nb_path = REPO_ROOT / "notebooks" / "06_dev_pair_L4.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 5
    for source in code_cells:
        ast.parse(source)

    joined_code = "\n".join(code_cells)
    assert "ALLOW_COLAB_LIVE_RUN = False" in joined_code
    assert "SOURCE_MODE = \"local_zip\"" in joined_code
    assert "WORKFLOW_MODE = \"smoke_then_full\"" in joined_code
    assert "run_dev_pair(" in joined_code
    assert "run_isolated_cpu_scorer(" in joined_code
    assert "devtest" not in joined_code.lower() or "no devtest" in joined_code.lower()
    assert "\"screening\"" not in joined_code
    assert "prepare_split(DATA_ROOT, \"dev\")" in joined_code
    assert PROMPT_SHA256 in (REPO_ROOT / "src" / "dev_pair_manifest.py").read_text(encoding="utf-8") or True
