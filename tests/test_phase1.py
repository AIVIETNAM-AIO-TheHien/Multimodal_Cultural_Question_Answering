import ast
import json
import os
import sys
from pathlib import Path

import nbformat
import pytest

from src import benchmark, worker_output
from src.artifacts import atomic_json, fingerprint, load_journal, publish_submission
from src.data_loader import load_image, read_rows, select_samples

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("MMCQA_TEST_DATA", REPO.parent / "mmcultureqa/mmcqa"))
OFFICIAL = Path(os.environ.get("MMCQA_TEST_OFFICIAL", REPO.parent / "mmcultureqa"))


def local_split(split):
    parquet = DATA / f"rows/qa_mena_{split}_en.parquet"
    if not parquet.exists():
        pytest.skip("Set MMCQA_TEST_DATA to a local organizer data/download_data.py output")
    return parquet, read_rows(parquet, split, DATA)


def test_notebook_entry_points():
    for gpu, number in (("T4", "01"), ("L4", "02"), ("A100", "03")):
        notebook = nbformat.read(REPO / f"notebooks/{number}_zeroshot_{gpu}.ipynb", as_version=4)
        nbformat.validate(notebook)
        code = [cell.source for cell in notebook.cells if cell.cell_type == "code"]
        for source in code:
            ast.parse(source)
        assert f'GPU = "{gpu}"' in code[0]
        assert "run_benchmark(" in code[-1] and "download=files.download" in code[-1]


def test_same_nested_ids_and_real_image():
    _, dev = local_split("dev")
    _, test = local_split("devtest")
    smoke = select_samples(dev, "smoke")
    screening = select_samples(dev, "screening")
    full = select_samples(dev, "full-dev")
    assert (len(smoke), len(screening), len(full)) == (20, 200, 1000)
    assert smoke == screening[:20] and screening == full[:200]
    assert select_samples(list(reversed(dev)), "smoke") == smoke
    assert set(item["id"] for item in dev).isdisjoint(item["id"] for item in test)
    assert "answer" not in smoke[0]
    assert load_image(DATA / smoke[0]["image"]).mode == "RGB"


def test_resume_repairs_only_torn_tail(tmp_path):
    path = tmp_path / "predictions.jsonl"
    data = b'{"id":"a","answer":"answer","latency_ms":4}\n'
    path.write_bytes(data + b'{"id":"b"')
    assert list(load_journal(path, {"a", "b"})) == ["a"]
    assert path.read_bytes() == data
    with pytest.raises(ValueError, match="invalid record"):
        load_journal(path, {"b"})
    path.write_bytes(data * 2)
    with pytest.raises(ValueError, match="duplicate"):
        load_journal(path, {"a"})


def test_worker_relays_progress_before_exit(monkeypatch, tmp_path):
    marker = tmp_path / "seen"
    observed = []

    def handle_line(line, *, end, flush):
        assert flush
        observed.append(line.strip())
        marker.touch()

    monkeypatch.setattr(worker_output, "print", handle_line, raising=False)
    script = """
import sys
import time
from pathlib import Path

print("215/1000 saved", flush=True)
for _ in range(100):
    if Path(sys.argv[1]).exists():
        print("worker finished", file=sys.stderr, flush=True)
        break
    time.sleep(0.05)
else:
    sys.exit("progress was not relayed while worker was active")
"""
    assert worker_output.run_worker([sys.executable, "-u", "-c", script, str(marker)],
                                    os.environ.copy()) == 0
    assert observed == ["215/1000 saved", "worker finished"]


def test_progress_update_reuses_legacy_journal(tmp_path):
    _, current_source, revision = benchmark.provenance()
    compatible_source = "fe330694709d0a5ae69e50ea06880b4dcf13e9ae304555a591b6b7d0a1912c25"
    prior = {"source_sha": "37444a0998cfb5a2c62f860e54119f6aa57295d4dea9fee7015bb84b192390f4",
             "code_revision": "d48da667d2090c9b123fb205bf4e25fe57ed06cb",
             "split": "devtest", "model": {"id": "Qwen/Qwen2.5-Omni-3B", "precision": "nf4"}}
    aliased = {**prior, "source_sha": compatible_source, "code_revision": revision}
    run = tmp_path / "runs" / fingerprint(prior)
    atomic_json(run / "manifest.json", prior)
    assert worker_output.resume_identity(tmp_path, aliased) == aliased
    journal = run / "predictions.jsonl"
    journal.write_text('{"id":"a","answer":"answer","latency_ms":4}\n')
    assert worker_output.resume_identity(tmp_path, aliased) == prior
    changed = {**aliased, "model": {**aliased["model"], "precision": "fp16"}}
    assert worker_output.resume_identity(tmp_path, changed) == changed
    current = {**prior, "source_sha": current_source, "code_revision": revision}
    if current_source != compatible_source:
        assert worker_output.resume_identity(tmp_path, current) == current


def test_official_checker_and_no_clobber(tmp_path):
    parquet, rows = local_split("devtest")
    if not (OFFICIAL / "format_checker/check_format.py").is_file():
        pytest.skip("Set MMCQA_TEST_OFFICIAL to the organizer repo")
    output = [{"id": row["id"], "answer": "Mock answer", "lang": "en"} for row in rows]

    def validate(path):
        benchmark.check_submission(OFFICIAL, parquet, path)

    path = publish_submission(tmp_path, "mock", "identity", output, validate)
    assert json.loads(path.read_text()) == output
    with pytest.raises(ValueError, match="different run"):
        publish_submission(tmp_path, "mock", "new-identity", output, validate)
    for invalid in (output[:-1], output[:-1] + output[:1]):
        with pytest.raises(benchmark.subprocess.CalledProcessError):
            publish_submission(tmp_path, "invalid", "invalid", invalid, validate)
        assert not (tmp_path / "predictions/prediction_invalid.json").exists()


def test_export_and_download_between_workers(monkeypatch, tmp_path):
    parquet, real = local_split("devtest")
    gpu = {"gpu": "Tesla T4", "gpu_gib": 15.0, "driver": "test"}
    monkeypatch.setattr(benchmark, "gpu_info", lambda _: gpu)
    monkeypatch.setattr(benchmark, "prepare_split", lambda *_: parquet)
    monkeypatch.setattr(benchmark, "provenance", lambda: ({}, "mock", "source"))
    events = []

    def worker(command, env):
        request = json.loads(Path(command[-1]).read_text())
        name = request["spec"]["id"]
        events.append(("infer", name))
        assert len(request["samples"]) == len(real)
        journal = Path(request["directory"]) / "predictions.jsonl"
        journal.write_text("".join(json.dumps({"id": row["id"], "latency_ms": 5,
                                                 "answer": "Mock"}) + "\n"
                                   for row in request["samples"]), encoding="utf-8")
        return 0

    def validate(_, gold, file):
        assert gold == parquet
        assert [row["id"] for row in json.loads(file.read_text())] == [row["id"] for row in real]
        events.append(("validate", file.name))

    def download(path):
        assert Path(path).is_file()
        events.append(("download", Path(path).name))

    monkeypatch.setattr(benchmark, "run_worker", worker)
    monkeypatch.setattr(benchmark, "check_submission", validate)
    models = ["Qwen/Qwen2.5-Omni-3B", "Qwen/Qwen3-VL-4B-Instruct"]
    args = (REPO / "configs/t4.yaml", "devtest", tmp_path, DATA, OFFICIAL, Path(sys.executable))
    summaries = benchmark.run_benchmark(*args, models=models, download=download)
    assert [event for event, _ in events] == ["infer", "validate", "download"] * 2
    assert all(row["status"] == "complete" and row["completed"] == 1000 for row in summaries)
    assert not any("bert_score_f1" in row for row in summaries)

    events.clear()
    benchmark.run_benchmark(*args, models=models[:1], download=download)
    assert [event for event, _ in events] == ["validate", "download"]
    benchmark.run_benchmark(*args, models=models[:1],
                            precision_overrides={models[0]: "fp16"}, download=download)
    assert events[-3][0] == "infer"
    assert events[-1][1] == "prediction_Qwen2.5-Omni-3B_fp16.json"
    assert (tmp_path / "leaderboard.csv").is_file()


def test_incompatible_profiles_are_explicit():
    gpu = {"gpu": "NVIDIA L4", "gpu_gib": 22.49}
    specs = list(benchmark.profile(REPO / "configs/l4.yaml", gpu, None, {}))
    failures = {spec["id"]: benchmark.compatibility(spec, gpu) for spec in specs}
    assert failures["google/gemma-4-26B-A4B-it"] is not None
    assert failures["Qwen/Qwen3.6-35B-A3B"] is not None
    assert failures["Qwen/Qwen3.6-27B"] is None
