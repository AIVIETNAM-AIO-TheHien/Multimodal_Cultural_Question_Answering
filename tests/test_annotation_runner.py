import json
import socket
import sqlite3
from contextlib import closing

import pytest

from annotation import runner


class RecordingClient(runner.FakeClient):
    def __init__(self, events, bad_pass=None, bad_output=None):
        self.events = events
        self.bad_pass = bad_pass
        self.bad_output = bad_output

    def complete(self, **request):
        self.events.append(("request", request))
        if request["pass_name"] == self.bad_pass:
            return self.bad_output
        record = json.loads(super().complete(**request))
        record["sample_id"] = "untrusted-client-id"
        return json.dumps(record)


def test_audit_pairs_ids_and_keeps_pass_a_blind(tmp_path, monkeypatch):
    plan = runner.RunPlan("audit", runner.MODELS, runner.DEMO_ITEMS, "fixture")
    dataset = runner._demo_dataset(tmp_path, plan.items)
    events = []
    read_table = runner.pq.read_table
    validate_payload = runner.validate_payload

    def record_projection(path, *, columns, **kwargs):
        events.append(("parquet", columns))
        return read_table(path, columns=columns, **kwargs)

    def record_validation(name, record, schemas):
        errors = validate_payload(name, record, schemas)
        if not errors:
            events.append(("validated", (name, record["sample_id"])))
        return errors

    monkeypatch.setattr(runner.pq, "read_table", record_projection)
    monkeypatch.setattr(runner, "validate_payload", record_validation)
    output = tmp_path / "machine"
    result = runner.run_annotations(plan, dataset, RecordingClient(events), output)
    assert result == dict(completed=4, skipped=0, failed=0, requests=8)

    pending = None
    validated = set()
    received = {model: [] for model in runner.MODELS}
    for kind, value in events:
        if kind == "validated":
            validated.add(value)
        elif kind == "parquet" and "answer" in value:
            assert pending is not None
            assert ("a", f"demo-{pending}") in validated
        elif kind == "request":
            sample = value["sample"]
            split = "train" if "train" in sample["question"] else "dev"
            if value["pass_name"] == "a":
                pending = split
                validated.clear()
                received[value["model"]].append(f"demo-{split}")
                assert set(sample) == {"image", "question"}
                assert "Reference claims and answerability" not in dict(value["codebook"])
                assert "The train fixture is orange." not in repr(value)
                assert "The dev fixture is purple." not in repr(value)
                assert "demo-train" not in repr(value) and "demo-dev" not in repr(value)
            else:
                assert set(sample) == {"image", "question", "reference_answer"}
                assert sample["reference_answer"] == {
                    "train": "The train fixture is orange.",
                    "dev": "The dev fixture is purple.",
                }[split]
                assert split == pending
                assert ("a", f"demo-{split}") in validated
                pending = None
            assert sample["image"].startswith(b"\x89PNG\r\n\x1a\n")

    assert list(received.values()) == [["demo-train", "demo-dev"]] * 2
    assert sum(kind == "parquet" and "answer" in value for kind, value in events) == 4
    assert {
        json.loads(path.read_text(encoding="utf-8"))["sample_id"] for path in output.rglob("pass_*.json")
    } == {"demo-train", "demo-dev"}


@pytest.mark.parametrize("pass_name", ["a", "b"])
@pytest.mark.parametrize("bad_output, diagnostic", [("{", "line 1"), ("{}", "required property")])
def test_invalid_output_is_reported_and_retried(tmp_path, capsys, monkeypatch, pass_name, bad_output, diagnostic):
    model = runner.MODELS[1]
    plan = runner.RunPlan("bulk", (model,), runner.DEMO_ITEMS[1:], "fixture")
    dataset = runner._demo_dataset(tmp_path, plan.items)
    events = []
    reference_loader = dataset._reference_loader

    def record_reference(sample_id, split):
        events.append(("reference", sample_id))
        return reference_loader(sample_id, split)

    monkeypatch.setattr(dataset, "_reference_loader", record_reference)
    output = tmp_path / "machine"
    client = RecordingClient(events, pass_name, bad_output)
    result = runner.run_annotations(plan, dataset, client, output)
    assert result["failed"] == 1
    assert result["completed"] == 0
    assert not list(output.rglob(f"pass_{pass_name}.json"))
    message = capsys.readouterr().err
    assert f"{model} dev/demo-dev Pass {pass_name.upper()}" in message
    assert diagnostic in message
    assert {request["model"] for event, request in events if event == "request"} == {model}
    if pass_name == "a":
        assert [event for event, _ in events] == ["request"]
        assert not list(output.rglob("pass_b.json"))
    else:
        assert [event for event, _ in events] == ["request", "reference", "request"]
        assert len(list(output.rglob("pass_a.json"))) == 1

    events.clear()
    result = runner.run_annotations(plan, dataset, RecordingClient(events), output)
    assert result == dict(completed=1, skipped=0, failed=0, requests=2 if pass_name == "a" else 1)
    requested_passes = [request["pass_name"] for event, request in events if event == "request"]
    assert requested_passes == (["a", "b"] if pass_name == "a" else ["b"])


def test_resume_skips_complete_pairs_and_never_opens_human_sqlite(tmp_path, monkeypatch):
    db_path = tmp_path / "runtime" / "annotation.sqlite3"
    db_path.parent.mkdir()
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("CREATE TABLE human_labels (label TEXT)")
        conn.execute("INSERT INTO human_labels VALUES ('hand-labeled')")
        conn.commit()
    before = db_path.read_bytes()

    def unexpected_connection(*_args, **_kwargs):
        pytest.fail("Machine runner must not open SQLite")

    monkeypatch.setattr(sqlite3, "connect", unexpected_connection)
    plan = runner.RunPlan("audit", runner.MODELS, runner.DEMO_ITEMS, "fixture")
    dataset = runner._demo_dataset(tmp_path, plan.items)
    output = tmp_path / "machine"
    events = []
    # Leave a mix of complete and incomplete pairs across the model axis.
    result = runner.run_annotations(plan, dataset, RecordingClient(events), output)
    assert result["completed"] == 4
    missing_b, *_ = sorted(output.rglob("pass_b.json"))
    missing_b.unlink()
    events.clear()
    result = runner.run_annotations(plan, dataset, RecordingClient(events), output)
    assert result == dict(completed=1, skipped=3, failed=0, requests=1)
    assert [request["pass_name"] for _, request in events] == ["b"]
    events.clear()
    assert runner.run_annotations(plan, dataset, RecordingClient(events), output) == dict(
        completed=0, skipped=4, failed=0, requests=0
    )
    assert events == []
    assert db_path.read_bytes() == before
    assert list(db_path.parent.iterdir()) == [db_path]


def test_resume_revalidates_saved_pass_a_before_reference_access(tmp_path, capsys):
    plan = runner.RunPlan("bulk", runner.MODELS[:1], runner.DEMO_ITEMS[1:], "fixture")
    dataset = runner._demo_dataset(tmp_path, plan.items)
    output = tmp_path / "machine"
    events = []
    client = RecordingClient(events, "b", "{}")
    assert runner.run_annotations(plan, dataset, client, output)["failed"] == 1
    saved_a, = output.rglob("pass_a.json")
    record = json.loads(saved_a.read_text(encoding="utf-8"))
    record["sample_id"] = "wrong-id"
    saved_a.write_text(json.dumps(record), encoding="utf-8")

    def unexpected_reference(*_args):
        pytest.fail("A corrupted Pass A checkpoint must not unlock the reference")

    dataset._reference_loader = unexpected_reference
    capsys.readouterr()
    events.clear()
    assert runner.run_annotations(plan, dataset, RecordingClient(events), output) == dict(
        completed=0, skipped=0, failed=1, requests=0
    )
    assert "trusted sample_id" in capsys.readouterr().err
    assert events == []
    assert not list(output.rglob("pass_b.json"))


@pytest.mark.parametrize(("mode", "options"), [
    ("bulk", []),
    ("bulk", ["--split", "dev"]),
    ("bulk", ["--model", runner.MODELS[0]]),
    ("bulk", ["--split", "train", "--model", runner.MODELS[0]]),
    ("bulk", ["--split", "devtest", "--model", runner.MODELS[0]]),
    ("bulk", ["--split", "dev", "--model", "other/model"]),
    ("bulk", ["--split", "dev", "--model", runner.MODELS[0], "--model", runner.MODELS[1]]),
    ("bulk", ["--split", "dev", "--model", runner.MODELS[0], "--model", runner.MODELS[0]]),
    ("bulk", ["--split", "dev", "--model", runner.MODELS[0], "--fallback", runner.MODELS[1]]),
    ("audit", ["--split", "devtest"]),
    ("audit", ["--model", runner.MODELS[0]]),
])
def test_rejects_invalid_mode_arguments_before_dataset_access(tmp_path, monkeypatch, mode, options):
    def unexpected_plan(*_args):
        pytest.fail("Invalid CLI options must be rejected before loading IDs or creating requests")

    monkeypatch.setattr(runner, "_build_plan", unexpected_plan)
    output = tmp_path / "machine"
    with pytest.raises(SystemExit, match="2"):
        runner.main(["--mode", mode, "--demo", "--output-dir", str(output), *options])
    assert not output.exists()


def test_cli_exits_nonzero_for_invalid_annotation(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(runner, "FakeClient", lambda: RecordingClient([], "a", "{}"))
    output = tmp_path / "machine"
    assert runner.main(["--mode", "audit", "--demo", "--output-dir", str(output)]) == 1
    captured = capsys.readouterr()
    assert json.loads(captured.out)["failed"] == 4
    assert "Pass A" in captured.err
    assert not list(output.rglob("pass_*.json"))


def test_offline_cli_dry_run_and_bulk_demo(tmp_path, monkeypatch, capsys):
    def unexpected_network(*_args, **_kwargs):
        pytest.fail("The demo must work with network access disabled")

    monkeypatch.setattr(socket, "create_connection", unexpected_network)
    monkeypatch.setattr(socket.socket, "connect", unexpected_network)
    monkeypatch.setattr(socket.socket, "connect_ex", unexpected_network)
    monkeypatch.delenv("DEEPINFRA_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    output = tmp_path / "machine"
    audit = ["--demo", "--mode", "audit", "--output-dir", str(output)]
    assert runner.main([*audit, "--dry-run"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["models"] == list(runner.MODELS)
    assert [(item["split"], item["sample_id"]) for item in preview["items"]] == list(runner.DEMO_ITEMS)
    assert preview["requests"] == 0
    assert not output.exists()
    assert runner.main(audit) == 0
    assert json.loads(capsys.readouterr().out)["completed"] == 4

    model = runner.MODELS[1]
    bulk = ["--demo", "--mode", "bulk", "--split", "dev", "--model", model, "--output-dir", str(output)]
    assert runner.main(bulk) == 0
    assert json.loads(capsys.readouterr().out)["requests"] == 2
    bulk_path = output / "synthetic" / "bulk"
    run_info = json.loads((bulk_path / "run.json").read_text(encoding="utf-8"))
    assert run_info["models"] == [model]
    assert run_info["items"] == [{"split": "dev", "sample_id": "demo-dev"}]
    assert len(list((bulk_path / model / "dev").rglob("pass_*.json"))) == 2
    assert not (bulk_path / runner.MODELS[0]).exists()
    assert runner.main(bulk) == 0
    assert json.loads(capsys.readouterr().out)["requests"] == 0
