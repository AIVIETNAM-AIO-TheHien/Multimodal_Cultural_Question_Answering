"""Exercise the mock-only Qwen pilot through the annotation app."""

from copy import deepcopy
from pathlib import Path

import pytest
import requests
from jsonschema import Draft202012Validator
from streamlit.testing.v1 import AppTest

from annotation import api_cost_pilot, reasoning_pilot as pilot
from annotation.store import DatasetRepository, canonical_json, load_protocol_snapshot, strict_loads


def test_qwen_reasoning_pilot_app(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("The reasoning mock must stay offline and independent of the live pilot.")

    calls, reference_reads = [], []
    respond = pilot._mock_response

    def capture(payload, position):
        calls.append(deepcopy(payload))
        return respond(payload, position)

    def reference(*args, **kwargs):
        reference_reads.append(True)
        return {"reference_answer": "REFERENCE_SENTINEL"}

    snapshot, digest = pilot._make_snapshot()
    # Seed a label-only sentinel that must never enter either message or schema.
    frozen = strict_loads(snapshot.decode("utf-8"))
    frozen["labels"][pilot.SAMPLE_IDS[0]]["subcategory"] = "HUMAN_LABEL_SENTINEL"
    snapshot_with_sentinel = canonical_json(frozen).encode("utf-8")
    monkeypatch.setattr(pilot, "_mock_response", capture)
    monkeypatch.setattr(api_cost_pilot, "_api_key", forbidden)
    monkeypatch.setattr(requests.Session, "request", forbidden)
    monkeypatch.setattr(api_cost_pilot, "_load_request_samples", forbidden)
    monkeypatch.setattr(api_cost_pilot, "run_pilot", forbidden)
    monkeypatch.setattr(DatasetRepository, "_load_reference_input", reference)
    db_path = tmp_path / "annotation.sqlite3"
    monkeypatch.setenv("MMCQA_ANNOTATION_DB_PATH", str(db_path))
    monkeypatch.setenv("MMCQA_ANNOTATION_MANIFEST_DIR", str(tmp_path / "absent-manifest"))
    monkeypatch.setenv("MMCQA_ANNOTATION_DATA_DIR", str(tmp_path / "absent-data"))

    app = AppTest.from_file(str(Path(__file__).parents[1] / "annotation" / "app.py"), default_timeout=120)
    app.session_state["workspace_view"] = "Qwen Reasoning Pilot"
    app.run()
    assert not app.exception and not app.error and not calls
    assert app.session_state["qwen_mock_snapshot"] == (snapshot, digest)
    assert app.title[0].value == "Qwen Reasoning Pilot"
    assert {button.label for button in app.button} == {"Chạy mock smoke", "Chạy mock comparison"}

    app.session_state["qwen_mock_snapshot"] = (snapshot_with_sentinel, pilot.sha256_bytes(snapshot_with_sentinel))
    app.button(key="qwen_mock_smoke_run").click().run()
    assert not app.exception and not app.error and len(calls) == 2
    smoke = app.session_state["qwen_mock_smoke_report"]
    assert smoke["attempt_cap"] == 2
    assert {row["sample_id"] for row in smoke["attempts"]} == {pilot.SAMPLE_IDS[0]}
    assert not any(row["matches_all_demo_fields"] for row in smoke["attempts"])
    app.run()
    assert len(calls) == 2

    app.session_state["qwen_mock_snapshot"] = (snapshot, digest)
    app.button(key="qwen_mock_comparison_run").click().run()
    assert not app.exception and not app.error and len(calls) == 22
    assert not db_path.exists()
    report = app.session_state["qwen_mock_comparison_report"]
    assert report["label_snapshot_sha256"] == digest
    assert report["attempt_cap"] == len(report["attempts"]) == 20
    assert len({(row["sample_id"], row["mode"]) for row in report["attempts"]}) == 20

    for first, second in zip(calls[::2], calls[1::2]):
        first_effort = first.pop("reasoning_effort")
        second_effort = second.pop("reasoning_effort")
        assert {first_effort, second_effort} == {"none", "mock-only-on"}
        assert first == second
        assert first["model"] == "Qwen/Qwen3.5-397B-A17B" and first["max_tokens"] == 2048
        assert [part["type"] for part in first["messages"][1]["content"]] == ["text", "image_url"]
        serialized = canonical_json(first)
        assert "HUMAN_LABEL_SENTINEL" not in serialized
        assert "REFERENCE_SENTINEL" not in serialized and "Official reference answer:" not in serialized
        assert first["response_format"]["json_schema"]["strict"] is True

    schema = calls[0]["response_format"]["json_schema"]["schema"]
    validator = Draft202012Validator(schema)
    sample = strict_loads(pilot.FakeClient().complete(pass_name="a", sample={}))
    validator.validate({**sample, "domain": "architecture"})
    assert not validator.is_valid({**sample, "extra": True})
    assert not validator.is_valid({**sample, "skills": ["mock_invalid_enum"]})
    assert not validator.is_valid({key: value for key, value in sample.items() if key != "domain"})
    assert any(row.get("schema_violations", [{}])[0].get("schema_path", [None])[0] == "allOf"
               for row in report["attempts"])
    assert any(row["diagnostic"] == "reasoning_consumed_output" for row in report["attempts"])
    assert any(row["reasoning_tokens"] == 0 for row in report["attempts"])
    assert any(row["reasoning_tokens"] is None for row in report["attempts"])
    off, on = report["summary"]
    assert (off["valid"], off["invalid"], off["matched_all_fields"]) == (8, 2, 7)
    assert (on["valid"], on["invalid"], on["matched_all_fields"]) == (9, 1, 8)
    assert off["mock_usd_per_valid"] == pytest.approx(10 * 0.0012 / 8)
    assert on["unknown_cost_attempts"] == 1 and on["mock_usd_per_valid"] is None
    assert (report["off_only_matches"], report["on_only_matches"]) == (2, 3)
    app.run()
    assert not app.exception and len(calls) == 22 and not reference_reads


def test_reasoning_mock_hash_mismatch_and_zero_valid(monkeypatch):
    protocol = load_protocol_snapshot()
    snapshot, digest = pilot._make_snapshot()

    def invalid(payload, position):
        return {"usage": {"estimated_cost": 0.01}, "choices": [{
            "finish_reason": "stop", "message": {"content": "{}"},
        }]}

    monkeypatch.setattr(pilot, "_mock_response", invalid)
    with pytest.raises(ValueError, match="checksum changed"):
        pilot.run_mock(protocol, "smoke", snapshot + b" ", digest)
    report = pilot.run_mock(protocol, "smoke", snapshot, digest)
    for row in report["summary"]:
        assert row["valid"] == 0 and row["invalid"] == 1
        assert row["failed_known_usd"] == row["total_usd"] == 0.01
        assert row["mock_usd_per_valid"] is None
