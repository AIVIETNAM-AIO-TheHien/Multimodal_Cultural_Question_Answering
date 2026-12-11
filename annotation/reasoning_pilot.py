"""Offline Qwen Pass A comparison using synthetic inputs and a local simulator."""

from __future__ import annotations

import base64
import io
from inspect import signature

import streamlit as st
from jsonschema import Draft202012Validator
from PIL import Image, ImageDraw

from annotation.api_cost_pilot import (
    TEMPERATURE, _attempt_summary, _decoding_schema, _model_schema, _system_message, _usage,
)
from annotation.runner import FakeClient, _decode_record, _validate_record
from annotation.store import canonical_json, sha256_bytes, strict_loads

MODEL = "Qwen/Qwen3.5-397B-A17B"
MAX_OUTPUT_TOKENS = 2048
MOCK_EFFORT = {"OFF": "none", "ON": "mock-only-on"}
SAMPLE_IDS = tuple(f"mock-train-{number:02d}" for number in range(1, 11))
STAGES = {"smoke": 1, "comparison": 10}
DEMO_FIELDS = ("domain", "subcategory")


def _make_snapshot():
    labels = {
        sample_id: {"domain": "food_beverage", "subcategory": "dish_beverage"}
        for sample_id in SAMPLE_IDS
    }
    snapshot = canonical_json({
        "split": "train", "source": "synthetic", "sample_ids": SAMPLE_IDS,
        "fields": DEMO_FIELDS, "labels": labels,
    }).encode("utf-8")
    return snapshot, sha256_bytes(snapshot)


def _blind_content(position):
    # A local PNG exercises the image_url wire shape without opening any project data.
    image = Image.new("RGB", (48, 48), "white")
    ImageDraw.Draw(image).ellipse((5, 5, 43, 43), fill=(140 + position * 5, 65, 35))
    with io.BytesIO() as buffer:
        image.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return [
        {"type": "text", "text": "What food is shown in this synthetic Train example?"},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}},
    ]


def _mock_response(payload, position):
    """Return a scripted response without a transport or credentials."""
    enabled = payload["reasoning_effort"] == MOCK_EFFORT["ON"]
    usage = {
        "prompt_tokens": 1200, "completion_tokens": 460 if enabled else 270,
        "prompt_tokens_details": {"cached_tokens": 0},
        "completion_tokens_details": {"reasoning_tokens": 180 if enabled else 0},
        "estimated_cost": 0.0018 if enabled else 0.0012,
    }
    record = strict_loads(FakeClient().complete(pass_name="a", sample={}))
    finish_reason = "stop"
    if (position, enabled) in {(1, False), (2, True)}:
        record["subcategory"] = "utensils_serving"
    if position == 3 and not enabled:
        # The provider-facing structural schema accepts this cross-field mismatch.
        record["domain"] = "architecture"
    elif position == 4 and enabled:
        finish_reason = "length"
        usage["completion_tokens"] = payload["max_tokens"]
        usage["completion_tokens_details"]["reasoning_tokens"] = payload["max_tokens"]
        del usage["estimated_cost"]
    elif position == 5 and enabled:
        usage = {}
    elif position == 6 and not enabled:
        record["skills"] = ["mock_invalid_enum"]
    return {"usage": usage, "choices": [{
        "finish_reason": finish_reason,
        "message": {"content": None if finish_reason == "length" else canonical_json(record)},
    }]}


def _read_attempt(response, sample_id, schemas):
    usage = _usage(MODEL, response.get("usage"))
    row = {"pass": "A", "latency_seconds": None, **usage}
    choice = response["choices"][0]
    if choice["finish_reason"] == "length":
        reasoning = usage["reasoning_tokens"]
        diagnosis = "output_truncated"
        if reasoning and reasoning == usage["output_tokens"]:
            diagnosis = "reasoning_consumed_output"
        return {**row, "status": "output_limit", "diagnostic": diagnosis}, None
    try:
        record = _decode_record(choice["message"]["content"], sample_id)
    except (TypeError, ValueError):
        return {**row, "status": "invalid_pass_a", "diagnostic": "invalid_json_object"}, None
    try:
        _validate_record("a", sample_id, record, schemas)
    except ValueError:
        violations = [
            {"keyword": err.validator, "schema_path": list(err.absolute_schema_path)}
            for err in Draft202012Validator(schemas["a"]).iter_errors(record)
        ]
        return {**row, "status": "invalid_pass_a", "diagnostic": "schema_validation",
                "schema_violations": violations}, None
    return {**row, "status": "valid_pass_a", "diagnostic": None}, record


def run_mock(protocol, stage, snapshot, snapshot_sha256):
    sample_count = STAGES[stage]
    if sha256_bytes(snapshot) != snapshot_sha256:
        raise ValueError("The synthetic label snapshot checksum changed.")
    frozen = strict_loads(snapshot.decode("utf-8"))
    fields = frozen["fields"]
    labels = frozen["labels"]
    if (frozen["source"] != "synthetic" or frozen["split"] != "train"
            or tuple(frozen["sample_ids"]) != SAMPLE_IDS or set(labels) != set(SAMPLE_IDS)
            or tuple(fields) != DEMO_FIELDS or any(set(label) != set(fields) for label in labels.values())):
        raise ValueError("Expected the fixed synthetic Train IDs and demo label fields.")

    provider_schema = _model_schema(protocol.schemas["a"])
    # Pass A's allOf contains cross-field rules enforced by the original local schema.
    provider_schema.pop("allOf", None)
    strict_format = {"type": "json_schema", "json_schema": {
        "name": "mmcultureqa_pass_a", "strict": True, "schema": _decoding_schema(provider_schema),
    }}
    system = {"role": "system", "content": _system_message(protocol, "a")}
    attempts, pairs = [], []
    for position, sample_id in enumerate(SAMPLE_IDS[:sample_count]):
        common = {
            "model": MODEL, "messages": [system, {"role": "user", "content": _blind_content(position)}],
            "temperature": TEMPERATURE, "stream": False, "max_tokens": MAX_OUTPUT_TOKENS,
            "response_format": strict_format,
        }
        outcomes = {}
        # Alternate the paired order so neither branch always goes first.
        order = ("OFF", "ON") if position % 2 == 0 else ("ON", "OFF")
        for mode in order:
            payload = {**common, "reasoning_effort": MOCK_EFFORT[mode]}
            row, record = _read_attempt(_mock_response(payload, position), sample_id, protocol.schemas)
            matches = {field: record is not None and record[field] == labels[sample_id][field] for field in fields}
            outcomes[mode] = all(matches.values())
            attempts.append({"sample_id": sample_id, "mode": mode, **row,
                             "field_matches": matches, "matches_all_demo_fields": outcomes[mode]})
        pairs.append({"sample_id": sample_id, "off_matches": outcomes["OFF"], "on_matches": outcomes["ON"]})

    summary = []
    for mode in MOCK_EFFORT:
        rows = [row for row in attempts if row["mode"] == mode]
        stats = _attempt_summary(rows)
        valid, total = stats["valid"], stats["total_usd"]
        summary.append({
            "mode": mode, "planned_ids": sample_count, **stats, "invalid": stats["attempts"] - valid,
            "unattempted": sample_count - stats["attempts"],
            "matched_all_fields": sum(row["matches_all_demo_fields"] for row in rows),
            "field_match_counts": {field: sum(row["field_matches"][field] for row in rows) for field in fields},
            "mock_usd_per_valid": total / valid if valid and total is not None else None,
        })
    return {
        "mode": "mock_only", "stage": stage, "model": MODEL, "split": "train", "pass": "A",
        "attempt_cap": sample_count * len(MOCK_EFFORT), "max_output_tokens": MAX_OUTPUT_TOKENS,
        "reasoning_effort_mock": MOCK_EFFORT, "label_snapshot_sha256": snapshot_sha256,
        "demo_fields": fields, "protocol_fingerprint": protocol.protocol_fingerprint,
        "attempts": attempts, "summary": summary, "pairs": pairs,
        "off_only_matches": sum(pair["off_matches"] and not pair["on_matches"] for pair in pairs),
        "on_only_matches": sum(pair["on_matches"] and not pair["off_matches"] for pair in pairs),
    }


def _result_table(rows, title):
    # Older supported Streamlit versions do not accept the dataframe alt argument.
    if "alt" in signature(st.dataframe).parameters:
        st.dataframe(rows, hide_index=True, alt=title)
    else:
        st.caption(title)
        st.dataframe(rows, hide_index=True)


def render_mock_pilot(protocol):
    st.title("Qwen Reasoning Pilot")
    st.info("Mock only · synthetic Train inputs and labels · $0 billed")
    st.caption("Qwen3.5-397B-A17B · blind Pass A · strict JSON schema · 2,048 output tokens per request")
    st.caption("OFF uses `none`. ON uses a mock-only placeholder. Demo agreement checks domain and subcategory.")
    if "qwen_mock_snapshot" not in st.session_state:
        st.session_state["qwen_mock_snapshot"] = _make_snapshot()
    snapshot, digest = st.session_state["qwen_mock_snapshot"]
    st.caption(f"Synthetic label snapshot SHA-256 `{digest}`")
    st.download_button("Download synthetic label snapshot", snapshot, "qwen-mock-labels.json", "application/json")

    for stage, title, description in (
        ("smoke", "Mock smoke", "1 paired ID · up to 2 simulated requests"),
        ("comparison", "Mock comparison", "10 paired IDs · up to 20 simulated requests"),
    ):
        st.subheader(title)
        st.caption(description)
        state_key = f"qwen_mock_{stage}_report"
        if st.button(f"Run {title.lower()}", key=f"qwen_mock_{stage}_run"):
            st.session_state[state_key] = run_mock(protocol, stage, snapshot, digest)
        report = st.session_state.get(state_key)
        if report is None:
            continue
        st.caption(f"{len(report['attempts'])}/{report['attempt_cap']} simulated requests · "
                   f"OFF-only matches {report['off_only_matches']} · ON-only matches {report['on_only_matches']}")
        _result_table([{
            "Mode": row["mode"], "Valid": row["valid"], "Invalid": row["invalid"],
            "Agreed on both fields": f"{row['matched_all_fields']}/{row['planned_ids']}",
            "Domain matches": row["field_match_counts"]["domain"],
            "Subcategory matches": row["field_match_counts"]["subcategory"],
            "Mock total USD": row["total_usd"], "Unknown costs": row["unknown_cost_attempts"],
            "Mock USD / valid": row["mock_usd_per_valid"],
        } for row in report["summary"]], "Mock agreement and cost per reasoning mode")
        with st.expander(f"{title} attempts"):
            _result_table([{
                "ID": row["sample_id"], "Mode": row["mode"], "Status": row["status"],
                "Diagnostic": row["diagnostic"], "Output tokens": row["output_tokens"],
                "Reasoning tokens": str(row["reasoning_tokens"]) if row["reasoning_tokens"] is not None else "Unknown",
                "Mock USD": row["cost_usd"],
            } for row in report["attempts"]], "Mock outcomes and token usage per attempt")
        st.download_button(f"Download {title.lower()} JSON", canonical_json(report),
                           f"qwen-mock-{stage}.json", "application/json", key=f"qwen_mock_{stage}_download")
