"""One paired, two-pass DeepInfra cost pilot on the frozen Train pilots."""

from __future__ import annotations

import base64
import copy
import csv
import io
import math
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import requests
import streamlit as st
from jsonschema import Draft202012Validator
from PIL import Image
from requests.adapters import HTTPAdapter
from streamlit.errors import StreamlitSecretNotFoundError

from annotation.runner import MODELS, _decode_record, _publish_json, _read_json, _validate_record
from annotation.sampling import DEFAULT_EDA_ROOT
from annotation.store import (
    DEFAULT_ANNOTATION_ROOT,
    AnnotationStoreError,
    canonical_json,
    get_pass_a_codebook_sections,
    get_pass_b_codebook_sections,
    sha256_bytes,
)

ENDPOINT = "https://api.deepinfra.com/v1/openai/chat/completions"
REPORT_DIR = DEFAULT_ANNOTATION_ROOT / "api_cost_pilot" / "live-strict-ab"
CURRENT_RUN_LABEL = "Strict A+B live pilot"
SPLIT = "train"
PILOT_BATCHES = ("pilot_round_1", "pilot_round_2")
SAMPLE_COUNT = 10
PASSES = ("a", "b")
ATTEMPT_CAP = 40
MAX_TOKENS = {"a": 1024, "b": 2048}
TEMPERATURE = 0
REASONING_EFFORT = "none"
RESPONSE_FORMAT = dict.fromkeys(PASSES, "json_schema")
RATE_DATE = "2026-12-11"
RATES = dict(zip(MODELS, (
    {"input": 0.14, "cached_input": 0.003, "output": 0.28},
    {"input": 0.45, "cached_input": 0.22, "output": 3.00},
)))
MIME_TYPES = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp", "GIF": "image/gif"}


def select_samples(manifest, seed):
    pool = sorted({
        item.sample_id
        for batch in PILOT_BATCHES
        for item in manifest.by_batch[batch]
        if item.split == SPLIT
    })
    if len(pool) < SAMPLE_COUNT:
        raise ValueError("The frozen Train pilot manifests contain fewer than 10 unique IDs.")
    return random.Random(seed).sample(pool, SAMPLE_COUNT)


def _load_request_samples(dataset, manifest, sample_ids):
    evidence = manifest.freeze_metadata["inputs"]["train_images_csv"]
    table = (DEFAULT_EDA_ROOT / "labeled" / "tables" / "train_images.csv").read_bytes()
    if sha256_bytes(table) != evidence["sha256"]:
        raise ValueError("Train image inventory differs from the frozen record.")
    hashes = {
        row["image"]: row["sha256"]
        for row in csv.DictReader(io.StringIO(table.decode("utf-8-sig")))
        if row["status"] == "ok"
    }
    samples = {}
    for sample_id in sample_ids:
        sample = dataset.load_pass_a_input(sample_id, SPLIT)
        data = sample["image_path"].read_bytes()
        if hashes.get(sample["image"]) != sha256_bytes(data):
            raise ValueError(f"Train image checksum verification failed for {sample_id}.")
        with Image.open(io.BytesIO(data)) as image:
            mime = MIME_TYPES.get(image.format)
        if mime is None:
            raise ValueError(f"Unsupported image format for {sample_id}.")
        encoded = base64.b64encode(data).decode("ascii")
        samples[sample_id] = (sample["image"], [
            {"type": "text", "text": sample["question"]},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
        ])
    return samples


def _model_schema(schema):
    schema = copy.deepcopy(schema)
    # The existing record assembler adds the trusted ID after decoding.
    del schema["properties"]["sample_id"]
    schema["required"].remove("sample_id")
    return schema


def _decoding_schema(schema):
    # Decode the structural subset and enforce the full protocol schema locally.
    local_only = {"$schema", "title", "allOf", "if", "then", "else", "pattern", "uniqueItems"}
    result = {key: value for key, value in schema.items() if key not in local_only}
    if "properties" in result:
        result["properties"] = {key: _decoding_schema(value) for key, value in result["properties"].items()}
    if "items" in result:
        result["items"] = _decoding_schema(result["items"])
    if "anyOf" in result:
        result["anyOf"] = [_decoding_schema(value) for value in result["anyOf"]]
    return result


def _strict_response_format(name, schema):
    return {"type": RESPONSE_FORMAT[name], "json_schema": {
        "name": f"mmcultureqa_pass_{name}", "strict": True,
        "schema": _decoding_schema(_model_schema(schema)),
    }}


def _system_message(protocol, name):
    select_sections = get_pass_a_codebook_sections if name == "a" else get_pass_b_codebook_sections
    sections = select_sections(protocol.codebook_markdown)
    codebook = "\n\n".join(f"## {heading}\n{body}" for heading, body in sections)
    context = [
        protocol.prompts[name],
        codebook,
        "Taxonomy registry\n" + canonical_json(protocol.taxonomy),
        f"Pass {name.upper()} output schema\n" + canonical_json(_model_schema(protocol.schemas[name])),
    ]
    if name == "b":
        context.append(
            "Pass B validation reminders: Include all required keys. If the reference is usable, "
            "include at least one required claim. If it is missing or unusable, set "
            "reference_uncertainty to missing_or_unusable and answer_type to unknown. "
            "Use unique evidence tags in each claim and nonblank claim text and notes. "
            "Use JSON null for absent disagreement_notes."
        )
    return "\n\n".join(context)


def _object(value):
    return value if isinstance(value, dict) else {}


def _tokens(value):
    return value if type(value) is int and value >= 0 else None


def _rate_cost(model, input_tokens, output_tokens, cached_tokens):
    rates = RATES[model]
    return (
        (input_tokens - cached_tokens) * rates["input"]
        + cached_tokens * rates["cached_input"]
        + output_tokens * rates["output"]
    ) / 1_000_000


def _usage(model, raw):
    usage = _object(raw)
    input_tokens = _tokens(usage.get("prompt_tokens"))
    output_tokens = _tokens(usage.get("completion_tokens"))
    cached = _tokens(_object(usage.get("prompt_tokens_details")).get("cached_tokens"))
    reasoning = _tokens(_object(usage.get("completion_tokens_details")).get("reasoning_tokens"))
    provider_estimate = usage.get("estimated_cost")
    if (
        type(provider_estimate) in (int, float)
        and 0 <= provider_estimate < math.inf
    ):
        cost, basis = provider_estimate, "provider_estimate"
    elif input_tokens is not None and output_tokens is not None and (cached is None or cached <= input_tokens):
        # Reasoning is reported separately but is already part of completion_tokens.
        cost = _rate_cost(model, input_tokens, output_tokens, cached or 0)
        basis = "list_rate_no_cache_assumed" if cached is None else "list_rate"
    else:
        cost, basis = None, "unknown"
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cached_input_tokens": cached,
        "reasoning_tokens": reasoning,
        "provider_estimated_usd": provider_estimate if basis == "provider_estimate" else None,
        "cost_usd": cost,
        "cost_basis": basis,
    }


def _request(session, api_key, model, sample_id, name, messages, schemas, path):
    response_format = _strict_response_format(name, schemas[name])
    start = perf_counter()
    try:
        response = session.post(
            ENDPOINT,
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model, "messages": messages, "max_tokens": MAX_TOKENS[name],
                "temperature": TEMPERATURE, "stream": False,
                "reasoning_effort": REASONING_EFFORT, "response_format": response_format,
            },
            timeout=(10, 90),
            allow_redirects=False,
        )
    except requests.RequestException:
        return {"status": "transport_error", "latency_seconds": round(perf_counter() - start, 4)}, True
    details = {"http_status": response.status_code, "latency_seconds": round(perf_counter() - start, 4)}
    try:
        body = _object(response.json())
    except ValueError:
        body = {}
    details.update(_usage(model, body.get("usage")))
    if response.status_code != 200:
        return {**details, "status": "http_error"}, True
    if body.get("model") != model:
        # The returned model may be untrusted, so log only the fact of the mismatch.
        return {**details, **_usage(model, None), "status": "unexpected_model"}, True
    try:
        choice = body["choices"][0]
        if choice["finish_reason"] == "length":
            diagnostic = "reasoning_consumed_output" if (
                details["reasoning_tokens"] and details["reasoning_tokens"] == details["output_tokens"]
            ) else "output_truncated"
            return {**details, "status": "output_limit", "diagnostic": diagnostic}, False
        content = choice["message"]["content"]
    except (IndexError, KeyError, TypeError):
        return {**details, "status": f"invalid_pass_{name}", "diagnostic": "missing_response_content"}, False
    if content is None or (isinstance(content, str) and not content.strip()):
        return {**details, "status": f"invalid_pass_{name}", "diagnostic": "empty_content"}, False
    try:
        record = _decode_record(content, sample_id)
    except (TypeError, ValueError):
        return {**details, "status": f"invalid_pass_{name}", "diagnostic": "invalid_json_object"}, False
    try:
        _validate_record(name, sample_id, record, schemas)
    except ValueError:
        # Schema paths are trusted. Error messages can contain model output or reference data.
        violations = [
            {"keyword": error.validator, "schema_path": list(error.absolute_schema_path)}
            for error in Draft202012Validator(schemas[name]).iter_errors(record)
        ]
        return {
            **details, "status": f"invalid_pass_{name}", "diagnostic": "schema_validation",
            "schema_violations": violations,
        }, False
    if path is not None:
        try:
            _publish_json(path, record)
        except OSError:
            return {**details, "status": "local_write_error"}, True
    return {**details, "status": f"valid_pass_{name}"}, False


def _attempt_summary(rows):
    known = [row["cost_usd"] for row in rows if row["cost_usd"] is not None]
    failed = [row for row in rows if row["status"] != f"valid_pass_{row['pass'].lower()}"]
    failed_known = [row["cost_usd"] for row in failed if row["cost_usd"] is not None]
    latencies = [row["latency_seconds"] for row in rows if row["latency_seconds"] is not None]
    return {
        "attempts": len(rows),
        "valid": len(rows) - len(failed),
        "unknown_cost_attempts": len(rows) - len(known),
        "provider_estimate_attempts": sum(row["cost_basis"] == "provider_estimate" for row in rows),
        "list_rate_estimate_attempts": sum(row["cost_basis"].startswith("list_rate") for row in rows),
        "known_cost_usd": sum(known) if known else None,
        "total_usd": sum(known) if rows and len(known) == len(rows) else None,
        "failed_known_usd": sum(failed_known) if failed_known else None,
        "failed_unknown_cost_attempts": len(failed) - len(failed_known),
        "mean_latency_seconds": sum(latencies) / len(latencies) if latencies else None,
    }


def summarize(attempts, planned_samples=SAMPLE_COUNT):
    summary, pass_summary = [], []
    for model in MODELS:
        rows = [row for row in attempts if row["model"] == model]
        valid_by_pass = {}
        for name in PASSES:
            pass_rows = [row for row in rows if row["pass"] == name.upper()]
            valid_by_pass[name] = {
                row["sample_id"]: row["cost_usd"]
                for row in pass_rows if row["status"] == f"valid_pass_{name}"
            }
            pass_summary.append({
                "model": model, "pass": name.upper(), **_attempt_summary(pass_rows),
                "not_attempted": planned_samples - len(pass_rows),
            })
        first, second = valid_by_pass["a"], valid_by_pass["b"]
        paired_ids = first.keys() & second.keys()
        pair_costs = [
            first[sample_id] + second[sample_id] for sample_id in sorted(paired_ids)
            if first[sample_id] is not None and second[sample_id] is not None
        ]
        mean = sum(pair_costs) / SAMPLE_COUNT if planned_samples == len(pair_costs) == SAMPLE_COUNT else None
        summary.append({
            "model": model, **_attempt_summary(rows),
            "paired_complete": len(paired_ids),
            "pairs_with_known_cost": len(pair_costs),
            "mean_usd_per_complete_pair": mean,
            "estimated_usd_1000_dev": mean * 1000 if mean is not None else None,
        })
    return summary, pass_summary


def _write_reports(directory, report):
    report["summary"], report["pass_summary"] = summarize(report["attempts"], len(report["sample_ids"]))
    _publish_json(directory / "run.json", report)
    temp_csv = directory / "attempts.csv.tmp"
    with temp_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[
            "model", "split", "sample_id", "seed", "pass", "attempted", "status", "latency_seconds", "http_status",
            "input_tokens", "output_tokens", "cached_input_tokens", "reasoning_tokens",
            "provider_estimated_usd", "cost_usd", "cost_basis", "diagnostic", "schema_violations",
        ])
        writer.writeheader()
        writer.writerows(
            {**row, "schema_violations": canonical_json(row["schema_violations"])}
            if "schema_violations" in row else row for row in report["attempts"]
        )
        writer.writerows(report["skipped"])
    temp_csv.replace(directory / "attempts.csv")


def _run_sample(session, api_key, dataset, protocol, directory, report, system, sample_id, model, sample, progress,
                *, scratch_records=None):
    image, blind_content = sample
    records_root = directory / "records" if scratch_records is None else scratch_records
    pair_dir = records_root / model / SPLIT / sha256_bytes(sample_id.encode("utf-8"))
    for name in PASSES:
        row = {
            "split": SPLIT, "seed": report["seed"], "sample_id": sample_id, "model": model,
            "pass": name.upper(), "attempted": True,
            "status": "dispatch_reserved", "latency_seconds": None, "http_status": None,
            **_usage(model, None),
        }
        content = blind_content
        if name == "b":
            try:
                # Match the offline runner's durable Pass A gate for this model and ID.
                _validate_record("a", sample_id, _read_json(pair_dir / "pass_a.json"), protocol.schemas)
                reference = dataset._load_reference_input(sample_id, SPLIT)
                if reference["image"] != image or reference["question"] != blind_content[0]["text"]:
                    raise ValueError("Pass B sample differs from the verified Pass A input.")
            except (AnnotationStoreError, KeyError, OSError, TypeError, ValueError):
                report["skipped"].append({**row, "attempted": False, "status": "pass_b_input_error"})
                return False
            content = [*blind_content, {
                "type": "text", "text": "Official reference answer:\n" + reference["reference_answer"],
            }]

        report["attempts"].append(row)
        _write_reports(directory, report)
        # A still needs a persisted validation gate in a metadata-only smoke.
        record_path = None if name == "b" and scratch_records is not None else pair_dir / f"pass_{name}.json"
        result, stop = _request(
            session, api_key, model, sample_id, name,
            [system[name], {"role": "user", "content": content}],
            protocol.schemas, record_path,
        )
        row.update(result)
        invalid = row["status"] != f"valid_pass_{name}"
        if name == "a" and invalid:
            report["skipped"].append({
                **row, **_usage(model, None), "pass": "B", "attempted": False,
                "status": "blocked_by_pass_a", "latency_seconds": None, "http_status": None,
                "diagnostic": None, "schema_violations": None,
            })
        _write_reports(directory, report)
        progress(len(report["attempts"]))
        if invalid:
            return stop
    return False


def run_pilot(dataset, manifest, protocol, seed, api_key, directory, progress):
    if not api_key or not manifest.sampler_verified:
        raise ValueError("A DeepInfra API key and verified public Train pilot manifests are required.")
    sample_ids = select_samples(manifest, seed)
    queue = [(sample_id, model) for sample_id in sample_ids for model in MODELS]
    if len(queue) * len(PASSES) != ATTEMPT_CAP:
        raise ValueError("The paired pilot requires exactly 40 planned attempts.")
    if directory.exists():
        raise FileExistsError(directory)
    samples = _load_request_samples(dataset, manifest, sample_ids)
    system = {name: {"role": "system", "content": _system_message(protocol, name)} for name in PASSES}
    # Persistent reservation shared by sessions, even if the app exits mid-request.
    directory.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "endpoint": ENDPOINT, "split": SPLIT, "passes": ["A", "B"], "seed": seed,
        "sample_ids": sample_ids, "models": MODELS, "attempt_cap": ATTEMPT_CAP,
        "dataset_id": manifest.dataset_id, "dataset_revision": manifest.dataset_revision,
        "manifest_fingerprint": manifest.manifest_fingerprint,
        "protocol_fingerprint": protocol.protocol_fingerprint,
        "max_tokens_by_pass": MAX_TOKENS, "temperature": TEMPERATURE, "service_tier": "standard",
        "reasoning_effort": REASONING_EFFORT, "response_format_by_pass": RESPONSE_FORMAT,
        "rates_as_of": RATE_DATE, "usd_per_million_tokens": RATES,
        "attempts": [], "skipped": [],
    }
    with requests.Session() as session:
        session.trust_env = False
        session.mount(ENDPOINT, HTTPAdapter(max_retries=0))
        for sample_id, model in queue:
            stop = _run_sample(session, api_key, dataset, protocol, directory, report,
                               system, sample_id, model, samples[sample_id], progress)
            if stop:
                report["status"] = "stopped"
                break
        else:
            report["status"] = "finished"
    _write_reports(directory, report)


def _api_key():
    key = os.environ.get("DEEPINFRA_API_KEY", "").strip()
    if key:
        return key
    # Streamlit may load its configured secrets lazily on the first access.
    try:
        key = st.secrets.get("DEEPINFRA_API_KEY")
    except StreamlitSecretNotFoundError:
        return ""
    return key.strip() if isinstance(key, str) else ""


def render_pilot(dataset, manifest, protocol):
    st.title("API Cost Pilot")
    st.caption("English–MENA Train · 10 samples per model · DeepInfra · Pass A and B")
    runs = {CURRENT_RUN_LABEL: REPORT_DIR}
    for label, folder in (("Structured follow-up", "live-structured"), ("Previous live report", "live")):
        previous = REPORT_DIR.with_name(folder)
        if previous != REPORT_DIR and previous.is_dir():
            runs[label] = previous
    if len(runs) > 1:
        view = st.radio("Pilot run", tuple(runs), horizontal=True, key="api_pilot_run_view")
        directory = runs[view]
    else:
        directory = REPORT_DIR
    if directory != REPORT_DIR or directory.exists():
        report_path = directory / "run.json"
        if not report_path.is_file():
            st.info("Live run reserved. Its report is pending.")
            return
        report = _read_json(report_path)
        st.caption(f"Seed {report['seed']} · {len(report['attempts'])}/{report['attempt_cap']} attempts · {report['status']}")
        if report["status"] == "running":
            st.info("Run in progress or interrupted. Refresh to read the latest saved report.")
        elif report["status"] == "stopped":
            st.warning("The run stopped early. See the last attempted request below.")
        st.dataframe(report["summary"], hide_index=True)
        if "pass_summary" in report:
            if any(row["estimated_usd_1000_dev"] is None for row in report["summary"]):
                st.info("A Dev projection needs 10 validated A+B pairs with known costs for that model.")
            st.caption("The Dev projection uses one model and averages its complete A+B pairs. "
                       "Train and Dev may differ in image size, answer length and token usage.")
            st.dataframe(report["pass_summary"], hide_index=True)
        else:
            st.info("An earlier Pass A-only run already reserved this pilot. Its report is available below.")
        st.caption("USD uses DeepInfra estimates where available and list-rate estimates otherwise. GPU charges are excluded.")
        rows = report["attempts"] + report.get("skipped", [])
        st.dataframe([
            {**row, "schema_violations": canonical_json(row["schema_violations"])}
            if row.get("schema_violations") else row for row in rows
        ], hide_index=True)
        st.download_button("Download run JSON", report_path.read_bytes(), "run.json", "application/json")
        csv_path = directory / "attempts.csv"
        if csv_path.is_file():
            st.download_button("Download requests CSV", csv_path.read_bytes(), "attempts.csv", "text/csv")
        return

    seed = st.number_input("Sampling seed", 0, 2**32 - 1, value=20261211)
    sample_ids = select_samples(manifest, seed)
    st.dataframe([{"sample_id": sample_id} for sample_id in sample_ids], hide_index=True)
    with st.expander("Preview cost assumptions", expanded=True):
        assumptions = {}
        for name, column in zip(PASSES, st.columns(2)):
            with column:
                label = f"Pass {name.upper()}"
                input_tokens = st.number_input(f"{label} assumed input tokens including image",
                                               min_value=1, value=8000, step=100)
                output_tokens = st.number_input(f"{label} assumed output tokens",
                                                min_value=1, max_value=MAX_TOKENS[name], value=512)
                assumptions[name] = (input_tokens, output_tokens)
        st.dataframe([
            {
                "model": model, **{f"{key}_usd_per_1m": rate for key, rate in RATES[model].items()},
                "estimated_usd_10_pairs": SAMPLE_COUNT * sum(
                    _rate_cost(model, input_tokens, output_tokens, 0)
                    for input_tokens, output_tokens in assumptions.values()
                ),
            }
            for model in MODELS
        ], hide_index=True)
        st.caption(f"Standard rates checked {RATE_DATE}. Preview assumes a cache miss. "
                   "Output caps per request are 1,024 tokens for Pass A and 2,048 for Pass B.")
    st.caption("Reasoning disabled by request for both models. Both passes use strict structured JSON.")
    api_key = _api_key()
    if not api_key:
        st.info("Set DEEPINFRA_API_KEY in the environment or top-level Streamlit secrets.")
    if st.button("Run live pilot · up to 40 paid requests", type="primary", disabled=not api_key):
        with st.spinner("Running the paired Pass A and B pilot…"):
            bar = st.progress(0, text="Sending requests to DeepInfra")
            try:
                run_pilot(dataset, manifest, protocol, seed, api_key, REPORT_DIR,
                          lambda completed: bar.progress(completed / ATTEMPT_CAP))
            except FileExistsError:
                st.rerun()
            except (OSError, KeyError, ValueError) as exc:
                st.error(f"Pilot stopped: {exc}")
                return
        st.rerun()
