"""One paired, Pass A-only DeepInfra cost pilot on the frozen Train pilots."""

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
from PIL import Image
from requests.adapters import HTTPAdapter

from annotation.runner import MODELS, _publish_json, _read_json, _validate_record
from annotation.sampling import DEFAULT_EDA_ROOT
from annotation.store import (
    DEFAULT_ANNOTATION_ROOT,
    DatasetRepository,
    canonical_json,
    get_pass_a_codebook_sections,
    sha256_bytes,
    strict_loads,
)

ENDPOINT = "https://api.deepinfra.com/v1/openai/chat/completions"
REPORT_DIR = DEFAULT_ANNOTATION_ROOT / "api_cost_pilot" / "live"
SPLIT = "train"
PILOT_BATCHES = ("pilot_round_1", "pilot_round_2")
SAMPLE_COUNT = 10
ATTEMPT_CAP = 20
MAX_TOKENS = 1024
TEMPERATURE = 0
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
        samples[sample_id] = [
            {"type": "text", "text": sample["question"]},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
        ]
    return samples


def _system_message(protocol):
    schema = copy.deepcopy(protocol.schemas["a"])
    # The existing record assembler adds the trusted ID after decoding.
    del schema["properties"]["sample_id"]
    schema["required"].remove("sample_id")
    sections = get_pass_a_codebook_sections(protocol.codebook_markdown)
    codebook = "\n\n".join(f"## {heading}\n{body}" for heading, body in sections)
    return "\n\n".join((
        protocol.prompts["a"],
        codebook,
        "Taxonomy registry\n" + canonical_json(protocol.taxonomy),
        "Pass A output schema\n" + canonical_json(schema),
    ))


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


def _request(session, api_key, model, sample_id, messages, schemas):
    try:
        response = session.post(
            ENDPOINT,
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model, "messages": messages, "max_tokens": MAX_TOKENS,
                "temperature": TEMPERATURE, "stream": False,
                "response_format": {"type": "json_object"},
            },
            timeout=(10, 90),
            allow_redirects=False,
        )
    except requests.RequestException:
        return {"status": "transport_error"}, True
    details = {"http_status": response.status_code}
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
            return {**details, "status": "output_limit"}, False
        record = strict_loads(choice["message"]["content"])
        record["sample_id"] = sample_id
        _validate_record("a", sample_id, record, schemas)
    except (IndexError, KeyError, TypeError, ValueError):
        return {**details, "status": "invalid_pass_a"}, False
    return {**details, "status": "valid_pass_a"}, False


def summarize(attempts):
    summary = []
    for model in MODELS:
        rows = [row for row in attempts if row["model"] == model]
        known = [row["cost_usd"] for row in rows if row["cost_usd"] is not None]
        valid = sum(row["status"] == "valid_pass_a" for row in rows)
        total = sum(known) if rows and len(known) == len(rows) else None
        per_sample = total / len(rows) if total is not None else None
        summary.append({
            "model": model,
            "attempts": len(rows),
            "valid_pass_a": valid,
            "unknown_cost_attempts": len(rows) - len(known),
            "provider_estimate_attempts": sum(row["cost_basis"] == "provider_estimate" for row in rows),
            "list_rate_estimate_attempts": sum(row["cost_basis"].startswith("list_rate") for row in rows),
            "known_cost_usd": sum(known) if known else None,
            "total_usd": total,
            "usd_per_attempted_sample": per_sample,
            "estimated_usd_1000_pass_a": per_sample * 1000 if valid == SAMPLE_COUNT and per_sample is not None else None,
        })
    return summary


def _write_reports(directory, report):
    report["summary"] = summarize(report["attempts"])
    _publish_json(directory / "run.json", report)
    temp_csv = directory / "attempts.csv.tmp"
    with temp_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[
            "model", "split", "sample_id", "seed", "status", "latency_seconds", "http_status",
            "input_tokens", "output_tokens", "cached_input_tokens", "reasoning_tokens",
            "provider_estimated_usd", "cost_usd", "cost_basis",
        ])
        writer.writeheader()
        writer.writerows(report["attempts"])
    temp_csv.replace(directory / "attempts.csv")


def run_pilot(dataset, manifest, protocol, seed, api_key, directory, progress):
    if not api_key or not manifest.sampler_verified:
        raise ValueError("A DeepInfra API key and verified public Train pilot manifests are required.")
    sample_ids = select_samples(manifest, seed)
    queue = [(sample_id, model) for sample_id in sample_ids for model in MODELS]
    if len(queue) != ATTEMPT_CAP:
        raise ValueError("The paired pilot requires exactly 20 planned attempts.")
    samples = _load_request_samples(dataset, manifest, sample_ids)
    system = {"role": "system", "content": _system_message(protocol)}
    # Persistent reservation shared by sessions, even if the app exits mid-request.
    directory.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "endpoint": ENDPOINT, "split": SPLIT, "pass": "A", "seed": seed,
        "sample_ids": sample_ids, "models": MODELS, "attempt_cap": ATTEMPT_CAP,
        "dataset_id": manifest.dataset_id, "dataset_revision": manifest.dataset_revision,
        "manifest_fingerprint": manifest.manifest_fingerprint,
        "protocol_fingerprint": protocol.protocol_fingerprint,
        "max_tokens": MAX_TOKENS, "temperature": TEMPERATURE, "service_tier": "standard",
        "rates_as_of": RATE_DATE, "usd_per_million_tokens": RATES,
        "attempts": [],
    }
    with requests.Session() as session:
        session.trust_env = False
        session.mount(ENDPOINT, HTTPAdapter(max_retries=0))
        for sample_id, model in queue:
            row = {
                "split": SPLIT, "seed": seed, "sample_id": sample_id, "model": model,
                "status": "dispatch_reserved", "latency_seconds": None, "http_status": None,
                **_usage(model, None),
            }
            report["attempts"].append(row)
            _write_reports(directory, report)
            start = perf_counter()
            result, stop = _request(
                session, api_key, model, sample_id,
                [system, {"role": "user", "content": samples[sample_id]}], protocol.schemas,
            )
            row.update(result, latency_seconds=round(perf_counter() - start, 4))
            _write_reports(directory, report)
            progress(len(report["attempts"]))
            if stop:
                report["status"] = "stopped"
                break
        else:
            report["status"] = "finished"
    _write_reports(directory, report)


def _api_key():
    # Streamlit exposes top-level secrets as environment variables at startup.
    return os.environ.get("DEEPINFRA_API_KEY", "").strip()


def render_pilot(dataset, manifest, protocol):
    st.title("API Cost Pilot")
    st.caption("English–MENA Train · 10 paired samples · DeepInfra · Pass A")
    if REPORT_DIR.exists():
        report_path = REPORT_DIR / "run.json"
        if not report_path.is_file():
            st.info("Live run reserved. Its report is pending.")
            return
        report = _read_json(report_path)
        st.caption(f"Seed {report['seed']} · {len(report['attempts'])}/{ATTEMPT_CAP} attempts · {report['status']}")
        if report["status"] == "running":
            st.info("Run in progress or interrupted. Refresh to read the latest saved report.")
        elif report["status"] == "stopped":
            st.warning("The run stopped after a provider or connection error. See the last request below.")
        st.dataframe(report["summary"], hide_index=True)
        st.caption("USD uses DeepInfra estimates where available and list-rate estimates otherwise. "
                   "The projection is for 1,000 Pass A samples with one model. GPU charges are excluded.")
        st.dataframe(report["attempts"], hide_index=True)
        st.download_button("Download run JSON", report_path.read_bytes(), "run.json", "application/json")
        csv_path = REPORT_DIR / "attempts.csv"
        if csv_path.is_file():
            st.download_button("Download requests CSV", csv_path.read_bytes(), "attempts.csv", "text/csv")
        return

    seed = st.number_input("Sampling seed", 0, 2**32 - 1, value=20261211)
    sample_ids = select_samples(manifest, seed)
    st.dataframe([{"sample_id": sample_id} for sample_id in sample_ids], hide_index=True)
    with st.expander("Preview cost assumptions", expanded=True):
        input_tokens = st.number_input("Assumed input tokens per request including image",
                                       min_value=1, value=8000, step=100)
        output_tokens = st.number_input("Assumed output tokens per request",
                                        min_value=1, max_value=MAX_TOKENS, value=512)
        st.dataframe([
            {
                "model": model, **{f"{key}_usd_per_1m": rate for key, rate in RATES[model].items()},
                "estimated_usd_10": SAMPLE_COUNT * _rate_cost(model, input_tokens, output_tokens, 0),
            }
            for model in MODELS
        ], hide_index=True)
        st.caption(f"Standard rates checked {RATE_DATE}. Preview assumes a cache miss. "
                   f"Both models receive the same prompt and image with a {MAX_TOKENS}-token output cap.")
    api_key = _api_key()
    if not api_key:
        st.info("Set DEEPINFRA_API_KEY in the environment or user-level Streamlit secrets.")
    if st.button("Run live pilot · up to 20 paid requests", type="primary", disabled=not api_key):
        with st.spinner("Running the paired Pass A pilot…"):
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
