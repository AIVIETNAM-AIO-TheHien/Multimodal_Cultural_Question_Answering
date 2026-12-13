"""One paired, two-pass DeepInfra cost pilot on the frozen Train pilots."""

from __future__ import annotations

import base64
import copy
import csv
import io
import math
import os
import random
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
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
    strict_loads,
)

ENDPOINT = "https://api.deepinfra.com/v1/openai/chat/completions"
REPORT_DIR = DEFAULT_ANNOTATION_ROOT / "api_cost_pilot" / "live-strict-ab"
CURRENT_RUN_LABEL = "Strict A+B live pilot"
RESUMED_RUN_LABEL = f"{CURRENT_RUN_LABEL} (resumed)"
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
CSV_FIELDNAMES = [
    "model", "split", "sample_id", "seed", "pass", "attempted", "status", "latency_seconds", "http_status",
    "input_tokens", "output_tokens", "cached_input_tokens", "reasoning_tokens",
    "provider_estimated_usd", "cost_usd", "cost_basis", "diagnostic", "error_scope", "error_type",
    "schema_violations", "record_sha256", "record_provenance_sha256", "reserved_at",
]
CONSECUTIVE_TRANSPORT_ERROR_LIMIT = 2
_FATAL_STOP_REASONS = frozenset({
    "auth_error",
    "billing_error",
    "model_or_config_error",
    "unexpected_model",
    "request_config_error",
    "config_error",
})
_FATAL_HTTP_STATUSES = frozenset({400, 401, 402, 403, 404, 405, 422})
_CONFIG_REQUEST_EXCEPTIONS = (
    requests.exceptions.InvalidURL,
    requests.exceptions.MissingSchema,
    requests.exceptions.InvalidSchema,
    requests.exceptions.URLRequired,
    requests.exceptions.InvalidHeader,
)
_PROCESS_LOCKS_GUARD = threading.Lock()
_PROCESS_LOCKS: dict[Path, threading.Lock] = {}


class PilotLockError(RuntimeError):
    """Raised when another session or process already holds a pilot run lock."""


class PilotWriteError(OSError):
    """Raised when writing pilot reports fails; exposes only a safe exception type."""

    def __init__(self, error_type: str):
        self.error_type = error_type
        super().__init__(f"Report write failed ({error_type}).")


class PilotPlanChangedError(ValueError):
    """Raised when the resume plan changed after preview and requires fresh confirmation."""


def _safe_error_type(exc: BaseException) -> str:
    """Return only an ASCII identifier exception class name, never raw messages or keys."""
    name = type(exc).__name__
    if isinstance(name, str) and name.isascii() and name.isidentifier() and len(name) <= 64:
        return name
    return "Exception"


def _is_sha256_hex(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in "0123456789abcdef" for ch in value)


def default_resume_dir(source_dir: Path) -> Path:
    source_dir = Path(source_dir)
    return source_dir.with_name(f"{source_dir.name}-resume")


def _resolve_canonical_resume_dir(source_dir: Path, resume_dir: Path | None = None) -> Path:
    source_dir = Path(source_dir)
    canonical = default_resume_dir(source_dir)
    if resume_dir is not None and Path(resume_dir).resolve() != canonical.resolve():
        raise ValueError("Resume directory must match the canonical resume path for this run.")
    if canonical.resolve() == source_dir.resolve():
        raise ValueError("Resume directory must be separate from the original report directory.")
    return canonical


def _run_lock_path(source_dir: Path) -> Path:
    source_dir = Path(source_dir)
    return (source_dir.parent / f".{source_dir.name}.lock").resolve()


def _run_ledger_path(source_dir: Path) -> Path:
    source_dir = Path(source_dir)
    return (source_dir.parent / f".{source_dir.name}.ledger.json").resolve()


@contextmanager
def _acquire_lock_file(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with _PROCESS_LOCKS_GUARD:
        thread_lock = _PROCESS_LOCKS.setdefault(lock_path, threading.Lock())
    if not thread_lock.acquire(blocking=False):
        raise PilotLockError("Another session is already running this pilot.")
    lock_file = None
    os_locked = False
    try:
        lock_file = lock_path.open("a+b")
        if lock_file.tell() == 0:
            lock_file.write(b"\0")
            lock_file.flush()
        lock_file.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            os_locked = True
        except OSError as exc:
            raise PilotLockError("Another process is already running this pilot.") from exc
        yield
    finally:
        if lock_file is not None:
            if os_locked:
                try:
                    if os.name == "nt":
                        import msvcrt

                        lock_file.seek(0)
                        msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
            lock_file.close()
        thread_lock.release()


@contextmanager
def _lock_run(source_dir: Path):
    with _acquire_lock_file(_run_lock_path(Path(source_dir))):
        yield


def _is_run_locked(source_dir: Path) -> bool:
    lock_path = _run_lock_path(Path(source_dir))
    with _PROCESS_LOCKS_GUARD:
        thread_lock = _PROCESS_LOCKS.get(lock_path)
    if thread_lock is not None and thread_lock.locked():
        return True
    if not lock_path.exists():
        return False
    try:
        with _acquire_lock_file(lock_path):
            return False
    except PilotLockError:
        return True
    except OSError:
        return False


def _attempt_key(row) -> tuple[str, str, str, str]:
    return (row["model"], row["split"], row["sample_id"], str(row["pass"]).upper())


def _attempt_key_str(key: tuple[str, str, str, str]) -> str:
    return "|".join(key)


def _record_binding_hash(report, model: str, split: str, sample_id: str, pass_letter: str, record_sha256: str) -> str:
    return sha256_bytes(canonical_json({
        "manifest_fingerprint": report["manifest_fingerprint"],
        "protocol_fingerprint": report["protocol_fingerprint"],
        "dataset_id": report["dataset_id"],
        "dataset_revision": report["dataset_revision"],
        "seed": report["seed"],
        "model": model,
        "split": split,
        "sample_id": sample_id,
        "pass": pass_letter.upper(),
        "record_sha256": record_sha256,
    }).encode("utf-8"))


def _pair_record_dir(records_root: Path, model: str, split: str, sample_id: str) -> Path:
    return records_root / model / split / sha256_bytes(sample_id.encode("utf-8"))


def _classify_request_exception(exc: requests.RequestException) -> tuple[dict, bool]:
    error_type = _safe_error_type(exc)
    if isinstance(exc, _CONFIG_REQUEST_EXCEPTIONS):
        return {
            "status": "config_error",
            "diagnostic": "request_config_error",
            "error_scope": "run",
            "error_type": error_type,
        }, True
    return {
        "status": "transport_error",
        "diagnostic": "transport_error",
        "error_scope": "pair",
        "error_type": error_type,
    }, False


def _classify_http_status(status_code: int) -> tuple[str, str, bool]:
    if status_code in (401, 403):
        return "auth_error", "run", True
    if status_code == 402:
        return "billing_error", "run", True
    if status_code == 429:
        return "rate_limit", "run", True
    if status_code == 408:
        return "request_timeout", "pair", False
    if 500 <= status_code <= 599:
        return "server_error", "pair", False
    return "model_or_config_error", "run", True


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
    except requests.RequestException as exc:
        classification, stop = _classify_request_exception(exc)
        return {
            **_usage(model, None),
            **classification,
            "latency_seconds": round(perf_counter() - start, 4),
        }, stop
    details = {"http_status": response.status_code, "latency_seconds": round(perf_counter() - start, 4)}
    try:
        body = _object(response.json())
    except ValueError:
        body = {}
    details.update(_usage(model, body.get("usage")))
    if response.status_code != 200:
        diagnostic, error_scope, stop = _classify_http_status(response.status_code)
        return {
            **details,
            "status": "http_error",
            "diagnostic": diagnostic,
            "error_scope": error_scope,
            "error_type": None,
        }, stop
    if body.get("model") != model:
        # The returned model may be untrusted, so log only the fact of the mismatch.
        return {
            **details, **_usage(model, None),
            "status": "unexpected_model",
            "diagnostic": "unexpected_model",
            "error_scope": "run",
            "error_type": None,
        }, True
    try:
        choice = body["choices"][0]
        if choice["finish_reason"] == "length":
            diagnostic = "reasoning_consumed_output" if (
                details["reasoning_tokens"] and details["reasoning_tokens"] == details["output_tokens"]
            ) else "output_truncated"
            return {
                **details,
                "status": "output_limit",
                "diagnostic": diagnostic,
                "error_scope": "pair",
                "error_type": None,
            }, False
        content = choice["message"]["content"]
    except (IndexError, KeyError, TypeError):
        return {
            **details,
            "status": f"invalid_pass_{name}",
            "diagnostic": "missing_response_content",
            "error_scope": "pair",
            "error_type": None,
        }, False
    if content is None or (isinstance(content, str) and not content.strip()):
        return {
            **details,
            "status": f"invalid_pass_{name}",
            "diagnostic": "empty_content",
            "error_scope": "pair",
            "error_type": None,
        }, False
    try:
        record = _decode_record(content, sample_id)
    except (TypeError, ValueError):
        return {
            **details,
            "status": f"invalid_pass_{name}",
            "diagnostic": "invalid_json_object",
            "error_scope": "pair",
            "error_type": None,
        }, False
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
            "error_scope": "pair", "error_type": None, "schema_violations": violations,
        }, False
    record_sha256 = None
    if path is not None:
        try:
            _publish_json(path, record)
            record_sha256 = sha256_bytes(path.read_bytes())
        except OSError as exc:
            return {
                **details,
                "status": "local_write_error",
                "diagnostic": "record_write_error",
                "error_scope": "run",
                "error_type": _safe_error_type(exc),
            }, True
    return {
        **details,
        "status": f"valid_pass_{name}",
        "diagnostic": None,
        "error_scope": None,
        "error_type": None,
        "record_sha256": record_sha256,
    }, False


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
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    report["summary"], report["pass_summary"] = summarize(report["attempts"], len(report["sample_ids"]))
    _publish_json(directory / "run.json", report)
    temp_path = None
    try:
        with NamedTemporaryFile(
            mode="w",
            dir=directory,
            suffix=".csv.tmp",
            newline="",
            encoding="utf-8",
            delete=False,
        ) as file:
            temp_path = Path(file.name)
            writer = csv.DictWriter(file, fieldnames=CSV_FIELDNAMES, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(
                {**row, "schema_violations": canonical_json(row["schema_violations"])}
                if row.get("schema_violations") is not None else row
                for row in report["attempts"]
            )
            writer.writerows(report["skipped"])
            file.flush()
            os.fsync(file.fileno())
        temp_path.replace(directory / "attempts.csv")
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _safe_write_reports(directory, report):
    try:
        _write_reports(directory, report)
    except OSError as exc:
        raise PilotWriteError(_safe_error_type(exc)) from exc


def _find_saved_record(record_roots, model, split, sample_id, name):
    filename = f"pass_{name}.json"
    for root in record_roots:
        if root is None:
            continue
        root_path = Path(root)
        if not root_path.is_dir():
            continue
        candidate = _pair_record_dir(root_path, model, split, sample_id) / filename
        if not candidate.exists() or candidate.is_symlink() or not candidate.is_file():
            continue
        try:
            resolved_root = root_path.resolve(strict=True)
            resolved_candidate = candidate.resolve(strict=True)
            resolved_candidate.relative_to(resolved_root)
            return resolved_candidate, resolved_candidate.read_bytes()
        except (OSError, ValueError):
            continue
    return None


def _verify_saved_pass_a(attempt_a, report, record_roots, model, split, sample_id, protocol, ledger=None):
    if (
        not isinstance(attempt_a, dict)
        or attempt_a.get("status") != "valid_pass_a"
        or attempt_a.get("model") != model
        or attempt_a.get("split") != split
        or attempt_a.get("sample_id") != sample_id
        or str(attempt_a.get("pass", "")).upper() != "A"
        or attempt_a.get("seed") != report.get("seed")
    ):
        return False, "pass_a_not_valid"
    expected_sha256 = attempt_a.get("record_sha256")
    expected_binding = attempt_a.get("record_provenance_sha256")
    if not _is_sha256_hex(expected_sha256) or not _is_sha256_hex(expected_binding):
        return False, "missing_pass_a_provenance_hash"
    computed_binding = _record_binding_hash(report, model, split, sample_id, "A", expected_sha256)
    if expected_binding != computed_binding:
        return False, "pass_a_provenance_mismatch"
    if isinstance(ledger, dict):
        ledger_entry = ledger.get("record_hashes", {}).get(_attempt_key_str((model, split, sample_id, "A")))
        if ledger_entry is not None and (
            ledger_entry.get("record_sha256") != expected_sha256
            or ledger_entry.get("record_provenance_sha256") != expected_binding
        ):
            return False, "pass_a_provenance_mismatch"
    found = _find_saved_record(record_roots, model, split, sample_id, "a")
    if found is None:
        return False, "missing_saved_pass_a"
    _path, raw_bytes = found
    if sha256_bytes(raw_bytes) != expected_sha256:
        return False, "pass_a_provenance_mismatch"
    try:
        record = strict_loads(raw_bytes.decode("utf-8"))
        if (
            not isinstance(record, dict)
            or record.get("pass") != "A"
            or record.get("taxonomy_version") != protocol.taxonomy_version
        ):
            return False, "invalid_saved_pass_a"
        _validate_record("a", sample_id, record, protocol.schemas)
    except (AnnotationStoreError, KeyError, OSError, TypeError, UnicodeDecodeError, ValueError):
        return False, "invalid_saved_pass_a"
    return True, None


def _new_attempt_row(seed, model, sample_id, name):
    return {
        "split": SPLIT,
        "seed": seed,
        "sample_id": sample_id,
        "model": model,
        "pass": name.upper(),
        "attempted": True,
        "status": "dispatch_reserved",
        "reserved_at": datetime.now(timezone.utc).isoformat(),
        "latency_seconds": None,
        "http_status": None,
        **_usage(model, None),
        "diagnostic": None,
        "error_scope": None,
        "error_type": None,
        "schema_violations": None,
        "record_sha256": None,
        "record_provenance_sha256": None,
    }


def _new_skipped_row(seed, model, sample_id, status, *, diagnostic=None, error_type=None):
    return {
        "split": SPLIT,
        "seed": seed,
        "sample_id": sample_id,
        "model": model,
        "pass": "B",
        "attempted": False,
        "status": status,
        "reserved_at": None,
        "latency_seconds": None,
        "http_status": None,
        **_usage(model, None),
        "diagnostic": diagnostic,
        "error_scope": None,
        "error_type": error_type,
        "schema_violations": None,
        "record_sha256": None,
        "record_provenance_sha256": None,
    }


def _normalize_interrupted_attempt(row):
    normalized = copy.deepcopy(row)
    if normalized.get("status") == "dispatch_reserved":
        normalized.update({
            **_usage(normalized["model"], None),
            "status": "unknown",
            "diagnostic": "interrupted_dispatch",
            "error_scope": "pair",
            "error_type": normalized.get("error_type"),
            "latency_seconds": None,
            "http_status": None,
        })
    return normalized


def _detect_fatal_stop_reason(report) -> str | None:
    if not isinstance(report, dict):
        return None
    stop_reason = report.get("stop_reason")
    if stop_reason in _FATAL_STOP_REASONS:
        return stop_reason
    for row in report.get("attempts", []):
        if not isinstance(row, dict):
            continue
        status = row.get("status")
        diagnostic = row.get("diagnostic")
        if status in {"unexpected_model", "config_error"}:
            return diagnostic or status
        if diagnostic in _FATAL_STOP_REASONS:
            return diagnostic
        http_status = row.get("http_status")
        if type(http_status) is int:
            if http_status in (401, 403):
                return "auth_error"
            if http_status == 402:
                return "billing_error"
            if http_status in _FATAL_HTTP_STATUSES or (300 <= http_status < 400):
                return "model_or_config_error"
    return None


def _read_ledger(source_dir: Path) -> tuple[dict | None, str | None]:
    ledger_path = _run_ledger_path(source_dir)
    if not ledger_path.exists():
        return None, None
    try:
        raw_bytes = ledger_path.read_bytes()
        ledger = strict_loads(raw_bytes.decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise ValueError("Cumulative attempt ledger is unreadable or corrupted.") from exc
    if not isinstance(ledger, dict) or ledger.get("version") != 1:
        raise ValueError("Cumulative attempt ledger format is invalid.")
    return ledger, sha256_bytes(raw_bytes)


def _build_ledger_payload(source_dir: Path, report: dict, *, source_report_sha256: str | None, resume_started: bool) -> dict:
    dispatched_keys = [list(_attempt_key(row)) for row in report["attempts"]]
    record_hashes = {}
    for row in report["attempts"]:
        rec_sha = row.get("record_sha256")
        rec_bind = row.get("record_provenance_sha256")
        if _is_sha256_hex(rec_sha) and _is_sha256_hex(rec_bind):
            record_hashes[_attempt_key_str(_attempt_key(row))] = {
                "record_sha256": rec_sha,
                "record_provenance_sha256": rec_bind,
            }
    return {
        "version": 1,
        "run_name": Path(source_dir).name,
        "seed": report["seed"],
        "manifest_fingerprint": report["manifest_fingerprint"],
        "protocol_fingerprint": report["protocol_fingerprint"],
        "dataset_id": report["dataset_id"],
        "dataset_revision": report["dataset_revision"],
        "attempt_cap": report["attempt_cap"],
        "source_report_sha256": source_report_sha256,
        "resume_started": bool(resume_started),
        "dispatched_keys": dispatched_keys,
        "record_hashes": record_hashes,
    }


def _sync_ledger(source_dir: Path, report: dict, *, source_report_sha256: str | None, resume_started: bool) -> None:
    payload = _build_ledger_payload(
        source_dir,
        report,
        source_report_sha256=source_report_sha256,
        resume_started=resume_started,
    )
    try:
        _publish_json(_run_ledger_path(source_dir), payload)
    except OSError as exc:
        raise PilotWriteError(_safe_error_type(exc)) from exc


def _validate_against_ledger(
    source_dir: Path,
    source_report: dict,
    source_sha256: str,
    prior_resume_report: dict | None,
    ledger: dict | None,
    manifest,
    protocol,
) -> None:
    source_keys = [list(_attempt_key(row)) for row in source_report["attempts"]]
    if prior_resume_report is not None:
        prior_keys = [list(_attempt_key(row)) for row in prior_resume_report["attempts"]]
        if len(prior_keys) < len(source_keys) or prior_keys[:len(source_keys)] != source_keys:
            raise ValueError("Resume checkpoint regressed behind the original source report.")

    if ledger is None:
        return

    if (
        ledger.get("run_name") != Path(source_dir).name
        or ledger.get("seed") != source_report["seed"]
        or ledger.get("manifest_fingerprint") != manifest.manifest_fingerprint
        or ledger.get("protocol_fingerprint") != protocol.protocol_fingerprint
        or ledger.get("dataset_id") != manifest.dataset_id
        or ledger.get("dataset_revision") != manifest.dataset_revision
        or ledger.get("attempt_cap") != ATTEMPT_CAP
    ):
        raise ValueError("Cumulative attempt ledger provenance does not match the current run.")

    ledger_source_sha = ledger.get("source_report_sha256")
    if ledger_source_sha is not None and ledger_source_sha != source_sha256:
        raise ValueError("Original source report hash changed relative to the cumulative ledger.")

    resume_started = bool(ledger.get("resume_started"))
    if resume_started and prior_resume_report is None:
        raise ValueError("Resume checkpoint is missing while the cumulative ledger records prior resume state.")

    active_report = prior_resume_report if prior_resume_report is not None else source_report
    active_keys = [list(_attempt_key(row)) for row in active_report["attempts"]]
    ledger_keys = ledger.get("dispatched_keys")
    if not isinstance(ledger_keys, list) or len(ledger_keys) > ATTEMPT_CAP:
        raise ValueError("Cumulative attempt ledger contains invalid dispatched_keys.")
    if len(active_keys) < len(ledger_keys) or active_keys[:len(ledger_keys)] != ledger_keys:
        raise ValueError("Checkpoint regressed or is missing attempts recorded in the cumulative ledger.")

    record_hashes = ledger.get("record_hashes")
    if not isinstance(record_hashes, dict):
        raise ValueError("Cumulative attempt ledger contains invalid record_hashes.")
    active_by_key = {_attempt_key_str(_attempt_key(row)): row for row in active_report["attempts"]}
    for key_str, expected in record_hashes.items():
        row = active_by_key.get(key_str)
        if (
            row is None
            or not isinstance(expected, dict)
            or row.get("record_sha256") != expected.get("record_sha256")
            or row.get("record_provenance_sha256") != expected.get("record_provenance_sha256")
        ):
            raise ValueError("Checkpoint record provenance regressed against the cumulative ledger.")


def _view_report(report: dict, *, locked: bool) -> tuple[dict, bool]:
    """Return a display-safe copy where stale dispatch_reserved rows render as unknown when unlocked."""
    attempts = report.get("attempts")
    if locked or not isinstance(attempts, list):
        return report, False
    has_stale = any(isinstance(row, dict) and row.get("status") == "dispatch_reserved" for row in attempts)
    if not has_stale:
        return report, False
    view = copy.deepcopy(report)
    view["attempts"] = [_normalize_interrupted_attempt(row) for row in view["attempts"]]
    attempts_by_key = {_attempt_key(row): row for row in view["attempts"] if isinstance(row, dict) and "model" in row}
    skipped = list(view.get("skipped", []))
    seen_skipped = {_attempt_key(row) for row in skipped if isinstance(row, dict) and "model" in row}
    for row in view["attempts"]:
        if (
            isinstance(row, dict)
            and row.get("status") == "unknown"
            and str(row.get("pass", "")).upper() == "A"
            and "model" in row
            and "sample_id" in row
        ):
            key_b = (row["model"], row["split"], row["sample_id"], "B")
            if key_b not in attempts_by_key and key_b not in seen_skipped:
                seen_skipped.add(key_b)
                skipped.append(
                    _new_skipped_row(
                        view["seed"],
                        row["model"],
                        row["sample_id"],
                        "blocked_by_pass_a",
                        diagnostic="interrupted_dispatch",
                    )
                )
    view["skipped"] = skipped
    if "sample_ids" in view:
        view["summary"], view["pass_summary"] = summarize(view["attempts"], len(view["sample_ids"]))
    return view, True


def _validate_source_report(report, manifest, protocol):
    if not isinstance(report, dict):
        raise ValueError("Source pilot report must be a JSON object.")
    if report.get("endpoint") != ENDPOINT:
        raise ValueError("Source pilot endpoint does not match current configuration.")
    if report.get("split") != SPLIT:
        raise ValueError("Source pilot split does not match current configuration.")
    if report.get("passes") != ["A", "B"]:
        raise ValueError("Source pilot passes do not match paired A+B configuration.")
    if tuple(report.get("models") or ()) != MODELS:
        raise ValueError("Source pilot models do not match current configuration.")
    if report.get("attempt_cap") != ATTEMPT_CAP:
        raise ValueError("Source pilot attempt cap does not match cumulative cap 40.")
    if "dataset_id" not in report or report.get("dataset_id") != manifest.dataset_id:
        raise ValueError("Source pilot dataset_id does not match the frozen manifest.")
    if "dataset_revision" not in report or report.get("dataset_revision") != manifest.dataset_revision:
        raise ValueError("Source pilot dataset_revision does not match the frozen manifest.")
    if report.get("manifest_fingerprint") != manifest.manifest_fingerprint:
        raise ValueError("Source pilot manifest_fingerprint does not match the frozen manifest.")
    if report.get("protocol_fingerprint") != protocol.protocol_fingerprint:
        raise ValueError("Source pilot protocol_fingerprint does not match the current protocol.")
    if report.get("max_tokens_by_pass") != MAX_TOKENS:
        raise ValueError("Source pilot max_tokens_by_pass does not match current configuration.")
    if report.get("temperature") != TEMPERATURE:
        raise ValueError("Source pilot temperature does not match current configuration.")
    if report.get("service_tier") != "standard":
        raise ValueError("Source pilot service_tier does not match current configuration.")
    if report.get("reasoning_effort") != REASONING_EFFORT:
        raise ValueError("Source pilot reasoning_effort does not match current configuration.")
    if report.get("response_format_by_pass") != RESPONSE_FORMAT:
        raise ValueError("Source pilot response_format_by_pass does not match current configuration.")

    seed = report.get("seed")
    if type(seed) is not int or seed < 0:
        raise ValueError("Source pilot seed is invalid.")
    expected_ids = select_samples(manifest, seed)
    if report.get("sample_ids") != expected_ids:
        raise ValueError("Source pilot sample_ids do not match the deterministic seed selection.")

    attempts = report.get("attempts")
    skipped = report.get("skipped", [])
    if not isinstance(attempts, list) or not isinstance(skipped, list):
        raise ValueError("Source pilot attempts and skipped fields must be lists.")
    if len(attempts) > ATTEMPT_CAP:
        raise ValueError("Source pilot attempts exceed cumulative cap.")

    valid_ids = set(expected_ids)
    valid_models = set(MODELS)
    seen_keys = set()
    for row in attempts:
        if not isinstance(row, dict):
            raise ValueError("Source pilot contains a non-object attempt entry.")
        model = row.get("model")
        split = row.get("split")
        sample_id = row.get("sample_id")
        pass_name = str(row.get("pass", "")).upper()
        if (
            model not in valid_models
            or split != SPLIT
            or sample_id not in valid_ids
            or pass_name not in {"A", "B"}
            or row.get("seed") != seed
        ):
            raise ValueError("Source pilot contains an attempt outside the verified run provenance.")
        key = (model, split, sample_id, pass_name)
        if key in seen_keys:
            raise ValueError("Source pilot contains duplicate attempt entries for the same (model, split, sample_id, pass).")
        seen_keys.add(key)

    for row in skipped:
        if not isinstance(row, dict):
            raise ValueError("Source pilot contains a non-object skipped entry.")
        model = row.get("model")
        split = row.get("split")
        sample_id = row.get("sample_id")
        pass_name = str(row.get("pass", "")).upper()
        if (
            model not in valid_models
            or split != SPLIT
            or sample_id not in valid_ids
            or pass_name not in {"A", "B"}
            or row.get("seed") != seed
        ):
            raise ValueError("Source pilot contains a skipped entry outside the verified run provenance.")


def plan_resume(source_dir, manifest, protocol, *, resume_dir=None):
    """Validate canonical path, ledger monotonicity, and provenance; compute resume plan and hash without side effects."""
    source_dir = Path(source_dir)
    canonical_resume_dir = _resolve_canonical_resume_dir(source_dir, resume_dir)

    source_report_path = source_dir / "run.json"
    if not source_report_path.is_file():
        raise FileNotFoundError(source_report_path)
    source_bytes = source_report_path.read_bytes()
    source_sha256 = sha256_bytes(source_bytes)
    source_report = strict_loads(source_bytes.decode("utf-8"))
    _validate_source_report(source_report, manifest, protocol)

    ledger, ledger_sha256 = _read_ledger(source_dir)

    prior_resume_sha256 = None
    prior_resume_report = None
    prior_resume_path = canonical_resume_dir / "run.json"
    if prior_resume_path.is_file():
        prior_bytes = prior_resume_path.read_bytes()
        prior_resume_sha256 = sha256_bytes(prior_bytes)
        prior_resume_report = strict_loads(prior_bytes.decode("utf-8"))
        if not isinstance(prior_resume_report, dict) or prior_resume_report.get("source_report_sha256") != source_sha256:
            raise ValueError("Existing resume report does not match the original source report hash.")
        _validate_source_report(prior_resume_report, manifest, protocol)
        if prior_resume_report.get("seed") != source_report["seed"]:
            raise ValueError("Existing resume report seed differs from the original source report.")

    _validate_against_ledger(
        source_dir,
        source_report,
        source_sha256,
        prior_resume_report,
        ledger,
        manifest,
        protocol,
    )

    base_report = prior_resume_report if prior_resume_report is not None else source_report
    record_roots = (canonical_resume_dir / "records", source_dir / "records")
    attempts = [_normalize_interrupted_attempt(row) for row in base_report["attempts"]]
    attempts_by_key = {_attempt_key(row): row for row in attempts}

    skipped = []
    seen_skipped = set()
    for row in base_report.get("skipped", []):
        key = _attempt_key(row)
        if key in attempts_by_key or key in seen_skipped:
            continue
        seen_skipped.add(key)
        skipped.append(copy.deepcopy(row))

    seed = base_report["seed"]
    blocked_stop_reason = _detect_fatal_stop_reason(base_report) or _detect_fatal_stop_reason(source_report)
    pending = []
    pending_passes = []
    for sample_id in base_report["sample_ids"]:
        for model in MODELS:
            attempt_a = attempts_by_key.get((model, SPLIT, sample_id, "A"))
            attempt_b = attempts_by_key.get((model, SPLIT, sample_id, "B"))
            key_b = (model, SPLIT, sample_id, "B")

            if attempt_a is None:
                if attempt_b is not None:
                    raise ValueError("Corrupted pilot report: Pass B attempt exists without Pass A.")
                if blocked_stop_reason is None:
                    pending.append((sample_id, model, ("a", "b")))
                    pending_passes.append((model, SPLIT, sample_id, "A"))
                    pending_passes.append((model, SPLIT, sample_id, "B"))
                continue

            if attempt_a.get("status") != "valid_pass_a":
                # Dispatched Pass A did not validate (failed/transport/unknown) -> never auto-retry, block Pass B.
                if attempt_b is None and key_b not in seen_skipped:
                    seen_skipped.add(key_b)
                    skipped.append(
                        _new_skipped_row(
                            seed,
                            model,
                            sample_id,
                            "blocked_by_pass_a",
                            diagnostic=attempt_a.get("diagnostic"),
                        )
                    )
                continue

            if attempt_b is not None:
                # Pass B was already dispatched (valid, failed, or unknown) -> preserve and never auto-retry.
                continue

            pass_a_ok, reason = _verify_saved_pass_a(
                attempt_a, base_report, record_roots, model, SPLIT, sample_id, protocol, ledger=ledger
            )
            if pass_a_ok:
                if blocked_stop_reason is None:
                    pending.append((sample_id, model, ("b",)))
                    pending_passes.append((model, SPLIT, sample_id, "B"))
            elif key_b not in seen_skipped:
                seen_skipped.add(key_b)
                skipped.append(
                    _new_skipped_row(
                        seed,
                        model,
                        sample_id,
                        "blocked_by_pass_a",
                        diagnostic=reason,
                    )
                )

    remaining_budget = max(0, ATTEMPT_CAP - len(attempts))
    max_new_requests = 0 if blocked_stop_reason is not None else min(len(pending_passes), remaining_budget)
    planned_requests = [
        {"model": model, "split": split, "sample_id": sample_id, "pass": pass_letter}
        for model, split, sample_id, pass_letter in pending_passes[:max_new_requests]
    ]
    plan_sha256 = sha256_bytes(canonical_json({
        "source_report_sha256": source_sha256,
        "prior_resume_report_sha256": prior_resume_sha256,
        "ledger_sha256": ledger_sha256,
        "manifest_fingerprint": manifest.manifest_fingerprint,
        "protocol_fingerprint": protocol.protocol_fingerprint,
        "dataset_id": manifest.dataset_id,
        "dataset_revision": manifest.dataset_revision,
        "seed": seed,
        "attempt_cap": ATTEMPT_CAP,
        "existing_attempt_count": len(attempts),
        "blocked_stop_reason": blocked_stop_reason,
        "max_new_requests": max_new_requests,
        "planned_requests": planned_requests,
    }).encode("utf-8"))

    return {
        "canonical_resume_dir": canonical_resume_dir,
        "source_report_sha256": source_sha256,
        "prior_resume_report_sha256": prior_resume_sha256,
        "ledger_sha256": ledger_sha256,
        "ledger": ledger,
        "source_report": source_report,
        "base_report": base_report,
        "attempts": attempts,
        "skipped": skipped,
        "pending": pending,
        "pending_passes": pending_passes,
        "planned_requests": planned_requests,
        "remaining_budget": remaining_budget,
        "max_new_requests": max_new_requests,
        "resumable": blocked_stop_reason is None,
        "blocked_stop_reason": blocked_stop_reason,
        "plan_sha256": plan_sha256,
        "record_roots": record_roots,
    }


def _execute_queue(
    session,
    api_key,
    dataset,
    protocol,
    source_dir,
    output_dir,
    report,
    system,
    samples,
    pending,
    record_roots,
    write_records_root,
    progress,
    *,
    source_report_sha256=None,
    resume_started=False,
    ledger=None,
    scratch_records=None,
):
    attempt_cap = min(int(report["attempt_cap"]), ATTEMPT_CAP)
    seen_attempts = {_attempt_key(row) for row in report["attempts"]}
    seen_skipped = {_attempt_key(row) for row in report["skipped"]}
    attempts_by_key = {_attempt_key(row): row for row in report["attempts"]}
    stopped_early = False
    consecutive_transport_errors = 0

    for sample_id, model, passes in pending:
        image, blind_content = samples[sample_id]
        pair_dir = _pair_record_dir(write_records_root, model, SPLIT, sample_id)
        for name in passes:
            key = (model, SPLIT, sample_id, name.upper())
            if key in seen_attempts:
                continue

            if len(report["attempts"]) >= attempt_cap:
                report["status"] = "stopped"
                report["stop_reason"] = "attempt_cap_reached"
                report["stop_error_type"] = None
                stopped_early = True
                break

            content = blind_content
            if name == "b":
                attempt_a = attempts_by_key.get((model, SPLIT, sample_id, "A"))
                pass_a_ok, reason = _verify_saved_pass_a(
                    attempt_a, report, record_roots, model, SPLIT, sample_id, protocol, ledger=ledger
                )
                if not pass_a_ok:
                    if key not in seen_skipped:
                        seen_skipped.add(key)
                        report["skipped"].append(
                            _new_skipped_row(
                                report["seed"],
                                model,
                                sample_id,
                                "blocked_by_pass_a",
                                diagnostic=reason,
                            )
                        )
                        try:
                            _safe_write_reports(output_dir, report)
                        except PilotWriteError as exc:
                            report["status"] = "stopped"
                            report["stop_reason"] = "report_write_error"
                            report["stop_error_type"] = exc.error_type
                            stopped_early = True
                    break
                try:
                    reference = dataset._load_reference_input(sample_id, SPLIT)
                    if reference["image"] != image or reference["question"] != blind_content[0]["text"]:
                        raise ValueError("Pass B sample differs from the verified Pass A input.")
                except (AnnotationStoreError, KeyError, OSError, TypeError, ValueError) as exc:
                    if key not in seen_skipped:
                        seen_skipped.add(key)
                        report["skipped"].append(
                            _new_skipped_row(
                                report["seed"],
                                model,
                                sample_id,
                                "pass_b_input_error",
                                diagnostic="pass_b_input_error",
                                error_type=_safe_error_type(exc),
                            )
                        )
                        try:
                            _safe_write_reports(output_dir, report)
                        except PilotWriteError as write_exc:
                            report["status"] = "stopped"
                            report["stop_reason"] = "report_write_error"
                            report["stop_error_type"] = write_exc.error_type
                            stopped_early = True
                    break
                content = [*blind_content, {
                    "type": "text", "text": "Official reference answer:\n" + reference["reference_answer"],
                }]

            row = _new_attempt_row(report["seed"], model, sample_id, name)
            report["skipped"] = [r for r in report["skipped"] if _attempt_key(r) != key]
            seen_skipped.discard(key)
            report["attempts"].append(row)
            seen_attempts.add(key)
            attempts_by_key[key] = row
            try:
                _safe_write_reports(output_dir, report)
            except PilotWriteError as exc:
                # Reservation was not persisted and POST was never dispatched.
                report["attempts"].pop()
                seen_attempts.discard(key)
                attempts_by_key.pop(key, None)
                report["status"] = "stopped"
                report["stop_reason"] = "report_write_error"
                report["stop_error_type"] = exc.error_type
                stopped_early = True
                break
            try:
                _sync_ledger(
                    source_dir,
                    report,
                    source_report_sha256=source_report_sha256,
                    resume_started=resume_started,
                )
            except PilotWriteError as exc:
                # Report reservation was persisted; mark it unknown and stop before POST.
                row.update({
                    **_usage(model, None),
                    "status": "unknown",
                    "diagnostic": "reservation_ledger_error",
                    "error_scope": "run",
                    "error_type": exc.error_type,
                })
                if name == "a":
                    key_b = (model, SPLIT, sample_id, "B")
                    if key_b not in seen_skipped:
                        seen_skipped.add(key_b)
                        report["skipped"].append(
                            _new_skipped_row(
                                report["seed"],
                                model,
                                sample_id,
                                "blocked_by_pass_a",
                                diagnostic="reservation_ledger_error",
                            )
                        )
                report["status"] = "stopped"
                report["stop_reason"] = "report_write_error"
                report["stop_error_type"] = exc.error_type
                stopped_early = True
                break

            # A still needs a persisted validation gate in a metadata-only smoke.
            record_path = None if name == "b" and scratch_records is not None else pair_dir / f"pass_{name}.json"
            result, stop = _request(
                session, api_key, model, sample_id, name,
                [system[name], {"role": "user", "content": content}],
                protocol.schemas, record_path,
            )
            if result.get("status") == f"valid_pass_{name}" and _is_sha256_hex(result.get("record_sha256")):
                result["record_provenance_sha256"] = _record_binding_hash(
                    report, model, SPLIT, sample_id, name.upper(), result["record_sha256"]
                )
            row.update(result)
            if row["status"] == "transport_error":
                consecutive_transport_errors += 1
                if consecutive_transport_errors >= CONSECUTIVE_TRANSPORT_ERROR_LIMIT:
                    row["error_scope"] = "run"
                    row["diagnostic"] = "repeated_transport_error"
                    stop = True
            elif row.get("http_status") == 200:
                consecutive_transport_errors = 0

            invalid = row["status"] != f"valid_pass_{name}"
            if name == "a" and invalid:
                key_b = (model, SPLIT, sample_id, "B")
                if key_b not in seen_skipped:
                    seen_skipped.add(key_b)
                    report["skipped"].append(
                        _new_skipped_row(
                            report["seed"],
                            model,
                            sample_id,
                            "blocked_by_pass_a",
                            diagnostic=row.get("diagnostic"),
                        )
                    )
            try:
                _safe_write_reports(output_dir, report)
                _sync_ledger(
                    source_dir,
                    report,
                    source_report_sha256=source_report_sha256,
                    resume_started=resume_started,
                )
            except PilotWriteError as exc:
                report["status"] = "stopped"
                report["stop_reason"] = "report_write_error"
                report["stop_error_type"] = exc.error_type
                stopped_early = True
                break
            if progress is not None:
                progress(len(report["attempts"]))
            if stop:
                report["status"] = "stopped"
                report["stop_reason"] = row.get("diagnostic") or row.get("status")
                report["stop_error_type"] = row.get("error_type")
                stopped_early = True
                break
            if invalid:
                break
        if stopped_early:
            break

    if not stopped_early:
        report["status"] = "finished"
        report["stop_reason"] = None
        report["stop_error_type"] = None
    _safe_write_reports(output_dir, report)
    _sync_ledger(
        source_dir,
        report,
        source_report_sha256=source_report_sha256,
        resume_started=resume_started,
    )
    return report


def run_pilot(dataset, manifest, protocol, seed, api_key, directory, progress):
    if not api_key or not manifest.sampler_verified:
        raise ValueError("A DeepInfra API key and verified public Train pilot manifests are required.")
    directory = Path(directory)
    sample_ids = select_samples(manifest, seed)
    queue = [(sample_id, model, PASSES) for sample_id in sample_ids for model in MODELS]
    if len(queue) * len(PASSES) != ATTEMPT_CAP:
        raise ValueError("The paired pilot requires exactly 40 planned attempts.")
    with _lock_run(directory):
        if directory.exists():
            raise FileExistsError(directory)
        if _run_ledger_path(directory).exists():
            raise ValueError("A cumulative attempt ledger already exists for this pilot run.")
        samples = _load_request_samples(dataset, manifest, sample_ids)
        system = {name: {"role": "system", "content": _system_message(protocol, name)} for name in PASSES}
        # Persistent reservation shared by sessions, even if the app exits mid-request.
        directory.mkdir(parents=True, exist_ok=False)
        report = {
            "status": "running",
            "stop_reason": None,
            "stop_error_type": None,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "endpoint": ENDPOINT, "split": SPLIT, "passes": ["A", "B"], "seed": seed,
            "sample_ids": sample_ids, "models": list(MODELS), "attempt_cap": ATTEMPT_CAP,
            "dataset_id": manifest.dataset_id, "dataset_revision": manifest.dataset_revision,
            "manifest_fingerprint": manifest.manifest_fingerprint,
            "protocol_fingerprint": protocol.protocol_fingerprint,
            "max_tokens_by_pass": MAX_TOKENS, "temperature": TEMPERATURE, "service_tier": "standard",
            "reasoning_effort": REASONING_EFFORT, "response_format_by_pass": RESPONSE_FORMAT,
            "rates_as_of": RATE_DATE, "usd_per_million_tokens": RATES,
            "attempts": [], "skipped": [],
        }
        _safe_write_reports(directory, report)
        _sync_ledger(directory, report, source_report_sha256=None, resume_started=False)
        records_root = directory / "records"
        with requests.Session() as session:
            session.trust_env = False
            session.mount(ENDPOINT, HTTPAdapter(max_retries=0))
            return _execute_queue(
                session,
                api_key,
                dataset,
                protocol,
                directory,
                directory,
                report,
                system,
                samples,
                queue,
                (records_root,),
                records_root,
                progress,
                source_report_sha256=None,
                resume_started=False,
            )


def resume_pilot(
    dataset,
    manifest,
    protocol,
    api_key,
    source_dir,
    resume_dir=None,
    progress=None,
    *,
    expected_plan_sha256=None,
):
    """Resume a partial/interrupted pilot into its single canonical resume directory without modifying the original report."""
    if not api_key or not manifest.sampler_verified:
        raise ValueError("A DeepInfra API key and verified public Train pilot manifests are required.")
    source_dir = Path(source_dir)
    canonical_resume_dir = _resolve_canonical_resume_dir(source_dir, resume_dir)

    with _lock_run(source_dir):
        plan = plan_resume(source_dir, manifest, protocol, resume_dir=canonical_resume_dir)
        if expected_plan_sha256 is not None and plan["plan_sha256"] != expected_plan_sha256:
            raise PilotPlanChangedError("Resume plan changed since preview; review the updated preview and confirm again.")
        if not plan["resumable"]:
            raise ValueError(
                f"Pilot remains stopped after fatal run error ({plan['blocked_stop_reason']}); resume is blocked."
            )
        base_report = plan["base_report"]
        sample_ids = base_report["sample_ids"]
        samples = _load_request_samples(dataset, manifest, sample_ids)
        system = {name: {"role": "system", "content": _system_message(protocol, name)} for name in PASSES}

        report = {
            "status": "running",
            "stop_reason": None,
            "stop_error_type": None,
            "is_resume": True,
            "started_at": plan["source_report"].get("started_at"),
            "resumed_at": datetime.now(timezone.utc).isoformat(),
            "source_report_sha256": plan["source_report_sha256"],
            "source_report_name": source_dir.name,
            "source_report_status": plan["source_report"].get("status"),
            "source_attempt_count": len(plan["source_report"]["attempts"]),
            "inherited_attempt_count": len(plan["attempts"]),
            "prior_resume_report_sha256": plan["prior_resume_report_sha256"],
            "endpoint": ENDPOINT, "split": SPLIT, "passes": ["A", "B"], "seed": base_report["seed"],
            "sample_ids": list(sample_ids), "models": list(MODELS), "attempt_cap": ATTEMPT_CAP,
            "dataset_id": manifest.dataset_id, "dataset_revision": manifest.dataset_revision,
            "manifest_fingerprint": manifest.manifest_fingerprint,
            "protocol_fingerprint": protocol.protocol_fingerprint,
            "max_tokens_by_pass": MAX_TOKENS, "temperature": TEMPERATURE, "service_tier": "standard",
            "reasoning_effort": REASONING_EFFORT, "response_format_by_pass": RESPONSE_FORMAT,
            "rates_as_of": RATE_DATE, "usd_per_million_tokens": RATES,
            "attempts": plan["attempts"],
            "skipped": plan["skipped"],
        }
        canonical_resume_dir.mkdir(parents=True, exist_ok=True)
        _safe_write_reports(canonical_resume_dir, report)
        _sync_ledger(
            source_dir,
            report,
            source_report_sha256=plan["source_report_sha256"],
            resume_started=True,
        )
        write_records_root = canonical_resume_dir / "records"
        record_roots = (write_records_root, source_dir / "records")
        with requests.Session() as session:
            session.trust_env = False
            session.mount(ENDPOINT, HTTPAdapter(max_retries=0))
            return _execute_queue(
                session,
                api_key,
                dataset,
                protocol,
                source_dir,
                canonical_resume_dir,
                report,
                system,
                samples,
                plan["pending"],
                record_roots,
                write_records_root,
                progress,
                source_report_sha256=plan["source_report_sha256"],
                resume_started=True,
                ledger=plan["ledger"],
            )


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
    st.caption("Train tiếng Anh–MENA · 10 mẫu mỗi model · DeepInfra · Pass A và B")
    resume_dir = default_resume_dir(REPORT_DIR)
    runs = {CURRENT_RUN_LABEL: REPORT_DIR}
    if resume_dir.is_dir():
        runs[RESUMED_RUN_LABEL] = resume_dir
    for label, folder in (("Structured follow-up", "live-structured"), ("Previous live report", "live")):
        previous = REPORT_DIR.with_name(folder)
        if previous != REPORT_DIR and previous.is_dir():
            runs[label] = previous
    if st.session_state.pop("api_pilot_show_resumed_report", False) and RESUMED_RUN_LABEL in runs:
        st.session_state["api_pilot_run_view"] = RESUMED_RUN_LABEL
    if len(runs) > 1:
        labels = {
            CURRENT_RUN_LABEL: "Strict A+B · Báo cáo gốc",
            RESUMED_RUN_LABEL: "Strict A+B · Báo cáo chạy tiếp",
            "Structured follow-up": "Lượt thử structured schema",
            "Previous live report": "Báo cáo live cũ",
        }
        view = st.radio("Lượt API Cost Pilot", tuple(runs), horizontal=True,
                        key="api_pilot_run_view", format_func=labels.__getitem__)
        directory = runs[view]
    else:
        directory = REPORT_DIR
    if directory != REPORT_DIR or directory.exists():
        report_path = directory / "run.json"
        if not report_path.is_file():
            st.info("Lượt gọi thật đã được giữ chỗ. Báo cáo đang chờ ghi.")
            return
        raw_report = _read_json(report_path)
        locked = _is_run_locked(REPORT_DIR) if directory in {REPORT_DIR, resume_dir} else False
        report, normalized_unknown = _view_report(raw_report, locked=locked)
        status_labels = {"running": "Đang chạy", "stopped": "Đã dừng", "finished": "Hoàn tất"}
        st.caption(
            f"Seed {report['seed']} · {len(report['attempts'])}/{report['attempt_cap']} lượt "
            f"· {status_labels.get(report['status'], report['status'])}"
        )
        if report.get("source_report_sha256"):
            st.info(f"Báo cáo chạy tiếp gắn với SHA-256 báo cáo gốc `{report['source_report_sha256'][:12]}`.")
        if normalized_unknown:
            st.warning(
                "Request bị gián đoạn có kết quả và chi phí chưa rõ. Lượt này vẫn tính vào giới hạn 40 và sẽ không tự gửi lại."
            )
        elif report["status"] == "running":
            st.info("Lượt đang chạy hoặc đã bị gián đoạn. Tải lại để xem báo cáo mới nhất.")
        elif report["status"] == "stopped":
            reason = report.get("stop_reason") or _detect_fatal_stop_reason(report)
            suffix = f" ({reason})" if reason else ""
            st.warning(f"Lượt chạy dừng sớm{suffix}. Xem request cuối ở bảng dưới.")
        result_columns = {
            "model": "Model", "pass": "Pass", "attempts": "Số lượt", "valid": "Lượt hợp lệ",
            "paired_complete": "Cặp A+B hoàn tất", "pairs_with_known_cost": "Cặp biết chi phí",
            "known_cost_usd": "Chi phí đã biết (USD)", "total_usd": "Tổng (USD)",
            "failed_known_usd": "Chi phí lượt lỗi (USD)", "unknown_cost_attempts": "Lượt chưa rõ chi phí",
            "estimated_usd_1000_dev": "Dự toán 1.000 Dev (USD)",
            "mean_usd_per_complete_pair": "USD/cặp A+B",
            "mean_latency_seconds": "Latency TB (giây)",
        }
        st.dataframe(report["summary"], hide_index=True, column_config=result_columns)
        if "pass_summary" in report:
            if any(row["estimated_usd_1000_dev"] is None for row in report["summary"]):
                st.info("Cần đủ 10 cặp A+B hợp lệ và biết chi phí của model để dự toán cho Dev.")
            st.caption("Dự toán Dev dùng chi phí trung bình mỗi cặp A+B của một model. Kích thước ảnh và lượng token có thể khác giữa Train và Dev.")
            st.dataframe(report["pass_summary"], hide_index=True, column_config=result_columns)
        else:
            st.info("Báo cáo lượt thử trước chỉ chạy Pass A nằm bên dưới.")
        st.caption("USD theo ước tính DeepInfra hoặc bảng giá nếu cần. Chưa gồm phí GPU.")
        rows = report["attempts"] + report.get("skipped", [])
        st.dataframe([
            {**row, "schema_violations": canonical_json(row["schema_violations"])}
            if row.get("schema_violations") else row for row in rows
        ], hide_index=True)
        st.download_button("Tải báo cáo JSON", report_path.read_bytes(), "run.json", "application/json")
        csv_path = directory / "attempts.csv"
        if csv_path.is_file():
            st.download_button("Tải danh sách request CSV", csv_path.read_bytes(), "attempts.csv", "text/csv")

        if directory in {REPORT_DIR, resume_dir} and (REPORT_DIR / "run.json").is_file():
            resume_error = None
            try:
                resume_plan = plan_resume(REPORT_DIR, manifest, protocol, resume_dir=resume_dir)
            except ValueError as exc:
                resume_plan = None
                resume_error = str(exc)
            except (AnnotationStoreError, KeyError, OSError, TypeError) as exc:
                resume_plan = None
                resume_error = f"Resume unavailable ({_safe_error_type(exc)})."

            if resume_error is not None and "pass_summary" in raw_report:
                st.error(f"Resume blocked: {resume_error}")
            elif resume_plan is not None and resume_plan["resumable"] and resume_plan["max_new_requests"] > 0:
                planned_calls = resume_plan["max_new_requests"]
                existing_count = len(resume_plan["attempts"])
                plan_sha = resume_plan["plan_sha256"]
                st.subheader("Xem trước lượt chạy tiếp")
                st.caption(
                    f"Kế hoạch tối đa {planned_calls} request có tính phí "
                    f"(cộng dồn {existing_count + planned_calls}/{ATTEMPT_CAP}) · mã kế hoạch `{plan_sha[:12]}`"
                )
                st.dataframe(resume_plan["planned_requests"], hide_index=True)

                preview_key = "api_pilot_resume_preview"
                run_id = str(REPORT_DIR.resolve())
                prev_entry = st.session_state.get(preview_key)
                confirmed_sha = (
                    prev_entry[1]
                    if isinstance(prev_entry, tuple) and len(prev_entry) == 2 and prev_entry[0] == run_id
                    else None
                )

                api_key = _api_key()
                if locked:
                    st.info("Một phiên khác đang giữ khóa pilot.")
                elif not api_key:
                    st.info("Đặt DEEPINFRA_API_KEY trong biến môi trường hoặc Streamlit secrets để chạy tiếp.")

                clicked = st.button(
                    "Xác nhận và chạy tiếp pilot",
                    type="primary",
                    disabled=(not api_key or locked),
                    key="api_pilot_resume_btn",
                )
                if clicked:
                    with st.spinner("Đang chạy tiếp các request Pass A và B…"):
                        bar = st.progress(
                            existing_count / ATTEMPT_CAP,
                            text="Đang gửi các request còn lại tới DeepInfra",
                        )
                        try:
                            resume_pilot(
                                dataset,
                                manifest,
                                protocol,
                                api_key,
                                REPORT_DIR,
                                resume_dir,
                                lambda completed: bar.progress(min(1.0, completed / ATTEMPT_CAP)),
                                expected_plan_sha256=(confirmed_sha or ""),
                            )
                        except PilotPlanChangedError:
                            st.session_state[preview_key] = (run_id, plan_sha)
                            st.warning(
                                "Kế hoạch đã đổi. Xem lại bảng phía trên rồi bấm Xác nhận và chạy tiếp pilot."
                            )
                            return
                        except PilotLockError:
                            st.warning("A pilot run is already in progress for this directory. Refresh to read saved progress.")
                            return
                        except PilotWriteError as exc:
                            st.error(f"Pilot stopped: {exc}")
                            return
                        except OSError as exc:
                            st.error(f"Pilot stopped due to local I/O error ({_safe_error_type(exc)}).")
                            return
                        except KeyError as exc:
                            st.error(f"Pilot resume blocked ({_safe_error_type(exc)}).")
                            return
                        except ValueError as exc:
                            st.error(f"Pilot resume blocked: {exc}")
                            return
                    st.session_state.pop(preview_key, None)
                    st.session_state["api_pilot_show_resumed_report"] = True
                    st.rerun()
                else:
                    st.session_state[preview_key] = (run_id, plan_sha)
        return

    seed = st.number_input("Seed lấy mẫu", 0, 2**32 - 1, value=20261211)
    sample_ids = select_samples(manifest, seed)
    st.dataframe([{"sample_id": sample_id} for sample_id in sample_ids], hide_index=True)
    with st.expander("Giả định dự toán chi phí", expanded=True):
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
    st.caption("Cả hai model dùng reasoning OFF và strict JSON schema cho cả hai pass.")
    api_key = _api_key()
    locked = _is_run_locked(REPORT_DIR)
    if locked:
        st.info("Một phiên khác đang giữ khóa pilot.")
    elif not api_key:
        st.info("Đặt DEEPINFRA_API_KEY trong biến môi trường hoặc Streamlit secrets.")
    if st.button("Chạy pilot thật · tối đa 40 request có tính phí", type="primary", disabled=(not api_key or locked)):
        with st.spinner("Đang chạy pilot Pass A và B…"):
            bar = st.progress(0, text="Đang gửi request tới DeepInfra")
            try:
                run_pilot(dataset, manifest, protocol, seed, api_key, REPORT_DIR,
                          lambda completed: bar.progress(min(1.0, completed / ATTEMPT_CAP)))
            except FileExistsError:
                st.rerun()
            except PilotLockError:
                st.warning("A pilot run is already in progress for this directory. Refresh to read saved progress.")
                return
            except PilotWriteError as exc:
                st.error(f"Pilot stopped: {exc}")
                return
            except OSError as exc:
                st.error(f"Pilot stopped due to local I/O error ({_safe_error_type(exc)}).")
                return
            except KeyError as exc:
                st.error(f"Pilot stopped ({_safe_error_type(exc)}).")
                return
            except ValueError as exc:
                st.error(f"Pilot stopped: {exc}")
                return
        st.rerun()
