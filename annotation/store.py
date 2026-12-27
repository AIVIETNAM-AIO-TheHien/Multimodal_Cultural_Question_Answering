"""Persistence, manifest validation, dataset projection, timing, and export for MMCultureQA annotation v0.2."""

from __future__ import annotations

import copy
import datetime as dt
import hashlib
import io
import json
import math
import os
import re
import sqlite3
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Mapping, Sequence

import pyarrow.parquet as pq
from jsonschema import Draft202012Validator

from annotation.sampling import (
    DEFAULT_AUDIT_TARGETS,
    DEFAULT_OUTPUT_DIR as SAMPLER_DEFAULT_OUTPUT_DIR,
    DEFAULT_PILOT_ROUNDS,
    DEFAULT_PILOT_ROUND_SIZE,
    FORBIDDEN_OUTPUT_KEYS,
    LOCKED_FILES as SAMPLER_LOCKED_FILES,
)
from annotation.validator import build_schemas, prepare_input
from src.data_loader import DATASET_ID as PINNED_DATASET_ID, DATASET_REVISION as PINNED_DATASET_REVISION


BATCH_ORDER: tuple[str, ...] = ("pilot_round_1", "pilot_round_2", "audit")
BATCH_LABELS: dict[str, str] = {
    "pilot_round_1": "Pilot Round 1",
    "pilot_round_2": "Pilot Round 2",
    "audit": "Independent Audit",
}
BATCH_FILENAMES: dict[str, str] = {batch: f"{batch}.jsonl" for batch in BATCH_ORDER}
LABELED_SPLITS: tuple[str, ...] = ("train", "dev")

FREEZE_METADATA_FILENAME: str = "freeze_metadata.json"
EXCLUSION_PROVENANCE_FILENAME: str = "exclusion_provenance.json"
FREEZE_ARTIFACT_FILENAMES: tuple[str, ...] = (
    "audit.jsonl",
    "pilot_round_1.jsonl",
    "pilot_round_2.jsonl",
    "exclusion_provenance.json",
)
EXPECTED_BATCH_SPLIT_COUNTS: dict[str, dict[str, int]] = {
    "pilot_round_1": {"train": DEFAULT_PILOT_ROUND_SIZE, "dev": 0},
    "pilot_round_2": {"train": DEFAULT_PILOT_ROUND_SIZE, "dev": 0},
    "audit": {
        "train": DEFAULT_AUDIT_TARGETS["train"],
        "dev": DEFAULT_AUDIT_TARGETS["dev"],
    },
}

DEFAULT_EXPECTED_TOTAL: int = sum(DEFAULT_AUDIT_TARGETS.values()) + (
    DEFAULT_PILOT_ROUND_SIZE * DEFAULT_PILOT_ROUNDS
)
DEFAULT_MAX_DELTA_SECONDS: float = 60.0

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_ANNOTATION_ROOT: Path = REPO_ROOT / "results" / "annotation"
DEFAULT_MANIFEST_DIR: Path = SAMPLER_DEFAULT_OUTPUT_DIR
DEFAULT_DATA_DIR: Path = REPO_ROOT / "data" / "mmcqa"
# Runtime SQLite and exports live as sibling directories under results/annotation, never inside the frozen subdir.
DEFAULT_DB_PATH: Path = DEFAULT_ANNOTATION_ROOT / "runtime" / "annotation.sqlite3"
DEFAULT_EXPORT_DIR: Path = DEFAULT_ANNOTATION_ROOT / "exports"
DEFAULT_TAXONOMY_DIR: Path = Path(__file__).resolve().parent / "taxonomy"
DEFAULT_PROMPTS_DIR: Path = Path(__file__).resolve().parent / "prompts"

_CONTROL_CHAR_RE: re.Pattern[str] = re.compile(r"[\x00-\x1f\x7f]")
_SHA256_RE: re.Pattern[str] = re.compile(r"^[0-9a-f]{64}$")

# Vetted blind-safe generic synthetic Pass A example sourced from annotation/README.md.
BLIND_SAFE_PASS_A_EXAMPLE: dict[str, Any] = {
    "sample_id": "example",
    "taxonomy_version": "0.2",
    "pass": "A",
    "domain": "food_beverage",
    "subcategory": "dish_beverage",
    "intent_primary": "identification",
    "intent_secondary": None,
    "compound": False,
    "skills": ["visual_perception"],
    "evidence": ["direct_visual"],
    "evidence_notes": "A serving of sliced fruit is visible.",
    "country": {"name": None, "attributed_to": None, "source": "none", "basis": None},
    "image_attributes": {"type": "photo", "subject_count": 1, "flags": []},
}

# Matching synthetic Pass B example sourced from annotation/README.md (Pass B only).
SYNTHETIC_PASS_B_EXAMPLE: dict[str, Any] = {
    "sample_id": "example",
    "taxonomy_version": "0.2",
    "pass": "B",
    "answer_type": "name",
    "required_claims": [
        {
            "claim": "The serving is sliced fruit.",
            "evidence": ["direct_visual"],
            "support": "grounded",
            "notes": "The slices are visible on the plate.",
        }
    ],
    "extra_reference_details": [],
    "answerability": "answerable",
    "reference_uncertainty": "none_observed",
    "disagreement_notes": None,
}


class AnnotationStoreError(Exception):
    """Base error for annotation store, manifest, protocol, and guard failures."""


class ManifestIntegrityError(AnnotationStoreError):
    """Raised when frozen manifest files are missing, malformed, or violate contract."""


class ManifestMismatchError(AnnotationStoreError):
    """Raised when an existing database is opened with a different frozen manifest."""


class ProtocolIntegrityError(AnnotationStoreError):
    """Raised when protocol files are missing, invalid, or out of sync with schemas."""


class ProtocolMismatchError(AnnotationStoreError):
    """Raised when on-disk protocol files differ from the database's bound snapshot."""

    def __init__(self, stored_fingerprint: str, disk_fingerprint: str, message: str | None = None) -> None:
        self.stored_fingerprint = stored_fingerprint
        self.disk_fingerprint = disk_fingerprint
        super().__init__(
            message
            or (
                f"Protocol snapshot mismatch: database is bound to {stored_fingerprint[:12]}, "
                f"on-disk files hash to {disk_fingerprint[:12]}."
            )
        )


class AuditGateError(AnnotationStoreError):
    """Raised when audit annotation or freeze is attempted before prerequisites are met."""


class PassALockError(AnnotationStoreError):
    """Raised when Pass B read or write is attempted before Pass A is durably locked."""


class PassAImmutableError(AnnotationStoreError):
    """Raised when a locked Pass A record is mutated."""


class StaleWriteError(AnnotationStoreError):
    """Raised when a runtime CAS check detects a newer database revision."""

    def __init__(self, sample_id: str, pass_name: str, expected_version: int, current_version: int) -> None:
        self.sample_id = sample_id
        self.pass_name = pass_name
        self.expected_version = expected_version
        self.current_version = current_version
        super().__init__(
            f"Stale write rejected for {sample_id} Pass {pass_name}: "
            f"expected version {expected_version}, database has version {current_version}."
        )


class IdentityMismatchError(AnnotationStoreError):
    """Raised when payload sample_id, taxonomy_version, or pass violates canonical identity."""


class RecordValidationError(AnnotationStoreError):
    """Raised when a completed Pass A or Pass B record fails JSON Schema validation."""

    def __init__(self, pass_name: str, errors: Sequence[str]) -> None:
        self.pass_name = pass_name
        self.errors = list(errors)
        joined = "; ".join(self.errors) if self.errors else "Invalid annotation record"
        super().__init__(f"Pass {pass_name} validation failed: {joined}")


@dataclass(frozen=True)
class SafePathResult:
    """Result of validating an image path against the strict 'images/<filename>' contract."""

    is_valid: bool
    normalized_rel_path: str | None
    resolved_path: Path | None
    reason: str


@dataclass(frozen=True)
class QueueItem:
    """Blind-safe sample queue entry containing only identity, batch, split, and position."""

    sample_id: str
    batch: str
    split: str
    queue_index: int


@dataclass(frozen=True)
class FrozenManifestBundle:
    """Validated frozen manifest set bound to a deterministic content fingerprint."""

    manifest_dir: Path
    manifest_fingerprint: str
    files: dict[str, dict[str, Any]]
    items: tuple[QueueItem, ...]
    by_batch: dict[str, tuple[QueueItem, ...]]
    sampler_verified: bool
    dataset_id: str | None = None
    dataset_revision: str | None = None
    expected_parquet_sha256: dict[str, str] | None = None
    expected_parquet_sizes: dict[str, int] | None = None
    historical_codebook_sha256: str | None = None
    freeze_metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class ProtocolSnapshot:
    """Exact protocol definition snapshot including raw artifact bytes and checksums."""

    protocol_fingerprint: str
    taxonomy_version: str
    taxonomy_status: str
    taxonomy: dict[str, Any]
    schemas: dict[str, dict[str, Any]]
    codebook_markdown: str
    prompts: dict[str, str]
    files: dict[str, tuple[str, bytes]]


@dataclass(frozen=True)
class PassRecord:
    """Persisted Pass A or Pass B record with CAS version and active elapsed time."""

    sample_id: str
    pass_name: str
    status: str
    payload: dict[str, Any]
    version: int
    protocol_fingerprint: str
    elapsed_seconds: float
    created_at: str
    updated_at: str
    completed_at: str | None


@dataclass(frozen=True)
class RevisionEntry:
    """Append-only substantive revision record."""

    revision_id: int
    sample_id: str
    pass_name: str
    record_version: int
    event_type: str
    status: str
    payload: dict[str, Any]
    payload_sha256: str
    protocol_fingerprint: str
    elapsed_seconds: float
    recorded_at: str


@dataclass(frozen=True)
class FeedbackEntry:
    """Independent per-sample calibration or review note."""

    feedback_id: int
    sample_id: str
    batch: str
    pass_context: str
    note: str
    protocol_fingerprint: str
    created_at: str


@dataclass(frozen=True)
class ProtocolFreeze:
    """Persisted reviewer sign-off freezing the protocol before independent audit."""

    freeze_id: int
    manifest_fingerprint: str
    protocol_fingerprint: str
    taxonomy_version: str
    taxonomy_status: str
    pilot_round_1_completed: int
    pilot_round_2_completed: int
    reviewer_note: str
    frozen_at: str


@dataclass(frozen=True)
class BatchProgress:
    """Completion counts for one annotation batch."""

    batch: str
    total: int
    pass_a_draft: int
    pass_a_locked: int
    pass_b_draft: int
    completed_pairs: int


@dataclass(frozen=True)
class ExportBundle:
    """Single-snapshot paired JSONL export plus manifest and optional ZIP bytes."""

    batch_filter: str | None
    exported_at: str
    sample_ids: tuple[str, ...]
    pass_a_jsonl: str
    pass_b_jsonl: str
    feedback_jsonl: str
    manifest_json: str
    zip_bytes: bytes


def _strict_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def _finite_float(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite JSON number {raw!r}")
    return value


def strict_loads(text: str) -> Any:
    """Parse JSON strictly, rejecting duplicate object keys and NaN/Infinity."""
    return json.loads(
        text,
        object_pairs_hook=_strict_pairs,
        parse_constant=_finite_float,
        parse_float=_finite_float,
    )


def canonical_json(obj: Any) -> str:
    """Serialize an object deterministically as strict UTF-8 JSON."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_bytes(data: bytes) -> str:
    """Return lowercase hexadecimal SHA-256 digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Return lowercase hexadecimal SHA-256 digest of a file streamed in chunks."""
    hasher = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def utc_now_iso() -> str:
    """Return current UTC ISO-8601 timestamp."""
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def validate_safe_image_path(raw_path: Any, data_root: Path) -> SafePathResult:
    """Validate that a path strictly matches 'images/<single filename>' inside <data_root>/images.

    Mirrors src.eda.common.validate_safe_image_path without importing src.eda.common,
    which eagerly imports matplotlib and numpy (not dependencies of annotation.store),
    pending extraction of safe path helpers into a lightweight shared module.
    """
    if raw_path is None:
        return SafePathResult(False, None, None, "null")
    if not isinstance(raw_path, str):
        return SafePathResult(False, None, None, "not_string")
    if raw_path == "" or raw_path.strip() == "":
        return SafePathResult(False, None, None, "blank")
    if raw_path != raw_path.strip():
        return SafePathResult(False, None, None, "leading_or_trailing_whitespace")
    if _CONTROL_CHAR_RE.search(raw_path):
        return SafePathResult(False, None, None, "control_characters")
    if "\\" in raw_path or ":" in raw_path:
        return SafePathResult(False, None, None, "forbidden_separator_or_drive")
    if raw_path.startswith("/"):
        return SafePathResult(False, None, None, "absolute_path")

    parts = raw_path.split("/")
    if len(parts) != 2 or parts[0] != "images":
        return SafePathResult(False, None, None, "invalid_prefix_or_depth")

    filename = parts[1]
    if not filename or filename in {".", ".."}:
        return SafePathResult(False, None, None, "invalid_filename")
    if filename != filename.strip():
        return SafePathResult(False, None, None, "invalid_filename_whitespace")

    if PurePosixPath(raw_path).parts != ("images", filename):
        return SafePathResult(False, None, None, "non_canonical_path")

    images_dir = (Path(data_root) / "images").resolve()
    candidate = (images_dir / filename).resolve()
    if candidate == images_dir or candidate.parent != images_dir or not candidate.is_relative_to(images_dir):
        return SafePathResult(False, None, None, "resolves_outside_images_dir")

    return SafePathResult(True, f"images/{filename}", candidate, "ok")


def protocol_snapshot_from_files(files: Mapping[str, tuple[str, bytes]]) -> ProtocolSnapshot:
    """Build and verify a ProtocolSnapshot from raw artifact bytes."""
    required = (
        "taxonomy/taxonomy_v0.2.json",
        "taxonomy/codebook_v0.2.md",
        "taxonomy/pass_a_schema.json",
        "taxonomy/pass_b_schema.json",
        "prompts/pass_a_prompt.txt",
        "prompts/pass_b_prompt.txt",
    )
    missing = [rel for rel in required if rel not in files]
    if missing:
        raise ProtocolIntegrityError(f"Missing protocol artifacts: {', '.join(missing)}")

    verified_files: dict[str, tuple[str, bytes]] = {}
    for rel in sorted(files):
        digest, raw = files[rel]
        actual = sha256_bytes(raw)
        if digest != actual:
            raise ProtocolIntegrityError(f"Checksum mismatch for protocol artifact {rel}")
        verified_files[rel] = (actual, raw)

    try:
        taxonomy = strict_loads(verified_files["taxonomy/taxonomy_v0.2.json"][1].decode("utf-8-sig"))
        schema_a = strict_loads(verified_files["taxonomy/pass_a_schema.json"][1].decode("utf-8-sig"))
        schema_b = strict_loads(verified_files["taxonomy/pass_b_schema.json"][1].decode("utf-8-sig"))
        codebook_md = verified_files["taxonomy/codebook_v0.2.md"][1].decode("utf-8-sig")
        prompt_a = verified_files["prompts/pass_a_prompt.txt"][1].decode("utf-8-sig")
        prompt_b = verified_files["prompts/pass_b_prompt.txt"][1].decode("utf-8-sig")
    except (UnicodeDecodeError, ValueError) as exc:
        raise ProtocolIntegrityError(f"Malformed protocol artifact: {exc}") from exc

    expected_schemas = build_schemas(taxonomy)
    for key, committed in (("a", schema_a), ("b", schema_b)):
        Draft202012Validator.check_schema(committed)
        if committed != expected_schemas[key]:
            raise ProtocolIntegrityError(f"Pass {key.upper()} schema differs from taxonomy registry.")

    fp_payload = [[rel, verified_files[rel][0]] for rel in sorted(verified_files)]
    fingerprint = sha256_bytes(canonical_json(fp_payload).encode("utf-8"))

    version = str(taxonomy.get("version", "")).strip()
    status = str(taxonomy.get("status", "provisional")).strip()
    if not version:
        raise ProtocolIntegrityError("Taxonomy version must be nonblank.")

    return ProtocolSnapshot(
        protocol_fingerprint=fingerprint,
        taxonomy_version=version,
        taxonomy_status=status,
        taxonomy=taxonomy,
        schemas={"a": schema_a, "b": schema_b},
        codebook_markdown=codebook_md,
        prompts={"a": prompt_a, "b": prompt_b},
        files=verified_files,
    )


def load_protocol_snapshot(
    taxonomy_dir: Path = DEFAULT_TAXONOMY_DIR,
    prompts_dir: Path = DEFAULT_PROMPTS_DIR,
) -> ProtocolSnapshot:
    """Read and validate v0.2 taxonomy, codebook, schemas, and prompts from disk."""
    taxonomy_dir = Path(taxonomy_dir)
    prompts_dir = Path(prompts_dir)
    artifact_paths = {
        "taxonomy/taxonomy_v0.2.json": taxonomy_dir / "taxonomy_v0.2.json",
        "taxonomy/codebook_v0.2.md": taxonomy_dir / "codebook_v0.2.md",
        "taxonomy/pass_a_schema.json": taxonomy_dir / "pass_a_schema.json",
        "taxonomy/pass_b_schema.json": taxonomy_dir / "pass_b_schema.json",
        "prompts/pass_a_prompt.txt": prompts_dir / "pass_a_prompt.txt",
        "prompts/pass_b_prompt.txt": prompts_dir / "pass_b_prompt.txt",
    }
    files: dict[str, tuple[str, bytes]] = {}
    for rel, path in artifact_paths.items():
        if not path.is_file():
            raise ProtocolIntegrityError(f"Missing protocol file: {path}")
        raw = path.read_bytes()
        files[rel] = (sha256_bytes(raw), raw)
    return protocol_snapshot_from_files(files)


def extract_codebook_sections(codebook_markdown: str) -> list[tuple[str, str]]:
    """Split codebook markdown into ordered (heading, body) sections at level-2 headings."""
    sections: list[tuple[str, str]] = []
    current_heading = "Overview"
    current_lines: list[str] = []
    for line in codebook_markdown.splitlines():
        if line.startswith("## "):
            body = "\n".join(current_lines).strip()
            if body:
                sections.append((current_heading, body))
            current_heading = line[3:].strip()
            current_lines = []
        else:
            current_lines.append(line)
    body = "\n".join(current_lines).strip()
    if body:
        sections.append((current_heading, body))
    return sections


def get_pass_a_codebook_sections(codebook_markdown: str) -> list[tuple[str, str]]:
    """Return ONLY codebook sections strictly preceding 'Reference claims and answerability'."""
    permitted: list[tuple[str, str]] = []
    for heading, body in extract_codebook_sections(codebook_markdown):
        if heading.casefold() == "reference claims and answerability":
            break
        permitted.append((heading, body))
    return permitted


def get_pass_b_codebook_sections(codebook_markdown: str) -> list[tuple[str, str]]:
    """Return codebook sections relevant to Pass B (excluding development Train examples)."""
    selected: list[tuple[str, str]] = []
    for heading, body in extract_codebook_sections(codebook_markdown):
        low = heading.casefold()
        if low in {"reference claims and answerability", "evidence, country and image attributes"}:
            selected.append((heading, body))
    return selected


@dataclass(frozen=True)
class _ParsedFreezeMetadata:
    """Strictly validated contents of annotation/sampling.py's freeze_metadata.json."""

    raw_sha256: str
    raw_size_bytes: int
    dataset_id: str
    dataset_revision: str
    seed: int
    locked_at_utc: str
    expected_artifacts: dict[str, dict[str, Any]]
    expected_parquet_sha256: dict[str, str]
    expected_parquet_sizes: dict[str, int]
    historical_codebook_sha256: str | None
    raw_payload: dict[str, Any]


def _require_sha256(value: Any, *, context: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise ManifestIntegrityError(f"Invalid SHA-256 digest in {context}: {value!r}")
    return value


def _require_int(value: Any, *, context: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ManifestIntegrityError(
            f"Expected integer >= {minimum} in {context}, got {value!r}"
        )
    return value


def _assert_no_forbidden_keys(obj: Any, *, context: str) -> None:
    if isinstance(obj, Mapping):
        for key, val in obj.items():
            if str(key).lower() in FORBIDDEN_OUTPUT_KEYS:
                raise ManifestIntegrityError(f"Forbidden key {key!r} found in {context}")
            _assert_no_forbidden_keys(val, context=context)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _assert_no_forbidden_keys(item, context=context)


def _parse_freeze_metadata(manifest_dir: Path) -> _ParsedFreezeMetadata:
    """Strictly parse and validate annotation/sampling.py's freeze_metadata.json."""
    entries = sorted(p.name for p in manifest_dir.iterdir())
    expected_entries = sorted(SAMPLER_LOCKED_FILES)
    if entries != expected_entries:
        raise ManifestIntegrityError(
            f"Frozen manifest directory entries mismatch in {manifest_dir}: "
            f"found={entries}, expected={expected_entries}"
        )
    for name in SAMPLER_LOCKED_FILES:
        if not (manifest_dir / name).is_file():
            raise ManifestIntegrityError(f"Expected regular file {name!r} in {manifest_dir}")

    meta_path = manifest_dir / FREEZE_METADATA_FILENAME
    raw = meta_path.read_bytes()
    raw_sha = sha256_bytes(raw)
    raw_size = len(raw)

    try:
        payload = strict_loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ManifestIntegrityError(f"Malformed {FREEZE_METADATA_FILENAME}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ManifestIntegrityError(f"{FREEZE_METADATA_FILENAME} must be a JSON object.")
    _assert_no_forbidden_keys(payload, context=FREEZE_METADATA_FILENAME)

    schema_version = _require_int(
        payload.get("schema_version"),
        context=f"{FREEZE_METADATA_FILENAME}:schema_version",
        minimum=1,
    )
    if schema_version != 1:
        raise ManifestIntegrityError(
            f"Unsupported {FREEZE_METADATA_FILENAME} schema_version: {schema_version!r}"
        )

    locked_at = payload.get("locked_at_utc")
    if not isinstance(locked_at, str) or not locked_at.strip() or locked_at != locked_at.strip():
        raise ManifestIntegrityError(f"{FREEZE_METADATA_FILENAME} missing valid locked_at_utc.")
    try:
        parsed_ts = dt.datetime.fromisoformat(locked_at)
    except ValueError as exc:
        raise ManifestIntegrityError(
            f"Invalid locked_at_utc timestamp in {FREEZE_METADATA_FILENAME}: {locked_at!r}"
        ) from exc
    if parsed_ts.tzinfo is None:
        raise ManifestIntegrityError(
            f"locked_at_utc in {FREEZE_METADATA_FILENAME} must be timezone-aware UTC: {locked_at!r}"
        )

    seed = _require_int(payload.get("seed"), context=f"{FREEZE_METADATA_FILENAME}:seed", minimum=0)

    dataset = payload.get("dataset")
    if not isinstance(dataset, dict):
        raise ManifestIntegrityError(f"{FREEZE_METADATA_FILENAME} missing 'dataset' object.")
    dataset_id = dataset.get("id")
    dataset_revision = dataset.get("revision")
    if dataset_id != PINNED_DATASET_ID:
        raise ManifestIntegrityError(
            f"Pinned dataset id mismatch in {FREEZE_METADATA_FILENAME}: "
            f"expected {PINNED_DATASET_ID!r}, got {dataset_id!r}."
        )
    if dataset_revision != PINNED_DATASET_REVISION:
        raise ManifestIntegrityError(
            f"Pinned dataset revision mismatch in {FREEZE_METADATA_FILENAME}: "
            f"expected {PINNED_DATASET_REVISION!r}, got {dataset_revision!r}."
        )

    method = payload.get("method")
    if not isinstance(method, dict):
        raise ManifestIntegrityError(f"{FREEZE_METADATA_FILENAME} missing 'method' object.")

    audit_targets = method.get("audit_targets")
    if not isinstance(audit_targets, dict) or set(audit_targets.keys()) != {"train", "dev", "total"}:
        raise ManifestIntegrityError(
            f"{FREEZE_METADATA_FILENAME}:method.audit_targets must have exact keys train/dev/total."
        )
    expected_audit_train = DEFAULT_AUDIT_TARGETS["train"]
    expected_audit_dev = DEFAULT_AUDIT_TARGETS["dev"]
    expected_audit_total = expected_audit_train + expected_audit_dev
    if (
        _require_int(audit_targets["train"], context="method.audit_targets.train") != expected_audit_train
        or _require_int(audit_targets["dev"], context="method.audit_targets.dev") != expected_audit_dev
        or _require_int(audit_targets["total"], context="method.audit_targets.total") != expected_audit_total
    ):
        raise ManifestIntegrityError(
            f"{FREEZE_METADATA_FILENAME}:method.audit_targets mismatch: "
            f"expected train={expected_audit_train}, dev={expected_audit_dev}, total={expected_audit_total}; "
            f"got {audit_targets!r}."
        )

    pilot_targets = method.get("pilot_targets")
    if not isinstance(pilot_targets, dict) or set(pilot_targets.keys()) != {"round_1", "round_2", "total"}:
        raise ManifestIntegrityError(
            f"{FREEZE_METADATA_FILENAME}:method.pilot_targets must have exact keys round_1/round_2/total."
        )
    expected_pilot_round = DEFAULT_PILOT_ROUND_SIZE
    expected_pilot_total = DEFAULT_PILOT_ROUND_SIZE * DEFAULT_PILOT_ROUNDS
    if (
        _require_int(pilot_targets["round_1"], context="method.pilot_targets.round_1") != expected_pilot_round
        or _require_int(pilot_targets["round_2"], context="method.pilot_targets.round_2") != expected_pilot_round
        or _require_int(pilot_targets["total"], context="method.pilot_targets.total") != expected_pilot_total
    ):
        raise ManifestIntegrityError(
            f"{FREEZE_METADATA_FILENAME}:method.pilot_targets mismatch: "
            f"expected round_1={expected_pilot_round}, round_2={expected_pilot_round}, total={expected_pilot_total}; "
            f"got {pilot_targets!r}."
        )

    if "devtest_isolation" in method:
        isolation = method["devtest_isolation"]
        if not isinstance(isolation, dict):
            raise ManifestIntegrityError(f"{FREEZE_METADATA_FILENAME}:method.devtest_isolation must be an object.")
        if isolation.get("devtest_parquet_read") is not False:
            raise ManifestIntegrityError(
                f"{FREEZE_METADATA_FILENAME}: devtest_parquet_read must be false."
            )
        if isolation.get("devtest_exposure_endpoints_skipped") is not True:
            raise ManifestIntegrityError(
                f"{FREEZE_METADATA_FILENAME}: devtest_exposure_endpoints_skipped must be true."
            )

    if "pilot_frame" in payload:
        pilot_frame = payload["pilot_frame"]
        if not isinstance(pilot_frame, dict):
            raise ManifestIntegrityError(f"{FREEZE_METADATA_FILENAME}:pilot_frame must be an object.")
        if (
            _require_int(pilot_frame.get("round_1_count"), context="pilot_frame.round_1_count") != expected_pilot_round
            or _require_int(pilot_frame.get("round_2_count"), context="pilot_frame.round_2_count")
            != expected_pilot_round
            or _require_int(pilot_frame.get("selected_group_count"), context="pilot_frame.selected_group_count")
            != expected_pilot_total
        ):
            raise ManifestIntegrityError(
                f"{FREEZE_METADATA_FILENAME}:pilot_frame counts do not match 30/30 pilot targets."
            )

    if "strata" in payload:
        strata = payload["strata"]
        if not isinstance(strata, dict) or set(strata.keys()) != set(LABELED_SPLITS):
            raise ManifestIntegrityError(
                f"{FREEZE_METADATA_FILENAME}:strata must contain exact splits {LABELED_SPLITS}."
            )
        for split in LABELED_SPLITS:
            rows = strata[split]
            if not isinstance(rows, list):
                raise ManifestIntegrityError(f"{FREEZE_METADATA_FILENAME}:strata.{split} must be a list.")
            alloc_sum = 0
            for idx, row in enumerate(rows):
                if not isinstance(row, dict):
                    raise ManifestIntegrityError(
                        f"{FREEZE_METADATA_FILENAME}:strata.{split}[{idx}] must be an object."
                    )
                alloc_sum += _require_int(
                    row.get("audit_allocation_n_h"),
                    context=f"strata.{split}[{idx}].audit_allocation_n_h",
                )
            if alloc_sum != DEFAULT_AUDIT_TARGETS[split]:
                raise ManifestIntegrityError(
                    f"{FREEZE_METADATA_FILENAME}:strata.{split} allocation sum {alloc_sum} "
                    f"does not match target {DEFAULT_AUDIT_TARGETS[split]}."
                )

    inputs = payload.get("inputs")
    if not isinstance(inputs, dict):
        raise ManifestIntegrityError(f"{FREEZE_METADATA_FILENAME} missing 'inputs' object.")
    expected_parquet_sha256: dict[str, str] = {}
    expected_parquet_sizes: dict[str, int] = {}
    for split in LABELED_SPLITS:
        key = f"{split}_parquet"
        entry = inputs.get(key)
        if not isinstance(entry, dict):
            raise ManifestIntegrityError(f"{FREEZE_METADATA_FILENAME}:inputs missing required {key!r} entry.")
        expected_rel = f"rows/qa_mena_{split}_en.parquet"
        if "path" in entry and entry["path"] != expected_rel:
            raise ManifestIntegrityError(
                f"{FREEZE_METADATA_FILENAME}:inputs.{key}.path mismatch: "
                f"expected {expected_rel!r}, got {entry['path']!r}."
            )
        expected_parquet_sha256[split] = _require_sha256(
            entry.get("sha256"), context=f"{FREEZE_METADATA_FILENAME}:inputs.{key}.sha256"
        )
        expected_parquet_sizes[split] = _require_int(
            entry.get("size_bytes"),
            context=f"{FREEZE_METADATA_FILENAME}:inputs.{key}.size_bytes",
            minimum=1,
        )

    # Historical codebook checksum records selection inputs only; never reject later codebook refinement.
    historical_codebook_sha256: str | None = None
    if "codebook_v0_2" in inputs:
        cb_entry = inputs["codebook_v0_2"]
        if not isinstance(cb_entry, dict):
            raise ManifestIntegrityError(f"{FREEZE_METADATA_FILENAME}:inputs.codebook_v0_2 must be an object.")
        historical_codebook_sha256 = _require_sha256(
            cb_entry.get("sha256"), context=f"{FREEZE_METADATA_FILENAME}:inputs.codebook_v0_2.sha256"
        )
        _require_int(
            cb_entry.get("size_bytes"),
            context=f"{FREEZE_METADATA_FILENAME}:inputs.codebook_v0_2.size_bytes",
            minimum=1,
        )

    artifacts = payload.get("artifacts")
    if not isinstance(artifacts, dict) or set(artifacts.keys()) != set(FREEZE_ARTIFACT_FILENAMES):
        raise ManifestIntegrityError(
            f"{FREEZE_METADATA_FILENAME}:artifacts must contain exact keys {sorted(FREEZE_ARTIFACT_FILENAMES)}."
        )
    expected_artifacts: dict[str, dict[str, Any]] = {}
    for fname in FREEZE_ARTIFACT_FILENAMES:
        entry = artifacts[fname]
        if not isinstance(entry, dict):
            raise ManifestIntegrityError(f"{FREEZE_METADATA_FILENAME}:artifacts.{fname} must be an object.")
        if entry.get("filename") != fname:
            raise ManifestIntegrityError(
                f"{FREEZE_METADATA_FILENAME}:artifacts.{fname}.filename mismatch: got {entry.get('filename')!r}."
            )
        expected_artifacts[fname] = {
            "filename": fname,
            "sha256": _require_sha256(
                entry.get("sha256"), context=f"{FREEZE_METADATA_FILENAME}:artifacts.{fname}.sha256"
            ),
            "size_bytes": _require_int(
                entry.get("size_bytes"),
                context=f"{FREEZE_METADATA_FILENAME}:artifacts.{fname}.size_bytes",
                minimum=0,
            ),
            "record_count": _require_int(
                entry.get("record_count"),
                context=f"{FREEZE_METADATA_FILENAME}:artifacts.{fname}.record_count",
                minimum=0,
            ),
        }

    expected_queue_counts = {
        "pilot_round_1.jsonl": expected_pilot_round,
        "pilot_round_2.jsonl": expected_pilot_round,
        "audit.jsonl": expected_audit_total,
    }
    for fname, req_count in expected_queue_counts.items():
        actual_declared = expected_artifacts[fname]["record_count"]
        if actual_declared != req_count:
            raise ManifestIntegrityError(
                f"{FREEZE_METADATA_FILENAME}:artifacts.{fname}.record_count must be {req_count}, "
                f"got {actual_declared}."
            )

    if "exclusion_counts" in payload:
        excl_counts = payload["exclusion_counts"]
        if not isinstance(excl_counts, dict):
            raise ManifestIntegrityError(f"{FREEZE_METADATA_FILENAME}:exclusion_counts must be an object.")
        if "excluded_ids_total" in excl_counts:
            excl_total = _require_int(
                excl_counts["excluded_ids_total"],
                context=f"{FREEZE_METADATA_FILENAME}:exclusion_counts.excluded_ids_total",
            )
            if excl_total != expected_artifacts[EXCLUSION_PROVENANCE_FILENAME]["record_count"]:
                raise ManifestIntegrityError(
                    f"{FREEZE_METADATA_FILENAME}:exclusion_counts.excluded_ids_total ({excl_total}) "
                    f"differs from artifacts.{EXCLUSION_PROVENANCE_FILENAME}.record_count "
                    f"({expected_artifacts[EXCLUSION_PROVENANCE_FILENAME]['record_count']})."
                )

    return _ParsedFreezeMetadata(
        raw_sha256=raw_sha,
        raw_size_bytes=raw_size,
        dataset_id=dataset_id,
        dataset_revision=dataset_revision,
        seed=seed,
        locked_at_utc=locked_at,
        expected_artifacts=expected_artifacts,
        expected_parquet_sha256=expected_parquet_sha256,
        expected_parquet_sizes=expected_parquet_sizes,
        historical_codebook_sha256=historical_codebook_sha256,
        raw_payload=payload,
    )


def _load_and_verify_exclusion_provenance(
    manifest_dir: Path,
    expected_artifact: Mapping[str, Any],
) -> tuple[set[str], set[str], dict[str, Any]]:
    """Read, hash/size-verify, and strictly validate exclusion_provenance.json."""
    path = manifest_dir / EXCLUSION_PROVENANCE_FILENAME
    raw = path.read_bytes()
    digest = sha256_bytes(raw)
    byte_size = len(raw)
    if digest != expected_artifact["sha256"]:
        raise ManifestIntegrityError(
            f"{EXCLUSION_PROVENANCE_FILENAME} SHA-256 mismatch: "
            f"expected {expected_artifact['sha256']}, got {digest}."
        )
    if byte_size != expected_artifact["size_bytes"]:
        raise ManifestIntegrityError(
            f"{EXCLUSION_PROVENANCE_FILENAME} byte size mismatch: "
            f"expected {expected_artifact['size_bytes']}, got {byte_size}."
        )
    try:
        payload = strict_loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ManifestIntegrityError(f"Malformed {EXCLUSION_PROVENANCE_FILENAME}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ManifestIntegrityError(f"{EXCLUSION_PROVENANCE_FILENAME} must be a JSON object.")
    _assert_no_forbidden_keys(payload, context=EXCLUSION_PROVENANCE_FILENAME)

    schema_ver = _require_int(
        payload.get("schema_version"),
        context=f"{EXCLUSION_PROVENANCE_FILENAME}:schema_version",
        minimum=1,
    )
    if schema_ver != 1:
        raise ManifestIntegrityError(
            f"Unsupported {EXCLUSION_PROVENANCE_FILENAME} schema_version: {schema_ver!r}"
        )

    dataset = payload.get("dataset")
    if not isinstance(dataset, dict):
        raise ManifestIntegrityError(f"{EXCLUSION_PROVENANCE_FILENAME} missing 'dataset' object.")
    if dataset.get("id") != PINNED_DATASET_ID or dataset.get("revision") != PINNED_DATASET_REVISION:
        raise ManifestIntegrityError(
            f"{EXCLUSION_PROVENANCE_FILENAME} dataset mismatch: expected "
            f"({PINNED_DATASET_ID!r}, {PINNED_DATASET_REVISION!r}), got "
            f"({dataset.get('id')!r}, {dataset.get('revision')!r})."
        )

    records = payload.get("excluded_records")
    if not isinstance(records, list):
        raise ManifestIntegrityError(f"{EXCLUSION_PROVENANCE_FILENAME} missing 'excluded_records' list.")
    if len(records) != expected_artifact["record_count"]:
        raise ManifestIntegrityError(
            f"{EXCLUSION_PROVENANCE_FILENAME} record count mismatch: "
            f"metadata declares {expected_artifact['record_count']}, file has {len(records)}."
        )

    counts = payload.get("counts")
    if counts is not None:
        if not isinstance(counts, dict):
            raise ManifestIntegrityError(f"{EXCLUSION_PROVENANCE_FILENAME}:counts must be an object.")
        if "excluded_ids_total" in counts:
            declared_total = _require_int(
                counts["excluded_ids_total"],
                context=f"{EXCLUSION_PROVENANCE_FILENAME}:counts.excluded_ids_total",
            )
            if declared_total != len(records):
                raise ManifestIntegrityError(
                    f"{EXCLUSION_PROVENANCE_FILENAME}:counts.excluded_ids_total ({declared_total}) "
                    f"does not match excluded_records length ({len(records)})."
                )

    excluded_ids: set[str] = set()
    excluded_groups: set[str] = set()
    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise ManifestIntegrityError(
                f"{EXCLUSION_PROVENANCE_FILENAME}:excluded_records[{idx}] must be a JSON object."
            )
        sid = rec.get("sample_id")
        if not isinstance(sid, str) or not sid.strip() or sid != sid.strip():
            raise ManifestIntegrityError(
                f"{EXCLUSION_PROVENANCE_FILENAME}:excluded_records[{idx}] invalid sample_id {sid!r}."
            )
        if sid in excluded_ids:
            raise ManifestIntegrityError(
                f"{EXCLUSION_PROVENANCE_FILENAME}: duplicate excluded sample_id {sid!r}."
            )
        split = rec.get("split")
        if split not in LABELED_SPLITS:
            raise ManifestIntegrityError(
                f"{EXCLUSION_PROVENANCE_FILENAME}:excluded_records[{idx}] invalid split {split!r}."
            )
        excluded_ids.add(sid)
        if "group" in rec:
            gid = rec["group"]
            if not isinstance(gid, str) or not gid.strip() or gid != gid.strip():
                raise ManifestIntegrityError(
                    f"{EXCLUSION_PROVENANCE_FILENAME}:excluded_records[{idx}] invalid group {gid!r}."
                )
            excluded_groups.add(gid)

    return excluded_ids, excluded_groups, {
        "sha256": digest,
        "byte_size": byte_size,
        "record_count": len(records),
    }


def _verify_parquet_file(
    parquet_path: Path,
    *,
    split: str,
    expected_sha256: str,
    expected_size: int | None = None,
) -> tuple[str, int]:
    if not parquet_path.is_file():
        raise ManifestIntegrityError(f"Missing pinned parquet for split {split!r}: {parquet_path}")
    actual_size = parquet_path.stat().st_size
    if expected_size is not None and actual_size != expected_size:
        raise ManifestIntegrityError(
            f"Parquet byte size mismatch for split {split!r}: expected {expected_size}, got {actual_size}."
        )
    actual_sha = sha256_file(parquet_path)
    if actual_sha != expected_sha256:
        raise ManifestIntegrityError(
            f"Parquet SHA-256 mismatch for split {split!r}: expected {expected_sha256}, got {actual_sha}."
        )
    return actual_sha, actual_size


def verify_manifest_dataset(
    data_dir: Path,
    bundle: FrozenManifestBundle,
    *,
    verify_sample_ids: bool = True,
) -> dict[str, dict[str, Any]]:
    """Verify Train/Dev parquets against frozen metadata SHA-256 pins and queue sample IDs."""
    data_root = Path(data_dir)
    expected_shas = bundle.expected_parquet_sha256
    if not isinstance(expected_shas, Mapping):
        raise ManifestIntegrityError(
            "Manifest bundle lacks pinned train/dev parquet SHA-256 checksums from freeze_metadata.json."
        )
    expected_sizes = bundle.expected_parquet_sizes or {}

    summary: dict[str, dict[str, Any]] = {}
    seen_dataset_ids: dict[str, str] = {}
    split_id_sets: dict[str, set[str]] = {}

    for split in LABELED_SPLITS:
        expected_sha = _require_sha256(
            expected_shas.get(split),
            context=f"manifest.expected_parquet_sha256[{split!r}]",
        )
        raw_size = expected_sizes.get(split)
        expected_size = (
            _require_int(raw_size, context=f"manifest.expected_parquet_sizes[{split!r}]", minimum=1)
            if raw_size is not None
            else None
        )
        relpath = f"rows/qa_mena_{split}_en.parquet"
        parquet_path = data_root / relpath
        actual_sha, actual_size = _verify_parquet_file(
            parquet_path,
            split=split,
            expected_sha256=expected_sha,
            expected_size=expected_size,
        )

        row_count: int | None = None
        if verify_sample_ids:
            # Project ONLY ["id"] so neither question nor answer columns are touched during verification.
            try:
                table = pq.read_table(parquet_path, columns=["id"])
            except Exception as exc:
                raise ManifestIntegrityError(
                    f"Failed reading id column from {parquet_path}: {exc}"
                ) from exc
            row_count = table.num_rows
            ids_set: set[str] = set()
            for idx, raw_id in enumerate(table.column("id").to_pylist()):
                if not isinstance(raw_id, str) or not raw_id.strip() or raw_id != raw_id.strip():
                    raise ManifestIntegrityError(
                        f"Invalid sample id in {relpath} row {idx}: {raw_id!r}"
                    )
                if raw_id in seen_dataset_ids:
                    raise ManifestIntegrityError(
                        f"Duplicate sample_id {raw_id!r} in {relpath} "
                        f"(already seen in {seen_dataset_ids[raw_id]})."
                    )
                seen_dataset_ids[raw_id] = split
                ids_set.add(raw_id)
            split_id_sets[split] = ids_set

        summary[split] = {
            "path": relpath,
            "sha256": actual_sha,
            "size_bytes": actual_size,
            "row_count": row_count,
        }

    if verify_sample_ids:
        for item in bundle.items:
            if item.sample_id not in split_id_sets.get(item.split, ()):
                raise ManifestIntegrityError(
                    f"Unknown manifest sample_id {item.sample_id!r} ({item.batch}) "
                    f"not found in pinned {item.split} parquet."
                )

    return summary


def load_frozen_manifests(
    manifest_dir: Path = DEFAULT_MANIFEST_DIR,
    *,
    expected_total: int | None = DEFAULT_EXPECTED_TOTAL,
    verify_with_sampler: bool = True,
    data_dir: Path | None = None,
) -> FrozenManifestBundle:
    """Load and validate pilot_round_1, pilot_round_2, and audit JSONLs into blind-safe QueueItems."""
    manifest_dir = Path(manifest_dir)
    if not manifest_dir.is_dir():
        raise ManifestIntegrityError(f"Manifest directory does not exist: {manifest_dir}")

    parsed_freeze: _ParsedFreezeMetadata | None = None
    excluded_ids: set[str] = set()
    excluded_groups: set[str] = set()
    file_meta: dict[str, dict[str, Any]] = {}
    actual_digests: dict[str, str] = {}

    if verify_with_sampler:
        parsed_freeze = _parse_freeze_metadata(manifest_dir)
        excluded_ids, excluded_groups, excl_meta = _load_and_verify_exclusion_provenance(
            manifest_dir,
            parsed_freeze.expected_artifacts[EXCLUSION_PROVENANCE_FILENAME],
        )
        file_meta[EXCLUSION_PROVENANCE_FILENAME] = excl_meta
        actual_digests[EXCLUSION_PROVENANCE_FILENAME] = excl_meta["sha256"]
        file_meta[FREEZE_METADATA_FILENAME] = {
            "sha256": parsed_freeze.raw_sha256,
            "byte_size": parsed_freeze.raw_size_bytes,
        }
        actual_digests[FREEZE_METADATA_FILENAME] = parsed_freeze.raw_sha256

    all_items: list[QueueItem] = []
    by_batch: dict[str, tuple[QueueItem, ...]] = {}
    seen_ids: dict[str, str] = {}
    groups_by_batch: dict[str, set[str]] = {batch: set() for batch in BATCH_ORDER}

    for batch in BATCH_ORDER:
        filename = BATCH_FILENAMES[batch]
        path = manifest_dir / filename
        if not path.is_file():
            raise ManifestIntegrityError(f"Missing required manifest file: {path}")
        raw = path.read_bytes()
        digest = sha256_bytes(raw)
        byte_size = len(raw)

        if parsed_freeze is not None:
            expected_art = parsed_freeze.expected_artifacts[filename]
            if digest != expected_art["sha256"]:
                raise ManifestIntegrityError(
                    f"Manifest {filename} SHA-256 mismatch: "
                    f"expected {expected_art['sha256']}, got {digest}."
                )
            if byte_size != expected_art["size_bytes"]:
                raise ManifestIntegrityError(
                    f"Manifest {filename} byte size mismatch: "
                    f"expected {expected_art['size_bytes']}, got {byte_size}."
                )

        actual_digests[filename] = digest
        try:
            text = raw.decode("utf-8" if parsed_freeze is not None else "utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ManifestIntegrityError(f"Manifest {filename} is not valid UTF-8: {exc}") from exc

        batch_items: list[QueueItem] = []
        split_counts: dict[str, int] = {split: 0 for split in LABELED_SPLITS}
        for lineno, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                if parsed_freeze is not None:
                    raise ManifestIntegrityError(f"{filename}:{lineno}: blank line not allowed in frozen JSONL")
                continue
            try:
                obj = strict_loads(line)
            except ValueError as exc:
                raise ManifestIntegrityError(f"{filename}:{lineno}: invalid JSON: {exc}") from exc
            if not isinstance(obj, dict):
                raise ManifestIntegrityError(f"{filename}:{lineno}: manifest row must be a JSON object")
            _assert_no_forbidden_keys(obj, context=f"{filename}:{lineno}")

            sample_id = obj.get("sample_id")
            if not isinstance(sample_id, str) or not sample_id.strip() or sample_id != sample_id.strip():
                raise ManifestIntegrityError(f"{filename}:{lineno}: sample_id must be a nonblank trimmed string")

            split = obj.get("split")
            if split not in LABELED_SPLITS:
                raise ManifestIntegrityError(
                    f"{filename}:{lineno}: split must be one of {LABELED_SPLITS} (got {split!r}); devtest is excluded"
                )

            if sample_id in seen_ids:
                raise ManifestIntegrityError(
                    f"{filename}:{lineno}: duplicate sample_id {sample_id!r} (already seen in {seen_ids[sample_id]})"
                )

            if parsed_freeze is not None:
                if obj.get("role") != batch:
                    raise ManifestIntegrityError(
                        f"{filename}:{lineno}: role mismatch (expected {batch!r}, got {obj.get('role')!r})"
                    )
                if obj.get("dataset_revision") != PINNED_DATASET_REVISION:
                    raise ManifestIntegrityError(
                        f"{filename}:{lineno}: dataset_revision mismatch "
                        f"(expected {PINNED_DATASET_REVISION!r}, got {obj.get('dataset_revision')!r})"
                    )
                if sample_id in excluded_ids:
                    raise ManifestIntegrityError(
                        f"{filename}:{lineno}: excluded sample_id {sample_id!r} leaked into frozen queue"
                    )
                group_id = obj.get("group")
                if not isinstance(group_id, str) or not group_id.strip() or group_id != group_id.strip():
                    raise ManifestIntegrityError(
                        f"{filename}:{lineno}: group must be a nonblank trimmed string"
                    )
                if group_id in excluded_groups:
                    raise ManifestIntegrityError(
                        f"{filename}:{lineno}: excluded group {group_id!r} leaked into frozen queue"
                    )
                if batch in {"pilot_round_1", "pilot_round_2"} and group_id in groups_by_batch[batch]:
                    raise ManifestIntegrityError(
                        f"{filename}:{lineno}: duplicate group {group_id!r} within {batch}"
                    )
                groups_by_batch[batch].add(group_id)

            seen_ids[sample_id] = filename
            split_counts[split] += 1
            # Intentionally retain ONLY blind-safe queue fields; never expose risk strata or model labels.
            item = QueueItem(sample_id=sample_id, batch=batch, split=split, queue_index=len(batch_items))
            batch_items.append(item)
            all_items.append(item)

        if not batch_items:
            raise ManifestIntegrityError(f"Manifest {filename} contains no sample records.")

        if parsed_freeze is not None:
            expected_count = parsed_freeze.expected_artifacts[filename]["record_count"]
            if len(batch_items) != expected_count:
                raise ManifestIntegrityError(
                    f"Manifest {filename} row count mismatch: "
                    f"metadata declares {expected_count}, parsed {len(batch_items)}."
                )
            expected_splits = EXPECTED_BATCH_SPLIT_COUNTS[batch]
            if split_counts != expected_splits:
                raise ManifestIntegrityError(
                    f"Manifest {filename} split allocation mismatch: "
                    f"expected {expected_splits}, got {split_counts}."
                )

        by_batch[batch] = tuple(batch_items)
        file_meta[filename] = {
            "sha256": digest,
            "byte_size": byte_size,
            "row_count": len(batch_items),
        }

    if parsed_freeze is not None:
        if groups_by_batch["pilot_round_1"] & groups_by_batch["pilot_round_2"]:
            raise ManifestIntegrityError("Pilot round 1 and pilot round 2 share a duplicate group.")
        if groups_by_batch["audit"] & (groups_by_batch["pilot_round_1"] | groups_by_batch["pilot_round_2"]):
            raise ManifestIntegrityError("Audit batch shares a duplicate group with a pilot round.")

    if expected_total is not None and expected_total > 0 and len(all_items) != expected_total:
        raise ManifestIntegrityError(
            f"Expected {expected_total} unique labeled sample IDs across manifests, found {len(all_items)}."
        )

    fp_entries = [[name, actual_digests[name]] for name in sorted(actual_digests)]
    manifest_fingerprint = sha256_bytes(canonical_json(fp_entries).encode("utf-8"))
    bundle = FrozenManifestBundle(
        manifest_dir=manifest_dir,
        manifest_fingerprint=manifest_fingerprint,
        files=file_meta,
        items=tuple(all_items),
        by_batch=by_batch,
        sampler_verified=parsed_freeze is not None,
        dataset_id=parsed_freeze.dataset_id if parsed_freeze is not None else None,
        dataset_revision=parsed_freeze.dataset_revision if parsed_freeze is not None else None,
        expected_parquet_sha256=(
            dict(parsed_freeze.expected_parquet_sha256) if parsed_freeze is not None else None
        ),
        expected_parquet_sizes=(
            dict(parsed_freeze.expected_parquet_sizes) if parsed_freeze is not None else None
        ),
        historical_codebook_sha256=(
            parsed_freeze.historical_codebook_sha256 if parsed_freeze is not None else None
        ),
        freeze_metadata=copy.deepcopy(parsed_freeze.raw_payload) if parsed_freeze is not None else None,
    )
    if data_dir is not None:
        verify_manifest_dataset(data_dir, bundle)
    return bundle


class DatasetRepository:
    """Strictly separated dataset loader: Pass A projects only (id, image, question); Pass B requires SQLite lock."""

    def __init__(
        self,
        data_dir: Path = DEFAULT_DATA_DIR,
        *,
        manifest: FrozenManifestBundle | None = None,
        reference_loader: Callable[[str, str], Mapping[str, Any]] | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.manifest = manifest
        self._reference_loader = reference_loader or self._default_reference_loader
        self._pass_a_index: dict[str, dict[str, dict[str, Any]]] = {}
        self._manifest_splits_by_id: dict[str, str] | None = (
            {item.sample_id: item.split for item in manifest.items}
            if manifest is not None
            else None
        )
        self._expected_parquet_sha256: dict[str, str] | None = None
        self._expected_parquet_sizes: dict[str, int] | None = None
        if manifest is not None:
            if manifest.expected_parquet_sha256 is not None:
                self._expected_parquet_sha256 = dict(manifest.expected_parquet_sha256)
                self._expected_parquet_sizes = (
                    dict(manifest.expected_parquet_sizes)
                    if manifest.expected_parquet_sizes is not None
                    else None
                )
                verify_manifest_dataset(self.data_dir, manifest)
            elif manifest.sampler_verified:
                raise ManifestIntegrityError(
                    "Verified manifest bundle lacks pinned train/dev parquet SHA-256 checksums."
                )

    def _split_parquet_path(self, split: str) -> Path:
        if split not in LABELED_SPLITS:
            raise ValueError(f"Annotation supports only labeled splits {LABELED_SPLITS}, got {split!r}")
        path = self.data_dir / "rows" / f"qa_mena_{split}_en.parquet"
        if not path.is_file():
            if self._expected_parquet_sha256 is not None:
                raise ManifestIntegrityError(f"Missing pinned parquet for split {split!r}: {path}")
            raise FileNotFoundError(f"Missing parquet for split {split!r}: {path}")
        if self._expected_parquet_sha256 is not None:
            _verify_parquet_file(
                path,
                split=split,
                expected_sha256=self._expected_parquet_sha256[split],
                expected_size=(
                    self._expected_parquet_sizes[split]
                    if self._expected_parquet_sizes is not None and split in self._expected_parquet_sizes
                    else None
                ),
            )
        return path

    def _check_manifest_sample(self, sample_id: str, split: str) -> None:
        if self._manifest_splits_by_id is None:
            return
        expected_split = self._manifest_splits_by_id.get(sample_id)
        if expected_split is None:
            raise KeyError(f"Sample {sample_id!r} is not in the frozen manifest.")
        if expected_split != split:
            raise ManifestIntegrityError(
                f"Split mismatch for sample {sample_id!r}: manifest expects {expected_split!r}, got {split!r}."
            )

    def _load_pass_a_split(self, split: str) -> dict[str, dict[str, Any]]:
        if split in self._pass_a_index:
            return self._pass_a_index[split]
        path = self._split_parquet_path(split)
        # Strict Arrow column projection: never read the 'answer' column for Pass A.
        table = pq.read_table(path, columns=["id", "image", "question"])
        ids = table.column("id").to_pylist()
        images = table.column("image").to_pylist()
        questions = table.column("question").to_pylist()
        index: dict[str, dict[str, Any]] = {}
        for row_id, image, question in zip(ids, images, questions):
            key = str(row_id)
            index[key] = {"id": key, "image": image, "question": question}
        self._pass_a_index[split] = index
        return index

    def load_pass_a_input(self, sample_id: str, split: str) -> dict[str, Any]:
        """Project only (image, question) via prepare_input('a', row) and validate safe image path."""
        self._check_manifest_sample(sample_id, split)
        split_index = self._load_pass_a_split(split)
        if sample_id not in split_index:
            raise KeyError(f"Sample {sample_id!r} not found in split {split!r}")
        raw_row = split_index[sample_id]
        projected = prepare_input("a", raw_row)
        safe = validate_safe_image_path(projected["image"], self.data_dir)
        if not safe.is_valid or safe.resolved_path is None:
            raise ValueError(f"Unsafe image path for {sample_id!r}: {safe.reason}")
        return {
            "sample_id": sample_id,
            "split": split,
            "image": safe.normalized_rel_path,
            "image_path": safe.resolved_path,
            "question": projected["question"],
        }

    def _default_reference_loader(self, sample_id: str, split: str) -> dict[str, Any]:
        """Read ONLY the requested sample's reference row from parquet without caching all answers."""
        path = self._split_parquet_path(split)
        try:
            table = pq.read_table(
                path,
                columns=["id", "image", "question", "answer"],
                filters=[("id", "==", sample_id)],
            )
            rows = table.to_pylist()
        except Exception:
            rows = []

        if not rows:
            table = pq.read_table(path, columns=["id", "image", "question", "answer"])
            for row in table.to_pylist():
                if str(row.get("id")) == sample_id:
                    rows = [row]
                    break

        if not rows:
            raise KeyError(f"Sample {sample_id!r} not found in split {split!r}")
        return dict(rows[0])

    def load_pass_b_input(
        self,
        sample_id: str,
        split: str,
        *,
        store: AnnotationStore,
    ) -> dict[str, Any]:
        """Load Pass B input including reference ONLY after durable SQLite Pass A lock and batch gate pass."""
        self._check_manifest_sample(sample_id, split)
        store.require_sample_accessible(sample_id)
        store.require_pass_a_locked(sample_id)
        return self._load_reference_input(sample_id, split)

    def _load_reference_input(self, sample_id: str, split: str) -> dict[str, Any]:
        """Project reference fields after the caller enforces its Pass A gate."""
        self._check_manifest_sample(sample_id, split)
        raw_row = self._reference_loader(sample_id, split)
        projected = prepare_input("b", raw_row)
        safe = validate_safe_image_path(projected["image"], self.data_dir)
        if not safe.is_valid or safe.resolved_path is None:
            raise ValueError(f"Unsafe image path for {sample_id!r}: {safe.reason}")
        return {
            "sample_id": sample_id,
            "split": split,
            "image": safe.normalized_rel_path,
            "image_path": safe.resolved_path,
            "question": projected["question"],
            "reference_answer": projected["reference_answer"],
        }


def default_pass_a_draft(sample_id: str, taxonomy_version: str) -> dict[str, Any]:
    """Return an unpresumed Pass A draft skeleton."""
    return {
        "sample_id": sample_id,
        "taxonomy_version": taxonomy_version,
        "pass": "A",
        "domain": None,
        "subcategory": None,
        "intent_primary": None,
        "intent_secondary": None,
        "compound": None,
        "skills": [],
        "evidence": [],
        "evidence_notes": "",
        "country": {
            "name": None,
            "attributed_to": None,
            "source": None,
            "basis": None,
        },
        "image_attributes": {
            "type": None,
            "subject_count_mode": None,
            "subject_count": None,
            "flags": [],
        },
    }


def default_pass_b_draft(sample_id: str, taxonomy_version: str) -> dict[str, Any]:
    """Return an unpresumed Pass B draft skeleton with stable row IDs."""
    return {
        "sample_id": sample_id,
        "taxonomy_version": taxonomy_version,
        "pass": "B",
        "answer_type": None,
        "required_claims": [
            {
                "row_id": 1,
                "claim": "",
                "evidence": [],
                "support": None,
                "notes": "",
            }
        ],
        "next_claim_row_id": 2,
        "extra_reference_details": [],
        "next_extra_row_id": 1,
        "answerability": None,
        "reference_uncertainty": None,
        "disagreement_notes": "",
    }


def _clean_nullable_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def canonicalize_pass_a_payload(
    draft: Mapping[str, Any],
    *,
    sample_id: str,
    taxonomy_version: str,
) -> dict[str, Any]:
    """Convert a Pass A draft/form dict into a strict schema-shaped Pass A payload."""
    _check_canonical_identity(draft, sample_id=sample_id, taxonomy_version=taxonomy_version, pass_name="A")

    compound = draft.get("compound")
    intent_primary = draft.get("intent_primary")
    intent_secondary = draft.get("intent_secondary")
    if compound is False:
        intent_secondary = None

    raw_country = draft.get("country") if isinstance(draft.get("country"), Mapping) else {}
    country_source = raw_country.get("source")
    if country_source == "none":
        country = {
            "name": None,
            "attributed_to": None,
            "source": "none",
            "basis": None,
        }
    else:
        country = {
            "name": _clean_nullable_text(raw_country.get("name")),
            "attributed_to": _clean_nullable_text(raw_country.get("attributed_to")),
            "source": country_source,
            "basis": _clean_nullable_text(raw_country.get("basis")),
        }

    raw_img = draft.get("image_attributes") if isinstance(draft.get("image_attributes"), Mapping) else {}
    if "subject_count_mode" in raw_img:
        sc_mode = raw_img.get("subject_count_mode")
        raw_sc = raw_img.get("subject_count")
        if sc_mode == "null":
            subject_count: Any = None
        elif sc_mode == "count":
            subject_count = int(raw_sc) if isinstance(raw_sc, int) and not isinstance(raw_sc, bool) else ""
        else:
            subject_count = ""
    else:
        subject_count = raw_img.get("subject_count")

    notes = draft.get("evidence_notes")
    evidence_notes = notes.strip() if isinstance(notes, str) else ""

    return {
        "sample_id": sample_id,
        "taxonomy_version": taxonomy_version,
        "pass": "A",
        "domain": draft.get("domain"),
        "subcategory": draft.get("subcategory"),
        "intent_primary": intent_primary,
        "intent_secondary": intent_secondary,
        "compound": compound,
        "skills": list(draft.get("skills") or []),
        "evidence": list(draft.get("evidence") or []),
        "evidence_notes": evidence_notes,
        "country": country,
        "image_attributes": {
            "type": raw_img.get("type"),
            "subject_count": subject_count,
            "flags": list(raw_img.get("flags") or []),
        },
    }


def canonicalize_pass_b_payload(
    draft: Mapping[str, Any],
    *,
    sample_id: str,
    taxonomy_version: str,
) -> dict[str, Any]:
    """Convert a Pass B draft/form dict into a strict schema-shaped Pass B payload."""
    _check_canonical_identity(draft, sample_id=sample_id, taxonomy_version=taxonomy_version, pass_name="B")

    reference_uncertainty = draft.get("reference_uncertainty")
    answer_type = "unknown" if reference_uncertainty == "missing_or_unusable" else draft.get("answer_type")

    raw_claims = draft.get("required_claims") or []
    claims: list[dict[str, Any]] = []
    for item in raw_claims:
        if not isinstance(item, Mapping):
            continue
        claim_text = str(item.get("claim") or "").strip()
        evidence = list(item.get("evidence") or [])
        support = item.get("support")
        notes = str(item.get("notes") or "").strip()
        is_blank_row = not claim_text and not evidence and support is None and not notes
        if reference_uncertainty == "missing_or_unusable" and is_blank_row:
            continue
        claims.append(
            {
                "claim": claim_text,
                "evidence": evidence,
                "support": support,
                "notes": notes,
            }
        )

    raw_extras = draft.get("extra_reference_details") or []
    extras: list[str] = []
    for item in raw_extras:
        text = item.get("text") if isinstance(item, Mapping) else item
        cleaned = str(text or "").strip()
        if cleaned:
            extras.append(cleaned)

    return {
        "sample_id": sample_id,
        "taxonomy_version": taxonomy_version,
        "pass": "B",
        "answer_type": answer_type,
        "required_claims": claims,
        "extra_reference_details": extras,
        "answerability": draft.get("answerability"),
        "reference_uncertainty": reference_uncertainty,
        "disagreement_notes": _clean_nullable_text(draft.get("disagreement_notes")),
    }


def hydrate_pass_a_draft(record: Mapping[str, Any], *, sample_id: str, taxonomy_version: str) -> dict[str, Any]:
    """Hydrate a stored Pass A record/draft into UI draft form state."""
    draft = default_pass_a_draft(sample_id, taxonomy_version)
    for key in (
        "country_review",
        "domain",
        "subcategory",
        "intent_primary",
        "intent_secondary",
        "compound",
        "skills",
        "evidence",
        "evidence_notes",
    ):
        if key in record:
            draft[key] = copy.deepcopy(record[key])
    if isinstance(record.get("country"), Mapping):
        for key in ("name", "attributed_to", "source", "basis"):
            if key in record["country"]:
                draft["country"][key] = record["country"][key]
    if isinstance(record.get("image_attributes"), Mapping):
        img = record["image_attributes"]
        draft["image_attributes"]["type"] = img.get("type")
        draft["image_attributes"]["flags"] = list(img.get("flags") or [])
        if "subject_count_mode" in img:
            draft["image_attributes"]["subject_count_mode"] = img["subject_count_mode"]
            draft["image_attributes"]["subject_count"] = img.get("subject_count")
        elif "subject_count" in img:
            sc = img.get("subject_count")
            if sc is None:
                draft["image_attributes"]["subject_count_mode"] = "null" if img.get("type") is not None else None
                draft["image_attributes"]["subject_count"] = None
            else:
                draft["image_attributes"]["subject_count_mode"] = "count"
                draft["image_attributes"]["subject_count"] = sc
    return draft


def hydrate_pass_b_draft(record: Mapping[str, Any], *, sample_id: str, taxonomy_version: str) -> dict[str, Any]:
    """Hydrate a stored Pass B record/draft into UI draft state with stable row IDs."""
    draft = default_pass_b_draft(sample_id, taxonomy_version)
    draft["answer_type"] = record.get("answer_type")
    draft["answerability"] = record.get("answerability")
    draft["reference_uncertainty"] = record.get("reference_uncertainty")
    dis = record.get("disagreement_notes")
    draft["disagreement_notes"] = "" if dis is None else str(dis)

    claims_out: list[dict[str, Any]] = []
    max_claim_id = 0
    for idx, item in enumerate(record.get("required_claims") or [], 1):
        if not isinstance(item, Mapping):
            continue
        rid = item.get("row_id")
        row_id = int(rid) if isinstance(rid, int) and rid > 0 else idx
        max_claim_id = max(max_claim_id, row_id)
        claims_out.append(
            {
                "row_id": row_id,
                "claim": str(item.get("claim") or ""),
                "evidence": list(item.get("evidence") or []),
                "support": item.get("support"),
                "notes": str(item.get("notes") or ""),
            }
        )
    draft["required_claims"] = claims_out
    draft["next_claim_row_id"] = max(int(record.get("next_claim_row_id") or 1), max_claim_id + 1)

    extras_out: list[dict[str, Any]] = []
    max_extra_id = 0
    for idx, item in enumerate(record.get("extra_reference_details") or [], 1):
        if isinstance(item, Mapping):
            rid = item.get("row_id")
            row_id = int(rid) if isinstance(rid, int) and rid > 0 else idx
            text = str(item.get("text") or "")
        else:
            row_id = idx
            text = str(item)
        max_extra_id = max(max_extra_id, row_id)
        extras_out.append({"row_id": row_id, "text": text})
    draft["extra_reference_details"] = extras_out
    draft["next_extra_row_id"] = max(int(record.get("next_extra_row_id") or 1), max_extra_id + 1)
    return draft


def _check_canonical_identity(
    payload: Mapping[str, Any],
    *,
    sample_id: str,
    taxonomy_version: str,
    pass_name: str,
) -> None:
    supplied_id = payload.get("sample_id")
    if supplied_id is not None and supplied_id != sample_id:
        raise IdentityMismatchError(
            f"Canonical sample_id mismatch: expected {sample_id!r}, got {supplied_id!r}"
        )
    supplied_ver = payload.get("taxonomy_version")
    if supplied_ver is not None and supplied_ver != taxonomy_version:
        raise IdentityMismatchError(
            f"Canonical taxonomy_version mismatch: expected {taxonomy_version!r}, got {supplied_ver!r}"
        )
    supplied_pass = payload.get("pass")
    if supplied_pass is not None and supplied_pass != pass_name:
        raise IdentityMismatchError(
            f"Canonical pass mismatch: expected {pass_name!r}, got {supplied_pass!r}"
        )


def validate_payload(
    pass_name: str,
    payload: Mapping[str, Any],
    schemas: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    """Validate a canonical Pass A or Pass B payload and return human-readable error strings."""
    key = pass_name.lower()
    validator = Draft202012Validator(schemas[key])
    errors = sorted(validator.iter_errors(dict(payload)), key=lambda err: (err.json_path, err.message))
    return [f"{err.json_path}: {err.message}" for err in errors]


class ActiveTimeTracker:
    """Measure connected active seconds per (sample_id, pass) using capped deltas to exclude offline time."""

    def __init__(
        self,
        *,
        max_delta_seconds: float = DEFAULT_MAX_DELTA_SECONDS,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.max_delta_seconds = float(max_delta_seconds)
        self._clock = clock or time.monotonic
        self._active_key: tuple[str, str] | None = None
        self._last_tick: float | None = None

    def focus(self, sample_id: str, pass_name: str) -> float:
        """Return capped active delta if staying on the same (sample, pass), else reset without counting offline gap."""
        now = float(self._clock())
        key = (sample_id, pass_name)
        if self._active_key == key and self._last_tick is not None:
            delta = max(0.0, min(now - self._last_tick, self.max_delta_seconds))
            self._last_tick = now
            return delta
        self._active_key = key
        self._last_tick = now
        return 0.0

    def consume_delta(self, sample_id: str, pass_name: str) -> float:
        """Consume and return capped active elapsed seconds since the previous tick for this (sample, pass)."""
        return self.focus(sample_id, pass_name)

    def reset(self) -> None:
        self._active_key = None
        self._last_tick = None


class AnnotationStore:
    """SQLite transactional store with CAS, append-only revisions, audit gating, timing, and snapshot export."""

    def __init__(
        self,
        db_path: Path = DEFAULT_DB_PATH,
        manifest: FrozenManifestBundle | None = None,
        protocol: ProtocolSnapshot | None = None,
        *,
        allow_archived_protocol: bool = False,
        max_delta_seconds: float = DEFAULT_MAX_DELTA_SECONDS,
    ) -> None:
        if manifest is None or protocol is None:
            raise ValueError("Both manifest and protocol snapshot must be provided.")
        self.db_path = Path(db_path)
        if manifest.sampler_verified:
            if self.db_path.resolve().is_relative_to(manifest.manifest_dir.resolve()):
                raise ManifestIntegrityError(
                    f"Runtime database path {self.db_path} must not be inside frozen manifest directory {manifest.manifest_dir}."
                )
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.manifest = manifest
        self.disk_protocol = protocol
        self.protocol = protocol
        self.opened_from_archive = False
        self.disk_protocol_differs = False
        self.max_delta_seconds = float(max_delta_seconds)
        self._init_and_bind(allow_archived_protocol=allow_archived_protocol)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=10.0,
            isolation_level=None,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 5000")
        try:
            conn.execute("PRAGMA journal_mode = WAL")
        except sqlite3.OperationalError:
            pass
        return conn

    def _init_and_bind(self, *, allow_archived_protocol: bool) -> None:
        conn = self._connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS protocol_snapshots (
                    protocol_fingerprint TEXT PRIMARY KEY,
                    taxonomy_version TEXT NOT NULL,
                    taxonomy_status TEXT NOT NULL,
                    recorded_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS protocol_snapshot_files (
                    protocol_fingerprint TEXT NOT NULL
                        REFERENCES protocol_snapshots(protocol_fingerprint),
                    rel_path TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    content BLOB NOT NULL,
                    PRIMARY KEY (protocol_fingerprint, rel_path)
                );

                CREATE TABLE IF NOT EXISTS workspace_meta (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    manifest_fingerprint TEXT NOT NULL,
                    manifest_files_json TEXT NOT NULL,
                    initial_protocol_fingerprint TEXT NOT NULL
                        REFERENCES protocol_snapshots(protocol_fingerprint),
                    active_protocol_fingerprint TEXT NOT NULL
                        REFERENCES protocol_snapshots(protocol_fingerprint),
                    taxonomy_version TEXT NOT NULL,
                    taxonomy_status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS protocol_freezes (
                    freeze_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    manifest_fingerprint TEXT NOT NULL,
                    protocol_fingerprint TEXT NOT NULL
                        REFERENCES protocol_snapshots(protocol_fingerprint),
                    taxonomy_version TEXT NOT NULL,
                    taxonomy_status TEXT NOT NULL,
                    pilot_round_1_completed INTEGER NOT NULL,
                    pilot_round_2_completed INTEGER NOT NULL,
                    reviewer_note TEXT NOT NULL,
                    frozen_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS samples (
                    sample_id TEXT PRIMARY KEY,
                    batch TEXT NOT NULL CHECK (batch IN ('pilot_round_1', 'pilot_round_2', 'audit')),
                    split TEXT NOT NULL CHECK (split IN ('train', 'dev')),
                    queue_index INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS pass_records (
                    sample_id TEXT NOT NULL REFERENCES samples(sample_id),
                    pass TEXT NOT NULL CHECK (pass IN ('A', 'B')),
                    status TEXT NOT NULL CHECK (status IN ('draft', 'completed')),
                    payload_json TEXT NOT NULL,
                    payload_sha256 TEXT NOT NULL,
                    version INTEGER NOT NULL DEFAULT 1,
                    protocol_fingerprint TEXT NOT NULL
                        REFERENCES protocol_snapshots(protocol_fingerprint),
                    elapsed_seconds REAL NOT NULL DEFAULT 0.0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    completed_at TEXT,
                    PRIMARY KEY (sample_id, pass)
                );

                CREATE TABLE IF NOT EXISTS pass_revisions (
                    revision_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sample_id TEXT NOT NULL REFERENCES samples(sample_id),
                    pass TEXT NOT NULL CHECK (pass IN ('A', 'B')),
                    record_version INTEGER NOT NULL,
                    event_type TEXT NOT NULL CHECK (event_type IN ('draft_save', 'complete_lock', 'complete_save')),
                    status TEXT NOT NULL CHECK (status IN ('draft', 'completed')),
                    payload_json TEXT NOT NULL,
                    payload_sha256 TEXT NOT NULL,
                    protocol_fingerprint TEXT NOT NULL
                        REFERENCES protocol_snapshots(protocol_fingerprint),
                    elapsed_seconds REAL NOT NULL,
                    recorded_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sample_feedback (
                    feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sample_id TEXT NOT NULL REFERENCES samples(sample_id),
                    batch TEXT NOT NULL CHECK (batch IN ('pilot_round_1', 'pilot_round_2', 'audit')),
                    pass_context TEXT NOT NULL CHECK (pass_context IN ('A', 'B', 'general')),
                    note TEXT NOT NULL,
                    protocol_fingerprint TEXT NOT NULL
                        REFERENCES protocol_snapshots(protocol_fingerprint),
                    created_at TEXT NOT NULL
                );

                CREATE TRIGGER IF NOT EXISTS trg_pass_revisions_no_update
                BEFORE UPDATE ON pass_revisions
                BEGIN
                    SELECT RAISE(ABORT, 'pass_revisions is append-only');
                END;

                CREATE TRIGGER IF NOT EXISTS trg_pass_revisions_no_delete
                BEFORE DELETE ON pass_revisions
                BEGIN
                    SELECT RAISE(ABORT, 'pass_revisions is append-only');
                END;

                CREATE TRIGGER IF NOT EXISTS trg_sample_feedback_no_update
                BEFORE UPDATE ON sample_feedback
                BEGIN
                    SELECT RAISE(ABORT, 'sample_feedback is append-only');
                END;

                CREATE TRIGGER IF NOT EXISTS trg_sample_feedback_no_delete
                BEFORE DELETE ON sample_feedback
                BEGIN
                    SELECT RAISE(ABORT, 'sample_feedback is append-only');
                END;
                """
            )
            # Re-open explicit transaction after executescript (which implicitly commits).
            conn.execute("BEGIN IMMEDIATE")
            meta = conn.execute("SELECT * FROM workspace_meta WHERE id = 1").fetchone()
            now = utc_now_iso()
            if meta is None:
                self._store_protocol_snapshot(conn, self.disk_protocol, now)
                conn.execute(
                    """
                    INSERT INTO workspace_meta (
                        id, manifest_fingerprint, manifest_files_json,
                        initial_protocol_fingerprint, active_protocol_fingerprint,
                        taxonomy_version, taxonomy_status, created_at, updated_at
                    ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        self.manifest.manifest_fingerprint,
                        canonical_json(self.manifest.files),
                        self.disk_protocol.protocol_fingerprint,
                        self.disk_protocol.protocol_fingerprint,
                        self.disk_protocol.taxonomy_version,
                        self.disk_protocol.taxonomy_status,
                        now,
                        now,
                    ),
                )
                conn.executemany(
                    "INSERT INTO samples (sample_id, batch, split, queue_index) VALUES (?, ?, ?, ?)",
                    [(it.sample_id, it.batch, it.split, it.queue_index) for it in self.manifest.items],
                )
            else:
                if meta["manifest_fingerprint"] != self.manifest.manifest_fingerprint:
                    raise ManifestMismatchError(
                        f"Database is bound to manifest {meta['manifest_fingerprint'][:12]}, "
                        f"but manifest dir hashes to {self.manifest.manifest_fingerprint[:12]}."
                    )
                stored_samples = [
                    (r["sample_id"], r["batch"], r["split"], r["queue_index"])
                    for r in conn.execute(
                        "SELECT sample_id, batch, split, queue_index FROM samples ORDER BY batch, queue_index"
                    ).fetchall()
                ]
                expected_samples = sorted(
                    [(it.sample_id, it.batch, it.split, it.queue_index) for it in self.manifest.items],
                    key=lambda row: (row[1], row[3]),
                )
                if stored_samples != expected_samples:
                    raise ManifestMismatchError("Database sample table does not match frozen manifest items.")

                active_fp = meta["active_protocol_fingerprint"]
                if active_fp != self.disk_protocol.protocol_fingerprint:
                    if not allow_archived_protocol:
                        raise ProtocolMismatchError(active_fp, self.disk_protocol.protocol_fingerprint)
                    self.protocol = self._load_archived_protocol(conn, active_fp)
                    self.opened_from_archive = True
                    self.disk_protocol_differs = True
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def _store_protocol_snapshot(self, conn: sqlite3.Connection, snapshot: ProtocolSnapshot, now: str) -> None:
        conn.execute(
            """
            INSERT OR IGNORE INTO protocol_snapshots (
                protocol_fingerprint, taxonomy_version, taxonomy_status, recorded_at
            ) VALUES (?, ?, ?, ?)
            """,
            (snapshot.protocol_fingerprint, snapshot.taxonomy_version, snapshot.taxonomy_status, now),
        )
        conn.executemany(
            """
            INSERT OR IGNORE INTO protocol_snapshot_files (
                protocol_fingerprint, rel_path, sha256, content
            ) VALUES (?, ?, ?, ?)
            """,
            [
                (snapshot.protocol_fingerprint, rel, digest, sqlite3.Binary(raw))
                for rel, (digest, raw) in snapshot.files.items()
            ],
        )

    def _load_archived_protocol(self, conn: sqlite3.Connection, fingerprint: str) -> ProtocolSnapshot:
        rows = conn.execute(
            "SELECT rel_path, sha256, content FROM protocol_snapshot_files WHERE protocol_fingerprint = ?",
            (fingerprint,),
        ).fetchall()
        if not rows:
            raise ProtocolIntegrityError(f"Archived protocol snapshot {fingerprint} not found in database.")
        files = {row["rel_path"]: (row["sha256"], bytes(row["content"])) for row in rows}
        return protocol_snapshot_from_files(files)

    def get_workspace_meta(self) -> dict[str, Any]:
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM workspace_meta WHERE id = 1").fetchone()
            return dict(row) if row is not None else {}
        finally:
            conn.close()

    def get_archived_protocol(self, fingerprint: str | None = None) -> ProtocolSnapshot:
        conn = self._connect()
        try:
            fp = fingerprint or self.protocol.protocol_fingerprint
            return self._load_archived_protocol(conn, fp)
        finally:
            conn.close()

    def adopt_protocol_revision(self, new_protocol: ProtocolSnapshot) -> None:
        """Explicitly bind an unfrozen workspace to an updated protocol snapshot (e.g., after pilot refinement)."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            freeze = conn.execute("SELECT 1 FROM protocol_freezes LIMIT 1").fetchone()
            if freeze is not None:
                raise AuditGateError("Cannot change protocol snapshot after reviewer protocol freeze is persisted.")
            now = utc_now_iso()
            self._store_protocol_snapshot(conn, new_protocol, now)
            conn.execute(
                """
                UPDATE workspace_meta
                SET active_protocol_fingerprint = ?, taxonomy_version = ?, taxonomy_status = ?, updated_at = ?
                WHERE id = 1
                """,
                (new_protocol.protocol_fingerprint, new_protocol.taxonomy_version, new_protocol.taxonomy_status, now),
            )
            conn.execute("COMMIT")
            self.protocol = new_protocol
            self.opened_from_archive = False
            self.disk_protocol_differs = new_protocol.protocol_fingerprint != self.disk_protocol.protocol_fingerprint
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def _row_to_pass_record(self, row: sqlite3.Row) -> PassRecord:
        return PassRecord(
            sample_id=row["sample_id"],
            pass_name=row["pass"],
            status=row["status"],
            payload=strict_loads(row["payload_json"]),
            version=int(row["version"]),
            protocol_fingerprint=row["protocol_fingerprint"],
            elapsed_seconds=float(row["elapsed_seconds"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            completed_at=row["completed_at"],
        )

    def _sample_batch(self, conn: sqlite3.Connection, sample_id: str) -> str:
        row = conn.execute("SELECT batch FROM samples WHERE sample_id = ?", (sample_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown sample_id {sample_id!r} not in frozen manifest.")
        return str(row["batch"])

    def _batch_progress_tx(self, conn: sqlite3.Connection, batch: str) -> BatchProgress:
        total = int(conn.execute("SELECT COUNT(*) FROM samples WHERE batch = ?", (batch,)).fetchone()[0])
        a_draft = int(
            conn.execute(
                """
                SELECT COUNT(*) FROM pass_records pr
                JOIN samples s ON s.sample_id = pr.sample_id
                WHERE s.batch = ? AND pr.pass = 'A' AND pr.status = 'draft'
                """,
                (batch,),
            ).fetchone()[0]
        )
        a_locked = int(
            conn.execute(
                """
                SELECT COUNT(*) FROM pass_records pr
                JOIN samples s ON s.sample_id = pr.sample_id
                WHERE s.batch = ? AND pr.pass = 'A' AND pr.status = 'completed'
                """,
                (batch,),
            ).fetchone()[0]
        )
        b_draft = int(
            conn.execute(
                """
                SELECT COUNT(*) FROM pass_records pr
                JOIN samples s ON s.sample_id = pr.sample_id
                WHERE s.batch = ? AND pr.pass = 'B' AND pr.status = 'draft'
                """,
                (batch,),
            ).fetchone()[0]
        )
        completed_pairs = int(
            conn.execute(
                """
                SELECT COUNT(*) FROM samples s
                JOIN pass_records a ON a.sample_id = s.sample_id AND a.pass = 'A' AND a.status = 'completed'
                JOIN pass_records b ON b.sample_id = s.sample_id AND b.pass = 'B' AND b.status = 'completed'
                WHERE s.batch = ?
                """,
                (batch,),
            ).fetchone()[0]
        )
        return BatchProgress(
            batch=batch,
            total=total,
            pass_a_draft=a_draft,
            pass_a_locked=a_locked,
            pass_b_draft=b_draft,
            completed_pairs=completed_pairs,
        )

    def _audit_gate_status_tx(self, conn: sqlite3.Connection) -> tuple[bool, list[str], ProtocolFreeze | None]:
        reasons: list[str] = []
        freeze_row = conn.execute(
            "SELECT * FROM protocol_freezes ORDER BY freeze_id DESC LIMIT 1"
        ).fetchone()
        freeze: ProtocolFreeze | None = None
        if freeze_row is None:
            reasons.append("Explicit reviewer protocol freeze has not been persisted.")
        else:
            freeze = ProtocolFreeze(
                freeze_id=int(freeze_row["freeze_id"]),
                manifest_fingerprint=freeze_row["manifest_fingerprint"],
                protocol_fingerprint=freeze_row["protocol_fingerprint"],
                taxonomy_version=freeze_row["taxonomy_version"],
                taxonomy_status=freeze_row["taxonomy_status"],
                pilot_round_1_completed=int(freeze_row["pilot_round_1_completed"]),
                pilot_round_2_completed=int(freeze_row["pilot_round_2_completed"]),
                reviewer_note=freeze_row["reviewer_note"],
                frozen_at=freeze_row["frozen_at"],
            )
            if freeze.manifest_fingerprint != self.manifest.manifest_fingerprint:
                reasons.append("Frozen manifest fingerprint does not match active manifest.")
            if freeze.protocol_fingerprint != self.protocol.protocol_fingerprint:
                reasons.append("Frozen protocol fingerprint does not match active protocol snapshot.")
            if self.disk_protocol_differs:
                reasons.append("On-disk protocol files differ from the frozen protocol snapshot.")

        return (len(reasons) == 0), reasons, freeze

    def get_batch_progress(self, batch: str) -> BatchProgress:
        conn = self._connect()
        try:
            return self._batch_progress_tx(conn, batch)
        finally:
            conn.close()

    def get_audit_gate_status(self) -> tuple[bool, list[str], ProtocolFreeze | None]:
        conn = self._connect()
        try:
            return self._audit_gate_status_tx(conn)
        finally:
            conn.close()

    def freeze_protocol(self, reviewer_note: str) -> ProtocolFreeze:
        """Persist explicit reviewer protocol freeze with actual completed pilot counts."""
        cleaned_note = str(reviewer_note or "").strip()
        if not cleaned_note:
            raise AuditGateError("A nonblank reviewer freeze note is required to freeze the protocol.")
        if self.disk_protocol_differs:
            raise AuditGateError("Cannot freeze while on-disk protocol files differ from the workspace snapshot.")

        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            p1 = self._batch_progress_tx(conn, "pilot_round_1")
            p2 = self._batch_progress_tx(conn, "pilot_round_2")
            now = utc_now_iso()
            cur = conn.execute(
                """
                INSERT INTO protocol_freezes (
                    manifest_fingerprint, protocol_fingerprint, taxonomy_version, taxonomy_status,
                    pilot_round_1_completed, pilot_round_2_completed, reviewer_note, frozen_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    self.manifest.manifest_fingerprint,
                    self.protocol.protocol_fingerprint,
                    self.protocol.taxonomy_version,
                    self.protocol.taxonomy_status,
                    p1.completed_pairs,
                    p2.completed_pairs,
                    cleaned_note,
                    now,
                ),
            )
            freeze_id = int(cur.lastrowid)
            conn.execute("COMMIT")
            return ProtocolFreeze(
                freeze_id=freeze_id,
                manifest_fingerprint=self.manifest.manifest_fingerprint,
                protocol_fingerprint=self.protocol.protocol_fingerprint,
                taxonomy_version=self.protocol.taxonomy_version,
                taxonomy_status=self.protocol.taxonomy_status,
                pilot_round_1_completed=p1.completed_pairs,
                pilot_round_2_completed=p2.completed_pairs,
                reviewer_note=cleaned_note,
                frozen_at=now,
            )
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def _require_batch_unlocked_tx(self, conn: sqlite3.Connection, sample_id: str) -> str:
        batch = self._sample_batch(conn, sample_id)
        if batch == "audit":
            unlocked, reasons, _ = self._audit_gate_status_tx(conn)
            if not unlocked:
                raise AuditGateError("Audit annotation is locked: " + " ".join(reasons))
        return batch

    def _require_pass_a_locked_tx(self, conn: sqlite3.Connection, sample_id: str) -> PassRecord:
        row = conn.execute(
            "SELECT * FROM pass_records WHERE sample_id = ? AND pass = 'A' AND status = 'completed'",
            (sample_id,),
        ).fetchone()
        if row is None:
            raise PassALockError(
                f"Pass A for sample {sample_id!r} must be durably completed and locked before Pass B access."
            )
        record = self._row_to_pass_record(row)
        schema_a = self._load_archived_protocol(conn, record.protocol_fingerprint).schemas["a"]
        issues = validate_payload("a", record.payload, {"a": schema_a})
        if issues:
            raise PassALockError(
                f"Locked Pass A for {sample_id!r} failed schema integrity check: {'; '.join(issues)}"
            )
        return record

    def require_sample_accessible(self, sample_id: str) -> None:
        """Raise AuditGateError if sample belongs to audit and audit is still locked."""
        conn = self._connect()
        try:
            self._require_batch_unlocked_tx(conn, sample_id)
        finally:
            conn.close()

    def require_pass_a_locked(self, sample_id: str) -> PassRecord:
        """Durable SQLite guard verifying Pass A is completed and schema-valid."""
        conn = self._connect()
        try:
            return self._require_pass_a_locked_tx(conn, sample_id)
        finally:
            conn.close()

    def is_pass_a_locked(self, sample_id: str) -> bool:
        try:
            self.require_pass_a_locked(sample_id)
            return True
        except PassALockError:
            return False

    def get_record(self, sample_id: str, pass_name: str) -> PassRecord | None:
        norm_pass = pass_name.upper()
        if norm_pass not in {"A", "B"}:
            raise ValueError(f"Invalid pass {pass_name!r}")
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM pass_records WHERE sample_id = ? AND pass = ?",
                (sample_id, norm_pass),
            ).fetchone()
            return self._row_to_pass_record(row) if row is not None else None
        finally:
            conn.close()

    def list_batch_statuses(self, batch: str) -> dict[str, dict[str, str | None]]:
        """Return {sample_id: {'A': status|None, 'B': status|None}} for one batch."""
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT s.sample_id,
                       MAX(CASE WHEN pr.pass = 'A' THEN pr.status END) AS status_a,
                       MAX(CASE WHEN pr.pass = 'B' THEN pr.status END) AS status_b
                FROM samples s
                LEFT JOIN pass_records pr ON pr.sample_id = s.sample_id
                WHERE s.batch = ?
                GROUP BY s.sample_id
                """,
                (batch,),
            ).fetchall()
            return {r["sample_id"]: {"A": r["status_a"], "B": r["status_b"]} for r in rows}
        finally:
            conn.close()

    def pending_country_reviews(self, batch: str) -> dict[str, dict[str, Any]]:
        """Read only Pass A drafts for this queue, without fetching any answers."""
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT pr.sample_id, pr.payload_json FROM pass_records pr
                JOIN samples s ON s.sample_id = pr.sample_id
                WHERE s.batch = ? AND pr.pass = 'A' AND pr.status = 'draft'
                """,
                (batch,),
            )
            pending = {}
            for row in rows:
                review = json.loads(row["payload_json"]).get("country_review")
                if review and review.get("pending"):
                    pending[row["sample_id"]] = review
            return pending
        finally:
            conn.close()

    def find_resume_sample_id(
        self, batch: str, *, after: str | None = None, queue_slice: slice = slice(None)
    ) -> str:
        """Prioritize unfinished work within the given queue, then return to deferred items."""
        statuses = self.list_batch_statuses(batch)
        pending = self.pending_country_reviews(batch)
        ids = [item.sample_id for item in self.manifest.by_batch[batch][queue_slice]]
        if after is not None:
            start = ids.index(after) + 1
            ids = ids[start:] + ids[:start]
        unfinished = [sid for sid in ids if statuses[sid]["B"] != "completed"]
        return next((sid for sid in unfinished if sid not in pending), (unfinished or ids)[0])

    def _clamp_delta(self, elapsed_delta: float) -> float:
        val = float(elapsed_delta)
        if not math.isfinite(val) or val <= 0.0:
            return 0.0
        return min(val, self.max_delta_seconds)

    def _write_record(
        self,
        *,
        sample_id: str,
        pass_name: str,
        target_status: str,
        event_type: str,
        payload: Mapping[str, Any],
        expected_version: int,
        elapsed_delta: float,
    ) -> PassRecord:
        norm_pass = pass_name.upper()
        if norm_pass not in {"A", "B"}:
            raise ValueError(f"Invalid pass {pass_name!r}")

        payload_copy = copy.deepcopy(dict(payload))
        _check_canonical_identity(
            payload_copy,
            sample_id=sample_id,
            taxonomy_version=self.protocol.taxonomy_version,
            pass_name=norm_pass,
        )
        payload_copy["sample_id"] = sample_id
        payload_copy["taxonomy_version"] = self.protocol.taxonomy_version
        payload_copy["pass"] = norm_pass

        if target_status == "completed":
            issues = validate_payload(norm_pass, payload_copy, self.protocol.schemas)
            if issues:
                raise RecordValidationError(norm_pass, issues)

        payload_text = canonical_json(payload_copy)
        payload_hash = sha256_bytes(payload_text.encode("utf-8"))
        delta = self._clamp_delta(elapsed_delta)

        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            self._require_batch_unlocked_tx(conn, sample_id)
            if norm_pass == "B":
                self._require_pass_a_locked_tx(conn, sample_id)

            existing = conn.execute(
                "SELECT * FROM pass_records WHERE sample_id = ? AND pass = ?",
                (sample_id, norm_pass),
            ).fetchone()

            current_version = int(existing["version"]) if existing is not None else 0
            if current_version != expected_version:
                raise StaleWriteError(sample_id, norm_pass, expected_version, current_version)

            if norm_pass == "A" and existing is not None and existing["status"] == "completed":
                raise PassAImmutableError(
                    f"Pass A for sample {sample_id!r} is locked and immutable."
                )

            if norm_pass == "A" and target_status == "completed" and existing is not None:
                review = json.loads(existing["payload_json"]).get("country_review")
                if review and review.get("pending"):
                    raise AnnotationStoreError("Hãy xử lý yêu cầu xác minh quốc gia trước khi khóa Pass A.")

            now = utc_now_iso()
            new_version = current_version + 1
            prev_elapsed = float(existing["elapsed_seconds"]) if existing is not None else 0.0
            new_elapsed = round(prev_elapsed + delta, 3)
            created_at = existing["created_at"] if existing is not None else now
            completed_at = now if target_status == "completed" else (
                existing["completed_at"] if existing is not None else None
            )

            substantive_change = (
                existing is None
                or existing["payload_sha256"] != payload_hash
                or existing["status"] != target_status
            )

            if existing is None:
                conn.execute(
                    """
                    INSERT INTO pass_records (
                        sample_id, pass, status, payload_json, payload_sha256,
                        version, protocol_fingerprint, elapsed_seconds,
                        created_at, updated_at, completed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sample_id,
                        norm_pass,
                        target_status,
                        payload_text,
                        payload_hash,
                        new_version,
                        self.protocol.protocol_fingerprint,
                        new_elapsed,
                        created_at,
                        now,
                        completed_at,
                    ),
                )
            else:
                conn.execute(
                    """
                    UPDATE pass_records
                    SET status = ?, payload_json = ?, payload_sha256 = ?,
                        version = ?, protocol_fingerprint = ?, elapsed_seconds = ?,
                        updated_at = ?, completed_at = ?
                    WHERE sample_id = ? AND pass = ? AND version = ?
                    """,
                    (
                        target_status,
                        payload_text,
                        payload_hash,
                        new_version,
                        self.protocol.protocol_fingerprint,
                        new_elapsed,
                        now,
                        completed_at,
                        sample_id,
                        norm_pass,
                        current_version,
                    ),
                )

            if substantive_change:
                conn.execute(
                    """
                    INSERT INTO pass_revisions (
                        sample_id, pass, record_version, event_type, status,
                        payload_json, payload_sha256, protocol_fingerprint,
                        elapsed_seconds, recorded_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sample_id,
                        norm_pass,
                        new_version,
                        event_type,
                        target_status,
                        payload_text,
                        payload_hash,
                        self.protocol.protocol_fingerprint,
                        new_elapsed,
                        now,
                    ),
                )

            conn.execute("COMMIT")
            return PassRecord(
                sample_id=sample_id,
                pass_name=norm_pass,
                status=target_status,
                payload=payload_copy,
                version=new_version,
                protocol_fingerprint=self.protocol.protocol_fingerprint,
                elapsed_seconds=new_elapsed,
                created_at=created_at,
                updated_at=now,
                completed_at=completed_at,
            )
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def save_draft(
        self,
        sample_id: str,
        pass_name: str,
        draft_payload: Mapping[str, Any],
        *,
        expected_version: int,
        elapsed_delta: float = 0.0,
    ) -> PassRecord:
        """Persist an editable Pass A or Pass B draft with CAS protection."""
        return self._write_record(
            sample_id=sample_id,
            pass_name=pass_name,
            target_status="draft",
            event_type="draft_save",
            payload=draft_payload,
            expected_version=expected_version,
            elapsed_delta=elapsed_delta,
        )

    def complete_pass_a(
        self,
        sample_id: str,
        payload: Mapping[str, Any],
        *,
        expected_version: int,
        elapsed_delta: float = 0.0,
    ) -> PassRecord:
        """Validate, complete, and durably lock Pass A so it becomes immutable and unlocks Pass B."""
        if (payload.get("country_review") or {}).get("pending"):
            raise AnnotationStoreError("Hãy xử lý yêu cầu xác minh quốc gia trước khi khóa Pass A.")
        canonical = canonicalize_pass_a_payload(
            payload,
            sample_id=sample_id,
            taxonomy_version=self.protocol.taxonomy_version,
        )
        return self._write_record(
            sample_id=sample_id,
            pass_name="A",
            target_status="completed",
            event_type="complete_lock",
            payload=canonical,
            expected_version=expected_version,
            elapsed_delta=elapsed_delta,
        )

    def complete_pass_b(
        self,
        sample_id: str,
        payload: Mapping[str, Any],
        *,
        expected_version: int,
        elapsed_delta: float = 0.0,
    ) -> PassRecord:
        """Validate and complete Pass B (requires durable Pass A lock)."""
        canonical = canonicalize_pass_b_payload(
            payload,
            sample_id=sample_id,
            taxonomy_version=self.protocol.taxonomy_version,
        )
        return self._write_record(
            sample_id=sample_id,
            pass_name="B",
            target_status="completed",
            event_type="complete_save",
            payload=canonical,
            expected_version=expected_version,
            elapsed_delta=elapsed_delta,
        )

    def record_heartbeat(self, sample_id: str, pass_name: str, elapsed_delta: float) -> float | None:
        """Accumulate capped active time for an open draft without bumping CAS version or revision log."""
        norm_pass = pass_name.upper()
        delta = self._clamp_delta(elapsed_delta)
        if delta <= 0.0:
            rec = self.get_record(sample_id, norm_pass)
            return rec.elapsed_seconds if rec is not None else None

        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT status, elapsed_seconds FROM pass_records WHERE sample_id = ? AND pass = ?",
                (sample_id, norm_pass),
            ).fetchone()
            if row is None or row["status"] != "draft":
                conn.execute("ROLLBACK")
                return float(row["elapsed_seconds"]) if row is not None else None
            updated = round(float(row["elapsed_seconds"]) + delta, 3)
            conn.execute(
                "UPDATE pass_records SET elapsed_seconds = ? WHERE sample_id = ? AND pass = ?",
                (updated, sample_id, norm_pass),
            )
            conn.execute("COMMIT")
            return updated
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def add_feedback(self, sample_id: str, note: str, *, pass_context: str = "general") -> FeedbackEntry:
        """Append an independent calibration/review feedback note for a sample."""
        cleaned = str(note or "").strip()
        if not cleaned:
            raise ValueError("Feedback note must be nonblank.")
        if pass_context not in {"A", "B", "general"}:
            raise ValueError(f"Invalid pass_context {pass_context!r}")

        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            batch = self._sample_batch(conn, sample_id)
            now = utc_now_iso()
            cur = conn.execute(
                """
                INSERT INTO sample_feedback (
                    sample_id, batch, pass_context, note, protocol_fingerprint, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (sample_id, batch, pass_context, cleaned, self.protocol.protocol_fingerprint, now),
            )
            fid = int(cur.lastrowid)
            conn.execute("COMMIT")
            return FeedbackEntry(
                feedback_id=fid,
                sample_id=sample_id,
                batch=batch,
                pass_context=pass_context,
                note=cleaned,
                protocol_fingerprint=self.protocol.protocol_fingerprint,
                created_at=now,
            )
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def list_feedback(self, sample_id: str) -> list[FeedbackEntry]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM sample_feedback WHERE sample_id = ? ORDER BY feedback_id ASC",
                (sample_id,),
            ).fetchall()
            return [
                FeedbackEntry(
                    feedback_id=int(r["feedback_id"]),
                    sample_id=r["sample_id"],
                    batch=r["batch"],
                    pass_context=r["pass_context"],
                    note=r["note"],
                    protocol_fingerprint=r["protocol_fingerprint"],
                    created_at=r["created_at"],
                )
                for r in rows
            ]
        finally:
            conn.close()

    def list_revisions(self, sample_id: str, pass_name: str | None = None) -> list[RevisionEntry]:
        conn = self._connect()
        try:
            if pass_name is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM pass_revisions
                    WHERE sample_id = ? AND pass = ?
                    ORDER BY revision_id ASC
                    """,
                    (sample_id, pass_name.upper()),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM pass_revisions WHERE sample_id = ? ORDER BY revision_id ASC",
                    (sample_id,),
                ).fetchall()
            return [
                RevisionEntry(
                    revision_id=int(r["revision_id"]),
                    sample_id=r["sample_id"],
                    pass_name=r["pass"],
                    record_version=int(r["record_version"]),
                    event_type=r["event_type"],
                    status=r["status"],
                    payload=strict_loads(r["payload_json"]),
                    payload_sha256=r["payload_sha256"],
                    protocol_fingerprint=r["protocol_fingerprint"],
                    elapsed_seconds=float(r["elapsed_seconds"]),
                    recorded_at=r["recorded_at"],
                )
                for r in rows
            ]
        finally:
            conn.close()

    def export_completed_pairs(self, batch: str | None = None) -> ExportBundle:
        """Export completed (Pass A, Pass B) pairs from one consistent SQLite read snapshot."""
        if batch is not None and batch not in BATCH_ORDER:
            raise ValueError(f"Unknown batch {batch!r}")

        conn = self._connect()
        try:
            conn.execute("BEGIN DEFERRED")
            params: tuple[Any, ...] = (batch,) if batch is not None else ()
            where_batch = "WHERE s.batch = ?" if batch is not None else ""
            pair_rows = conn.execute(
                f"""
                SELECT
                    s.sample_id,
                    s.batch,
                    s.split,
                    s.queue_index,
                    a.payload_json AS payload_a,
                    a.protocol_fingerprint AS fp_a,
                    a.elapsed_seconds AS elapsed_a,
                    a.completed_at AS completed_a,
                    b.payload_json AS payload_b,
                    b.protocol_fingerprint AS fp_b,
                    b.elapsed_seconds AS elapsed_b,
                    b.completed_at AS completed_b
                FROM samples s
                JOIN pass_records a ON a.sample_id = s.sample_id AND a.pass = 'A' AND a.status = 'completed'
                JOIN pass_records b ON b.sample_id = s.sample_id AND b.pass = 'B' AND b.status = 'completed'
                {where_batch}
                ORDER BY
                    CASE s.batch
                        WHEN 'pilot_round_1' THEN 0
                        WHEN 'pilot_round_2' THEN 1
                        ELSE 2
                    END,
                    s.queue_index,
                    s.sample_id
                """,
                params,
            ).fetchall()

            fb_where = "WHERE batch = ?" if batch is not None else ""
            feedback_rows = conn.execute(
                f"SELECT * FROM sample_feedback {fb_where} ORDER BY feedback_id ASC",
                params,
            ).fetchall()
            freeze_row = conn.execute(
                "SELECT * FROM protocol_freezes ORDER BY freeze_id DESC LIMIT 1"
            ).fetchone()
            meta_row = conn.execute("SELECT * FROM workspace_meta WHERE id = 1").fetchone()

            schema_cache: dict[str, dict[str, dict[str, Any]]] = {}

            def _schemas_for(fp: str) -> dict[str, dict[str, Any]]:
                if fp not in schema_cache:
                    schema_cache[fp] = self._load_archived_protocol(conn, fp).schemas
                return schema_cache[fp]

            ids_seen: set[str] = set()
            lines_a: list[str] = []
            lines_b: list[str] = []
            sample_ids: list[str] = []
            timing_summary: list[dict[str, Any]] = []

            for row in pair_rows:
                sid = str(row["sample_id"])
                if sid in ids_seen:
                    raise AnnotationStoreError(f"Duplicate sample_id {sid!r} encountered in export snapshot.")
                ids_seen.add(sid)

                rec_a = strict_loads(row["payload_a"])
                rec_b = strict_loads(row["payload_b"])
                if rec_a.get("sample_id") != sid or rec_b.get("sample_id") != sid:
                    raise IdentityMismatchError(f"Export sample_id mismatch for {sid!r}")

                issues_a = validate_payload("a", rec_a, _schemas_for(row["fp_a"]))
                if issues_a:
                    raise RecordValidationError("A", [f"{sid}: {msg}" for msg in issues_a])
                issues_b = validate_payload("b", rec_b, _schemas_for(row["fp_b"]))
                if issues_b:
                    raise RecordValidationError("B", [f"{sid}: {msg}" for msg in issues_b])

                sample_ids.append(sid)
                lines_a.append(json.dumps(rec_a, ensure_ascii=False, allow_nan=False))
                lines_b.append(json.dumps(rec_b, ensure_ascii=False, allow_nan=False))
                timing_summary.append(
                    {
                        "sample_id": sid,
                        "batch": row["batch"],
                        "split": row["split"],
                        "pass_a_elapsed_seconds": float(row["elapsed_a"]),
                        "pass_a_completed_at": row["completed_a"],
                        "pass_a_protocol_fingerprint": row["fp_a"],
                        "pass_b_elapsed_seconds": float(row["elapsed_b"]),
                        "pass_b_completed_at": row["completed_b"],
                        "pass_b_protocol_fingerprint": row["fp_b"],
                    }
                )

            feedback_lines = [
                json.dumps(
                    {
                        "feedback_id": int(r["feedback_id"]),
                        "sample_id": r["sample_id"],
                        "batch": r["batch"],
                        "pass_context": r["pass_context"],
                        "note": r["note"],
                        "protocol_fingerprint": r["protocol_fingerprint"],
                        "created_at": r["created_at"],
                    },
                    ensure_ascii=False,
                    allow_nan=False,
                )
                for r in feedback_rows
            ]
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

        pass_a_jsonl = ("\n".join(lines_a) + "\n") if lines_a else ""
        pass_b_jsonl = ("\n".join(lines_b) + "\n") if lines_b else ""
        feedback_jsonl = ("\n".join(feedback_lines) + "\n") if feedback_lines else ""
        exported_at = utc_now_iso()

        manifest_obj = {
            "exported_at": exported_at,
            "batch_filter": batch,
            "completed_pair_count": len(sample_ids),
            "sample_ids": sample_ids,
            "manifest_fingerprint": meta_row["manifest_fingerprint"] if meta_row else self.manifest.manifest_fingerprint,
            "active_protocol_fingerprint": (
                meta_row["active_protocol_fingerprint"] if meta_row else self.protocol.protocol_fingerprint
            ),
            "taxonomy_version": self.protocol.taxonomy_version,
            "taxonomy_status": self.protocol.taxonomy_status,
            "protocol_freeze": dict(freeze_row) if freeze_row is not None else None,
            "files": {
                "pass_a.jsonl": {"sha256": sha256_bytes(pass_a_jsonl.encode("utf-8")), "records": len(lines_a)},
                "pass_b.jsonl": {"sha256": sha256_bytes(pass_b_jsonl.encode("utf-8")), "records": len(lines_b)},
                "feedback.jsonl": {
                    "sha256": sha256_bytes(feedback_jsonl.encode("utf-8")),
                    "records": len(feedback_lines),
                },
            },
            "timing_and_provenance": timing_summary,
        }
        manifest_json = json.dumps(manifest_obj, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"

        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("pass_a.jsonl", pass_a_jsonl.encode("utf-8"))
            zf.writestr("pass_b.jsonl", pass_b_jsonl.encode("utf-8"))
            zf.writestr("feedback.jsonl", feedback_jsonl.encode("utf-8"))
            zf.writestr("export_manifest.json", manifest_json.encode("utf-8"))

        return ExportBundle(
            batch_filter=batch,
            exported_at=exported_at,
            sample_ids=tuple(sample_ids),
            pass_a_jsonl=pass_a_jsonl,
            pass_b_jsonl=pass_b_jsonl,
            feedback_jsonl=feedback_jsonl,
            manifest_json=manifest_json,
            zip_bytes=zip_buf.getvalue(),
        )


def write_export_bundle(bundle: ExportBundle, export_dir: Path, *, prefix: str = "") -> dict[str, Path]:
    """Atomically write a paired ExportBundle to disk."""
    target_dir = Path(export_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{prefix}_" if prefix else ""
    files = {
        "pass_a": (target_dir / f"{stem}pass_a.jsonl", bundle.pass_a_jsonl.encode("utf-8")),
        "pass_b": (target_dir / f"{stem}pass_b.jsonl", bundle.pass_b_jsonl.encode("utf-8")),
        "feedback": (target_dir / f"{stem}feedback.jsonl", bundle.feedback_jsonl.encode("utf-8")),
        "manifest": (target_dir / f"{stem}export_manifest.json", bundle.manifest_json.encode("utf-8")),
        "zip": (target_dir / f"{stem}paired_export.zip", bundle.zip_bytes),
    }
    written: dict[str, Path] = {}
    for key, (path, content) in files.items():
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_bytes(content)
        os.replace(tmp, path)
        written[key] = path
    return written
