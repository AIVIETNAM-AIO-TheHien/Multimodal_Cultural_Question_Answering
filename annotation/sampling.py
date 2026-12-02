"""Reproducible stratified audit and pilot sampling for MMCultureQA annotation v0.2.

Implements the Section 7 probability audit design (192 Train, 48 Dev; 4 train-fit
visual clusters crossed with EDA image quality risk; min(2, N_h) floor + Hamilton
largest-remainder allocation with iterative capacity capping) and two 30-item
Train codebook calibration rounds drawn after excluding exposed and audit groups.

Reads Train and Dev parquets via PyArrow column projection of ``["id", "image"]``
only, never accesses Devtest parquets, skips Devtest endpoints during exposure
collection, and atomically publishes an auditable locked freeze directory.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import datetime as dt
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import random
import re
import shutil
import sys
import tempfile
from typing import Any, Iterable, Mapping, Sequence

import pyarrow.parquet as pq

from src.data_loader import DATASET_ID, DATASET_REVISION, SEED as EDA_SEED

REPO_ROOT = Path(__file__).resolve().parents[1]

SAMPLING_SEED: int = 20261201
LABELED_SPLITS: tuple[str, ...] = ("train", "dev")
DEFAULT_AUDIT_TARGETS: dict[str, int] = {"train": 192, "dev": 48}
DEFAULT_PILOT_ROUND_SIZE: int = 30
DEFAULT_PILOT_ROUNDS: int = 2
DEFAULT_MIN_PER_STRATUM: int = 2
PHASH_MAX_HAMMING: int = 6

CLUSTER_IDS: tuple[int, ...] = (0, 1, 2, 3)
RISK_LEVELS: tuple[str, ...] = ("clear", "flagged")
CANONICAL_STRATA: tuple[str, ...] = tuple(
    f"cluster_{cluster_id}_{risk}"
    for cluster_id in CLUSTER_IDS
    for risk in RISK_LEVELS
)

QUALITY_FLAG_COLUMNS: tuple[str, ...] = (
    "flag_low_resolution",
    "flag_extreme_geometry",
    "flag_low_brightness",
    "flag_high_brightness",
    "flag_low_contrast",
    "flag_low_sharpness",
)

DEV_REVIEW_LABEL_COLUMNS: tuple[str, ...] = (
    "taxonomy_version",
    "domain",
    "intent",
    "knowledge_dependencies",
    "evidence_status",
    "evidence_notes",
    "country_caution_flag",
    "country_mentioned_or_inferred",
    "ambiguity_or_quality_flag",
    "annotator_notes",
)

LOCKED_FILES: tuple[str, ...] = (
    "audit.jsonl",
    "pilot_round_1.jsonl",
    "pilot_round_2.jsonl",
    "exclusion_provenance.json",
    "freeze_metadata.json",
)

FORBIDDEN_OUTPUT_KEYS: frozenset[str] = frozenset(
    {"answer", "reference_answer", "question", "prediction", "model_output"}
)

DEFAULT_DATA_ROOT: Path = REPO_ROOT / "data" / "mmcqa"
DEFAULT_EDA_ROOT: Path = REPO_ROOT / "results" / "eda"
DEFAULT_CODEBOOK_PATH: Path = REPO_ROOT / "annotation" / "taxonomy" / "codebook_v0.2.md"
DEFAULT_REPORT_PDF: Path = (
    REPO_ROOT / "output" / "pdf" / "MMCultureQA_Task2_English_Research_Report.pdf"
)
DEFAULT_OUTPUT_DIR: Path = REPO_ROOT / "results" / "annotation" / "sampling_v0.2"
PILOT_EVIDENCE_ATTACHMENT: str = "pilot-evidence.json"

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_BACKTICK_RE = re.compile(r"`([^`\r\n]+)`")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class SamplingError(ValueError):
    """Raised when sampling inputs, invariants, or freeze checks fail closed."""


@dataclass(frozen=True)
class SamplingConfig:
    """Configuration for deterministic audit and pilot manifest generation."""

    data_root: Path = DEFAULT_DATA_ROOT
    eda_root: Path = DEFAULT_EDA_ROOT
    codebook_path: Path = DEFAULT_CODEBOOK_PATH
    report_pdf_path: Path = DEFAULT_REPORT_PDF
    extra_exposure_csvs: tuple[Path, ...] = ()
    seed: int = SAMPLING_SEED
    audit_targets: Mapping[str, int] | None = None
    pilot_round_size: int = DEFAULT_PILOT_ROUND_SIZE
    min_per_stratum: int = DEFAULT_MIN_PER_STRATUM
    expected_dataset_id: str = DATASET_ID
    expected_dataset_revision: str = DATASET_REVISION

    def resolved_audit_targets(self) -> dict[str, int]:
        targets = (
            dict(DEFAULT_AUDIT_TARGETS)
            if self.audit_targets is None
            else dict(self.audit_targets)
        )
        if set(targets) != set(LABELED_SPLITS):
            raise SamplingError(
                f"audit_targets must specify exactly {LABELED_SPLITS}, got {sorted(targets)}"
            )
        for split, count in targets.items():
            if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                raise SamplingError(
                    f"audit target for split {split!r} must be a non-negative integer, got {count!r}"
                )
        return {split: int(targets[split]) for split in LABELED_SPLITS}


@dataclass(frozen=True)
class QARecord:
    """Projected and enriched Train/Dev QA record (no question or answer text)."""

    sample_id: str
    split: str
    image: str
    sha256: str
    cluster_id: int
    image_risk: str
    stratum: str
    group: str


@dataclass(frozen=True)
class SamplingPlan:
    """Complete deterministic sampling output prior to adding a lock timestamp."""

    audit_records: tuple[dict[str, Any], ...]
    pilot_round_1_records: tuple[dict[str, Any], ...]
    pilot_round_2_records: tuple[dict[str, Any], ...]
    exclusion_provenance: dict[str, Any]
    metadata_body: dict[str, Any]
    file_bytes: Mapping[str, bytes]


# ---------------------------------------------------------------------------
# Strict JSON, hashing, path, and CSV helpers
# ---------------------------------------------------------------------------


def _strict_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise SamplingError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def _finite_float(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise SamplingError(f"Non-finite JSON number {raw!r}")
    return value


def _loads_strict_json(text: str) -> Any:
    try:
        return json.loads(
            text,
            object_pairs_hook=_strict_pairs,
            parse_constant=_finite_float,
            parse_float=_finite_float,
        )
    except json.JSONDecodeError as exc:
        raise SamplingError(f"Invalid JSON: {exc}") from exc


def _dumps_canonical_json(payload: Any) -> bytes:
    text = json.dumps(
        payload,
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    )
    return (text + "\n").encode("utf-8")


def _dumps_canonical_jsonl(records: Sequence[Mapping[str, Any]]) -> bytes:
    lines = [
        json.dumps(rec, sort_keys=True, ensure_ascii=False, allow_nan=False)
        for rec in records
    ]
    return ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _fingerprint_file(path: Path, base: Path | None = None) -> dict[str, Any]:
    if not path.is_file():
        raise SamplingError(f"Required input file not found: {path}")
    rel = path.name
    if base is not None:
        try:
            rel = path.resolve().relative_to(base.resolve()).as_posix()
        except ValueError:
            rel = path.name
    return {
        "path": rel,
        "sha256": _sha256_file(path),
        "size_bytes": path.stat().st_size,
    }


def _validate_safe_image_relpath(raw_path: Any) -> str:
    if not isinstance(raw_path, str):
        raise SamplingError(f"Image path must be a string, got {type(raw_path).__name__}")
    if not raw_path or raw_path != raw_path.strip():
        raise SamplingError(f"Image path is blank or has surrounding whitespace: {raw_path!r}")
    if _CONTROL_CHAR_RE.search(raw_path) or "\\" in raw_path or ":" in raw_path:
        raise SamplingError(f"Unsafe characters in image path: {raw_path!r}")
    if raw_path.startswith("/"):
        raise SamplingError(f"Absolute image path forbidden: {raw_path!r}")
    parts = raw_path.split("/")
    if len(parts) != 2 or parts[0] != "images":
        raise SamplingError(f"Image path must match 'images/<filename>': {raw_path!r}")
    filename = parts[1]
    if not filename or filename in {".", ".."} or filename != filename.strip():
        raise SamplingError(f"Invalid image filename: {raw_path!r}")
    if PurePosixPath(raw_path).parts != ("images", filename):
        raise SamplingError(f"Non-canonical image path: {raw_path!r}")
    return f"images/{filename}"


def _parse_bool_strict(raw: Any, *, field: str, context: str) -> bool:
    if isinstance(raw, bool):
        return raw
    if not isinstance(raw, str):
        raise SamplingError(f"Expected boolean string for {field!r} in {context}, got {raw!r}")
    norm = raw.strip().lower()
    if norm in {"true", "1"}:
        return True
    if norm in {"false", "0"}:
        return False
    raise SamplingError(f"Invalid boolean value {raw!r} for {field!r} in {context}")


def _parse_float_strict(raw: Any, *, field: str, context: str) -> float:
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise SamplingError(f"Invalid float {raw!r} for {field!r} in {context}") from exc
    if not math.isfinite(val):
        raise SamplingError(f"Non-finite float {raw!r} for {field!r} in {context}")
    return val


def _parse_int_strict(raw: Any, *, field: str, context: str) -> int:
    if isinstance(raw, bool):
        raise SamplingError(f"Boolean is not valid int for {field!r} in {context}")
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        s = raw.strip()
        if s and (s.isdigit() or (s.startswith("-") and s[1:].isdigit())):
            return int(s)
    raise SamplingError(f"Invalid integer {raw!r} for {field!r} in {context}")


def _parse_sha256_strict(raw: Any, *, context: str) -> str:
    if not isinstance(raw, str):
        raise SamplingError(f"Missing or non-string sha256 in {context}")
    sha = raw.strip().lower()
    if not _SHA256_RE.match(sha):
        raise SamplingError(f"Invalid sha256 {raw!r} in {context}")
    return sha


def _read_csv_checked(path: Path, required_columns: Sequence[str]) -> list[dict[str, str]]:
    if not path.is_file():
        raise SamplingError(f"Required CSV file not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        missing = [col for col in required_columns if col not in fieldnames]
        if missing:
            raise SamplingError(f"{path.name} missing required columns: {missing}")
        rows: list[dict[str, str]] = []
        for idx, row in enumerate(reader, start=2):
            if None in row:
                raise SamplingError(f"{path.name}:{idx} has extra unkeyed CSV columns")
            rows.append({k: ("" if v is None else v) for k, v in row.items()})
        return rows


def _canonical_stratum(cluster_id: int, image_risk: str) -> str:
    if cluster_id not in CLUSTER_IDS:
        raise SamplingError(f"Unexpected cluster_id {cluster_id!r}; expected one of {CLUSTER_IDS}")
    if image_risk not in RISK_LEVELS:
        raise SamplingError(f"Unexpected image_risk {image_risk!r}; expected one of {RISK_LEVELS}")
    return f"cluster_{cluster_id}_{image_risk}"


def _stratum_sort_key(stratum: str) -> tuple[int, str]:
    try:
        return (CANONICAL_STRATA.index(stratum), stratum)
    except ValueError:
        return (len(CANONICAL_STRATA), stratum)


# ---------------------------------------------------------------------------
# 1. Pinned revision & projected Parquet loading (Train/Dev only)
# ---------------------------------------------------------------------------


def _load_projected_labeled_parquets(
    config: SamplingConfig,
) -> tuple[dict[str, list[tuple[str, str]]], dict[str, dict[str, Any]], dict[str, Any]]:
    """Validate pinned dataset revision against EDA provenance and load Train/Dev (id, image)."""
    eda_root = Path(config.eda_root)
    data_root = Path(config.data_root)
    prov_path = eda_root / "images_provenance.json"
    if not prov_path.is_file():
        raise SamplingError(f"Missing EDA images provenance file: {prov_path}")
    provenance = _loads_strict_json(prov_path.read_text(encoding="utf-8-sig"))
    if not isinstance(provenance, dict):
        raise SamplingError(f"Malformed provenance JSON: {prov_path}")

    dataset_info = provenance.get("dataset")
    if not isinstance(dataset_info, dict):
        raise SamplingError(f"Missing 'dataset' block in {prov_path}")
    if dataset_info.get("id") != config.expected_dataset_id:
        raise SamplingError(
            f"Dataset ID mismatch: expected {config.expected_dataset_id!r}, "
            f"found {dataset_info.get('id')!r} in {prov_path.name}"
        )
    if dataset_info.get("revision") != config.expected_dataset_revision:
        raise SamplingError(
            f"Dataset revision mismatch: expected {config.expected_dataset_revision!r}, "
            f"found {dataset_info.get('revision')!r} in {prov_path.name}"
        )

    parquets_prov = provenance.get("parquets")
    if not isinstance(parquets_prov, dict):
        raise SamplingError(f"Missing 'parquets' block in {prov_path}")

    # Optional cross-check with annotation_provenance.json when present.
    ann_prov_path = eda_root / "annotation_provenance.json"
    ann_prov: dict[str, Any] | None = None
    if ann_prov_path.is_file():
        loaded_ann_prov = _loads_strict_json(ann_prov_path.read_text(encoding="utf-8-sig"))
        if not isinstance(loaded_ann_prov, dict):
            raise SamplingError(f"Malformed provenance JSON: {ann_prov_path}")
        ann_ds = loaded_ann_prov.get("dataset")
        if not isinstance(ann_ds, dict) or (
            ann_ds.get("id") != config.expected_dataset_id
            or ann_ds.get("revision") != config.expected_dataset_revision
        ):
            raise SamplingError(
                f"Dataset revision/id mismatch in {ann_prov_path.name}: {ann_ds!r}"
            )
        ann_prov = loaded_ann_prov

    rows_by_split: dict[str, list[tuple[str, str]]] = {}
    fingerprints: dict[str, dict[str, Any]] = {
        "images_provenance": _fingerprint_file(prov_path, eda_root),
    }
    if ann_prov is not None:
        fingerprints["annotation_provenance"] = _fingerprint_file(ann_prov_path, eda_root)

    seen_ids: dict[str, str] = {}
    for split in LABELED_SPLITS:
        split_prov = parquets_prov.get(split)
        if not isinstance(split_prov, dict):
            raise SamplingError(f"Missing provenance entry for split {split!r} in {prov_path.name}")
        expected_sha = _parse_sha256_strict(
            split_prov.get("sha256"), context=f"{prov_path.name}:parquets.{split}"
        )
        relpath = f"rows/qa_mena_{split}_en.parquet"
        parquet_path = data_root / relpath
        if not parquet_path.is_file():
            raise SamplingError(f"Missing {split} parquet: {parquet_path}")
        actual_sha = _sha256_file(parquet_path)
        if actual_sha != expected_sha:
            raise SamplingError(
                f"Parquet SHA-256 mismatch for {split}: local={actual_sha}, "
                f"provenance={expected_sha}"
            )
        if ann_prov is not None:
            ann_split_prov = (ann_prov.get("parquets") or {}).get(split)
            if isinstance(ann_split_prov, dict) and ann_split_prov.get("sha256") != actual_sha:
                raise SamplingError(
                    f"Parquet SHA-256 mismatch for {split} vs {ann_prov_path.name}"
                )

        # Strictly project ["id", "image"] only — never read question or answer columns.
        table = pq.read_table(parquet_path, columns=["id", "image"])
        actual_rows = table.num_rows
        expected_actual = split_prov.get("actual_rows")
        if expected_actual is not None and actual_rows != int(expected_actual):
            raise SamplingError(
                f"Parquet row count mismatch for {split}: local={actual_rows}, "
                f"provenance={expected_actual}"
            )

        ids_col = table.column("id").to_pylist()
        imgs_col = table.column("image").to_pylist()
        projected: list[tuple[str, str]] = []
        for idx, (raw_id, raw_img) in enumerate(zip(ids_col, imgs_col, strict=True)):
            if not isinstance(raw_id, str) or not raw_id.strip() or raw_id != raw_id.strip():
                raise SamplingError(f"Invalid sample id at {split}[{idx}]: {raw_id!r}")
            if raw_id in seen_ids:
                raise SamplingError(
                    f"Duplicate sample_id {raw_id!r} in {split} (previously in {seen_ids[raw_id]})"
                )
            safe_img = _validate_safe_image_relpath(raw_img)
            seen_ids[raw_id] = split
            projected.append((raw_id, safe_img))

        rows_by_split[split] = projected
        fingerprints[f"{split}_parquet"] = {
            "path": relpath,
            "sha256": actual_sha,
            "size_bytes": parquet_path.stat().st_size,
        }

    return rows_by_split, fingerprints, provenance


# ---------------------------------------------------------------------------
# 2. Quality & cluster assignment joins
# ---------------------------------------------------------------------------


def _load_quality_tables(
    eda_root: Path,
) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, dict[str, Any]]]:
    required_cols = (
        "image",
        "sha256",
        "status",
        "display_width",
        "display_height",
        "display_aspect_ratio",
        "brightness_mean",
        "contrast_std",
        "laplacian_var",
        *QUALITY_FLAG_COLUMNS,
    )
    quality_by_split: dict[str, dict[str, dict[str, Any]]] = {}
    fingerprints: dict[str, dict[str, Any]] = {}

    for split in LABELED_SPLITS:
        path = eda_root / "labeled" / "tables" / f"{split}_images.csv"
        fingerprints[f"{split}_images_csv"] = _fingerprint_file(path, eda_root)
        rows = _read_csv_checked(path, required_cols)
        by_image: dict[str, dict[str, Any]] = {}
        for idx, row in enumerate(rows, start=2):
            ctx = f"{path.name}:{idx}"
            img = _validate_safe_image_relpath(row["image"])
            status = row["status"].strip()
            sha = _parse_sha256_strict(row["sha256"], context=ctx) if row["sha256"].strip() else ""
            flags = {
                col: _parse_bool_strict(row[col], field=col, context=ctx)
                for col in QUALITY_FLAG_COLUMNS
            }
            parsed: dict[str, Any] = {
                "image": img,
                "sha256": sha,
                "status": status,
                "flags": flags,
                "image_risk": "flagged" if any(flags.values()) else "clear",
            }
            if status == "ok":
                disp_w = _parse_int_strict(row["display_width"], field="display_width", context=ctx)
                disp_h = _parse_int_strict(row["display_height"], field="display_height", context=ctx)
                parsed.update(
                    {
                        "display_width": disp_w,
                        "display_height": disp_h,
                        "display_min_dim": min(disp_w, disp_h),
                        "display_aspect_ratio": _parse_float_strict(
                            row["display_aspect_ratio"], field="display_aspect_ratio", context=ctx
                        ),
                        "brightness_mean": _parse_float_strict(
                            row["brightness_mean"], field="brightness_mean", context=ctx
                        ),
                        "contrast_std": _parse_float_strict(
                            row["contrast_std"], field="contrast_std", context=ctx
                        ),
                        "laplacian_var": _parse_float_strict(
                            row["laplacian_var"], field="laplacian_var", context=ctx
                        ),
                    }
                )

            if img in by_image:
                if by_image[img] != parsed:
                    raise SamplingError(
                        f"Conflicting duplicate image mapping for {img!r} in {path.name}"
                    )
                continue
            by_image[img] = parsed
        quality_by_split[split] = by_image

    return quality_by_split, fingerprints


def _load_cluster_assignments(
    eda_root: Path,
) -> tuple[
    dict[str, tuple[dict[str, int], dict[str, tuple[str, int]]]],
    dict[str, dict[str, Any]],
]:
    summary_path = eda_root / "comparison" / "clusters" / "clustering_summary.json"
    fingerprints: dict[str, dict[str, Any]] = {}
    if summary_path.is_file():
        summary = _loads_strict_json(summary_path.read_text(encoding="utf-8-sig"))
        if not isinstance(summary, dict) or summary.get("status") != "complete":
            raise SamplingError(f"Incomplete or malformed clustering summary: {summary_path}")
        chosen_k = (summary.get("selection") or {}).get("chosen_k")
        if chosen_k != len(CLUSTER_IDS):
            raise SamplingError(
                f"Expected {len(CLUSTER_IDS)} trained clusters in {summary_path.name}, found {chosen_k!r}"
            )
        fingerprints["clustering_summary"] = _fingerprint_file(summary_path, eda_root)

    clusters_by_split: dict[str, tuple[dict[str, int], dict[str, tuple[str, int]]]] = {}
    for split in LABELED_SPLITS:
        path = eda_root / "labeled" / "clusters" / f"{split}_cluster_assignments.csv"
        fingerprints[f"{split}_cluster_assignments_csv"] = _fingerprint_file(path, eda_root)
        rows = _read_csv_checked(path, ("split", "image", "sha256", "cluster_id"))

        sha_to_cluster: dict[str, int] = {}
        image_to_pair: dict[str, tuple[str, int]] = {}
        for idx, row in enumerate(rows, start=2):
            ctx = f"{path.name}:{idx}"
            row_split = row["split"].strip()
            if row_split != split:
                raise SamplingError(
                    f"Unexpected split {row_split!r} in {ctx}; expected {split!r}"
                )
            img = _validate_safe_image_relpath(row["image"])
            sha = _parse_sha256_strict(row["sha256"], context=ctx)
            cid = _parse_int_strict(row["cluster_id"], field="cluster_id", context=ctx)
            if cid not in CLUSTER_IDS:
                raise SamplingError(
                    f"Cluster ID {cid!r} out of range {CLUSTER_IDS} in {ctx}"
                )

            if sha in sha_to_cluster and sha_to_cluster[sha] != cid:
                raise SamplingError(
                    f"Conflicting cluster_id for sha256 {sha} in {path.name}: "
                    f"{sha_to_cluster[sha]} vs {cid}"
                )
            sha_to_cluster[sha] = cid

            pair = (sha, cid)
            if img in image_to_pair and image_to_pair[img] != pair:
                raise SamplingError(
                    f"Conflicting cluster assignment for image {img!r} in {path.name}: "
                    f"{image_to_pair[img]} vs {pair}"
                )
            image_to_pair[img] = pair

        clusters_by_split[split] = (sha_to_cluster, image_to_pair)

    return clusters_by_split, fingerprints


# ---------------------------------------------------------------------------
# 3. Exact & pHash<=6 connected components (with shared hash intermediaries)
# ---------------------------------------------------------------------------


class _UnionFind:
    def __init__(self) -> None:
        self._parent: dict[str, str] = {}

    def add(self, node: str) -> None:
        if node not in self._parent:
            self._parent[node] = node

    def find(self, node: str) -> str:
        self.add(node)
        root = node
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[node] != root:
            nxt = self._parent[node]
            self._parent[node] = root
            node = nxt
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if ra < rb:
            self._parent[rb] = ra
        else:
            self._parent[ra] = rb


def build_duplicate_groups(
    qa_rows_by_split: Mapping[str, Sequence[tuple[str, str]]],
    quality_by_split: Mapping[str, Mapping[str, Mapping[str, Any]]],
    exact_pairs_path: Path,
    near_pairs_path: Path,
    *,
    max_hamming: int = PHASH_MAX_HAMMING,
) -> tuple[dict[str, str], dict[str, list[str]], dict[str, int]]:
    """Build connected components over SHA-256 + EDA pHash<=6 edges; collect Train/Dev IDs only."""
    uf = _UnionFind()
    qa_sha_by_id: dict[str, str] = {}
    qa_split_by_id: dict[str, str] = {}

    for split in LABELED_SPLITS:
        q_table = quality_by_split[split]
        for sample_id, image in qa_rows_by_split[split]:
            rec = q_table.get(image)
            if rec is None or not rec.get("sha256"):
                raise SamplingError(f"Unmatched or unhashed image {image!r} for {split}:{sample_id}")
            sha = rec["sha256"]
            uf.add(sha)
            qa_sha_by_id[sample_id] = sha
            qa_split_by_id[sample_id] = split

    exact_rows = _read_csv_checked(
        exact_pairs_path, ("scope", "split_a", "image_a", "split_b", "image_b", "sha256")
    )
    exact_edges_checked = 0
    for idx, row in enumerate(exact_rows, start=2):
        ctx = f"{exact_pairs_path.name}:{idx}"
        sha = _parse_sha256_strict(row["sha256"], context=ctx)
        uf.add(sha)
        for side in ("a", "b"):
            sp = row[f"split_{side}"].strip()
            if sp in LABELED_SPLITS:
                img = _validate_safe_image_relpath(row[f"image_{side}"])
                rec = quality_by_split[sp].get(img)
                if rec is None:
                    raise SamplingError(f"Exact duplicate endpoint {sp}:{img} missing from quality table")
                if rec["sha256"] != sha:
                    raise SamplingError(
                        f"Exact duplicate SHA-256 mismatch for {sp}:{img} in {ctx}"
                    )
        exact_edges_checked += 1

    near_rows = _read_csv_checked(
        near_pairs_path,
        ("scope", "split_a", "image_a", "sha256_a", "split_b", "image_b", "sha256_b", "hamming_distance"),
    )
    phash_edges_used = 0
    phash_edges_skipped_gt_threshold = 0
    intermediary_shas: set[str] = set()
    labeled_shas = set(qa_sha_by_id.values())

    for idx, row in enumerate(near_rows, start=2):
        ctx = f"{near_pairs_path.name}:{idx}"
        dist = _parse_int_strict(row["hamming_distance"], field="hamming_distance", context=ctx)
        if dist < 0:
            raise SamplingError(f"Negative hamming_distance {dist} in {ctx}")
        if dist > max_hamming:
            phash_edges_skipped_gt_threshold += 1
            continue
        sha_a = _parse_sha256_strict(row["sha256_a"], context=ctx)
        sha_b = _parse_sha256_strict(row["sha256_b"], context=ctx)
        for side, sha in (("a", sha_a), ("b", sha_b)):
            sp = row[f"split_{side}"].strip()
            if sp in LABELED_SPLITS:
                img = _validate_safe_image_relpath(row[f"image_{side}"])
                rec = quality_by_split[sp].get(img)
                if rec is None:
                    raise SamplingError(f"Near-duplicate endpoint {sp}:{img} missing from quality table")
                if rec["sha256"] != sha:
                    raise SamplingError(
                        f"Near-duplicate SHA-256 mismatch for {sp}:{img} in {ctx}"
                    )
            elif sha not in labeled_shas:
                intermediary_shas.add(sha)

        uf.union(sha_a, sha_b)
        phash_edges_used += 1

    # Partition Train/Dev QA IDs by connected component root, naming groups strictly from Train/Dev SHAs.
    root_to_shas: dict[str, set[str]] = defaultdict(set)
    root_to_ids: dict[str, list[str]] = defaultdict(list)
    for sample_id, sha in qa_sha_by_id.items():
        root = uf.find(sha)
        root_to_shas[root].add(sha)
        root_to_ids[root].append(sample_id)

    group_by_id: dict[str, str] = {}
    members_by_group: dict[str, list[str]] = {}
    cross_split_groups = 0
    multi_item_groups = 0

    for root, sids in root_to_ids.items():
        min_labeled_sha = min(root_to_shas[root])
        group_id = f"grp_{min_labeled_sha}"
        ordered_sids = sorted(sids, key=lambda sid: (LABELED_SPLITS.index(qa_split_by_id[sid]), sid))
        members_by_group[group_id] = ordered_sids
        for sid in ordered_sids:
            group_by_id[sid] = group_id
        if len(ordered_sids) > 1:
            multi_item_groups += 1
        if len({qa_split_by_id[sid] for sid in ordered_sids}) > 1:
            cross_split_groups += 1

    stats = {
        "exact_pair_rows_checked": exact_edges_checked,
        "phash_edges_used_le_threshold": phash_edges_used,
        "phash_edges_skipped_gt_threshold": phash_edges_skipped_gt_threshold,
        "non_labeled_intermediary_hashes_in_graph": len(intermediary_shas),
        "total_groups": len(members_by_group),
        "multi_item_groups": multi_item_groups,
        "cross_split_groups": cross_split_groups,
    }
    return group_by_id, members_by_group, stats


# ---------------------------------------------------------------------------
# 4. Exposure collection across all reviewed sources + optional extra CSVs
# ---------------------------------------------------------------------------


def _read_pdf_attachment(pdf_path: Path, filename: str = PILOT_EVIDENCE_ATTACHMENT) -> bytes:
    if not pdf_path.is_file():
        raise SamplingError(f"Published report PDF not found: {pdf_path}")
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise SamplingError(
            "Reading embedded pilot-evidence.json from the report PDF requires 'pypdf'"
        ) from exc

    reader = PdfReader(str(pdf_path))
    attachments = getattr(reader, "attachments", None)
    if not isinstance(attachments, Mapping):
        raise SamplingError(f"Could not inspect attachments in {pdf_path.name}")

    matches: list[bytes] = []
    for key, raw_val in attachments.items():
        key_str = str(key)
        basename = PurePosixPath(key_str.replace("\\", "/")).name
        if key_str != filename and basename != filename:
            continue
        if isinstance(raw_val, (bytes, bytearray)):
            matches.append(bytes(raw_val))
        elif isinstance(raw_val, Sequence):
            for chunk in raw_val:
                if isinstance(chunk, (bytes, bytearray)):
                    matches.append(bytes(chunk))

    if not matches:
        raise SamplingError(
            f"Embedded attachment {filename!r} not found in report PDF {pdf_path.name}"
        )
    unique_payloads = set(matches)
    if len(unique_payloads) > 1:
        raise SamplingError(
            f"Conflicting embedded attachments named {filename!r} in {pdf_path.name}"
        )
    return matches[0]


def _extract_pilot_evidence_exposures(
    payload: Any,
    known_split_by_id: Mapping[str, str],
    image_to_ids_by_split: Mapping[str, Mapping[str, Sequence[str]]],
) -> dict[str, set[str]]:
    """Retrieve exposed Train/Dev sample IDs from pilot-evidence.json regardless of nested shape."""
    if not isinstance(payload, dict) or not payload:
        raise SamplingError("pilot-evidence.json must be a non-empty JSON object")

    ids_by_subsource: dict[str, set[str]] = defaultdict(set)

    # Validate metric_probe.by_id explicitly when present so mismatched datasets fail closed.
    metric_probe = payload.get("metric_probe")
    if isinstance(metric_probe, dict) and "by_id" in metric_probe:
        by_id = metric_probe["by_id"]
        if isinstance(by_id, dict):
            if not by_id:
                raise SamplingError("pilot-evidence.json metric_probe.by_id is empty")
            for key, val in by_id.items():
                if isinstance(val, dict) and str(val.get("split", "")).strip().lower() == "devtest":
                    continue
                sid = str(key).strip()
                if sid not in known_split_by_id:
                    raise SamplingError(
                        f"Unknown sample_id {sid!r} in pilot-evidence.json metric_probe.by_id"
                    )
                ids_by_subsource["report_pilot_evidence:metric_probe"].add(sid)
        elif isinstance(by_id, list):
            if not by_id:
                raise SamplingError("pilot-evidence.json metric_probe.by_id is empty")
            for item in by_id:
                if isinstance(item, str):
                    sid = item.strip()
                elif isinstance(item, dict):
                    if str(item.get("split", "")).strip().lower() == "devtest":
                        continue
                    sid = str(item.get("id") or item.get("sample_id") or "").strip()
                else:
                    raise SamplingError(
                        f"Unsupported metric_probe.by_id entry type: {type(item).__name__}"
                    )
                if sid not in known_split_by_id:
                    raise SamplingError(
                        f"Unknown sample_id {sid!r} in pilot-evidence.json metric_probe.by_id"
                    )
                ids_by_subsource["report_pilot_evidence:metric_probe"].add(sid)
        else:
            raise SamplingError(
                f"pilot-evidence.json metric_probe.by_id must be dict or list, got {type(by_id).__name__}"
            )

    def _record_image(img_str: str, split_hint: str | None, tag: str) -> None:
        splits = (split_hint,) if split_hint in LABELED_SPLITS else LABELED_SPLITS
        for sp in splits:
            for sid in image_to_ids_by_split[sp].get(img_str, ()):
                ids_by_subsource[tag].add(sid)

    def _walk(node: Any, top_section: str | None) -> None:
        if isinstance(node, dict):
            raw_split = node.get("split")
            split_hint = raw_split.strip().lower() if isinstance(raw_split, str) else None
            if split_hint == "devtest":
                return
            tag = f"report_pilot_evidence:{top_section or 'root'}"
            raw_img = node.get("image")
            if isinstance(raw_img, str) and raw_img.strip().startswith("images/"):
                _record_image(raw_img.strip(), split_hint, tag)
            for key, val in node.items():
                key_str = str(key).strip()
                if "devtest" in key_str.lower():
                    continue
                child_top = top_section or key_str
                child_tag = f"report_pilot_evidence:{child_top}"
                if key_str in known_split_by_id:
                    if not (
                        isinstance(val, dict)
                        and str(val.get("split", "")).strip().lower() == "devtest"
                    ):
                        ids_by_subsource[child_tag].add(key_str)
                if isinstance(val, str):
                    val_s = val.strip()
                    if val_s in known_split_by_id:
                        ids_by_subsource[child_tag].add(val_s)
                else:
                    _walk(val, child_top)
        elif isinstance(node, list):
            tag = f"report_pilot_evidence:{top_section or 'root'}"
            for item in node:
                if isinstance(item, str):
                    item_s = item.strip()
                    if item_s in known_split_by_id:
                        ids_by_subsource[tag].add(item_s)
                else:
                    _walk(item, top_section)

    _walk(payload, None)

    total_found = sum(len(s) for s in ids_by_subsource.values())
    if total_found == 0:
        raise SamplingError(
            "pilot-evidence.json yielded zero recognized Train/Dev sample IDs"
        )
    return dict(ids_by_subsource)


def _extract_codebook_exposures(
    codebook_path: Path,
    known_split_by_id: Mapping[str, str],
) -> set[str]:
    if not codebook_path.is_file():
        raise SamplingError(f"Codebook file not found: {codebook_path}")
    text = codebook_path.read_text(encoding="utf-8-sig")
    found: set[str] = set()

    # 1. Strictly parse markdown table rows under an Examples table (ID column).
    in_examples_table = False
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if line.startswith("|") and "sample id" in line.lower():
            in_examples_table = True
            continue
        if in_examples_table:
            if not line.startswith("|"):
                in_examples_table = False
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            if not cells or all(set(c) <= {"-", ":", " "} for c in cells):
                continue
            first_cell = cells[0].strip("` ").strip()
            if not first_cell:
                raise SamplingError(f"Blank sample ID in {codebook_path.name}:{line_no}")
            if first_cell not in known_split_by_id:
                raise SamplingError(
                    f"Unknown sample ID {first_cell!r} in {codebook_path.name}:{line_no}"
                )
            found.add(first_cell)

    # 2. Also collect any known Train/Dev sample IDs cited in backticks elsewhere in the codebook.
    for match in _BACKTICK_RE.finditer(text):
        token = match.group(1).strip()
        if token in known_split_by_id:
            found.add(token)

    return found


def _extract_train_quality_contact_sheet_images(
    train_quality: Mapping[str, Mapping[str, Any]],
    *,
    eda_seed: int = EDA_SEED,
) -> list[str]:
    """Reproduce exact Train representative + extremes contact sheet from src/eda/images.py."""
    train_ok = [rec for rec in train_quality.values() if rec["status"] == "ok"]
    if not train_ok:
        return []
    ordered = sorted(train_ok, key=lambda r: r["image"])
    rng = random.Random(eda_seed)
    rep_count = min(6, len(ordered))
    reps = rng.sample(ordered, rep_count)

    extremes = [
        min(ordered, key=lambda r: (r["display_min_dim"], r["image"])),
        max(
            ordered,
            key=lambda r: (abs(math.log(max(r["display_aspect_ratio"], 1e-6))), r["image"]),
        ),
        min(ordered, key=lambda r: (r["brightness_mean"], r["image"])),
        max(ordered, key=lambda r: (r["brightness_mean"], r["image"])),
        min(ordered, key=lambda r: (r["contrast_std"], r["image"])),
        min(ordered, key=lambda r: (r["laplacian_var"], r["image"])),
    ]
    return [rec["image"] for rec in [*reps, *extremes]]


def _collect_exposures(
    config: SamplingConfig,
    qa_rows_by_split: Mapping[str, Sequence[tuple[str, str]]],
    quality_by_split: Mapping[str, Mapping[str, Mapping[str, Any]]],
    eda_seed: int,
) -> tuple[dict[str, set[str]], dict[str, set[str]], dict[str, dict[str, Any]]]:
    """Collect direct exposures from all documented reviewed sources + optional extra CSVs."""
    eda_root = Path(config.eda_root)
    known_split_by_id: dict[str, str] = {}
    image_to_ids_by_split: dict[str, dict[str, list[str]]] = {sp: defaultdict(list) for sp in LABELED_SPLITS}
    for split in LABELED_SPLITS:
        for sid, img in qa_rows_by_split[split]:
            known_split_by_id[sid] = split
            image_to_ids_by_split[split][img].append(sid)

    sources_by_id: dict[str, set[str]] = defaultdict(set)
    ids_by_source: dict[str, set[str]] = defaultdict(set)
    fingerprints: dict[str, dict[str, Any]] = {}

    def _add(source: str, sid: str) -> None:
        sources_by_id[sid].add(source)
        ids_by_source[source].add(sid)

    # 1. 120 reviewed Train v0.1 rows (train_sample.csv)
    train_sample_path = eda_root / "labeled" / "annotations" / "train_sample.csv"
    fingerprints["train_v0_1_review_csv"] = _fingerprint_file(train_sample_path, eda_root)
    for idx, row in enumerate(_read_csv_checked(train_sample_path, ("id", "image")), start=2):
        sid = row["id"].strip()
        if sid not in known_split_by_id or known_split_by_id[sid] != "train":
            raise SamplingError(
                f"Invalid or non-train sample_id {sid!r} in {train_sample_path.name}:{idx}"
            )
        _add("train_v0_1_review", sid)

    # 2. Actual labeled Dev v0.1 rows (dev_review_v0.1.csv; skip any blank template rows)
    dev_review_path = eda_root / "labeled" / "annotations" / "dev_review_v0.1.csv"
    fingerprints["dev_v0_1_review_csv"] = _fingerprint_file(dev_review_path, eda_root)
    dev_review_rows = _read_csv_checked(dev_review_path, ("id", "image"))
    for idx, row in enumerate(dev_review_rows, start=2):
        has_label = any(row.get(col, "").strip() for col in DEV_REVIEW_LABEL_COLUMNS if col in row)
        if not has_label:
            continue
        sid = row["id"].strip()
        if sid not in known_split_by_id or known_split_by_id[sid] != "dev":
            raise SamplingError(
                f"Invalid or non-dev sample_id {sid!r} in {dev_review_path.name}:{idx}"
            )
        _add("dev_v0_1_review", sid)

    # 3. IDs in v0.2 codebook
    codebook_path = Path(config.codebook_path)
    fingerprints["codebook_v0_2"] = _fingerprint_file(codebook_path, REPO_ROOT)
    for sid in _extract_codebook_exposures(codebook_path, known_split_by_id):
        _add("codebook_v0_2_examples", sid)

    # 4. Reviewed Train/Dev cluster contact sheet images (skip devtest/unlabeled)
    sheets_path = eda_root / "comparison" / "clusters" / "contact_sheets_manifest.json"
    fingerprints["contact_sheets_manifest"] = _fingerprint_file(sheets_path, eda_root)
    sheets_manifest = _loads_strict_json(sheets_path.read_text(encoding="utf-8-sig"))
    if not isinstance(sheets_manifest, dict) or not isinstance(sheets_manifest.get("sheets"), list):
        raise SamplingError(f"Malformed contact sheets manifest: {sheets_path}")
    for sheet in sheets_manifest["sheets"]:
        if not isinstance(sheet, dict):
            raise SamplingError(f"Malformed sheet entry in {sheets_path.name}")
        if sheet.get("cluster_type") == "unlabeled":
            continue
        examples_map = sheet.get("examples")
        if not isinstance(examples_map, dict):
            raise SamplingError(f"Missing 'examples' dict in {sheets_path.name}")
        for role_items in examples_map.values():
            if not isinstance(role_items, list):
                continue
            for ex in role_items:
                if not isinstance(ex, dict):
                    continue
                sp = str(ex.get("split", "")).strip()
                if sp == "devtest":
                    continue
                if sp not in LABELED_SPLITS:
                    raise SamplingError(f"Unexpected split {sp!r} in {sheets_path.name}")
                img = _validate_safe_image_relpath(ex.get("image"))
                matched_ids = image_to_ids_by_split[sp].get(img)
                if not matched_ids:
                    raise SamplingError(
                        f"Cluster contact sheet image {sp}:{img} not found in {sp} QA rows"
                    )
                if ex.get("sha256"):
                    ex_sha = _parse_sha256_strict(ex["sha256"], context=sheets_path.name)
                    if quality_by_split[sp][img]["sha256"] != ex_sha:
                        raise SamplingError(
                            f"Cluster contact sheet SHA-256 mismatch for {sp}:{img}"
                        )
                for sid in matched_ids:
                    _add("cluster_contact_sheets", sid)

    # 5. Endpoints from cross-split pHash review (skip devtest endpoints)
    phash_review_path = eda_root / "comparison" / "tables" / "cross_split_phash_review.csv"
    fingerprints["cross_split_phash_review_csv"] = _fingerprint_file(phash_review_path, eda_root)
    for idx, row in enumerate(
        _read_csv_checked(phash_review_path, ("split_a", "image_a", "split_b", "image_b")),
        start=2,
    ):
        for side in ("a", "b"):
            sp = row[f"split_{side}"].strip()
            if sp == "devtest":
                continue
            if sp not in LABELED_SPLITS:
                raise SamplingError(
                    f"Unexpected split {sp!r} in {phash_review_path.name}:{idx}"
                )
            img = _validate_safe_image_relpath(row[f"image_{side}"])
            matched_ids = image_to_ids_by_split[sp].get(img)
            if not matched_ids:
                raise SamplingError(
                    f"pHash review endpoint {sp}:{img} not found in {sp} QA rows"
                )
            sha_col = f"sha256_{side}"
            if row.get(sha_col, "").strip():
                ep_sha = _parse_sha256_strict(row[sha_col], context=f"{phash_review_path.name}:{idx}")
                if quality_by_split[sp][img]["sha256"] != ep_sha:
                    raise SamplingError(
                        f"pHash review SHA-256 mismatch for {sp}:{img} in {phash_review_path.name}:{idx}"
                    )
            for sid in matched_ids:
                _add("cross_split_phash_review", sid)

    # 6. Train quality representative + extremes sheet (exact match to src/eda/images.py)
    for img in _extract_train_quality_contact_sheet_images(
        quality_by_split["train"], eda_seed=eda_seed
    ):
        matched_ids = image_to_ids_by_split["train"].get(img)
        if not matched_ids:
            raise SamplingError(f"Train quality sheet image {img!r} missing from train QA rows")
        for sid in matched_ids:
            _add("train_quality_contact_sheet", sid)

    # 7. Published report PDF embedded attachment pilot-evidence.json
    report_pdf = Path(config.report_pdf_path)
    fingerprints["report_pdf"] = _fingerprint_file(report_pdf, REPO_ROOT)
    pilot_evidence_bytes = _read_pdf_attachment(report_pdf, PILOT_EVIDENCE_ATTACHMENT)
    fingerprints["pilot_evidence_json_attachment"] = {
        "path": f"{report_pdf.name}::{PILOT_EVIDENCE_ATTACHMENT}",
        "sha256": _sha256_bytes(pilot_evidence_bytes),
        "size_bytes": len(pilot_evidence_bytes),
    }
    pilot_evidence = _loads_strict_json(pilot_evidence_bytes.decode("utf-8-sig"))
    pilot_by_subsource = _extract_pilot_evidence_exposures(
        pilot_evidence, known_split_by_id, image_to_ids_by_split
    )
    for subsource, sids in sorted(pilot_by_subsource.items()):
        for sid in sorted(sids):
            _add("report_pilot_evidence", sid)
            _add(subsource, sid)

    # 8. Optional explicit additional CSV exposures
    for extra_idx, extra_path in enumerate(config.extra_exposure_csvs):
        csv_path = Path(extra_path)
        fingerprints[f"extra_exposure_csv_{extra_idx:02d}"] = _fingerprint_file(csv_path, REPO_ROOT)
        if not csv_path.is_file():
            raise SamplingError(f"Extra exposure CSV not found: {csv_path}")
        with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            fields = list(reader.fieldnames or [])
            id_col = "sample_id" if "sample_id" in fields else ("id" if "id" in fields else None)
            if id_col is None:
                raise SamplingError(
                    f"Extra exposure CSV {csv_path.name} must contain a 'sample_id' or 'id' column"
                )
            for row_no, row in enumerate(reader, start=2):
                if None in row:
                    raise SamplingError(f"{csv_path.name}:{row_no} has extra unkeyed CSV columns")
                raw_sp = (row.get("split") or "").strip().lower()
                if raw_sp == "devtest":
                    continue
                sid = (row.get(id_col) or "").strip()
                if not sid:
                    raise SamplingError(f"Blank {id_col!r} in {csv_path.name}:{row_no}")
                if sid not in known_split_by_id:
                    raise SamplingError(
                        f"Unknown sample_id {sid!r} in extra exposure CSV {csv_path.name}:{row_no}"
                    )
                if raw_sp and raw_sp != known_split_by_id[sid]:
                    raise SamplingError(
                        f"Split mismatch for {sid!r} in {csv_path.name}:{row_no}: "
                        f"declared {raw_sp!r}, actual {known_split_by_id[sid]!r}"
                    )
                source_tag = f"extra_csv:{csv_path.name}"
                _add(source_tag, sid)
                custom_reason = (row.get("source") or row.get("reason") or "").strip()
                if custom_reason:
                    _add(f"{source_tag}:{custom_reason}", sid)

    return dict(sources_by_id), dict(ids_by_source), fingerprints


# ---------------------------------------------------------------------------
# 5. Stratified allocation (min(2, N_h) + Hamilton largest remainder + capping)
# ---------------------------------------------------------------------------


def allocate_strata(
    stratum_sizes: Mapping[str, int],
    target_total: int,
    *,
    min_per_stratum: int = DEFAULT_MIN_PER_STRATUM,
) -> dict[str, int]:
    """Allocate ``target_total`` across strata with min(2, N_h) floor and Hamilton rounding.

    Algorithm:
    1. Canonical stratum order via ``_stratum_sort_key``.
    2. Initial floor ``a_h = min(min_per_stratum, N_h)`` for every stratum ``h``.
    3. Remaining quota allocated proportionally to ``N_h`` across active strata
       (those with ``a_h < N_h``) using exact ``Fraction`` arithmetic.
    4. Iteratively cap any active stratum whose exact share >= remaining capacity
       (``N_h - a_h``), reapportioning the leftover proportionally across the
       remaining active strata until every active stratum has exact share < capacity.
    5. Apply Hamilton largest remainder on the final active set, breaking exact
       remainder ties by canonical stratum order.
    """
    if not isinstance(target_total, int) or isinstance(target_total, bool) or target_total < 0:
        raise SamplingError(f"target_total must be a non-negative integer, got {target_total!r}")
    if (
        not isinstance(min_per_stratum, int)
        or isinstance(min_per_stratum, bool)
        or min_per_stratum < 0
    ):
        raise SamplingError(
            f"min_per_stratum must be a non-negative integer, got {min_per_stratum!r}"
        )

    ordered_strata = sorted(stratum_sizes.keys(), key=_stratum_sort_key)
    sizes: dict[str, int] = {}
    for stratum in ordered_strata:
        n_h = stratum_sizes[stratum]
        if not isinstance(n_h, int) or isinstance(n_h, bool) or n_h < 0:
            raise SamplingError(f"Stratum {stratum!r} size must be non-negative int, got {n_h!r}")
        sizes[stratum] = n_h

    total_pop = sum(sizes.values())
    if target_total > total_pop:
        raise SamplingError(
            f"Requested allocation {target_total} exceeds eligible population {total_pop}"
        )

    alloc: dict[str, int] = {h: min(min_per_stratum, sizes[h]) for h in ordered_strata}
    floor_sum = sum(alloc.values())
    if target_total < floor_sum:
        raise SamplingError(
            f"Requested allocation {target_total} is below minimum floor sum {floor_sum} "
            f"(min_per_stratum={min_per_stratum})"
        )

    remaining = target_total - floor_sum
    active = [h for h in ordered_strata if alloc[h] < sizes[h]]

    while remaining > 0:
        if not active:
            raise SamplingError("No active stratum capacity left while remaining allocation > 0")
        total_weight = sum(sizes[h] for h in active)
        exact_shares = {h: Fraction(remaining * sizes[h], total_weight) for h in active}

        capped = [h for h in active if exact_shares[h] >= (sizes[h] - alloc[h])]
        if capped:
            for h in capped:
                cap_add = sizes[h] - alloc[h]
                alloc[h] = sizes[h]
                remaining -= cap_add
            active = [h for h in active if alloc[h] < sizes[h]]
            continue

        floors: dict[str, int] = {}
        remainders: dict[str, Fraction] = {}
        for h in active:
            fl = exact_shares[h].numerator // exact_shares[h].denominator
            floors[h] = fl
            remainders[h] = exact_shares[h] - fl
            alloc[h] += fl

        leftover = remaining - sum(floors.values())
        ranked = sorted(active, key=lambda h: (-remainders[h], _stratum_sort_key(h)))
        for h in ranked[:leftover]:
            alloc[h] += 1
        remaining = 0

    assert sum(alloc.values()) == target_total
    for h in ordered_strata:
        assert 0 <= alloc[h] <= sizes[h]
    return alloc


# ---------------------------------------------------------------------------
# 6. End-to-end deterministic plan construction & invariant validation
# ---------------------------------------------------------------------------


def _assert_no_forbidden_keys(obj: Any, *, context: str) -> None:
    if isinstance(obj, Mapping):
        for key, val in obj.items():
            if str(key).lower() in FORBIDDEN_OUTPUT_KEYS:
                raise SamplingError(f"Forbidden key {key!r} found in {context}")
            _assert_no_forbidden_keys(val, context=context)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _assert_no_forbidden_keys(item, context=context)


def build_sampling_plan(config: SamplingConfig) -> SamplingPlan:
    """Build complete, validated, deterministic audit and pilot sampling outputs."""
    audit_targets = config.resolved_audit_targets()
    if (
        not isinstance(config.pilot_round_size, int)
        or isinstance(config.pilot_round_size, bool)
        or config.pilot_round_size < 0
    ):
        raise SamplingError(
            f"pilot_round_size must be a non-negative integer, got {config.pilot_round_size!r}"
        )
    if not isinstance(config.seed, int) or isinstance(config.seed, bool):
        raise SamplingError(f"seed must be an integer, got {config.seed!r}")

    eda_root = Path(config.eda_root)
    qa_rows_by_split, prov_fps, provenance = _load_projected_labeled_parquets(config)
    eda_seed = _parse_int_strict(
        provenance.get("seed", EDA_SEED), field="seed", context="images_provenance.json"
    )
    quality_by_split, qual_fps = _load_quality_tables(eda_root)
    clusters_by_split, clus_fps = _load_cluster_assignments(eda_root)

    exact_pairs_path = eda_root / "comparison" / "tables" / "exact_duplicate_pairs.csv"
    near_pairs_path = eda_root / "comparison" / "tables" / "near_duplicate_phash_pairs.csv"
    group_by_id, members_by_group, group_stats = build_duplicate_groups(
        qa_rows_by_split,
        quality_by_split,
        exact_pairs_path,
        near_pairs_path,
        max_hamming=PHASH_MAX_HAMMING,
    )

    # Join each Train/Dev QA row with quality (by image) and cluster (by QA image SHA, verifying image consistency).
    records_by_split: dict[str, list[QARecord]] = {}
    records_by_id: dict[str, QARecord] = {}
    for split in LABELED_SPLITS:
        q_table = quality_by_split[split]
        sha_to_cluster, image_to_pair = clusters_by_split[split]
        split_records: list[QARecord] = []
        for sample_id, image in qa_rows_by_split[split]:
            q_rec = q_table.get(image)
            if q_rec is None:
                raise SamplingError(
                    f"QA row {split}:{sample_id} image {image!r} unmatched in {split}_images.csv"
                )
            if q_rec["status"] != "ok":
                raise SamplingError(
                    f"QA row {split}:{sample_id} image {image!r} has non-ok status {q_rec['status']!r}"
                )
            sha = q_rec["sha256"]
            if not sha:
                raise SamplingError(f"QA row {split}:{sample_id} missing sha256 in {split}_images.csv")
            if image in image_to_pair:
                pair_sha, pair_cid = image_to_pair[image]
                if pair_sha != sha:
                    raise SamplingError(
                        f"SHA-256 mismatch between quality and cluster tables for {split}:{image}"
                    )
                if sha_to_cluster.get(sha) != pair_cid:
                    raise SamplingError(
                        f"Cluster conflict between image and SHA mappings for {split}:{image}"
                    )
            if sha not in sha_to_cluster:
                raise SamplingError(
                    f"QA row {split}:{sample_id} sha256 {sha} unmatched in {split}_cluster_assignments.csv"
                )
            cid = sha_to_cluster[sha]
            risk = q_rec["image_risk"]
            stratum = _canonical_stratum(cid, risk)
            rec = QARecord(
                sample_id=sample_id,
                split=split,
                image=image,
                sha256=sha,
                cluster_id=cid,
                image_risk=risk,
                stratum=stratum,
                group=group_by_id[sample_id],
            )
            split_records.append(rec)
            records_by_id[sample_id] = rec
        records_by_split[split] = split_records

    # Collect exposures and remove whole connected-component groups.
    direct_sources_by_id, direct_ids_by_source, exp_fps = _collect_exposures(
        config, qa_rows_by_split, quality_by_split, eda_seed=eda_seed
    )
    exposed_groups: set[str] = {records_by_id[sid].group for sid in direct_sources_by_id}
    excluded_ids: set[str] = {
        sid for sid, rec in records_by_id.items() if rec.group in exposed_groups
    }

    # Build exclusion provenance artifact (auditable, no answers/questions/devtest).
    source_summary: dict[str, dict[str, Any]] = {}
    for src in sorted(direct_ids_by_source):
        sids = direct_ids_by_source[src]
        src_groups = {records_by_id[sid].group for sid in sids}
        src_excluded = {
            sid for gid in src_groups for sid in members_by_group[gid]
        }
        source_summary[src] = {
            "direct_ids_total": len(sids),
            "direct_ids_by_split": {
                sp: sum(1 for sid in sids if records_by_id[sid].split == sp)
                for sp in LABELED_SPLITS
            },
            "groups_touched": len(src_groups),
            "excluded_ids_via_groups_total": len(src_excluded),
            "excluded_ids_via_groups_by_split": {
                sp: sum(1 for sid in src_excluded if records_by_id[sid].split == sp)
                for sp in LABELED_SPLITS
            },
        }

    excluded_records_list = [
        {
            "direct_sources": sorted(direct_sources_by_id.get(sid, ())),
            "excluded_via_group_propagation": sid not in direct_sources_by_id,
            "group": records_by_id[sid].group,
            "sample_id": sid,
            "split": records_by_id[sid].split,
        }
        for sid in sorted(
            excluded_ids,
            key=lambda s: (LABELED_SPLITS.index(records_by_id[s].split), s),
        )
    ]

    exclusion_counts = {
        "total_labeled_qa": len(records_by_id),
        "total_qa_by_split": {sp: len(records_by_split[sp]) for sp in LABELED_SPLITS},
        "direct_exposed_ids_total": len(direct_sources_by_id),
        "direct_exposed_ids_by_split": {
            sp: sum(1 for sid in direct_sources_by_id if records_by_id[sid].split == sp)
            for sp in LABELED_SPLITS
        },
        "direct_exposed_groups_total": len(exposed_groups),
        "excluded_ids_total": len(excluded_ids),
        "excluded_ids_by_split": {
            sp: sum(1 for sid in excluded_ids if records_by_id[sid].split == sp)
            for sp in LABELED_SPLITS
        },
        "group_propagated_excluded_ids_total": len(excluded_ids) - len(direct_sources_by_id),
        "group_propagated_excluded_ids_by_split": {
            sp: sum(
                1
                for sid in excluded_ids
                if sid not in direct_sources_by_id and records_by_id[sid].split == sp
            )
            for sp in LABELED_SPLITS
        },
        "eligible_ids_total": len(records_by_id) - len(excluded_ids),
        "eligible_ids_by_split": {
            sp: sum(1 for rec in records_by_split[sp] if rec.sample_id not in excluded_ids)
            for sp in LABELED_SPLITS
        },
        "duplicate_groups": group_stats,
        "by_source": source_summary,
    }

    exclusion_provenance: dict[str, Any] = {
        "schema_version": 1,
        "dataset": {
            "id": config.expected_dataset_id,
            "revision": config.expected_dataset_revision,
        },
        "counts": exclusion_counts,
        "excluded_records": excluded_records_list,
        "unlogged_exposure_note": (
            "Covers verifiable repository-recorded exposure sources plus any explicit "
            "--extra-exposure-csv files. Unverifiable unlogged historical exposure is "
            "documented outside this manifest."
        ),
    }

    # --- Audit first: SRSWOR within canonical strata using Python random seeded 20261201 ---
    rng = random.Random(config.seed)
    audit_records: list[dict[str, Any]] = []
    strata_summary: dict[str, list[dict[str, Any]]] = {}

    for split in LABELED_SPLITS:
        by_stratum_total: dict[str, list[QARecord]] = {h: [] for h in CANONICAL_STRATA}
        by_stratum_eligible: dict[str, list[QARecord]] = {h: [] for h in CANONICAL_STRATA}
        for rec in records_by_split[split]:
            by_stratum_total[rec.stratum].append(rec)
            if rec.sample_id not in excluded_ids:
                by_stratum_eligible[rec.stratum].append(rec)

        stratum_sizes = {h: len(by_stratum_eligible[h]) for h in CANONICAL_STRATA}
        allocations = allocate_strata(
            stratum_sizes,
            audit_targets[split],
            min_per_stratum=config.min_per_stratum,
        )

        split_strata_rows: list[dict[str, Any]] = []
        for stratum in CANONICAL_STRATA:
            eligible_ordered = sorted(by_stratum_eligible[stratum], key=lambda r: r.sample_id)
            pop_n_h = len(eligible_ordered)
            alloc_n_h = allocations[stratum]
            incl_prob = (alloc_n_h / pop_n_h) if (pop_n_h > 0 and alloc_n_h > 0) else 0.0
            weight = (pop_n_h / alloc_n_h) if alloc_n_h > 0 else None

            cid_str, risk = stratum.removeprefix("cluster_").split("_", 1)
            split_strata_rows.append(
                {
                    "stratum": stratum,
                    "cluster_id": int(cid_str),
                    "image_risk": risk,
                    "total_qa": len(by_stratum_total[stratum]),
                    "excluded_qa": len(by_stratum_total[stratum]) - pop_n_h,
                    "eligible_population_n_h": pop_n_h,
                    "audit_allocation_n_h": alloc_n_h,
                    "inclusion_probability": incl_prob if alloc_n_h > 0 else None,
                    "sampling_weight": weight,
                }
            )

            if alloc_n_h > 0:
                drawn = rng.sample(eligible_ordered, alloc_n_h)
                drawn.sort(key=lambda r: r.sample_id)
                for rec in drawn:
                    audit_records.append(
                        {
                            "allocation": alloc_n_h,
                            "cluster_id": rec.cluster_id,
                            "dataset_revision": config.expected_dataset_revision,
                            "group": rec.group,
                            "image_risk": rec.image_risk,
                            "inclusion_probability": incl_prob,
                            "population_size": pop_n_h,
                            "role": "audit",
                            "sample_id": rec.sample_id,
                            "sampling_weight": weight,
                            "seed": config.seed,
                            "split": split,
                            "stratum": stratum,
                        }
                    )

        strata_summary[split] = split_strata_rows

    # --- Pilot rounds: remaining Train after excluding audit groups ---
    audit_groups = {row["group"] for row in audit_records}
    remaining_train_by_group: dict[str, list[QARecord]] = defaultdict(list)
    remaining_train_qa_count = 0
    for rec in records_by_split["train"]:
        if rec.sample_id in excluded_ids or rec.group in audit_groups:
            continue
        remaining_train_by_group[rec.group].append(rec)
        remaining_train_qa_count += 1

    ordered_remaining_groups = sorted(remaining_train_by_group.keys())
    num_eligible_groups = len(ordered_remaining_groups)
    pilot_total_size = config.pilot_round_size * DEFAULT_PILOT_ROUNDS
    if num_eligible_groups < pilot_total_size:
        raise SamplingError(
            f"Insufficient remaining eligible Train groups for pilot: need {pilot_total_size}, "
            f"have {num_eligible_groups}"
        )

    selected_groups = sorted(rng.sample(ordered_remaining_groups, pilot_total_size))
    chosen_pilot_pairs: list[tuple[QARecord, int]] = []
    for gid in selected_groups:
        group_members = sorted(remaining_train_by_group[gid], key=lambda r: r.sample_id)
        m_count = len(group_members)
        chosen_rec = rng.choice(group_members)
        chosen_pilot_pairs.append((chosen_rec, m_count))

    rng.shuffle(chosen_pilot_pairs)
    round_1_pairs = chosen_pilot_pairs[: config.pilot_round_size]
    round_2_pairs = chosen_pilot_pairs[config.pilot_round_size : pilot_total_size]

    def _build_pilot_rows(
        pairs: Sequence[tuple[QARecord, int]], role: str
    ) -> list[dict[str, Any]]:
        rows_out: list[dict[str, Any]] = []
        for rec, m_count in sorted(pairs, key=lambda pair: pair[0].sample_id):
            incl_prob = config.pilot_round_size / (num_eligible_groups * m_count)
            weight = (num_eligible_groups * m_count) / config.pilot_round_size
            rows_out.append(
                {
                    "allocation": config.pilot_round_size,
                    "cluster_id": rec.cluster_id,
                    "dataset_revision": config.expected_dataset_revision,
                    "eligible_group_count": num_eligible_groups,
                    "group": rec.group,
                    "group_member_count": m_count,
                    "image_risk": rec.image_risk,
                    "inclusion_probability": incl_prob,
                    "pilot_total_allocation": pilot_total_size,
                    "population_size": remaining_train_qa_count,
                    "role": role,
                    "sample_id": rec.sample_id,
                    "sampling_weight": weight,
                    "seed": config.seed,
                    "split": "train",
                    "stratum": rec.stratum,
                }
            )
        return rows_out

    pilot_round_1_records = _build_pilot_rows(round_1_pairs, "pilot_round_1")
    pilot_round_2_records = _build_pilot_rows(round_2_pairs, "pilot_round_2")

    # --- Complete in-memory invariant checks before serialization ---
    _validate_plan_invariants(
        audit_records=audit_records,
        pilot_round_1_records=pilot_round_1_records,
        pilot_round_2_records=pilot_round_2_records,
        excluded_ids=excluded_ids,
        exposed_groups=exposed_groups,
        audit_targets=audit_targets,
        pilot_round_size=config.pilot_round_size,
        eligible_by_split=exclusion_counts["eligible_ids_by_split"],
    )

    all_input_fingerprints: dict[str, dict[str, Any]] = {
        **prov_fps,
        **qual_fps,
        **clus_fps,
        "exact_duplicate_pairs_csv": _fingerprint_file(exact_pairs_path, eda_root),
        "near_duplicate_phash_pairs_csv": _fingerprint_file(near_pairs_path, eda_root),
        **exp_fps,
    }

    file_bytes: dict[str, bytes] = {
        "audit.jsonl": _dumps_canonical_jsonl(audit_records),
        "pilot_round_1.jsonl": _dumps_canonical_jsonl(pilot_round_1_records),
        "pilot_round_2.jsonl": _dumps_canonical_jsonl(pilot_round_2_records),
        "exclusion_provenance.json": _dumps_canonical_json(exclusion_provenance),
    }

    m_values = [len(members) for members in remaining_train_by_group.values()]
    pilot_frame = {
        "eligible_train_after_exposure": exclusion_counts["eligible_ids_by_split"]["train"],
        "audit_groups_excluded_count": len(audit_groups),
        "remaining_train_qa_count": remaining_train_qa_count,
        "remaining_train_group_count_G": num_eligible_groups,
        "selected_group_count": pilot_total_size,
        "round_1_count": len(pilot_round_1_records),
        "round_2_count": len(pilot_round_2_records),
        "group_member_count_m_summary": {
            "min": min(m_values) if m_values else 0,
            "max": max(m_values) if m_values else 0,
            "groups_with_m_gt_1": sum(1 for m in m_values if m > 1),
        },
    }

    artifacts_meta = {
        name: {
            "filename": name,
            "sha256": _sha256_bytes(blob),
            "size_bytes": len(blob),
            "record_count": (
                len(audit_records)
                if name == "audit.jsonl"
                else len(pilot_round_1_records)
                if name == "pilot_round_1.jsonl"
                else len(pilot_round_2_records)
                if name == "pilot_round_2.jsonl"
                else len(excluded_records_list)
            ),
        }
        for name, blob in file_bytes.items()
    }

    metadata_body: dict[str, Any] = {
        "schema_version": 1,
        "dataset": {
            "id": config.expected_dataset_id,
            "revision": config.expected_dataset_revision,
        },
        "seed": config.seed,
        "method": {
            "audit_targets": {**audit_targets, "total": sum(audit_targets.values())},
            "pilot_targets": {
                "round_1": config.pilot_round_size,
                "round_2": config.pilot_round_size,
                "total": pilot_total_size,
            },
            "min_per_stratum": config.min_per_stratum,
            "stratification": (
                "4 train-fit visual KMeans clusters (0..3) crossed with EDA image risk "
                "(flagged if any of the 6 flag_* columns is true, else clear)"
            ),
            "allocation_rule": (
                "Initial min(2, N_h) per stratum; remaining allocated proportionally to N_h "
                "using Hamilton largest remainder with iterative capacity capping and "
                "reapportionment; exact ties broken by canonical stratum order"
            ),
            "audit_sampling": (
                "Audit first; SRSWOR within each split and canonical stratum over eligible QA IDs "
                "using Python random.Random(seed); inclusion_probability = n_h / N_h, "
                "sampling_weight = N_h / n_h"
            ),
            "pilot_sampling": (
                "Remaining eligible Train QA IDs after excluding exposed groups and all audit groups; "
                "uniform SRSWOR of 60 distinct groups (G), uniform choice of 1 QA ID per group (m), "
                "uniform shuffle then 30/30 split; per-round conditional inclusion_probability = "
                "30 / (G * m), sampling_weight = (G * m) / 30"
            ),
            "duplicate_grouping": (
                f"Connected components of identical SHA-256 and all EDA pHash <= {PHASH_MAX_HAMMING} "
                "edges (including shared hash intermediaries from EDA pair tables); Train/Dev IDs only"
            ),
            "devtest_isolation": {
                "devtest_parquet_read": False,
                "parquet_columns_projected": ["id", "image"],
                "devtest_exposure_endpoints_skipped": True,
            },
            "exposure_sources": sorted(direct_ids_by_source.keys()),
        },
        "strata": strata_summary,
        "pilot_frame": pilot_frame,
        "exclusion_counts": exclusion_counts,
        "inputs": all_input_fingerprints,
        "artifacts": artifacts_meta,
    }

    _assert_no_forbidden_keys(audit_records, context="audit.jsonl")
    _assert_no_forbidden_keys(pilot_round_1_records, context="pilot_round_1.jsonl")
    _assert_no_forbidden_keys(pilot_round_2_records, context="pilot_round_2.jsonl")
    _assert_no_forbidden_keys(exclusion_provenance, context="exclusion_provenance.json")
    _assert_no_forbidden_keys(metadata_body, context="freeze_metadata.json")

    return SamplingPlan(
        audit_records=tuple(audit_records),
        pilot_round_1_records=tuple(pilot_round_1_records),
        pilot_round_2_records=tuple(pilot_round_2_records),
        exclusion_provenance=exclusion_provenance,
        metadata_body=metadata_body,
        file_bytes=file_bytes,
    )


def _validate_plan_invariants(
    *,
    audit_records: Sequence[Mapping[str, Any]],
    pilot_round_1_records: Sequence[Mapping[str, Any]],
    pilot_round_2_records: Sequence[Mapping[str, Any]],
    excluded_ids: set[str],
    exposed_groups: set[str],
    audit_targets: Mapping[str, int],
    pilot_round_size: int,
    eligible_by_split: Mapping[str, int],
) -> None:
    audit_ids = [r["sample_id"] for r in audit_records]
    r1_ids = [r["sample_id"] for r in pilot_round_1_records]
    r2_ids = [r["sample_id"] for r in pilot_round_2_records]

    if len(audit_ids) != sum(audit_targets.values()):
        raise SamplingError("Audit record count does not match target sum")
    if len(r1_ids) != pilot_round_size or len(r2_ids) != pilot_round_size:
        raise SamplingError("Pilot round record counts do not match pilot_round_size")

    all_drawn = audit_ids + r1_ids + r2_ids
    if len(all_drawn) != len(set(all_drawn)):
        raise SamplingError("Duplicate sample_id detected across drawn manifests")
    if set(all_drawn) & excluded_ids:
        raise SamplingError("Exposed/excluded sample_id leaked into drawn manifests")

    audit_groups = {r["group"] for r in audit_records}
    r1_groups = [r["group"] for r in pilot_round_1_records]
    r2_groups = [r["group"] for r in pilot_round_2_records]
    if len(r1_groups) != len(set(r1_groups)) or len(r2_groups) != len(set(r2_groups)):
        raise SamplingError("Pilot round contains multiple items from the same group")
    r1_group_set, r2_group_set = set(r1_groups), set(r2_groups)
    if r1_group_set & r2_group_set:
        raise SamplingError("Pilot round 1 and round 2 share a duplicate group")
    if (audit_groups | r1_group_set | r2_group_set) & exposed_groups:
        raise SamplingError("Exposed group leaked into drawn manifests")
    if audit_groups & (r1_group_set | r2_group_set):
        raise SamplingError("Audit group leaked into pilot rounds")

    # Verify per-split audit counts and Horvitz-Thompson weight sum invariant.
    for split in LABELED_SPLITS:
        split_rows = [r for r in audit_records if r["split"] == split]
        if len(split_rows) != audit_targets[split]:
            raise SamplingError(f"Audit count mismatch for split {split!r}")
        if split_rows:
            weight_sum = sum(float(r["sampling_weight"]) for r in split_rows)
            if not math.isclose(weight_sum, float(eligible_by_split[split]), rel_tol=1e-9, abs_tol=1e-6):
                raise SamplingError(
                    f"Audit weight sum mismatch for {split!r}: {weight_sum} vs {eligible_by_split[split]}"
                )

    for rec in (*pilot_round_1_records, *pilot_round_2_records):
        if rec["split"] != "train":
            raise SamplingError(f"Non-train record in pilot manifest: {rec['sample_id']!r}")
    for rec in (*audit_records, *pilot_round_1_records, *pilot_round_2_records):
        prob = float(rec["inclusion_probability"])
        weight = float(rec["sampling_weight"])
        if not (0.0 < prob <= 1.0) or not math.isclose(prob * weight, 1.0, rel_tol=1e-12, abs_tol=1e-12):
            raise SamplingError(f"Invalid probability/weight pair on {rec['sample_id']!r}")


# ---------------------------------------------------------------------------
# 7. Verification (zero writes) & atomic fail-closed lock publication
# ---------------------------------------------------------------------------


def _verify_dir_against_plan(freeze_dir: Path, plan: SamplingPlan) -> dict[str, Any]:
    """Strictly verify a freeze directory against a reconstructed SamplingPlan without writing."""
    if not freeze_dir.exists():
        raise SamplingError(f"Freeze directory does not exist: {freeze_dir}")
    if not freeze_dir.is_dir():
        raise SamplingError(f"Freeze path is not a directory: {freeze_dir}")

    entries = sorted(p.name for p in freeze_dir.iterdir())
    expected_entries = sorted(LOCKED_FILES)
    if entries != expected_entries:
        raise SamplingError(
            f"Freeze directory entries mismatch in {freeze_dir}: "
            f"found={entries}, expected={expected_entries}"
        )
    for name in LOCKED_FILES:
        if not (freeze_dir / name).is_file():
            raise SamplingError(f"Expected regular file {name!r} in {freeze_dir}")

    meta_raw = (freeze_dir / "freeze_metadata.json").read_text(encoding="utf-8")
    meta = _loads_strict_json(meta_raw)
    if not isinstance(meta, dict):
        raise SamplingError("freeze_metadata.json must be a JSON object")

    locked_at = meta.get("locked_at_utc")
    if not isinstance(locked_at, str) or not locked_at.strip():
        raise SamplingError("freeze_metadata.json missing valid locked_at_utc")
    try:
        parsed_ts = dt.datetime.fromisoformat(locked_at)
    except ValueError as exc:
        raise SamplingError(f"Invalid locked_at_utc timestamp {locked_at!r}") from exc
    if parsed_ts.tzinfo is None:
        raise SamplingError(f"locked_at_utc must be timezone-aware UTC: {locked_at!r}")

    meta_without_ts = {k: v for k, v in meta.items() if k != "locked_at_utc"}
    if meta_without_ts != plan.metadata_body:
        raise SamplingError(
            "freeze_metadata.json does not match reconstructed inputs, parameters, or checksums"
        )

    artifacts_meta = meta.get("artifacts")
    if not isinstance(artifacts_meta, dict) or set(artifacts_meta) != set(plan.file_bytes):
        raise SamplingError("freeze_metadata.json artifacts block is incomplete or mismatched")

    for filename, expected_bytes in plan.file_bytes.items():
        disk_path = freeze_dir / filename
        actual_bytes = disk_path.read_bytes()
        actual_sha = _sha256_bytes(actual_bytes)
        recorded = artifacts_meta[filename]
        if actual_sha != recorded.get("sha256") or len(actual_bytes) != recorded.get("size_bytes"):
            raise SamplingError(f"Checksum/size mismatch on disk for {filename!r}")
        if actual_bytes != expected_bytes:
            raise SamplingError(
                f"Reconstructed content mismatch for {filename!r} (drift detected)"
            )
        # Also parse JSON / JSONL strictly to confirm structural validity on disk.
        if filename.endswith(".jsonl"):
            lines = actual_bytes.decode("utf-8").splitlines()
            parsed_rows = [_loads_strict_json(line) for line in lines]
            if len(parsed_rows) != recorded.get("record_count"):
                raise SamplingError(f"Record count mismatch in {filename!r}")
        else:
            _loads_strict_json(actual_bytes.decode("utf-8"))

    return {
        "status": "verified",
        "freeze_dir": str(freeze_dir),
        "locked_at_utc": locked_at,
        "dataset_revision": meta["dataset"]["revision"],
        "seed": meta["seed"],
        "audit_count": len(plan.audit_records),
        "pilot_round_1_count": len(plan.pilot_round_1_records),
        "pilot_round_2_count": len(plan.pilot_round_2_records),
        "excluded_count": plan.exclusion_provenance["counts"]["excluded_ids_total"],
    }


def verify_sampling_manifests(config: SamplingConfig, output_dir: Path) -> dict[str, Any]:
    """Reconstruct inputs and verify an existing locked freeze directory without any writes."""
    plan = build_sampling_plan(config)
    return _verify_dir_against_plan(Path(output_dir), plan)


def _write_file_fsync(path: Path, data: bytes) -> None:
    with path.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())


def lock_sampling_manifests(config: SamplingConfig, output_dir: Path) -> dict[str, Any]:
    """Stage, fully validate, and atomically publish a locked sampling freeze directory.

    If ``output_dir`` already exists:
    - Succeeds idempotently without modifying files if it matches the reconstructed plan.
    - Fails closed without modifying files if it is corrupted, incomplete, or drifted.
    """
    target_dir = Path(output_dir)
    plan = build_sampling_plan(config)

    if target_dir.exists():
        result = _verify_dir_against_plan(target_dir, plan)
        return {**result, "status": "already_locked"}

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(
        tempfile.mkdtemp(prefix=f".{target_dir.name}.stage.", dir=str(target_dir.parent))
    )
    try:
        locked_at_utc = dt.datetime.now(dt.timezone.utc).isoformat()
        full_metadata = {**plan.metadata_body, "locked_at_utc": locked_at_utc}
        for filename, data in plan.file_bytes.items():
            _write_file_fsync(stage_dir / filename, data)
        _write_file_fsync(
            stage_dir / "freeze_metadata.json", _dumps_canonical_json(full_metadata)
        )

        # Complete validation of staged directory before atomic publication.
        _verify_dir_against_plan(stage_dir, plan)

        try:
            os.rename(stage_dir, target_dir)
        except OSError:
            if target_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)
                result = _verify_dir_against_plan(target_dir, plan)
                return {**result, "status": "already_locked"}
            raise
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    return {
        "status": "locked",
        "freeze_dir": str(target_dir),
        "locked_at_utc": locked_at_utc,
        "dataset_revision": plan.metadata_body["dataset"]["revision"],
        "seed": plan.metadata_body["seed"],
        "audit_count": len(plan.audit_records),
        "pilot_round_1_count": len(plan.pilot_round_1_records),
        "pilot_round_2_count": len(plan.pilot_round_2_records),
        "excluded_count": plan.exclusion_provenance["counts"]["excluded_ids_total"],
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--eda-root", type=Path, default=DEFAULT_EDA_ROOT)
    parser.add_argument("--codebook", type=Path, default=DEFAULT_CODEBOOK_PATH)
    parser.add_argument("--report-pdf", type=Path, default=DEFAULT_REPORT_PDF)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--extra-exposure-csv",
        action="append",
        type=Path,
        default=[],
        help="Optional explicit CSV with sample_id/id column to add to reviewed exposures.",
    )
    parser.add_argument("--seed", type=int, default=SAMPLING_SEED)
    parser.add_argument("--train-audit-size", type=int, default=DEFAULT_AUDIT_TARGETS["train"])
    parser.add_argument("--dev-audit-size", type=int, default=DEFAULT_AUDIT_TARGETS["dev"])
    parser.add_argument("--pilot-round-size", type=int, default=DEFAULT_PILOT_ROUND_SIZE)
    parser.add_argument("--min-per-stratum", type=int, default=DEFAULT_MIN_PER_STRATUM)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Reconstruct inputs and verify checksums/IDs in --output-dir without writing.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    config = SamplingConfig(
        data_root=args.data_root,
        eda_root=args.eda_root,
        codebook_path=args.codebook,
        report_pdf_path=args.report_pdf,
        extra_exposure_csvs=tuple(args.extra_exposure_csv),
        seed=args.seed,
        audit_targets={"train": args.train_audit_size, "dev": args.dev_audit_size},
        pilot_round_size=args.pilot_round_size,
        min_per_stratum=args.min_per_stratum,
    )
    try:
        if args.verify:
            result = verify_sampling_manifests(config, args.output_dir)
        else:
            result = lock_sampling_manifests(config, args.output_dir)
    except (SamplingError, OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(
        f"{result['status']}: audit={result['audit_count']} "
        f"pilot_r1={result['pilot_round_1_count']} pilot_r2={result['pilot_round_2_count']} "
        f"excluded={result['excluded_count']} revision={result['dataset_revision']} "
        f"seed={result['seed']} locked_at={result['locked_at_utc']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
