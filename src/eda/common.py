"""Shared utilities, schemas, text normalization, path validation, and I/O helpers for EDA."""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import importlib.metadata
import json
import math
import platform
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

# Force non-interactive backend before pyplot is imported anywhere.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.data_loader import DATASET_ID, DATASET_REVISION, SEED

# Ordered split configuration: always process train -> dev -> devtest.
SPLIT_ORDER: tuple[str, ...] = ("train", "dev", "devtest")
LABELED_SPLITS: tuple[str, ...] = ("train", "dev")
UNLABELED_SPLITS: tuple[str, ...] = ("devtest",)

EXPECTED_ROW_COUNTS: dict[str, int] = {
    "train": 10000,
    "dev": 1000,
    "devtest": 1000,
}

REQUIRED_COLUMNS_BY_SPLIT: dict[str, tuple[str, ...]] = {
    "train": ("id", "image", "question", "answer"),
    "dev": ("id", "image", "question", "answer"),
    "devtest": ("id", "image", "question"),
}

# Documented simple Unicode word regex:
# Matches contiguous Unicode alphanumeric word characters (excluding underscore)
# with optional internal apostrophes or hyphens (e.g., "don't", "well-known", "2024").
WORD_TOKEN_PATTERN: str = r"[^\W_]+(?:['\u2019-][^\W_]+)*"
WORD_TOKEN_RE: re.Pattern[str] = re.compile(WORD_TOKEN_PATTERN, re.UNICODE)

_WHITESPACE_RE: re.Pattern[str] = re.compile(r"\s+", re.UNICODE)
_CONTROL_CHAR_RE: re.Pattern[str] = re.compile(r"[\x00-\x1f\x7f]")


@dataclass(frozen=True)
class SafePathResult:
    """Result of validating an image path against the safe 'images/<filename>' contract."""

    is_valid: bool
    normalized_rel_path: str | None
    resolved_path: Path | None
    reason: str


@dataclass
class SplitData:
    """Loaded split records plus schema and file provenance metadata."""

    split: str
    parquet_relpath: str
    parquet_sha256: str
    file_size_bytes: int
    expected_rows: int
    actual_rows: int
    schema_fields: list[dict[str, str]]
    missing_required_columns: list[str]
    extra_columns: list[str]
    columns_read: list[str]
    rows: list[dict[str, Any]]


def normalize_text(value: Any) -> str:
    """Apply Unicode NFKC normalization and collapse whitespace."""
    if value is None:
        return ""
    text = value if isinstance(value, str) else str(value)
    text = unicodedata.normalize("NFKC", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def normalize_key(value: Any) -> str:
    """Normalize text and apply Unicode casefold for distinct/duplicate matching."""
    return normalize_text(value).casefold()


def normalize_id(value: Any) -> str:
    """Normalize an ID value while preserving exact digits/characters after NFKC + strip."""
    if value is None:
        return ""
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return str(int(value))
    return normalize_text(value)


def tokenize(value: Any) -> list[str]:
    """Tokenize normalized text using the documented Unicode word regex."""
    norm = normalize_text(value)
    if not norm:
        return []
    return WORD_TOKEN_RE.findall(norm)


def tokenize_casefolded(value: Any) -> list[str]:
    """Tokenize casefolded normalized text using the documented Unicode word regex."""
    norm = normalize_key(value)
    if not norm:
        return []
    return WORD_TOKEN_RE.findall(norm)


def unicode_char_length(value: Any) -> int:
    """Return Unicode code-point length of NFKC whitespace-normalized text."""
    return len(normalize_text(value))


def validate_safe_image_path(raw_path: Any, data_root: Path) -> SafePathResult:
    """Validate that a path strictly matches 'images/<single filename>' and stays in images/.

    Prevents directory traversal, nested subdirectories, backslashes, drive qualifiers,
    control characters, and filesystem symlinks escaping `<data_root>/images`.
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

    posix_parts = PurePosixPath(raw_path).parts
    if posix_parts != ("images", filename):
        return SafePathResult(False, None, None, "non_canonical_path")

    images_dir = (Path(data_root) / "images").resolve()
    candidate = (images_dir / filename).resolve()
    if candidate == images_dir or candidate.parent != images_dir or not candidate.is_relative_to(images_dir):
        return SafePathResult(False, None, None, "resolves_outside_images_dir")

    return SafePathResult(True, f"images/{filename}", candidate, "ok")


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute lowercase hexadecimal SHA256 digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def split_parquet_relpath(split: str) -> str:
    """Return portable relative path to a split's parquet file."""
    if split not in EXPECTED_ROW_COUNTS:
        raise ValueError(f"Unknown split: {split!r}")
    return f"rows/qa_mena_{split}_en.parquet"


def load_split_parquet(data_root: Path, split: str) -> SplitData:
    """Load one split parquet with strict column projection for devtest and full schema audit.

    Raw source values are preserved verbatim in `rows`, along with 0-based `row_index`.
    For `devtest`, only (`id`, `image`, `question`) are read via Arrow column projection so
    any `answer` column is never materialized.
    """
    data_root = Path(data_root)
    relpath = split_parquet_relpath(split)
    parquet_path = data_root / relpath
    if not parquet_path.is_file():
        raise FileNotFoundError(f"Missing parquet file for split '{split}': {relpath}")

    file_size = parquet_path.stat().st_size
    file_hash = sha256_file(parquet_path)

    pf = pq.ParquetFile(parquet_path)
    schema: pa.Schema = pf.schema_arrow
    schema_names = list(schema.names)
    schema_fields = [{"name": field.name, "type": str(field.type)} for field in schema]

    required_cols = REQUIRED_COLUMNS_BY_SPLIT[split]
    missing_required = [c for c in required_cols if c not in schema_names]
    extra_cols = sorted(c for c in schema_names if c not in required_cols)
    columns_to_read = [c for c in required_cols if c in schema_names]

    if columns_to_read:
        table = pq.read_table(parquet_path, columns=columns_to_read)
        actual_rows = table.num_rows
        py_cols: dict[str, list[Any]] = {
            col: table.column(col).to_pylist() for col in columns_to_read
        }
    else:
        actual_rows = pf.metadata.num_rows if pf.metadata is not None else 0
        py_cols = {}

    rows: list[dict[str, Any]] = []
    for idx in range(actual_rows):
        record: dict[str, Any] = {"row_index": idx}
        for col in required_cols:
            if col in py_cols:
                record[col] = py_cols[col][idx]
            else:
                record[col] = None
        rows.append(record)

    return SplitData(
        split=split,
        parquet_relpath=relpath,
        parquet_sha256=file_hash,
        file_size_bytes=file_size,
        expected_rows=EXPECTED_ROW_COUNTS[split],
        actual_rows=actual_rows,
        schema_fields=schema_fields,
        missing_required_columns=missing_required,
        extra_columns=extra_cols,
        columns_read=columns_to_read,
        rows=rows,
    )


def load_all_splits(data_root: Path, splits: Sequence[str] = SPLIT_ORDER) -> dict[str, SplitData]:
    """Load splits strictly in canonical order (train -> dev -> devtest)."""
    loaded: dict[str, SplitData] = {}
    for split in splits:
        loaded[split] = load_split_parquet(data_root, split)
    return loaded


def split_tables_dir(output_root: Path, split: str) -> Path:
    """Return output tables directory for a given split."""
    group = "devtest" if split == "devtest" else "labeled"
    return Path(output_root) / group / "tables"


def split_figures_dir(output_root: Path, split: str) -> Path:
    """Return output figures directory for a given split."""
    group = "devtest" if split == "devtest" else "labeled"
    return Path(output_root) / group / "figures"


def comparison_tables_dir(output_root: Path) -> Path:
    """Return cross-split comparison tables directory."""
    return Path(output_root) / "comparison" / "tables"


def comparison_figures_dir(output_root: Path) -> Path:
    """Return cross-split comparison figures directory."""
    return Path(output_root) / "comparison" / "figures"


def annotations_dir(output_root: Path) -> Path:
    """Return labeled annotations directory."""
    return Path(output_root) / "labeled" / "annotations"


def portable_relpath(path: Path, base: Path) -> str:
    """Return a portable POSIX relative path without leaking machine-specific prefixes."""
    try:
        return Path(path).resolve().relative_to(Path(base).resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()


def to_json_safe(value: Any) -> Any:
    """Recursively convert values into strict JSON-serializable Python primitives."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            return None
        return fval
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return [to_json_safe(v) for v in value.tolist()]
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, Mapping):
        return {str(k): to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json_safe(v) for v in value]
    if isinstance(value, set):
        return [to_json_safe(v) for v in sorted(value, key=lambda x: str(x))]
    return str(value)


def write_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Iterable[Mapping[str, Any]],
) -> Path:
    """Write a UTF-8 CSV with parent creation and guaranteed header even on empty rows."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=list(fieldnames),
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            clean_row: dict[str, Any] = {}
            for key in fieldnames:
                val = row.get(key, "")
                if val is None:
                    clean_row[key] = ""
                elif isinstance(val, (float, np.floating)):
                    fval = float(val)
                    clean_row[key] = "" if not math.isfinite(fval) else fval
                elif isinstance(val, (np.integer,)):
                    clean_row[key] = int(val)
                elif isinstance(val, (np.bool_,)):
                    clean_row[key] = bool(val)
                else:
                    clean_row[key] = val
            writer.writerow(clean_row)
    return target


def write_json(path: Path, payload: Any) -> Path:
    """Write strict, deterministic UTF-8 JSON with parent directory creation."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    safe_payload = to_json_safe(payload)
    text = json.dumps(safe_payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
    target.write_text(text + "\n", encoding="utf-8")
    return target


def save_figure(fig: plt.Figure, base_path: Path, dpi: int = 300) -> dict[str, Path]:
    """Save a matplotlib figure as both PDF and PNG at 300 dpi, then close it."""
    target = Path(base_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = target.with_suffix(".pdf")
    png_path = target.with_suffix(".png")
    try:
        fig.savefig(pdf_path, dpi=dpi, bbox_inches="tight")
        fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    finally:
        plt.close(fig)
    return {"pdf": pdf_path, "png": png_path}


def compute_numeric_summary(values: Sequence[float | int]) -> dict[str, float | int | None]:
    """Compute count, min, max, mean, median, population SD (ddof=0), and P5/P25/P75/P95/P99."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
            "pop_sd": None,
            "p5": None,
            "p25": None,
            "p75": None,
            "p95": None,
            "p99": None,
        }
    p5, p25, p50, p75, p95, p99 = np.percentile(arr, [5, 25, 50, 75, 95, 99])
    return {
        "count": n,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "median": float(p50),
        "pop_sd": float(np.std(arr, ddof=0)),
        "p5": float(p5),
        "p25": float(p25),
        "p75": float(p75),
        "p95": float(p95),
        "p99": float(p99),
    }


def safe_ratio(numerator: int | float, denominator: int | float) -> float | None:
    """Compute numerator / denominator, returning None if denominator is zero."""
    if not denominator:
        return None
    return float(numerator) / float(denominator)


def percentage_point_diff(prop_a: float | None, prop_b: float | None) -> float | None:
    """Compute (prop_a - prop_b) * 100 in percentage points."""
    if prop_a is None or prop_b is None:
        return None
    return (float(prop_a) - float(prop_b)) * 100.0


def _pkg_version(dist_name: str) -> str:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def collect_environment_versions() -> dict[str, str]:
    """Collect runtime and dependency versions for provenance."""
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "pyarrow": _pkg_version("pyarrow"),
        "numpy": _pkg_version("numpy"),
        "scipy": _pkg_version("scipy"),
        "matplotlib": _pkg_version("matplotlib"),
        "pillow": _pkg_version("Pillow"),
    }


def build_provenance(
    workflow: str,
    splits_data: Mapping[str, SplitData],
    methodology: Mapping[str, Any] | None = None,
    outputs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build portable provenance JSON payload with dataset release, parquet SHA256, schema, versions, and seed."""
    parquet_info: dict[str, Any] = {}
    for split, sd in splits_data.items():
        parquet_info[split] = {
            "relpath": sd.parquet_relpath,
            "sha256": sd.parquet_sha256,
            "file_size_bytes": sd.file_size_bytes,
            "expected_rows": sd.expected_rows,
            "actual_rows": sd.actual_rows,
            "row_count_matches_expected": sd.actual_rows == sd.expected_rows,
            "schema": sd.schema_fields,
            "columns_read": sd.columns_read,
            "missing_required_columns": sd.missing_required_columns,
            "extra_columns": sd.extra_columns,
        }

    return to_json_safe(
        {
            "workflow": workflow,
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "dataset": {
                "id": DATASET_ID,
                "revision": DATASET_REVISION,
            },
            "seed": SEED,
            "split_load_order": list(splits_data.keys()),
            "expected_row_counts": dict(EXPECTED_ROW_COUNTS),
            "parquets": parquet_info,
            "versions": collect_environment_versions(),
            "methodology": dict(methodology or {}),
            "outputs": dict(outputs or {}),
        }
    )
