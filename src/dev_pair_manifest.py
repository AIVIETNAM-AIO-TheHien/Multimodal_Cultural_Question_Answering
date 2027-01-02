"""Dev-only paired pipeline configuration, data verification, projection, and manifests.

Workflow: ONLY smoke (20) then automatically full-dev (1000) for each fixed model
(no 200-item screening stage). Smoke and full-dev share the same nested ordered Dev
ID list and manifest hash so full-dev reuses the 20 successful smoke checkpoints and
performs only 980 new calls.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import pyarrow as pa
import pyarrow.parquet as pq

from .artifacts import atomic_json
from .data_loader import (
    DATASET_ID,
    DATASET_REVISION,
    MAX_PIXELS,
    PROMPT,
    SEED,
    TRACK,
)
from .evaluation import OFFICIAL_REVISION

DEV_PAIR_SCHEMA_VERSION = "dev_pair_manifest_v1"
DEV_PAIR_SPLIT = "dev"
DEV_PAIR_GPU = "L4"
DEV_PAIR_COMPUTE_DTYPE = "bf16"
DEV_PAIR_PRECISION = "nf4"
DEV_PAIR_MAX_NEW_TOKENS = 128
DEV_PAIR_SAMPLING = "greedy"
DEV_PAIR_SEED = SEED
DEV_PAIR_STAGES: dict[str, int] = {
    "smoke": 20,
    "full-dev": 1000,
}

DEV_PARQUET_SHA256 = "767f7e732d9174e236fd8f978db8033615b92c8326ec5c05d7c42c212ea00f43"
DEV_IDS_LF_SHA256 = "29c173f540fb770d5d085411651333c0000bd5a1325ee08abc78364233d2d92a"
DEV_ROW_COUNT = 1000

EXPECTED_BERTSCORE_HUB_MODEL = "jhu-clsp/mmBERT-base"
EXPECTED_BERTSCORE_HUB_REVISION = "c5955035435e2bf121cde7f3c8863ef52ff35d82"
EXPECTED_NEON_MODEL = "gemini-4-neon-high"
EXPECTED_NEON_PROTOCOL_FINGERPRINT = (
    "106c3938f38712aaf79fffa2ca683321bf4c04c10776bf9dfffe761702ae150c"
)

ALLOWED_INFERENCE_KEYS: frozenset[str] = frozenset({"id", "image", "question"})
FORBIDDEN_SPLIT_TOKENS: tuple[str, ...] = ("devtest", "train")
REQUIRED_MODEL_SOURCES: dict[str, str] = {
    "Qwen/Qwen3-VL-4B-Instruct": "configs/t4.yaml",
    "Qwen/Qwen3-VL-8B-Instruct": "configs/t4.yaml",
}
EXPECTED_MODEL_ORDER: tuple[str, ...] = (
    "Qwen/Qwen3-VL-4B-Instruct",
    "Qwen/Qwen3-VL-8B-Instruct",
)

EXPECTED_PROMPT_SHA256 = (
    "20f0848494c73dfed871c89aff360da94d1d60136824254b51065281e8354c0e"
)
PROMPT_SHA256 = hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()
if PROMPT_SHA256 != EXPECTED_PROMPT_SHA256:
    raise RuntimeError(
        f"src.data_loader.PROMPT SHA-256 drifted: actual={PROMPT_SHA256}, expected={EXPECTED_PROMPT_SHA256}"
    )
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEV_PAIR_CONFIG = REPO_ROOT / "configs" / "dev_pair_l4.yaml"

EXPECTED_DEV_PAIR_CONFIG_SHA256 = (
    "757a112a53c95ee62c83cb00d04a327052f4a3bed62324106c288692e447f24a"
)

PINNED_DEV_PAIR_MODELS: tuple[dict[str, Any], ...] = (
    {
        "id": "Qwen/Qwen3-VL-4B-Instruct",
        "slug": "Qwen3-VL-4B-Instruct",
        "source_config": "configs/t4.yaml",
        "revision": "ebb281ec70b05090aa6165b016eac8ec08e71b17",
        "family": "qwen",
        "parameter_billions": 4.438,
        "precision": "nf4",
        "dtype": "bf16",
        "gpu": "L4",
    },
    {
        "id": "Qwen/Qwen3-VL-8B-Instruct",
        "slug": "Qwen3-VL-8B-Instruct",
        "source_config": "configs/t4.yaml",
        "revision": "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
        "family": "qwen",
        "parameter_billions": 8.767,
        "precision": "nf4",
        "dtype": "bf16",
        "gpu": "L4",
    },
)

LOCKED_SOURCE_FILES: tuple[str, ...] = (
    "src/artifacts.py",
    "src/data_loader.py",
    "src/evaluation.py",
    "src/model_loader.py",
    "src/worker_output.py",
    "src/dev_pair_manifest.py",
    "src/dev_pair_worker.py",
    "src/dev_pair_runner.py",
)

DEV_PAIR_DECODING: dict[str, Any] = {
    "sampling": DEV_PAIR_SAMPLING,
    "do_sample": False,
    "num_beams": 1,
    "repetition_penalty": 1.0,
    "max_new_tokens": DEV_PAIR_MAX_NEW_TOKENS,
    "seed": DEV_PAIR_SEED,
    "max_pixels": MAX_PIXELS,
    "gpu": DEV_PAIR_GPU,
    "compute_dtype": DEV_PAIR_COMPUTE_DTYPE,
    "precision": DEV_PAIR_PRECISION,
}

_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_L4_GPU_RE = re.compile(r"\bL4\b", re.IGNORECASE)


class DevPairError(Exception):
    """Base error for Dev-only paired pipeline violations."""


class SplitBoundaryError(DevPairError):
    """Raised when Devtest, Train, screening, or any disallowed stage/split is requested."""


class DataIntegrityError(DevPairError):
    """Raised when Dev parquet schema, hashes, or IDs fail verification."""


class ManifestDriftError(DevPairError):
    """Raised when persisted manifest, config, prompt, or model pins drift."""


class LeakageError(DevPairError):
    """Raised when reference answers, labels, or other predictions cross inference boundaries."""


def canonical_json(value: Any) -> str:
    """Serialize an object deterministically as strict UTF-8 JSON without NaN/Infinity."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_source_code_sha256(repo_root: Path = REPO_ROOT) -> str:
    """Compute portable LF-normalized SHA-256 lock across all core inference/pipeline sources."""
    root = Path(repo_root)
    digests: dict[str, str] = {}
    for rel in LOCKED_SOURCE_FILES:
        file_path = root / rel
        if not file_path.is_file():
            raise ManifestDriftError(f"Missing locked source file for code hash: {file_path}")
        raw_text = file_path.read_bytes().decode("utf-8")
        normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
        digests[rel] = sha256_text(normalized)
    return sha256_text(canonical_json(digests))


def assert_l4_gpu_name(gpu_name: str) -> str:
    if not isinstance(gpu_name, str) or not _L4_GPU_RE.search(gpu_name):
        raise ManifestDriftError(
            f"Dev-pair pipeline requires an L4 GPU; observed device {gpu_name!r}"
        )
    return gpu_name.strip()


def split_physical_jsonl_lines(path: Path) -> list[tuple[int, str]]:
    """Split JSONL on physical LF/CRLF only so U+2028/U+2029 inside JSON strings stay intact."""
    raw = Path(path).read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    lines: list[tuple[int, str]] = []
    for line_no, chunk in enumerate(raw.split(b"\n"), start=1):
        if chunk.endswith(b"\r"):
            chunk = chunk[:-1]
        text = chunk.decode("utf-8")
        if text.strip():
            lines.append((line_no, text))
    return lines


def sha256_ids_lf(ids: Sequence[str]) -> str:
    """SHA-256 of concatenating each string ID followed by LF in exact order."""
    buf = bytearray()
    for item in ids:
        if not isinstance(item, str) or not item or item != item.strip():
            raise DataIntegrityError("Every sample ID must be a nonblank trimmed string")
        if "\n" in item or "\r" in item:
            raise DataIntegrityError("Sample IDs must not contain newline characters")
        buf.extend(item.encode("utf-8"))
        buf.append(0x0A)
    return hashlib.sha256(bytes(buf)).hexdigest()


def strict_json_loads(text: str) -> Any:
    """Parse JSON strictly, rejecting duplicate object keys and NaN/Infinity."""

    def _reject_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for key, val in pairs:
            if key in obj:
                raise ValueError(f"Duplicate JSON key: {key!r}")
            obj[key] = val
        return obj

    def _reject_nonfinite(raw: str) -> float:
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError(f"Non-finite JSON number: {raw!r}")
        return value

    return json.loads(
        text,
        object_pairs_hook=_reject_dup_pairs,
        parse_constant=_reject_nonfinite,
        parse_float=_reject_nonfinite,
    )


def model_slug(model_id: str) -> str:
    return _SLUG_RE.sub("_", model_id.rsplit("/", 1)[-1])


def assert_dev_only_split(split: str) -> str:
    if not isinstance(split, str) or split.strip().lower() != DEV_PAIR_SPLIT:
        raise SplitBoundaryError(
            f"Dev-only pipeline rejects split {split!r}; Devtest and Train are prohibited."
        )
    return DEV_PAIR_SPLIT


def assert_dev_only_stage(stage: str) -> tuple[str, int]:
    if not isinstance(stage, str) or stage not in DEV_PAIR_STAGES:
        raise SplitBoundaryError(
            f"Unsupported stage {stage!r}. Allowed Dev-only stages are ONLY {sorted(DEV_PAIR_STAGES)} "
            "(no screening, devtest, or train)."
        )
    return stage, DEV_PAIR_STAGES[stage]


def _assert_path_is_dev_only(path: Path) -> None:
    name_lower = path.name.lower()
    for token in FORBIDDEN_SPLIT_TOKENS:
        if re.search(rf"(^|[^a-z0-9]){re.escape(token)}([^a-z0-9]|$)", name_lower):
            raise SplitBoundaryError(
                f"Refusing non-Dev parquet filename {path.name!r} (matched forbidden split {token!r})."
            )


def resolve_dev_layout(data_root: Path, parquet_override: Path | None = None) -> tuple[Path, Path]:
    """Resolve Dev parquet and media root for either repo or Colab/HF data layouts.

    Supported layouts:
    1. Repo layout:  <data_root>/rows/qa_mena_dev_en.parquet + <data_root>/images/
    2. Colab layout: <data_root>/qa/mena/dev_en.parquet       + <data_root>/images/
    """
    root = Path(data_root)
    if parquet_override is not None:
        parquet = Path(parquet_override)
        _assert_path_is_dev_only(parquet)
        if not parquet.is_file():
            raise FileNotFoundError(f"Dev parquet not found: {parquet}")
        return parquet, root

    repo_candidate = root / "rows" / "qa_mena_dev_en.parquet"
    colab_candidate = root / "qa" / "mena" / "dev_en.parquet"
    candidates = [path for path in (repo_candidate, colab_candidate) if path.is_file()]
    if not candidates:
        raise FileNotFoundError(
            f"No Dev parquet found under {root}. Expected either "
            f"{repo_candidate} (repo layout) or {colab_candidate} (Colab layout)."
        )
    parquet = candidates[0]
    _assert_path_is_dev_only(parquet)
    return parquet, root


def _is_string_type(field_type: pa.DataType) -> bool:
    return bool(pa.types.is_string(field_type) or pa.types.is_large_string(field_type))


def verify_dev_parquet(
    parquet_path: Path,
    *,
    expected_parquet_sha256: str | None = DEV_PARQUET_SHA256,
    expected_ids_lf_sha256: str | None = DEV_IDS_LF_SHA256,
    expected_row_count: int | None = DEV_ROW_COUNT,
) -> dict[str, Any]:
    """Verify Dev parquet schema, file SHA-256, unique string IDs, and LF-concatenated ID SHA-256."""
    parquet = Path(parquet_path)
    _assert_path_is_dev_only(parquet)
    if not parquet.is_file():
        raise FileNotFoundError(f"Dev parquet does not exist: {parquet}")

    actual_file_sha256 = sha256_file(parquet)
    if expected_parquet_sha256 is not None and actual_file_sha256 != expected_parquet_sha256:
        raise DataIntegrityError(
            f"Dev parquet SHA-256 mismatch for {parquet.name}: "
            f"actual={actual_file_sha256}, expected={expected_parquet_sha256}"
        )

    schema = pq.read_schema(parquet)
    required_cols = ("id", "image", "question", "answer")
    missing_cols = [col for col in required_cols if col not in schema.names]
    if missing_cols:
        raise DataIntegrityError(
            f"Dev parquet {parquet.name} missing required columns: {missing_cols}"
        )
    for col in required_cols:
        field = schema.field(col)
        if not _is_string_type(field.type):
            raise DataIntegrityError(
                f"Dev parquet column {col!r} must be string, got {field.type}"
            )

    table = pq.read_table(parquet, columns=list(required_cols))
    row_count = len(table)
    if expected_row_count is not None and row_count != expected_row_count:
        raise DataIntegrityError(
            f"Dev parquet {parquet.name} row count mismatch: actual={row_count}, expected={expected_row_count}"
        )
    if row_count == 0:
        raise DataIntegrityError(f"Dev parquet {parquet.name} contains zero rows")

    ids = table["id"].to_pylist()
    seen: set[str] = set()
    for sample_id in ids:
        if not isinstance(sample_id, str) or not sample_id.strip() or sample_id != sample_id.strip():
            raise DataIntegrityError("Dev parquet contains invalid or blank sample ID")
        if sample_id in seen:
            raise DataIntegrityError("Dev parquet contains duplicate sample IDs")
        seen.add(sample_id)

    answers = table["answer"].to_pylist()
    if any(not isinstance(ans, str) or not ans.strip() for ans in answers):
        raise DataIntegrityError("Dev parquet contains empty or non-string English reference answer")

    actual_ids_sha256 = sha256_ids_lf(ids)
    if expected_ids_lf_sha256 is not None and actual_ids_sha256 != expected_ids_lf_sha256:
        raise DataIntegrityError(
            f"Dev parquet IDs (LF-concatenated) SHA-256 mismatch: "
            f"actual={actual_ids_sha256}, expected={expected_ids_lf_sha256}"
        )

    return {
        "parquet_name": parquet.name,
        "parquet_sha256": actual_file_sha256,
        "parquet_ids_lf_sha256": actual_ids_sha256,
        "row_count": row_count,
        "schema_columns": list(schema.names),
    }


def validate_inference_samples_no_leakage(samples: Sequence[Mapping[str, Any]]) -> None:
    """Fail closed if any sample contains answers, labels, other predictions, or invalid fields."""
    seen: set[str] = set()
    for idx, sample in enumerate(samples):
        if not isinstance(sample, Mapping):
            raise LeakageError(f"Inference sample at index {idx} is not a mapping")
        keys = set(sample.keys())
        if keys != ALLOWED_INFERENCE_KEYS:
            extra = sorted(keys - ALLOWED_INFERENCE_KEYS)
            missing = sorted(ALLOWED_INFERENCE_KEYS - keys)
            raise LeakageError(
                f"Inference sample boundary violation at index {idx}: "
                f"extra_keys={extra}, missing_keys={missing}"
            )
        for key in ("id", "image", "question"):
            val = sample[key]
            if not isinstance(val, str) or not val.strip():
                raise LeakageError(f"Inference sample at index {idx} has blank/non-string {key!r}")
        sample_id = sample["id"]
        if sample_id != sample_id.strip():
            raise LeakageError(f"Inference sample at index {idx} has untrimmed ID")
        if sample_id in seen:
            raise LeakageError(f"Duplicate sample ID in inference projection at index {idx}")
        seen.add(sample_id)
        rel_path = Path(sample["image"])
        if len(rel_path.parts) != 2 or rel_path.parts[0] != "images" or rel_path.name in {".", ".."}:
            raise DataIntegrityError(f"Unexpected relative media path at index {idx}")


def project_inference_rows(
    parquet_path: Path,
    media_root: Path,
    *,
    check_media: bool = True,
    expected_parquet_sha256: str | None = DEV_PARQUET_SHA256,
    expected_ids_lf_sha256: str | None = DEV_IDS_LF_SHA256,
    expected_row_count: int | None = DEV_ROW_COUNT,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Verify Dev parquet and project strictly input-only (id, image, question) records."""
    info = verify_dev_parquet(
        parquet_path,
        expected_parquet_sha256=expected_parquet_sha256,
        expected_ids_lf_sha256=expected_ids_lf_sha256,
        expected_row_count=expected_row_count,
    )
    table = pq.read_table(parquet_path, columns=["id", "image", "question"])
    projected = [
        {
            "id": row["id"],
            "image": row["image"],
            "question": row["question"],
        }
        for row in table.to_pylist()
    ]
    validate_inference_samples_no_leakage(projected)
    if check_media:
        root = Path(media_root)
        missing_media = 0
        for row in projected:
            if not (root / row["image"]).is_file():
                missing_media += 1
        if missing_media:
            raise FileNotFoundError(
                f"Missing {missing_media} image file(s) under media root {root}"
            )
    return projected, info


def order_dev_samples(rows: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    """Return the exact deterministic baseline Dev order (sort by id, shuffle seed 42)."""
    validate_inference_samples_no_leakage(rows)
    ordered = sorted(
        ({"id": r["id"], "image": r["image"], "question": r["question"]} for r in rows),
        key=lambda item: item["id"],
    )
    random.Random(DEV_PAIR_SEED).shuffle(ordered)
    return ordered


def select_dev_stage(
    rows: Sequence[Mapping[str, str]],
    stage: str,
    *,
    stage_size_override: int | None = None,
) -> list[dict[str, str]]:
    """Select nested deterministic Dev subset: smoke=20 or full-dev=1000 (no screening)."""
    _, default_size = assert_dev_only_stage(stage)
    target_size = default_size if stage_size_override is None else stage_size_override
    if not isinstance(target_size, int) or isinstance(target_size, bool) or target_size <= 0:
        raise ValueError(f"Invalid target stage size: {target_size!r}")
    ordered = order_dev_samples(rows)
    if len(ordered) < target_size:
        raise DataIntegrityError(
            f"Stage {stage!r} requires {target_size} rows, but only {len(ordered)} are available"
        )
    return ordered[:target_size]


def _load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    if not path.is_file():
        raise FileNotFoundError(f"Config YAML not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Config YAML must be a mapping: {path}")
    return data


def _find_exact_model_pin(yaml_data: Mapping[str, Any], model_id: str, source_rel: str) -> dict[str, Any]:
    models = yaml_data.get("models")
    if not isinstance(models, list):
        raise ManifestDriftError(f"Source YAML {source_rel} lacks a 'models' list")
    matches = [m for m in models if isinstance(m, dict) and m.get("id") == model_id]
    if len(matches) != 1:
        raise ManifestDriftError(
            f"Expected exactly 1 entry for {model_id!r} in {source_rel}, found {len(matches)}"
        )
    return copy.deepcopy(matches[0])


def load_dev_pair_config(
    config_path: Path = DEFAULT_DEV_PAIR_CONFIG,
    *,
    repo_root: Path = REPO_ROOT,
) -> tuple[dict[str, Any], str]:
    """Load configs/dev_pair_l4.yaml and cross-verify model pins against configs/t4.yaml."""
    cfg = _load_yaml(Path(config_path))
    assert_dev_only_split(cfg.get("split", ""))
    if cfg.get("gpu") != DEV_PAIR_GPU:
        raise ManifestDriftError(f"Expected gpu={DEV_PAIR_GPU!r}, got {cfg.get('gpu')!r}")
    if cfg.get("compute_dtype") != DEV_PAIR_COMPUTE_DTYPE:
        raise ManifestDriftError(
            f"Expected compute_dtype={DEV_PAIR_COMPUTE_DTYPE!r}, got {cfg.get('compute_dtype')!r}"
        )
    if cfg.get("precision") != DEV_PAIR_PRECISION:
        raise ManifestDriftError(
            f"Expected precision={DEV_PAIR_PRECISION!r}, got {cfg.get('precision')!r}"
        )
    if cfg.get("max_new_tokens") != DEV_PAIR_MAX_NEW_TOKENS:
        raise ManifestDriftError(
            f"Expected max_new_tokens={DEV_PAIR_MAX_NEW_TOKENS}, got {cfg.get('max_new_tokens')!r}"
        )
    if cfg.get("seed") != DEV_PAIR_SEED:
        raise ManifestDriftError(f"Expected seed={DEV_PAIR_SEED}, got {cfg.get('seed')!r}")
    if cfg.get("sampling") != DEV_PAIR_SAMPLING:
        raise ManifestDriftError(
            f"Expected sampling={DEV_PAIR_SAMPLING!r}, got {cfg.get('sampling')!r}"
        )
    if cfg.get("prompt_sha256") != EXPECTED_PROMPT_SHA256:
        raise ManifestDriftError(
            f"Expected prompt_sha256={EXPECTED_PROMPT_SHA256!r}, got {cfg.get('prompt_sha256')!r}"
        )

    stages = cfg.get("stages")
    if stages != DEV_PAIR_STAGES:
        raise ManifestDriftError(f"Expected stages={DEV_PAIR_STAGES} (no screening), got {stages!r}")

    dataset_cfg = cfg.get("dataset")
    if not isinstance(dataset_cfg, dict):
        raise ManifestDriftError("Missing dataset block in dev_pair config")
    if dataset_cfg.get("id") != DATASET_ID or dataset_cfg.get("revision") != DATASET_REVISION:
        raise ManifestDriftError("Dataset ID/revision drift in dev_pair config")
    if dataset_cfg.get("dev_parquet_sha256") != DEV_PARQUET_SHA256:
        raise ManifestDriftError("dev_parquet_sha256 drift in dev_pair config")
    if dataset_cfg.get("dev_ids_lf_sha256") != DEV_IDS_LF_SHA256:
        raise ManifestDriftError("dev_ids_lf_sha256 drift in dev_pair config")
    if dataset_cfg.get("dev_row_count") != DEV_ROW_COUNT:
        raise ManifestDriftError("dev_row_count drift in dev_pair config")

    scorer_cfg = cfg.get("scorer")
    if not isinstance(scorer_cfg, dict):
        raise ManifestDriftError("Missing scorer block in dev_pair config")
    if scorer_cfg.get("official_revision") != OFFICIAL_REVISION:
        raise ManifestDriftError("official_revision drift in dev_pair config")
    if scorer_cfg.get("hub_model") != EXPECTED_BERTSCORE_HUB_MODEL:
        raise ManifestDriftError("hub_model drift in dev_pair config")
    if scorer_cfg.get("hub_revision") != EXPECTED_BERTSCORE_HUB_REVISION:
        raise ManifestDriftError("hub_revision drift in dev_pair config")

    neon_cfg = cfg.get("neon")
    if not isinstance(neon_cfg, dict):
        raise ManifestDriftError("Missing neon block in dev_pair config")
    if neon_cfg.get("model") != EXPECTED_NEON_MODEL:
        raise ManifestDriftError("neon.model drift in dev_pair config")
    if neon_cfg.get("protocol_fingerprint") != EXPECTED_NEON_PROTOCOL_FINGERPRINT:
        raise ManifestDriftError("neon.protocol_fingerprint drift in dev_pair config")

    models = cfg.get("models")
    if not isinstance(models, list) or len(models) != len(EXPECTED_MODEL_ORDER):
        raise ManifestDriftError(
            f"Expected exactly {len(EXPECTED_MODEL_ORDER)} pinned models, got {len(models) if isinstance(models, list) else type(models).__name__}"
        )

    actual_order = tuple(m.get("id") for m in models if isinstance(m, dict))
    if actual_order != EXPECTED_MODEL_ORDER:
        raise ManifestDriftError(
            f"Model list/order drift: actual={actual_order}, expected={EXPECTED_MODEL_ORDER}"
        )

    root = Path(repo_root)
    source_cache: dict[str, dict[str, Any]] = {}
    resolved_models: list[dict[str, Any]] = []
    for entry in models:
        model_id = entry["id"]
        expected_source = REQUIRED_MODEL_SOURCES[model_id]
        if entry.get("source_config") != expected_source:
            raise ManifestDriftError(
                f"{model_id}: source_config must be {expected_source!r}, got {entry.get('source_config')!r}"
            )
        if expected_source not in source_cache:
            source_cache[expected_source] = _load_yaml(root / expected_source)
        upstream = _find_exact_model_pin(source_cache[expected_source], model_id, expected_source)
        for pinned_field in ("revision", "family", "parameter_billions", "precision"):
            if entry.get(pinned_field) != upstream.get(pinned_field):
                raise ManifestDriftError(
                    f"{model_id}: field {pinned_field!r} drifted from {expected_source} "
                    f"(config={entry.get(pinned_field)!r}, upstream={upstream.get(pinned_field)!r})"
                )
        if entry.get("precision") != DEV_PAIR_PRECISION:
            raise ManifestDriftError(f"{model_id}: precision must be 'nf4'")
        if entry.get("dtype") != DEV_PAIR_COMPUTE_DTYPE:
            raise ManifestDriftError(f"{model_id}: dtype must be 'bf16'")
        if entry.get("gpu") != DEV_PAIR_GPU:
            raise ManifestDriftError(f"{model_id}: gpu must be 'L4'")
        resolved_models.append(
            {
                "id": model_id,
                "slug": entry.get("slug") or model_slug(model_id),
                "source_config": expected_source,
                "revision": upstream["revision"],
                "family": upstream["family"],
                "parameter_billions": upstream["parameter_billions"],
                "precision": DEV_PAIR_PRECISION,
                "dtype": DEV_PAIR_COMPUTE_DTYPE,
                "gpu": DEV_PAIR_GPU,
            }
        )

    normalized = copy.deepcopy(cfg)
    normalized["models"] = resolved_models
    config_sha256 = sha256_text(canonical_json(normalized))
    if config_sha256 != EXPECTED_DEV_PAIR_CONFIG_SHA256:
        raise ManifestDriftError(
            f"Normalized dev_pair config SHA-256 drifted: "
            f"actual={config_sha256}, expected={EXPECTED_DEV_PAIR_CONFIG_SHA256}"
        )
    if tuple(resolved_models) != PINNED_DEV_PAIR_MODELS:
        raise ManifestDriftError("Resolved model pins drifted from PINNED_DEV_PAIR_MODELS")
    return normalized, config_sha256


def compute_expected_pair_and_model_manifests(
    *,
    full_ordered_ids: Sequence[str],
    parquet_info: Mapping[str, Any],
    smoke_count: int = DEV_PAIR_STAGES["smoke"],
    repo_root: Path = REPO_ROOT,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Recompute deterministic pair and per-model manifests without requiring PyYAML."""
    source_sha = compute_source_code_sha256(repo_root)
    pair_manifest = build_pair_manifest(
        config={"models": copy.deepcopy(list(PINNED_DEV_PAIR_MODELS))},
        config_sha256=EXPECTED_DEV_PAIR_CONFIG_SHA256,
        full_ordered_ids=full_ordered_ids,
        parquet_info=parquet_info,
        smoke_count=smoke_count,
        source_code_sha256=source_sha,
        repo_root=repo_root,
    )
    model_manifests = {
        spec["id"]: build_model_manifest(pair_manifest, spec)
        for spec in PINNED_DEV_PAIR_MODELS
    }
    return pair_manifest, model_manifests


def build_pair_manifest(
    *,
    config: Mapping[str, Any],
    config_sha256: str,
    full_ordered_ids: Sequence[str],
    parquet_info: Mapping[str, Any],
    smoke_count: int = DEV_PAIR_STAGES["smoke"],
    source_code_sha256: str | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Build deterministic Dev-pair manifest shared across smoke (20) and full-dev (1000).

    Because smoke uses full_ordered_ids[:smoke_count] and full-dev uses all
    full_ordered_ids under the exact same manifest_sha256, full-dev seamlessly
    reuses the 20 successful smoke checkpoints and runs only the remaining 980 IDs.
    """
    ordered_list = list(full_ordered_ids)
    if smoke_count <= 0 or smoke_count > len(ordered_list):
        raise DataIntegrityError(
            f"Invalid smoke_count={smoke_count} for {len(ordered_list)} ordered Dev IDs"
        )
    resolved_source_sha = (
        source_code_sha256
        if source_code_sha256 is not None
        else compute_source_code_sha256(repo_root)
    )
    smoke_ids = ordered_list[:smoke_count]
    body: dict[str, Any] = {
        "schema_version": DEV_PAIR_SCHEMA_VERSION,
        "split": DEV_PAIR_SPLIT,
        "track": TRACK,
        "workflow": "smoke_then_full_dev",
        "smoke_count": smoke_count,
        "full_count": len(ordered_list),
        "smoke_ids_sha256": sha256_ids_lf(smoke_ids),
        "ordered_ids": ordered_list,
        "ordered_ids_sha256": sha256_ids_lf(ordered_list),
        "parquet_sha256": parquet_info["parquet_sha256"],
        "parquet_ids_lf_sha256": parquet_info["parquet_ids_lf_sha256"],
        "parquet_row_count": parquet_info["row_count"],
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "prompt": PROMPT,
        "prompt_sha256": PROMPT_SHA256,
        "max_new_tokens": DEV_PAIR_MAX_NEW_TOKENS,
        "max_pixels": MAX_PIXELS,
        "seed": DEV_PAIR_SEED,
        "sampling": DEV_PAIR_SAMPLING,
        "gpu": DEV_PAIR_GPU,
        "compute_dtype": DEV_PAIR_COMPUTE_DTYPE,
        "precision": DEV_PAIR_PRECISION,
        "decoding": copy.deepcopy(DEV_PAIR_DECODING),
        "config_sha256": config_sha256,
        "source_code_sha256": resolved_source_sha,
        "official_scorer_revision": OFFICIAL_REVISION,
        "models": copy.deepcopy(list(config["models"])),
    }
    manifest_sha256 = sha256_text(canonical_json(body))
    return {**body, "manifest_sha256": manifest_sha256}


def build_model_manifest(pair_manifest: Mapping[str, Any], spec: Mapping[str, Any]) -> dict[str, Any]:
    """Build deterministic per-model manifest bound to the pair manifest."""
    verify_manifest_integrity(pair_manifest)
    body = {
        "schema_version": "dev_pair_model_manifest_v1",
        "pair_manifest_sha256": pair_manifest["manifest_sha256"],
        "split": DEV_PAIR_SPLIT,
        "track": TRACK,
        "workflow": pair_manifest["workflow"],
        "smoke_count": pair_manifest["smoke_count"],
        "full_count": pair_manifest["full_count"],
        "smoke_ids_sha256": pair_manifest["smoke_ids_sha256"],
        "ordered_ids_sha256": pair_manifest["ordered_ids_sha256"],
        "parquet_sha256": pair_manifest["parquet_sha256"],
        "parquet_ids_lf_sha256": pair_manifest["parquet_ids_lf_sha256"],
        "prompt_sha256": pair_manifest["prompt_sha256"],
        "config_sha256": pair_manifest["config_sha256"],
        "source_code_sha256": pair_manifest["source_code_sha256"],
        "decoding": copy.deepcopy(pair_manifest["decoding"]),
        "max_new_tokens": pair_manifest["max_new_tokens"],
        "max_pixels": pair_manifest["max_pixels"],
        "seed": pair_manifest["seed"],
        "sampling": pair_manifest["sampling"],
        "model": copy.deepcopy(dict(spec)),
    }
    return {**body, "model_manifest_sha256": sha256_text(canonical_json(body))}


def verify_manifest_integrity(manifest: Mapping[str, Any]) -> None:
    """Verify internal consistency and self-hash of a pair manifest dictionary."""
    if not isinstance(manifest, Mapping):
        raise ManifestDriftError("Manifest must be a JSON object")
    if manifest.get("schema_version") != DEV_PAIR_SCHEMA_VERSION:
        raise ManifestDriftError(
            f"Unsupported manifest schema_version: {manifest.get('schema_version')!r}"
        )
    assert_dev_only_split(manifest.get("split", ""))
    if manifest.get("workflow") != "smoke_then_full_dev":
        raise ManifestDriftError(f"Unexpected workflow: {manifest.get('workflow')!r}")
    if manifest.get("prompt") != PROMPT or manifest.get("prompt_sha256") != PROMPT_SHA256:
        raise ManifestDriftError("Manifest prompt or prompt_sha256 drifted from src.data_loader.PROMPT")
    if manifest.get("max_new_tokens") != DEV_PAIR_MAX_NEW_TOKENS:
        raise ManifestDriftError("Manifest max_new_tokens drifted from 128")
    if manifest.get("seed") != DEV_PAIR_SEED:
        raise ManifestDriftError("Manifest seed drifted from 42")
    if manifest.get("decoding") != DEV_PAIR_DECODING:
        raise ManifestDriftError("Manifest decoding settings drifted from pinned L4 BF16 NF4 128-token recipe")
    source_sha = manifest.get("source_code_sha256")
    if not isinstance(source_sha, str) or not _SHA256_RE.fullmatch(source_sha):
        raise ManifestDriftError("Manifest missing valid source_code_sha256")
    ordered_ids = manifest.get("ordered_ids")
    if not isinstance(ordered_ids, list) or len(ordered_ids) != manifest.get("full_count"):
        raise ManifestDriftError("Manifest ordered_ids length does not match full_count")
    smoke_count = manifest.get("smoke_count")
    if not isinstance(smoke_count, int) or isinstance(smoke_count, bool) or not (0 < smoke_count <= len(ordered_ids)):
        raise ManifestDriftError("Manifest smoke_count is invalid")
    if sha256_ids_lf(ordered_ids) != manifest.get("ordered_ids_sha256"):
        raise ManifestDriftError("Manifest ordered_ids_sha256 does not match ordered_ids")
    if sha256_ids_lf(ordered_ids[:smoke_count]) != manifest.get("smoke_ids_sha256"):
        raise ManifestDriftError("Manifest smoke_ids_sha256 does not match smoke prefix")
    recorded_sha = manifest.get("manifest_sha256")
    if not isinstance(recorded_sha, str) or not _SHA256_RE.fullmatch(recorded_sha):
        raise ManifestDriftError("Manifest missing valid manifest_sha256")
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    recomputed = sha256_text(canonical_json(body))
    if recomputed != recorded_sha:
        raise ManifestDriftError(
            f"Manifest self-hash mismatch: recorded={recorded_sha}, recomputed={recomputed}"
        )


def verify_model_manifest_integrity(manifest: Mapping[str, Any]) -> None:
    if not isinstance(manifest, Mapping):
        raise ManifestDriftError("Model manifest must be a JSON object")
    if manifest.get("schema_version") != "dev_pair_model_manifest_v1":
        raise ManifestDriftError(f"Unsupported model manifest schema: {manifest.get('schema_version')!r}")
    assert_dev_only_split(manifest.get("split", ""))
    if manifest.get("prompt_sha256") != PROMPT_SHA256:
        raise ManifestDriftError("Model manifest prompt_sha256 drifted")
    if manifest.get("max_new_tokens") != DEV_PAIR_MAX_NEW_TOKENS:
        raise ManifestDriftError("Model manifest max_new_tokens drifted from 128")
    if manifest.get("seed") != DEV_PAIR_SEED:
        raise ManifestDriftError("Model manifest seed drifted from 42")
    if manifest.get("decoding") != DEV_PAIR_DECODING:
        raise ManifestDriftError("Model manifest decoding settings drifted")
    source_sha = manifest.get("source_code_sha256")
    if not isinstance(source_sha, str) or not _SHA256_RE.fullmatch(source_sha):
        raise ManifestDriftError("Model manifest missing valid source_code_sha256")
    recorded = manifest.get("model_manifest_sha256")
    if not isinstance(recorded, str) or not _SHA256_RE.fullmatch(recorded):
        raise ManifestDriftError("Model manifest missing valid model_manifest_sha256")
    body = {k: v for k, v in manifest.items() if k != "model_manifest_sha256"}
    if sha256_text(canonical_json(body)) != recorded:
        raise ManifestDriftError("Model manifest self-hash mismatch")


def enforce_manifest(
    manifest_path: Path,
    expected_manifest: Mapping[str, Any],
    *,
    model_level: bool = False,
) -> dict[str, Any]:
    """Create manifest atomically on first run, or strictly verify no drift on resume."""
    verifier = verify_model_manifest_integrity if model_level else verify_manifest_integrity
    verifier(expected_manifest)
    path = Path(manifest_path)
    if not path.exists():
        atomic_json(path, dict(expected_manifest))
        return dict(expected_manifest)

    existing = strict_json_loads(path.read_text(encoding="utf-8"))
    verifier(existing)
    if existing != dict(expected_manifest):
        diffs = sorted(
            key
            for key in (set(existing.keys()) | set(expected_manifest.keys()))
            if existing.get(key) != expected_manifest.get(key)
        )
        raise ManifestDriftError(
            f"Manifest drift detected in {path}: differing fields={diffs}. "
            "Refusing to resume across changed config, prompt, data, stage, or model pins."
        )
    return existing
