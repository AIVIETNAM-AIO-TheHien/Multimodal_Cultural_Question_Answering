"""Strict Dev-only paired join, stratified error analysis, SVG plots, and human review sheet.

Strictly joins by exact sample ID after frozen predictions and CPU scoring across:
  1. Dev parquet references (id, image, question, answer)
  2. Model A (control) full-dev predictions + verified CPU per-ID BERTScore F1 JSON (Qwen/Qwen3-VL-4B-Instruct)
  3. Model B (main) full-dev predictions + verified CPU per-ID BERTScore F1 JSON (Qwen/Qwen3-VL-8B-Instruct)
  4. Neon dev1000.jsonl (future file): parsed on physical LF/CRLF lines (U+2028/U+2029 safe),
     validated via strict annotation.store.load_protocol_snapshot() (unchanged 106c3938... pin)
     and annotation.store.validate_payload(), split=='dev', model=='gemini-4-neon-high',
     provenance object, pass_a/pass_b sample_id alignment and raw Windows CRLF indent=2 SHA-256.

Paired delta is explicitly B minus A (8B - 4B: f1_b - f1_a).
Fails closed on missing/extra/duplicate IDs, smoke metadata on full-dev analysis, wrong
parquet/IDs digests, impossible metric values outside [0, 1] (beyond float32 epsilon),
swapped/identical model sides, code/config/prompt/decoding/ordered-ID drift, schema errors,
hash mismatches, or non-finite values.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import html
import io
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import pyarrow.parquet as pq

from annotation.store import (
    load_protocol_snapshot,
    sha256_bytes as annotation_sha256_bytes,
    strict_loads as annotation_strict_loads,
    validate_payload,
)

from .artifacts import atomic_json, atomic_write
from .dev_pair_manifest import (
    DEV_IDS_LF_SHA256,
    DEV_PAIR_DECODING,
    DEV_PAIR_GPU,
    DEV_PAIR_MAX_NEW_TOKENS,
    DEV_PAIR_SEED,
    DEV_PAIR_SPLIT,
    DEV_PAIR_STAGES,
    DEV_PARQUET_SHA256,
    DEV_ROW_COUNT,
    EXPECTED_DEV_PAIR_CONFIG_SHA256,
    EXPECTED_NEON_MODEL,
    EXPECTED_NEON_PROTOCOL_FINGERPRINT,
    EXPECTED_PROMPT_SHA256,
    REPO_ROOT,
    DevPairError,
    assert_l4_gpu_name,
    compute_expected_pair_and_model_manifests,
    compute_source_code_sha256,
    order_dev_samples,
    project_inference_rows,
    sha256_file,
    sha256_ids_lf,
    split_physical_jsonl_lines,
    strict_json_loads,
    verify_dev_parquet,
)
from .dev_pair_score import METRIC_FLOAT32_EPS, verify_score_provenance
from .evaluation import OFFICIAL_REVISION

ANALYSIS_SCHEMA_VERSION = "dev_pair_analysis_v1"
EXPECTED_MODEL_A_ID = "Qwen/Qwen3-VL-4B-Instruct"
EXPECTED_MODEL_A_REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
EXPECTED_MODEL_B_ID = "Qwen/Qwen3-VL-8B-Instruct"
EXPECTED_MODEL_B_REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
DELTA_F1_DEFINITION = "f1_b - f1_a (Qwen/Qwen3-VL-8B-Instruct - Qwen/Qwen3-VL-4B-Instruct)"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

NEON_REQUIRED_TOP_KEYS: frozenset[str] = frozenset(
    {
        "split",
        "sample_id",
        "model",
        "protocol_fingerprint",
        "provenance",
        "pass_a",
        "pass_b",
        "pass_a_sha256",
        "pass_b_sha256",
    }
)


class JoinValidationError(DevPairError):
    """Raised when Neon JSONL, predictions, scores, or Dev parquet fail strict join validation."""


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_predictions_map(path: Path) -> tuple[dict[str, str], str]:
    pred_path = Path(path)
    if not pred_path.is_file():
        raise FileNotFoundError(f"Prediction file not found: {pred_path}")
    raw_text = pred_path.read_text(encoding="utf-8-sig").lstrip()
    if not raw_text:
        raise JoinValidationError(f"{pred_path.name}: prediction file is empty")
    if raw_text.startswith("["):
        rows = strict_json_loads(raw_text)
        if not isinstance(rows, list):
            raise JoinValidationError(f"{pred_path.name}: JSON predictions must be an array")
    else:
        rows = [strict_json_loads(line) for _, line in split_physical_jsonl_lines(pred_path)]
    result: dict[str, str] = {}
    ordered_ids: list[str] = []
    for idx, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise JoinValidationError(f"{pred_path.name}:{idx}: prediction row must be an object")
        sample_id = row.get("id")
        answer = row.get("answer")
        if not isinstance(sample_id, str) or not sample_id.strip() or sample_id != sample_id.strip():
            raise JoinValidationError(f"{pred_path.name}:{idx}: invalid sample ID")
        if not isinstance(answer, str):
            raise JoinValidationError(f"{pred_path.name}:{idx}: answer must be a string")
        if "lang" in row and str(row["lang"]).strip().lower() != "en":
            raise JoinValidationError(f"{pred_path.name}:{idx}: non-English lang {row['lang']!r}")
        if sample_id in result:
            raise JoinValidationError(f"{pred_path.name}:{idx}: duplicate sample ID")
        result[sample_id] = answer.strip()
        ordered_ids.append(sample_id)
    return result, sha256_ids_lf(ordered_ids)


def neon_raw_record_sha256(payload: Mapping[str, Any]) -> str:
    """Compute real Neon SHA-256 over raw Windows-saved record bytes.

    Matches Windows json.dumps(payload, ensure_ascii=False, indent=2) with CRLF
    line endings, no trailing newline, preserving JSON key insertion order.
    """
    raw_bytes = json.dumps(payload, ensure_ascii=False, indent=2).replace("\n", "\r\n").encode("utf-8")
    return annotation_sha256_bytes(raw_bytes)


def load_and_validate_neon_jsonl(
    neon_path: Path,
    *,
    expected_model: str = EXPECTED_NEON_MODEL,
    expected_protocol_fingerprint: str = EXPECTED_NEON_PROTOCOL_FINGERPRINT,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Strictly parse physical JSONL lines and validate Neon dev1000.jsonl via annotation.store."""
    path = Path(neon_path)
    if not path.is_file():
        raise FileNotFoundError(f"Neon JSONL file not found: {path}")

    protocol = load_protocol_snapshot()
    if protocol.protocol_fingerprint != expected_protocol_fingerprint:
        raise JoinValidationError(
            f"On-disk annotation protocol fingerprint ({protocol.protocol_fingerprint}) "
            f"does not match expected Neon protocol fingerprint ({expected_protocol_fingerprint})."
        )
    schemas = protocol.schemas

    records: dict[str, dict[str, Any]] = {}
    physical_lines = split_physical_jsonl_lines(path)
    for line_no, line_text in physical_lines:
        try:
            obj = annotation_strict_loads(line_text)
        except (ValueError, json.JSONDecodeError) as exc:
            raise JoinValidationError(f"{path.name}:{line_no}: invalid strict JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise JoinValidationError(f"{path.name}:{line_no}: record must be a JSON object")

        missing_keys = sorted(NEON_REQUIRED_TOP_KEYS - set(obj.keys()))
        if missing_keys:
            raise JoinValidationError(
                f"{path.name}:{line_no}: missing required keys {missing_keys}"
            )

        if obj["split"] != DEV_PAIR_SPLIT:
            raise JoinValidationError(
                f"{path.name}:{line_no}: wrong split {obj['split']!r}; expected 'dev'"
            )
        sample_id = obj["sample_id"]
        if not isinstance(sample_id, str) or not sample_id.strip() or sample_id != sample_id.strip():
            raise JoinValidationError(f"{path.name}:{line_no}: invalid sample_id")
        if sample_id in records:
            raise JoinValidationError(f"{path.name}:{line_no}: duplicate sample_id")
        if obj["model"] != expected_model:
            raise JoinValidationError(
                f"{path.name}:{line_no}: wrong model {obj['model']!r}; expected {expected_model!r}"
            )
        if obj["protocol_fingerprint"] != expected_protocol_fingerprint:
            raise JoinValidationError(
                f"{path.name}:{line_no}: wrong protocol_fingerprint {obj['protocol_fingerprint']!r}"
            )
        if not isinstance(obj["provenance"], dict):
            raise JoinValidationError(f"{path.name}:{line_no}: provenance must be a JSON object")

        for pass_key, pass_name, sha_key in (
            ("pass_a", "a", "pass_a_sha256"),
            ("pass_b", "b", "pass_b_sha256"),
        ):
            payload = obj[pass_key]
            if not isinstance(payload, dict):
                raise JoinValidationError(f"{path.name}:{line_no}: {pass_key} must be a JSON object")
            if payload.get("sample_id") != sample_id:
                raise JoinValidationError(
                    f"{path.name}:{line_no}: {pass_key}.sample_id does not match outer sample_id"
                )
            issues = validate_payload(pass_name, payload, schemas)
            if issues:
                raise JoinValidationError(
                    f"{path.name}:{line_no}: {pass_key} schema validation failed: {'; '.join(issues)}"
                )
            recorded_sha = obj[sha_key]
            expected_sha = neon_raw_record_sha256(payload)
            if not isinstance(recorded_sha, str) or recorded_sha != expected_sha:
                raise JoinValidationError(
                    f"{path.name}:{line_no}: {sha_key} mismatch "
                    f"(recorded={recorded_sha!r}, expected={expected_sha!r})"
                )

        records[sample_id] = obj

    if not records:
        raise JoinValidationError(f"{path.name}: Neon JSONL contains zero records")

    meta = {
        "neon_filename": path.name,
        "neon_sha256": sha256_file(path),
        "record_count": len(records),
        "model": expected_model,
        "protocol_fingerprint": expected_protocol_fingerprint,
    }
    return records, meta


def _classify_triage_bucket(f1_a: float, f1_b: float, weak_cutoff: float) -> str:
    a_weak = f1_a < weak_cutoff
    b_weak = f1_b < weak_cutoff
    if a_weak and b_weak:
        return "both_weak"
    if a_weak and not b_weak:
        return "only_a_weak"
    if not a_weak and b_weak:
        return "only_b_weak"
    return "neither_weak"


def _compute_group_stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        raise ValueError("Cannot compute group stats for empty group")
    f1_a_vals = [float(r["f1_a"]) for r in rows]
    f1_b_vals = [float(r["f1_b"]) for r in rows]
    deltas = [float(r["delta_f1"]) for r in rows]
    buckets = defaultdict(int)
    for r in rows:
        buckets[r["triage_bucket"]] += 1
    return {
        "n": n,
        "mean_f1_a": round(statistics.mean(f1_a_vals), 6),
        "mean_f1_b": round(statistics.mean(f1_b_vals), 6),
        "mean_delta_f1": round(statistics.mean(deltas), 6),
        "median_delta_f1": round(statistics.median(deltas), 6),
        "both_weak_n": buckets["both_weak"],
        "only_a_weak_n": buckets["only_a_weak"],
        "only_b_weak_n": buckets["only_b_weak"],
        "one_weak_n": buckets["only_a_weak"] + buckets["only_b_weak"],
        "neither_weak_n": buckets["neither_weak"],
    }


def _stratify_single(
    joined: Sequence[Mapping[str, Any]],
    axis: str,
    extractor,
    *,
    allow_null: bool = False,
) -> tuple[list[dict[str, Any]], int]:
    """Stratify by a single-value axis without fabricating labels for None."""
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    null_count = 0
    for row in joined:
        val = extractor(row)
        if val is None:
            if not allow_null:
                raise JoinValidationError(f"Unexpected null value on required axis {axis!r}")
            null_count += 1
            continue
        label = str(val)
        groups[label].append(row)
    result = []
    for label in sorted(groups.keys()):
        result.append(
            {
                "axis": axis,
                "label": label,
                "is_multi_label": False,
                "machine_provisional": True,
                **_compute_group_stats(groups[label]),
            }
        )
    return result, null_count


def _stratify_multi(
    joined: Sequence[Mapping[str, Any]],
    axis: str,
    extractor,
) -> tuple[list[dict[str, Any]], int]:
    """Stratify by a multi-label list axis; tracks empty_list_count without fabricating labels."""
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    empty_count = 0
    for row in joined:
        vals = extractor(row)
        if not vals:
            empty_count += 1
            continue
        for label in sorted(set(str(v) for v in vals)):
            groups[label].append(row)
    result = []
    for label in sorted(groups.keys()):
        result.append(
            {
                "axis": axis,
                "label": label,
                "is_multi_label": True,
                "machine_provisional": True,
                **_compute_group_stats(groups[label]),
            }
        )
    return result, empty_count


def _build_required_claims_review_rows(
    joined: Sequence[Mapping[str, Any]],
    weak_cutoff: float,
) -> list[dict[str, Any]]:
    """Build required-claims human review sheet separating machine-provisional suspect vs verified columns."""
    review_rows: list[dict[str, Any]] = []
    for item in joined:
        pass_a = item["pass_a"]
        pass_b = item["pass_b"]
        skills = set(pass_a["skills"])
        pass_a_evidence = set(pass_a["evidence"])
        claims = pass_b["required_claims"]

        claim_entries: list[tuple[int | None, dict[str, Any] | None]] = (
            [(idx, claim) for idx, claim in enumerate(claims, start=1)]
            if claims
            else [(None, None)]
        )

        for claim_idx, claim in claim_entries:
            claim_evidence = set(claim["evidence"]) if claim is not None else set()
            claim_support = claim["support"] if claim is not None else None
            combined_evidence = pass_a_evidence | claim_evidence

            suspect_recognition = bool(
                ({"entity_recognition", "visual_perception"} & skills)
                or ({"direct_visual", "readable_text"} & claim_evidence)
            )
            suspect_cultural_knowledge = bool(
                "cultural_historical_geographical_knowledge" in skills
                or "external_knowledge" in combined_evidence
                or claim_support == "external_needed"
                or pass_b["answerability"] == "requires_external_knowledge"
            )
            suspect_missing = bool(
                pass_b["reference_uncertainty"] == "missing_or_unusable"
                or pass_b["answerability"] == "unanswerable"
                or "insufficient_or_conflicting" in combined_evidence
                or not item["pred_a"]
                or not item["pred_b"]
                or claim is None
            )
            suspect_unsupported = bool(
                claim_support in {"unsupported", "conflicting"}
                or pass_b["reference_uncertainty"] in {"unsupported_detail", "conflicting"}
            )
            suspect_reasoning = bool(
                "reasoning" in skills
                or bool(pass_a["compound"])
                or pass_a["intent_primary"] in {"explanation", "comparison"}
            )

            flags = [
                name
                for name, active in (
                    ("recognition", suspect_recognition),
                    ("cultural_knowledge", suspect_cultural_knowledge),
                    ("missing", suspect_missing),
                    ("unsupported", suspect_unsupported),
                    ("reasoning", suspect_reasoning),
                )
                if active
            ]

            rationale_parts = []
            if suspect_recognition:
                rationale_parts.append("recognition_cue")
            if suspect_cultural_knowledge:
                rationale_parts.append("cultural_or_external_knowledge_cue")
            if suspect_missing:
                rationale_parts.append("missing_or_unanswerable_or_empty_pred")
            if suspect_unsupported:
                rationale_parts.append("unsupported_or_conflicting_claim_or_ref")
            if suspect_reasoning:
                rationale_parts.append("reasoning_or_compound_or_explanation")

            review_rows.append(
                {
                    "sample_id": item["id"],
                    "image": item["image"],
                    "question": item["question"],
                    "reference_answer": item["reference_answer"],
                    "pred_a": item["pred_a"],
                    "f1_a": item["f1_a"],
                    "pred_b": item["pred_b"],
                    "f1_b": item["f1_b"],
                    "delta_f1": item["delta_f1"],
                    "weak_cutoff": weak_cutoff,
                    "triage_bucket": item["triage_bucket"],
                    "domain": pass_a["domain"],
                    "subcategory": pass_a["subcategory"],
                    "skills": ";".join(pass_a["skills"]),
                    "answerability": pass_b["answerability"],
                    "reference_uncertainty": pass_b["reference_uncertainty"],
                    "claim_index": claim_idx,
                    "claim_text": claim["claim"] if claim is not None else "",
                    "claim_evidence": ";".join(claim["evidence"]) if claim is not None else "",
                    "claim_support": claim_support if claim_support is not None else "",
                    "claim_notes": claim["notes"] if claim is not None else "",
                    "evidence_tier": "machine_provisional_suspect",
                    "machine_provisional": True,
                    "suspect_recognition": suspect_recognition,
                    "suspect_cultural_knowledge": suspect_cultural_knowledge,
                    "suspect_missing": suspect_missing,
                    "suspect_unsupported": suspect_unsupported,
                    "suspect_reasoning": suspect_reasoning,
                    "suspect_categories": ";".join(flags),
                    "suspect_rationale": ";".join(rationale_parts),
                    "verified_status": "unverified",
                    "verified_categories": "",
                    "verified_evidence_basis": "",
                    "verified_model_a_verdict": "",
                    "verified_model_b_verdict": "",
                    "verified_reviewer": "",
                    "verified_notes": "",
                }
            )
    return review_rows


def _svg_scatter_paired(
    joined: Sequence[Mapping[str, Any]],
    weak_cutoff: float,
    label_a: str,
    label_b: str,
) -> str:
    w, h = 560, 520
    pad_l, pad_r, pad_t, pad_b = 70, 30, 50, 65
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    def sx(v: float) -> float:
        return pad_l + max(0.0, min(1.0, v)) * plot_w

    def sy(v: float) -> float:
        return pad_t + (1.0 - max(0.0, min(1.0, v))) * plot_h

    colors = {
        "both_weak": "#c0392b",
        "only_a_weak": "#2980b9",
        "only_b_weak": "#d35400",
        "neither_weak": "#27ae60",
    }
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{w/2:.1f}" y="28" text-anchor="middle" font-family="sans-serif" font-size="14" font-weight="bold">'
        f'Paired Dev BERTScore F1 (cutoff={weak_cutoff:.2f}, triage only)</text>',
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="#fafafa" stroke="#cccccc"/>',
        f'<line x1="{sx(0):.1f}" y1="{sy(0):.1f}" x2="{sx(1):.1f}" y2="{sy(1):.1f}" stroke="#888888" stroke-dasharray="4,4"/>',
        f'<line x1="{sx(weak_cutoff):.1f}" y1="{sy(0):.1f}" x2="{sx(weak_cutoff):.1f}" y2="{sy(1):.1f}" stroke="#e74c3c" stroke-dasharray="3,3"/>',
        f'<line x1="{sx(0):.1f}" y1="{sy(weak_cutoff):.1f}" x2="{sx(1):.1f}" y2="{sy(weak_cutoff):.1f}" stroke="#e74c3c" stroke-dasharray="3,3"/>',
    ]
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        tx, ty = sx(tick), sy(tick)
        lines.append(
            f'<text x="{tx:.1f}" y="{pad_t + plot_h + 18}" text-anchor="middle" font-family="sans-serif" font-size="11">{tick:.2f}</text>'
        )
        lines.append(
            f'<text x="{pad_l - 8}" y="{ty + 4:.1f}" text-anchor="end" font-family="sans-serif" font-size="11">{tick:.2f}</text>'
        )
    for row in joined:
        cx, cy = sx(row["f1_a"]), sy(row["f1_b"])
        col = colors.get(row["triage_bucket"], "#333333")
        lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.2" fill="{col}" fill-opacity="0.7"/>')

    lines.append(
        f'<text x="{pad_l + plot_w/2:.1f}" y="{h - 16}" text-anchor="middle" font-family="sans-serif" font-size="12">'
        f'{html.escape(label_a)} BERTScore F1</text>'
    )
    lines.append(
        f'<text x="18" y="{pad_t + plot_h/2:.1f}" text-anchor="middle" font-family="sans-serif" font-size="12" '
        f'transform="rotate(-90 18 {pad_t + plot_h/2:.1f})">{html.escape(label_b)} BERTScore F1</text>'
    )
    lines.append("</svg>\n")
    return "\n".join(lines)


def _svg_delta_histogram(joined: Sequence[Mapping[str, Any]], label_a: str, label_b: str) -> str:
    w, h = 560, 360
    pad_l, pad_r, pad_t, pad_b = 60, 25, 48, 55
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    deltas = [float(r["delta_f1"]) for r in joined]
    lo = min(-0.5, min(deltas))
    hi = max(0.5, max(deltas))
    if hi <= lo:
        lo, hi = -0.5, 0.5
    bins = 20
    counts = [0] * bins
    step = (hi - lo) / bins
    for d in deltas:
        idx = min(bins - 1, max(0, int((d - lo) / step)))
        counts[idx] += 1
    max_c = max(counts) or 1
    bar_w = plot_w / bins

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{w/2:.1f}" y="26" text-anchor="middle" font-family="sans-serif" font-size="14" font-weight="bold">'
        f'Paired Delta F1 ({html.escape(label_b)} - {html.escape(label_a)})</text>',
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="#fafafa" stroke="#cccccc"/>',
    ]
    zero_x = pad_l + (0.0 - lo) / (hi - lo) * plot_w
    if pad_l <= zero_x <= pad_l + plot_w:
        lines.append(
            f'<line x1="{zero_x:.1f}" y1="{pad_t}" x2="{zero_x:.1f}" y2="{pad_t + plot_h}" stroke="#444444" stroke-dasharray="4,3"/>'
        )
    for i, c in enumerate(counts):
        bh = (c / max_c) * plot_h
        bx = pad_l + i * bar_w
        by = pad_t + plot_h - bh
        lines.append(
            f'<rect x="{bx + 1:.1f}" y="{by:.1f}" width="{max(1.0, bar_w - 2):.1f}" height="{bh:.1f}" fill="#3498db"/>'
        )
    lines.append(
        f'<text x="{pad_l}" y="{pad_t + plot_h + 18}" font-family="sans-serif" font-size="11">{lo:.2f}</text>'
    )
    lines.append(
        f'<text x="{pad_l + plot_w}" y="{pad_t + plot_h + 18}" text-anchor="end" font-family="sans-serif" font-size="11">{hi:.2f}</text>'
    )
    lines.append(
        f'<text x="{pad_l - 8}" y="{pad_t + 10}" text-anchor="end" font-family="sans-serif" font-size="11">{max_c}</text>'
    )
    lines.append(
        f'<text x="{pad_l + plot_w/2:.1f}" y="{h - 14}" text-anchor="middle" font-family="sans-serif" font-size="12">'
        f'Delta BERTScore F1 (B - A: 8B - 4B)</text>'
    )
    lines.append("</svg>\n")
    return "\n".join(lines)


def _svg_grouped_bars(
    rows: Sequence[Mapping[str, Any]],
    title: str,
    label_a: str,
    label_b: str,
) -> str:
    row_h = 34
    pad_l, pad_r, pad_t, pad_b = 220, 45, 55, 40
    w = 680
    h = pad_t + pad_b + max(1, len(rows)) * row_h
    plot_w = w - pad_l - pad_r

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{w/2:.1f}" y="24" text-anchor="middle" font-family="sans-serif" font-size="14" font-weight="bold">{html.escape(title)}</text>',
        f'<rect x="{pad_l}" y="34" width="12" height="10" fill="#2980b9"/>'
        f'<text x="{pad_l + 16}" y="43" font-family="sans-serif" font-size="11">{html.escape(label_a)}</text>'
        f'<rect x="{pad_l + 190}" y="34" width="12" height="10" fill="#e67e22"/>'
        f'<text x="{pad_l + 206}" y="43" font-family="sans-serif" font-size="11">{html.escape(label_b)}</text>',
    ]
    for idx, row in enumerate(rows):
        y0 = pad_t + idx * row_h
        lbl = f"{row['label']} (n={row['n']})"
        wa = max(0.0, min(1.0, float(row["mean_f1_a"]))) * plot_w
        wb = max(0.0, min(1.0, float(row["mean_f1_b"]))) * plot_w
        lines.append(
            f'<text x="{pad_l - 8}" y="{y0 + 18}" text-anchor="end" font-family="sans-serif" font-size="11">{html.escape(lbl)}</text>'
        )
        lines.append(f'<rect x="{pad_l}" y="{y0 + 4}" width="{wa:.1f}" height="10" fill="#2980b9"/>')
        lines.append(f'<rect x="{pad_l}" y="{y0 + 16}" width="{wb:.1f}" height="10" fill="#e67e22"/>')
        lines.append(
            f'<text x="{pad_l + max(wa, wb) + 5:.1f}" y="{y0 + 18}" font-family="sans-serif" font-size="10">'
            f'{row["mean_f1_a"]:.3f} / {row["mean_f1_b"]:.3f}</text>'
        )
    lines.append("</svg>\n")
    return "\n".join(lines)


def run_paired_analysis(
    *,
    parquet_path: Path,
    pred_a_path: Path,
    scores_a_path: Path,
    pred_b_path: Path,
    scores_b_path: Path,
    neon_jsonl_path: Path,
    weak_cutoff: float,
    output_dir: Path,
    model_a_label: str = EXPECTED_MODEL_A_ID,
    model_b_label: str = EXPECTED_MODEL_B_ID,
    expected_parquet_sha256: str | None = DEV_PARQUET_SHA256,
    expected_ids_lf_sha256: str | None = DEV_IDS_LF_SHA256,
    expected_row_count: int | None = DEV_ROW_COUNT,
    expected_official_revision: str = OFFICIAL_REVISION,
    smoke_count_override: int | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Perform strict full-dev ID join, paired error analysis, SVG plots, and required-claims human review export."""
    if not isinstance(weak_cutoff, (int, float)) or isinstance(weak_cutoff, bool):
        raise ValueError("weak_cutoff must be a finite float in [0.0, 1.0]")
    weak_cutoff = float(weak_cutoff)
    if not math.isfinite(weak_cutoff) or not (0.0 <= weak_cutoff <= 1.0):
        raise ValueError(f"weak_cutoff must be finite and within [0.0, 1.0], got {weak_cutoff!r}")

    parquet_info = verify_dev_parquet(
        parquet_path,
        expected_parquet_sha256=expected_parquet_sha256,
        expected_ids_lf_sha256=expected_ids_lf_sha256,
        expected_row_count=expected_row_count,
    )
    projected_for_order, _ = project_inference_rows(
        parquet_path,
        parquet_path.parent,
        check_media=False,
        expected_parquet_sha256=expected_parquet_sha256,
        expected_ids_lf_sha256=expected_ids_lf_sha256,
        expected_row_count=expected_row_count,
    )
    full_ordered_ids = [row["id"] for row in order_dev_samples(projected_for_order)]
    expected_full_ordered_ids_sha256 = sha256_ids_lf(full_ordered_ids)
    actual_source_code_sha = compute_source_code_sha256(repo_root)
    expected_smoke = DEV_PAIR_STAGES["smoke"] if smoke_count_override is None else smoke_count_override
    expected_pair_man, expected_model_mans = compute_expected_pair_and_model_manifests(
        full_ordered_ids=full_ordered_ids,
        parquet_info=parquet_info,
        smoke_count=expected_smoke,
        repo_root=repo_root,
    )

    table = pq.read_table(parquet_path, columns=["id", "image", "question", "answer"])
    parquet_rows = {row["id"]: row for row in table.to_pylist()}

    scores_a_doc = verify_score_provenance(
        scores_a_path,
        expected_official_revision=expected_official_revision,
        expected_parquet_sha256=parquet_info["parquet_sha256"],
        expected_parquet_ids_lf_sha256=parquet_info["parquet_ids_lf_sha256"],
        expected_prediction_path=pred_a_path,
        expected_model_id=model_a_label,
        expected_stage="full-dev",
        expected_source_code_sha256=actual_source_code_sha,
        expected_config_sha256=EXPECTED_DEV_PAIR_CONFIG_SHA256,
        repo_root=repo_root,
    )
    scores_b_doc = verify_score_provenance(
        scores_b_path,
        expected_official_revision=expected_official_revision,
        expected_parquet_sha256=parquet_info["parquet_sha256"],
        expected_parquet_ids_lf_sha256=parquet_info["parquet_ids_lf_sha256"],
        expected_prediction_path=pred_b_path,
        expected_model_id=model_b_label,
        expected_stage="full-dev",
        expected_source_code_sha256=actual_source_code_sha,
        expected_config_sha256=EXPECTED_DEV_PAIR_CONFIG_SHA256,
        repo_root=repo_root,
    )

    prov_a = scores_a_doc["provenance"]
    prov_b = scores_b_doc["provenance"]

    # Reject smoke metadata on full-dev analysis.
    if prov_a.get("stage") != "full-dev" or prov_b.get("stage") != "full-dev":
        raise JoinValidationError(
            f"Full-Dev analysis requires stage='full-dev' on both sides: "
            f"A={prov_a.get('stage')!r}, B={prov_b.get('stage')!r}"
        )

    # Reject identical or swapped model sides and enforce pinned model IDs + revisions.
    if prov_a.get("model_id") == prov_b.get("model_id"):
        raise JoinValidationError(
            f"Identical model sides rejected: both Model A and Model B are {prov_a.get('model_id')!r}"
        )
    if (
        prov_a.get("model_id") != EXPECTED_MODEL_A_ID
        or prov_a.get("model_revision") != EXPECTED_MODEL_A_REVISION
    ):
        raise JoinValidationError(
            f"Model A identity/revision mismatch (or swapped sides): "
            f"got ({prov_a.get('model_id')!r}, {prov_a.get('model_revision')!r}), "
            f"expected ({EXPECTED_MODEL_A_ID!r}, {EXPECTED_MODEL_A_REVISION!r})"
        )
    if (
        prov_b.get("model_id") != EXPECTED_MODEL_B_ID
        or prov_b.get("model_revision") != EXPECTED_MODEL_B_REVISION
    ):
        raise JoinValidationError(
            f"Model B identity/revision mismatch (or swapped sides): "
            f"got ({prov_b.get('model_id')!r}, {prov_b.get('model_revision')!r}), "
            f"expected ({EXPECTED_MODEL_B_ID!r}, {EXPECTED_MODEL_B_REVISION!r})"
        )

    # Verify BOTH sides against verified Dev parquet, actual source lock, pinned config, observed L4,
    # and recomputed deterministic pair/model manifest digests.
    for side, prov, expected_model_id in (
        ("A", prov_a, EXPECTED_MODEL_A_ID),
        ("B", prov_b, EXPECTED_MODEL_B_ID),
    ):
        if prov.get("parquet_sha256") != parquet_info["parquet_sha256"]:
            raise JoinValidationError(f"Model {side} parquet_sha256 disagrees with verified Dev parquet")
        if prov.get("parquet_ids_lf_sha256") != parquet_info["parquet_ids_lf_sha256"]:
            raise JoinValidationError(
                f"Model {side} parquet_ids_lf_sha256 disagrees with verified Dev parquet"
            )
        if prov.get("prompt_sha256") != EXPECTED_PROMPT_SHA256:
            raise JoinValidationError(f"Model {side} prompt_sha256 drifted from pinned prompt")
        if prov.get("config_sha256") != EXPECTED_DEV_PAIR_CONFIG_SHA256:
            raise JoinValidationError(f"Model {side} config_sha256 disagrees with pinned expected config SHA")
        if prov.get("source_code_sha256") != actual_source_code_sha:
            raise JoinValidationError(f"Model {side} source_code_sha256 disagrees with actual LF-normalized code lock")
        if prov.get("pair_manifest_sha256") != expected_pair_man["manifest_sha256"]:
            raise JoinValidationError(
                f"Model {side} pair_manifest_sha256 disagrees with recomputed deterministic pair digest"
            )
        if prov.get("model_manifest_sha256") != expected_model_mans[expected_model_id]["model_manifest_sha256"]:
            raise JoinValidationError(
                f"Model {side} model_manifest_sha256 disagrees with recomputed deterministic model digest"
            )
        if prov.get("gpu") != DEV_PAIR_GPU:
            raise JoinValidationError(f"Model {side} gpu must be {DEV_PAIR_GPU!r}, got {prov.get('gpu')!r}")
        assert_l4_gpu_name(str(prov.get("gpu_device_name") or ""))
        if prov.get("max_new_tokens") != DEV_PAIR_MAX_NEW_TOKENS:
            raise JoinValidationError(
                f"Model {side} max_new_tokens must be {DEV_PAIR_MAX_NEW_TOKENS}, got {prov.get('max_new_tokens')!r}"
            )
        if prov.get("seed") != DEV_PAIR_SEED:
            raise JoinValidationError(f"Model {side} seed must be {DEV_PAIR_SEED}, got {prov.get('seed')!r}")
        if prov.get("decoding") != DEV_PAIR_DECODING:
            raise JoinValidationError(f"Model {side} decoding settings drifted from pinned recipe")
        if prov.get("prediction_ordered_ids_sha256") != expected_full_ordered_ids_sha256:
            raise JoinValidationError(
                f"Model {side} prediction_ordered_ids_sha256 disagrees with deterministic baseline Dev order"
            )

    preds_a, pred_a_order_sha = _load_predictions_map(pred_a_path)
    preds_b, pred_b_order_sha = _load_predictions_map(pred_b_path)
    if pred_a_order_sha != expected_full_ordered_ids_sha256:
        raise JoinValidationError("Model A prediction file ID order disagrees with deterministic Dev order")
    if pred_b_order_sha != expected_full_ordered_ids_sha256:
        raise JoinValidationError("Model B prediction file ID order disagrees with deterministic Dev order")

    neon_map, neon_meta = load_and_validate_neon_jsonl(neon_jsonl_path)

    scores_a_map = {row["id"]: row for row in scores_a_doc["per_id"]}
    scores_b_map = {row["id"]: row for row in scores_b_doc["per_id"]}

    gold_ids = set(parquet_rows.keys())
    sources = {
        "pred_a": set(preds_a.keys()),
        "scores_a": set(scores_a_map.keys()),
        "pred_b": set(preds_b.keys()),
        "scores_b": set(scores_b_map.keys()),
        "neon_jsonl": set(neon_map.keys()),
    }
    for name, id_set in sources.items():
        missing = gold_ids - id_set
        extra = id_set - gold_ids
        if missing or extra:
            raise JoinValidationError(
                f"Strict ID join mismatch for {name}: missing={len(missing)}, extra={len(extra)}, "
                f"expected={len(gold_ids)}, actual={len(id_set)}"
            )

    joined: list[dict[str, Any]] = []
    for sample_id in sorted(gold_ids):
        ref = parquet_rows[sample_id]
        sa = scores_a_map[sample_id]
        sb = scores_b_map[sample_id]
        f1_a = float(sa["bert_score_f1"])
        f1_b = float(sb["bert_score_f1"])
        delta = f1_b - f1_a
        if not (
            math.isfinite(f1_a)
            and math.isfinite(f1_b)
            and math.isfinite(delta)
            and -METRIC_FLOAT32_EPS <= f1_a <= 1.0 + METRIC_FLOAT32_EPS
            and -METRIC_FLOAT32_EPS <= f1_b <= 1.0 + METRIC_FLOAT32_EPS
        ):
            raise JoinValidationError("Non-finite or out-of-range F1 score encountered during join")
        neon_rec = neon_map[sample_id]
        joined.append(
            {
                "id": sample_id,
                "image": ref["image"],
                "question": ref["question"],
                "reference_answer": ref["answer"],
                "pred_a": preds_a[sample_id],
                "pred_b": preds_b[sample_id],
                "f1_a": round(f1_a, 6),
                "f1_b": round(f1_b, 6),
                "delta_f1": round(delta, 6),
                "triage_bucket": _classify_triage_bucket(f1_a, f1_b, weak_cutoff),
                "pass_a": neon_rec["pass_a"],
                "pass_b": neon_rec["pass_b"],
                "pass_a_sha256": neon_rec["pass_a_sha256"],
                "pass_b_sha256": neon_rec["pass_b_sha256"],
                "machine_provisional": True,
            }
        )

    deltas = [r["delta_f1"] for r in joined]
    b_better = sum(1 for d in deltas if d > 1e-12)
    a_better = sum(1 for d in deltas if d < -1e-12)
    ties = len(deltas) - b_better - a_better
    overall_stats = {
        **_compute_group_stats(joined),
        "delta_f1_definition": DELTA_F1_DEFINITION,
        "std_delta_f1": round(statistics.pstdev(deltas), 6) if len(deltas) > 1 else 0.0,
        "b_better_count": b_better,
        "a_better_count": a_better,
        "tie_count": ties,
        "weak_cutoff": weak_cutoff,
        "triage_only": True,
    }

    stratified_by_axis: dict[str, list[dict[str, Any]]] = {}
    unattributed_counts: dict[str, int] = {}

    single_axes = (
        ("domain", lambda r: r["pass_a"]["domain"], False),
        ("subcategory", lambda r: r["pass_a"]["subcategory"], False),
        ("domain_subcategory", lambda r: f"{r['pass_a']['domain']}::{r['pass_a']['subcategory']}", False),
        ("answerability", lambda r: r["pass_b"]["answerability"], False),
        ("intent_primary", lambda r: r["pass_a"]["intent_primary"], False),
        ("intent_secondary", lambda r: r["pass_a"]["intent_secondary"], True),
        ("compound", lambda r: str(r["pass_a"]["compound"]).lower(), False),
        ("country_source", lambda r: r["pass_a"]["country"]["source"], False),
        ("country_name", lambda r: r["pass_a"]["country"]["name"], True),
        ("image_type", lambda r: r["pass_a"]["image_attributes"]["type"], False),
        ("answer_type", lambda r: r["pass_b"]["answer_type"], False),
        ("reference_uncertainty", lambda r: r["pass_b"]["reference_uncertainty"], False),
    )
    for axis, fn, allow_null in single_axes:
        rows_out, null_n = _stratify_single(joined, axis, fn, allow_null=allow_null)
        stratified_by_axis[axis] = rows_out
        if allow_null:
            unattributed_counts[f"{axis}_null_count"] = null_n

    multi_axes = (
        ("skills", lambda r: r["pass_a"]["skills"]),
        ("evidence", lambda r: r["pass_a"]["evidence"]),
        ("image_flags", lambda r: r["pass_a"]["image_attributes"]["flags"]),
        (
            "required_claims_support",
            lambda r: [c["support"] for c in r["pass_b"]["required_claims"]],
        ),
    )
    for axis, fn in multi_axes:
        rows_out, empty_n = _stratify_multi(joined, axis, fn)
        stratified_by_axis[axis] = rows_out
        unattributed_counts[f"{axis}_empty_list_count"] = empty_n

    all_stratified_rows = [row for rows in stratified_by_axis.values() for row in rows]
    review_rows = _build_required_claims_review_rows(joined, weak_cutoff)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    plots_dir = out / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    joined_flat = [
        {
            "id": r["id"],
            "f1_a": r["f1_a"],
            "f1_b": r["f1_b"],
            "delta_f1": r["delta_f1"],
            "weak_cutoff": weak_cutoff,
            "triage_bucket": r["triage_bucket"],
            "domain": r["pass_a"]["domain"],
            "subcategory": r["pass_a"]["subcategory"],
            "intent_primary": r["pass_a"]["intent_primary"],
            "intent_secondary": "" if r["pass_a"]["intent_secondary"] is None else r["pass_a"]["intent_secondary"],
            "compound": r["pass_a"]["compound"],
            "skills": ";".join(r["pass_a"]["skills"]),
            "evidence": ";".join(r["pass_a"]["evidence"]),
            "country_source": r["pass_a"]["country"]["source"],
            "country_name": "" if r["pass_a"]["country"]["name"] is None else r["pass_a"]["country"]["name"],
            "image_type": r["pass_a"]["image_attributes"]["type"],
            "image_flags": ";".join(r["pass_a"]["image_attributes"]["flags"]),
            "answer_type": r["pass_b"]["answer_type"],
            "answerability": r["pass_b"]["answerability"],
            "reference_uncertainty": r["pass_b"]["reference_uncertainty"],
            "required_claims_count": len(r["pass_b"]["required_claims"]),
            "machine_provisional": True,
        }
        for r in joined
    ]
    joined_csv_buf = io.StringIO(newline="")
    writer = csv.DictWriter(joined_csv_buf, fieldnames=list(joined_flat[0].keys()))
    writer.writeheader()
    writer.writerows(joined_flat)
    atomic_write(out / "joined_per_id.csv", joined_csv_buf.getvalue())
    atomic_json(out / "joined_per_id.json", joined_flat)

    strat_fields = (
        "axis",
        "label",
        "n",
        "mean_f1_a",
        "mean_f1_b",
        "mean_delta_f1",
        "median_delta_f1",
        "both_weak_n",
        "only_a_weak_n",
        "only_b_weak_n",
        "one_weak_n",
        "neither_weak_n",
        "is_multi_label",
        "machine_provisional",
    )
    strat_buf = io.StringIO(newline="")
    s_writer = csv.DictWriter(strat_buf, fieldnames=strat_fields)
    s_writer.writeheader()
    s_writer.writerows(all_stratified_rows)
    atomic_write(out / "stratified_metrics.csv", strat_buf.getvalue())

    review_fields = list(review_rows[0].keys())
    rev_buf = io.StringIO(newline="")
    r_writer = csv.DictWriter(rev_buf, fieldnames=review_fields)
    r_writer.writeheader()
    r_writer.writerows(review_rows)
    atomic_write(out / "human_review_required_claims.csv", rev_buf.getvalue())
    atomic_json(
        out / "human_review_required_claims.json",
        {
            "schema_version": "dev_pair_human_review_sheet_v1",
            "machine_provisional_notice": (
                "All suspect_* flags, Pass A/B labels, and weak-cutoff triage buckets are "
                "machine-provisional triage aids only. Verified evidence resides strictly in "
                "human-authored verified_* columns."
            ),
            "weak_cutoff": weak_cutoff,
            "triage_only": True,
            "model_a": model_a_label,
            "model_b": model_b_label,
            "row_count": len(review_rows),
            "rows": review_rows,
        },
    )

    plot_files = {
        "paired_f1_scatter": plots_dir / "paired_f1_scatter.svg",
        "paired_delta_f1_hist": plots_dir / "paired_delta_f1_hist.svg",
        "domain_mean_f1": plots_dir / "domain_mean_f1.svg",
        "answerability_mean_f1": plots_dir / "answerability_mean_f1.svg",
    }
    atomic_write(
        plot_files["paired_f1_scatter"],
        _svg_scatter_paired(joined, weak_cutoff, model_a_label, model_b_label),
    )
    atomic_write(
        plot_files["paired_delta_f1_hist"],
        _svg_delta_histogram(joined, model_a_label, model_b_label),
    )
    atomic_write(
        plot_files["domain_mean_f1"],
        _svg_grouped_bars(
            stratified_by_axis["domain"],
            "Mean Dev BERTScore F1 by Domain (machine-provisional labels)",
            model_a_label,
            model_b_label,
        ),
    )
    atomic_write(
        plot_files["answerability_mean_f1"],
        _svg_grouped_bars(
            stratified_by_axis["answerability"],
            "Mean Dev BERTScore F1 by Answerability (machine-provisional labels)",
            model_a_label,
            model_b_label,
        ),
    )

    summary = {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "split": DEV_PAIR_SPLIT,
        "stage": "full-dev",
        "machine_provisional": True,
        "machine_provisional_notice": (
            "Neon Pass A/B labels and weak-cutoff triage buckets are machine-provisional only; "
            "human verification is required in human_review_required_claims.csv before confirming error causes."
        ),
        "model_a": model_a_label,
        "model_b": model_b_label,
        "delta_f1_definition": DELTA_F1_DEFINITION,
        "provenance": {
            "parquet": parquet_info,
            "scores_a": scores_a_doc["provenance"],
            "scores_b": scores_b_doc["provenance"],
            "neon": neon_meta,
        },
        "overall": overall_stats,
        "unattributed_counts": unattributed_counts,
        "stratified": stratified_by_axis,
        "review_sheet_row_count": len(review_rows),
        "plots": {k: str(v.relative_to(out)) for k, v in plot_files.items()},
        "created_utc": _utc_now(),
    }
    atomic_json(out / "summary.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--parquet", type=Path, required=True, help="Verified Dev English parquet.")
    parser.add_argument("--pred-a", type=Path, required=True, help="Model A full-dev predictions JSON.")
    parser.add_argument("--scores-a", type=Path, required=True, help="Model A full-dev per-ID scores JSON.")
    parser.add_argument("--pred-b", type=Path, required=True, help="Model B full-dev predictions JSON.")
    parser.add_argument("--scores-b", type=Path, required=True, help="Model B full-dev per-ID scores JSON.")
    parser.add_argument("--neon-jsonl", type=Path, required=True, help="Neon dev1000.jsonl.")
    parser.add_argument(
        "--weak-cutoff",
        type=float,
        required=True,
        help="Explicit user-supplied F1 cutoff in [0.0, 1.0] for triage-only weak buckets.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-a-label", default=EXPECTED_MODEL_A_ID)
    parser.add_argument("--model-b-label", default=EXPECTED_MODEL_B_ID)

    args = parser.parse_args(argv)
    summary = run_paired_analysis(
        parquet_path=args.parquet,
        pred_a_path=args.pred_a,
        scores_a_path=args.scores_a,
        pred_b_path=args.pred_b,
        scores_b_path=args.scores_b,
        neon_jsonl_path=args.neon_jsonl,
        weak_cutoff=args.weak_cutoff,
        output_dir=args.output_dir,
        model_a_label=args.model_a_label,
        model_b_label=args.model_b_label,
        expected_parquet_sha256=DEV_PARQUET_SHA256,
        expected_ids_lf_sha256=DEV_IDS_LF_SHA256,
        expected_row_count=DEV_ROW_COUNT,
        expected_official_revision=OFFICIAL_REVISION,
    )
    # Print ONLY aggregate summary & paths — never raw sample contents.
    print(
        json.dumps(
            {
                "status": "complete",
                "output_dir": str(args.output_dir),
                "overall": summary["overall"],
                "review_sheet_row_count": summary["review_sheet_row_count"],
                "plots": summary["plots"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
