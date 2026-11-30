"""Phase 3: Draft taxonomy, annotation protocol, train/dev sample export, and numbered contact sheets."""

from __future__ import annotations

import math
import random
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

from .common import (
    LABELED_SPLITS,
    SEED,
    annotations_dir,
    build_provenance,
    load_all_splits,
    normalize_id,
    normalize_text,
    portable_relpath,
    save_figure,
    split_figures_dir,
    to_json_safe,
    tokenize_casefolded,
    unicode_char_length,
    validate_safe_image_path,
    write_csv,
    write_json,
)
from .statistics import detect_ambiguity_flags

DOMAINS: tuple[str, ...] = (
    "Food and beverage",
    "Clothing",
    "Architecture",
    "Religion and rituals",
    "Arts and crafts",
    "Everyday life",
    "Other or unknown",
)

INTENTS: tuple[str, ...] = (
    "Identification",
    "Description",
    "Location",
    "Explanation",
    "Comparison",
    "Other",
)

KNOWLEDGE_DEPENDENCIES: tuple[str, ...] = (
    "Visual perception",
    "Entity recognition",
    "Cultural knowledge",
    "Historical knowledge",
    "Geographical knowledge",
    "Reasoning",
)

EVIDENCE_STATUS_VALUES: tuple[str, ...] = (
    "sufficient_visual_and_text",
    "visual_only",
    "external_knowledge_required",
    "insufficient_or_unknown",
)

TRAIN_RANDOM_SAMPLE_SIZE: int = 100
TRAIN_TARGETED_OUTLIER_SIZE: int = 20
DEV_TEMPLATE_SAMPLE_SIZE: int = 100
CONTACT_SHEET_ROWS: int = 5
CONTACT_SHEET_COLS: int = 6
CONTACT_SHEET_PER_PAGE: int = CONTACT_SHEET_ROWS * CONTACT_SHEET_COLS  # 30 -> 4 sheets for 120 items

MANUAL_ANNOTATION_COLUMNS: tuple[str, ...] = (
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


def build_draft_taxonomy() -> dict[str, Any]:
    """Construct the structured draft annotation taxonomy and protocol specification."""
    return {
        "taxonomy_status": "draft_for_train_pilot",
        "version": "0.1-draft",
        "design_principles": {
            "separate_orthogonal_axes": (
                "Domain (what cultural/visual topic is depicted), Intent (what the question asks), "
                "and Knowledge Dependencies (what capabilities are required to answer) are annotated "
                "on strictly separate axes and must not be conflated."
            ),
            "multi_label_knowledge_dependencies": (
                "Assign one or more labels from `knowledge_dependencies`, pipe-delimited (`|`) in "
                "canonical taxonomy order (e.g., `Visual perception|Cultural knowledge`)."
            ),
            "unknown_and_insufficient_evidence": (
                "Never guess when the image or QA pair lacks sufficient visual or verifiable textual "
                "evidence. Assign domain `Other or unknown`, set `evidence_status` to "
                "`insufficient_or_unknown`, and briefly state what is missing in `evidence_notes`."
            ),
            "country_attribution_caution": (
                "Do NOT infer a specific MENA country or nationality from generic visual cues "
                "(e.g., common dishes, attire, arches, or street scenes shared across regions). "
                "Only record a country in `country_mentioned_or_inferred` when explicit visual/textual "
                "evidence or a verifiable named entity supports it; set `country_caution_flag=yes` "
                "whenever geographic attribution is ambiguous, pan-regional, or unverified."
            ),
            "freeze_policy": (
                "Pilot and refine definitions on the `train` sample only. Freeze taxonomy version "
                "before applying labels to `dev_template.csv`. Never inspect or label `devtest`."
            ),
        },
        "axes": {
            "domain": {
                "cardinality": "single_label",
                "values": [
                    {
                        "label": "Food and beverage",
                        "definition": "Dishes, ingredients, drinks, sweets, dining, cooking utensils, markets focused on food.",
                    },
                    {
                        "label": "Clothing",
                        "definition": "Traditional or modern garments, headwear, footwear, jewelry, textiles worn by people.",
                    },
                    {
                        "label": "Architecture",
                        "definition": "Buildings, monuments, mosques/churches/synagogues as structures, facades, bridges, urban landmarks.",
                    },
                    {
                        "label": "Religion and rituals",
                        "definition": "Religious practices, ceremonies, festivals, sacred objects, calligraphy/scripture, ritual spaces in active use.",
                    },
                    {
                        "label": "Arts and crafts",
                        "definition": "Fine art, music/instruments, pottery, carpets, metalwork, calligraphy as art, handicrafts, performance.",
                    },
                    {
                        "label": "Everyday life",
                        "definition": "Daily routines, transportation, commerce, nature/landscapes, sports, household scenes not specific to another domain.",
                    },
                    {
                        "label": "Other or unknown",
                        "definition": "Content outside the six domains above, or image/question lacks sufficient evidence to classify reliably.",
                    },
                ],
            },
            "intent": {
                "cardinality": "single_label",
                "values": [
                    {
                        "label": "Identification",
                        "definition": "Naming or categorizing an object, dish, landmark, person, material, or symbol.",
                    },
                    {
                        "label": "Description",
                        "definition": "Describing visible attributes (color, count, shape, attire, action, text, or composition).",
                    },
                    {
                        "label": "Location",
                        "definition": "Asking where an object is in the scene or where a place/landmark/tradition originates geographically.",
                    },
                    {
                        "label": "Explanation",
                        "definition": "Asking why, how, purpose, function, historical origin, or cultural significance.",
                    },
                    {
                        "label": "Comparison",
                        "definition": "Comparing two or more items, regions, counts, sizes, or temporal states.",
                    },
                    {
                        "label": "Other",
                        "definition": "Intents that do not fit the five categories above (e.g., meta-questions or malformed prompts).",
                    },
                ],
            },
            "knowledge_dependencies": {
                "cardinality": "multi_label",
                "delimiter": "|",
                "values": [
                    {
                        "label": "Visual perception",
                        "definition": "Directly observable visual cues (color, count, spatial layout, readable text, visible action).",
                    },
                    {
                        "label": "Entity recognition",
                        "definition": "Identifying a specific named landmark, person, organization, artwork, or proper-noun entity.",
                    },
                    {
                        "label": "Cultural knowledge",
                        "definition": "Regional or cultural traditions, cuisine names, attire terminology, religious/social customs.",
                    },
                    {
                        "label": "Historical knowledge",
                        "definition": "Historical periods, dynasties, dates, architectural eras, or past events.",
                    },
                    {
                        "label": "Geographical knowledge",
                        "definition": "Countries, cities, climates, geographic regions, or regional provenance.",
                    },
                    {
                        "label": "Reasoning",
                        "definition": "Multi-step inference, counting with filtering, functional deduction, or combining visual + world cues.",
                    },
                ],
            },
        },
        "auxiliary_fields": {
            "evidence_status": list(EVIDENCE_STATUS_VALUES),
            "country_caution_flag": ["yes", "no", "unclear"],
            "ambiguity_or_quality_flag": [
                "none",
                "ambiguous_question",
                "unanswerable_from_image",
                "possible_answer_error",
                "low_image_quality",
            ],
        },
        "annotation_protocol_steps": [
            "1. Open the numbered train contact sheet matching `sample_num` and inspect the full image before reading the answer.",
            "2. Read the raw question and answer in `train_sample.csv` without altering source columns.",
            "3. Assign exactly one `domain` label (use `Other or unknown` whenever evidence is insufficient).",
            "4. Assign exactly one `intent` label reflecting what the question asks.",
            "5. Assign one or more `knowledge_dependencies` labels joined by `|` (every valid QA requires at least one).",
            "6. Record `evidence_status` and concise observable/textual justification in `evidence_notes`.",
            "7. Apply the country caution rule: set `country_caution_flag` and only populate `country_mentioned_or_inferred` with verified evidence.",
            "8. Flag any visual quality, answerability, or ambiguity concerns in `ambiguity_or_quality_flag` and `annotator_notes`.",
            "9. Audit edge cases across the 100 random + 20 targeted outlier items, adjudicate guidelines, and freeze taxonomy version before labeling `dev_template.csv`.",
        ],
    }


def render_protocol_markdown(taxonomy: Mapping[str, Any]) -> str:
    """Render a clean human-readable draft annotation protocol Markdown document."""
    lines: list[str] = [
        "# Phase 3 Draft Annotation Taxonomy and Protocol",
        "",
        f"- **Status:** `{taxonomy['taxonomy_status']}`",
        f"- **Version:** `{taxonomy['version']}`",
        f"- **Random Seed:** `{SEED}`",
        "",
        "## Core Design Principles",
        "",
    ]
    for key, desc in taxonomy["design_principles"].items():
        title = key.replace("_", " ").title()
        lines.append(f"- **{title}:** {desc}")

    lines.extend(["", "## Taxonomy Axes", ""])
    for axis_name, axis_spec in taxonomy["axes"].items():
        card = axis_spec["cardinality"].replace("_", " ")
        delim = f" (delimiter: `{axis_spec['delimiter']}`)" if "delimiter" in axis_spec else ""
        lines.append(f"### {axis_name.replace('_', ' ').title()} ({card}{delim})")
        lines.append("")
        for item in axis_spec["values"]:
            lines.append(f"- **{item['label']}**: {item['definition']}")
        lines.append("")

    lines.extend(["## Annotation Workflow", ""])
    for step in taxonomy["annotation_protocol_steps"]:
        lines.append(f"- {step}")
    lines.append("")
    return "\n".join(lines)


def _sort_rows_by_id(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return a copy of rows deterministically sorted by normalized ID, tie-breaking on row_index."""
    return sorted(
        [dict(r) for r in rows],
        key=lambda r: (normalize_id(r.get("id")), int(r["row_index"])),
    )


def _select_targeted_outliers(
    remaining_rows: Sequence[Mapping[str, Any]],
    all_train_rows: Sequence[Mapping[str, Any]],
    target_total: int = TRAIN_TARGETED_OUTLIER_SIZE,
) -> list[tuple[Mapping[str, Any], str, str]]:
    """Deterministically select up to `target_total` distinct lexical/length outlier rows."""
    if not remaining_rows or target_total <= 0:
        return []

    # Compute train question token frequencies for lexical rarity scoring
    tok_freq: Counter[str] = Counter()
    for r in all_train_rows:
        tok_freq.update(tokenize_casefolded(r.get("question")))

    enriched: list[dict[str, Any]] = []
    for r in remaining_rows:
        q_raw = r.get("question")
        a_raw = r.get("answer")
        q_norm = normalize_text(q_raw)
        q_toks = tokenize_casefolded(q_raw)
        a_toks = tokenize_casefolded(a_raw)
        q_chars = unicode_char_length(q_raw)
        a_chars = unicode_char_length(a_raw)
        amb_flags = detect_ambiguity_flags(q_norm, q_toks, norm_answer_key=normalize_text(a_raw).casefold())
        rare_tok_count = sum(1 for t in q_toks if tok_freq.get(t, 0) <= 2)
        rare_share = (rare_tok_count / len(q_toks)) if q_toks else 0.0
        has_non_ascii = any(ord(ch) > 127 for ch in (q_norm + normalize_text(a_raw)))

        enriched.append(
            {
                "row": r,
                "row_index": int(r["row_index"]),
                "id_sort": normalize_id(r.get("id")),
                "q_tok_len": len(q_toks),
                "q_char_len": q_chars,
                "a_tok_len": len(a_toks),
                "a_char_len": a_chars,
                "amb_flag_count": len(amb_flags),
                "amb_flags": amb_flags,
                "rare_tok_count": rare_tok_count,
                "rare_share": rare_share,
                "has_non_ascii": has_non_ascii,
                "rarity_amb_score": len(amb_flags) * 2.0 + rare_share * 3.0 + (1.0 if has_non_ascii else 0.0),
            }
        )

    per_bucket = max(1, target_total // 4)
    chosen_row_indices: set[int] = set()
    selected: list[tuple[Mapping[str, Any], str, str]] = []

    def _pick_from_ranking(
        ranked: Sequence[dict[str, Any]],
        quota: int,
        stratum_name: str,
        reason_fn: Any,
    ) -> None:
        picked = 0
        for item in ranked:
            if len(selected) >= target_total or picked >= quota:
                break
            ridx = item["row_index"]
            if ridx in chosen_row_indices:
                continue
            chosen_row_indices.add(ridx)
            selected.append((item["row"], stratum_name, reason_fn(item)))
            picked += 1

    # 1. Longest questions
    rank_long_q = sorted(
        enriched,
        key=lambda x: (-x["q_tok_len"], -x["q_char_len"], x["id_sort"], x["row_index"]),
    )
    _pick_from_ranking(
        rank_long_q,
        per_bucket,
        "outlier_long_question",
        lambda x: f"long_question:q_tokens={x['q_tok_len']},q_chars={x['q_char_len']}",
    )

    # 2. Longest answers
    rank_long_a = sorted(
        enriched,
        key=lambda x: (-x["a_tok_len"], -x["a_char_len"], x["id_sort"], x["row_index"]),
    )
    _pick_from_ranking(
        rank_long_a,
        per_bucket,
        "outlier_long_answer",
        lambda x: f"long_answer:a_tokens={x['a_tok_len']},a_chars={x['a_char_len']}",
    )

    # 3. Shortest / deictic questions (prefer valid non-empty questions first)
    rank_short_q = sorted(
        enriched,
        key=lambda x: (
            0 if x["q_tok_len"] > 0 else 1,
            x["q_tok_len"],
            x["q_char_len"],
            -x["amb_flag_count"],
            x["id_sort"],
            x["row_index"],
        ),
    )
    _pick_from_ranking(
        rank_short_q,
        per_bucket,
        "outlier_short_or_deictic_question",
        lambda x: f"short_or_deictic:q_tokens={x['q_tok_len']},flags={','.join(x['amb_flags']) or 'none'}",
    )

    # 4. Lexical rarity / non-ASCII / ambiguity cues (fill remainder up to target_total)
    rank_lex_amb = sorted(
        enriched,
        key=lambda x: (-x["rarity_amb_score"], -x["rare_tok_count"], -x["amb_flag_count"], x["id_sort"], x["row_index"]),
    )
    _pick_from_ranking(
        rank_lex_amb,
        target_total - len(selected),
        "outlier_lexical_rarity_or_ambiguity",
        lambda x: (
            f"lexical_or_ambiguity:rare_tokens={x['rare_tok_count']},"
            f"non_ascii={x['has_non_ascii']},flags={','.join(x['amb_flags']) or 'none'}"
        ),
    )

    return selected


def _load_safe_thumbnail(raw_image: Any, data_root: Path, max_side: int = 220) -> tuple[np.ndarray | None, str]:
    """Validate path safely and load an EXIF-oriented RGB thumbnail for contact sheet review."""
    path_res = validate_safe_image_path(raw_image, data_root)
    if not path_res.is_valid or path_res.resolved_path is None:
        return None, f"INVALID PATH\n({path_res.reason})"
    if not path_res.resolved_path.is_file():
        return None, "MISSING IMAGE"
    try:
        with Image.open(path_res.resolved_path) as img:
            img.load()
            img_oriented = ImageOps.exif_transpose(img).convert("RGB")
            img_oriented.thumbnail((max_side, max_side), resample=Image.Resampling.BICUBIC)
            return np.asarray(img_oriented), "ok"
    except Exception as exc:
        return None, f"UNREADABLE\n({type(exc).__name__})"


def _render_train_contact_sheets(
    sample_rows: Sequence[Mapping[str, Any]],
    data_root: Path,
    output_root: Path,
) -> dict[str, dict[str, str]]:
    """Render numbered train contact sheets (30 tiles/sheet -> 4 sheets for 120 items) as PDF + PNG."""
    fig_dir = split_figures_dir(output_root, "train")
    fig_paths: dict[str, dict[str, str]] = {}

    if not sample_rows:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No train sample rows available.", ha="center", va="center", fontsize=11)
        ax.axis("off")
        saved = save_figure(fig, fig_dir / "train_annotation_contact_sheet_01")
        fig_paths["train_annotation_contact_sheet_01"] = {
            ext: portable_relpath(p, output_root) for ext, p in saved.items()
        }
        return fig_paths

    n_pages = int(math.ceil(len(sample_rows) / CONTACT_SHEET_PER_PAGE))
    for page_idx in range(n_pages):
        start = page_idx * CONTACT_SHEET_PER_PAGE
        chunk = sample_rows[start : start + CONTACT_SHEET_PER_PAGE]
        page_num = page_idx + 1
        first_num = chunk[0]["sample_num"]
        last_num = chunk[-1]["sample_num"]

        nrows = int(math.ceil(len(chunk) / CONTACT_SHEET_COLS))
        fig, axes = plt.subplots(
            nrows,
            CONTACT_SHEET_COLS,
            figsize=(15.5, 2.75 * nrows + 0.8),
        )
        axes_flat = np.atleast_1d(axes).ravel()
        for ax in axes_flat:
            ax.axis("off")

        for ax, row in zip(axes_flat, chunk):
            thumb, status_msg = _load_safe_thumbnail(row["image"], data_root)
            if thumb is not None:
                ax.imshow(thumb)
            else:
                ax.set_facecolor("#f0f0f0")
                ax.text(0.5, 0.5, status_msg, ha="center", va="center", fontsize=7.5, color="#b00020", transform=ax.transAxes)

            stratum_short = "RND" if row["stratum"] == "random_seed42" else "OUT"
            id_txt = str(row["id"])
            if len(id_txt) > 14:
                id_txt = id_txt[:11] + "..."
            q_preview = normalize_text(row["question"])
            if len(q_preview) > 34:
                q_preview = q_preview[:31] + "..."
            ax.set_title(
                f"#{row['sample_num']:03d} [{stratum_short}] {id_txt}\n{q_preview}",
                fontsize=6.8,
                pad=3,
            )

        fig.suptitle(
            f"Phase 3 Train Annotation Review Contact Sheet {page_num}/{n_pages} "
            f"(Items #{first_num:03d}-#{last_num:03d}, seed={SEED})",
            fontsize=12,
        )
        fig.tight_layout()
        sheet_key = f"train_annotation_contact_sheet_{page_num:02d}"
        saved = save_figure(fig, fig_dir / sheet_key)
        fig_paths[sheet_key] = {ext: portable_relpath(p, output_root) for ext, p in saved.items()}

    return fig_paths


def export_sample(data_root: Path, output_root: Path) -> dict[str, Any]:
    """Export Phase 3 draft taxonomy, protocol, train sample, dev template, and numbered contact sheets.

    Only reads labeled splits (`train` then `dev`); never reads `devtest`. Exports draft
    materials and blank manual label columns so actual image reading and labeling happen separately.
    """
    data_root = Path(data_root)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    # 1. Load labeled splits strictly in order: train -> dev (devtest is never accessed in Phase 3).
    splits_data = load_all_splits(data_root, LABELED_SPLITS)

    # 2. Export draft taxonomy JSON and annotation protocol Markdown.
    ann_dir = annotations_dir(output_root)
    taxonomy = build_draft_taxonomy()
    p_tax = write_json(ann_dir / "taxonomy_draft.json", taxonomy)
    p_proto = ann_dir / "annotation_protocol_draft.md"
    p_proto.parent.mkdir(parents=True, exist_ok=True)
    p_proto.write_text(render_protocol_markdown(taxonomy), encoding="utf-8")

    # 3. Build train sample: 100 distinct random rows (seed=42, sorted by ID before sampling)
    #    + 20 distinct targeted lexical/length outliers.
    sorted_train = _sort_rows_by_id(splits_data["train"].rows)
    rng_train = random.Random(SEED)
    n_random = min(TRAIN_RANDOM_SAMPLE_SIZE, len(sorted_train))
    random_train = rng_train.sample(sorted_train, n_random)
    random_train.sort(key=lambda r: (normalize_id(r.get("id")), int(r["row_index"])))
    random_row_indices = {int(r["row_index"]) for r in random_train}

    remaining_train = [r for r in sorted_train if int(r["row_index"]) not in random_row_indices]
    targeted_outliers = _select_targeted_outliers(
        remaining_train,
        all_train_rows=sorted_train,
        target_total=TRAIN_TARGETED_OUTLIER_SIZE,
    )

    train_sample_rows: list[dict[str, Any]] = []
    sample_num = 1
    for r in random_train:
        row_out = {
            "sample_num": sample_num,
            "stratum": "random_seed42",
            "selection_reason": f"random_sample_seed{SEED}",
            "row_index": int(r["row_index"]),
            "id": r.get("id"),
            "image": r.get("image"),
            "question": r.get("question"),
            "answer": r.get("answer"),
            "question_tokens": len(tokenize_casefolded(r.get("question"))),
            "answer_tokens": len(tokenize_casefolded(r.get("answer"))),
        }
        for col in MANUAL_ANNOTATION_COLUMNS:
            row_out[col] = ""
        train_sample_rows.append(row_out)
        sample_num += 1

    for r, stratum_name, reason in targeted_outliers:
        row_out = {
            "sample_num": sample_num,
            "stratum": stratum_name,
            "selection_reason": reason,
            "row_index": int(r["row_index"]),
            "id": r.get("id"),
            "image": r.get("image"),
            "question": r.get("question"),
            "answer": r.get("answer"),
            "question_tokens": len(tokenize_casefolded(r.get("question"))),
            "answer_tokens": len(tokenize_casefolded(r.get("answer"))),
        }
        for col in MANUAL_ANNOTATION_COLUMNS:
            row_out[col] = ""
        train_sample_rows.append(row_out)
        sample_num += 1

    train_sample_cols = [
        "sample_num",
        "stratum",
        "selection_reason",
        "row_index",
        "id",
        "image",
        "question",
        "answer",
        "question_tokens",
        "answer_tokens",
        *MANUAL_ANNOTATION_COLUMNS,
    ]
    p_train_csv = write_csv(ann_dir / "train_sample.csv", train_sample_cols, train_sample_rows)

    # 4. Export frozen-taxonomy-compatible dev template from fixed deterministic sample (blank labels).
    sorted_dev = _sort_rows_by_id(splits_data["dev"].rows)
    rng_dev = random.Random(SEED)
    n_dev = min(DEV_TEMPLATE_SAMPLE_SIZE, len(sorted_dev))
    dev_sample = rng_dev.sample(sorted_dev, n_dev)
    dev_sample.sort(key=lambda r: (normalize_id(r.get("id")), int(r["row_index"])))

    dev_template_rows: list[dict[str, Any]] = []
    for idx, r in enumerate(dev_sample, start=1):
        row_out = {
            "sample_num": idx,
            "stratum": f"dev_fixed_sample_seed{SEED}",
            "taxonomy_version": "",
            "row_index": int(r["row_index"]),
            "id": r.get("id"),
            "image": r.get("image"),
            "question": r.get("question"),
            "answer": r.get("answer"),
            "question_tokens": len(tokenize_casefolded(r.get("question"))),
            "answer_tokens": len(tokenize_casefolded(r.get("answer"))),
        }
        for col in MANUAL_ANNOTATION_COLUMNS:
            row_out[col] = ""
        dev_template_rows.append(row_out)

    dev_template_cols = [
        "sample_num",
        "stratum",
        "taxonomy_version",
        "row_index",
        "id",
        "image",
        "question",
        "answer",
        "question_tokens",
        "answer_tokens",
        *MANUAL_ANNOTATION_COLUMNS,
    ]
    p_dev_csv = write_csv(ann_dir / "dev_template.csv", dev_template_cols, dev_template_rows)

    # 5. Render numbered train contact sheets for actual manual image review.
    contact_sheets = _render_train_contact_sheets(train_sample_rows, data_root, output_root)

    # Count strata and check image availability diagnostics on exported train sample.
    stratum_counts = dict(sorted(Counter(r["stratum"] for r in train_sample_rows).items()))
    train_sample_unsafe_paths = sum(
        1 for r in train_sample_rows if not validate_safe_image_path(r["image"], data_root).is_valid
    )
    train_sample_missing_files = 0
    for r in train_sample_rows:
        pr = validate_safe_image_path(r["image"], data_root)
        if pr.is_valid and (pr.resolved_path is None or not pr.resolved_path.is_file()):
            train_sample_missing_files += 1

    written_files = {
        "taxonomy_draft": portable_relpath(p_tax, output_root),
        "annotation_protocol_draft": portable_relpath(p_proto, output_root),
        "train_sample": portable_relpath(p_train_csv, output_root),
        "dev_template": portable_relpath(p_dev_csv, output_root),
    }

    methodology = {
        "splits_accessed": list(LABELED_SPLITS),
        "devtest_accessed": False,
        "train_sampling": f"Sort by normalized ID + row_index, sample {TRAIN_RANDOM_SAMPLE_SIZE} random rows with seed={SEED}, plus {TRAIN_TARGETED_OUTLIER_SIZE} disjoint targeted lexical/length outliers",
        "dev_template_sampling": f"Sort by normalized ID + row_index, fixed sample of {DEV_TEMPLATE_SAMPLE_SIZE} rows with seed={SEED} and blank labels awaiting frozen taxonomy",
        "contact_sheets": f"Numbered train review sheets ({CONTACT_SHEET_ROWS}x{CONTACT_SHEET_COLS}={CONTACT_SHEET_PER_PAGE} tiles/sheet), PDF + PNG at 300 dpi",
        "taxonomy_axes": {
            "domains": list(DOMAINS),
            "intents": list(INTENTS),
            "knowledge_dependencies": list(KNOWLEDGE_DEPENDENCIES),
        },
    }

    provenance = build_provenance(
        workflow="annotation",
        splits_data=splits_data,
        methodology=methodology,
        outputs={"annotations": written_files, "figures": contact_sheets},
    )
    p_prov = write_json(output_root / "annotation_provenance.json", provenance)

    summary = to_json_safe(
        {
            "workflow": "annotation",
            "seed": SEED,
            "splits": {
                "train": {
                    "coverage": {
                        "rows_expected": splits_data["train"].expected_rows,
                        "rows_actual": splits_data["train"].actual_rows,
                        "row_count_mismatch": splits_data["train"].actual_rows != splits_data["train"].expected_rows,
                        "exported_total": len(train_sample_rows),
                        "exported_random": n_random,
                        "exported_targeted_outliers": len(targeted_outliers),
                        "stratum_counts": stratum_counts,
                    },
                    "failures": {
                        "sample_unsafe_image_paths": train_sample_unsafe_paths,
                        "sample_missing_image_files": train_sample_missing_files,
                    },
                },
                "dev": {
                    "coverage": {
                        "rows_expected": splits_data["dev"].expected_rows,
                        "rows_actual": splits_data["dev"].actual_rows,
                        "row_count_mismatch": splits_data["dev"].actual_rows != splits_data["dev"].expected_rows,
                        "exported_template_rows": len(dev_template_rows),
                    },
                    "failures": {},
                },
            },
            "taxonomy": {
                "status": taxonomy["taxonomy_status"],
                "version": taxonomy["version"],
                "domains": list(DOMAINS),
                "intents": list(INTENTS),
                "knowledge_dependencies": list(KNOWLEDGE_DEPENDENCIES),
            },
            "outputs": {
                "provenance": portable_relpath(p_prov, output_root),
                "annotations": written_files,
                "figures": contact_sheets,
            },
        }
    )
    p_sum = write_json(output_root / "annotation_summary.json", summary)
    summary["outputs"]["summary"] = portable_relpath(p_sum, output_root)
    return summary
