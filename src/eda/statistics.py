"""Phase 1: Text, schema, duplication, cross-split overlap, and lexical EDA workflow."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from .common import (
    LABELED_SPLITS,
    SEED,
    SPLIT_ORDER,
    WORD_TOKEN_PATTERN,
    SplitData,
    build_provenance,
    comparison_figures_dir,
    comparison_tables_dir,
    compute_numeric_summary,
    load_all_splits,
    normalize_id,
    normalize_key,
    normalize_text,
    percentage_point_diff,
    portable_relpath,
    safe_ratio,
    save_figure,
    split_figures_dir,
    split_tables_dir,
    to_json_safe,
    tokenize_casefolded,
    unicode_char_length,
    validate_safe_image_path,
    write_csv,
    write_json,
)

# Rule-based initial question pattern definitions (evaluated on casefolded tokens).
YES_NO_AUXILIARIES: frozenset[str] = frozenset(
    {
        "is",
        "are",
        "was",
        "were",
        "do",
        "does",
        "did",
        "can",
        "could",
        "will",
        "would",
        "shall",
        "should",
        "has",
        "have",
        "had",
        "may",
        "might",
        "isn't",
        "aren't",
        "wasn't",
        "weren't",
        "don't",
        "doesn't",
        "didn't",
        "can't",
        "couldn't",
        "won't",
        "wouldn't",
    }
)

QUESTION_PATTERN_ORDER: tuple[str, ...] = (
    "yes_no",
    "wh_what",
    "wh_where",
    "wh_who",
    "wh_when",
    "wh_why",
    "wh_which",
    "wh_how_many_much",
    "wh_how_other",
    "imperative_or_other",
)

DEICTIC_CUES: frozenset[str] = frozenset(
    {"this", "that", "it", "these", "those", "here", "there", "thing", "object", "item"}
)

SUBJECTIVE_CUES: frozenset[str] = frozenset(
    {
        "best",
        "worst",
        "favorite",
        "favourite",
        "beautiful",
        "nice",
        "good",
        "bad",
        "main",
        "most",
        "probably",
        "likely",
        "seem",
        "seems",
        "appear",
        "appears",
        "mood",
        "feeling",
        "feel",
    }
)

HEDGED_ANSWER_PHRASES: tuple[str, ...] = (
    "unknown",
    "unclear",
    "not sure",
    "cannot tell",
    "can't tell",
    "maybe",
    "possibly",
    "probably",
    "n/a",
    "none",
    "unanswerable",
)

YES_NO_ANSWERS: frozenset[str] = frozenset({"yes", "no"})
_NUMERIC_ANSWER_RE: re.Pattern[str] = re.compile(r"^[+-]?\d+(?:[.,]\d+)?(?:\s*%)?$")
_COMPOUND_Q_RE: re.Pattern[str] = re.compile(
    r"\b(?:and\s+(?:what|where|who|when|why|how|which)|or\s+(?:is|are|does|do|what|where))\b",
    re.IGNORECASE,
)

AMBIGUITY_CAVEAT: str = (
    "Heuristic lexical indicators only; high-recall noisy proxies requiring manual visual "
    "inspection and not ground-truth ambiguity labels."
)


def classify_question_pattern(tokens: Sequence[str]) -> str:
    """Classify a casefolded token sequence into deterministic WH / Yes-No / Other rules."""
    if not tokens:
        return "imperative_or_other"
    first = tokens[0]
    second = tokens[1] if len(tokens) > 1 else ""
    if first in YES_NO_AUXILIARIES:
        return "yes_no"
    if first in {"what", "what's", "whats"}:
        return "wh_what"
    if first in {"where", "where's", "wheres"}:
        return "wh_where"
    if first in {"who", "whom", "whose", "who's", "whos"}:
        return "wh_who"
    if first in {"when", "when's", "whens"}:
        return "wh_when"
    if first in {"why", "why's", "whys"}:
        return "wh_why"
    if first == "which":
        return "wh_which"
    if first == "how":
        if second in {"many", "much"}:
            return "wh_how_many_much"
        return "wh_how_other"
    return "imperative_or_other"


def first_two_tokens_key(tokens: Sequence[str]) -> str:
    """Return canonical first-two-token prefix string."""
    if not tokens:
        return ""
    if len(tokens) == 1:
        return tokens[0]
    return f"{tokens[0]} {tokens[1]}"


def detect_ambiguity_flags(
    norm_question: str,
    q_tokens: Sequence[str],
    norm_answer_key: str | None = None,
    has_conflicting_answer: bool = False,
) -> list[str]:
    """Return deterministic heuristic ambiguity indicator tags for a question (and optional answer)."""
    flags: list[str] = []
    if not norm_question or not q_tokens:
        return flags

    if len(q_tokens) <= 3:
        flags.append("ultra_short_question")
    if len(q_tokens) <= 5 and any(tok in DEICTIC_CUES for tok in q_tokens):
        flags.append("deictic_underspecified")
    if any(tok in SUBJECTIVE_CUES for tok in q_tokens):
        flags.append("subjective_or_evaluative")
    if norm_question.count("?") >= 2 or bool(_COMPOUND_Q_RE.search(norm_question)):
        flags.append("compound_or_multi_part")
    if not norm_question.endswith("?"):
        flags.append("missing_question_mark")

    if norm_answer_key is not None and norm_answer_key != "":
        if any(
            norm_answer_key == phrase or phrase in norm_answer_key.split()
            for phrase in HEDGED_ANSWER_PHRASES
        ) or any(
            " " in phrase and phrase in norm_answer_key for phrase in HEDGED_ANSWER_PHRASES
        ):
            flags.append("hedged_or_unknown_answer")
    if has_conflicting_answer:
        flags.append("conflicting_duplicate_answer")
    return flags


def _audit_and_enrich_split(
    sd: SplitData,
    data_root: Path,
) -> dict[str, Any]:
    """Audit raw rows and compute normalized fields, tokens, lengths, and field issue counts."""
    is_labeled = sd.split in LABELED_SPLITS
    fields_to_audit = ("id", "image", "question", "answer") if is_labeled else ("id", "image", "question")

    field_counts: dict[str, dict[str, int]] = {
        field: {"total": sd.actual_rows, "null": 0, "blank": 0, "invalid": 0, "valid": 0}
        for field in fields_to_audit
    }
    row_issues: list[dict[str, Any]] = []
    enriched_rows: list[dict[str, Any]] = []

    for raw in sd.rows:
        row_idx = int(raw["row_index"])
        raw_id = raw.get("id")
        raw_image = raw.get("image")
        raw_question = raw.get("question")
        raw_answer = raw.get("answer") if is_labeled else None

        # Audit ID
        id_valid = False
        id_norm = ""
        if raw_id is None:
            field_counts["id"]["null"] += 1
            row_issues.append(
                {
                    "row_index": row_idx,
                    "id": "",
                    "field": "id",
                    "issue_type": "null",
                    "raw_value": "",
                    "detail": "id is null",
                }
            )
        elif isinstance(raw_id, bool) or not isinstance(raw_id, (str, int, np.integer)):
            field_counts["id"]["invalid"] += 1
            row_issues.append(
                {
                    "row_index": row_idx,
                    "id": str(raw_id),
                    "field": "id",
                    "issue_type": "invalid_type",
                    "raw_value": repr(raw_id),
                    "detail": f"unexpected type {type(raw_id).__name__}",
                }
            )
        else:
            id_norm = normalize_id(raw_id)
            if not id_norm:
                field_counts["id"]["blank"] += 1
                row_issues.append(
                    {
                        "row_index": row_idx,
                        "id": str(raw_id),
                        "field": "id",
                        "issue_type": "blank",
                        "raw_value": str(raw_id),
                        "detail": "id is blank after normalization",
                    }
                )
            else:
                id_valid = True
                field_counts["id"]["valid"] += 1

        id_display = id_norm if id_norm else ("" if raw_id is None else str(raw_id))

        # Audit image path
        path_res = validate_safe_image_path(raw_image, data_root)
        if path_res.is_valid:
            field_counts["image"]["valid"] += 1
        else:
            if path_res.reason == "null":
                field_counts["image"]["null"] += 1
                issue_type = "null"
            elif path_res.reason == "blank":
                field_counts["image"]["blank"] += 1
                issue_type = "blank"
            else:
                field_counts["image"]["invalid"] += 1
                issue_type = f"invalid_path:{path_res.reason}"
            row_issues.append(
                {
                    "row_index": row_idx,
                    "id": id_display,
                    "field": "image",
                    "issue_type": issue_type,
                    "raw_value": "" if raw_image is None else str(raw_image),
                    "detail": path_res.reason,
                }
            )

        # Audit question
        q_valid = False
        q_norm = ""
        q_key = ""
        q_tokens: list[str] = []
        q_chars = 0
        if raw_question is None:
            field_counts["question"]["null"] += 1
            row_issues.append(
                {
                    "row_index": row_idx,
                    "id": id_display,
                    "field": "question",
                    "issue_type": "null",
                    "raw_value": "",
                    "detail": "question is null",
                }
            )
        elif not isinstance(raw_question, str):
            field_counts["question"]["invalid"] += 1
            row_issues.append(
                {
                    "row_index": row_idx,
                    "id": id_display,
                    "field": "question",
                    "issue_type": "invalid_type",
                    "raw_value": repr(raw_question),
                    "detail": f"unexpected type {type(raw_question).__name__}",
                }
            )
        else:
            q_norm = normalize_text(raw_question)
            if not q_norm:
                field_counts["question"]["blank"] += 1
                row_issues.append(
                    {
                        "row_index": row_idx,
                        "id": id_display,
                        "field": "question",
                        "issue_type": "blank",
                        "raw_value": raw_question,
                        "detail": "question is blank after normalization",
                    }
                )
            else:
                q_valid = True
                q_key = normalize_key(raw_question)
                q_tokens = tokenize_casefolded(raw_question)
                q_chars = unicode_char_length(raw_question)
                field_counts["question"]["valid"] += 1

        # Audit answer (labeled splits only)
        a_valid = False
        a_norm = ""
        a_key = ""
        a_tokens: list[str] = []
        a_chars = 0
        if is_labeled:
            if raw_answer is None:
                field_counts["answer"]["null"] += 1
                row_issues.append(
                    {
                        "row_index": row_idx,
                        "id": id_display,
                        "field": "answer",
                        "issue_type": "null",
                        "raw_value": "",
                        "detail": "answer is null",
                    }
                )
            elif not isinstance(raw_answer, str):
                field_counts["answer"]["invalid"] += 1
                row_issues.append(
                    {
                        "row_index": row_idx,
                        "id": id_display,
                        "field": "answer",
                        "issue_type": "invalid_type",
                        "raw_value": repr(raw_answer),
                        "detail": f"unexpected type {type(raw_answer).__name__}",
                    }
                )
            else:
                a_norm = normalize_text(raw_answer)
                if not a_norm:
                    field_counts["answer"]["blank"] += 1
                    row_issues.append(
                        {
                            "row_index": row_idx,
                            "id": id_display,
                            "field": "answer",
                            "issue_type": "blank",
                            "raw_value": raw_answer,
                            "detail": "answer is blank after normalization",
                        }
                    )
                else:
                    a_valid = True
                    a_key = normalize_key(raw_answer)
                    a_tokens = tokenize_casefolded(raw_answer)
                    a_chars = unicode_char_length(raw_answer)
                    field_counts["answer"]["valid"] += 1

        enriched: dict[str, Any] = {
            "row_index": row_idx,
            "raw_id": raw_id,
            "id_norm": id_norm,
            "id_key": normalize_key(id_norm) if id_valid else "",
            "id_valid": id_valid,
            "raw_image": raw_image,
            "image_safe": path_res.normalized_rel_path or "",
            "image_valid": path_res.is_valid,
            "image_invalid_reason": "" if path_res.is_valid else path_res.reason,
            "raw_question": raw_question,
            "q_norm": q_norm,
            "q_key": q_key,
            "q_valid": q_valid,
            "q_tokens": q_tokens,
            "q_tok_len": len(q_tokens) if q_valid else None,
            "q_char_len": q_chars if q_valid else None,
            "q_pattern": classify_question_pattern(q_tokens) if q_valid else "",
            "q_prefix2": first_two_tokens_key(q_tokens) if q_valid else "",
            "q_ends_qmark": q_norm.endswith("?") if q_valid else False,
        }
        if is_labeled:
            enriched.update(
                {
                    "raw_answer": raw_answer,
                    "a_norm": a_norm,
                    "a_key": a_key,
                    "a_valid": a_valid,
                    "a_tokens": a_tokens,
                    "a_tok_len": len(a_tokens) if a_valid else None,
                    "a_char_len": a_chars if a_valid else None,
                }
            )
        enriched_rows.append(enriched)

    row_issues.sort(key=lambda r: (r["row_index"], r["field"], r["issue_type"]))
    return {
        "split": sd.split,
        "is_labeled": is_labeled,
        "field_counts": field_counts,
        "row_issues": row_issues,
        "rows": enriched_rows,
    }


def _compute_vocab_metrics(token_lists: Sequence[Sequence[str]]) -> tuple[dict[str, Any], Counter[str]]:
    """Compute vocabulary statistics and token frequency Counter."""
    counter: Counter[str] = Counter()
    total_tokens = 0
    for toks in token_lists:
        counter.update(toks)
        total_tokens += len(toks)
    vocab_size = len(counter)
    hapax = sum(1 for c in counter.values() if c == 1)
    top10 = sum(c for _, c in counter.most_common(10))
    top50 = sum(c for _, c in counter.most_common(50))
    stats = {
        "total_tokens": total_tokens,
        "vocab_size": vocab_size,
        "type_token_ratio": safe_ratio(vocab_size, total_tokens),
        "hapax_legomena_count": hapax,
        "hapax_ratio_of_vocab": safe_ratio(hapax, vocab_size),
        "top_10_token_coverage": safe_ratio(top10, total_tokens),
        "top_50_token_coverage": safe_ratio(top50, total_tokens),
    }
    return stats, counter


def _compute_answer_diversity(rows: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute answer concentration, entropy, and top answer frequencies for a labeled split."""
    valid_rows = [r for r in rows if r.get("a_valid")]
    n_valid = len(valid_rows)
    counts: Counter[str] = Counter()
    examples: dict[str, str] = {}
    yes_no_count = 0
    numeric_count = 0
    single_tok_count = 0

    for r in valid_rows:
        akey = r["a_key"]
        counts[akey] += 1
        if akey not in examples:
            examples[akey] = str(r["raw_answer"])
        if akey in YES_NO_ANSWERS:
            yes_no_count += 1
        if _NUMERIC_ANSWER_RE.match(akey):
            numeric_count += 1
        if len(r["a_tokens"]) == 1:
            single_tok_count += 1

    unique_n = len(counts)
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))

    entropy = 0.0
    if n_valid > 0:
        for _, c in ordered:
            p = c / n_valid
            entropy -= p * math.log2(p)
    max_entropy = math.log2(unique_n) if unique_n > 1 else 0.0
    norm_entropy = (entropy / max_entropy) if max_entropy > 0 else 0.0

    def _topk_share(k: int) -> float | None:
        if n_valid == 0:
            return None
        return sum(c for _, c in ordered[:k]) / n_valid

    singletons = sum(1 for _, c in ordered if c == 1)

    top_rows: list[dict[str, Any]] = []
    cum = 0
    for rank, (akey, cnt) in enumerate(ordered, start=1):
        cum += cnt
        top_rows.append(
            {
                "rank": rank,
                "normalized_answer": akey,
                "example_raw_answer": examples[akey],
                "count": cnt,
                "share": safe_ratio(cnt, n_valid),
                "cumulative_share": safe_ratio(cum, n_valid),
            }
        )

    diversity = {
        "valid_answer_rows": n_valid,
        "unique_normalized_answers": unique_n,
        "unique_answer_ratio": safe_ratio(unique_n, n_valid),
        "shannon_entropy_bits": entropy if n_valid > 0 else None,
        "normalized_entropy": norm_entropy if n_valid > 0 else None,
        "top1_share": _topk_share(1),
        "top5_share": _topk_share(5),
        "top10_share": _topk_share(10),
        "top20_share": _topk_share(20),
        "top50_share": _topk_share(50),
        "singleton_answer_count": singletons,
        "singleton_answer_share_of_unique": safe_ratio(singletons, unique_n),
        "singleton_answer_share_of_rows": safe_ratio(singletons, n_valid),
        "yes_no_answer_count": yes_no_count,
        "yes_no_answer_share": safe_ratio(yes_no_count, n_valid),
        "numeric_answer_count": numeric_count,
        "numeric_answer_share": safe_ratio(numeric_count, n_valid),
        "single_token_answer_count": single_tok_count,
        "single_token_answer_share": safe_ratio(single_tok_count, n_valid),
    }
    return diversity, top_rows


def _analyze_within_split_duplication(
    split: str,
    rows: Sequence[Mapping[str, Any]],
    is_labeled: bool,
) -> dict[str, Any]:
    """Analyze ID, question, path+question duplicates, conflicts, and image reuse."""
    by_id: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_q: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_img: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_pq: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)

    for r in rows:
        if r["id_valid"]:
            by_id[r["id_key"]].append(r)
        if r["q_valid"]:
            by_q[r["q_key"]].append(r)
        if r["image_valid"]:
            by_img[r["image_safe"]].append(r)
        if r["image_valid"] and r["q_valid"]:
            by_pq[(r["image_safe"], r["q_key"])].append(r)

    # 1. Duplicate IDs
    dup_id_rows: list[dict[str, Any]] = []
    dup_id_keys = 0
    for key in sorted(by_id):
        grp = by_id[key]
        if len(grp) > 1:
            dup_id_keys += 1
            for r in sorted(grp, key=lambda x: x["row_index"]):
                rec = {
                    "normalized_id": key,
                    "group_size": len(grp),
                    "row_index": r["row_index"],
                    "id": r["raw_id"],
                    "image": r["raw_image"],
                    "question": r["raw_question"],
                }
                if is_labeled:
                    rec["answer"] = r["raw_answer"]
                dup_id_rows.append(rec)

    # 2. Duplicate normalized questions (and separately repeated question on distinct paths)
    dup_q_rows: list[dict[str, Any]] = []
    dup_q_keys = 0
    repeated_q_distinct_paths_keys = 0
    rows_repeated_q_distinct_paths = 0
    for key in sorted(by_q):
        grp = by_q[key]
        if len(grp) > 1:
            dup_q_keys += 1
            distinct_paths = sorted({r["image_safe"] for r in grp if r["image_valid"]})
            is_distinct_paths = len(distinct_paths) >= 2
            if is_distinct_paths:
                repeated_q_distinct_paths_keys += 1
                rows_repeated_q_distinct_paths += len(grp)
            for r in sorted(grp, key=lambda x: x["row_index"]):
                rec = {
                    "normalized_question": key,
                    "group_size": len(grp),
                    "distinct_safe_paths": len(distinct_paths),
                    "repeated_across_distinct_paths": is_distinct_paths,
                    "row_index": r["row_index"],
                    "id": r["raw_id"],
                    "image": r["raw_image"],
                    "question": r["raw_question"],
                }
                if is_labeled:
                    rec["answer"] = r["raw_answer"]
                dup_q_rows.append(rec)

    # 3. Image reused with distinct questions + per-path QA counts
    per_path_rows: list[dict[str, Any]] = []
    reused_images_any = 0
    reused_images_distinct_q = 0
    rows_on_reused_images_distinct_q = 0
    qa_per_image_vals: list[int] = []
    for img_path in sorted(by_img):
        grp = by_img[img_path]
        distinct_qs = {r["q_key"] for r in grp if r["q_valid"]}
        qa_cnt = len(grp)
        qa_per_image_vals.append(qa_cnt)
        if qa_cnt >= 2:
            reused_images_any += 1
        if len(distinct_qs) >= 2:
            reused_images_distinct_q += 1
            rows_on_reused_images_distinct_q += qa_cnt
        per_path_rows.append(
            {
                "image": img_path,
                "qa_count": qa_cnt,
                "distinct_normalized_questions": len(distinct_qs),
                "reused_with_distinct_questions": len(distinct_qs) >= 2,
            }
        )

    # 4. Duplicate (path, normalized_question) pairs & conflicting answers (labeled only)
    dup_pq_rows: list[dict[str, Any]] = []
    conflict_rows: list[dict[str, Any]] = []
    conflicting_row_indices: set[int] = set()
    dup_pq_keys = 0
    rows_in_dup_pq = 0
    consistent_pq_keys = 0
    conflicting_pq_keys = 0
    rows_in_conflicting_pq = 0

    for pq_key in sorted(by_pq):
        grp = by_pq[pq_key]
        if len(grp) > 1:
            dup_pq_keys += 1
            rows_in_dup_pq += len(grp)
            img_path, q_key = pq_key
            distinct_answers: set[str] = set()
            has_conflict = False
            if is_labeled:
                distinct_answers = {r["a_key"] for r in grp if r.get("a_valid")}
                has_conflict = len(distinct_answers) > 1
                if has_conflict:
                    conflicting_pq_keys += 1
                    rows_in_conflicting_pq += len(grp)
                else:
                    consistent_pq_keys += 1

            for r in sorted(grp, key=lambda x: x["row_index"]):
                rec: dict[str, Any] = {
                    "image": img_path,
                    "normalized_question": q_key,
                    "group_size": len(grp),
                    "row_index": r["row_index"],
                    "id": r["raw_id"],
                    "raw_image": r["raw_image"],
                    "question": r["raw_question"],
                }
                if is_labeled:
                    rec["answer"] = r["raw_answer"]
                    rec["normalized_answer"] = r["a_key"]
                    rec["distinct_normalized_answers"] = len(distinct_answers)
                    rec["has_conflicting_answers"] = has_conflict
                dup_pq_rows.append(rec)
                if is_labeled and has_conflict:
                    conflicting_row_indices.add(int(r["row_index"]))
                    conflict_rows.append(rec)

    n_rows = len(rows)
    n_valid_imgs = len(by_img)
    n_valid_q_rows = sum(1 for r in rows if r["q_valid"])
    n_valid_pq_rows = sum(1 for r in rows if r["image_valid"] and r["q_valid"])

    summary = {
        "split": split,
        "total_rows": n_rows,
        "unique_valid_ids": len(by_id),
        "unique_safe_images": n_valid_imgs,
        "unique_normalized_questions": len(by_q),
        "unique_path_question_pairs": len(by_pq),
        "duplicate_id_keys": dup_id_keys,
        "duplicate_id_rows": len(dup_id_rows),
        "duplicate_question_keys": dup_q_keys,
        "duplicate_question_rows": len(dup_q_rows),
        "repeated_question_distinct_paths_keys": repeated_q_distinct_paths_keys,
        "repeated_question_distinct_paths_rows": rows_repeated_q_distinct_paths,
        "repeated_question_distinct_paths_row_share": safe_ratio(
            rows_repeated_q_distinct_paths, n_valid_q_rows
        ),
        "reused_images_any_count": reused_images_any,
        "reused_images_distinct_questions_count": reused_images_distinct_q,
        "reused_images_distinct_questions_image_share": safe_ratio(
            reused_images_distinct_q, n_valid_imgs
        ),
        "reused_images_distinct_questions_rows": rows_on_reused_images_distinct_q,
        "reused_images_distinct_questions_row_share": safe_ratio(
            rows_on_reused_images_distinct_q, n_rows
        ),
        "repeated_qa_path_question_keys": dup_pq_keys,
        "repeated_qa_path_question_rows": rows_in_dup_pq,
        "repeated_qa_path_question_row_share": safe_ratio(rows_in_dup_pq, n_valid_pq_rows),
        "qa_per_image_stats": compute_numeric_summary(qa_per_image_vals),
    }
    if is_labeled:
        summary.update(
            {
                "consistent_repeated_qa_keys": consistent_pq_keys,
                "conflicting_repeated_qa_keys": conflicting_pq_keys,
                "conflicting_repeated_qa_rows": rows_in_conflicting_pq,
                "conflicting_repeated_qa_row_share": safe_ratio(
                    rows_in_conflicting_pq, n_valid_pq_rows
                ),
            }
        )

    return {
        "summary": summary,
        "dup_id_rows": dup_id_rows,
        "dup_q_rows": dup_q_rows,
        "dup_pq_rows": dup_pq_rows,
        "conflict_rows": conflict_rows,
        "conflicting_row_indices": conflicting_row_indices,
        "per_path_rows": per_path_rows,
    }


def _compute_cross_split_overlaps(
    enriched_by_split: Mapping[str, Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute cross-split ID, image, question, and path+question overlaps for all split pairs."""
    overlap_types = ("id", "image", "question", "path_question")
    indexes: dict[str, dict[str, dict[str, list[Mapping[str, Any]]]]] = {}

    for split in SPLIT_ORDER:
        rows = enriched_by_split[split]["rows"]
        idx_map: dict[str, dict[str, list[Mapping[str, Any]]]] = {t: defaultdict(list) for t in overlap_types}
        for r in rows:
            if r["id_valid"]:
                idx_map["id"][r["id_key"]].append(r)
            if r["image_valid"]:
                idx_map["image"][r["image_safe"]].append(r)
            if r["q_valid"]:
                idx_map["question"][r["q_key"]].append(r)
            if r["image_valid"] and r["q_valid"]:
                idx_map["path_question"][f"{r['image_safe']} || {r['q_key']}"].append(r)
        indexes[split] = idx_map

    split_pairs = (("train", "dev"), ("train", "devtest"), ("dev", "devtest"))
    summary_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []

    for split_a, split_b in split_pairs:
        total_rows_a = len(enriched_by_split[split_a]["rows"])
        total_rows_b = len(enriched_by_split[split_b]["rows"])
        for otype in overlap_types:
            map_a = indexes[split_a][otype]
            map_b = indexes[split_b][otype]
            shared_keys = sorted(set(map_a.keys()) & set(map_b.keys()))
            rows_a_affected = sum(len(map_a[k]) for k in shared_keys)
            rows_b_affected = sum(len(map_b[k]) for k in shared_keys)

            summary_rows.append(
                {
                    "split_a": split_a,
                    "split_b": split_b,
                    "overlap_type": otype,
                    "overlap_distinct_keys": len(shared_keys),
                    "distinct_a": len(map_a),
                    "distinct_b": len(map_b),
                    "pct_of_a_distinct": safe_ratio(len(shared_keys), len(map_a)),
                    "pct_of_b_distinct": safe_ratio(len(shared_keys), len(map_b)),
                    "rows_in_a_affected": rows_a_affected,
                    "rows_in_b_affected": rows_b_affected,
                    "total_rows_a": total_rows_a,
                    "total_rows_b": total_rows_b,
                    "pct_of_a_rows": safe_ratio(rows_a_affected, total_rows_a),
                    "pct_of_b_rows": safe_ratio(rows_b_affected, total_rows_b),
                }
            )

            for key in shared_keys:
                grp_a = sorted(map_a[key], key=lambda x: x["row_index"])
                grp_b = sorted(map_b[key], key=lambda x: x["row_index"])
                detail_rows.append(
                    {
                        "overlap_type": otype,
                        "split_a": split_a,
                        "split_b": split_b,
                        "key": key,
                        "count_a": len(grp_a),
                        "count_b": len(grp_b),
                        "row_indices_a": ";".join(str(r["row_index"]) for r in grp_a),
                        "ids_a": ";".join(str(r["raw_id"]) for r in grp_a),
                        "row_indices_b": ";".join(str(r["row_index"]) for r in grp_b),
                        "ids_b": ";".join(str(r["raw_id"]) for r in grp_b),
                    }
                )

    return summary_rows, detail_rows


def _safe_hist(ax: plt.Axes, values: Sequence[float], label: str, color: str, bins: np.ndarray) -> None:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return
    ax.hist(arr, bins=bins, density=True, alpha=0.35, label=label, color=color, edgecolor=color, linewidth=0.8)


def _compute_bins(series_list: Sequence[Sequence[float]], max_bins: int = 30) -> np.ndarray:
    combined = [float(v) for seq in series_list for v in seq if v is not None and math.isfinite(float(v))]
    if not combined:
        return np.array([0.0, 1.0])
    lo = min(combined)
    hi = max(combined)
    if lo == hi:
        return np.array([lo - 0.5, hi + 0.5])
    # Clip visual upper tail at 99.5th percentile if very heavy-tailed while keeping max>=lo+1
    hi_vis = float(np.percentile(combined, 99.5))
    hi_use = max(hi_vis, lo + 1.0)
    n_bins = min(max_bins, max(5, int(math.ceil(hi_use - lo))))
    return np.linspace(lo, hi_use, n_bins + 1)


def _plot_text_length_distributions(
    enriched_by_split: Mapping[str, Mapping[str, Any]],
    train_p99: Mapping[str, float | None],
    output_root: Path,
) -> dict[str, Path]:
    """Chart 1: Question lengths across all splits and answer lengths for labeled splits only."""
    colors = {"train": "#1f77b4", "dev": "#ff7f0e", "devtest": "#2ca02c"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    q_tok = {s: [r["q_tok_len"] for r in enriched_by_split[s]["rows"] if r["q_tok_len"] is not None] for s in SPLIT_ORDER}
    q_chr = {s: [r["q_char_len"] for r in enriched_by_split[s]["rows"] if r["q_char_len"] is not None] for s in SPLIT_ORDER}
    a_tok = {s: [r["a_tok_len"] for r in enriched_by_split[s]["rows"] if r.get("a_tok_len") is not None] for s in LABELED_SPLITS}
    a_chr = {s: [r["a_char_len"] for r in enriched_by_split[s]["rows"] if r.get("a_char_len") is not None] for s in LABELED_SPLITS}

    panels = [
        (axes[0, 0], q_tok, SPLIT_ORDER, "Question Token Length", "Tokens", train_p99.get("question_tokens")),
        (axes[0, 1], q_chr, SPLIT_ORDER, "Question Unicode Character Length", "Characters", train_p99.get("question_chars")),
        (axes[1, 0], a_tok, LABELED_SPLITS, "Answer Token Length (Labeled Splits Only)", "Tokens", train_p99.get("answer_tokens")),
        (axes[1, 1], a_chr, LABELED_SPLITS, "Answer Unicode Character Length (Labeled Splits Only)", "Characters", train_p99.get("answer_chars")),
    ]

    for ax, data_map, splits, title, xlabel, p99_val in panels:
        bins = _compute_bins([data_map[s] for s in splits])
        for split in splits:
            _safe_hist(ax, data_map[split], split, colors[split], bins)
        if p99_val is not None and math.isfinite(p99_val):
            ax.axvline(p99_val, color="#d62728", linestyle="--", linewidth=1.2, label=f"Train P99 ({p99_val:.1f})")
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

    fig.suptitle("Phase 1: Text Length Distributions and Train P99 Thresholds", fontsize=13)
    fig.tight_layout()
    return save_figure(fig, comparison_figures_dir(output_root) / "text_length_distributions")


def _plot_question_patterns_and_prefixes(
    pattern_shares: Mapping[str, Mapping[str, float]],
    prefix_counts_by_split: Mapping[str, Counter[str]],
    valid_q_counts: Mapping[str, int],
    output_root: Path,
) -> dict[str, Path]:
    """Chart 2: Question WH/Yes-No patterns and top first-2-token prefixes across splits."""
    colors = {"train": "#1f77b4", "dev": "#ff7f0e", "devtest": "#2ca02c"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    y_pos = np.arange(len(QUESTION_PATTERN_ORDER))
    height = 0.26
    for idx, split in enumerate(SPLIT_ORDER):
        vals = [pattern_shares[split].get(pat, 0.0) * 100.0 for pat in QUESTION_PATTERN_ORDER]
        ax1.barh(y_pos + (idx - 1) * height, vals, height=height, label=split, color=colors[split], alpha=0.85)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([p.replace("_", " ") for p in QUESTION_PATTERN_ORDER], fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel("Share of Valid Questions (%)")
    ax1.set_title("Initial Question Pattern Rules")
    ax1.legend(fontsize=8)
    ax1.grid(axis="x", alpha=0.25)

    top_prefixes = [p for p, _ in prefix_counts_by_split["train"].most_common(12)]
    if top_prefixes:
        y_pos2 = np.arange(len(top_prefixes))
        for idx, split in enumerate(SPLIT_ORDER):
            denom = valid_q_counts[split]
            vals = [
                (prefix_counts_by_split[split].get(p, 0) / denom * 100.0) if denom else 0.0
                for p in top_prefixes
            ]
            ax2.barh(y_pos2 + (idx - 1) * height, vals, height=height, label=split, color=colors[split], alpha=0.85)
        ax2.set_yticks(y_pos2)
        ax2.set_yticklabels(top_prefixes, fontsize=9)
        ax2.invert_yaxis()
    else:
        ax2.text(0.5, 0.5, "No valid questions", ha="center", va="center", transform=ax2.transAxes)
    ax2.set_xlabel("Share of Valid Questions (%)")
    ax2.set_title("Top First-2-Token Prefixes (Train-Ordered)")
    ax2.legend(fontsize=8)
    ax2.grid(axis="x", alpha=0.25)

    fig.suptitle("Phase 1: Question Surface Patterns Across Splits", fontsize=13)
    fig.tight_layout()
    return save_figure(fig, comparison_figures_dir(output_root) / "question_patterns_and_prefixes")


def _plot_answer_concentration(
    top_answers_by_split: Mapping[str, list[dict[str, Any]]],
    output_root: Path,
) -> dict[str, Path]:
    """Chart 3: Answer concentration and cumulative tail coverage (labeled splits only)."""
    colors = {"train": "#1f77b4", "dev": "#ff7f0e"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    train_top = top_answers_by_split["train"][:15]
    dev_share_map = {r["normalized_answer"]: (r["share"] or 0.0) * 100.0 for r in top_answers_by_split["dev"]}

    if train_top:
        labels = [
            (r["normalized_answer"][:24] + "...") if len(r["normalized_answer"]) > 27 else r["normalized_answer"]
            for r in train_top
        ]
        y_pos = np.arange(len(train_top))
        h = 0.36
        train_vals = [(r["share"] or 0.0) * 100.0 for r in train_top]
        dev_vals = [dev_share_map.get(r["normalized_answer"], 0.0) for r in train_top]
        ax1.barh(y_pos - h / 2, train_vals, height=h, label="train", color=colors["train"], alpha=0.85)
        ax1.barh(y_pos + h / 2, dev_vals, height=h, label="dev", color=colors["dev"], alpha=0.85)
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(labels, fontsize=8.5)
        ax1.invert_yaxis()
    else:
        ax1.text(0.5, 0.5, "No valid answers", ha="center", va="center", transform=ax1.transAxes)
    ax1.set_xlabel("Share of Valid Answers (%)")
    ax1.set_title("Top 15 Normalized Answers (Train-Ordered)")
    ax1.legend(fontsize=8)
    ax1.grid(axis="x", alpha=0.25)

    for split in LABELED_SPLITS:
        rows = top_answers_by_split[split]
        if rows:
            ranks = [r["rank"] for r in rows]
            cum_pct = [(r["cumulative_share"] or 0.0) * 100.0 for r in rows]
            ax2.plot(ranks, cum_pct, label=f"{split} ({len(rows)} unique)", color=colors[split], linewidth=1.8)
    ax2.set_xscale("log")
    ax2.set_ylim(0, 105)
    ax2.set_xlabel("Answer Rank (Log Scale)")
    ax2.set_ylabel("Cumulative Share of Answer Rows (%)")
    ax2.set_title("Answer Long-Tail Cumulative Coverage")
    ax2.legend(fontsize=8)
    ax2.grid(True, which="both", alpha=0.25)

    fig.suptitle("Phase 1: Answer Frequency Concentration and Diversity (Labeled Splits)", fontsize=13)
    fig.tight_layout()
    return save_figure(fig, split_figures_dir(output_root, "train") / "answer_concentration_and_diversity")


def _plot_duplication_and_overlaps(
    dup_summaries: Mapping[str, Mapping[str, Any]],
    overlap_summary_rows: Sequence[Mapping[str, Any]],
    output_root: Path,
) -> dict[str, Path]:
    """Chart 4: Within-split reuse/duplication rates and cross-split overlap proportions."""
    colors = {"train": "#1f77b4", "dev": "#ff7f0e", "devtest": "#2ca02c"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    metrics = [
        ("repeated_question_distinct_paths_row_share", "Repeated Q\n(Distinct Paths)"),
        ("reused_images_distinct_questions_image_share", "Reused Images\n(Distinct Qs)"),
        ("repeated_qa_path_question_row_share", "Repeated\n(Path, Q) Rows"),
    ]
    x = np.arange(len(metrics))
    w = 0.25
    for idx, split in enumerate(SPLIT_ORDER):
        vals = [(dup_summaries[split].get(k) or 0.0) * 100.0 for k, _ in metrics]
        ax1.bar(x + (idx - 1) * w, vals, width=w, label=split, color=colors[split], alpha=0.85)
    ax1.set_xticks(x)
    ax1.set_xticklabels([label for _, label in metrics], fontsize=9)
    ax1.set_ylabel("Rate (%)")
    ax1.set_title("Within-Split Duplication and Image Reuse")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.25)

    pair_labels = [("train", "dev"), ("train", "devtest"), ("dev", "devtest")]
    otypes = ("id", "image", "question", "path_question")
    lookup = {(r["split_a"], r["split_b"], r["overlap_type"]): r for r in overlap_summary_rows}

    x2 = np.arange(len(otypes))
    w2 = 0.25
    pair_colors = ["#9467bd", "#d62728", "#8c564b"]
    for idx, (sa, sb) in enumerate(pair_labels):
        # Show overlap share relative to the smaller / target split (split_b) for clear leakage visibility
        vals = [((lookup[(sa, sb, ot)]["pct_of_b_distinct"] or 0.0) * 100.0) for ot in otypes]
        ax2.bar(x2 + (idx - 1) * w2, vals, width=w2, label=f"{sa} vs {sb} (% of {sb})", color=pair_colors[idx], alpha=0.85)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["ID", "Image Path", "Question", "Path + Q"], fontsize=9)
    ax2.set_ylabel("Overlap (% of Second Split Distinct Keys)")
    ax2.set_title("Cross-Split Overlap Rates")
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle("Phase 1: Within-Split Reuse and Cross-Split Overlap Diagnostics", fontsize=13)
    fig.tight_layout()
    return save_figure(fig, comparison_figures_dir(output_root) / "duplication_and_cross_split_overlaps")


def run(data_root: Path, output_root: Path) -> dict[str, Any]:
    """Execute Phase 1 text, schema, duplication, overlap, and lexical EDA workflow.

    Loads splits strictly in order `train` -> `dev` -> `devtest`. All fitted thresholds
    (such as P99 length thresholds) are estimated on `train` alone. `devtest` is loaded
    via strict column projection (`id`, `image`, `question`) and produces zero answer artifacts.
    """
    data_root = Path(data_root)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    # 1. Load splits in canonical order: train -> dev -> devtest.
    splits_data = load_all_splits(data_root, SPLIT_ORDER)

    # 2. Audit and enrich each split.
    enriched_by_split: dict[str, dict[str, Any]] = {}
    for split in SPLIT_ORDER:
        enriched_by_split[split] = _audit_and_enrich_split(splits_data[split], data_root)

    # 3. Schema audit and field audit comparison tables.
    schema_audit_rows: list[dict[str, Any]] = []
    field_audit_rows: list[dict[str, Any]] = []
    for split in SPLIT_ORDER:
        sd = splits_data[split]
        schema_audit_rows.append(
            {
                "split": split,
                "parquet_relpath": sd.parquet_relpath,
                "expected_rows": sd.expected_rows,
                "actual_rows": sd.actual_rows,
                "row_count_mismatch": sd.actual_rows != sd.expected_rows,
                "row_count_delta": sd.actual_rows - sd.expected_rows,
                "schema_columns": ";".join(f["name"] for f in sd.schema_fields),
                "schema_types": ";".join(f"{f['name']}:{f['type']}" for f in sd.schema_fields),
                "columns_read": ";".join(sd.columns_read),
                "missing_required_columns": ";".join(sd.missing_required_columns),
                "extra_columns": ";".join(sd.extra_columns),
            }
        )
        for field, cnts in enriched_by_split[split]["field_counts"].items():
            field_audit_rows.append(
                {
                    "split": split,
                    "field": field,
                    "total_rows": cnts["total"],
                    "null_count": cnts["null"],
                    "blank_count": cnts["blank"],
                    "invalid_count": cnts["invalid"],
                    "valid_count": cnts["valid"],
                    "valid_rate": safe_ratio(cnts["valid"], cnts["total"]),
                }
            )

    written_files: dict[str, str] = {}
    comp_tables = comparison_tables_dir(output_root)

    p_schema = write_csv(
        comp_tables / "schema_audit.csv",
        [
            "split",
            "parquet_relpath",
            "expected_rows",
            "actual_rows",
            "row_count_mismatch",
            "row_count_delta",
            "schema_columns",
            "schema_types",
            "columns_read",
            "missing_required_columns",
            "extra_columns",
        ],
        schema_audit_rows,
    )
    written_files["schema_audit"] = portable_relpath(p_schema, output_root)

    p_field = write_csv(
        comp_tables / "field_audit_summary.csv",
        ["split", "field", "total_rows", "null_count", "blank_count", "invalid_count", "valid_count", "valid_rate"],
        field_audit_rows,
    )
    written_files["field_audit_summary"] = portable_relpath(p_field, output_root)

    # 4. Per-split length statistics (fit P99 thresholds on TRAIN ONLY).
    length_stats_by_split: dict[str, dict[str, dict[str, Any]]] = {}
    all_length_rows: list[dict[str, Any]] = []

    for split in SPLIT_ORDER:
        rows = enriched_by_split[split]["rows"]
        is_labeled = split in LABELED_SPLITS
        q_tok_stats = compute_numeric_summary([r["q_tok_len"] for r in rows if r["q_tok_len"] is not None])
        q_chr_stats = compute_numeric_summary([r["q_char_len"] for r in rows if r["q_char_len"] is not None])
        split_len_map: dict[str, dict[str, Any]] = {
            "question_tokens": q_tok_stats,
            "question_chars": q_chr_stats,
        }
        split_len_rows = [
            {"split": split, "field": "question", "unit": "tokens", **q_tok_stats},
            {"split": split, "field": "question", "unit": "unicode_chars", **q_chr_stats},
        ]
        if is_labeled:
            a_tok_stats = compute_numeric_summary([r["a_tok_len"] for r in rows if r.get("a_tok_len") is not None])
            a_chr_stats = compute_numeric_summary([r["a_char_len"] for r in rows if r.get("a_char_len") is not None])
            split_len_map["answer_tokens"] = a_tok_stats
            split_len_map["answer_chars"] = a_chr_stats
            split_len_rows.extend(
                [
                    {"split": split, "field": "answer", "unit": "tokens", **a_tok_stats},
                    {"split": split, "field": "answer", "unit": "unicode_chars", **a_chr_stats},
                ]
            )
        length_stats_by_split[split] = split_len_map
        all_length_rows.extend(split_len_rows)

        p_len = write_csv(
            split_tables_dir(output_root, split) / f"{split}_length_stats.csv",
            ["split", "field", "unit", "count", "min", "max", "mean", "median", "pop_sd", "p5", "p25", "p75", "p95", "p99"],
            split_len_rows,
        )
        written_files[f"{split}_length_stats"] = portable_relpath(p_len, output_root)

    p_len_comp = write_csv(
        comp_tables / "length_stats_comparison.csv",
        ["split", "field", "unit", "count", "min", "max", "mean", "median", "pop_sd", "p5", "p25", "p75", "p95", "p99"],
        all_length_rows,
    )
    written_files["length_stats_comparison"] = portable_relpath(p_len_comp, output_root)

    # Train-only frozen P99 thresholds
    train_p99_thresholds: dict[str, float | None] = {
        "question_tokens": length_stats_by_split["train"]["question_tokens"]["p99"],
        "question_chars": length_stats_by_split["train"]["question_chars"]["p99"],
        "answer_tokens": length_stats_by_split["train"]["answer_tokens"]["p99"],
        "answer_chars": length_stats_by_split["train"]["answer_chars"]["p99"],
    }

    # 5. Within-split duplication, vocabulary, answer diversity, patterns, longest & ambiguity candidates.
    dup_results: dict[str, dict[str, Any]] = {}
    vocab_by_split: dict[str, dict[str, Any]] = {}
    answer_diversity_by_split: dict[str, dict[str, Any]] = {}
    top_answers_by_split: dict[str, list[dict[str, Any]]] = {}
    pattern_shares_by_split: dict[str, dict[str, float]] = {}
    prefix_counts_by_split: dict[str, Counter[str]] = {}
    valid_q_counts: dict[str, int] = {}
    longest_counts_by_split: dict[str, int] = {}
    ambiguity_counts_by_split: dict[str, int] = {}
    qmark_rate_by_split: dict[str, float | None] = {}
    overview_rows: list[dict[str, Any]] = []

    for split in SPLIT_ORDER:
        tdir = split_tables_dir(output_root, split)
        enr = enriched_by_split[split]
        rows = enr["rows"]
        is_labeled = split in LABELED_SPLITS

        # Row issues
        p_issues = write_csv(
            tdir / f"{split}_row_issues.csv",
            ["row_index", "id", "field", "issue_type", "raw_value", "detail"],
            enr["row_issues"],
        )
        written_files[f"{split}_row_issues"] = portable_relpath(p_issues, output_root)

        # Within-split duplication
        dup = _analyze_within_split_duplication(split, rows, is_labeled)
        dup_results[split] = dup

        p_qa_cnt = write_csv(
            tdir / f"{split}_image_qa_counts.csv",
            ["image", "qa_count", "distinct_normalized_questions", "reused_with_distinct_questions"],
            dup["per_path_rows"],
        )
        written_files[f"{split}_image_qa_counts"] = portable_relpath(p_qa_cnt, output_root)

        dup_id_cols = ["normalized_id", "group_size", "row_index", "id", "image", "question"] + (["answer"] if is_labeled else [])
        p_did = write_csv(tdir / f"{split}_duplicate_ids.csv", dup_id_cols, dup["dup_id_rows"])
        written_files[f"{split}_duplicate_ids"] = portable_relpath(p_did, output_root)

        dup_q_cols = [
            "normalized_question",
            "group_size",
            "distinct_safe_paths",
            "repeated_across_distinct_paths",
            "row_index",
            "id",
            "image",
            "question",
        ] + (["answer"] if is_labeled else [])
        p_dq = write_csv(tdir / f"{split}_duplicate_questions.csv", dup_q_cols, dup["dup_q_rows"])
        written_files[f"{split}_duplicate_questions"] = portable_relpath(p_dq, output_root)

        dup_pq_cols = [
            "image",
            "normalized_question",
            "group_size",
            "row_index",
            "id",
            "raw_image",
            "question",
        ] + (["answer", "normalized_answer", "distinct_normalized_answers", "has_conflicting_answers"] if is_labeled else [])
        p_dpq = write_csv(tdir / f"{split}_duplicate_path_questions.csv", dup_pq_cols, dup["dup_pq_rows"])
        written_files[f"{split}_duplicate_path_questions"] = portable_relpath(p_dpq, output_root)

        if is_labeled:
            p_conf = write_csv(tdir / f"{split}_conflicting_answers.csv", dup_pq_cols, dup["conflict_rows"])
            written_files[f"{split}_conflicting_answers"] = portable_relpath(p_conf, output_root)

        dup_sum_flat = {k: v for k, v in dup["summary"].items() if k != "qa_per_image_stats"}
        p_dsum = write_csv(tdir / f"{split}_duplication_summary.csv", list(dup_sum_flat.keys()), [dup_sum_flat])
        written_files[f"{split}_duplication_summary"] = portable_relpath(p_dsum, output_root)

        # Vocabulary
        q_vocab_stats, q_tok_counter = _compute_vocab_metrics([r["q_tokens"] for r in rows if r["q_valid"]])
        vocab_rows = [{"split": split, "field": "question", **q_vocab_stats}]
        vocab_by_split[split] = {"question": q_vocab_stats}

        top_q_toks = [
            {
                "rank": idx,
                "token": tok,
                "count": cnt,
                "share": safe_ratio(cnt, q_vocab_stats["total_tokens"]),
            }
            for idx, (tok, cnt) in enumerate(sorted(q_tok_counter.items(), key=lambda kv: (-kv[1], kv[0]))[:200], start=1)
        ]
        p_qtok = write_csv(tdir / f"{split}_top_question_tokens.csv", ["rank", "token", "count", "share"], top_q_toks)
        written_files[f"{split}_top_question_tokens"] = portable_relpath(p_qtok, output_root)

        if is_labeled:
            a_vocab_stats, a_tok_counter = _compute_vocab_metrics([r["a_tokens"] for r in rows if r.get("a_valid")])
            vocab_rows.append({"split": split, "field": "answer", **a_vocab_stats})
            vocab_by_split[split]["answer"] = a_vocab_stats

            top_a_toks = [
                {
                    "rank": idx,
                    "token": tok,
                    "count": cnt,
                    "share": safe_ratio(cnt, a_vocab_stats["total_tokens"]),
                }
                for idx, (tok, cnt) in enumerate(sorted(a_tok_counter.items(), key=lambda kv: (-kv[1], kv[0]))[:200], start=1)
            ]
            p_atok = write_csv(tdir / f"{split}_top_answer_tokens.csv", ["rank", "token", "count", "share"], top_a_toks)
            written_files[f"{split}_top_answer_tokens"] = portable_relpath(p_atok, output_root)

            ans_div, top_ans = _compute_answer_diversity(rows)
            answer_diversity_by_split[split] = ans_div
            top_answers_by_split[split] = top_ans

            p_tans = write_csv(
                tdir / f"{split}_top_answers.csv",
                ["rank", "normalized_answer", "example_raw_answer", "count", "share", "cumulative_share"],
                top_ans[:200],
            )
            written_files[f"{split}_top_answers"] = portable_relpath(p_tans, output_root)

            p_adiv = write_csv(
                tdir / f"{split}_answer_diversity.csv",
                ["split", *ans_div.keys()],
                [{"split": split, **ans_div}],
            )
            written_files[f"{split}_answer_diversity"] = portable_relpath(p_adiv, output_root)

        p_vocab = write_csv(
            tdir / f"{split}_vocabulary_stats.csv",
            [
                "split",
                "field",
                "total_tokens",
                "vocab_size",
                "type_token_ratio",
                "hapax_legomena_count",
                "hapax_ratio_of_vocab",
                "top_10_token_coverage",
                "top_50_token_coverage",
            ],
            vocab_rows,
        )
        written_files[f"{split}_vocabulary_stats"] = portable_relpath(p_vocab, output_root)

        # Initial question patterns & prefixes
        valid_q_rows = [r for r in rows if r["q_valid"]]
        valid_q_counts[split] = len(valid_q_rows)
        pat_counter = Counter(r["q_pattern"] for r in valid_q_rows)
        pref_counter = Counter(r["q_prefix2"] for r in valid_q_rows if r["q_prefix2"])
        prefix_counts_by_split[split] = pref_counter

        qmark_count = sum(1 for r in valid_q_rows if r["q_ends_qmark"])
        qmark_rate_by_split[split] = safe_ratio(qmark_count, len(valid_q_rows))

        pattern_rows: list[dict[str, Any]] = []
        pattern_shares_by_split[split] = {}
        for pat in QUESTION_PATTERN_ORDER:
            cnt = pat_counter.get(pat, 0)
            share = safe_ratio(cnt, len(valid_q_rows))
            pattern_shares_by_split[split][pat] = share or 0.0
            pattern_rows.append(
                {
                    "split": split,
                    "pattern": pat,
                    "count": cnt,
                    "valid_questions": len(valid_q_rows),
                    "share": share,
                }
            )
        p_pat = write_csv(
            tdir / f"{split}_question_patterns.csv",
            ["split", "pattern", "count", "valid_questions", "share"],
            pattern_rows,
        )
        written_files[f"{split}_question_patterns"] = portable_relpath(p_pat, output_root)

        prefix_rows = [
            {
                "split": split,
                "rank": idx,
                "first_two_tokens": pref,
                "count": cnt,
                "valid_questions": len(valid_q_rows),
                "share": safe_ratio(cnt, len(valid_q_rows)),
            }
            for idx, (pref, cnt) in enumerate(sorted(pref_counter.items(), key=lambda kv: (-kv[1], kv[0]))[:100], start=1)
        ]
        p_pref = write_csv(
            tdir / f"{split}_question_prefixes.csv",
            ["split", "rank", "first_two_tokens", "count", "valid_questions", "share"],
            prefix_rows,
        )
        written_files[f"{split}_question_prefixes"] = portable_relpath(p_pref, output_root)

        # Prioritized longest candidates using frozen TRAIN P99 thresholds
        q_tok_p99 = train_p99_thresholds["question_tokens"]
        q_chr_p99 = train_p99_thresholds["question_chars"]
        a_tok_p99 = train_p99_thresholds["answer_tokens"]
        a_chr_p99 = train_p99_thresholds["answer_chars"]

        longest_candidates: list[dict[str, Any]] = []
        for r in rows:
            triggers: list[str] = []
            ratios: list[float] = []
            if q_tok_p99 is not None and r["q_tok_len"] is not None and r["q_tok_len"] >= q_tok_p99:
                triggers.append("question_tokens>=train_p99")
                ratios.append(r["q_tok_len"] / max(q_tok_p99, 1.0))
            if q_chr_p99 is not None and r["q_char_len"] is not None and r["q_char_len"] >= q_chr_p99:
                triggers.append("question_chars>=train_p99")
                ratios.append(r["q_char_len"] / max(q_chr_p99, 1.0))
            if is_labeled:
                if a_tok_p99 is not None and r.get("a_tok_len") is not None and r["a_tok_len"] >= a_tok_p99:
                    triggers.append("answer_tokens>=train_p99")
                    ratios.append(r["a_tok_len"] / max(a_tok_p99, 1.0))
                if a_chr_p99 is not None and r.get("a_char_len") is not None and r["a_char_len"] >= a_chr_p99:
                    triggers.append("answer_chars>=train_p99")
                    ratios.append(r["a_char_len"] / max(a_chr_p99, 1.0))
            if triggers:
                cand: dict[str, Any] = {
                    "priority_score": max(ratios),
                    "trigger_reasons": ";".join(triggers),
                    "row_index": r["row_index"],
                    "id": r["raw_id"],
                    "image": r["raw_image"],
                    "question_tokens": r["q_tok_len"],
                    "question_chars": r["q_char_len"],
                    "question": r["raw_question"],
                }
                if is_labeled:
                    cand["answer_tokens"] = r.get("a_tok_len")
                    cand["answer_chars"] = r.get("a_char_len")
                    cand["answer"] = r.get("raw_answer")
                longest_candidates.append(cand)

        longest_candidates.sort(key=lambda x: (-x["priority_score"], x["row_index"]))
        longest_counts_by_split[split] = len(longest_candidates)
        longest_cols = [
            "priority_score",
            "trigger_reasons",
            "row_index",
            "id",
            "image",
            "question_tokens",
            "question_chars",
            "question",
        ] + (["answer_tokens", "answer_chars", "answer"] if is_labeled else [])
        p_long = write_csv(tdir / f"{split}_longest_candidates.csv", longest_cols, longest_candidates)
        written_files[f"{split}_longest_candidates"] = portable_relpath(p_long, output_root)

        # Heuristic ambiguity candidates with explicit caveat
        conflict_idx_set = dup["conflicting_row_indices"]
        ambiguity_candidates: list[dict[str, Any]] = []
        for r in rows:
            if not r["q_valid"]:
                continue
            flags = detect_ambiguity_flags(
                r["q_norm"],
                r["q_tokens"],
                norm_answer_key=r["a_key"] if is_labeled and r.get("a_valid") else None,
                has_conflicting_answer=(r["row_index"] in conflict_idx_set) if is_labeled else False,
            )
            if flags:
                cand = {
                    "flag_count": len(flags),
                    "heuristic_flags": ";".join(flags),
                    "row_index": r["row_index"],
                    "id": r["raw_id"],
                    "image": r["raw_image"],
                    "question": r["raw_question"],
                    "caveat": AMBIGUITY_CAVEAT,
                }
                if is_labeled:
                    cand["answer"] = r["raw_answer"]
                ambiguity_candidates.append(cand)

        ambiguity_candidates.sort(key=lambda x: (-x["flag_count"], x["row_index"]))
        ambiguity_counts_by_split[split] = len(ambiguity_candidates)
        amb_cols = [
            "flag_count",
            "heuristic_flags",
            "row_index",
            "id",
            "image",
            "question",
        ] + (["answer"] if is_labeled else []) + ["caveat"]
        p_amb = write_csv(tdir / f"{split}_ambiguity_candidates.csv", amb_cols, ambiguity_candidates)
        written_files[f"{split}_ambiguity_candidates"] = portable_relpath(p_amb, output_root)

        # Split overview row
        overview_rows.append(
            {
                "split": split,
                "expected_rows": splits_data[split].expected_rows,
                "actual_rows": splits_data[split].actual_rows,
                "row_count_mismatch": splits_data[split].actual_rows != splits_data[split].expected_rows,
                "row_issue_events": len(enr["row_issues"]),
                "unique_valid_ids": dup["summary"]["unique_valid_ids"],
                "unique_safe_images": dup["summary"]["unique_safe_images"],
                "unique_normalized_questions": dup["summary"]["unique_normalized_questions"],
                "unique_normalized_answers": answer_diversity_by_split[split]["unique_normalized_answers"] if is_labeled else None,
                "qa_per_image_mean": dup["summary"]["qa_per_image_stats"]["mean"],
                "qa_per_image_median": dup["summary"]["qa_per_image_stats"]["median"],
                "question_tokens_mean": length_stats_by_split[split]["question_tokens"]["mean"],
                "question_tokens_median": length_stats_by_split[split]["question_tokens"]["median"],
                "answer_tokens_mean": length_stats_by_split[split]["answer_tokens"]["mean"] if is_labeled else None,
                "answer_tokens_median": length_stats_by_split[split]["answer_tokens"]["median"] if is_labeled else None,
                "repeated_question_distinct_paths_keys": dup["summary"]["repeated_question_distinct_paths_keys"],
                "reused_images_distinct_questions_count": dup["summary"]["reused_images_distinct_questions_count"],
                "repeated_qa_path_question_keys": dup["summary"]["repeated_qa_path_question_keys"],
                "conflicting_repeated_qa_keys": dup["summary"].get("conflicting_repeated_qa_keys") if is_labeled else None,
                "longest_candidates_count": longest_counts_by_split[split],
                "ambiguity_candidates_count": ambiguity_counts_by_split[split],
            }
        )

    p_overview = write_csv(comp_tables / "split_overview.csv", list(overview_rows[0].keys()), overview_rows)
    written_files["split_overview"] = portable_relpath(p_overview, output_root)

    # 6. Cross-split overlap summary and details.
    overlap_summary_rows, overlap_detail_rows = _compute_cross_split_overlaps(enriched_by_split)
    p_ov_sum = write_csv(
        comp_tables / "cross_split_overlap_summary.csv",
        [
            "split_a",
            "split_b",
            "overlap_type",
            "overlap_distinct_keys",
            "distinct_a",
            "distinct_b",
            "pct_of_a_distinct",
            "pct_of_b_distinct",
            "rows_in_a_affected",
            "rows_in_b_affected",
            "total_rows_a",
            "total_rows_b",
            "pct_of_a_rows",
            "pct_of_b_rows",
        ],
        overlap_summary_rows,
    )
    written_files["cross_split_overlap_summary"] = portable_relpath(p_ov_sum, output_root)

    p_ov_det = write_csv(
        comp_tables / "cross_split_overlap_details.csv",
        [
            "overlap_type",
            "split_a",
            "split_b",
            "key",
            "count_a",
            "count_b",
            "row_indices_a",
            "ids_a",
            "row_indices_b",
            "ids_b",
        ],
        overlap_detail_rows,
    )
    written_files["cross_split_overlap_details"] = portable_relpath(p_ov_det, output_root)

    # 7. Split proportion & percentage-point (pp) comparison table.
    metric_comparison_rows: list[dict[str, Any]] = []

    def _add_prop_metric(name: str, values_by_split: Mapping[str, float | None], labeled_only: bool = False) -> None:
        v_tr = values_by_split.get("train")
        v_dv = values_by_split.get("dev")
        v_dt = None if labeled_only else values_by_split.get("devtest")
        metric_comparison_rows.append(
            {
                "metric": name,
                "metric_type": "proportion",
                "scope": "labeled_only" if labeled_only else "all_splits",
                "train": v_tr,
                "dev": v_dv,
                "devtest": v_dt,
                "dev_minus_train_pp": percentage_point_diff(v_dv, v_tr),
                "devtest_minus_train_pp": None if labeled_only else percentage_point_diff(v_dt, v_tr),
                "devtest_minus_dev_pp": None if labeled_only else percentage_point_diff(v_dt, v_dv),
            }
        )

    for fld in ("id", "image", "question"):
        _add_prop_metric(
            f"valid_rate_{fld}",
            {
                s: safe_ratio(
                    enriched_by_split[s]["field_counts"][fld]["valid"],
                    enriched_by_split[s]["field_counts"][fld]["total"],
                )
                for s in SPLIT_ORDER
            },
        )
    _add_prop_metric(
        "valid_rate_answer",
        {
            s: safe_ratio(
                enriched_by_split[s]["field_counts"]["answer"]["valid"],
                enriched_by_split[s]["field_counts"]["answer"]["total"],
            )
            for s in LABELED_SPLITS
        },
        labeled_only=True,
    )

    _add_prop_metric("question_ends_with_qmark_rate", qmark_rate_by_split)
    _add_prop_metric(
        "repeated_question_distinct_paths_row_share",
        {s: dup_results[s]["summary"]["repeated_question_distinct_paths_row_share"] for s in SPLIT_ORDER},
    )
    _add_prop_metric(
        "reused_images_distinct_questions_image_share",
        {s: dup_results[s]["summary"]["reused_images_distinct_questions_image_share"] for s in SPLIT_ORDER},
    )
    _add_prop_metric(
        "repeated_qa_path_question_row_share",
        {s: dup_results[s]["summary"]["repeated_qa_path_question_row_share"] for s in SPLIT_ORDER},
    )
    _add_prop_metric(
        "longest_candidates_train_p99_row_share",
        {s: safe_ratio(longest_counts_by_split[s], splits_data[s].actual_rows) for s in SPLIT_ORDER},
    )
    _add_prop_metric(
        "ambiguity_heuristic_candidates_row_share",
        {s: safe_ratio(ambiguity_counts_by_split[s], valid_q_counts[s]) for s in SPLIT_ORDER},
    )

    for pat in QUESTION_PATTERN_ORDER:
        _add_prop_metric(
            f"question_pattern_{pat}_share",
            {s: pattern_shares_by_split[s].get(pat) for s in SPLIT_ORDER},
        )

    # Labeled-only answer diversity proportion comparisons
    for ans_metric in (
        "unique_answer_ratio",
        "top1_share",
        "top10_share",
        "singleton_answer_share_of_rows",
        "yes_no_answer_share",
        "numeric_answer_share",
        "single_token_answer_share",
    ):
        _add_prop_metric(
            f"answer_{ans_metric}",
            {s: answer_diversity_by_split[s].get(ans_metric) for s in LABELED_SPLITS},
            labeled_only=True,
        )

    p_mcomp = write_csv(
        comp_tables / "split_metric_comparison.csv",
        [
            "metric",
            "metric_type",
            "scope",
            "train",
            "dev",
            "devtest",
            "dev_minus_train_pp",
            "devtest_minus_train_pp",
            "devtest_minus_dev_pp",
        ],
        metric_comparison_rows,
    )
    written_files["split_metric_comparison"] = portable_relpath(p_mcomp, output_root)

    # 8. Generate 4 meaningful matplotlib charts (PDF + PNG @ 300 dpi).
    fig_paths: dict[str, dict[str, str]] = {}
    chart_outputs = {
        "text_length_distributions": _plot_text_length_distributions(enriched_by_split, train_p99_thresholds, output_root),
        "question_patterns_and_prefixes": _plot_question_patterns_and_prefixes(
            pattern_shares_by_split, prefix_counts_by_split, valid_q_counts, output_root
        ),
        "answer_concentration_and_diversity": _plot_answer_concentration(top_answers_by_split, output_root),
        "duplication_and_cross_split_overlaps": _plot_duplication_and_overlaps(
            {s: dup_results[s]["summary"] for s in SPLIT_ORDER}, overlap_summary_rows, output_root
        ),
    }
    for name, fdict in chart_outputs.items():
        fig_paths[name] = {ext: portable_relpath(p, output_root) for ext, p in fdict.items()}

    # 9. Build JSON-serializable summary and provenance.
    split_summaries: dict[str, Any] = {}
    for split in SPLIT_ORDER:
        sd = splits_data[split]
        enr = enriched_by_split[split]
        is_labeled = split in LABELED_SPLITS
        coverage: dict[str, Any] = {
            "rows_expected": sd.expected_rows,
            "rows_actual": sd.actual_rows,
            "row_count_mismatch": sd.actual_rows != sd.expected_rows,
            "valid_id_rows": enr["field_counts"]["id"]["valid"],
            "valid_image_path_rows": enr["field_counts"]["image"]["valid"],
            "valid_question_rows": enr["field_counts"]["question"]["valid"],
            "unique_valid_ids": dup_results[split]["summary"]["unique_valid_ids"],
            "unique_safe_image_paths": dup_results[split]["summary"]["unique_safe_images"],
            "unique_normalized_questions": dup_results[split]["summary"]["unique_normalized_questions"],
            "unique_path_question_pairs": dup_results[split]["summary"]["unique_path_question_pairs"],
        }
        if is_labeled:
            coverage["valid_answer_rows"] = enr["field_counts"]["answer"]["valid"]
            coverage["unique_normalized_answers"] = answer_diversity_by_split[split]["unique_normalized_answers"]

        split_entry: dict[str, Any] = {
            "coverage": coverage,
            "failures": {
                "missing_required_columns": sd.missing_required_columns,
                "field_issue_counts": {
                    fld: {
                        "null": cnts["null"],
                        "blank": cnts["blank"],
                        "invalid": cnts["invalid"],
                    }
                    for fld, cnts in enr["field_counts"].items()
                },
                "total_row_issue_events": len(enr["row_issues"]),
            },
            "duplication": dup_results[split]["summary"],
            "length_stats": length_stats_by_split[split],
            "vocabulary": vocab_by_split[split],
            "question_patterns": pattern_shares_by_split[split],
            "question_ends_with_qmark_rate": qmark_rate_by_split[split],
            "longest_candidates_count": longest_counts_by_split[split],
            "ambiguity_candidates_count": ambiguity_counts_by_split[split],
        }
        if is_labeled:
            split_entry["answer_diversity"] = answer_diversity_by_split[split]
        split_summaries[split] = split_entry

    methodology = {
        "text_normalization": "Unicode NFKC + collapse whitespace + strip; casefold for distincts/duplicates",
        "word_token_regex": WORD_TOKEN_PATTERN,
        "char_length_definition": "Unicode code-point count on NFKC whitespace-normalized text",
        "length_sd_definition": "Population standard deviation (ddof=0)",
        "train_p99_thresholds_frozen": train_p99_thresholds,
        "ambiguity_heuristics_caveat": AMBIGUITY_CAVEAT,
        "devtest_isolation": "Strict Arrow column projection (id, image, question); zero answer artifacts",
    }

    provenance = build_provenance(
        workflow="statistics",
        splits_data=splits_data,
        methodology=methodology,
        outputs={"tables": written_files, "figures": fig_paths},
    )
    p_prov = write_json(output_root / "statistics_provenance.json", provenance)

    summary = to_json_safe(
        {
            "workflow": "statistics",
            "seed": SEED,
            "train_p99_thresholds": train_p99_thresholds,
            "ambiguity_caveat": AMBIGUITY_CAVEAT,
            "splits": split_summaries,
            "cross_split_overlaps": overlap_summary_rows,
            "outputs": {
                "provenance": portable_relpath(p_prov, output_root),
                "tables": written_files,
                "figures": fig_paths,
            },
        }
    )
    p_sum = write_json(output_root / "statistics_summary.json", summary)
    summary["outputs"]["summary"] = portable_relpath(p_sum, output_root)
    return summary
