"""Focused pytest suite for Phase 1-3 EDA core utilities and end-to-end synthetic workflows."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from src.eda import annotation, common, images, statistics


def _make_pattern_image(width: int, height: int, seed: int, brightness_shift: int = 0) -> Image.Image:
    """Create a deterministic textured RGB image suitable for DCT pHash and Laplacian checks."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    base = (
        90.0
        + 45.0 * np.sin(xx * 0.14 + seed)
        + 45.0 * np.cos(yy * 0.11 + seed * 0.7)
        + rng.normal(0.0, 12.0, size=(height, width))
        + float(brightness_shift)
    )
    arr = np.clip(base, 0, 255).astype(np.uint8)
    rgb = np.stack([arr, np.clip(arr.astype(np.int16) + 10, 0, 255).astype(np.uint8), arr], axis=-1)
    return Image.fromarray(rgb, mode="RGB")


def _write_parquet(path: Path, columns: dict[str, list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(columns)
    pq.write_table(table, path)


def _read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), list(reader)


# ---------------------------------------------------------------------------
# 1. Text normalization & Unicode word tokenization
# ---------------------------------------------------------------------------


def test_text_normalization_and_unicode_tokenization() -> None:
    # NFKC compatibility decomposition + whitespace collapse
    raw = "  \u00a0What\u2019s\t\nthe\n  ﬁrst   \uff21\uff22\uff23  dish?  "
    assert common.normalize_text(raw) == "What’s the first ABC dish?"
    assert common.normalize_key("  Straße\tCAFÉ  ") == "strasse café"

    # Unicode word regex handles contractions, hyphens, digits, non-ASCII letters, and drops underscores/punctuation
    tokens = common.tokenize_casefolded("Don't eat well-known_food, café 2024?!")
    assert tokens == ["don't", "eat", "well-known", "food", "café", "2024"]
    assert common.unicode_char_length("  a\u00a0\tb  ") == 3
    assert common.normalize_text(None) == ""
    assert common.tokenize_casefolded("   ") == []


# ---------------------------------------------------------------------------
# 2. Safe image path validation
# ---------------------------------------------------------------------------


def test_safe_image_path_validation(tmp_path: Path) -> None:
    images_dir = tmp_path / "images"
    images_dir.mkdir(parents=True)

    valid = common.validate_safe_image_path("images/sample_01.jpg", tmp_path)
    assert valid.is_valid is True
    assert valid.normalized_rel_path == "images/sample_01.jpg"
    assert valid.resolved_path == (images_dir / "sample_01.jpg").resolve()

    invalid_cases = [
        None,
        12345,
        "",
        "   ",
        " images/sample_01.jpg",
        "images/sample_01.jpg ",
        "../images/sample_01.jpg",
        "images/../secret.jpg",
        "images/sub/sample_01.jpg",
        "images\\sample_01.jpg",
        "/images/sample_01.jpg",
        "C:/images/sample_01.jpg",
        "images/.",
        "images/..",
        "other/sample_01.jpg",
        "images/bad\x00name.jpg",
        "images/bad\nname.jpg",
    ]
    for bad in invalid_cases:
        res = common.validate_safe_image_path(bad, tmp_path)
        assert res.is_valid is False, f"Expected rejection for {bad!r}"
        assert res.normalized_rel_path is None
        assert res.resolved_path is None


def test_safe_image_path_rejects_escaping_symlink(tmp_path: Path) -> None:
    images_dir = tmp_path / "images"
    images_dir.mkdir(parents=True)
    outside = tmp_path / "outside.jpg"
    outside.write_bytes(b"secret")
    link = images_dir / "escape.jpg"
    try:
        os.symlink(outside, link)
    except OSError:
        pytest.skip("Symlink creation requires elevated privileges on this OS")

    res = common.validate_safe_image_path("images/escape.jpg", tmp_path)
    assert res.is_valid is False
    assert res.reason == "resolves_outside_images_dir"


# ---------------------------------------------------------------------------
# 3. 64-bit pHash & exact 7-block candidate boundary (Hamming <= 6 vs 7)
# ---------------------------------------------------------------------------


def test_phash_candidate_search_exact_boundary() -> None:
    base_hash = 0x123456789ABCDEF0

    # Flip 1 bit in each of the first 6 disjoint blocks (distance == 6, only block 6 matches)
    mask_6_blocks = 0
    for shift, _ in images.PHASH_BLOCK_SPECS[:6]:
        mask_6_blocks |= 1 << shift
    h_dist6_first6 = base_hash ^ mask_6_blocks
    assert images.hamming_distance64(base_hash, h_dist6_first6) == 6

    # Flip 1 bit in each of the last 6 disjoint blocks (distance == 6, only block 0 matches)
    mask_last6 = 0
    for shift, _ in images.PHASH_BLOCK_SPECS[1:]:
        mask_last6 |= 1 << shift
    h_dist6_last6 = base_hash ^ mask_last6
    assert images.hamming_distance64(base_hash, h_dist6_last6) == 6

    # Flip 1 bit in ALL 7 disjoint blocks (distance == 7 -> MUST NOT match for max_hamming=6)
    mask_7_blocks = 0
    for shift, _ in images.PHASH_BLOCK_SPECS:
        mask_7_blocks |= 1 << shift
    h_dist7 = base_hash ^ mask_7_blocks
    assert images.hamming_distance64(base_hash, h_dist7) == 7

    # Also test distance 0 across distinct sha256 AND skipping identical sha256
    items = [
        ("sha_base", base_hash),
        ("sha_base", base_hash),  # exact same sha256 -> deduplicated / skipped
        ("sha_same_phash", base_hash),  # distinct sha256, d=0 -> included
        ("sha_d6_a", h_dist6_first6),  # d=6 -> included
        ("sha_d6_b", h_dist6_last6),  # d=6 -> included
        ("sha_d7", h_dist7),  # d=7 -> excluded from base_hash
    ]

    found = images.find_phash_near_duplicates(items, max_hamming=6)
    pair_map = {(a, b): d for a, b, d in found}

    # Verify exact boundary around sha_base
    assert pair_map[("sha_base", "sha_same_phash")] == 0
    assert pair_map[("sha_base", "sha_d6_a")] == 6
    assert pair_map[("sha_base", "sha_d6_b")] == 6
    assert ("sha_base", "sha_d7") not in pair_map
    assert ("sha_d7", "sha_base") not in pair_map
    # Note: sha_d6_a vs sha_d7 differ by exactly 1 bit (block 6) -> distance 1 must be found!
    assert pair_map[("sha_d6_a", "sha_d7")] == 1
    assert pair_map[("sha_d6_b", "sha_d7")] == 1
    # Ensure no self-pairs or duplicate pairs
    assert len(found) == len(pair_map)
    assert all(a != b for a, b, _ in found)


def test_phash64_visual_stability_on_recompression() -> None:
    img = _make_pattern_image(128, 96, seed=7)
    img_slight = _make_pattern_image(128, 96, seed=7, brightness_shift=4)
    img_other = _make_pattern_image(128, 96, seed=99)

    h1 = images.compute_phash64(img.convert("L"))
    h2 = images.compute_phash64(img_slight.convert("L"))
    h3 = images.compute_phash64(img_other.convert("L"))

    assert images.hamming_distance64(h1, h1) == 0
    assert images.hamming_distance64(h1, h2) <= 6
    assert images.hamming_distance64(h1, h3) > 6


# ---------------------------------------------------------------------------
# 4. End-to-end synthetic fixture covering Phases 1, 2, and 3
# ---------------------------------------------------------------------------


@pytest.fixture()
def synthetic_dataset(tmp_path: Path) -> Path:
    data_root = tmp_path / "data"
    img_dir = data_root / "images"
    img_dir.mkdir(parents=True)

    # Create valid synthetic JPEGs
    img1 = _make_pattern_image(120, 80, seed=1)
    img1.save(img_dir / "img_01.jpg", format="JPEG", quality=92)

    # Exact byte duplicate of img_01.jpg under a different filename
    (img_dir / "img_01_copy.jpg").write_bytes((img_dir / "img_01.jpg").read_bytes())

    # Near-duplicate of img_01.jpg (different JPEG quality -> different SHA256, near-identical pHash)
    img1.save(img_dir / "img_01_recomp.jpg", format="JPEG", quality=60)

    # Distinct image with EXIF orientation 6 (90 deg CW -> display dimensions swap 100x60 -> 60x100)
    img2 = _make_pattern_image(100, 60, seed=2)
    exif = img2.getexif()
    exif[274] = 6
    img2.save(img_dir / "img_02_exif.jpg", format="JPEG", quality=90, exif=exif.tobytes())

    # Additional distinct images
    for idx in range(3, 8):
        im = _make_pattern_image(90 + idx * 10, 70 + idx * 5, seed=idx * 10)
        im.save(img_dir / f"img_0{idx}.jpg", format="JPEG", quality=88)

    # Corrupt file (non-empty bytes -> SHA256 must still be collected!)
    (img_dir / "corrupt.jpg").write_bytes(b"not a valid jpeg payload 1234567890")

    # Note: images/missing.jpg intentionally does not exist on disk.

    _write_parquet(
        data_root / "rows" / "qa_mena_train_en.parquet",
        {
            "id": ["tr_01", "tr_02", "tr_03", "tr_04", "tr_05", "tr_06", "tr_07", "tr_08", "tr_09", "tr_10"],
            "image": [
                "images/img_01.jpg",
                "images/img_01.jpg",  # same path + same normalized Q -> conflicting answer
                "images/img_01.jpg",  # image reused with distinct Q
                "images/img_02_exif.jpg",
                "images/img_03.jpg",  # repeated Q across distinct paths
                "images/img_04.jpg",
                "images/img_05.jpg",
                "images/corrupt.jpg",
                "images/missing.jpg",
                "../escape.jpg",  # unsafe path
            ],
            "question": [
                "What dish is shown?",
                "  what   dish is shown? ",
                "Is this served hot?",
                "Where is this mosque located?",
                "What dish is shown?",
                "How many arches are visible in the historical courtyard building facade?",
                "What is this?",
                "What color is the wall?",
                "Who made this pottery?",
                None,
            ],
            "answer": [
                "Hummus",
                "Falafel",
                "Yes",
                "Cairo",
                "Knafeh",
                "Four decorative stone arches along the main courtyard",
                "Unknown",
                "White",
                "Artisan",
                "   ",
            ],
        },
    )

    _write_parquet(
        data_root / "rows" / "qa_mena_dev_en.parquet",
        {
            "id": ["dv_01", "dv_02", "tr_04", "dv_04"],  # tr_04 overlaps train ID
            "image": [
                "images/img_01.jpg",  # cross-split path + question overlap with train
                "images/img_01_copy.jpg",  # exact byte dup of img_01.jpg + same Q as train
                "images/img_01_recomp.jpg",  # near-dup of img_01.jpg
                "images/img_06.jpg",
            ],
            "question": [
                "What dish is shown?",
                "What dish is shown?",
                "Where is this mosque located?",
                "Is the door wooden?",
            ],
            "answer": [
                "Hummus",
                "Tahini",  # conflicts with train Hummus on same SHA256 + Q
                "Cairo",
                "No",
            ],
        },
    )

    # Include a decoy answer column in devtest to verify Arrow projection never reads/leaks it
    _write_parquet(
        data_root / "rows" / "qa_mena_devtest_en.parquet",
        {
            "id": ["dt_01", "dt_02", "dt_03"],
            "image": [
                "images/img_01.jpg",  # cross-split path + question overlap with train & dev
                "images/img_07.jpg",
                "images/missing.jpg",
            ],
            "question": [
                "What dish is shown?",
                "How many lamps are hanging?",
                "What is this?",
            ],
            "answer": [
                "SECRET_DEVTEST_ANSWER_DO_NOT_LEAK",
                "SECRET_DEVTEST_ANSWER_DO_NOT_LEAK",
                "SECRET_DEVTEST_ANSWER_DO_NOT_LEAK",
            ],
        },
    )
    return data_root


def test_end_to_end_statistics_images_and_annotation(synthetic_dataset: Path, tmp_path: Path) -> None:
    output_root = tmp_path / "results" / "eda"

    # ---------------- Phase 1: statistics.run ----------------
    stat_summary = statistics.run(synthetic_dataset, output_root)
    stat_json = json.dumps(stat_summary, allow_nan=False)
    assert "SECRET_DEVTEST_ANSWER_DO_NOT_LEAK" not in stat_json
    assert str(tmp_path) not in stat_json

    assert stat_summary["splits"]["train"]["coverage"]["row_count_mismatch"] is True
    assert stat_summary["splits"]["train"]["duplication"]["conflicting_repeated_qa_keys"] == 1
    assert stat_summary["splits"]["train"]["duplication"]["repeated_question_distinct_paths_keys"] == 1
    assert stat_summary["splits"]["train"]["duplication"]["reused_images_distinct_questions_count"] == 1

    # Cross-split path+question overlap detected with both denominators and detail IDs
    ov_lookup = {
        (r["split_a"], r["split_b"], r["overlap_type"]): r
        for r in stat_summary["cross_split_overlaps"]
    }
    assert ov_lookup[("train", "dev", "path_question")]["overlap_distinct_keys"] == 1
    assert ov_lookup[("train", "dev", "path_question")]["distinct_a"] > 0
    assert ov_lookup[("train", "dev", "path_question")]["distinct_b"] > 0
    assert ov_lookup[("train", "devtest", "path_question")]["overlap_distinct_keys"] == 1
    assert ov_lookup[("train", "dev", "id")]["overlap_distinct_keys"] == 1

    # Verify devtest answer isolation across all generated files
    assert not (output_root / "devtest" / "tables" / "devtest_top_answers.csv").exists()
    assert not (output_root / "devtest" / "tables" / "devtest_answer_diversity.csv").exists()
    prov_stat = json.loads((output_root / "statistics_provenance.json").read_text(encoding="utf-8"))
    assert prov_stat["parquets"]["devtest"]["columns_read"] == ["id", "image", "question"]

    # ---------------- Phase 2: images.run ----------------
    img_summary = images.run(synthetic_dataset, output_root)
    img_json = json.dumps(img_summary, allow_nan=False)
    assert "SECRET_DEVTEST_ANSWER_DO_NOT_LEAK" not in img_json
    assert str(tmp_path) not in img_json

    # Downstream per-image CSV contract checks
    for rel_csv in (
        "labeled/tables/train_images.csv",
        "labeled/tables/dev_images.csv",
        "devtest/tables/devtest_images.csv",
    ):
        cols, rows = _read_csv_rows(output_root / rel_csv)
        assert {"image", "sha256", "status"}.issubset(set(cols))
        assert len(rows) > 0

    _, train_img_rows = _read_csv_rows(output_root / "labeled/tables/train_images.csv")
    by_img = {r["image"]: r for r in train_img_rows}
    assert by_img["images/img_01.jpg"]["status"] == "ok"
    assert len(by_img["images/img_01.jpg"]["sha256"]) == 64
    # EXIF orientation 6 swaps 100x60 -> display 60x100
    assert by_img["images/img_02_exif.jpg"]["exif_orientation"] == "6"
    assert by_img["images/img_02_exif.jpg"]["display_width"] == "60"
    assert by_img["images/img_02_exif.jpg"]["display_height"] == "100"
    # Corrupt file retains SHA256 and has non-'ok' status
    assert by_img["images/corrupt.jpg"]["status"] != "ok"
    assert len(by_img["images/corrupt.jpg"]["sha256"]) == 64
    # Missing file has non-'ok' status
    assert by_img["images/missing.jpg"]["status"] == "missing"

    # Error CSV maps impacted QA IDs (including unsafe path, corrupt file, and missing file)
    _, err_rows = _read_csv_rows(output_root / "labeled/tables/train_image_errors.csv")
    err_ids = ";".join(r["impacted_qa_ids"] for r in err_rows)
    assert "tr_08" in err_ids and "tr_09" in err_ids and "tr_10" in err_ids

    # Cross-split exact duplicate & near-duplicate & (sha256, question) overlap detected
    _, exact_rows = _read_csv_rows(output_root / "comparison/tables/exact_duplicate_pairs.csv")
    assert any(
        r["scope"] == "cross_split" and r["image_a"] == "images/img_01.jpg" and r["image_b"] == "images/img_01_copy.jpg"
        for r in exact_rows
    )
    _, near_rows = _read_csv_rows(output_root / "comparison/tables/near_duplicate_phash_pairs.csv")
    assert any(
        r["scope"] == "cross_split"
        and r["image_a"] == "images/img_01.jpg"
        and r["image_b"] == "images/img_01_recomp.jpg"
        and int(r["hamming_distance"]) <= 6
        for r in near_rows
    )
    # Exact byte duplicates must NOT appear in near-duplicate pHash pairs
    assert not any(r["sha256_a"] == r["sha256_b"] for r in near_rows)

    _, td_cq_rows = _read_csv_rows(output_root / "labeled/tables/train_dev_content_question_overlap.csv")
    assert len(td_cq_rows) == 1
    assert td_cq_rows[0]["has_conflicting_answers"] == "True"

    # ---------------- Phase 3: annotation.export_sample ----------------
    ann_summary = annotation.export_sample(synthetic_dataset, output_root)
    ann_json = json.dumps(ann_summary, allow_nan=False)
    assert "SECRET_DEVTEST_ANSWER_DO_NOT_LEAK" not in ann_json

    tax = json.loads((output_root / "labeled/annotations/taxonomy_draft.json").read_text(encoding="utf-8"))
    assert [v["label"] for v in tax["axes"]["domain"]["values"]] == list(annotation.DOMAINS)
    assert [v["label"] for v in tax["axes"]["intent"]["values"]] == list(annotation.INTENTS)
    assert [v["label"] for v in tax["axes"]["knowledge_dependencies"]["values"]] == list(
        annotation.KNOWLEDGE_DEPENDENCIES
    )

    _, train_sample_rows = _read_csv_rows(output_root / "labeled/annotations/train_sample.csv")
    _, dev_tpl_rows = _read_csv_rows(output_root / "labeled/annotations/dev_template.csv")
    assert len(train_sample_rows) == 10
    assert len({r["row_index"] for r in train_sample_rows}) == 10
    assert len(dev_tpl_rows) == 4
    # All manual fields must be blank
    for r in train_sample_rows + dev_tpl_rows:
        for col in annotation.MANUAL_ANNOTATION_COLUMNS:
            assert r[col] == ""

    # Numbered contact sheet PDF and PNG exist
    assert (output_root / "labeled/figures/train_annotation_contact_sheet_01.pdf").is_file()
    assert (output_root / "labeled/figures/train_annotation_contact_sheet_01.png").is_file()

    # Final global check: decoy devtest answer never leaked into any CSV/JSON/MD file under output_root
    for path in output_root.rglob("*"):
        if path.is_file() and path.suffix in {".csv", ".json", ".md"}:
            content = path.read_text(encoding="utf-8")
            assert "SECRET_DEVTEST_ANSWER_DO_NOT_LEAK" not in content, f"Leaked into {path}"
