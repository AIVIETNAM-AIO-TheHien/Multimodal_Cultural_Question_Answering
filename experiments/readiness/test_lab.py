"""Synthetic offline tests for experiments/readiness/lab.py."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
from typing import Any, Iterator

from PIL import Image
import pytest

from experiments.readiness import lab


@pytest.fixture
def work_dir() -> Iterator[Path]:
    with tempfile.TemporaryDirectory(prefix="mmqa_lab_test_") as tmp:
        yield Path(tmp)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    lines = [json.dumps(row, ensure_ascii=False) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _make_png_bytes(color: tuple[int, int, int], size: tuple[int, int] = (16, 12)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


def _make_tar_gz(path: Path, members: list[tuple[str, bytes]]) -> Path:
    with tarfile.open(path, mode="w:gz") as tar:
        for name, data in members:
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


# ---------------------------------------------------------------------------
# Normalization & RAG tests
# ---------------------------------------------------------------------------


def test_normalize_diacritics_and_apostrophes() -> None:
    assert lab.normalize_text("Old City of Ṣanʿāʾ, Yemen") == "old city of sana yemen"
    assert lab.normalize_text("Sana'a & Sana’a") == "sanaa sanaa"
    assert lab.normalize_text("Al-ʿUlā / Al-'Ula / Al Ula") == "al ula al ula al ula"
    assert lab.normalize_text("Qur'ān & Mada'in Ṣāliḥ") == "quran madain salih"


def test_rag_transliteration_rrf_zero_matches_and_recall(work_dir: Path) -> None:
    tmp_path = work_dir
    docs = _write_jsonl(
        tmp_path / "docs.jsonl",
        [
            {
                "id": "whc-zabid",
                "title": "Historic Town of Zabid",
                "text": "Zabid is a historic coastal town in Yemen with domestic and military architecture.",
                "url": "https://example.org/zabid",
            },
            {
                "id": "whc-sanaa",
                "title": "Old City of Ṣanʿāʾ",
                "text": "Inhabited for more than 2,500 years in a mountain valley of Yemen, Ṣanʿāʾ features rammed-earth tower houses.",
                "url": "https://example.org/sanaa",
            },
            {
                "id": "whc-hegra",
                "title": "Al-Hijr Archaeological Site (Madâin Sâlih)",
                "text": "Monumental Nabataean rock-cut tombs in Al-ʿUlā desert region.",
                "url": "https://example.org/hegra",
            },
            {
                "id": "whc-petra",
                "title": "Petra Rose City",
                "text": "Caravan city carved into rose-red sandstone cliffs in southern Jordan.",
                "url": "https://example.org/petra",
            },
        ],
    )
    queries = _write_jsonl(
        tmp_path / "queries.jsonl",
        [
            {
                "id": "q-sanaa",
                "question": "old city of Sanaa Yemen",
                "relevant_ids": ["whc-sanaa"],
            },
            {
                "id": "q-alula",
                "question": "Madain Salih tombs in Al Ula",
                "relevant_ids": ["whc-hegra"],
            },
            {
                "id": "q-zero",
                "question": "quantum superconductor Tokamak",
                "relevant_ids": ["whc-petra"],
            },
        ],
    )
    out_path = tmp_path / "rag_out.json"
    exit_code = lab.main(
        ["rag", "--docs", str(docs), "--queries", str(queries), "--out", str(out_path)]
    )
    assert exit_code == 0
    payload = json.loads(out_path.read_text(encoding="utf-8"))

    assert payload["doc_count"] == 4
    assert payload["query_count"] == 3
    assert payload["labelled_query_count"] == 3
    assert payload["retrieval"]["rrf_k"] == 60
    assert payload["retrieval"]["labels_used_in_ranking"] is False

    by_id = {row["id"]: row for row in payload["results"]}
    # Sanaa spelling variant ("Sanaa" vs "Ṣanʿāʾ") must rank whc-sanaa top-1 via char TF-IDF + RRF.
    assert by_id["q-sanaa"]["top_k"][0]["id"] == "whc-sanaa"
    assert by_id["q-sanaa"]["top_k"][0]["url"] == "https://example.org/sanaa"
    assert by_id["q-sanaa"]["top_k"][0]["excerpt"]
    assert by_id["q-alula"]["top_k"][0]["id"] == "whc-hegra"

    # Unrelated query must not pad with zero-score matches.
    assert by_id["q-zero"]["method_top_k_ids"]["bm25"] == []
    for item in by_id["q-zero"]["top_k"]:
        assert item["bm25_score"] > 0.0 or item["tfidf_score"] > 0.0

    # Recall@3 reported per method.
    recall_by_method = payload["metrics"]["recall_at_3"]
    assert set(recall_by_method.keys()) == {"bm25", "tfidf_char_3_5", "rrf"}
    assert recall_by_method["rrf"] >= 2.0 / 3.0 - 1e-6


def test_rag_true_zero_match_returns_empty_top_k(work_dir: Path) -> None:
    tmp_path = work_dir
    docs = _write_jsonl(
        tmp_path / "docs.jsonl",
        [
            {"id": "d1", "title": "Cedar", "text": "cedar forest mountain", "url": "https://example.org/1"},
            {"id": "d2", "title": "Palm", "text": "date palm oasis", "url": "https://example.org/2"},
        ],
    )
    queries = _write_jsonl(
        tmp_path / "queries.jsonl",
        [{"id": "q1", "question": "zzzzqxxx"}],
    )
    out = tmp_path / "out.json"
    report = lab.run_rag(docs, queries, out)
    assert report["metrics"] is None
    assert report["results"][0]["top_k"] == []
    assert report["results"][0]["method_top_k_ids"] == {
        "bm25": [],
        "tfidf_char_3_5": [],
        "rrf": [],
    }


def test_rag_labels_never_affect_ranking_and_determinism(work_dir: Path) -> None:
    tmp_path = work_dir
    docs = _write_jsonl(
        tmp_path / "docs.jsonl",
        [
            {"id": "d1", "title": "Al-Qahira", "text": "Historic mosques in Cairo Egypt", "url": "https://example.org/1"},
            {"id": "d2", "title": "Al-Diriyah", "text": "Mudbrick palaces in Najd plateau", "url": "https://example.org/2"},
            {"id": "d3", "title": "Byblos", "text": "Phoenician harbor on Mediterranean coast", "url": "https://example.org/3"},
        ],
    )
    q_unlabelled = _write_jsonl(
        tmp_path / "q_unlabelled.jsonl",
        [{"id": "q1", "question": "Cairo mosques"}],
    )
    q_adversarial = _write_jsonl(
        tmp_path / "q_adversarial.jsonl",
        [{"id": "q1", "question": "Cairo mosques", "relevant_ids": ["d3"]}],
    )
    r1 = lab.run_rag(docs, q_unlabelled, tmp_path / "out1.json")
    r2 = lab.run_rag(docs, q_adversarial, tmp_path / "out2.json")

    assert r1["results"][0]["top_k"] == r2["results"][0]["top_k"]
    assert r1["results"][0]["method_top_k_ids"] == r2["results"][0]["method_top_k_ids"]
    assert r1["metrics"] is None
    assert r2["metrics"]["recall_at_3"]["rrf"] == 0.0


def test_rag_rejects_qa_corpus_bad_inputs_and_overwrite(work_dir: Path) -> None:
    tmp_path = work_dir
    bad_qa_docs = _write_jsonl(
        tmp_path / "qa_docs.jsonl",
        [
            {
                "id": "d1",
                "title": "T",
                "text": "Body",
                "url": "https://example.org",
                "answer": "leaked gold answer",
            }
        ],
    )
    good_docs = _write_jsonl(
        tmp_path / "good_docs.jsonl",
        [{"id": "d1", "title": "T", "text": "Body text", "url": "https://example.org"}],
    )
    good_q = _write_jsonl(
        tmp_path / "good_q.jsonl",
        [{"id": "q1", "question": "Body"}],
    )
    bad_q = _write_jsonl(
        tmp_path / "bad_q.jsonl",
        [{"id": "q1", "question": "Body", "answer": "gold"}],
    )

    with pytest.raises(ValueError, match="no QA corpus"):
        lab.run_rag(bad_qa_docs, good_q, tmp_path / "o1.json")
    with pytest.raises(ValueError, match="disallowed extra"):
        lab.run_rag(good_docs, bad_q, tmp_path / "o2.json")

    # Non-overwrite protection
    existing = tmp_path / "existing.json"
    existing.write_text("do not touch\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        lab.run_rag(good_docs, good_q, existing)
    assert existing.read_text(encoding="utf-8") == "do not touch\n"


# ---------------------------------------------------------------------------
# SFT quarantined tar verification & HF multimodal message tests
# ---------------------------------------------------------------------------


def test_sft_quarantined_entity_grouped_output_and_resolvable_bytes(work_dir: Path) -> None:
    tmp_path = work_dir
    img_a = _make_png_bytes((200, 40, 20), (20, 14))
    img_b = _make_png_bytes((10, 120, 210), (12, 12))
    sha_a = hashlib.sha256(img_a).hexdigest()
    sha_b = hashlib.sha256(img_b).hexdigest()

    archive = _make_tar_gz(
        tmp_path / "saudi_synth.tar.gz",
        [
            ("images/diriyah_1.png", img_a),
            ("images/alula_1.png", img_b),
        ],
    )
    # Intentionally unsorted entity order in input rows to verify deterministic grouping.
    rows = _write_jsonl(
        tmp_path / "rows.jsonl",
        [
            {
                "entity": "Diriyah",
                "image": "images/diriyah_1.png",
                "sha256": sha_a,
                "question": "Which historic district is pictured?",
                "answer": "At-Turaif in Diriyah.",
                "kind": "landmark",
            },
            {
                "entity": "Al-Ula",
                "image": "images/alula_1.png",
                "sha256": sha_b,
                "question": "What region does this site belong to?",
                "answer": "Al-Ula.",
                "kind": "heritage",
            },
            {
                "entity": "Diriyah",
                "image": "images/diriyah_1.png",
                "sha256": sha_a,
                "question": "What building material is characteristic here?",
                "answer": "Mudbrick.",
                "kind": "architecture",
            },
        ],
    )
    out_jsonl = tmp_path / "quarantined_sft.jsonl"
    assert (
        lab.main(
            ["sft", "--rows", str(rows), "--archive", str(archive), "--out", str(out_jsonl)]
        )
        == 0
    )

    out_records = [
        json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line
    ]
    assert len(out_records) == 3
    # Grouped contiguously by sorted entity: Al-Ula (1), Diriyah (2)
    assert [r["entity"] for r in out_records] == ["Al-Ula", "Diriyah", "Diriyah"]
    assert [r["entity_group_size"] for r in out_records] == [1, 2, 2]
    assert [r["entity_member_index"] for r in out_records] == [0, 0, 1]

    for rec in out_records:
        assert rec["quarantined"] is True
        assert "split" not in rec
        msgs = rec["messages"]
        assert [m["role"] for m in msgs] == ["user", "assistant"]
        assert msgs[0]["content"][0] == {"type": "image"}
        assert msgs[0]["content"][1]["type"] == "text"
        assert len(msgs[1]["content"]) == 1
        assert msgs[1]["content"][0]["type"] == "text"

    # Image refs resolve directly back to verified raw image bytes without extraction.
    assert lab.resolve_image_ref(out_records[0]["image_ref"]) == img_b
    assert lab.resolve_image_ref(out_records[1]["image_ref"]) == img_a
    assert not (tmp_path / "images").exists()

    # Non-overwrite protection
    with pytest.raises(FileExistsError):
        lab.run_sft(rows, archive, out_jsonl)


def test_sft_rejects_traversal_symlink_bad_hash_corrupt_image_and_splits(work_dir: Path) -> None:
    tmp_path = work_dir
    good_png = _make_png_bytes((50, 180, 90))
    good_sha = hashlib.sha256(good_png).hexdigest()
    corrupt_bytes = b"not-a-valid-image-payload"
    corrupt_sha = hashlib.sha256(corrupt_bytes).hexdigest()

    # Archive with traversal member
    trav_tar = tmp_path / "traversal.tar.gz"
    with tarfile.open(trav_tar, mode="w:gz") as tar:
        info = tarfile.TarInfo(name="../escape.png")
        info.size = len(good_png)
        tar.addfile(info, io.BytesIO(good_png))

    # Archive with symlink member
    sym_tar = tmp_path / "symlink.tar.gz"
    with tarfile.open(sym_tar, mode="w:gz") as tar:
        sym = tarfile.TarInfo(name="images/link.png")
        sym.type = tarfile.SYMTYPE
        sym.linkname = "/etc/passwd"
        tar.addfile(sym)

    # Normal archive with one valid and one corrupt image
    normal_tar = _make_tar_gz(
        tmp_path / "normal.tar.gz",
        [("images/ok.png", good_png), ("images/bad.png", corrupt_bytes)],
    )

    base_row = {
        "entity": "Jeddah",
        "image": "images/ok.png",
        "sha256": good_sha,
        "question": "Where is this?",
        "answer": "Al-Balad, Jeddah.",
        "kind": "landmark",
    }

    # 1. Path traversal in row
    r_trav = _write_jsonl(tmp_path / "r_trav.jsonl", [{**base_row, "image": "../escape.png"}])
    with pytest.raises(ValueError, match="traversal"):
        lab.run_sft(r_trav, normal_tar, tmp_path / "o1.jsonl")

    # 2. Path traversal inside archive
    r_ok = _write_jsonl(tmp_path / "r_ok.jsonl", [base_row])
    with pytest.raises(ValueError, match="traversal"):
        lab.run_sft(r_ok, trav_tar, tmp_path / "o2.jsonl")

    # 3. Symlink member in archive
    r_sym = _write_jsonl(tmp_path / "r_sym.jsonl", [{**base_row, "image": "images/link.png"}])
    with pytest.raises(ValueError, match="regular file"):
        lab.run_sft(r_sym, sym_tar, tmp_path / "o3.jsonl")

    # 4. SHA-256 mismatch
    r_hash = _write_jsonl(tmp_path / "r_hash.jsonl", [{**base_row, "sha256": "0" * 64}])
    with pytest.raises(ValueError, match="sha256 mismatch"):
        lab.run_sft(r_hash, normal_tar, tmp_path / "o4.jsonl")

    # 5. Corrupt image bytes (even with matching sha256)
    r_corrupt = _write_jsonl(
        tmp_path / "r_corrupt.jsonl",
        [{**base_row, "image": "images/bad.png", "sha256": corrupt_sha}],
    )
    with pytest.raises(ValueError, match="corrupt image"):
        lab.run_sft(r_corrupt, normal_tar, tmp_path / "o5.jsonl")

    # 6. Implicit split field rejected (data isolation)
    r_split = _write_jsonl(tmp_path / "r_split.jsonl", [{**base_row, "split": "train"}])
    with pytest.raises(ValueError, match="no implicit splits"):
        lab.run_sft(r_split, normal_tar, tmp_path / "o6.jsonl")


# ---------------------------------------------------------------------------
# Paired image-group bootstrap tests
# ---------------------------------------------------------------------------


def test_paired_group_bootstrap_deterministic_and_resamples_groups_not_rows(
    work_dir: Path,
) -> None:
    tmp_path = work_dir
    # 12 image groups, 5 tightly correlated rows per group: half +0.10, half -0.02
    # Group-level CI must be noticeably wider than naive row-level CI.
    base_rows: list[dict[str, Any]] = []
    cand_rows: list[dict[str, Any]] = []
    for g in range(12):
        delta = 0.10 if g % 2 == 0 else -0.02
        for k in range(5):
            ex_id = f"ex-{g:02d}-{k}"
            base_rows.append({"id": ex_id, "group": f"img-{g:02d}", "f1": 0.70})
            cand_rows.append({"id": ex_id, "group": f"img-{g:02d}", "f1": 0.70 + delta})

    b_path = _write_jsonl(tmp_path / "base.jsonl", base_rows)
    c_path = _write_jsonl(tmp_path / "cand.jsonl", list(reversed(cand_rows)))
    out1 = tmp_path / "paired1.json"
    out2 = tmp_path / "paired2.json"

    r1 = lab.run_paired(b_path, c_path, out_path=out1, seed=123, n_resamples=2000)
    r2 = lab.run_paired(b_path, c_path, out_path=out2, seed=123, n_resamples=2000)

    assert r1 == r2
    assert r1["computes_official_metric"] is False
    assert r1["resampling_unit"] == "image_group"
    assert r1["n_examples"] == 60
    assert r1["n_groups"] == 12
    assert pytest.approx(r1["observed_diff_f1"], abs=1e-7) == 0.04
    assert r1["ci_low"] < r1["observed_diff_f1"] < r1["ci_high"]

    # Compare against row-level (one unique group per row): cluster std should be ~sqrt(5)x larger.
    row_base = _write_jsonl(
        tmp_path / "row_base.jsonl",
        [{"id": r["id"], "group": r["id"], "f1": r["f1"]} for r in base_rows],
    )
    row_cand = _write_jsonl(
        tmp_path / "row_cand.jsonl",
        [{"id": r["id"], "group": r["id"], "f1": r["f1"]} for r in cand_rows],
    )
    r_row = lab.run_paired(row_base, row_cand, seed=123, n_resamples=2000)
    assert r1["bootstrap_std_diff_f1"] > r_row["bootstrap_std_diff_f1"] * 1.7

    # CLI non-overwrite check
    assert (
        lab.main(
            [
                "paired",
                "--baseline",
                str(b_path),
                "--candidate",
                str(c_path),
                "--out",
                str(out1),
            ]
        )
        == 2
    )


def test_paired_rejects_bad_inputs(work_dir: Path) -> None:
    tmp_path = work_dir
    good_b = _write_jsonl(
        tmp_path / "b.jsonl",
        [
            {"id": "1", "group": "g1", "f1": 0.8},
            {"id": "2", "group": "g2", "f1": 0.6},
        ],
    )
    # 1. Mismatched IDs
    c_missing = _write_jsonl(tmp_path / "c_miss.jsonl", [{"id": "1", "group": "g1", "f1": 0.9}])
    with pytest.raises(ValueError, match="IDs must match"):
        lab.run_paired(good_b, c_missing)

    # 2. Mismatched group for same ID
    c_grp = _write_jsonl(
        tmp_path / "c_grp.jsonl",
        [
            {"id": "1", "group": "g1", "f1": 0.8},
            {"id": "2", "group": "g-other", "f1": 0.7},
        ],
    )
    with pytest.raises(ValueError, match="Group mismatch"):
        lab.run_paired(good_b, c_grp)

    # 3. Duplicate ID
    c_dup = _write_jsonl(
        tmp_path / "c_dup.jsonl",
        [
            {"id": "1", "group": "g1", "f1": 0.8},
            {"id": "1", "group": "g1", "f1": 0.9},
        ],
    )
    with pytest.raises(ValueError, match="duplicate id"):
        lab.run_paired(good_b, c_dup)

    # 4. Non-finite F1 (NaN / Inf) and boolean F1
    c_nan = tmp_path / "c_nan.jsonl"
    c_nan.write_text(
        '{"id": "1", "group": "g1", "f1": NaN}\n{"id": "2", "group": "g2", "f1": 0.7}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="finite"):
        lab.run_paired(good_b, c_nan)

    c_bool = _write_jsonl(
        tmp_path / "c_bool.jsonl",
        [
            {"id": "1", "group": "g1", "f1": True},
            {"id": "2", "group": "g2", "f1": 0.7},
        ],
    )
    with pytest.raises(ValueError, match="finite number"):
        lab.run_paired(good_b, c_bool)


def test_paired_rejects_single_group_and_single_resample(work_dir: Path) -> None:
    tmp_path = work_dir

    # 1. Valid aligned inputs (multiple rows, matching IDs and groups) with only one group
    one_grp_b = _write_jsonl(
        tmp_path / "one_grp_b.jsonl",
        [
            {"id": "1", "group": "g1", "f1": 0.6},
            {"id": "2", "group": "g1", "f1": 0.8},
        ],
    )
    one_grp_c = _write_jsonl(
        tmp_path / "one_grp_c.jsonl",
        [
            {"id": "1", "group": "g1", "f1": 0.7},
            {"id": "2", "group": "g1", "f1": 0.9},
        ],
    )
    out_one_grp = tmp_path / "one_grp_out.json"
    with pytest.raises(ValueError, match="At least 2 distinct image groups"):
        lab.run_paired(one_grp_b, one_grp_c, out_path=out_one_grp)
    assert not out_one_grp.exists()

    # 2. Valid aligned inputs with two groups but only a single bootstrap replicate
    two_grp_b = _write_jsonl(
        tmp_path / "two_grp_b.jsonl",
        [
            {"id": "1", "group": "g1", "f1": 0.6},
            {"id": "2", "group": "g2", "f1": 0.8},
        ],
    )
    two_grp_c = _write_jsonl(
        tmp_path / "two_grp_c.jsonl",
        [
            {"id": "1", "group": "g1", "f1": 0.7},
            {"id": "2", "group": "g2", "f1": 0.9},
        ],
    )
    out_single_rep = tmp_path / "single_rep_out.json"
    with pytest.raises(ValueError, match="n_resamples must be >= 2"):
        lab.run_paired(two_grp_b, two_grp_c, out_path=out_single_rep, n_resamples=1)
    assert not out_single_rep.exists()
