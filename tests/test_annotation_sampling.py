"""Focused unit and synthetic integration tests for annotation/sampling.py."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from annotation import sampling
from annotation.sampling import (
    QUALITY_FLAG_COLUMNS,
    SamplingConfig,
    SamplingError,
    allocate_strata,
    build_duplicate_groups,
    build_sampling_plan,
    lock_sampling_manifests,
    verify_sampling_manifests,
)


def _sha(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _build_synthetic_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SamplingConfig:
    data_root = tmp_path / "data" / "mmcqa"
    eda_root = tmp_path / "results" / "eda"
    train_rows = [(f"t{i:02d}", f"images/t{i:02d}.jpg") for i in range(28)]
    dev_rows = [(f"d{i:02d}", f"images/d{i:02d}.jpg") for i in range(8)]

    parquets_prov: dict[str, dict[str, object]] = {}
    for split, rows in (("train", train_rows), ("dev", dev_rows)):
        p_path = data_root / "rows" / f"qa_mena_{split}_en.parquet"
        p_path.parent.mkdir(parents=True, exist_ok=True)
        table = pa.table(
            {
                "id": [r[0] for r in rows],
                "image": [r[1] for r in rows],
                "question": [f"q_{r[0]}" for r in rows],
                "answer": [f"a_{r[0]}" for r in rows],
            }
        )
        pq.write_table(table, p_path)
        parquets_prov[split] = {
            "sha256": hashlib.sha256(p_path.read_bytes()).hexdigest(),
            "actual_rows": len(rows),
        }

        img_rows, clus_rows = [], []
        for idx, (_, img) in enumerate(rows):
            sha = _sha(f"{split}:{img}")
            flags = {c: "false" for c in QUALITY_FLAG_COLUMNS}
            if idx % 2 == 1:
                flags["flag_low_brightness"] = "true"
            img_rows.append(
                {
                    "image": img,
                    "sha256": sha,
                    "status": "ok",
                    "display_width": 640 + idx,
                    "display_height": 480 + idx,
                    "display_aspect_ratio": 1.33,
                    "brightness_mean": 100.0 + idx,
                    "contrast_std": 30.0 + idx,
                    "laplacian_var": 50.0 + idx,
                    **flags,
                }
            )
            clus_rows.append({"split": split, "image": img, "sha256": sha, "cluster_id": idx % 4})
        _write_csv(eda_root / "labeled" / "tables" / f"{split}_images.csv", list(img_rows[0]), img_rows)
        _write_csv(
            eda_root / "labeled" / "clusters" / f"{split}_cluster_assignments.csv",
            ["split", "image", "sha256", "cluster_id"],
            clus_rows,
        )

    (eda_root / "images_provenance.json").write_text(
        json.dumps(
            {
                "dataset": {"id": sampling.DATASET_ID, "revision": sampling.DATASET_REVISION},
                "seed": sampling.EDA_SEED,
                "parquets": parquets_prov,
            }
        ),
        encoding="utf-8",
    )
    _write_csv(
        eda_root / "comparison" / "tables" / "exact_duplicate_pairs.csv",
        ["scope", "split_a", "image_a", "split_b", "image_b", "sha256"],
        [],
    )
    # Link exposed t00 to t01 via pHash<=6 so group propagation excludes t01 too.
    _write_csv(
        eda_root / "comparison" / "tables" / "near_duplicate_phash_pairs.csv",
        ["scope", "split_a", "image_a", "sha256_a", "split_b", "image_b", "sha256_b", "hamming_distance"],
        [
            {
                "scope": "within_train",
                "split_a": "train",
                "image_a": "images/t00.jpg",
                "sha256_a": _sha("train:images/t00.jpg"),
                "split_b": "train",
                "image_b": "images/t01.jpg",
                "sha256_b": _sha("train:images/t01.jpg"),
                "hamming_distance": 4,
            }
        ],
    )
    _write_csv(
        eda_root / "labeled" / "annotations" / "train_sample.csv",
        ["id", "image"],
        [{"id": "t00", "image": "images/t00.jpg"}],
    )
    _write_csv(
        eda_root / "labeled" / "annotations" / "dev_review_v0.1.csv",
        ["id", "image", "domain"],
        [
            {"id": "d00", "image": "images/d00.jpg", "domain": "food"},
            {"id": "d01", "image": "images/d01.jpg", "domain": ""},
        ],
    )
    _write_csv(
        eda_root / "comparison" / "tables" / "cross_split_phash_review.csv",
        ["split_a", "image_a", "split_b", "image_b"],
        [{"split_a": "train", "image_a": "images/t02.jpg", "split_b": "devtest", "image_b": "images/dt0.jpg"}],
    )
    sheets_path = eda_root / "comparison" / "clusters" / "contact_sheets_manifest.json"
    sheets_path.parent.mkdir(parents=True, exist_ok=True)
    sheets_path.write_text(
        json.dumps(
            {
                "sheets": [
                    {"cluster_type": "unlabeled", "examples": {"x": [{"split": "devtest", "image": "images/dt0.jpg"}]}},
                    {"cluster_type": "labeled", "examples": {"rep": [{"split": "devtest", "image": "images/dt1.jpg"}]}},
                ]
            }
        ),
        encoding="utf-8",
    )
    codebook = tmp_path / "codebook.md"
    codebook.write_text("| Sample ID | Note |\n|---|---|\n| `t03` | example |\n", encoding="utf-8")
    report_pdf = tmp_path / "report.pdf"
    report_pdf.write_bytes(b"%PDF-1.4\n")
    pilot_payload = json.dumps({"metric_probe": {"by_id": {"t04": {"split": "train"}, "dt9": {"split": "devtest"}}}})
    monkeypatch.setattr(sampling, "_read_pdf_attachment", lambda *_a, **_kw: pilot_payload.encode("utf-8"))
    monkeypatch.setattr(sampling, "_extract_train_quality_contact_sheet_images", lambda *_a, **_kw: ["images/t05.jpg"])
    return SamplingConfig(
        data_root=data_root,
        eda_root=eda_root,
        codebook_path=codebook,
        report_pdf_path=report_pdf,
        seed=20261201,
        audit_targets={"train": 6, "dev": 4},
        pilot_round_size=2,
        min_per_stratum=1,
    )


def test_allocate_strata_caps_and_canonical_ties() -> None:
    capped = allocate_strata({"cluster_0_clear": 3, "cluster_1_clear": 4, "cluster_2_clear": 50}, 40, min_per_stratum=2)
    assert capped == {"cluster_0_clear": 3, "cluster_1_clear": 4, "cluster_2_clear": 33}

    tied = allocate_strata(
        {"cluster_1_clear": 10, "cluster_0_flagged": 10, "cluster_0_clear": 10}, 7, min_per_stratum=2
    )
    assert tied == {"cluster_0_clear": 3, "cluster_0_flagged": 2, "cluster_1_clear": 2}


def test_build_duplicate_groups_transitive_phash_and_threshold(tmp_path: Path) -> None:
    qa = {"train": [("t1", "images/a.jpg"), ("t2", "images/c.jpg")], "dev": [("d1", "images/b.jpg")]}
    sha_a, sha_b, sha_c, sha_mid = _sha("a"), _sha("b"), _sha("c"), _sha("devtest_mid")
    qual = {
        "train": {"images/a.jpg": {"sha256": sha_a}, "images/c.jpg": {"sha256": sha_c}},
        "dev": {"images/b.jpg": {"sha256": sha_b}},
    }
    exact_p, near_p = tmp_path / "exact.csv", tmp_path / "near.csv"
    _write_csv(exact_p, ["scope", "split_a", "image_a", "split_b", "image_b", "sha256"], [])
    _write_csv(
        near_p,
        ["scope", "split_a", "image_a", "sha256_a", "split_b", "image_b", "sha256_b", "hamming_distance"],
        [
            {"scope": "x", "split_a": "train", "image_a": "images/a.jpg", "sha256_a": sha_a,
             "split_b": "devtest", "image_b": "images/m.jpg", "sha256_b": sha_mid, "hamming_distance": 4},
            {"scope": "x", "split_a": "devtest", "image_a": "images/m.jpg", "sha256_a": sha_mid,
             "split_b": "dev", "image_b": "images/b.jpg", "sha256_b": sha_b, "hamming_distance": 6},
            {"scope": "x", "split_a": "train", "image_a": "images/a.jpg", "sha256_a": sha_a,
             "split_b": "train", "image_b": "images/c.jpg", "sha256_b": sha_c, "hamming_distance": 7},
        ],
    )
    grp_by_id, _, stats = build_duplicate_groups(qa, qual, exact_p, near_p)
    assert grp_by_id["t1"] == grp_by_id["d1"] == f"grp_{min(sha_a, sha_b)}"
    assert grp_by_id["t2"] != grp_by_id["t1"]
    assert stats["non_labeled_intermediary_hashes_in_graph"] == 1
    assert stats["phash_edges_skipped_gt_threshold"] == 1


def test_config_forbids_devtest_and_plan_prevents_exposure_and_duplicates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(SamplingError):
        SamplingConfig(audit_targets={"train": 2, "dev": 2, "devtest": 1}).resolved_audit_targets()

    cfg = _build_synthetic_workspace(tmp_path, monkeypatch)
    plan = build_sampling_plan(cfg)
    drawn = {r["sample_id"] for r in (*plan.audit_records, *plan.pilot_round_1_records, *plan.pilot_round_2_records)}
    # t01 is excluded via pHash group propagation from exposed t00; d01 blank template row stays eligible.
    assert not (drawn & {"t00", "t01", "t02", "t03", "t04", "t05", "d00"})
    assert plan.metadata_body["method"]["devtest_isolation"]["devtest_parquet_read"] is False


def test_lock_verify_idempotence_and_drift_detection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _build_synthetic_workspace(tmp_path, monkeypatch)
    out_dir = tmp_path / "freeze"
    first = lock_sampling_manifests(cfg, out_dir)
    second = lock_sampling_manifests(cfg, out_dir)
    verified = verify_sampling_manifests(cfg, out_dir)
    assert first["status"] == "locked"
    assert second["status"] == "already_locked"
    assert verified["status"] == "verified"
    assert first["locked_at_utc"] == second["locked_at_utc"]

    (out_dir / "audit.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(SamplingError):
        verify_sampling_manifests(cfg, out_dir)
    with pytest.raises(SamplingError):
        lock_sampling_manifests(cfg, out_dir)
