"""Unit and Streamlit AppTest suite for the MMCultureQA v0.2 local annotation workspace."""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
import sqlite3
import zipfile
import io
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

import annotation.app as app_mod
import annotation.guide as guide_mod
import annotation.store as store_mod
from annotation.store import (
    ActiveTimeTracker,
    AnnotationStore,
    AuditGateError,
    BLIND_SAFE_PASS_A_EXAMPLE,
    DEFAULT_PROMPTS_DIR,
    DEFAULT_TAXONOMY_DIR,
    DatasetRepository,
    IdentityMismatchError,
    ManifestIntegrityError,
    ManifestMismatchError,
    PassAImmutableError,
    PassALockError,
    ProtocolMismatchError,
    RecordValidationError,
    StaleWriteError,
    canonicalize_pass_a_payload,
    canonicalize_pass_b_payload,
    get_pass_a_codebook_sections,
    load_frozen_manifests,
    load_protocol_snapshot,
    write_export_bundle,
)
from annotation.validator import main as validator_main


APP_PATH = Path(__file__).resolve().parent.parent / "annotation" / "app.py"


def _make_jpeg(path: Path, size: tuple[int, int] = (64, 48), color: tuple[int, int, int] = (120, 80, 40), exif_orientation: int | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color)
    if exif_orientation is not None:
        exif = Image.Exif()
        exif[274] = exif_orientation
        img.save(path, format="JPEG", exif=exif.tobytes())
    else:
        img.save(path, format="JPEG")
    return path


def _valid_a(sample_id: str, **overrides: Any) -> dict[str, Any]:
    return {
        "sample_id": sample_id,
        "taxonomy_version": "0.2",
        "pass": "A",
        "domain": "food_beverage",
        "subcategory": "dish_beverage",
        "intent_primary": "identification",
        "intent_secondary": None,
        "compound": False,
        "skills": ["visual_perception"],
        "evidence": ["direct_visual"],
        "evidence_notes": "Visible dish on a plate.",
        "country": {"name": None, "attributed_to": None, "source": "none", "basis": None},
        "image_attributes": {"type": "photo", "subject_count": 1, "flags": []},
        **overrides,
    }


def _valid_b(sample_id: str, **overrides: Any) -> dict[str, Any]:
    return {
        "sample_id": sample_id,
        "taxonomy_version": "0.2",
        "pass": "B",
        "answer_type": "name",
        "required_claims": [
            {
                "claim": "The dish is falafel.",
                "evidence": ["direct_visual"],
                "support": "grounded",
                "notes": "Directly visible.",
            }
        ],
        "extra_reference_details": [],
        "answerability": "answerable",
        "reference_uncertainty": "none_observed",
        "disagreement_notes": None,
        **overrides,
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(body, encoding="utf-8", newline="\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_synthetic_workspace(
    tmp_path: Path,
    *,
    p1_count: int = 2,
    p2_count: int = 1,
    audit_train_count: int = 1,
    audit_dev_count: int = 1,
    include_freeze_json: bool = True,
) -> dict[str, Any]:
    """Create synthetic frozen manifests, labeled parquets, JPEGs, and DB path."""
    manifest_dir = tmp_path / "results" / "annotation"
    data_dir = tmp_path / "data" / "mmcqa"
    db_path = manifest_dir / "runtime" / "annotation.sqlite3"

    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    p1_rows: list[dict[str, Any]] = []
    p2_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []

    def _add_item(target_manifest: list[dict[str, Any]], split: str, sid: str, question: str, answer: str) -> None:
        img_rel = f"images/{sid}.jpg"
        _make_jpeg(data_dir / img_rel, size=(80, 60))
        row = {"id": sid, "image": img_rel, "question": question, "answer": answer}
        if split == "train":
            train_rows.append(row)
        else:
            dev_rows.append(row)
        target_manifest.append(
            {
                "sample_id": sid,
                "split": split,
                "risk_stratum": f"RISK_STRATUM_LEAK_{sid}",
                "model_label": f"MODEL_LABEL_LEAK_{sid}",
                "weight": 1.25,
            }
        )

    for i in range(p1_count):
        sid = f"p1_{i}"
        q = (
            "**Injected** [link](http://example.invalid) <script>alert(1)</script> What dish is shown?"
            if i == 1
            else f"What dish is shown in pilot 1 item {i}?"
        )
        ans = f"SENTINEL_REF_SECRET_{sid}"
        _add_item(p1_rows, "train", sid, q, ans)

    for i in range(p2_count):
        sid = f"p2_{i}"
        _add_item(p2_rows, "train", sid, f"What is depicted in pilot 2 item {i}?", f"SENTINEL_REF_SECRET_{sid}")

    for i in range(audit_train_count):
        sid = f"audit_tr_{i}"
        _add_item(audit_rows, "train", sid, f"Audit train question {i}?", f"SENTINEL_REF_SECRET_{sid}")

    for i in range(audit_dev_count):
        sid = f"audit_dev_{i}"
        _add_item(audit_rows, "dev", sid, f"Audit dev question {i}?", f"SENTINEL_REF_SECRET_{sid}")

    (data_dir / "rows").mkdir(parents=True, exist_ok=True)
    for split_name, rows in (("train", train_rows), ("dev", dev_rows)):
        cols = {
            "id": [r["id"] for r in rows],
            "image": [r["image"] for r in rows],
            "question": [r["question"] for r in rows],
            "answer": [r["answer"] for r in rows],
        }
        pq.write_table(pa.table(cols), data_dir / "rows" / f"qa_mena_{split_name}_en.parquet")

    digests = {
        "pilot_round_1.jsonl": _write_jsonl(manifest_dir / "pilot_round_1.jsonl", p1_rows),
        "pilot_round_2.jsonl": _write_jsonl(manifest_dir / "pilot_round_2.jsonl", p2_rows),
        "audit.jsonl": _write_jsonl(manifest_dir / "audit.jsonl", audit_rows),
    }
    if include_freeze_json:
        freeze_meta = {
            "files": {name: {"sha256": digest} for name, digest in digests.items()},
        }
        (manifest_dir / "manifest.json").write_text(json.dumps(freeze_meta, indent=2), encoding="utf-8")

    return {
        "manifest_dir": manifest_dir,
        "data_dir": data_dir,
        "db_path": db_path,
        "total": p1_count + p2_count + audit_train_count + audit_dev_count,
        "p1_ids": [r["sample_id"] for r in p1_rows],
        "p2_ids": [r["sample_id"] for r in p2_rows],
        "audit_ids": [r["sample_id"] for r in audit_rows],
    }


def _patch_synthetic_app_manifest_loader(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow synthetic AppTest fixtures to run without freeze_metadata.json."""
    real_loader = store_mod.load_frozen_manifests

    def _synthetic_loader(manifest_dir: Path, **kwargs: Any):
        kwargs.pop("data_dir", None)
        kwargs["verify_with_sampler"] = False
        return real_loader(manifest_dir, **kwargs)

    monkeypatch.setattr(store_mod, "load_frozen_manifests", _synthetic_loader)


def _collect_apptest_visible_and_state(at: AppTest) -> tuple[str, str]:
    """Gather all rendered text/widget values and all session_state values as searchable strings."""
    visible_parts: list[str] = []
    for attr in ("title", "header", "subheader", "markdown", "caption", "text", "code", "info", "warning", "error", "success"):
        for el in getattr(at, attr, []):
            visible_parts.append(str(getattr(el, "value", "")))
    for attr in ("text_input", "text_area"):
        for el in getattr(at, attr, []):
            visible_parts.append(str(getattr(el, "value", "")))
    for el in getattr(at, "selectbox", []):
        visible_parts.append(str(getattr(el, "value", "")))
        visible_parts.append(str(getattr(el, "options", "")))
    for el in getattr(at, "multiselect", []):
        visible_parts.append(str(getattr(el, "value", "")))

    filtered = getattr(at.session_state, "filtered_state", None)
    state_blob = repr(filtered) if filtered is not None else repr(at.session_state)
    return "\n".join(visible_parts), state_blob


# ---------------------------------------------------------------------------
# 1. Frozen Manifest Validation & 300-ID Contract
# ---------------------------------------------------------------------------


def test_frozen_manifest_300_unique_labeled_and_metadata_stripped(tmp_path: Path) -> None:
    manifest_dir = tmp_path / "manifests"
    p1 = [{"sample_id": f"p1_{i}", "split": "train", "risk_stratum": "high"} for i in range(30)]
    p2 = [{"sample_id": f"p2_{i}", "split": "train", "model_label": "food"} for i in range(30)]
    aud = (
        [{"sample_id": f"at_{i}", "split": "train", "stratum": "s1"} for i in range(192)]
        + [{"sample_id": f"ad_{i}", "split": "dev", "stratum": "s2"} for i in range(48)]
    )
    _write_jsonl(manifest_dir / "pilot_round_1.jsonl", p1)
    _write_jsonl(manifest_dir / "pilot_round_2.jsonl", p2)
    _write_jsonl(manifest_dir / "audit.jsonl", aud)

    bundle = load_frozen_manifests(manifest_dir, expected_total=300, verify_with_sampler=False)
    assert bundle.sampler_verified is False
    assert len(bundle.items) == 300
    assert len(bundle.by_batch["pilot_round_1"]) == 30
    assert len(bundle.by_batch["pilot_round_2"]) == 30
    assert len(bundle.by_batch["audit"]) == 240
    # Blind-safe QueueItem must not retain risk strata or model labels.
    assert not hasattr(bundle.items[0], "risk_stratum")
    assert not hasattr(bundle.items[0], "model_label")


@pytest.mark.parametrize("bad_case", ["wrong_count", "duplicate_id", "devtest_split"])
def test_frozen_manifest_rejects_invalid_contracts(tmp_path: Path, bad_case: str) -> None:
    manifest_dir = tmp_path / bad_case
    p1 = [{"sample_id": "s1", "split": "train"}]
    p2 = [{"sample_id": "s2", "split": "train"}]
    aud = [{"sample_id": "s3", "split": "dev"}]

    if bad_case == "duplicate_id":
        aud = [{"sample_id": "s1", "split": "dev"}]
    elif bad_case == "devtest_split":
        aud = [{"sample_id": "s3", "split": "devtest"}]

    _write_jsonl(manifest_dir / "pilot_round_1.jsonl", p1)
    _write_jsonl(manifest_dir / "pilot_round_2.jsonl", p2)
    _write_jsonl(manifest_dir / "audit.jsonl", aud)

    expected = 300 if bad_case == "wrong_count" else None
    with pytest.raises(ManifestIntegrityError):
        load_frozen_manifests(manifest_dir, expected_total=expected, verify_with_sampler=False)


def test_strict_manifest_load_fails_without_freeze_metadata(tmp_path: Path) -> None:
    ws = _build_synthetic_workspace(tmp_path, include_freeze_json=False)
    with pytest.raises(ManifestIntegrityError, match="freeze_metadata.json|entries mismatch"):
        load_frozen_manifests(ws["manifest_dir"], expected_total=ws["total"], verify_with_sampler=True)


# ---------------------------------------------------------------------------
# 2. Protocol Binding, Exact Archive Reopen, Codebook A & Image EXIF/Zoom
# ---------------------------------------------------------------------------


def test_protocol_snapshot_binding_archive_reopen_and_manifest_mismatch(tmp_path: Path) -> None:
    ws = _build_synthetic_workspace(tmp_path)
    manifest = load_frozen_manifests(ws["manifest_dir"], expected_total=ws["total"], verify_with_sampler=False)
    protocol = load_protocol_snapshot()
    assert protocol.taxonomy_version == "0.2"
    assert protocol.taxonomy_status == "provisional"

    store = AnnotationStore(ws["db_path"], manifest, protocol)
    archived = store.get_archived_protocol()
    assert archived.protocol_fingerprint == protocol.protocol_fingerprint
    assert archived.files == protocol.files

    # Copy protocol files to tmp and tweak codebook to simulate on-disk protocol drift.
    tax_copy = tmp_path / "tax_mod"
    prompts_copy = tmp_path / "prompts_mod"
    shutil.copytree(DEFAULT_TAXONOMY_DIR, tax_copy)
    shutil.copytree(DEFAULT_PROMPTS_DIR, prompts_copy)
    cb_path = tax_copy / "codebook_v0.2.md"
    cb_path.write_text(cb_path.read_text(encoding="utf-8") + "\n<!-- drift -->\n", encoding="utf-8")
    drifted_protocol = load_protocol_snapshot(tax_copy, prompts_copy)
    assert drifted_protocol.protocol_fingerprint != protocol.protocol_fingerprint

    # Strict reopen rejects drifted protocol.
    with pytest.raises(ProtocolMismatchError):
        AnnotationStore(ws["db_path"], manifest, drifted_protocol, allow_archived_protocol=False)

    # Archive reopen restores exact archived protocol bytes from DB.
    archived_store = AnnotationStore(ws["db_path"], manifest, drifted_protocol, allow_archived_protocol=True)
    assert archived_store.opened_from_archive is True
    assert archived_store.protocol.protocol_fingerprint == protocol.protocol_fingerprint
    assert "<!-- drift -->" not in archived_store.protocol.codebook_markdown

    # Adopting updated protocol is allowed while unfrozen.
    archived_store.adopt_protocol_revision(drifted_protocol)
    assert archived_store.protocol.protocol_fingerprint == drifted_protocol.protocol_fingerprint

    # Manifest mismatch is always blocked.
    other_ws = _build_synthetic_workspace(tmp_path / "other", p1_count=3)
    other_manifest = load_frozen_manifests(other_ws["manifest_dir"], expected_total=other_ws["total"], verify_with_sampler=False)
    with pytest.raises(ManifestMismatchError):
        AnnotationStore(ws["db_path"], other_manifest, drifted_protocol)


def test_codebook_pass_a_blind_sections_and_exif_zoom(tmp_path: Path) -> None:
    protocol = load_protocol_snapshot()
    sections_a = get_pass_a_codebook_sections(protocol.codebook_markdown)
    headings_a = [h.casefold() for h, _ in sections_a]
    assert "domain and subcategory" in headings_a
    assert "question intent and required skills" in headings_a
    assert "evidence, country and image attributes" in headings_a
    assert "reference claims and answerability" not in headings_a
    assert "train examples" not in headings_a
    assert all("reference_uncertainty" not in body for _, body in sections_a)

    # Vetted blind-safe Pass A example is schema-valid and has no Pass B fields.
    assert store_mod.validate_payload("a", BLIND_SAFE_PASS_A_EXAMPLE, protocol.schemas) == []
    assert "required_claims" not in BLIND_SAFE_PASS_A_EXAMPLE

    # EXIF orientation 6 rotates 80x40 image 90 deg CW -> 40x80.
    img_path = _make_jpeg(tmp_path / "rotated.jpg", size=(80, 40), exif_orientation=6)
    corrected = app_mod.load_exif_corrected_image(img_path)
    assert corrected.size == (40, 80)
    cropped, box = app_mod.crop_zoom_image(corrected, zoom=2.0, pan_x=0.5, pan_y=0.5)
    assert (box[2] - box[0], box[3] - box[1]) == (20, 40)
    assert cropped.width >= 20


# ---------------------------------------------------------------------------
# 3. No Premature Reference Access, Projection & Durable Transition Guard
# ---------------------------------------------------------------------------


def test_pass_a_parquet_projection_and_no_premature_reference_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = _build_synthetic_workspace(tmp_path)
    manifest = load_frozen_manifests(ws["manifest_dir"], expected_total=ws["total"], verify_with_sampler=False)
    protocol = load_protocol_snapshot()
    store = AnnotationStore(ws["db_path"], manifest, protocol)

    ref_calls: list[tuple[str, str]] = []
    read_columns_seen: list[list[str] | None] = []
    real_read_table = store_mod.pq.read_table

    def _spy_read_table(path, *args, **kwargs):
        read_columns_seen.append(kwargs.get("columns"))
        return real_read_table(path, *args, **kwargs)

    monkeypatch.setattr(store_mod.pq, "read_table", _spy_read_table)

    def _spy_ref_loader(sid: str, split: str) -> dict[str, Any]:
        ref_calls.append((sid, split))
        return {
            "id": sid,
            "image": f"images/{sid}.jpg",
            "question": "Q?",
            "answer": f"SENTINEL_REF_{sid}",
        }

    repo = DatasetRepository(ws["data_dir"], reference_loader=_spy_ref_loader)
    sid = ws["p1_ids"][0]

    # Pass A loads ONLY ['id', 'image', 'question'] and never invokes reference loader.
    inp_a = repo.load_pass_a_input(sid, "train")
    assert set(inp_a) == {"sample_id", "split", "image", "image_path", "question"}
    assert "reference_answer" not in inp_a
    assert ref_calls == []
    assert read_columns_seen == [["id", "image", "question"]]

    # Premature Pass B read & write are rejected BEFORE reference loader is invoked.
    with pytest.raises(PassALockError):
        repo.load_pass_b_input(sid, "train", store=store)
    assert ref_calls == []

    # Even with a Pass A draft saved, Pass B remains durably blocked.
    draft = store.save_draft(sid, "A", _valid_a(sid, evidence_notes=""), expected_version=0)
    with pytest.raises(PassALockError):
        repo.load_pass_b_input(sid, "train", store=store)
    with pytest.raises(PassALockError):
        store.save_draft(sid, "B", _valid_b(sid), expected_version=0)
    with pytest.raises(PassALockError):
        store.complete_pass_b(sid, _valid_b(sid), expected_version=0)
    assert ref_calls == []

    # Complete & lock Pass A -> now Pass B reads ONLY that sample's reference.
    store.complete_pass_a(sid, _valid_a(sid), expected_version=draft.version)
    inp_b = repo.load_pass_b_input(sid, "train", store=store)
    assert inp_b["reference_answer"] == f"SENTINEL_REF_{sid}"
    assert ref_calls == [(sid, "train")]


# ---------------------------------------------------------------------------
# 4. Persistence Across Restart, CAS Stale Writes, Rollback, Timing & Identity
# ---------------------------------------------------------------------------


def test_restart_persistence_cas_stale_writes_and_identity(tmp_path: Path) -> None:
    ws = _build_synthetic_workspace(tmp_path)
    manifest = load_frozen_manifests(ws["manifest_dir"], expected_total=ws["total"], verify_with_sampler=False)
    protocol = load_protocol_snapshot()
    store = AnnotationStore(ws["db_path"], manifest, protocol)
    sid = ws["p1_ids"][0]

    # Canonical identity enforcement.
    with pytest.raises(IdentityMismatchError):
        store.save_draft(sid, "A", _valid_a("wrong_id"), expected_version=0)
    with pytest.raises(IdentityMismatchError):
        store.save_draft(sid, "A", _valid_a(sid, taxonomy_version="9.9"), expected_version=0)
    with pytest.raises(IdentityMismatchError):
        store.save_draft(sid, "A", _valid_a(sid, **{"pass": "B"}), expected_version=0)
    assert store.get_record(sid, "A") is None

    # Tab 1 saves v1 draft; Tab 2 attempts stale write with expected_version=0.
    v1 = store.save_draft(sid, "A", _valid_a(sid, evidence_notes="Tab 1 note"), expected_version=0)
    assert v1.version == 1
    with pytest.raises(StaleWriteError) as exc_info:
        store.save_draft(sid, "A", _valid_a(sid, evidence_notes="Tab 2 stale"), expected_version=0)
    assert exc_info.value.expected_version == 0
    assert exc_info.value.current_version == 1

    # Reopen store from disk (restart) and verify Tab 1's v1 payload survived unclobbered.
    reopened = AnnotationStore(ws["db_path"], manifest, protocol)
    loaded = reopened.get_record(sid, "A")
    assert loaded is not None
    assert loaded.version == 1
    assert loaded.payload["evidence_notes"] == "Tab 1 note"

    # Lock Pass A -> becomes immutable (duplicate completion or draft edit fails).
    locked = reopened.complete_pass_a(sid, _valid_a(sid, evidence_notes="Locked note"), expected_version=1)
    assert locked.status == "completed" and locked.version == 2
    with pytest.raises(PassAImmutableError):
        reopened.complete_pass_a(sid, _valid_a(sid, evidence_notes="Second lock"), expected_version=2)
    with pytest.raises(PassAImmutableError):
        reopened.save_draft(sid, "A", _valid_a(sid, evidence_notes="Revert draft"), expected_version=2)


def test_db_rollback_on_failure_and_append_only_triggers(tmp_path: Path) -> None:
    ws = _build_synthetic_workspace(tmp_path)
    manifest = load_frozen_manifests(ws["manifest_dir"], expected_total=ws["total"], verify_with_sampler=False)
    protocol = load_protocol_snapshot()
    store = AnnotationStore(ws["db_path"], manifest, protocol)
    sid = ws["p1_ids"][0]

    v1 = store.save_draft(sid, "A", _valid_a(sid, evidence_notes="Before error"), expected_version=0)
    revs_before = store.list_revisions(sid, "A")
    assert len(revs_before) == 1

    # Schema validation failure leaves DB untouched.
    with pytest.raises(RecordValidationError):
        store.complete_pass_a(sid, _valid_a(sid, evidence=[]), expected_version=v1.version)
    assert store.get_record(sid, "A").version == 1
    assert len(store.list_revisions(sid, "A")) == 1

    # Mid-transaction SQLite failure rolls back pass_records update atomically.
    conn = sqlite3.connect(str(ws["db_path"]))
    conn.execute(
        """
        CREATE TRIGGER trg_fail_revision_once
        BEFORE INSERT ON pass_revisions
        BEGIN
            SELECT RAISE(ABORT, 'simulated disk failure');
        END;
        """
    )
    conn.commit()
    conn.close()

    with pytest.raises(sqlite3.IntegrityError, match="simulated disk failure"):
        store.save_draft(sid, "A", _valid_a(sid, evidence_notes="Should rollback"), expected_version=1)

    after_fail = store.get_record(sid, "A")
    assert after_fail is not None
    assert after_fail.version == 1
    assert after_fail.payload["evidence_notes"] == "Before error"
    assert len(store.list_revisions(sid, "A")) == 1

    # Remove injected trigger; verify append-only triggers protect pass_revisions & sample_feedback.
    store.add_feedback(sid, "Calibration note", pass_context="A")
    conn = sqlite3.connect(str(ws["db_path"]))
    conn.execute("DROP TRIGGER trg_fail_revision_once")
    conn.commit()
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("DELETE FROM pass_revisions")
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("UPDATE sample_feedback SET note = 'tampered'")
    conn.close()


def test_active_elapsed_time_excludes_offline_gaps_and_heartbeat_preserves_cas(tmp_path: Path) -> None:
    ws = _build_synthetic_workspace(tmp_path)
    manifest = load_frozen_manifests(ws["manifest_dir"], expected_total=ws["total"], verify_with_sampler=False)
    protocol = load_protocol_snapshot()
    store = AnnotationStore(ws["db_path"], manifest, protocol, max_delta_seconds=60.0)
    sid1, sid2 = ws["p1_ids"][0], ws["p1_ids"][1]

    now = [1000.0]
    tracker = ActiveTimeTracker(max_delta_seconds=60.0, clock=lambda: now[0])

    assert tracker.focus(sid1, "A") == 0.0
    now[0] += 15.0
    v1 = store.save_draft(sid1, "A", _valid_a(sid1, evidence_notes="Step 1"), expected_version=0, elapsed_delta=tracker.consume_delta(sid1, "A"))
    assert v1.elapsed_seconds == pytest.approx(15.0)

    # Simulate 2 hours offline -> delta capped to 60.0s, not 7200s.
    now[0] += 7200.0
    hb_elapsed = store.record_heartbeat(sid1, "A", tracker.consume_delta(sid1, "A"))
    assert hb_elapsed == pytest.approx(75.0)
    # Heartbeat does not bump CAS version or create a spurious revision.
    rec = store.get_record(sid1, "A")
    assert rec is not None and rec.version == 1
    assert len(store.list_revisions(sid1, "A")) == 1

    # Switching to another sample resets timer with 0 delta charged to sid2.
    now[0] += 500.0
    assert tracker.focus(sid2, "A") == 0.0


# ---------------------------------------------------------------------------
# 5. Pilot Gate, Audit Freeze, Feedback, Null-Path & Single-Snapshot Export
# ---------------------------------------------------------------------------


def test_pilot_gate_audit_freeze_feedback_null_path_and_export(tmp_path: Path) -> None:
    ws = _build_synthetic_workspace(tmp_path, p1_count=2, p2_count=1, audit_train_count=1, audit_dev_count=1)
    manifest = load_frozen_manifests(ws["manifest_dir"], expected_total=ws["total"], verify_with_sampler=False)
    protocol = load_protocol_snapshot()
    store = AnnotationStore(ws["db_path"], manifest, protocol)

    audit_sid = ws["audit_ids"][0]
    # Audit is blocked until explicit reviewer protocol freeze is persisted.
    with pytest.raises(AuditGateError):
        store.save_draft(audit_sid, "A", _valid_a(audit_sid), expected_version=0)
    with pytest.raises(AuditGateError):
        store.freeze_protocol("   ")

    # Complete pilot_round_1 item 0 (with independent feedback) and item 1 (using missing_or_unusable null-path).
    s0, s1 = ws["p1_ids"]
    store.add_feedback(s0, "Edge case: check country cue", pass_context="A")
    store.add_feedback(s0, "Follow-up after Pass B", pass_context="B")
    store.complete_pass_a(s0, _valid_a(s0), expected_version=0, elapsed_delta=10.0)
    b0 = store.complete_pass_b(s0, _valid_b(s0), expected_version=0, elapsed_delta=12.0)
    # Updating completed Pass B keeps a single unique record (no duplicates).
    store.complete_pass_b(s0, _valid_b(s0, disagreement_notes="Minor wording note"), expected_version=b0.version, elapsed_delta=3.0)

    # Partial pair check: lock Pass A on s1 without completing Pass B yet -> s1 excluded from export.
    store.complete_pass_a(s1, _valid_a(s1), expected_version=0, elapsed_delta=8.0)
    partial_bundle = store.export_completed_pairs()
    assert partial_bundle.sample_ids == (s0,)

    # Pass B null-path: missing_or_unusable sets answer_type='unknown' and allows empty required_claims.
    null_b = canonicalize_pass_b_payload(
        {
            "sample_id": s1,
            "taxonomy_version": "0.2",
            "pass": "B",
            "answer_type": "name",
            "required_claims": [{"row_id": 1, "claim": "", "evidence": [], "support": None, "notes": ""}],
            "extra_reference_details": [],
            "answerability": "unanswerable",
            "reference_uncertainty": "missing_or_unusable",
            "disagreement_notes": "   ",
        },
        sample_id=s1,
        taxonomy_version="0.2",
    )
    assert null_b["answer_type"] == "unknown"
    assert null_b["required_claims"] == []
    assert null_b["disagreement_notes"] is None
    store.complete_pass_b(s1, null_b, expected_version=0, elapsed_delta=5.0)

    # Complete pilot_round_2 item 0.
    p2_sid = ws["p2_ids"][0]
    store.complete_pass_a(p2_sid, _valid_a(p2_sid), expected_version=0)
    store.complete_pass_b(p2_sid, _valid_b(p2_sid), expected_version=0)

    # Still locked until explicit reviewer protocol freeze is persisted.
    unlocked, reasons, freeze = store.get_audit_gate_status()
    assert not unlocked and freeze is None
    with pytest.raises(AuditGateError):
        store.save_draft(audit_sid, "A", _valid_a(audit_sid), expected_version=0)
    with pytest.raises(AuditGateError):
        store.freeze_protocol("   ")

    # Persist explicit freeze -> audit unlocks and survives restart!
    persisted_freeze = store.freeze_protocol("Both 30-item pilot rounds reviewed; freezing v0.2 provisional protocol.")
    assert persisted_freeze.pilot_round_1_completed == 2
    assert persisted_freeze.pilot_round_2_completed == 1

    reopened = AnnotationStore(ws["db_path"], manifest, protocol)
    unlocked2, reasons2, freeze2 = reopened.get_audit_gate_status()
    assert unlocked2 and reasons2 == [] and freeze2 is not None
    reopened.complete_pass_a(audit_sid, _valid_a(audit_sid), expected_version=0)
    reopened.complete_pass_b(audit_sid, _valid_b(audit_sid), expected_version=0)

    # Feedback persists independently and never leaks into Pass A/B JSONLs.
    fb = reopened.list_feedback(s0)
    assert [e.note for e in fb] == ["Edge case: check country cue", "Follow-up after Pass B"]

    # Single-snapshot paired export: matching IDs, no duplicates, schema-valid under official validator CLI.
    bundle = reopened.export_completed_pairs()
    assert bundle.sample_ids == (s0, s1, p2_sid, audit_sid)
    assert len(set(bundle.sample_ids)) == 4

    export_dir = tmp_path / "exports"
    written = write_export_bundle(bundle, export_dir)
    assert validator_main(["--pass", "a", str(written["pass_a"])]) == 0
    assert validator_main(["--pass", "b", str(written["pass_b"])]) == 0

    ids_a = [json.loads(line)["sample_id"] for line in bundle.pass_a_jsonl.splitlines() if line.strip()]
    ids_b = [json.loads(line)["sample_id"] for line in bundle.pass_b_jsonl.splitlines() if line.strip()]
    assert ids_a == ids_b == list(bundle.sample_ids)

    with zipfile.ZipFile(io.BytesIO(bundle.zip_bytes)) as zf:
        assert set(zf.namelist()) == {"pass_a.jsonl", "pass_b.jsonl", "feedback.jsonl", "export_manifest.json"}
        assert zf.read("pass_a.jsonl").decode("utf-8") == bundle.pass_a_jsonl
        assert zf.read("pass_b.jsonl").decode("utf-8") == bundle.pass_b_jsonl


def test_explicit_freeze_allowed_with_zero_or_partial_pilots(tmp_path: Path) -> None:
    protocol = load_protocol_snapshot()

    # Case 1: Zero pilots completed -> audit blocked before freeze, unlocks after explicit freeze with (0, 0).
    ws_zero = _build_synthetic_workspace(tmp_path / "zero", p1_count=2, p2_count=1, audit_train_count=1, audit_dev_count=1)
    manifest_zero = load_frozen_manifests(ws_zero["manifest_dir"], expected_total=ws_zero["total"], verify_with_sampler=False)
    store_zero = AnnotationStore(ws_zero["db_path"], manifest_zero, protocol)
    repo_zero = DatasetRepository(ws_zero["data_dir"])
    audit_sid = ws_zero["audit_ids"][0]

    unlocked, reasons, freeze = store_zero.get_audit_gate_status()
    assert not unlocked and freeze is None
    assert reasons == ["Explicit reviewer protocol freeze has not been persisted."]
    with pytest.raises(AuditGateError):
        store_zero.save_draft(audit_sid, "A", _valid_a(audit_sid), expected_version=0)
    with pytest.raises(AuditGateError):
        repo_zero.load_pass_b_input(audit_sid, "train", store=store_zero)
    with pytest.raises(AuditGateError):
        store_zero.freeze_protocol("   ")

    zero_freeze = store_zero.freeze_protocol("Reviewer freeze without pilots.")
    assert zero_freeze.pilot_round_1_completed == 0
    assert zero_freeze.pilot_round_2_completed == 0

    reopened_zero = AnnotationStore(ws_zero["db_path"], manifest_zero, protocol)
    unlocked_after, reasons_after, freeze_after = reopened_zero.get_audit_gate_status()
    assert unlocked_after and reasons_after == [] and freeze_after is not None
    assert (freeze_after.pilot_round_1_completed, freeze_after.pilot_round_2_completed) == (0, 0)

    # Protocol cannot be mutated after freeze.
    with pytest.raises(AuditGateError):
        reopened_zero.adopt_protocol_revision(protocol)

    # Blind Pass A then locked Pass B remains strictly enforced on audit items.
    with pytest.raises(PassALockError):
        repo_zero.load_pass_b_input(audit_sid, "train", store=reopened_zero)
    with pytest.raises(PassALockError):
        reopened_zero.save_draft(audit_sid, "B", _valid_b(audit_sid), expected_version=0)
    locked_a = reopened_zero.complete_pass_a(audit_sid, _valid_a(audit_sid), expected_version=0)
    with pytest.raises(PassAImmutableError):
        reopened_zero.save_draft(audit_sid, "A", _valid_a(audit_sid), expected_version=locked_a.version)
    inp_b = repo_zero.load_pass_b_input(audit_sid, "train", store=reopened_zero)
    assert inp_b["reference_answer"] == f"SENTINEL_REF_SECRET_{audit_sid}"
    reopened_zero.complete_pass_b(audit_sid, _valid_b(audit_sid), expected_version=0)

    export_manifest = json.loads(reopened_zero.export_completed_pairs(batch="audit").manifest_json)
    assert export_manifest["protocol_freeze"]["pilot_round_1_completed"] == 0
    assert export_manifest["protocol_freeze"]["pilot_round_2_completed"] == 0

    # Protocol drift on disk still re-locks audit in archived mode.
    tax_drift = tmp_path / "zero_tax_drift"
    prompts_drift = tmp_path / "zero_prompts_drift"
    shutil.copytree(DEFAULT_TAXONOMY_DIR, tax_drift)
    shutil.copytree(DEFAULT_PROMPTS_DIR, prompts_drift)
    cb = tax_drift / "codebook_v0.2.md"
    cb.write_text(cb.read_text(encoding="utf-8") + "\n<!-- drifted -->\n", encoding="utf-8")
    drifted = load_protocol_snapshot(tax_drift, prompts_drift)
    archived_zero = AnnotationStore(ws_zero["db_path"], manifest_zero, drifted, allow_archived_protocol=True)
    drifted_unlocked, drifted_reasons, _ = archived_zero.get_audit_gate_status()
    assert not drifted_unlocked and any("differ" in r for r in drifted_reasons)
    with pytest.raises(AuditGateError):
        archived_zero.save_draft(ws_zero["audit_ids"][1], "A", _valid_a(ws_zero["audit_ids"][1]), expected_version=0)

    # Case 2: Partial pilot completion -> records exact completed pair counts (ignoring drafts).
    ws_part = _build_synthetic_workspace(tmp_path / "partial", p1_count=2, p2_count=1, audit_train_count=1, audit_dev_count=1)
    manifest_part = load_frozen_manifests(ws_part["manifest_dir"], expected_total=ws_part["total"], verify_with_sampler=False)
    store_part = AnnotationStore(ws_part["db_path"], manifest_part, protocol)

    p1_done, p1_draft = ws_part["p1_ids"]
    store_part.complete_pass_a(p1_done, _valid_a(p1_done), expected_version=0)
    store_part.complete_pass_b(p1_done, _valid_b(p1_done), expected_version=0)
    store_part.save_draft(p1_draft, "A", _valid_a(p1_draft), expected_version=0)

    part_audit_sid = ws_part["audit_ids"][0]
    with pytest.raises(AuditGateError):
        store_part.save_draft(part_audit_sid, "A", _valid_a(part_audit_sid), expected_version=0)

    part_freeze = store_part.freeze_protocol("Reviewer freeze after partial pilot 1.")
    assert part_freeze.pilot_round_1_completed == 1
    assert part_freeze.pilot_round_2_completed == 0

    reopened_part = AnnotationStore(ws_part["db_path"], manifest_part, protocol)
    part_unlocked, part_reasons, part_loaded_freeze = reopened_part.get_audit_gate_status()
    assert part_unlocked and part_reasons == [] and part_loaded_freeze is not None
    assert (part_loaded_freeze.pilot_round_1_completed, part_loaded_freeze.pilot_round_2_completed) == (1, 0)
    reopened_part.complete_pass_a(part_audit_sid, _valid_a(part_audit_sid), expected_version=0)
    reopened_part.complete_pass_b(part_audit_sid, _valid_b(part_audit_sid), expected_version=0)


# ---------------------------------------------------------------------------
# 6. Streamlit AppTest End-to-End Blindness, Navigation, Claims & CAS Recovery
# ---------------------------------------------------------------------------


def test_apptest_sentinel_reference_inaccessible_in_pass_a_after_navigation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = _build_synthetic_workspace(tmp_path, p1_count=2, p2_count=1, audit_train_count=1, audit_dev_count=1)
    manifest = load_frozen_manifests(ws["manifest_dir"], expected_total=ws["total"], verify_with_sampler=False)
    protocol = load_protocol_snapshot()
    store = AnnotationStore(ws["db_path"], manifest, protocol)

    locked_sid, blind_sid = ws["p1_ids"][0], ws["p1_ids"][1]
    translations = tmp_path / "questions_vi.json"
    question_rows = DatasetRepository(ws["data_dir"])
    translations.write_text(
        json.dumps({
            hashlib.sha256(question_rows.load_pass_a_input(sid, "train")["question"].encode("utf-8")).hexdigest():
                f"Bản dịch {sid} <script>literal</script>"
            for sid in (locked_sid, blind_sid)
        }, ensure_ascii=False),
        encoding="utf-8",
    )
    monkeypatch.setattr(guide_mod, "_TRANSLATIONS_PATH", translations)
    # Lock Pass A ONLY on locked_sid; keep blind_sid in Pass A.
    store.complete_pass_a(locked_sid, _valid_a(locked_sid), expected_version=0)

    # Spy on DatasetRepository._default_reference_loader to prove blind_sid's reference is NEVER read.
    ref_reads: list[tuple[str, str]] = []
    orig_ref_loader = DatasetRepository._default_reference_loader

    def _spy_default_ref(self, sample_id: str, split: str) -> dict[str, Any]:
        ref_reads.append((sample_id, split))
        assert sample_id != blind_sid, f"Premature reference access for blind sample {sample_id}"
        return orig_ref_loader(self, sample_id, split)

    monkeypatch.setattr(DatasetRepository, "_default_reference_loader", _spy_default_ref)
    _patch_synthetic_app_manifest_loader(monkeypatch)
    monkeypatch.setenv("MMCQA_ANNOTATION_MANIFEST_DIR", str(ws["manifest_dir"]))
    monkeypatch.setenv("MMCQA_ANNOTATION_DATA_DIR", str(ws["data_dir"]))
    monkeypatch.setenv("MMCQA_ANNOTATION_DB_PATH", str(ws["db_path"]))
    monkeypatch.setenv("MMCQA_ANNOTATION_EXPECTED_TOTAL", str(ws["total"]))

    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.run()
    assert not at.exception
    # Default landing is locked Human Audit with zero premature reference reads.
    assert at.session_state["active_batch"] == "audit"
    assert ref_reads == []

    batch_box = [w for w in at.selectbox if w.key and w.key.startswith("batch_selector__")][0]
    batch_box.set_value("pilot_round_1").run()
    assert not at.exception

    # Optional Pilot Round 1 starts on locked_sid (first incomplete sample) in Pass B -> its sentinel reference is rendered as literal text.
    visible_b, state_b = _collect_apptest_visible_and_state(at)
    assert f"SENTINEL_REF_SECRET_{locked_sid}" in visible_b
    assert f"SENTINEL_REF_SECRET_{locked_sid}" not in state_b
    assert f"SENTINEL_REF_SECRET_{blind_sid}" not in visible_b
    assert f"SENTINEL_REF_SECRET_{blind_sid}" not in state_b
    assert ref_reads == [(locked_sid, "train")]
    assert f"Bản dịch {locked_sid} <script>literal</script>" in [el.value for el in at.text]
    lookup_b = at.selectbox(key="b_manual_label_lookup_B")
    assert "Mức hỗ trợ claim" in lookup_b.options and "Căn cứ (A và B)" in lookup_b.options
    lookup_b.set_value("Mức hỗ trợ claim").run()
    assert not at.exception
    assert any("| Có căn cứ |" in el.value
               and "`grounded`" in el.value for el in at.markdown)

    # Navigate from Pass B (locked_sid) to Pass A (blind_sid) via Next button.
    at.button(key="nav_next_btn").click().run()
    assert not at.exception

    visible_a, state_a = _collect_apptest_visible_and_state(at)
    # Neither reference sentinel nor manifest strata/model labels exist in Pass A UI or session state!
    for forbidden in (
        f"SENTINEL_REF_SECRET_{locked_sid}",
        f"SENTINEL_REF_SECRET_{blind_sid}",
        f"RISK_STRATUM_LEAK_{blind_sid}",
        f"MODEL_LABEL_LEAK_{blind_sid}",
        "Reference claims and answerability",
        "Train examples",
    ):
        assert forbidden not in visible_a, f"Leaked {forbidden!r} into Pass A UI"
        assert forbidden not in state_a, f"Leaked {forbidden!r} into Pass A session_state"

    # Reference loader was never called for blind_sid.
    assert all(sid != blind_sid for sid, _ in ref_reads)
    filtered_a = getattr(at.session_state, "filtered_state", {})
    assert not any(str(k).startswith(("b_", "pass_b_", "ref_")) for k in filtered_a)

    # Source question with markdown/HTML payload is rendered literally via st.text, NOT st.markdown.
    literal_texts = [el.value for el in at.text]
    markdown_texts = "\n".join(el.value for el in at.markdown)
    assert f"Bản dịch {blind_sid} <script>literal</script>" in literal_texts
    assert f"Bản dịch {locked_sid}" not in visible_a
    assert "<script>literal</script>" not in markdown_texts
    assert "Mức hỗ trợ claim" not in at.selectbox(key="manual_label_lookup_A").options
    assert "`architecture` | Kiến trúc" in markdown_texts
    assert any("**Injected** [link](http://example.invalid) <script>alert(1)</script>" in t for t in literal_texts)
    assert "<script>alert(1)</script>" not in markdown_texts

    # Edit Pass A draft in UI -> auto-saves to SQLite -> survives full AppTest restart!
    domain_box = [w for w in at.selectbox if w.key and w.key.startswith(f"a_domain__{blind_sid}__")][0]
    domain_box.select("architecture").run()
    assert not at.exception
    notes_area = [w for w in at.text_area if w.key and w.key.startswith(f"a_evidence_notes__{blind_sid}__")][0]
    notes_area.input("Auto-saved architectural cue").run()
    assert not at.exception

    persisted = AnnotationStore(ws["db_path"], manifest, protocol).get_record(blind_sid, "A")
    assert persisted is not None
    assert persisted.payload["domain"] == "architecture"
    assert persisted.payload["evidence_notes"] == "Auto-saved architectural cue"

    # Full AppTest restart reloads persisted Pass A draft from SQLite after selecting pilot_round_1 and navigating to blind_sid.
    at_restarted = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at_restarted.run()
    assert not at_restarted.exception
    batch_restarted = [w for w in at_restarted.selectbox if w.key and w.key.startswith("batch_selector__")][0]
    batch_restarted.set_value("pilot_round_1").run()
    assert not at_restarted.exception
    at_restarted.button(key="nav_next_btn").click().run()
    assert not at_restarted.exception
    reloaded_domain = [w for w in at_restarted.selectbox if w.key and w.key.startswith(f"a_domain__{blind_sid}__")][0]
    reloaded_notes = [w for w in at_restarted.text_area if w.key and w.key.startswith(f"a_evidence_notes__{blind_sid}__")][0]
    assert reloaded_domain.value == "architecture"
    assert reloaded_notes.value == "Auto-saved architectural cue"


def test_apptest_pass_b_stable_claim_rows_and_stale_write_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = _build_synthetic_workspace(tmp_path, p1_count=2, p2_count=1, audit_train_count=1, audit_dev_count=1)
    manifest = load_frozen_manifests(ws["manifest_dir"], expected_total=ws["total"], verify_with_sampler=False)
    protocol = load_protocol_snapshot()
    store = AnnotationStore(ws["db_path"], manifest, protocol)

    locked_sid = ws["p1_ids"][0]
    store.complete_pass_a(locked_sid, _valid_a(locked_sid), expected_version=0)

    _patch_synthetic_app_manifest_loader(monkeypatch)
    monkeypatch.setenv("MMCQA_ANNOTATION_MANIFEST_DIR", str(ws["manifest_dir"]))
    monkeypatch.setenv("MMCQA_ANNOTATION_DATA_DIR", str(ws["data_dir"]))
    monkeypatch.setenv("MMCQA_ANNOTATION_DB_PATH", str(ws["db_path"]))
    monkeypatch.setenv("MMCQA_ANNOTATION_EXPECTED_TOTAL", str(ws["total"]))

    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.run()
    assert not at.exception
    batch_box = [w for w in at.selectbox if w.key and w.key.startswith("batch_selector__")][0]
    batch_box.set_value("pilot_round_1").run()
    assert not at.exception

    # Add a second required claim row, fill both, then remove row 1 -> row 2 keeps its exact text.
    add_btn = [b for b in at.button if b.key and b.key.startswith(f"b_claim_add__{locked_sid}__")][0]
    add_btn.click().run()
    assert not at.exception

    c1_input = [w for w in at.text_input if w.key and w.key.endswith("__1") and "b_claim_text__" in w.key][0]
    c1_input.input("First claim to remove").run()
    c2_input = [w for w in at.text_input if w.key and w.key.endswith("__2") and "b_claim_text__" in w.key][0]
    c2_input.input("Second claim must stay intact").run()

    rm1_btn = [b for b in at.button if b.key and b.key.endswith("__1") and "b_claim_rm__" in b.key][0]
    rm1_btn.click().run()
    assert not at.exception

    remaining_inputs = [w for w in at.text_input if w.key and "b_claim_text__" in w.key]
    assert len(remaining_inputs) == 1
    assert remaining_inputs[0].value == "Second claim must stay intact"

    # Simulate another tab concurrently saving a newer version in SQLite.
    current_rec = store.get_record(locked_sid, "B")
    assert current_rec is not None
    store.save_draft(
        locked_sid,
        "B",
        {**current_rec.payload, "disagreement_notes": "Updated by another tab"},
        expected_version=current_rec.version,
    )

    # Now edit disagreement_notes in this stale tab -> StaleWriteError banner appears and user text is retained!
    dis_area = [w for w in at.text_area if w.key and w.key.startswith(f"b_disagreement__{locked_sid}__")][0]
    dis_area.input("My unsaved local note").run()
    assert not at.exception

    errors_text = "\n".join(el.value for el in at.error)
    assert "Stale write rejected" in errors_text
    dis_area_after = [w for w in at.text_area if w.key and w.key.startswith(f"b_disagreement__{locked_sid}__")][0]
    assert dis_area_after.value == "My unsaved local note"

    # Clicking Reload latest from DB recovers cleanly to the other tab's persisted value.
    reload_btn = [b for b in at.button if b.key and b.key.startswith(f"err_reload__{locked_sid}__")][0]
    reload_btn.click().run()
    assert not at.exception
    dis_reloaded = [w for w in at.text_area if w.key and w.key.startswith(f"b_disagreement__{locked_sid}__")][0]
    assert dis_reloaded.value == "Updated by another tab"


def test_canonicalize_pass_a_dependent_rules_and_unpresumed_subject_count() -> None:
    protocol = load_protocol_snapshot()
    base = _valid_a("s1")

    # Non-compound clears intent_secondary; country source 'none' clears country details.
    normalized = canonicalize_pass_a_payload(
        {
            **base,
            "compound": False,
            "intent_secondary": "description",
            "country": {"name": "Egypt", "attributed_to": "dish", "source": "none", "basis": "ignored"},
            "image_attributes": {"type": "photo", "subject_count_mode": "null", "subject_count": 3, "flags": []},
        },
        sample_id="s1",
        taxonomy_version="0.2",
    )
    assert normalized["intent_secondary"] is None
    assert normalized["country"] == {"name": None, "attributed_to": None, "source": "none", "basis": None}
    assert normalized["image_attributes"]["subject_count"] is None
    assert store_mod.validate_payload("a", normalized, protocol.schemas) == []

    # Unselected subject_count_mode in UI draft must NOT silently validate as null.
    unselected = canonicalize_pass_a_payload(
        {
            **base,
            "image_attributes": {"type": "photo", "subject_count_mode": None, "subject_count": None, "flags": []},
        },
        sample_id="s1",
        taxonomy_version="0.2",
    )
    assert store_mod.validate_payload("a", unselected, protocol.schemas)


def test_country_review_resume_lock_and_export(tmp_path: Path) -> None:
    ws = _build_synthetic_workspace(tmp_path, p1_count=2, p2_count=1, audit_train_count=1, audit_dev_count=1)
    manifest = load_frozen_manifests(ws["manifest_dir"], expected_total=ws["total"], verify_with_sampler=False)
    store = AnnotationStore(ws["db_path"], manifest, load_protocol_snapshot())
    first, second = ws["p1_ids"]
    review = {"pending": True, "clues": ["Quốc kỳ"], "note": "Cờ có răng cưa"}
    saved = store.save_draft(first, "A", _valid_a(first, country_review=review), expected_version=0)
    assert store.find_resume_sample_id("pilot_round_1") == second
    assert not store.pending_country_reviews("pilot_round_2")
    with pytest.raises(StaleWriteError):
        store.save_draft(first, "A", _valid_a(first), expected_version=0)
    with pytest.raises(store_mod.AnnotationStoreError, match="xác minh"):
        store.complete_pass_a(first, _valid_a(first), expected_version=saved.version)
    assert not store.is_pass_a_locked(first)
    store.save_draft(second, "A", _valid_a(second, country_review=review), expected_version=0)
    assert store.find_resume_sample_id("pilot_round_1", after=second) == first
    assert not store.export_completed_pairs().sample_ids
    resolved = store.save_draft(first, "A", _valid_a(first), expected_version=saved.version)
    store.complete_pass_a(first, resolved.payload, expected_version=resolved.version)
    store.complete_pass_b(first, _valid_b(first), expected_version=0)
    bundle = store.export_completed_pairs()
    assert bundle.sample_ids == (first,)
    assert "country_review" not in bundle.pass_a_jsonl
    assert store.find_resume_sample_id("pilot_round_1") == second


def test_apptest_country_review_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _build_synthetic_workspace(tmp_path, p1_count=1, p2_count=1, audit_train_count=1, audit_dev_count=1)
    _patch_synthetic_app_manifest_loader(monkeypatch)
    for key in ("manifest_dir", "data_dir", "db_path"):
        monkeypatch.setenv("MMCQA_ANNOTATION_" + key.upper(), str(ws[key]))
    monkeypatch.setenv("MMCQA_ANNOTATION_EXPECTED_TOTAL", str(ws["total"]))
    manifest = load_frozen_manifests(ws["manifest_dir"], expected_total=ws["total"], verify_with_sampler=False)
    store = AnnotationStore(ws["db_path"], manifest, load_protocol_snapshot())
    store.freeze_protocol("Test country review")
    first, second = ws["audit_ids"]
    store.save_draft(first, "A", _valid_a(first), expected_version=0)
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()

    def widget(kind, prefix):
        return next(w for w in getattr(at, kind) if w.key and w.key.startswith(prefix + "__"))

    widget("button", "lookup_country").click().run()
    assert not at.exception
    at.text_input(key="country_lookup_query").set_value("rang cua").run()
    assert not at.exception
    assert {m.value for m in at.markdown if m.value in {"**Bahrain**", "**Qatar**"}} == {
        "**Bahrain**", "**Qatar**"
    }
    assert "SENTINEL_REF_SECRET_" not in _collect_apptest_visible_and_state(at)[0]
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    widget("checkbox", "review_open").check().run()
    widget("button", "review_defer").click().run()
    assert at.error and not store.pending_country_reviews("audit")
    assert at.session_state["active_sample_id"] == first
    widget("multiselect", "review_clues").set_value(["Quốc kỳ", "Chữ viết"])
    widget("text_area", "review_note").set_value("Cờ cạnh biển hiệu")
    # A concurrent edit must block the navigation and preserve the local note.
    other = store.get_record(first, "A")
    store.save_draft(first, "A", _valid_a(first, evidence_notes="Concurrent edit"), expected_version=other.version)
    widget("button", "review_defer").click().run()
    assert at.session_state["active_sample_id"] == first
    assert at.session_state["write_error"]["kind"] == "stale"
    assert not store.pending_country_reviews("audit")
    assert store.get_record(first, "A").payload["evidence_notes"] == "Concurrent edit"
    assert widget("text_area", "review_note").value == "Cờ cạnh biển hiệu"
    widget("button", "err_force").click().run()
    widget("button", "review_defer").click().run()
    assert not at.exception
    assert at.session_state["active_sample_id"] == second
    assert store.pending_country_reviews("audit")[first]["note"] == "Cờ cạnh biển hiệu"
    assert store.get_record(first, "A").payload["evidence_notes"] == "Visible dish on a plate."
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert at.session_state["active_sample_id"] == second
    at.button(key="review_jump__" + first).click().run()
    assert widget("button", "a_lock_btn").disabled
    assert widget("text_area", "review_note").value == "Cờ cạnh biển hiệu"
    assert widget("multiselect", "review_clues").value == ["Quốc kỳ", "Chữ viết"]
    assert "SENTINEL_REF_SECRET_" not in _collect_apptest_visible_and_state(at)[0]
    widget("button", "review_resolve").click().run()
    assert not at.exception and not store.pending_country_reviews("audit")
    assert not widget("button", "a_lock_btn").disabled
    widget("button", "a_lock_btn").click().run()
    assert store.is_pass_a_locked(first)
    assert not at.exception


def test_apptest_audit_batch_visible_and_blocked_until_freeze(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = _build_synthetic_workspace(tmp_path, p1_count=1, p2_count=1, audit_train_count=1, audit_dev_count=1)
    _patch_synthetic_app_manifest_loader(monkeypatch)
    monkeypatch.setenv("MMCQA_ANNOTATION_MANIFEST_DIR", str(ws["manifest_dir"]))
    monkeypatch.setenv("MMCQA_ANNOTATION_DATA_DIR", str(ws["data_dir"]))
    monkeypatch.setenv("MMCQA_ANNOTATION_DB_PATH", str(ws["db_path"]))
    monkeypatch.setenv("MMCQA_ANNOTATION_EXPECTED_TOTAL", str(ws["total"]))

    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.run()
    assert not at.exception

    # Manual UI defaults directly to Human Audit with visible freeze controls and blocked audit items.
    assert at.session_state["active_batch"] == "audit"
    batch_box = [w for w in at.selectbox if w.key and w.key.startswith("batch_selector__")][0]
    assert batch_box.value == "audit"
    assert any("Human Audit" in opt for opt in batch_box.options)

    visible, state_blob = _collect_apptest_visible_and_state(at)
    assert "Điều kiện mở Human Audit" in visible
    assert "Audit train question 0?" not in visible
    assert f"SENTINEL_REF_SECRET_{ws['audit_ids'][0]}" not in visible
    assert f"SENTINEL_REF_SECRET_{ws['audit_ids'][0]}" not in state_blob
    assert any(b.key == "freeze_submit_btn" for b in at.button)

    # Freeze requires explicit checkbox confirmation and nonblank reviewer note.
    at.button(key="freeze_submit_btn").click().run()
    assert not at.exception
    assert any("xác nhận" in el.value.lower() for el in at.error)
    assert "Audit train question 0?" not in _collect_apptest_visible_and_state(at)[0]

    at.checkbox(key="freeze_confirm_check").set_value(True).run()
    at.button(key="freeze_submit_btn").click().run()
    assert not at.exception
    assert any("nonblank" in el.value.lower() for el in at.error)
    assert "Audit train question 0?" not in _collect_apptest_visible_and_state(at)[0]

    # Valid explicit freeze unlocks Human Audit with 0/1 pilots and opens blind Pass A (reference still hidden).
    at.text_area(key="freeze_reviewer_note").input("Freeze v0.2 directly for Human Audit.").run()
    at.button(key="freeze_submit_btn").click().run()
    assert not at.exception

    visible_unlocked, state_unlocked = _collect_apptest_visible_and_state(at)
    assert "Audit train question 0?" in visible_unlocked
    assert f"SENTINEL_REF_SECRET_{ws['audit_ids'][0]}" not in visible_unlocked
    assert f"SENTINEL_REF_SECRET_{ws['audit_ids'][0]}" not in state_unlocked

    manifest = load_frozen_manifests(ws["manifest_dir"], expected_total=ws["total"], verify_with_sampler=False)
    protocol = load_protocol_snapshot()
    unlocked, reasons, freeze = AnnotationStore(ws["db_path"], manifest, protocol).get_audit_gate_status()
    assert unlocked and reasons == [] and freeze is not None
    assert (freeze.pilot_round_1_completed, freeze.pilot_round_2_completed) == (0, 0)


def test_apptest_audit_tabs_keep_global_numbers_and_saved_drafts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = _build_synthetic_workspace(tmp_path, audit_train_count=192, audit_dev_count=48)
    _patch_synthetic_app_manifest_loader(monkeypatch)
    for key in ("manifest_dir", "data_dir", "db_path", "total"):
        env_key = "EXPECTED_TOTAL" if key == "total" else key.upper()
        monkeypatch.setenv(f"MMCQA_ANNOTATION_{env_key}", str(ws[key]))
    manifest = load_frozen_manifests(ws["manifest_dir"], expected_total=ws["total"], verify_with_sampler=False)
    store = AnnotationStore(ws["db_path"], manifest, load_protocol_snapshot())
    store.freeze_protocol("Test Human Audit assignments")
    first, last_hien, first_phat, last = (ws["audit_ids"][i] for i in (0, 119, 120, 239))
    old_draft = _valid_a(first, evidence_notes="Hiển's existing draft")
    store.save_draft(first, "A", old_draft, expected_version=0)
    review = {"pending": True, "clues": ["Quốc kỳ"], "note": "Cờ cạnh biển hiệu"}
    store.save_draft(last, "A", _valid_a(last, country_review=review), expected_version=0)

    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()

    def queue():
        return next(w for w in at.selectbox if w.key.startswith("nav_jump__"))

    assert not at.exception
    if "on_change" in app_mod.signature(app_mod.st.tabs).parameters:
        assert [tab.label for tab in at.tabs] == ["Hiển", "Phát"]
    assert len(queue().options) == 120
    assert queue().options[0].startswith("#1/240 · ")
    assert queue().options[-1].startswith("#120/240 · ")
    assert not any(b.key == f"review_jump__{last}" for b in at.button)
    assert at.session_state["pass_a_draft"]["evidence_notes"] == old_draft["evidence_notes"]
    queue().set_value(last_hien).run()
    assert at.button(key="nav_next_btn").disabled

    at.session_state["audit_assignee_picker"] = "Phát"
    at.run()
    assert not at.exception
    assert at.session_state["active_sample_id"] == first_phat
    assert at.button(key="nav_prev_btn").disabled
    assert len(queue().options) == 120
    assert queue().options[0].startswith("#121/240 · ")
    assert queue().options[-1].startswith("#240/240 · ")
    assert at.button(key=f"review_jump__{last}").label.startswith("Mở mẫu #240")
    assert {m.label: m.value for m in at.metric}["Cặp A+B hoàn tất"] == "0/120"
    assert f"SENTINEL_REF_SECRET_{first_phat}" not in _collect_apptest_visible_and_state(at)[0]
    queue().set_value(last).run()
    at.button(key="nav_resume_btn").click().run()
    assert at.session_state["active_sample_id"] == first_phat

    at.session_state["audit_assignee_picker"] = "Hiển"
    at.run()
    assert not at.exception
    assert at.session_state["active_sample_id"] == first
    assert at.session_state["pass_a_draft"]["evidence_notes"] == old_draft["evidence_notes"]
    assert store.get_record(first, "A").payload == old_draft


def test_apptest_second_tab_pass_a_commit_preserves_draft_and_hides_reference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = _build_synthetic_workspace(tmp_path, p1_count=2, p2_count=1, audit_train_count=1, audit_dev_count=1)
    manifest = load_frozen_manifests(ws["manifest_dir"], expected_total=ws["total"], verify_with_sampler=False)
    protocol = load_protocol_snapshot()
    store = AnnotationStore(ws["db_path"], manifest, protocol)
    sid = ws["p1_ids"][0]

    _patch_synthetic_app_manifest_loader(monkeypatch)
    monkeypatch.setenv("MMCQA_ANNOTATION_MANIFEST_DIR", str(ws["manifest_dir"]))
    monkeypatch.setenv("MMCQA_ANNOTATION_DATA_DIR", str(ws["data_dir"]))
    monkeypatch.setenv("MMCQA_ANNOTATION_DB_PATH", str(ws["db_path"]))
    monkeypatch.setenv("MMCQA_ANNOTATION_EXPECTED_TOTAL", str(ws["total"]))

    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.run()
    assert not at.exception
    batch_box = [w for w in at.selectbox if w.key and w.key.startswith("batch_selector__")][0]
    batch_box.set_value("pilot_round_1").run()
    assert not at.exception

    # Local tab edits Pass A draft.
    notes_area = [w for w in at.text_area if w.key and w.key.startswith(f"a_evidence_notes__{sid}__")][0]
    notes_area.input("Local tab Pass A draft").run()
    assert not at.exception

    # Second tab commits & locks Pass A concurrently.
    rec_a = store.get_record(sid, "A")
    assert rec_a is not None
    store.complete_pass_a(sid, _valid_a(sid, evidence_notes="Committed in tab 2"), expected_version=rec_a.version)

    # Next rerun in tab 1 must NOT discard local draft or reveal reference automatically.
    at.run()
    assert not at.exception
    visible, state_blob = _collect_apptest_visible_and_state(at)
    assert f"SENTINEL_REF_SECRET_{sid}" not in visible
    assert f"SENTINEL_REF_SECRET_{sid}" not in state_blob
    assert any("committed in another tab" in el.value.lower() for el in at.error)
    notes_after = [w for w in at.text_area if w.key and w.key.startswith(f"a_evidence_notes__{sid}__")][0]
    assert notes_after.value == "Local tab Pass A draft"

    # Explicit click loads committed state and proceeds to Pass B.
    load_btn = [b for b in at.button if b.key == f"err_load_locked_a__{sid}"][0]
    load_btn.click().run()
    assert not at.exception
    visible_b, _ = _collect_apptest_visible_and_state(at)
    assert f"SENTINEL_REF_SECRET_{sid}" in visible_b


def test_apptest_completed_pass_b_is_readonly_and_export_failure_reported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = _build_synthetic_workspace(tmp_path, p1_count=1, p2_count=1, audit_train_count=1, audit_dev_count=1)
    manifest = load_frozen_manifests(ws["manifest_dir"], expected_total=ws["total"], verify_with_sampler=False)
    protocol = load_protocol_snapshot()
    store = AnnotationStore(ws["db_path"], manifest, protocol)
    sid = ws["p1_ids"][0]
    store.complete_pass_a(sid, _valid_a(sid), expected_version=0)
    store.complete_pass_b(sid, _valid_b(sid), expected_version=0)

    _patch_synthetic_app_manifest_loader(monkeypatch)
    monkeypatch.setenv("MMCQA_ANNOTATION_MANIFEST_DIR", str(ws["manifest_dir"]))
    monkeypatch.setenv("MMCQA_ANNOTATION_DATA_DIR", str(ws["data_dir"]))
    monkeypatch.setenv("MMCQA_ANNOTATION_DB_PATH", str(ws["db_path"]))
    monkeypatch.setenv("MMCQA_ANNOTATION_EXPECTED_TOTAL", str(ws["total"]))

    def _fail_write_export(*_args: Any, **_kwargs: Any) -> dict[str, Path]:
        raise OSError("disk full")

    monkeypatch.setattr(store_mod, "write_export_bundle", _fail_write_export)

    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.run()
    assert not at.exception

    batch_box = [w for w in at.selectbox if w.key and w.key.startswith("batch_selector__")][0]
    if batch_box.value != "pilot_round_1":
        batch_box.set_value("pilot_round_1").run()
        assert not at.exception

    # Completed Pass B form controls are read-only and submit button is absent.
    dis_area = [w for w in at.text_area if w.key and w.key.startswith(f"b_disagreement__{sid}__")][0]
    assert dis_area.proto.disabled is True
    assert not any(b.key and b.key.startswith(f"b_complete_btn__{sid}__") for b in at.button)

    # Export disk write failure is visibly reported without raising an exception.
    at.button(key="prepare_export_btn").click().run()
    assert not at.exception
    at.button(key="write_export_disk_btn").click().run()
    assert not at.exception
    assert any("disk full" in el.value for el in at.error)


@pytest.mark.parametrize("scenario", ["complete", "unauthorized", "partial", "transport", "legacy"])
def test_api_cost_pilot_app(tmp_path, monkeypatch, scenario):
    from dataclasses import replace
    from jsonschema import Draft202012Validator

    from annotation import api_cost_pilot as pilot
    from annotation.runner import FakeClient

    workspace = _build_synthetic_workspace(tmp_path, p1_count=7, p2_count=7)
    real_loader = store_mod.load_frozen_manifests
    data_dir = workspace["data_dir"]
    eda_root = tmp_path / "eda"
    image_table = eda_root / "labeled" / "tables" / "train_images.csv"
    image_table.parent.mkdir(parents=True)
    image_table.write_text(
        "image,sha256,status\n" + "".join(
            f"images/{path.name},{hashlib.sha256(path.read_bytes()).hexdigest()},ok\n"
            for path in sorted((data_dir / "images").iterdir())
        ),
        encoding="utf-8",
    )

    def load_fixture(manifest_dir, *, expected_total, **_):
        bundle = real_loader(manifest_dir, expected_total=expected_total, verify_with_sampler=False)
        parquet_paths = {split: data_dir / "rows" / f"qa_mena_{split}_en.parquet" for split in ("train", "dev")}
        return replace(
            bundle,
            sampler_verified=True,
            expected_parquet_sha256={
                split: hashlib.sha256(path.read_bytes()).hexdigest() for split, path in parquet_paths.items()
            },
            freeze_metadata={
                "inputs": {"train_images_csv": {"sha256": hashlib.sha256(image_table.read_bytes()).hexdigest()}}
            },
        )

    monkeypatch.setattr(store_mod, "load_frozen_manifests", load_fixture)
    monkeypatch.setattr(pilot, "DEFAULT_EDA_ROOT", eda_root)
    report_dir = tmp_path / "mock-api-cost-pilot"
    monkeypatch.setattr(pilot, "REPORT_DIR", report_dir)
    monkeypatch.delenv("DEEPINFRA_API_KEY", raising=False)
    calls, refs = [], []
    load_reference = DatasetRepository._load_reference_input

    def checked_reference(repo, sample_id, split):
        last = json.loads((report_dir / "run.json").read_text(encoding="utf-8"))["attempts"][-1]
        assert last["status"] == "valid_pass_a" and last["sample_id"] == sample_id and split == "train"
        pair_dir = report_dir / "records" / last["model"] / split / hashlib.sha256(sample_id.encode()).hexdigest()
        valid = json.loads((pair_dir / "pass_a.json").read_text(encoding="utf-8"))
        assert valid["pass"] == "A" and valid["sample_id"] == sample_id
        row = load_reference(repo, sample_id, split)
        assert row["reference_answer"] == f"SENTINEL_REF_SECRET_{sample_id}"
        refs.append((last["model"], sample_id, row["reference_answer"]))
        return row

    def post(session, url, *, headers, json: dict, timeout, allow_redirects):
        import json as json_lib

        assert url == pilot.ENDPOINT
        assert headers["Authorization"] == "Bearer synthetic-key"
        assert not allow_redirects and not session.trust_env
        assert session.get_adapter(url).max_retries.total == 0
        last = json_lib.loads((report_dir / "run.json").read_text(encoding="utf-8"))["attempts"][-1]
        name = last["pass"].lower()
        assert last["model"] == json["model"] and last["status"] == "dispatch_reserved"
        assert json["max_tokens"] == pilot.MAX_TOKENS[name] and json["temperature"] == 0 and not json["stream"]
        assert json["reasoning_effort"] == "none"
        response_format = json["response_format"]
        assert response_format["type"] == "json_schema"
        structured = response_format["json_schema"]
        assert structured["name"] == f"mmcultureqa_pass_{name}" and structured["strict"] is True
        schema = structured["schema"]
        assert "sample_id" not in schema["properties"] and schema["additionalProperties"] is False
        assert "if" not in schema and "allOf" not in schema
        system, user = json["messages"]
        assert system["content"].startswith(f"MMCultureQA English MENA | Taxonomy 0.2 | Pass {name.upper()}")
        content = user["content"]
        assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
        if name == "a":
            assert {"domain", "subcategory", "skills"} <= set(schema["required"])
            assert "visual_perception" in schema["properties"]["skills"]["items"]["enum"]
            assert len(content) == 2 and "SENTINEL_REF_SECRET" not in repr(json)
            assert "## Reference claims and answerability" not in system["content"]
            reference_answer = None
        else:
            assert "required_claims" in schema["required"]
            assert "## Reference claims and answerability" in system["content"]
            assert refs[-1][:2] == (json["model"], last["sample_id"])
            reference_answer = refs[-1][2]
            assert content[:2] == calls[-1][1]["messages"][1]["content"]
            assert content[2] == {"type": "text", "text": "Official reference answer:\n" + reference_answer}
        calls.append((last, json))
        if scenario == "transport" and len(calls) == 1:
            raise pilot.requests.ReadTimeout("RAW_TIMEOUT_SECRET synthetic-key")
        response = pilot.requests.Response()
        response.status_code = 401 if scenario == "unauthorized" else 200
        usage = {
            "prompt_tokens": 1000, "completion_tokens": 300,
            "prompt_tokens_details": {"cached_tokens": 200},
            "completion_tokens_details": {"reasoning_tokens": 100},
        }
        if len(calls) == 1:
            usage["estimated_cost"] = 0.001
        if scenario == "unauthorized" or (scenario == "partial" and len(calls) == 3):
            usage = {}
        answer = FakeClient().complete(pass_name=name, sample={"reference_answer": reference_answer})
        Draft202012Validator.check_schema(schema)
        Draft202012Validator(schema).validate(json_lib.loads(answer))
        if name == "b":
            mimo_b_count = sum(row["model"] == pilot.MODELS[0] and row["pass"] == "B" for row, _ in calls)
            if scenario == "partial" and json["model"] == pilot.MODELS[0]:
                if mimo_b_count == 1:
                    answer = "Invalid JSON with " + reference_answer
                elif mimo_b_count == 2:
                    bad = json_lib.loads(answer)
                    bad["required_claims"][0]["support"] = reference_answer
                    answer = json_lib.dumps(bad)
        if scenario == "partial" and len(calls) == 1:
            # This record passes the projected schema but violates the full domain/subcategory rule.
            bad = json_lib.loads(answer)
            bad["domain"] = "architecture"
            Draft202012Validator(schema).validate(bad)
            answer = json_lib.dumps(bad)
        response._content = store_mod.canonical_json({
            "model": json["model"], "usage": usage,
            "choices": [{"finish_reason": "stop", "message": {"content": answer}}],
        }).encode()
        return response

    monkeypatch.setattr(pilot.requests.Session, "post", post)
    monkeypatch.setattr(DatasetRepository, "_load_reference_input", checked_reference)
    monkeypatch.setenv("MMCQA_ANNOTATION_MANIFEST_DIR", str(workspace["manifest_dir"]))
    monkeypatch.setenv("MMCQA_ANNOTATION_DATA_DIR", str(data_dir))
    monkeypatch.setenv("MMCQA_ANNOTATION_DB_PATH", str(workspace["db_path"]))
    monkeypatch.setenv("MMCQA_ANNOTATION_EXPECTED_TOTAL", str(workspace["total"]))
    at = AppTest.from_file(str(APP_PATH), default_timeout=120)
    at.secrets["fixture_only"] = True
    at.session_state["workspace_view"] = "API Cost Pilot"
    at.run()
    assert not at.exception and not at.error
    assert at.radio(key="workspace_view").value == "API Cost Pilot"
    assert at.title[0].value == "API Cost Pilot"
    assert at.button[0].disabled
    first_ids = list(at.dataframe[0].value["sample_id"])
    assert len(set(first_ids)) == 10
    assert set(first_ids) <= set(workspace["p1_ids"] + workspace["p2_ids"])

    at.number_input[0].set_value(8).run()
    chosen_ids = list(at.dataframe[0].value["sample_id"])
    assert first_ids != chosen_ids
    assert not calls and not refs and not report_dir.exists()
    if scenario == "legacy":
        at.secrets["DEEPINFRA_API_KEY"] = "synthetic-key"
        legacy = {"seed": 8, "status": "stopped", "attempt_cap": 20, "pass": "A",
                  "summary": [], "attempts": [{"status": "http_error"}]}
        historical_reports = {}
        for folder, label, report in (
            ("live", "Previous live report", legacy),
            ("live-structured", "Structured follow-up", {**legacy, "seed": 20261211, "attempt_cap": 40}),
        ):
            previous = report_dir.with_name(folder) / "run.json"
            previous.parent.mkdir()
            previous.write_text(json.dumps(report), encoding="utf-8")
            historical_reports[label] = (previous, previous.read_bytes(), report["attempt_cap"])
        at.run()
        assert not at.exception and not at.error and not at.button[0].disabled
        assert at.radio(key="api_pilot_run_view").value == pilot.CURRENT_RUN_LABEL
        for label, (previous, original, attempt_cap) in historical_reports.items():
            at.radio(key="api_pilot_run_view").set_value(label).run()
            assert not at.exception and not at.error and not at.button
            assert f"1/{attempt_cap} lượt" in at.caption[1].value
            assert previous.read_bytes() == original
        at.radio(key="api_pilot_run_view").set_value(pilot.CURRENT_RUN_LABEL).run()
        assert not at.exception and not at.error and not at.button[0].disabled
        assert not report_dir.exists() and not calls
        return
    monkeypatch.setenv("DEEPINFRA_API_KEY", "synthetic-key")
    at.run()
    at.button[0].click().run()
    assert not at.exception and not at.error
    assert not workspace["db_path"].exists()
    assert "lượt" in at.caption[1].value

    serialized = (report_dir / "run.json").read_text(encoding="utf-8")
    report = json.loads(serialized)
    assert report["seed"] == 8 and report["sample_ids"] == chosen_ids
    assert "synthetic-key" not in serialized and "data:image/" not in serialized
    assert "SENTINEL_REF_SECRET" not in serialized and "RAW_TIMEOUT_SECRET" not in serialized
    assert (report_dir / "attempts.csv").is_file()
    csv_text = (report_dir / "attempts.csv").read_text(encoding="utf-8")
    assert "synthetic-key" not in csv_text and "RAW_TIMEOUT_SECRET" not in csv_text
    assert report["attempt_cap"] == 40
    assert report["passes"] == ["A", "B"]
    assert report["reasoning_effort"] == "none"
    assert report["response_format_by_pass"] == {"a": "json_schema", "b": "json_schema"}
    if scenario == "unauthorized":
        assert len(calls) == 1 and not refs
        assert report["status"] == "stopped"
        assert report["stop_reason"] == "auth_error"
        assert report["attempts"][0]["http_status"] == 401
        assert report["attempts"][0]["error_scope"] == "run"
        assert report["attempts"][0]["cost_usd"] is None
        assert report["skipped"][0]["status"] == "blocked_by_pass_a"
    elif scenario == "transport":
        assert len(calls) == 39 and len(refs) == 19
        assert report["status"] == "finished"
        assert report["attempts"][0]["status"] == "transport_error"
        assert report["attempts"][0]["error_scope"] == "pair"
        assert report["attempts"][0]["error_type"] == "ReadTimeout"
        assert report["attempts"][0]["http_status"] is None
        assert report["attempts"][0]["cost_usd"] is None
        assert (calls[0][0]["model"], calls[0][0]["sample_id"]) not in [ref[:2] for ref in refs]
        assert report["skipped"][0]["status"] == "blocked_by_pass_a"
        mimo, qwen = report["summary"]
        assert mimo["paired_complete"] == 9 and qwen["paired_complete"] == 10
        assert mimo["estimated_usd_1000_dev"] is None and qwen["estimated_usd_1000_dev"] is not None
    elif scenario == "partial":
        assert len(calls) == 39 and len(refs) == 19
        assert report["attempts"][0]["status"] == "invalid_pass_a"
        assert report["attempts"][0]["diagnostic"] == "schema_validation"
        assert (calls[0][0]["model"], calls[0][0]["sample_id"]) not in [ref[:2] for ref in refs]
        assert report["skipped"][0]["status"] == "blocked_by_pass_a"
        assert report["skipped"][0]["attempted"] is False
        mimo, qwen = report["summary"]
        assert mimo["paired_complete"] == 7 and mimo["failed_known_usd"] > 0.001
        bad_b = [row for row in report["attempts"] if row["status"] == "invalid_pass_b"]
        assert [row["diagnostic"] for row in bad_b] == ["invalid_json_object", "schema_validation"]
        assert bad_b[1]["schema_violations"] == [{
            "keyword": "enum", "schema_path": ["properties", "required_claims", "items", "properties", "support", "enum"]
        }]
        assert qwen["paired_complete"] == 10 and qwen["pairs_with_known_cost"] == 9
        assert qwen["total_usd"] is None
        assert all(row["estimated_usd_1000_dev"] is None for row in report["summary"])
        assert any("Cần đủ 10 cặp A+B hợp lệ" in entry.value for entry in at.info)
    else:
        assert len(calls) == 40 and len(refs) == 20
        assert report["status"] == "finished"
        for model in pilot.MODELS:
            for name in ("A", "B"):
                group = [row for row in report["attempts"] if row["model"] == model and row["pass"] == name]
                assert [row["sample_id"] for row in group] == chosen_ids
        for index in range(0, 40, 4):
            for offset in range(2):
                assert calls[index + offset][1]["messages"] == calls[index + offset + 2][1]["messages"]
        assert report["attempts"][0]["cost_basis"] == "provider_estimate"
        assert report["attempts"][1]["reasoning_tokens"] == 100
        rate_cost = (800 * 0.14 + 200 * 0.003 + 300 * 0.28) / 1e6
        assert report["attempts"][1]["cost_usd"] == pytest.approx(rate_cost)
        assert all(row["valid"] == 10 for row in report["pass_summary"])
        assert report["summary"][0]["estimated_usd_1000_dev"] == pytest.approx(100 * (0.001 + 19 * rate_cost))
    attempts = len(calls)
    at.run()
    restarted = AppTest.from_file(str(APP_PATH), default_timeout=120)
    restarted.session_state["workspace_view"] = "API Cost Pilot"
    restarted.run()
    assert not restarted.exception
    assert not restarted.button
    assert len(calls) == attempts


def test_pilot_flags_reasoning_only_truncation(tmp_path):
    from unittest.mock import Mock

    from annotation import api_cost_pilot as pilot

    session = Mock()
    reply = session.post.return_value
    reply.status_code = 200
    reply.json.return_value = {
        "model": pilot.MODELS[1],
        "usage": {"completion_tokens": 1024, "completion_tokens_details": {"reasoning_tokens": 1024}},
        "choices": [{"finish_reason": "length", "message": {"content": None}}],
    }
    path = tmp_path / "pass_a.json"
    schemas = load_protocol_snapshot().schemas
    result, stop = pilot._request(session, "synthetic-key", pilot.MODELS[1], "sample", "a", [], schemas, path)
    assert result["status"] == "output_limit" and result["diagnostic"] == "reasoning_consumed_output"
    assert result["reasoning_tokens"] == 1024 and not stop and not path.exists()
    assert session.post.call_count == 1


def _build_api_pilot_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, seed: int = 20261211) -> dict[str, Any]:
    """Create a fully offline synthetic manifest/dataset/EDA fixture for API Cost Pilot tests."""
    from dataclasses import replace

    from annotation import api_cost_pilot as pilot

    workspace = _build_synthetic_workspace(tmp_path, p1_count=7, p2_count=7)
    real_loader = store_mod.load_frozen_manifests
    data_dir = workspace["data_dir"]
    eda_root = tmp_path / "eda"
    image_table = eda_root / "labeled" / "tables" / "train_images.csv"
    image_table.parent.mkdir(parents=True)
    image_table.write_text(
        "image,sha256,status\n" + "".join(
            f"images/{path.name},{hashlib.sha256(path.read_bytes()).hexdigest()},ok\n"
            for path in sorted((data_dir / "images").iterdir())
        ),
        encoding="utf-8",
    )

    def load_fixture(manifest_dir, *, expected_total=None, **_):
        bundle = real_loader(manifest_dir, expected_total=expected_total, verify_with_sampler=False)
        parquet_paths = {split: data_dir / "rows" / f"qa_mena_{split}_en.parquet" for split in ("train", "dev")}
        return replace(
            bundle,
            sampler_verified=True,
            dataset_id="QCRI/MMCQA-SemEval27",
            dataset_revision="synthetic-rev-001",
            expected_parquet_sha256={
                split: hashlib.sha256(path.read_bytes()).hexdigest() for split, path in parquet_paths.items()
            },
            freeze_metadata={
                "inputs": {"train_images_csv": {"sha256": hashlib.sha256(image_table.read_bytes()).hexdigest()}}
            },
        )

    monkeypatch.setattr(store_mod, "load_frozen_manifests", load_fixture)
    monkeypatch.setattr(pilot, "DEFAULT_EDA_ROOT", eda_root)
    manifest = load_fixture(workspace["manifest_dir"], expected_total=workspace["total"])
    protocol = load_protocol_snapshot()
    dataset = DatasetRepository(data_dir, manifest=manifest)
    sample_ids = pilot.select_samples(manifest, seed)
    return {
        "workspace": workspace,
        "manifest": manifest,
        "protocol": protocol,
        "dataset": dataset,
        "sample_ids": sample_ids,
        "seed": seed,
        "eda_root": eda_root,
    }


def _make_mock_deepinfra_response(model: str, pass_name: str, reference_answer: str | None = None, *, cost: float = 0.002):
    from annotation import api_cost_pilot as pilot
    from annotation.runner import FakeClient

    response = pilot.requests.Response()
    response.status_code = 200
    answer = FakeClient().complete(pass_name=pass_name, sample={"reference_answer": reference_answer})
    response._content = store_mod.canonical_json({
        "model": model,
        "usage": {
            "prompt_tokens": 1200,
            "completion_tokens": 300,
            "prompt_tokens_details": {"cached_tokens": 0},
            "completion_tokens_details": {"reasoning_tokens": 0},
            "estimated_cost": cost,
        },
        "choices": [{"finish_reason": "stop", "message": {"content": answer}}],
    }).encode("utf-8")
    return response


def _seed_37_attempt_run(fixture: dict[str, Any], source_dir: Path) -> dict[str, Any]:
    """Create a 37-attempt stopped run mirroring live-strict-ab: 9 MiMo A+B, 9 Qwen A+B, 1 MiMo A transport_error."""
    from annotation import api_cost_pilot as pilot
    from annotation.runner import _publish_json

    manifest = fixture["manifest"]
    protocol = fixture["protocol"]
    sample_ids = fixture["sample_ids"]
    seed = fixture["seed"]
    source_dir.mkdir(parents=True, exist_ok=True)

    attempts = []
    for sid in sample_ids[:9]:
        for model in pilot.MODELS:
            pair_dir = pilot._pair_record_dir(source_dir / "records", model, pilot.SPLIT, sid)
            rec_a = _valid_a(sid)
            _publish_json(pair_dir / "pass_a.json", rec_a)
            rec_b = _valid_b(sid)
            _publish_json(pair_dir / "pass_b.json", rec_b)
            for pass_letter, cost in (("A", 0.001), ("B", 0.0015)):
                attempts.append({
                    "split": pilot.SPLIT,
                    "seed": seed,
                    "sample_id": sid,
                    "model": model,
                    "pass": pass_letter,
                    "attempted": True,
                    "status": f"valid_pass_{pass_letter.lower()}",
                    "latency_seconds": 12.0,
                    "http_status": 200,
                    "input_tokens": 5000,
                    "output_tokens": 250,
                    "cached_input_tokens": 0,
                    "reasoning_tokens": 0,
                    "provider_estimated_usd": cost,
                    "cost_usd": cost,
                    "cost_basis": "provider_estimate",
                })

    tenth_id = sample_ids[9]
    attempts.append({
        "split": pilot.SPLIT,
        "seed": seed,
        "sample_id": tenth_id,
        "model": pilot.MODELS[0],
        "pass": "A",
        "attempted": True,
        "status": "transport_error",
        "latency_seconds": 90.02,
        "http_status": None,
        "input_tokens": None,
        "output_tokens": None,
        "cached_input_tokens": None,
        "reasoning_tokens": None,
        "provider_estimated_usd": None,
        "cost_usd": None,
        "cost_basis": "unknown",
    })
    skipped = [{
        "split": pilot.SPLIT,
        "seed": seed,
        "sample_id": tenth_id,
        "model": pilot.MODELS[0],
        "pass": "B",
        "attempted": False,
        "status": "blocked_by_pass_a",
        "latency_seconds": None,
        "http_status": None,
        "input_tokens": None,
        "output_tokens": None,
        "cached_input_tokens": None,
        "reasoning_tokens": None,
        "provider_estimated_usd": None,
        "cost_usd": None,
        "cost_basis": "unknown",
        "diagnostic": None,
        "schema_violations": None,
    }]
    report = {
        "status": "stopped",
        "started_at": "2026-12-11T19:59:06.990303+00:00",
        "endpoint": pilot.ENDPOINT,
        "split": pilot.SPLIT,
        "passes": ["A", "B"],
        "seed": seed,
        "sample_ids": sample_ids,
        "models": list(pilot.MODELS),
        "attempt_cap": pilot.ATTEMPT_CAP,
        "dataset_id": manifest.dataset_id,
        "dataset_revision": manifest.dataset_revision,
        "manifest_fingerprint": manifest.manifest_fingerprint,
        "protocol_fingerprint": protocol.protocol_fingerprint,
        "max_tokens_by_pass": pilot.MAX_TOKENS,
        "temperature": pilot.TEMPERATURE,
        "service_tier": "standard",
        "reasoning_effort": pilot.REASONING_EFFORT,
        "response_format_by_pass": pilot.RESPONSE_FORMAT,
        "rates_as_of": pilot.RATE_DATE,
        "usd_per_million_tokens": pilot.RATES,
        "attempts": attempts,
        "skipped": skipped,
    }
    pilot._write_reports(source_dir, report)
    assert len(report["attempts"]) == 37
    return report


def test_api_pilot_mock_replay_37_attempts_resumes_only_qwen_ab(tmp_path, monkeypatch):
    import socket

    from annotation import api_cost_pilot as pilot

    def forbidden_network(*_args, **_kwargs):
        pytest.fail("Offline mock replay must never open a network socket.")

    monkeypatch.setattr(socket, "create_connection", forbidden_network)
    monkeypatch.setattr(socket.socket, "connect", forbidden_network)

    fixture = _build_api_pilot_fixture(tmp_path, monkeypatch)
    source_dir = tmp_path / "live-strict-ab"
    resume_dir = tmp_path / "live-strict-ab-resume"
    _seed_37_attempt_run(fixture, source_dir)

    orig_run_bytes = (source_dir / "run.json").read_bytes()
    orig_csv_bytes = (source_dir / "attempts.csv").read_bytes()
    orig_entries = sorted(p.relative_to(source_dir).as_posix() for p in source_dir.rglob("*"))
    expected_source_sha = hashlib.sha256(orig_run_bytes).hexdigest()
    tenth_id = fixture["sample_ids"][9]

    plan = pilot.plan_resume(source_dir, fixture["manifest"], fixture["protocol"], resume_dir=resume_dir)
    assert plan["pending_passes"] == [
        (pilot.MODELS[1], "train", tenth_id, "A"),
        (pilot.MODELS[1], "train", tenth_id, "B"),
    ]

    dispatched, ref_reads = [], []
    orig_ref = fixture["dataset"]._load_reference_input

    def spy_ref(sample_id, split):
        ref_reads.append((sample_id, split))
        return orig_ref(sample_id, split)

    monkeypatch.setattr(fixture["dataset"], "_load_reference_input", spy_ref)

    def mock_post(session, url, *, headers, json: dict, timeout, allow_redirects):
        current = store_mod.strict_loads((resume_dir / "run.json").read_text(encoding="utf-8"))
        reserved = current["attempts"][-1]
        assert reserved["status"] == "dispatch_reserved"
        pass_name = reserved["pass"].lower()
        assert json["model"] == pilot.MODELS[1]
        assert json["reasoning_effort"] == "none"
        assert json["response_format"]["type"] == "json_schema"
        assert json["response_format"]["json_schema"]["strict"] is True
        assert json["max_tokens"] == pilot.MAX_TOKENS[pass_name]
        assert json["temperature"] == 0
        dispatched.append((reserved["model"], reserved["split"], reserved["sample_id"], reserved["pass"]))
        ref_text = f"SENTINEL_REF_SECRET_{tenth_id}" if pass_name == "b" else None
        return _make_mock_deepinfra_response(json["model"], pass_name, ref_text, cost=0.0025)

    monkeypatch.setattr(pilot.requests.Session, "post", mock_post)

    resumed = pilot.resume_pilot(
        fixture["dataset"],
        fixture["manifest"],
        fixture["protocol"],
        "synthetic-key",
        source_dir,
        resume_dir,
    )

    assert dispatched == [
        (pilot.MODELS[1], "train", tenth_id, "A"),
        (pilot.MODELS[1], "train", tenth_id, "B"),
    ]
    assert ref_reads == [(tenth_id, "train")]
    assert resumed["status"] == "finished"
    assert resumed["is_resume"] is True
    assert resumed["source_report_sha256"] == expected_source_sha
    assert len(resumed["attempts"]) == 39
    mimo_sum, qwen_sum = resumed["summary"]
    assert mimo_sum["paired_complete"] == 9 and mimo_sum["attempts"] == 19 and mimo_sum["valid"] == 18
    assert mimo_sum["estimated_usd_1000_dev"] is None
    assert qwen_sum["paired_complete"] == 10 and qwen_sum["attempts"] == 20 and qwen_sum["valid"] == 20
    assert qwen_sum["estimated_usd_1000_dev"] is not None

    # Original report and directory stay completely untouched.
    assert (source_dir / "run.json").read_bytes() == orig_run_bytes
    assert (source_dir / "attempts.csv").read_bytes() == orig_csv_bytes
    assert sorted(p.relative_to(source_dir).as_posix() for p in source_dir.rglob("*")) == orig_entries
    assert (resume_dir / "run.json").is_file() and (resume_dir / "attempts.csv").is_file()

    # Re-running resume_pilot is idempotent and dispatches 0 extra requests.
    dispatched.clear()
    ref_reads.clear()
    again = pilot.resume_pilot(
        fixture["dataset"],
        fixture["manifest"],
        fixture["protocol"],
        "synthetic-key",
        source_dir,
        resume_dir,
    )
    assert dispatched == [] and ref_reads == [] and len(again["attempts"]) == 39


def test_api_pilot_mock_replay_real_37_attempt_artifact(tmp_path, monkeypatch):
    """Offline replay against a temp copy of the real 37-attempt live-strict-ab report when present locally."""
    import socket

    from annotation import api_cost_pilot as pilot

    real_source = pilot.REPORT_DIR
    if not (real_source / "run.json").is_file() or not (store_mod.DEFAULT_DATA_DIR / "rows" / "qa_mena_train_en.parquet").is_file():
        pytest.skip("Real local live-strict-ab artifact or Train parquet not available in this environment.")

    def forbidden_network(*_args, **_kwargs):
        pytest.fail("Real-artifact replay must stay 100% offline.")

    monkeypatch.setattr(socket, "create_connection", forbidden_network)
    monkeypatch.setattr(socket.socket, "connect", forbidden_network)

    copied_source = tmp_path / "live-strict-ab-copy"
    shutil.copytree(real_source, copied_source)
    resume_dir = pilot.default_resume_dir(copied_source)
    orig_bytes = (copied_source / "run.json").read_bytes()

    manifest = load_frozen_manifests(
        store_mod.DEFAULT_MANIFEST_DIR,
        expected_total=store_mod.DEFAULT_EXPECTED_TOTAL,
        verify_with_sampler=True,
        data_dir=store_mod.DEFAULT_DATA_DIR,
    )
    protocol = load_protocol_snapshot()
    dataset = DatasetRepository(store_mod.DEFAULT_DATA_DIR, manifest=manifest)

    target_id = "396ed641d19f6717c50128962188d3277fc68659ebec45ae5fb53eac9deb9f44"
    plan = pilot.plan_resume(copied_source, manifest, protocol, resume_dir=resume_dir)
    assert plan["pending_passes"] == [
        (pilot.MODELS[1], "train", target_id, "A"),
        (pilot.MODELS[1], "train", target_id, "B"),
    ]

    dispatched = []

    def mock_post(session, url, *, headers, json: dict, timeout, allow_redirects):
        current = store_mod.strict_loads((resume_dir / "run.json").read_text(encoding="utf-8"))
        reserved = current["attempts"][-1]
        assert reserved["status"] == "dispatch_reserved"
        pass_name = reserved["pass"].lower()
        dispatched.append((reserved["model"], reserved["split"], reserved["sample_id"], reserved["pass"]))
        return _make_mock_deepinfra_response(json["model"], pass_name, "synthetic-replay-ref" if pass_name == "b" else None)

    monkeypatch.setattr(pilot.requests.Session, "post", mock_post)
    resumed = pilot.resume_pilot(dataset, manifest, protocol, "synthetic-key", copied_source, resume_dir)

    assert dispatched == [
        (pilot.MODELS[1], "train", target_id, "A"),
        (pilot.MODELS[1], "train", target_id, "B"),
    ]
    assert resumed["status"] == "finished"
    assert len(resumed["attempts"]) == 39
    assert resumed["source_report_sha256"] == hashlib.sha256(orig_bytes).hexdigest()
    assert (copied_source / "run.json").read_bytes() == orig_bytes
    mimo_sum, qwen_sum = resumed["summary"]
    assert mimo_sum["paired_complete"] == 9 and qwen_sum["paired_complete"] == 10


@pytest.mark.parametrize("case", [
    "report_invalid_a",
    "corrupt_disk_a",
    "sha_mismatch_a",
    "missing_disk_a",
    "missing_record_hash_a",
    "missing_binding_hash_a",
    "wrong_run_binding_hash_a",
])
def test_api_pilot_resume_invalid_pass_a_blocks_pass_b_without_reading_reference(tmp_path, monkeypatch, case):
    from annotation import api_cost_pilot as pilot
    from annotation.runner import _publish_json

    fixture = _build_api_pilot_fixture(tmp_path, monkeypatch)
    source_dir = tmp_path / "src"
    resume_dir = pilot.default_resume_dir(source_dir)
    report = _seed_37_attempt_run(fixture, source_dir)
    tenth_id = fixture["sample_ids"][9]
    qwen = pilot.MODELS[1]
    qwen_dir = pilot._pair_record_dir(source_dir / "records", qwen, pilot.SPLIT, tenth_id)

    if case == "report_invalid_a":
        # Even if a stray valid pass_a.json exists on disk, invalid Pass A attempt must block B.
        _publish_json(qwen_dir / "pass_a.json", _valid_a(tenth_id))
        report["attempts"].append({
            "split": pilot.SPLIT, "seed": fixture["seed"], "sample_id": tenth_id, "model": qwen,
            "pass": "A", "attempted": True, "status": "invalid_pass_a", "diagnostic": "schema_validation",
            "latency_seconds": 5.0, "http_status": 200, **pilot._usage(qwen, None),
        })
    elif case == "corrupt_disk_a":
        _publish_json(qwen_dir / "pass_a.json", {**_valid_a(tenth_id), "domain": "architecture"})
        rec_sha = hashlib.sha256((qwen_dir / "pass_a.json").read_bytes()).hexdigest()
        rec_bind = pilot._record_binding_hash(report, qwen, pilot.SPLIT, tenth_id, "A", rec_sha)
        report["attempts"].append({
            "split": pilot.SPLIT, "seed": fixture["seed"], "sample_id": tenth_id, "model": qwen,
            "pass": "A", "attempted": True, "status": "valid_pass_a",
            "record_sha256": rec_sha, "record_provenance_sha256": rec_bind,
            "latency_seconds": 5.0, "http_status": 200, **pilot._usage(qwen, {"estimated_cost": 0.002}),
        })
    elif case == "sha_mismatch_a":
        _publish_json(qwen_dir / "pass_a.json", _valid_a(tenth_id))
        fake_sha = "0" * 64
        rec_bind = pilot._record_binding_hash(report, qwen, pilot.SPLIT, tenth_id, "A", fake_sha)
        report["attempts"].append({
            "split": pilot.SPLIT, "seed": fixture["seed"], "sample_id": tenth_id, "model": qwen,
            "pass": "A", "attempted": True, "status": "valid_pass_a",
            "record_sha256": fake_sha, "record_provenance_sha256": rec_bind,
            "latency_seconds": 5.0, "http_status": 200, **pilot._usage(qwen, {"estimated_cost": 0.002}),
        })
    elif case == "missing_record_hash_a":
        _publish_json(qwen_dir / "pass_a.json", _valid_a(tenth_id))
        report["attempts"].append({
            "split": pilot.SPLIT, "seed": fixture["seed"], "sample_id": tenth_id, "model": qwen,
            "pass": "A", "attempted": True, "status": "valid_pass_a",
            "latency_seconds": 5.0, "http_status": 200, **pilot._usage(qwen, {"estimated_cost": 0.002}),
        })
    elif case == "missing_binding_hash_a":
        _publish_json(qwen_dir / "pass_a.json", _valid_a(tenth_id))
        rec_sha = hashlib.sha256((qwen_dir / "pass_a.json").read_bytes()).hexdigest()
        report["attempts"].append({
            "split": pilot.SPLIT, "seed": fixture["seed"], "sample_id": tenth_id, "model": qwen,
            "pass": "A", "attempted": True, "status": "valid_pass_a", "record_sha256": rec_sha,
            "latency_seconds": 5.0, "http_status": 200, **pilot._usage(qwen, {"estimated_cost": 0.002}),
        })
    elif case == "wrong_run_binding_hash_a":
        _publish_json(qwen_dir / "pass_a.json", _valid_a(tenth_id))
        rec_sha = hashlib.sha256((qwen_dir / "pass_a.json").read_bytes()).hexdigest()
        other_run_bind = pilot._record_binding_hash({**report, "seed": fixture["seed"] + 1}, qwen, pilot.SPLIT, tenth_id, "A", rec_sha)
        report["attempts"].append({
            "split": pilot.SPLIT, "seed": fixture["seed"], "sample_id": tenth_id, "model": qwen,
            "pass": "A", "attempted": True, "status": "valid_pass_a",
            "record_sha256": rec_sha, "record_provenance_sha256": other_run_bind,
            "latency_seconds": 5.0, "http_status": 200, **pilot._usage(qwen, {"estimated_cost": 0.002}),
        })
    else:
        fake_sha = "a" * 64
        rec_bind = pilot._record_binding_hash(report, qwen, pilot.SPLIT, tenth_id, "A", fake_sha)
        report["attempts"].append({
            "split": pilot.SPLIT, "seed": fixture["seed"], "sample_id": tenth_id, "model": qwen,
            "pass": "A", "attempted": True, "status": "valid_pass_a",
            "record_sha256": fake_sha, "record_provenance_sha256": rec_bind,
            "latency_seconds": 5.0, "http_status": 200, **pilot._usage(qwen, {"estimated_cost": 0.002}),
        })

    pilot._write_reports(source_dir, report)

    def forbidden_ref(*_args, **_kwargs):
        pytest.fail("Reference answer must NEVER be read when Pass A is invalid or lacks run-bound hash evidence.")

    def forbidden_post(*_args, **_kwargs):
        pytest.fail("No POST should be dispatched when Pass B is blocked by invalid Pass A.")

    monkeypatch.setattr(fixture["dataset"], "_load_reference_input", forbidden_ref)
    monkeypatch.setattr(pilot.requests.Session, "post", forbidden_post)

    resumed = pilot.resume_pilot(
        fixture["dataset"], fixture["manifest"], fixture["protocol"], "synthetic-key", source_dir, resume_dir
    )
    assert resumed["status"] == "finished"
    assert len(resumed["attempts"]) == 38
    qwen_skipped = [row for row in resumed["skipped"] if row["model"] == qwen and row["sample_id"] == tenth_id]
    assert len(qwen_skipped) == 1 and qwen_skipped[0]["pass"] == "B"
    assert qwen_skipped[0]["status"] == "blocked_by_pass_a"


def test_api_pilot_resume_valid_pass_a_runs_only_pass_b(tmp_path, monkeypatch):
    from annotation import api_cost_pilot as pilot
    from annotation.runner import _publish_json

    fixture = _build_api_pilot_fixture(tmp_path, monkeypatch)
    source_dir = tmp_path / "src"
    resume_dir = pilot.default_resume_dir(source_dir)
    report = _seed_37_attempt_run(fixture, source_dir)
    tenth_id = fixture["sample_ids"][9]
    qwen = pilot.MODELS[1]

    # Persist valid Pass A for Qwen #10 with matching SHA-256 and run-bound provenance hash, leaving Pass B unattempted.
    qwen_dir = pilot._pair_record_dir(source_dir / "records", qwen, pilot.SPLIT, tenth_id)
    _publish_json(qwen_dir / "pass_a.json", _valid_a(tenth_id))
    rec_sha = hashlib.sha256((qwen_dir / "pass_a.json").read_bytes()).hexdigest()
    rec_bind = pilot._record_binding_hash(report, qwen, pilot.SPLIT, tenth_id, "A", rec_sha)
    report["attempts"].append({
        "split": pilot.SPLIT, "seed": fixture["seed"], "sample_id": tenth_id, "model": qwen,
        "pass": "A", "attempted": True, "status": "valid_pass_a",
        "record_sha256": rec_sha, "record_provenance_sha256": rec_bind,
        "latency_seconds": 9.0, "http_status": 200, **pilot._usage(qwen, {"estimated_cost": 0.002}),
    })
    pilot._write_reports(source_dir, report)

    dispatched, ref_reads = [], []
    orig_ref = fixture["dataset"]._load_reference_input

    def spy_ref(sample_id, split):
        ref_reads.append((sample_id, split))
        return orig_ref(sample_id, split)

    def mock_post(session, url, *, headers, json: dict, timeout, allow_redirects):
        current = store_mod.strict_loads((resume_dir / "run.json").read_text(encoding="utf-8"))
        reserved = current["attempts"][-1]
        dispatched.append((reserved["model"], reserved["split"], reserved["sample_id"], reserved["pass"]))
        return _make_mock_deepinfra_response(json["model"], "b", f"SENTINEL_REF_SECRET_{tenth_id}", cost=0.003)

    monkeypatch.setattr(fixture["dataset"], "_load_reference_input", spy_ref)
    monkeypatch.setattr(pilot.requests.Session, "post", mock_post)

    resumed = pilot.resume_pilot(
        fixture["dataset"], fixture["manifest"], fixture["protocol"], "synthetic-key", source_dir, resume_dir
    )
    assert dispatched == [(qwen, "train", tenth_id, "B")]
    assert ref_reads == [(tenth_id, "train")]
    assert resumed["status"] == "finished" and len(resumed["attempts"]) == 39
    assert resumed["summary"][1]["paired_complete"] == 10
    assert (pilot._pair_record_dir(resume_dir / "records", qwen, pilot.SPLIT, tenth_id) / "pass_b.json").is_file()


@pytest.mark.parametrize("tamper", [
    "manifest_fingerprint",
    "protocol_fingerprint",
    "dataset_revision",
    "dataset_id",
    "reasoning_effort",
    "max_tokens_by_pass",
    "response_format_by_pass",
    "attempt_cap",
    "sample_ids",
    "prior_resume_source_hash",
])
def test_api_pilot_resume_rejects_wrong_provenance_and_config(tmp_path, monkeypatch, tamper):
    from annotation import api_cost_pilot as pilot

    fixture = _build_api_pilot_fixture(tmp_path, monkeypatch)
    source_dir = tmp_path / "src"
    resume_dir = pilot.default_resume_dir(source_dir)
    report = _seed_37_attempt_run(fixture, source_dir)

    if tamper == "prior_resume_source_hash":
        resume_dir.mkdir(parents=True)
        pilot._write_reports(resume_dir, {**report, "is_resume": True, "source_report_sha256": "f" * 64})
    else:
        tampered = copy.deepcopy(report)
        if tamper == "manifest_fingerprint":
            tampered["manifest_fingerprint"] = "0" * 64
        elif tamper == "protocol_fingerprint":
            tampered["protocol_fingerprint"] = "1" * 64
        elif tamper == "dataset_revision":
            tampered["dataset_revision"] = "wrong-revision"
        elif tamper == "dataset_id":
            tampered["dataset_id"] = "other/dataset"
        elif tamper == "reasoning_effort":
            tampered["reasoning_effort"] = "medium"
        elif tamper == "max_tokens_by_pass":
            tampered["max_tokens_by_pass"] = {"a": 2048, "b": 2048}
        elif tamper == "response_format_by_pass":
            tampered["response_format_by_pass"] = {"a": "json_object", "b": "json_schema"}
        elif tamper == "attempt_cap":
            tampered["attempt_cap"] = 41
        elif tamper == "sample_ids":
            tampered["sample_ids"] = list(reversed(tampered["sample_ids"]))
        pilot._write_reports(source_dir, tampered)

    orig_bytes = (source_dir / "run.json").read_bytes()

    def forbidden(*_args, **_kwargs):
        pytest.fail("Provenance mismatch must fail before any reference read or POST.")

    monkeypatch.setattr(fixture["dataset"], "_load_reference_input", forbidden)
    monkeypatch.setattr(pilot.requests.Session, "post", forbidden)

    with pytest.raises(ValueError):
        pilot.resume_pilot(
            fixture["dataset"], fixture["manifest"], fixture["protocol"], "synthetic-key", source_dir, resume_dir
        )
    assert (source_dir / "run.json").read_bytes() == orig_bytes


@pytest.mark.parametrize("failure_mode", ["401", "402", "403", "400", "unexpected_model", "invalid_url", "write_error", "cap_limit"])
def test_api_pilot_stops_safely_on_fatal_errors_and_cap(tmp_path, monkeypatch, failure_mode):
    from annotation import api_cost_pilot as pilot

    fixture = _build_api_pilot_fixture(tmp_path, monkeypatch)
    run_dir = tmp_path / f"run-{failure_mode}"
    calls, ref_reads = [], []
    orig_ref = fixture["dataset"]._load_reference_input

    def spy_ref(sample_id, split):
        ref_reads.append((sample_id, split))
        return orig_ref(sample_id, split)

    monkeypatch.setattr(fixture["dataset"], "_load_reference_input", spy_ref)

    if failure_mode == "cap_limit":
        source_dir = tmp_path / "src-cap"
        resume_dir = pilot.default_resume_dir(source_dir)
        report = _seed_37_attempt_run(fixture, source_dir)
        # Lower ATTEMPT_CAP to 38 consistently so Qwen #10 A runs (#38) and cap blocks Qwen #10 B before ref read/POST.
        monkeypatch.setattr(pilot, "ATTEMPT_CAP", 38)
        report["attempt_cap"] = 38
        pilot._write_reports(source_dir, report)

        def cap_post(session, url, *, headers, json: dict, timeout, allow_redirects):
            calls.append(json["model"])
            return _make_mock_deepinfra_response(json["model"], "a")

        monkeypatch.setattr(pilot.requests.Session, "post", cap_post)
        resumed = pilot.resume_pilot(
            fixture["dataset"], fixture["manifest"], fixture["protocol"], "synthetic-key", source_dir, resume_dir
        )
        assert len(calls) == 1 and ref_reads == []
        assert resumed["status"] == "stopped" and resumed["stop_reason"] == "attempt_cap_reached"
        assert len(resumed["attempts"]) == 38
        return

    if failure_mode == "write_error":
        orig_write = pilot._write_reports
        write_count = [0]

        def flaky_write(directory, report):
            write_count[0] += 1
            if write_count[0] == 2:
                # Fail when persisting the pre-POST reservation for attempt #1.
                raise PermissionError("RAW_DISK_SECRET synthetic-key")
            return orig_write(directory, report)

        monkeypatch.setattr(pilot, "_write_reports", flaky_write)

        def forbidden_post(*_args, **_kwargs):
            pytest.fail("POST must never be dispatched when reservation persistence fails.")

        monkeypatch.setattr(pilot.requests.Session, "post", forbidden_post)
        result = pilot.run_pilot(
            fixture["dataset"], fixture["manifest"], fixture["protocol"], fixture["seed"], "synthetic-key", run_dir, None
        )
        assert result["status"] == "stopped"
        assert result["stop_reason"] == "report_write_error"
        assert result["stop_error_type"] == "PermissionError"
        assert result["attempts"] == []
        raw_text = (run_dir / "run.json").read_text(encoding="utf-8")
        assert "RAW_DISK_SECRET" not in raw_text and "synthetic-key" not in raw_text
        return

    def fail_post(session, url, *, headers, json: dict, timeout, allow_redirects):
        calls.append(json["model"])
        if failure_mode == "invalid_url":
            raise pilot.requests.exceptions.InvalidURL("RAW_URL_SECRET synthetic-key")
        resp = pilot.requests.Response()
        if failure_mode == "unexpected_model":
            resp.status_code = 200
            resp._content = store_mod.canonical_json({"model": "untrusted/other-model", "choices": []}).encode()
            return resp
        resp.status_code = int(failure_mode)
        resp._content = store_mod.canonical_json({"error": "RAW_BODY_SECRET synthetic-key"}).encode()
        return resp

    monkeypatch.setattr(pilot.requests.Session, "post", fail_post)
    result = pilot.run_pilot(
        fixture["dataset"], fixture["manifest"], fixture["protocol"], fixture["seed"], "synthetic-key", run_dir, None
    )
    assert len(calls) == 1 and ref_reads == []
    assert result["status"] == "stopped"
    assert result["attempts"][0]["error_scope"] == "run"
    expected_reasons = {
        "401": "auth_error",
        "402": "billing_error",
        "403": "auth_error",
        "400": "model_or_config_error",
        "unexpected_model": "unexpected_model",
        "invalid_url": "request_config_error",
    }
    assert result["stop_reason"] == expected_reasons[failure_mode]
    if failure_mode == "invalid_url":
        assert result["attempts"][0]["error_type"] == "InvalidURL"
    raw_text = (run_dir / "run.json").read_text(encoding="utf-8")
    assert "RAW_BODY_SECRET" not in raw_text and "RAW_URL_SECRET" not in raw_text and "synthetic-key" not in raw_text


def test_api_pilot_crash_refresh_and_concurrent_sessions_prevent_duplicates(tmp_path, monkeypatch):
    import threading

    from annotation import api_cost_pilot as pilot

    fixture = _build_api_pilot_fixture(tmp_path, monkeypatch)
    source_dir = tmp_path / "live-strict-ab"
    resume_dir = pilot.default_resume_dir(source_dir)
    _seed_37_attempt_run(fixture, source_dir)
    tenth_id = fixture["sample_ids"][9]
    qwen = pilot.MODELS[1]

    # 1. Crash mid-POST during resume (attempt #38): reservation must be on disk BEFORE crash.
    crash_calls = []

    def crashing_post(session, url, *, headers, json: dict, timeout, allow_redirects):
        crash_calls.append(json["model"])
        saved = store_mod.strict_loads((resume_dir / "run.json").read_text(encoding="utf-8"))
        assert len(saved["attempts"]) == 38 and saved["attempts"][-1]["status"] == "dispatch_reserved"
        raise RuntimeError("simulated_process_crash_mid_post")

    monkeypatch.setattr(pilot.requests.Session, "post", crashing_post)
    with pytest.raises(RuntimeError, match="simulated_process_crash_mid_post"):
        pilot.resume_pilot(
            fixture["dataset"], fixture["manifest"], fixture["protocol"], "synthetic-key", source_dir, resume_dir
        )
    assert len(crash_calls) == 1

    # 2. Resuming after the crash marks #38 as unknown, does NOT retry it, and blocks Qwen #10 Pass B.
    def forbidden_post(*_args, **_kwargs):
        pytest.fail("Interrupted dispatch must be marked unknown and NEVER auto-retried.")

    def forbidden_ref(*_args, **_kwargs):
        pytest.fail("Reference must NEVER be loaded when Pass A is unknown.")

    monkeypatch.setattr(pilot.requests.Session, "post", forbidden_post)
    monkeypatch.setattr(fixture["dataset"], "_load_reference_input", forbidden_ref)
    recovered = pilot.resume_pilot(
        fixture["dataset"], fixture["manifest"], fixture["protocol"], "synthetic-key", source_dir, resume_dir
    )
    assert recovered["status"] == "finished"
    assert len(recovered["attempts"]) == 38
    assert recovered["attempts"][-1]["status"] == "unknown"
    assert recovered["attempts"][-1]["diagnostic"] == "interrupted_dispatch"
    assert recovered["attempts"][-1]["cost_usd"] is None
    assert recovered["attempts"][-1]["cost_basis"] == "unknown"
    assert any(
        r["model"] == qwen and r["sample_id"] == tenth_id and r["pass"] == "B" and r["status"] == "blocked_by_pass_a"
        for r in recovered["skipped"]
    )

    # 3. Concurrent sessions on the same run directory: second session gets PilotLockError with 0 POSTs.
    concurrent_src = tmp_path / "concurrent-src"
    concurrent_res = pilot.default_resume_dir(concurrent_src)
    _seed_37_attempt_run(fixture, concurrent_src)
    entered_post = threading.Event()
    release_post = threading.Event()
    concurrent_calls = []

    def blocking_post(session, url, *, headers, json: dict, timeout, allow_redirects):
        concurrent_calls.append(json["model"])
        entered_post.set()
        release_post.wait(timeout=10)
        return _make_mock_deepinfra_response(json["model"], "a" if len(concurrent_calls) == 1 else "b", "ref")

    monkeypatch.setattr(pilot.requests.Session, "post", blocking_post)
    monkeypatch.setattr(fixture["dataset"], "_load_reference_input", lambda sid, split: {
        "id": sid, "image": f"images/{sid}.jpg", "question": fixture["dataset"].load_pass_a_input(sid, split)["question"],
        "reference_answer": f"SENTINEL_REF_SECRET_{sid}",
    })

    worker_error = []

    def worker():
        try:
            pilot.resume_pilot(
                fixture["dataset"], fixture["manifest"], fixture["protocol"], "synthetic-key",
                concurrent_src, concurrent_res,
            )
        except Exception as exc:
            worker_error.append(exc)

    thread = threading.Thread(target=worker)
    thread.start()
    assert entered_post.wait(timeout=10)
    try:
        with pytest.raises(pilot.PilotLockError):
            pilot.resume_pilot(
                fixture["dataset"], fixture["manifest"], fixture["protocol"], "synthetic-key",
                concurrent_src, concurrent_res,
            )
    finally:
        release_post.set()
        thread.join(timeout=10)
    assert not worker_error
    assert len(concurrent_calls) == 2

    # 4. Streamlit AppTest resume button + refresh sends no duplicates and preserves original report.
    ui_source = tmp_path / "ui-strict-ab"
    ui_resume = pilot.default_resume_dir(ui_source)
    _seed_37_attempt_run(fixture, ui_source)
    ui_orig_bytes = (ui_source / "run.json").read_bytes()
    ui_calls = []

    def ui_post(session, url, *, headers, json: dict, timeout, allow_redirects):
        current = store_mod.strict_loads((ui_resume / "run.json").read_text(encoding="utf-8"))
        pass_name = current["attempts"][-1]["pass"].lower()
        ui_calls.append((json["model"], pass_name))
        return _make_mock_deepinfra_response(json["model"], pass_name, f"SENTINEL_REF_SECRET_{tenth_id}")

    monkeypatch.setattr(pilot, "REPORT_DIR", ui_source)
    monkeypatch.setattr(pilot.requests.Session, "post", ui_post)
    monkeypatch.setenv("DEEPINFRA_API_KEY", "synthetic-key")
    monkeypatch.setenv("MMCQA_ANNOTATION_MANIFEST_DIR", str(fixture["workspace"]["manifest_dir"]))
    monkeypatch.setenv("MMCQA_ANNOTATION_DATA_DIR", str(fixture["workspace"]["data_dir"]))
    monkeypatch.setenv("MMCQA_ANNOTATION_DB_PATH", str(fixture["workspace"]["db_path"]))
    monkeypatch.setenv("MMCQA_ANNOTATION_EXPECTED_TOTAL", str(fixture["workspace"]["total"]))

    at = AppTest.from_file(str(APP_PATH), default_timeout=120)
    at.session_state["workspace_view"] = "API Cost Pilot"
    at.run()
    assert not at.exception and not at.error
    assert ui_calls == []
    assert [b.key for b in at.button] == ["api_pilot_resume_btn"]

    at.button(key="api_pilot_resume_btn").click().run()
    assert not at.exception and not at.error
    assert ui_calls == [(qwen, "a"), (qwen, "b")]
    assert (ui_source / "run.json").read_bytes() == ui_orig_bytes
    assert not at.button
    assert "Strict A+B · Báo cáo chạy tiếp" in at.radio(key="api_pilot_run_view").options

    # Refresh and fresh AppTest session must send 0 extra POSTs.
    at.run()
    refreshed = AppTest.from_file(str(APP_PATH), default_timeout=120)
    refreshed.session_state["workspace_view"] = "API Cost Pilot"
    refreshed.run()
    assert not refreshed.exception and not refreshed.error
    assert not refreshed.button
    assert len(ui_calls) == 2


def test_api_pilot_pair_http_503_permanent_write_error_and_fresh_crash_resume(tmp_path, monkeypatch):
    from annotation import api_cost_pilot as pilot

    fixture = _build_api_pilot_fixture(tmp_path, monkeypatch)

    # 1. Pair-level HTTP 503 on MiMo sample 0 Pass A blocks MiMo sample 0 Pass B, but Qwen still completes 10/10.
    run_503 = tmp_path / "run-503"
    seen_503 = []

    def post_503(session, url, *, headers, json: dict, timeout, allow_redirects):
        current = store_mod.strict_loads((run_503 / "run.json").read_text(encoding="utf-8"))
        reserved = current["attempts"][-1]
        pass_name = reserved["pass"].lower()
        seen_503.append((json["model"], reserved["sample_id"], reserved["pass"]))
        if len(seen_503) == 1:
            resp = pilot.requests.Response()
            resp.status_code = 503
            resp._content = store_mod.canonical_json({"error": "RAW_503_SECRET synthetic-key"}).encode()
            return resp
        return _make_mock_deepinfra_response(
            json["model"], pass_name, f"SENTINEL_REF_SECRET_{reserved['sample_id']}" if pass_name == "b" else None
        )

    monkeypatch.setattr(pilot.requests.Session, "post", post_503)
    res_503 = pilot.run_pilot(
        fixture["dataset"], fixture["manifest"], fixture["protocol"], fixture["seed"], "synthetic-key", run_503, None
    )
    assert res_503["status"] == "finished" and len(res_503["attempts"]) == 39
    assert res_503["attempts"][0]["status"] == "http_error"
    assert res_503["attempts"][0]["diagnostic"] == "server_error"
    assert res_503["attempts"][0]["error_scope"] == "pair"
    assert res_503["summary"][0]["paired_complete"] == 9 and res_503["summary"][1]["paired_complete"] == 10
    raw_503 = (run_503 / "run.json").read_text(encoding="utf-8")
    assert "RAW_503_SECRET" not in raw_503 and "synthetic-key" not in raw_503

    # 2. Permanent report write failure stops before POST and exposes only safe exception type.
    run_perm_err = tmp_path / "run-perm-err"

    def always_fail_write(_directory, _report):
        raise OSError("RAW_PERM_SECRET synthetic-key")

    monkeypatch.setattr(pilot, "_write_reports", always_fail_write)
    monkeypatch.setattr(
        pilot.requests.Session, "post",
        lambda *_a, **_kw: pytest.fail("POST must not run when report write fails."),
    )
    with pytest.raises(pilot.PilotWriteError) as exc_info:
        pilot.run_pilot(
            fixture["dataset"], fixture["manifest"], fixture["protocol"], fixture["seed"], "synthetic-key", run_perm_err, None
        )
    assert exc_info.value.error_type == "OSError"
    assert "RAW_PERM_SECRET" not in str(exc_info.value) and "synthetic-key" not in str(exc_info.value)

    # 3. Fresh run crash mid-POST -> resume converts reservation to unknown, skips retry, completes other 38 passes.
    monkeypatch.undo()
    fixture2 = _build_api_pilot_fixture(tmp_path / "fresh-crash-ws", monkeypatch)
    fresh_dir = tmp_path / "fresh-crash-run"
    fresh_resume = pilot.default_resume_dir(fresh_dir)

    def crash_first_post(session, url, *, headers, json: dict, timeout, allow_redirects):
        saved = store_mod.strict_loads((fresh_dir / "run.json").read_text(encoding="utf-8"))
        assert len(saved["attempts"]) == 1 and saved["attempts"][0]["status"] == "dispatch_reserved"
        raise RuntimeError("crash_on_attempt_1")

    monkeypatch.setattr(pilot.requests.Session, "post", crash_first_post)
    with pytest.raises(RuntimeError, match="crash_on_attempt_1"):
        pilot.run_pilot(
            fixture2["dataset"], fixture2["manifest"], fixture2["protocol"], fixture2["seed"], "synthetic-key", fresh_dir, None
        )
    orig_fresh_bytes = (fresh_dir / "run.json").read_bytes()

    resumed_calls = []

    def resume_ok_post(session, url, *, headers, json: dict, timeout, allow_redirects):
        saved = store_mod.strict_loads((fresh_resume / "run.json").read_text(encoding="utf-8"))
        reserved = saved["attempts"][-1]
        pass_name = reserved["pass"].lower()
        resumed_calls.append((reserved["model"], reserved["sample_id"], reserved["pass"]))
        return _make_mock_deepinfra_response(
            json["model"], pass_name, f"SENTINEL_REF_SECRET_{reserved['sample_id']}" if pass_name == "b" else None
        )

    monkeypatch.setattr(pilot.requests.Session, "post", resume_ok_post)
    recovered_fresh = pilot.resume_pilot(
        fixture2["dataset"], fixture2["manifest"], fixture2["protocol"], "synthetic-key", fresh_dir, fresh_resume
    )
    assert (fresh_dir / "run.json").read_bytes() == orig_fresh_bytes
    assert recovered_fresh["source_report_sha256"] == hashlib.sha256(orig_fresh_bytes).hexdigest()
    assert recovered_fresh["status"] == "finished"
    assert len(resumed_calls) == 38 and len(recovered_fresh["attempts"]) == 39
    assert recovered_fresh["attempts"][0]["status"] == "unknown"
    assert recovered_fresh["attempts"][0]["diagnostic"] == "interrupted_dispatch"
    assert recovered_fresh["summary"][0]["paired_complete"] == 9
    assert recovered_fresh["summary"][1]["paired_complete"] == 10


def test_api_pilot_replay_37_invalid_qwen_a_stops_at_38_without_reference(tmp_path, monkeypatch):
    """Replay 37 attempts when Qwen #10 Pass A fails schema -> blocks B, 0 ref reads, ends at 38, original untouched."""
    from annotation import api_cost_pilot as pilot

    fixture = _build_api_pilot_fixture(tmp_path, monkeypatch)
    source_dir = tmp_path / "live-strict-ab"
    resume_dir = pilot.default_resume_dir(source_dir)
    _seed_37_attempt_run(fixture, source_dir)
    orig_bytes = (source_dir / "run.json").read_bytes()
    tenth_id = fixture["sample_ids"][9]
    qwen = pilot.MODELS[1]

    dispatched = []

    def bad_qwen_a_post(session, url, *, headers, json: dict, timeout, allow_redirects):
        dispatched.append(json["model"])
        resp = pilot.requests.Response()
        resp.status_code = 200
        bad = {**_valid_a(tenth_id), "domain": "architecture"}
        del bad["sample_id"]
        resp._content = store_mod.canonical_json({
            "model": json["model"],
            "usage": {"estimated_cost": 0.002},
            "choices": [{"finish_reason": "stop", "message": {"content": store_mod.canonical_json(bad)}}],
        }).encode("utf-8")
        return resp

    monkeypatch.setattr(pilot.requests.Session, "post", bad_qwen_a_post)
    monkeypatch.setattr(
        fixture["dataset"], "_load_reference_input",
        lambda *_a, **_kw: pytest.fail("Reference must NEVER be loaded when Qwen Pass A is invalid."),
    )

    resumed = pilot.resume_pilot(
        fixture["dataset"], fixture["manifest"], fixture["protocol"], "synthetic-key", source_dir
    )
    assert dispatched == [qwen]
    assert resumed["status"] == "finished" and len(resumed["attempts"]) == 38
    assert resumed["attempts"][-1]["status"] == "invalid_pass_a"
    assert resumed["summary"][0]["paired_complete"] == 9 and resumed["summary"][1]["paired_complete"] == 9
    assert any(
        r["model"] == qwen and r["sample_id"] == tenth_id and r["pass"] == "B" and r["status"] == "blocked_by_pass_a"
        for r in resumed["skipped"]
    )
    assert (source_dir / "run.json").read_bytes() == orig_bytes
    assert resumed["source_report_sha256"] == hashlib.sha256(orig_bytes).hexdigest()


def test_api_pilot_rejects_noncanonical_resume_path_and_missing_or_regressed_checkpoint(tmp_path, monkeypatch):
    """Reject non-canonical resume paths, deleted checkpoints, regressed checkpoints, and stripped hashes before POST."""
    from annotation import api_cost_pilot as pilot

    fixture = _build_api_pilot_fixture(tmp_path, monkeypatch)
    source_dir = tmp_path / "pilot-run"
    canonical_resume = pilot.default_resume_dir(source_dir)
    _seed_37_attempt_run(fixture, source_dir)
    tenth_id = fixture["sample_ids"][9]

    def forbidden_post(*_args, **_kwargs):
        pytest.fail("POST must never run on non-canonical path or missing/regressed checkpoint.")

    def forbidden_ref(*_args, **_kwargs):
        pytest.fail("Reference must never be read on non-canonical path or missing/regressed checkpoint.")

    monkeypatch.setattr(pilot.requests.Session, "post", forbidden_post)
    monkeypatch.setattr(fixture["dataset"], "_load_reference_input", forbidden_ref)

    # 1. Non-canonical resume directory is rejected before any POST or reference read.
    with pytest.raises(ValueError, match="canonical resume path"):
        pilot.plan_resume(source_dir, fixture["manifest"], fixture["protocol"], resume_dir=tmp_path / "alt-resume")
    with pytest.raises(ValueError, match="canonical resume path"):
        pilot.resume_pilot(
            fixture["dataset"], fixture["manifest"], fixture["protocol"], "synthetic-key",
            source_dir, tmp_path / "alt-resume",
        )

    # 2. Run a partial resume (attempt #38 succeeds, attempt #39 fails with 429) so ledger records 39 attempts.
    call_idx = [0]

    def partial_resume_post(session, url, *, headers, json: dict, timeout, allow_redirects):
        call_idx[0] += 1
        if call_idx[0] == 1:
            return _make_mock_deepinfra_response(json["model"], "a")
        resp = pilot.requests.Response()
        resp.status_code = 429
        resp._content = b"{}"
        return resp

    monkeypatch.setattr(pilot.requests.Session, "post", partial_resume_post)
    monkeypatch.setattr(fixture["dataset"], "_load_reference_input", lambda sid, split: {
        "id": sid, "image": f"images/{sid}.jpg", "question": fixture["dataset"].load_pass_a_input(sid, split)["question"],
        "reference_answer": f"SENTINEL_REF_SECRET_{sid}",
    })
    resumed = pilot.resume_pilot(
        fixture["dataset"], fixture["manifest"], fixture["protocol"], "synthetic-key", source_dir
    )
    assert len(resumed["attempts"]) == 39 and resumed["stop_reason"] == "rate_limit"
    saved_resume_bytes = (canonical_resume / "run.json").read_bytes()

    monkeypatch.setattr(pilot.requests.Session, "post", forbidden_post)
    monkeypatch.setattr(fixture["dataset"], "_load_reference_input", forbidden_ref)

    # 3. Missing resume checkpoint while cumulative ledger records resume_started=True -> rejected before POST.
    (canonical_resume / "run.json").unlink()
    with pytest.raises(ValueError, match="checkpoint is missing"):
        pilot.resume_pilot(fixture["dataset"], fixture["manifest"], fixture["protocol"], "synthetic-key", source_dir)

    # 4. Rolled-back resume checkpoint (39 -> 37 attempts) -> rejected before POST.
    regressed = store_mod.strict_loads(saved_resume_bytes.decode("utf-8"))
    regressed["attempts"] = regressed["attempts"][:37]
    pilot._write_reports(canonical_resume, regressed)
    with pytest.raises(ValueError, match="regressed"):
        pilot.resume_pilot(fixture["dataset"], fixture["manifest"], fixture["protocol"], "synthetic-key", source_dir)

    # 5. Stripped record provenance hash vs cumulative ledger -> rejected before POST.
    stripped = store_mod.strict_loads(saved_resume_bytes.decode("utf-8"))
    stripped["attempts"][37]["record_provenance_sha256"] = None
    pilot._write_reports(canonical_resume, stripped)
    with pytest.raises(ValueError, match="provenance regressed"):
        pilot.resume_pilot(fixture["dataset"], fixture["manifest"], fixture["protocol"], "synthetic-key", source_dir)

    # 6. Rolled-back source checkpoint after fresh run_pilot -> rejected before POST.
    fresh_src = tmp_path / "fresh-rollback"
    fresh_calls = [0]

    def stop_on_second(session, url, *, headers, json: dict, timeout, allow_redirects):
        fresh_calls[0] += 1
        if fresh_calls[0] == 1:
            return _make_mock_deepinfra_response(json["model"], "a")
        resp = pilot.requests.Response()
        resp.status_code = 429
        resp._content = b"{}"
        return resp

    monkeypatch.setattr(pilot.requests.Session, "post", stop_on_second)
    monkeypatch.setattr(fixture["dataset"], "_load_reference_input", lambda sid, split: {
        "id": sid, "image": f"images/{sid}.jpg", "question": fixture["dataset"].load_pass_a_input(sid, split)["question"],
        "reference_answer": f"SENTINEL_REF_SECRET_{sid}",
    })
    fresh_res = pilot.run_pilot(
        fixture["dataset"], fixture["manifest"], fixture["protocol"], fixture["seed"], "synthetic-key", fresh_src, None
    )
    assert len(fresh_res["attempts"]) == 2
    fresh_regressed = copy.deepcopy(fresh_res)
    fresh_regressed["attempts"] = fresh_regressed["attempts"][:1]
    pilot._write_reports(fresh_src, fresh_regressed)

    monkeypatch.setattr(pilot.requests.Session, "post", forbidden_post)
    with pytest.raises(ValueError, match="regressed"):
        pilot.resume_pilot(fixture["dataset"], fixture["manifest"], fixture["protocol"], "synthetic-key", fresh_src)


def test_api_pilot_multiprocess_lock_prevents_concurrent_dispatch(tmp_path, monkeypatch):
    """A real separate OS process holding the canonical run lock blocks concurrent run/resume with 0 POSTs."""
    import subprocess
    import sys

    from annotation import api_cost_pilot as pilot

    fixture = _build_api_pilot_fixture(tmp_path, monkeypatch)
    source_dir = tmp_path / "mp-pilot"
    _seed_37_attempt_run(fixture, source_dir)

    repo_root = str(Path(__file__).resolve().parent.parent)
    holder_code = (
        "import sys, time\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {repo_root!r})\n"
        "from annotation import api_cost_pilot as pilot\n"
        "with pilot._lock_run(Path(sys.argv[1])):\n"
        "    print('LOCKED', flush=True)\n"
        "    sys.stdin.readline()\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", holder_code, str(source_dir)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        ready = proc.stdout.readline().strip()
        assert ready == "LOCKED", proc.stderr.read()
        assert pilot._is_run_locked(source_dir) is True

        monkeypatch.setattr(
            pilot.requests.Session, "post",
            lambda *_a, **_kw: pytest.fail("POST must never run while another OS process holds the lock."),
        )
        with pytest.raises(pilot.PilotLockError):
            pilot.resume_pilot(
                fixture["dataset"], fixture["manifest"], fixture["protocol"], "synthetic-key", source_dir
            )
    finally:
        if proc.stdin:
            proc.stdin.write("release\n")
            proc.stdin.flush()
            proc.stdin.close()
        proc.wait(timeout=10)
        assert proc.returncode == 0

    assert pilot._is_run_locked(source_dir) is False
    # Verify only ONE lock file exists for the original run.
    assert sorted(p.name for p in tmp_path.glob(".*.lock")) == [f".{source_dir.name}.lock"]


def test_api_pilot_crash_around_reservation_and_dangling_cap40_unknown(tmp_path, monkeypatch):
    """Crash after run.json write / before ledger sync marks unknown; dangling cap-40 reservation renders unknown with 0 work left."""
    from annotation import api_cost_pilot as pilot
    from annotation.runner import _publish_json

    fixture = _build_api_pilot_fixture(tmp_path, monkeypatch)

    # 1. Crash AFTER run.json reservation write and BEFORE ledger sync (POST never called).
    src_mid = tmp_path / "crash-mid-res"
    res_mid = pilot.default_resume_dir(src_mid)
    _seed_37_attempt_run(fixture, src_mid)
    orig_sync = pilot._sync_ledger
    sync_calls = [0]

    def crash_on_second_sync(*args, **kwargs):
        sync_calls[0] += 1
        if sync_calls[0] == 2:
            raise RuntimeError("simulated_crash_after_report_before_ledger")
        return orig_sync(*args, **kwargs)

    monkeypatch.setattr(pilot, "_sync_ledger", crash_on_second_sync)
    monkeypatch.setattr(
        pilot.requests.Session, "post",
        lambda *_a, **_kw: pytest.fail("POST must not run when crash happens before ledger sync."),
    )
    with pytest.raises(RuntimeError, match="simulated_crash_after_report_before_ledger"):
        pilot.resume_pilot(fixture["dataset"], fixture["manifest"], fixture["protocol"], "synthetic-key", src_mid)

    # Report has 38 attempts (#38 dispatch_reserved) while ledger still has 37.
    assert len(store_mod.strict_loads((res_mid / "run.json").read_text(encoding="utf-8"))["attempts"]) == 38
    assert len(store_mod.strict_loads(pilot._run_ledger_path(src_mid).read_text(encoding="utf-8"))["dispatched_keys"]) == 37

    # Recovery marks #38 as unknown, counts it in cap, blocks Qwen B without reading ref, and sends 0 POSTs.
    monkeypatch.setattr(pilot, "_sync_ledger", orig_sync)
    monkeypatch.setattr(
        fixture["dataset"], "_load_reference_input",
        lambda *_a, **_kw: pytest.fail("Reference must never be read when Pass A reservation is unknown."),
    )
    recovered = pilot.resume_pilot(fixture["dataset"], fixture["manifest"], fixture["protocol"], "synthetic-key", src_mid)
    assert recovered["status"] == "finished" and len(recovered["attempts"]) == 38
    assert recovered["attempts"][-1]["status"] == "unknown"
    assert recovered["attempts"][-1]["diagnostic"] == "interrupted_dispatch"
    assert recovered["attempts"][-1]["cost_basis"] == "unknown"

    # 2. Dangling dispatch_reserved at attempt #40 (0 remaining work to resume) counts toward cap 40 and displays unknown.
    cap40_dir = tmp_path / "dangling-cap40"
    cap40_report = _seed_37_attempt_run(fixture, cap40_dir)
    tenth_id = fixture["sample_ids"][9]
    mimo, qwen = pilot.MODELS
    # Turn MiMo #10 into valid A+B (38 attempts) and Qwen #10 into valid A (39) + dangling dispatch_reserved B (#40).
    for model in (mimo, qwen):
        pdir = pilot._pair_record_dir(cap40_dir / "records", model, pilot.SPLIT, tenth_id)
        _publish_json(pdir / "pass_a.json", _valid_a(tenth_id))
        if model == mimo:
            _publish_json(pdir / "pass_b.json", _valid_b(tenth_id))
    mimo_a_sha = hashlib.sha256((pilot._pair_record_dir(cap40_dir / "records", mimo, pilot.SPLIT, tenth_id) / "pass_a.json").read_bytes()).hexdigest()
    qwen_a_sha = hashlib.sha256((pilot._pair_record_dir(cap40_dir / "records", qwen, pilot.SPLIT, tenth_id) / "pass_a.json").read_bytes()).hexdigest()
    cap40_report["attempts"] = cap40_report["attempts"][:36] + [
        {
            "split": pilot.SPLIT, "seed": fixture["seed"], "sample_id": tenth_id, "model": mimo, "pass": "A",
            "attempted": True, "status": "valid_pass_a", "latency_seconds": 10.0, "http_status": 200,
            "record_sha256": mimo_a_sha,
            "record_provenance_sha256": pilot._record_binding_hash(cap40_report, mimo, pilot.SPLIT, tenth_id, "A", mimo_a_sha),
            **pilot._usage(mimo, {"estimated_cost": 0.001}),
        },
        {
            "split": pilot.SPLIT, "seed": fixture["seed"], "sample_id": tenth_id, "model": mimo, "pass": "B",
            "attempted": True, "status": "valid_pass_b", "latency_seconds": 10.0, "http_status": 200,
            **pilot._usage(mimo, {"estimated_cost": 0.001}),
        },
        {
            "split": pilot.SPLIT, "seed": fixture["seed"], "sample_id": tenth_id, "model": qwen, "pass": "A",
            "attempted": True, "status": "valid_pass_a", "latency_seconds": 10.0, "http_status": 200,
            "record_sha256": qwen_a_sha,
            "record_provenance_sha256": pilot._record_binding_hash(cap40_report, qwen, pilot.SPLIT, tenth_id, "A", qwen_a_sha),
            **pilot._usage(qwen, {"estimated_cost": 0.002}),
        },
        pilot._new_attempt_row(fixture["seed"], qwen, tenth_id, "b"),  # attempt #40 = dispatch_reserved
    ]
    cap40_report["skipped"] = []
    cap40_report["status"] = "running"
    pilot._write_reports(cap40_dir, cap40_report)
    orig_cap40_bytes = (cap40_dir / "run.json").read_bytes()

    plan40 = pilot.plan_resume(cap40_dir, fixture["manifest"], fixture["protocol"])
    assert len(plan40["attempts"]) == 40 and plan40["remaining_budget"] == 0 and plan40["max_new_requests"] == 0
    assert plan40["attempts"][-1]["status"] == "unknown"

    # Streamlit AppTest renders attempt #40 as unknown, 40/40 attempts, no Resume button, original file untouched.
    monkeypatch.setattr(pilot, "REPORT_DIR", cap40_dir)
    monkeypatch.setenv("DEEPINFRA_API_KEY", "synthetic-key")
    monkeypatch.setenv("MMCQA_ANNOTATION_MANIFEST_DIR", str(fixture["workspace"]["manifest_dir"]))
    monkeypatch.setenv("MMCQA_ANNOTATION_DATA_DIR", str(fixture["workspace"]["data_dir"]))
    monkeypatch.setenv("MMCQA_ANNOTATION_DB_PATH", str(fixture["workspace"]["db_path"]))
    monkeypatch.setenv("MMCQA_ANNOTATION_EXPECTED_TOTAL", str(fixture["workspace"]["total"]))

    at = AppTest.from_file(str(APP_PATH), default_timeout=120)
    at.session_state["workspace_view"] = "API Cost Pilot"
    at.run()
    assert not at.exception and not at.error
    assert "40/40 lượt" in at.caption[1].value
    assert not at.button
    attempts_df = at.dataframe[2].value
    assert attempts_df.iloc[-1]["status"] == "unknown"
    assert attempts_df.iloc[-1]["cost_basis"] == "unknown"
    assert (cap40_dir / "run.json").read_bytes() == orig_cap40_bytes


def test_api_pilot_fatal_stop_persistence_429_and_repeated_transport_errors(tmp_path, monkeypatch):
    """Auth/billing/model stops stay non-resumable; 429 and repeated consecutive transport errors stop safely without retry."""
    from annotation import api_cost_pilot as pilot

    fixture = _build_api_pilot_fixture(tmp_path, monkeypatch)

    # 1. Auth (401), billing (402), and unexpected_model keep stopped state across resume attempts.
    for mode, expected_reason in (("401", "auth_error"), ("402", "billing_error"), ("unexpected_model", "unexpected_model")):
        rdir = tmp_path / f"fatal-{mode}"
        calls = []

        def fatal_post(session, url, *, headers, json: dict, timeout, allow_redirects, _mode=mode):
            calls.append(json["model"])
            resp = pilot.requests.Response()
            if _mode == "unexpected_model":
                resp.status_code = 200
                resp._content = store_mod.canonical_json({"model": "wrong/model", "choices": []}).encode()
            else:
                resp.status_code = int(_mode)
                resp._content = b"{}"
            return resp

        monkeypatch.setattr(pilot.requests.Session, "post", fatal_post)
        res = pilot.run_pilot(
            fixture["dataset"], fixture["manifest"], fixture["protocol"], fixture["seed"], "synthetic-key", rdir, None
        )
        assert len(calls) == 1 and res["status"] == "stopped" and res["stop_reason"] == expected_reason

        plan = pilot.plan_resume(rdir, fixture["manifest"], fixture["protocol"])
        assert plan["resumable"] is False and plan["blocked_stop_reason"] == expected_reason and plan["max_new_requests"] == 0

        monkeypatch.setattr(
            pilot.requests.Session, "post",
            lambda *_a, **_kw: pytest.fail("Fatal stopped run must NEVER dispatch on resume."),
        )
        with pytest.raises(ValueError, match="remains stopped"):
            pilot.resume_pilot(fixture["dataset"], fixture["manifest"], fixture["protocol"], "synthetic-key", rdir)

    # 2. HTTP 429 stops safely immediately with 0 retries.
    r429 = tmp_path / "run-429"
    calls_429 = []

    def post_429(session, url, *, headers, json: dict, timeout, allow_redirects):
        calls_429.append(json["model"])
        resp = pilot.requests.Response()
        resp.status_code = 429
        resp._content = store_mod.canonical_json({"error": "RAW_429_SECRET synthetic-key"}).encode()
        return resp

    monkeypatch.setattr(pilot.requests.Session, "post", post_429)
    res_429 = pilot.run_pilot(
        fixture["dataset"], fixture["manifest"], fixture["protocol"], fixture["seed"], "synthetic-key", r429, None
    )
    assert len(calls_429) == 1
    assert res_429["status"] == "stopped" and res_429["stop_reason"] == "rate_limit"
    assert res_429["attempts"][0]["error_scope"] == "run"
    raw_429 = (r429 / "run.json").read_text(encoding="utf-8")
    assert "RAW_429_SECRET" not in raw_429 and "synthetic-key" not in raw_429

    # 3. Repeated consecutive connection/transport errors (2 in a row) stop safely without retry.
    r_conn = tmp_path / "run-repeated-conn"
    calls_conn = []

    def post_conn(session, url, *, headers, json: dict, timeout, allow_redirects):
        calls_conn.append(json["model"])
        raise pilot.requests.ConnectionError("RAW_CONN_SECRET synthetic-key")

    monkeypatch.setattr(pilot.requests.Session, "post", post_conn)
    res_conn = pilot.run_pilot(
        fixture["dataset"], fixture["manifest"], fixture["protocol"], fixture["seed"], "synthetic-key", r_conn, None
    )
    assert len(calls_conn) == pilot.CONSECUTIVE_TRANSPORT_ERROR_LIMIT == 2
    assert res_conn["status"] == "stopped" and res_conn["stop_reason"] == "repeated_transport_error"
    assert res_conn["attempts"][0]["error_scope"] == "pair"
    assert res_conn["attempts"][1]["error_scope"] == "run"
    assert res_conn["attempts"][1]["error_type"] == "ConnectionError"
    raw_conn = (r_conn / "run.json").read_text(encoding="utf-8")
    assert "RAW_CONN_SECRET" not in raw_conn and "synthetic-key" not in raw_conn


def test_api_pilot_resume_preview_and_stale_plan_reconfirmation(tmp_path, monkeypatch):
    """Preview shows model/ID/Pass & max requests; stale plan hash under lock blocks POST and asks to re-confirm."""
    from annotation import api_cost_pilot as pilot
    from annotation.runner import _publish_json

    fixture = _build_api_pilot_fixture(tmp_path, monkeypatch)
    source_dir = tmp_path / "preview-pilot"
    resume_dir = pilot.default_resume_dir(source_dir)
    _seed_37_attempt_run(fixture, source_dir)
    tenth_id = fixture["sample_ids"][9]
    qwen = pilot.MODELS[1]

    # 1. Direct API check: stale expected_plan_sha256 raises PilotPlanChangedError under lock with 0 POSTs.
    initial_plan = pilot.plan_resume(source_dir, fixture["manifest"], fixture["protocol"])
    assert initial_plan["max_new_requests"] == 2
    assert initial_plan["planned_requests"] == [
        {"model": qwen, "split": "train", "sample_id": tenth_id, "pass": "A"},
        {"model": qwen, "split": "train", "sample_id": tenth_id, "pass": "B"},
    ]

    monkeypatch.setattr(
        pilot.requests.Session, "post",
        lambda *_a, **_kw: pytest.fail("Stale expected_plan_sha256 must never send POST."),
    )
    with pytest.raises(pilot.PilotPlanChangedError):
        pilot.resume_pilot(
            fixture["dataset"], fixture["manifest"], fixture["protocol"], "synthetic-key", source_dir,
            expected_plan_sha256="0" * 64,
        )

    # 2. Streamlit AppTest: preview renders model/ID/Pass & max requests; state drift before click blocks POST & asks re-confirm.
    ui_calls = []

    def ui_post(session, url, *, headers, json: dict, timeout, allow_redirects):
        current = store_mod.strict_loads((resume_dir / "run.json").read_text(encoding="utf-8"))
        pass_name = current["attempts"][-1]["pass"].lower()
        ui_calls.append((json["model"], pass_name))
        return _make_mock_deepinfra_response(json["model"], pass_name, f"SENTINEL_REF_SECRET_{tenth_id}")

    monkeypatch.setattr(pilot, "REPORT_DIR", source_dir)
    monkeypatch.setattr(pilot.requests.Session, "post", ui_post)
    monkeypatch.setenv("DEEPINFRA_API_KEY", "synthetic-key")
    monkeypatch.setenv("MMCQA_ANNOTATION_MANIFEST_DIR", str(fixture["workspace"]["manifest_dir"]))
    monkeypatch.setenv("MMCQA_ANNOTATION_DATA_DIR", str(fixture["workspace"]["data_dir"]))
    monkeypatch.setenv("MMCQA_ANNOTATION_DB_PATH", str(fixture["workspace"]["db_path"]))
    monkeypatch.setenv("MMCQA_ANNOTATION_EXPECTED_TOTAL", str(fixture["workspace"]["total"]))

    at = AppTest.from_file(str(APP_PATH), default_timeout=120)
    at.session_state["workspace_view"] = "API Cost Pilot"
    at.run()
    assert not at.exception and not at.error
    assert ui_calls == []
    assert any("tối đa 2 request có tính phí" in c.value for c in at.caption)
    preview_df = at.dataframe[-1].value
    assert list(preview_df["model"]) == [qwen, qwen]
    assert list(preview_df["sample_id"]) == [tenth_id, tenth_id]
    assert list(preview_df["pass"]) == ["A", "B"]

    # Simulate another session completing Qwen #10 Pass A (with valid run-bound hash) BEFORE the user clicks Resume.
    src_bytes = (source_dir / "run.json").read_bytes()
    src_sha = hashlib.sha256(src_bytes).hexdigest()
    src_report = store_mod.strict_loads(src_bytes.decode("utf-8"))
    qwen_dir = pilot._pair_record_dir(resume_dir / "records", qwen, pilot.SPLIT, tenth_id)
    _publish_json(qwen_dir / "pass_a.json", _valid_a(tenth_id))
    rec_sha = hashlib.sha256((qwen_dir / "pass_a.json").read_bytes()).hexdigest()
    rec_bind = pilot._record_binding_hash(src_report, qwen, pilot.SPLIT, tenth_id, "A", rec_sha)
    drifted_report = {
        **src_report,
        "status": "stopped",
        "stop_reason": "rate_limit",
        "is_resume": True,
        "source_report_sha256": src_sha,
        "attempts": [
            *src_report["attempts"],
            {
                "split": pilot.SPLIT, "seed": fixture["seed"], "sample_id": tenth_id, "model": qwen,
                "pass": "A", "attempted": True, "status": "valid_pass_a",
                "record_sha256": rec_sha, "record_provenance_sha256": rec_bind,
                "latency_seconds": 8.0, "http_status": 200, **pilot._usage(qwen, {"estimated_cost": 0.002}),
            },
        ],
    }
    pilot._write_reports(resume_dir, drifted_report)
    pilot._sync_ledger(source_dir, drifted_report, source_report_sha256=src_sha, resume_started=True)

    # First click sees stale preview hash -> sends 0 POSTs, shows re-confirmation warning, updates preview to 1 request (B).
    at.button(key="api_pilot_resume_btn").click().run()
    assert not at.exception and not at.error
    assert ui_calls == []
    assert any("Kế hoạch đã đổi" in w.value for w in at.warning)
    assert any("tối đa 1 request có tính phí" in c.value for c in at.caption)
    updated_preview_df = at.dataframe[-1].value
    assert list(updated_preview_df["pass"]) == ["B"]

    # Second click confirms the updated preview -> dispatches ONLY Qwen #10 Pass B (1 POST) and finishes.
    at.button(key="api_pilot_resume_btn").click().run()
    assert not at.exception and not at.error
    assert ui_calls == [(qwen, "b")]
    assert not at.button
    assert (source_dir / "run.json").read_bytes() == src_bytes


@pytest.mark.parametrize("stop_on_b", [False, True], ids=["finished", "stopped"])
def test_api_pilot_resume_selects_new_report(tmp_path, monkeypatch, stop_on_b):
    from annotation import api_cost_pilot as pilot

    fixture = _build_api_pilot_fixture(tmp_path, monkeypatch)
    source_dir = tmp_path / "pilot"
    _seed_37_attempt_run(fixture, source_dir)
    source_json = (source_dir / "run.json").read_bytes()
    source_csv = (source_dir / "attempts.csv").read_bytes()
    resume_dir = pilot.default_resume_dir(source_dir)
    ui_calls = []

    def ui_post(session, url, *, headers, json: dict, timeout, allow_redirects):
        report = store_mod.strict_loads((resume_dir / "run.json").read_text(encoding="utf-8"))
        row = report["attempts"][-1]
        name = row["pass"].lower()
        ui_calls.append((json["model"], row["sample_id"], name))
        if stop_on_b and name == "b":
            response = pilot.requests.Response()
            response.status_code = 429
            response._content = b"{}"
            return response
        return _make_mock_deepinfra_response(json["model"], name, "synthetic-reference")

    monkeypatch.setattr(pilot, "REPORT_DIR", source_dir)
    monkeypatch.setattr(pilot.requests.Session, "post", ui_post)
    monkeypatch.setenv("DEEPINFRA_API_KEY", "synthetic-key")
    monkeypatch.setenv("MMCQA_ANNOTATION_MANIFEST_DIR", str(fixture["workspace"]["manifest_dir"]))
    monkeypatch.setenv("MMCQA_ANNOTATION_DATA_DIR", str(fixture["workspace"]["data_dir"]))
    monkeypatch.setenv("MMCQA_ANNOTATION_DB_PATH", str(fixture["workspace"]["db_path"]))
    monkeypatch.setenv("MMCQA_ANNOTATION_EXPECTED_TOTAL", str(fixture["workspace"]["total"]))

    at = AppTest.from_file(str(APP_PATH), default_timeout=120)
    at.session_state["workspace_view"] = "API Cost Pilot"
    at.run()
    assert not at.exception and not at.error
    assert ui_calls == []
    assert any("37/40 lượt" in caption.value for caption in at.caption)

    at.button(key="api_pilot_resume_btn").click().run()
    assert not at.exception and not at.error
    expected_calls = [(pilot.MODELS[1], fixture["sample_ids"][-1], name) for name in ("a", "b")]
    assert ui_calls == expected_calls
    assert at.radio(key="api_pilot_run_view").value == pilot.RESUMED_RUN_LABEL
    status_label = "Đã dừng" if stop_on_b else "Hoàn tất"
    assert any("39/40 lượt" in c.value and c.value.endswith(status_label) for c in at.caption)
    summary = at.dataframe[0].value.set_index("model")
    assert summary.loc[pilot.MODELS[1], "paired_complete"] == (9 if stop_on_b else 10)
    if stop_on_b:
        assert any("rate_limit" in w.value for w in at.warning)

    at.run()
    assert at.radio(key="api_pilot_run_view").value == pilot.RESUMED_RUN_LABEL
    assert ui_calls == expected_calls

    at.radio(key="api_pilot_run_view").set_value(pilot.CURRENT_RUN_LABEL).run()
    assert not at.exception and not at.error
    assert at.radio(key="api_pilot_run_view").value == pilot.CURRENT_RUN_LABEL
    assert any("37/40 lượt" in caption.value for caption in at.caption)
    assert ui_calls == expected_calls
    assert (source_dir / "run.json").read_bytes() == source_json
    assert (source_dir / "attempts.csv").read_bytes() == source_csv


def test_apptest_vietnamese_guide_and_frozen_pilot_progress(tmp_path, monkeypatch):
    ws = _build_synthetic_workspace(tmp_path, p1_count=30, p2_count=30)
    _patch_synthetic_app_manifest_loader(monkeypatch)
    for var, key in (
        ("MANIFEST_DIR", "manifest_dir"), ("DATA_DIR", "data_dir"),
        ("DB_PATH", "db_path"), ("EXPECTED_TOTAL", "total"),
    ):
        monkeypatch.setenv(f"MMCQA_ANNOTATION_{var}", str(ws[key]))
    at = AppTest.from_file(str(APP_PATH), default_timeout=120)
    at.session_state["workspace_view"] = "Guide"
    at.run()
    assert not at.exception and not at.error
    assert not ws["db_path"].exists()
    assert at.title[0].value == "Hướng dẫn"
    guide = "\n".join(el.value for el in at.markdown)
    for text in ("10 Train", "60 Train", "192 Train + 48 Dev", "1.000 Dev", "dish_beverage", "tùy chọn", "không bắt buộc"):
        assert text in guide
    at.selectbox(key="guide_label_lookup_A").set_value("Nhóm con / food_beverage").run()
    assert any("`utensils_serving` | Dụng cụ và cách phục vụ" in el.value for el in at.markdown)
    at.selectbox(key="guide_label_lookup_B").set_value("Khả năng trả lời").run()
    assert any("`partially_answerable` | Trả lời được một phần" in el.value for el in at.markdown)
    assert not ws["db_path"].exists()

    at.radio(key="workspace_view").set_value("Annotation").run()
    assert not at.exception and not at.error
    assert at.title[0].value == "Gán nhãn MMCultureQA"
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Human Audit"] == "0/2"
    assert metrics["Pilot Train (tùy chọn)"] == "0/60"
    assert metrics["Freeze protocol"] == "Chưa freeze"
    assert at.session_state["active_batch"] == "audit"
    assert at.session_state["active_sample_id"] == ws["audit_ids"][0]
    batch = next(w for w in at.selectbox if w.key.startswith("batch_selector__"))
    assert batch.options == [
        "Human Audit · Train + Dev (0/2) [ĐANG KHÓA]",
        "Pilot vòng 1 · Train (tùy chọn) (0/30)",
        "Pilot vòng 2 · Train (tùy chọn) (0/30)",
    ]
    assert any(h.value == "Điều kiện mở Human Audit" for h in at.subheader)
    assert any(b.key == "freeze_submit_btn" for b in at.button)

    # Optional Pilot Round 1 remains selectable and blind.
    batch.set_value("pilot_round_1").run()
    assert not at.exception and not at.error
    assert at.session_state["active_batch"] == "pilot_round_1"
    assert at.session_state["active_sample_id"] == ws["p1_ids"][0]
    domain = next(w for w in at.selectbox if w.key.startswith("a_domain__"))
    assert "Kiến trúc (architecture)" in domain.options
    domain.set_value("architecture").run()
    assert at.session_state["pass_a_draft"]["domain"] == "architecture"
    visible, state = _collect_apptest_visible_and_state(at)
    assert "SENTINEL_REF_SECRET_" not in visible + state


def test_apptest_question_translation_only_for_matching_train_pilot_text(tmp_path, monkeypatch):
    question = "What is shown?"
    translations = tmp_path / "questions_vi.json"
    translations.write_text(
        json.dumps({hashlib.sha256(question.encode("utf-8")).hexdigest(): "Ảnh cho thấy gì?"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(guide_mod, "_TRANSLATIONS_PATH", translations)
    at = AppTest.from_string(
        "from annotation.guide import render_question\n"
        "render_question('What is shown?', 'audit')\n"
        "render_question('What else is shown?', 'pilot_round_1')\n"
        "render_question('What is shown?', 'pilot_round_2')\n"
    ).run()
    assert not at.exception
    assert [el.value for el in at.text] == [
        question, "What else is shown?", question, "Ảnh cho thấy gì?"
    ]
