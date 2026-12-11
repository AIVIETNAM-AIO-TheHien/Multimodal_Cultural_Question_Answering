"""Unit and Streamlit AppTest suite for the MMCultureQA v0.2 local annotation workspace."""

from __future__ import annotations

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
    # Audit is blocked before both pilot rounds complete and freeze is persisted.
    with pytest.raises(AuditGateError):
        store.save_draft(audit_sid, "A", _valid_a(audit_sid), expected_version=0)
    with pytest.raises(AuditGateError):
        store.freeze_protocol("Too early")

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

    # Starts on locked_sid (first incomplete sample) in Pass B -> its sentinel reference is rendered as literal text.
    visible_b, state_b = _collect_apptest_visible_and_state(at)
    assert f"SENTINEL_REF_SECRET_{locked_sid}" in visible_b
    assert f"SENTINEL_REF_SECRET_{locked_sid}" not in state_b
    assert f"SENTINEL_REF_SECRET_{blind_sid}" not in visible_b
    assert f"SENTINEL_REF_SECRET_{blind_sid}" not in state_b
    assert ref_reads == [(locked_sid, "train")]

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

    # Full AppTest restart reloads persisted Pass A draft from SQLite after navigating to blind_sid.
    at_restarted = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at_restarted.run()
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

    batch_box = [w for w in at.selectbox if w.key and w.key.startswith("batch_selector__")][0]
    assert any("Human Audit" in opt for opt in batch_box.options)
    batch_box.set_value("audit").run()
    assert not at.exception

    visible, _state = _collect_apptest_visible_and_state(at)
    assert "Independent Audit Gate" in visible
    assert "Audit train question 0?" not in visible
    assert f"SENTINEL_REF_SECRET_{ws['audit_ids'][0]}" not in visible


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
        if scenario == "transport":
            raise pilot.requests.Timeout()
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
            assert f"1/{attempt_cap} attempts" in at.caption[1].value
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
    assert "attempts" in at.caption[1].value

    serialized = (report_dir / "run.json").read_text(encoding="utf-8")
    report = json.loads(serialized)
    assert report["seed"] == 8 and report["sample_ids"] == chosen_ids
    assert "synthetic-key" not in serialized and "data:image/" not in serialized
    assert "SENTINEL_REF_SECRET" not in serialized
    assert (report_dir / "attempts.csv").is_file()
    assert report["attempt_cap"] == 40
    assert report["passes"] == ["A", "B"]
    assert report["reasoning_effort"] == "none"
    assert report["response_format_by_pass"] == {"a": "json_schema", "b": "json_schema"}
    if scenario in {"unauthorized", "transport"}:
        assert len(calls) == 1 and not refs
        assert report["status"] == "stopped"
        assert report["attempts"][0]["http_status"] == (401 if scenario == "unauthorized" else None)
        assert report["attempts"][0]["cost_usd"] is None
        assert report["skipped"][0]["status"] == "blocked_by_pass_a"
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
        assert any("needs 10 validated" in entry.value for entry in at.info)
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
