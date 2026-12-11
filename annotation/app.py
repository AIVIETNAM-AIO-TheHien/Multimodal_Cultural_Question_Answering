"""Local Streamlit annotation workspace for MMCultureQA English MENA v0.2 two-pass protocol."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, MutableMapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from PIL import Image, ImageOps
import streamlit as st

from annotation.store import (
    ActiveTimeTracker,
    AnnotationStore,
    AnnotationStoreError,
    AuditGateError,
    BATCH_LABELS,
    BATCH_ORDER,
    BLIND_SAFE_PASS_A_EXAMPLE,
    DEFAULT_DATA_DIR,
    DEFAULT_DB_PATH,
    DEFAULT_EXPECTED_TOTAL,
    DEFAULT_EXPORT_DIR,
    DEFAULT_MANIFEST_DIR,
    DEFAULT_PROMPTS_DIR,
    DEFAULT_TAXONOMY_DIR,
    DatasetRepository,
    ExportBundle,
    FrozenManifestBundle,
    ManifestIntegrityError,
    ManifestMismatchError,
    PassAImmutableError,
    PassALockError,
    ProtocolIntegrityError,
    ProtocolMismatchError,
    ProtocolSnapshot,
    QueueItem,
    RecordValidationError,
    SYNTHETIC_PASS_B_EXAMPLE,
    StaleWriteError,
    canonical_json,
    canonicalize_pass_a_payload,
    canonicalize_pass_b_payload,
    default_pass_a_draft,
    default_pass_b_draft,
    get_pass_a_codebook_sections,
    get_pass_b_codebook_sections,
    hydrate_pass_a_draft,
    hydrate_pass_b_draft,
    load_frozen_manifests,
    load_protocol_snapshot,
    validate_payload,
    write_export_bundle,
)

# Optional test hook for injecting a custom runtime factory in AppTest.
_TEST_RUNTIME_FACTORY: Callable[[], "AppRuntime"] | None = None

_PASS_B_STATE_KEYS: tuple[str, ...] = (
    "pass_b_draft",
    "pass_b_saved_hash",
    "export_bundle",
)
_PASS_B_KEY_PREFIXES: tuple[str, ...] = ("b_", "pass_b_", "ref_")
_BATCH_DISPLAY_LABELS: dict[str, str] = {**BATCH_LABELS, "audit": "Human Audit"}


@dataclass(frozen=True)
class AppConfig:
    """Resolved runtime paths and options for the local annotation app."""

    manifest_dir: Path = DEFAULT_MANIFEST_DIR
    data_dir: Path = DEFAULT_DATA_DIR
    db_path: Path = DEFAULT_DB_PATH
    taxonomy_dir: Path = DEFAULT_TAXONOMY_DIR
    prompts_dir: Path = DEFAULT_PROMPTS_DIR
    export_dir: Path = DEFAULT_EXPORT_DIR
    expected_total: int | None = DEFAULT_EXPECTED_TOTAL
    allow_archived_protocol: bool = False


@dataclass
class AppRuntime:
    """Initialized manifest, protocol snapshot, SQLite store, and dataset repository."""

    config: AppConfig
    manifest: FrozenManifestBundle
    protocol: ProtocolSnapshot
    store: AnnotationStore
    repo: DatasetRepository


def parse_app_args(argv: Sequence[str] | None = None) -> AppConfig:
    """Parse optional CLI arguments (passed after `--` to streamlit run) with env fallbacks."""
    env_expected = os.environ.get("MMCQA_ANNOTATION_EXPECTED_TOTAL")
    default_expected = int(env_expected) if env_expected is not None and env_expected.strip() != "" else DEFAULT_EXPECTED_TOTAL
    default_allow_archive = os.environ.get("MMCQA_ANNOTATION_ALLOW_ARCHIVED_PROTOCOL", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=Path(os.environ.get("MMCQA_ANNOTATION_MANIFEST_DIR", str(DEFAULT_MANIFEST_DIR))),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("MMCQA_ANNOTATION_DATA_DIR", str(DEFAULT_DATA_DIR))),
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=Path(os.environ.get("MMCQA_ANNOTATION_DB_PATH", str(DEFAULT_DB_PATH))),
    )
    parser.add_argument(
        "--taxonomy-dir",
        type=Path,
        default=Path(os.environ.get("MMCQA_ANNOTATION_TAXONOMY_DIR", str(DEFAULT_TAXONOMY_DIR))),
    )
    parser.add_argument(
        "--prompts-dir",
        type=Path,
        default=Path(os.environ.get("MMCQA_ANNOTATION_PROMPTS_DIR", str(DEFAULT_PROMPTS_DIR))),
    )
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=Path(os.environ.get("MMCQA_ANNOTATION_EXPORT_DIR", str(DEFAULT_EXPORT_DIR))),
    )
    parser.add_argument("--expected-total", type=int, default=default_expected)
    parser.add_argument("--allow-archived-protocol", action="store_true", default=default_allow_archive)

    args, _unknown = parser.parse_known_args(list(argv) if argv is not None else sys.argv[1:])
    expected_total = None if args.expected_total <= 0 else int(args.expected_total)
    return AppConfig(
        manifest_dir=args.manifest_dir,
        data_dir=args.data_dir,
        db_path=args.db_path,
        taxonomy_dir=args.taxonomy_dir,
        prompts_dir=args.prompts_dir,
        export_dir=args.export_dir,
        expected_total=expected_total,
        allow_archived_protocol=bool(args.allow_archived_protocol),
    )


def _load_manifest_for_config(config: AppConfig) -> FrozenManifestBundle:
    """Load frozen manifests with mandatory freeze_metadata.json and pinned dataset verification."""
    return load_frozen_manifests(
        config.manifest_dir,
        expected_total=config.expected_total,
        verify_with_sampler=True,
        data_dir=config.data_dir,
    )


def build_runtime(
    config: AppConfig,
    *,
    allow_archived_protocol: bool | None = None,
    reference_loader: Callable[[str, str], Mapping[str, Any]] | None = None,
) -> AppRuntime:
    """Load frozen manifests, validate protocol snapshot, open SQLite store, and initialize dataset repo."""
    manifest = _load_manifest_for_config(config)
    protocol = load_protocol_snapshot(config.taxonomy_dir, config.prompts_dir)
    use_archive = config.allow_archived_protocol if allow_archived_protocol is None else allow_archived_protocol
    store = AnnotationStore(
        db_path=config.db_path,
        manifest=manifest,
        protocol=protocol,
        allow_archived_protocol=use_archive,
    )
    repo = DatasetRepository(config.data_dir, manifest=manifest, reference_loader=reference_loader)
    return AppRuntime(
        config=config,
        manifest=manifest,
        protocol=store.protocol,
        store=store,
        repo=repo,
    )


def scrub_pass_b_session_state(state: MutableMapping[str, Any]) -> None:
    """Remove all Pass B, reference, and export keys from session state when entering Pass A."""
    for key in _PASS_B_STATE_KEYS:
        state.pop(key, None)
    for key in list(state.keys()):
        if isinstance(key, str) and key.startswith(_PASS_B_KEY_PREFIXES):
            state.pop(key, None)


def load_exif_corrected_image(image_path: Path) -> Image.Image:
    """Load an image, apply EXIF orientation correction, and detach from the underlying file handle."""
    with Image.open(image_path) as raw:
        transposed = ImageOps.exif_transpose(raw)
        rgb = transposed.convert("RGB")
        rgb.load()
        return rgb


def crop_zoom_image(
    img: Image.Image,
    *,
    zoom: float,
    pan_x: float = 0.5,
    pan_y: float = 0.5,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Crop a native-resolution patch for zoomed inspection and return (image, crop_box)."""
    z = max(1.0, float(zoom))
    px = max(0.0, min(1.0, float(pan_x)))
    py = max(0.0, min(1.0, float(pan_y)))
    crop_w = max(1, int(round(img.width / z)))
    crop_h = max(1, int(round(img.height / z)))
    x0 = int(round((img.width - crop_w) * px))
    y0 = int(round((img.height - crop_h) * py))
    box = (x0, y0, min(img.width, x0 + crop_w), min(img.height, y0 + crop_h))
    cropped = img.crop(box)
    target_w = min(max(cropped.width, 680), 960)
    if cropped.width < target_w and z > 1.0:
        scale = target_w / float(cropped.width)
        target_h = max(1, int(round(cropped.height * scale)))
        resampling = getattr(Image, "Resampling", Image).LANCZOS
        cropped = cropped.resize((target_w, target_h), resampling)
    return cropped, box


def _format_code(labels: Mapping[str, str], code: str | None, placeholder: str = "-- Select --") -> str:
    if code is None:
        return placeholder
    return f"{labels.get(code, code)} ({code})"


def _format_domain(domains: Mapping[str, Mapping[str, Any]], code: str | None) -> str:
    if code is None:
        return "-- Select domain --"
    return f"{domains[code]['label']} ({code})"


def _sample_status_tag(status_pair: Mapping[str, str | None]) -> str:
    a_st = status_pair.get("A")
    b_st = status_pair.get("B")
    if a_st == "completed" and b_st == "completed":
        return "Completed"
    if a_st == "completed" and b_st == "draft":
        return "Pass B draft"
    if a_st == "completed":
        return "Pass A locked"
    if a_st == "draft":
        return "Pass A draft"
    return "Not started"


def _ensure_session_defaults(runtime: AppRuntime, state: MutableMapping[str, Any]) -> None:
    if "time_tracker" not in state:
        state["time_tracker"] = ActiveTimeTracker(max_delta_seconds=runtime.store.max_delta_seconds)
    if "form_generation" not in state:
        state["form_generation"] = 0
    if "batch_nav_gen" not in state:
        state["batch_nav_gen"] = 0
    if "write_error" not in state:
        state["write_error"] = None
    if "active_batch" not in state or state["active_batch"] not in BATCH_ORDER:
        p1 = runtime.store.get_batch_progress("pilot_round_1")
        p2 = runtime.store.get_batch_progress("pilot_round_2")
        if p1.completed_pairs < p1.total:
            state["active_batch"] = "pilot_round_1"
        elif p2.completed_pairs < p2.total:
            state["active_batch"] = "pilot_round_2"
        else:
            state["active_batch"] = "pilot_round_1"

    batch = state["active_batch"]
    batch_items = runtime.manifest.by_batch[batch]
    valid_ids = {item.sample_id for item in batch_items}
    if "active_sample_id" not in state or state["active_sample_id"] not in valid_ids:
        state["active_sample_id"] = runtime.store.find_resume_sample_id(batch)
        state["loaded_sample_id"] = None
        state["loaded_pass"] = None


def _load_sample_state_from_db(
    runtime: AppRuntime,
    state: MutableMapping[str, Any],
    sample_id: str,
) -> str:
    """Load current pass stage, draft payload, and CAS version from SQLite for sample_id."""
    rec_a = runtime.store.get_record(sample_id, "A")
    pass_a_locked = rec_a is not None and rec_a.status == "completed"
    active_pass = "B" if pass_a_locked else "A"

    if active_pass == "A":
        scrub_pass_b_session_state(state)
        if rec_a is not None:
            draft = hydrate_pass_a_draft(
                rec_a.payload,
                sample_id=sample_id,
                taxonomy_version=runtime.protocol.taxonomy_version,
            )
            state["record_version"] = rec_a.version
            state["pass_a_saved_hash"] = canonical_json(draft)
        else:
            draft = default_pass_a_draft(sample_id, runtime.protocol.taxonomy_version)
            state["record_version"] = 0
            state["pass_a_saved_hash"] = canonical_json(draft)
        state["pass_a_draft"] = draft
    else:
        rec_b = runtime.store.get_record(sample_id, "B")
        if rec_b is not None:
            draft_b = hydrate_pass_b_draft(
                rec_b.payload,
                sample_id=sample_id,
                taxonomy_version=runtime.protocol.taxonomy_version,
            )
            state["record_version"] = rec_b.version
            state["pass_b_saved_hash"] = canonical_json(draft_b)
        else:
            draft_b = default_pass_b_draft(sample_id, runtime.protocol.taxonomy_version)
            state["record_version"] = 0
            state["pass_b_saved_hash"] = canonical_json(draft_b)
        state["pass_b_draft"] = draft_b

    state["loaded_sample_id"] = sample_id
    state["loaded_pass"] = active_pass
    state["write_error"] = None
    state.pop("last_save_notice", None)
    state["form_generation"] = int(state.get("form_generation", 0)) + 1
    pending_map: dict[tuple[str, str], float] = state.setdefault("pending_elapsed_seconds", {})
    pending_map.pop((sample_id, active_pass), None)
    tracker: ActiveTimeTracker = state["time_tracker"]
    tracker.focus(sample_id, active_pass)
    return active_pass


def _consume_active_delta(
    state: MutableMapping[str, Any],
    sample_id: str,
    pass_name: str,
) -> float:
    """Consume capped active delta plus any buffered pre-draft heartbeat time for (sample_id, pass_name)."""
    tracker: ActiveTimeTracker = state["time_tracker"]
    delta = tracker.consume_delta(sample_id, pass_name)
    pending_map: dict[tuple[str, str], float] = state.setdefault("pending_elapsed_seconds", {})
    pending = float(pending_map.pop((sample_id, pass_name), 0.0))
    return round(delta + pending, 3)


def _heartbeat_active_time(
    runtime: AppRuntime,
    state: MutableMapping[str, Any],
    sample_id: str,
    pass_name: str,
) -> float | None:
    """Record a capped active-time heartbeat; buffers locally until a draft row exists in SQLite."""
    if state.get("loaded_sample_id") != sample_id or state.get("loaded_pass") != pass_name:
        return None
    tracker: ActiveTimeTracker = state["time_tracker"]
    delta = tracker.consume_delta(sample_id, pass_name)
    pending_map: dict[tuple[str, str], float] = state.setdefault("pending_elapsed_seconds", {})
    key = (sample_id, pass_name)
    total_delta = round(delta + float(pending_map.get(key, 0.0)), 3)
    if total_delta <= 0.0:
        return None
    try:
        persisted = runtime.store.record_heartbeat(sample_id, pass_name, total_delta)
    except (AnnotationStoreError, sqlite3.Error, OSError):
        pending_map[key] = total_delta
        return None
    if persisted is None:
        pending_map[key] = total_delta
        return None
    pending_map.pop(key, None)
    return persisted


def _mount_active_time_heartbeat(
    runtime: AppRuntime,
    sample_id: str,
    pass_name: str,
) -> None:
    """Periodically flush capped active time via a lightweight fragment without full-page reruns."""
    fragment_fn = getattr(st, "fragment", None)
    if fragment_fn is None:
        return

    @fragment_fn(run_every=15)
    def _active_time_heartbeat() -> None:
        _heartbeat_active_time(runtime, st.session_state, sample_id, pass_name)

    _active_time_heartbeat()


def _attempt_save_draft(
    runtime: AppRuntime,
    state: MutableMapping[str, Any],
    *,
    sample_id: str,
    pass_name: str,
    draft: Mapping[str, Any],
    force_save: bool = False,
) -> bool:
    """Persist draft if changed (or forced), retaining input and populating write_error on failure."""
    hash_key = "pass_a_saved_hash" if pass_name == "A" else "pass_b_saved_hash"
    current_hash = canonical_json(draft)
    if not force_save and current_hash == state.get(hash_key):
        return True

    delta = _consume_active_delta(state, sample_id, pass_name)
    expected_version = int(state.get("record_version", 0))

    try:
        saved = runtime.store.save_draft(
            sample_id,
            pass_name,
            draft,
            expected_version=expected_version,
            elapsed_delta=delta,
        )
    except StaleWriteError as exc:
        state["write_error"] = {
            "kind": "stale",
            "message": str(exc),
            "expected_version": exc.expected_version,
            "current_version": exc.current_version,
            "pass_name": pass_name,
        }
        return False
    except (PassAImmutableError, PassALockError, AuditGateError, AnnotationStoreError, sqlite3.Error, OSError) as exc:
        state["write_error"] = {
            "kind": "error",
            "message": str(exc),
            "pass_name": pass_name,
        }
        return False

    state["record_version"] = saved.version
    state[hash_key] = current_hash
    state["write_error"] = None
    state["last_save_notice"] = f"Draft auto-saved (v{saved.version} at {saved.updated_at}, active {saved.elapsed_seconds:.1f}s)"
    return True


def _render_image_viewer(image_path: Path, sample_id: str) -> None:
    """Render EXIF-corrected image with native 1:1 and zoom/crop controls."""
    try:
        img = load_exif_corrected_image(image_path)
    except Exception as exc:
        st.error(f"Failed to load image: {exc}")
        return

    w, h = img.size
    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([2.2, 1.3, 1.3, 1.3])
    with ctrl1:
        mode = st.radio(
            "Image view",
            options=["Fit to workspace", "Native 1:1", "Zoom & Crop"],
            horizontal=True,
            key=f"img_mode__{sample_id}",
        )
    if mode == "Zoom & Crop":
        with ctrl2:
            zoom = st.select_slider(
                "Zoom",
                options=[1.5, 2.0, 3.0, 4.0],
                value=2.0,
                key=f"img_zoom__{sample_id}",
            )
        with ctrl3:
            pan_x = st.slider("Pan X (%)", min_value=0, max_value=100, value=50, key=f"img_pan_x__{sample_id}")
        with ctrl4:
            pan_y = st.slider("Pan Y (%)", min_value=0, max_value=100, value=50, key=f"img_pan_y__{sample_id}")
        cropped, box = crop_zoom_image(img, zoom=float(zoom), pan_x=pan_x / 100.0, pan_y=pan_y / 100.0)
        st.image(
            cropped,
            caption=(
                f"Native {w}×{h} px (EXIF corrected) · Crop x=[{box[0]}..{box[2]}], "
                f"y=[{box[1]}..{box[3]}] at {zoom:g}x"
            ),
            width=cropped.width,
        )
    elif mode == "Native 1:1":
        st.image(img, caption=f"Native 1:1 resolution: {w}×{h} px (EXIF corrected)", width=w)
    else:
        st.image(img, caption=f"Native {w}×{h} px (EXIF corrected)", width=min(w, 680))


def _render_write_error_banner(
    runtime: AppRuntime,
    state: MutableMapping[str, Any],
    *,
    sample_id: str,
    pass_name: str,
    current_draft: Mapping[str, Any],
) -> None:
    err = state.get("write_error")
    if not err:
        return
    st.error(err["message"])
    if err.get("kind") == "pass_a_locked_conflict":
        st.warning(
            "Pass A was committed in another tab. Your local Pass A draft remains below and the "
            "reference answer will not be revealed until you explicitly load the committed state."
        )
        if st.button(
            "Load committed Pass A & proceed to Pass B",
            key=f"err_load_locked_a__{sample_id}",
        ):
            _load_sample_state_from_db(runtime, state, sample_id)
            st.rerun()
    elif err.get("kind") == "stale":
        st.warning(
            "Your current edits remain below and were NOT overwritten. "
            "Reload the latest database version, or explicitly retry saving your edits onto the latest version."
        )
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Reload latest from DB", key=f"err_reload__{sample_id}__{pass_name}"):
                _load_sample_state_from_db(runtime, state, sample_id)
                st.rerun()
        with c2:
            if st.button("Retry saving my edits onto latest version", key=f"err_force__{sample_id}__{pass_name}"):
                latest = runtime.store.get_record(sample_id, pass_name)
                if pass_name == "A" and latest is not None and latest.status == "completed":
                    state["write_error"] = {
                        "kind": "pass_a_locked_conflict",
                        "message": (
                            f"Pass A for sample {sample_id} was already locked in another tab "
                            f"(v{latest.version}). Load the committed state explicitly to proceed to Pass B."
                        ),
                        "pass_name": "A",
                    }
                    st.rerun()
                state["record_version"] = latest.version if latest is not None else 0
                if _attempt_save_draft(
                    runtime,
                    state,
                    sample_id=sample_id,
                    pass_name=pass_name,
                    draft=current_draft,
                    force_save=True,
                ):
                    st.rerun()
    else:
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Retry save", key=f"err_retry__{sample_id}__{pass_name}"):
                if _attempt_save_draft(
                    runtime,
                    state,
                    sample_id=sample_id,
                    pass_name=pass_name,
                    draft=current_draft,
                    force_save=True,
                ):
                    st.rerun()
        with c2:
            if st.button("Discard unsaved edits & reload", key=f"err_discard__{sample_id}__{pass_name}"):
                _load_sample_state_from_db(runtime, state, sample_id)
                st.rerun()


def _render_pass_a_workspace(
    runtime: AppRuntime,
    state: MutableMapping[str, Any],
    item: QueueItem,
    nav_callback: Callable[[str | None, Mapping[str, Any]], None],
) -> None:
    """Render blind Pass A workspace (image, literal question, form, Pass A-only codebook)."""
    scrub_pass_b_session_state(state)
    sample_id = item.sample_id
    gen = int(state["form_generation"])
    axes = runtime.protocol.taxonomy["axes"]
    domains = axes["domains"]
    intents = axes["intents"]
    skills = axes["skills"]
    evidence_labels = axes["evidence"]
    country_sources = axes["country_sources"]
    image_types = axes["image_types"]
    image_flags = axes["image_flags"]

    # Pass A strictly projects only (id, image, question) via prepare_input("a", row).
    pass_a_input = runtime.repo.load_pass_a_input(sample_id, item.split)

    st.subheader("Pass A — Blind Image & Question Assessment")
    st.caption("Reference answers, model predictions, and sampling strata are inaccessible during Pass A.")

    _render_image_viewer(pass_a_input["image_path"], sample_id)

    st.markdown("**Question (literal source text)**")
    st.text(pass_a_input["question"])

    draft = copy.deepcopy(state["pass_a_draft"])
    form_col, guide_col = st.columns([1.35, 1.0])

    with form_col:
        st.markdown("### Pass A Annotation Form")

        domain_opts = [None, *list(domains.keys())]
        cur_domain = draft.get("domain") if draft.get("domain") in domains else None
        domain = st.selectbox(
            "Domain *",
            options=domain_opts,
            index=domain_opts.index(cur_domain),
            format_func=lambda c: _format_domain(domains, c),
            key=f"a_domain__{sample_id}__{gen}",
        )

        if domain is not None:
            sub_map = domains[domain]["subcategories"]
            sub_opts = [None, *list(sub_map.keys())]
            cur_sub = draft.get("subcategory") if draft.get("subcategory") in sub_map else None
            subcategory = st.selectbox(
                "Subcategory *",
                options=sub_opts,
                index=sub_opts.index(cur_sub),
                format_func=lambda c: _format_code(sub_map, c, "-- Select subcategory --"),
                key=f"a_sub__{sample_id}__{gen}__{domain}",
            )
        else:
            st.selectbox(
                "Subcategory *",
                options=[None],
                index=0,
                format_func=lambda _: "Select a domain first",
                disabled=True,
                key=f"a_sub_disabled__{sample_id}__{gen}",
            )
            subcategory = None

        intent_opts = [None, *list(intents.keys())]
        cur_ip = draft.get("intent_primary") if draft.get("intent_primary") in intents else None
        intent_primary = st.selectbox(
            "Primary intent *",
            options=intent_opts,
            index=intent_opts.index(cur_ip),
            format_func=lambda c: _format_code(intents, c, "-- Select primary intent --"),
            key=f"a_intent_primary__{sample_id}__{gen}",
        )

        compound_opts = [None, False, True]
        cur_comp = draft.get("compound") if draft.get("compound") in {False, True} else None
        compound = st.selectbox(
            "Compound question (multiple independent asks)? *",
            options=compound_opts,
            index=compound_opts.index(cur_comp),
            format_func=lambda v: (
                "-- Select --"
                if v is None
                else ("Yes — multiple independent asks" if v else "No — single ask")
            ),
            key=f"a_compound__{sample_id}__{gen}",
        )

        if compound is True:
            sec_opts = [None, *[c for c in intents if c != intent_primary]]
            cur_sec = draft.get("intent_secondary") if draft.get("intent_secondary") in sec_opts else None
            intent_secondary = st.selectbox(
                "Secondary intent (first distinct later intent, or none)",
                options=sec_opts,
                index=sec_opts.index(cur_sec),
                format_func=lambda c: _format_code(intents, c, "None (same intent repeated)"),
                key=f"a_intent_secondary__{sample_id}__{gen}__{intent_primary}",
            )
        else:
            st.selectbox(
                "Secondary intent",
                options=[None],
                index=0,
                format_func=lambda _: "Not applicable unless compound is Yes",
                disabled=True,
                key=f"a_intent_sec_disabled__{sample_id}__{gen}",
            )
            intent_secondary = None

        selected_skills = st.multiselect(
            "Required skills (select each necessary skill; empty allowed if unresolved)",
            options=list(skills.keys()),
            default=[s for s in (draft.get("skills") or []) if s in skills],
            format_func=lambda c: _format_code(skills, c),
            key=f"a_skills__{sample_id}__{gen}",
        )

        selected_evidence = st.multiselect(
            "Observable evidence / anticipated corroboration * (at least one)",
            options=list(evidence_labels.keys()),
            default=[e for e in (draft.get("evidence") or []) if e in evidence_labels],
            format_func=lambda c: _format_code(evidence_labels, c),
            key=f"a_evidence__{sample_id}__{gen}",
        )

        evidence_notes = st.text_area(
            "Evidence notes * (specific cues, text, gaps, or reasoning premises)",
            value=str(draft.get("evidence_notes") or ""),
            key=f"a_evidence_notes__{sample_id}__{gen}",
        )

        st.markdown("#### Country attribution")
        raw_country = draft.get("country") or {}
        csrc_opts = [None, *list(country_sources.keys())]
        cur_csrc = raw_country.get("source") if raw_country.get("source") in country_sources else None
        country_source = st.selectbox(
            "Country attribution source *",
            options=csrc_opts,
            index=csrc_opts.index(cur_csrc),
            format_func=lambda c: _format_code(country_sources, c, "-- Select country source --"),
            key=f"a_country_source__{sample_id}__{gen}",
        )

        if country_source not in (None, "none"):
            country_name = st.text_input(
                "Country name (English) *",
                value=str(raw_country.get("name") or ""),
                key=f"a_country_name__{sample_id}__{gen}",
            )
            country_attr = st.text_input(
                "Attributed to (subject referent) *",
                value=str(raw_country.get("attributed_to") or ""),
                key=f"a_country_attr__{sample_id}__{gen}",
            )
            country_basis = st.text_area(
                "Country attribution basis *",
                value=str(raw_country.get("basis") or ""),
                key=f"a_country_basis__{sample_id}__{gen}",
            )
        else:
            country_name = None
            country_attr = None
            country_basis = None
            if country_source == "none":
                st.caption("No supported country attribution: name, attributed_to, and basis are stored as null.")

        st.markdown("#### Image attributes")
        raw_img = draft.get("image_attributes") or {}
        itype_opts = [None, *list(image_types.keys())]
        cur_itype = raw_img.get("type") if raw_img.get("type") in image_types else None
        image_type = st.selectbox(
            "Image type *",
            options=itype_opts,
            index=itype_opts.index(cur_itype),
            format_func=lambda c: _format_code(image_types, c, "-- Select image type --"),
            key=f"a_img_type__{sample_id}__{gen}",
        )

        sc_mode_opts = [None, "count", "null"]
        cur_sc_mode = raw_img.get("subject_count_mode") if raw_img.get("subject_count_mode") in {"count", "null"} else None
        sc_mode = st.selectbox(
            "Focal subject count *",
            options=sc_mode_opts,
            index=sc_mode_opts.index(cur_sc_mode),
            format_func=lambda v: (
                "-- Select --"
                if v is None
                else ("Exact focal subject count (0+)" if v == "count" else "Undefined / uncountable (null)")
            ),
            key=f"a_sc_mode__{sample_id}__{gen}",
        )

        if sc_mode == "count":
            cur_sc_val = raw_img.get("subject_count")
            init_sc = int(cur_sc_val) if isinstance(cur_sc_val, int) and not isinstance(cur_sc_val, bool) else None
            subject_count = st.number_input(
                "Exact focal subject count *",
                min_value=0,
                step=1,
                value=init_sc,
                key=f"a_sc_val__{sample_id}__{gen}",
            )
        else:
            subject_count = None

        selected_flags = st.multiselect(
            "Image quality / content flags (optional)",
            options=list(image_flags.keys()),
            default=[f for f in (raw_img.get("flags") or []) if f in image_flags],
            format_func=lambda c: _format_code(image_flags, c),
            key=f"a_img_flags__{sample_id}__{gen}",
        )

        updated_draft = {
            "sample_id": sample_id,
            "taxonomy_version": runtime.protocol.taxonomy_version,
            "pass": "A",
            "domain": domain,
            "subcategory": subcategory,
            "intent_primary": intent_primary,
            "intent_secondary": intent_secondary,
            "compound": compound,
            "skills": list(selected_skills),
            "evidence": list(selected_evidence),
            "evidence_notes": evidence_notes,
            "country": {
                "name": country_name,
                "attributed_to": country_attr,
                "source": country_source,
                "basis": country_basis,
            },
            "image_attributes": {
                "type": image_type,
                "subject_count_mode": sc_mode,
                "subject_count": subject_count,
                "flags": list(selected_flags),
            },
        }
        state["pass_a_draft"] = updated_draft

        # Auto-save editable draft on committed widget changes when no unresolved write error exists.
        if state.get("write_error") is None:
            _attempt_save_draft(
                runtime,
                state,
                sample_id=sample_id,
                pass_name="A",
                draft=updated_draft,
            )

        _render_write_error_banner(
            runtime,
            state,
            sample_id=sample_id,
            pass_name="A",
            current_draft=updated_draft,
        )

        if state.get("last_save_notice") and state.get("write_error") is None:
            st.caption(state["last_save_notice"])

        st.divider()
        b1, b2 = st.columns(2)
        with b1:
            if st.button("Save Pass A draft now", key=f"a_save_btn__{sample_id}__{gen}"):
                if _attempt_save_draft(
                    runtime,
                    state,
                    sample_id=sample_id,
                    pass_name="A",
                    draft=updated_draft,
                    force_save=True,
                ):
                    st.success("Pass A draft saved.")
        with b2:
            if st.button("Lock Pass A & Reveal Reference (Pass B)", type="primary", key=f"a_lock_btn__{sample_id}__{gen}"):
                # Save draft first before stage transition.
                if _attempt_save_draft(
                    runtime,
                    state,
                    sample_id=sample_id,
                    pass_name="A",
                    draft=updated_draft,
                ):
                    canonical = canonicalize_pass_a_payload(
                        updated_draft,
                        sample_id=sample_id,
                        taxonomy_version=runtime.protocol.taxonomy_version,
                    )
                    issues = validate_payload("a", canonical, runtime.protocol.schemas)
                    if issues:
                        st.error("Cannot lock Pass A until all schema requirements pass:")
                        for msg in issues:
                            st.text(f"• {msg}")
                    else:
                        delta = _consume_active_delta(state, sample_id, "A")
                        try:
                            runtime.store.complete_pass_a(
                                sample_id,
                                canonical,
                                expected_version=int(state["record_version"]),
                                elapsed_delta=delta,
                            )
                        except StaleWriteError as exc:
                            state["write_error"] = {
                                "kind": "stale",
                                "message": str(exc),
                                "expected_version": exc.expected_version,
                                "current_version": exc.current_version,
                                "pass_name": "A",
                            }
                            st.rerun()
                        except (AnnotationStoreError, sqlite3.Error, OSError) as exc:
                            state["write_error"] = {
                                "kind": "error",
                                "message": str(exc),
                                "pass_name": "A",
                            }
                            st.rerun()
                        else:
                            _load_sample_state_from_db(runtime, state, sample_id)
                            st.rerun()

    with guide_col:
        st.markdown("### Codebook Excerpts (Pass A — Blind)")
        for idx, (heading, body) in enumerate(get_pass_a_codebook_sections(runtime.protocol.codebook_markdown)):
            with st.expander(heading, expanded=(idx == 1)):
                st.markdown(body)
        with st.expander("Blind-safe synthetic Pass A example", expanded=False):
            st.caption("Vetted generic synthetic example (plain dish question, sourced from annotation/README.md):")
            st.code(json.dumps(BLIND_SAFE_PASS_A_EXAMPLE, indent=2), language="json")

    nav_callback("A", updated_draft)


def _render_pass_b_workspace(
    runtime: AppRuntime,
    state: MutableMapping[str, Any],
    item: QueueItem,
    nav_callback: Callable[[str | None, Mapping[str, Any]], None],
) -> None:
    """Render Pass B workspace after durable Pass A lock (image, literal question & reference, dynamic claims)."""
    sample_id = item.sample_id
    gen = int(state["form_generation"])
    axes = runtime.protocol.taxonomy["axes"]
    answer_types = axes["answer_types"]
    evidence_labels = axes["evidence"]
    support_labels = axes["support"]
    answerability_labels = axes["answerability"]
    uncertainty_labels = axes["reference_uncertainty"]

    rec_a = runtime.store.require_pass_a_locked(sample_id)
    # Durable transition guard inside repo.load_pass_b_input verifies SQLite Pass A lock before reading reference.
    pass_b_input = runtime.repo.load_pass_b_input(sample_id, item.split, store=runtime.store)
    rec_b_existing = runtime.store.get_record(sample_id, "B")
    is_completed_b = rec_b_existing is not None and rec_b_existing.status == "completed"

    st.subheader("Pass B — Reference Claims & Answerability")
    st.success(
        f"Pass A is durably locked & immutable (v{rec_a.version}, completed {rec_a.completed_at}, "
        f"active time {rec_a.elapsed_seconds:.1f}s)."
    )
    if is_completed_b:
        st.info(
            f"Pass B completed (v{rec_b_existing.version}, completed {rec_b_existing.completed_at}, "
            f"active time {rec_b_existing.elapsed_seconds:.1f}s). Completed Pass B records are read-only."
        )

    _render_image_viewer(pass_b_input["image_path"], sample_id)

    st.markdown("**Question (literal source text)**")
    st.text(pass_b_input["question"])

    st.markdown("**Reference answer (literal source text — Pass B only)**")
    ref_text = pass_b_input["reference_answer"]
    if ref_text == "":
        st.text("<empty reference answer>")
    else:
        st.text(ref_text)

    draft = copy.deepcopy(state["pass_b_draft"])
    form_col, guide_col = st.columns([1.35, 1.0])

    with form_col:
        st.markdown("### Pass B Annotation Form")

        unc_opts = [None, *list(uncertainty_labels.keys())]
        cur_unc = draft.get("reference_uncertainty") if draft.get("reference_uncertainty") in uncertainty_labels else None
        reference_uncertainty = st.selectbox(
            "Reference uncertainty *",
            options=unc_opts,
            index=unc_opts.index(cur_unc),
            format_func=lambda c: _format_code(uncertainty_labels, c, "-- Select reference uncertainty --"),
            disabled=is_completed_b,
            key=f"b_ref_unc__{sample_id}__{gen}",
        )

        if reference_uncertainty == "missing_or_unusable":
            st.info(
                "Null-path active (`missing_or_unusable`): Answer type is locked to `unknown` "
                "and Required claims may be empty."
            )
            st.selectbox(
                "Answer type *",
                options=["unknown"],
                index=0,
                format_func=lambda c: _format_code(answer_types, c),
                disabled=True,
                key=f"b_ans_type_locked__{sample_id}__{gen}",
            )
            answer_type = "unknown"
        else:
            atype_opts = [None, *list(answer_types.keys())]
            cur_atype = draft.get("answer_type") if draft.get("answer_type") in answer_types else None
            answer_type = st.selectbox(
                "Answer type *",
                options=atype_opts,
                index=atype_opts.index(cur_atype),
                format_func=lambda c: _format_code(answer_types, c, "-- Select answer type --"),
                disabled=is_completed_b,
                key=f"b_ans_type__{sample_id}__{gen}",
            )

        st.markdown("#### Required claims")
        claims_list: list[dict[str, Any]] = list(draft.get("required_claims") or [])
        next_claim_id = int(draft.get("next_claim_row_id") or (len(claims_list) + 1))

        updated_claims: list[dict[str, Any]] = []
        remove_claim_id: int | None = None

        for idx, claim_row in enumerate(claims_list, 1):
            rid = int(claim_row["row_id"])
            with st.container(border=True):
                hcol1, hcol2 = st.columns([4, 1])
                with hcol1:
                    st.markdown(f"**Claim #{idx}** (row {rid})")
                with hcol2:
                    if not is_completed_b and st.button("Remove", key=f"b_claim_rm__{sample_id}__{gen}__{rid}"):
                        remove_claim_id = rid

                c_text = st.text_input(
                    "Claim proposition *",
                    value=str(claim_row.get("claim") or ""),
                    disabled=is_completed_b,
                    key=f"b_claim_text__{sample_id}__{gen}__{rid}",
                )
                c_ev = st.multiselect(
                    "Claim evidence * (at least one)",
                    options=list(evidence_labels.keys()),
                    default=[e for e in (claim_row.get("evidence") or []) if e in evidence_labels],
                    format_func=lambda c: _format_code(evidence_labels, c),
                    disabled=is_completed_b,
                    key=f"b_claim_ev__{sample_id}__{gen}__{rid}",
                )
                sup_opts = [None, *list(support_labels.keys())]
                cur_sup = claim_row.get("support") if claim_row.get("support") in support_labels else None
                c_sup = st.selectbox(
                    "Claim support *",
                    options=sup_opts,
                    index=sup_opts.index(cur_sup),
                    format_func=lambda c: _format_code(support_labels, c, "-- Select support --"),
                    disabled=is_completed_b,
                    key=f"b_claim_sup__{sample_id}__{gen}__{rid}",
                )
                c_notes = st.text_area(
                    "Claim notes * (cues, missing claims, or contradictions)",
                    value=str(claim_row.get("notes") or ""),
                    disabled=is_completed_b,
                    key=f"b_claim_notes__{sample_id}__{gen}__{rid}",
                )
                updated_claims.append(
                    {
                        "row_id": rid,
                        "claim": c_text,
                        "evidence": list(c_ev),
                        "support": c_sup,
                        "notes": c_notes,
                    }
                )

        if remove_claim_id is not None:
            updated_claims = [c for c in updated_claims if c["row_id"] != remove_claim_id]

        add_claim_clicked = (
            False
            if is_completed_b
            else st.button("+ Add required claim", key=f"b_claim_add__{sample_id}__{gen}")
        )
        if add_claim_clicked:
            updated_claims.append(
                {
                    "row_id": next_claim_id,
                    "claim": "",
                    "evidence": [],
                    "support": None,
                    "notes": "",
                }
            )
            next_claim_id += 1

        st.markdown("#### Extra reference details (optional incidental elaborations)")
        extras_list: list[dict[str, Any]] = list(draft.get("extra_reference_details") or [])
        next_extra_id = int(draft.get("next_extra_row_id") or (len(extras_list) + 1))
        updated_extras: list[dict[str, Any]] = []
        remove_extra_id: int | None = None

        for idx, extra_row in enumerate(extras_list, 1):
            erid = int(extra_row["row_id"])
            ecol1, ecol2 = st.columns([4.2, 1])
            with ecol1:
                etext = st.text_input(
                    f"Extra detail #{idx}",
                    value=str(extra_row.get("text") or ""),
                    disabled=is_completed_b,
                    key=f"b_extra_text__{sample_id}__{gen}__{erid}",
                )
            with ecol2:
                if not is_completed_b and st.button("Remove", key=f"b_extra_rm__{sample_id}__{gen}__{erid}"):
                    remove_extra_id = erid
            updated_extras.append({"row_id": erid, "text": etext})

        if remove_extra_id is not None:
            updated_extras = [e for e in updated_extras if e["row_id"] != remove_extra_id]

        add_extra_clicked = (
            False
            if is_completed_b
            else st.button("+ Add extra reference detail", key=f"b_extra_add__{sample_id}__{gen}")
        )
        if add_extra_clicked:
            updated_extras.append({"row_id": next_extra_id, "text": ""})
            next_extra_id += 1

        ans_opts = [None, *list(answerability_labels.keys())]
        cur_ans = draft.get("answerability") if draft.get("answerability") in answerability_labels else None
        answerability = st.selectbox(
            "Question answerability (from image & question) *",
            options=ans_opts,
            index=ans_opts.index(cur_ans),
            format_func=lambda c: _format_code(answerability_labels, c, "-- Select answerability --"),
            disabled=is_completed_b,
            key=f"b_answerability__{sample_id}__{gen}",
        )

        disagreement_notes = st.text_area(
            "Disagreement notes (optional; leave blank for null)",
            value=str(draft.get("disagreement_notes") or ""),
            disabled=is_completed_b,
            key=f"b_disagreement__{sample_id}__{gen}",
        )

        updated_draft = {
            "sample_id": sample_id,
            "taxonomy_version": runtime.protocol.taxonomy_version,
            "pass": "B",
            "answer_type": answer_type,
            "required_claims": updated_claims,
            "next_claim_row_id": next_claim_id,
            "extra_reference_details": updated_extras,
            "next_extra_row_id": next_extra_id,
            "answerability": answerability,
            "reference_uncertainty": reference_uncertainty,
            "disagreement_notes": disagreement_notes,
        }
        state["pass_b_draft"] = updated_draft

        # Auto-save only while Pass B is not yet completed (completed Pass B is read-only).
        if not is_completed_b and state.get("write_error") is None:
            _attempt_save_draft(
                runtime,
                state,
                sample_id=sample_id,
                pass_name="B",
                draft=updated_draft,
            )

        if remove_claim_id is not None or add_claim_clicked or remove_extra_id is not None or add_extra_clicked:
            st.rerun()

        _render_write_error_banner(
            runtime,
            state,
            sample_id=sample_id,
            pass_name="B",
            current_draft=updated_draft,
        )

        if state.get("last_save_notice") and state.get("write_error") is None and not is_completed_b:
            st.caption(state["last_save_notice"])

        st.divider()
        if is_completed_b:
            st.caption("Pass B is completed and read-only.")
        else:
            b1, b2 = st.columns(2)
            with b1:
                if st.button("Save Pass B draft now", key=f"b_save_btn__{sample_id}__{gen}"):
                    if _attempt_save_draft(
                        runtime,
                        state,
                        sample_id=sample_id,
                        pass_name="B",
                        draft=updated_draft,
                        force_save=True,
                    ):
                        st.success("Pass B draft saved.")
            with b2:
                if st.button("Complete Pass B", type="primary", key=f"b_complete_btn__{sample_id}__{gen}"):
                    can_proceed = _attempt_save_draft(
                        runtime,
                        state,
                        sample_id=sample_id,
                        pass_name="B",
                        draft=updated_draft,
                    )
                    if can_proceed:
                        canonical = canonicalize_pass_b_payload(
                            updated_draft,
                            sample_id=sample_id,
                            taxonomy_version=runtime.protocol.taxonomy_version,
                        )
                        issues = validate_payload("b", canonical, runtime.protocol.schemas)
                        if issues:
                            st.error("Cannot complete Pass B until all schema requirements pass:")
                            for msg in issues:
                                st.text(f"• {msg}")
                        else:
                            delta = _consume_active_delta(state, sample_id, "B")
                            try:
                                runtime.store.complete_pass_b(
                                    sample_id,
                                    canonical,
                                    expected_version=int(state["record_version"]),
                                    elapsed_delta=delta,
                                )
                            except StaleWriteError as exc:
                                state["write_error"] = {
                                    "kind": "stale",
                                    "message": str(exc),
                                    "expected_version": exc.expected_version,
                                    "current_version": exc.current_version,
                                    "pass_name": "B",
                                }
                                st.rerun()
                            except (AnnotationStoreError, sqlite3.Error, OSError) as exc:
                                state["write_error"] = {
                                    "kind": "error",
                                    "message": str(exc),
                                    "pass_name": "B",
                                }
                                st.rerun()
                            else:
                                _load_sample_state_from_db(runtime, state, sample_id)
                                st.success("Pass B completed and saved.")
                                st.rerun()

    with guide_col:
        st.markdown("### Codebook Excerpts (Pass B)")
        for idx, (heading, body) in enumerate(get_pass_b_codebook_sections(runtime.protocol.codebook_markdown)):
            with st.expander(heading, expanded=(idx == 0)):
                st.markdown(body)
        with st.expander("Synthetic Pass B example", expanded=False):
            st.caption("Matching synthetic Pass B example sourced from annotation/README.md:")
            st.code(json.dumps(SYNTHETIC_PASS_B_EXAMPLE, indent=2), language="json")

    nav_callback("B" if not is_completed_b else None, updated_draft)


def _render_feedback_panel(runtime: AppRuntime, sample_id: str, pass_context: str) -> None:
    """Render independent per-sample pilot calibration feedback & history."""
    with st.expander("Pilot calibration feedback & sample history (independent of JSONL records)", expanded=False):
        entries = runtime.store.list_feedback(sample_id)
        if entries:
            for entry in entries:
                st.caption(
                    f"#{entry.feedback_id} · {entry.created_at} · pass={entry.pass_context} · "
                    f"protocol={entry.protocol_fingerprint[:12]}"
                )
                st.text(entry.note)
        else:
            st.caption("No independent feedback notes recorded for this sample yet.")

        fb_gen = int(st.session_state.get("fb_gen", 0))
        note_key = f"fb_note__{sample_id}__{fb_gen}"
        new_note = st.text_area("Add feedback / codebook edge-case note", key=note_key)
        if st.button("Save feedback note", key=f"fb_save__{sample_id}"):
            if not str(new_note or "").strip():
                st.warning("Enter a nonblank feedback note.")
            else:
                runtime.store.add_feedback(sample_id, new_note, pass_context=pass_context)
                st.session_state["fb_gen"] = fb_gen + 1
                st.success("Feedback note saved.")
                st.rerun()

        revs = runtime.store.list_revisions(sample_id)
        if revs:
            st.markdown("**Substantive revision history**")
            for rev in revs:
                st.caption(
                    f"rev #{rev.revision_id} · Pass {rev.pass_name} v{rev.record_version} · "
                    f"{rev.event_type} ({rev.status}) · {rev.recorded_at} · active {rev.elapsed_seconds:.1f}s"
                )


def _render_audit_gate_panel(runtime: AppRuntime) -> None:
    """Display audit lock status and explicit reviewer protocol freeze control."""
    unlocked, reasons, freeze = runtime.store.get_audit_gate_status()
    p1 = runtime.store.get_batch_progress("pilot_round_1")
    p2 = runtime.store.get_batch_progress("pilot_round_2")
    audit_prog = runtime.store.get_batch_progress("audit")

    st.subheader("Independent Audit Gate")
    st.caption(
        f"Audit queue contains {audit_prog.total} frozen samples. "
        "Audit annotation starts only after Pilot Round 1 and Pilot Round 2 are completed "
        "and an explicit reviewer protocol freeze is persisted."
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Pilot Round 1", f"{p1.completed_pairs}/{p1.total}")
    c2.metric("Pilot Round 2", f"{p2.completed_pairs}/{p2.total}")
    c3.metric("Protocol Freeze", "Frozen" if freeze is not None else "Pending")

    for reason in reasons:
        st.warning(reason)

    pilots_done = p1.completed_pairs == p1.total and p2.completed_pairs == p2.total
    if not unlocked and pilots_done and freeze is None and not runtime.store.disk_protocol_differs:
        st.markdown("### Persist Reviewer Protocol Freeze")
        st.caption(
            f"Binding freeze to taxonomy v{runtime.protocol.taxonomy_version} ({runtime.protocol.taxonomy_status}), "
            f"protocol `{runtime.protocol.protocol_fingerprint[:12]}`, "
            f"manifest `{runtime.manifest.manifest_fingerprint[:12]}`."
        )
        reviewer_note = st.text_area(
            "Reviewer freeze note (required)",
            placeholder="Record pilot calibration sign-off and codebook freeze confirmation.",
            key="freeze_reviewer_note",
        )
        confirmed = st.checkbox(
            "I confirm Pilot Round 1 and Pilot Round 2 are complete and I am freezing this protocol snapshot.",
            key="freeze_confirm_check",
        )
        if st.button("Persist Protocol Freeze & Unlock Audit", type="primary", key="freeze_submit_btn"):
            if not confirmed:
                st.error("Check the confirmation box before freezing.")
            else:
                try:
                    runtime.store.freeze_protocol(reviewer_note)
                except AuditGateError as exc:
                    st.error(str(exc))
                else:
                    st.success("Protocol freeze persisted. Independent Audit is now unlocked.")
                    st.rerun()


def _render_export_panel(runtime: AppRuntime, state: MutableMapping[str, Any], *, allow_in_pass_a: bool) -> None:
    """Render single-snapshot paired export controls (kept out of Pass A session state unless requested)."""
    with st.expander("Export completed pairs (single SQLite snapshot)", expanded=False):
        if not allow_in_pass_a:
            st.caption(
                "To keep Pass A session state strictly blind, paired export downloads are disabled "
                "while actively editing a Pass A item. Switch to a Pass B/completed item or use the "
                "store API to export."
            )
            return

        batch_choice = st.selectbox(
            "Batch filter",
            options=[None, *BATCH_ORDER],
            format_func=lambda b: "All batches" if b is None else _BATCH_DISPLAY_LABELS[b],
            key="export_batch_filter",
        )
        if st.button("Prepare single-snapshot export", key="prepare_export_btn"):
            try:
                bundle = runtime.store.export_completed_pairs(batch=batch_choice)
            except (AnnotationStoreError, sqlite3.Error, OSError) as exc:
                st.error(f"Export failed: {exc}")
            else:
                state["export_bundle"] = bundle

        bundle: ExportBundle | None = state.get("export_bundle")
        if bundle is not None:
            st.success(
                f"Snapshot ready ({bundle.exported_at}): {len(bundle.sample_ids)} completed pair(s), "
                "both JSONLs schema-valid with matching ordered IDs."
            )
            d1, d2, d3 = st.columns(3)
            with d1:
                st.download_button(
                    "Download paired ZIP",
                    data=bundle.zip_bytes,
                    file_name="mmcqa_annotation_paired_export.zip",
                    mime="application/zip",
                    key="dl_export_zip",
                )
            with d2:
                st.download_button(
                    "Download pass_a.jsonl",
                    data=bundle.pass_a_jsonl.encode("utf-8"),
                    file_name="pass_a.jsonl",
                    mime="application/x-ndjson",
                    key="dl_export_a",
                )
            with d3:
                st.download_button(
                    "Download pass_b.jsonl",
                    data=bundle.pass_b_jsonl.encode("utf-8"),
                    file_name="pass_b.jsonl",
                    mime="application/x-ndjson",
                    key="dl_export_b",
                )
            if st.button("Write paired export to export directory", key="write_export_disk_btn"):
                try:
                    written = write_export_bundle(bundle, runtime.config.export_dir)
                except (AnnotationStoreError, OSError) as exc:
                    st.error(f"Failed to write paired export to {runtime.config.export_dir}: {exc}")
                else:
                    st.success(f"Wrote paired export files to {runtime.config.export_dir}")
                    for label, path in written.items():
                        st.text(f"{label}: {path}")


def render_app(runtime: AppRuntime) -> None:
    """Render the full MMCultureQA annotation workspace."""
    state = st.session_state
    _ensure_session_defaults(runtime, state)

    st.title("MMCultureQA Annotation Workspace")
    ver_banner = (
        f"Taxonomy v{runtime.protocol.taxonomy_version} ({runtime.protocol.taxonomy_status}) · "
        f"Protocol `{runtime.protocol.protocol_fingerprint[:12]}` · "
        f"Manifest `{runtime.manifest.manifest_fingerprint[:12]}`"
    )
    if runtime.store.opened_from_archive:
        ver_banner += " · ARCHIVED SNAPSHOT MODE"
    st.caption(ver_banner)

    if runtime.store.opened_from_archive:
        st.warning(
            "Reopened using the exact archived protocol snapshot stored in SQLite because "
            "on-disk protocol files differ."
        )

    # Batch selector & progress strip
    p_all = {b: runtime.store.get_batch_progress(b) for b in BATCH_ORDER}
    audit_unlocked, _audit_reasons, freeze = runtime.store.get_audit_gate_status()

    def _batch_label(b: str) -> str:
        prog = p_all[b]
        suffix = ""
        if b == "audit" and not audit_unlocked:
            suffix = " [LOCKED]"
        return f"{_BATCH_DISPLAY_LABELS[b]} ({prog.completed_pairs}/{prog.total}){suffix}"

    selected_batch = st.selectbox(
        "Batch",
        options=list(BATCH_ORDER),
        index=list(BATCH_ORDER).index(state["active_batch"]),
        format_func=_batch_label,
        key=f"batch_selector__{state['active_batch']}__{state['batch_nav_gen']}",
    )

    active_batch = state["active_batch"]
    batch_items = runtime.manifest.by_batch[active_batch]
    statuses = runtime.store.list_batch_statuses(active_batch)
    prog = p_all[active_batch]

    # Batch progress summary
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Completed pairs", f"{prog.completed_pairs}/{prog.total}")
    m2.metric("Pass A locked", str(prog.pass_a_locked))
    m3.metric("Pass A drafts", str(prog.pass_a_draft))
    m4.metric("Pass B drafts", str(prog.pass_b_draft))
    st.progress(prog.completed_pairs / prog.total if prog.total else 0.0)

    pending_nav_target: dict[str, Any] = {}

    if selected_batch != active_batch:
        pending_nav_target["switch_batch"] = selected_batch

    # Audit batch gate: show gate panel and block sample access until unlocked.
    if active_batch == "audit" and not audit_unlocked:
        scrub_pass_b_session_state(state)
        _render_audit_gate_panel(runtime)
        if "switch_batch" in pending_nav_target:
            state["active_batch"] = pending_nav_target["switch_batch"]
            state["active_sample_id"] = runtime.store.find_resume_sample_id(state["active_batch"])
            state["loaded_sample_id"] = None
            state["loaded_pass"] = None
            st.rerun()
        _render_export_panel(runtime, state, allow_in_pass_a=True)
        return

    # Queue / resume / jump controls
    sample_ids = [it.sample_id for it in batch_items]
    cur_sid = state["active_sample_id"]
    if cur_sid not in sample_ids:
        cur_sid = runtime.store.find_resume_sample_id(active_batch)
        state["active_sample_id"] = cur_sid
        state["loaded_sample_id"] = None
        state["loaded_pass"] = None

    cur_idx = sample_ids.index(cur_sid)
    item = batch_items[cur_idx]

    q1, q2, q3, q4 = st.columns([1, 1, 1.5, 3.5])
    with q1:
        prev_clicked = st.button("← Previous", disabled=(cur_idx == 0), key="nav_prev_btn")
    with q2:
        next_clicked = st.button("Next →", disabled=(cur_idx >= len(sample_ids) - 1), key="nav_next_btn")
    with q3:
        resume_clicked = st.button("Resume next incomplete", key="nav_resume_btn")
    with q4:
        jump_sid = st.selectbox(
            "Sample queue",
            options=sample_ids,
            index=cur_idx,
            format_func=lambda sid: (
                f"#{sample_ids.index(sid) + 1}/{len(sample_ids)} · {sid[:16]} · "
                f"{_sample_status_tag(statuses.get(sid, {}))}"
            ),
            label_visibility="collapsed",
            key=f"nav_jump__{active_batch}__{cur_sid}",
        )

    if prev_clicked and cur_idx > 0:
        pending_nav_target["sample_id"] = sample_ids[cur_idx - 1]
    elif next_clicked and cur_idx + 1 < len(sample_ids):
        pending_nav_target["sample_id"] = sample_ids[cur_idx + 1]
    elif resume_clicked:
        pending_nav_target["sample_id"] = runtime.store.find_resume_sample_id(active_batch)
    elif jump_sid != cur_sid:
        pending_nav_target["sample_id"] = jump_sid

    # Load DB state if entering a new sample; do NOT auto-discard local Pass A draft or reveal Pass B
    # if another tab committed Pass A while this tab was still editing Pass A.
    rec_a_check = runtime.store.get_record(cur_sid, "A")
    expected_pass = "B" if (rec_a_check is not None and rec_a_check.status == "completed") else "A"
    if state.get("loaded_sample_id") != cur_sid:
        _load_sample_state_from_db(runtime, state, cur_sid)
    elif state.get("loaded_pass") == "A" and expected_pass == "B":
        if not (state.get("write_error") and state["write_error"].get("kind") == "pass_a_locked_conflict"):
            state["write_error"] = {
                "kind": "pass_a_locked_conflict",
                "message": (
                    f"Pass A for sample {cur_sid} was committed in another tab (v{rec_a_check.version}). "
                    "Your local Pass A draft has been preserved and the reference answer was not revealed."
                ),
                "pass_name": "A",
            }
    elif state.get("loaded_pass") != expected_pass:
        _load_sample_state_from_db(runtime, state, cur_sid)

    active_pass = str(state.get("loaded_pass") or expected_pass)

    st.caption(
        f"Batch: {_BATCH_DISPLAY_LABELS[active_batch]} · Queue item #{cur_idx + 1}/{len(sample_ids)} · "
        f"Stage: Pass {active_pass}"
    )
    st.text(f"Sample ID: {cur_sid}")
    if freeze is not None:
        st.caption(f"Protocol frozen at {freeze.frozen_at} (`{freeze.protocol_fingerprint[:12]}`)")

    def _handle_navigation(editable_pass: str | None, current_draft: Mapping[str, Any]) -> None:
        if not pending_nav_target:
            return
        if editable_pass is not None:
            saved_ok = _attempt_save_draft(
                runtime,
                state,
                sample_id=cur_sid,
                pass_name=editable_pass,
                draft=current_draft,
            )
            if not saved_ok:
                if "switch_batch" in pending_nav_target:
                    state["batch_nav_gen"] = int(state.get("batch_nav_gen", 0)) + 1
                st.warning("Navigation paused: resolve the save error above before leaving this sample.")
                return

        if "switch_batch" in pending_nav_target:
            new_batch = pending_nav_target["switch_batch"]
            state["active_batch"] = new_batch
            state["active_sample_id"] = runtime.store.find_resume_sample_id(new_batch)
        elif "sample_id" in pending_nav_target:
            state["active_sample_id"] = pending_nav_target["sample_id"]

        state["loaded_sample_id"] = None
        state["loaded_pass"] = None
        for key in _PASS_B_STATE_KEYS:
            state.pop(key, None)
        st.rerun()

    if active_pass == "A":
        _render_pass_a_workspace(runtime, state, item, _handle_navigation)
        if state.get("write_error") is None:
            _mount_active_time_heartbeat(runtime, cur_sid, "A")
    else:
        _render_pass_b_workspace(runtime, state, item, _handle_navigation)
        rec_b_cur = runtime.store.get_record(cur_sid, "B")
        if rec_b_cur is None or rec_b_cur.status != "completed":
            _mount_active_time_heartbeat(runtime, cur_sid, "B")

    st.divider()
    _render_feedback_panel(runtime, cur_sid, active_pass)
    _render_export_panel(runtime, state, allow_in_pass_a=(active_pass == "B"))


def _render_protocol_mismatch_recovery(config: AppConfig, exc: ProtocolMismatchError) -> None:
    """Explicit recovery UI when on-disk protocol files differ from the SQLite snapshot."""
    st.title("MMCultureQA Annotation Workspace — Protocol Version Binding")
    st.error(str(exc))
    st.info(
        "Persisted annotations remain bound to their archived protocol bytes in SQLite. "
        "Choose how to reopen this workspace:"
    )
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Reopen with exact archived protocol from DB", type="primary", key="reopen_archive_btn"):
            st.session_state["_force_archived_protocol"] = True
            st.rerun()
    with c2:
        if st.button("Adopt updated on-disk protocol (unfrozen pilot only)", key="adopt_disk_protocol_btn"):
            try:
                manifest = _load_manifest_for_config(config)
                disk_protocol = load_protocol_snapshot(config.taxonomy_dir, config.prompts_dir)
                store = AnnotationStore(
                    db_path=config.db_path,
                    manifest=manifest,
                    protocol=disk_protocol,
                    allow_archived_protocol=True,
                )
                store.adopt_protocol_revision(disk_protocol)
            except AnnotationStoreError as adopt_exc:
                st.error(str(adopt_exc))
            else:
                st.session_state["_force_archived_protocol"] = False
                st.success("Adopted updated protocol snapshot.")
                st.rerun()


def main(argv: Sequence[str] | None = None) -> None:
    """Streamlit script entry point."""
    st.set_page_config(page_title="MMCultureQA Annotation v0.2", layout="centered")
    st.markdown(
        "<style>.block-container { max-width: 1120px; padding-top: 1.5rem; padding-bottom: 2rem; }</style>",
        unsafe_allow_html=True,
    )

    if _TEST_RUNTIME_FACTORY is not None:
        runtime = _TEST_RUNTIME_FACTORY()
        render_app(runtime)
        return

    config = parse_app_args(argv)
    view = st.sidebar.radio(
        "Workspace", ("Annotation", "API Cost Pilot", "Qwen Reasoning Pilot"), key="workspace_view"
    )
    if view == "Qwen Reasoning Pilot":
        from annotation.reasoning_pilot import render_mock_pilot

        if "time_tracker" in st.session_state:
            st.session_state["time_tracker"].reset()
        try:
            protocol = load_protocol_snapshot(config.taxonomy_dir, config.prompts_dir)
            render_mock_pilot(protocol)
        except (AnnotationStoreError, OSError, ValueError) as exc:
            st.error(f"Qwen Reasoning Pilot blocked: {exc}")
        return

    if view == "API Cost Pilot":
        from annotation.api_cost_pilot import render_pilot

        if "time_tracker" in st.session_state:
            st.session_state["time_tracker"].reset()
        try:
            manifest = _load_manifest_for_config(config)
            protocol = load_protocol_snapshot(config.taxonomy_dir, config.prompts_dir)
            dataset = DatasetRepository(config.data_dir, manifest=manifest)
            render_pilot(dataset, manifest, protocol)
        except (AnnotationStoreError, OSError, ValueError) as exc:
            st.error(f"API Cost Pilot blocked: {exc}")
        return

    allow_archive = bool(config.allow_archived_protocol or st.session_state.get("_force_archived_protocol", False))

    try:
        runtime = build_runtime(config, allow_archived_protocol=allow_archive)
    except ProtocolMismatchError as exc:
        _render_protocol_mismatch_recovery(config, exc)
        return
    except (ManifestIntegrityError, ManifestMismatchError, ProtocolIntegrityError, AnnotationStoreError) as exc:
        st.title("MMCultureQA Annotation Workspace")
        st.error(f"Workspace initialization blocked: {exc}")
        st.info(
            "Verify `--manifest-dir`, `--data-dir`, and `--db-path`, and ensure the frozen manifests "
            "(pilot_round_1.jsonl, pilot_round_2.jsonl, audit.jsonl) are intact."
        )
        return

    render_app(runtime)


if __name__ == "__main__":
    main()
