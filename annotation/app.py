"""Local Streamlit annotation workspace for MMCultureQA English MENA v0.2 two-pass protocol."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sqlite3
import sys
from dataclasses import dataclass
from inspect import signature
from pathlib import Path
from typing import Any, Callable, Mapping, MutableMapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from PIL import Image, ImageOps
import streamlit as st

from annotation.guide import render_country_lookup, render_guide_overview, render_label_lookup, render_question
from annotation.store import (
    ActiveTimeTracker,
    AnnotationStore,
    AnnotationStoreError,
    AuditGateError,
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
    ProtocolFreeze,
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
_UI_BATCH_ORDER: tuple[str, ...] = ("audit", "pilot_round_1", "pilot_round_2")
_AUDIT_QUEUES = {"Hiển": slice(0, 120), "Phát": slice(120, None)}
_BATCH_DISPLAY_LABELS = {
    "audit": "Human Audit · Train + Dev",
    "pilot_round_1": "Pilot vòng 1 · Train (tùy chọn)",
    "pilot_round_2": "Pilot vòng 2 · Train (tùy chọn)",
}
_WORKSPACE_LABELS = {
    "Annotation": "Gán nhãn thủ công",
    "Guide": "Hướng dẫn",
    "API Cost Pilot": "API Cost Pilot · Ước tính chi phí",
    "Qwen Reasoning Pilot": "Qwen Reasoning Pilot · Mock",
}
_VI_TAXONOMY_LABELS = {
    "food_beverage": "Ẩm thực và đồ uống", "clothing": "Trang phục",
    "architecture": "Kiến trúc", "religion_rituals": "Tôn giáo và nghi lễ",
    "arts_crafts": "Nghệ thuật và thủ công", "everyday_life": "Đời sống",
    "other_or_unknown": "Khác hoặc chưa xác định",
    "dish_beverage": "Món ăn hoặc đồ uống", "ingredients_preparation": "Nguyên liệu và chế biến",
    "utensils_serving": "Dụng cụ và cách phục vụ", "garments_headwear": "Quần áo và đồ đội đầu",
    "jewelry_accessories": "Trang sức và phụ kiện", "building_landmark": "Công trình và địa danh",
    "features_materials": "Chi tiết và vật liệu", "urban_infrastructure": "Hạ tầng đô thị",
    "ritual_festival": "Nghi lễ và lễ hội", "sacred_objects_symbols": "Vật phẩm và biểu tượng thiêng",
    "fine_art_heritage": "Mỹ thuật và di sản", "crafts_materials": "Kỹ nghệ và vật liệu",
    "performance": "Nghệ thuật biểu diễn", "transport_commerce": "Giao thông và thương mại",
    "sports_public_events": "Thể thao và sự kiện công cộng", "daily_life_landscape": "Sinh hoạt và cảnh quan",
    "out_of_scope": "Ngoài phạm vi", "unknown": "Chưa xác định",
    "identification": "Nhận diện", "description": "Mô tả", "location": "Vị trí hoặc xuất xứ",
    "explanation": "Giải thích", "comparison": "So sánh", "other": "Khác",
    "visual_perception": "Quan sát ảnh", "entity_recognition": "Nhận diện thực thể",
    "cultural_historical_geographical_knowledge": "Kiến thức văn hóa, lịch sử, địa lý",
    "reasoning": "Suy luận", "direct_visual": "Dấu hiệu trực tiếp trong ảnh",
    "readable_text": "Chữ đọc được", "question_provided": "Thông tin trong câu hỏi",
    "external_knowledge": "Kiến thức bên ngoài", "insufficient_or_conflicting": "Thiếu hoặc mâu thuẫn",
    "question": "Câu hỏi", "diagnostic_visual": "Dấu hiệu hình ảnh đủ đặc trưng",
    "named_entity": "Thực thể có tên", "none": "Không có",
    "photo": "Ảnh chụp", "archival_image": "Ảnh tư liệu", "document_or_graphic": "Tài liệu hoặc đồ họa",
    "composite": "Ảnh ghép", "small_or_unreadable_text": "Chữ nhỏ hoặc khó đọc",
    "watermark": "Watermark", "low_quality": "Chất lượng thấp",
    "name": "Tên", "list": "Danh sách", "attribute": "Thuộc tính", "number": "Số lượng", "mixed": "Kết hợp",
    "answerable": "Trả lời được", "partially_answerable": "Trả lời được một phần",
    "requires_external_knowledge": "Cần kiến thức bên ngoài", "unanswerable": "Không trả lời được",
    "none_observed": "Chưa thấy dấu hiệu bất định", "hedged_or_ambiguous": "Dè dặt hoặc mơ hồ",
    "unsupported_detail": "Chi tiết thiếu căn cứ", "conflicting": "Mâu thuẫn",
    "missing_or_unusable": "Thiếu hoặc không dùng được",
    "grounded": "Có căn cứ", "external_needed": "Cần đối chiếu bên ngoài", "unsupported": "Thiếu căn cứ",
}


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


def _format_code(labels: Mapping[str, str], code: str | None, placeholder: str = "— Chọn —") -> str:
    if code is None:
        return placeholder
    return f"{_VI_TAXONOMY_LABELS.get(code, labels.get(code, code))} ({code})"


def _format_domain(domains: Mapping[str, Mapping[str, Any]], code: str | None) -> str:
    if code is None:
        return "— Chọn lĩnh vực —"
    return _format_code({code: domains[code]["label"]}, code)


def _sample_status_tag(status_pair: Mapping[str, str | None]) -> str:
    a_st = status_pair.get("A")
    b_st = status_pair.get("B")
    if a_st == "completed" and b_st == "completed":
        return "Hoàn tất"
    if a_st == "completed" and b_st == "draft":
        return "Bản nháp Pass B"
    if a_st == "completed":
        return "Pass A đã khóa"
    if a_st == "draft":
        return "Bản nháp Pass A"
    return "Chưa bắt đầu"


def _queue_slice(batch: str, assignee: str) -> slice:
    return _AUDIT_QUEUES[assignee] if batch == "audit" else slice(None)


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
        state["active_batch"] = "audit"

    batch = state["active_batch"]
    audit_items = runtime.manifest.by_batch["audit"]
    if "audit_assignee" not in state:
        current_id = state.get("active_sample_id")
        state["audit_assignee"] = next(
            (name for name, span in _AUDIT_QUEUES.items()
             if any(item.sample_id == current_id for item in audit_items[span])),
            "Hiển",
        )
    if not audit_items[_AUDIT_QUEUES[state["audit_assignee"]]]:
        state["audit_assignee"] = "Hiển"

    queue_slice = _queue_slice(batch, state["audit_assignee"])
    batch_items = runtime.manifest.by_batch[batch][queue_slice]
    valid_ids = {item.sample_id for item in batch_items}
    if state.get("active_sample_id") not in valid_ids:
        state["active_sample_id"] = runtime.store.find_resume_sample_id(batch, queue_slice=queue_slice)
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
        st.error(f"Không tải được ảnh ({exc})")
        return

    w, h = img.size
    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([2.2, 1.3, 1.3, 1.3])
    with ctrl1:
        mode = st.radio(
            "Chế độ xem ảnh",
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
            pan_x = st.slider("Dịch ngang (%)", min_value=0, max_value=100, value=50, key=f"img_pan_x__{sample_id}")
        with ctrl4:
            pan_y = st.slider("Dịch dọc (%)", min_value=0, max_value=100, value=50, key=f"img_pan_y__{sample_id}")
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
            if st.button("Tải bản mới nhất từ SQLite", key=f"err_reload__{sample_id}__{pass_name}"):
                _load_sample_state_from_db(runtime, state, sample_id)
                st.rerun()
        with c2:
            if st.button("Thử lưu chỉnh sửa lên phiên bản mới nhất", key=f"err_force__{sample_id}__{pass_name}"):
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
            if st.button("Thử lưu lại", key=f"err_retry__{sample_id}__{pass_name}"):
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
            if st.button("Bỏ chỉnh sửa chưa lưu và tải lại", key=f"err_discard__{sample_id}__{pass_name}"):
                _load_sample_state_from_db(runtime, state, sample_id)
                st.rerun()


def _country_review_controls(
    draft: Mapping[str, Any], country: Mapping[str, Any], key: str
) -> tuple[dict[str, Any] | None, bool, bool]:
    """Collect optional draft-only clues and explicit defer/resolve actions."""
    review = draft.get("country_review") or {}
    pending = review.get("pending", False)
    if pending:
        st.info("Đang chờ xác minh quốc gia. Chọn nguồn ở trên và xác nhận khi đã xử lý xong.")
    elif not st.checkbox(
        "Có manh mối nhưng chưa nhận diện được",
        value=bool(review),
        key=f"review_open__{key}",
    ):
        return None, False, False

    if not pending:
        st.caption("Đánh dấu để quay lại sau. Bỏ chọn nếu bạn đã xác định được cách gán.")
    clues = st.multiselect(
        "Loại manh mối",
        ["Quốc kỳ", "Chữ viết", "Địa danh", "Công trình", "Thương hiệu", "Khác"],
        default=review.get("clues", []),
        key=f"review_clues__{key}",
    )
    note = st.text_area(
        "Điều bạn quan sát được",
        value=review.get("note", ""),
        placeholder="Ví dụ: Cờ có hai màu đỏ và trắng, đường phân cách hình răng cưa.",
        key=f"review_note__{key}",
    )
    defer = st.button(
        "Đánh dấu cần xác minh và chuyển câu tiếp theo" if not pending else "Giữ trong danh sách và chuyển câu",
        key=f"review_defer__{key}",
    )
    if defer and not (clues and note.strip()):
        st.error("Chọn ít nhất một loại manh mối và ghi điều bạn quan sát được.")
        defer = False
    if pending and st.button("Đã xử lý xác minh", key=f"review_resolve__{key}"):
        if country["source"] == "none" or all(str(value or "").strip() for value in country.values()):
            return None, False, True
        st.error("Chọn nguồn và điền đủ thông tin quốc gia. Chọn none nếu không đủ căn cứ.")
    return {"clues": clues, "note": note, "pending": pending or defer}, defer, False


def _render_pass_a_workspace(
    runtime: AppRuntime,
    state: MutableMapping[str, Any],
    item: QueueItem,
    nav_callback: Callable[[str | None, Mapping[str, Any]], None],
    pending_nav_target: dict[str, Any],
    queue_slice: slice,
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

    st.subheader("Pass A — Gán nhãn từ ảnh và câu hỏi (blind)")
    st.caption("Pass A chỉ dùng ảnh và câu hỏi. Đáp án tham chiếu, dự đoán model và tầng lấy mẫu đều được ẩn.")

    _render_image_viewer(pass_a_input["image_path"], sample_id)

    render_question(pass_a_input["question"], item.batch)
    render_label_lookup("A", _VI_TAXONOMY_LABELS, context="manual")

    draft = copy.deepcopy(state["pass_a_draft"])
    form_col, guide_col = st.columns([1.35, 1.0])

    with form_col:
        st.markdown("### Biểu mẫu Pass A")

        domain_opts = [None, *list(domains.keys())]
        cur_domain = draft.get("domain") if draft.get("domain") in domains else None
        domain = st.selectbox(
            "Domain · Lĩnh vực *",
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
                "Subcategory · Nhóm con *",
                options=sub_opts,
                index=sub_opts.index(cur_sub),
                format_func=lambda c: _format_code(sub_map, c, "— Chọn nhóm con —"),
                key=f"a_sub__{sample_id}__{gen}__{domain}",
            )
        else:
            st.selectbox(
                "Subcategory · Nhóm con *",
                options=[None],
                index=0,
                format_func=lambda _: "Chọn lĩnh vực trước",
                disabled=True,
                key=f"a_sub_disabled__{sample_id}__{gen}",
            )
            subcategory = None

        intent_opts = [None, *list(intents.keys())]
        cur_ip = draft.get("intent_primary") if draft.get("intent_primary") in intents else None
        intent_primary = st.selectbox(
            "Intent chính *",
            options=intent_opts,
            index=intent_opts.index(cur_ip),
            format_func=lambda c: _format_code(intents, c, "— Chọn intent chính —"),
            key=f"a_intent_primary__{sample_id}__{gen}",
        )

        compound_opts = [None, False, True]
        cur_comp = draft.get("compound") if draft.get("compound") in {False, True} else None
        compound = st.selectbox(
            "Câu hỏi ghép (nhiều yêu cầu độc lập)? *",
            options=compound_opts,
            index=compound_opts.index(cur_comp),
            format_func=lambda v: (
                "— Chọn —"
                if v is None
                else ("Có — nhiều yêu cầu độc lập" if v else "Không — một yêu cầu")
            ),
            key=f"a_compound__{sample_id}__{gen}",
        )

        if compound is True:
            sec_opts = [None, *[c for c in intents if c != intent_primary]]
            cur_sec = draft.get("intent_secondary") if draft.get("intent_secondary") in sec_opts else None
            intent_secondary = st.selectbox(
                "Intent phụ (intent khác đầu tiên tiếp theo, hoặc không có)",
                options=sec_opts,
                index=sec_opts.index(cur_sec),
                format_func=lambda c: _format_code(intents, c, "Không có (lặp cùng intent)"),
                key=f"a_intent_secondary__{sample_id}__{gen}__{intent_primary}",
            )
        else:
            st.selectbox(
                "Intent phụ",
                options=[None],
                index=0,
                format_func=lambda _: "Chỉ áp dụng cho câu hỏi ghép",
                disabled=True,
                key=f"a_intent_sec_disabled__{sample_id}__{gen}",
            )
            intent_secondary = None

        selected_skills = st.multiselect(
            "Kỹ năng cần thiết (có thể để trống nếu chưa xác định)",
            options=list(skills.keys()),
            default=[s for s in (draft.get("skills") or []) if s in skills],
            format_func=lambda c: _format_code(skills, c),
            key=f"a_skills__{sample_id}__{gen}",
        )

        selected_evidence = st.multiselect(
            "Evidence quan sát được hoặc cần đối chiếu * (ít nhất một)",
            options=list(evidence_labels.keys()),
            default=[e for e in (draft.get("evidence") or []) if e in evidence_labels],
            format_func=lambda c: _format_code(evidence_labels, c),
            key=f"a_evidence__{sample_id}__{gen}",
        )

        evidence_notes = st.text_area(
            "Ghi chú evidence * (dấu hiệu, chữ, chỗ thiếu hoặc tiền đề suy luận)",
            value=str(draft.get("evidence_notes") or ""),
            key=f"a_evidence_notes__{sample_id}__{gen}",
        )

        st.markdown("#### Quy thuộc quốc gia")
        if st.button("Tra cứu quốc gia", key=f"lookup_country__{sample_id}"):
            render_country_lookup()
        raw_country = draft.get("country") or {}
        csrc_opts = [None, *list(country_sources.keys())]
        cur_csrc = raw_country.get("source") if raw_country.get("source") in country_sources else None
        country_source = st.selectbox(
            "Nguồn quy thuộc quốc gia *",
            options=csrc_opts,
            index=csrc_opts.index(cur_csrc),
            format_func=lambda c: _format_code(country_sources, c, "— Chọn nguồn quy thuộc —"),
            key=f"a_country_source__{sample_id}__{gen}",
        )

        if country_source not in (None, "none"):
            country_name = st.text_input(
                "Tên quốc gia (tiếng Anh) *",
                value=str(raw_country.get("name") or ""),
                key=f"a_country_name__{sample_id}__{gen}",
            )
            country_attr = st.text_input(
                "Đối tượng được quy thuộc *",
                value=str(raw_country.get("attributed_to") or ""),
                key=f"a_country_attr__{sample_id}__{gen}",
            )
            country_basis = st.text_area(
                "Căn cứ quy thuộc *",
                value=str(raw_country.get("basis") or ""),
                key=f"a_country_basis__{sample_id}__{gen}",
            )
        else:
            country_name = None
            country_attr = None
            country_basis = None
            if country_source == "none":
                st.caption("Thiếu căn cứ quy thuộc quốc gia. Các trường name, attributed_to và basis được lưu là null.")

        country = {
            "name": country_name,
            "attributed_to": country_attr,
            "source": country_source,
            "basis": country_basis,
        }
        review, defer, resolved = _country_review_controls(draft, country, f"{sample_id}__{gen}")

        st.markdown("#### Thuộc tính ảnh")
        raw_img = draft.get("image_attributes") or {}
        itype_opts = [None, *list(image_types.keys())]
        cur_itype = raw_img.get("type") if raw_img.get("type") in image_types else None
        image_type = st.selectbox(
            "Loại ảnh *",
            options=itype_opts,
            index=itype_opts.index(cur_itype),
            format_func=lambda c: _format_code(image_types, c, "— Chọn loại ảnh —"),
            key=f"a_img_type__{sample_id}__{gen}",
        )

        sc_mode_opts = [None, "count", "null"]
        cur_sc_mode = raw_img.get("subject_count_mode") if raw_img.get("subject_count_mode") in {"count", "null"} else None
        sc_mode = st.selectbox(
            "Số chủ thể trọng tâm *",
            options=sc_mode_opts,
            index=sc_mode_opts.index(cur_sc_mode),
            format_func=lambda v: (
                "— Chọn —"
                if v is None
                else ("Đếm chính xác (từ 0)" if v == "count" else "Không xác định hoặc không đếm được (null)")
            ),
            key=f"a_sc_mode__{sample_id}__{gen}",
        )

        if sc_mode == "count":
            cur_sc_val = raw_img.get("subject_count")
            init_sc = int(cur_sc_val) if isinstance(cur_sc_val, int) and not isinstance(cur_sc_val, bool) else None
            subject_count = st.number_input(
                "Số lượng chính xác *",
                min_value=0,
                step=1,
                value=init_sc,
                key=f"a_sc_val__{sample_id}__{gen}",
            )
        else:
            subject_count = None

        selected_flags = st.multiselect(
            "Cờ chất lượng hoặc nội dung ảnh (tùy chọn)",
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
            "country": country,
            "image_attributes": {
                "type": image_type,
                "subject_count_mode": sc_mode,
                "subject_count": subject_count,
                "flags": list(selected_flags),
            },
        }
        if review is not None:
            updated_draft["country_review"] = review
        state["pass_a_draft"] = updated_draft

        # Auto-save editable draft on committed widget changes when no unresolved write error exists.
        if state.get("write_error") is None:
            _attempt_save_draft(
                runtime,
                state,
                sample_id=sample_id,
                pass_name="A",
                draft=updated_draft,
                force_save=defer,
            )
            if state.get("write_error") is None:
                if resolved:
                    st.rerun()
                if defer:
                    pending_nav_target["sample_id"] = runtime.store.find_resume_sample_id(
                        item.batch, after=sample_id, queue_slice=queue_slice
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
            if st.button("Lưu nháp Pass A", key=f"a_save_btn__{sample_id}__{gen}"):
                if _attempt_save_draft(
                    runtime,
                    state,
                    sample_id=sample_id,
                    pass_name="A",
                    draft=updated_draft,
                    force_save=True,
                ):
                    st.success("Đã lưu nháp Pass A.")
        with b2:
            if st.button(
                "Khóa Pass A và mở đáp án (Pass B)",
                type="primary",
                disabled=review is not None,
                key=f"a_lock_btn__{sample_id}__{gen}",
            ):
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
                        st.error("Cần sửa các lỗi schema trước khi khóa Pass A.")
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
        st.markdown("### Trích codebook · Pass A (blind)")
        for idx, (heading, body) in enumerate(get_pass_a_codebook_sections(runtime.protocol.codebook_markdown)):
            with st.expander(heading, expanded=(idx == 1)):
                st.markdown(body)
        with st.expander("Ví dụ giả lập Pass A (blind)", expanded=False):
            st.caption("Ví dụ giả lập về nhận diện món ăn từ annotation/README.md.")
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

    st.subheader("Pass B — Claim tham chiếu và khả năng trả lời")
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

    render_question(pass_b_input["question"], item.batch)

    st.markdown("**Đáp án tham chiếu (nguyên văn, chỉ Pass B)**")
    ref_text = pass_b_input["reference_answer"]
    if ref_text == "":
        st.text("<đáp án tham chiếu trống>")
    else:
        st.text(ref_text)

    render_label_lookup("B", _VI_TAXONOMY_LABELS, context="b_manual")

    draft = copy.deepcopy(state["pass_b_draft"])
    form_col, guide_col = st.columns([1.35, 1.0])

    with form_col:
        st.markdown("### Biểu mẫu Pass B")

        unc_opts = [None, *list(uncertainty_labels.keys())]
        cur_unc = draft.get("reference_uncertainty") if draft.get("reference_uncertainty") in uncertainty_labels else None
        reference_uncertainty = st.selectbox(
            "Mức bất định của đáp án tham chiếu *",
            options=unc_opts,
            index=unc_opts.index(cur_unc),
            format_func=lambda c: _format_code(uncertainty_labels, c, "— Chọn mức bất định —"),
            disabled=is_completed_b,
            key=f"b_ref_unc__{sample_id}__{gen}",
        )

        if reference_uncertainty == "missing_or_unusable":
            st.info(
                "Null-path active (`missing_or_unusable`): Answer type is locked to `unknown` "
                "and Required claims may be empty."
            )
            st.selectbox(
                "Loại câu trả lời *",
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
                "Loại câu trả lời *",
                options=atype_opts,
                index=atype_opts.index(cur_atype),
                format_func=lambda c: _format_code(answer_types, c, "— Chọn loại câu trả lời —"),
                disabled=is_completed_b,
                key=f"b_ans_type__{sample_id}__{gen}",
            )

        st.markdown("#### Claim bắt buộc")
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
                    if not is_completed_b and st.button("Xóa", key=f"b_claim_rm__{sample_id}__{gen}__{rid}"):
                        remove_claim_id = rid

                c_text = st.text_input(
                    "Nội dung claim *",
                    value=str(claim_row.get("claim") or ""),
                    disabled=is_completed_b,
                    key=f"b_claim_text__{sample_id}__{gen}__{rid}",
                )
                c_ev = st.multiselect(
                    "Evidence của claim * (ít nhất một)",
                    options=list(evidence_labels.keys()),
                    default=[e for e in (claim_row.get("evidence") or []) if e in evidence_labels],
                    format_func=lambda c: _format_code(evidence_labels, c),
                    disabled=is_completed_b,
                    key=f"b_claim_ev__{sample_id}__{gen}__{rid}",
                )
                sup_opts = [None, *list(support_labels.keys())]
                cur_sup = claim_row.get("support") if claim_row.get("support") in support_labels else None
                c_sup = st.selectbox(
                    "Mức evidence hỗ trợ claim *",
                    options=sup_opts,
                    index=sup_opts.index(cur_sup),
                    format_func=lambda c: _format_code(support_labels, c, "— Chọn mức hỗ trợ —"),
                    disabled=is_completed_b,
                    key=f"b_claim_sup__{sample_id}__{gen}__{rid}",
                )
                c_notes = st.text_area(
                    "Ghi chú claim * (dấu hiệu, phần thiếu hoặc mâu thuẫn)",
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
            else st.button("+ Thêm claim bắt buộc", key=f"b_claim_add__{sample_id}__{gen}")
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

        st.markdown("#### Chi tiết tham chiếu bổ sung (tùy chọn)")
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
                if not is_completed_b and st.button("Xóa", key=f"b_extra_rm__{sample_id}__{gen}__{erid}"):
                    remove_extra_id = erid
            updated_extras.append({"row_id": erid, "text": etext})

        if remove_extra_id is not None:
            updated_extras = [e for e in updated_extras if e["row_id"] != remove_extra_id]

        add_extra_clicked = (
            False
            if is_completed_b
            else st.button("+ Thêm chi tiết bổ sung", key=f"b_extra_add__{sample_id}__{gen}")
        )
        if add_extra_clicked:
            updated_extras.append({"row_id": next_extra_id, "text": ""})
            next_extra_id += 1

        ans_opts = [None, *list(answerability_labels.keys())]
        cur_ans = draft.get("answerability") if draft.get("answerability") in answerability_labels else None
        answerability = st.selectbox(
            "Khả năng trả lời từ ảnh và câu hỏi *",
            options=ans_opts,
            index=ans_opts.index(cur_ans),
            format_func=lambda c: _format_code(answerability_labels, c, "— Chọn khả năng trả lời —"),
            disabled=is_completed_b,
            key=f"b_answerability__{sample_id}__{gen}",
        )

        disagreement_notes = st.text_area(
            "Ghi chú bất đồng (tùy chọn, để trống nếu null)",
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
            st.caption("Pass B đã hoàn tất và chỉ đọc.")
        else:
            b1, b2 = st.columns(2)
            with b1:
                if st.button("Lưu nháp Pass B", key=f"b_save_btn__{sample_id}__{gen}"):
                    if _attempt_save_draft(
                        runtime,
                        state,
                        sample_id=sample_id,
                        pass_name="B",
                        draft=updated_draft,
                        force_save=True,
                    ):
                        st.success("Đã lưu nháp Pass B.")
            with b2:
                if st.button("Hoàn tất Pass B", type="primary", key=f"b_complete_btn__{sample_id}__{gen}"):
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
                            st.error("Cần sửa các lỗi schema trước khi hoàn tất Pass B.")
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
                                st.success("Đã lưu Pass B hoàn tất.")
                                st.rerun()

    with guide_col:
        st.markdown("### Trích codebook · Pass B")
        for idx, (heading, body) in enumerate(get_pass_b_codebook_sections(runtime.protocol.codebook_markdown)):
            with st.expander(heading, expanded=(idx == 0)):
                st.markdown(body)
        with st.expander("Ví dụ giả lập Pass B", expanded=False):
            st.caption("Ví dụ giả lập Pass B tương ứng từ annotation/README.md.")
            st.code(json.dumps(SYNTHETIC_PASS_B_EXAMPLE, indent=2), language="json")

    nav_callback("B" if not is_completed_b else None, updated_draft)


def _render_feedback_panel(runtime: AppRuntime, sample_id: str, pass_context: str) -> None:
    """Render independent per-sample pilot calibration feedback & history."""
    with st.expander("Góp ý hiệu chỉnh và lịch sử mẫu (lưu riêng với JSONL)", expanded=False):
        entries = runtime.store.list_feedback(sample_id)
        if entries:
            for entry in entries:
                st.caption(
                    f"#{entry.feedback_id} · {entry.created_at} · pass={entry.pass_context} · "
                    f"protocol={entry.protocol_fingerprint[:12]}"
                )
                st.text(entry.note)
        else:
            st.caption("Mẫu này chưa có góp ý.")

        fb_gen = int(st.session_state.get("fb_gen", 0))
        note_key = f"fb_note__{sample_id}__{fb_gen}"
        new_note = st.text_area("Góp ý hoặc ghi ca khó trong codebook", key=note_key)
        if st.button("Lưu góp ý", key=f"fb_save__{sample_id}"):
            if not str(new_note or "").strip():
                st.warning("Nhập nội dung góp ý trước khi lưu.")
            else:
                runtime.store.add_feedback(sample_id, new_note, pass_context=pass_context)
                st.session_state["fb_gen"] = fb_gen + 1
                st.success("Đã lưu góp ý.")
                st.rerun()

        revs = runtime.store.list_revisions(sample_id)
        if revs:
            st.markdown("**Lịch sử chỉnh sửa nội dung**")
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

    st.subheader("Điều kiện mở Human Audit")
    st.caption(
        f"Human Audit có {audit_prog.total} mẫu đã chốt. "
        "Reviewer cần lưu xác nhận freeze protocol trước khi mở hàng đợi Human Audit. "
        "Hai vòng pilot Train là tùy chọn; số cặp pilot hoàn tất thực tế sẽ được ghi nhận khi freeze."
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Pilot vòng 1 (tùy chọn)", f"{p1.completed_pairs}/{p1.total}")
    c2.metric("Pilot vòng 2 (tùy chọn)", f"{p2.completed_pairs}/{p2.total}")
    c3.metric("Trạng thái freeze", "Đã freeze" if freeze is not None else "Chưa freeze")

    for reason in reasons:
        reason = {
            "Explicit reviewer protocol freeze has not been persisted.": "Reviewer chưa lưu xác nhận freeze protocol.",
            "Frozen manifest fingerprint does not match active manifest.": "Dấu vân tay manifest đã freeze khác manifest đang dùng.",
            "Frozen protocol fingerprint does not match active protocol snapshot.": "Dấu vân tay protocol đã freeze khác phiên bản đang dùng.",
            "On-disk protocol files differ from the frozen protocol snapshot.": "Tệp protocol trên đĩa khác phiên bản đã freeze.",
        }.get(reason, reason)
        st.warning(reason)

    if not unlocked and freeze is None and not runtime.store.disk_protocol_differs:
        st.markdown("### Reviewer xác nhận freeze protocol")
        st.caption(
            f"Gắn freeze với taxonomy v{runtime.protocol.taxonomy_version} ({runtime.protocol.taxonomy_status}), "
            f"protocol `{runtime.protocol.protocol_fingerprint[:12]}`, "
            f"manifest `{runtime.manifest.manifest_fingerprint[:12]}`. "
            f"Số cặp pilot ghi nhận: vòng 1 = {p1.completed_pairs}/{p1.total}, "
            f"vòng 2 = {p2.completed_pairs}/{p2.total}."
        )
        reviewer_note = st.text_area(
            "Ghi chú freeze của reviewer (bắt buộc)",
            placeholder="Ghi rõ lý do freeze protocol và phạm vi hiệu chỉnh (nếu có) trước khi mở Human Audit.",
            key="freeze_reviewer_note",
        )
        confirmed = st.checkbox(
            "Tôi xác nhận freeze phiên bản protocol này để mở Human Audit (ghi nhận đúng số cặp pilot hiện tại).",
            key="freeze_confirm_check",
        )
        if st.button("Lưu freeze protocol và mở Human Audit", type="primary", key="freeze_submit_btn"):
            if not confirmed:
                st.error("Đánh dấu xác nhận trước khi freeze.")
            else:
                try:
                    runtime.store.freeze_protocol(reviewer_note)
                except AuditGateError as exc:
                    st.error(str(exc))
                else:
                    st.success("Đã lưu freeze protocol và mở Human Audit.")
                    st.rerun()


def _render_export_panel(runtime: AppRuntime, state: MutableMapping[str, Any], *, allow_in_pass_a: bool) -> None:
    """Render single-snapshot paired export controls (kept out of Pass A session state unless requested)."""
    with st.expander("Xuất các cặp hoàn tất từ một snapshot SQLite", expanded=False):
        if not allow_in_pass_a:
            st.caption(
                "To keep Pass A session state strictly blind, paired export downloads are disabled "
                "while actively editing a Pass A item. Switch to a Pass B/completed item or use the "
                "store API to export."
            )
            return

        batch_choice = st.selectbox(
            "Lọc theo đợt",
            options=[None, *_UI_BATCH_ORDER],
            format_func=lambda b: "Tất cả các đợt" if b is None else _BATCH_DISPLAY_LABELS[b],
            key="export_batch_filter",
        )
        if st.button("Chuẩn bị tệp xuất", key="prepare_export_btn"):
            try:
                bundle = runtime.store.export_completed_pairs(batch=batch_choice)
            except (AnnotationStoreError, sqlite3.Error, OSError) as exc:
                st.error(f"Xuất tệp thất bại ({exc})")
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
                    "Tải ZIP chứa hai pass",
                    data=bundle.zip_bytes,
                    file_name="mmcqa_annotation_paired_export.zip",
                    mime="application/zip",
                    key="dl_export_zip",
                )
            with d2:
                st.download_button(
                    "Tải pass_a.jsonl",
                    data=bundle.pass_a_jsonl.encode("utf-8"),
                    file_name="pass_a.jsonl",
                    mime="application/x-ndjson",
                    key="dl_export_a",
                )
            with d3:
                st.download_button(
                    "Tải pass_b.jsonl",
                    data=bundle.pass_b_jsonl.encode("utf-8"),
                    file_name="pass_b.jsonl",
                    mime="application/x-ndjson",
                    key="dl_export_b",
                )
            if st.button("Lưu kết quả vào thư mục xuất", key="write_export_disk_btn"):
                try:
                    written = write_export_bundle(bundle, runtime.config.export_dir)
                except (AnnotationStoreError, OSError) as exc:
                    st.error(f"Failed to write paired export to {runtime.config.export_dir}: {exc}")
                else:
                    st.success(f"Đã lưu tệp xuất tại {runtime.config.export_dir}")
                    for label, path in written.items():
                        st.text(f"{label}: {path}")


def render_app(runtime: AppRuntime) -> None:
    """Render the full MMCultureQA annotation workspace."""
    state = st.session_state
    _ensure_session_defaults(runtime, state)

    st.title("Gán nhãn MMCultureQA")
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
    audit_prog = p_all["audit"]
    p1, p2 = (p_all[batch] for batch in ("pilot_round_1", "pilot_round_2"))
    st.subheader("Tiến độ gán nhãn")
    audit_col, pilot_col, freeze_col = st.columns(3)
    audit_col.metric("Human Audit", f"{audit_prog.completed_pairs}/{audit_prog.total}")
    pilot_col.metric(
        "Pilot Train (tùy chọn)",
        f"{p1.completed_pairs + p2.completed_pairs}/{p1.total + p2.total}",
    )
    freeze_col.metric("Freeze protocol", "Đã freeze" if freeze is not None else "Chưa freeze")
    st.caption(
        "Mặc định mở Human Audit. Reviewer cần lưu xác nhận freeze protocol trước khi gán nhãn Human Audit. "
        "Hai vòng pilot Train là tùy chọn và không bắt buộc hoàn tất trước khi freeze."
    )

    def _batch_label(b: str) -> str:
        prog = p_all[b]
        suffix = ""
        if b == "audit" and not audit_unlocked:
            suffix = " [ĐANG KHÓA]"
        return f"{_BATCH_DISPLAY_LABELS[b]} ({prog.completed_pairs}/{prog.total}){suffix}"

    selected_batch = st.selectbox(
        "Đợt gán nhãn",
        options=list(_UI_BATCH_ORDER),
        index=list(_UI_BATCH_ORDER).index(state["active_batch"]),
        format_func=_batch_label,
        key=f"batch_selector__{state['active_batch']}__{state['batch_nav_gen']}",
    )

    active_batch = state["active_batch"]
    assignee = state["audit_assignee"]
    if active_batch == "audit" and not audit_unlocked:
        scrub_pass_b_session_state(state)
        _render_queue_progress(runtime.store.list_batch_statuses(active_batch))
        _render_audit_gate_panel(runtime)
        if selected_batch != active_batch:
            state["active_batch"] = selected_batch
            state["active_sample_id"] = runtime.store.find_resume_sample_id(selected_batch)
            state["loaded_sample_id"] = None
            state["loaded_pass"] = None
            st.rerun()
        _render_export_panel(runtime, state, allow_in_pass_a=True)
        return

    audit_items = runtime.manifest.by_batch["audit"]
    if active_batch == "audit" and audit_items[_AUDIT_QUEUES["Phát"]]:
        names = tuple(_AUDIT_QUEUES)
        picker_key = "audit_assignee_picker"
        if state.pop("reset_audit_picker", False):
            state[picker_key] = assignee
            st.warning("Xử lý lỗi lưu ở dưới trước khi đổi tab.")
        elif picker_key not in state:
            state[picker_key] = assignee

        # Earlier Streamlit versions provide static tabs without a selected value.
        if "on_change" in signature(st.tabs).parameters:
            panes = dict(zip(names, st.tabs(names, key=picker_key, on_change="rerun")))
            with panes[assignee]:
                _render_annotation_queue(runtime, state, selected_batch, state[picker_key], freeze)
        else:
            selected_assignee = st.radio("Người gán nhãn", names, index=None, horizontal=True, key=picker_key)
            _render_annotation_queue(runtime, state, selected_batch, selected_assignee or assignee, freeze)
    else:
        _render_annotation_queue(runtime, state, selected_batch, assignee, freeze)


def _render_queue_progress(statuses: Mapping[str, Mapping[str, str | None]]) -> None:
    completed = sum(pair["A"] == "completed" and pair["B"] == "completed" for pair in statuses.values())
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Cặp A+B hoàn tất", f"{completed}/{len(statuses)}")
    m2.metric("Pass A đã khóa", str(sum(pair["A"] == "completed" for pair in statuses.values())))
    m3.metric("Bản nháp Pass A", str(sum(pair["A"] == "draft" for pair in statuses.values())))
    m4.metric("Bản nháp Pass B", str(sum(pair["B"] == "draft" for pair in statuses.values())))
    st.progress(completed / len(statuses) if statuses else 0.0)


def _render_annotation_queue(
    runtime: AppRuntime,
    state: MutableMapping[str, Any],
    selected_batch: str,
    selected_assignee: str,
    freeze: ProtocolFreeze | None,
) -> None:
    active_batch = state["active_batch"]
    assignee = state["audit_assignee"]
    queue_slice = _queue_slice(active_batch, assignee)
    full_batch = runtime.manifest.by_batch[active_batch]
    batch_items = full_batch[queue_slice]
    sample_numbers = {item.sample_id: item.queue_index + 1 for item in batch_items}
    all_statuses = runtime.store.list_batch_statuses(active_batch)
    statuses = {sample_id: all_statuses[sample_id] for sample_id in sample_numbers}

    if active_batch == "audit" and runtime.manifest.by_batch["audit"][_AUDIT_QUEUES["Phát"]]:
        st.caption(f"{assignee} · Mẫu {batch_items[0].queue_index + 1}–{batch_items[-1].queue_index + 1}")

    _render_queue_progress(statuses)

    pending_nav_target: dict[str, Any] = {}
    if selected_batch != active_batch:
        pending_nav_target["switch_batch"] = selected_batch
    elif selected_assignee != assignee:
        pending_nav_target["switch_assignee"] = selected_assignee

    sample_ids = list(sample_numbers)
    cur_sid = state["active_sample_id"]
    cur_idx = sample_ids.index(cur_sid)
    item = batch_items[cur_idx]

    q1, q2, q3, q4 = st.columns([1, 1, 1.5, 3.5])
    with q1:
        prev_clicked = st.button("← Mẫu trước", disabled=(cur_idx == 0), key="nav_prev_btn")
    with q2:
        next_clicked = st.button("Mẫu sau →", disabled=(cur_idx >= len(sample_ids) - 1), key="nav_next_btn")
    with q3:
        resume_clicked = st.button("Tiếp tục mẫu chưa xong", key="nav_resume_btn")
    with q4:
        jump_sid = st.selectbox(
            "Hàng đợi mẫu",
            options=sample_ids,
            index=cur_idx,
            format_func=lambda sid: (
                f"#{sample_numbers[sid]}/{len(full_batch)} · {sid[:16]} · "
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
        pending_nav_target["sample_id"] = runtime.store.find_resume_sample_id(active_batch, queue_slice=queue_slice)
    elif jump_sid != cur_sid:
        pending_nav_target["sample_id"] = jump_sid

    reviews = {
        sid: review for sid, review in runtime.store.pending_country_reviews(active_batch).items()
        if sid in sample_numbers
    }
    if reviews:
        if all(sid in reviews or statuses[sid]["B"] == "completed" for sid in sample_ids):
            st.info("Các mẫu còn lại đều đang chờ xác minh quốc gia.")
        with st.expander(f"Cần xác minh quốc gia ({len(reviews)})"):
            for sid, number in sample_numbers.items():
                if sid not in reviews:
                    continue
                review = reviews[sid]
                if st.button(
                    f"Mở mẫu #{number} · {', '.join(review['clues'])}",
                    key=f"review_jump__{sid}",
                    disabled=sid == cur_sid,
                ):
                    pending_nav_target["sample_id"] = sid
                st.text(review["note"])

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
        f"{_BATCH_DISPLAY_LABELS[active_batch]} · "
        f"Mẫu {sample_numbers[cur_sid]}/{len(full_batch)} · "
        f"Pass {active_pass}"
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
                if "switch_assignee" in pending_nav_target:
                    state["reset_audit_picker"] = True
                    st.rerun()
                st.warning("Xử lý lỗi lưu ở trên trước khi rời mẫu này.")
                return

        if "switch_batch" in pending_nav_target or "switch_assignee" in pending_nav_target:
            new_batch = pending_nav_target.get("switch_batch", active_batch)
            new_assignee = pending_nav_target.get("switch_assignee", assignee)
            state["active_batch"] = new_batch
            state["audit_assignee"] = new_assignee
            state["active_sample_id"] = runtime.store.find_resume_sample_id(
                new_batch, queue_slice=_queue_slice(new_batch, new_assignee)
            )
        elif "sample_id" in pending_nav_target:
            state["active_sample_id"] = pending_nav_target["sample_id"]

        state["loaded_sample_id"] = None
        state["loaded_pass"] = None
        for key in _PASS_B_STATE_KEYS:
            state.pop(key, None)
        st.rerun()

    if active_pass == "A":
        _render_pass_a_workspace(runtime, state, item, _handle_navigation, pending_nav_target, queue_slice)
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
        if st.button("Adopt updated on-disk protocol (unfrozen workspace only)", key="adopt_disk_protocol_btn"):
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


def _render_guide() -> None:
    st.title("Hướng dẫn")
    render_guide_overview()
    st.header("Tra cứu nhãn v0.2")
    render_label_lookup("A", _VI_TAXONOMY_LABELS, context="guide")
    render_label_lookup("B", _VI_TAXONOMY_LABELS, context="guide")


def main(argv: Sequence[str] | None = None) -> None:
    """Streamlit script entry point."""
    st.set_page_config(page_title="Gán nhãn MMCultureQA v0.2", layout="centered")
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
        "Không gian làm việc", tuple(_WORKSPACE_LABELS), format_func=_WORKSPACE_LABELS.__getitem__, key="workspace_view"
    )
    if view == "Guide":
        if "time_tracker" in st.session_state:
            st.session_state["time_tracker"].reset()
        _render_guide()
        return
    if view == "Qwen Reasoning Pilot":
        from annotation.reasoning_pilot import render_mock_pilot

        if "time_tracker" in st.session_state:
            st.session_state["time_tracker"].reset()
        try:
            protocol = load_protocol_snapshot(config.taxonomy_dir, config.prompts_dir)
            render_mock_pilot(protocol)
        except (AnnotationStoreError, OSError, ValueError) as exc:
            st.error(f"Không mở được Qwen Reasoning Pilot ({exc})")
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
            st.error(f"Không mở được API Cost Pilot ({exc})")
        return

    allow_archive = bool(config.allow_archived_protocol or st.session_state.get("_force_archived_protocol", False))

    try:
        runtime = build_runtime(config, allow_archived_protocol=allow_archive)
    except ProtocolMismatchError as exc:
        _render_protocol_mismatch_recovery(config, exc)
        return
    except (ManifestIntegrityError, ManifestMismatchError, ProtocolIntegrityError, AnnotationStoreError) as exc:
        st.title("Gán nhãn MMCultureQA")
        st.error(f"Không mở được không gian gán nhãn ({exc})")
        st.info(
            "Verify `--manifest-dir`, `--data-dir`, and `--db-path`, and ensure the frozen manifests "
            "(pilot_round_1.jsonl, pilot_round_2.jsonl, audit.jsonl) are intact."
        )
        return

    render_app(runtime)


if __name__ == "__main__":
    main()
