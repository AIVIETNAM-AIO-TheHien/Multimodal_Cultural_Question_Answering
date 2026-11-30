"""Phase 2: Image integrity, visual quality metrics, exact/pHash deduplication, and QA-join EDA."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import hashlib
import io
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from scipy.fft import dctn

from .common import (
    LABELED_SPLITS,
    SEED,
    SPLIT_ORDER,
    build_provenance,
    comparison_figures_dir,
    comparison_tables_dir,
    compute_numeric_summary,
    load_all_splits,
    normalize_id,
    normalize_key,
    portable_relpath,
    safe_ratio,
    save_figure,
    split_figures_dir,
    split_tables_dir,
    to_json_safe,
    validate_safe_image_path,
    write_csv,
    write_json,
)

# Common grayscale scale for brightness, contrast, and blur proxy (Laplacian variance).
QUALITY_CONTAIN_SIZE: tuple[int, int] = (224, 224)

# 64-bit DCT pHash parameters.
PHASH_RESIZE_DIM: int = 32
PHASH_LOWFREQ_DIM: int = 8
PHASH_DEFAULT_MAX_HAMMING: int = 6

# Seven nonoverlapping bit blocks covering all 64 bits (6 x 9 bits + 1 x 10 bits = 64).
# By the pigeonhole principle, any two 64-bit hashes with Hamming distance <= 6 MUST
# match identically in at least one of these 7 disjoint blocks.
PHASH_BLOCK_SPECS: tuple[tuple[int, int], ...] = (
    (0, 0x1FF),   # bits 0..8   (9 bits)
    (9, 0x1FF),   # bits 9..17  (9 bits)
    (18, 0x1FF),  # bits 18..26 (9 bits)
    (27, 0x1FF),  # bits 27..35 (9 bits)
    (36, 0x1FF),  # bits 36..44 (9 bits)
    (45, 0x1FF),  # bits 45..53 (9 bits)
    (54, 0x3FF),  # bits 54..63 (10 bits)
)

EXIF_ORIENTATION_TAG: int = 274


def _to_grayscale(img: Image.Image) -> Image.Image:
    """Safely convert any decoded Pillow image to 8-bit grayscale ('L')."""
    if img.mode == "L":
        return img
    if img.mode in ("RGB", "BGR"):
        return img.convert("L")
    return img.convert("RGB").convert("L")


def compute_laplacian_variance(gray_arr: np.ndarray) -> float:
    """Compute discrete 4-neighbor Laplacian variance (ddof=0) on interior pixels."""
    if gray_arr.ndim != 2 or gray_arr.shape[0] < 3 or gray_arr.shape[1] < 3:
        return 0.0
    lap = (
        gray_arr[:-2, 1:-1]
        + gray_arr[2:, 1:-1]
        + gray_arr[1:-1, :-2]
        + gray_arr[1:-1, 2:]
        - 4.0 * gray_arr[1:-1, 1:-1]
    )
    return float(np.var(lap, ddof=0))


def compute_phash64(gray_img: Image.Image) -> int:
    """Compute a 64-bit DCT perceptual hash from an EXIF-oriented grayscale image.

    Specification:
    1. Resize grayscale image to 32x32 using LANCZOS resampling.
    2. Compute 2D Type-II orthonormal DCT (`scipy.fft.dctn(..., type=2, norm='ortho')`).
    3. Take top-left 8x8 low-frequency block; compute median of the 63 AC coefficients
       (excluding DC element `[0, 0]`).
    4. Pack the 64 comparison bits (`coeff > median`) in row-major order into an unsigned
       64-bit integer (first element at bit 63, last element at bit 0).
    """
    small = gray_img.resize((PHASH_RESIZE_DIM, PHASH_RESIZE_DIM), resample=Image.Resampling.LANCZOS)
    arr32 = np.asarray(small, dtype=np.float64)
    dct_2d = dctn(arr32, type=2, norm="ortho")
    low_freq = dct_2d[:PHASH_LOWFREQ_DIM, :PHASH_LOWFREQ_DIM].ravel()
    ac_median = float(np.median(low_freq[1:]))

    bits = low_freq > ac_median
    val = 0
    for b in bits:
        val = (val << 1) | (1 if b else 0)
    return int(val)


def hamming_distance64(hash_a: int, hash_b: int) -> int:
    """Return exact Hamming distance between two 64-bit integer hashes."""
    return int((hash_a ^ hash_b).bit_count())


def find_phash_near_duplicates(
    content_items: Sequence[tuple[str, int]],
    max_hamming: int = PHASH_DEFAULT_MAX_HAMMING,
) -> list[tuple[str, str, int]]:
    """Find all unique-content pairs `(sha_a, sha_b, dist)` with `dist <= max_hamming`.

    Input: sequence of `(sha256, phash_int)` tuples with distinct `sha256` values.
    Exact file duplicates (identical `sha256`) are skipped by construction.

    Uses exact pigeonhole search across 7 nonoverlapping bit blocks for `max_hamming <= 6`
    with full `(h1 ^ h2).bit_count()` verification and zero duplicate emissions.
    """
    if max_hamming < 0:
        raise ValueError(f"max_hamming must be >= 0, got {max_hamming}")

    # Deduplicate by sha256 deterministically
    by_sha: dict[str, int] = {}
    for sha, ph in content_items:
        if sha and sha not in by_sha:
            by_sha[sha] = int(ph) & 0xFFFFFFFFFFFFFFFF

    if len(by_sha) < 2:
        return []

    # Group distinct sha256 entries by identical pHash to avoid quadratic blowup on flat images
    phash_to_shas: dict[int, list[str]] = defaultdict(list)
    for sha in sorted(by_sha):
        phash_to_shas[by_sha[sha]].append(sha)

    results: list[tuple[str, str, int]] = []

    # 1. Distance-0 pairs: distinct sha256 files sharing identical pHash
    for ph, shas in phash_to_shas.items():
        if len(shas) > 1:
            for i in range(len(shas)):
                for j in range(i + 1, len(shas)):
                    results.append((shas[i], shas[j], 0))

    unique_phashes = sorted(phash_to_shas.keys())
    n_unique = len(unique_phashes)
    if n_unique < 2 or max_hamming == 0:
        results.sort(key=lambda t: (t[2], t[0], t[1]))
        return results

    if max_hamming <= 6:
        # Build 7 nonoverlapping block inverted indexes over unique pHash indices 0..n_unique-1
        buckets: list[dict[int, list[int]]] = [defaultdict(list) for _ in range(len(PHASH_BLOCK_SPECS))]
        for u_idx, hval in enumerate(unique_phashes):
            for b_idx, (shift, mask) in enumerate(PHASH_BLOCK_SPECS):
                buckets[b_idx][(hval >> shift) & mask].append(u_idx)

        for b_idx in range(len(PHASH_BLOCK_SPECS)):
            prev_blocks = PHASH_BLOCK_SPECS[:b_idx]
            for idx_list in buckets[b_idx].values():
                m = len(idx_list)
                if m < 2:
                    continue
                for i in range(m):
                    u_a = idx_list[i]
                    h_a = unique_phashes[u_a]
                    for j in range(i + 1, m):
                        u_b = idx_list[j]
                        xor_val = h_a ^ unique_phashes[u_b]
                        dist = xor_val.bit_count()
                        if dist > max_hamming:
                            continue
                        # Deduplicate without a large seen set: only emit at the first matching block
                        already_seen = False
                        for p_shift, p_mask in prev_blocks:
                            if ((xor_val >> p_shift) & p_mask) == 0:
                                already_seen = True
                                break
                        if already_seen:
                            continue
                        shas_a = phash_to_shas[h_a]
                        shas_b = phash_to_shas[unique_phashes[u_b]]
                        for sa in shas_a:
                            for sb in shas_b:
                                if sa < sb:
                                    results.append((sa, sb, dist))
                                else:
                                    results.append((sb, sa, dist))
    else:
        # Exact fallback for max_hamming > 6
        for u_a in range(n_unique):
            h_a = unique_phashes[u_a]
            shas_a = phash_to_shas[h_a]
            for u_b in range(u_a + 1, n_unique):
                h_b = unique_phashes[u_b]
                dist = (h_a ^ h_b).bit_count()
                if dist <= max_hamming:
                    for sa in shas_a:
                        for sb in phash_to_shas[h_b]:
                            if sa < sb:
                                results.append((sa, sb, dist))
                            else:
                                results.append((sb, sa, dist))

    results.sort(key=lambda t: (t[2], t[0], t[1]))
    return results


def inspect_single_image(rel_path: str, resolved_path: Path) -> dict[str, Any]:
    """Read, hash, fully decode (EXIF-oriented), and compute quality metrics + pHash once per path.

    Always computes SHA256 on raw file bytes if the file is readable, even when image
    decoding fails. Never modifies files on disk.
    """
    base: dict[str, Any] = {
        "image": rel_path,
        "sha256": "",
        "status": "unknown",
        "error_detail": "",
        "format": "",
        "mode": "",
        "orig_width": None,
        "orig_height": None,
        "exif_orientation": None,
        "display_width": None,
        "display_height": None,
        "display_min_dim": None,
        "display_max_dim": None,
        "display_aspect_ratio": None,
        "file_size_bytes": None,
        "brightness_mean": None,
        "contrast_std": None,
        "laplacian_var": None,
        "phash_int": None,
        "phash_hex": "",
    }

    if not resolved_path.exists():
        base["status"] = "missing"
        base["error_detail"] = "file does not exist"
        return base
    if not resolved_path.is_file():
        base["status"] = "not_a_file"
        base["error_detail"] = "path is not a regular file"
        return base

    try:
        raw_bytes = resolved_path.read_bytes()
    except OSError as exc:
        base["status"] = "io_error"
        base["error_detail"] = f"{type(exc).__name__}: {exc}"
        return base

    base["file_size_bytes"] = len(raw_bytes)
    base["sha256"] = hashlib.sha256(raw_bytes).hexdigest()

    if len(raw_bytes) == 0:
        base["status"] = "empty_file"
        base["error_detail"] = "file size is 0 bytes"
        return base

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            base["format"] = str(img.format or "")
            base["mode"] = str(img.mode or "")
            orig_w, orig_h = img.size
            base["orig_width"] = int(orig_w)
            base["orig_height"] = int(orig_h)

            exif_orient = 1
            try:
                exif = img.getexif()
                raw_orient = exif.get(EXIF_ORIENTATION_TAG, 1) if exif else 1
                exif_orient = int(raw_orient) if isinstance(raw_orient, (int, np.integer)) else 1
            except Exception:
                exif_orient = 1
            base["exif_orientation"] = exif_orient

            # Full pixel decode before and after EXIF orientation to catch truncated/corrupt streams.
            img.load()
            img_oriented = ImageOps.exif_transpose(img)
            img_oriented.load()

            disp_w, disp_h = img_oriented.size
            if disp_w <= 0 or disp_h <= 0:
                base["status"] = "invalid_dimensions"
                base["error_detail"] = f"non-positive display dimensions ({disp_w}, {disp_h})"
                return base

            base["display_width"] = int(disp_w)
            base["display_height"] = int(disp_h)
            base["display_min_dim"] = int(min(disp_w, disp_h))
            base["display_max_dim"] = int(max(disp_w, disp_h))
            base["display_aspect_ratio"] = float(disp_w) / float(disp_h)

            gray = _to_grayscale(img_oriented)

            # Common 224x224 contain/content grayscale scale (aspect-ratio preserving, no padding).
            gray_contained = ImageOps.contain(gray, QUALITY_CONTAIN_SIZE, method=Image.Resampling.BICUBIC)
            arr = np.asarray(gray_contained, dtype=np.float64)
            base["brightness_mean"] = float(np.mean(arr))
            base["contrast_std"] = float(np.std(arr, ddof=0))
            base["laplacian_var"] = compute_laplacian_variance(arr)

            ph_int = compute_phash64(gray)
            base["phash_int"] = ph_int
            base["phash_hex"] = f"{ph_int:016x}"
            base["status"] = "ok"
            base["error_detail"] = ""
            return base
    except Image.DecompressionBombError as exc:
        base["status"] = "decompression_bomb"
        base["error_detail"] = f"{type(exc).__name__}: {exc}"
        return base
    except UnidentifiedImageError as exc:
        base["status"] = "unidentified_image"
        base["error_detail"] = f"{type(exc).__name__}: {exc}"
        return base
    except (OSError, ValueError, SyntaxError) as exc:
        base["status"] = "corrupt_or_truncated"
        base["error_detail"] = f"{type(exc).__name__}: {exc}"
        return base
    except Exception as exc:  # pragma: no cover - safety net per file
        base["status"] = "decode_error"
        base["error_detail"] = f"{type(exc).__name__}: {exc}"
        return base


def _fit_train_quality_thresholds(train_ok_records: Sequence[Mapping[str, Any]]) -> dict[str, float | None]:
    """Fit frozen image quality quantile thresholds strictly on unique decoded train images."""
    if not train_ok_records:
        return {
            "low_resolution_min_dim_p05": None,
            "extreme_geometry_aspect_p01": None,
            "extreme_geometry_aspect_p99": None,
            "low_brightness_p05": None,
            "high_brightness_p95": None,
            "low_contrast_p05": None,
            "low_sharpness_laplacian_p05": None,
        }

    min_dims = np.asarray([r["display_min_dim"] for r in train_ok_records], dtype=np.float64)
    aspects = np.asarray([r["display_aspect_ratio"] for r in train_ok_records], dtype=np.float64)
    brights = np.asarray([r["brightness_mean"] for r in train_ok_records], dtype=np.float64)
    contrasts = np.asarray([r["contrast_std"] for r in train_ok_records], dtype=np.float64)
    sharpness = np.asarray([r["laplacian_var"] for r in train_ok_records], dtype=np.float64)

    return {
        "low_resolution_min_dim_p05": float(np.percentile(min_dims, 5)),
        "extreme_geometry_aspect_p01": float(np.percentile(aspects, 1)),
        "extreme_geometry_aspect_p99": float(np.percentile(aspects, 99)),
        "low_brightness_p05": float(np.percentile(brights, 5)),
        "high_brightness_p95": float(np.percentile(brights, 95)),
        "low_contrast_p05": float(np.percentile(contrasts, 5)),
        "low_sharpness_laplacian_p05": float(np.percentile(sharpness, 5)),
    }


def _evaluate_quality_flags(
    rec: Mapping[str, Any],
    thresholds: Mapping[str, float | None],
) -> dict[str, bool]:
    """Apply frozen train quantile thresholds to one image record."""
    if rec.get("status") != "ok":
        return {
            "flag_low_resolution": False,
            "flag_extreme_geometry": False,
            "flag_low_brightness": False,
            "flag_high_brightness": False,
            "flag_low_contrast": False,
            "flag_low_sharpness": False,
        }

    t_res = thresholds.get("low_resolution_min_dim_p05")
    t_ar_lo = thresholds.get("extreme_geometry_aspect_p01")
    t_ar_hi = thresholds.get("extreme_geometry_aspect_p99")
    t_b_lo = thresholds.get("low_brightness_p05")
    t_b_hi = thresholds.get("high_brightness_p95")
    t_c_lo = thresholds.get("low_contrast_p05")
    t_s_lo = thresholds.get("low_sharpness_laplacian_p05")

    return {
        "flag_low_resolution": bool(t_res is not None and rec["display_min_dim"] < t_res),
        "flag_extreme_geometry": bool(
            (t_ar_lo is not None and rec["display_aspect_ratio"] < t_ar_lo)
            or (t_ar_hi is not None and rec["display_aspect_ratio"] > t_ar_hi)
        ),
        "flag_low_brightness": bool(t_b_lo is not None and rec["brightness_mean"] < t_b_lo),
        "flag_high_brightness": bool(t_b_hi is not None and rec["brightness_mean"] > t_b_hi),
        "flag_low_contrast": bool(t_c_lo is not None and rec["contrast_std"] < t_c_lo),
        "flag_low_sharpness": bool(t_s_lo is not None and rec["laplacian_var"] < t_s_lo),
    }


def _load_thumbnail_rgb(resolved_path: Path, max_side: int = 256) -> np.ndarray | None:
    """Safely load an EXIF-oriented RGB thumbnail array for contact sheet rendering."""
    try:
        with Image.open(resolved_path) as img:
            img.load()
            img_oriented = ImageOps.exif_transpose(img).convert("RGB")
            img_oriented.thumbnail((max_side, max_side), resample=Image.Resampling.BICUBIC)
            return np.asarray(img_oriented)
    except Exception:
        return None


def _compute_hist_bins(series_list: Sequence[Sequence[float]], max_bins: int = 30) -> np.ndarray:
    combined = [float(v) for seq in series_list for v in seq if v is not None and math.isfinite(float(v))]
    if not combined:
        return np.array([0.0, 1.0])
    lo = float(np.percentile(combined, 0.5))
    hi = float(np.percentile(combined, 99.5))
    if lo >= hi:
        lo = min(combined)
        hi = max(combined)
    if lo == hi:
        return np.array([lo - 0.5, hi + 0.5])
    return np.linspace(lo, hi, max_bins + 1)


def _plot_geometry_and_size(
    split_ok_records: Mapping[str, list[dict[str, Any]]],
    thresholds: Mapping[str, float | None],
    output_root: Path,
) -> dict[str, Path]:
    """Chart 1: Display resolution, aspect ratio, and file size distributions across splits."""
    colors = {"train": "#1f77b4", "dev": "#ff7f0e", "devtest": "#2ca02c"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    min_dims = {s: [r["display_min_dim"] for r in split_ok_records[s]] for s in SPLIT_ORDER}
    max_dims = {s: [r["display_max_dim"] for r in split_ok_records[s]] for s in SPLIT_ORDER}
    aspects = {s: [r["display_aspect_ratio"] for r in split_ok_records[s]] for s in SPLIT_ORDER}
    sizes_kb = {s: [r["file_size_bytes"] / 1024.0 for r in split_ok_records[s]] for s in SPLIT_ORDER}

    panels = [
        (axes[0, 0], min_dims, "Display Min Dimension (px)", "Pixels", [thresholds.get("low_resolution_min_dim_p05")]),
        (axes[0, 1], max_dims, "Display Max Dimension (px)", "Pixels", []),
        (
            axes[1, 0],
            aspects,
            "Display Aspect Ratio (W / H)",
            "Width / Height",
            [thresholds.get("extreme_geometry_aspect_p01"), thresholds.get("extreme_geometry_aspect_p99")],
        ),
        (axes[1, 1], sizes_kb, "Image File Size (KB)", "Kilobytes", []),
    ]

    for ax, data_map, title, xlabel, vlines in panels:
        bins = _compute_hist_bins([data_map[s] for s in SPLIT_ORDER])
        for split in SPLIT_ORDER:
            arr = np.asarray(data_map[split], dtype=np.float64)
            arr = arr[np.isfinite(arr)]
            if arr.size > 0:
                ax.hist(arr, bins=bins, density=True, alpha=0.35, label=split, color=colors[split], edgecolor=colors[split], linewidth=0.8)
        for idx, vl in enumerate(vlines):
            if vl is not None and math.isfinite(vl):
                lbl = "Train Threshold" if idx == 0 else None
                ax.axvline(vl, color="#d62728", linestyle="--", linewidth=1.2, label=lbl)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

    fig.suptitle("Phase 2: Image Geometry and File Size Distributions (Unique Decoded Images)", fontsize=13)
    fig.tight_layout()
    return save_figure(fig, comparison_figures_dir(output_root) / "image_geometry_and_size_distributions")


def _plot_quality_metrics_and_flags(
    split_ok_records: Mapping[str, list[dict[str, Any]]],
    flag_rates_by_split: Mapping[str, Mapping[str, float | None]],
    thresholds: Mapping[str, float | None],
    output_root: Path,
) -> dict[str, Path]:
    """Chart 2: Brightness, contrast, blur proxy distributions and quality flag rates."""
    colors = {"train": "#1f77b4", "dev": "#ff7f0e", "devtest": "#2ca02c"}
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))

    brights = {s: [r["brightness_mean"] for r in split_ok_records[s]] for s in SPLIT_ORDER}
    contrasts = {s: [r["contrast_std"] for r in split_ok_records[s]] for s in SPLIT_ORDER}
    log_sharp = {s: [math.log10(max(r["laplacian_var"], 1e-6)) for r in split_ok_records[s]] for s in SPLIT_ORDER}

    t_sharp = thresholds.get("low_sharpness_laplacian_p05")
    t_sharp_log = math.log10(max(t_sharp, 1e-6)) if t_sharp is not None else None

    dist_panels = [
        (
            axes[0, 0],
            brights,
            "Brightness Mean (224x224 Grayscale)",
            "Intensity [0-255]",
            [thresholds.get("low_brightness_p05"), thresholds.get("high_brightness_p95")],
        ),
        (
            axes[0, 1],
            contrasts,
            "Contrast SD (224x224 Grayscale)",
            "Intensity SD [0-255]",
            [thresholds.get("low_contrast_p05")],
        ),
        (
            axes[1, 0],
            log_sharp,
            "Sharpness Proxy: log10(Laplacian Variance)",
            "log10(Laplacian Variance)",
            [t_sharp_log],
        ),
    ]

    for ax, data_map, title, xlabel, vlines in dist_panels:
        bins = _compute_hist_bins([data_map[s] for s in SPLIT_ORDER])
        for split in SPLIT_ORDER:
            arr = np.asarray(data_map[split], dtype=np.float64)
            arr = arr[np.isfinite(arr)]
            if arr.size > 0:
                ax.hist(arr, bins=bins, density=True, alpha=0.35, label=split, color=colors[split], edgecolor=colors[split], linewidth=0.8)
        for idx, vl in enumerate(vlines):
            if vl is not None and math.isfinite(vl):
                lbl = "Train Threshold" if idx == 0 else None
                ax.axvline(vl, color="#d62728", linestyle="--", linewidth=1.2, label=lbl)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

    # Panel 4: Flag prevalence bar chart
    ax_bar = axes[1, 1]
    flag_specs = [
        ("flag_low_resolution", "Low Res"),
        ("flag_extreme_geometry", "Extreme AR"),
        ("flag_low_brightness", "Dark"),
        ("flag_high_brightness", "Bright"),
        ("flag_low_contrast", "Low Contrast"),
        ("flag_low_sharpness", "Low Sharpness"),
    ]
    x = np.arange(len(flag_specs))
    w = 0.25
    for idx, split in enumerate(SPLIT_ORDER):
        vals = [(flag_rates_by_split[split].get(k) or 0.0) * 100.0 for k, _ in flag_specs]
        ax_bar.bar(x + (idx - 1) * w, vals, width=w, label=split, color=colors[split], alpha=0.85)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([lbl for _, lbl in flag_specs], fontsize=8.5, rotation=15)
    ax_bar.set_ylabel("Flagged Unique Decoded Images (%)")
    ax_bar.set_title("Quality Flag Prevalence (Frozen Train Thresholds)")
    ax_bar.legend(fontsize=8)
    ax_bar.grid(axis="y", alpha=0.25)

    fig.suptitle("Phase 2: Visual Quality Metrics and Train-Threshold Flag Rates", fontsize=13)
    fig.tight_layout()
    return save_figure(fig, comparison_figures_dir(output_root) / "image_quality_metrics_and_flags")


def _plot_representative_and_extremes_contact_sheet(
    train_ok_records: Sequence[Mapping[str, Any]],
    resolved_paths: Mapping[str, Path],
    output_root: Path,
) -> dict[str, Path]:
    """Chart 3: Compact seeded representative sample plus train quality extremes contact sheet."""
    tiles: list[tuple[str, Mapping[str, Any]]] = []
    if train_ok_records:
        ordered = sorted(train_ok_records, key=lambda r: r["image"])
        rng = random.Random(SEED)
        rep_count = min(6, len(ordered))
        reps = rng.sample(ordered, rep_count)
        for idx, rec in enumerate(reps, start=1):
            tiles.append((f"Sample #{idx}", rec))

        extreme_specs = [
            ("Lowest Res", min(ordered, key=lambda r: (r["display_min_dim"], r["image"]))),
            ("Extreme AR", max(ordered, key=lambda r: (abs(math.log(max(r["display_aspect_ratio"], 1e-6))), r["image"]))),
            ("Darkest", min(ordered, key=lambda r: (r["brightness_mean"], r["image"]))),
            ("Brightest", max(ordered, key=lambda r: (r["brightness_mean"], r["image"]))),
            ("Lowest Contrast", min(ordered, key=lambda r: (r["contrast_std"], r["image"]))),
            ("Lowest Sharpness", min(ordered, key=lambda r: (r["laplacian_var"], r["image"]))),
        ]
        for label, rec in extreme_specs:
            tiles.append((label, rec))

    if not tiles:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No decoded train images available for contact sheet", ha="center", va="center", fontsize=11)
        ax.axis("off")
        return save_figure(fig, split_figures_dir(output_root, "train") / "image_representative_and_extremes_contact_sheet")

    ncols = 4
    nrows = int(math.ceil(len(tiles) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 3.2 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax in axes_flat:
        ax.axis("off")

    for ax, (tag, rec) in zip(axes_flat, tiles):
        img_rel = rec["image"]
        thumb = _load_thumbnail_rgb(resolved_paths[img_rel]) if img_rel in resolved_paths else None
        if thumb is not None:
            ax.imshow(thumb)
        else:
            ax.text(0.5, 0.5, "Unreadable", ha="center", va="center", fontsize=9)
        fname = Path(img_rel).name
        if len(fname) > 22:
            fname = fname[:19] + "..."
        ax.set_title(
            f"{tag}\n{fname} ({rec['display_width']}x{rec['display_height']})\n"
            f"B={rec['brightness_mean']:.0f} C={rec['contrast_std']:.0f} L={rec['laplacian_var']:.0f}",
            fontsize=7.5,
        )

    fig.suptitle(f"Phase 2: Seeded Train Representative Sample (seed={SEED}) and Quality Extremes", fontsize=12)
    fig.tight_layout()
    return save_figure(fig, split_figures_dir(output_root, "train") / "image_representative_and_extremes_contact_sheet")


def _plot_overlap_candidates_contact_sheet(
    near_pairs: Sequence[Mapping[str, Any]],
    exact_pairs: Sequence[Mapping[str, Any]],
    resolved_paths: Mapping[str, Path],
    output_root: Path,
) -> dict[str, Path]:
    """Chart 4: Compact contact sheet of cross-split / within-split exact and near-duplicate pairs."""
    candidates: list[dict[str, Any]] = []

    cross_near = [p for p in near_pairs if p["scope"] == "cross_split"]
    cross_exact = [p for p in exact_pairs if p["scope"] == "cross_split"]
    within_near = [p for p in near_pairs if p["scope"] == "within_split"]
    within_exact = [p for p in exact_pairs if p["scope"] == "within_split"]

    for group, kind in [
        (cross_near, "Cross-Split Near"),
        (cross_exact, "Cross-Split Exact"),
        (within_near, "Within-Split Near"),
        (within_exact, "Within-Split Exact"),
    ]:
        for pair in group:
            if len(candidates) >= 6:
                break
            candidates.append({"kind": kind, **pair})
        if len(candidates) >= 6:
            break

    if not candidates:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.text(
            0.5,
            0.5,
            "No exact duplicate or near-duplicate (pHash Hamming <= 6) pairs detected.",
            ha="center",
            va="center",
            fontsize=11,
        )
        ax.set_title("Phase 2: Duplicate and Near-Duplicate Overlap Candidates")
        ax.axis("off")
        return save_figure(fig, comparison_figures_dir(output_root) / "image_overlap_candidates_contact_sheet")

    nrows = len(candidates)
    fig, axes = plt.subplots(nrows, 2, figsize=(9, 2.8 * nrows))
    if nrows == 1:
        axes = np.asarray([axes])

    for r_idx, pair in enumerate(candidates):
        dist = pair.get("hamming_distance", 0)
        kind = pair["kind"]
        for c_idx, side in enumerate(("a", "b")):
            ax = axes[r_idx, c_idx]
            ax.axis("off")
            img_rel = pair[f"image_{side}"]
            sp = pair[f"split_{side}"]
            thumb = _load_thumbnail_rgb(resolved_paths[img_rel]) if img_rel in resolved_paths else None
            if thumb is not None:
                ax.imshow(thumb)
            else:
                ax.text(0.5, 0.5, "Unreadable", ha="center", va="center", fontsize=9)
            fname = Path(img_rel).name
            if len(fname) > 26:
                fname = fname[:23] + "..."
            prefix = f"[{kind}, d={dist}] " if c_idx == 0 else ""
            ax.set_title(f"{prefix}{sp}: {fname}", fontsize=8.5)

    fig.suptitle("Phase 2: Representative Exact and Near-Duplicate Image Candidates", fontsize=12)
    fig.tight_layout()
    return save_figure(fig, comparison_figures_dir(output_root) / "image_overlap_candidates_contact_sheet")


def run(data_root: Path, output_root: Path) -> dict[str, Any]:
    """Execute Phase 2 image integrity, visual quality, deduplication, and QA-join EDA workflow.

    Reads each unique safe image path once without modifying source images, collects SHA256
    bytes even for corrupt files, freezes quality thresholds on train alone, writes downstream
    per-image CSV contracts, and detects within/cross-split exact and pHash near-duplicates.
    """
    data_root = Path(data_root)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    # 1. Load splits strictly in train -> dev -> devtest order.
    splits_data = load_all_splits(data_root, SPLIT_ORDER)

    # 2. Validate image paths across all splits and gather unique safe paths + invalid path errors.
    resolved_by_rel: dict[str, Path] = {}
    split_qa_rows: dict[str, list[dict[str, Any]]] = {}
    split_safe_path_qa: dict[str, dict[str, list[dict[str, Any]]]] = {s: defaultdict(list) for s in SPLIT_ORDER}
    split_invalid_path_qa: dict[str, dict[tuple[str, str], list[dict[str, Any]]]] = {s: defaultdict(list) for s in SPLIT_ORDER}

    for split in SPLIT_ORDER:
        is_labeled = split in LABELED_SPLITS
        rows_out: list[dict[str, Any]] = []
        for raw in splits_data[split].rows:
            row_idx = int(raw["row_index"])
            raw_id = raw.get("id")
            id_str = normalize_id(raw_id) if raw_id is not None else ""
            raw_image = raw.get("image")
            raw_q = raw.get("question")
            q_key = normalize_key(raw_q) if isinstance(raw_q, str) else ""
            path_res = validate_safe_image_path(raw_image, data_root)

            rec: dict[str, Any] = {
                "row_index": row_idx,
                "raw_id": raw_id,
                "id_str": id_str,
                "raw_image": raw_image,
                "image_valid": path_res.is_valid,
                "image_safe": path_res.normalized_rel_path or "",
                "image_invalid_reason": "" if path_res.is_valid else path_res.reason,
                "raw_question": raw_q,
                "q_key": q_key,
            }
            if is_labeled:
                raw_a = raw.get("answer")
                rec["raw_answer"] = raw_a
                rec["a_key"] = normalize_key(raw_a) if isinstance(raw_a, str) else ""

            rows_out.append(rec)
            if path_res.is_valid and path_res.normalized_rel_path and path_res.resolved_path is not None:
                rel = path_res.normalized_rel_path
                if rel not in resolved_by_rel:
                    resolved_by_rel[rel] = path_res.resolved_path
                split_safe_path_qa[split][rel].append(rec)
            else:
                raw_key = "" if raw_image is None else str(raw_image)
                split_invalid_path_qa[split][(raw_key, path_res.reason)].append(rec)

        split_qa_rows[split] = rows_out

    # 3. Inspect and hash every unique safe path ONCE.
    image_records: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=4) as executor:
        for split in SPLIT_ORDER:
            paths = sorted(set(split_safe_path_qa[split]) - image_records.keys())
            inspected = executor.map(inspect_single_image, paths,
                                     (resolved_by_rel[path] for path in paths))
            image_records.update(zip(paths, inspected, strict=True))

    # 4. Fit frozen image quality thresholds strictly on unique decoded TRAIN images.
    train_ok_records = [
        image_records[rel]
        for rel in sorted(split_safe_path_qa["train"].keys())
        if image_records[rel]["status"] == "ok"
    ]
    train_thresholds = _fit_train_quality_thresholds(train_ok_records)

    # Evaluate quality flags once per unique image path using frozen train thresholds.
    flags_by_rel: dict[str, dict[str, bool]] = {
        rel: _evaluate_quality_flags(rec, train_thresholds) for rel, rec in image_records.items()
    }

    written_files: dict[str, str] = {}
    comp_tables = comparison_tables_dir(output_root)

    p_thresh = write_csv(
        comp_tables / "image_quality_thresholds.csv",
        ["threshold_name", "value", "fitted_on", "train_ok_unique_images"],
        [
            {
                "threshold_name": k,
                "value": v,
                "fitted_on": "train_unique_decoded_images",
                "train_ok_unique_images": len(train_ok_records),
            }
            for k, v in train_thresholds.items()
        ],
    )
    written_files["image_quality_thresholds"] = portable_relpath(p_thresh, output_root)

    # 5. Per-split image CSV contract, error CSVs, quality candidate CSVs, and multi-grain metric summaries.
    image_csv_cols = [
        "image",
        "sha256",
        "status",
        "error_detail",
        "format",
        "mode",
        "orig_width",
        "orig_height",
        "exif_orientation",
        "display_width",
        "display_height",
        "display_aspect_ratio",
        "file_size_bytes",
        "brightness_mean",
        "contrast_std",
        "laplacian_var",
        "phash_hex",
        "qa_count",
        "flag_low_resolution",
        "flag_extreme_geometry",
        "flag_low_brightness",
        "flag_high_brightness",
        "flag_low_contrast",
        "flag_low_sharpness",
    ]

    split_ok_records: dict[str, list[dict[str, Any]]] = {}
    flag_rates_by_split: dict[str, dict[str, float | None]] = {}
    error_summary_rows: list[dict[str, Any]] = []
    metric_summary_rows: list[dict[str, Any]] = []
    split_coverage: dict[str, dict[str, Any]] = {}
    split_failures: dict[str, dict[str, Any]] = {}

    metric_specs = (
        ("display_width", "display_width"),
        ("display_height", "display_height"),
        ("display_min_dim", "display_min_dim"),
        ("display_aspect_ratio", "display_aspect_ratio"),
        ("file_size_bytes", "file_size_bytes"),
        ("brightness_mean", "brightness_mean"),
        ("contrast_std", "contrast_std"),
        ("laplacian_var", "laplacian_var"),
    )

    for split in SPLIT_ORDER:
        tdir = split_tables_dir(output_root, split)
        safe_map = split_safe_path_qa[split]
        invalid_map = split_invalid_path_qa[split]

        per_img_rows: list[dict[str, Any]] = []
        quality_cand_rows: list[dict[str, Any]] = []
        err_rows: list[dict[str, Any]] = []
        ok_recs: list[dict[str, Any]] = []
        status_counter: Counter[str] = Counter()

        for rel in sorted(safe_map.keys()):
            rec = image_records[rel]
            qas = safe_map[rel]
            flgs = flags_by_rel[rel]
            status_counter[rec["status"]] += 1

            row_out = {
                **rec,
                "qa_count": len(qas),
                **flgs,
            }
            per_img_rows.append(row_out)

            if rec["status"] == "ok":
                ok_recs.append(row_out)
                triggered = [k for k, v in flgs.items() if v]
                if triggered:
                    quality_cand_rows.append(
                        {
                            "flag_count": len(triggered),
                            "triggered_flags": ";".join(triggered),
                            "image": rel,
                            "sha256": rec["sha256"],
                            "qa_count": len(qas),
                            "display_width": rec["display_width"],
                            "display_height": rec["display_height"],
                            "display_aspect_ratio": rec["display_aspect_ratio"],
                            "brightness_mean": rec["brightness_mean"],
                            "contrast_std": rec["contrast_std"],
                            "laplacian_var": rec["laplacian_var"],
                        }
                    )
            else:
                qas_sorted = sorted(qas, key=lambda x: x["row_index"])
                err_rows.append(
                    {
                        "split": split,
                        "image_raw": rel,
                        "status": rec["status"],
                        "error_detail": rec["error_detail"],
                        "sha256": rec["sha256"],
                        "impacted_qa_count": len(qas_sorted),
                        "impacted_row_indices": ";".join(str(q["row_index"]) for q in qas_sorted),
                        "impacted_qa_ids": ";".join(str(q["raw_id"]) for q in qas_sorted),
                    }
                )

        # Include unsafe/invalid paths in error CSV mapping impacted QA IDs
        for (raw_img_str, reason), qas in sorted(invalid_map.items()):
            qas_sorted = sorted(qas, key=lambda x: x["row_index"])
            err_status = f"invalid_path:{reason}"
            status_counter[err_status] += 1
            err_rows.append(
                {
                    "split": split,
                    "image_raw": raw_img_str,
                    "status": err_status,
                    "error_detail": reason,
                    "sha256": "",
                    "impacted_qa_count": len(qas_sorted),
                    "impacted_row_indices": ";".join(str(q["row_index"]) for q in qas_sorted),
                    "impacted_qa_ids": ";".join(str(q["raw_id"]) for q in qas_sorted),
                }
            )

        split_ok_records[split] = ok_recs
        quality_cand_rows.sort(key=lambda r: (-r["flag_count"], r["image"]))
        err_rows.sort(key=lambda r: (r["status"], r["image_raw"]))

        # Write downstream per-image CSV contract: labeled/tables/{split}_images.csv or devtest/tables/devtest_images.csv
        p_imgs = write_csv(tdir / f"{split}_images.csv", image_csv_cols, per_img_rows)
        written_files[f"{split}_images"] = portable_relpath(p_imgs, output_root)

        p_errs = write_csv(
            tdir / f"{split}_image_errors.csv",
            ["split", "image_raw", "status", "error_detail", "sha256", "impacted_qa_count", "impacted_row_indices", "impacted_qa_ids"],
            err_rows,
        )
        written_files[f"{split}_image_errors"] = portable_relpath(p_errs, output_root)

        p_qcand = write_csv(
            tdir / f"{split}_image_quality_candidates.csv",
            [
                "flag_count",
                "triggered_flags",
                "image",
                "sha256",
                "qa_count",
                "display_width",
                "display_height",
                "display_aspect_ratio",
                "brightness_mean",
                "contrast_std",
                "laplacian_var",
            ],
            quality_cand_rows,
        )
        written_files[f"{split}_image_quality_candidates"] = portable_relpath(p_qcand, output_root)

        # Quality flag rates
        n_ok = len(ok_recs)
        flag_rates: dict[str, float | None] = {}
        for fk in (
            "flag_low_resolution",
            "flag_extreme_geometry",
            "flag_low_brightness",
            "flag_high_brightness",
            "flag_low_contrast",
            "flag_low_sharpness",
        ):
            flag_rates[fk] = safe_ratio(sum(1 for r in ok_recs if r[fk]), n_ok)
        flag_rates["flag_any"] = safe_ratio(len(quality_cand_rows), n_ok)
        flag_rates_by_split[split] = flag_rates

        # Error summary rows
        for st_name, cnt in sorted(status_counter.items()):
            error_summary_rows.append({"split": split, "status": st_name, "unique_entries": cnt})

        # Multi-grain metric summaries: path_grain, content_grain (unique sha256), qa_grain
        content_rep_by_sha: dict[str, dict[str, Any]] = {}
        for r in ok_recs:
            if r["sha256"] and r["sha256"] not in content_rep_by_sha:
                content_rep_by_sha[r["sha256"]] = r
        content_ok_recs = list(content_rep_by_sha.values())

        qa_ok_recs: list[dict[str, Any]] = []
        for r in ok_recs:
            qa_ok_recs.extend([r] * int(r["qa_count"]))

        for grain_name, grain_recs in (
            ("unique_decoded_path", ok_recs),
            ("unique_decoded_sha256", content_ok_recs),
            ("decoded_qa_rows", qa_ok_recs),
        ):
            for metric_name, key in metric_specs:
                stats = compute_numeric_summary([r[key] for r in grain_recs if r[key] is not None])
                metric_summary_rows.append(
                    {"split": split, "grain": grain_name, "metric": metric_name, **stats}
                )

        # Explicit coverage and failures
        n_rows = len(split_qa_rows[split])
        n_valid_path_rows = sum(len(v) for v in safe_map.values())
        n_readable_sha_paths = sum(1 for r in per_img_rows if r["sha256"])
        n_unique_sha_all = len({r["sha256"] for r in per_img_rows if r["sha256"]})
        n_unique_sha_ok = len(content_rep_by_sha)
        n_decoded_qa_rows = len(qa_ok_recs)
        n_failed_paths = sum(1 for r in per_img_rows if r["status"] != "ok")
        n_invalid_path_rows = n_rows - n_valid_path_rows
        n_failed_qa_rows = n_rows - n_decoded_qa_rows

        split_coverage[split] = {
            "rows_expected": splits_data[split].expected_rows,
            "rows_actual": n_rows,
            "row_count_mismatch": n_rows != splits_data[split].expected_rows,
            "rows_with_valid_safe_path": n_valid_path_rows,
            "rows_with_decoded_image": n_decoded_qa_rows,
            "unique_safe_image_paths": len(per_img_rows),
            "unique_readable_sha256_paths": n_readable_sha_paths,
            "unique_decoded_image_paths": n_ok,
            "unique_content_sha256_all_readable": n_unique_sha_all,
            "unique_content_sha256_decoded": n_unique_sha_ok,
        }
        split_failures[split] = {
            "invalid_path_rows": n_invalid_path_rows,
            "failed_decode_unique_paths": n_failed_paths,
            "total_failed_qa_rows": n_failed_qa_rows,
            "error_table_entries": len(err_rows),
            "status_counts": dict(sorted(status_counter.items())),
        }

    p_esum = write_csv(
        comp_tables / "image_errors_summary.csv",
        ["split", "status", "unique_entries"],
        error_summary_rows,
    )
    written_files["image_errors_summary"] = portable_relpath(p_esum, output_root)

    p_msum = write_csv(
        comp_tables / "image_metrics_summary.csv",
        ["split", "grain", "metric", "count", "min", "max", "mean", "median", "pop_sd", "p5", "p25", "p75", "p95", "p99"],
        metric_summary_rows,
    )
    written_files["image_metrics_summary"] = portable_relpath(p_msum, output_root)

    # 6. Exact duplicates (within-split + cross-split) and near-duplicates (Hamming <= 6, skipping exact files).
    # Build mapping sha256 -> sorted list of (split, image_rel)
    sha_to_occurrences: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for split in SPLIT_ORDER:
        for rel in sorted(split_safe_path_qa[split].keys()):
            sha = image_records[rel]["sha256"]
            if sha:
                sha_to_occurrences[sha].append((split, rel))

    exact_pairs: list[dict[str, Any]] = []
    for sha in sorted(sha_to_occurrences.keys()):
        occs = sorted(sha_to_occurrences[sha], key=lambda x: (SPLIT_ORDER.index(x[0]), x[1]))
        if len(occs) < 2:
            continue
        for i in range(len(occs)):
            sp_a, img_a = occs[i]
            for j in range(i + 1, len(occs)):
                sp_b, img_b = occs[j]
                scope = "within_split" if sp_a == sp_b else "cross_split"
                exact_pairs.append(
                    {
                        "scope": scope,
                        "split_a": sp_a,
                        "image_a": img_a,
                        "split_b": sp_b,
                        "image_b": img_b,
                        "sha256": sha,
                        "same_path": img_a == img_b,
                    }
                )

    exact_pairs.sort(key=lambda r: (r["scope"], r["split_a"], r["split_b"], r["image_a"], r["image_b"]))
    p_ex = write_csv(
        comp_tables / "exact_duplicate_pairs.csv",
        ["scope", "split_a", "image_a", "split_b", "image_b", "sha256", "same_path"],
        exact_pairs,
    )
    written_files["exact_duplicate_pairs"] = portable_relpath(p_ex, output_root)

    # Near-duplicates via exact 7-block index over unique decoded content hashes (skipping exact sha256 matches)
    decoded_sha_to_phash: dict[str, int] = {}
    decoded_sha_to_occs: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for split in SPLIT_ORDER:
        for rel in sorted(split_safe_path_qa[split].keys()):
            rec = image_records[rel]
            if rec["status"] == "ok" and rec["sha256"] and rec["phash_int"] is not None:
                sha = rec["sha256"]
                decoded_sha_to_phash.setdefault(sha, int(rec["phash_int"]))
                decoded_sha_to_occs[sha].append((split, rel))

    content_near_pairs = find_phash_near_duplicates(
        list(decoded_sha_to_phash.items()),
        max_hamming=PHASH_DEFAULT_MAX_HAMMING,
    )

    near_pairs: list[dict[str, Any]] = []
    for sha_a, sha_b, dist in content_near_pairs:
        ph_a_hex = f"{decoded_sha_to_phash[sha_a]:016x}"
        ph_b_hex = f"{decoded_sha_to_phash[sha_b]:016x}"
        occs_a = sorted(decoded_sha_to_occs[sha_a], key=lambda x: (SPLIT_ORDER.index(x[0]), x[1]))
        occs_b = sorted(decoded_sha_to_occs[sha_b], key=lambda x: (SPLIT_ORDER.index(x[0]), x[1]))
        for sp_a, img_a in occs_a:
            for sp_b, img_b in occs_b:
                # Canonicalize pair order by (split_order, image)
                if (SPLIT_ORDER.index(sp_a), img_a) <= (SPLIT_ORDER.index(sp_b), img_b):
                    sa, ia, sh_a, p_a, sb, ib, sh_b, p_b = sp_a, img_a, sha_a, ph_a_hex, sp_b, img_b, sha_b, ph_b_hex
                else:
                    sa, ia, sh_a, p_a, sb, ib, sh_b, p_b = sp_b, img_b, sha_b, ph_b_hex, sp_a, img_a, sha_a, ph_a_hex
                near_pairs.append(
                    {
                        "scope": "within_split" if sa == sb else "cross_split",
                        "split_a": sa,
                        "image_a": ia,
                        "sha256_a": sh_a,
                        "phash_a": p_a,
                        "split_b": sb,
                        "image_b": ib,
                        "sha256_b": sh_b,
                        "phash_b": p_b,
                        "hamming_distance": dist,
                    }
                )

    near_pairs.sort(
        key=lambda r: (r["scope"], r["hamming_distance"], r["split_a"], r["split_b"], r["image_a"], r["image_b"])
    )
    p_near = write_csv(
        comp_tables / "near_duplicate_phash_pairs.csv",
        [
            "scope",
            "split_a",
            "image_a",
            "sha256_a",
            "phash_a",
            "split_b",
            "image_b",
            "sha256_b",
            "phash_b",
            "hamming_distance",
        ],
        near_pairs,
    )
    written_files["near_duplicate_phash_pairs"] = portable_relpath(p_near, output_root)

    # Aggregate duplicate image summary across within-split and all cross-split pairs
    dup_img_summary_rows: list[dict[str, Any]] = []
    pair_scopes = [
        ("within_split", "train", "train"),
        ("within_split", "dev", "dev"),
        ("within_split", "devtest", "devtest"),
        ("cross_split", "train", "dev"),
        ("cross_split", "train", "devtest"),
        ("cross_split", "dev", "devtest"),
    ]
    for scope, sa, sb in pair_scopes:
        ex_sub = [p for p in exact_pairs if p["scope"] == scope and p["split_a"] == sa and p["split_b"] == sb]
        nr_sub = [p for p in near_pairs if p["scope"] == scope and p["split_a"] == sa and p["split_b"] == sb]

        ex_imgs_a = {p["image_a"] for p in ex_sub} | ({p["image_b"] for p in ex_sub} if sa == sb else set())
        ex_imgs_b = {p["image_b"] for p in ex_sub} | ({p["image_a"] for p in ex_sub} if sa == sb else set())
        nr_imgs_a = {p["image_a"] for p in nr_sub} | ({p["image_b"] for p in nr_sub} if sa == sb else set())
        nr_imgs_b = {p["image_b"] for p in nr_sub} | ({p["image_a"] for p in nr_sub} if sa == sb else set())

        denom_a = split_coverage[sa]["unique_readable_sha256_paths"]
        denom_b = split_coverage[sb]["unique_readable_sha256_paths"]
        ok_denom_a = split_coverage[sa]["unique_decoded_image_paths"]
        ok_denom_b = split_coverage[sb]["unique_decoded_image_paths"]

        dist_counts = Counter(p["hamming_distance"] for p in nr_sub)
        dup_img_summary_rows.append(
            {
                "scope": scope,
                "split_a": sa,
                "split_b": sb,
                "exact_pair_count": len(ex_sub),
                "exact_distinct_sha256": len({p["sha256"] for p in ex_sub}),
                "exact_images_in_a": len(ex_imgs_a),
                "exact_images_in_b": len(ex_imgs_b),
                "readable_images_a": denom_a,
                "readable_images_b": denom_b,
                "exact_pct_of_a": safe_ratio(len(ex_imgs_a), denom_a),
                "exact_pct_of_b": safe_ratio(len(ex_imgs_b), denom_b),
                "near_pair_count_le6": len(nr_sub),
                "near_images_in_a": len(nr_imgs_a),
                "near_images_in_b": len(nr_imgs_b),
                "decoded_images_a": ok_denom_a,
                "decoded_images_b": ok_denom_b,
                "near_pct_of_a": safe_ratio(len(nr_imgs_a), ok_denom_a),
                "near_pct_of_b": safe_ratio(len(nr_imgs_b), ok_denom_b),
                "near_d0": dist_counts.get(0, 0),
                "near_d1": dist_counts.get(1, 0),
                "near_d2": dist_counts.get(2, 0),
                "near_d3": dist_counts.get(3, 0),
                "near_d4": dist_counts.get(4, 0),
                "near_d5": dist_counts.get(5, 0),
                "near_d6": dist_counts.get(6, 0),
            }
        )

    p_dimg = write_csv(
        comp_tables / "duplicate_images_summary.csv",
        list(dup_img_summary_rows[0].keys()),
        dup_img_summary_rows,
    )
    written_files["duplicate_images_summary"] = portable_relpath(p_dimg, output_root)

    # 7. Content hash + normalized question duplicates and conflicting answers (separate QA vs image denominators).
    # QA IDs and raw question/answer details are scoped strictly to labeled splits!
    cq_index_by_split: dict[str, dict[tuple[str, str], list[dict[str, Any]]]] = {}
    cq_summary_rows: list[dict[str, Any]] = []

    for split in SPLIT_ORDER:
        is_labeled = split in LABELED_SPLITS
        cq_map: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        valid_cq_qa_rows = 0
        for r in split_qa_rows[split]:
            if r["image_valid"] and r["q_key"]:
                sha = image_records[r["image_safe"]]["sha256"]
                if sha:
                    valid_cq_qa_rows += 1
                    cq_map[(sha, r["q_key"])].append(r)
        cq_index_by_split[split] = cq_map

        dup_cq_groups = 0
        dup_cq_rows = 0
        dup_cq_distinct_shas: set[str] = set()
        conflict_cq_groups = 0
        conflict_cq_rows = 0
        conflict_cq_distinct_shas: set[str] = set()

        labeled_dup_details: list[dict[str, Any]] = []
        labeled_conflict_details: list[dict[str, Any]] = []

        for (sha, q_key) in sorted(cq_map.keys()):
            grp = sorted(cq_map[(sha, q_key)], key=lambda x: x["row_index"])
            if len(grp) <= 1:
                continue
            dup_cq_groups += 1
            dup_cq_rows += len(grp)
            dup_cq_distinct_shas.add(sha)
            distinct_paths = sorted({g["image_safe"] for g in grp})

            if is_labeled:
                distinct_ans = sorted({g["a_key"] for g in grp if g.get("a_key")})
                has_conflict = len(distinct_ans) > 1
                if has_conflict:
                    conflict_cq_groups += 1
                    conflict_cq_rows += len(grp)
                    conflict_cq_distinct_shas.add(sha)

                detail_rec = {
                    "sha256": sha,
                    "normalized_question": q_key,
                    "qa_count": len(grp),
                    "distinct_paths": len(distinct_paths),
                    "paths": ";".join(distinct_paths),
                    "distinct_normalized_answers": len(distinct_ans),
                    "has_conflicting_answers": has_conflict,
                    "row_indices": ";".join(str(g["row_index"]) for g in grp),
                    "qa_ids": ";".join(str(g["raw_id"]) for g in grp),
                    "raw_questions": " || ".join(str(g["raw_question"]) for g in grp),
                    "raw_answers": " || ".join(str(g["raw_answer"]) for g in grp),
                }
                labeled_dup_details.append(detail_rec)
                if has_conflict:
                    labeled_conflict_details.append(detail_rec)

        if is_labeled:
            tdir = split_tables_dir(output_root, split)
            cq_cols = [
                "sha256",
                "normalized_question",
                "qa_count",
                "distinct_paths",
                "paths",
                "distinct_normalized_answers",
                "has_conflicting_answers",
                "row_indices",
                "qa_ids",
                "raw_questions",
                "raw_answers",
            ]
            p_cqd = write_csv(tdir / f"{split}_content_question_duplicates.csv", cq_cols, labeled_dup_details)
            written_files[f"{split}_content_question_duplicates"] = portable_relpath(p_cqd, output_root)

            p_cqc = write_csv(tdir / f"{split}_content_conflicting_answers.csv", cq_cols, labeled_conflict_details)
            written_files[f"{split}_content_conflicting_answers"] = portable_relpath(p_cqc, output_root)

        unique_sha_denom = split_coverage[split]["unique_content_sha256_all_readable"]
        cq_summary_rows.append(
            {
                "split": split,
                "qa_denominator_valid_sha_q": valid_cq_qa_rows,
                "image_denominator_unique_sha256": unique_sha_denom,
                "duplicate_sha_question_keys": dup_cq_groups,
                "duplicate_sha_question_qa_rows": dup_cq_rows,
                "duplicate_sha_question_qa_share": safe_ratio(dup_cq_rows, valid_cq_qa_rows),
                "duplicate_sha_question_unique_shas": len(dup_cq_distinct_shas),
                "duplicate_sha_question_image_share": safe_ratio(len(dup_cq_distinct_shas), unique_sha_denom),
                "conflicting_answer_keys": conflict_cq_groups if is_labeled else None,
                "conflicting_answer_qa_rows": conflict_cq_rows if is_labeled else None,
                "conflicting_answer_qa_share": safe_ratio(conflict_cq_rows, valid_cq_qa_rows) if is_labeled else None,
                "conflicting_answer_unique_shas": len(conflict_cq_distinct_shas) if is_labeled else None,
                "conflicting_answer_image_share": safe_ratio(len(conflict_cq_distinct_shas), unique_sha_denom)
                if is_labeled
                else None,
            }
        )

    p_cqsum = write_csv(
        comp_tables / "content_question_duplication_summary.csv",
        list(cq_summary_rows[0].keys()),
        cq_summary_rows,
    )
    written_files["content_question_duplication_summary"] = portable_relpath(p_cqsum, output_root)

    # Cross-split (sha256, normalized_question) overlaps (aggregate for all pairs, labeled QA details for train-dev only)
    cross_cq_summary_rows: list[dict[str, Any]] = []
    train_dev_cq_details: list[dict[str, Any]] = []

    for sa, sb in (("train", "dev"), ("train", "devtest"), ("dev", "devtest")):
        map_a = cq_index_by_split[sa]
        map_b = cq_index_by_split[sb]
        shared = sorted(set(map_a.keys()) & set(map_b.keys()))
        rows_a_aff = sum(len(map_a[k]) for k in shared)
        rows_b_aff = sum(len(map_b[k]) for k in shared)
        shas_shared = {k[0] for k in shared}

        qa_denom_a = sum(len(v) for v in map_a.values())
        qa_denom_b = sum(len(v) for v in map_b.values())
        img_denom_a = split_coverage[sa]["unique_content_sha256_all_readable"]
        img_denom_b = split_coverage[sb]["unique_content_sha256_all_readable"]

        conflict_cnt = 0
        if sa in LABELED_SPLITS and sb in LABELED_SPLITS:
            for key in shared:
                grp_a = sorted(map_a[key], key=lambda x: x["row_index"])
                grp_b = sorted(map_b[key], key=lambda x: x["row_index"])
                ans_a = {g["a_key"] for g in grp_a if g.get("a_key")}
                ans_b = {g["a_key"] for g in grp_b if g.get("a_key")}
                has_conflict = len(ans_a | ans_b) > 1
                if has_conflict:
                    conflict_cnt += 1
                train_dev_cq_details.append(
                    {
                        "sha256": key[0],
                        "normalized_question": key[1],
                        "count_train": len(grp_a),
                        "count_dev": len(grp_b),
                        "has_conflicting_answers": has_conflict,
                        "paths_train": ";".join(sorted({g["image_safe"] for g in grp_a})),
                        "paths_dev": ";".join(sorted({g["image_safe"] for g in grp_b})),
                        "ids_train": ";".join(str(g["raw_id"]) for g in grp_a),
                        "ids_dev": ";".join(str(g["raw_id"]) for g in grp_b),
                        "raw_questions_train": " || ".join(str(g["raw_question"]) for g in grp_a),
                        "raw_answers_train": " || ".join(str(g["raw_answer"]) for g in grp_a),
                        "raw_answers_dev": " || ".join(str(g["raw_answer"]) for g in grp_b),
                    }
                )

        cross_cq_summary_rows.append(
            {
                "split_a": sa,
                "split_b": sb,
                "overlap_sha_question_keys": len(shared),
                "overlap_unique_shas": len(shas_shared),
                "qa_rows_a_affected": rows_a_aff,
                "qa_rows_b_affected": rows_b_aff,
                "qa_denom_a": qa_denom_a,
                "qa_denom_b": qa_denom_b,
                "qa_pct_a": safe_ratio(rows_a_aff, qa_denom_a),
                "qa_pct_b": safe_ratio(rows_b_aff, qa_denom_b),
                "image_sha_denom_a": img_denom_a,
                "image_sha_denom_b": img_denom_b,
                "image_sha_pct_a": safe_ratio(len(shas_shared), img_denom_a),
                "image_sha_pct_b": safe_ratio(len(shas_shared), img_denom_b),
                "conflicting_answer_keys": conflict_cnt if (sa in LABELED_SPLITS and sb in LABELED_SPLITS) else None,
            }
        )

    p_ccq = write_csv(
        comp_tables / "cross_split_content_question_overlap.csv",
        list(cross_cq_summary_rows[0].keys()),
        cross_cq_summary_rows,
    )
    written_files["cross_split_content_question_overlap"] = portable_relpath(p_ccq, output_root)

    p_tdcq = write_csv(
        split_tables_dir(output_root, "train") / "train_dev_content_question_overlap.csv",
        [
            "sha256",
            "normalized_question",
            "count_train",
            "count_dev",
            "has_conflicting_answers",
            "paths_train",
            "paths_dev",
            "ids_train",
            "ids_dev",
            "raw_questions_train",
            "raw_answers_train",
            "raw_answers_dev",
        ],
        train_dev_cq_details,
    )
    written_files["train_dev_content_question_overlap"] = portable_relpath(p_tdcq, output_root)

    # 8. Generate 4 meaningful matplotlib figures (PDF + PNG @ 300 dpi).
    chart_outputs = {
        "image_geometry_and_size_distributions": _plot_geometry_and_size(split_ok_records, train_thresholds, output_root),
        "image_quality_metrics_and_flags": _plot_quality_metrics_and_flags(
            split_ok_records, flag_rates_by_split, train_thresholds, output_root
        ),
        "image_representative_and_extremes_contact_sheet": _plot_representative_and_extremes_contact_sheet(
            train_ok_records, resolved_by_rel, output_root
        ),
        "image_overlap_candidates_contact_sheet": _plot_overlap_candidates_contact_sheet(
            near_pairs, exact_pairs, resolved_by_rel, output_root
        ),
    }
    fig_paths = {
        name: {ext: portable_relpath(p, output_root) for ext, p in fdict.items()}
        for name, fdict in chart_outputs.items()
    }

    # 9. Provenance and JSON-serializable summary.
    methodology = {
        "decode_policy": "Read raw bytes once per unique safe path; compute SHA256 even if corrupt; full Pillow decode + EXIF exif_transpose; zero source image modifications",
        "quality_scale": "224x224 aspect-ratio-preserving ImageOps.contain grayscale ('L') without padding",
        "brightness_definition": "Mean pixel intensity [0, 255] on 224x224 contained grayscale",
        "contrast_definition": "Population SD (ddof=0) of pixel intensity [0, 255] on 224x224 contained grayscale",
        "blur_proxy_definition": "Variance (ddof=0) of 4-neighbor discrete Laplacian on interior pixels of 224x224 contained grayscale",
        "phash_specification": "64-bit DCT pHash: 32x32 LANCZOS grayscale -> 2D orthonormal DCT-II -> top-left 8x8 -> threshold > median(63 AC coefficients)",
        "near_duplicate_search": f"Exact 7-block nonoverlapping pigeonhole index (6x9-bit + 1x10-bit) + full bit_count Hamming <= {PHASH_DEFAULT_MAX_HAMMING}, skipping identical SHA256 files",
        "train_quality_thresholds_frozen": train_thresholds,
        "devtest_isolation": "Strict Arrow column projection (id, image, question); QA IDs and raw question/answer details scoped to labeled splits",
    }

    provenance = build_provenance(
        workflow="images",
        splits_data=splits_data,
        methodology=methodology,
        outputs={"tables": written_files, "figures": fig_paths},
    )
    p_prov = write_json(output_root / "images_provenance.json", provenance)

    summary = to_json_safe(
        {
            "workflow": "images",
            "seed": SEED,
            "unique_safe_paths_inspected_total": len(image_records),
            "unique_decoded_ok_total": sum(1 for r in image_records.values() if r["status"] == "ok"),
            "train_quality_thresholds": train_thresholds,
            "splits": {
                split: {
                    "coverage": split_coverage[split],
                    "failures": split_failures[split],
                    "quality_flag_rates": flag_rates_by_split[split],
                }
                for split in SPLIT_ORDER
            },
            "duplicate_images_summary": dup_img_summary_rows,
            "content_question_duplication_summary": cq_summary_rows,
            "cross_split_content_question_overlap": cross_cq_summary_rows,
            "outputs": {
                "provenance": portable_relpath(p_prov, output_root),
                "tables": written_files,
                "figures": fig_paths,
            },
        }
    )
    p_sum = write_json(output_root / "images_summary.json", summary)
    summary["outputs"]["summary"] = portable_relpath(p_sum, output_root)
    return summary
