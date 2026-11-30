"""Train-only visual embedding projection, clustering, and split comparison for EDA.

Operates strictly on CPU using headless Matplotlib and scikit-learn without
importing ``torch`` at module import time. All representations and clusters are
visual neighborhoods only (no QA text).
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import tempfile
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score

from .embeddings import (
    EMBEDDING_DIM,
    MODEL_ID,
    MODEL_REVISION,
    NORM_TOLERANCE,
    SPLIT_MEMBERS,
    _resolve_image_path,
    load_manifest,
    load_split,
)

SPLITS_ORDER = tuple(SPLIT_MEMBERS)

K_GRID: tuple[int, ...] = (4, 8, 12, 16)
KMEANS_SEEDS: tuple[int, ...] = (42, 43, 44)
CHOSEN_SEED = 42
KMEANS_N_INIT = 10
PCA_SEED = 42
SILHOUETTE_SAMPLE_SIZE = 2000
SILHOUETTE_SAMPLE_SEED = 42
SILHOUETTE_TIE_TOL = 0.005
UMAP_SEED = 42
EXPORT_DPI = 300
EXAMPLES_PER_ROLE = 3
CONTACT_THUMB_SIZE = (192, 192)
VISUAL_NEIGHBORHOOD_NOTE = (
    "Visual neighborhoods only (CLIP visual embeddings without QA text)."
)

SPLIT_COLORS: dict[str, str] = {
    "train": "#1f77b4",
    "dev": "#ff7f0e",
    "devtest": "#2ca02c",
}
SPLIT_MARKERS: dict[str, str] = {
    "train": "o",
    "dev": "^",
    "devtest": "s",
}
SPLIT_TYPES: dict[str, str] = {
    "train": "labeled",
    "dev": "labeled",
    "devtest": "unlabeled",
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_write_csv(
    path: Path, fieldnames: list[str], rows: list[dict[str, Any]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _validate_split_vectors(split: str, vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != EMBEDDING_DIM:
        raise ValueError(
            f"Split {split!r} vectors have shape {arr.shape}; expected (N, {EMBEDDING_DIM})"
        )
    if arr.shape[0] > 0:
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Split {split!r} vectors contain non-finite values")
        norms = np.linalg.norm(arr, axis=1)
        if not np.all(np.abs(norms - 1.0) <= NORM_TOLERANCE):
            raise ValueError(
                f"Split {split!r} vectors are not L2-normalized "
                f"(min norm={float(norms.min()):.6f}, max norm={float(norms.max()):.6f})"
            )
    return np.ascontiguousarray(arr, dtype=np.float32)


def _load_and_guard_full_splits(
    output_root: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, np.ndarray]]:
    """Enforce exact full-manifest status and model signature consistency across splits."""
    manifests: dict[str, dict[str, Any]] = {}
    rows_by_split: dict[str, list[dict[str, Any]]] = {}
    vecs_by_split: dict[str, np.ndarray] = {}

    for split in SPLITS_ORDER:
        manifest = load_manifest(output_root, split)
        rows, vecs = load_split(output_root, split)
        vecs = _validate_split_vectors(split, vecs)
        if len(rows) != vecs.shape[0]:
            raise ValueError(
                f"Row/vector count mismatch for split {split!r}: {len(rows)} vs {vecs.shape[0]}"
            )
        manifests[split] = manifest
        rows_by_split[split] = rows
        vecs_by_split[split] = vecs

    train_sig = manifests["train"]["model_signature"]
    for split in ("dev", "devtest"):
        if manifests[split]["model_signature"] != train_sig:
            raise ValueError(
                f"Model signature mismatch between 'train' ({train_sig}) "
                f"and {split!r} ({manifests[split]['model_signature']})"
            )

    n_train = vecs_by_split["train"].shape[0]
    min_required = max(K_GRID) + 1
    if n_train < min_required:
        raise ValueError(
            f"Need at least {min_required} unique train embeddings to evaluate "
            f"k={K_GRID} with silhouette scoring, found {n_train}"
        )

    return manifests, rows_by_split, vecs_by_split


def _select_best_k(k_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """Select highest mean silhouette; within 0.005 prefer higher ARI then lower k."""
    if not k_metrics:
        raise ValueError("Cannot select k from empty metrics list")
    max_sil = max(float(entry["mean_silhouette"]) for entry in k_metrics)
    candidates = [
        entry
        for entry in k_metrics
        if (max_sil - float(entry["mean_silhouette"])) <= SILHOUETTE_TIE_TOL + 1e-12
    ]
    chosen = min(
        candidates,
        key=lambda entry: (-float(entry["mean_pairwise_ari"]), int(entry["k"])),
    )
    return chosen


def _fit_train_kmeans_sweep(
    x_train: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[tuple[int, int], KMeans], int]:
    """Fit full-train KMeans across K_GRID and KMEANS_SEEDS and score on train."""
    n_train = x_train.shape[0]
    if n_train > SILHOUETTE_SAMPLE_SIZE:
        rng = np.random.default_rng(SILHOUETTE_SAMPLE_SEED)
        sample_idx = np.sort(
            rng.choice(n_train, size=SILHOUETTE_SAMPLE_SIZE, replace=False)
        )
    else:
        sample_idx = np.arange(n_train, dtype=np.int64)
    sample_size = int(sample_idx.shape[0])
    x_sample = x_train[sample_idx]

    models: dict[tuple[int, int], KMeans] = {}
    k_metrics: list[dict[str, Any]] = []

    for k in K_GRID:
        labels_by_seed: dict[int, np.ndarray] = {}
        sil_by_seed: dict[int, float] = {}

        for seed in KMEANS_SEEDS:
            km = KMeans(n_clusters=k, n_init=KMEANS_N_INIT, random_state=seed)
            labels = km.fit_predict(x_train)
            models[(k, seed)] = km
            labels_by_seed[seed] = labels

            sample_labels = labels[sample_idx]
            n_unique = int(np.unique(sample_labels).size)
            if 2 <= n_unique < sample_size:
                sil = float(
                    silhouette_score(x_sample, sample_labels, metric="euclidean")
                )
            else:
                sil = -1.0
            sil_by_seed[seed] = sil

        ari_pairs: dict[str, float] = {}
        pair_values: list[float] = []
        for idx_a in range(len(KMEANS_SEEDS)):
            for idx_b in range(idx_a + 1, len(KMEANS_SEEDS)):
                s_a = KMEANS_SEEDS[idx_a]
                s_b = KMEANS_SEEDS[idx_b]
                ari = float(
                    adjusted_rand_score(labels_by_seed[s_a], labels_by_seed[s_b])
                )
                ari_pairs[f"ari_{s_a}_{s_b}"] = ari
                pair_values.append(ari)

        k_metrics.append(
            {
                "k": int(k),
                "mean_silhouette": float(np.mean(list(sil_by_seed.values()))),
                "sil_seed_42": sil_by_seed[42],
                "sil_seed_43": sil_by_seed[43],
                "sil_seed_44": sil_by_seed[44],
                "mean_pairwise_ari": float(np.mean(pair_values)),
                "ari_42_43": ari_pairs["ari_42_43"],
                "ari_42_44": ari_pairs["ari_42_44"],
                "ari_43_44": ari_pairs["ari_43_44"],
                "silhouette_sample_size": sample_size,
                "selected": False,
            }
        )

    return k_metrics, models, sample_size


def _distance_stats(distances: np.ndarray) -> dict[str, float | int | None]:
    if distances.size == 0:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "min": None,
            "p10": None,
            "p25": None,
            "median": None,
            "p75": None,
            "p90": None,
            "p95": None,
            "max": None,
        }
    return {
        "count": int(distances.size),
        "mean": float(np.mean(distances)),
        "std": float(np.std(distances)),
        "min": float(np.min(distances)),
        "p10": float(np.percentile(distances, 10)),
        "p25": float(np.percentile(distances, 25)),
        "median": float(np.median(distances)),
        "p75": float(np.percentile(distances, 75)),
        "p90": float(np.percentile(distances, 90)),
        "p95": float(np.percentile(distances, 95)),
        "max": float(np.max(distances)),
    }


def _compute_split_comparisons(
    chosen_k: int,
    labels_by_split: dict[str, np.ndarray],
    dists_by_split: dict[str, np.ndarray],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    per_split: dict[str, Any] = {}
    proportions_arr: dict[str, np.ndarray] = {}

    for split in SPLITS_ORDER:
        labels = labels_by_split[split]
        dists = dists_by_split[split]
        counts = np.bincount(labels, minlength=chosen_k).astype(np.int64)
        total = int(labels.size)
        props = (
            (counts / float(total)).astype(np.float64)
            if total > 0
            else np.zeros(chosen_k, dtype=np.float64)
        )
        proportions_arr[split] = props
        per_split[split] = {
            "split_type": SPLIT_TYPES[split],
            "count": total,
            "cluster_counts": {str(c): int(counts[c]) for c in range(chosen_k)},
            "cluster_proportions": {str(c): float(props[c]) for c in range(chosen_k)},
            "nonempty_clusters": int(np.sum(counts > 0)),
            "distance_to_nearest_center": _distance_stats(dists),
        }

    pairwise: dict[str, Any] = {}
    for split_a, split_b in (("dev", "train"), ("devtest", "train"), ("devtest", "dev")):
        key = f"{split_a}_vs_{split_b}"
        p = proportions_arr[split_a]
        q = proportions_arr[split_b]
        d_a = dists_by_split[split_a]
        d_b = dists_by_split[split_b]

        if p.sum() > 0 and q.sum() > 0:
            tvd = float(0.5 * np.sum(np.abs(p - q)))
            max_abs_diff = float(np.max(np.abs(p - q)))
            js_dist = float(jensenshannon(p, q, base=2.0))
            js_div = float(js_dist * js_dist) if math.isfinite(js_dist) else None
        else:
            tvd = None
            max_abs_diff = None
            js_dist = None
            js_div = None

        if d_a.size > 0 and d_b.size > 0:
            w_dist = float(wasserstein_distance(d_a, d_b))
            ks_res = ks_2samp(d_a, d_b)
            ks_stat = float(ks_res.statistic)
            ks_pval = float(ks_res.pvalue)
            mean_diff = float(np.mean(d_a) - np.mean(d_b))
            median_diff = float(np.median(d_a) - np.median(d_b))
        else:
            w_dist = None
            ks_stat = None
            ks_pval = None
            mean_diff = None
            median_diff = None

        pairwise[key] = {
            "total_variation_distance": tvd,
            "max_abs_proportion_diff": max_abs_diff,
            "jensen_shannon_distance_base2": js_dist,
            "jensen_shannon_divergence_base2": js_div,
            "distance_mean_diff": mean_diff,
            "distance_median_diff": median_diff,
            "distance_wasserstein": w_dist,
            "distance_ks_statistic": ks_stat,
            "distance_ks_pvalue": ks_pval,
        }

    proportion_rows: list[dict[str, Any]] = []
    for c in range(chosen_k):
        tr_cnt = per_split["train"]["cluster_counts"][str(c)]
        dv_cnt = per_split["dev"]["cluster_counts"][str(c)]
        dt_cnt = per_split["devtest"]["cluster_counts"][str(c)]
        proportion_rows.append(
            {
                "cluster_id": c,
                "train_count": tr_cnt,
                "train_proportion": per_split["train"]["cluster_proportions"][str(c)],
                "dev_count": dv_cnt,
                "dev_proportion": per_split["dev"]["cluster_proportions"][str(c)],
                "devtest_count": dt_cnt,
                "devtest_proportion": per_split["devtest"]["cluster_proportions"][str(c)],
                "labeled_count": tr_cnt + dv_cnt,
                "unlabeled_count": dt_cnt,
            }
        )

    return {"per_split": per_split, "pairwise": pairwise}, proportion_rows


def _save_figure_pdf_and_png(fig: Any, stem_path: Path) -> tuple[Path, Path]:
    stem_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = stem_path.with_suffix(".pdf")
    png_path = stem_path.with_suffix(".png")
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    fig.savefig(png_path, format="png", dpi=EXPORT_DPI, bbox_inches="tight")
    return pdf_path, png_path


def _plot_joint_projection(
    *,
    coords_by_split: dict[str, np.ndarray],
    labels_by_split: dict[str, np.ndarray],
    chosen_k: int,
    method_name: str,
    axis_labels: tuple[str, str],
    centers_2d: np.ndarray | None,
    out_stem: Path,
    subtitle: str,
) -> tuple[Path, Path]:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6), constrained_layout=True)
    try:
        ax_split, ax_cluster = axes

        # Panel 1: Joint scatter colored by split with clear legibility
        split_draw_order = ("train", "dev", "devtest")
        for idx, split in enumerate(split_draw_order):
            pts = coords_by_split[split]
            if pts.shape[0] == 0:
                continue
            alpha = 0.45 if split == "train" else 0.80
            size = 14 if split == "train" else 28
            ax_split.scatter(
                pts[:, 0],
                pts[:, 1],
                c=SPLIT_COLORS[split],
                marker=SPLIT_MARKERS[split],
                s=size,
                alpha=alpha,
                edgecolors="white" if split != "train" else "none",
                linewidths=0.35 if split != "train" else 0.0,
                zorder=2 + idx,
                label=f"{split} ({SPLIT_TYPES[split]}, n={pts.shape[0]})",
            )
        ax_split.set_title(f"{method_name}: Splits Overlay")
        ax_split.set_xlabel(axis_labels[0])
        ax_split.set_ylabel(axis_labels[1])
        ax_split.grid(True, linestyle="--", alpha=0.25)
        ax_split.legend(loc="best", frameon=True, markerscale=1.3, fontsize=9)

        # Panel 2: Joint scatter colored by train-fit KMeans visual neighborhood
        cmap = plt.get_cmap("tab20", max(chosen_k, 1))
        for split in split_draw_order:
            pts = coords_by_split[split]
            lbls = labels_by_split[split]
            if pts.shape[0] == 0:
                continue
            colors = [cmap(int(c) % cmap.N) for c in lbls]
            ax_cluster.scatter(
                pts[:, 0],
                pts[:, 1],
                c=colors,
                marker=SPLIT_MARKERS[split],
                s=14 if split == "train" else 24,
                alpha=0.55 if split == "train" else 0.85,
                edgecolors="black" if split == "devtest" else "none",
                linewidths=0.3 if split == "devtest" else 0.0,
            )
        if centers_2d is not None and centers_2d.shape == (chosen_k, 2):
            ax_cluster.scatter(
                centers_2d[:, 0],
                centers_2d[:, 1],
                c="black",
                marker="X",
                s=75,
                zorder=10,
                label="Train KMeans centers",
            )
            for c_idx in range(chosen_k):
                ax_cluster.annotate(
                    str(c_idx),
                    (float(centers_2d[c_idx, 0]), float(centers_2d[c_idx, 1])),
                    textcoords="offset points",
                    xytext=(4, 4),
                    fontsize=8,
                    fontweight="bold",
                    color="black",
                )
            ax_cluster.legend(loc="best", frameon=True, fontsize=9)
        ax_cluster.set_title(f"{method_name}: Visual Neighborhoods (k={chosen_k})")
        ax_cluster.set_xlabel(axis_labels[0])
        ax_cluster.set_ylabel(axis_labels[1])
        ax_cluster.grid(True, linestyle="--", alpha=0.25)

        fig.suptitle(f"{subtitle}\n{VISUAL_NEIGHBORHOOD_NOTE}", fontsize=11)
        return _save_figure_pdf_and_png(fig, out_stem)
    finally:
        plt.close(fig)


def _plot_comparison_distributions(
    *,
    chosen_k: int,
    split_comparison: dict[str, Any],
    dists_by_split: dict[str, np.ndarray],
    out_stem: Path,
) -> tuple[Path, Path]:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), constrained_layout=True)
    try:
        ax_prop, ax_dist = axes

        cluster_ids = np.arange(chosen_k)
        width = 0.26
        offsets = {"train": -width, "dev": 0.0, "devtest": width}
        for split in SPLITS_ORDER:
            props = [
                split_comparison["per_split"][split]["cluster_proportions"][str(c)]
                for c in range(chosen_k)
            ]
            n_split = split_comparison["per_split"][split]["count"]
            ax_prop.bar(
                cluster_ids + offsets[split],
                props,
                width=width,
                color=SPLIT_COLORS[split],
                alpha=0.88,
                label=f"{split} ({SPLIT_TYPES[split]}, n={n_split})",
            )
        ax_prop.set_xticks(cluster_ids)
        ax_prop.set_xticklabels([str(c) for c in range(chosen_k)])
        ax_prop.set_xlabel("Visual Neighborhood Cluster ID")
        ax_prop.set_ylabel("Split Proportion")
        ax_prop.set_title("Cluster Proportions Across Splits")
        ax_prop.grid(True, axis="y", linestyle="--", alpha=0.25)
        ax_prop.legend(loc="best", frameon=True, fontsize=9)

        all_dists = np.concatenate(
            [d for d in dists_by_split.values() if d.size > 0], axis=0
        )
        d_min = float(np.min(all_dists)) if all_dists.size > 0 else 0.0
        d_max = float(np.max(all_dists)) if all_dists.size > 0 else 1.0
        if d_max <= d_min:
            d_max = d_min + 1e-3
        bins = np.linspace(d_min, d_max, 25)

        for split in SPLITS_ORDER:
            d = dists_by_split[split]
            if d.size == 0:
                continue
            med = float(np.median(d))
            ax_dist.hist(
                d,
                bins=bins,
                density=True,
                histtype="step",
                linewidth=2.0,
                color=SPLIT_COLORS[split],
                label=f"{split} (med={med:.3f})",
            )
            ax_dist.hist(
                d,
                bins=bins,
                density=True,
                alpha=0.14,
                color=SPLIT_COLORS[split],
            )
            ax_dist.axvline(
                med,
                color=SPLIT_COLORS[split],
                linestyle="--",
                linewidth=1.1,
                alpha=0.8,
            )

        ax_dist.set_xlabel("Euclidean Distance to Nearest Train Center (L2-norm space)")
        ax_dist.set_ylabel("Density")
        ax_dist.set_title("Distance-to-Nearest-Center Distributions")
        ax_dist.grid(True, linestyle="--", alpha=0.25)
        ax_dist.legend(loc="best", frameon=True, fontsize=9)

        fig.suptitle(
            f"Split Comparison (Train-Fit KMeans k={chosen_k}, seed={CHOSEN_SEED})\n"
            f"{VISUAL_NEIGHBORHOOD_NOTE}",
            fontsize=11,
        )
        return _save_figure_pdf_and_png(fig, out_stem)
    finally:
        plt.close(fig)


def _load_contact_tile_image(
    data_root: Path, rel_image: str, sha256: str
) -> Image.Image:
    try:
        resolved = _resolve_image_path(data_root, rel_image)
        if resolved.is_file():
            with Image.open(resolved) as img:
                rgb = ImageOps.exif_transpose(img).convert("RGB")
                rgb.thumbnail(CONTACT_THUMB_SIZE)
                canvas = Image.new("RGB", CONTACT_THUMB_SIZE, color=(240, 240, 240))
                offset = (
                    (CONTACT_THUMB_SIZE[0] - rgb.width) // 2,
                    (CONTACT_THUMB_SIZE[1] - rgb.height) // 2,
                )
                canvas.paste(rgb, offset)
                return canvas
    except Exception:
        pass

    placeholder = Image.new("RGB", CONTACT_THUMB_SIZE, color=(232, 236, 242))
    draw = ImageDraw.Draw(placeholder)
    short_name = Path(rel_image).name[:24] if rel_image else "unknown"
    draw.rectangle(
        [(4, 4), (CONTACT_THUMB_SIZE[0] - 5, CONTACT_THUMB_SIZE[1] - 5)],
        outline=(120, 130, 145),
        width=2,
    )
    draw.text((12, 68), "Image unavailable", fill=(50, 55, 65))
    draw.text((12, 92), short_name, fill=(70, 75, 85))
    draw.text((12, 114), sha256[:16], fill=(90, 95, 105))
    return placeholder


def _select_contact_examples(
    members: list[dict[str, Any]],
    *,
    cluster_id: int,
    group_type: str,
) -> dict[str, list[dict[str, Any]]]:
    ordered = sorted(
        members, key=lambda r: (float(r["distance_to_center"]), str(r["sha256"]))
    )
    n = len(ordered)
    k_take = min(EXAMPLES_PER_ROLE, n)

    nearest = ordered[:k_take]
    farthest = list(reversed(ordered[-k_take:]))

    excluded = {r["sha256"] for r in nearest} | {r["sha256"] for r in farthest}
    middle_pool = [r for r in ordered if r["sha256"] not in excluded]
    random_pool = middle_pool if len(middle_pool) >= k_take else ordered

    seed = 42 + cluster_id * 17 + (0 if group_type == "labeled" else 1)
    rng = random.Random(seed)
    chosen_indices = sorted(rng.sample(range(len(random_pool)), k=min(k_take, len(random_pool))))
    rand_examples = [random_pool[i] for i in chosen_indices]

    return {
        "nearest": nearest,
        "random": rand_examples,
        "farthest": farthest,
    }


def _export_contact_sheets(
    *,
    data_root: Path,
    output_root: Path,
    chosen_k: int,
    assignments: list[dict[str, Any]],
) -> tuple[Path, list[dict[str, Any]]]:
    manifest_dir = output_root / "comparison" / "clusters"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_entries: list[dict[str, Any]] = []

    roles_order = ("nearest", "random", "farthest")
    for cluster_id in range(chosen_k):
        cluster_rows = [r for r in assignments if int(r["cluster_id"]) == cluster_id]
        for group_type in ("labeled", "unlabeled"):
            group_rows = [
                r for r in cluster_rows if r["split_type"] == group_type
            ]
            if not group_rows:
                continue

            selected = _select_contact_examples(
                group_rows, cluster_id=cluster_id, group_type=group_type
            )
            ncols = EXAMPLES_PER_ROLE
            fig, axes = plt.subplots(
                3, ncols, figsize=(ncols * 3.1, 9.6), constrained_layout=True
            )
            try:
                for row_idx, role in enumerate(roles_order):
                    examples = selected[role]
                    for col_idx in range(ncols):
                        ax = axes[row_idx, col_idx]
                        if col_idx < len(examples):
                            ex = examples[col_idx]
                            tile = _load_contact_tile_image(
                                data_root, ex["image"], ex["sha256"]
                            )
                            ax.imshow(np.asarray(tile))
                            filename = Path(ex["image"]).name
                            if len(filename) > 26:
                                filename = filename[:23] + "..."
                            ax.set_title(
                                f"{group_type} ({ex['split']}) | {role}\n"
                                f"d={float(ex['distance_to_center']):.3f} | {filename}",
                                fontsize=8,
                            )
                        ax.set_xticks([])
                        ax.set_yticks([])
                        if col_idx >= len(examples):
                            ax.axis("off")
                        if col_idx == 0:
                            ax.set_ylabel(role.upper(), fontsize=9, fontweight="bold")

                fig.suptitle(
                    f"Cluster {cluster_id} — Type: {group_type.upper()} "
                    f"(n={len(group_rows)})\n{VISUAL_NEIGHBORHOOD_NOTE}",
                    fontsize=11,
                )
                group = "labeled" if group_type == "labeled" else "devtest"
                sheets_dir = output_root / group / "clusters" / "contact_sheets"
                sheets_dir.mkdir(parents=True, exist_ok=True)
                out_png = sheets_dir / f"cluster_{cluster_id:02d}.png"
                fig.savefig(out_png, format="png", dpi=EXPORT_DPI, bbox_inches="tight")
            finally:
                plt.close(fig)

            manifest_entries.append(
                {
                    "cluster_id": cluster_id,
                    "cluster_type": group_type,
                    "member_count": len(group_rows),
                    "note": VISUAL_NEIGHBORHOOD_NOTE,
                    "file": str(out_png.relative_to(output_root).as_posix()),
                    "examples": {
                        role: [
                            {
                                "split": ex["split"],
                                "split_type": ex["split_type"],
                                "image": ex["image"],
                                "sha256": ex["sha256"],
                                "distance_to_center": float(ex["distance_to_center"]),
                            }
                            for ex in selected[role]
                        ]
                        for role in roles_order
                    },
                }
            )

    sheets_manifest_path = manifest_dir / "contact_sheets_manifest.json"
    _atomic_write_json(
        sheets_manifest_path,
        {
            "schema_version": 1,
            "note": VISUAL_NEIGHBORHOOD_NOTE,
            "chosen_k": chosen_k,
            "sheets": manifest_entries,
        },
    )
    return sheets_manifest_path, manifest_entries


def run(
    data_root: Path,
    output_root: Path,
    *,
    run_umap: bool = False,
) -> dict[str, Any]:
    """Run train-only PCA, KMeans clustering, optional UMAP, and split diagnostics.

    Requires completed ``mode='full'`` embedding manifests for ``train``, ``dev``,
    and ``devtest`` sharing the same ``model_signature``.
    """
    data_root = Path(data_root)
    output_root = Path(output_root)

    manifests, rows_by_split, vecs_by_split = _load_and_guard_full_splits(output_root)
    x_train = vecs_by_split["train"]
    x_dev = vecs_by_split["dev"]
    x_devtest = vecs_by_split["devtest"]

    clustering_dir = output_root / "comparison" / "clusters"
    models_dir = output_root / "labeled" / "clusters" / "models"
    figures_dir = output_root / "comparison" / "figures"
    models_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Train-only 2D centered PCA
    pca = PCA(n_components=2, svd_solver="full", random_state=PCA_SEED)
    train_pca = np.asarray(pca.fit_transform(x_train), dtype=np.float32)
    dev_pca = (
        np.asarray(pca.transform(x_dev), dtype=np.float32)
        if x_dev.shape[0] > 0
        else np.empty((0, 2), dtype=np.float32)
    )
    devtest_pca = (
        np.asarray(pca.transform(x_devtest), dtype=np.float32)
        if x_devtest.shape[0] > 0
        else np.empty((0, 2), dtype=np.float32)
    )
    pca_by_split = {"train": train_pca, "dev": dev_pca, "devtest": devtest_pca}

    # 2. Train-only KMeans sweep in original L2-normalized embedding space
    k_metrics, models, sil_sample_size = _fit_train_kmeans_sweep(x_train)
    chosen_entry = _select_best_k(k_metrics)
    chosen_k = int(chosen_entry["k"])
    for entry in k_metrics:
        entry["selected"] = int(entry["k"]) == chosen_k

    chosen_kmeans = models[(chosen_k, CHOSEN_SEED)]

    # 3. Predict & transform on all splits without refitting
    labels_by_split: dict[str, np.ndarray] = {}
    dists_by_split: dict[str, np.ndarray] = {}
    for split in SPLITS_ORDER:
        x_split = vecs_by_split[split]
        if x_split.shape[0] > 0:
            labels = np.asarray(chosen_kmeans.predict(x_split), dtype=np.int64)
            all_center_dists = np.asarray(
                chosen_kmeans.transform(x_split), dtype=np.float32
            )
            nearest_dist = np.min(all_center_dists, axis=1).astype(np.float32)
        else:
            labels = np.empty((0,), dtype=np.int64)
            nearest_dist = np.empty((0,), dtype=np.float32)
        labels_by_split[split] = labels
        dists_by_split[split] = nearest_dist

    # 4. Optional train-only UMAP branch (explicit switch, default False, no installing)
    umap_by_split: dict[str, np.ndarray] | None = None
    umap_model: Any = None
    umap_params: dict[str, Any] | None = None
    if run_umap:
        try:
            import umap
        except ImportError as exc:
            raise ImportError(
                "run_umap=True requires 'umap-learn' to be installed in the environment."
            ) from exc

        n_neighbors = min(15, max(2, int(x_train.shape[0]) - 1))
        umap_params = {
            "n_components": 2,
            "n_neighbors": n_neighbors,
            "metric": "cosine",
            "random_state": UMAP_SEED,
            "n_jobs": 1,
            "compatibility_layout": True,
        }
        umap_model = umap.UMAP(**umap_params)
        # Use actual fit coordinates for train (do NOT re-project train with transform).
        train_umap_fit = np.asarray(umap_model.fit_transform(x_train), dtype=np.float32)
        if hasattr(umap_model, "embedding_") and umap_model.embedding_ is not None:
            train_umap = np.asarray(umap_model.embedding_, dtype=np.float32)
        else:
            train_umap = train_umap_fit
        dev_umap = (
            np.asarray(umap_model.transform(x_dev), dtype=np.float32)
            if x_dev.shape[0] > 0
            else np.empty((0, 2), dtype=np.float32)
        )
        devtest_umap = (
            np.asarray(umap_model.transform(x_devtest), dtype=np.float32)
            if x_devtest.shape[0] > 0
            else np.empty((0, 2), dtype=np.float32)
        )
        umap_by_split = {
            "train": train_umap,
            "dev": dev_umap,
            "devtest": devtest_umap,
        }

    # 5. Split comparison statistics
    split_comparison, proportion_rows = _compute_split_comparisons(
        chosen_k=chosen_k,
        labels_by_split=labels_by_split,
        dists_by_split=dists_by_split,
    )

    # 6. Export joblib model artifacts
    pca_model_path = models_dir / "pca_2d_train.joblib"
    kmeans_model_path = models_dir / f"kmeans_k{chosen_k}_seed{CHOSEN_SEED}_train.joblib"
    joblib.dump(pca, pca_model_path)
    joblib.dump(chosen_kmeans, kmeans_model_path)

    exported_models: dict[str, str] = {
        "pca": str(pca_model_path.relative_to(output_root).as_posix()),
        "kmeans": str(kmeans_model_path.relative_to(output_root).as_posix()),
    }
    if umap_model is not None:
        umap_model_path = models_dir / "umap_2d_train.joblib"
        joblib.dump(umap_model, umap_model_path)
        exported_models["umap"] = str(
            umap_model_path.relative_to(output_root).as_posix()
        )

    # 7. Export selection metrics & cluster proportions CSVs
    selection_csv_path = clustering_dir / "selection_metrics.csv"
    _atomic_write_csv(
        selection_csv_path,
        fieldnames=[
            "k",
            "mean_silhouette",
            "sil_seed_42",
            "sil_seed_43",
            "sil_seed_44",
            "mean_pairwise_ari",
            "ari_42_43",
            "ari_42_44",
            "ari_43_44",
            "silhouette_sample_size",
            "selected",
        ],
        rows=k_metrics,
    )

    proportions_csv_path = clustering_dir / "cluster_proportions.csv"
    _atomic_write_csv(
        proportions_csv_path,
        fieldnames=[
            "cluster_id",
            "train_count",
            "train_proportion",
            "dev_count",
            "dev_proportion",
            "devtest_count",
            "devtest_proportion",
            "labeled_count",
            "unlabeled_count",
        ],
        rows=proportion_rows,
    )

    # 8. Build and export cluster assignments CSV
    assignments: list[dict[str, Any]] = []
    for split in SPLITS_ORDER:
        rows = rows_by_split[split]
        lbls = labels_by_split[split]
        dists = dists_by_split[split]
        pca_pts = pca_by_split[split]
        umap_pts = umap_by_split[split] if umap_by_split is not None else None
        for idx, row in enumerate(rows):
            record: dict[str, Any] = {
                "split": split,
                "split_type": SPLIT_TYPES[split],
                "image": row["image"],
                "sha256": row["sha256"],
                "cluster_id": int(lbls[idx]),
                "distance_to_center": float(dists[idx]),
                "pca_1": float(pca_pts[idx, 0]),
                "pca_2": float(pca_pts[idx, 1]),
            }
            if umap_pts is not None:
                record["umap_1"] = float(umap_pts[idx, 0])
                record["umap_2"] = float(umap_pts[idx, 1])
            assignments.append(record)

    assignment_fields = [
        "split",
        "split_type",
        "image",
        "sha256",
        "cluster_id",
        "distance_to_center",
        "pca_1",
        "pca_2",
    ]
    if umap_by_split is not None:
        assignment_fields.extend(["umap_1", "umap_2"])
    assignment_files = {}
    for split, group in SPLIT_MEMBERS.items():
        path = output_root / group / "clusters" / f"{split}_cluster_assignments.csv"
        _atomic_write_csv(path, assignment_fields, [row for row in assignments if row["split"] == split])
        assignment_files[split] = path.relative_to(output_root).as_posix()

    # 9. Export PDF and PNG (dpi=300) figures
    evr = pca.explained_variance_ratio_
    centers_pca = np.asarray(
        pca.transform(chosen_kmeans.cluster_centers_), dtype=np.float32
    )
    pca_pdf, pca_png = _plot_joint_projection(
        coords_by_split=pca_by_split,
        labels_by_split=labels_by_split,
        chosen_k=chosen_k,
        method_name="2D Centered PCA (Train-Fit)",
        axis_labels=(
            f"PC1 ({float(evr[0]) * 100.0:.1f}% var)",
            f"PC2 ({float(evr[1]) * 100.0:.1f}% var)",
        ),
        centers_2d=centers_pca,
        out_stem=figures_dir / "pca_splits_scatter",
        subtitle="Train-Fit 2D Centered PCA Projection Across Splits",
    )

    comp_pdf, comp_png = _plot_comparison_distributions(
        chosen_k=chosen_k,
        split_comparison=split_comparison,
        dists_by_split=dists_by_split,
        out_stem=figures_dir / "split_comparison_distributions",
    )

    exported_figures: dict[str, dict[str, str]] = {
        "pca_scatter": {
            "pdf": str(pca_pdf.relative_to(output_root).as_posix()),
            "png": str(pca_png.relative_to(output_root).as_posix()),
        },
        "comparison_distributions": {
            "pdf": str(comp_pdf.relative_to(output_root).as_posix()),
            "png": str(comp_png.relative_to(output_root).as_posix()),
        },
    }

    if umap_by_split is not None:
        umap_pdf, umap_png = _plot_joint_projection(
            coords_by_split=umap_by_split,
            labels_by_split=labels_by_split,
            chosen_k=chosen_k,
            method_name="2D UMAP (Train-Fit)",
            axis_labels=("UMAP 1", "UMAP 2"),
            centers_2d=None,
            out_stem=figures_dir / "umap_splits_scatter",
            subtitle="Train-Fit 2D UMAP (Train = Fit Coords; Dev/Devtest = Transformed)",
        )
        exported_figures["umap_scatter"] = {
            "pdf": str(umap_pdf.relative_to(output_root).as_posix()),
            "png": str(umap_png.relative_to(output_root).as_posix()),
        }

    # 10. Export contact sheets for each nonempty labeled/unlabeled cluster
    sheets_manifest_path, contact_sheets = _export_contact_sheets(
        data_root=data_root,
        output_root=output_root,
        chosen_k=chosen_k,
        assignments=assignments,
    )

    # 11. Export train provenance and full summary JSON
    train_manifest = manifests["train"]
    summary = {
        "schema_version": 1,
        "status": "complete",
        "note": VISUAL_NEIGHBORHOOD_NOTE,
        "train_provenance": {
            "model_id": train_manifest.get("model_id", MODEL_ID),
            "model_revision": train_manifest.get("model_revision", MODEL_REVISION),
            "model_signature": train_manifest["model_signature"],
            "vector_dtype": train_manifest.get("vector_dtype", "float32"),
            "vector_dim": int(train_manifest.get("vector_dim", EMBEDDING_DIM)),
            "train_manifest_mode": train_manifest["mode"],
            "train_manifest_status": train_manifest["status"],
            "split_unique_counts": {
                split: int(vecs_by_split[split].shape[0]) for split in SPLITS_ORDER
            },
            "pca_seed": PCA_SEED,
            "pca_centered": True,
            "pca_explained_variance_ratio": [float(evr[0]), float(evr[1])],
            "kmeans_k_grid": list(K_GRID),
            "kmeans_seeds": list(KMEANS_SEEDS),
            "kmeans_n_init": KMEANS_N_INIT,
            "chosen_seed": CHOSEN_SEED,
            "silhouette_sample_size": sil_sample_size,
            "silhouette_sample_seed": SILHOUETTE_SAMPLE_SEED,
            "silhouette_tie_tolerance": SILHOUETTE_TIE_TOL,
            "run_umap": bool(run_umap),
            "umap_params": umap_params,
            "libraries": {
                name: version(name)
                for name in ("numpy", "scipy", "scikit-learn", "joblib")
                + (("umap-learn", "pynndescent") if run_umap else ())
            },
        },
        "selection": {
            "chosen_k": chosen_k,
            "chosen_seed": CHOSEN_SEED,
            "chosen_metrics": chosen_entry,
            "rule": (
                "highest mean silhouette on deterministic train sample (<=2000); "
                "if within 0.005 prefer higher mean pairwise ARI then lower k"
            ),
            "metrics_by_k": k_metrics,
        },
        "split_comparison": split_comparison,
        "artifacts": {
            "selection_metrics_csv": str(
                selection_csv_path.relative_to(output_root).as_posix()
            ),
            "cluster_proportions_csv": str(
                proportions_csv_path.relative_to(output_root).as_posix()
            ),
            "cluster_assignments_csv": assignment_files,
            "models": exported_models,
            "figures": exported_figures,
            "contact_sheets_manifest": str(
                sheets_manifest_path.relative_to(output_root).as_posix()
            ),
            "contact_sheet_count": len(contact_sheets),
        },
        "created_at": _utc_now_iso(),
    }
    summary_path = clustering_dir / "clustering_summary.json"
    _atomic_write_json(summary_path, summary)
    return summary
