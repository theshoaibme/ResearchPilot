#!/usr/bin/env python3
"""Regenerate Defence/figures/count_train.png, count_test.png (crisp larger fonts)
and Defence/figures/data_samples.png (with colored ground-truth segmentation mask
contours/overlays and larger legible tile labels) from clean_retrain_manifest.parquet."""

import io
import tarfile
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SHARD_ROOT = Path("/Volumes/Shoaib/PanOrgan_V3/preprocessed_shards")
MANIFEST = SHARD_ROOT / "clean_retrain_manifest.parquet"
FIG_DIR = Path("/Users/theshoaibme/Desktop/Projects/ResearchPilot/Defence/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = {
    0: "Class 0: Normal/Benign",
    1: "Class 1: Lesion/COVID",
    2: "Class 2: Opacity/Mal.",
    3: "Class 3: Viral Pneu.",
}


def plot_count_charts(df: pd.DataFrame):
    plt.rcParams.update({
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 10.5,
    })

    # 1. count_train.png
    tr = df[df["split"] == "train"]
    cohorts = sorted(tr["dataset"].unique(), key=lambda c: -len(tr[tr["dataset"] == c]))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0), dpi=300)

    cls_counts = [int((tr["label"] == k).sum()) for k in range(4)]
    colors = ["#2563eb", "#0891b2", "#d97706", "#dc2626"]
    bars1 = ax1.bar([CLASS_NAMES[k].replace(": ", "\n") for k in range(4)], cls_counts, color=colors, width=0.58)
    ax1.set_title("Training Split Class Balance (n = 3,584 | 1:1:1:1)", fontweight="bold", pad=12)
    ax1.set_ylabel("Sample Count")
    ax1.set_ylim(0, max(cls_counts) * 1.18)
    ax1.grid(axis="y", alpha=0.25)
    for b, v in zip(bars1, cls_counts):
        ax1.text(b.get_x() + b.get_width() / 2, v + 18, f"{v:,}", ha="center", va="bottom", fontweight="bold", fontsize=12)

    coh_counts = [int((tr["dataset"] == c).sum()) for c in cohorts]
    bars2 = ax2.barh(cohorts[::-1], coh_counts[::-1], color="#1e40af", height=0.62)
    ax2.set_title("Training Split by Clinical Cohort (8 Cohorts)", fontweight="bold", pad=12)
    ax2.set_xlabel("Sample Count")
    ax2.set_xlim(0, max(coh_counts) * 1.18)
    ax2.grid(axis="x", alpha=0.25)
    for b, v in zip(bars2, coh_counts[::-1]):
        ax2.text(v + 15, b.get_y() + b.get_height() / 2, f"{v:,}", va="center", ha="left", fontweight="bold", fontsize=11)

    plt.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "count_train.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. count_test.png
    va = df[df["split"] == "val"]
    te = df[df["split"] == "test"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0), dpi=300)

    x = np.arange(4)
    w = 0.36
    va_c = [int((va["label"] == k).sum()) for k in range(4)]
    te_c = [int((te["label"] == k).sum()) for k in range(4)]
    b1 = ax1.bar(x - w / 2, va_c, width=w, label="Validation (15%, n=768)", color="#0d9488")
    b2 = ax1.bar(x + w / 2, te_c, width=w, label="Held-Out Test (15%, n=768)", color="#7c3aed")
    ax1.set_xticks(x)
    ax1.set_xticklabels([CLASS_NAMES[k].replace(": ", "\n") for k in range(4)])
    ax1.set_title("Val & Held-Out Test Class Balance (1:1:1:1)", fontweight="bold", pad=12)
    ax1.set_ylabel("Sample Count")
    ax1.set_ylim(0, max(te_c) * 1.25)
    ax1.legend(loc="upper right", frameon=True)
    ax1.grid(axis="y", alpha=0.25)
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 4, f"{int(h)}", ha="center", va="bottom", fontweight="bold", fontsize=11)

    te_coh = [int((te["dataset"] == c).sum()) for c in cohorts]
    va_coh = [int((va["dataset"] == c).sum()) for c in cohorts]
    y = np.arange(len(cohorts))
    ax2.barh(y + 0.18, va_coh[::-1], height=0.35, label="Val (n=768)", color="#0d9488")
    bars_t = ax2.barh(y - 0.18, te_coh[::-1], height=0.35, label="Test (n=768)", color="#7c3aed")
    ax2.set_yticks(y)
    ax2.set_yticklabels(cohorts[::-1])
    ax2.set_title("Val & Test Samples by Cohort", fontweight="bold", pad=12)
    ax2.set_xlabel("Sample Count")
    ax2.set_xlim(0, max(te_coh + va_coh) * 1.22)
    ax2.legend(loc="lower right", frameon=True)
    ax2.grid(axis="x", alpha=0.25)
    for b, v in zip(bars_t, te_coh[::-1]):
        ax2.text(v + 4, b.get_y() + b.get_height() / 2, f"{v}", va="center", ha="left", fontweight="bold", fontsize=10.5)

    plt.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "count_test.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved count_train.png and count_test.png")


def plot_data_samples_with_masks(df: pd.DataFrame):
    """Pick 2 representative samples per cohort (prioritizing has_mask=True where available)
    and plot a crisp 4x4 grid with colored ground-truth segmentation contours/overlays."""
    cohorts = [
        "pulmonology_cxr", "pulmonology_cxr_ext", "tcga_lgg", "busi",
        "ultrasound_nerve", "kidney_ct_abn", "cmmd_mg", "cbis_ddsm",
    ]
    selected = []
    for c in cohorts:
        sub = df[df["dataset"] == c]
        with_mask = sub[sub["has_mask"] == True]
        no_mask = sub[sub["has_mask"] == False]
        picks = []
        if len(with_mask) >= 2:
            picks = [with_mask.iloc[0], with_mask.iloc[len(with_mask) // 2]]
        elif len(with_mask) == 1:
            picks = [with_mask.iloc[0], no_mask.iloc[0] if len(no_mask) else with_mask.iloc[0]]
        else:
            # Prefer mid-split slices with rich anatomical contrast (especially for CT)
            picks = [sub.iloc[len(sub) // 3], sub.iloc[(2 * len(sub)) // 3]]
        selected.extend(picks)

    # Load images & masks from tar shards
    shard_cache = {}
    samples = []
    for row in selected:
        tar_file = SHARD_ROOT / str(row["shard_subdir"]) / str(row["shard_file"])
        if not tar_file.exists():
            tar_file = SHARD_ROOT / str(row["shard_file"])
        key = row["sample_id"]
        if tar_file not in shard_cache:
            shard_cache[tar_file] = tarfile.open(tar_file, "r")
        tf = shard_cache[tar_file]
        member_name = key if key.endswith(".npz") else f"{key}.npz"
        try:
            fobj = tf.extractfile(member_name)
        except KeyError:
            # fallback search
            matches = [m for m in tf.getnames() if Path(m).stem == Path(key).stem]
            fobj = tf.extractfile(matches[0])
        npz = np.load(io.BytesIO(fobj.read()))
        img = npz["image"]
        if img.ndim == 3:
            img = img[img.shape[0] // 2] if img.shape[0] <= 5 else img[:, :, 0]
        mask = npz["mask"] if "mask" in npz else None
        if mask is not None and mask.ndim == 3:
            mask = mask[0] if mask.shape[0] == 1 else mask[mask.shape[0] // 2]
        samples.append((row, img, mask))

    for tf in shard_cache.values():
        tf.close()

    fig, axes = plt.subplots(4, 4, figsize=(13, 13.4), dpi=300)
    for ax, (row, img, mask) in zip(axes.flat, samples):
        p1, p99 = np.percentile(img, [1, 99])
        if p99 > p1:
            ax.imshow(np.clip(img, p1, p99), cmap="gray")
        else:
            ax.imshow(img, cmap="gray")
        has_fg = mask is not None and np.any(mask > 0.5)
        if has_fg:
            # Semi-transparent green fill + bright cyan/lime contour
            rgba = np.zeros((*mask.shape, 4), dtype=np.float32)
            m_bin = mask > 0.5
            rgba[m_bin] = [0.1, 0.9, 0.35, 0.28]
            ax.imshow(rgba)
            ax.contour(m_bin.astype(float), levels=[0.5], colors=["#22c55e"], linewidths=1.8)
        mask_tag = "Mask ✓" if has_fg else "Cls-Only"
        ax.set_title(
            f"{row['dataset']} ({row['modality']})\nL={int(row['label'])} · {mask_tag}",
            fontsize=11.5,
            fontweight="bold",
            pad=5,
        )
        ax.axis("off")

    fig.suptitle(
        "Representative Preprocessed Scans & Ground-Truth Segmentation Overlays (8 Cohorts, 5 Modalities)",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(FIG_DIR / "data_samples.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved data_samples.png with mask overlays")


if __name__ == "__main__":
    df = pd.read_parquet(MANIFEST)
    plot_count_charts(df)
    plot_data_samples_with_masks(df)
