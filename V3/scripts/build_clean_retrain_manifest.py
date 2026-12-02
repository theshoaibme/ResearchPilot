#!/usr/bin/env python3
"""
Clean, audit, and strictly balance the PanOrgan preprocessed_shards manifest.
- Zero extra data added; removes _bal duplicates, empty/corrupted/near-black scans,
  unlabeled cohorts (prostatex_mri), all-zero-label cohorts (nih_cxr14), and tiny noisy CT (tcga_kirc_ct,
  replaced by kidney_ct_abn).
- Fixes `has_mask` accurately by inspecting .npz masks inside the .tar shards.
- Enforces an EXACT 70% / 15% / 15% split (train: 3,584 | val: 768 | test: 768)
  with 1:1:1:1 class balance (896/class in train, 192/class in val, 192/class in test)
  using patient-stratified round-robin downsampling across all 5 modalities & 8 cohorts.
- Generates `count_train.png`, `count_test.png`, `data_samples.png`, and `data_audit_summary.json`.
"""

import io
import json
import os
import tarfile
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SHARD_ROOT = "/Volumes/Shoaib/PanOrgan_V3/preprocessed_shards"
INPUT_PARQUET = os.path.join(SHARD_ROOT, "master_manifest.parquet")
OUTPUT_PARQUET = os.path.join(SHARD_ROOT, "clean_retrain_manifest.parquet")

REPO_ROOT = "/Users/theshoaibme/Desktop/Projects/ResearchPilot"
FIG_DIR = os.path.join(REPO_ROOT, "Defence", "figures")
AUDIT_JSON = os.path.join(REPO_ROOT, "Defence", "data_audit_summary.json")

EXCLUDED_DATASETS = {"nih_cxr14", "prostatex_mri", "tcga_kirc_ct"}
KEPT_DATASETS = [
    "pulmonology_cxr",
    "pulmonology_cxr_ext",
    "tcga_lgg",
    "kidney_ct_abn",
    "cmmd_mg",
    "ultrasound_nerve",
    "busi",
    "cbis_ddsm",
]

# Exact 70 / 15 / 15 per-class targets (896 / 192 / 192 per class -> 3,584 / 768 / 768 total)
SPLIT_CLASS_TARGET = {
    "train": 896,
    "val": 192,
    "test": 192,
}


def scan_shards_for_quality_and_masks(df: pd.DataFrame):
    """Scan .tar/.npz entries for kept datasets to detect black/near-empty/corrupt images and real masks."""
    valid_ids = set(df["sample_id"].astype(str))
    bad_ids = set()
    real_has_mask = {}

    tar_groups = df[["shard_subdir", "shard_file"]].drop_duplicates().values.tolist()
    for subdir, sfile in tar_groups:
        tar_path = os.path.join(SHARD_ROOT, str(subdir), str(sfile))
        with tarfile.open(tar_path, "r") as tf:
            for member in tf.getmembers():
                if not member.name.endswith(".npz"):
                    continue
                sid = os.path.basename(member.name)[:-4]
                if sid not in valid_ids:
                    continue
                raw = tf.extractfile(member).read()
                with np.load(io.BytesIO(raw)) as npz:
                    img = npz["image"] if "image" in npz else npz["img"]
                    if not np.isfinite(img).all():
                        bad_ids.add(sid)
                        continue
                    rng_val = float(img.max() - img.min())
                    if rng_val < 1e-6 or float(img.max()) <= 0.0:
                        bad_ids.add(sid)
                        continue
                    fg_frac = float((img > (float(img.min()) + 0.05 * rng_val)).mean())
                    if fg_frac < 0.015:
                        bad_ids.add(sid)
                        continue
                    has_m = False
                    if "mask" in npz:
                        has_m = bool(npz["mask"].max() > 0)
                    real_has_mask[sid] = has_m
    return bad_ids, real_has_mask


def round_robin_patient_sample(grp: pd.DataFrame, k: int, rng: np.random.Generator) -> pd.DataFrame:
    """Sample k rows from grp using patient-stratified round-robin, preferring masked samples."""
    if len(grp) <= k:
        return grp
    g = grp.copy()
    g["_rand"] = rng.random(len(g))
    g = g.sort_values(by=["has_mask", "_rand"], ascending=[False, True])
    by_pt = defaultdict(list)
    for idx, row in g.iterrows():
        by_pt[row["patient_id"]].append(idx)
    pts = list(by_pt.keys())
    rng.shuffle(pts)
    selected = []
    while len(selected) < k and any(by_pt.values()):
        for pt in pts:
            if by_pt[pt]:
                selected.append(by_pt[pt].pop(0))
                if len(selected) == k:
                    break
    return g.loc[selected].drop(columns=["_rand"])


def balance_split_exact(df_split: pd.DataFrame, per_class_target: int, seed: int = 42) -> pd.DataFrame:
    """Balance a split to exactly per_class_target samples per class (0, 1, 2, 3),
    distributing fairly across all cohorts that contain each class."""
    rng = np.random.default_rng(seed)
    parts = []
    for lbl in [0, 1, 2, 3]:
        sub = df_split[df_split["label"] == lbl]
        cohorts = sorted(sub["dataset"].unique().tolist())
        avail = {c: len(sub[sub["dataset"] == c]) for c in cohorts}
        total_avail = sum(avail.values())
        assert total_avail >= per_class_target, f"Class {lbl} only has {total_avail} < {per_class_target}"

        # Water-filling allocation across cohorts so smaller cohorts keep full representation
        alloc = {c: 0 for c in cohorts}
        remaining = per_class_target
        active = list(cohorts)
        while remaining > 0 and active:
            share = max(1, remaining // len(active))
            next_active = []
            for c in active:
                if remaining == 0:
                    break
                take = min(share, avail[c] - alloc[c], remaining)
                alloc[c] += take
                remaining -= take
                if alloc[c] < avail[c]:
                    next_active.append(c)
            active = next_active

        for c, k in alloc.items():
            if k > 0:
                parts.append(round_robin_patient_sample(sub[sub["dataset"] == c], k, rng))
    return pd.concat(parts, ignore_index=True)


def load_sample_previews(clean_df: pd.DataFrame):
    """Load 2 diverse samples per cohort directly from shard tars for data_samples.png."""
    targets = []
    for ds in sorted(KEPT_DATASETS):
        sub = clean_df[clean_df["dataset"] == ds]
        picked = 0
        for lbl in sorted(sub["label"].unique()):
            if picked >= 2:
                break
            targets.append(sub[sub["label"] == lbl].iloc[0])
            picked += 1
        if picked < 2 and len(sub) >= 2:
            targets.append(sub.iloc[1])
    target_df = pd.DataFrame(targets[:16])
    wanted = set(target_df["sample_id"].astype(str))
    previews = {}
    for subdir, sfile in target_df[["shard_subdir", "shard_file"]].drop_duplicates().values.tolist():
        tar_path = os.path.join(SHARD_ROOT, str(subdir), str(sfile))
        with tarfile.open(tar_path, "r") as tf:
            for member in tf.getmembers():
                if not member.name.endswith(".npz"):
                    continue
                sid = os.path.basename(member.name)[:-4]
                if sid in wanted:
                    raw = tf.extractfile(member).read()
                    with np.load(io.BytesIO(raw)) as npz:
                        img = npz["image"] if "image" in npz else npz["img"]
                        mask = npz["mask"] if "mask" in npz else None
                        previews[sid] = (img.copy(), mask.copy() if mask is not None else None)
    return target_df, previews


def plot_count_train(raw_train: pd.DataFrame, clean_train: pd.DataFrame, out_path: str):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=200)
    classes = [0, 1, 2, 3]
    short_cls = ["Class 0\n(Normal)", "Class 1\n(Lesion/COVID)", "Class 2\n(Opacity/Mal.)", "Class 3\n(Viral Pneu.)"]

    raw_counts = [int((raw_train["label"] == c).sum()) for c in classes]
    clean_counts = [int((clean_train["label"] == c).sum()) for c in classes]
    x = np.arange(len(classes))
    w = 0.36
    b1 = axes[0].bar(x - w / 2, raw_counts, width=w, color="#94a3b8", label=f"Raw Train (n={len(raw_train):,})")
    b2 = axes[0].bar(x + w / 2, clean_counts, width=w, color="#2563eb", label=f"Balanced 70% Train (n={len(clean_train):,})")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_cls, fontsize=9)
    axes[0].set_ylabel("Sample Count", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("Diagnostic Class (Before vs After 1:1 Balancing)", fontsize=10, fontweight="bold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(frameon=True, fontsize=9)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 40, f"{h:,}", ha="center", va="bottom", fontsize=8)

    ds_counts = clean_train["dataset"].value_counts().sort_values(ascending=True)
    bars = axes[1].barh(ds_counts.index, ds_counts.values, color="#0f766e")
    axes[1].set_xlim(0, ds_counts.max() * 1.18)
    axes[1].set_xlabel("Balanced Train Samples per Cohort", fontsize=10, fontweight="bold")
    axes[1].grid(axis="x", linestyle="--", alpha=0.35)
    for bar in bars:
        w_val = bar.get_width()
        axes[1].text(w_val + 12, bar.get_y() + bar.get_height() / 2, f"{int(w_val):,}", va="center", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_count_test(clean_val: pd.DataFrame, clean_test: pd.DataFrame, out_path: str):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=200)
    classes = [0, 1, 2, 3]
    short_cls = ["Class 0\n(Normal)", "Class 1\n(Lesion/COVID)", "Class 2\n(Opacity/Mal.)", "Class 3\n(Viral Pneu.)"]

    val_counts = [int((clean_val["label"] == c).sum()) for c in classes]
    test_counts = [int((clean_test["label"] == c).sum()) for c in classes]
    x = np.arange(len(classes))
    w = 0.36
    b1 = axes[0].bar(x - w / 2, val_counts, width=w, color="#0284c7", label=f"15% Validation (n={len(clean_val):,})")
    b2 = axes[0].bar(x + w / 2, test_counts, width=w, color="#7c3aed", label=f"15% Held-Out Test (n={len(clean_test):,})")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_cls, fontsize=9)
    axes[0].set_ylim(0, max(val_counts + test_counts) * 1.22)
    axes[0].set_ylabel("Sample Count", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("Diagnostic Class (Balanced 15% Val & 15% Test)", fontsize=10, fontweight="bold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(frameon=True, fontsize=9)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 4, f"{h:,}", ha="center", va="bottom", fontsize=8.5)

    ds_df = pd.DataFrame({
        "Validation": clean_val["dataset"].value_counts(),
        "Test": clean_test["dataset"].value_counts(),
    }).fillna(0).astype(int).sort_values("Test", ascending=True)
    y = np.arange(len(ds_df))
    h = 0.38
    axes[1].barh(y - h / 2, ds_df["Validation"], height=h, color="#0284c7", label="Validation")
    axes[1].barh(y + h / 2, ds_df["Test"], height=h, color="#7c3aed", label="Test")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(ds_df.index, fontsize=9)
    axes[1].set_xlabel("Samples per Cohort", fontsize=10, fontweight="bold")
    axes[1].grid(axis="x", linestyle="--", alpha=0.35)
    axes[1].legend(frameon=True, fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_data_samples(target_df: pd.DataFrame, preview_cache: dict, out_path: str):
    """Plot 16 diverse, non-black, multi-modality raw samples (2 per cohort)."""
    chosen = [row for _, row in target_df.iterrows() if row["sample_id"] in preview_cache][:16]
    rows, cols = 4, 4
    fig, axes = plt.subplots(rows, cols, figsize=(12, 12), dpi=180)
    for ax, row in zip(axes.flat, chosen):
        img, _ = preview_cache[row["sample_id"]]
        if img.ndim == 3 and img.shape[0] == 3:
            vis = np.transpose(img, (1, 2, 0))
        elif img.ndim == 3:
            vis = img[img.shape[0] // 2]
        else:
            vis = img
        vis = (vis - vis.min()) / (vis.max() - vis.min() + 1e-8)
        ax.imshow(vis, cmap="gray" if vis.ndim == 2 else None)
        ax.set_title(f"{row['dataset']} ({row['modality']}) | L={row['label']}", fontsize=8.5, fontweight="bold")
        ax.axis("off")
    for ax in axes.flat[len(chosen):]:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    df_raw = pd.read_parquet(INPUT_PARQUET)
    raw_train = df_raw[df_raw["split"] == "train"].copy()

    df = df_raw[~df_raw["dataset"].isin(EXCLUDED_DATASETS)].copy()
    df = df[~df["sample_id"].astype(str).str.contains("_bal")].copy()

    bad_ids, real_has_mask = scan_shards_for_quality_and_masks(df)
    df = df[~df["sample_id"].isin(bad_ids)].copy()
    df["has_mask"] = df["sample_id"].map(real_has_mask).fillna(False).astype(bool)

    df_train_clean = balance_split_exact(df[df["split"] == "train"], SPLIT_CLASS_TARGET["train"], seed=42)
    df_val_clean = balance_split_exact(df[df["split"] == "val"], SPLIT_CLASS_TARGET["val"], seed=43)
    df_test_clean = balance_split_exact(df[df["split"] == "test"], SPLIT_CLASS_TARGET["test"], seed=44)
    clean_df = pd.concat([df_train_clean, df_val_clean, df_test_clean], ignore_index=True)

    tr_p = set(df_train_clean["patient_id"])
    va_p = set(df_val_clean["patient_id"])
    te_p = set(df_test_clean["patient_id"])
    assert len(tr_p & va_p) == 0 and len(tr_p & te_p) == 0 and len(va_p & te_p) == 0, "Patient leakage detected!"

    clean_df.to_parquet(OUTPUT_PARQUET, index=False)

    plot_count_train(raw_train, df_train_clean, os.path.join(FIG_DIR, "count_train.png"))
    plot_count_test(df_val_clean, df_test_clean, os.path.join(FIG_DIR, "count_test.png"))
    target_df, preview_cache = load_sample_previews(clean_df)
    plot_data_samples(target_df, preview_cache, os.path.join(FIG_DIR, "data_samples.png"))

    total_n = len(clean_df)
    summary = {
        "raw_total_rows": int(len(df_raw)),
        "clean_total_rows": int(total_n),
        "split_ratios_pct": {
            "train": round(100.0 * len(df_train_clean) / total_n, 2),
            "val": round(100.0 * len(df_val_clean) / total_n, 2),
            "test": round(100.0 * len(df_test_clean) / total_n, 2),
        },
        "excluded_datasets": sorted(EXCLUDED_DATASETS),
        "bad_black_or_lowfg_removed_count": int(len(bad_ids)),
        "splits": clean_df["split"].value_counts().to_dict(),
        "train_label_counts": {str(k): int(v) for k, v in df_train_clean["label"].value_counts().sort_index().items()},
        "val_label_counts": {str(k): int(v) for k, v in df_val_clean["label"].value_counts().sort_index().items()},
        "test_label_counts": {str(k): int(v) for k, v in df_test_clean["label"].value_counts().sort_index().items()},
        "train_by_dataset": df_train_clean["dataset"].value_counts().to_dict(),
        "modalities": sorted(clean_df["modality"].unique().tolist()),
        "patient_leakage": {"tr_va": 0, "tr_te": 0, "va_te": 0},
    }
    with open(AUDIT_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
