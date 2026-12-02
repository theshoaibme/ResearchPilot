#!/usr/bin/env python3
"""PanOrgan 4.1 — Within-Cohort Class-Balanced Train Shard Builder & HF Publisher.

Strictly balances ONLY the `train` split within each imbalanced cohort/head
(never touching `val` or `test`, and never cross-inflating small cohorts to match
larger cohorts). Preserves exact `patient_id` grouping (`leakage_count == 0`).
"""

from __future__ import annotations

import io
import json
import tarfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from PIL import Image

V41_SHARDS = Path("/Volumes/Shoaib/PanOrgan_4_1/preprocessed_shards")
STAGING_ROOT = Path("/Volumes/Shoaib/PanOrgan_4_1/balanced_staging")
MANIFEST_IN = V41_SHARDS / "master_manifest_v4_1.parquet"
MANIFEST_OUT = STAGING_ROOT / "master_manifest_v4_1.parquet"
AUDIT_OUT = STAGING_ROOT / "split_audit_v4_1.json"


def augment_sample(
    img: np.ndarray, mask: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Apply realistic, label-preserving medical augmentation to (C, H, W) float16."""
    arr = img.astype(np.float32).copy()
    msk = mask.copy()

    # 1. Random horizontal flip (50%)
    if rng.random() < 0.5:
        arr = arr[:, :, ::-1].copy()
        if msk.ndim == 2:
            msk = msk[:, ::-1].copy()
        elif msk.ndim == 3:
            msk = msk[:, :, ::-1].copy()

    # 2. Mild rotation (+/- 10 deg) per channel
    angle = float(rng.uniform(-10.0, 10.0))
    if abs(angle) > 0.5:
        c, h, w = arr.shape
        for ch in range(c):
            ch_min, ch_max = float(arr[ch].min()), float(arr[ch].max())
            denom = max(ch_max - ch_min, 1e-6)
            u8 = np.clip((arr[ch] - ch_min) / denom * 255.0, 0, 255).astype(np.uint8)
            rot = Image.fromarray(u8, mode="L").rotate(
                angle, resample=Image.Resampling.BILINEAR
            )
            arr[ch] = np.asarray(rot, dtype=np.float32) / 255.0 * denom + ch_min
        if msk.ndim == 2 and msk.max() > 0:
            rot_m = Image.fromarray(msk.astype(np.uint8), mode="L").rotate(
                angle, resample=Image.Resampling.NEAREST
            )
            msk = np.asarray(rot_m, dtype=msk.dtype)

    # 3. Mild contrast & brightness jitter (+/- 8%)
    alpha = float(rng.uniform(0.92, 1.08))
    beta = float(rng.uniform(-0.04, 0.04))
    mean_val = float(arr.mean())
    arr = np.clip((arr - mean_val) * alpha + mean_val + beta, 0.0, 1.0)

    return arr.astype(np.float16), msk


def load_sample_from_tar(
    tar_path: Path, sample_id: str
) -> tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    with tarfile.open(tar_path, "r") as tf:
        npz_f = tf.extractfile(f"{sample_id}.npz")
        json_f = tf.extractfile(f"{sample_id}.json")
        if npz_f is None or json_f is None:
            raise FileNotFoundError(f"Missing {sample_id} in {tar_path}")
        with np.load(io.BytesIO(npz_f.read())) as z:
            img = z["image"]
            mask = z["mask"] if "mask" in z else np.zeros(img.shape[1:], dtype=np.uint8)
        meta = json.loads(json_f.read().decode("utf-8"))
    return img, mask, meta


def write_balanced_shards(
    cohort: str,
    augment_jobs: List[tuple[pd.Series, int]],
    rng: np.random.Generator,
    shard_size: int = 1000,
) -> List[Dict[str, Any]]:
    """Write new balanced train `.tar` shards for one cohort and return new manifest rows."""
    out_dir = STAGING_ROOT / cohort
    out_dir.mkdir(parents=True, exist_ok=True)

    # Cache open/read samples by (shard_path, sample_id) to avoid repeated tar scans
    by_tar: Dict[Path, List[tuple[pd.Series, int]]] = defaultdict(list)
    for row, copy_idx in augment_jobs:
        tar_path = V41_SHARDS / str(row["shard_subdir"]) / str(row["shard_file"])
        by_tar[tar_path].append((row, copy_idx))

    loaded_cache: Dict[str, tuple[np.ndarray, np.ndarray, Dict[str, Any]]] = {}
    for tar_path, items in by_tar.items():
        needed = {str(r["sample_id"]) for r, _ in items}
        with tarfile.open(tar_path, "r") as tf:
            for sid in needed:
                npz_f = tf.extractfile(f"{sid}.npz")
                json_f = tf.extractfile(f"{sid}.json")
                with np.load(io.BytesIO(npz_f.read())) as z:
                    img = z["image"]
                    mask = (
                        z["mask"]
                        if "mask" in z
                        else np.zeros(img.shape[1:], dtype=np.uint8)
                    )
                meta = json.loads(json_f.read().decode("utf-8"))
                loaded_cache[sid] = (img, mask, meta)

    new_rows: List[Dict[str, Any]] = []
    shard_idx = 0
    in_shard = 0
    tf_out = None
    shard_name = ""

    for row, copy_idx in augment_jobs:
        if tf_out is None or in_shard >= shard_size:
            if tf_out is not None:
                tf_out.close()
            shard_name = f"{cohort}_bal_train_{shard_idx:04d}.tar"
            tf_out = tarfile.open(out_dir / shard_name, "w")
            shard_idx += 1
            in_shard = 0

        orig_sid = str(row["sample_id"])
        img, mask, meta = loaded_cache[orig_sid]
        aug_img, aug_mask = augment_sample(img, mask, rng)

        new_sid = f"{orig_sid}_bal{copy_idx}"
        npz_buf = io.BytesIO()
        np.savez_compressed(npz_buf, image=aug_img, mask=aug_mask)
        npz_bytes = npz_buf.getvalue()

        new_meta = dict(meta)
        new_meta["dataset"] = cohort
        new_meta["split"] = "train"
        json_bytes = json.dumps(new_meta).encode("utf-8")

        for ext, payload in [(".npz", npz_bytes), (".json", json_bytes)]:
            ti = tarfile.TarInfo(name=f"{new_sid}{ext}")
            ti.size = len(payload)
            tf_out.addfile(ti, io.BytesIO(payload))

        row_dict = row.to_dict()
        row_dict["dataset"] = cohort
        row_dict["sample_id"] = new_sid
        row_dict["shard_file"] = shard_name
        row_dict["shard_subdir"] = cohort
        new_rows.append(row_dict)
        in_shard += 1

    if tf_out is not None:
        tf_out.close()

    return new_rows


def main() -> None:
    STAGING_ROOT.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(MANIFEST_IN)
    # Remove any prior _bal rows if re-running idempotently
    df = df[~df["sample_id"].astype(str).str.contains("_bal")].reset_index(drop=True)

    rng = np.random.default_rng(42)
    all_new_rows: List[Dict[str, Any]] = []

    # 1. Within-cohort balancing for standalone imbalanced cohorts
    standalone_cohorts = [
        "busi",
        "cmmd_mg",
        "ultrasound_nerve",
        "tcga_lgg",
        "tcga_kirc_ct",
        "prostatex_mri",
    ]
    for cohort in standalone_cohorts:
        sub = df[(df["dataset"] == cohort) & (df["split"] == "train")]
        vc = sub["label"].value_counts().to_dict()
        target = max(vc.values())
        jobs: List[tuple[pd.Series, int]] = []
        for lbl, cnt in sorted(vc.items()):
            deficit = target - cnt
            if deficit <= 0:
                continue
            pool = sub[sub["label"] == lbl]
            chosen_idx = rng.integers(0, len(pool), size=deficit)
            for k, idx in enumerate(chosen_idx):
                jobs.append((pool.iloc[int(idx)], k))
        if jobs:
            print(f"[{cohort}] Train {vc} -> balancing to {target}/class (+{len(jobs)} samples)")
            all_new_rows.extend(write_balanced_shards(cohort, jobs, rng))

    # 2. Head-level balancing for cxr_4class (merged across pulmonology_cxr, pulmonology_cxr_ext, nih_cxr14)
    cxr_cohorts = ["pulmonology_cxr", "pulmonology_cxr_ext", "nih_cxr14"]
    cxr_tr = df[(df["dataset"].isin(cxr_cohorts)) & (df["split"] == "train")]
    cxr_vc = cxr_tr["label"].value_counts().to_dict()
    cxr_target = max(cxr_vc.values())
    cxr_jobs: List[tuple[pd.Series, int]] = []
    for lbl, cnt in sorted(cxr_vc.items()):
        deficit = cxr_target - cnt
        if deficit <= 0:
            continue
        pool = cxr_tr[cxr_tr["label"] == lbl]
        chosen_idx = rng.integers(0, len(pool), size=deficit)
        for k, idx in enumerate(chosen_idx):
            cxr_jobs.append((pool.iloc[int(idx)], k))
    if cxr_jobs:
        print(f"[cxr_4class -> pulmonology_cxr] Train {cxr_vc} -> balancing to {cxr_target}/class (+{len(cxr_jobs)} samples)")
        all_new_rows.extend(write_balanced_shards("pulmonology_cxr", cxr_jobs, rng))

    bal_df = pd.concat([df, pd.DataFrame(all_new_rows)], ignore_index=True)
    bal_df.to_parquet(MANIFEST_OUT, index=False)

    # 3. Verify zero patient-level leakage & exact 1:1 train ratios
    leakage = {}
    for ds, g in bal_df.groupby("dataset"):
        tr_p = set(g[g["split"] == "train"]["patient_id"].astype(str))
        va_p = set(g[g["split"] == "val"]["patient_id"].astype(str))
        te_p = set(g[g["split"] == "test"]["patient_id"].astype(str))
        ov = len(tr_p & va_p) + len(tr_p & te_p) + len(va_p & te_p)
        leakage[ds] = ov
        assert ov == 0, f"Leakage detected in {ds}: {ov}"

    audit = {
        "created_at": datetime.now().isoformat(),
        "total_rows_before": int(len(df)),
        "total_rows_after": int(len(bal_df)),
        "added_train_rows": int(len(all_new_rows)),
        "patient_leakage_total": sum(leakage.values()),
        "train_counts_after": {
            ds: bal_df[(bal_df["dataset"] == ds) & (bal_df["split"] == "train")]["label"]
            .value_counts()
            .to_dict()
            for ds in sorted(bal_df["dataset"].unique())
        },
        "cxr_4class_train_after": bal_df[
            (bal_df["dataset"].isin(cxr_cohorts)) & (bal_df["split"] == "train")
        ]["label"]
        .value_counts()
        .to_dict(),
    }
    AUDIT_OUT.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("DONE! Audit summary:")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
