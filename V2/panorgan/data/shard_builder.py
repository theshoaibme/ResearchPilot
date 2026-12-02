"""Strict patient-level splitting, automated leakage verification, and 256 MB shard packing."""

from __future__ import annotations

import io
import json
import tarfile
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold


class PatientLeakageError(RuntimeError):
    """Raised whenever any patient_id appears in more than one split."""


def verify_zero_patient_overlap(df: pd.DataFrame, dataset_col: str = "dataset") -> Dict[str, Dict[str, int]]:
    """Enforce zero patient overlap across train / validation / test / external_test splits.

    Raises PatientLeakageError immediately if any patient_id crosses split boundaries.
    """
    audit: Dict[str, Dict[str, int]] = {}
    required = {"patient_id", "split", dataset_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest missing required columns: {missing}")

    for ds_name, group in df.groupby(dataset_col):
        splits = {
            sp: set(sub["patient_id"].astype(str).unique().tolist())
            for sp, sub in group.groupby("split")
        }
        split_names = sorted(splits.keys())
        for i in range(len(split_names)):
            for j in range(i + 1, len(split_names)):
                s1, s2 = split_names[i], split_names[j]
                overlap = splits[s1].intersection(splits[s2])
                if overlap:
                    sample_ids = sorted(list(overlap))[:5]
                    raise PatientLeakageError(
                        f"PATIENT LEAKAGE in '{ds_name}' between '{s1}' and '{s2}': "
                        f"{len(overlap)} overlapping patients (e.g. {sample_ids})"
                    )
        audit[str(ds_name)] = {
            **{f"{sp}_patients": len(pids) for sp, pids in splits.items()},
            **{f"{sp}_samples": int((group["split"] == sp).sum()) for sp in split_names},
            "leakage_count": 0,
        }
    return audit


def build_patient_splits(
    df: pd.DataFrame,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign strictly patient-disjoint train / val / test splits.

    Honors pre-existing official splits ('test', 'external_test') when present;
    splits remaining train_val patients using StratifiedGroupKFold or GroupShuffleSplit.
    """
    df = df.copy()
    df["split"] = "unassigned"

    if "official_split" in df.columns:
        ext_mask = df["official_split"] == "external_test"
        df.loc[ext_mask, "split"] = "external_test"
        off_test_mask = df["official_split"] == "test"
        df.loc[off_test_mask, "split"] = "test"

    remaining = df[df["split"] == "unassigned"].copy()
    if remaining.empty:
        verify_zero_patient_overlap(df)
        return df

    has_official_test = bool((df["split"] == "test").any())
    groups = remaining["patient_id"].astype(str).values
    unique_groups = np.unique(groups)

    if len(unique_groups) < 3:
        df.loc[remaining.index, "split"] = "train"
        verify_zero_patient_overlap(df)
        return df

    labels = (
        remaining["label"].fillna(0).astype(int).values
        if "label" in remaining.columns
        else np.zeros(len(remaining), dtype=int)
    )
    can_stratify = len(np.unique(labels)) > 1 and len(unique_groups) >= 5

    if has_official_test:
        # Only need train vs val split from remaining patients
        if can_stratify:
            n_splits = max(2, int(round(1.0 / max(val_ratio, 0.1))))
            n_splits = min(n_splits, len(unique_groups))
            sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            train_pos, val_pos = next(sgkf.split(remaining, labels, groups))
        else:
            gss = GroupShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
            train_pos, val_pos = next(gss.split(remaining, labels, groups))
        df.loc[remaining.index[train_pos], "split"] = "train"
        df.loc[remaining.index[val_pos], "split"] = "val"
    else:
        holdout_ratio = val_ratio + test_ratio
        if can_stratify:
            n_splits = max(3, int(round(1.0 / max(holdout_ratio, 0.2))))
            n_splits = min(n_splits, len(unique_groups))
            sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            train_pos, temp_pos = next(sgkf.split(remaining, labels, groups))
        else:
            gss = GroupShuffleSplit(n_splits=1, test_size=holdout_ratio, random_state=seed)
            train_pos, temp_pos = next(gss.split(remaining, labels, groups))

        df.loc[remaining.index[train_pos], "split"] = "train"
        temp_df = remaining.iloc[temp_pos]
        temp_groups = temp_df["patient_id"].astype(str).values
        if len(np.unique(temp_groups)) >= 2:
            rel_test = test_ratio / max(holdout_ratio, 1e-6)
            gss2 = GroupShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed)
            v_pos, t_pos = next(gss2.split(temp_df, groups=temp_groups))
            df.loc[temp_df.index[v_pos], "split"] = "val"
            df.loc[temp_df.index[t_pos], "split"] = "test"
        else:
            df.loc[temp_df.index, "split"] = "val"

    verify_zero_patient_overlap(df)
    return df


def write_dataset_shards(
    samples: Iterable[Dict[str, object]],
    output_dir: Path,
    shard_prefix: str,
    max_shard_bytes: int = 256 * 1024 * 1024,
) -> List[Dict[str, object]]:
    """Pack harmonized numpy samples into sequential uncompressed .tar shards (<=256 MB each).

    Each sample dict must contain:
      - 'sample_id': str
      - 'image': np.ndarray (float16/float32)
      - 'mask': Optional[np.ndarray] (uint8)
      - 'meta': Dict (JSON-serializable clinical/physics metadata)
    Returns manifest rows recording exact shard_file and sample_id for fast streaming.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: List[Dict[str, object]] = []

    shard_idx = 0
    current_bytes = 0
    current_tar: Optional[tarfile.TarFile] = None
    current_shard_name = ""

    def _open_new_shard() -> None:
        nonlocal shard_idx, current_bytes, current_tar, current_shard_name
        if current_tar is not None:
            current_tar.close()
        current_shard_name = f"{shard_prefix}_shard_{shard_idx:04d}.tar"
        current_tar = tarfile.open(output_dir / current_shard_name, mode="w")
        shard_idx += 1
        current_bytes = 0

    for item in samples:
        sid = str(item["sample_id"])
        img_arr = np.asarray(item["image"], dtype=np.float16)
        mask_arr = item.get("mask")
        meta = dict(item["meta"])

        buf = io.BytesIO()
        if mask_arr is not None:
            np.savez_compressed(
                buf,
                image=img_arr,
                mask=np.asarray(mask_arr, dtype=np.uint8),
            )
        else:
            np.savez_compressed(buf, image=img_arr)
        npz_bytes = buf.getvalue()
        meta_bytes = json.dumps(meta).encode("utf-8")
        entry_size = len(npz_bytes) + len(meta_bytes) + 1024

        if current_tar is None or (current_bytes > 0 and current_bytes + entry_size > max_shard_bytes):
            _open_new_shard()

        assert current_tar is not None
        npz_info = tarfile.TarInfo(name=f"{sid}.npz")
        npz_info.size = len(npz_bytes)
        current_tar.addfile(npz_info, io.BytesIO(npz_bytes))

        json_info = tarfile.TarInfo(name=f"{sid}.json")
        json_info.size = len(meta_bytes)
        current_tar.addfile(json_info, io.BytesIO(meta_bytes))

        current_bytes += entry_size
        manifest_rows.append(
            {
                **meta,
                "sample_id": sid,
                "shard_file": str((output_dir / current_shard_name).name),
                "shard_subdir": output_dir.name,
            }
        )

    if current_tar is not None:
        current_tar.close()

    return manifest_rows
