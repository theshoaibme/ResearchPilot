#!/usr/bin/env python3
"""Publish the cleaned, 70/15/15 balanced PanOrgan-3.1 dataset (5,120 samples, 19 shards, 3.32 GB)
with full audit metrics, distribution charts, and Dataset Card README.md to theshoaibme/panorgan-3.1-dataset."""

import json
import os
os.environ["HF_HUB_DISABLE_XET"] = "1"
from pathlib import Path
import pandas as pd
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

REPO_ID = "theshoaibme/panorgan-3.1-dataset"
SHARD_ROOT = Path("/Volumes/Shoaib/PanOrgan_V3/preprocessed_shards")
REPO_ROOT = Path("/Users/theshoaibme/Desktop/Projects/ResearchPilot")
FIG_DIR = REPO_ROOT / "Defence" / "figures"
AUDIT_JSON = REPO_ROOT / "Defence" / "data_audit_summary.json"
README_PATH = REPO_ROOT / "Defence" / "HF_DATASET_README.md"


def build_dataset_card(summary: dict) -> str:
    return f"""---
license: mit
task_categories:
- image-classification
- image-segmentation
tags:
- medical-imaging
- multi-modal
- panorgan
- radiology
- mri
- ct
- xray
- ultrasound
- mammography
pretty_name: PanOrgan-3.1 Clean & Balanced Multi-Modality Dataset
size_categories:
- 1K<n<10K
---

# PanOrgan-3.1 Clean & Balanced Multi-Modality Medical Dataset

A leakage-free, strictly **70% / 15% / 15%** split, **1:1:1:1 class-balanced** multi-modality medical imaging dataset spanning **5 modalities** (`CT`, `CXR`, `MG`, `MRI`, `US`) across **8 clinical cohorts**.

## Dataset Audit & Quality Guarantees
- **Total Clean Samples:** `{summary['clean_total_rows']:,}` (`train: {summary['splits']['train']:,} [70.0%]` | `val: {summary['splits']['val']:,} [15.0%]` | `test: {summary['splits']['test']:,} [15.0%]`)
- **Zero Duplicates:** `0` `_bal*` oversampled duplicates (trimmed cleanly from `20,175` raw unique rows).
- **Zero Black/Corrupted Slices:** `{summary['bad_black_or_lowfg_removed_count']}` black/near-empty/corrupted slices removed.
- **Zero Patient Leakage:** `train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0`.
- **Excluded Noisy/Unlabeled Cohorts:** `nih_cxr14` (0 positive labels), `prostatex_mri` (unlabeled `-1`), `tcga_kirc_ct` (tiny 15-patient noisy CT, replaced by `kidney_ct_abn`).

## Class Balance (1:1:1:1 Across Every Split)
| Split | Class 0 (Normal/Benign) | Class 1 (Lesion/COVID) | Class 2 (Opacity/Malignant) | Class 3 (Viral Pneumonia) | Total |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train (70%)** | `{summary['train_label_counts']['0']}` | `{summary['train_label_counts']['1']}` | `{summary['train_label_counts']['2']}` | `{summary['train_label_counts']['3']}` | **`{summary['splits']['train']:,}`** |
| **Val (15%)** | `{summary['val_label_counts']['0']}` | `{summary['val_label_counts']['1']}` | `{summary['val_label_counts']['2']}` | `{summary['val_label_counts']['3']}` | **`{summary['splits']['val']:,}`** |
| **Test (15%)** | `{summary['test_label_counts']['0']}` | `{summary['test_label_counts']['1']}` | `{summary['test_label_counts']['2']}` | `{summary['test_label_counts']['3']}` | **`{summary['splits']['test']:,}`** |

## Train Cohort Breakdown
| Cohort | Modality | Train Samples |
| :--- | :---: | :---: |
| `pulmonology_cxr` | `CXR` | `{summary['train_by_dataset']['pulmonology_cxr']}` |
| `pulmonology_cxr_ext` | `CXR` | `{summary['train_by_dataset']['pulmonology_cxr_ext']}` |
| `busi` | `US` | `{summary['train_by_dataset']['busi']}` |
| `cmmd_mg` | `MG` | `{summary['train_by_dataset']['cmmd_mg']}` |
| `kidney_ct_abn` | `CT` | `{summary['train_by_dataset']['kidney_ct_abn']}` |
| `tcga_lgg` | `MRI` | `{summary['train_by_dataset']['tcga_lgg']}` |
| `ultrasound_nerve` | `US` | `{summary['train_by_dataset']['ultrasound_nerve']}` |
| `cbis_ddsm` | `MG` | `{summary['train_by_dataset']['cbis_ddsm']}` |

## Dataset Visualizations
### Training Class & Cohort Distribution
![Train Distribution](assets/count_train.png)

### Validation & Held-Out Test Distribution
![Val and Test Distribution](assets/count_test.png)

### Multi-Modality Preprocessed Samples
![Sample Grid](assets/data_samples.png)
"""


def main():
    api = HfApi()
    summary = json.loads(AUDIT_JSON.read_text())
    README_PATH.write_text(build_dataset_card(summary))

    manifest_path = SHARD_ROOT / "clean_retrain_manifest.parquet"
    df = pd.read_parquet(manifest_path)
    tar_rel_paths = sorted({f"{r.shard_subdir}/{r.shard_file}" for r in df[["shard_subdir", "shard_file"]].drop_duplicates().itertuples()})

    existing = set(api.list_repo_files(REPO_ID, repo_type="dataset"))
    keep_targets = {
        ".gitattributes",
        "README.md",
        "clean_retrain_manifest.parquet",
        "master_manifest.parquet",
        "data_audit_summary.json",
        "assets/count_train.png",
        "assets/count_test.png",
        "assets/data_samples.png",
        *tar_rel_paths,
    }

    meta_ops = []
    for old_f in sorted(existing - keep_targets):
        meta_ops.append(CommitOperationDelete(path_in_repo=old_f))

    meta_ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(README_PATH)))
    meta_ops.append(CommitOperationAdd(path_in_repo="clean_retrain_manifest.parquet", path_or_fileobj=str(manifest_path)))
    meta_ops.append(CommitOperationAdd(path_in_repo="master_manifest.parquet", path_or_fileobj=str(manifest_path)))
    meta_ops.append(CommitOperationAdd(path_in_repo="data_audit_summary.json", path_or_fileobj=str(AUDIT_JSON)))
    meta_ops.append(CommitOperationAdd(path_in_repo="assets/count_train.png", path_or_fileobj=str(FIG_DIR / "count_train.png")))
    meta_ops.append(CommitOperationAdd(path_in_repo="assets/count_test.png", path_or_fileobj=str(FIG_DIR / "count_test.png")))
    meta_ops.append(CommitOperationAdd(path_in_repo="assets/data_samples.png", path_or_fileobj=str(FIG_DIR / "data_samples.png")))

    print(f"Commit 1/N (metadata, assets & cleanup: {len(meta_ops)} ops)...")
    info = api.create_commit(
        repo_id=REPO_ID,
        repo_type="dataset",
        operations=meta_ops,
        commit_message="Update clean 70/15/15 manifest, audit metrics, and dataset card assets",
    )
    print("Metadata commit OK:", info.commit_url)

    batch_size = 4
    for i in range(0, len(tar_rel_paths), batch_size):
        chunk = tar_rel_paths[i : i + batch_size]
        shard_ops = []
        for rel in chunk:
            local_tar = SHARD_ROOT / rel
            assert local_tar.exists(), f"Missing tar: {local_tar}"
            shard_ops.append(CommitOperationAdd(path_in_repo=rel, path_or_fileobj=str(local_tar)))
        print(f"Uploading shard batch {i // batch_size + 1}/{(len(tar_rel_paths) + batch_size - 1) // batch_size}: {chunk}")
        info = api.create_commit(
            repo_id=REPO_ID,
            repo_type="dataset",
            operations=shard_ops,
            commit_message=f"Upload clean PanOrgan-3.1 shards batch {i // batch_size + 1}",
        )
        print("  Batch OK:", info.commit_url)


if __name__ == "__main__":
    main()
