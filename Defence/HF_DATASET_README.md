---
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
configs:
  - config_name: default
    data_files:
      - split: train
        path: data/train.parquet
      - split: validation
        path: data/validation.parquet
      - split: test
        path: data/test.parquet
size_categories:
- 1K<n<10K
---

# PanOrgan-3.1 Clean & Balanced Multi-Modality Medical Dataset

A leakage-free, strictly **70% / 15% / 15%** split, **1:1:1:1 class-balanced** multi-modality medical imaging dataset spanning **5 modalities** (`CT`, `CXR`, `MG`, `MRI`, `US`) across **8 clinical cohorts**.

## Dataset Audit & Quality Guarantees
- **Total Clean Samples:** `5,120` (`train: 3,584 [70.0%]` | `val: 768 [15.0%]` | `test: 768 [15.0%]`)
- **Zero Duplicates:** `0` `_bal*` oversampled duplicates (trimmed cleanly from `20,175` raw unique rows).
- **Zero Black/Corrupted Slices:** `48` black/near-empty/corrupted slices removed.
- **Zero Patient Leakage:** `train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0`.
- **Excluded Noisy/Unlabeled Cohorts:** `nih_cxr14` (0 positive labels), `prostatex_mri` (unlabeled `-1`), `tcga_kirc_ct` (tiny 15-patient noisy CT, replaced by `kidney_ct_abn`).

## Class Balance (1:1:1:1 Across Every Split)
| Split | Class 0 (Normal/Benign) | Class 1 (Lesion/COVID) | Class 2 (Opacity/Malignant) | Class 3 (Viral Pneumonia) | Total |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train (70%)** | `896` | `896` | `896` | `896` | **`3,584`** |
| **Val (15%)** | `192` | `192` | `192` | `192` | **`768`** |
| **Test (15%)** | `192` | `192` | `192` | `192` | **`768`** |

## Train Cohort Breakdown
| Cohort | Modality | Train Samples |
| :--- | :---: | :---: |
| `pulmonology_cxr` | `CXR` | `977` |
| `pulmonology_cxr_ext` | `CXR` | `999` |
| `busi` | `US` | `341` |
| `cmmd_mg` | `MG` | `310` |
| `kidney_ct_abn` | `CT` | `310` |
| `tcga_lgg` | `MRI` | `308` |
| `ultrasound_nerve` | `US` | `308` |
| `cbis_ddsm` | `MG` | `31` |

## Dataset Visualizations
### Training Class & Cohort Distribution
![Train Distribution](assets/count_train.png)

### Validation & Held-Out Test Distribution
![Val and Test Distribution](assets/count_test.png)

### Multi-Modality Preprocessed Samples
![Sample Grid](assets/data_samples.png)
