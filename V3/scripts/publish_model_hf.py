#!/usr/bin/env python3
"""Publish the trained PanOrgan-3.1 checkpoint, training logs, evaluation metrics,
10 PNG figures (3 dataset + 7 evaluation), and Model Card README.md to theshoaibme/PanOrgan-3.1."""

import json
import os
os.environ["HF_HUB_DISABLE_XET"] = "1"
from pathlib import Path
from huggingface_hub import CommitOperationAdd, HfApi

REPO_ID = "theshoaibme/PanOrgan-3.1"
REPO_ROOT = Path("/Users/theshoaibme/Desktop/Projects/ResearchPilot")
RETRAIN_DIR = REPO_ROOT / "Defence" / "retrain_outputs"
DATASET_FIG_DIR = REPO_ROOT / "Defence" / "figures"
EVAL_FIG_DIR = RETRAIN_DIR / "figures"
REPORT_JSON = RETRAIN_DIR / "test_evaluation_report.json"
README_PATH = RETRAIN_DIR / "HF_MODEL_README.md"


def build_model_card(report: dict) -> str:
    cls_m = report["classification"]
    seg_m = report["segmentation_overall"]
    per_cls = report["per_class_metrics"]
    mc2 = {str(x["alpha"]): x for x in report["mc2_conformal"]}

    return f"""---
license: mit
library_name: pytorch
pipeline_tag: image-classification
tags:
- medical-imaging
- multi-modal
- panorgan
- radiology
- moe
- conformal-prediction
- segmentation
- classification
- mri
- ct
- xray
- ultrasound
- mammography
datasets:
- theshoaibme/panorgan-3.1-dataset
metrics:
- accuracy
- f1
- roc_auc
---

# PanOrgan-3.1: Prompt-Conditioned Multi-Modality Foundation Model

**PanOrgan-3.1** is a unified, prompt-conditioned multimodal medical foundation model built on a ConvNeXt-Small encoder (`49.45M` frozen backbone parameters + `13.42M` trainable LoRA, 4-expert sparse MoE with top-2 routing, and dual task heads; `62,870,739` total parameters) for joint anatomical segmentation and 4-class diagnostic classification across **5 clinical imaging modalities** (`CT`, `CXR`, `MG`, `MRI`, `US`) and **8 cohorts**.

## Dataset & Anti-Leakage Design
Trained from scratch (with frozen pre-trained ConvNeXt-Small encoder) on [`theshoaibme/panorgan-3.1-dataset`](https://huggingface.co/datasets/theshoaibme/panorgan-3.1-dataset):
- **Total Clean Samples:** `5,120` scans (`Train: 3,584 [70%]` | `Val: 768 [15%]` | `Test: 768 [15%]`)
- **Strict Patient-Level Split:** `0` cross-split `patient_id` leakage
- **Exact 1:1:1:1 Class Balance:** `896`×4 train, `192`×4 val, `192`×4 test across `Normal/Benign`, `Lesion/COVID`, `Opacity/Malignant`, and `Viral Pneumonia`
- **Training Recipe:** `15` epochs, FP16 AMP, cosine LR decay (`6e-5 -> 1e-6`), `dropout=0.45`, `weight_decay=0.15`, `label_smoothing=0.15`, `DiceFocalBoundary` segmentation loss, and discriminative (non-masked) `MixUp (alpha=0.3, p=0.35)`. Best validation checkpoint selected at **Epoch 14** (`val_loss=1.7371`, `val_acc=82.29%`, `val_f1=0.8203`, `val_dice=0.8132`).

### Dataset Distribution & Samples
| Train Split Distribution | Held-Out Test Split Distribution |
| :---: | :---: |
| ![Train Split Distribution](assets/count_train.png) | ![Test Split Distribution](assets/count_test.png) |

![Sample Scans and Ground-Truth Masks](assets/data_samples.png)

## Held-Out Test Evaluation (`n = 768` untouched scans)

### Overall Performance
| Task / Metric | Value |
| :--- | :---: |
| **Test Accuracy** | **`{cls_m['Accuracy']*100:.2f}%`** (`{cls_m['Accuracy']:.4f}`) |
| **Macro-F1** | **`{cls_m['Macro-F1']:.4f}`** |
| **Macro-AUROC** | **`{cls_m['Macro-AUROC']:.4f}`** |
| **Segmentation Dice** | **`{seg_m['dice']:.4f}`** |
| **Segmentation IoU** | **`{seg_m['iou']:.4f}`** |
| **Segmentation HD95** | **`{seg_m['hd95']:.2f} px`** |
| **ECE (Temperature Scaled)** | **`{report['ece']:.4f}`** |
| **Brier Score** | **`{report['brier_score']:.4f}`** |
| **Inference Latency** | **`{report['inference_latency_ms_per_scan']:.2f} ms/scan`** |

### Per-Class Diagnostic Breakdown
| Class | Specificity | Sensitivity (Recall) | Precision |
| :--- | :---: | :---: | :---: |
| **Normal/Benign** | `{per_cls['Normal/Benign']['specificity']:.4f}` | `{per_cls['Normal/Benign']['sensitivity_recall']:.4f}` | `{per_cls['Normal/Benign']['precision']:.4f}` |
| **Lesion/COVID** | `{per_cls['Lesion/COVID']['specificity']:.4f}` | `{per_cls['Lesion/COVID']['sensitivity_recall']:.4f}` | `{per_cls['Lesion/COVID']['precision']:.4f}` |
| **Opacity/Mal.** | `{per_cls['Opacity/Mal.']['specificity']:.4f}` | `{per_cls['Opacity/Mal.']['sensitivity_recall']:.4f}` | `{per_cls['Opacity/Mal.']['precision']:.4f}` |
| **Viral Pneu.** | `{per_cls['Viral Pneu.']['specificity']:.4f}` | `{per_cls['Viral Pneu.']['sensitivity_recall']:.4f}` | `{per_cls['Viral Pneu.']['precision']:.4f}` |

### Modality-Conditional Conformal Prediction (`MC2`)
| Target Error Rate (`alpha`) | Empirical Coverage | Abstention Rate |
| :---: | :---: | :---: |
| **`0.05`** (`95%` target) | `{mc2['0.05']['coverage']*100:.2f}%` | `{mc2['0.05']['abstention']*100:.2f}%` |
| **`0.10`** (`90%` target) | `{mc2['0.1']['coverage']*100:.2f}%` | `{mc2['0.1']['abstention']*100:.2f}%` |
| **`0.15`** (`85%` target) | `{mc2['0.15']['coverage']*100:.2f}%` | `{mc2['0.15']['abstention']*100:.2f}%` |

## Training & Evaluation Figures
| Training Curves | Final Epoch Metrics |
| :---: | :---: |
| ![Training History](assets/training_history.png) | ![Final Epoch Metrics](assets/training_metrics_final.png) |

| Confusion Matrix | ROC Curves |
| :---: | :---: |
| ![Confusion Matrix](assets/conf_matrix.png) | ![ROC Curves](assets/roc_curves.png) |

| Cohort Segmentation Dice & IoU | MC2 Conformal Coverage & Abstention |
| :---: | :---: |
| ![Segmentation by Cohort](assets/seg_cohorts.png) | ![MC2 Conformal Calibration](assets/mc2_conformal.png) |

![Grad-CAM and Segmentation Overlays](assets/gradcam_samples.png)

## Repository Files
- `checkpoints/best.pt`: Best validation checkpoint (Epoch 14) with model state dict, temperature scaling, and MC2 calibration state.
- `training_log.csv` & `training_history.json`: Full 15-epoch training & validation metrics.
- `test_evaluation_report.json`: Full held-out test metrics JSON.
- `assets/*.png`: All 10 dataset & evaluation figures.

## Usage
```python
import torch
from huggingface_hub import hf_hub_download

ckpt_path = hf_hub_download(repo_id="{REPO_ID}", filename="checkpoints/best.pt")
checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
print("Loaded checkpoint keys:", list(checkpoint.keys()))
```
"""


def main():
    report = json.loads(REPORT_JSON.read_text())
    readme_text = build_model_card(report)
    README_PATH.write_text(readme_text)

    api = HfApi()
    api.create_repo(repo_id=REPO_ID, repo_type="model", exist_ok=True)

    operations = [
        CommitOperationAdd(
            path_in_repo="README.md",
            path_or_fileobj=str(README_PATH),
        ),
        CommitOperationAdd(
            path_in_repo="checkpoints/best.pt",
            path_or_fileobj=str(RETRAIN_DIR / "checkpoints" / "best.pt"),
        ),
        CommitOperationAdd(
            path_in_repo="training_log.csv",
            path_or_fileobj=str(RETRAIN_DIR / "training_log.csv"),
        ),
        CommitOperationAdd(
            path_in_repo="training_history.json",
            path_or_fileobj=str(RETRAIN_DIR / "training_history.json"),
        ),
        CommitOperationAdd(
            path_in_repo="test_evaluation_report.json",
            path_or_fileobj=str(REPORT_JSON),
        ),
    ]

    for fig_name in ["count_train.png", "count_test.png", "data_samples.png"]:
        fig_path = DATASET_FIG_DIR / fig_name
        assert fig_path.exists(), f"Missing dataset figure: {fig_path}"
        operations.append(
            CommitOperationAdd(
                path_in_repo=f"assets/{fig_name}",
                path_or_fileobj=str(fig_path),
            )
        )

    eval_figs = [
        "training_history.png",
        "training_metrics_final.png",
        "conf_matrix.png",
        "roc_curves.png",
        "seg_cohorts.png",
        "mc2_conformal.png",
        "gradcam_samples.png",
    ]
    for fig_name in eval_figs:
        fig_path = EVAL_FIG_DIR / fig_name
        assert fig_path.exists(), f"Missing eval figure: {fig_path}"
        operations.append(
            CommitOperationAdd(
                path_in_repo=f"assets/{fig_name}",
                path_or_fileobj=str(fig_path),
            )
        )

    print(f"Uploading {len(operations)} files to {REPO_ID}...")
    commit_info = api.create_commit(
        repo_id=REPO_ID,
        repo_type="model",
        operations=operations,
        commit_message="Publish PanOrgan-3.1 trained checkpoint, logs, test metrics, and 10 figures",
    )
    print("HF Model Commit URL:", commit_info.commit_url)


if __name__ == "__main__":
    main()
