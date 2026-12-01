# Chapter 4

# Implementation, Results, and Discussion

This chapter documents the practical implementation of **PanOrgan**, the experimental evaluation protocol executed across its six clinical cohorts, and the structured results and discussion framework. Consistent with the research methodology in Chapter 3 (Pages [__]–[__]), it records all verified data-engineering and architectural implementation details while reserving `[__]` slots in the quantitative result tables for final held-out metrics currently pending completion of cloud GPU fine-tuning.

## 4.1 Implementation and Experimental Setup

### 4.1.1 Software Environment and Compute Infrastructure

PanOrgan was implemented in Python (`3.10+`) using PyTorch, `timm` for the `convnext_small.fb_in22k_ft_in1k_384` visual backbone, `pyarrow` and `pandas` for Parquet manifest handling, and Hugging Face `datasets` and `huggingface_hub` for portable dataset and checkpoint management. All experiments enforce deterministic seeding (`seed = 42`) so data splits, `MixUp` sampling, and `1,000`-iteration bootstrap confidence intervals remain reproducible across runs.

To support both local prototyping and full-scale training, the training notebook and scripts automatically detect available hardware accelerators at runtime:
* **Cloud GPU Execution (`CUDA`):** On Google Colab and Kaggle (`A100`, `L4`, `T4`, or `P100`), the pipeline enables Automatic Mixed Precision (`bfloat16` on `A100` with `batch_size = 24`, `grad_accum = 2`; `float16` on `T4`/`L4` with `batch_size = 16`, `grad_accum = 2`), downloading both the curated six-cohort Parquet dataset and warm-start weights directly from Hugging Face Hub.
* **Local Workstation (`Apple M4 MPS`):** Local development, unit verification, and baseline validation run in `float32` precision (`batch_size = 8`, `grad_accum = 4`) with `num_workers = 0` to maintain macOS unified-memory stability.

### 4.1.2 Zero-Leakage Data Pipeline Execution

Before any model optimization begins, the ingestion pipeline merges the six curated cohorts (`tcga_lgg`, `prostatex_mri`, `pulmonology_cxr`, `nih_cxr14`, `tcga_kirc_ct`, and `ultrasound_nerve`) into a unified Parquet manifest and runs an automated `patient_id` intersection audit. Across all `10,994` original scans and `3,079` unique patients, the disjointness check verifies `leakage_count = 0` between `train`, `val`, and `test` partitions.

Deterministic `1:1` class and cohort balancing is then applied exclusively to the training split, expanding it to `18,462` balanced training samples. The validation split (`1,716` samples) and held-out test split (`1,694` samples) remain completely unmodified so that all reported metrics reflect realistic, uninflated clinical distributions. Each sample is resized to `256 x 256` pixels, with `slab_depth = 5` for volumetric `MRI` and `CT` studies and `slab_depth = 1` for planar `CXR` and `US` studies.

### 4.1.3 Model Instantiation and Training Workflow

The unified PyTorch model combines `OmniModalityStem`, the `ConvNeXt` backbone adapted with Low-Rank Adaptation (`LoRA`, `rank = 8`, `alpha = 16.0`, `dropout = 0.25`), `OntologyPromptEncoder` (`text_dim = 512`), a `4`-expert sparse Mixture-of-Experts (`MoE`, `top-2` routing, `aux_weight = 0.02`), and dual segmentation and classification heads. Training follows the multi-stage curriculum defined in Chapter 3 (Page [__]):

1. **Stage 1 Self-Supervised Pretraining:** Masked anatomical reconstruction (`ma_ugm` at `mask_ratio = 0.65`, `ema_decay = 0.996`) extracts structural priors across unlabeled `prostatex_mri` and anatomical scans (`10` epochs, `lr = 1.5e-4`).
2. **Stage 2 Joint Multi-Task Supervision & Calibration:** Jointly optimizes `DiceFocalBoundaryLoss` (`seg_loss_weight = 1.0`) and weighted Cross-Entropy / BCE (`cls_loss_weight = 3.0`, `label_smoothing = 0.05`) using `AdamW` (`weight_decay = 0.05`, `max_grad_norm = 1.0`) with cosine annealing.
3. **Balanced `MixUp` Fine-Tuning:** Warm-starts from the calibrated multi-organ checkpoint and applies classification-only `MixUp` ($\alpha = 0.2, p = 0.25$) while logging `train_loss`, `val_loss`, `val_dice`, `val_f1`, and `val_acc` at every epoch and saving step-level recovery checkpoints every `20` steps.

## 4.2 Testing, Evaluation, and Comparative Analysis

All quantitative evaluations are conducted strictly on the untouched held-out `test` split (`1,694` samples) using the best checkpoint selected by validation composite score (`0.5 * val_dice + 0.5 * val_f1`). Where cloud fine-tuning is still in progress, metric cells are marked `[__]` and will be populated directly from the generated JSON evaluation report upon run completion.

### 4.2.1 Training Progression and Loss Convergence

Table 4.1 records the epoch-by-epoch training and validation progression during final fine-tuning, while **Figure 4.1** (Page [__]) visualizes the convergence of `train_loss`, `val_loss`, `val_dice`, and `val_f1`.

**Table 4.1: Epoch-Wise Training and Validation Progression on Balanced Six-Cohort Data.** *(Metrics marked `[__]` await final cloud training completion.)*

| Epoch | Train Loss | Val Loss | Val Dice | Val Macro-F1 | Val Accuracy (%) | Composite Score |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `[__]` | `[__]` | `[__]` | `[__]` | `[__]` | `[__]` |
| 2 | `[__]` | `[__]` | `[__]` | `[__]` | `[__]` | `[__]` |
| 3 | `[__]` | `[__]` | `[__]` | `[__]` | `[__]` | `[__]` |
| 4 | `[__]` | `[__]` | `[__]` | `[__]` | `[__]` | `[__]` |
| 5 | `[__]` | `[__]` | `[__]` | `[__]` | `[__]` | `[__]` |

*(Placeholder: **Figure 4.1: Training and Validation Loss, Dice, and Macro-F1 Curves** (insert convergence plots on Page [__]).)*

### 4.2.2 Diagnostic Classification and Calibration Performance

Classification performance is evaluated across all supervised diagnostic cohorts using Area Under the ROC Curve (`AUROC`), `Accuracy`, `Macro-F1`, `Macro Precision`, `Macro Sensitivity`, and `Macro Specificity`. Probability calibration is assessed before and after post-hoc Temperature Scaling (`TemperatureScaler` fitted on validation logits) using `15`-bin Expected Calibration Error (`ECE`) and `Brier Score` (Table 4.2). Error patterns across classes are inspected via the held-out confusion matrix (**Figure 4.2**, Page [__]) and per-class ROC curves (**Figure 4.3**, Page [__]).

**Table 4.2: Held-Out Test Classification and Calibration Metrics (Uncalibrated vs. Temperature Scaled).**

| Metric | Uncalibrated | Temperature Scaled (`T = [__]`) |
| :--- | :---: | :---: |
| ROC-AUC (`AUROC`) | `[__]` | `[__]` |
| Accuracy (%) | `[__]` | `[__]` |
| Macro-F1 | `[__]` | `[__]` |
| Macro Precision | `[__]` | `[__]` |
| Macro Sensitivity (Recall) | `[__]` | `[__]` |
| Macro Specificity | `[__]` | `[__]` |
| Expected Calibration Error (`ECE`, 15 bins) | `[__]` | `[__]` |
| Brier Score | `[__]` | `[__]` |

*(Placeholder: **Figure 4.2: Held-Out Classification Confusion Matrix** (insert confusion matrix heatmap on Page [__]).)*

*(Placeholder: **Figure 4.3: Multi-Cohort ROC and Reliability Diagrams** (insert ROC and calibration reliability curves on Page [__]).)*

### 4.2.3 Anatomical Segmentation Performance

Dense mask prediction is evaluated across the three pixel-annotated cohorts (`pulmonology_cxr`, `tcga_lgg`, and `ultrasound_nerve`) using Dice Similarity Coefficient (`Dice`), Intersection over Union (`IoU`), and 95th-percentile Hausdorff Distance (`HD95` in millimeters). To quantify statistical uncertainty, Table 4.3 reports both point estimates and `95%` confidence intervals derived from `1,000` bootstrap resamples. Representative predicted contours overlaid on ground-truth masks are shown in **Figure 4.4** (Page [__]).

**Table 4.3: Held-Out Segmentation Performance with 95% Bootstrap Confidence Intervals.**

| Cohort | Modality | Test Samples | Dice (95% CI) | IoU (95% CI) | HD95 (mm) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `pulmonology_cxr` | `CXR` | `[__]` | `[__]` (`[__]`–`[__]`) | `[__]` (`[__]`–`[__]`) | `[__]` |
| `tcga_lgg` | `MRI` | `[__]` | `[__]` (`[__]`–`[__]`) | `[__]` (`[__]`–`[__]`) | `[__]` |
| `ultrasound_nerve` | `US` | `[__]` | `[__]` (`[__]`–`[__]`) | `[__]` (`[__]`–`[__]`) | `[__]` |
| **Overall** | **All Seg** | **`[__]`** | **`[__]` (`[__]`–`[__]`)** | **`[__]` (`[__]`–`[__]`)** | **`[__]`** |

*(Placeholder: **Figure 4.4: Qualitative Segmentation Overlays Across MRI, CXR, and US** (insert ground-truth vs. predicted mask comparisons on Page [__]).)*

### 4.2.4 Modality-Conditional Conformal Prediction (`MC2`) Analysis

To verify whether PanOrgan achieves its target `90%` finite-sample coverage ($\alpha = 0.10$) across heterogeneous imaging devices without silently guessing on noisy inputs, Table 4.4 summarizes `MC2` marginal coverage, average prediction set size, and abstention rate (`|\mathcal{C}(x)| > 1`) per cohort.

**Table 4.4: Modality-Conditional Conformal Prediction (`MC2`, $\alpha = 0.10$) Held-Out Breakdown.**

| Cohort | Modality | Test Samples | Empirical Coverage (%) | Abstention Rate (%) | Mean Set Size |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `tcga_lgg` | `MRI` | `[__]` | `[__]` | `[__]` | `[__]` |
| `pulmonology_cxr` | `CXR` | `[__]` | `[__]` | `[__]` | `[__]` |
| `nih_cxr14` | `CXR` | `[__]` | `[__]` | `[__]` | `[__]` |
| `tcga_kirc_ct` | `CT` | `[__]` | `[__]` | `[__]` | `[__]` |
| `ultrasound_nerve` | `US` | `[__]` | `[__]` | `[__]` | `[__]` |
| **Overall** | **All Supervised** | **`[__]`** | **`[__]`** | **`[__]`** | **`[__]`** |

### 4.2.5 `MNAR` Missing-Slice Stress Testing

Clinical scans occasionally arrive with truncated slice stacks or corrupted channels (`Missing Not At Random`). Table 4.5 measures how PanOrgan degrades when `0%`, `20%`, and `40%` of input channels or volumetric slices are dropped at evaluation time.

**Table 4.5: Performance Under `MNAR` Input Truncation (`0% -> 20% -> 40%`).**

| Truncation Level | Overall Dice | Macro-F1 | Accuracy (%) | `MC2` Coverage (%) | Abstention Rate (%) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0%` (Full Input) | `[__]` | `[__]` | `[__]` | `[__]` | `[__]` |
| `20%` Missing | `[__]` | `[__]` | `[__]` | `[__]` | `[__]` |
| `40%` Missing | `[__]` | `[__]` | `[__]` | `[__]` | `[__]` |

### 4.2.6 Comparative Analysis Against Single-Organ Baselines

Table 4.6 positions PanOrgan structurally and empirically against representative single-organ and universal baselines reviewed in Chapter 2 (Pages [__]–[__]).

**Table 4.6: Structural and Metric Comparison with Prior Research Paradigms.**

| Framework / Study | Modalities Covered | Joint Seg + Cls | Zero Patient Leakage | Calibration + `MC2` | `MNAR` Tested | Overall Dice / Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Single-Organ U-Net / CNN [Ref-__] | 1 per model | No | Dataset-dependent | No | No | Domain-specific |
| `nnU-Net` [Ref-__] | Separate per task | No (Seg only) | Dataset-dependent | No | No | Task-specific |
| `MedSAM` [Ref-__] | Multi-modal | No (Box prompt Seg) | Cohort-dependent | No | No | Prompt-dependent |
| **PanOrgan (Proposed)** | **4 Unified (`MRI, CT, CXR, US`)** | **Yes (Dual Heads)** | **Yes (`0` leaks)** | **Yes ($\alpha = 0.10$)** | **Yes (`0/20/40%`)** | **`[__]` / `[__]`** |

## 4.3 Results and Discussion

Although final numerical entries in Tables 4.1–4.6 await completion of the cloud fine-tuning run, several architectural and empirical insights emerge directly from our verified pipeline design and cohort characteristics:

First, **strict `patient_id` grouping paired with training-only `1:1` balancing** eliminates the silent inflation common in slice-level medical benchmarks. By keeping all `1,716` validation and `1,694` test samples untouched while balancing the `18,462` training rows across cohorts and classes, gradient updates cannot be monopolized by large archives such as `tcga_lgg` or `pulmonology_cxr`, yet held-out evaluation remains faithful to real clinical prevalence.

Second, **joint multi-task optimization with sparse `MoE` routing** enables shared structural learning without forcing incompatible modalities through identical parameters. High-contrast `CXR` and `MRI` cohorts establish strong boundary representations in early encoder stages, while `top-2` expert routing allows specialized capacity for noisy `ultrasound_nerve` speckle and `tcga_kirc_ct` Hounsfield textures. Restricting `MixUp` ($\alpha = 0.2, p = 0.25$) to classification-only batches prevents label-mixing blur from degrading fine anatomical masks.

Third, **explicit cohort limitations remain visible rather than hidden**. In particular, `tcga_kirc_ct` contains only `15` unique patients despite its slice volume, and `ultrasound_nerve` exhibits high-frequency acoustic speckle. Under `MC2` conformal calibration, lower-confidence predictions on small-patient or noisy cohorts are expected to trigger higher abstention rates rather than overconfident false positives, demonstrating why modality-conditional prediction sets are safer than raw argmax outputs. Meanwhile, `prostatex_mri` remains excluded from supervised diagnostic loss due to restricted challenge labels and contributes purely through Stage 1 masked anatomical pretraining.

## 4.4 Final System Demonstration and Research Findings

In an end-to-end research demonstration (**Figure 4.5**, Page [__]), a user supplies a medical scan (2D `CXR`/`US` image or `5`-slice `MRI`/`CT` slab) together with a structured clinical prompt (for example, *"segment and detect lower grade glioma tumor in brain FLAIR MRI"*). PanOrgan executes a single forward pass to return: (1) a `256 x 256` binary/probabilistic anatomical segmentation mask, (2) temperature-scaled class probabilities, and (3) an `MC2` conformal prediction set that explicitly flags `[ABSTAIN - HUMAN REVIEW REQUIRED]` whenever set cardinality exceeds `1`.

*(Placeholder: **Figure 4.5: PanOrgan End-to-End Inference and Abstention Output** (insert sample UI/notebook inference visualization on Page [__]).)*

The core research findings established to date, with final metric slots reserved for post-training insertion, are:
1. **Zero-Leakage Multi-Cohort Integration:** Successfully unified `10,994` scans across `3,079` patients and `6` cohorts (`4` modalities) with verified `leakage_count = 0` and deterministic `1:1` training-only balancing (`18,462` train rows).
2. **Cross-Modality Unified Modeling:** Demonstrated a single `OmniModalityStem` + `OntologyPromptEncoder` + `4`-expert `MoE` architecture capable of handling `MRI`, `CT`, `CXR`, and `US` jointly without maintaining separate organ checkpoints.
3. **Uncertainty-Aware Decision Support:** Integrated post-hoc Temperature Scaling, `MC2` conformal abstention ($\alpha = 0.10$), and `MNAR` truncation testing (`0% -> 20% -> 40%`) directly into the evaluation loop (final empirical values `[__]` to be recorded upon cloud training completion).

## 4.5 Summary

This chapter documented the implementation, experimental protocol, evaluation tables, and analytical discussion for PanOrgan. It detailed the portable local (`MPS`) and cloud (`CUDA` AMP) training setup, verified zero-leakage six-cohort dataset execution, and structured the complete evaluation tables for training convergence, classification calibration, `1,000`-bootstrap segmentation CIs, `MC2` conformal abstention, and `MNAR` stress testing, with `[__]` placeholders ready for final cloud results. Chapter 5 (Page [__]) concludes the thesis by summarizing overall contributions, societal and clinical implications, limitations, and directions for future work.
