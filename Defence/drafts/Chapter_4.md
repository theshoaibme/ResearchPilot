# Chapter 4


Implementation, Results, and Discussion

Below we walk through PanOrgan's runtime setup across eight cohorts, then examine held-out test metrics, calibration plots, missingness tests, and baseline comparisons.

4.1 Implementation and Experimental Setup

4.1.1 Software Environment and Compute Infrastructure

We built PanOrgan in Python 3.10+ on PyTorch, using timm for the ConvNeXt-Small backbone, pyarrow and pandas for Parquet manifests, and Hugging Face Hub for hosting datasets and checkpoints. Every run fixes random seed 42 so data splits, MixUp draws, and 1,000-iteration bootstrap confidence intervals stay reproducible.

To support both local prototyping and full-scale training, the training notebook and scripts automatically detect available hardware accelerators at runtime:

Colab and Kaggle runs pull shards straight from Hugging Face Hub. Training runs in FP16 with batch size 24 and 2 gradient-accumulation steps.

Local Workstation (Apple M4 MPS): Local debugging, unit checks, and held-out test runs execute on Apple Silicon unified memory with single-process loading for macOS stability.

4.1.2 Zero-Leakage Data Pipeline Execution

Before training starts, the ingestion script indexes all eight cohorts—pulmonology_cxr, pulmonology_cxr_ext, busi, cmmd_mg, kidney_ct_abn, tcga_lgg, ultrasound_nerve, and cbis_ddsm—into a unified Parquet manifest and checks patient_id intersections. Across all 5,120 clean scans and 4,400 unique patients curated from 20,175 raw files, zero patients overlap across train, val, and test splits.

Splits follow a 70% / 15% / 15% ratio with 1:1:1:1 class balance: 3,584 training, 768 validation, and 768 test scans (896 and 192 per class). Every input is 256 × 256 pixels. Volumetric CT and MRI use 5-slice slabs, while CXR, MG, and US use single frames.

4.1.3 Model Instantiation and Training Workflow

The PyTorch model pairs OmniModalityStem, a frozen ConvNeXt-Small encoder (49.45M fixed parameters), and 13.42M trainable parameters across LoRA adapters, OntologyPromptEncoder, a 4-expert sparse Mixture-of-Experts layer (top-2 routing), and dual segmentation and classification heads:

1. Frozen Backbone & Parameter-Efficient Adaptation: ConvNeXt-Small stays frozen to keep general visual filters intact while LoRA adapters and sparse MoE layers handle domain adaptation.

Both heads train for 15 epochs in FP16 with AdamW, decaying from 6e-5 to 1e-6 on a cosine schedule with weight decay 0.15, dropout 0.45, and label smoothing 0.15 across DiceFocalBoundaryLoss and focal classification.

3. Selective MixUp & Checkpoint Selection: Non-masked MixUp (α = 0.3, p = 0.35) regularizes classification without blurring masks, and checkpointing saves the highest validation composite score (Dice + Macro-F1), peaking at Epoch 14 (val_loss = 1.7371).

4.2 Testing, Evaluation, and Comparative Analysis

All test numbers come strictly from the untouched 768-scan held-out split across 8 cohorts and 5 modalities, using the Epoch 14 checkpoint selected on validation.

4.2.1 Training Progression and Loss Convergence

Table 4.1 records the epoch-by-epoch training and validation progression during final fine-tuning, while Figure 4.1 visualizes the convergence of train_loss, val_loss, val_dice, and val_f1.

Table 4.1: Epoch-Wise Training and Validation Progression on Balanced Eight-Cohort Data.


| Epoch | Train Loss | Val Loss | Val Dice | Val Macro-F1 | Val Accuracy (%) | Composite Score |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 2.8369 | 2.1163 | 0.6743 | 0.6643 | 69.79% | 0.6693 |
| 2 | 2.1993 | 1.9334 | 0.7202 | 0.7059 | 73.44% | 0.7130 |
| 3 | 2.0707 | 1.8239 | 0.7549 | 0.7535 | 77.34% | 0.7542 |
| 4 | 1.9772 | 1.7934 | 0.7520 | 0.7574 | 77.21% | 0.7547 |
| 5 | 1.9243 | 1.7768 | 0.7885 | 0.7553 | 77.34% | 0.7719 |
| 6 | 1.8645 | 1.8437 | 0.7755 | 0.7459 | 76.82% | 0.7607 |
| 7 | 1.8269 | 1.8524 | 0.7944 | 0.7617 | 77.34% | 0.7780 |
| 8 | 1.7844 | 1.8230 | 0.7966 | 0.7615 | 77.34% | 0.7791 |
| 9 | 1.7473 | 1.7849 | 0.7964 | 0.7825 | 79.04% | 0.7895 |
| 10 | 1.7112 | 1.7568 | 0.8019 | 0.7874 | 79.30% | 0.7946 |
| 11 | 1.6956 | 1.7848 | 0.8119 | 0.7881 | 79.43% | 0.8000 |
| 12 | 1.6689 | 1.7478 | 0.8061 | 0.8057 | 80.99% | 0.8059 |
| 13 | 1.6531 | 1.7477 | 0.8148 | 0.8123 | 81.64% | 0.8135 |
| 14 | 1.6503 | 1.7371 | 0.8132 | 0.8203 | 82.29% | 0.8167 |
| 15 | 1.6546 | 1.7425 | 0.8146 | 0.8161 | 81.90% | 0.8153 |


Figure 4.1: Training and Validation Loss, Accuracy, Macro-F1, and Dice Curves.

4.2.2 Diagnostic Classification and Calibration Performance

We score diagnostic classification using AUROC, Accuracy, Macro-F1, Macro Precision, Macro Sensitivity, and Macro Specificity. Probability calibration is checked before and after Temperature Scaling (TemperatureScaler fitted on validation logits) via 15-bin ECE and Brier Score (Table 4.2), while per-class errors and ROC curves appear in Figures 4.2 and 4.3.

Table 4.2: Held-Out Test Classification and Calibration Metrics (Uncalibrated vs. Temperature Scaled).


| Metric | Uncalibrated | Temperature Scaled (T = 0.8372) |
| --- | --- | --- |
| ROC-AUC (AUROC) | 0.9505 | 0.9505 |
| Accuracy (%) | 80.47% | 80.47% |
| Macro-F1 | 0.8036 | 0.8036 |
| Macro Precision | 0.8029 | 0.8029 |
| Macro Sensitivity (Recall) | 0.8047 | 0.8047 |
| Macro Specificity | 0.9349 | 0.9349 |
| Expected Calibration Error (ECE, 15 bins) | 0.0419 | 0.0409 |
| Brier Score | 0.2575 | 0.2606 |


Figure 4.2: Held-Out Classification Confusion Matrix (n = 768).

Figure 4.3: Multi-Class ROC Curves Across Diagnostic Categories (Macro-AUROC = 0.9505).

4.2.3 Anatomical Segmentation Performance

Dense segmentation is scored across the five masked cohorts (pulmonology_cxr, pulmonology_cxr_ext, tcga_lgg, busi, and ultrasound_nerve) using Dice Similarity Coefficient, Intersection-over-Union (IoU), and 95th-percentile Hausdorff Distance (HD95).

Table 4.3: Held-Out Segmentation Performance with 95% Bootstrap Confidence Intervals.


| Cohort | Modality | Test Samples | Dice (95% CI) | IoU (95% CI) | HD95 (px) |
| --- | --- | --- | --- | --- | --- |
| pulmonology_cxr | CXR | 226 | 0.9528 (0.9484–0.9563) | 0.9113 (0.9039–0.9174) | 7.97 |
| pulmonology_cxr_ext | CXR | 191 | 0.9486 (0.9433–0.9531) | 0.9042 (0.8951–0.9119) | 7.66 |
| tcga_lgg | MRI | 66 | 0.5988 (0.5012–0.6989) | 0.5527 (0.4497–0.6572) | 95.46 |
| busi | US | 79 | 0.6245 (0.5504–0.6966) | 0.5294 (0.4612–0.6011) | 62.00 |
| ultrasound_nerve | US | 66 | 0.3229 (0.2337–0.4220) | 0.2774 (0.1894–0.3759) | 174.15 |
| Overall | All Seg | 628 | 0.8068 (0.7835–0.8293) | 0.7568 (0.7324–0.7805) | 41.33 |


Figure 4.4: Cohort-Wise Segmentation Dice and IoU Performance.

4.2.4 Modality-Conditional Conformal Prediction (MC2) Analysis

Table 4.4 reports MC2 marginal coverage, mean set size, and abstention rate (|\mathcal{C}(x)| > 1) per cohort at α = 0.10 (90% target coverage).

Table 4.4: Modality-Conditional Conformal Prediction (MC2, α = 0.10) Held-Out Breakdown.


| Cohort | Modality | Test Samples | Empirical Coverage (%) | Abstention Rate (%) | Mean Set Size |
| --- | --- | --- | --- | --- | --- |
| pulmonology_cxr | CXR | 226 | 88.05% | 0.00% | 1.000 |
| pulmonology_cxr_ext | CXR | 191 | 97.91% | 0.00% | 1.000 |
| busi | US | 79 | 84.81% | 21.52% | 1.215 |
| cmmd_mg | MG | 66 | 93.94% | 83.33% | 1.833 |
| kidney_ct_abn | CT | 66 | 83.33% | 63.64% | 1.636 |
| tcga_lgg | MRI | 66 | 90.91% | 24.24% | 1.242 |
| ultrasound_nerve | US | 66 | 90.91% | 80.30% | 1.803 |
| cbis_ddsm | MG | 8 | 75.00% | 25.00% | 1.250 |
| Overall | All 8 Cohorts | 768 | 90.62% | 24.09% | 1.241 |


4.2.5 MNAR Missing-Slice Stress Testing

Table 4.5 tracks Missing-Not-At-Random (MNAR) truncation. We zero out 0%, 20%, and 40% of input slices or channels at test time to measure performance drop.

Table 4.5: Performance Under MNAR Input Truncation (0% -> 20% -> 40%).


| Truncation Level | Overall Dice | Macro-F1 | Accuracy (%) | MC2 Coverage (%) | Abstention Rate (%) |
| --- | --- | --- | --- | --- | --- |
| 0% (Full Input) | 0.8068 | 0.8036 | 80.47% | 90.62% | 24.09% |
| 20% Missing | 0.8041 | 0.7915 | 79.17% | 89.58% | 23.83% |
| 40% Missing | 0.7142 | 0.7435 | 74.74% | 87.24% | 25.52% |


4.2.6 Comparative Analysis Against Single-Organ Baselines

Table 4.6 positions PanOrgan structurally and empirically against representative single-organ and universal baselines reviewed in Chapter 2.

Table 4.6: Structural and Metric Comparison with Prior Research Paradigms.


| Framework / Study | Modalities Covered | Joint Seg + Cls | Zero Patient Leakage | Calibration + MC2 | MNAR Tested | Overall Dice / Macro-F1 |
| --- | --- | --- | --- | --- | --- | --- |
| Single-Organ U-Net / CNN [2], [5], [11] | 1 per model | No | Dataset-dependent | No | No | Domain-specific |
| nnU-Net [13] | Separate per task | No (Seg only) | Dataset-dependent | No | No | Task-specific |
| MedSAM [18] | Multi-modal | No (Box prompt Seg) | Cohort-dependent | No | No | Prompt-dependent |
| PanOrgan (Proposed) | 5 Unified (CT, CXR, MG, MRI, US) | Yes (Dual Heads) | Yes (0 leaks) | Yes (α = 0.10) | Yes (0/20/40%) | 0.8068 / 0.8036 |


4.3 Results and Discussion

The empirical results in Tables 4.1–4.6 highlight several key findings from our unified eight-cohort evaluation:

Patient-level splitting and 1:1:1:1 balancing prevent slice-leakage inflation: trained on 3,584 balanced scans and tested on 768 untouched scans, PanOrgan reaches 80.47% accuracy, 0.8036 Macro-F1, and 0.9505 Macro-AUROC.

Joint multi-task training with sparse MoE routing lets modalities share spatial structure without forcing mismatched scans through one path: CXR cohorts reach 0.9528 and 0.9486 Dice, lifting overall Dice to 0.8068 and IoU to 0.7568 while classification-only MixUp keeps mask edges sharp.

Third, modality-conditional conformal calibration surfaces cohort uncertainty instead of hiding it. Noisy or small cohorts such as ultrasound_nerve (66 test scans) and cmmd_mg (66 test scans) trigger higher MC2 abstention, holding overall coverage at 90.63% (24.09% abstention at α = 0.10) while remaining stable under 20% and 40% MNAR truncation.

4.4 Final System Demonstration and Research Findings

In the end-to-end demonstration (Figures 4.5 and 4.6), a user passes a 2D CXR, mammogram, or ultrasound frame—or a 5-slice CT/MRI slab—alongside a prompt such as "segment and detect lower grade glioma tumor in brain FLAIR MRI." In one forward pass, PanOrgan outputs a 256 × 256 mask, temperature-scaled probabilities, and an MC2 prediction set that flags ambiguous cases whenever more than one label remains.

Figure 4.5: Qualitative Segmentation Overlays and Grad-CAM Attention Maps.

Figure 4.6: MC2 Conformal Coverage and Abstention Across Error Levels.

The core research findings established on the held-out test set are summarized below:

Across 8 cohorts and 5 modalities, PanOrgan uses 5,120 clean scans from 4,400 patients. The 3,584 train, 768 val, and 768 test splits (70% / 15% / 15%) have zero patient overlap and a 1:1:1:1 class balance.

2. Cross-Modality Unified Modeling: Ran a single OmniModalityStem, OntologyPromptEncoder, frozen ConvNeXt-Small, and 4-expert sparse MoE network across CT, CXR, MG, MRI, and US at 97.81 ms per scan.

For uncertainty control, post-hoc Temperature Scaling (T = 0.8372) reduces ECE to 0.0409, MC2 at α = 0.10 reaches 90.62% coverage with 24.09% abstention, and MNAR tests check 0%, 20%, and 40% truncation.

4.5 Summary

This chapter covered PanOrgan's implementation, experimental setup, and held-out evaluation across 15-epoch training, classification calibration, 1,000-bootstrap segmentation CIs, MC2 abstention, and MNAR stress testing. Chapter 5 turns to engineering standards, ethics, budgeting, and accreditation mapping.
