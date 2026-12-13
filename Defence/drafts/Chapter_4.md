# Chapter 4


Implementation, Results, and Discussion

This chapter describes the deployment, testing process and analysis of PanOrgan across eight clinical cohorts. Outputs from hold-out testing are provided alongside training, tuning and comparison information.

4.1 Implementation and Experimental Setup

4.1.1 Software Environment and Compute Infrastructure

PanOrgan is deployed in Python 3.10+. Modules include: ConvNeXt-Small visual encoders (timm), PyArrow, Pandas and Hugging Face Hub for data and model deployment. A global value of 42 is assigned to the random seed in order to guarantee reproducibility of data partitioning, MixUp and 1000-iteration bootstrapping confidence interval generation.

Deployment code and scripts dynamically recognise and utilise local or cloud hardware acceleration:

- Cloud (CUDA AMP): Automatic mixed-precision (FP16) is applied to the eight-cohort data on Google Colab and Kaggle cloud GPUs. Batch size is 24, with two accumulation steps. Data is streamed directly from Hugging Face Hub.
- Local (Apple M4 MPS): Apple Silicon MPS hardware is used for local development, testing and hold-out testing. Single-threaded data loading is adopted to guarantee macOS compatibility.

4.1.2 Zero-Leakage Data Pipeline Execution

Pre-training, data from all eight cohorts (pulmonology_cxr, pulmonology_cxr_ext, busi, cmmd_mg, kidney_ct_abn, tcga_lgg, ultrasound_nerve and cbis_ddsm) are compiled into one Parquet file. Automated cross-referencing of patient_ids is then executed to ensure no leakage between training, testing and validation. Of the 20,175 original records, 5,120 were successfully processed into a clean data-set covering 4,400 distinct patients. No leakage is present in any of these partitions.

The clean data is partitioned 70%/15%/15% for training/validation/testing. This is further class-balanced 1:1:1:1 to generate 3,584 training images (896 per class), 768 validation images (192 per class) and 768 testing images (192 per class). All images are resampled to 256x256. Planar modalities (CXR, mammography and ultrasound) and CT/MRI volumetric data are respectively processed to 1 and 5 image slices.

4.1.3 Model Instantiation and Training Workflow

The OmniModalityStem component is combined with a pre-trained, non-trainable ConvNeXt-Small visual encoder (49.45M non-trainable weights), along with trainables from 13.42M Low-Rank Adaptation and OntologyPromptEncoder components - a 4-expert, top-2 sparse Mixture-of-Experts layer. Both segmentation and classification are performed by dedicated heads. Training combines:

1. Pre-trained Visual Encoder and Parameter-Enhanced Fine-tuning: The pre-trained ConvNeXt-Small encoder is non-trainable to maintain high-level feature reusability and avoid over-fitting. LoRA and sparse MoE components adapt features for medical imaging.
2. Multi-task Training: Training is undertaken for 15 epochs in FP16 format. The AdamW optimiser utilises a cosine-based learning rate schedule that reduces from 6e-5 to 1e-6. Weight decay, dropout and label-smoothing are set to 0.15, 0.45 and 0.15 respectively. DiceFocalBoundaryLoss and focal loss are used for segmentation and diagnosis tasks respectively.
3. Discriminative MixUp and Model Selection: Discriminative (non-masked) MixUp (α=0.3, p=0.35) is applied to further class boundary learning, without segment masks becoming smeared. Best performing models are selected based on the maximum validation Dice and Macro-F1 aggregate metric. Validation loss reaches a minimum of 1.7371 at Epoch 14.

4.2 Testing, Evaluation, and Comparative Analysis

All analysis is undertaken on the pristine hold-out set of 768 scans (representing 8 cohorts and 5 modalities). The best model, as identified by the validation aggregate metric, is tested (Epoch 14).

4.2.1 Training Progression and Loss Convergence

Table 4.1 provides epoch-wise training and validation information from final fine-tuning. Figure 4.1 graphically represents trends in train_loss, val_loss, val_dice and val_f1.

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

For each diagnosed cohort, diagnosis is analysed using AUROC, Accuracy, Macro-F1, Macro Precision, Macro Sensitivity and Macro Specificity metrics. Calibration is analysed pre- and post-hoc Temperature Scaling (with TemperatureScaler trained on validation logit outputs). Expected Calibration Error (ECE) and Brier Score are calculated in 15 equal bins (Table 4.2). Hold-out cohort confusion matrices (Figure 4.2) and class-specific ROCs (Figure 4.3) are analysed to investigate class error characteristics.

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

Segmentation performance is analysed for the five cohorts with image pixel ground-truth labels (pulmonology_cxr, pulmonology_cxr_ext, tcga_lgg, busi and ultrasound_nerve). Metrics include Dice, Intersection-over-Union (IoU) and 95th-percentile Hausdorff Distance (HD95).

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

Table 4.4 summarises MC2 coverage, mean prediction set size and rate of model non-commitment (|C(x)| > 1) for each cohort. This analysis confirms that PanOrgan can attain the desired 90% (α=0.10) finite sample coverage across various imaging modalities, without covertly speculating on poor-quality data.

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

Clinicians may submit incomplete data with missing slices or channels (Missing Not At Random). Table 4.5 shows PanOrgan's performance deterioration when 0%, 20% or 40% of channel or slice data is deleted at test-time.

Table 4.5: Performance Under MNAR Input Truncation (0% -> 20% -> 40%).


| Truncation Level | Overall Dice | Macro-F1 | Accuracy (%) | MC2 Coverage (%) | Abstention Rate (%) |
| --- | --- | --- | --- | --- | --- |
| 0% (Full Input) | 0.8068 | 0.8036 | 80.47% | 90.62% | 24.09% |
| 20% Missing | 0.8041 | 0.7915 | 79.17% | 89.58% | 23.83% |
| 40% Missing | 0.7142 | 0.7435 | 74.74% | 87.24% | 25.52% |


![Figure 4.7](../figures/Figure_4_7_Sec4_2_5_MNAR_Stress_Testing.png)

Figure 4.7: Overall PanOrgan Performance and Robustness Under MNAR Missing-Slice Truncation (0%, 20%, and 40%).

4.2.6 Comparative Analysis Against Single-Organ Baselines

Table 4.6 compares PanOrgan with representative single-organ and universal baselines discussed in Chapter 2, in terms of both structure and performance. Figures 4.8 and 4.9 further visualize the six-metric quantitative comparison and structural capability matrix across these paradigms.

Table 4.6: Structural and Metric Comparison with Prior Research Paradigms.


| Framework / Study | Modalities Covered | Joint Seg + Cls | Prompt Mechanism | Zero Patient Leakage | Calibration + MC2 | Latency / Trainable Params | MNAR Tested | Overall Dice / Macro-F1 / AUROC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Single-Organ U-Net / CNN [2], [5], [11] | 1 per model | No | None | Dataset-dependent | No | Separate per-organ models | No | Domain-specific |
| CheXNet [12] | 1 (CXR only) | No (Cls only) | None | Patient-split | No | 121-layer DenseNet (~7M) | No | CXR Cls only |
| nnU-Net [13] | Separate per task | No (Seg only) | None | Dataset-dependent | No | Separate per-task U-Nets | No | Task-specific |
| BiomedCLIP [17] | Multi-modal | No (Cls / Retrieval) | Text prompt (zero-shot) | Pretraining-dependent | No | ViT-B + PubMedBERT | No | Retrieval / Cls only |
| MedSAM [18] | Multi-modal | No (Seg only) | Manual Box / Point prompt | Cohort-dependent | No | ViT-B (~93M) | No | Prompt-dependent |
| Conformal Medical AI [24], [37] | Task-specific | No (Cls only) | None | Split-dependent | Yes (Global CP) | Task-specific | No | Cls coverage only |
| PanOrgan (Proposed) | 5 Unified (CT, CXR, MG, MRI, US) | Yes (Dual Heads) | Automated Clinical Text (OntologyPromptEncoder) | Yes (0 leaks) | Yes (ECE = 0.0409, MC2 α = 0.10, 90.62% cov.) | 97.81 ms/scan / 13.42M trainable (49.45M frozen) | Yes (0/20/40%) | 0.8068 / 0.8036 / 0.9505 |


![Figure 4.8](../figures/Figure_4_8_Sec4_2_6_Baseline_Comparison_6Metrics.png)

Figure 4.8: Six-Metric Quantitative Comparison of PanOrgan Against Single-Organ and Multimodal Baselines.

![Figure 4.9](../figures/Figure_4_9_Sec4_2_6_Baseline_Capability_Matrix.png)

Figure 4.9: Structural Capability Matrix Comparing PanOrgan with Prior Medical AI Frameworks.

4.3 Results and Discussion

Key insights emerged from our analysis of PanOrgan across eight clinical cohorts:

1. Leakage-free, class-balanced data-partitioning mitigates against slice-level over-representation in medical data. With 3,584 class-balanced training scans and pristine validation and testing sets of 768 scans, smooth, non-overfitting training occurs. Test accuracy is 80.47%. Macro-F1 and Macro-AUROC metrics are 0.8036 and 0.9505 respectively.
2. Sparse MoE top-2 routing facilitates common structure learning for different imaging modalities, whilst allowing divergent modalities to utilise suitable pathways. High-contrast CXR cohorts demonstrate strong segmentation performance (Dice = 0.9528 and 0.9486). Global segmentation and IoU scores are 0.8068 and 0.7568. Non-masked application of MixUp ensures sharp class boundary inference.
3. MC2 conformal prediction explicitly reveals cohort-wise model uncertainty. Low-contrast and/or low-volume cohorts such as ultrasound_nerve (66 test scans) and cmmd_mg (66 test scans) display increased MC2 non-commitment. Despite this, an overall 90.63% empirical coverage rate (24.09% non-commitment for α=0.10) is maintained. Strong robustness to 20% and 40% MNAR data deletion also persists.

4.4 Final System Demonstration and Research Findings

As illustrated in Figures 4.5 and 4.6, in our end-to-end research case-study, a user supplies either a 2D image (CXR, mammogram or ultrasound) or 5-slice CT/MRI volume, as well as a medical question, for example "segment and detect lower grade glioma tumor in brain FLAIR MRI." PanOrgan then simultaneously produces a 256x256 segmentation map, temperature-scaled class prediction probabilities and a MC2 conformal prediction set which highlights uncertain predictions for further human analysis if multiple labels exist.


Figure 4.5: Qualitative Segmentation Overlays and Grad-CAM Attention Maps.


Figure 4.6: MC2 Conformal Coverage and Abstention Across Error Levels.

Key research outcomes drawn from our analysis of PanOrgan on the hold-out set include:

1. Leakage-free, Multi-cohort Data-Set: A 4,400-patient, 5,120-image data-set comprising 8 cohorts and 5 modalities was successfully compiled, exhibiting perfect 1:1:1:1 class-partitioning for 3,584 training images, 768 validation images and 768 testing images. No leakage was detected.
2. Cross-modal Modelling: A unified model comprising OmniModalityStem, OntologyPromptEncoder, non-trainable ConvNeXt-Small and 4-expert sparse MoE was shown to effectively manage CT, CXR, MG, MRI and US data within 97.81ms/image.
3. Uncertainty-aware Analysis: Post-hoc Temperature Scaling (T=0.8372, ECE=0.0409), MC2 conformal non-commitment (α=0.10, 90.62% coverage, 24.09% non-commitment) and MNAR data deletion analysis (0%->20%->40%) were incorporated into the analysis workflow.

4.5 Summary

This chapter described PanOrgan's deployment, testing procedures and analysis. Local (MPS) and cloud (CUDA AMP) deployment environments were specified. The zero-leakage, multi-cohort data-testing process was confirmed. Full hold-out analysis was provided for 15-epoch training, diagnosis calibration, 1000-bootstrapped segmentation confidence-intervals, MC2 conformal non-commitment and MNAR analysis. Chapter 5 provides a thesis-wide summary of contributions, quality criteria and constraints, alongside future research opportunities.
