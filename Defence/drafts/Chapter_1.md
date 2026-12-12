# Chapter 1


Introduction

Hospital radiology departments rarely work with a single scanner. Yet most automated screening models stay locked to one organ and one imaging device. Here we introduce PanOrgan, a unified system for joint anatomical segmentation and diagnostic classification across five modalities: Computed Tomography (CT), Chest Radiography (CXR), Mammography (MG), Magnetic Resonance Imaging (MRI), and Ultrasound (US), spanning eight clinical cohorts. Below, we explain why isolated single-organ pipelines break down in practice, then outline our patient-grouped data pipeline (Section 3.2), shared model design, uncertainty calibration, and how the rest of this thesis is organized.

1.1 Introduction

Most medical imaging models target one disease in one scan type. PanOrgan takes a single-model route across five modalities, handling both 2D images and 3D slice stacks to output masks and calibrated diagnoses. We kept patients strictly isolated across splits, balanced all classes, and flagged uncertain cases for human review. Because this is an academic research prototype, hospital trials are required before any clinical use.

Radiologists switch between imaging physics every day because different tissues require different contrast mechanisms. Neurologists read fluid-attenuated MRI sequences to separate lower-grade glioma margins from surrounding white matter [2], [53]. Urologists rely on multiparametric MRI to inspect internal prostate zones [3], [4]. Chest radiography works differently: it flattens the ribcage, heart, and lungs into one low-dose 2D projection, serving as the routine first screen for pneumonia, opacity, and pleural effusion [5], [6]. In abdominal oncology, calibrated Hounsfield-unit CT slices help stage renal masses and tumor grade [8], [9]. Meanwhile, anesthesiologists use high-frequency B-mode ultrasound at the bedside to locate neck nerve bundles without radiation [10], [26]. Interpreting this mix manually demands years of training. Scanner differences, slice thickness shifts, motion blur, and acoustic speckle slow down reporting and cause inter-reader disagreement [30].

Over the last decade, convolutional neural networks (CNNs) and encoder-decoder models replaced hand-crafted intensity rules by learning edges, textures, and shapes directly from pixels [11], [30]. Pretrained backbones and self-supervised reconstruction also made training viable when dense hospital masks are scarce [34]. In neuroimaging, for instance, U-Net variants and transfer-learning classifiers routinely segment FLAIR hyperintensities in lower-grade gliomas and classify axial brain MRI slices [2], [11] (see Chapter 2, Section 2.2).

Parallel progress took place in chest X-rays, abdominal CT, and ultrasound. Large hospital CXR archives enabled multi-label classifiers to screen fourteen thoracic findings simultaneously, while encoder-decoder networks traced lung fields even under fluid or consolidation [5], [12]. For renal oncology, researchers paired abdominal CT slices with pathology reports to separate low-grade (G1/G2) from high-grade (G3/G4) clear cell renal cell carcinoma [8], [9], [25]. Ultrasound posed tougher signal-to-noise challenges, with segmentation networks trained to outline brachial plexus nerves despite heavy speckle noise [10], [26].

Bringing those standalone models into an actual hospital department exposes major engineering headaches. Almost every published model follows a one-organ, one-network pattern. Running brain MRI, chest X-ray, kidney CT, and nerve ultrasound together means maintaining four or five separate codebases, preprocessing scripts, and GPU memory footprints—with zero shared visual features. Worse, many slice-based studies still split volumetric CT or MRI scans randomly at the image level [36]. When 300 neighboring axial slices from one patient get shuffled into both train and test sets, the network memorizes that patient's anatomy, scores 98% on paper, and fails on new patients. Class imbalance, overconfident softmax scores on ambiguous cases, and sharp drops when slices are missing make clinical adoption even harder [23], [24], [39].

To tackle these gaps directly, PanOrgan unifies five modalities (CT, CXR, MG, MRI, and US) across eight audited cohorts (Section 3.2.1): Pulmonary Chest Radiography (pulmonology_cxr), Extended Thoracic Radiography (pulmonology_cxr_ext), Breast Ultrasound (busi), Chinese Mammography Database (cmmd_mg), Kidney CT Abnormality (kidney_ct_abn), Brain Lower-Grade Glioma MRI (tcga_lgg), Brachial Plexus Ultrasound (ultrasound_nerve), and Breast Mammography (cbis_ddsm). Every scan enters a shared spatial harmonizer (OmniModalityStem), receives structured clinical text conditioning (OntologyPromptEncoder), and passes through a sparse Mixture-of-Experts (MoE) backbone into joint segmentation and classification heads (Section 3.2.3).

Our main question is simple. Can one prompt-conditioned network, trained on patient-isolated balanced shards, segment anatomy and classify disease while abstaining when unsure? Raw accuracy is not enough here. We measure sensitivity, specificity, Macro-F1, ROC-AUC, Dice, HD95, calibration error, conformal set sizes, and missing-slice drop (Section 4.2).

This thesis ties clean multi-cohort data engineering to unified modeling and uncertainty control. Below are our motivation, ten objectives, methodology, key results, and chapter outline.

1.2 Motivation

Why build a single multi-organ model when single-organ classifiers already exist? Both clinical pressure and software maintenance point to the same reason. Brain gliomas, pulmonary infections, renal carcinoma, and peripheral nerve injuries all carry high stakes—spotting a high-grade renal mass on CT or delineating a glioma margin before surgery directly alters care. Yet radiologists face mounting scan backlogs, and manual slice contouring takes time busy hospitals lack.

Switching across imaging physics makes manual reading even more tiring. Chest X-rays collapse ribs, heart, and lungs onto one 2D plane. Brain and prostate MRIs vary across scanner vendors, abdominal CT relies on calibrated X-ray attenuation, and B-mode ultrasound introduces grainy acoustic speckle. Keeping peak sensitivity across hundreds of mixed studies per shift invites fatigue-driven misses on subtle frames [30], [35].

Deep learning can triage these queues, but maintaining eight separate models scales poorly. Each standalone pipeline duplicates storage, data loaders, and low-level visual feature learning (edges, gradients, cavity borders). Smaller cohorts pay the highest price under isolation. In our dataset, cbis_ddsm (45 patients) and ultrasound_nerve (47 subjects) have limited patient diversity alone. Trained inside a shared backbone alongside thousands of chest X-rays, breast ultrasounds, mammograms, renal CTs, and brain MRIs, small cohorts benefit from shared spatial priors instead of starting from scratch (Chapter 3, Section 3.2).

Data hygiene and class skew were equally decisive. Raw public archives are rarely ready for fair benchmarking. Auditing our initial 20,175 raw scans uncovered heavy duplicate oversampling, 48 empty or corrupted slices, and noisy or unlabeled cohorts (nih_cxr14 with zero positive labels, unlabeled prostatex_mri, and the tiny 15-patient tcga_kirc_ct set). We replaced those noisy sets with clean kidney CT (kidney_ct_abn) and mammography (cmmd_mg, cbis_ddsm) cohorts, curating 5,120 duplicate-free scans across eight cohorts under an exact 70% / 15% / 15% patient-grouped split with 1:1:1:1 class balance (3,584 train / 768 val / 768 test).

Honest evaluation also shaped the architecture. Overall accuracy can easily hide a broken medical classifier—predicting 'normal' on 95% of an imbalanced dataset scores high while missing every sick patient. Even with decent F1-scores, neural networks routinely emit overconfident softmax probabilities [23], [24]: a 0.92 score does not mean a 92% chance of being right. In triage, silent overconfidence is dangerous. Combining post-hoc Temperature Scaling with Modality-Conditional Conformal Prediction (MC2) converts raw logits into calibrated prediction sets with finite-sample coverage guarantees, flagging uncertain scans instead of guessing (Section 3.2.5).

Hospital scans are messy. Top or bottom slices get cut off, contrast phases get skipped, and motion blurs frames. Does PanOrgan learn real anatomy or just slice-count shortcuts? Our Missing-Not-At-Random (MNAR) stress tests drop up to 40% of input slices during testing to find out (Chapter 4, Section 4.2.5).

Healthcare constraints in Bangladesh shaped this design too. Referral hospitals in Dhaka process huge daily queues, while district clinics often run X-ray and ultrasound without full-time subspecialty radiologists. Our pipeline auto-detects whatever hardware is available—Apple Silicon Mac Mini or cloud GPU—keeping experiments practical locally.

Keeping total project spending to BDT 10,000 (well below a BDT 50,000 ceiling) also proves that multimodal medical AI does not demand enterprise GPU clusters. By uniting anatomical segmentation and calibrated classification in one open codebase, PanOrgan offers a safety-aware research baseline shaped by clinical workloads, leakage control, 1:1:1:1 balancing, and conformal abstention.

1.3 Objectives

This thesis builds, audits, trains, and evaluates PanOrgan as a unified multi-task framework across five radiological modalities (CT, CXR, MG, MRI, and US) and eight clinical cohorts. Leak-free patient splitting, balanced multi-cohort training, and honest uncertainty reporting take priority over inflated single-split scores.

Ten concrete objectives guide the work:

1. Literature and Gap Synthesis: Survey peer-reviewed work on single-modality CNNs, multi-task segmentation-classification networks, medical foundation models, and uncertainty calibration [1]–[24] to pinpoint open gaps in multi-organ screening (Chapter 2, Section 2.2–2.3).

2. Eight-Cohort Dataset Curation: Starting from 20,175 raw scans, we kept 5,120 clean records across pulmonology_cxr, pulmonology_cxr_ext, busi, cmmd_mg, kidney_ct_abn, tcga_lgg, ultrasound_nerve, and cbis_ddsm, dropping noisy or empty slices (Chapter 3, Section 3.2.1).

3. Zero-Leakage Patient Partitioning: Split all 5,120 clean scans (4,400 unique patients) strictly by patient_id into 70% training (3,584), 15% validation (768), and 15% held-out testing (768), confirming programmatically that zero patients cross split boundaries (leakage_count = 0).

4. Standardized Sharding and 1:1:1:1 Class Balancing: Pack raw DICOM, NIfTI, and PNG/JPG scans into 19 compressed 256 × 256 .npz WebDataset .tar shards (3.32 GB) with exact 1:1:1:1 class balance per split (896 per class in train; 192 per class in val and test) and zero oversampled duplicates.

5. Modality and Prompt Conditioning Modules: Build OmniModalityStem for 2D/3D spatial alignment and OntologyPromptEncoder to condition visual features on structured organ, modality, and task prompts inside a sparse Mixture-of-Experts (MoE) backbone.

6. Frozen-Backbone Regularized Optimization: Keep the pretrained ConvNeXt-Small visual encoder (49.45M parameters) frozen and train 13.42M LoRA, sparse MoE, and dual-head parameters for 15 epochs using FP16 AMP, cosine learning-rate schedule, DiceFocalBoundaryLoss, label smoothing (0.15), and selective non-masked MixUp (α = 0.3, p = 0.35).

7. Hardware-Adaptive Execution Pipeline: Run one training and evaluation notebook that detects Apple Silicon (MPS), NVIDIA CUDA GPUs, or CPU fallback, setting batch size, gradient accumulation, precision, and atomic checkpoints automatically (Chapter 4, Section 4.1–4.2).

8. Multi-Metric Segmentation and Classification Assessment: Score held-out predictions with Accuracy, Macro Precision, Macro Recall (Sensitivity), Macro Specificity, Macro-F1, ROC-AUC, confusion matrices, Dice, Intersection-over-Union (IoU), and 95th-percentile Hausdorff Distance (HD95) plus bootstrap confidence intervals (Chapter 4, Section 4.1–4.2).

9. Post-Hoc Calibration and Conformal Abstention: Fit Temperature Scaling and Modality-Conditional Conformal Prediction (MC2, α = 0.10) on validation logits to measure Expected Calibration Error (ECE), Brier Score, empirical coverage, prediction set size, and abstention rate.

10. Missingness Stress Testing and Limitation Analysis: Measure segmentation and classification drop under Missing-Not-At-Random (MNAR) input truncation (0%, 20%, and 40%) and document dataset limits, small-patient bottlenecks, and clinical validation needs (Chapters 4 and 6).

Completing these ten steps yields a transparent, reproducible multimodal pipeline. Every quantitative metric in this thesis comes from verified held-out test runs on the balanced eight-cohort dataset.

1.4 Methodology

We avoided separate per-dataset scripts. Every scan goes through one pipeline: sharding, patient-grouped splitting, spatial-prompt encoding, multi-task training, and post-hoc calibration (Chapter 3).

Dataset Collection and Cohort Composition

PanOrgan's repository holds 5,120 clean scans from 4,400 unique patients across eight cohorts and five modalities (CT, CXR, MG, MRI, US; Table 3.2):

• Pulmonary Chest Radiography (pulmonology_cxr & pulmonology_cxr_ext): Frontal chest X-rays with lung masks and four classes from 1,430 and 1,381 patients. Combined, they supply 2,811 scans (1,976 train, 418 val, 417 test).

• Breast Ultrasound (busi) & Mammography (cmmd_mg, cbis_ddsm): Breast ultrasound frames with lesion masks (503 patients: 341 train, 83 val, 79 test) alongside mammography cohorts cmmd_mg (442 patients: 310 train, 66 val, 66 test) and cbis_ddsm (45 patients: 31 train, 7 val, 8 test).

• Renal CT Abnormality (kidney_ct_abn): Abdominal CT slices for renal abnormality classification across 442 patients (442 scans: 310 train, 66 val, 66 test).

• Brain Lower-Grade Glioma MRI (tcga_lgg): Axial FLAIR brain MRI slices with manual tumor masks across 110 patients (438 scans: 308 train, 64 val, 66 test).

• Brachial Plexus Ultrasound (ultrasound_nerve): Neck B-mode ultrasound frames with expert nerve contours across 47 subjects (438 scans: 308 train, 64 val, 66 test).

• Excluded Noisy/Unlabeled Cohorts: During auditing, we removed nih_cxr14 (zero positive labels), unlabeled prostatex_mri, the 15-patient tcga_kirc_ct cohort, and 48 black/low-foreground slices so supervised calibration and conformal prediction remain clean.

All eight cohorts map into a 1:1:1:1 four-class taxonomy (Normal/Benign, Lesion/COVID, Opacity/Malignant, and Viral Pneumonia), while five cohorts (pulmonology_cxr, pulmonology_cxr_ext, busi, tcga_lgg, and ultrasound_nerve) also carry dense pixel-level masks (628 test masks).

Data Preprocessing, Sharding, and Class-Balancing Strategy

Raw medical files were resampled to 256 × 256 floating-point arrays with pixel/voxel spacing (spacing_mm), normalized axial position (body_coord_z), modality IDs, and task prompts, then packed into 19 sequential .tar WebDataset shards (3.32 GB). We split strictly by patient_id (70.0% train, 15.0% val, 15.0% test; 0 patient overlap) with exact 1:1:1:1 class balance (896 per class across 3,584 train rows; 192 per class across 768 val and 768 test rows) and zero duplicate IDs (Section 3.2.2).

Unified Model Architecture

PanOrgan is implemented in PyTorch around four connected modules (detailed in Chapter 3, Section 3.2.3):

1. OmniModalityStem: Maps variable-channel 2D images and 2.5D/3D slice stacks from MRI, CT, CXR, and US into aligned spatial tensors carrying modality and spacing embeddings.

2. OntologyPromptEncoder: Turns structured text prompts describing the organ, modality, and target task into conditioning vectors so the network knows what anatomy or pathology to query.

3. Shared Sparse Mixture-of-Experts (MoE) Backbone: Extracts multi-scale visual features while routing tokens across specialized expert blocks regularized by an auxiliary load-balancing loss (moe_aux_loss).

4. Dual Segmentation and Classification Heads: A U-Net-style decoder predicts 256 × 256 segmentation logits while pooled multi-scale features drive diagnostic classification and auxiliary axial-coordinate regression.

Training Curriculum and Hardware Adaptation

Training runs for 15 epochs with AdamW (cosine decay 6e-5 to 1e-6), FP16 automatic mixed precision, weight decay (0.15), dropout (0.45), and label smoothing (0.15) using BalancedModalityBatchSampler. While the pretrained ConvNeXt-Small encoder (49,453,152 parameters) stays frozen, 13,417,587 LoRA, sparse MoE, and dual-head parameters optimize DiceFocalBoundaryLoss and focal classification with selective non-masked MixUp (α = 0.3, p = 0.35). Atomic checkpoints track the validation composite score, peaking at Epoch 14 (val_loss = 1.7371).

Validation and Leakage Control

Model selection, temperature scaling, and conformal quantile fitting touch only the 768 validation scans. Pre-flight checks confirm patient_leakage == 0 and zero val/test duplicates before every run.

Evaluation Metrics and Uncertainty Calibration

Held-out testing on the 768 untouched test scans reports four groups of metrics (detailed in Chapter 4, Section 4.2):

• Classification: Accuracy, Macro Precision, Macro Recall (Sensitivity), Macro Specificity, Macro-F1, ROC-AUC, and Confusion Matrices.

• Segmentation: Dice Similarity Coefficient, Intersection-over-Union (IoU), and 95th-percentile Hausdorff Distance (HD95, mm) with 95% bootstrap confidence intervals.

• Calibration: Post-hoc Temperature Scaling (T) evaluated via Expected Calibration Error (ECE) and Brier Score.

• Conformal Prediction and Missingness: Modality-Conditional Conformal Prediction (MC2, α = 0.10) measuring empirical coverage, set size, and abstention rate, alongside MNAR input truncation tests (0%, 20%, 40%).

1.5 Project Outcome

Both the PyTorch codebase and the audited dataset are public, spanning Brain Glioma MRI, Pulmonary CXR, Renal CT, Brachial Plexus Ultrasound, and Breast Mammography/Ultrasound.

First, on the data side, we built a leak-free eight-cohort WebDataset archive (5,120 clean scans, 3.32 GB, 4,400 unique patients; Chapter 3, Section 3.2). Automated audits confirm a 70% / 15% / 15% patient split (3,584 / 768 / 768) with zero cross-split leakage, zero duplicates, and 1:1:1:1 class balance.

On the modeling side, we implemented PanOrgan (OmniModalityStem, OntologyPromptEncoder, sparse MoE backbone, dual segmentation-classification heads, TemperatureScaler, and MC2 calibration) inside a hardware-adaptive notebook that runs on Apple Silicon (MPS), NVIDIA CUDA GPUs, and CPU fallback (Chapter 4, Section 4.1–4.2).

Third, full 15-epoch training and held-out evaluation on the untouched 768-scan test split yielded the following verified empirical results (detailed in Chapter 4):

Held-out classification across 768 test scans reaches 0.9505 ROC-AUC and 80.47% accuracy. Macro-F1 is 0.8036, Macro Precision 0.8029, Macro Sensitivity 0.8047, and Macro Specificity 0.9349.

• Held-Out Segmentation (n = 628 test masks across pulmonology_cxr, pulmonology_cxr_ext, tcga_lgg, busi, and ultrasound_nerve): Mean Dice reaches 0.8068 (95% CI: 0.7835–0.8293), Mean IoU 0.7568 (95% CI: 0.7324–0.7805), and Mean HD95 41.33 px.

• Calibration & Conformal Coverage (MC2, α = 0.10): Temperature T = 0.8372 gives 0.0409 ECE, 90.62% marginal coverage, 1.241 mean set size, and 24.09% abstention.

• MNAR Truncation Stress (0% -> 20% -> 40%): Held-out Dice reads 0.8068 at baseline, 0.8041 at 20% missing, and 0.7142 at 40% missing. Corresponding Macro-F1 scores are 0.8036, 0.7915, and 0.7435.

PanOrgan serves as a calibrated multi-organ research baseline that flags uncertain scans instead of guessing. Because all checkpoints remain experimental, multi-center clinical trials and radiologist review are still required before hospital use.

1.6 Organization of the Report

The remaining chapters follow the project from problem definition and literature review through system design, empirical evaluation, engineering standards, and conclusions.

Chapter 1, Introduction, frames the clinical need for multi-modality screening across CT, CXR, MG, MRI, and Ultrasound, explains why single-organ silos and slice leakage hurt trust, and summarizes our motivation, ten objectives, eight-cohort dataset, unified pipeline, and deliverables.

Chapter 2, Background, reviews convolutional backbones, multi-scale segmentation decoders, prompt conditioning, class-imbalance training, and probability calibration. It surveys studies across brain MRI, chest X-ray, renal CT, and nerve ultrasound, compares prior frameworks in tables, and defines eight open research gaps.

Chapter 3, Design and Methodology, details cohort auditing, patient_id splitting, WebDataset sharding, 1:1:1:1 balancing, OmniModalityStem, OntologyPromptEncoder, sparse MoE routing, losses, Gantt milestones, task allocation, and risk mitigation.

Chapter 4, Implementation and Results, covers the software stack, hardware-adaptive notebook, evaluation formulas, per-cohort metrics, temperature scaling, MC2 coverage, and MNAR stress tests.

Chapter 5, Engineering Standards and Design Challenges, maps the project to formal accreditation criteria: software/hardware/communication standards, ethics, societal and environmental impact, budget comparison, Complex Engineering Problem (EP1–EP7), Knowledge Profiles (K1–K8), Engineering Activities (EA1–EA5), and the PO traceability matrix.

Chapter 6, Conclusion, summarizes our main findings, discusses small-patient cohort limits and external validation gaps, and outlines next steps.
