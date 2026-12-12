# Chapter 3


Design and Methodology

Here we document the engineering design behind PanOrgan: dataset curation, patient-isolated splitting, neural architecture, training curriculum, and evaluation protocol. Building on the eight gaps from Chapter 2, we show how five imaging modalities (CT, CXR, MG, MRI, and US) across eight cohorts are standardized without patient leakage, routed through a prompt-conditioned sparse Mixture-of-Experts (MoE) network, and verified via post-hoc calibration and missingness stress tests.

3.1 Methodology

3.1.1 Overview

PanOrgan runs joint anatomical segmentation and diagnostic classification inside one shared PyTorch backbone. Instead of training isolated single-organ networks, we map five imaging domains (CT, CXR, MG, MRI, and US) into a common tensor format, condition feature maps on structured clinical prompts, and enforce finite-sample reliability using Temperature Scaling and Modality-Conditional Conformal Prediction (MC2).

Patient-grouped splitting runs strictly before training-time balancing so zero contamination leaks across folds. Everything runs in Python with PyTorch, timm, and Hugging Face datasets / huggingface_hub on local Apple Silicon (MPS) or cloud CUDA GPUs (Table 3.1).

3.1.2 Proposed Methodology

The overall research workflow of PanOrgan proceeds through six sequential phases, illustrated conceptually in Figure 3.1:

1. Multi-Cohort Ingestion and Patient-Grouped Splitting: Raw scans and masks from eight cohorts (pulmonology_cxr, pulmonology_cxr_ext, busi, cmmd_mg, kidney_ct_abn, tcga_lgg, ultrasound_nerve, and cbis_ddsm) across five modalities (CT, CXR, MG, MRI, and US) are indexed from 20,175 raw files, filtered for noisy or empty slices, and split strictly by patient_id into train, val, and test partitions with zero overlap (leakage_count = 0).

2. Clean 70/15/15 Splitting and Exact 1:1:1:1 Balancing: Class and duplicate skew is removed by curating 5,120 unique clean scans under an exact 70% / 15% / 15% split with 1:1:1:1 class balance: 3,584 training scans (896 per class), 768 validation scans (192 per class), and 768 held-out test scans (192 per class).

3. Cross-Modality Input Normalization: Planar radiographs and ultrasound frames (slab_depth = 1) alongside volumetric MRI/CT slice stacks (slab_depth = 5) are resampled to 256 x 256 pixels and projected into a shared embedding space by OmniModalityStem.

4. Frozen Pretrained Backbone Initialization: We keep the ConvNeXt-Small encoder (49.45M parameters) frozen to preserve general visual filters. Only 13.42M parameters in LoRA adapters, sparse MoE layers, and dual heads update during training.

5. Joint Multi-Task Optimization with Discriminative MixUp: Under FP16 mixed precision and cosine learning-rate decay (6e-5 to 1e-6), PanOrgan jointly optimizes DiceFocalBoundaryLoss segmentation and 4-class classification with label smoothing (0.15), weight decay (0.15), dropout (0.45), and selective non-masked MixUp (α = 0.3, p = 0.35), logging validation loss, Dice, Macro-F1, and accuracy every epoch.

6. Post-Hoc Calibration, MC2 Conformal Abstention, and MNAR Stress Testing: On the frozen checkpoint, we fit scalar Temperature Scaling on validation logits, run Modality-Conditional Conformal Prediction (MC2 at α = 0.10) to flag uncertain cases, and execute MNAR slice-truncation tests (0% -> 20% -> 40%) to measure partial-input degradation.

Figure 3.1: End-to-End PanOrgan Research and Training Workflow.

3.1.3 Requirements Analysis and Design Specification

Before implementing the modeling pipeline, we established explicit functional and non-functional specifications to ensure reproducibility, clinical safety awareness, and cross-platform portability.

Functional Requirements:

Unified Multi-Modal Ingestion: The system must accept both 2D planar scans (CXR, US) and 2.5D/3D slice slabs (MRI, CT) through one consistent dataloader interface.

Prompt-Conditioned Routing: The model must accept structured clinical ontology prompts specifying modality, organ specialty, and target task (joint_seg_cls, multilabel_classification, segmentation, or ssl_anatomy).

Dual-Head Output: Every forward pass produces both pixel-level segmentation logits and diagnostic classification logits, masking out missing supervision cleanly when a cohort supplies only one label type.

Leakage Auditing: The data pipeline must programmatically verify patient_id disjointness across train, val, and test partitions prior to training.

Uncertainty Reporting: The evaluation pipeline must output calibrated probabilities, MC2 prediction sets, abstention rates, and 95% bootstrap confidence intervals (1,000 iterations).

Non-Functional Requirements:

Reproducibility: Fixed random seed (seed = 42) and deterministic split manifests stored in Parquet format.

Compute Portability: Automatic device detection supports Apple Silicon (MPS in float32), NVIDIA cloud GPUs (A100 in bfloat16, L4/T4/P100 in float16 AMP), and CPU fallback.

Fault Tolerance: Step-level checkpoint saving (--checkpoint-every-steps) and resume support so long cloud or local runs recover cleanly from interruptions.

Research Safety Boundary: Explicit non-diagnostic research disclaimers and mandatory uncertainty abstention for ambiguous predictions.

Table 3.1: Software Stack and Hardware Compute Profiles.


| Component | Specification / Configuration | Purpose in PanOrgan |
| --- | --- | --- |
| Programming Language | Python 3.10+ | Core data engineering, training, and evaluation scripts |
| Deep Learning Framework | PyTorch + timm + AMP | Neural architecture, ConvNeXt backbone, mixed-precision training |
| Dataset & Model Hub | Hugging Face datasets & huggingface_hub | Public dataset hosting, versioned checkpoints, cloud sync |
| Tabular & Manifest Storage | Apache Parquet (pyarrow / pandas) | Fast, schema-enforced patient-grouped split manifests |
| Cloud GPU Profile (A100) | batch_size = 24, grad_accum = 2, bfloat16 | High-throughput cloud fine-tuning and evaluation |
| Cloud GPU Profile (T4 / L4) | batch_size = 16, grad_accum = 2, float16 AMP | Standard Colab / Kaggle GPU execution |
| Local Workstation (Apple M4) | batch_size = 8, grad_accum = 4, float32 (MPS) | Local development, debugging, and baseline validation |


3.2 Experimental Design

3.2.1 Dataset Acquisition and Cohort Composition

PanOrgan uses eight audited clinical cohorts across five modalities (CT, CXR, MG, MRI, and US), distilled from 20,175 raw records down to 5,120 clean, duplicate-free scans across 4,400 unique patients. Each sample carries a verified patient_id, cohort, modality, task, and split tag inside a central Parquet manifest.

To block anatomical memorization across neighboring slices, we split strictly by patient_id (leakage_count = 0) into an exact 70% / 15% / 15% partition with 1:1:1:1 class balance: 3,584 training (896 per class), 768 validation (192 per class), and 768 held-out test scans (192 per class). Table 3.2 lists cohort counts and tasks, Figure 3.2 diagrams the zero-leakage pipeline, and Figures 3.3–3.4 plot split distributions.

Figure 3.2: Zero-Leakage Patient-Grouped Data Curation and Sharding Pipeline.

Table 3.2: PanOrgan Eight-Cohort Dataset Composition (0 Patient Leakage).


| Cohort | Modality | Specialty | Unique Patients | Clinical Task & Supervision (Total / Train / Val / Test) |
| --- | --- | --- | --- | --- |
| pulmonology_cxr | CXR | Pulmonology | 1,430 | Lung segmentation & 4-class screening (1,430: 977 / 227 / 226) |
| pulmonology_cxr_ext | CXR | Pulmonology | 1,381 | External thoracic lung segmentation & 4-class screening (1,381: 999 / 191 / 191) |
| busi | US | Oncology (Breast) | 503 | Breast lesion segmentation & diagnostic classification (503: 341 / 83 / 79) |
| cmmd_mg | MG | Oncology (Breast) | 442 | Mammography lesion diagnostic classification (442: 310 / 66 / 66) |
| kidney_ct_abn | CT | Nephrology Oncology | 442 | Renal abnormality CT classification (442: 310 / 66 / 66) |
| tcga_lgg | MRI | Neuro-Oncology | 110 | Lower-grade glioma FLAIR segmentation & detection (438: 308 / 64 / 66) |
| ultrasound_nerve | US | Anesthesiology (Neck) | 47 | Brachial plexus nerve segmentation & presence (438: 308 / 64 / 66) |
| cbis_ddsm | MG | Oncology (Breast) | 45 | Mammography mass classification (46: 31 / 7 / 8) |
| Total | 5 Modalities | Multi-Organ | 4,400 | 5,120 clean scans: 3,584 train (70%) / 768 val (15%) / 768 test (15%) |


Figure 3.3: Training Split Cohort and Diagnostic Class Distribution (n = 3,584).

Figure 3.4: Held-Out Test Split Cohort and Diagnostic Class Distribution (n = 768).

3.2.2 Data Standardization, Harmonization, and Augmentation

Because raw scans differ in resolution, bit depth, and slice count, we resize every image to 256 x 256 pixels while keeping modality-specific depth:

2D Planar Modalities (CXR, MG, US): Single frames keep slab_depth = 1. Each image is intensity-clipped and normalized to zero mean and unit variance.

3D Volumetric Modalities (MRI, CT): Contiguous axial slices are stacked into 5-slice slabs (slab_depth = 5), giving the encoder local through-plane context without full 3D memory overhead.

During fine-tuning, geometric and photometric augmentations (random flips, mild affine shifts, intensity jitter) pair with selective non-masked MixUp (α = 0.3, p = 0.35). Applying MixUp only to classification-only samples keeps segmentation mask boundaries sharp while regularizing class decision boundaries (Figure 3.5).

Figure 3.5: Representative Multi-Modality Scans and Ground-Truth Segmentation Overlays.

3.2.3 PanOrgan Neural Architecture

The PanOrgan model architecture (Figure 3.6) integrates five modular components into a unified PyTorch network:

Figure 3.6: PanOrgan Dual-Branch MoE Architecture, Calibration, and Conformal Pipeline.

1. OmniModalityStem: Converts 1-slice (CXR, MG, US) and 5-slice (MRI, CT) inputs plus 10-dimensional acquisition metadata (meta_input_dim = 10) into one aligned spatial tensor.

We keep convnext_small.fb_in22k_ft_in1k_384 (embed_dim = 384) frozen as the visual backbone, attaching LoRA (rank = 8, alpha = 16.0, dropout = 0.25) with gradient checkpointing to adapt filters without forgetting (Figure 3.7).

3. OntologyPromptEncoder: Maps structured clinical prompts (such as "segment and detect lower grade glioma tumor in brain FLAIR MRI" or "segment brachial plexus nerve structure in neck ultrasound") into 512-dimensional vectors (text_dim = 512) that condition visual features on the active organ and task.

4. Sparse Mixture-of-Experts (MoE) Layer: Routes conditioned tokens across 4 expert sub-networks using top-2 gating (moe_top_k = 2) with a 0.02 auxiliary load-balancing loss. Sparse routing lets modalities share basic edge and texture filters while specializing experts for domain quirks like ultrasound speckle or CT Hounsfield gradients (Figure 3.8).

5. Dual Task Heads: A multi-scale decoder outputs 256 x 256 segmentation masks, while a pooled classification head predicts multiclass_logits across four diagnostic classes.

Figure 3.7: OmniModalityStem and Frozen ConvNeXt-Small with LoRA Backbone.

Figure 3.8: OntologyPromptEncoder and Sparse Top-2 Mixture-of-Experts (MoE) Routing.

Table 3.3: Key Architectural Hyperparameters of PanOrgan.


| Parameter | Configured Value | Role in Model |
| --- | --- | --- |
| Visual Backbone | convnext_small.fb_in22k_ft_in1k_384 | Shared hierarchical visual feature extractor |
| Embedding / Text Dimensions | embed_dim = 384, text_dim = 512 | Aligned visual and clinical ontology feature spaces |
| Spatial Size & Slab Depth | 256 x 256; slab_depth = 5 (MRI/CT), 1 (CXR/US) | Harmonized 2D and 2.5D input geometry |
| LoRA Adaptation | rank = 8, alpha = 16.0, dropout = 0.25 | Parameter-efficient domain adaptation |
| Sparse MoE Routing | num_experts = 4, moe_top_k = 2, aux_weight = 0.02 | Modality-aware specialization with load balancing |
| SACR Self-Supervision | ma_ugm masking, mask_ratio = 0.65, ema_decay = 0.996 | Masked anatomical reconstruction prior learning |


3.2.4 Multi-Stage Training Curriculum and Objective Functions

Training proceeds through a structured multi-stage curriculum so that self-supervised representations stabilize before joint multi-task supervision:

Backbone Freezing & Parameter-Efficient Adaptation: The pretrained ConvNeXt-Small encoder (49,453,152 parameters) stays frozen throughout training; only 13,417,587 parameters in LoRA adapters, the 4-expert sparse MoE router, and dual task heads receive gradient updates.

Optimization runs for 15 epochs in FP16 with AdamW (cosine decay 6e-5 to 1e-6), 0.15 weight decay, 0.45 dropout, and 0.15 label smoothing, summing DiceFocalBoundaryLoss and focal classification.

Regularization & Checkpoint Selection: Selective non-masked MixUp (α = 0.3, p = 0.35) curbs memorization without blurring masks, and checkpointing retains the weights maximizing the validation composite score (0.5 · val_dice + 0.5 · val_f1), which peaks at Epoch 14 (val_loss = 1.7371).

For segmentation, PanOrgan minimizes DiceFocalBoundaryLoss (Lseg), combining region-level Dice overlap, pixel-level Focal loss (to counter class skew on tiny targets like the brachial plexus), and boundary-distance weighting. For classification, label-smoothed focal cross-entropy (label_smoothing = 0.15) pairs with the MoE load-balancing term:

Ltotal = λseg LDiceFocalBoundary + λcls Lcls + λaux LMoE-aux

Model selection saves the checkpoint maximizing the composite validation score (0.5 · val_dice + 0.5 · val_f1) while monitoring val_loss for overfitting.

3.2.5 Post-Hoc Calibration, Conformal Prediction (MC2), and MNAR Stress Testing

Raw softmax probabilities from deep networks are often overconfident. To verify reliability on untouched validation and test data, we apply three post-hoc checks:

1. Temperature Scaling: A scalar temperature T > 0 is tuned on validation logits via negative log-likelihood (TemperatureScaler). This recalibrates confidence without shifting argmax predictions, scored by 15-bin ECE and Brier Score.

2. Modality-Conditional Conformal Prediction (MC2): Rather than one global cutoff, MC2 computes non-conformity quantiles separately per modality/cohort on the validation split at α = 0.10 (targeting 90% coverage). Ambiguous test scans yield multi-label sets (|C(x)| > 1), triggering explicit abstention for radiologist review.

3. MNAR Missingness Stress Testing & Bootstrap Uncertainty: Headline metrics (AUROC, Accuracy, Macro-F1, Sensitivity, Specificity, Dice, IoU, HD95) carry 95% confidence intervals from 1,000 bootstrap resamples. We also test Missing Not At Random (MNAR) protocol truncation by zeroing 0%, 20%, and 40% of input slices or channels (Figure 3.9).

Figure 3.9: Temperature Scaling and Modality-Conditional Conformal Prediction (MC2) Inference Flowchart.

3.3 Project Plan

Six sequential work packages structured the project: scoping, patient-grouped data prep, multi-stage training, cloud runs, uncertainty checks, and thesis writing (Figure 3.10). Milestones and deliverables sit in Table 3.4.

Figure 3.10: PanOrgan Project Execution Gantt Chart.

Table 3.4: PanOrgan Project Plan and Milestone Schedule.


| Phase | Work Package | Key Activities | Primary Deliverable | Target Timeline |
| --- | --- | --- | --- | --- |
| 1 | Literature & Scoping | Survey multi-organ AI, leakage pitfalls, conformal prediction | Chapter 1 & Chapter 2 drafts | Weeks 1–3 |
| 2 | Data Engineering | Ingest 8 cohorts, enforce patient_id split, 1:1:1:1 balancing (5,120 scans) | Zero-leakage Parquet manifest & HF dataset | Weeks 4–6 |
| 3 | Core Architecture | Implement OmniModalityStem, OntologyPromptEncoder, MoE | Unified PyTorch model & YAML config | Weeks 7–9 |
| 4 | Multi-Stage Training | Run 15-epoch frozen-backbone LoRA/MoE + selective MixUp training | Trained checkpoints (best.pt) & loss logs | Weeks 10–12 |
| 5 | Calibration & Stress Tests | Fit Temperature Scaling, MC2 (α=0.10), MNAR (0/20/40%) | Held-out test JSON report & CI tables | Weeks 13–14 |
| 6 | Thesis & Defense Prep | Finalize Chapters 3–6, figures, citations, and defense slides | Complete FYDP report & presentation | Weeks 15–16 |


3.4 Task Allocation

To maintain clear accountability across engineering, experimentation, and academic reporting, project responsibilities were divided between the two team members as summarized in Table 3.5.

Table 3.5: Task Allocation Between Team Members.


| Student | Responsibility | Contribution | Evidence |
| --- | --- | --- | --- |
| MD. Shoaib Khan (0242310005101484) | Architecture, Data Pipeline & Calibration | Implemented OmniModalityStem, OntologyPromptEncoder, sparse MoE routing, DiceFocalBoundaryLoss, patient_id zero-leakage Parquet sharding, MC2 conformal calibration, and MNAR stress tests | Ch. 3–4 |
| Asmita Rahman (0242310005101412) | Cloud Execution, Training & Analysis | Managed Kaggle/Colab GPU fine-tuning runs, MixUp and Temperature Scaling evaluation, literature synthesis, and comparative cohort analysis | Ch. 2–4 |
| Both | Documentation, Standards & Defense | Co-authored Chapters 1–6, verified 55 IEEE references, mapped Washington Accord EP/K/EA/PO matrices, and prepared defense presentation | Ch. 1–6 |


3.5 Risk, Challenges and Mitigation

Unifying five imaging modalities brings real engineering risks. Table 3.6 lists the six biggest risks we faced and how each one was mitigated.

Table 3.6: Technical Risks, Challenges, and Mitigation Strategies.


| Risk / Challenge | Potential Impact | Implemented Mitigation Strategy |
| --- | --- | --- |
| Patient-Level Split Leakage | Inflated test accuracy from memorizing adjacent slices of the same patient | Strict patient_id-grouped splitting enforced prior to balancing, verified via automated leakage_count = 0 audit |
| Severe Cohort & Class Skew | Large cohorts (tcga_lgg, pulmonology_cxr) dominate gradients; poor minority recall | Curated 5,120 unique clean scans balanced 1:1:1:1 across 4 classes (3,584 train / 768 val / 768 test) |
| Noisy or Unlabeled Public Cohorts | Wasted pelvic MRI scans or noisy pseudo-label corruption | Excluded cohorts without valid positive/diagnostic labels during curation to keep supervision clean |
| Hardware Memory & Runtime Limits | Out-of-memory errors on 8–16 GB GPUs or slow local runs | LoRA (rank = 8), gradient checkpointing, AMP (bfloat16/float16), and step-level checkpoint resuming |
| Overconfident Softmax Predictions | Silent misclassifications on noisy ultrasound or small-patient CT scans | Post-hoc Temperature Scaling combined with MC2 (α = 0.10) abstention sets flagging ambiguous cases |
| Missing-Slice Degradation (MNAR) | Sudden accuracy drop when volumetric protocols are truncated | Explicit MNAR stress testing (0% -> 20% -> 40%) to measure and bound degradation before reporting |


3.6 Summary

This chapter covered PanOrgan's engineering design: system requirements, the patient-isolated eight-cohort dataset (5,120 scans, 4,400 patients, 1:1:1:1 balance, 70% / 15% / 15% split), OmniModalityStem, OntologyPromptEncoder, frozen ConvNeXt-Small + LoRA, sparse MoE, dual heads, 15-epoch regularized training, Temperature Scaling, MC2 abstention, and MNAR stress testing, alongside project planning and risk controls. Chapter 4 reports the implementation details and empirical results.
