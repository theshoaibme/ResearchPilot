# Chapter 3


Design and Methodology

We describe here the end-to-end engineering, data preparation, model, training and assessment procedures for our PanOrgan system. Building upon the research gaps described in Chapter 2, this section describes how five medical imaging modalities (CT, CXR, MG, MRI and US) and eight clinical data cohorts are patient-grouped and subsequently processed by a prompt-aware sparse Mixture-of-Experts model. Posterior calibration and Missing Not At Random (MNAR) analysis are then performed.

3.1 Methodology

3.1.1 Overview

Our PanOrgan system is an end-to-end multi-modal, multi-task medical image analyser which performs concurrent segment and classify operations based on a shared model. We merge the five medical imaging modalities (CT, CXR, MG, MRI and US) into a standardised tensor, direct model feature-extraction using prompt-based clinical task information and enforce finite sample generalisation via posterior calibration and Modality-Conditional Conformal Prediction (MC2).

Separation of data preparation, training and optimisation stages ensures patient-grouped data is exclusively used within each. Software has been written in Python and uses PyTorch, timm, and Hugging Face datasets/huggingface_hub to allow repeatable local (MPS) and cloud (CUDA GPU) execution. Hardware details can be seen in Table 3.1.

3.1.2 Proposed Methodology

The general PanOrgan methodology comprises the following six stages (shown schematically in Figure 3.1):

1. Multi-Cohort Data Loading and Patient-Grouped Division: Medical image data and gold-standard ground-truth information is loaded for the eight clinical data cohorts (pulmonology_cxr, pulmonology_cxr_ext, busi, cmmd_mg, kidney_ct_abn, tcga_lgg, ultrasound_nerve and cbis_ddsm). Following noise and empty image slice removal, multi-cohort patient-grouped train, val and test data divisions (with zero leakage; leakage_count = 0) are formed.
2. Clean 70/15/15 Division and Precise 1:1:1:1 Class Balance: Extreme class and duplication bias is removed to leave 5,120 clean patient-grouped images. An exact 70%/15%/15% train/val/test division is formed together with an even 1:1:1:1 distribution of 4 diagnostic classes. This comprises 3,584 train (896 per class), 768 val (192 per class) and 768 pristine test (192 per class) samples.
3. Cross-Modality Image Standardisation: OmniModalityStem maps 2D medical images (CXR, US) and MG data to a shared embedding space. Similarly, 3D MRI/CT volumetric data is organised into 5-slice groups and mapped by OmniModalityStem (slab depth = 1 for 2D data; slab depth = 5 for 3D).
4. Pretrained Model Initialisation: The ConvNeXt-Small model (49.45M parameters) is frozen to retain generic feature knowledge and avoid overfitting to the diverse medical imaging data. LoRA adapters (13.42M parameters), together with sparse MoE and dual task heads, are trained to enable multi-body analysis.
5. Concurrent Multi-Task Learning with Selective MixUp: Using FP16 precision and cosine learning rate change (from 6e-5 to 1e-6), PanOrgan concurrently trains models to both segment and diagnose. Supervision includes DiceFocalBoundaryLoss, label-smoothing (0.15), weight decay (0.15), and selective unmasked MixUp (α = 0.3, p = 0.35). Validation loss and Dice, Macro-F1 and accuracy are monitored per training epoch.
6. Posterior Calibration, MC2 Conformal Abstention and MNAR Analysis: Posterior calibration is performed on val data logits. Modality-Conditional Conformal Prediction (MC2 with α = 0.10) then generates modality-specific prediction sets along with an associated 'abstain' indicator. MNAR analysis evaluates model resilience to data loss through progressive 0%->20%->40% slice channel truncation.


Figure 3.1: End-to-End PanOrgan Research and Training Workflow.

3.1.3 Requirements Analysis and Design Specification

Prior to implementation, functional and non-Functional Requirements were analysed to guarantee reproducibility, medical safety awareness and platform portability.

Functional Requirements:

- Unified Multi-Modal Ingestion: The system must be able to process 2D medical data (CXR and US) and/or 2.5D or 3D slice data (MRI and CT) via a common data loader.
- Prompt-Conditioned Routing: The model should take in prompt-based clinical information to define medical data modality, body area and task type (joint_seg_cls, multilabel_classification, segmentation and/or ssl_anatomy).
- Dual-Head Output: During inference, the system should simultaneously generate both segment and diagnosis prediction logits. Where only one type of supervision is provided for a given cohort, appropriate masking should occur.
- Leakage Auditing: Patient groupings must automatically check for exclusivity of patient_ids in train, val and test data.
- Uncertainty Reporting: Alongside calibrated prediction probabilities, the assessment procedure should additionally report MC2 prediction sets, 'abstain' rates and 95% bootstrapped confidence intervals (1,000 bootstraps).

Non-Functional Requirements:

- Reproducibility: System operation should be repeatable with a fixed random seed (seed = 42) and train/val/test data division saved as Parquet files.
- Compute Portability: Hardware should be automatically recognised for Apple Silicon (MPS, float32), cloud NVIDIA GPUs (A100, bfloat16; L4/T4/P100, float16 AMP), and CPU as an alternative.
- Fault Tolerance: Checkpoints should frequently (via --checkpoint-every-steps) and automatically be stored to enable smooth continuation of either cloud or local system operation if interrupted.
- Research Safety Boundary: Appropriate non-medical research warning statements should appear and the model should explicitly 'abstain' from making diagnoses where predictions are uncertain.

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

PanOrgan has been assessed on eight expertly selected multi-modal medical image data cohorts. From 20,175 original data entries, 5,120 unique clean data items were chosen representing 4,400 distinct patients. All data include validated patient_id, cohort, data modality, task and data division information, and are collated into a central Parquet file.

To avoid data 'memorising', patient_id exclusivity is strictly maintained (leakage_count = 0). Data is then precisely divided into 70%/15%/15% train/val/test sections and distributed evenly (1:1:1:1) by diagnostic class. This gives 3,584 train (896 per class), 768 val (192 per class) and 768 pristine test (192 per class) data points. Table 3.2 summarises the cohorts, modalities and number of patients for each, together with relevant tasks. Figure 3.2 demonstrates the exclusive data selection and division process. Figures 3.3 and 3.4 display train and test cohort and class distributions.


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

Medical image data varies considerably in pixel dimensions, colour depth and data dimensionality. All images are first uniformly resampled to 256x256 pixels. Modality-specific depth is then maintained:

2D Modalities (CXR, MG, US): Images are treated as slab_depth = 1. Each is then normalised to have zero mean and unit standard deviation post-intensity clamping.

3D Modalities (MRI, CT): Consecutive axial slices are collated into 5-slice groups (slab_depth = 5) to allow the model to analyse in-plane body structures. Full 3D data memory overheads are avoided.

As well as conventional data augmentation (including random reflections, modest affine transformations and intensity alteration), supervised fine-tuning additionally utilises selective unmasked MixUp (α = 0.3; applied with probability p = 0.35). Unmasked application of MixUp to classification data ensures that segment data 'mask' edges remain well-defined. Simultaneously, classification class boundaries are regularised. Example data and gold standard segment overlay data can be seen in Figure 3.5.


Figure 3.5: Representative Multi-Modality Scans and Ground-Truth Segmentation Overlays.

3.2.3 PanOrgan Neural Architecture

Our PanOrgan system comprises the following five interlinked elements within a PyTorch model:


Figure 3.6: PanOrgan Dual-Branch MoE Architecture, Calibration, and Conformal Pipeline.

1. OmniModalityStem: Transforms patient-grouped 1-slab (CXR, MG, US) and 5-slab (MRI, CT) data and 10-dimensional meta-information (meta_input_dim = 10) into a standardised feature tensor.
2. ConvNeXt model with LoRA: ConvNeXt employs a common visual encoder of type convnext_small.fb_in22k_ft_in1k_384 (embed_dim = 384). Efficient model adaptation is enabled by addition of Low-Rank Adaptation (LoRA; rank = 8; alpha = 16.0; dropout = 0.25) and gradient checkpointing to modify higher order visual feature knowledge without excessive forgetting. See Figure 3.7 for OmniModalityStem and frozen ConvNeXt-Small with LoRA model structure.
3. OntologyPromptEncoder: Prompt clinical information (for example, "segment and detect lower grade glioma tumor in brain FLAIR MRI" or "segment brachial plexus nerve structure in neck ultrasound") is converted into 512-dimension prompt embeddings (text_dim = 512), which in turn control visual features based on the current body and task.
4. Sparse Mixture-of-Experts (MoE): Conditional features are directed to 4 body-related 'expert' sub-models by top-2 MoE gating (moe_top_k = 2) with an additional 0.02 weight on a load-balancing loss function. While enabling shared edge and texture feature analysis between modalities, separate experts permit modality-specific features such as ultrasound speckle or CT Hounsfield gradient information to be analysed. Figure 3.8 shows OntologyPromptEncoder prompt encoding and top-2 sparse MoE distribution.
5. Dual Task Heads: A multi-scale segment head creates 256x256 pixel segment predictions. A pooled classification head then produces 4-class multiclass_logits.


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

Training is conducted in a staged manner to first establish stable self-supervision, and then enable multi-task supervision. During training:

- Backbone Freezing and Parameter-Efficient Adaptation: The pre-trained ConvNeXt-Small encoder (49,453,152 parameters) is frozen. Thus, only 13,417,587 model parameters (those of LoRA adapters, and 4 expert sparse MoE and dual segment and classification heads) are updated.
- Multi-Task Training: Training continues for 15 epochs in FP16 mixed precision. The learning rate is cosine-decreased (from 6e-5 to 1e-6), alongside weight decay (0.15), dropout (0.45) and label-smoothing (0.15). Models are trained in parallel for both segment (DiceFocalBoundaryLoss) and classification (focal loss) tasks.
- Regularisation and Model Selection: Selective unmasked MixUp (α = 0.3; p = 0.35) is again applied to further regularise models and avoid memorisation, whilst maintaining precise segment masks. The best model is then selected based on the highest value of the combined val score (0.5 × val_dice + 0.5 × val_f1), which is achieved at Epoch 14 (val_loss = 1.7371).

PanOrgan employs a hybrid loss function to segment body structures. This combines a Dice overlap measure, Focal loss (to counteract class imbalance affecting small body areas e.g., brachial plexus) and distance weighting in the following way:

Ltotal = λseg LDiceFocalBoundary + λcls Lcls + λaux LMoE-aux

the additional MoE load-balancing loss. Again, the best model is chosen based on the highest value of the combined val score (0.5 × val_dice + 0.5 × val_f1) and val_loss is monitored to detect over-fitting.

3.2.5 Post-Hoc Calibration, Conformal Prediction (MC2), and MNAR Stress Testing

Given that deep neural networks often over-estimate confidence levels in their predictions, we perform the following three formal verification analyses on the pristine val and test data:

1. Temperature Scaling: A positive Temperature Scaling value T is learnt from val data logits to re-calibrate model confidence. However, top-1 predicted classes are unaffected. Model calibration is assessed using 15-binned Expected Calibration Error (ECE) and Brier Score.
2. Modality-Conditional Conformal Prediction (MC2): In contrast to a single global value, MC2 separately identifies non-conformity quantiles according to modality and/or cohort for val data. These are determined for a desired MC2 miscoverage rate of α = 0.10 (equating to 90% marginal coverage). Test data with uncertain prediction results in multi-class prediction sets (|C(x)|>1). The model will then explicitly 'abstain' to allow radiologists to reassess.
3. MNAR Data Absence Analysis and Bootstrapping: 95% confidence intervals for key assessment indicators (AUROC, Accuracy, Macro-F1, Sensitivity, Specificity, Dice, IoU and HD95) are derived from 1,000 bootstrapped data resamples. Furthermore, model robustness to data loss is analysed by incrementally setting to 0% (then 20%; then 40%) of data slices and/or channels and analysing resulting performance impact. The overall Temperature Scaling and MC2 Conformal Prediction 'abstain' workflow is presented in Figure 3.9.


Figure 3.9: Temperature Scaling and Modality-Conditional Conformal Prediction (MC2) Inference Flowchart.

3.3 Project Plan

Work was organised into 6 work packages to sequentially address 1) scope definition, 2) patient-grouped data preparation, 3) staged training, 4) cloud acceleration, 5) verification and 6) thesis documentation (Figure 3.10). Table 3.4 describes the planned stage objectives and associated outcomes.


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

To ensure well-defined roles for team members in modelling, experimentation and thesis documentation, work was allocated as summarised in Table 3.5.

Table 3.5: Task Allocation Between Team Members.


| Student | Responsibility | Contribution | Evidence |
| --- | --- | --- | --- |
| MD. Shoaib Khan (0242310005101484) | Architecture, Data Pipeline & Calibration | Implemented OmniModalityStem, OntologyPromptEncoder, sparse MoE routing, DiceFocalBoundaryLoss, patient_id zero-leakage Parquet sharding, MC2 conformal calibration, and MNAR stress tests | Ch. 3–4 |
| Asmita Rahman (0242310005101412) | Cloud Execution, Training & Analysis | Managed Kaggle/Colab GPU fine-tuning runs, MixUp and Temperature Scaling evaluation, literature synthesis, and comparative cohort analysis | Ch. 2–4 |
| Both | Documentation, Standards & Defense | Co-authored Chapters 1–6, verified 55 IEEE references, mapped Washington Accord EP/K/EA/PO matrices, and prepared defense presentation | Ch. 1–6 |


3.5 Risk, Challenges and Mitigation

Design and delivery of our multi-body medical imaging system involved significant risks. Table 3.6 lists the main risks identified and the specific engineering approaches adopted to manage them in the PanOrgan system.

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

In this chapter we described the full design and methodology for the PanOrgan system. Functional and non-Functional Requirements were analysed. Patient-grouped data for the 8 cohorts comprised 5,120 clean data items relating to 4,400 distinct patients. Data was evenly (1:1:1:1) distributed by diagnostic class in an exact 70%/15%/15% train/val/test division. We also outlined the integrated OmniModalityStem, OntologyPromptEncoder, frozen ConvNeXt-Small with LoRA, sparse MoE and dual-head model. Finally, details were provided of the staged training approach, Temperature Scaling, MC2 Conformal Prediction 'abstain' and MNAR analysis. Work package objectives and outcomes were also described, together with workload distribution and risk management. Further details relating to PanOrgan's implementation, training and assessment results are given in Chapter 4.
