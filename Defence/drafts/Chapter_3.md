# Chapter 3

# Design and Methodology

This chapter presents the complete engineering design, dataset preparation pipeline, neural architecture, training curriculum, and evaluation methodology for **PanOrgan**. Following the research gaps identified in Chapter 2 (Pages [__]–[__]), it details how heterogeneous medical scans across four radiological modalities (`MRI`, `CT`, `CXR`, and `US`) and six clinical cohorts are harmonized under strict patient-level isolation, processed by a prompt-conditioned sparse Mixture-of-Experts (`MoE`) network, and paired with post-hoc uncertainty calibration and missing-data stress testing.

## 3.1 Methodology

### 3.1.1 Overview

PanOrgan is designed as an end-to-end, multi-modal, multi-task medical imaging system capable of performing joint anatomical segmentation and diagnostic classification within a single shared neural backbone. Rather than training isolated single-organ networks, our methodology unifies four distinct imaging physics domains (`MRI`, `CT`, `CXR`, and `US`) into a standardized tensor representation, conditions internal feature extraction on structured clinical task prompts, and enforces finite-sample statistical reliability through post-hoc calibration and Modality-Conditional Conformal Prediction (`MC2`).

To ensure experimental rigor and zero data contamination, every stage of the pipeline separates patient-grouped data partitioning from training-time balancing and model optimization. All software components are built in Python using PyTorch, `timm`, and Hugging Face `datasets` / `huggingface_hub` for reproducible local (`MPS`) and cloud (`CUDA` GPU) execution (hardware specifications on Page [__]).

### 3.1.2 Proposed Methodology

The overall research workflow of PanOrgan proceeds through six sequential phases, illustrated conceptually in **Figure 3.1** (Page [__]):

1. **Multi-Cohort Ingestion and Patient-Grouped Splitting:** Raw medical scans and ground-truth annotations from six clinical cohorts (`tcga_lgg`, `prostatex_mri`, `pulmonology_cxr`, `nih_cxr14`, `tcga_kirc_ct`, and `ultrasound_nerve`) are indexed into a unified master manifest. All `10,994` original scans across `3,079` unique patients are partitioned strictly by `patient_id` into training, validation, and held-out test splits, guaranteeing zero patient overlap (`leakage_count = 0`).
2. **Training-Only Deterministic Balancing and Harmonization:** Severe class and cohort skew is mitigated by applying deterministic `1:1` cohort and class balancing exclusively to the training partition (`18,462` balanced training rows), while keeping the validation (`1,716` rows) and test (`1,694` rows) partitions completely untouched to reflect realistic clinical distributions.
3. **Cross-Modality Input Normalization:** Two-dimensional planar radiographs and ultrasound frames (`slab_depth = 1`) and volumetric MRI/CT slice stacks (`slab_depth = 5`) are resampled to `256 x 256` spatial resolution and projected into a common embedding space by `OmniModalityStem`.
4. **Stage 1 Self-Supervised Anatomical Pretraining:** Unlabeled cohorts (`prostatex_mri`) and anatomical scans undergo self-supervised masked anatomical reconstruction (`ma_ugm` masking at `65%` mask ratio) with Exponential Moving Average (`EMA`) teacher stabilization (`decay = 0.996`) so the backbone acquires transferable tissue priors before supervised fine-tuning.
5. **Joint Multi-Task Fine-Tuning with `MixUp`:** The pretrained backbone, adapted with Low-Rank Adaptation (`LoRA`) and sparse `MoE` routing conditioned on `OntologyPromptEncoder`, jointly optimizes dense pixel segmentation (`DiceFocalBoundaryLoss`) and diagnostic classification (augmented with `MixUp` at $\alpha = 0.2, p = 0.25$ on classification-only batches) while tracking validation loss (`val_loss`), Dice, Macro-F1, and accuracy per epoch.
6. **Post-Hoc Calibration, `MC2` Conformal Abstention, and `MNAR` Stress Testing:** On the frozen model, scalar Temperature Scaling is fitted on validation logits, Modality-Conditional Conformal Prediction (`MC2` at $\alpha = 0.10$) constructs per-modality prediction sets with abstention flags, and `MNAR` slice-truncation tests (`0% -> 20% -> 40%`) quantify robustness under partial input loss.

*(Placeholder: **Figure 3.1: End-to-End PanOrgan Research and Training Workflow** (insert architecture/pipeline diagram on Page [__]).)*

### 3.1.3 Requirements Analysis and Design Specification

Before implementing the modeling pipeline, we established explicit functional and non-functional specifications to ensure reproducibility, clinical safety awareness, and cross-platform portability.

**Functional Requirements:**
* **Unified Multi-Modal Ingestion:** The system must accept both 2D planar scans (`CXR`, `US`) and 2.5D/3D slice slabs (`MRI`, `CT`) through one consistent dataloader interface.
* **Prompt-Conditioned Routing:** The model must accept structured clinical ontology prompts specifying modality, organ specialty, and target task (`joint_seg_cls`, `multilabel_classification`, `segmentation`, or `ssl_anatomy`).
* **Dual-Head Output:** Every forward pass must support simultaneous pixel-level segmentation logits and diagnostic classification logits, gracefully masking supervision when a cohort provides only one label type.
* **Leakage Auditing:** The data pipeline must programmatically verify `patient_id` disjointness across `train`, `val`, and `test` partitions prior to training.
* **Uncertainty Reporting:** The evaluation pipeline must output calibrated probabilities, `MC2` prediction sets, abstention rates, and `95%` bootstrap confidence intervals (`1,000` iterations).

**Non-Functional Requirements:**
* **Reproducibility:** Fixed random seed (`seed = 42`) and deterministic split manifests stored in Parquet format.
* **Compute Portability:** Automatic hardware detection supporting Apple Silicon (`MPS` in `float32`), NVIDIA cloud GPUs (`A100` in `bfloat16`, `L4`/`T4`/`P100` in `float16` AMP), and fallback `CPU` execution.
* **Fault Tolerance:** Step-level checkpoint saving (`--checkpoint-every-steps`) and resume support so long cloud or local runs recover cleanly from interruptions.
* **Research Safety Boundary:** Explicit non-diagnostic research disclaimers and mandatory uncertainty abstention for ambiguous predictions.

**Table 3.1: Software Stack and Hardware Compute Profiles.**

| Component | Specification / Configuration | Purpose in PanOrgan |
| :--- | :--- | :--- |
| Programming Language | Python `3.10+` | Core data engineering, training, and evaluation scripts |
| Deep Learning Framework | PyTorch + `timm` + `AMP` | Neural architecture, `ConvNeXt` backbone, mixed-precision training |
| Dataset & Model Hub | Hugging Face `datasets` & `huggingface_hub` | Public dataset hosting, versioned checkpoints, cloud sync |
| Tabular & Manifest Storage | Apache Parquet (`pyarrow` / `pandas`) | Fast, schema-enforced patient-grouped split manifests |
| Cloud GPU Profile (`A100`) | `batch_size = 24`, `grad_accum = 2`, `bfloat16` | High-throughput cloud fine-tuning and evaluation |
| Cloud GPU Profile (`T4` / `L4`) | `batch_size = 16`, `grad_accum = 2`, `float16` AMP | Standard Colab / Kaggle GPU execution |
| Local Workstation (`Apple M4`) | `batch_size = 8`, `grad_accum = 4`, `float32` (`MPS`) | Local development, debugging, and baseline validation |

## 3.2 Experimental Design

### 3.2.1 Dataset Acquisition and Cohort Composition

PanOrgan is evaluated across six curated clinical imaging cohorts spanning four radiological modalities (`MRI`, `CT`, `CXR`, and `US`), totaling `10,994` original scans from `3,079` unique patients. Rather than merging scans randomly, every record is tagged with a verified `patient_id`, `cohort`, `modality`, `task`, and `split` label inside a central Parquet manifest.

To prevent anatomical memorization across neighboring slices, splitting is enforced strictly at the `patient_id` level (`leakage_count = 0`). Once patient-disjoint `train`, `val`, and `test` partitions are fixed, deterministic `1:1` class and cohort balancing is applied **only** to the training partition, expanding it to `18,462` balanced training samples while leaving the `1,716` validation samples and `1,694` held-out test samples untouched. Table 3.2 summarizes the six cohorts, their modalities, patient counts, and clinical tasks.

**Table 3.2: PanOrgan Six-Cohort Dataset Composition (`0` Patient Leakage).**

| Cohort | Modality | Specialty | Unique Patients | Clinical Task & Supervision |
| :--- | :---: | :--- | :---: | :--- |
| `tcga_lgg` | `MRI` | Neuro-Oncology | `110` | Lower-grade glioma FLAIR segmentation & binary detection (`2` classes) |
| `prostatex_mri` | `MRI` | Urology Oncology | `25` | Unlabeled multiparametric MRI for Stage 1 self-supervised learning (`ssl_anatomy`) |
| `pulmonology_cxr` | `CXR` | Pulmonology | `2,000` | Lung-field segmentation & `4`-class screening (Normal, COVID, Lung Opacity, Viral Pneumonia) |
| `nih_cxr14` | `CXR` | Pulmonology | `882` | Multi-label thoracic pathology screening (`14` findings) |
| `tcga_kirc_ct` | `CT` | Nephrology Oncology | `15` | Clear cell renal carcinoma CT grading (`G1/G2` low-grade vs. `G3/G4` high-grade) |
| `ultrasound_nerve` | `US` | Anesthesiology (Neck) | `47` | Brachial plexus peripheral nerve segmentation & presence (`2` classes) |
| **Total** | **4 Modalities** | **Multi-Organ** | **`3,079`** | **`18,462` balanced train / `1,716` val / `1,694` test** |

### 3.2.2 Data Standardization, Harmonization, and Augmentation

Medical scans vary substantially in spatial resolution, bit depth, and slice dimensionality. Our preprocessing pipeline standardizes all inputs to `256 x 256` pixels while preserving modality-specific depth:
* **2D Planar Modalities (`CXR`, `US`):** Single-frame images are represented with `slab_depth = 1` and normalized per-image to zero mean and unit variance after intensity clipping.
* **3D Volumetric Modalities (`MRI`, `CT`):** Contiguous axial slices are grouped into `5`-slice slabs (`slab_depth = 5`), allowing the network to capture local through-plane anatomical continuity without incurring full 3D volumetric memory costs.

During supervised fine-tuning, standard geometric and photometric augmentations (random flips, mild affine shifts, and intensity jitter) are paired with **classification-only `MixUp`** ($\alpha = 0.2$, applied with probability $p = 0.25$). Applying `MixUp` strictly to classification-only batches preserves crisp pixel-level mask boundaries on segmentation cohorts while smoothing decision boundaries and regularizing overconfident logits on classification cohorts.

### 3.2.3 PanOrgan Neural Architecture

The PanOrgan model architecture (**Figure 3.2**, Page [__]) integrates five modular components into a unified PyTorch network:

1. **`OmniModalityStem`:** Projects heterogeneous `1`-slice (`CXR`, `US`) and `5`-slice (`MRI`, `CT`) inputs alongside `10`-dimensional acquisition metadata (`meta_input_dim = 10`) into a harmonized spatial feature tensor.
2. **`ConvNeXt` Backbone with `LoRA`:** Uses `convnext_small.fb_in22k_ft_in1k_384` (`embed_dim = 384`) as the shared visual encoder, augmented with Low-Rank Adaptation (`LoRA`, `rank = 8`, `alpha = 16.0`, `dropout = 0.25`) and gradient checkpointing to adapt high-level visual filters efficiently without catastrophic forgetting.
3. **`OntologyPromptEncoder`:** Encodes structured clinical task prompts (such as *"segment and detect lower grade glioma tumor in brain FLAIR MRI"* or *"segment brachial plexus nerve structure in neck ultrasound"*) into `512`-dimensional conditioning embeddings (`text_dim = 512`) that modulate visual features according to the active organ and task.
4. **Sparse Mixture-of-Experts (`MoE`) Layer:** Routes conditioned feature tokens through `4` specialized expert sub-networks using `top-2` gating (`moe_top_k = 2`) with an auxiliary load-balancing loss weight of `0.02`. Sparse routing lets different modalities share common edge and texture primitives while dedicating specialized experts to modality-specific features such as ultrasound speckle or CT Hounsfield gradients.
5. **Dual Task Heads:** A multi-scale segmentation decoder produces dense `256 x 256` pixel masks, while a pooled diagnostic classification head outputs `multiclass_logits` (or multi-label logits for `nih_cxr14`).

*(Placeholder: **Figure 3.2: PanOrgan Multimodal `MoE` Architecture Diagram** (insert detailed block diagram showing `OmniModalityStem`, `ConvNeXt + LoRA`, `OntologyPromptEncoder`, `4`-Expert `MoE`, and Dual Heads on Page [__]).)*

**Table 3.3: Key Architectural Hyperparameters of PanOrgan.**

| Parameter | Configured Value | Role in Model |
| :--- | :--- | :--- |
| Visual Backbone | `convnext_small.fb_in22k_ft_in1k_384` | Shared hierarchical visual feature extractor |
| Embedding / Text Dimensions | `embed_dim = 384`, `text_dim = 512` | Aligned visual and clinical ontology feature spaces |
| Spatial Size & Slab Depth | `256 x 256`; `slab_depth = 5` (`MRI`/`CT`), `1` (`CXR`/`US`) | Harmonized 2D and 2.5D input geometry |
| `LoRA` Adaptation | `rank = 8`, `alpha = 16.0`, `dropout = 0.25` | Parameter-efficient domain adaptation |
| Sparse `MoE` Routing | `num_experts = 4`, `moe_top_k = 2`, `aux_weight = 0.02` | Modality-aware specialization with load balancing |
| `SACR` Self-Supervision | `ma_ugm` masking, `mask_ratio = 0.65`, `ema_decay = 0.996` | Masked anatomical reconstruction prior learning |

### 3.2.4 Multi-Stage Training Curriculum and Objective Functions

Training proceeds through a structured multi-stage curriculum so that self-supervised representations stabilize before joint multi-task supervision:

* **Stage 1 (Self-Supervised Anatomical Pretraining):** Trained for `10` epochs (`lr = 1.5e-4`, `1` warmup epoch, `weight_decay = 0.05`, `sacr_loss_weight = 0.5`) using masked anatomical reconstruction (`mask_ratio = 0.65`, `mask_temperature = 0.25`) across unlabeled (`prostatex_mri`) and anatomical scans.
* **Stage 2A (Joint Multi-Task Learning):** Trained for up to `18` epochs (`lr = 1.0e-4` with `0.25x` backbone multiplier, early-stopping `patience = 6`, gradient clipping `max_grad_norm = 1.0`) combining segmentation (`seg_loss_weight = 1.0`) and classification (`cls_loss_weight = 3.0`, `label_smoothing = 0.05`) alongside a `0.25` self-supervised regularizer.
* **Stage 2B (Head Calibration & Balanced Fine-Tuning):** Refines decision heads (`lr = 2.0e-4`, `weight_decay = 0.05`, `MixUp` $\alpha = 0.2, p = 0.25$) while tracking `train_loss`, `val_loss`, `val_dice`, `val_f1`, and `val_acc` at every epoch.

For dense anatomical segmentation, PanOrgan minimizes a composite **`DiceFocalBoundaryLoss`** ($\mathcal{L}_{\text{seg}}$) combining region-level Dice overlap, pixel-level Focal loss (to counter foreground-background skew on small structures like the brachial plexus), and boundary-distance weighting. For classification, weighted Cross-Entropy (or Binary Cross-Entropy with Logits for multi-label `nih_cxr14`) is combined with the `MoE` auxiliary load-balancing term:

$$\mathcal{L}_{\text{total}} = \lambda_{\text{seg}} \mathcal{L}_{\text{DiceFocalBoundary}} + \lambda_{\text{cls}} \mathcal{L}_{\text{cls}} + \lambda_{\text{aux}} \mathcal{L}_{\text{MoE-aux}}$$

Model selection saves the checkpoint maximizing the composite validation score (`0.5 * val_dice + 0.5 * val_f1`) while monitoring `val_loss` for overfitting.

### 3.2.5 Post-Hoc Calibration, Conformal Prediction (`MC2`), and `MNAR` Stress Testing

Because raw softmax outputs from deep networks tend to be overconfident, our evaluation methodology applies three formal post-hoc verification layers on the untouched validation and test partitions:

1. **Temperature Scaling:** A scalar temperature parameter $T > 0$ is optimized on validation logits by minimizing negative log-likelihood (`TemperatureScaler`), recalibrating confidence estimates without changing top-1 predicted classes. Calibration quality is measured using `15`-bin Expected Calibration Error (`ECE`) and Brier Score.
2. **Modality-Conditional Conformal Prediction (`MC2`):** Rather than relying on one global threshold, `MC2` computes non-conformity quantiles separately per modality/cohort on the validation set at miscoverage level $\alpha = 0.10$ (targeting $90\%$ marginal coverage). At test time, uncertain scans produce prediction sets containing multiple candidate classes (`|\mathcal{C}(x)| > 1`), triggering explicit abstention for radiologist review.
3. **`MNAR` Missingness Stress Testing & Bootstrap Uncertainty:** All headline metrics (`AUROC`, `Accuracy`, `Macro-F1`, `Sensitivity`, `Specificity`, `Dice`, `IoU`, `HD95`) are reported with `95%` confidence intervals computed over `1,000` bootstrap resamples. Robustness under Missing Not At Random (`MNAR`) protocol truncation is evaluated by progressively zeroing `0%`, `20%`, and `40%` of input slices/channels and measuring performance degradation.

## 3.3 Project Plan

The development of PanOrgan was organized into six sequential work packages spanning problem scoping, patient-grouped data engineering, multi-stage model training, cloud acceleration, uncertainty verification, and thesis documentation (**Figure 3.3**, Page [__]). Table 3.4 outlines the planned milestones and deliverables across each phase.

*(Placeholder: **Figure 3.3: Project Execution Gantt Chart** (insert project timeline diagram on Page [__]).)*

**Table 3.4: PanOrgan Project Plan and Milestone Schedule.**

| Phase | Work Package | Key Activities | Primary Deliverable | Target Timeline |
| :---: | :--- | :--- | :--- | :--- |
| **1** | Literature & Scoping | Survey multi-organ AI, leakage pitfalls, conformal prediction | Chapter 1 & Chapter 2 drafts | Weeks 1–3 |
| **2** | Data Engineering | Ingest 6 cohorts, enforce `patient_id` split, `1:1` train balancing | Zero-leakage Parquet manifest & HF dataset | Weeks 4–6 |
| **3** | Core Architecture | Implement `OmniModalityStem`, `OntologyPromptEncoder`, `MoE` | Unified PyTorch model & YAML config | Weeks 7–9 |
| **4** | Multi-Stage Training | Run Stage 1 SSL, Stage 2A joint, Stage 2B `MixUp` fine-tuning | Trained checkpoints (`best.pt`) & loss logs | Weeks 10–12 |
| **5** | Calibration & Stress Tests | Fit Temperature Scaling, `MC2` ($\alpha=0.10$), `MNAR` (`0/20/40%`) | Held-out test JSON report & CI tables | Weeks 13–14 |
| **6** | Thesis & Defense Prep | Finalize Chapters 3–6, figures, citations, and defense slides | Complete FYDP report & presentation | Weeks 15–16 |

## 3.4 Task Allocation

To maintain clear accountability across engineering, experimentation, and academic reporting, project responsibilities were divided across core functional roles as summarized in Table 3.5. *(Individual team member names and student IDs to be inserted prior to final submission, Page [__].)*

**Table 3.5: Functional Task Allocation Matrix.**

| Role / Member Slot | Primary Responsibilities | Key Artifacts Owned |
| :--- | :--- | :--- |
| **[Member 1: Lead ML Architect]** | `OmniModalityStem`, `OntologyPromptEncoder`, sparse `MoE` routing, `DiceFocalBoundaryLoss`, training loop | Model modules, `v3_panorgan.yaml`, training scripts |
| **[Member 2: Data & Cloud Engineer]** | Multi-cohort ingestion, `patient_id` leakage auditing, `1:1` train balancing, Hugging Face & Colab/Kaggle GPU pipeline | Parquet manifests, HF dataset repo, cloud `.ipynb` |
| **[Member 3: Calibration & Evaluation Lead]** | Temperature Scaling, `MC2` conformal quantiles, `1,000`-bootstrap CI, `MNAR` stress testing, result visualizations | Evaluation pipeline, thesis JSON reports, figures |
| **[Member 4: Documentation & QA Lead]** | Literature synthesis, reference management, `Chapter 1–6` drafting, formatting & consistency verification | FYDP report chapters, tables, defense slides |

## 3.5 Risk, Challenges and Mitigation

Developing a unified multi-organ medical imaging system involves substantial technical and methodological risks. Table 3.6 documents the six primary risks encountered during design and execution alongside the concrete engineering mitigations implemented in PanOrgan.

**Table 3.6: Technical Risks, Challenges, and Mitigation Strategies.**

| Risk / Challenge | Potential Impact | Implemented Mitigation Strategy |
| :--- | :--- | :--- |
| **Patient-Level Split Leakage** | Inflated test accuracy from memorizing adjacent slices of the same patient | Strict `patient_id`-grouped splitting enforced prior to balancing, verified via automated `leakage_count = 0` audit |
| **Severe Cohort & Class Skew** | Large cohorts (`tcga_lgg`, `pulmonology_cxr`) dominate gradients; poor minority recall | Deterministic `1:1` balancing applied strictly to training rows (`18,462`), keeping `val` and `test` untouched |
| **Unlabeled Public Cohorts (`prostatex_mri`)** | Wasted pelvic MRI scans or noisy pseudo-label corruption | Excluded from supervised loss (`label = -1`) and leveraged cleanly in Stage 1 masked anatomical SSL |
| **Hardware Memory & Runtime Limits** | Out-of-memory errors on `8–16 GB` GPUs or slow local runs | `LoRA` (`rank = 8`), gradient checkpointing, `AMP` (`bfloat16`/`float16`), and step-level checkpoint resuming |
| **Overconfident Softmax Predictions** | Silent misclassifications on noisy ultrasound or small-patient CT scans | Post-hoc Temperature Scaling combined with `MC2` ($\alpha = 0.10$) abstention sets flagging ambiguous cases |
| **Missing-Slice Degradation (`MNAR`)** | Sudden accuracy drop when volumetric protocols are truncated | Explicit `MNAR` stress testing (`0% -> 20% -> 40%`) to measure and bound degradation before reporting |

## 3.6 Summary

This chapter detailed the complete design and methodology of PanOrgan. It specified the functional and non-functional system requirements, documented the patient-isolated six-cohort dataset (`10,994` original scans across `3,079` patients, balanced strictly in training to `18,462` rows), and explained the unified `OmniModalityStem`, `OntologyPromptEncoder`, `ConvNeXt + LoRA`, sparse `MoE`, and dual-head architecture. It also defined the multi-stage SSL and `MixUp` training curriculum, the post-hoc Temperature Scaling, `MC2` conformal abstention, and `MNAR` stress-testing protocols, as well as the project plan, task allocation, and risk mitigations. Chapter 4 (Page [__]) presents the concrete implementation details, training progression, and experimental results obtained using this methodology.
