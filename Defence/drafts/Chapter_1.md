# Chapter 1

# Introduction

This chapter sets out the background, problem context, motivation, and specific aims of our study on PanOrgan, a unified multi-organ medical imaging system built for joint anatomical segmentation and diagnostic classification. Our work examines four core radiological modalities: Magnetic Resonance Imaging (MRI), Computed Tomography (CT), Chest Radiography (CXR), and Ultrasound (US), organized across six clinical cohorts. Along with defining why separate single-organ models struggle in hospital workflows, this chapter introduces our patient-grouped data preparation pipeline (detailed on Page [__]), the shared neural architecture (Page [__]), the calibration and abstention setup (Page [__]), and the layout of the remaining chapters.

## 1.1 Introduction

Medical image analysis with deep learning usually starts with a narrow question: can one network detect one disease in one type of scan? In this project, we ask a broader engineering question instead. We investigate whether a single shared neural network can process both two-dimensional planar images and three-dimensional cross-sectional slices across four distinct radiological modalities while outputting pixel-level anatomical masks and calibrated disease predictions at the same time. Throughout our experiments, we enforce strict patient-level split isolation, address severe class skew in the training data, and measure predictive uncertainty so that borderline scans can be flagged for human inspection. All models and pipelines presented in this report are developed strictly for academic research and decision-support exploration; they are not clinical diagnostic devices and require independent hospital validation before any medical use.

Radiologists rarely rely on a single imaging machine to assess human pathology. Different tissues demand different physics. When a neurologist suspects a lower-grade brain glioma, fluid-attenuated MRI sequences provide the soft-tissue contrast needed to trace tumor margins against surrounding white matter [Ref-__]. Urology teams likewise depend on multiparametric MRI to examine internal zones of the prostate gland [Ref-__]. Chest radiography works very differently: it projects the entire ribcage, heart, and lungs onto one fast, low-dose two-dimensional image, making it the standard first check for pneumonia, lung opacity, or pleural effusion [Ref-__]. For abdominal oncology, clinicians turn to cross-sectional CT volumes measured in Hounsfield units to stage renal masses and check tumor grade [Ref-__], whereas anesthesiologists use high-frequency B-mode ultrasound at the bedside to locate small nerve bundles in the neck without exposing patients to radiation [Ref-__]. Reading all of these formats manually takes years of specialist training and hours of daily visual focus. Differences in scanner calibration, slice thickness, motion blur, and acoustic speckle regularly slow down interpretation and create disagreement even among experienced readers [Ref-__].

Deep learning has steadily automated parts of this workload over recent years. Convolutional neural networks (CNNs) and multi-scale encoder-decoder architectures learn edge, texture, and shape filters directly from pixel arrays, removing the need for hand-crafted radiological rules [Ref-__]. Pretrained backbones and self-supervised reconstruction tasks have also helped researchers train workable models when pixel-level hospital annotations are scarce [Ref-__]. Within neuroimaging, automated U-Net variants and transfer-learning classifiers have been applied to segment FLAIR hyperintensities in lower-grade gliomas and to categorize brain lesions from axial MRI slices [Ref-__] (reviewed further in Chapter 2, Page [__]).

Similar lines of work have grown around chest X-rays, abdominal CT, and clinical ultrasound. Large hospital chest radiograph archives have allowed multi-label classifiers to screen for fourteen thoracic findings at once, while encoder-decoder networks trace left and right lung fields even when fluid or consolidation obscures the diaphragm [Ref-__]. In renal oncology, researchers have paired abdominal CT slices with pathology reports to separate low-grade (`G1/G2`) from high-grade (`G3/G4`) clear cell renal cell carcinoma [Ref-__]. Ultrasound studies have tackled harder signal-to-noise conditions, training segmentation networks to outline the brachial plexus in neck frames where heavy speckle noise often hides the nerve boundary [Ref-__].

Yet putting these separate research models together inside a real department quickly reveals serious practical flaws. Almost every published pipeline follows a one-organ, one-network setup. Running brain MRI analysis, chest X-ray screening, kidney CT grading, and nerve ultrasound localization would force a hospital team to maintain four or five unrelated codebases, separate preprocessing rules, and separate GPU memory footprints. None of those isolated networks share anatomical features with one another. Worse still, a surprisingly common flaw in medical imaging papers is slice-level random splitting [Ref-__]. When three hundred axial slices from one CT or MRI volume are shuffled randomly into training and test folders, nearly identical neighboring slices from the same patient end up on both sides of the split. The network memorizes that patient's anatomy, prints a 98% test score in the paper, and fails badly on unseen patients. Severe class imbalance, overconfident softmax outputs on ambiguous scans, and sudden accuracy drops when slices are missing create additional barriers to safe clinical use [Ref-__].

To address these concrete engineering problems, we build and study PanOrgan across four imaging modalities (`MRI`, `CT`, `CXR`, and `US`) and six curated cohorts (see Dataset Summary, Chapter 3, Page [__]): Brain Lower-Grade Glioma MRI (`tcga_lgg`), Pulmonary Chest Radiography (`pulmonology_cxr`), Multi-Label Thoracic Chest Radiography (`nih_cxr14`), Renal Cell Carcinoma CT (`tcga_kirc_ct`), Brachial Plexus Ultrasound (`ultrasound_nerve`), and Unlabeled Prostate MRI (`prostatex_mri`) for self-supervised pretraining. Rather than training disconnected models, PanOrgan passes every scan through a shared spatial harmonizer (`OmniModalityStem`), conditions internal feature maps on structured clinical text prompts (`OntologyPromptEncoder`), and routes features through a sparse Mixture-of-Experts (`MoE`) backbone into joint segmentation and classification heads (see Architecture Design, Page [__]).

Our main goal is to test whether a single prompt-conditioned network, trained on strictly patient-isolated and class-balanced shards, can segment anatomical targets and classify pathology reliably while knowing when to abstain. We evaluate performance not just by raw accuracy, but through class-wise sensitivity, specificity, Macro-F1, ROC-AUC, Dice overlap, boundary distance (`HD95`), post-hoc probability calibration, conformal prediction sets, and missing-slice stress tests (see Evaluation Protocol, Chapter 4, Page [__]).

In short, this thesis connects clean multi-cohort medical data engineering with unified multimodal modeling and statistical uncertainty control. The sections that follow lay out our motivation, list the ten project objectives, summarize the methodology, record current deliverables alongside pending metric slots, and map out Chapters 2 through 6.

## 1.2 Motivation

Why build one multi-organ network when single-organ classifiers already exist? Both clinical reality and day-to-day software engineering point to the same answer. Conditions such as lower-grade brain gliomas, pulmonary infections, clear cell renal carcinoma, and peripheral nerve injuries carry high stakes for patients. Catching a high-grade renal lesion early on CT or tracing a clean glioma margin before neurosurgery directly shapes treatment choices. At the same time, radiologists face growing scan backlogs every year. Manual slice contouring and multi-system screening take time that busy hospital departments simply do not have.

Switching across imaging modalities makes manual reading even harder. Each modality records different tissue properties and suffers from its own artifacts. Chest X-rays stack ribs, heart shadow, and lung vessels onto a single flat projection. Brain and prostate MRIs capture multi-slice soft-tissue relaxation signals that shift across scanner vendors, while abdominal CT records calibrated X-ray attenuation and B-mode ultrasound produces grainy acoustic reflections. Expecting human readers to maintain peak sensitivity across hundreds of mixed studies per shift invites fatigue-related misses, especially on subtle or noisy frames [Ref-__].

Deep learning can help pre-screen these studies, but training a separate network for every organ and scanner type scales poorly. Maintaining half a dozen standalone models means duplicating storage, writing separate data loaders, and re-learning basic visual primitives (edges, gradients, cavity borders, and tissue symmetry) six times over. Small clinical datasets suffer most under that isolated setup. In our own repository, cohorts with fewer unique subjects, such as renal CT (`15` patients) or brachial plexus ultrasound (`47` subjects), have limited patient diversity on their own. When trained inside a shared backbone alongside thousands of chest radiographs and brain MRI slices, however, smaller cohorts can borrow general spatial representations without starting from random weights (see Chapter 3, Page [__]).

Data quality and class skew gave us an equally strong push. Public medical archives rarely arrive ready for fair machine learning experiments. While inspecting our initial raw collections, we saw huge gaps both across cohorts and inside individual label sets: `tcga_lgg` contained `3,929` slices whereas `nih_cxr14` had `1,167` scans, and within `tcga_kirc_ct` high-grade slices outnumbered low-grade slices by more than two to one. Two early breast-imaging candidates (`CBIS-DDSM` with only `88` labeled crops and `BUSI` with `653` skewed frames) proved too small and imbalanced for stable multi-head calibration, prompting us to remove them and focus on six well-supported cohorts (documented on Page [__]). If we trained directly on skewed raw counts, gradient updates would favor large cohorts and majority classes. Yet oversampling the whole dataset before splitting would leak identical images into the test set. Building a strict patient-first split followed by training-only `1:1` balancing solved both problems cleanly.

Evaluation honesty also motivated a major part of our design. High overall accuracy can easily mask a useless medical model; a classifier that predicts "normal" on 95% of an imbalanced cohort looks accurate on paper while missing every sick patient. Even when F1-scores look reasonable, standard neural networks routinely output distorted confidence numbers [Ref-__]. A softmax score of `0.92` does not mean a `92%` chance of being right. In a clinical triage workflow, silent overconfidence is worse than a lower raw score. Pairing post-hoc Temperature Scaling with Modality-Conditional Conformal Prediction (`MC2`) lets us turn raw logits into calibrated prediction sets with guaranteed marginal coverage on held-out validation/test distributions, abstaining explicitly when a scan is too uncertain to call (see Section [__], Page [__]).

Real hospital scans are also messy and incomplete. Slices at the top or bottom of a volume get cut off, contrast phases are skipped, or motion ruins part of an exam. We wanted to know whether PanOrgan learns real anatomy or brittle slice-count shortcuts. Running Missing-Not-At-Random (`MNAR`) truncation tests, dropping up to `40%` of input context during evaluation, gives a direct answer (see Chapter 4, Page [__]).

Finally, local healthcare needs in Bangladesh make resource-aware medical AI research worthwhile. Large referral hospitals in Dhaka process heavy daily imaging queues, while many district hospitals run X-ray and ultrasound units without full-time subspecialty radiologists on site. Designing a single model and notebook pipeline that adapts automatically to whatever hardware is available (whether a desk Apple Silicon Mac Mini or a cloud GPU) keeps the engineering practical and reproducible for local researchers.

Together, clinical workload pressures, the wastefulness of single-organ silos, strict patient-level leakage control, training-only class balancing, and conformal uncertainty estimation shaped every decision in this thesis.

## 1.3 Objectives

This study centers on building, auditing, training, and testing PanOrgan as a single multi-task neural framework across four radiological modalities (`MRI`, `CT`, `CXR`, and `US`) and six clinical cohorts. Throughout the project, leak-free patient partitioning, balanced multi-cohort optimization, and honest statistical reporting take priority over chasing inflated single-split scores.

Ten concrete objectives guide the work:

1. **Literature and Gap Synthesis:** Review peer-reviewed studies covering single-modality radiological CNNs, multi-task segmentation-classification networks, medical foundation models, and uncertainty calibration [Ref-__] in order to pinpoint unresolved limitations in multi-organ screening (Chapter 2, Page [__]).

2. **Six-Cohort Dataset Curation:** Assemble and verify six public clinical cohorts (`tcga_lgg` brain MRI, `pulmonology_cxr` lung CXR, `nih_cxr14` thoracic multi-label CXR, `tcga_kirc_ct` official NCI GDC graded renal CT, `ultrasound_nerve` brachial plexus US, and `prostatex_mri` unlabeled prostate MRI), while filtering out severely under-sampled candidate sets (Chapter 3, Page [__]).

3. **Zero-Leakage Patient Partitioning:** Group all `10,994` original scans strictly by `patient_id` into roughly `70%` training (`68.98%`), `15%` validation (`15.61%`), and `15%` held-out testing (`15.41%`) splits, verifying programmatically in `split_audit.json` that zero patients overlap across splits (Page [__]).

4. **Standardized Sharding and Training-Only Balancing:** Convert heterogeneous raw DICOM, NIfTI, and PNG/JPG files into compressed `256 × 256` `.npz` WebDataset `.tar` shards (`6.0 GB`) and apply deterministic `1:1` class and cohort balancing strictly to the training split (`18,462` training samples; `21,872` total rows), keeping all `1,716` validation and `1,694` test samples completely untouched and duplicate-free (Page [__]).

5. **Modality and Prompt Conditioning Modules:** Implement the `OmniModalityStem` for 2D/3D spatial alignment and the `OntologyPromptEncoder` for conditioning visual features on structured organ, modality, and task prompts inside a sparse Mixture-of-Experts (`MoE`) backbone (Page [__]).

6. **Multi-Stage Curriculum Optimization:** Train PanOrgan through a three-step curriculum: Stage 1 self-supervised masked anatomical reconstruction (incorporating unlabeled `prostatex_mri`), Stage 2 joint segmentation (`DiceFocalBoundaryLoss`) and classification (class-weighted cross-entropy) training, and Stage 3 `MixUp` fine-tuning with composite validation tracking (Page [__]).

7. **Hardware-Adaptive Execution Pipeline:** Construct a self-configuring training and evaluation notebook that detects Apple Silicon Unified Memory (`MPS`), NVIDIA `CUDA` GPUs, or `CPU` fallback automatically, adjusting batch size, gradient accumulation, precision, and atomic checkpoint saves without manual code edits (Chapter 4, Page [__]).

8. **Multi-Metric Segmentation and Classification Assessment:** Evaluate held-out test predictions using Accuracy, Macro Precision, Macro Recall (Sensitivity), Macro Specificity, Macro-F1, ROC-AUC, confusion matrices, Dice coefficient, Intersection-over-Union (`IoU`), and 95th-percentile Hausdorff Distance (`HD95`) with bootstrap confidence intervals (Chapter 4, Page [__]).

9. **Post-Hoc Calibration and Conformal Abstention:** Fit Temperature Scaling and Modality-Conditional Conformal Prediction (`MC2`, $\alpha = 0.10$) on validation logits to measure Expected Calibration Error (`ECE`), Brier Score, empirical test coverage, prediction set size, and uncertainty abstention behavior (Page [__]).

10. **Missingness Stress Testing and Limitation Analysis:** Quantify segmentation and classification degradation under Missing-Not-At-Random (`MNAR`) input truncation (`0%`, `20%`, and `40%`) and document dataset constraints, small-patient bottlenecks, and future clinical validation steps (Chapters 4 and 6, Pages [__]–[__]).

Addressing these ten objectives produces a transparent, reproducible multimodal imaging pipeline. Wherever final fine-tuning runs on the newly balanced six-cohort shards remain underway, metric slots are kept explicitly blank (`[TBD]`) until verified test logs are generated.

## 1.4 Methodology

Our methodology treats multi-organ screening as a single unified engineering pipeline rather than a loose collection of per-dataset scripts. Every scan from every cohort passes through standardized sharding, leak-checked patient splitting, shared spatial-prompt encoding, multi-task loss computation, and post-hoc statistical calibration (illustrated in the workflow diagram in Chapter 3, Figure [__], Page [__]).

**Dataset Collection and Cohort Composition**

Six clinical imaging datasets covering four modalities (`MRI`, `CT`, `CXR`, and `US`) and `3,079` unique patients make up the PanOrgan training and evaluation repository (full cohort table on Page [__]):

- **Brain Lower-Grade Glioma MRI (`tcga_lgg`):** Axial FLAIR brain MRI slices paired with manual tumor segmentation masks and lesion-presence labels across `110` patients (`3,929` original slices; `3,662` balanced training, `563` validation, and `537` test samples).
- **Pulmonary Chest Radiography (`pulmonology_cxr`):** Frontal chest X-rays paired with binary lung masks and four diagnostic classes across `2,000` patients (`2,000` original scans; `3,200` balanced training, `333` validation, and `334` test samples).
- **Brachial Plexus Ultrasound (`ultrasound_nerve`):** Neck B-mode ultrasound frames with expert nerve contours and presence labels across `47` subjects (`1,500` original frames; `3,000` balanced training, `232` validation, and `266` test samples).
- **Renal Cell Carcinoma CT (`tcga_kirc_ct`):** Abdominal CT slices matched against official NCI GDC pathology grade records (`G1/G2` vs. `G3/G4`) across `15` patients (`1,200` original slices; `3,000` balanced training, `214` validation, and `189` test samples).
- **Multi-Label Thoracic Radiography (`nih_cxr14`):** Hospital chest radiographs labeled across fourteen thoracic pathology categories across `882` patients (`1,167` original scans; `2,800` balanced training, `177` validation, and `179` test samples).
- **Prostate MRI Self-Supervised Cohort (`prostatex_mri`):** Multiparametric prostate MRI slices from `25` patients (`1,198` original slices; `2,800` balanced training, `197` validation, and `189` test samples) kept strictly unlabeled (`label = -1`) for self-supervised representation learning because public test-set pathology labels require restricted challenge credentials.

During dataset auditing, two small breast-imaging sets (`CBIS-DDSM` mammography and `BUSI` breast ultrasound) showed extreme sample scarcity and class imbalance that destabilized conformal set sizes; both were removed prior to final six-cohort balancing (see Section [__], Page [__]).

**Data Preprocessing, Sharding, and Class-Balancing Strategy**

All raw medical files were resampled to `256 × 256` floating-point arrays, paired with pixel/voxel spacing metadata (`spacing_mm`), normalized axial position (`body_coord_z`), modality IDs, and clinical task prompts, and written into sequential `.tar` WebDataset shards (`6.0 GB` total). Splitting happened strictly at the `patient_id` level before any oversampling (`68.98%` train, `15.61%` val, `15.41%` test; `0` patient overlap). Afterward, deterministic `1:1` class and cohort balancing was applied only to the training split, raising training support to `2,800` to `3,662` samples per cohort (`18,462` total training rows) while leaving all `1,716` validation and `1,694` test samples untouched with zero duplicate IDs (see Page [__]).

**Unified Model Architecture**

PanOrgan is implemented in PyTorch around four connected modules (detailed with equations and block diagrams in Chapter 3, Pages [__]–[__]):

1. **OmniModalityStem:** Converts variable-channel 2D images and 2.5D/3D slice stacks from `MRI`, `CT`, `CXR`, and `US` into aligned spatial feature maps enriched with modality and spacing embeddings.
2. **OntologyPromptEncoder:** Encodes structured text descriptions of the organ, modality, and clinical target so the network knows what anatomical structure or pathology is being queried on each forward pass.
3. **Shared Sparse Mixture-of-Experts (`MoE`) Backbone:** Extracts multi-scale visual features while routing tokens across specialized expert blocks regularized by an auxiliary load-balancing loss (`moe_aux_loss`).
4. **Dual Segmentation and Classification Heads:** A dense U-Net-style decoder outputs `256 × 256` segmentation logits, while pooled multi-scale features drive multi-class/multi-label classification logits and auxiliary axial-coordinate regression.

**Training Curriculum and Hardware Adaptation**

Optimization runs in three stages using `AdamW`, cosine learning-rate decay, gradient norm clipping (`1.0`), and `BalancedModalityBatchSampler` batching: (i) self-supervised masked anatomical reconstruction across labeled and unlabeled cohorts, (ii) joint supervised segmentation (`DiceFocalBoundaryLoss`) and classification (class-weighted cross-entropy with `0.05` label smoothing), and (iii) `MixUp` fine-tuning ($\alpha = 0.2, p = 0.25$ on classification-only batches) on the balanced six-cohort shards. The training notebook (`PanOrgan` fine-tune pipeline, Chapter 4, Page [__]) detects Apple Silicon `MPS`, NVIDIA `CUDA`, or `CPU` hardware at startup and saves checkpoints atomically after validation improvements.

**Validation and Leakage Control**

Model selection, learning-rate scheduling checks, temperature scaling, and conformal threshold fitting use only the `1,716` validation scans. Automated pre-flight checks verify `patient_leakage == 0` and zero validation/test duplicates prior to every run.

**Evaluation Metrics and Uncertainty Calibration**

Held-out testing on the `1,694` test scans reports four groups of metrics (mathematical definitions in Chapter 4, Pages [__]–[__]):

- **Classification:** Accuracy, Macro Precision, Macro Recall (Sensitivity), Macro Specificity, Macro-F1, ROC-AUC, and Confusion Matrices.
- **Segmentation:** Dice Similarity Coefficient, Intersection-over-Union (`IoU`), and 95th-percentile Hausdorff Distance (`HD95`, mm) with 95% bootstrap confidence intervals.
- **Calibration:** Post-hoc Temperature Scaling ($T$) evaluated via Expected Calibration Error (`ECE`) and Brier Score.
- **Conformal Prediction and Missingness:** Modality-Conditional Conformal Prediction (`MC2`, $\alpha = 0.10$) tracking empirical coverage, prediction set size, and abstention rate, plus `MNAR` input truncation tests (`0%`, `20%`, `40%`).

## 1.5 Project Outcome

This work delivers a complete, reproducible engineering codebase and curated multi-organ dataset for unified radiological image analysis across Brain Glioma MRI, Pulmonary and Thoracic CXR, Renal Cell Carcinoma CT, Brachial Plexus Ultrasound, and Self-Supervised Prostate MRI.

First, on the dataset side, we constructed, audited, and published a leak-free six-cohort WebDataset archive totaling `21,872` sharded samples (`6.0 GB`) across `3,079` unique patients (see Chapter 3, Page [__]). Programmatic verification confirms a `68.98% / 15.61% / 15.41%` original patient split with zero cross-split patient leakage, zero duplicate records in the `1,716` validation or `1,694` test samples, and balanced `1:1` class and cohort counts across all `18,462` training samples.

Second, on the architecture and systems side, we implemented the unified PanOrgan network (`OmniModalityStem`, `OntologyPromptEncoder`, sparse `MoE` backbone, joint segmentation-classification decoders, `TemperatureScaler`, and `MC2` conformal calibration) together with a hardware-auto-detecting training and evaluation notebook that runs across Apple Silicon Unified Memory (`MPS`), NVIDIA `CUDA` GPUs, and `CPU` environments (Chapter 4, Page [__]).

Third, because final fine-tuning on the newly balanced six-cohort shards is scheduled for execution and full verification, numerical held-out test metrics are kept as explicit empty placeholders here and in Chapter 4 (Pages [__]–[__]) to prevent any premature or unverified performance claims:

- **Held-Out Classification Results (`n = [TBD]` supervised test scans):** Calibrated ROC-AUC `[TBD]`, Accuracy `[TBD]%`, Macro-F1 `[TBD]`, Macro Precision `[TBD]`, Macro Sensitivity `[TBD]`, and Macro Specificity `[TBD]`.
- **Held-Out Segmentation Results (`n = [TBD]` test masks across `pulmonology_cxr`, `tcga_lgg`, and `ultrasound_nerve`):** Mean Dice `[TBD]` (95% CI: `[TBD]`), Mean IoU `[TBD]`, and Mean HD95 `[TBD] mm`.
- **Calibration and Conformal Coverage (`MC2`, $\alpha = 0.10$):** Fitted Temperature $T = \text{[TBD]}$, Calibrated ECE `[TBD]`, Marginal Coverage `[TBD]%`, Mean Set Size `[TBD]`, and Abstention Rate `[TBD]%`.
- **MNAR Truncation Resilience (`0% -> 20% -> 40%`):** Held-out Dice and Macro-F1 retention `[TBD]`.

In practical terms, PanOrgan provides a clean experimental foundation for consolidating multiple hospital imaging tasks into one calibrated neural network that flags uncertain cases instead of guessing blindly. Even after final metrics are populated, however, all models remain strictly experimental research artifacts requiring multi-center clinical trials and specialist review before real-world medical use.

## 1.6 Organization of the Report

This thesis is divided into six chapters that follow the project from problem definition and literature review through system design, experimental evaluation, engineering standards compliance, and final conclusions.

**Chapter 1, Introduction** (Pages `1`–`[__]`), sets out the clinical background of multi-modality radiological screening across MRI, CT, CXR, and Ultrasound. It explains why single-organ model silos and slice-level data leakage undermine clinical trust, outlines our motivation and ten research objectives, summarizes the six-cohort dataset and unified methodology, and lists the project deliverables.

**Chapter 2, Background** (Pages `[__]`–`[__]`), covers the theoretical underpinnings of convolutional networks, multi-scale segmentation decoders, multimodal prompt conditioning, class-imbalance learning, and probability calibration. It reviews recent peer-reviewed studies across brain MRI, thoracic X-ray, renal CT, and nerve ultrasound, compares existing frameworks in structured tables, and defines the exact research gaps tackled in this project.

**Chapter 3, Design and Methodology** (Pages `[__]`–`[__]`), presents the full engineering design of PanOrgan. It documents cohort curation, patient-level zero-leakage partitioning, WebDataset sharding, training-only `1:1` balancing, the mathematical formulation of `OmniModalityStem`, `OntologyPromptEncoder`, sparse `MoE` routing, multi-task loss functions, project milestones, Gantt scheduling, team task allocation, and risk mitigation.

**Chapter 4, Implementation and Results** (Pages `[__]`–`[__]`), details the software stack, hardware-adaptive notebook setup, checkpoint reproducibility controls, and evaluation equations. It contains the structured result tables, per-cohort segmentation and classification analyses, temperature-scaling calibration plots, `MC2` conformal coverage breakdowns, and `MNAR` missingness stress-test evaluations.

**Chapter 5, Engineering Standards and Design Challenges** (Pages `[__]`–`[__]`), evaluates the project under formal engineering accreditation frameworks, covering software/hardware standards, healthcare ethics, societal and environmental considerations, financial budget comparisons, Complex Engineering Problem (`EP1–EP7`) mapping, Knowledge Profiles (`K1–K8`), Engineering Activities (`EA1–EA5`), and the Program Outcome (`PO`) traceability matrix.

**Chapter 6, Conclusion** (Pages `[__]`–`[__]`), summarizes the main engineering and empirical findings of the thesis, discusses practical limitations such as small unique-patient counts in specialized cohorts and lack of external hospital validation, and outlines concrete steps for future work.
