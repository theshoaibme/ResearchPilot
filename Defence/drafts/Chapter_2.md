# Chapter 2


Background

Our literature review covers five imaging areas—neuro-oncology MRI, chest X-ray, breast mammography and ultrasound, renal CT, and neck ultrasound—plus multimodal foundation models and conformal prediction, grouping prior work into comparative tables to define eight open research gaps.

2.1 Introduction

Hospital radiology depends on multiple imaging physics principles because each organ system presents different tissue contrast. Neurosurgeons inspect fluid-attenuated inversion recovery (FLAIR) MRI to trace infiltrative lower-grade brain glioma margins against white matter [1], [2], [3]. Breast screening clinics pair digital Mammography (MG) with high-frequency B-mode Ultrasound (US) to separate microcalcifications from soft-tissue masses. Chest Radiography (CXR) projects the ribcage, heart, and lungs onto one fast 2D plane as a first-line screen for pneumonia and lung opacity [5], [6]. In abdominal oncology, calibrated Hounsfield-unit CT slices help stage renal masses [8], [9], whereas anesthesiologists use bedside ultrasound to locate neck nerve bundles without ionizing radiation [10], [26]. Reading all of these formats takes years of training, and scanner variability plus heavy daily queues strain clinical teams [30].

Deep learning replaced brittle hand-crafted intensity rules with learned spatial and texture filters [11], [30]. Convolutional neural networks (CNNs), U-shaped encoder-decoders, Vision Transformers (ViTs), and Vision-Language models now learn directly from pixel arrays. Keeping a pretrained backbone frozen while adding Low-Rank Adaptation (LoRA) and Mixture-of-Experts (MoE) routing preserves general visual priors without overfitting smaller clinical cohorts (Chapter 3, Section 3.2.4).

Most deployed medical AI tools still handle just one organ and one scanner. A chest X-ray model cannot read kidney CT slices, and a glioma segmenter ignores neck ultrasound. Running separate codebases, preprocessors, and checkpoints per specialty raises hospital overhead and leaves small cohorts without shared priors. On top of that, many papers split volumetric slices randomly instead of by patient_id, ignore class skew, skip calibration on borderline cases, and omit missing-slice tests [23], [36], [39].

Section 2.2 surveys peer-reviewed work across our five imaging domains (CT, CXR, MG, MRI, and US), multimodal foundation models, and uncertainty calibration, summarized in Table 2.1 and grouped into four solution families in Section 2.2.1. Section 2.3 defines eight specific research gaps, compares prior systems against PanOrgan in Table 2.2, and Section 2.4 links this background to our Chapter 3 design.

2.2 Literature Review

Automated radiology evolved through four waves: classical hand-engineered radiomics, task-specific CNN classifiers and U-Net segmenters, self-configuring segmentation pipelines, and multimodal foundation models. Below, we organize the literature by our five radiological modalities, universal architectures, and uncertainty quantification.

Neuro-Oncology and Prostate MRI Representation Learning

MRI captures high soft-tissue contrast across pulse sequences, making it central to neuro-oncology and pelvic imaging [2], [3]. Ronneberger et al. [11] set the benchmark for biomedical segmentation with U-Net, pairing a contracting encoder, a symmetric expanding decoder, and multi-scale skip connections. Passing high-resolution encoder maps straight to decoder blocks preserved sharp boundaries even on small datasets.

Building on U-Net, Buda et al. [2] segmented lower-grade gliomas (TCGA-LGG) on multi-institutional preoperative FLAIR MRI scans and linked shapes to genomic subtypes. Their results showed that CNNs can contour hyperintense tumor regions reliably, though infiltrative margins fade gradually into edema and multi-center MRI archives vary in intensity and slice thickness [2], [53]. Later attention-gated and multi-scale U-Net variants raised boundary recall by suppressing background activations and mixing region-level Dice with pixel-wise focal losses [20], [27], [32].

Partially labeled archives such as PROSTATEX [3], [4], [54] reveal a separate data-hygiene issue. When public test sets withhold ground-truth diagnostic labels or carry zero positive supervision, including them in supervised multi-class evaluation introduces label noise. Strict cohort auditing is required to separate verified diagnostic sets from unlabeled archives before training.

Thoracic Radiography and Multi-Label Pulmonary Screening

Chest radiography is one of the largest domains in medical AI, though overlapping projections and co-occurring diseases complicate screening. Wang et al. [5] released ChestX-ray8/14 (108,948 frontal radiographs from 32,717 patients) and showed that weakly supervised multi-label CNNs can classify and coarsely localize findings mined from radiology reports. Because cardiomegaly, effusion, and infiltration often co-occur in one image, multi-label binary cross-entropy replaced mutually exclusive softmax heads.

Rajpurkar et al. [12] then trained CheXNet, a 121-layer DenseNet, on ChestX-ray14 and matched or exceeded average radiologist F1 on pneumonia detection under careful patient-level splits. Subsequent audits exposed serious generalization flaws, however: classifiers trained on unsegmented X-rays often exploit shortcut cues such as portable text markers, hospital borders, or clavicle angles instead of lung tissue [35]. Joint lung-field segmentation anchors features to real pulmonary anatomy [6], [7], yet class imbalance and cross-hospital calibration drift still remain [23], [35].

Renal Oncology CT Tumor Grading

Abdominal CT is the standard modality for staging renal masses and grading clear cell renal cell carcinoma (TCGA-KIRC). Separating low-grade (G1/G2) from high-grade (G3/G4) tumors on preoperative CT slices helps urologists weigh surgery against active surveillance [8], [9]. Early systems extracted radiomic texture features from manually contoured regions and fed them to decision trees or support-vector machines [9].

Newer pipelines apply 2D and 3D CNNs, often fused with clinical metadata, directly to axial renal CT volumes [25]. A sharp methodological trap plagues this domain: public annotated CT cohorts have few unique patients, while each patient contributes dozens of adjacent slices. Splitting slices randomly instead of by patient_id leaks nearly identical neighboring slices across train and test folds [36], inflating accuracy via memorization while hiding poor generalization on unseen patients.

Peripheral Nerve Ultrasound Segmentation

B-mode ultrasound has far lower signal-to-noise ratio than CT or MRI. In regional anesthesia, clinicians use real-time neck ultrasound to guide needle placement around the brachial plexus [10], and automated segmentation helps highlight hypoechoic nerve roots against muscle and fascia.

Even with U-Net, residual encoder-decoders, and CNN-Transformer hybrids [26], [28], ultrasound Dice scores lag behind CXR and brain MRI [26]. Three physical factors drive this gap: acoustic speckle breaks edge continuity, probe tilt changes nerve cross-sections frame by frame, and tiny nerve targets create extreme foreground-background pixel skew. Standard cross-entropy favors the background, making Dice, Focal, and boundary-aware losses paired with shared cross-organ priors especially helpful [20], [32], [33].

Multimodal Biomedical Foundation Models

To move past single-organ silos, recent work explores universal and prompt-conditioned architectures. Isensee et al. [13] introduced nnU-Net, proving across dozens of benchmarks that automated dataset fingerprinting, normalization, and topology selection beat ad-hoc network tweaks. Still, nnU-Net trains separate checkpoints per dataset and lacks joint classification or clinical text prompts.

Vision-Language and promptable foundation models aim to bridge modalities inside one network. Zhang et al. [17] trained BiomedCLIP on 15 million biomedical figure-caption pairs (PMC-15M) with PubMedBERT and a ViT backbone for strong zero-shot retrieval and classification. In segmentation, Ma et al. [18] trained MedSAM on 1.57 million image-mask pairs across ten modalities using bounding-box prompts, while MedCLIP-SAM [19] linked biomedical text embeddings to promptable masks. In practice, these models still need manual box or point prompts at test time or decouple retrieval from dense masks, and rarely use sparse Mixture-of-Experts (MoE) routing to balance shared and modality-specific capacity [16].

Probability Calibration, Conformal Prediction, and Missing-Data Robustness

High accuracy or Dice does not ensure clinical safety if a model is overconfident on ambiguous scans. Guo et al. [23] showed that deep networks with batch normalization and high capacity routinely emit poorly calibrated, overconfident softmax probabilities. Optimizing a single scalar temperature T on held-out validation logits (Temperature Scaling) lowers Expected Calibration Error (ECE) without changing top-1 accuracy.

Even calibrated probabilities remain risky when a model is forced to pick a single label on a borderline case. Conformal Prediction (CP), formalized for deep learning by Angelopoulos and Bates [24], turns model scores into prediction sets \mathcal{C}(x) with finite-sample marginal coverage guarantees:

P(Ytest ∈ C(Xtest)) ≥ 1 − α

under exchangeability, for a chosen miscoverage level α (such as α = 0.10 for 90% target coverage). Recent medical imaging papers (2023–2024) adapted conformal prediction to covariate shift, label noise, segmentation masks, and subgroup fairness [37], [38], [50]. Applying one global threshold across mixed cohorts, however, under-covers noisy modalities like ultrasound or small-patient CT while over-covering easy cohorts. Modality-Conditional Conformal Prediction (MC2) calibrates quantiles per modality or cohort so ambiguous scans yield multi-class abstention sets (|C(x)| > 1) for human review.

Clinical archives also suffer from missing slices or dropped channels that are Missing Not At Random (MNAR) due to truncated protocols or motion [39], [40]. Few multimodal benchmarks quantify how Dice and F1 degrade under controlled MNAR truncation (0% -> 20% -> 40%), leaving partial-input robustness untested.

Summary of Literature Reviewed

Table 2.1 summarizes representative peer-reviewed studies across these six areas, highlighting their methodologies, core findings, and limitations relative to unified multi-organ screening.

Table 2.1: Summary of Literature Reviewed


| Study | Year | Domain / Modality | Approach | Key Finding | Limitation / Relevance |
| --- | --- | --- | --- | --- | --- |
| Ronneberger et al. [11] | 2015 | Biomedical Segmentation | Symmetric U-Net with skip connections (MICCAI) | Accurate boundary localization on small annotated medical datasets | Single-task segmentation only; no classification or prompt conditioning |
| Wang et al. [5] | 2017 | Thoracic CXR | Weakly supervised CNN (ChestX-ray8/14) | Established hospital-scale multi-label CXR screening (32,717 patients) | Single modality (CXR); no cross-organ segmentation or calibration |
| Rajpurkar et al. [12] | 2017 | Thoracic CXR | 121-layer DenseNet (CheXNet) | Matched radiologist F1 on pneumonia screening with patient-level splits | Vulnerable to spurious CXR border cues without lung segmentation |
| Guo et al. [23] | 2017 | Confidence Calibration | Post-hoc Temperature Scaling (ICML) | Exposed deep network overconfidence; restored probability calibration via scalar T | Calibration only; provides no formal conformal abstention sets |
| Litjens / Armato et al. [3], [4] | 2014–2018 | Prostate MRI | Multiparametric PROSTATEX benchmark | Standardized pelvic MRI lesion assessment across T2W and DWI sequences | Public test labels withheld; unused by standard supervised-only pipelines |
| Buda et al. [2] | 2019 | Brain MRI (TCGA-LGG) | FLAIR U-Net segmentation & radiogenomics | Reliable automated glioma contouring across multi-institutional MRI | Single-organ pipeline; sensitive to scanner intensity shift |
| Kocak / Tabibu et al. [9], [25] | 2019 | Renal CT (TCGA-KIRC) | Radiomics & CNNs for G1/G2 vs. G3/G4 grade | Non-invasive preoperative renal tumor grade differentiation from CT | Small unique-patient counts; high slice-leakage risk if split naively |
| Isensee et al. [13] | 2021 | Biomedical Segmentation | Self-configuring nnU-Net (Nature Methods) | Systematic pipeline fingerprinting outperformed custom single-task CNNs | Trains isolated per-dataset models; no joint classification or text prompts |
| Angelopoulos & Bates [24] | 2021–2023 | Uncertainty Quantification | Distribution-free Conformal Prediction | Finite-sample coverage guarantees via calibrated prediction sets | Global thresholds can under-cover noisy or rare clinical modalities |
| Zhang et al. (BiomedCLIP) [17] | 2023–2024 | Multimodal Vision-Language | Contrastive PubMedBERT + ViT (15M pairs) | Strong cross-modal biomedical retrieval and zero-shot classification | Lacks dense pixel segmentation head and conformal abstention |
| Ma et al. (MedSAM) [18] | 2024 | Universal Medical Seg | Promptable ViT segmenter (1.57M pairs, Nat. Commun.) | Generalized segmentation across 10 medical imaging modalities | Requires manual box prompts; no joint classification or MC2 calibration |
| Brachial Plexus US Studies [10], [26] | 2023–2025 | Neck Ultrasound | U-Net & hybrid boundary-loss segmenters | Automated peripheral nerve localization for regional anesthesia | Heavy acoustic speckle lowers Dice; benefits from cross-organ priors |


2.2.1 Existing Solutions

Existing medical imaging solutions generally fall into four architectural families, each addressing part of the clinical screening problem while leaving critical operational gaps unresolved.

First, single-modality specialists—standalone CXR classifiers [5], [12], brain FLAIR U-Nets [2], renal CT graders [9], [25], and nerve ultrasound trackers [10], [26]—perform well inside narrow domains. Running them in a real hospital, though, requires separate preprocessing, training scripts, and checkpoints per organ, blocking small cohorts like renal CT or neck ultrasound from borrowing MRI and CXR priors.

Second, self-configuring pipelines led by nnU-Net [13] automate normalization and U-Net topology across 2D and 3D datasets. Even so, nnU-Net outputs isolated per-task checkpoints without joint classification heads, ontology prompt conditioning, or uncertainty abstention.

Third, Vision-Language and promptable foundation models such as BiomedCLIP [17], MedSAM [18], and MedCLIP-SAM [19] span multiple organs with one encoder. Yet they generally require manual box/point prompts per slice at inference or separate zero-shot text matching from pixel segmentation, and seldom combine duplicate-free 1:1:1:1 balancing, patient-isolated splits, and conformal abstention.

Fourth, post-hoc calibration and conformal wrappers [24], [37] rescale logits or build prediction sets for single-modality classifiers. Seldom are they paired with a multi-task MoE backbone, modality-conditional quantiles (MC2), and MNAR stress tests under multi-organ shift.

2.3 Gap Analysis

Synthesizing the reviewed literature and existing solution families exposes eight concrete engineering and clinical gaps that motivate the design of PanOrgan:

1. Cross-Modality Model Fragmentation: Training separate models per organ and scanner [30] forces hospitals to maintain disconnected checkpoints and prevents data-scarce cohorts like renal CT and neck ultrasound from sharing representations with larger MRI and CXR sets.

2. Patient-Level Data Leakage in Splitting: Random image-level splitting on volumetric CT or MRI [36] leaks adjacent slices from the same patient across train and test folds, inflating test scores through memorization.

3. Training-Time Class and Cohort Imbalance: Merging public archives creates sharp sample-count and label skew; raw training lets large cohorts dominate gradients, while pre-split oversampling leaks duplicates into validation and test folds [36], [51].

4. Disconnected Segmentation and Classification: Few systems train dense anatomical mask decoders and multi-class/multi-label diagnostic heads together inside a prompt-conditioned sparse Mixture-of-Experts (MoE) backbone.

5. Vulnerability to Noisy & Duplicated Multi-Center Archives: Public collections mix in empty slices, unverified labels, and oversampled duplicates. Running foreground and cohort audits catches those artifacts before splitting.

6. Uncalibrated Softmax Overconfidence: Standard cross-entropy networks produce overconfident probability estimates [23], [47] without post-hoc Temperature Scaling or formal finite-sample prediction-set guarantees.

7. Absence of Modality-Conditional Conformal Abstention: One global conformal cutoff ignores modality noise and sample-size gaps. Noisy ultrasound and small-patient CT need Modality-Conditional Conformal Prediction (MC2) so ambiguous scans abstain instead of failing silently [37], [51].

8. Lack of Missingness Stress Testing (MNAR): Few multimodal benchmarks measure how Dice and classification accuracy hold up when up to 40% of input slices or channels are Missing Not At Random (MNAR) [39], [40].

Table 2.2: Comparison of Existing Research with the Present Research.


| Criterion | Wang et al. [5] | Isensee et al. (nnU-Net) [13] | Ma et al. (MedSAM) [18] | Conformal Medical AI [24], [37] | Proposed PanOrgan |
| --- | --- | --- | --- | --- | --- |
| Multi-Modality (CT, CXR, MG, MRI, US) | No (CXR only) | Separate per task | Yes | Task-specific | Yes (5 Modalities) |
| Joint Segmentation + Classification | No (Cls + weak box) | No (Seg only) | No (Seg only) | No (Cls only) | Yes (Dual Heads) |
| Clinical Ontology Prompt Conditioning | No | No | Box/Point prompt | No | Yes (OntologyPromptEncoder) |
| Strict Zero Patient-Level Leakage | Patient-split | Dataset-dependent | Cohort-dependent | Split-dependent | Yes (leakage_count = 0) |
| Exact 1:1:1:1 Class Balance (Zero Duplicates) | No | Loss/sampling | No | No | Yes (3,584 / 768 / 768) |
| Frozen Backbone + LoRA/MoE Adaptation | No | No | No | No | Yes (49.45M + 13.42M) |
| Temperature Scaling + MC2 Abstention | No | No | No | Yes | Yes (α = 0.10) |
| MNAR Missingness Stress Testing | No | No | No | No | Yes (0% -> 20% -> 40%) |


How the Present Research Addresses the Gaps

PanOrgan addresses all eight gaps in one PyTorch pipeline (Chapter 3, Section 3.2). OmniModalityStem aligns 2D scans and 2.5D/3D slabs across MRI, CT, CXR, and US, OntologyPromptEncoder feeds clinical prompts into a sparse MoE backbone, and DiceFocalBoundaryLoss plus classification-only MixUp (α = 0.2, p = 0.25) train segmentation and diagnosis together.

To preserve split integrity, 5,120 clean, duplicate-free scans across 4,400 unique patients (filtered from 20,175 raw records across eight cohorts and five modalities) are partitioned strictly by patient_id (leakage_count = 0) into a 70% / 15% / 15% split with 1:1:1:1 class balance (3,584 train, 768 val, 768 test). Keeping the pretrained ConvNeXt-Small encoder (49.45M parameters) frozen while tuning 13.42M LoRA, sparse MoE, and dual-head parameters prevents overfitting. Post-hoc Temperature Scaling, MC2 conformal prediction (α = 0.10), and MNAR truncation stress tests (0% -> 20% -> 40%) quantify both accuracy and uncertainty before any clinical claims are drawn.

2.4 Summary

This chapter reviewed the clinical and algorithmic context for multi-organ medical imaging across brain MRI, chest X-ray, breast MG/US, renal CT, neck ultrasound, foundation models, and conformal calibration.

Tables 2.1 and 2.2 showed how single-organ silos, slice leakage, and uncalibrated predictions undermine reliability. PanOrgan addresses these issues via zero-leakage 70/15/15 sharding, 1:1:1:1 balancing, frozen-backbone LoRA/MoE adaptation, and MC2 abstention (Chapter 3).
