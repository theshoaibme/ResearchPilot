# Chapter 5


Engineering Standards and Design Challenges

This chapter details the software, hardware and communications standards, and the defining characteristics of a Complex Engineering Problem for the PanOrgan system. Building on the system and assessment procedures described in Chapters 3 and 4, specification of the software, hardware and communications used in the system is detailed. Budgets for academic and large scale cloud / hospital implementations are analysed and the PanOrgan system is related to the Washington Accord / BAETE criteria for a Complex Engineering Problem, including the Knowledge Profile (K), Engineering Activity (EA), and Program Outcomes (PO).

5.1 Compliance with the Standards

Standards are utilised to ensure a re-usable multi-modality medical imaging system. Standards are used to both allow data provenance tracking and to facilitate re-usability of scripts for both local and cloud-based accelerators. System outputs can then seamlessly feed into further research activities.

5.1.1 Software Standards

PanOrgan complies with ISO/IEC 25010 for assessing software quality (functionality, reliability, serviceability and portability) and ISO/IEC 12207 for managing a systematic software development lifecycle (involving data ingestion, model training, assessment and documentation). Python scripts comply with the PEP 8 coding standard. Reproducibility is ensured by fixing the random number seed (seed = 42). Data is additionally governed by schema definitions and is written in Apache Parquet format.

Alternatives: IEEE 829 and ISO/IEC 29119 describe software testing and testing documentation respectively. However, these require extensive documentation and are therefore less appropriate for exploratory deep learning work.

Rationale: ISO/IEC 25010 and ISO/IEC 12207 effectively regulate PanOrgan's software quality and re-usability, without hindering PyTorch based system development.

5.1.2 Hardware Standards

Apple Silicon (MPS) and cloud-based NVIDIA CUDA (A100, L4, T4 and P100) accelerators were used for training and assessment. Devices conformed to IEC 62368-1 and IEC 60950 IT apparatus safety standards together with PCIe and IEEE communication interface standards. Mixed precision computation (CUDA: bfloat16 / float16 AMP; MPS: float32) and gradient checkpointing ensure that device temperature and video RAM stays within safe operating levels.

Alternatives: ISO 9241 pertains to human-system interaction ergonomics and does not relate to datacentre/cloud or local hardware accelerators.

Rationale: IEC 62368-1 and IEC 60950 effectively control the safety of devices (electrical, thermal and operationally) when continuously running GPUs.

5.1.3 Communication Standards

HTTPS using TLS 1.2+ secures data synchronisation, checkpoint access and online assessment outputs between local devices, GitHub and Hugging Face Hub. Structured assessment results are in JSON (thesis_report) format. Data splits are in Apache Parquet and raw medical data preserves image spacing (spacing_mm) and z body coordinate (body_coord_z) information as defined by the DICOM and NIfTI data formats.

Alternatives: Communication could also occur using communication protocols such as MQTT or WebSockets. However, since PanOrgan trains and assesses medical data in batch form, a constant stream of real-time data is not processed.

Rationale: HTTPS/TLS, alongside JSON and Parquet, offers broad cross-platform applicability. Communications are securely encrypted and data schemas are preserved equally in cloud and local settings.

5.2 Impact on Society, Environment and Sustainability

5.2.1 Impact on Life

Radiology departments are currently experiencing rising diagnostic workloads and there is concentration of sub-specialist radiological expertise in large urban centres. By harmonising MRI of the brain, chest X-Ray, CT of kidneys, mammography and ultrasound for the breast and brachial plexus, PanOrgan illustrates how computer assisted triage can be utilised to appropriately prioritise scanning and improve reporting efficiency. Critically, Modality-Conditional Conformal Prediction (MC2) identifies ambiguous scans which must then be manually re-examined. This further emphasises that patient safety must be uncompromisingly upheld in research informed decision-making.

5.2.2 Impact on Society & Environment

Aggregating data from five medical imaging modalities onto a common, lightweight Mixture-of-Experts (MoE) system minimises duplication of model training, together with the associated data and GPU power demands, when compared to training and maintaining five individual single-organ systems. Further, by locking the ConvNeXt-Small encoder (49.45M parameters), and fine-tuning only 13.42M parameters of the LoRA, MoE and head sections (all in FP16 mixed precision), overall computational hours and energy use is further reduced.

5.2.3 Ethical Aspects

The eight medical imaging data cohorts included in PanOrgan (pulmonology_cxr, pulmonology_cxr_ext, busi, cmmd_mg, kidney_ct_abn, tcga_lgg, ultrasound_nerve and cbis_ddsm) all originate from anonymised, publicly available medical data. No patient-specific information is retained. To ensure research integrity, cohort division is strictly adhered to (leakage_count = 0). Furthermore, validation and test cohorts remain wholly untouched (comprising 768 scans each). Noisy and unlabelled cohorts were also removed during data examination. Moreover, although PanOrgan is clearly defined as academic research prototyping, it has not been authorised for independent clinical diagnostic usage.

5.2.4 Sustainability Plan

PanOrgan is sustainable for both academic and engineering pursuits. System configuration files, training scripts, Parquet data split audit logs and cloud ready notebooks are all version controlled. Additionally, the manually selected eight-cohort data set (5,120 clean scans, 3.32GB), together with trained model weights, are openly available on Hugging Face Hub to enable repeatable comparative assessment. The system's OmniModalityStem and OntologyPromptEncoder architecture can easily accommodate new medical imaging data cohorts and modalities, without needing to re-engineer the system core.

5.3 Project Management and Financial Analysis

Six project stages were followed (Section 3.3). Open-source software, along with academic and free-grade cloud-computing resources were largely utilised to minimise out-of-pocket costs. Table 5.1 contrasts an actual academic development budget (Option A) with an estimated large scale cloud and/or hospital implementation budget (Option B). Budgets are expressed in Bangladeshi Taka (BDT).

Table 5.1: Budget Required: Option A (Academic Development) and Option B (Scaled Pilot Deployment).


| Cost Item | Option A: Academic Development | Option B: Scaled Pilot (<= 50k) | Selected | Rationale |
| --- | --- | --- | --- | --- |
| Compute & GPU Training (A: local M4 + free Colab/Kaggle GPUs; B: cloud GPU hours) | BDT 0 | BDT 12,000 | A | Free academic cloud GPUs and local workstation suffice for research training |
| Software, Frameworks & Hub (A: Python, PyTorch, timm, Hugging Face; B: managed MLOps) | BDT 0 | BDT 5,000 | A | Open-source ecosystem carries zero licensing cost |
| Dataset Curation & Storage (A: public 8-cohort archives + external SSD; B: cloud object storage) | BDT 3,500 | BDT 15,000 | A | Public de-identified cohorts satisfy academic benchmarking |
| Inference & Integration (A: research notebook & evaluation scripts; B: containerized API service) | BDT 0 | BDT 10,000 | A | Research prototype does not require hospital PACS deployment |
| Internet, Utilities & Documentation (A: 3.32 GB transfers, printing & binding; B: dedicated bandwidth) | BDT 4,500 | BDT 5,000 | A | Covers 3.32 GB WebDataset transfers and thesis printing |
| Contingency & Logistics | BDT 2,000 | BDT 3,000 | A | Minor incidental research expenses |
| Total Cost | BDT 10,000 | BDT 50,000 | A | Strict <= BDT 50,000 budget ceiling with cost-effective academic execution |


Given that open-source resources and academic GPU allocations allow complete eight-cohort model training and MC2 / MNAR assessment to be conducted within the BDT 50,000 budget maximum, Option A (BDT 10,000) was chosen for thesis development. Option B (maximum BDT 50,000) defines a frugal large-scale implementation budget suitable for multi-cohort assessment, again within the BDT 50,000 project budget limit.

Value and Sustainability Model: Despite being purely academic and non-commercial in nature, PanOrgan generates transferable value by facilitating open-source multi-modality assessment, facilitating academic radiology research collaboration and enabling easy system expansion to incorporate novel hospital medical imaging data cohorts.

5.4 Complex Engineering Problem

Creation of an integrative, multi-organ medical imaging system capable of resolving modality diversity, cohort division integrity, extreme class-imbalance and appropriately exercising judgement constitutes a Complex Engineering Problem (CEP), as recognised by BAETE and Washington Accord accreditations.

5.4.1 Complex Problem Solving

Table 5.2 illustrates how PanOrgan relates to the seven Washington Accord CEP criteria (EP1 to EP7).

Table 5.2: Mapping with Complex Engineering Problem (EP1–EP7).


| EP1 | EP2 | EP3 | EP4 | EP5 | EP6 | EP7 |
| --- | --- | --- | --- | --- | --- | --- |
| Depth of Knowledge | Range of Conflicting Requirements | Depth of Analysis | Familiarity of Issues | Extent of Applicable Codes | Extent of Stakeholder Involvement | Interdependence |
| ✓ | ✓ | ✓ | ✓ | | | |


EP1 (Depth of Knowledge): PanOrgan incorporates expert knowledge of multi-scale visualisation system components (frozen ConvNeXt-Small), efficient parameter fine-tuning (LoRA), sparse MoE, compound segmentation loss functions (DiceFocalBoundaryLoss), controlled non-masked MixUp and finite sample Conformal Prediction (MC2).

EP2 (Range of Conflicting Requirements): There is need to simultaneously satisfy several requirements. Firstly, different medical imaging physics types (CT, CXR, MG, MRI and US) must be represented in a shared manner without adverse cross-modal influence. Secondly, an accurate 1:1:1:1 train/validation/test cohort division (3584/768/768 scans) must be realised without inter-split patient leakage. Finally, the system must utilise frozen backbone LoRA and FP16 AMP to operate within an 8-16GB GPU memory capacity.

EP3 (Depth of Analysis): Assessment involves more than just top-1 accuracy and includes 1000-resample bootstrapping confidence intervals, ECE and Brier scores, MC2 modality-wise coverage and judgement rates together with MNAR slice-cropping stress testing (0% -> 20% -> 40%).

EP4 (Familiarity of Issues): The challenge of coalescing eight dissimilar medical imaging cohorts (pulmonology_cxr, pulmonology_cxr_ext, busi, cmmd_mg, kidney_ct_abn, tcga_lgg, ultrasound_nerve and cbis_ddsm) under a precise 1:1:1:1 cohort division, and effectively addressing low cohort size (46 scans for cbis_ddsm), exceeds the capability of off-the-shelf single-organ medical imaging systems.

Mapping to Knowledge Profile (K1-K8): Table 5.3 outlines the K categories utilised in PanOrgan's development.

Table 5.3: Mapping with Knowledge Profile (K1–K8).


| K1 | K2 | K3 | K4 | K5 | K6 | K7 | K8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Natural Science | Mathematics | Engineering Fundamentals | Specialist Knowledge | Engineering Design | Engineering Practice | Comprehension | Research Literature |
| | ✓ | ✓ | ✓ | ✓ | | | ✓ |


K2 (Mathematics & Statistics): MC2 Conformal quantile calibration, Temperature Scaling NLL optimisation, ECE, Dice and HD95 measurements and 1000-resample bootstrapped confidence intervals.

K3 (Engineering Fundamentals): Schema governed data processing, patient_id graph and set non-overlap confirmation and AMP memory optimisation, commensurate with device type.

K4 (Specialist Knowledge): Multi-modality deep learning (including OmniModalityStem and OntologyPromptEncoder), sparse MoE, non-masked MixUp and DiceFocalBoundaryLoss.

K5 (Engineering Design): Integrated local MPS and cloud CUDA system design incorporating granular checkpoint restoration.

K8 (Research Literature): In-depth analysis of medical segmentation, vision-language foundational models and conformal prediction research (Chapter 2).

5.4.2 Engineering Activities

Table 5.4: Mapping with Complex Engineering Activities (EA1–EA5).


| EA1 | EA2 | EA3 | EA4 | EA5 |
| --- | --- | --- | --- | --- |
| Range of Resources | Level of Interaction | Innovation | Consequences for Society & Environment | Familiarity |
| ✓ | | ✓ | | ✓ |


EA1 (Range of Resources): Diverse data sources (DICOM, NIfTI, PNG and .npz WebDataset data fragments), Apple Silicon and cloud GPU accelerators and open-source Hugging Face and PyTorch resources.

EA3 (Innovation): Prompt guided sparse MoE multi-task learning, alongside frozen backbone LoRA fine-tuning, controlled non-masked MixUp, MC2 judgement provision and MNAR slice-cropping stress testing were innovatively integrated within a single system.

EA5 (Familiarity & Management): Engineering stages were effectively managed and data leakage audits were undertaken. Stringent cost controls were also maintained (actual expenditure: BDT 10,000, maximum budget: BDT 50,000). Comprehensive documentation was produced.

5.5 PO-Wise Evidence Traceability Matrix

Table 5.5 demonstrates how Program Outcomes (PO1-PO12) and Course Outcomes are related to tangible PanOrgan outcomes detailed in this report.

Table 5.5: PO-Wise Evidence Traceability Matrix.


| PO | CO | Activity / Claim | Evidence Artifact | Relevant Section | Assessment Evidence |
| --- | --- | --- | --- | --- | --- |
| PO1 | CO1 | Problem identification grounded in literature & engineering context | Multi-organ fragmentation, leakage & calibration gaps | 1.1, 1.3, 2.2–2.3 | Report |
| PO2 | CO2 | Analysis of defined problem and architectural alternatives | Literature & gap tables; single-organ vs. unified MoE analysis | 2.3, 4.2–4.3 | Report + Presentation |
| PO3 | CO5 | Design & realization of technical solution | OmniModalityStem, OntologyPromptEncoder, sparse MoE, dual heads | 3.1.2–3.2, 4.1–4.4 | Report + Implementation |
| PO4 | CO3 | Investigation of complex engineering problems | Zero-leakage audit, MC2 conformal calibration, MNAR stress tests | 3.2, 4.2 | Report |
| PO5 | CO6 | Modern tool usage & engineering execution | PyTorch, timm, Parquet, Hugging Face Hub, Colab/Kaggle AMP | 3.1.3, 4.1 | Report + Implementation |
| PO6 | CO7 | Relevant engineering knowledge & standards | ISO/IEC 25010, ISO/IEC 12207, IEC 62368-1, HTTPS/TLS | 5.1, 3.2 | Report + Implementation |
| PO7 | CO8 | Broader societal, ethical & environmental impact | Shared MoE compute efficiency, de-identified data, MC2 safety | 5.2 | Report + Implementation |
| PO8 | CO9 | Ethical & responsible research practice | leakage_count = 0, untouched val/test, non-diagnostic disclaimer | 4.1.2, 5.2.3 | Report |
| PO9 | CO10 | Individual and team execution evidence | Functional task allocation matrix & end-to-end demonstration | 3.4, 4.4 | Implementation |
| PO10 | CO11 | Engineering communication & documentation | Structured thesis chapters, figures, tables & defense slides | 3.1–5.5, Presentation | Report + Presentation |
| PO11 | CO4 | Project planning, scheduling & financial management | Milestones, Gantt schedule, risk matrix & <= BDT 50,000 budget | 3.3–3.5, 5.3 | Report + Presentation |
| PO12 | CO12 | Lifelong learning & future reflection | 8-cohort limitations, calibration findings & clinical validation roadmap | 6.2–6.3 | Report + Implementation |


5.6 Summary

This chapter assessed the PanOrgan system in relation to software, hardware and communications standards (namely ISO/IEC 25010, ISO/IEC 12207, IEC 62368-1 and HTTPS/TLS). It analysed the societal, ethical and environmental impact of the system, compared the actual academic development expenditure (Option A) to a projected large scale cloud and/or hospital implementation budget (Option B) and provided comprehensive mapping of Washington Accord criteria for EP, K, EA and PO. Chapter 6 draws together thesis-wide contributions, recognises important limitations and proposes potential future areas for research.
