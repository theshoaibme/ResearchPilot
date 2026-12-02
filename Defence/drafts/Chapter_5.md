# Chapter 5

# Engineering Standards and Design Challenges

This chapter examines the engineering standards, societal and ethical responsibilities, financial analysis, and complex engineering problem attributes governing **PanOrgan**. Following the system architecture and evaluation framework established in Chapters 3 and 4, it specifies the software, hardware, and data-communication standards adopted during development, evaluates alternatives, compares academic versus scaled cloud deployment budgets, and maps PanOrgan to Washington Accord / BAETE Complex Engineering Problem (`EP`), Knowledge Profile (`K`), Engineering Activity (`EA`), and Program Outcome (`PO`) criteria.

## 5.1 Compliance with the Standards

Building a reproducible multimodal medical imaging system requires adherence to recognized software, hardware, and data-interchange standards. Applying formal standards ensures that data manifests remain auditable, training scripts remain portable across local and cloud accelerators, and outputs integrate cleanly into downstream research workflows.

### 5.1.1 Software Standards

PanOrgan follows **ISO/IEC 25010** for software quality attributes (functional suitability, reliability, maintainability, and portability) and **ISO/IEC 12207** for structured software life-cycle management spanning dataset ingestion, model training, evaluation, and documentation. All Python modules adhere to **PEP 8** style conventions, deterministic random seeding (`seed = 42`), and schema-enforced Apache Parquet manifests.

* **Alternatives:** IEEE 829 (software test documentation) and ISO/IEC 29119 (software testing) were considered as primary process frameworks, but their heavy documentation overhead is less suited to iterative deep learning experimentation.
* **Rationale:** ISO/IEC 25010 and ISO/IEC 12207 provide rigorous quality assurance and reproducibility controls without slowing down modular PyTorch development.

### 5.1.2 Hardware Standards

Training and evaluation were executed across Apple Silicon (`MPS`) unified-memory workstations and cloud NVIDIA `CUDA` GPUs (`A100`, `L4`, `T4`, and `P100`) operating within **IEC 62368-1 / IEC 60950** IT equipment safety boundaries and **PCIe / IEEE** peripheral interconnect specifications. Mixed-precision execution (`bfloat16` / `float16` AMP on `CUDA` and `float32` on `MPS`) with gradient checkpointing keeps peak memory utilization within safe thermal and VRAM limits.

* **Alternatives:** ISO 9241 (ergonomics of human-system interaction) addresses physical operator hardware rather than datacenter or workstation compute accelerators.
* **Rationale:** IEC 62368-1 / IEC 60950 directly govern electrical, thermal, and operational safety under sustained GPU workloads.

### 5.1.3 Communication Standards

Dataset synchronization, checkpoint retrieval, and web-based evaluation artifacts rely on **HTTPS with TLS 1.2+** for encrypted transport between local clients, GitHub, and Hugging Face Hub. Structured evaluation reports use **JSON** (`thesis_report`), split manifests use **Apache Parquet**, and raw clinical inputs preserve **DICOM / NIfTI** spatial metadata (`spacing_mm` and `body_coord_z`).

* **Alternatives:** Streaming protocols such as MQTT or WebSockets were considered, but PanOrgan processes discrete scan batches rather than continuous telemetry streams.
* **Rationale:** HTTPS/TLS paired with JSON and Parquet provides universal compatibility, strong transport security, and schema integrity across cloud and local environments.

## 5.2 Impact on Society, Environment and Sustainability

### 5.2.1 Impact on Life

Radiology departments face growing diagnostic backlogs while sub-specialty expertise remains concentrated in major urban referral centers. By unifying brain glioma MRI, thoracic chest radiography, renal CT tumor grading, and brachial plexus ultrasound within a single calibrated framework, PanOrgan demonstrates how computer-aided triage can help prioritize urgent scans and reduce reporting delays. Crucially, integrating Modality-Conditional Conformal Prediction (`MC2`) flags uncertain scans for mandatory human review rather than issuing overconfident predictions, reinforcing patient safety as a strict research decision-support tool.

### 5.2.2 Impact on Society & Environment

Consolidating five imaging modalities (`MRI`, `CT`, `CXR`, `US`, `MG`) into one shared sparse Mixture-of-Experts (`MoE`) backbone reduces redundant model training, storage, and GPU energy consumption compared with training and maintaining five separate single-organ pipelines. Using parameter-efficient Low-Rank Adaptation (`LoRA`, `rank = 8`) and mixed-precision training further lowers compute hours and electricity usage during fine-tuning.

### 5.2.3 Ethical Aspects

All eight cohorts in PanOrgan (`tcga_lgg`, `pulmonology_cxr`, `ultrasound_nerve`, `tcga_kirc_ct`, `prostatex_mri`, `nih_cxr14`, `busi`, and `cbis_ddsm`) originate from de-identified public medical archives with no personally identifiable patient metadata stored. To uphold scientific honesty, patient-level splitting is strictly enforced (`leakage_count = 0`), validation and test partitions remain completely untouched, and unlabeled cohorts (`prostatex_mri`) are never assigned fabricated pseudo-labels. In addition, PanOrgan is explicitly scoped as an academic research prototype and is not cleared for autonomous clinical diagnosis.

### 5.2.4 Sustainability Plan

PanOrgan is designed for long-term academic and engineering sustainability. All configuration files, training scripts, Parquet split audits, and cloud-ready notebooks are version-controlled, while the curated eight-cohort dataset and model weights are hosted publicly for reproducible benchmarking. Its modular `OmniModalityStem` and `OntologyPromptEncoder` design allows future researchers to onboard additional clinical cohorts or modalities without rewriting the core backbone.

## 5.3 Project Management and Financial Analysis

The project was managed across six structured phases over 16 weeks (Section 3.3), relying on open-source software and academic/free-tier cloud compute to keep direct expenditure minimal. Table 5.1 compares the actual academic development budget (**Option A**) against an estimated scaled cloud/hospital pilot deployment budget (**Option B**) in Bangladeshi Taka (`BDT`).

**Table 5.1: Budget Required: Option A (Academic Development) and Option B (Scaled Pilot Deployment).**

| Cost Item | Option A: Academic Development | Option B: Scaled Deployment | Selected | Rationale |
| :--- | :---: | :---: | :---: | :--- |
| Compute & GPU Training (`A`: local `M4` + free Colab/Kaggle GPUs; `B`: dedicated cloud `A100` instance hours) | `BDT 0` | `BDT 25,000` | A | Free academic cloud GPUs and local workstation suffice for research training |
| Software, Frameworks & Hub (`A`: Python, PyTorch, `timm`, Hugging Face open-source stack; `B`: enterprise MLOps) | `BDT 0` | `BDT 12,000` | A | Open-source ecosystem carries zero licensing cost |
| Dataset Curation & Storage (`A`: public 8-cohort archives + external SSD; `B`: hospital IRB curation & cloud object storage) | `BDT 3,500` | `BDT 30,000` | A | Public de-identified cohorts satisfy academic benchmarking |
| Inference & Integration (`A`: research notebook & evaluation scripts; `B`: containerized DICOM/PACS API service) | `BDT 0` | `BDT 20,000` | A | Research prototype does not require hospital PACS deployment |
| Internet, Utilities & Documentation (`A`: dataset uploads/downloads, printing & binding; `B`: dedicated bandwidth) | `BDT 4,500` | `BDT 8,000` | A | Covers `6.0 GB` dataset transfers and thesis printing |
| Contingency & Logistics | `BDT 2,000` | `BDT 5,000` | A | Minor incidental research expenses |
| **Total Cost** | **`BDT 10,000`** | **`BDT 100,000`** | **A** | **Cost-effective academic execution with clear scaling path** |

Option A was selected for the thesis phase because open-source tools and academic GPU quotas support full eight-cohort training and `MC2` / `MNAR` verification at low cost. Option B outlines the infrastructure budget required if a future team scales PanOrgan into a multi-hospital clinical validation pilot.

**Value and Sustainability Model:** While developed strictly as non-commercial academic research, PanOrgan provides reusable value through open-source multimodal benchmarking, institutional radiology research collaboration, and modular extension to new hospital cohorts.

## 5.4 Complex Engineering Problem

Designing a unified multi-organ medical imaging network that simultaneously addresses modality heterogeneity, patient-level split integrity, severe class skew, and calibrated abstention qualifies as a Complex Engineering Problem (`CEP`) under BAETE and Washington Accord accreditation criteria.

### 5.4.1 Complex Problem Solving

Table 5.2 maps PanOrgan to the seven Washington Accord Complex Engineering Problem attributes (`EP1–EP7`).

**Table 5.2: Mapping with Complex Engineering Problem (`EP1–EP7`).**

| EP1 | EP2 | EP3 | EP4 | EP5 | EP6 | EP7 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Depth of Knowledge | Range of Conflicting Requirements | Depth of Analysis | Familiarity of Issues | Extent of Applicable Codes | Extent of Stakeholder Involvement | Interdependence |
| ✓ | ✓ | ✓ | ✓ | | | |

* **EP1 (Depth of Knowledge Required):** PanOrgan synthesizes advanced knowledge across multi-scale vision backbones (`ConvNeXt`), parameter-efficient fine-tuning (`LoRA`), sparse Mixture-of-Experts (`MoE`) routing, self-supervised masked anatomical reconstruction (`SACR`), composite segmentation losses (`DiceFocalBoundaryLoss`), and finite-sample Conformal Prediction (`MC2`).
* **EP2 (Range of Conflicting Requirements):** The system must balance competing constraints: sharing representations across five distinct imaging physics domains (`MRI`, `CT`, `CXR`, `US`, `MG`) without negative transfer, preserving strict patient-level isolation (`8,078 train / 1,839 val / 1,818 test`) without leaking patients across splits, and fitting inside `8–16 GB` GPU memory via `LoRA` and `AMP`.
* **EP3 (Depth of Analysis Required):** Evaluation extends well beyond top-1 accuracy to include `1,000`-iteration bootstrap confidence intervals, `ECE` and Brier calibration, `MC2` per-modality coverage and abstention rates, and `MNAR` slice-truncation stress tests (`0% -> 20% -> 40%`).
* **EP4 (Familiarity of Issues):** Unifying labeled cohorts (`tcga_lgg`, `pulmonology_cxr`, `nih_cxr14`, `tcga_kirc_ct`, `ultrasound_nerve`) with an unlabeled challenge cohort (`prostatex_mri`) and handling `15`-patient CT skew cannot be solved by off-the-shelf single-organ pipelines.

**Mapping with Knowledge Profile (`K1–K8`):** Table 5.3 summarizes the Washington Accord knowledge categories applied in PanOrgan.

**Table 5.3: Mapping with Knowledge Profile (`K1–K8`).**

| K1 | K2 | K3 | K4 | K5 | K6 | K7 | K8 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Natural Science | Mathematics | Engineering Fundamentals | Specialist Knowledge | Engineering Design | Engineering Practice | Comprehension | Research Literature |
| | ✓ | ✓ | ✓ | ✓ | | | ✓ |

* **K2 (Mathematics & Statistics):** Conformal quantile calibration (`MC2`), Temperature Scaling NLL optimization, `ECE`, `Dice`/`HD95` metrics, and `1,000`-resample bootstrap intervals.
* **K3 (Engineering Fundamentals):** Deterministic Parquet data pipelines, `patient_id` graph/set disjointness verification, and hardware-adaptive `AMP` memory management.
* **K4 (Specialist Knowledge):** Deep multimodal representation learning (`OmniModalityStem`, `OntologyPromptEncoder`, sparse `MoE`, `MixUp`, and `DiceFocalBoundaryLoss`).
* **K5 (Engineering Design):** End-to-end modular system design uniting local `MPS` and cloud `CUDA` execution with atomic checkpoint recovery.
* **K8 (Research Literature):** Critical synthesis of medical segmentation, vision-language foundation models, and conformal prediction literature (Chapter 2).

### 5.4.2 Engineering Activities

Table 5.4 maps PanOrgan's execution to Complex Engineering Activities (`EA1–EA5`).

**Table 5.4: Mapping with Complex Engineering Activities (`EA1–EA5`).**

| EA1 | EA2 | EA3 | EA4 | EA5 |
| :---: | :---: | :---: | :---: | :---: |
| Range of Resources | Level of Interaction | Innovation | Consequences for Society & Environment | Familiarity |
| ✓ | | ✓ | | ✓ |

* **EA1 (Range of Resources):** Coordinated multi-format medical datasets (`DICOM`, `NIfTI`, `PNG`, `.npz` WebDataset shards), local Apple Silicon and cloud GPU accelerators, and open-source PyTorch/Hugging Face tooling.
* **EA3 (Innovation):** Combined prompt-conditioned sparse `MoE` multi-task learning with unlabeled SSL pretraining, classification-only `MixUp`, `MC2` abstention, and `MNAR` stress testing inside one unified framework.
* **EA5 (Familiarity & Management):** Managed iterative engineering phases, leakage audits, and budget constraints (`BDT 10,000` academic profile) with reproducible documentation.

## 5.5 PO-Wise Evidence Traceability Matrix

Table 5.5 traces Program Outcomes (`PO1–PO12`) and Course Outcomes (`CO`) to concrete PanOrgan deliverables in this report.

**Table 5.5: PO-Wise Evidence Traceability Matrix.**

| PO | CO | Activity / Claim | Evidence Artifact | Relevant Section | Assessment Evidence |
| :---: | :---: | :--- | :--- | :---: | :--- |
| PO1 | CO1 | Problem identification grounded in literature & engineering context | Multi-organ fragmentation, leakage & calibration gaps | 1.1, 1.3, 2.2–2.3 | Report |
| PO2 | CO2 | Analysis of defined problem and architectural alternatives | Literature & gap tables; single-organ vs. unified `MoE` analysis | 2.3, 4.2–4.3 | Report + Presentation |
| PO3 | CO5 | Design & realization of technical solution | `OmniModalityStem`, `OntologyPromptEncoder`, sparse `MoE`, dual heads | 3.1.2–3.2, 4.1–4.4 | Report + Implementation |
| PO4 | CO3 | Investigation of complex engineering problems | Zero-leakage audit, `MC2` conformal calibration, `MNAR` stress tests | 3.2, 4.2 | Report |
| PO5 | CO6 | Modern tool usage & engineering execution | PyTorch, `timm`, Parquet, Hugging Face Hub, Colab/Kaggle `AMP` | 3.1.3, 4.1 | Report + Implementation |
| PO6 | CO7 | Relevant engineering knowledge & standards | ISO/IEC 25010, ISO/IEC 12207, IEC 62368-1, HTTPS/TLS | 5.1, 3.2 | Report + Implementation |
| PO7 | CO8 | Broader societal, ethical & environmental impact | Shared `MoE` compute efficiency, de-identified data, `MC2` safety | 5.2 | Report + Implementation |
| PO8 | CO9 | Ethical & responsible research practice | `leakage_count = 0`, untouched `val`/`test`, non-diagnostic disclaimer | 4.1.2, 5.2.3 | Report |
| PO9 | CO10 | Individual and team execution evidence | Functional task allocation matrix & end-to-end demonstration | 3.4, 4.4 | Implementation |
| PO10 | CO11 | Engineering communication & documentation | Structured thesis chapters, figures, tables & defense slides | 5.4.2, Presentation | Report + Presentation |
| PO11 | CO4 | Project planning, scheduling & financial management | Milestones, Gantt schedule, risk matrix & `BDT` budget analysis | 3.3–3.5, 5.3 | Report + Presentation |
| PO12 | CO12 | Lifelong learning & future reflection | Cohort limitations, `prostatex_mri` SSL & clinical validation roadmap | 6.2–6.3 | Report + Implementation |

## 5.6 Summary

This chapter evaluated PanOrgan against formal software, hardware, and communication standards (`ISO/IEC 25010`, `ISO/IEC 12207`, `IEC 62368-1`, and `HTTPS/TLS`), analyzed its societal, ethical, and environmental footprint, compared its `BDT 10,000` academic budget against a scaled pilot budget, and documented full traceability across Washington Accord `EP`, `K`, `EA`, and `PO` criteria. Chapter 6 concludes the thesis by summarizing overall contributions, acknowledging key limitations, and outlining future research directions.
