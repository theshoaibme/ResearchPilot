# Chapter 5


Engineering Standards and Design Challenges

Here we evaluate PanOrgan against formal engineering standards, ethical and societal responsibilities, project budgets, and accreditation criteria. Building on Chapters 3 and 4, we document the software, hardware, and communication standards used, compare academic versus scaled pilot budgets, and map our work to Washington Accord / BAETE Complex Engineering Problem (EP), Knowledge Profile (K), Engineering Activity (EA), and Program Outcome (PO) matrices.

5.1 Compliance with the Standards

Reproducible medical AI depends on clear software, hardware, and data-exchange standards so manifests stay auditable and code runs reliably across local and cloud machines.

5.1.1 Software Standards

PanOrgan follows ISO/IEC 25010 for software quality (suitability, reliability, maintainability, portability) and ISO/IEC 12207 for life-cycle management. All Python modules use PEP 8 formatting, seed = 42, and schema-enforced Apache Parquet manifests.

Alternatives: We reviewed IEEE 829 and ISO/IEC 29119 for formal test documentation, but their heavy paperwork slows down iterative deep learning research.

Rationale: ISO/IEC 25010 and ISO/IEC 12207 provide rigorous quality assurance and reproducibility controls without slowing down modular PyTorch development.

5.1.2 Hardware Standards

Runs executed on Apple Silicon (MPS) workstations and cloud NVIDIA CUDA GPUs (A100, L4, T4, P100) within IEC 62368-1 / IEC 60950 IT safety limits and PCIe / IEEE interconnect specs. Mixed precision (bfloat16 / float16 AMP on CUDA; float32 on MPS) plus gradient checkpointing keeps VRAM and thermals inside safe bounds.

Alternatives: ISO 9241 (ergonomics of human-system interaction) addresses physical operator hardware rather than datacenter or workstation compute accelerators.

Rationale: IEC 62368-1 / IEC 60950 directly govern electrical, thermal, and operational safety under sustained GPU workloads.

5.1.3 Communication Standards

Dataset transfers, checkpoint downloads, and web artifacts run over HTTPS with TLS 1.2+ across local clients, GitHub, and Hugging Face Hub. Evaluation reports serialize to JSON (thesis_report), manifests use Apache Parquet, and raw clinical metadata keeps DICOM / NIfTI spacing (spacing_mm and body_coord_z).

Alternatives: Streaming protocols such as MQTT or WebSockets were considered, but PanOrgan processes discrete scan batches rather than continuous telemetry streams.

Rationale: HTTPS/TLS paired with JSON and Parquet provides universal compatibility, strong transport security, and schema integrity across cloud and local environments.

5.2 Impact on Society, Environment and Sustainability

5.2.1 Impact on Life

Hospital radiology queues keep growing while sub-specialty radiologists remain concentrated in major cities. Unifying brain MRI, chest X-ray, renal CT, breast mammography and ultrasound, and brachial plexus ultrasound in one calibrated tool shows how triage software can prioritize urgent studies. Because Modality-Conditional Conformal Prediction (MC2) flags uncertain scans for human review instead of guessing, PanOrgan stays anchored as a research decision-support aid.

5.2.2 Impact on Society & Environment

One shared sparse MoE backbone across five modalities cuts redundant training, disk space, and GPU energy compared to five standalone pipelines. Freezing ConvNeXt-Small (49.45M parameters) and training just 13.42M LoRA, MoE, and head parameters in FP16 lowers electricity use even more.

5.2.3 Ethical Aspects

All eight cohorts (pulmonology_cxr, pulmonology_cxr_ext, busi, cmmd_mg, kidney_ct_abn, tcga_lgg, ultrasound_nerve, and cbis_ddsm) come from de-identified public archives with zero personal identifiers stored. Patient-level splitting (leakage_count = 0) and untouched validation/test folds (768 scans each) protect scientific integrity, noisy cohorts were filtered out, and PanOrgan is explicitly scoped as an academic prototype rather than a clinical device.

5.2.4 Sustainability Plan

All configs, scripts, Parquet audits, and notebooks are version-controlled, while the 5,120-scan dataset (3.32 GB) and weights sit publicly on Hugging Face Hub. Because OmniModalityStem and OntologyPromptEncoder are modular, future researchers can plug in new cohorts without rewriting the backbone.

5.3 Project Management and Financial Analysis

The project ran across six phases over 16 weeks (Section 3.3), leaning on open-source tools and free academic cloud GPUs to keep costs low. Table 5.1 contrasts our actual academic spend (Option A) with a scaled cloud/hospital pilot estimate (Option B) in Bangladeshi Taka (BDT).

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


We chose Option A (BDT 10,000) for the thesis because free academic GPUs and open-source libraries handled full eight-cohort training and MC2/MNAR testing well below the BDT 50,000 cap. Option B (BDT 50,000 maximum) maps out a lean pilot infrastructure budget within that same ceiling.

Value and Sustainability Model: Even as non-commercial academic work, PanOrgan gives researchers an open multimodal benchmark, clean codebase, and modular design for future hospital cohorts.

5.4 Complex Engineering Problem

Solving modality heterogeneity, patient-level leakage, class skew, and conformal abstention inside one network meets the criteria for a Complex Engineering Problem (CEP) under BAETE and Washington Accord standards.

5.4.1 Complex Problem Solving

Table 5.2 maps PanOrgan to the seven Washington Accord Complex Engineering Problem attributes (EP1–EP7).

Table 5.2: Mapping with Complex Engineering Problem (EP1–EP7).


| EP1 | EP2 | EP3 | EP4 | EP5 | EP6 | EP7 |
| --- | --- | --- | --- | --- | --- | --- |
| Depth of Knowledge | Range of Conflicting Requirements | Depth of Analysis | Familiarity of Issues | Extent of Applicable Codes | Extent of Stakeholder Involvement | Interdependence |
| ✓ | ✓ | ✓ | ✓ |  |  |  |


EP1 (Depth of Knowledge Required): Combines multi-scale vision backbones (frozen ConvNeXt-Small), LoRA adaptation, sparse Mixture-of-Experts (MoE) routing, composite segmentation losses (DiceFocalBoundaryLoss), selective non-masked MixUp, and finite-sample Conformal Prediction (MC2).

EP2 (Range of Conflicting Requirements): Balances five distinct imaging physics domains (CT, CXR, MG, MRI, US) without negative transfer, enforces 1:1:1:1 balance (3,584 train / 768 val / 768 test) with zero patient leakage, and fits inside 8–16 GB VRAM via frozen-backbone LoRA and FP16 AMP.

EP3 (Depth of Analysis Required): Goes beyond top-1 accuracy to report 1,000-iteration bootstrap CIs, ECE and Brier calibration, MC2 per-modality coverage and abstention, and MNAR truncation tests (0% -> 20% -> 40%).

EP4 (Familiarity of Issues): Unifying eight cohorts across five modalities (pulmonology_cxr, pulmonology_cxr_ext, busi, cmmd_mg, kidney_ct_abn, tcga_lgg, ultrasound_nerve, and cbis_ddsm) with strict 1:1:1:1 balancing and tiny cohorts (46 scans in cbis_ddsm) cannot be solved with off-the-shelf single-organ scripts.

Mapping with Knowledge Profile (K1–K8): Table 5.3 summarizes the Washington Accord knowledge categories applied in PanOrgan.

Table 5.3: Mapping with Knowledge Profile (K1–K8).


| K1 | K2 | K3 | K4 | K5 | K6 | K7 | K8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Natural Science | Mathematics | Engineering Fundamentals | Specialist Knowledge | Engineering Design | Engineering Practice | Comprehension | Research Literature |
|  | ✓ | ✓ | ✓ | ✓ |  |  | ✓ |


K2 (Mathematics & Statistics): Conformal quantile calibration (MC2), Temperature Scaling NLL optimization, ECE, Dice/HD95 metrics, and 1,000-resample bootstrap intervals.

K3 (Engineering Fundamentals): Deterministic Parquet data pipelines, patient_id graph/set disjointness verification, and hardware-adaptive AMP memory management.

K4 (Specialist Knowledge): Deep multimodal representation learning (OmniModalityStem, OntologyPromptEncoder, sparse MoE, MixUp, and DiceFocalBoundaryLoss).

K5 (Engineering Design): End-to-end modular system design uniting local MPS and cloud CUDA execution with atomic checkpoint recovery.

K8 (Research Literature): Critical synthesis of medical segmentation, vision-language foundation models, and conformal prediction literature (Chapter 2).

5.4.2 Engineering Activities

Table 5.4: Mapping with Complex Engineering Activities (EA1–EA5).


| EA1 | EA2 | EA3 | EA4 | EA5 |
| --- | --- | --- | --- | --- |
| Range of Resources | Level of Interaction | Innovation | Consequences for Society & Environment | Familiarity |
| ✓ |  | ✓ |  | ✓ |


EA1 (Range of Resources): Coordinated DICOM, NIfTI, PNG, and .npz WebDataset shards alongside local Apple Silicon, cloud GPUs, and PyTorch/Hugging Face tooling.

EA3 (Innovation): Integrated prompt-conditioned sparse MoE multi-task learning with frozen-backbone LoRA, selective non-masked MixUp, MC2 abstention, and MNAR stress tests in one pipeline.

EA5 (Familiarity & Management): Managed 16-week iterative milestones, automated leakage audits, and a BDT 10,000 actual spend under a BDT 50,000 ceiling with reproducible records.

5.5 PO-Wise Evidence Traceability Matrix

Table 5.5 traces Program Outcomes (PO1–PO12) and Course Outcomes (CO) to concrete PanOrgan deliverables in this report.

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

This chapter checked PanOrgan against ISO/IEC 25010, ISO/IEC 12207, IEC 62368-1, and HTTPS/TLS standards, reviewed societal, ethical, and environmental impacts, verified the BDT 10,000 budget, and mapped Washington Accord EP, K, EA, and PO criteria. Chapter 6 wraps up with overall conclusions, limitations, and future work.
