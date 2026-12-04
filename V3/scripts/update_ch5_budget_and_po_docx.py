#!/usr/bin/env python3
"""Update Chapter 5 budget (Table 5.1 capped at BDT 50,000 max),
verify & fix Table 5.5 (PO-Wise Evidence Traceability Matrix),
and align Chapter 5 prose to the 8-cohort / 5-modality / 5,120-scan dataset."""

import re
from pathlib import Path
from docx import Document
from docx.shared import Pt

LOCAL_IN = Path("/tmp/thesis_ch4_out.docx")
LOCAL_OUT = Path("/tmp/thesis_ch5_out.docx")

TABLE_5_1_ROWS = [
    ["Cost Item", "Option A: Academic Development", "Option B: Scaled Pilot (<= 50k)", "Selected", "Rationale"],
    ["Compute & GPU Training (A: local M4 + free Colab/Kaggle GPUs; B: cloud GPU hours)", "BDT 0", "BDT 12,000", "A", "Free academic cloud GPUs and local workstation suffice for research training"],
    ["Software, Frameworks & Hub (A: Python, PyTorch, timm, Hugging Face; B: managed MLOps)", "BDT 0", "BDT 5,000", "A", "Open-source ecosystem carries zero licensing cost"],
    ["Dataset Curation & Storage (A: public 8-cohort archives + external SSD; B: cloud object storage)", "BDT 3,500", "BDT 15,000", "A", "Public de-identified cohorts satisfy academic benchmarking"],
    ["Inference & Integration (A: research notebook & evaluation scripts; B: containerized API service)", "BDT 0", "BDT 10,000", "A", "Research prototype does not require hospital PACS deployment"],
    ["Internet, Utilities & Documentation (A: 3.32 GB transfers, printing & binding; B: dedicated bandwidth)", "BDT 4,500", "BDT 5,000", "A", "Covers 3.32 GB WebDataset transfers and thesis printing"],
    ["Contingency & Logistics", "BDT 2,000", "BDT 3,000", "A", "Minor incidental research expenses"],
    ["Total Cost", "BDT 10,000", "BDT 50,000", "A", "Strict <= BDT 50,000 budget ceiling with cost-effective academic execution"],
]


def style_run(run, font_name="Century", size_pt=11, bold=False, italic=False):
    run.font.name = font_name
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic


def set_para(p, text, bold=False, size_pt=11):
    p.text = ""
    r = p.add_run(text)
    style_run(r, size_pt=size_pt, bold=bold)


def main():
    doc = Document(str(LOCAL_IN))

    # 1. Update Table 5.1 (doc.tables[14]) with <= BDT 50,000 cap
    t51 = doc.tables[14]
    for ri, row_vals in enumerate(TABLE_5_1_ROWS):
        is_bold = (ri == 0 or ri == len(TABLE_5_1_ROWS) - 1)
        for ci, val in enumerate(row_vals):
            cell = t51.rows[ri].cells[ci]
            cell.text = ""
            r = cell.paragraphs[0].add_run(val)
            style_run(r, size_pt=9.0, bold=is_bold)

    # 2. Verify & fix Table 5.5 (doc.tables[18] — PO-Wise Evidence Traceability Matrix)
    t55 = doc.tables[18]
    # PO10 (row 10): fix Relevant Section "5.4.2, Presentation" -> "3.1–5.5, Presentation"
    set_para(t55.rows[10].cells[4].paragraphs[0], "3.1–5.5, Presentation", size_pt=9.0)
    # PO11 (row 11): clarify BDT 10,000 / <= 50,000 budget analysis
    set_para(t55.rows[11].cells[3].paragraphs[0], "Milestones, Gantt schedule, risk matrix & <= BDT 50,000 budget", size_pt=9.0)
    # PO12 (row 12): remove stale prostatex_mri SSL reference
    set_para(t55.rows[12].cells[3].paragraphs[0], "8-cohort limitations, calibration findings & clinical validation roadmap", size_pt=9.0)

    # 3. Update Chapter 5 prose by stable substring match (safe against earlier insertions)
    prefix_replacements = {
        "Radiology departments face growing": (
            "Radiology departments face growing diagnostic backlogs while sub-specialty expertise remains concentrated in major urban referral centers. "
            "By unifying brain glioma MRI, thoracic chest radiography, renal CT screening, breast mammography and ultrasound, and brachial plexus ultrasound "
            "within a single calibrated framework, PanOrgan demonstrates how computer-aided triage can help prioritize urgent scans and reduce reporting delays. "
            "Crucially, integrating Modality-Conditional Conformal Prediction (MC2) flags uncertain scans for mandatory human review rather than issuing "
            "overconfident predictions, reinforcing patient safety as a strict research decision-support tool."
        ),
        "Consolidating four imaging modalities": (
            "Consolidating five imaging modalities into one shared sparse Mixture-of-Experts (MoE) backbone reduces redundant model training, storage, "
            "and GPU energy consumption compared with training and maintaining five separate single-organ pipelines. Freezing the ConvNeXt-Small encoder "
            "(49.45M parameters) while adapting only 13.42M LoRA, MoE, and head parameters under FP16 mixed precision further lowers compute hours and electricity usage."
        ),
        "All six cohorts in PanOrgan": (
            "All eight cohorts in PanOrgan (pulmonology_cxr, pulmonology_cxr_ext, busi, cmmd_mg, kidney_ct_abn, tcga_lgg, ultrasound_nerve, and cbis_ddsm) "
            "originate from de-identified public medical archives with no personally identifiable patient metadata stored. To uphold scientific honesty, "
            "patient-level splitting is strictly enforced (leakage_count = 0), validation and test partitions remain completely untouched (768 scans each), "
            "and noisy or unlabeled cohorts were excluded during data auditing. In addition, PanOrgan is explicitly scoped as an academic research prototype "
            "and is not cleared for autonomous clinical diagnosis."
        ),
        "PanOrgan is designed for long-term": (
            "PanOrgan is designed for long-term academic and engineering sustainability. All configuration files, training scripts, Parquet split audits, "
            "and cloud-ready notebooks are version-controlled, while the curated eight-cohort dataset (5,120 clean scans, 3.32 GB) and trained model weights "
            "are hosted publicly on Hugging Face Hub for reproducible benchmarking. Its modular OmniModalityStem and OntologyPromptEncoder design allows "
            "future researchers to onboard additional clinical cohorts or modalities without rewriting the core backbone."
        ),
        "Option A was selected for the thesis phase": (
            "Option A (BDT 10,000) was selected for the thesis phase because open-source tools and academic GPU quotas support full eight-cohort training "
            "and MC2 / MNAR verification well within the BDT 50,000 ceiling. Option B (BDT 50,000 maximum) outlines a lean scaled pilot infrastructure budget "
            "for multi-cohort validation without exceeding the BDT 50,000 project cap."
        ),
        "EP1 (Depth of Knowledge Required):": (
            "EP1 (Depth of Knowledge Required): PanOrgan synthesizes advanced knowledge across multi-scale vision backbones (frozen ConvNeXt-Small), "
            "parameter-efficient fine-tuning (LoRA), sparse Mixture-of-Experts (MoE) routing, composite segmentation losses (DiceFocalBoundaryLoss), "
            "selective non-masked MixUp, and finite-sample Conformal Prediction (MC2)."
        ),
        "EP2 (Range of Conflicting Requirements):": (
            "EP2 (Range of Conflicting Requirements): The system must balance competing constraints: sharing representations across five distinct imaging "
            "physics domains (CT, CXR, MG, MRI, US) without negative transfer, achieving exact 1:1:1:1 class balance (3,584 train / 768 val / 768 test) "
            "without leaking patients across splits, and fitting inside 8–16 GB GPU memory via frozen-backbone LoRA and FP16 AMP."
        ),
        "EP4 (Familiarity of Issues):": (
            "EP4 (Familiarity of Issues): Unifying eight heterogeneous cohorts across five radiological modalities (pulmonology_cxr, pulmonology_cxr_ext, "
            "busi, cmmd_mg, kidney_ct_abn, tcga_lgg, ultrasound_nerve, and cbis_ddsm) under strict 1:1:1:1 balance and handling small-cohort skew (46 scans in cbis_ddsm) "
            "cannot be solved by off-the-shelf single-organ pipelines."
        ),
        "EA3 (Innovation):": (
            "EA3 (Innovation): Combined prompt-conditioned sparse MoE multi-task learning with frozen-backbone LoRA adaptation, selective non-masked MixUp, "
            "MC2 conformal abstention, and MNAR truncation stress testing inside one unified framework."
        ),
        "EA5 (Familiarity & Management):": (
            "EA5 (Familiarity & Management): Managed iterative engineering phases, leakage audits, and strict budget constraints (BDT 10,000 actual spend "
            "within a BDT 50,000 maximum cap) with reproducible documentation."
        ),
        "This chapter evaluated PanOrgan against formal": (
            "This chapter evaluated PanOrgan against formal software, hardware, and communication standards (ISO/IEC 25010, ISO/IEC 12207, IEC 62368-1, and HTTPS/TLS), "
            "analyzed its societal, ethical, and environmental footprint, verified its BDT 10,000 academic budget against a BDT 50,000 maximum scaled pilot cap, "
            "and documented full traceability across Washington Accord EP, K, EA, and PO criteria. Chapter 6 concludes the thesis by summarizing overall contributions, "
            "acknowledging key limitations, and outlining future research directions."
        ),
    }

    matched = 0
    for p in doc.paragraphs:
        t = p.text.strip()
        for prefix, new_text in prefix_replacements.items():
            if t.startswith(prefix):
                set_para(p, new_text)
                matched += 1
                break
    print(f"Updated {matched}/{len(prefix_replacements)} Chapter 5 paragraphs.")
    assert matched == len(prefix_replacements), f"Only matched {matched}/{len(prefix_replacements)} paragraphs!"

    doc.save(str(LOCAL_OUT))

    # Verify
    vdoc = Document(str(LOCAL_OUT))
    all_text = "\n".join(p.text for p in vdoc.paragraphs) + "\n" + "\n".join(
        c.text for tbl in vdoc.tables for r in tbl.rows for c in r.cells
    )
    assert "[TBD]" not in all_text
    assert "BDT 100,000" not in all_text
    assert "BDT 50,000" in all_text
    forbidden = re.findall(
        r"(?:PanOrgan[- ]?(?:3\.1|3\.2|4\.[0-2])|\b(?:V3\.1|Version 3|V3|Release 3|PanOrgan 2)\b)",
        all_text,
    )
    assert len(forbidden) == 0, f"Forbidden version labels: {forbidden}"
    print("Chapter 5 verification passed! Saved to", LOCAL_OUT)


if __name__ == "__main__":
    main()
