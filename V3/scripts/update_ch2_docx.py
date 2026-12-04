#!/usr/bin/env python3
"""Update Chapter 2 prose and Table 2.2 to align with the 5-modality (CT, CXR, MG, MRI, US),
8-cohort, 5,120-scan (3,584 / 768 / 768, 1:1:1:1) dataset and frozen ConvNeXt-Small + LoRA/MoE design."""

import re
from pathlib import Path
from docx import Document
from docx.shared import Pt

LOCAL_IN = Path("/tmp/thesis_ch1_mot_out.docx")
LOCAL_OUT = Path("/tmp/thesis_ch2_out.docx")


def set_para(p, text, bold=False, size_pt=11):
    p.text = ""
    r = p.add_run(text)
    r.font.name = "Century"
    r.font.size = Pt(size_pt)
    r.bold = bold


def main():
    doc = Document(str(LOCAL_IN))

    prefix_replacements = {
        "This chapter establishes the clinical, theoretical, and algorithmic": (
            "This chapter establishes the clinical, theoretical, and algorithmic background for unified multi-organ medical image analysis, "
            "patient-grouped dataset engineering, class-imbalance mitigation, and statistical uncertainty calibration. It reviews peer-reviewed "
            "literature across neuro-oncology MRI, thoracic radiography, breast mammography and ultrasound, renal oncology CT, peripheral nerve ultrasound, "
            "multimodal biomedical foundation models, and conformal prediction, summarizes representative prior studies in comparative tables, "
            "and formalizes the eight concrete research gaps addressed by PanOrgan."
        ),
        "Modern hospital radiology relies on multiple imaging physics": (
            "Modern hospital radiology relies on multiple imaging physics principles to inspect different organs and disease processes. "
            "When a neurosurgeon evaluates a suspected lower-grade brain glioma, fluid-attenuated inversion recovery (FLAIR) Magnetic Resonance Imaging (MRI) "
            "provides the soft-tissue contrast needed to distinguish infiltrative tumor margins from surrounding white matter [1], [2], [3]. "
            "Breast screening teams combine digital Mammography (MG) and high-frequency B-mode Ultrasound (US) to evaluate microcalcifications and soft-tissue masses, "
            "while Chest Radiography (CXR) projects the thoracic cage onto a rapid, low-dose two-dimensional plane as the first-line screen for pneumonia and lung opacity [5], [6]. "
            "In abdominal oncology, clinicians evaluate renal masses using cross-sectional Computed Tomography (CT) calibrated in Hounsfield units [8], [9], "
            "whereas anesthesiologists guide regional nerve blocks at the bedside using Ultrasound (US) to locate the brachial plexus without ionizing radiation [10], [26]. "
            "Interpreting this variety of scans requires years of specialist training, and heavy daily reporting queues alongside scanner variability regularly strain clinical workflows [30]."
        ),
        "Over the past decade, deep learning has transformed": (
            "Over the past decade, deep learning has transformed automated medical image analysis from brittle, hand-crafted intensity heuristics into end-to-end "
            "representation learning [11], [30]. Convolutional neural networks (CNNs), U-shaped encoder-decoder architectures, Vision Transformers (ViTs), "
            "and Vision-Language foundation models learn hierarchical spatial and textural filters directly from pixel arrays. Freezing strong pretrained backbones "
            "alongside parameter-efficient Low-Rank Adaptation (LoRA) and Mixture-of-Experts (MoE) routing enables networks to retain generalizable visual priors "
            "without overfitting on smaller expert-annotated cohorts (detailed in Chapter 3, Section 3.2.4)."
        ),
        "To ground PanOrgan rigorously, this chapter is organized": (
            "To ground PanOrgan rigorously, this chapter is organized into four sections. Section 2.2 reviews peer-reviewed literature across the five imaging "
            "domains in our study (CT, CXR, MG, MRI, and US), multimodal foundation architectures, and uncertainty calibration, followed by a structured summary table "
            "(Table 2.1) and an evaluation of existing solution families in Section 2.2.1. Section 2.3 formalizes eight specific research gaps, compares prior systems "
            "against PanOrgan in Table 2.2, and explains how our architecture resolves each limitation. Section 2.4 summarizes the chapter and connects this foundation "
            "to the dataset engineering and system design presented in Chapter 3."
        ),
        "Automated diagnostic radiology has progressed through several": (
            "Automated diagnostic radiology has progressed through several distinct waves: classical radiomics with hand-engineered texture descriptors, "
            "task-specific CNN classifiers and U-Net segmenters, self-configuring segmentation pipelines, and large-scale multimodal foundation models. "
            "To situate PanOrgan clearly within this trajectory, the reviewed literature is grouped into complementary areas covering our five radiological modalities, "
            "universal multimodal architectures, and statistical uncertainty quantification."
        ),
        "Prostate MRI (PROSTATEX) introduces a different operational constraint.": (
            "Unlabeled or partially labeled challenge archives such as PROSTATEX [3], [4], [54] also highlight a key data-hygiene constraint: when public test partitions "
            "withhold ground-truth diagnostic labels or exhibit zero positive supervision, including them in supervised multi-class evaluation risks label noise or pseudo-label drift. "
            "Accordingly, rigorous cohort auditing is essential to separate clean, fully verified diagnostic cohorts from unlabeled or noisy archives before training."
        ),
        "Third, large vision-language and promptable foundation models": (
            "Third, large vision-language and promptable foundation models such as BiomedCLIP [17], MedSAM [18], and MedCLIP-SAM [19] demonstrate that unified encoders "
            "can span multiple organs and modalities. Yet in practice, these models either require manual bounding-box/point prompts for each slice at test time "
            "or decouple zero-shot text matching from pixel-level segmentation. They also rarely enforce duplicate-free 1:1:1:1 class balancing across patient-isolated splits "
            "or pair frozen backbones with calibrated conformal abstention."
        ),
        "5. Under-Utilization of Unlabeled Clinical Cohorts:": (
            "5. Vulnerability to Noisy & Duplicated Multi-Center Archives: Public multi-cohort repositories frequently contain empty slices, unverified labels, "
            "or oversampled duplicates that silently inflate training accuracy unless filtered by automated cohort and foreground audits prior to splitting."
        ),
        "To guarantee split integrity, all 10,994 original scans": (
            "To guarantee split integrity, 5,120 clean, duplicate-free scans across 4,400 unique patients (curated from 20,175 raw records across eight cohorts "
            "and five modalities) are partitioned strictly by patient_id (leakage_count = 0) under an exact 70% / 15% / 15% split with 1:1:1:1 class balance "
            "(3,584 training, 768 untouched validation, and 768 untouched held-out test rows). Freezing the pretrained ConvNeXt-Small encoder (49.45M parameters) "
            "while adapting 13.42M LoRA, sparse MoE, and dual-head parameters prevents overfitting. Finally, post-hoc Temperature Scaling, Modality-Conditional "
            "Conformal Prediction (MC2 at α = 0.10), and MNAR truncation stress tests (0% -> 20% -> 40%) ensure that both predictive performance and diagnostic "
            "uncertainty are rigorously quantified before any clinical claims are made."
        ),
        "This chapter established the clinical and algorithmic background": (
            "This chapter established the clinical and algorithmic background supporting unified multi-organ medical image analysis. It reviewed peer-reviewed "
            "progress and practical constraints across neuro-oncology MRI, thoracic radiography, breast mammography and ultrasound, renal CT, peripheral nerve ultrasound, "
            "multimodal biomedical foundation models, and conformal uncertainty calibration."
        ),
        "The comparative synthesis and gap analysis (Tables 2.1 and 2.2)": (
            "The comparative synthesis and gap analysis (Tables 2.1 and 2.2) demonstrated why isolated single-organ models, slice-level data leakage, "
            "unaddressed cohort skew, and uncalibrated softmax outputs limit clinical reliability. PanOrgan resolves these limitations through patient-grouped "
            "zero-leakage sharding, exact 1:1:1:1 class balancing across 70/15/15 splits, frozen-backbone LoRA and prompt-conditioned sparse MoE learning, "
            "and MC2 conformal abstention. Chapter 3 details the complete dataset engineering, architectural design, and training methodology built upon this foundation."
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
    print(f"Updated {matched}/{len(prefix_replacements)} Chapter 2 paragraphs.")
    assert matched == len(prefix_replacements), f"Only matched {matched}/{len(prefix_replacements)}!"

    # Update Table 2.2 (doc.tables[1])
    t22 = doc.tables[1]
    set_para(t22.rows[1].cells[0].paragraphs[0], "Multi-Modality (CT, CXR, MG, MRI, US)", size_pt=9.0, bold=True)
    set_para(t22.rows[1].cells[5].paragraphs[0], "Yes (5 Modalities)", size_pt=9.0, bold=True)
    set_para(t22.rows[5].cells[0].paragraphs[0], "Exact 1:1:1:1 Class Balance (Zero Duplicates)", size_pt=9.0, bold=True)
    set_para(t22.rows[5].cells[5].paragraphs[0], "Yes (3,584 / 768 / 768)", size_pt=9.0, bold=True)
    set_para(t22.rows[6].cells[0].paragraphs[0], "Frozen Backbone + LoRA/MoE Adaptation", size_pt=9.0, bold=True)
    set_para(t22.rows[6].cells[5].paragraphs[0], "Yes (49.45M + 13.42M)", size_pt=9.0, bold=True)

    doc.save(str(LOCAL_OUT))

    vdoc = Document(str(LOCAL_OUT))
    all_text = "\n".join(p.text for p in vdoc.paragraphs) + "\n" + "\n".join(
        c.text for tbl in vdoc.tables for r in tbl.rows for c in r.cells
    )
    assert "[TBD]" not in all_text
    forbidden = re.findall(
        r"(?:PanOrgan[- ]?(?:3\.1|3\.2|4\.[0-2])|\b(?:V3\.1|Version 3|V3|Release 3|PanOrgan 2)\b)",
        all_text,
    )
    assert len(forbidden) == 0, f"Forbidden version labels: {forbidden}"
    print("Chapter 2 verification passed! Saved to", LOCAL_OUT)


if __name__ == "__main__":
    main()
