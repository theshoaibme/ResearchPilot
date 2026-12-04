#!/usr/bin/env python3
"""Refine Chapter 4 prose for natural, professional academic flow,
remove excessive parentheticals and stray asterisks, and align all
Chapter 4 text with the verified 8-cohort, 5-modality, 5,120-scan results."""

import re
from pathlib import Path
from docx import Document
from docx.shared import Pt

LOCAL_IN = Path("/tmp/thesis_gantt_out.docx")
LOCAL_OUT = Path("/tmp/thesis_ch4_refined_out.docx")


def set_para(p, text, bold=False, size_pt=11):
    p.text = ""
    r = p.add_run(text)
    r.font.name = "Century"
    r.font.size = Pt(size_pt)
    r.bold = bold


def main():
    doc = Document(str(LOCAL_IN))

    prefix_replacements = {
        "PanOrgan was implemented in Python": (
            "PanOrgan was implemented in Python 3.10+ using PyTorch, timm for the ConvNeXt-Small visual backbone, "
            "pyarrow and pandas for Parquet manifest management, and Hugging Face Hub for portable dataset and checkpoint distribution. "
            "All experiments use a fixed random seed of 42 so that data splits, MixUp sampling, and 1,000-iteration bootstrap confidence intervals remain fully reproducible."
        ),
        "Cloud GPU Execution (CUDA):": (
            "Cloud GPU Execution (CUDA): On Google Colab and Kaggle GPUs, the pipeline enables automatic mixed precision in FP16 with a batch size of 24 "
            "and 2 gradient-accumulation steps, streaming the curated eight-cohort dataset directly from Hugging Face Hub."
        ),
        "Local Workstation (Apple M4 MPS):": (
            "Local Workstation (Apple M4 MPS): Local development, unit verification, and held-out test evaluations run on Apple Silicon unified memory "
            "with single-process data loading to ensure macOS stability."
        ),
        "Before any model optimization begins, the ingestion pipeline": (
            "Before optimization begins, the ingestion pipeline indexes all eight curated cohorts—pulmonology_cxr, pulmonology_cxr_ext, busi, cmmd_mg, "
            "kidney_ct_abn, tcga_lgg, ultrasound_nerve, and cbis_ddsm—into a unified Parquet manifest and runs an automated patient_id intersection audit. "
            "Across all 5,120 clean scans and 4,400 unique patients curated from 20,175 raw records, the audit confirms zero patient leakage across the training, validation, and test splits."
        ),
        "Deterministic 1:1 class and cohort balancing is then applied": (
            "The curated dataset follows an exact 70% / 15% / 15% patient-level split with 1:1:1:1 diagnostic class balance: 3,584 training samples "
            "(896 per class), 768 validation samples (192 per class), and 768 held-out test samples (192 per class). Every scan is standardized to 256 × 256 pixels, "
            "using 5-slice slabs for volumetric CT and MRI studies and single-frame inputs for planar CXR, mammography, and ultrasound."
        ),
        "The unified PyTorch model combines OmniModalityStem": (
            "The unified PyTorch model integrates OmniModalityStem, a frozen ConvNeXt-Small visual encoder with 49.45M fixed parameters, "
            "and 13.42M trainable parameters across Low-Rank Adaptation modules, OntologyPromptEncoder, a 4-expert sparse Mixture-of-Experts layer with top-2 routing, "
            "and dual segmentation and classification heads. Training proceeds across three coordinated design elements:"
        ),
        "1. Stage 1 Self-Supervised Pretraining:": (
            "1. Frozen Backbone & Parameter-Efficient Adaptation: Keeping the pretrained ConvNeXt-Small encoder frozen preserves transferable hierarchical features "
            "and prevents overfitting, while LoRA adapters and sparse MoE layers specialize representations for radiological screening."
        ),
        "2. Stage 2 Joint Multi-Task Supervision & Calibration:": (
            "2. Joint Multi-Task Supervision: Training runs for 15 epochs under FP16 mixed precision using AdamW with cosine learning-rate decay from 6e-5 to 1e-6, "
            "weight decay of 0.15, dropout of 0.45, and label smoothing of 0.15, combining DiceFocalBoundaryLoss segmentation supervision with focal diagnostic classification."
        ),
        "3. Balanced MixUp Fine-Tuning:": (
            "3. Selective MixUp & Checkpoint Selection: Non-masked discriminative MixUp (α = 0.3, p = 0.35) regularizes classification boundaries without blurring segmentation masks. "
            "Model selection saves the checkpoint maximizing the validation composite score of Dice and Macro-F1, peaking at Epoch 14 with a validation loss of 1.7371."
        ),
        "Although final numerical entries in Tables 4.1–4.6 await": (
            "The empirical results in Tables 4.1–4.6 highlight several key findings from our unified eight-cohort evaluation:"
        ),
        "First, strict patient_id grouping paired with": (
            "First, strict patient-level splitting paired with 1:1:1:1 class balancing eliminates the slice-level inflation common in medical benchmarks. "
            "With 3,584 balanced training scans and untouched 768-scan validation and test splits, the model converges smoothly without overfitting—achieving "
            "80.47% test accuracy, 0.8036 Macro-F1, and 0.9505 Macro-AUROC."
        ),
        "Second, joint multi-task optimization with sparse MoE": (
            "Second, joint multi-task optimization with sparse MoE routing allows shared structural learning across diverse imaging physics without forcing incompatible modalities "
            "through identical pathways. High-contrast CXR cohorts achieve 0.9528 and 0.9486 Dice, while overall segmentation reaches 0.8068 Dice and 0.7568 IoU. "
            "Restricting MixUp to non-masked classification items preserves crisp boundary predictions."
        ),
        "Third, explicit cohort limitations remain visible": (
            "Third, modality-conditional conformal calibration exposes cohort-level uncertainty transparently rather than masking it. Lower-contrast or small-sample cohorts "
            "such as ultrasound_nerve (66 test scans) and cmmd_mg (66 test scans) trigger higher MC2 abstention rates, keeping overall empirical coverage at 90.63% "
            "(24.09% abstention at α = 0.10) while maintaining strong robustness under 20% and 40% MNAR input truncation."
        ),
        "In an end-to-end research demonstration": (
            "In an end-to-end research demonstration shown in Figures 4.5 and 4.6, a user supplies a medical scan—either a 2D CXR, mammogram, or ultrasound frame, "
            "or a 5-slice CT/MRI slab—together with a clinical prompt such as \"segment and detect lower grade glioma tumor in brain FLAIR MRI.\" "
            "In a single forward pass, PanOrgan returns a 256 × 256 segmentation mask, temperature-scaled class probabilities, and an MC2 conformal prediction set "
            "that flags ambiguous cases for human review whenever the set contains more than one label."
        ),
        "The core research findings established to date": (
            "The core research findings established on the held-out test set are summarized below:"
        ),
        "1. Zero-Leakage Multi-Cohort Integration:": (
            "1. Zero-Leakage Multi-Cohort Integration: Unified 5,120 clean scans across 4,400 patients, 8 cohorts, and 5 modalities with zero patient leakage "
            "and exact 1:1:1:1 class balance across 3,584 training, 768 validation, and 768 test scans."
        ),
        "2. Cross-Modality Unified Modeling:": (
            "2. Cross-Modality Unified Modeling: Demonstrated a single OmniModalityStem, OntologyPromptEncoder, frozen ConvNeXt-Small, and 4-expert sparse MoE "
            "architecture handling CT, CXR, MG, MRI, and US jointly at 97.81 ms per scan."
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
    print(f"Refined {matched}/{len(prefix_replacements)} Chapter 4 paragraphs.")
    assert matched == len(prefix_replacements), f"Only matched {matched}/{len(prefix_replacements)}!"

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
    print("Chapter 4 verification passed! Saved to", LOCAL_OUT)


if __name__ == "__main__":
    main()
