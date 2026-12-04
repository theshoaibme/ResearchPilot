#!/usr/bin/env python3
"""Update Chapter 1 prose to match the verified 8-cohort, 5-modality (CT, CXR, MG, MRI, US),
5,120-scan (3,584 train / 768 val / 768 test, 1:1:1:1) dataset and 15-epoch frozen-backbone
LoRA/MoE training recipe, removing all stale 6-cohort / placeholder claims."""

import re
from pathlib import Path
from docx import Document
from docx.shared import Pt

LOCAL_IN = Path("/tmp/thesis_ch5_out.docx")
LOCAL_OUT = Path("/tmp/thesis_ch1_out.docx")


def set_para(p, text, bold=False, size_pt=11):
    p.text = ""
    r = p.add_run(text)
    r.font.name = "Century"
    r.font.size = Pt(size_pt)
    r.bold = bold


def main():
    doc = Document(str(LOCAL_IN))

    prefix_replacements = {
        "This chapter sets out the background, problem context": (
            "This chapter sets out the background, problem context, motivation, and specific aims of our study on PanOrgan, "
            "a unified multi-organ medical imaging system built for joint anatomical segmentation and diagnostic classification. "
            "Our work examines five core radiological modalities: Computed Tomography (CT), Chest Radiography (CXR), Mammography (MG), "
            "Magnetic Resonance Imaging (MRI), and Ultrasound (US), organized across eight clinical cohorts. Along with defining why separate "
            "single-organ models struggle in hospital workflows, this chapter introduces our patient-grouped data preparation pipeline "
            "(detailed in Section 3.2), the shared neural architecture, the calibration and abstention setup, and the layout of the remaining chapters."
        ),
        "Medical image analysis with deep learning usually starts": (
            "Medical image analysis with deep learning usually starts with a narrow question: can one network detect one disease in one type of scan? "
            "In this project, we ask a broader engineering question instead. We investigate whether a single shared neural network can process both "
            "two-dimensional planar images and three-dimensional cross-sectional slices across five distinct radiological modalities while outputting "
            "pixel-level anatomical masks and calibrated disease predictions at the same time. Throughout our experiments, we enforce strict patient-level "
            "split isolation, address severe class skew in the training data, and measure predictive uncertainty so that borderline scans can be flagged "
            "for human inspection. All models and pipelines presented in this report are developed strictly for academic research and decision-support exploration; "
            "they are not clinical diagnostic devices and require independent hospital validation before any medical use."
        ),
        "To address these concrete engineering problems, we build and study PanOrgan": (
            "To address these concrete engineering problems, we build and study PanOrgan across five imaging modalities (CT, CXR, MG, MRI, and US) "
            "and eight curated cohorts (see Dataset Summary, Section 3.2.1): Pulmonary Chest Radiography (pulmonology_cxr), Extended Thoracic Radiography "
            "(pulmonology_cxr_ext), Breast Ultrasound (busi), Chinese Mammography Database (cmmd_mg), Kidney CT Abnormality (kidney_ct_abn), "
            "Brain Lower-Grade Glioma MRI (tcga_lgg), Brachial Plexus Ultrasound (ultrasound_nerve), and Breast Mammography (cbis_ddsm). "
            "Rather than training disconnected models, PanOrgan passes every scan through a shared spatial harmonizer (OmniModalityStem), "
            "conditions internal feature maps on structured clinical text prompts (OntologyPromptEncoder), and routes features through a sparse "
            "Mixture-of-Experts (MoE) backbone into joint segmentation and classification heads (see Architecture Design, Section 3.2.3)."
        ),
        "Deep learning can help pre-screen these studies": (
            "Deep learning can help pre-screen these studies, but training a separate network for every organ and scanner type scales poorly. "
            "Maintaining eight standalone models means duplicating storage, writing separate data loaders, and re-learning basic visual primitives "
            "(edges, gradients, cavity borders, and tissue symmetry) multiple times over. Small clinical cohorts suffer most under that isolated setup. "
            "In our own repository, smaller cohorts such as cbis_ddsm (45 patients) or brachial plexus ultrasound (47 subjects) have limited patient "
            "diversity on their own. When trained inside a shared backbone alongside thousands of chest radiographs, breast ultrasound, mammography, "
            "renal CT, and brain MRI scans, however, smaller cohorts can borrow general spatial representations without starting from random weights (see Chapter 3, Section 3.2)."
        ),
        "Data quality and class skew gave us an equally strong push.": (
            "Data quality and class skew gave us an equally strong push. Public medical archives rarely arrive ready for fair machine learning experiments. "
            "While inspecting our initial 20,175 raw scans, we observed severe duplicate oversampling, empty/corrupted slices (48 removed), and noisy or "
            "unlabeled cohorts (nih_cxr14 with zero positive labels, unlabeled prostatex_mri, and tiny 15-patient tcga_kirc_ct). Replacing noisy sets with "
            "clean kidney CT (kidney_ct_abn) and mammography (cmmd_mg, cbis_ddsm) cohorts and curating 5,120 duplicate-free scans across eight cohorts under "
            "an exact 70% / 15% / 15% patient-grouped split with 1:1:1:1 class balance (3,584 train / 768 val / 768 test) resolved both skew and leakage cleanly."
        ),
        "This study centers on building, auditing, training, and testing PanOrgan": (
            "This study centers on building, auditing, training, and testing PanOrgan as a single multi-task neural framework across five radiological "
            "modalities (CT, CXR, MG, MRI, and US) and eight clinical cohorts. Throughout the project, leak-free patient partitioning, balanced multi-cohort "
            "optimization, and honest statistical reporting take priority over chasing inflated single-split scores."
        ),
        "2. Six-Cohort Dataset Curation:": (
            "2. Eight-Cohort Dataset Curation: Assemble and audit eight public clinical cohorts across five modalities (pulmonology_cxr, pulmonology_cxr_ext, "
            "busi, cmmd_mg, kidney_ct_abn, tcga_lgg, ultrasound_nerve, and cbis_ddsm) from 20,175 raw records down to 5,120 clean, duplicate-free scans, "
            "filtering out unlabeled, noisy, or near-empty slices (Chapter 3, Section 3.2.1)."
        ),
        "3. Zero-Leakage Patient Partitioning:": (
            "3. Zero-Leakage Patient Partitioning: Group all 5,120 clean scans (4,400 unique patients) strictly by patient_id into an exact 70% training (3,584), "
            "15% validation (768), and 15% held-out testing (768) split, verifying programmatically that zero patients overlap across splits (leakage_count = 0)."
        ),
        "4. Standardized Sharding and Training-Only Balancing:": (
            "4. Standardized Sharding and 1:1:1:1 Class Balancing: Convert heterogeneous raw DICOM, NIfTI, and PNG/JPG files into 19 compressed 256 × 256 .npz "
            "WebDataset .tar shards (3.32 GB) with exact 1:1:1:1 diagnostic class balance across every split (896 per class in train, 192 per class in val and test) "
            "and zero duplicated oversampled records."
        ),
        "6. Multi-Stage Curriculum Optimization:": (
            "6. Frozen-Backbone Regularized Optimization: Freeze the pretrained ConvNeXt-Small visual encoder (49.45M parameters) and optimize 13.42M trainable "
            "LoRA, sparse MoE, and dual-head parameters over 15 epochs using FP16 AMP, cosine learning-rate decay, DiceFocalBoundaryLoss, label smoothing (0.15), "
            "and selective non-masked MixUp (α = 0.3, p = 0.35)."
        ),
        "Six clinical imaging datasets covering four modalities": (
            "Eight curated clinical imaging cohorts covering five modalities (CT, CXR, MG, MRI, and US) and 4,400 unique patients (5,120 clean scans) make up "
            "the PanOrgan training and evaluation repository (full cohort composition in Table 3.2):"
        ),
        "• Brain Lower-Grade Glioma MRI (tcga_lgg):": (
            "• Pulmonary Chest Radiography (pulmonology_cxr & pulmonology_cxr_ext): Frontal chest X-rays paired with binary lung masks and four diagnostic classes "
            "across 1,430 and 1,381 patients respectively (2,811 total scans: 1,976 train, 418 val, 417 test)."
        ),
        "• Pulmonary Chest Radiography (pulmonology_cxr):": (
            "• Breast Ultrasound (busi) & Mammography (cmmd_mg, cbis_ddsm): Breast ultrasound frames with lesion masks (503 patients: 341 train, 83 val, 79 test) "
            "paired with diagnostic mammography cohorts cmmd_mg (442 patients: 310 train, 66 val, 66 test) and cbis_ddsm (45 patients: 31 train, 7 val, 8 test)."
        ),
        "• Brachial Plexus Ultrasound (ultrasound_nerve):": (
            "• Renal CT Abnormality (kidney_ct_abn): Abdominal CT slices for renal abnormality classification across 442 patients (442 scans: 310 train, 66 val, 66 test)."
        ),
        "• Renal Cell Carcinoma CT (tcga_kirc_ct):": (
            "• Brain Lower-Grade Glioma MRI (tcga_lgg): Axial FLAIR brain MRI slices paired with manual tumor segmentation masks across 110 patients "
            "(438 scans: 308 train, 64 val, 66 test)."
        ),
        "• Multi-Label Thoracic Radiography (nih_cxr14):": (
            "• Brachial Plexus Ultrasound (ultrasound_nerve): Neck B-mode ultrasound frames with expert nerve contours across 47 subjects "
            "(438 scans: 308 train, 64 val, 66 test)."
        ),
        "• Prostate MRI Self-Supervised Cohort (prostatex_mri):": (
            "• Excluded Noisy/Unlabeled Cohorts: During quality auditing, nih_cxr14 (zero positive labels), unlabeled prostatex_mri, tiny 15-patient tcga_kirc_ct, "
            "and 48 black/low-foreground slices were excluded to guarantee clean supervised calibration and conformal prediction."
        ),
        "During dataset auditing, two small breast-imaging sets": (
            "All eight retained cohorts contribute cleanly to the 1:1:1:1 four-class diagnostic taxonomy (Normal/Benign, Lesion/COVID, Opacity/Malignant, "
            "and Viral Pneumonia) while five cohorts (pulmonology_cxr, pulmonology_cxr_ext, busi, tcga_lgg, and ultrasound_nerve) provide dense pixel-level "
            "segmentation masks (628 test masks)."
        ),
        "All raw medical files were resampled to 256 × 256": (
            "All raw medical files were resampled to 256 × 256 floating-point arrays, paired with pixel/voxel spacing metadata (spacing_mm), normalized axial "
            "position (body_coord_z), modality IDs, and clinical task prompts, and written into 19 sequential .tar WebDataset shards (3.32 GB total). "
            "Splitting happened strictly at the patient_id level (70.0% train, 15.0% val, 15.0% test; 0 patient overlap) with exact 1:1:1:1 class balance "
            "(896 per class in 3,584 training rows; 192 per class in 768 validation and 768 held-out test rows) and zero duplicate IDs (see Section 3.2.2)."
        ),
        "Optimization runs in three stages using AdamW": (
            "Optimization runs for 15 epochs using AdamW (cosine decay 6e-5 to 1e-6), FP16 automatic mixed precision, weight decay (0.15), dropout (0.45), "
            "and label smoothing (0.15) with BalancedModalityBatchSampler batching. The pretrained ConvNeXt-Small encoder (49,453,152 parameters) remains frozen "
            "while 13,417,587 LoRA, sparse MoE, and dual-head parameters optimize DiceFocalBoundaryLoss and focal classification alongside selective non-masked "
            "MixUp (α = 0.3, p = 0.35). Checkpoints are saved atomically by validation composite score, peaking at Epoch 14 (val_loss = 1.7371)."
        ),
        "Model selection, learning-rate scheduling checks, temperature scaling": (
            "Model selection, temperature scaling, and conformal threshold fitting use only the 768 validation scans. Automated pre-flight checks verify "
            "patient_leakage == 0 and zero validation/test duplicates prior to every run."
        ),
        "Held-out testing on the 1,694 test scans": (
            "Held-out testing on the 768 untouched test scans reports four groups of metrics (detailed in Chapter 4, Section 4.2):"
        ),
        "First, on the dataset side, we constructed, audited, and published a leak-free six-cohort": (
            "First, on the dataset side, we constructed, audited, and published a leak-free eight-cohort WebDataset archive totaling 5,120 clean samples (3.32 GB) "
            "across 4,400 unique patients (see Chapter 3, Section 3.2). Programmatic verification confirms an exact 70% / 15% / 15% patient split (3,584 / 768 / 768) "
            "with zero cross-split patient leakage, zero duplicate records, and exact 1:1:1:1 diagnostic class balance."
        ),
        "Third, because final fine-tuning on the newly balanced six-cohort shards is scheduled": (
            "Third, full 15-epoch training and held-out evaluation on the untouched 768-scan test split yielded the following verified empirical results "
            "(detailed in Chapter 4):"
        ),
        "Chapter 1, Introduction, sets out the clinical background": (
            "Chapter 1, Introduction, sets out the clinical background of multi-modality radiological screening across CT, CXR, MG, MRI, and Ultrasound. "
            "It explains why single-organ model silos and slice-level data leakage undermine clinical trust, outlines our motivation and ten research objectives, "
            "summarizes the eight-cohort dataset and unified methodology, and lists the project deliverables."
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
    print(f"Updated {matched}/{len(prefix_replacements)} Chapter 1 paragraphs.")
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
    print("Chapter 1 verification passed! Saved to", LOCAL_OUT)


if __name__ == "__main__":
    main()
