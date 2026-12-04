#!/usr/bin/env python3
"""Rebuild Chapter 3 figures (Figure 3.1 - Figure 3.10 in strict order),
update Chapter 3 dataset/training text and Table 3.2 to the verified 8-cohort
5,120-scan (70/15/15, 1:1:1:1) setup, fix List of Figures formatting,
preserve Century 11pt typography, and verify zero version labels."""

import re
import zipfile
from pathlib import Path
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.shared import Inches, Pt

REPO_ROOT = Path("/Users/theshoaibme/Desktop/Projects/ResearchPilot")
DIAG_DIR = REPO_ROOT / "Defence" / "diagrams" / "png"
FIG_DIR = REPO_ROOT / "Defence" / "figures"

LOCAL_IN = Path("/tmp/thesis_ch3_in.docx")
LOCAL_OUT = Path("/tmp/thesis_ch3_out.docx")

FIG_PATHS = {
    "3.1": DIAG_DIR / "Figure_3_1_Research_Workflow.png",
    "3.2": DIAG_DIR / "Figure_3_2_Zero_Leakage_Data_Pipeline.png",
    "3.3": FIG_DIR / "count_train.png",
    "3.4": FIG_DIR / "count_test.png",
    "3.5": FIG_DIR / "data_samples.png",
    "3.6": DIAG_DIR / "Figure_3_10_PanOrgan_Pipeline_Flowchart.png",
    "3.7": DIAG_DIR / "Figure_3_3_Stem_Backbone.png",
    "3.8": DIAG_DIR / "Figure_3_4_Prompt_MoE_Routing.png",
    "3.9": DIAG_DIR / "Figure_3_6_MC2_Inference_Flowchart.png",
    "3.10": DIAG_DIR / "Figure_3_7_Project_Timeline.png",
}

LOF_ENTRIES = [
    ("3.1", "End-to-End PanOrgan Research and Training Workflow", "19"),
    ("3.2", "Zero-Leakage Patient-Grouped Data Curation and Sharding Pipeline", "21"),
    ("3.3", "Training Split Cohort and Diagnostic Class Distribution (n = 3,584)", "22"),
    ("3.4", "Held-Out Test Split Cohort and Diagnostic Class Distribution (n = 768)", "22"),
    ("3.5", "Representative Multi-Modality Scans and Ground-Truth Segmentation Overlays", "23"),
    ("3.6", "PanOrgan Dual-Branch MoE Architecture, Calibration, and Conformal Pipeline", "24"),
    ("3.7", "OmniModalityStem and Frozen ConvNeXt-Small with LoRA Backbone", "25"),
    ("3.8", "OntologyPromptEncoder and Sparse Top-2 Mixture-of-Experts (MoE) Routing", "25"),
    ("3.9", "Temperature Scaling and Modality-Conditional Conformal Prediction (MC2) Flowchart", "26"),
    ("3.10", "PanOrgan Project Execution Gantt Chart", "27"),
]

TABLE_3_2_ROWS = [
    ["Cohort", "Modality", "Specialty", "Unique Patients", "Clinical Task & Supervision (Total / Train / Val / Test)"],
    ["pulmonology_cxr", "CXR", "Pulmonology", "1,430", "Lung segmentation & 4-class screening (1,430: 977 / 227 / 226)"],
    ["pulmonology_cxr_ext", "CXR", "Pulmonology", "1,381", "External thoracic lung segmentation & 4-class screening (1,381: 999 / 191 / 191)"],
    ["busi", "US", "Oncology (Breast)", "503", "Breast lesion segmentation & diagnostic classification (503: 341 / 83 / 79)"],
    ["cmmd_mg", "MG", "Oncology (Breast)", "442", "Mammography lesion diagnostic classification (442: 310 / 66 / 66)"],
    ["kidney_ct_abn", "CT", "Nephrology Oncology", "442", "Renal abnormality CT classification (442: 310 / 66 / 66)"],
    ["tcga_lgg", "MRI", "Neuro-Oncology", "110", "Lower-grade glioma FLAIR segmentation & detection (438: 308 / 64 / 66)"],
    ["ultrasound_nerve", "US", "Anesthesiology (Neck)", "47", "Brachial plexus nerve segmentation & presence (438: 308 / 64 / 66)"],
    ["cbis_ddsm", "MG", "Oncology (Breast)", "45", "Mammography mass classification (46: 31 / 7 / 8)"],
    ["Total", "5 Modalities", "Multi-Organ", "4,400", "5,120 clean scans: 3,584 train (70%) / 768 val (15%) / 768 test (15%)"],
]


def style_run(run, font_name="Century", size_pt=11, bold=False, italic=False):
    run.font.name = font_name
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic


def set_paragraph_text(p, text, bold=False, italic=False, size_pt=11, align=None):
    p.text = ""
    if align is not None:
        p.alignment = align
    r = p.add_run(text)
    style_run(r, size_pt=size_pt, bold=bold, italic=italic)
    return r


def remove_paragraph(p):
    el = p._element
    el.getparent().remove(el)


def insert_figure_before(anchor_p, img_path: Path, fig_num: str, caption_text: str, width_in: float = 5.6, space_after_cap_pt: float = 8):
    assert img_path.exists(), f"Missing image: {img_path}"
    img_p = anchor_p.insert_paragraph_before()
    img_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    img_p.paragraph_format.space_before = Pt(6)
    img_p.paragraph_format.space_after = Pt(3)
    img_p.paragraph_format.keep_with_next = True
    img_p.add_run().add_picture(str(img_path), width=Inches(width_in))

    cap_p = anchor_p.insert_paragraph_before()
    cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap_p.paragraph_format.space_before = Pt(0)
    cap_p.paragraph_format.space_after = Pt(space_after_cap_pt)
    r_lbl = cap_p.add_run(f"Figure {fig_num}: ")
    style_run(r_lbl, bold=True)
    r_txt = cap_p.add_run(caption_text)
    style_run(r_txt, bold=False)


def replace_image_in_paragraph(p, img_path: Path, width_in: float = 5.6):
    assert img_path.exists(), f"Missing image: {img_path}"
    p.text = ""
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(img_path), width=Inches(width_in))


def append_callout(p, callout_text: str):
    if p.runs and p.runs[-1].text == "":
        target_run = p.runs[-1]
        target_run.text = " " + callout_text
    else:
        target_run = p.add_run(" " + callout_text)
    style_run(target_run, bold=False)


def update_table_3_2(table):
    # Ensure exact row count (header + 8 cohorts + Total = 10 rows; existing table has 8 rows)
    while len(table.rows) < len(TABLE_3_2_ROWS):
        new_tr = OxmlElement("w:tr")
        # Clone formatting from row 1
        template_tr = table.rows[1]._tr
        for child in template_tr:
            import copy
            new_tr.append(copy.deepcopy(child))
        table._tbl.append(new_tr)
    while len(table.rows) > len(TABLE_3_2_ROWS):
        table._tbl.remove(table.rows[-1]._tr)

    for ri, row_vals in enumerate(TABLE_3_2_ROWS):
        is_hdr_or_tot = (ri == 0 or ri == len(TABLE_3_2_ROWS) - 1)
        for ci, val in enumerate(row_vals):
            cell = table.rows[ri].cells[ci]
            cell.text = ""
            p = cell.paragraphs[0]
            r = p.add_run(val)
            style_run(r, size_pt=9.5, bold=is_hdr_or_tot)


def main():
    assert LOCAL_IN.exists(), f"Missing clean base docx: {LOCAL_IN}"
    doc = Document(str(LOCAL_IN))

    # Capture stable paragraph object references from the clean pre-edit docx
    p_lof_placeholder = doc.paragraphs[183]
    p_after_lof = doc.paragraphs[184]  # "List of Tables"

    p_337 = doc.paragraphs[337]
    p_340 = doc.paragraphs[340]
    p_344 = doc.paragraphs[344]
    p_345 = doc.paragraphs[345]
    p_347 = doc.paragraphs[347]
    p_348 = doc.paragraphs[348]
    p_350 = doc.paragraphs[350]
    p_351 = doc.paragraphs[351]

    p_369 = doc.paragraphs[369]
    p_370 = doc.paragraphs[370]
    p_371 = doc.paragraphs[371]  # Table 3.2 caption
    p_after_370 = doc.paragraphs[371]
    p_after_372 = doc.paragraphs[373]  # 3.2.2 heading (after Table 3.2)

    p_375 = doc.paragraphs[375]
    p_376 = doc.paragraphs[376]
    p_377 = doc.paragraphs[377]
    p_after_377 = doc.paragraphs[378]  # 3.2.3 heading

    p_379 = doc.paragraphs[379]  # Intro to 3.2.3 citing Figure 3.6
    p_after_379 = doc.paragraphs[380]  # Item 1 OmniModalityStem -> insert Fig 3.6 BEFORE item 1!
    p_380 = doc.paragraphs[380]
    p_381 = doc.paragraphs[381]
    p_383 = doc.paragraphs[383]
    p_384 = doc.paragraphs[384]
    p_old_fig32_img = doc.paragraphs[385]  # Old Fig 3.2 location (after item 5) -> replace with Fig 3.7 & 3.8!
    p_old_fig32_cap = doc.paragraphs[386]
    p_table_3_3_cap = doc.paragraphs[387]

    p_391 = doc.paragraphs[391]
    p_392 = doc.paragraphs[392]
    p_393 = doc.paragraphs[393]

    p_401 = doc.paragraphs[401]
    p_after_401 = doc.paragraphs[402]  # 3.3 Project Plan heading
    p_403 = doc.paragraphs[403]
    p_404 = doc.paragraphs[404]
    p_405 = doc.paragraphs[405]
    p_417 = doc.paragraphs[417]

    # --- 1. Unify Chapter 3 Dataset & Training Prose to 8-Cohort / 5-Modality / 5,120-Scan Setup ---
    set_paragraph_text(
        p_337,
        p_337.text.replace(
            "four radiological modalities (MRI, CT, CXR, and US) and six clinical cohorts",
            "five radiological modalities (CT, CXR, MG, MRI, and US) and eight clinical cohorts",
        ),
    )
    set_paragraph_text(
        p_340,
        p_340.text.replace(
            "four distinct imaging physics domains (MRI, CT, CXR, and US)",
            "five distinct imaging physics domains (CT, CXR, MG, MRI, and US)",
        ),
    )
    set_paragraph_text(
        p_344,
        "1. Multi-Cohort Ingestion and Patient-Grouped Splitting: Raw medical scans and ground-truth annotations from eight clinical cohorts "
        "(pulmonology_cxr, pulmonology_cxr_ext, busi, cmmd_mg, kidney_ct_abn, tcga_lgg, ultrasound_nerve, and cbis_ddsm) across five modalities "
        "(CT, CXR, MG, MRI, and US) are indexed from 20,175 raw scans, audited to remove noisy/empty slices, and partitioned strictly by patient_id "
        "into training, validation, and held-out test splits with zero patient overlap (leakage_count = 0).",
    )
    set_paragraph_text(
        p_345,
        "2. Clean 70/15/15 Splitting and Exact 1:1:1:1 Balancing: Severe class and duplicate skew is eliminated by curating 5,120 unique clean scans "
        "under an exact 70% / 15% / 15% partition with 1:1:1:1 diagnostic class balance across every split: 3,584 training samples (896 per class), "
        "768 validation samples (192 per class), and 768 untouched held-out test samples (192 per class).",
    )
    set_paragraph_text(
        p_347,
        "4. Frozen Pretrained Backbone Initialization: The ConvNeXt-Small visual encoder (49.45M parameters) is kept frozen to preserve transferable "
        "hierarchical representations and prevent overfitting on heterogeneous radiological cohorts, while 13.42M trainable parameters in LoRA adapters, "
        "sparse MoE layers, and dual task heads adapt to multi-organ screening.",
    )
    set_paragraph_text(
        p_348,
        "5. Joint Multi-Task Optimization with Discriminative MixUp: Using FP16 mixed precision and cosine learning-rate decay (6e-5 to 1e-6), "
        "PanOrgan jointly optimizes dense pixel segmentation (DiceFocalBoundaryLoss) and 4-class diagnostic classification with label smoothing (0.15), "
        "weight decay (0.15), dropout (0.45), and selective non-masked MixUp (α = 0.3, p = 0.35) while tracking validation loss, Dice, Macro-F1, and accuracy per epoch.",
    )

    set_paragraph_text(
        p_369,
        "PanOrgan is evaluated across eight curated clinical imaging cohorts spanning five radiological modalities (CT, CXR, MG, MRI, and US), "
        "curated from 20,175 raw records down to 5,120 clean, duplicate-free scans across 4,400 unique patients. Every record is tagged with a verified "
        "patient_id, cohort, modality, task, and split label inside a central Parquet manifest.",
    )
    set_paragraph_text(
        p_370,
        "To prevent anatomical memorization across neighboring slices, splitting is enforced strictly at the patient_id level (leakage_count = 0) "
        "with an exact 70% / 15% / 15% split and 1:1:1:1 diagnostic class balance: 3,584 training samples (896 per class), 768 validation samples "
        "(192 per class), and 768 held-out test samples (192 per class). Table 3.2 summarizes the eight cohorts, their modalities, patient counts, and clinical tasks. "
        "Figure 3.2 illustrates the zero-leakage curation and sharding pipeline, while Figures 3.3 and 3.4 show the cohort and class distributions across the training and held-out test splits.",
    )
    set_paragraph_text(p_371, "Table 3.2: PanOrgan Eight-Cohort Dataset Composition (0 Patient Leakage).", bold=True)
    update_table_3_2(doc.tables[3])

    # Fix stray asterisks in Section 3.2.2
    set_paragraph_text(
        p_375,
        "2D Planar Modalities (CXR, MG, US): Single-frame images are represented with slab_depth = 1 and normalized per-image to zero mean and unit variance after intensity clipping.",
    )
    set_paragraph_text(
        p_376,
        "3D Volumetric Modalities (MRI, CT): Contiguous axial slices are grouped into 5-slice slabs (slab_depth = 5), allowing the network to capture local through-plane anatomical continuity without incurring full 3D volumetric memory costs.",
    )
    set_paragraph_text(
        p_377,
        "During supervised fine-tuning, standard geometric and photometric augmentations (random flips, mild affine shifts, and intensity jitter) are paired with "
        "selective non-masked MixUp (α = 0.3, applied with probability p = 0.35). Applying MixUp strictly to non-masked classification items preserves crisp pixel-level "
        "mask boundaries on segmentation cohorts while regularizing classification decision boundaries. Representative preprocessed scans and ground-truth segmentation overlays are shown in Figure 3.5.",
    )

    # Fix Section 3.2.3 intro + remove stale Stage 1/2A/2B numbers -> unified 15-epoch recipe
    set_paragraph_text(
        p_379,
        "The PanOrgan model architecture (Figure 3.6) integrates five modular components into a unified PyTorch network:",
    )
    set_paragraph_text(
        p_380,
        p_380.text.replace("(CXR, US)", "(CXR, MG, US)"),
    )
    append_callout(p_381, "Figure 3.7 details the OmniModalityStem spatial alignment and frozen ConvNeXt-Small with LoRA backbone.")
    append_callout(p_383, "Figure 3.8 depicts the OntologyPromptEncoder conditioning and sparse top-2 MoE routing mechanism.")
    set_paragraph_text(
        p_384,
        "5. Dual Task Heads: A multi-scale segmentation decoder produces dense 256 x 256 pixel masks, while a pooled diagnostic classification head outputs multiclass_logits across four unified diagnostic categories.",
    )

    set_paragraph_text(
        p_391,
        "Backbone Freezing & Parameter-Efficient Adaptation: The pretrained ConvNeXt-Small encoder (49,453,152 parameters) is frozen throughout training, "
        "restricting gradient updates to 13,417,587 parameters across LoRA adapters, the 4-expert sparse MoE router, and dual segmentation/classification heads.",
    )
    set_paragraph_text(
        p_392,
        "Joint Multi-Task Optimization: Training runs for 15 epochs under FP16 automatic mixed precision with cosine learning-rate decay (6e-5 down to 1e-6), "
        "weight decay (0.15), dropout (0.45), and label smoothing (0.15), combining DiceFocalBoundaryLoss segmentation supervision with focal diagnostic classification.",
    )
    set_paragraph_text(
        p_393,
        "Regularization & Checkpoint Selection: Selective non-masked MixUp (α = 0.3, p = 0.35) prevents memorization without blurring segmentation masks, "
        "while model selection saves the checkpoint maximizing the composite validation score (0.5 · val_dice + 0.5 · val_f1), peaking at Epoch 14 (val_loss = 1.7371).",
    )

    append_callout(p_401, "The end-to-end Temperature Scaling and MC2 conformal abstention workflow is illustrated in Figure 3.9.")
    set_paragraph_text(
        p_403,
        p_403.text.replace("(Figure 3.3)", "(Figure 3.10)"),
    )
    set_paragraph_text(
        p_417,
        "This chapter detailed the complete design and methodology of PanOrgan. It specified the functional and non-functional system requirements, "
        "documented the patient-isolated eight-cohort dataset (5,120 clean scans across 4,400 unique patients, balanced 1:1:1:1 under an exact 70% / 15% / 15% split), "
        "and explained the unified OmniModalityStem, OntologyPromptEncoder, frozen ConvNeXt-Small + LoRA, sparse MoE, and dual-head architecture. It also defined the "
        "regularized 15-epoch joint training curriculum, post-hoc Temperature Scaling, MC2 conformal abstention, and MNAR stress-testing protocols, as well as the project plan, "
        "task allocation, and risk mitigations. Chapter 4 presents the concrete implementation details, training progression, and experimental results obtained using this methodology.",
    )

    # --- 2. Update & Insert All 10 Chapter 3 Figures in Strict Order (3.1 -> 3.10) ---
    # Fig 3.1 (existing slot P[350], P[351])
    replace_image_in_paragraph(p_350, FIG_PATHS["3.1"], width_in=5.5)
    p_351.text = ""
    p_351.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_351.paragraph_format.space_after = Pt(8)
    style_run(p_351.add_run("Figure 3.1: "), bold=True)
    style_run(p_351.add_run("End-to-End PanOrgan Research and Training Workflow."), bold=False)

    # Fig 3.2 (after P[370], before Table 3.2 caption)
    insert_figure_before(
        p_after_370,
        FIG_PATHS["3.2"],
        "3.2",
        "Zero-Leakage Patient-Grouped Data Curation and Sharding Pipeline.",
        width_in=5.7,
        space_after_cap_pt=10,
    )

    # Fig 3.3 & 3.4 (after Table 3.2, before 3.2.2)
    insert_figure_before(
        p_after_372,
        FIG_PATHS["3.3"],
        "3.3",
        "Training Split Cohort and Diagnostic Class Distribution (n = 3,584).",
        width_in=5.6,
        space_after_cap_pt=6,
    )
    insert_figure_before(
        p_after_372,
        FIG_PATHS["3.4"],
        "3.4",
        "Held-Out Test Split Cohort and Diagnostic Class Distribution (n = 768).",
        width_in=5.6,
        space_after_cap_pt=8,
    )

    # Fig 3.5 (after P[377], before 3.2.3)
    insert_figure_before(
        p_after_377,
        FIG_PATHS["3.5"],
        "3.5",
        "Representative Multi-Modality Scans and Ground-Truth Segmentation Overlays.",
        width_in=5.6,
        space_after_cap_pt=8,
    )

    # Fig 3.6 (MOVED to right after P[379], BEFORE items 1-5 and BEFORE Fig 3.7 & 3.8!)
    insert_figure_before(
        p_after_379,
        FIG_PATHS["3.6"],
        "3.6",
        "PanOrgan Dual-Branch MoE Architecture, Calibration, and Conformal Pipeline.",
        width_in=5.7,
        space_after_cap_pt=8,
    )

    # Old Fig 3.2 slot (after item 5) -> becomes Fig 3.7, followed by Fig 3.8, before Table 3.3!
    replace_image_in_paragraph(p_old_fig32_img, FIG_PATHS["3.7"], width_in=5.6)
    p_old_fig32_cap.text = ""
    p_old_fig32_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_old_fig32_cap.paragraph_format.space_after = Pt(6)
    style_run(p_old_fig32_cap.add_run("Figure 3.7: "), bold=True)
    style_run(p_old_fig32_cap.add_run("OmniModalityStem and Frozen ConvNeXt-Small with LoRA Backbone."), bold=False)

    insert_figure_before(
        p_table_3_3_cap,
        FIG_PATHS["3.8"],
        "3.8",
        "OntologyPromptEncoder and Sparse Top-2 Mixture-of-Experts (MoE) Routing.",
        width_in=5.6,
        space_after_cap_pt=10,
    )

    # Fig 3.9 (after P[401], before 3.3 Project Plan)
    insert_figure_before(
        p_after_401,
        FIG_PATHS["3.9"],
        "3.9",
        "Temperature Scaling and Modality-Conditional Conformal Prediction (MC2) Inference Flowchart.",
        width_in=5.6,
        space_after_cap_pt=8,
    )

    # Fig 3.10 (existing Gantt slot P[404], P[405])
    replace_image_in_paragraph(p_404, FIG_PATHS["3.10"], width_in=5.7)
    p_405.text = ""
    p_405.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_405.paragraph_format.space_after = Pt(10)
    style_run(p_405.add_run("Figure 3.10: "), bold=True)
    style_run(p_405.add_run("PanOrgan Project Execution Gantt Chart."), bold=False)

    # --- 3. Set keep_with_next on ALL Table 3.1-3.6 captions so Table 3.5 is never orphaned ---
    for p in doc.paragraphs:
        if re.match(r"^Table 3\.[1-6]:", p.text.strip()):
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.space_before = Pt(8)

    # Update Table 3.4 (index 5) and Table 3.6 (index 7) stale text
    t34_c = doc.tables[5].rows[2].cells[2]
    set_paragraph_text(t34_c.paragraphs[0], "Ingest 8 cohorts, enforce patient_id split, 1:1:1:1 balancing (5,120 scans)", size_pt=9.5)
    t34_p4 = doc.tables[5].rows[4].cells[2]
    set_paragraph_text(t34_p4.paragraphs[0], "Run 15-epoch frozen-backbone LoRA/MoE + selective MixUp training", size_pt=9.5)
    t36_r2 = doc.tables[7].rows[2].cells[2]
    set_paragraph_text(t36_r2.paragraphs[0], "Curated 5,120 unique clean scans balanced 1:1:1:1 across 4 classes (3,584 train / 768 val / 768 test)", size_pt=9.5)
    t36_r3_0 = doc.tables[7].rows[3].cells[0]
    set_paragraph_text(t36_r3_0.paragraphs[0], "Noisy or Unlabeled Public Cohorts", size_pt=9.5, bold=True)
    t36_r3_2 = doc.tables[7].rows[3].cells[2]
    set_paragraph_text(t36_r3_2.paragraphs[0], "Excluded cohorts without valid positive/diagnostic labels during curation to keep supervision clean", size_pt=9.5)

    # --- 4. Rebuild List of Figures cleanly on 1 page with dot leaders & move sectPr to last entry ---
    p_lof_heading = doc.paragraphs[181]
    p_lof_heading.paragraph_format.keep_with_next = True
    p_lof_blank = doc.paragraphs[182]
    p_lof_blank.paragraph_format.keep_with_next = True

    # Detach any <w:sectPr> from p_lof_placeholder so Figure 3.1 doesn't trigger a premature page break
    ns_w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    saved_sectPr = None
    pPr_first = p_lof_placeholder._element.find(f"{ns_w}pPr")
    if pPr_first is not None:
        sp = pPr_first.find(f"{ns_w}sectPr")
        if sp is not None:
            pPr_first.remove(sp)
            saved_sectPr = sp

    def format_lof_para(lp, num, title, pg):
        lp.text = ""
        lp.alignment = WD_ALIGN_PARAGRAPH.LEFT
        lp.paragraph_format.space_before = Pt(0)
        lp.paragraph_format.space_after = Pt(3)
        lp.paragraph_format.left_indent = Inches(0.85)
        lp.paragraph_format.first_line_indent = Inches(-0.85)
        lp.paragraph_format.tab_stops.clear_all()
        lp.paragraph_format.tab_stops.add_tab_stop(Inches(0.85), WD_TAB_ALIGNMENT.LEFT)
        lp.paragraph_format.tab_stops.add_tab_stop(Inches(6.25), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        r = lp.add_run(f"Figure {num}\t{title}\t{pg}")
        style_run(r, size_pt=10.5, bold=False)

    format_lof_para(p_lof_placeholder, *LOF_ENTRIES[0])
    last_lp = p_lof_placeholder
    for num, title, pg in LOF_ENTRIES[1:]:
        last_lp = p_after_lof.insert_paragraph_before()
        format_lof_para(last_lp, num, title, pg)

    if saved_sectPr is not None:
        last_lp._element.get_or_add_pPr().append(saved_sectPr)
    else:
        p_after_lof.paragraph_format.page_break_before = True

    doc.save(str(LOCAL_OUT))

    # --- 5. Automated Verification ---
    vdoc = Document(str(LOCAL_OUT))
    with zipfile.ZipFile(str(LOCAL_OUT)) as z:
        media_files = [n for n in z.namelist() if n.startswith("word/media/")]
    print(f"Embedded media count: {len(media_files)}")

    # Verify strict Figure 3.1 -> 3.10 order in Chapter 3 captions
    cap_nums = []
    for p in vdoc.paragraphs:
        m = re.match(r"^Figure (3\.\d+):", p.text.strip())
        if m:
            cap_nums.append(m.group(1))
    expected_order = [f"3.{i}" for i in range(1, 11)]
    print("Chapter 3 caption order:", cap_nums)
    assert cap_nums == expected_order, f"Expected {expected_order}, got {cap_nums}"

    all_text = "\n".join(p.text for p in vdoc.paragraphs)
    forbidden = re.findall(
        r"(?:PanOrgan[- ]?(?:3\.1|3\.2|4\.[0-2])|\b(?:V3\.1|Version 3|V3|Release 3|PanOrgan 2)\b)",
        all_text,
    )
    print(f"Forbidden version-label matches: {forbidden}")
    assert len(forbidden) == 0, f"Found forbidden version labels: {forbidden}"
    print("Verification passed! Saved to", LOCAL_OUT)


if __name__ == "__main__":
    main()
