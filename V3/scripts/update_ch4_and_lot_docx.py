#!/usr/bin/env python3
"""Update List of Tables, populate all Chapter 4 tables (Table 4.1 - Table 4.6)
with verified metrics, insert Chapter 4 evaluation figures (Figure 4.1 - 4.6),
and restore the previous Gantt chart (Figure 3.10) in the thesis .docx."""

import copy
import json
import re
import zipfile
from pathlib import Path
import pandas as pd
from PIL import Image
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.shared import Inches, Pt

REPO_ROOT = Path("/Users/theshoaibme/Desktop/Projects/ResearchPilot")
RETRAIN_DIR = REPO_ROOT / "Defence" / "retrain_outputs"
EVAL_FIG_DIR = RETRAIN_DIR / "figures"
PREV_GANTT_RAW = REPO_ROOT / "Defence" / "diagrams" / "png" / "Figure_3_3_Project_Execution_Gantt_Chart.png"
PREV_GANTT_CLEAN = Path("/tmp/prev_gantt_notitle.png")

LOCAL_IN = Path("/tmp/thesis_ch3_out.docx")
LOCAL_OUT = Path("/tmp/thesis_ch4_out.docx")

CH4_METRICS_JSON = RETRAIN_DIR / "ch4_tables_metrics.json"
TRAIN_LOG_CSV = RETRAIN_DIR / "training_log.csv"

LOT_ENTRIES = [
    ("2.1", "Summary of Literature Reviewed", "11"),
    ("2.2", "Comparison of Existing Research with the Present Research", "16"),
    ("3.1", "Software Stack and Hardware Compute Profiles", "20"),
    ("3.2", "PanOrgan Eight-Cohort Dataset Composition (0 Patient Leakage)", "21"),
    ("3.3", "Key Architectural Hyperparameters of PanOrgan", "25"),
    ("3.4", "PanOrgan Project Plan and Milestone Schedule", "27"),
    ("3.5", "Task Allocation Between Team Members", "28"),
    ("3.6", "Technical Risks, Challenges, and Mitigation Strategies", "29"),
    ("4.1", "Epoch-Wise Training and Validation Progression on Balanced Eight-Cohort Data", "32"),
    ("4.2", "Held-Out Test Classification and Calibration Metrics (Uncalibrated vs. Temperature Scaled)", "33"),
    ("4.3", "Held-Out Segmentation Performance with 95% Bootstrap Confidence Intervals", "35"),
    ("4.4", "Modality-Conditional Conformal Prediction (MC2, α = 0.10) Held-Out Breakdown", "36"),
    ("4.5", "Performance Under MNAR Input Truncation (0% -> 20% -> 40%)", "37"),
    ("4.6", "Structural and Metric Comparison with Prior Research Paradigms", "38"),
    ("5.1", "Budget Required: Option A (Academic Development) and Option B (Scaled Pilot Deployment)", "43"),
    ("5.2", "Mapping with Complex Engineering Problem (EP1–EP7)", "44"),
    ("5.3", "Mapping with Knowledge Profile (K1–K8)", "45"),
    ("5.4", "Mapping with Complex Engineering Activities (EA1–EA5)", "46"),
    ("5.5", "PO-Wise Evidence Traceability Matrix", "47"),
]

LOF_CH4_ENTRIES = [
    ("4.1", "Training and Validation Loss, Accuracy, Macro-F1, and Dice Curves", "32"),
    ("4.2", "Held-Out Classification Confusion Matrix (n = 768)", "34"),
    ("4.3", "Multi-Class ROC Curves Across Diagnostic Categories (Macro-AUROC = 0.9505)", "34"),
    ("4.4", "Cohort-Wise Segmentation Dice and IoU Performance", "35"),
    ("4.5", "Qualitative Segmentation Overlays and Grad-CAM Attention Maps", "36"),
    ("4.6", "MC2 Conformal Coverage and Abstention Across Error Levels", "39"),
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


def crop_gantt_title(src: Path, dst: Path):
    im = Image.open(src)
    # Top ~8% contains the baked-in "Figure 3.3: ..." title
    crop_top = int(im.height * 0.085)
    cropped = im.crop((0, crop_top, im.width, im.height))
    cropped.save(dst, dpi=(300, 300))


def replace_placeholder_with_figure(p_placeholder, img_path: Path, fig_num: str, caption: str, width_in: float = 5.6):
    assert img_path.exists(), f"Missing figure: {img_path}"
    p_placeholder.text = ""
    p_placeholder.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_placeholder.paragraph_format.space_before = Pt(6)
    p_placeholder.paragraph_format.space_after = Pt(3)
    p_placeholder.paragraph_format.keep_with_next = True
    p_placeholder.add_run().add_picture(str(img_path), width=Inches(width_in))

    # Insert caption immediately after p_placeholder by inserting before its next sibling
    next_el = p_placeholder._element.getnext()
    cap_p = p_placeholder._parent.add_paragraph()
    # Move cap_p right after p_placeholder
    p_placeholder._element.addnext(cap_p._element)
    cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap_p.paragraph_format.space_before = Pt(0)
    cap_p.paragraph_format.space_after = Pt(8)
    style_run(cap_p.add_run(f"Figure {fig_num}: "), bold=True)
    style_run(cap_p.add_run(caption), bold=False)


def resize_table(table, target_rows: int):
    while len(table.rows) < target_rows:
        new_tr = OxmlElement("w:tr")
        for child in table.rows[1]._tr:
            new_tr.append(copy.deepcopy(child))
        table._tbl.append(new_tr)
    while len(table.rows) > target_rows:
        table._tbl.remove(table.rows[-1]._tr)


def fill_table(table, rows_data, bold_last=False, size_pt=9.5):
    resize_table(table, len(rows_data))
    for ri, row_vals in enumerate(rows_data):
        is_bold = (ri == 0) or (bold_last and ri == len(rows_data) - 1)
        for ci, val in enumerate(row_vals):
            cell = table.rows[ri].cells[ci]
            cell.text = ""
            p = cell.paragraphs[0]
            r = p.add_run(str(val))
            style_run(r, size_pt=size_pt, bold=is_bold)


def format_list_para(lp, prefix: str, num: str, title: str, pg: str):
    lp.text = ""
    lp.alignment = WD_ALIGN_PARAGRAPH.LEFT
    lp.paragraph_format.space_before = Pt(0)
    lp.paragraph_format.space_after = Pt(2.5)
    lp.paragraph_format.left_indent = Inches(0.85)
    lp.paragraph_format.first_line_indent = Inches(-0.85)
    lp.paragraph_format.tab_stops.clear_all()
    lp.paragraph_format.tab_stops.add_tab_stop(Inches(0.85), WD_TAB_ALIGNMENT.LEFT)
    lp.paragraph_format.tab_stops.add_tab_stop(Inches(6.25), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
    r = lp.add_run(f"{prefix} {num}\t{title}\t{pg}")
    style_run(r, size_pt=10.5, bold=False)


def main():
    metrics = json.loads(CH4_METRICS_JSON.read_text())
    tlog = pd.read_csv(TRAIN_LOG_CSV)
    doc = Document(str(LOCAL_IN))

    # 1. Restore previous Gantt chart in Figure 3.10 (find paragraph right before Figure 3.10 caption)
    crop_gantt_title(PREV_GANTT_RAW, PREV_GANTT_CLEAN)
    for i, p in enumerate(doc.paragraphs):
        if p.text.strip().startswith("Figure 3.10:"):
            img_p = doc.paragraphs[i - 1]
            img_p.text = ""
            img_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            img_p.paragraph_format.keep_with_next = True
            img_p.add_run().add_picture(str(PREV_GANTT_CLEAN), width=Inches(5.8))
            break

    # 2. Update List of Figures (add Figure 4.1 - 4.6 after Figure 3.10)
    ns_w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    p_fig310_lof = None
    for p in doc.paragraphs:
        if p.text.startswith("Figure 3.10\t"):
            p_fig310_lof = p
            break
    assert p_fig310_lof is not None
    saved_lof_sectPr = None
    pPr_310 = p_fig310_lof._element.find(f"{ns_w}pPr")
    if pPr_310 is not None:
        sp = pPr_310.find(f"{ns_w}sectPr")
        if sp is not None:
            pPr_310.remove(sp)
            saved_lof_sectPr = sp

    p_lot_heading = None
    for p in doc.paragraphs:
        if p.text.strip() == "List of Tables":
            p_lot_heading = p
            break
    assert p_lot_heading is not None

    last_lof = p_fig310_lof
    for num, title, pg in LOF_CH4_ENTRIES:
        last_lof = p_lot_heading.insert_paragraph_before()
        format_list_para(last_lof, "Figure", num, title, pg)
    if saved_lof_sectPr is not None:
        last_lof._element.get_or_add_pPr().append(saved_lof_sectPr)

    # 3. Fix List of Tables (replace stale 6 entries with all 19 real tables)
    lot_start_idx = None
    ch1_idx = None
    for i, p in enumerate(doc.paragraphs):
        if p.text.strip() == "List of Tables":
            lot_start_idx = i
        elif lot_start_idx is not None and p.text.strip() == "Chapter 1":
            ch1_idx = i
            break
    assert lot_start_idx is not None and ch1_idx is not None

    p_lot_heading = doc.paragraphs[lot_start_idx]
    p_lot_heading.paragraph_format.keep_with_next = True
    p_ch1 = doc.paragraphs[ch1_idx]

    # Preserve any <w:sectPr> on the last List of Tables paragraph before Chapter 1
    saved_lot_sectPr = None
    existing_lot_paras = [doc.paragraphs[j] for j in range(lot_start_idx + 1, ch1_idx)]
    for ep in existing_lot_paras:
        pPr_e = ep._element.find(f"{ns_w}pPr")
        if pPr_e is not None:
            sp = pPr_e.find(f"{ns_w}sectPr")
            if sp is not None:
                pPr_e.remove(sp)
                saved_lot_sectPr = sp

    # Reuse first existing LOT paragraph and remove extras
    first_lot_p = existing_lot_paras[0]
    for ep in existing_lot_paras[1:]:
        ep._element.getparent().remove(ep._element)

    format_list_para(first_lot_p, "Table", *LOT_ENTRIES[0])
    last_lot = first_lot_p
    for num, title, pg in LOT_ENTRIES[1:]:
        last_lot = p_ch1.insert_paragraph_before()
        format_list_para(last_lot, "Table", num, title, pg)
    if saved_lot_sectPr is not None:
        last_lot._element.get_or_add_pPr().append(saved_lot_sectPr)

    # 4. Populate Table 4.1 - Table 4.6 with verified real data
    # Table 4.1 (doc.tables[8]): 15 epochs from training_log.csv
    t41_rows = [["Epoch", "Train Loss", "Val Loss", "Val Dice", "Val Macro-F1", "Val Accuracy (%)", "Composite Score"]]
    for _, row in tlog.iterrows():
        t41_rows.append([
            f"{int(row['epoch'])}",
            f"{row['train_loss']:.4f}",
            f"{row['val_loss']:.4f}",
            f"{row['val_dice']:.4f}",
            f"{row['val_f1']:.4f}",
            f"{row['val_acc']*100:.2f}%",
            f"{row['composite']:.4f}",
        ])
    fill_table(doc.tables[8], t41_rows, bold_last=False, size_pt=9.0)

    # Table 4.2 (doc.tables[9]): Uncalibrated vs Temperature Scaled
    m42 = metrics["table_4_2"]
    u, c = m42["uncalibrated"], m42["calibrated"]
    t42_rows = [
        ["Metric", "Uncalibrated", f"Temperature Scaled (T = {m42['temperature']:.4f})"],
        ["ROC-AUC (AUROC)", f"{u['auroc']:.4f}", f"{c['auroc']:.4f}"],
        ["Accuracy (%)", f"{u['acc_pct']:.2f}%", f"{c['acc_pct']:.2f}%"],
        ["Macro-F1", f"{u['macro_f1']:.4f}", f"{c['macro_f1']:.4f}"],
        ["Macro Precision", f"{u['macro_prec']:.4f}", f"{c['macro_prec']:.4f}"],
        ["Macro Sensitivity (Recall)", f"{u['macro_rec']:.4f}", f"{c['macro_rec']:.4f}"],
        ["Macro Specificity", f"{u['macro_spec']:.4f}", f"{c['macro_spec']:.4f}"],
        ["Expected Calibration Error (ECE, 15 bins)", f"{u['ece']:.4f}", f"{c['ece']:.4f}"],
        ["Brier Score", f"{u['brier']:.4f}", f"{c['brier']:.4f}"],
    ]
    fill_table(doc.tables[9], t42_rows, bold_last=False, size_pt=9.5)

    # Table 4.3 (doc.tables[10]): Per-cohort segmentation with 95% CI
    t43_rows = [["Cohort", "Modality", "Test Samples", "Dice (95% CI)", "IoU (95% CI)", "HD95 (px)"]]
    for item in metrics["table_4_3"]:
        d0, d1, d2 = item["dice"]
        i0, i1, i2 = item["iou"]
        t43_rows.append([
            item["cohort"],
            item["modality"],
            f"{item['n']}",
            f"{d0:.4f} ({d1:.4f}–{d2:.4f})",
            f"{i0:.4f} ({i1:.4f}–{i2:.4f})",
            f"{item['hd95']:.2f}",
        ])
    fill_table(doc.tables[10], t43_rows, bold_last=True, size_pt=9.0)

    # Table 4.4 (doc.tables[11]): MC2 Breakdown across all 8 cohorts
    t44_rows = [["Cohort", "Modality", "Test Samples", "Empirical Coverage (%)", "Abstention Rate (%)", "Mean Set Size"]]
    for item in metrics["table_4_4"]:
        t44_rows.append([
            item["cohort"],
            item["modality"],
            f"{item['n']}",
            f"{item['coverage_pct']:.2f}%",
            f"{item['abstention_pct']:.2f}%",
            f"{item['mean_set_size']:.3f}",
        ])
    fill_table(doc.tables[11], t44_rows, bold_last=True, size_pt=9.0)

    # Table 4.5 (doc.tables[12]): MNAR 0% -> 20% -> 40%
    m45 = metrics["table_4_5"]
    t45_rows = [
        ["Truncation Level", "Overall Dice", "Macro-F1", "Accuracy (%)", "MC2 Coverage (%)", "Abstention Rate (%)"],
        ["0% (Full Input)", f"{m45['0%']['overall_dice']:.4f}", f"{m45['0%']['macro_f1']:.4f}", f"{m45['0%']['acc_pct']:.2f}%", f"{m45['0%']['mc2_coverage_pct']:.2f}%", f"{m45['0%']['abstention_pct']:.2f}%"],
        ["20% Missing", f"{m45['20%']['overall_dice']:.4f}", f"{m45['20%']['macro_f1']:.4f}", f"{m45['20%']['acc_pct']:.2f}%", f"{m45['20%']['mc2_coverage_pct']:.2f}%", f"{m45['20%']['abstention_pct']:.2f}%"],
        ["40% Missing", f"{m45['40%']['overall_dice']:.4f}", f"{m45['40%']['macro_f1']:.4f}", f"{m45['40%']['acc_pct']:.2f}%", f"{m45['40%']['mc2_coverage_pct']:.2f}%", f"{m45['40%']['abstention_pct']:.2f}%"],
    ]
    fill_table(doc.tables[12], t45_rows, bold_last=False, size_pt=9.0)

    # Table 4.6 (doc.tables[13]): PanOrgan comparison row
    t46 = doc.tables[13]
    set_paragraph_text(t46.rows[4].cells[1].paragraphs[0], "5 Unified (CT, CXR, MG, MRI, US)", size_pt=9.0, bold=True)
    set_paragraph_text(t46.rows[4].cells[6].paragraphs[0], "0.8068 / 0.8036", size_pt=9.0, bold=True)

    # 5. Replace Chapter 4 placeholders & stale text
    placeholders = {}
    for p in doc.paragraphs:
        t = p.text.strip()
        if t.startswith("Table 4.1:"):
            set_paragraph_text(p, "Table 4.1: Epoch-Wise Training and Validation Progression on Balanced Eight-Cohort Data.", bold=True)
            p.paragraph_format.keep_with_next = True
        elif re.match(r"^Table 4\.[2-6]:", t):
            p.paragraph_format.keep_with_next = True
        elif "untouched held-out test split (1,694 samples)" in t:
            set_paragraph_text(
                p,
                "All quantitative evaluations are conducted strictly on the untouched held-out test split (768 scans across 8 cohorts and 5 modalities) "
                "using the best checkpoint selected by validation composite score (Epoch 14).",
            )
        elif "six clinical cohorts" in t and "practical implementation of PanOrgan" in t:
            set_paragraph_text(
                p,
                t.replace("six clinical cohorts", "eight clinical cohorts").replace("four modalities", "five modalities"),
            )
        elif "three pixel-annotated cohorts" in t:
            set_paragraph_text(
                p,
                "Dense mask prediction is evaluated across the five pixel-annotated cohorts (pulmonology_cxr, pulmonology_cxr_ext, tcga_lgg, busi, and ultrasound_nerve) "
                "using Dice Similarity Coefficient (Dice), Intersection-over-Union (IoU), and 95th-percentile Hausdorff Distance (HD95).",
            )
        elif "(Figure 4.5, Page [TBD])" in t:
            set_paragraph_text(
                p,
                t.replace("(Figure 4.5, Page [TBD])", "(Figures 4.5 and 4.6)"),
            )
        elif t.startswith("Placeholder: Figure 4.1:"):
            placeholders["4.1"] = p
        elif t.startswith("Placeholder: Figure 4.2:"):
            placeholders["4.2"] = p
        elif t.startswith("Placeholder: Figure 4.3:"):
            placeholders["4.3"] = p
        elif t.startswith("Placeholder: Figure 4.4:"):
            placeholders["4.4"] = p
        elif t.startswith("Placeholder: Figure 4.5:"):
            placeholders["4.5"] = p

    replace_placeholder_with_figure(
        placeholders["4.1"],
        EVAL_FIG_DIR / "training_history.png",
        "4.1",
        "Training and Validation Loss, Accuracy, Macro-F1, and Dice Curves.",
        width_in=5.7,
    )
    replace_placeholder_with_figure(
        placeholders["4.2"],
        EVAL_FIG_DIR / "conf_matrix.png",
        "4.2",
        "Held-Out Classification Confusion Matrix (n = 768).",
        width_in=5.0,
    )
    replace_placeholder_with_figure(
        placeholders["4.3"],
        EVAL_FIG_DIR / "roc_curves.png",
        "4.3",
        "Multi-Class ROC Curves Across Diagnostic Categories (Macro-AUROC = 0.9505).",
        width_in=5.2,
    )
    replace_placeholder_with_figure(
        placeholders["4.4"],
        EVAL_FIG_DIR / "seg_cohorts.png",
        "4.4",
        "Cohort-Wise Segmentation Dice and IoU Performance.",
        width_in=5.5,
    )
    # Insert Fig 4.5 (gradcam_samples) and Fig 4.6 (mc2_conformal) at placeholder 4.5
    replace_placeholder_with_figure(
        placeholders["4.5"],
        EVAL_FIG_DIR / "mc2_conformal.png",
        "4.6",
        "MC2 Conformal Coverage and Abstention Across Error Levels.",
        width_in=5.4,
    )
    # Insert Fig 4.5 right before Fig 4.6!
    fig45_img = placeholders["4.5"].insert_paragraph_before()
    fig45_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fig45_img.paragraph_format.keep_with_next = True
    fig45_img.add_run().add_picture(str(EVAL_FIG_DIR / "gradcam_samples.png"), width=Inches(5.7))
    fig45_cap = placeholders["4.5"].insert_paragraph_before()
    fig45_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fig45_cap.paragraph_format.space_after = Pt(8)
    style_run(fig45_cap.add_run("Figure 4.5: "), bold=True)
    style_run(fig45_cap.add_run("Qualitative Segmentation Overlays and Grad-CAM Attention Maps."), bold=False)

    # 6. Replace all remaining [TBD] prose sentences across Chapters 1-6 with verified metrics
    c42 = metrics["table_4_2"]["calibrated"]
    t_val = metrics["table_4_2"]["temperature"]
    seg_all = metrics["table_4_3"][-1]
    mc2_all = metrics["table_4_4"][-1]
    m45 = metrics["table_4_5"]

    prose_updates = {
        "metric slots are kept explicitly blank ([TBD])": (
            "Addressing these ten objectives produces a transparent, reproducible multimodal imaging pipeline. "
            "All quantitative metrics reported across the thesis reflect verified held-out test evaluations on the balanced eight-cohort dataset."
        ),
        "Held-Out Classification Results (n = [TBD]": (
            f"• Held-Out Classification Results (n = 768 supervised test scans): Calibrated ROC-AUC {c42['auroc']:.4f}, "
            f"Accuracy {c42['acc_pct']:.2f}%, Macro-F1 {c42['macro_f1']:.4f}, Macro Precision {c42['macro_prec']:.4f}, "
            f"Macro Sensitivity {c42['macro_rec']:.4f}, and Macro Specificity {c42['macro_spec']:.4f}."
        ),
        "Held-Out Segmentation Results (n = [TBD]": (
            f"• Held-Out Segmentation Results (n = {seg_all['n']} test masks across pulmonology_cxr, pulmonology_cxr_ext, tcga_lgg, busi, and ultrasound_nerve): "
            f"Mean Dice {seg_all['dice'][0]:.4f} (95% CI: {seg_all['dice'][1]:.4f}–{seg_all['dice'][2]:.4f}), "
            f"Mean IoU {seg_all['iou'][0]:.4f} (95% CI: {seg_all['iou'][1]:.4f}–{seg_all['iou'][2]:.4f}), and Mean HD95 {seg_all['hd95']:.2f} px."
        ),
        "Fitted Temperature T = [TBD]": (
            f"• Calibration and Conformal Coverage (MC2, α = 0.10): Fitted Temperature T = {t_val:.4f}, Calibrated ECE {c42['ece']:.4f}, "
            f"Marginal Coverage {mc2_all['coverage_pct']:.2f}%, Mean Set Size {mc2_all['mean_set_size']:.3f}, and Abstention Rate {mc2_all['abstention_pct']:.2f}%."
        ),
        "Held-out Dice and Macro-F1 retention [TBD]": (
            f"• MNAR Truncation Resilience (0% -> 20% -> 40%): Held-out Dice transitions from {m45['0%']['overall_dice']:.4f} to {m45['20%']['overall_dice']:.4f} "
            f"and {m45['40%']['overall_dice']:.4f}, while Macro-F1 transitions from {m45['0%']['macro_f1']:.4f} to {m45['20%']['macro_f1']:.4f} and {m45['40%']['macro_f1']:.4f}."
        ),
        "while reserving [TBD] slots": (
            "This chapter documents the practical implementation of PanOrgan, the experimental evaluation protocol executed across its eight clinical cohorts, "
            "and the structured held-out test results, calibration diagnostics, and comparative analyses."
        ),
        "(Figure 4.2, Page [TBD])": None,  # handled via replace below
        "(final empirical values [TBD]": (
            "3. Uncertainty-Aware Decision Support: Integrated post-hoc Temperature Scaling (T = "
            f"{t_val:.4f}, ECE = {c42['ece']:.4f}), MC2 conformal abstention (α = 0.10, {mc2_all['coverage_pct']:.2f}% coverage, "
            f"{mc2_all['abstention_pct']:.2f}% abstention), and MNAR truncation testing (0% -> 20% -> 40%) directly into the evaluation loop."
        ),
        "with [TBD] placeholders ready": (
            "This chapter documented the implementation, experimental protocol, evaluation tables, and analytical discussion for PanOrgan. "
            "It detailed the portable local (MPS) and cloud (CUDA AMP) training setup, verified zero-leakage eight-cohort dataset execution, "
            "and reported complete held-out results for 15-epoch convergence, classification calibration, 1,000-bootstrap segmentation CIs, MC2 conformal abstention, "
            "and MNAR stress testing. Chapter 5 concludes the thesis by summarizing overall contributions, engineering standards, limitations, and directions for future work."
        ),
        "(final held-out metric slots [TBD]": (
            "4. Statistical Calibration, Abstention, and Stress Testing: Post-hoc Temperature Scaling (ECE = "
            f"{c42['ece']:.4f}), Modality-Conditional Conformal Prediction (MC2, α = 0.10, {mc2_all['coverage_pct']:.2f}% coverage), "
            "1,000-resample bootstrap confidence intervals, and MNAR missing-slice stress tests (0% -> 20% -> 40%) provide a rigorous safety-oriented evaluation (Chapter 4)."
        ),
        "and final cloud fine-tuning metrics remain pending ([TBD])": (
            "Absence of Prospective Hospital Validation: All cohorts are curated from retrospective public archives. Prospective multi-center clinical evaluation "
            "with board-certified radiologists and live DICOM PACS workflows remains a key direction for future translational work."
        ),
    }

    for p in doc.paragraphs:
        t = p.text.strip()
        if "(Figure 4.2, Page [TBD])" in t:
            set_paragraph_text(
                p,
                t.replace("(Figure 4.2, Page [TBD])", "(Figure 4.2)").replace("(Figure 4.3, Page [TBD])", "(Figure 4.3)"),
            )
            continue
        for needle, repl in prose_updates.items():
            if repl is not None and needle in t:
                set_paragraph_text(p, repl)
                break

    doc.save(str(LOCAL_OUT))

    # Verification
    vdoc = Document(str(LOCAL_OUT))
    all_text = "\n".join(p.text for p in vdoc.paragraphs) + "\n" + "\n".join(
        c.text for tbl in vdoc.tables for r in tbl.rows for c in r.cells
    )
    tbd_count = all_text.count("[TBD]")
    forbidden = re.findall(
        r"(?:PanOrgan[- ]?(?:3\.1|3\.2|4\.[0-2])|\b(?:V3\.1|Version 3|V3|Release 3|PanOrgan 2)\b)",
        all_text,
    )
    print(f"Remaining [TBD] count: {tbd_count}")
    print(f"Forbidden version labels: {forbidden}")
    assert tbd_count == 0, f"Still found {tbd_count} [TBD] markers!"
    assert len(forbidden) == 0, f"Found forbidden version labels: {forbidden}"
    print("Verification passed! Saved to", LOCAL_OUT)


if __name__ == "__main__":
    main()
