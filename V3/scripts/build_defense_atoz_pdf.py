#!/opt/homebrew/bin/python3
"""Generate a comprehensive Bilingual (Bangla + English) A-to-Z Thesis & Defense
Preparation PDF Guide (Defence/PanOrgan_Thesis_Defense_AtoZ_Guide.pdf) from
verified repository metrics and thesis tables."""

import base64
import csv
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

REPO_ROOT = Path("/Users/theshoaibme/Desktop/Projects/ResearchPilot")
DEF_DIR = REPO_ROOT / "Defence"
DIAG_PNG = DEF_DIR / "diagrams" / "png"
FIG_DIR = DEF_DIR / "figures"
EVAL_FIG = DEF_DIR / "retrain_outputs" / "figures"
OUT_HTML = DEF_DIR / "PanOrgan_Thesis_Defense_AtoZ_Guide.html"
OUT_PDF = DEF_DIR / "PanOrgan_Thesis_Defense_AtoZ_Guide.pdf"


def img_b64(path: Path) -> str:
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def main():
    audit = json.loads((DEF_DIR / "data_audit_summary.json").read_text())
    report = json.loads((DEF_DIR / "retrain_outputs" / "test_evaluation_report.json").read_text())
    ch4 = json.loads((DEF_DIR / "retrain_outputs" / "ch4_tables_metrics.json").read_text())
    with open(DEF_DIR / "retrain_outputs" / "training_log.csv", newline="") as f:
        tlog = list(csv.DictReader(f))

    cls_m = report["classification"]
    seg_m = report["segmentation_overall"]
    per_cls = report["per_class_metrics"]
    c42 = ch4["table_4_2"]["calibrated"]
    u42 = ch4["table_4_2"]["uncalibrated"]
    t_val = ch4["table_4_2"]["temperature"]
    m45 = ch4["table_4_5"]

    epoch_rows_html = "\n".join(
        f"<tr class=\"{'best-row' if int(r['epoch'])==14 else ''}\">"
        f"<td>{int(r['epoch'])}{' ★' if int(r['epoch'])==14 else ''}</td>"
        f"<td>{float(r['train_loss']):.4f}</td><td>{float(r['val_loss']):.4f}</td>"
        f"<td>{float(r['val_dice']):.4f}</td><td>{float(r['val_f1']):.4f}</td>"
        f"<td>{float(r['val_acc'])*100:.2f}%</td><td>{float(r['composite']):.4f}</td></tr>"
        for r in tlog
    )

    seg_rows_html = "\n".join(
        f"<tr class=\"{'bold-row' if x['cohort']=='Overall' else ''}\">"
        f"<td><code>{x['cohort']}</code></td><td>{x['modality']}</td><td>{x['n']}</td>"
        f"<td>{x['dice'][0]:.4f} ({x['dice'][1]:.4f}–{x['dice'][2]:.4f})</td>"
        f"<td>{x['iou'][0]:.4f} ({x['iou'][1]:.4f}–{x['iou'][2]:.4f})</td>"
        f"<td>{x['hd95']:.2f} px</td></tr>"
        for x in ch4["table_4_3"]
    )

    mc2_rows_html = "\n".join(
        f"<tr class=\"{'bold-row' if x['cohort']=='Overall' else ''}\">"
        f"<td><code>{x['cohort']}</code></td><td>{x['modality']}</td><td>{x['n']}</td>"
        f"<td>{x['coverage_pct']:.2f}%</td><td>{x['abstention_pct']:.2f}%</td>"
        f"<td>{x['mean_set_size']:.3f}</td></tr>"
        for x in ch4["table_4_4"]
    )

    per_cls_rows_html = "\n".join(
        f"<tr><td><b>{k}</b></td><td>{v['specificity']*100:.2f}%</td>"
        f"<td>{v['sensitivity_recall']*100:.2f}%</td><td>{v['precision']*100:.2f}%</td></tr>"
        for k, v in per_cls.items()
    )

    html = f"""<!DOCTYPE html>
<html lang="bn">
<head>
<meta charset="utf-8">
<title>PanOrgan — A-to-Z Thesis & Defense Preparation Guide (Bangla + English)</title>
<style>
  @page {{
    size: A4;
    margin: 15mm 14mm 16mm 14mm;
    @bottom-right {{
      content: "Page " counter(page) " of " counter(pages);
      font-family: "Kohinoor Bangla", "Bangla Sangam MN", -apple-system, sans-serif;
      font-size: 8.5pt;
      color: #64748b;
    }}
    @bottom-left {{
      content: "PanOrgan FYDP Defense Guide — Md. Shoaib Khan (0242310005101484)";
      font-family: "Kohinoor Bangla", "Bangla Sangam MN", -apple-system, sans-serif;
      font-size: 8.5pt;
      color: #64748b;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Kohinoor Bangla", "Bangla Sangam MN", "Noto Sans Bengali", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    color: #0f172a;
    font-size: 9.4pt;
    line-height: 1.52;
    margin: 0;
    padding: 0;
  }}
  code {{
    font-family: "SF Mono", Menlo, Monaco, Consolas, monospace;
    background: #f1f5f9;
    padding: 1px 4px;
    border-radius: 3px;
    font-size: 8.4pt;
    color: #0f172a;
  }}
  .cover {{
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #0d9488 100%);
    color: #ffffff;
    padding: 22px 24px;
    border-radius: 10px;
    margin-bottom: 14px;
  }}
  .cover .badge {{
    display: inline-block;
    background: rgba(255,255,255,0.16);
    border: 1px solid rgba(255,255,255,0.3);
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 8pt;
    font-weight: 600;
    letter-spacing: 0.4px;
    margin-bottom: 8px;
  }}
  .cover h1 {{
    margin: 0 0 6px 0;
    font-size: 19pt;
    line-height: 1.25;
  }}
  .cover p {{
    margin: 0 0 8px 0;
    font-size: 9.8pt;
    color: #e2e8f0;
  }}
  .cover .meta-line {{
    font-size: 8.8pt;
    color: #cbd5e1;
    border-top: 1px solid rgba(255,255,255,0.2);
    padding-top: 8px;
    margin-top: 8px;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
    margin-bottom: 14px;
  }}
  .kpi {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-left: 4px solid #1d4ed8;
    border-radius: 6px;
    padding: 8px 10px;
  }}
  .kpi.teal {{ border-left-color: #0d9488; }}
  .kpi.amber {{ border-left-color: #d97706; }}
  .kpi .val {{
    font-size: 13pt;
    font-weight: 700;
    color: #0f172a;
    line-height: 1.2;
  }}
  .kpi .lbl {{
    font-size: 7.9pt;
    color: #475569;
    margin-top: 2px;
  }}
  h2 {{
    font-size: 12.5pt;
    color: #1e3a8a;
    border-bottom: 2px solid #1e3a8a;
    padding-bottom: 3px;
    margin: 14px 0 8px 0;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10.3pt;
    color: #0f766e;
    margin: 10px 0 5px 0;
    page-break-after: avoid;
  }}
  .callout {{
    background: #eff6ff;
    border: 1px solid #bfdbfe;
    border-left: 4px solid #2563eb;
    border-radius: 6px;
    padding: 9px 12px;
    margin: 8px 0 10px 0;
    page-break-inside: avoid;
  }}
  .callout.green {{
    background: #f0fdfa;
    border-color: #99f6e4;
    border-left-color: #0d9488;
  }}
  .callout.amber {{
    background: #fffbeb;
    border-color: #fde68a;
    border-left-color: #d97706;
  }}
  .callout-title {{
    font-weight: 700;
    color: #1e3a8a;
    margin-bottom: 4px;
    font-size: 9.6pt;
  }}
  .callout.green .callout-title {{ color: #0f766e; }}
  .callout.amber .callout-title {{ color: #b45309; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 7px 0 11px 0;
    font-size: 8.2pt;
    page-break-inside: avoid;
  }}
  th, td {{
    border: 1px solid #cbd5e1;
    padding: 4.5px 6px;
    text-align: left;
    vertical-align: top;
  }}
  th {{
    background: #1e3a8a;
    color: #ffffff;
    font-weight: 600;
  }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  tr.bold-row td {{ background: #e0f2fe !important; font-weight: 700; }}
  tr.best-row td {{ background: #dcfce7 !important; font-weight: 700; }}
  .fig-grid-2 {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    margin: 8px 0 10px 0;
    page-break-inside: avoid;
  }}
  .fig-box {{
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 6px;
    background: #ffffff;
    text-align: center;
    page-break-inside: avoid;
    margin-bottom: 8px;
  }}
  .fig-box img {{
    max-width: 100%;
    max-height: 245px;
    object-fit: contain;
    display: block;
    margin: 0 auto;
  }}
  .fig-box.tall img {{
    max-height: 280px;
  }}
  .fig-cap {{
    font-size: 8pt;
    color: #475569;
    margin-top: 4px;
    font-weight: 600;
  }}
  .qa-card {{
    border: 1px solid #cbd5e1;
    border-left: 4px solid #1e3a8a;
    border-radius: 6px;
    padding: 7px 10px;
    margin-bottom: 7px;
    background: #ffffff;
    page-break-inside: avoid;
  }}
  .qa-q {{
    font-weight: 700;
    color: #1e3a8a;
    margin-bottom: 3px;
    font-size: 9.2pt;
  }}
  .qa-a {{
    color: #1e293b;
    font-size: 8.9pt;
  }}
  .mod-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    margin: 8px 0;
  }}
  .mod-card {{
    border: 1px solid #cbd5e1;
    border-top: 3px solid #0d9488;
    border-radius: 6px;
    padding: 8px 10px;
    background: #f8fafc;
    page-break-inside: avoid;
  }}
  .mod-card h4 {{
    margin: 0 0 4px 0;
    font-size: 9.4pt;
    color: #0f172a;
  }}
  ul, ol {{ margin: 4px 0 8px 18px; padding: 0; }}
  li {{ margin-bottom: 3px; }}
  .page-break {{ page-break-before: always; }}
</style>
</head>
<body>

<div class="cover">
  <div class="badge">PHASE-2 THESIS DEFENSE &amp; VIVA A-TO-Z GUIDE (BANGLA + ENGLISH)</div>
  <h1>PanOrgan: একটি লিকেজ-মুক্ত মাল্টি-মোডাল মেডিকেল ইমেজিং ও কনফর্মাল আনসার্টেনটি ফ্রেমওয়ার্ক</h1>
  <p>Zero-Leakage Multi-Organ &amp; Multi-Modality Segmentation, Classification, and Modality-Conditional Conformal Prediction (MC2)</p>
  <div class="meta-line">
    <b>Presenter:</b> Md. Shoaib Khan (ID: 0242310005101484) &nbsp;|&nbsp;
    <b>Teammate:</b> Asmita Rahman (ID: 0242310005101412) &nbsp;|&nbsp;
    <b>Data:</b> 5,120 Clean Scans (4,400 Patients, 8 Cohorts, 5 Modalities)
  </div>
</div>

<div class="kpi-grid">
  <div class="kpi">
    <div class="val">5,120 / 4,400</div>
    <div class="lbl">Clean Scans / Unique Patients (Zero Leakage = 0)</div>
  </div>
  <div class="kpi teal">
    <div class="val">{cls_m['Accuracy']*100:.2f}% / {cls_m['Macro-AUROC']:.4f}</div>
    <div class="lbl">Held-Out Accuracy / Macro-AUROC (Macro-F1: {cls_m['Macro-F1']:.4f})</div>
  </div>
  <div class="kpi">
    <div class="val">{seg_m['dice']:.4f} / {seg_m['iou']:.4f}</div>
    <div class="lbl">Overall Seg Dice / IoU (HD95: {seg_m['hd95']:.2f} px)</div>
  </div>
  <div class="kpi teal">
    <div class="val">90.62% Coverage</div>
    <div class="lbl">MC2 Conformal (α=0.10, Abstention: 24.09%)</div>
  </div>
  <div class="kpi amber">
    <div class="val">49.45M + 13.42M</div>
    <div class="lbl">Frozen ConvNeXt-Small + Trainable LoRA/MoE/Heads</div>
  </div>
  <div class="kpi amber">
    <div class="val">BDT 10,000</div>
    <div class="lbl">Actual Academic Cost (Within BDT 50,000 Cap)</div>
  </div>
</div>

<div class="callout">
  <div class="callout-title">১-মিনিটের ডিফেন্স স্পিচ (1-Minute Elevator Pitch — বাংলায়)</div>
  "আসসালামু আলাইকুম। আমাদের থিসিস প্রজেক্টের নাম <b>PanOrgan</b>। বর্তমান মেডিকেল এআই সিস্টেমে বড় সমস্যা হলো—প্রতিটি অর্গান ও স্ক্যানারের জন্য আলাদা মডেল বানাতে হয়, একই রোগীর স্লাইস train ও test-এ মিশে যাওয়ায় (<b>Patient-Level Leakage</b>) ফেইক হাই অ্যাকুরেসি দেখায়, এবং মডেল ভুল করার সময়ও <b>100% confident</b> থাকে।<br>
  এই সমস্যাগুলো সমাধানে আমরা ২০,১৭৫টি র-স্ক্যান থেকে অডিট করে <b>৫,১২০টি ক্লিন, ডুপ্লিকেট-মুক্ত ও patient-isolated স্ক্যান</b> (৪,৪০০ ইউনিক রোগী, ৮টি কোহর্ট, ৫টি মডালিটি—CT, CXR, MG, MRI, US) তৈরি করেছি যেখানে <b>leakage_count = 0</b> এবং চারটি ক্লাসেই <b>1:1:1:1 ব্যালেন্স</b> আছে।<br>
  আমাদের আর্কিটেকচারে <code>OmniModalityStem</code> (2D ও 2.5D ইনপুট), <b>৪৯.৪৫ মিলিয়ন ফ্রোজেন</b> <code>ConvNeXt-Small</code> ব্যাকবোন এবং মাত্র <b>১৩.৪২ মিলিয়ন ট্রেইনেবল</b> প্যারামিটার (<code>LoRA</code>, <code>OntologyPromptEncoder</code>, 4-expert <code>Sparse MoE</code> ও Dual Heads) ব্যবহার করা হয়েছে। Held-out টেস্ট সেটে (৭৬৮টি স্ক্যান) PanOrgan <b>80.47% Accuracy</b>, <b>0.9505 Macro-AUROC</b>, <b>0.8068 Dice</b>, <b>0.0409 ECE</b> এবং <b>MC2 Conformal Prediction</b>-এ <b>90.62% Coverage</b> অর্জন করেছে।"
</div>

<h2>১. আমরা কী রিসার্চ করছি, কেন করছি এবং Research Gaps</h2>
<p>
<b>কেন এই রিসার্চ করছি?</b> ক্লিনিক্যাল ডায়াগনসিসে ডাক্তারদের একসাথে ব্রেইন MRI, চেস্ট X-ray, ব্রেস্ট ম্যামোগ্রাম/আল্ট্রাসাউন্ড এবং কিডনি CT দেখতে হয়। কিন্তু প্রচলিত ডিপ লার্নিং মডেলগুলো একেকটি নির্দিষ্ট অর্গান ও মডালিটির মধ্যে সীমাবদ্ধ (<b>Single-Organ Silos</b>)। এছাড়া বাংলাদেশের মতো রিসোর্স-লিমিটেড হাসপাতালগুলোতে প্রতিটি বিভাগের জন্য আলাদা ভারী মডেল মেইনটেইন করা ব্যয়বহুল ও অবাস্তব। পাশাপাশি, মডেলগুলো যখন অনিশ্চিত থাকে তখন থেমে যাওয়ার (Abstention) কোনো ম্যাথমেটিক্যাল গ্যারান্টি থাকে না।
</p>

<h3>৮টি প্রধান Research Gap (অন্যান্য গবেষণায় যা ছিল না)</h3>
<ul>
  <li><b>Gap 1 — Cross-Modality Fragmentation:</b> প্রতিটি অর্গান ও স্ক্যানারের জন্য আলাদা মডেল, ফলে ছোট ডেটাসেট (যেমন কিডনি CT বা নার্ভ US) বড় ডেটাসেট (CXR/MRI) থেকে শেয়ার্ড রিপ্রেজেন্টেশন পায় না।</li>
  <li><b>Gap 2 — Patient-Level Data Leakage:</b> ভলিউমেট্রিক CT/MRI-তে র‍্যান্ডম ইমেজ-লেভেল স্প্লিট করলে একই রোগীর পাশাপাশি স্লাইস train ও test-এ চলে যায়—ফলে টেস্ট স্কোর কৃত্রিমভাবে বেড়ে যায়।</li>
  <li><b>Gap 3 — Class &amp; Cohort Imbalance:</b> পাবলিক ডেটাসেট একসাথে করলে বড় কোহর্ট (CXR) গ্রেডিয়েন্ট ডমিনেট করে, আর স্প্লিটের আগে oversampling করলে test সেটে ডুপ্লিকেট লিক হয়।</li>
  <li><b>Gap 4 — Disconnected Seg &amp; Cls:</b> অধিকাংশ মডেল শুধু Segmentation (nnU-Net, MedSAM) অথবা শুধু Classification করে—একই সাথে <code>Sparse MoE</code>-এর ভেতরে Dual Head খুব কম গবেষণায় আছে।</li>
  <li><b>Gap 5 — Noisy &amp; Duplicated Archives:</b> খালি মাস্ক/স্লাইস এবং ডুপ্লিকেট ইমেজ অডিট ছাড়াই ট্রেনিংয়ে ঢুকে পড়ে।</li>
  <li><b>Gap 6 — Uncalibrated Overconfidence:</b> সাধারণ Softmax আউটপুট ভুল প্রেডিকশনেও উচ্চ কনফিডেন্স দেখায় (<code>Temperature Scaling</code> থাকে না)।</li>
  <li><b>Gap 7 — No Modality-Conditional Conformal (MC2):</b> আল্ট্রাসাউন্ডের নয়েজ আর CXR-এর ক্ল্যারিটি এক নয়—একটি গ্লোবাল থ্রেশহোল্ড দিলে নয়েজি মডালিটিতে সাইলেন্ট ফেইলিউর হয়।</li>
  <li><b>Gap 8 — Lack of MNAR Stress Testing:</b> স্ক্যানের ২০% বা ৪০% স্লাইস/চ্যানেল মিসিং হলে (<b>Missing Not At Random</b>) মডেলের পারফরম্যান্স কতটুকু টিকে থাকে তা অধিকাংশ পেপারে টেস্ট করা হয় না।</li>
</ul>

<table>
  <thead>
    <tr>
      <th>Criterion (মূল্যায়নের মাপকাঠি)</th>
      <th>Wang et al. [5]</th>
      <th>nnU-Net [13]</th>
      <th>MedSAM [18]</th>
      <th>Conformal AI [24,37]</th>
      <th>Proposed PanOrgan</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>Multi-Modality (CT, CXR, MG, MRI, US)</td><td>No (CXR only)</td><td>Separate per task</td><td>Yes</td><td>Task-specific</td><td><b>Yes (5 Modalities)</b></td></tr>
    <tr><td>Joint Segmentation + Classification</td><td>No (Cls + weak box)</td><td>No (Seg only)</td><td>No (Seg only)</td><td>No (Cls only)</td><td><b>Yes (Dual Heads)</b></td></tr>
    <tr><td>Clinical Ontology Prompt Conditioning</td><td>No</td><td>No</td><td>Box/Point prompt</td><td>No</td><td><b>Yes (OntologyPromptEncoder)</b></td></tr>
    <tr><td>Strict Zero Patient-Level Leakage</td><td>Patient-split</td><td>Dataset-dependent</td><td>Cohort-dependent</td><td>Split-dependent</td><td><b>Yes (leakage_count = 0)</b></td></tr>
    <tr><td>Exact 1:1:1:1 Class Balance (Zero Dup)</td><td>No</td><td>Loss/sampling</td><td>No</td><td>No</td><td><b>Yes (3,584 / 768 / 768)</b></td></tr>
    <tr><td>Frozen Backbone + LoRA/MoE Adaptation</td><td>No</td><td>No</td><td>No</td><td>No</td><td><b>Yes (49.45M + 13.42M)</b></td></tr>
    <tr><td>Temperature Scaling + MC2 Abstention</td><td>No</td><td>No</td><td>No</td><td>Yes</td><td><b>Yes (α = 0.10, T = 0.8372)</b></td></tr>
    <tr><td>MNAR Missingness Stress Testing</td><td>No</td><td>No</td><td>No</td><td>No</td><td><b>Yes (0% → 20% → 40%)</b></td></tr>
  </tbody>
</table>

<div class="page-break"></div>

<h2>২. Dataset Engineering &amp; Zero-Leakage Audit (ডেটাসেট ও লিকেজ-মুক্ত পাইপলাইন)</h2>
<p>
২০,১৭৫টি র-রেকর্ড (raw records) থেকে ফোরগ্রাউন্ড মাস্ক ভ্যালিডেশন, ডুপ্লিকেট রিমুভাল এবং ব্যালেন্সড কোহর্ট স্যাম্পলিংয়ের পর চূড়ান্ত ডেটাসেটে <b>৫,১২০টি ক্লিন স্ক্যান</b> (৪,৪০০টি ইউনিক <code>patient_id</code>, মোট সাইজ <b>৩.৩২ GB</b> Parquet শর্ডস) রাখা হয়েছে। স্প্লিটিং সম্পূর্ণভাবে <code>patient_id</code> গ্রুপ করে করা হয়েছে যেন একই রোগীর কোনো স্ক্যান কখনো Train, Validation ও Test-এ শেয়ার না হয় (<code>leakage_count = 0</code>)।
</p>

<table>
  <thead>
    <tr>
      <th>Split</th>
      <th>Total Scans</th>
      <th>Per Class (4 Classes, 1:1:1:1)</th>
      <th>Ratio</th>
      <th>8 Cohorts &amp; 5 Modalities Covered</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><b>Train</b></td><td>3,584</td><td>896 × 4</td><td>70%</td><td rowspan="3"><code>pulmonology_cxr</code> (CXR), <code>pulmonology_cxr_ext</code> (CXR), <code>busi</code> (US), <code>cmmd_mg</code> (MG), <code>kidney_ct_abn</code> (CT), <code>tcga_lgg</code> (MRI), <code>ultrasound_nerve</code> (US), <code>cbis_ddsm</code> (MG)</td></tr>
    <tr><td><b>Validation</b></td><td>768</td><td>192 × 4</td><td>15%</td></tr>
    <tr><td><b>Test (Held-Out)</b></td><td>768</td><td>192 × 4</td><td>15%</td></tr>
    <tr class="bold-row"><td><b>Total Clean</b></td><td><b>5,120</b></td><td><b>1,280 × 4</b></td><td><b>100%</b></td><td><b>4 Diagnostic Classes:</b> Normal/Benign, Lesion/COVID, Opacity/Malignancy, Viral Pneumonia</td></tr>
  </tbody>
</table>

<div class="fig-box">
  <img src="{img_b64(DIAG_PNG / 'Figure_3_2_Zero_Leakage_Data_Pipeline.png')}" alt="Zero Leakage Data Pipeline">
  <div class="fig-cap">Figure 3.2: Zero-Leakage Data Curation Pipeline (20,175 Raw → 5,120 Clean Scans, 0 Patient Overlap)</div>
</div>

<div class="fig-grid-2">
  <div class="fig-box">
    <img src="{img_b64(FIG_DIR / 'count_train.png')}" alt="Train Distribution">
    <div class="fig-cap">Train Split Distribution (n = 3,584, Balanced 1:1:1:1)</div>
  </div>
  <div class="fig-box">
    <img src="{img_b64(FIG_DIR / 'count_test.png')}" alt="Test Distribution">
    <div class="fig-cap">Held-Out Test Split Distribution (n = 768, Balanced 1:1:1:1)</div>
  </div>
</div>

<div class="fig-box">
  <img src="{img_b64(FIG_DIR / 'data_samples.png')}" alt="Sample Scans">
  <div class="fig-cap">Representative Multi-Modality Samples Across CT, CXR, MG, MRI, and US (256 × 256)</div>
</div>

<div class="page-break"></div>

<h2>৩. Models &amp; Architecture Deep Dive (প্রতিটি মডেল ও মডিউল কী এবং কী কাজ করে)</h2>
<p>
ইন্টারভিউ/ভাইভা বোর্ডে সবচেয়ে গুরুত্বপূর্ণ প্রশ্ন হলো—<b>"তোমাদের আর্কিটেকচারে কোন কোন মডেল/মডিউল আছে এবং প্রতিটি কী কাজ করে?"</b> নিচে প্রতিটি মডিউলের কাজ পরিষ্কারভাবে দেওয়া হলো:
</p>

<div class="mod-grid">
  <div class="mod-card">
    <h4>1. <code>OmniModalityStem</code> (2D + 2.5D ইনপুট অ্যালাইনমেন্ট)</h4>
    <p><b>কাজ:</b> CXR, MG, US হলো 2D ইমেজ (<code>slab=1</code>), আর CT ও MRI হলো ভলিউমেট্রিক স্ল্যাব (<code>slab=5</code>)। এই স্টেমটি ২-ডি ও ২.৫-ডি ইনপুটকে একই <code>256×256</code> স্প্যাশিয়াল ফিচার টেন্সরে রূপান্তর করে এবং সাথে <b>10-D ক্লিনিক্যাল মেটাডেটা</b> (Modality, Organ, Slab info) যোগ করে ব্যাকবোনের উপযোগী করে।</p>
  </div>
  <div class="mod-card">
    <h4>2. Frozen <code>ConvNeXt-Small</code> Backbone (49.45M প্যারামিটার)</h4>
    <p><b>কাজ:</b> এটি আমাদের মূল ভিশন ফিচার এক্সট্র্যাক্টর। ইমেজনেটে প্রি-ট্রেইনড <b>49,453,152</b> প্যারামিটার সম্পূর্ণ <b>Frozen</b> রাখা হয়েছে যাতে সীমিত মেডিকেল ডেটায় (৩,৫৮৪ ট্রেন স্ক্যান) ওভারফিটিং বা Catastrophic Forgetting না হয় এবং জেনেরিক এজ/টেক্সচার ফিল্টার অটুট থাকে।</p>
  </div>
  <div class="mod-card">
    <h4>3. <code>LoRA</code> Adapters (rank=8, alpha=16)</h4>
    <p><b>কাজ:</b> ফ্রোজেন ConvNeXt-এর ভেতরে হালকা Low-Rank Adaptation ম্যাট্রিক্স বসিয়ে ডোমেইন অ্যাডাপ্টেশন করা হয়েছে। পুরো ব্যাকবোন আনফ্রিজ না করেও মেডিকেল ইমেজের সূক্ষ্ম প্যাটার্ন শেখা যায়।</p>
  </div>
  <div class="mod-card">
    <h4>4. <code>OntologyPromptEncoder</code> (512-D প্রম্পট এনকোডার)</h4>
    <p><b>কাজ:</b> স্ক্যানের ক্লিনিক্যাল কনটেক্সট (কোন অর্গান, কোন মডালিটি, কী টাস্ক) একটি 512-ডাইমেনশনাল প্রম্পট এম্বেডিংয়ে রূপান্তর করে, যা Sparse MoE গেটিং নেটওয়ার্ককে গাইড করে।</p>
  </div>
  <div class="mod-card">
    <h4>5. 4-Expert <code>Sparse MoE</code> (Top-2 Routing)</h4>
    <p><b>কাজ:</b> সব মডালিটিকে জোর করে একটি পথে না পাঠিয়ে ৪টি বিশেষজ্ঞ (Expert) নেটওয়ার্ক রাখা হয়েছে। গেটিং নেটওয়ার্ক প্রতিটি স্ক্যানের জন্য সবচেয়ে উপযুক্ত <b>Top-2 Experts</b> বেছে নেয়—ফলে নয়েজি US ও ক্লিন CXR একে অপরের গ্রেডিয়েন্ট নষ্ট করে না।</p>
  </div>
  <div class="mod-card">
    <h4>6. Dual Task Heads + <code>DiceFocalBoundaryLoss</code></h4>
    <p><b>কাজ:</b> একই ফিচার থেকে দুটি হেড কাজ করে—(ক) <b>Segmentation Decoder</b> (পিক্সেল-লেভেল অর্গান/লেশন মাস্ক তৈরি করে) এবং (খ) <b>4-Class Classifier</b>। ট্রেনিংয়ে <code>Dice + Focal + Boundary Loss</code> ব্যবহার করা হয়েছে যাতে মাস্কের বর্ডার শার্প থাকে।</p>
  </div>
  <div class="mod-card">
    <h4>7. Selective Non-Masked <code>MixUp</code> (α=0.3, p=0.35)</h4>
    <p><b>কাজ:</b> ক্লাসিফিকেশন রেগুলারাইজেশনের জন্য MixUp শুধু ক্লাসিফিকেশন লসে প্রয়োগ করা হয়েছে—সেগমেন্টেশন মাস্কগুলোতে MixUp করা হয়নি, ফলে অর্গানের বাউন্ডারি ব্লার হয়ে যায়নি।</p>
  </div>
  <div class="mod-card">
    <h4>8. <code>TemperatureScaler</code> + <code>MC2</code> + <code>MNAR</code></h4>
    <p><b>কাজ:</b> Validation লজিট থেকে <code>T = 0.8372</code> শিখে Softmax ক্যালিব্রেট করে (ECE <code>0.0419 → 0.0409</code>)। এরপর <b>MC2</b> (<code>α = 0.10</code>) প্রতি মডালিটির জন্য আলাদা কনফর্মাল কোয়ান্টাইল তৈরি করে—মডেল কনফিডেন্ট না হলে একাধিক ক্লাস সেট (Abstention) দেয়। <b>MNAR</b> ০%, ২০%, ৪০% স্লাইস জিরো করে রোবাস্টনেস টেস্ট করে।</p>
  </div>
</div>

<div class="callout green">
  <div class="callout-title">ট্রেনিং হাইপারপ্যারামিটার সামারি (Reproducible Setup, Seed = 42)</div>
  Total Parameters: <b>62,870,739</b> (Frozen: <b>49,453,152</b> | Trainable: <b>13,417,587</b>, অর্থাৎ মাত্র ২১.৩%) &nbsp;|&nbsp;
  Epochs: <b>15</b> (Best Checkpoint: <b>Epoch 14</b>) &nbsp;|&nbsp; Precision: <b>FP16</b> &nbsp;|&nbsp;
  Batch Size: <b>24</b> (Grad Accum: <b>2</b>) &nbsp;|&nbsp; Optimizer: <b>AdamW</b> (LR: <code>6e-5 → 1e-6</code> Cosine, Weight Decay: <code>0.15</code>, Dropout: <code>0.45</code>, Label Smoothing: <code>0.15</code>).
</div>

<div class="fig-box">
  <img src="{img_b64(DIAG_PNG / 'Figure_3_10_PanOrgan_Pipeline_Flowchart.png')}" alt="PanOrgan Pipeline">
  <div class="fig-cap">Figure 3.10: End-to-End PanOrgan System Pipeline Flowchart</div>
</div>

<div class="fig-grid-2">
  <div class="fig-box">
    <img src="{img_b64(DIAG_PNG / 'Figure_3_3_Stem_Backbone.png')}" alt="Stem and Backbone">
    <div class="fig-cap">Figure 3.3: OmniModalityStem + Frozen ConvNeXt-Small + LoRA</div>
  </div>
  <div class="fig-box">
    <img src="{img_b64(DIAG_PNG / 'Figure_3_4_Prompt_MoE_Routing.png')}" alt="Prompt and MoE">
    <div class="fig-cap">Figure 3.4: OntologyPromptEncoder &amp; 4-Expert Top-2 Sparse MoE</div>
  </div>
</div>

<div class="fig-box">
  <img src="{img_b64(DIAG_PNG / 'Figure_3_6_MC2_Inference_Flowchart.png')}" alt="MC2 Flowchart">
  <div class="fig-cap">Figure 3.6: Temperature Scaling &amp; MC2 Conformal Abstention Decision Flow (α = 0.10)</div>
</div>

<div class="page-break"></div>

<h2>৪. Verified Experimental Results &amp; Metrics (সকল ফলাফল ও অ্যাকুরেসি)</h2>
<p>সবগুলো টেস্ট মেট্রিক্স সম্পূর্ণ আনটাচড <b>৭৬৮টি Held-Out টেস্ট স্ক্যান</b> (৮ কোহর্ট, ৫ মডালিটি) থেকে <b>Epoch 14</b> চেকপয়েন্ট দিয়ে মাপা হয়েছে। ইনফারেন্স ল্যাটেন্সি মাত্র <b>97.81 ms/scan</b>।</p>

<h3>৪.১ ট্রেনিং কনভার্জেন্স (Table 4.1: 15-Epoch Progression)</h3>
<table>
  <thead>
    <tr><th>Epoch</th><th>Train Loss</th><th>Val Loss</th><th>Val Dice</th><th>Val Macro-F1</th><th>Val Accuracy</th><th>Composite Score</th></tr>
  </thead>
  <tbody>
    {epoch_rows_html}
  </tbody>
</table>

<h3>৪.২ ক্লাসিফিকেশন ও ক্যালিব্রেশন (Table 4.2 + Per-Class Metrics)</h3>
<div class="fig-grid-2">
  <div>
    <table>
      <thead>
        <tr><th>Metric</th><th>Uncalibrated</th><th>Calibrated (T = {t_val:.4f})</th></tr>
      </thead>
      <tbody>
        <tr><td>ROC-AUC (Macro-AUROC)</td><td>{u42['auroc']:.4f}</td><td><b>{c42['auroc']:.4f}</b></td></tr>
        <tr><td>Accuracy (%)</td><td>{u42['acc_pct']:.2f}%</td><td><b>{c42['acc_pct']:.2f}%</b></td></tr>
        <tr><td>Macro-F1</td><td>{u42['macro_f1']:.4f}</td><td><b>{c42['macro_f1']:.4f}</b></td></tr>
        <tr><td>Macro Precision</td><td>{u42['macro_prec']:.4f}</td><td><b>{c42['macro_prec']:.4f}</b></td></tr>
        <tr><td>Macro Sensitivity (Recall)</td><td>{u42['macro_rec']:.4f}</td><td><b>{c42['macro_rec']:.4f}</b></td></tr>
        <tr><td>Macro Specificity</td><td>{u42['macro_spec']:.4f}</td><td><b>{c42['macro_spec']:.4f}</b></td></tr>
        <tr class="best-row"><td>ECE (15 bins)</td><td>{u42['ece']:.4f}</td><td><b>{c42['ece']:.4f} (Improved)</b></td></tr>
        <tr><td>Brier Score</td><td>{u42['brier']:.4f}</td><td>{c42['brier']:.4f}</td></tr>
      </tbody>
    </table>
  </div>
  <div>
    <table>
      <thead>
        <tr><th>Diagnostic Class (n = 192 each)</th><th>Specificity</th><th>Sensitivity</th><th>Precision</th></tr>
      </thead>
      <tbody>
        {per_cls_rows_html}
      </tbody>
    </table>
    <div class="callout green" style="margin-top:4px; padding:7px 10px;">
      <b>গুরুত্বপূর্ণ পর্যবেক্ষণ:</b> <b>Viral Pneumonia</b>-তে Sensitivity <b>99.48%</b> এবং Specificity <b>99.31%</b>; <b>Opacity/Malignancy</b>-তে Sensitivity <b>90.62%</b>।
    </div>
  </div>
</div>

<div class="fig-grid-2">
  <div class="fig-box">
    <img src="{img_b64(EVAL_FIG / 'training_history.png')}" alt="Training History">
    <div class="fig-cap">Figure 4.1: 15-Epoch Training &amp; Validation Convergence</div>
  </div>
  <div class="fig-box">
    <img src="{img_b64(EVAL_FIG / 'conf_matrix.png')}" alt="Confusion Matrix">
    <div class="fig-cap">Figure 4.2: Held-Out Classification Confusion Matrix (n = 768)</div>
  </div>
</div>

<div class="fig-grid-2">
  <div class="fig-box">
    <img src="{img_b64(EVAL_FIG / 'roc_curves.png')}" alt="ROC Curves">
    <div class="fig-cap">Figure 4.3: Multi-Class ROC Curves (Macro-AUROC = 0.9505)</div>
  </div>
  <div class="fig-box">
    <img src="{img_b64(EVAL_FIG / 'seg_cohorts.png')}" alt="Segmentation by Cohort">
    <div class="fig-cap">Figure 4.4: Cohort-Wise Segmentation Dice &amp; IoU (n = 628)</div>
  </div>
</div>

<div class="page-break"></div>

<h3>৪.৩ সেগমেন্টেশন, MC2 কনফর্মাল ও MNAR স্ট্রেস টেস্ট (Tables 4.3, 4.4, 4.5)</h3>
<table>
  <thead>
    <tr><th>Cohort</th><th>Modality</th><th>Test (n)</th><th>Dice (95% Bootstrap CI)</th><th>IoU (95% Bootstrap CI)</th><th>HD95</th></tr>
  </thead>
  <tbody>
    {seg_rows_html}
  </tbody>
</table>

<div class="fig-grid-2">
  <div>
    <table>
      <thead>
        <tr><th>Cohort</th><th>Mod</th><th>n</th><th>Coverage</th><th>Abstention</th><th>Mean Set</th></tr>
      </thead>
      <tbody>
        {mc2_rows_html}
      </tbody>
    </table>
  </div>
  <div>
    <table>
      <thead>
        <tr><th>MNAR Level</th><th>Dice</th><th>Macro-F1</th><th>Acc</th><th>MC2 Cov</th><th>Abst</th></tr>
      </thead>
      <tbody>
        <tr><td><b>0% (Full)</b></td><td>{m45['0%']['overall_dice']:.4f}</td><td>{m45['0%']['macro_f1']:.4f}</td><td>{m45['0%']['acc_pct']:.2f}%</td><td>{m45['0%']['mc2_coverage_pct']:.2f}%</td><td>{m45['0%']['abstention_pct']:.2f}%</td></tr>
        <tr><td><b>20% Missing</b></td><td>{m45['20%']['overall_dice']:.4f}</td><td>{m45['20%']['macro_f1']:.4f}</td><td>{m45['20%']['acc_pct']:.2f}%</td><td>{m45['20%']['mc2_coverage_pct']:.2f}%</td><td>{m45['20%']['abstention_pct']:.2f}%</td></tr>
        <tr><td><b>40% Missing</b></td><td>{m45['40%']['overall_dice']:.4f}</td><td>{m45['40%']['macro_f1']:.4f}</td><td>{m45['40%']['acc_pct']:.2f}%</td><td>{m45['40%']['mc2_coverage_pct']:.2f}%</td><td>{m45['40%']['abstention_pct']:.2f}%</td></tr>
      </tbody>
    </table>
    <div class="callout amber" style="margin-top:4px; padding:7px 10px;">
      <b>MC2 ও MNAR মূল কথা:</b> α=0.10-এ টার্গেট ছিল ৯০% কভারেজ, আমরা পেয়েছি <b>90.62%</b>! নয়েজি <code>cmmd_mg</code> (83.33%) ও <code>ultrasound_nerve</code> (80.30%) বেশি Abstain করে ভুল ডায়াগনসিস আটকায়। ৪০% স্লাইস হারালেও Accuracy মাত্র ৫.৭৩% কমে ৭৪.৭৪% থাকে!
    </div>
  </div>
</div>

<div class="fig-grid-2">
  <div class="fig-box">
    <img src="{img_b64(EVAL_FIG / 'mc2_conformal.png')}" alt="MC2 Conformal">
    <div class="fig-cap">Figure 4.5: MC2 Conformal Coverage vs Abstention Across α (0.05, 0.10, 0.15)</div>
  </div>
  <div class="fig-box">
    <img src="{img_b64(EVAL_FIG / 'gradcam_samples.png')}" alt="GradCAM Samples">
    <div class="fig-cap">Figure 4.6: Grad-CAM Saliency &amp; Segmentation Qualitative Inspection</div>
  </div>
</div>

<div class="page-break"></div>

<h2>৫. Md. Shoaib Khan-এর A-to-Z অবদান, বাজেট ও স্ট্যান্ডার্ডস</h2>
<p>থিসিস রিপোর্টের <b>Table 3.5</b> অনুযায়ী প্রজেক্টের কোড, আর্কিটেকচার, ডেটা পাইপলাইন এবং ক্যালিব্রেশন ইঞ্জিনিয়ারিংয়ের মূল দায়িত্ব পালন করেছেন <b>Md. Shoaib Khan</b>:</p>

<table>
  <thead>
    <tr><th>Student</th><th>Primary Responsibility</th><th>Exact Verified Contributions (Table 3.5)</th><th>Thesis Evidence</th></tr>
  </thead>
  <tbody>
    <tr class="best-row">
      <td><b>Md. Shoaib Khan</b><br><code>0242310005101484</code></td>
      <td><b>Architecture, Data Pipeline &amp; Calibration</b></td>
      <td>
        • <code>OmniModalityStem</code> (2D slab=1 + 2.5D slab=5 + 10-D metadata) ডিজাইন ও ইমপ্লিমেন্টেশন<br>
        • <code>OntologyPromptEncoder</code> (512-D) এবং 4-Expert <code>Sparse MoE</code> (top-2 routing) তৈরি<br>
        • <code>DiceFocalBoundaryLoss</code> ও Dual-Head আর্কিটেকচার ইমপ্লিমেন্টেশন<br>
        • <code>patient_id</code> ভিত্তিক <b>Zero-Leakage Parquet Sharding</b> (20,175 → 5,120, <code>leakage_count=0</code>, <code>1:1:1:1</code>)<br>
        • <b>MC2 Conformal Calibration</b> (α=0.10) এবং <b>MNAR Missingness Stress Tests</b> (0%→20%→40%)
      </td>
      <td>Chapters 3–4</td>
    </tr>
    <tr>
      <td><b>Asmita Rahman</b><br><code>0242310005101412</code></td>
      <td>Cloud Execution, Training &amp; Analysis</td>
      <td>Kaggle/Colab GPU ফাইন-টিউনিং রান পরিচালনা, MixUp ও Temperature Scaling ইভ্যালুয়েশন, লিটারেচার সিন্থেসিস ও কোহর্ট অ্যানালাইসিস</td>
      <td>Chapters 2–4</td>
    </tr>
    <tr>
      <td><b>Both Members</b></td>
      <td>Documentation, Standards &amp; Defense</td>
      <td>Chapters 1–6 সহ-রচনা, ৫৫টি IEEE রেফারেন্স যাচাই, Washington Accord EP/K/EA/PO ম্যাট্রিক্স এবং ডিফেন্স প্রেজেন্টেশন প্রস্তুতি</td>
      <td>Chapters 1–6</td>
    </tr>
  </tbody>
</table>

<div class="callout">
  <div class="callout-title">যদি জিজ্ঞেস করে: "তুমি (Shoaib) ব্যক্তিগতভাবে কী করেছ?" — ৩০ সেকেন্ডের উত্তর</div>
  "স্যার, আমাদের প্রজেক্টের কোর <b>সিস্টেম আর্কিটেকচার, ডেটা ইঞ্জিনিয়ারিং এবং সেফটি ক্যালিব্রেশন</b> অংশটি আমার। আমি ৫টি মডালিটির 2D ও 2.5D ইনপুট এক করার জন্য <code>OmniModalityStem</code>, <code>OntologyPromptEncoder</code> এবং ৪-এক্সপার্ট <code>Sparse MoE</code> রাউটিং কোড করেছি। পাশাপাশি ২০,১৭৫টি র-স্ক্যান থেকে <code>patient_id</code> ভিত্তিক <b>leakage_count = 0</b> নিশ্চিত করে ৫,১২০টি ব্যালেন্সড Parquet শর্ড তৈরি করেছি। সবশেষে ক্লিনিক্যাল সেফটির জন্য <b>MC2 Conformal Abstention</b> এবং ০–৪০% <b>MNAR Missingness Stress Test</b> পাইপলাইন ইমপ্লিমেন্ট করেছি।"
</div>

<p><b>বাজেট ও ইঞ্জিনিয়ারিং স্ট্যান্ডার্ডস (Chapter 5):</b> মোট বাজেট সীমা ছিল <b>BDT 50,000</b> (Option B: Scaled Pilot)। আমরা ফ্রি একাডেমিক Colab/Kaggle GPU, Apple M4 লোকার ওয়ার্কস্টেশন এবং ওপেন-সোর্স PyTorch/timm/Hugging Face ব্যবহার করে মাত্র <b>BDT 10,000</b> (Option A: Storage BDT 3,500 + Internet/Docs BDT 4,500 + Contingency BDT 2,000) খরচে প্রজেক্ট সম্পন্ন করেছি। সফটওয়্যার ও সেফটি স্ট্যান্ডার্ড হিসেবে <b>ISO/IEC 25010</b>, <b>ISO/IEC 12207</b>, <b>IEC 62368-1</b> এবং <b>HTTPS/TLS</b> অনুসরণ করা হয়েছে।</p>

<h2>৬. বোর্ড-স্টাইল ভাইভা / ইন্টারভিউ প্রশ্নোত্তর (Top 16 Viva Q&amp;A)</h2>

<div class="qa-card">
  <div class="qa-q">Q1. ২০,১৭৫টি র-ইমেজ থেকে কেন মাত্র ৫,১২০টি রাখা হলো? বাকিগুলো কোথায় গেল?</div>
  <div class="qa-a"><b>উত্তর:</b> পাবলিক ডেটাসেটগুলোতে প্রচুর খালি স্লাইস, ডুপ্লিকেট ইমেজ এবং তীব্র ক্লাস ইমব্যালেন্স থাকে (যেমন CXR অনেক বেশি, CT/US কম)। আমরা ফোরগ্রাউন্ড মাস্ক ও কোহর্ট অডিট করে ডুপ্লিকেট বাদ দিয়েছি এবং ৪টি ক্লাসে ঠিক <b>1:1:1:1 ব্যালেন্স</b> (প্রতি ক্লাসে ১,২৮০টি, মোট ৫,১২০টি) রেখেছি, যেখানে <b>৪,৪০০ জন ইউনিক রোগী</b> আছে এবং কোনো রোগী train/val/test-এ রিপিট হয়নি।</div>
</div>

<div class="qa-card">
  <div class="qa-q">Q2. কীভাবে নিশ্চিত হলেন যে Train ও Test-এ কোনো Patient Leakage নেই?</div>
  <div class="qa-a"><b>উত্তর:</b> আমরা ইমেজ-লেভেল র‍্যান্ডম স্প্লিট করিনি; বরং <code>patient_id</code> দিয়ে গ্রুপ করে স্প্লিট করেছি। অটোমেটেড অডিট স্ক্রিপ্ট দিয়ে train∩val, val∩test এবং train∩test সেট ইন্টারসেকশন চেক করা হয়েছে এবং <code>leakage_count = 0</code> প্রমাণিত হয়েছে।</div>
</div>

<div class="qa-card">
  <div class="qa-q">Q3. ConvNeXt-Small-এর ৪৯.৪৫ মিলিয়ন প্যারামিটার Freeze করে রাখলেন কেন? পুরো মডেল ফাইন-টিউন করলে কি অ্যাকুরেসি বেশি হতো না?</div>
  <div class="qa-a"><b>উত্তর:</b> আমাদের ব্যালেন্সড ট্রেনিং সেটে মাত্র ৩,৫৮৪টি স্ক্যান। এত ছোট ডেটায় ৪৯.৪৫M প্যারামিটার আনফ্রিজ করলে মডেল দ্রুত ওভারফিট করতো এবং প্রি-ট্রেইনড ভিশন ফিল্টার নষ্ট হতো। তাই ব্যাকবোন ফ্রিজ রেখে মাত্র <b>১৩.৪২M</b> প্যারামিটার (<code>LoRA rank=8, alpha=16</code> + <code>Sparse MoE</code> + Dual Heads) ট্রেইন করে <b>80.47% Accuracy</b> ও <b>0.9505 AUROC</b> পাওয়া গেছে।</div>
</div>

<div class="qa-card">
  <div class="qa-q">Q4. OmniModalityStem কীভাবে 2D (CXR/US/MG) এবং 3D/2.5D (CT/MRI) একসাথে হ্যান্ডেল করে?</div>
  <div class="qa-a"><b>উত্তর:</b> 2D মডালিটির জন্য ১টি স্লাইস (<code>slab=1</code>) এবং ভলিউমেট্রিক CT/MRI-এর জন্য ৫-স্লাইস স্ল্যাব (<code>slab=5</code>) ইনপুট নেওয়া হয়। <code>OmniModalityStem</code> উভয়কেই একই <code>256×256</code> স্প্যাশিয়াল ফিচার ম্যাপে প্রজেক্ট করে এবং সাথে ১০-ডি ক্লিনিক্যাল মেটাডেটা ফিউজ করে।</div>
</div>

<div class="qa-card">
  <div class="qa-q">Q5. OntologyPromptEncoder ও 4-Expert Sparse MoE (Top-2) থাকার লাভ কী?</div>
  <div class="qa-a"><b>উত্তর:</b> ৫টি মডালিটির টেক্সচার একদম আলাদা। <code>OntologyPromptEncoder</code> (512-D) অর্গান ও মডালিটির তথ্য দেয়, আর Sparse MoE প্রতিটি স্ক্যানের জন্য ৪টি এক্সপার্টের মধ্যে সেরা ২টি এক্সপার্ট অ্যাক্টিভেট করে। এতে ক্রস-মোডাল কনফ্লিক্ট কমে এবং ভিন্ন অর্গানের ডেটা একে অপরকে ক্ষতি না করে শেয়ার্ড নলেজ ব্যবহার করতে পারে।</div>
</div>

<div class="qa-card">
  <div class="qa-q">Q6. MixUp কেন শুধু Classification-এ ব্যবহার করলেন, Segmentation-এ নয় কেন?</div>
  <div class="qa-a"><b>উত্তর:</b> দুটি আলাদা রোগীর ইমেজ ও মাস্ক পিক্সেল-বাই-পিক্সেল মিক্স করলে অর্গানের বর্ডার ঝাপসা (blur) হয়ে যায় এবং Dice/HD95 খারাপ হয়। তাই আমরা <b>Selective Non-Masked MixUp</b> (<code>α=0.3, p=0.35</code>) শুধু ক্লাসিফিকেশন রেগুলারাইজেশনের জন্য ব্যবহার করেছি।</div>
</div>

<div class="qa-card">
  <div class="qa-q">Q7. CXR-এ Dice 0.9528 কিন্তু ultrasound_nerve-এ Dice 0.3229 কেন?</div>
  <div class="qa-a"><b>উত্তর:</b> চেস্ট X-ray-তে ফুসফুসের সীমানা বড় এবং স্পষ্ট কনট্রাস্ট থাকে, তাছাড়া CXR কোহর্টে স্যাম্পলও বেশি (২২৬ + ১৯১ টেস্ট স্ক্যান)। অন্যদিকে <code>ultrasound_nerve</code>-এ প্রবল speckle noise থাকে, টার্গেট নার্ভ স্ট্রাকচার খুবই ক্ষুদ্র এবং টেস্ট সেটে মাত্র ৬৬টি স্ক্যান ছিল—তাই এখানে বাউন্ডারি চ্যালেঞ্জিং। আর ঠিক এই কারণেই আমাদের <b>MC2</b> এই কোহর্টে <b>80.30% Abstention</b> ট্রিগার করে ডাক্তারকে সতর্ক করে!</div>
</div>

<div class="qa-card">
  <div class="qa-q">Q8. Temperature Scaling (T = 0.8372) কী কাজ করল? Accuracy তো পরিবর্তন হলো না!</div>
  <div class="qa-a"><b>উত্তর:</b> Temperature Scaling পোস্ট-হক লজিটকে <code>T = 0.8372</code> দিয়ে ভাগ করে প্রোবাবিলিটি ডিস্ট্রিবিউশন ক্যালিব্রেট করে—এতে আর্গ-ম্যাক্স (Accuracy 80.47% বা AUROC 0.9505) অপরিবর্তিত থাকে, কিন্তু প্রোবাবিলিটির বাস্তব নির্ভরযোগ্যতা বাড়ে এবং <b>ECE 0.0419 থেকে কমে 0.0409</b> হয়।</div>
</div>

<div class="qa-card">
  <div class="qa-q">Q9. MC2 Conformal Prediction কী এবং ২৪.০৯% Abstention কি মডেলের দুর্বলতা নয়?</div>
  <div class="qa-a"><b>উত্তর:</b> না, এটি একটি <b>ক্লিনিক্যাল সেফটি ফিচার</b>! <code>α = 0.10</code> মানে আমরা গ্যারান্টি দিচ্ছি যে মডেল যে প্রেডিকশন সেট দেবে তার মধ্যে <b>কমপক্ষে ৯০% ক্ষেত্রে সঠিক উত্তর থাকবে</b> (আমরা পেয়েছি <b>90.62%</b>)। যখন কোনো স্ক্যান অস্পষ্ট হয় (যেমন <code>cmmd_mg</code> বা <code>ultrasound_nerve</code>), তখন মডেল একক উত্তর না দিয়ে একাধিক সম্ভাব্য ক্লাসের সেট দেয় (Abstain করে), যাতে ভুল রিপোর্ট সাইলেন্টলি পাস না হয়ে যায়।</div>
</div>

<div class="qa-card">
  <div class="qa-q">Q10. MNAR Missingness Stress Test (0% → 20% → 40%) করে কী প্রমাণ হলো?</div>
  <div class="qa-a"><b>উত্তর:</b> বাস্তব হাসপাতালে স্ক্যানের কিছু স্লাইস করাপ্ট বা মিসিং হতে পারে। টেস্ট টাইমে ২০% ইনপুট জিরো করলেও আমাদের Dice <b>0.8068 → 0.8041</b> এবং Accuracy <b>80.47% → 79.17%</b> থাকে (খুবই সামান্য ড্রপ)। এমনকি ৪০% ইনপুট হারালেও Accuracy <b>74.74%</b> এবং MC2 Coverage <b>87.24%</b> ধরে রাখে—যা মডেলের উচ্চ রোবাস্টনেস প্রমাণ করে।</div>
</div>

<div class="qa-card">
  <div class="qa-q">Q11. কেন Epoch 15 না নিয়ে Epoch 14 চেকপয়েন্ট বেছে নিলেন?</div>
  <div class="qa-a"><b>উত্তর:</b> আমাদের মডেল সিলেকশন ক্রাইটেরিয়া ছিল ভ্যালিডেশন <b>Composite Score (Val Dice + Val Macro-F1)</b>। <b>Epoch 14</b>-এ ভ্যালিডেশন লস সর্বনিম্ন (<code>1.7371</code>), Val Accuracy সর্বোচ্চ (<code>82.29%</code>) এবং Composite Score সর্বোচ্চ (<code>0.8167</code>) ছিল (Epoch 15-এ তা সামান্য কমে <code>0.8153</code> হয়)।</div>
</div>

<div class="qa-card">
  <div class="qa-q">Q12. nnU-Net বা MedSAM থাকতে PanOrgan কেন বানালেন?</div>
  <div class="qa-a"><b>উত্তর:</b> <code>nnU-Net</code> শুধু Segmentation করে এবং প্রতিটি টাস্কের জন্য আলাদা চেকপয়েন্ট বানায়; ক্লাসিফিকেশন বা কনফর্মাল অ্যাবস্টেনশন নেই। আর <code>MedSAM</code>-এ ইনফারেন্সের সময় প্রতি স্লাইসে ম্যানুয়াল বক্স/পয়েন্ট প্রম্পট দিতে হয়। <b>PanOrgan</b> একটি সিঙ্গেল ইউনিফাইড চেকপয়েন্টে জিরো-লিকেজ সহ জয়েন্ট Segmentation + Classification + MC2 Safety দেয়।</div>
</div>

<div class="qa-card">
  <div class="qa-q">Q13. ইনফারেন্স স্পিড কত এবং এটি কি রিয়েল-টাইমে ব্যবহারযোগ্য?</div>
  <div class="qa-a"><b>উত্তর:</b> Held-out টেস্ট সেটে আমাদের গড় ইনফারেন্স সময় <b>97.81 ms/scan</b> (প্রতি সেকেন্ডে ১০টির বেশি স্ক্যান প্রসেস করা সম্ভব), যা ক্লিনিক্যাল ডিসিশন-সাপোর্ট ওয়ার্কফ্লোর জন্য যথেষ্ট দ্রুত।</div>
</div>

<div class="qa-card">
  <div class="qa-q">Q14. এই প্রজেক্টের বর্তমান সীমাবদ্ধতা (Limitations) কী এবং ভবিষ্যতে কী করবেন?</div>
  <div class="qa-a"><b>উত্তর:</b> ১) এটি বর্তমান ডেটাসেটে পাবলিক আর্কাইভের ওপর বেঞ্চমার্কড—বাংলাদেশের স্থানীয় হাসপাতালের ডাইকম (DICOM) ডেটায় এক্সটার্নাল ভ্যালিডেশন ভবিষ্যতের কাজ; ২) ক্ষুদ্র আল্ট্রাসাউন্ড স্ট্রাকচারে (যেমন <code>ultrasound_nerve</code>) ডাইস স্কোর আরও বাড়াতে স্পেসিফিক হাই-রেজোলিউশন ডিকোডার যোগ করা যাবে; ৩) <code>cbis_ddsm</code>-এর টেস্ট স্যাম্পল সংখ্যা (n=8) বাড়ানো ভবিষ্যতের লক্ষ্য।</div>
</div>

</body>
</html>
"""

    OUT_HTML.write_text(html, encoding="utf-8")
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(OUT_HTML.as_uri(), wait_until="load")
        page.pdf(
            path=str(OUT_PDF),
            format="A4",
            print_background=True,
            display_header_footer=False,
        )
        browser.close()

    size_kb = OUT_PDF.stat().st_size / 1024.0
    print(f"Generated {OUT_PDF} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
