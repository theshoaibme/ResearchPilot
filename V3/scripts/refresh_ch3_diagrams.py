#!/opt/homebrew/bin/python3
"""Update the 6 Chapter 3 .drawio XMLs (remove baked-in Figure 3.x titles,
sync numbers to the 8-cohort 5,120-scan dataset & held-out test metrics,
bump font sizes for legibility) and render crisp 3x Retina PNGs via Playwright."""

import html
import json
import re
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright

REPO_ROOT = Path("/Users/theshoaibme/Desktop/Projects/ResearchPilot")
DIAG_DIR = REPO_ROOT / "Defence" / "diagrams"
PNG_DIR = DIAG_DIR / "png"
PNG_DIR.mkdir(parents=True, exist_ok=True)


def update_cell(root, cell_id, new_val=None, remove=False):
    parent_map = {c: p for p in root.iter() for c in p}
    for cell in root.findall(".//mxCell"):
        if cell.attrib.get("id") == cell_id:
            if remove:
                parent_map[cell].remove(cell)
            elif new_val is not None:
                cell.attrib["value"] = new_val
            return


def bump_fonts(root):
    for cell in root.findall(".//mxCell"):
        val = cell.attrib.get("value", "")
        if "font-size:11px" in val:
            cell.attrib["value"] = val.replace("font-size:11px", "font-size:13px")
        elif "font-size:12px" in val:
            cell.attrib["value"] = val.replace("font-size:12px", "font-size:14px")
        style = cell.attrib.get("style", "")
        if "fontSize=12;" in style:
            cell.attrib["style"] = style.replace("fontSize=12;", "fontSize=14;")
        elif "fontSize=11;" in style:
            cell.attrib["style"] = style.replace("fontSize=11;", "fontSize=13;")


def update_drawio_files():
    # 1. Figure_3_1_Research_Workflow.drawio
    p1 = DIAG_DIR / "Figure_3_1_Research_Workflow.drawio"
    t1 = ET.parse(p1)
    r1 = t1.getroot()
    update_cell(r1, "c1_data", '<b>Multi-Cohort Data Collection</b><br><font style="font-size:13px;color:#1e293b;">8 Cohorts · 5 Modalities · 5,120 Clean Scans</font>')
    update_cell(r1, "c3_prop", '<b>Proposed Calibrated PanOrgan</b><br><font style="font-size:13px;color:#1e293b;">Temp. Scaling (ECE=0.0409) + MC2 (α=0.10)</font>')
    update_cell(r1, "c3_final", '<b>Final Evaluation</b><br><font style="font-size:13px;color:#1e293b;">AUROC 0.9505 · Dice 0.8068 · 90.63% Cov.</font>')
    update_cell(r1, "c3_deploy", '<b>Deployment-Ready Model</b><br><font style="font-size:13px;color:#1e293b;">best.pt (338 MB) · Screening UI</font>')
    update_cell(r1, "caption", remove=True)
    bump_fonts(r1)
    t1.write(p1, encoding="utf-8", xml_declaration=False)

    # 2. Figure_3_2_Zero_Leakage_Data_Pipeline.drawio
    p2 = DIAG_DIR / "Figure_3_2_Zero_Leakage_Data_Pipeline.drawio"
    t2 = ET.parse(p2)
    r2 = t2.getroot()
    update_cell(r2, "title", remove=True)
    update_cell(r2, "n1", "<b>8 Clinical Cohorts</b><br><font style='font-size:14px;color:#334155;'>5,120 Clean Scans · 5 Modalities</font>")
    update_cell(r2, "n5", "<b>Balanced Train Split (70%)</b><br><font style='font-size:14px;color:#334155;'>3,584 Scans (1:1:1:1)</font>")
    update_cell(r2, "n6", "<b>Untouched Holdout (15%/15%)</b><br><font style='font-size:14px;color:#334155;'>768 Val · 768 Test</font>")
    update_cell(r2, "n7", "<b>Parquet &amp; WebDataset</b><br><font style='font-size:14px;color:#334155;'>19 Shards (3.32 GB) · 5,120 Scans</font>")
    bump_fonts(r2)
    t2.write(p2, encoding="utf-8", xml_declaration=False)

    # 3. Figure_3_3_Stem_Backbone.drawio (Figure 3.7 in doc)
    p3 = DIAG_DIR / "Figure_3_3_Stem_Backbone.drawio"
    t3 = ET.parse(p3)
    r3 = t3.getroot()
    update_cell(r3, "title", remove=True)
    bump_fonts(r3)
    t3.write(p3, encoding="utf-8", xml_declaration=False)

    # 4. Figure_3_4_Prompt_MoE_Routing.drawio (Figure 3.8 in doc)
    p4 = DIAG_DIR / "Figure_3_4_Prompt_MoE_Routing.drawio"
    t4 = ET.parse(p4)
    r4 = t4.getroot()
    update_cell(r4, "title", remove=True)
    update_cell(r4, "m7", "<b>Expert 3 (Renal / CT)</b>")
    update_cell(r4, "m8", "<b>Expert 4 (Breast &amp; Nerve / US+MG)</b>")
    bump_fonts(r4)
    t4.write(p4, encoding="utf-8", xml_declaration=False)

    # 5. Figure_3_6_MC2_Inference_Flowchart.drawio (Figure 3.9 in doc)
    p5 = DIAG_DIR / "Figure_3_6_MC2_Inference_Flowchart.drawio"
    t5 = ET.parse(p5)
    r5 = t5.getroot()
    update_cell(r5, "title", remove=True)
    bump_fonts(r5)
    t5.write(p5, encoding="utf-8", xml_declaration=False)

    # 6. Figure_3_10_PanOrgan_Pipeline_Flowchart.drawio (Figure 3.6 in doc)
    p6 = DIAG_DIR / "Figure_3_10_PanOrgan_Pipeline_Flowchart.drawio"
    t6 = ET.parse(p6)
    r6 = t6.getroot()
    update_cell(r6, "caption", remove=True)
    update_cell(r6, "l_load", "Load &amp; Organize<br>8-Cohort Dataset (5,120 Scans)")
    update_cell(r6, "c2", "Cls Head +<br>MixUp<br>(α=0.3, p=0.35)")
    update_cell(r6, "c3", "Temp.<br>Scaling<br>(ECE=0.0409)")
    bump_fonts(r6)
    t6.write(p6, encoding="utf-8", xml_declaration=False)

    return [p1, p2, p3, p4, p5, p6]


def render_drawio_list(drawio_paths):
    html_parts = []
    for i, path in enumerate(drawio_paths):
        xml_txt = path.read_text(encoding="utf-8")
        # Extract mxGraphModel if wrapped in <mxfile>
        m = re.search(r"(<mxGraphModel[\s\S]*?</mxGraphModel>)", xml_txt)
        model_xml = m.group(1) if m else xml_txt
        cfg = json.dumps({
            "highlight": "#0000ff",
            "nav": True,
            "resize": True,
            "xml": model_xml,
        })
        html_parts.append(
            f'<div class="diag" id="diag_{i}"><div class="mxgraph" style="max-width:100%;" data-mxgraph="{html.escape(cfg)}"></div></div>'
        )

    full_html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
  body {{ margin: 0; padding: 20px; background: #fff; }}
  .diag {{ margin-bottom: 40px; width: 100%; background: #fff; }}
</style>
</head><body>
{''.join(html_parts)}
<script type="text/javascript" src="https://viewer.diagrams.net/js/viewer-static.min.js"></script>
</body></html>"""

    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False) as tf:
        tf.write(full_html)
        html_path = Path(tf.name)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1600, "height": 1400}, device_scale_factor=3)
        page.goto(f"file://{html_path}", wait_until="networkidle")
        page.wait_for_function("document.querySelectorAll('.mxgraph svg').length === " + str(len(drawio_paths)), timeout=30000)
        page.wait_for_timeout(800)

        for i, path in enumerate(drawio_paths):
            out_png = PNG_DIR / f"{path.stem}.png"
            svg_el = page.locator(f"#diag_{i} .mxgraph svg").first
            svg_el.screenshot(path=str(out_png))
            # Add clean 16px white padding border
            im = Image.open(out_png)
            padded = Image.new("RGB", (im.width + 32, im.height + 32), (255, 255, 255))
            padded.paste(im, (16, 16))
            padded.save(out_png, dpi=(300, 300))
            print(f"Rendered {out_png.name}: {padded.size}")

        browser.close()
    html_path.unlink(missing_ok=True)


if __name__ == "__main__":
    paths = update_drawio_files()
    render_drawio_list(paths)
