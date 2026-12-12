#!/usr/bin/env python3
"""Apply humanized rewrites in-place to the FYDP .docx while preserving all formatting,
tables, figures, section breaks, page numbering, verified metrics, and citations."""

import re
import sys
from pathlib import Path
from docx import Document
from docx.shared import Pt

SCRATCH = Path("/Users/theshoaibme/.gemini/antigravity/brain/b9de5132-6402-4f49-8eac-a0aea3f3b53c/scratch")
sys.path.insert(0, str(SCRATCH))

from rewrites_part1 import REWRITES_PART1
from rewrites_part2 import REWRITES_PART2
from rewrites_part3 import REWRITES_PART3

IN_DOCX = SCRATCH / "Doc2.docx"
OUT_DOCX = Path("/Users/theshoaibme/Downloads/The_Pan-Organ_Diagnostic_Paradigm_Updated.docx")


def set_para_preserve_lead(p, new_text):
    """Replace paragraph text while keeping Century 11pt font and bolding any 'Label:' lead-in
    if the original paragraph had a bold first run."""
    had_bold_lead = bool(p.runs and p.runs[0].bold)
    font_name = "Century"
    font_size = Pt(11)
    for r in p.runs:
        if r.font.name:
            font_name = r.font.name
        if r.font.size:
            font_size = r.font.size
        break

    p.text = ""
    if had_bold_lead and ":" in new_text:
        lead, rest = new_text.split(":", 1)
        r1 = p.add_run(lead + ":")
        r1.font.name = font_name
        r1.font.size = font_size
        r1.bold = True
        r2 = p.add_run(rest)
        r2.font.name = font_name
        r2.font.size = font_size
        r2.bold = False
    else:
        r = p.add_run(new_text)
        r.font.name = font_name
        r.font.size = font_size
        r.bold = False


def verify_output(doc: Document):
    full_text = "\n".join(p.text for p in doc.paragraphs)
    required_metrics = [
        "5,120", "4,400", "3,584", "768", "80.47%", "0.8036",
        "0.9505", "0.8068", "0.7568", "41.33", "0.0409", "90.6",
        "24.09%", "97.81", "13.42M", "49.45M",
    ]
    missing_metrics = [m for m in required_metrics if m not in full_text]

    # Check citations [1]..[55] in prose/references
    missing_cites = [f"[{i}]" for i in range(1, 56) if f"[{i}]" not in full_text]

    # Check zero version labels in prose
    forbidden = re.findall(r"\b(?:V3\.1|Version 3\.1|PanOrgan\s+(?:3\.1|3\.2|4\.0|4\.1|4\.2))\b", full_text, re.I)

    print(f"Tables preserved: {len(doc.tables)}")
    print(f"Paragraphs total: {len(doc.paragraphs)}")
    print(f"Missing metrics: {missing_metrics}")
    print(f"Missing citations: {missing_cites}")
    print(f"Forbidden version labels: {forbidden}")
    assert not missing_metrics, f"Missing metrics: {missing_metrics}"
    assert not missing_cites, f"Missing citations: {missing_cites}"
    assert not forbidden, f"Forbidden version labels: {forbidden}"


def main():
    doc = Document(str(IN_DOCX))
    all_rewrites = {}
    all_rewrites.update(REWRITES_PART1)
    all_rewrites.update(REWRITES_PART2)
    all_rewrites.update(REWRITES_PART3)

    applied = 0
    for idx, new_text in all_rewrites.items():
        if idx < len(doc.paragraphs):
            set_para_preserve_lead(doc.paragraphs[idx], new_text)
            applied += 1

    print(f"Applied {applied} humanized paragraph rewrites.")
    verify_output(doc)
    doc.save(str(OUT_DOCX))
    print(f"Saved updated .docx -> {OUT_DOCX}")


if __name__ == "__main__":
    main()
