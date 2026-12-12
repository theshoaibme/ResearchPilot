#!/usr/bin/env python3
"""Local Turnitin-style AI Writing & Integrity Checker for .docx files.
Produces console diagnostics + a Turnitin-style HTML report with cyan highlights,
per-chapter breakdown, burstiness/perplexity heuristics, and Integrity Flags."""

import argparse
import html
import re
import statistics
from pathlib import Path
from docx import Document

LLM_TRIGGERS = [
    r"\bthis chapter (?:sets out|establishes|presents|documents|examines|summarizes)\b",
    r"\bfurthermore\b",
    r"\bcrucially\b",
    r"\bin addition\b",
    r"\baccordingly\b",
    r"\brather than\b",
    r"\bmaintains strong generalization\b",
    r"\bsubsequent\b",
    r"\bsynthesizing\b",
    r"\bnot just by\b",
    r"\bin order to\b",
    r"\bcollectively\b",
    r"\btogether,\s",
    r"\bin short,\b",
    r"\bdespite these advances\b",
    r"\beven after\b",
    r"\bwhile also\b",
    r"\bthereby\b",
    r"\bmoreover\b",
    r"\bnonetheless\b",
]

ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")
CYRILLIC_LOOKALIKE_RE = re.compile(r"[\u0400-\u04FF]")


def split_sentences(text: str):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip().split()) >= 3]


def score_paragraph(text: str):
    words = text.split()
    n_words = len(words)
    if n_words < 25:
        return None

    low = text.lower()
    sents = split_sentences(text)
    n_sents = max(len(sents), 1)
    sent_lens = [len(s.split()) for s in sents] if sents else [n_words]

    mean_len = statistics.mean(sent_lens)
    std_len = statistics.pstdev(sent_lens) if len(sent_lens) > 1 else 0.0
    cv = std_len / mean_len if mean_len > 0 else 0.0

    # Single-sentence items get neutral burstiness unless they are very long (>=28 words)
    if n_sents == 1:
        burstiness_risk = 0.35 if n_words >= 28 else 0.15
    else:
        burstiness_risk = max(0.0, min(1.0, (0.45 - cv) / 0.30))

    trigger_hits = sum(len(re.findall(pat, low)) for pat in LLM_TRIGGERS)
    trigger_risk = min(1.0, trigger_hits / 1.5)

    uniform_sents = sum(1 for l in sent_lens if 16 <= l <= 34) / n_sents
    cadence_risk = uniform_sents

    triplets = len(re.findall(r",\s+[^,]+,\s+and\s+", low))
    triplet_risk = min(1.0, triplets / 1.5)

    passives = len(re.findall(r"\b(?:is|are|was|were|be|been)\s+[a-z]+ed\b", low))
    passive_risk = min(1.0, passives / max(n_sents * 1.2, 1.0))

    score = (
        0.30 * burstiness_risk
        + 0.30 * trigger_risk
        + 0.20 * cadence_risk
        + 0.10 * triplet_risk
        + 0.10 * passive_risk
    )

    reasons = []
    if trigger_hits:
        reasons.append(f"LLM triggers ({trigger_hits})")
    if n_sents > 1 and cv < 0.30:
        reasons.append(f"Low burstiness (CV={cv:.2f})")
    if uniform_sents >= 0.65:
        reasons.append("Uniform sentence length")
    if passives >= 2:
        reasons.append(f"Passive voice ({passives})")

    return {
        "words": n_words,
        "sents": n_sents,
        "cv": round(cv, 3),
        "triggers": trigger_hits,
        "score": round(score, 3),
        "flagged": score >= 0.45,
        "reasons": reasons,
    }


def check_integrity(doc: Document):
    zw_count = 0
    homoglyph_count = 0
    tiny_runs = 0
    for p in doc.paragraphs:
        if ZERO_WIDTH_RE.search(p.text):
            zw_count += 1
        if CYRILLIC_LOOKALIKE_RE.search(p.text):
            homoglyph_count += 1
        for r in p.runs:
            if r.font.size and r.font.size.pt < 5:
                tiny_runs += 1
    return {
        "zero_width_paras": zw_count,
        "homoglyph_paras": homoglyph_count,
        "tiny_font_runs": tiny_runs,
    }


def analyze_docx(path: Path):
    doc = Document(str(path))
    cur_sec = "Front Matter"
    results = []
    for idx, p in enumerate(doc.paragraphs):
        t = p.text.strip()
        if t.startswith(("ACKNOWLEDGEMENTS", "ABSTRACT", "Table of Contents", "Chapter 1", "Chapter 2", "Chapter 3", "Chapter 4", "Chapter 5", "Chapter 6", "References")):
            if len(t) < 60:
                cur_sec = t
        if cur_sec in ("Front Matter", "Table of Contents", "References"):
            continue
        res = score_paragraph(t)
        if res:
            res["idx"] = idx
            res["sec"] = cur_sec
            res["text"] = t
            results.append(res)

    total_words = sum(r["words"] for r in results)
    flagged_words = sum(r["words"] for r in results if r["flagged"])
    ai_pct = (100.0 * flagged_words / total_words) if total_words else 0.0

    by_sec = {}
    for r in results:
        s = r["sec"]
        by_sec.setdefault(s, [0, 0])
        by_sec[s][0] += r["words"]
        if r["flagged"]:
            by_sec[s][1] += r["words"]

    return {
        "file": path.name,
        "prose_paras": len(results),
        "flagged_paras": sum(1 for r in results if r["flagged"]),
        "total_words": total_words,
        "flagged_words": flagged_words,
        "estimated_ai_pct": round(ai_pct, 1),
        "by_sec": {k: round(100.0 * v[1] / v[0], 1) if v[0] else 0.0 for k, v in by_sec.items()},
        "integrity": check_integrity(doc),
        "items": results,
    }


def write_html_report(rep: dict, out_html: Path):
    rows = []
    for k, pct in rep["by_sec"].items():
        rows.append(f"<tr><td>{html.escape(k)}</td><td>{pct}%</td></tr>")
    paras_html = []
    for r in rep["items"]:
        cls = "flagged" if r["flagged"] else "clean"
        badge = f"<span class='badge'>score={r['score']} | {', '.join(r['reasons']) or 'Uniform'}</span>" if r["flagged"] else ""
        paras_html.append(
            f"<div class='para {cls}'><div class='meta'>[{r['idx']}] {html.escape(r['sec'])} {badge}</div>"
            f"<p>{html.escape(r['text'])}</p></div>"
        )
    doc_html = f"""<!doctype html>
<html><head><meta charset='utf-8'><title>Turnitin-Style AI Report - {html.escape(rep['file'])}</title>
<style>
body {{ font-family: -apple-system, sans-serif; max-width: 960px; margin: 30px auto; padding: 0 20px; color: #222; }}
.summary {{ background: #f4f7fb; border-left: 5px solid #0077cc; padding: 16px 20px; margin-bottom: 24px; }}
.score {{ font-size: 32px; font-weight: 700; color: #0077cc; }}
table {{ border-collapse: collapse; width: 100%; margin-bottom: 24px; }}
th, td {{ border: 1px solid #ddd; padding: 8px 12px; text-align: left; }}
.para {{ margin-bottom: 14px; padding: 10px 14px; border-radius: 6px; }}
.para.flagged {{ background: #d5f3fb; border-left: 4px solid #00a2d4; }}
.para.clean {{ background: #fafafa; border-left: 4px solid #ccc; }}
.meta {{ font-size: 12px; color: #555; margin-bottom: 4px; }}
.badge {{ background: #0077cc; color: #fff; padding: 2px 6px; border-radius: 4px; margin-left: 8px; }}
</style></head><body>
<h1>Turnitin-Style AI Writing &amp; Integrity Report</h1>
<div class='summary'>
  <div>File: <strong>{html.escape(rep['file'])}</strong></div>
  <div class='score'>{rep['estimated_ai_pct']}% AI-pattern detected</div>
  <div>Flagged: {rep['flagged_paras']} / {rep['prose_paras']} prose paragraphs ({rep['flagged_words']} / {rep['total_words']} words)</div>
  <div>Integrity Flags: Zero-width={rep['integrity']['zero_width_paras']}, Homoglyphs={rep['integrity']['homoglyph_paras']}, Tiny-font={rep['integrity']['tiny_font_runs']}</div>
</div>
<h2>Section Breakdown</h2>
<table><tr><th>Section</th><th>Flagged %</th></tr>{''.join(rows)}</table>
<h2>Paragraph-Level Highlights (Cyan = Flagged)</h2>
{''.join(paras_html)}
</body></html>"""
    out_html.write_text(doc_html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--html", type=Path, default=None)
    args = parser.parse_args()
    for f in args.files:
        rep = analyze_docx(f)
        print(f"\n=== {rep['file']} ===")
        print(f"Prose paragraphs: {rep['prose_paras']} ({rep['total_words']} words)")
        print(f"Flagged paragraphs: {rep['flagged_paras']} ({rep['flagged_words']} words)")
        print(f"Estimated AI-pattern score: {rep['estimated_ai_pct']}%")
        print(f"Section breakdown: {rep['by_sec']}")
        print(f"Integrity Flags: {rep['integrity']}")
        if args.html:
            write_html_report(rep, args.html)
            print(f"Saved HTML report -> {args.html}")


if __name__ == "__main__":
    main()
