"""Read-only PDF vs DOCX Extraction Audit (Track A — strictly isolated under research/detector_eval/).

Compares a source DOCX and an exported PDF strictly read-only for:
- Text preservation (token recall, extra PDF text ratio, normalized overlap)
- Reading order preservation (inversion count across matched body paragraphs)
- Missing content (paragraphs, table cells, captions, bullets, equations)
- Duplicated content (repeated running headers/footers across pages & duplicate paragraphs)
- Malformed characters (U+FFFC object markers, U+FFFD replacement chars, ligatures, line-wrap hyphens, control chars)
- Broken sentences (mid-sentence hard line breaks, orphaned bullet markers)
- Tables, bullet points, equations, and captions inventory comparison.

ISOLATION GUARANTEE: Read-only research diagnostic; never imported by `humaniser/`.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pymupdf
from docx import Document

_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_M_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"

_CAPTION_RE = re.compile(r"^(?:figure|fig\.|table|tbl\.|equation|eq\.)\s*\d+[\.:]?\s*", re.IGNORECASE)
_LIGATURE_RE = re.compile(r"[\ufb00-\ufb06]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_HYPHEN_WRAP_RE = re.compile(r"[A-Za-z]{2,}-\n[a-z]{2,}")
_ORPHAN_BULLET_RE = re.compile(r"^\s*[•●▪◦‣–-]\s*$")


def _visible_para_text(para) -> str:
    parts = [n.text for n in para._p.iter(f"{_W_NS}t") if n.text]
    txt = "".join(parts).strip()
    return txt if txt else para.text.strip()


def _norm_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _norm_compact(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _extract_docx_inventory(docx_path: Path) -> dict[str, Any]:
    doc = Document(str(docx_path))
    body_paras: list[str] = []
    bullet_items: list[str] = []
    captions: list[str] = []
    headings: list[str] = []
    equations_count = 0
    all_para_texts: list[str] = []

    for p in doc.paragraphs:
        txt = _visible_para_text(p)
        style_low = ((p.style.name if p.style else "") or "").lower()
        has_math = any(el.tag in (f"{_M_NS}oMath", f"{_M_NS}oMathPara") for el in p._p.iter())
        if has_math:
            equations_count += 1
        if not txt:
            continue
        all_para_texts.append(txt)
        is_list = ("list" in style_low) or (p._p.pPr is not None and p._p.pPr.numPr is not None)
        if "heading" in style_low or "title" in style_low:
            headings.append(txt)
        elif _CAPTION_RE.match(txt) or "caption" in style_low:
            captions.append(txt)
        elif is_list:
            bullet_items.append(txt)
        elif len(txt.split()) >= 12:
            body_paras.append(txt)

    table_cells: list[str] = []
    for tbl in doc.tables:
        for row in tbl.rows:
            for cell in row.cells:
                ct = " ".join(cell.text.split()).strip()
                if ct:
                    table_cells.append(ct)

    full_docx_text = "\n".join(all_para_texts + table_cells)
    return {
        "paragraph_count": len(doc.paragraphs),
        "non_empty_paragraphs": len(all_para_texts),
        "body_paragraphs": body_paras,
        "bullet_items": bullet_items,
        "captions": captions,
        "headings": headings,
        "equations_count": equations_count,
        "table_count": len(doc.tables),
        "table_cells": table_cells,
        "total_words": len(full_docx_text.split()),
        "tokens": _norm_tokens(full_docx_text),
    }


def _extract_pdf_inventory(pdf_path: Path) -> dict[str, Any]:
    doc = pymupdf.open(str(pdf_path))
    page_texts: list[str] = []
    page_lines: list[list[str]] = []
    for page in doc:
        ptxt = page.get_text("text")
        page_texts.append(ptxt)
        page_lines.append([ln.strip() for ln in ptxt.splitlines() if ln.strip()])
    page_count = len(doc)
    doc.close()

    full_pdf_text = "\n".join(page_texts)
    all_lines = [ln for lines in page_lines for ln in lines]

    # Detect repeated running headers/footers (lines appearing on >= 3 pages, or >= 50% of pages when >= 3 pages)
    page_line_presence: Counter[str] = Counter()
    for lines in page_lines:
        for ln in set(lines):
            if len(ln) >= 3:
                page_line_presence[ln] += 1
    repeated_header_footer = [
        {"text": ln, "pages": cnt}
        for ln, cnt in page_line_presence.most_common(15)
        if page_count >= 3 and cnt >= max(3, int(page_count * 0.4))
    ]

    # Malformed characters
    ufffc_count = full_pdf_text.count("\ufffc")
    ufffd_count = full_pdf_text.count("\ufffd")
    ligatures_count = len(_LIGATURE_RE.findall(full_pdf_text))
    control_count = len(_CONTROL_RE.findall(full_pdf_text))
    hyphen_wrap_count = len(_HYPHEN_WRAP_RE.findall(full_pdf_text))
    orphan_bullets_count = sum(1 for ln in all_lines if _ORPHAN_BULLET_RE.match(ln))

    # Broken sentences (line ending in lowercase/comma without terminal punct followed by lowercase continuation)
    broken_line_wraps = 0
    for lines in page_lines:
        for i in range(len(lines) - 1):
            a, b = lines[i], lines[i + 1]
            if len(a) >= 25 and a[-1].isalnum() and b and b[0].islower():
                broken_line_wraps += 1

    # PDF captions & bullet lines
    pdf_captions = [ln for ln in all_lines if _CAPTION_RE.match(ln)]
    pdf_bullet_markers = sum(1 for ln in all_lines if ln.startswith(("•", "●", "▪", "◦")) or _ORPHAN_BULLET_RE.match(ln))

    return {
        "page_count": page_count,
        "full_text": full_pdf_text,
        "compact_text": _norm_compact(full_pdf_text),
        "total_words": len(full_pdf_text.split()),
        "tokens": _norm_tokens(full_pdf_text),
        "repeated_headers_footers": repeated_header_footer,
        "malformed_characters": {
            "object_replacement_ufffc": ufffc_count,
            "unicode_replacement_ufffd": ufffd_count,
            "ligatures": ligatures_count,
            "control_chars": control_count,
            "line_wrap_hyphens": hyphen_wrap_count,
            "orphan_bullet_lines": orphan_bullets_count,
            "total_anomalies": ufffc_count + ufffd_count + ligatures_count + control_count + hyphen_wrap_count + orphan_bullets_count,
        },
        "broken_sentence_line_wraps": broken_line_wraps,
        "pdf_captions_count": len(pdf_captions),
        "pdf_bullet_markers": pdf_bullet_markers,
    }


def audit_docx_vs_pdf_extraction(
    docx_path: str | Path,
    pdf_path: str | Path,
) -> dict[str, Any]:
    """Read-only comparison of source DOCX text/structure against exported PDF extraction."""
    d_path = Path(docx_path)
    p_path = Path(pdf_path)
    if not d_path.exists():
        raise FileNotFoundError(f"DOCX not found: {d_path}")
    if not p_path.exists():
        raise FileNotFoundError(f"PDF not found: {p_path}")

    dx = _extract_docx_inventory(d_path)
    pd = _extract_pdf_inventory(p_path)

    # 1. Token-level text preservation (multiset overlap)
    dx_ctr = Counter(dx["tokens"])
    pd_ctr = Counter(pd["tokens"])
    matched_toks = sum(min(dx_ctr[t], pd_ctr[t]) for t in dx_ctr)
    total_dx_toks = max(sum(dx_ctr.values()), 1)
    total_pd_toks = max(sum(pd_ctr.values()), 1)

    token_recall = round(matched_toks / total_dx_toks, 4)
    token_precision = round(matched_toks / total_pd_toks, 4)
    extra_pdf_words_delta = pd["total_words"] - dx["total_words"]

    # 2. Reading-order preservation across body paragraphs
    pdf_compact = pd["compact_text"]
    matched_positions: list[tuple[int, int, str]] = []
    missing_body_paragraphs: list[str] = []

    for idx, para in enumerate(dx["body_paragraphs"]):
        p_norm = _norm_compact(para)
        # Match via opening 40-char anchor (robust against soft line breaks/hyphenation)
        anchor = p_norm[:45].strip()
        pos = pdf_compact.find(anchor)
        if pos == -1 and len(p_norm) > 25:
            # Fallback: middle 35-char anchor
            mid = len(p_norm) // 3
            pos = pdf_compact.find(p_norm[mid : mid + 35].strip())
        if pos >= 0:
            matched_positions.append((idx, pos, para[:80]))
        else:
            missing_body_paragraphs.append(para[:100])

    inversions = 0
    total_order_pairs = 0
    for i in range(len(matched_positions)):
        for j in range(i + 1, len(matched_positions)):
            total_order_pairs += 1
            if matched_positions[i][1] > matched_positions[j][1]:
                inversions += 1
    reading_order_score = (
        round(1.0 - (inversions / total_order_pairs), 4) if total_order_pairs > 0 else 1.0
    )

    # 3. Missing table cells, bullets, and captions
    missing_table_cells = [
        c[:80]
        for c in dx["table_cells"]
        if len(c.split()) >= 4 and _norm_compact(c)[:30] not in pdf_compact
    ]
    missing_bullets = [
        b[:80]
        for b in dx["bullet_items"]
        if len(b.split()) >= 4 and _norm_compact(b)[:30] not in pdf_compact
    ]
    missing_captions = [
        c[:80]
        for c in dx["captions"]
        if _norm_compact(c)[:28] not in pdf_compact
    ]

    # 4. Duplicated body content check in PDF (anchor appearing >1x when DOCX had it 1x)
    duplicated_body_spans: list[dict[str, Any]] = []
    for para in dx["body_paragraphs"]:
        anchor = _norm_compact(para)[:50].strip()
        if len(anchor) >= 25:
            dx_cnt = sum(1 for p2 in dx["body_paragraphs"] if anchor in _norm_compact(p2))
            pd_cnt = pdf_compact.count(anchor)
            if pd_cnt > dx_cnt:
                duplicated_body_spans.append({"preview": para[:80], "docx_count": dx_cnt, "pdf_count": pd_cnt})

    # 5. Revision alignment warning (Requirement 2: compare exact same DOCX revision with its exported PDF)
    revision_warning: str | None = None
    if token_recall < 0.95 or len(missing_body_paragraphs) >= 3:
        revision_warning = (
            f"Possible DOCX-vs-PDF revision mismatch: token_recall={token_recall:.4f} and "
            f"{len(missing_body_paragraphs)} DOCX body paragraph(s) were not located in the PDF. "
            "Export a fresh PDF from this exact DOCX revision before interpreting extraction drift."
        )

    return {
        "mode": "read_only_extraction_audit",
        "docx_path": str(d_path),
        "pdf_path": str(p_path),
        "pdf_pages": pd["page_count"],
        "revision_alignment": {
            "likely_same_revision": revision_warning is None,
            "warning": revision_warning,
        },
        "text_preservation": {
            "docx_words": dx["total_words"],
            "pdf_words": pd["total_words"],
            "extra_pdf_words_delta": extra_pdf_words_delta,
            "token_recall": token_recall,
            "token_precision": token_precision,
        },
        "reading_order": {
            "body_paragraphs_checked": len(dx["body_paragraphs"]),
            "body_paragraphs_located_in_pdf": len(matched_positions),
            "order_inversions": inversions,
            "reading_order_preservation": reading_order_score,
        },
        "missing_content": {
            "missing_body_paragraphs_count": len(missing_body_paragraphs),
            "missing_body_paragraphs_sample": missing_body_paragraphs[:5],
            "missing_table_cells_count": len(missing_table_cells),
            "missing_table_cells_sample": missing_table_cells[:5],
            "missing_bullets_count": len(missing_bullets),
            "missing_bullets_sample": missing_bullets[:5],
            "missing_captions_count": len(missing_captions),
            "missing_captions_sample": missing_captions[:5],
        },
        "duplicated_content": {
            "repeated_headers_footers": pd["repeated_headers_footers"],
            "duplicated_body_spans": duplicated_body_spans[:5],
        },
        "malformed_characters": pd["malformed_characters"],
        "broken_sentences": {
            "mid_sentence_line_wraps": pd["broken_sentence_line_wraps"],
        },
        "structural_comparison": {
            "docx_tables": dx["table_count"],
            "docx_table_cells": len(dx["table_cells"]),
            "docx_bullets": len(dx["bullet_items"]),
            "pdf_bullet_markers": pd["pdf_bullet_markers"],
            "docx_equations_xml": dx["equations_count"],
            "docx_captions": len(dx["captions"]),
            "pdf_captions_detected": pd["pdf_captions_count"],
        },
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Optional standalone read-only DOCX-vs-PDF extraction audit (compare the exact same revision)."
    )
    parser.add_argument("--docx", required=True, help="Source DOCX revision path.")
    parser.add_argument("--pdf", required=True, help="PDF exported from that exact DOCX revision.")
    args = parser.parse_args()
    print(json.dumps(audit_docx_vs_pdf_extraction(args.docx, args.pdf), indent=2))
