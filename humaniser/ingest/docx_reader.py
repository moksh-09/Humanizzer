"""DOCX ingestion, section tracking, and strict skipping of protected/non-body blocks (v3)."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from docx import Document
from docx.text.paragraph import Paragraph

from humaniser.config import HumaniserConfig
from humaniser.structure.models import BlockType, DocumentBlock, DocumentModel, RunStyle

_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_M_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"

_REFERENCE_HEADINGS = {
    "references",
    "bibliography",
    "works cited",
    "reference list",
    "literature cited",
}

_SKIP_SECTION_HEADINGS: dict[str, BlockType] = {
    "declaration": "declaration",
    "student declaration": "declaration",
    "certificate": "certificate",
    "bonafide certificate": "certificate",
    "table of contents": "toc_entry",
    "contents": "toc_entry",
    "list of tables": "toc_entry",
    "list of figures": "toc_entry",
    "abbreviations": "toc_entry",
    "list of abbreviations": "toc_entry",
    "acknowledgement": "declaration",
    "acknowledgements": "declaration",
    "acknowledgments": "declaration",
    "keywords": "keywords",
    "signature record": "signature",
}

_BODY_START_HEADINGS = {
    "abstract",
    "introduction",
    "1. introduction",
    "chapter 1",
    "executive summary",
    "overview",
}

_CAPTION_RE = re.compile(
    r"^(figure|fig\.|table|tbl\.|equation|eq\.)\s*\d+[\.:]?\s*",
    re.IGNORECASE,
)

_NUMBERED_HEADING_RE = re.compile(r"^\d+(\.\d+)*\.?\s+[A-Z][^\.\n]{1,80}$")

# TOC lines with dot leaders ("1. Introduction . . . . . 2") or trailing page roman/arabic numerals
_TOC_LEADER_RE = re.compile(r"(?:\.\s*){4,}\s*(?:[ivxlcdm]+|\d+)\s*$", re.IGNORECASE)
_TOC_TAB_PAGE_RE = re.compile(r"\t+\s*(?:[ivxlcdm]+|\d+)\s*$", re.IGNORECASE)

# Signatures, blank fill-in lines, date/place stubs
_SIGNATURE_RE = re.compile(
    r"(?:_{5,}|^\s*(?:date|place|signature|examiner|guide|mentor|hod|head of department)\s*[:&]|"
    r"\bexaminer\s+name\s*&\s*signature\b)",
    re.IGNORECASE,
)

# Standalone equations (when not wrapped in OOXML m:oMath)
_EQUATION_RE = re.compile(
    r"^[A-Za-z][A-Za-z0-9_()\s]{0,20}\s*=\s*[-+A-Za-z0-9_()\s*/^√∑∫±≤≥≠.,]+$"
)

# Placeholder instructions or previously generated suggestions
_PLACEHOLDER_RE = re.compile(
    r"^(?:screenshot\s+placeholder|insert\s+a\s+screenshot|placeholder\s*\d*|todo:|tbd\b|"
    r"the\s+spaces?\s+below\s+are\s+placeholders?)",
    re.IGNORECASE,
)

_PREV_SUGGESTION_PREFIX_RE = re.compile(
    r"^\s*\[(?:humanised|humanized|suggested|revised|ai\s+suggestion)\]",
    re.IGNORECASE,
)

_DECLARATION_BODY_RE = re.compile(
    r"\b(?:hereby\s+declare|properly\s+cited\s+and\s+referenced\s+every\s+source|"
    r"bonafide\s+work|partial\s+fulfillment\s+of\s+the\s+requirements)\b",
    re.IGNORECASE,
)

_CERTIFICATE_BODY_RE = re.compile(
    r"\b(?:this\s+is\s+to\s+certify\s+that|certified\s+that\s+the\s+project)\b",
    re.IGNORECASE,
)


def _extract_dominant_run_style(paragraph: Paragraph) -> RunStyle:
    """Capture the most common character formatting weighted by text length."""
    font_names: Counter[str] = Counter()
    font_sizes: Counter[float] = Counter()
    bold_counts: Counter[bool] = Counter()
    italic_counts: Counter[bool] = Counter()
    colors: Counter[str] = Counter()

    for run in paragraph.runs:
        length = len(run.text.strip())
        if length == 0:
            continue
        if run.font.name:
            font_names[run.font.name] += length
        if run.font.size is not None:
            font_sizes[round(run.font.size.pt, 1)] += length
        if run.bold is not None:
            bold_counts[bool(run.bold)] += length
        if run.italic is not None:
            italic_counts[bool(run.italic)] += length
        if run.font.color is not None and run.font.color.rgb is not None:
            colors[str(run.font.color.rgb)] += length

    return RunStyle(
        font_name=font_names.most_common(1)[0][0] if font_names else None,
        font_size_pt=font_sizes.most_common(1)[0][0] if font_sizes else None,
        bold=bold_counts.most_common(1)[0][0] if bold_counts else None,
        italic=italic_counts.most_common(1)[0][0] if italic_counts else None,
        color_rgb=colors.most_common(1)[0][0] if colors else None,
    )


def _visible_paragraph_text(paragraph: Paragraph) -> str:
    """Extract complete visible paragraph text including <w:t> nodes inside hyperlinks and fields."""
    parts: list[str] = []
    for node in paragraph._p.iter(f"{_W_NS}t"):
        if node.text:
            parts.append(node.text)
    text = "".join(parts).strip()
    return text if text else paragraph.text.strip()
def _has_list_numbering(paragraph: Paragraph) -> bool:
    p_pr = paragraph._p.pPr
    return p_pr is not None and p_pr.numPr is not None


def _has_equation_xml(paragraph: Paragraph) -> bool:
    """Return True if the paragraph contains Word OOXML math elements (m:oMath / m:oMathPara)."""
    for el in paragraph._p.iter():
        if el.tag in (f"{_M_NS}oMath", f"{_M_NS}oMathPara"):
            return True
    return False


def _has_toc_field_xml(paragraph: Paragraph) -> bool:
    """Return True if the paragraph contains Word TOC or PAGEREF field instructions."""
    for el in paragraph._p.iter():
        if el.tag == f"{_W_NS}instrText" and el.text:
            instr = el.text.upper()
            if "TOC" in instr or "PAGEREF" in instr:
                return True
        if el.tag == f"{_W_NS}fldSimple":
            instr = (el.get(f"{_W_NS}instr") or "").upper()
            if "TOC" in instr or "PAGEREF" in instr:
                return True
    return False


def _has_protected_inline_xml(paragraph: Paragraph) -> bool:
    """Detect hyperlinks, Word fields, citations, cross-references, bookmarks, or numbering."""
    if _has_list_numbering(paragraph):
        return True
    for el in paragraph._p.iter():
        tag = el.tag
        if tag in (
            f"{_W_NS}hyperlink",
            f"{_W_NS}fldSimple",
            f"{_W_NS}fldChar",
            f"{_W_NS}bookmarkStart",
        ):
            return True
    return False


def _is_previous_suggestion_paragraph(paragraph: Paragraph, text: str) -> bool:
    """Detect paragraphs previously inserted by earlier humaniser review runs."""
    if _PREV_SUGGESTION_PREFIX_RE.match(text):
        return True
    # Earlier insert_after runs styled paragraphs with navy #1B365D text + #3B6EA5 left border
    p_pr = paragraph._p.pPr
    has_tool_border = False
    if p_pr is not None:
        p_bdr = p_pr.find(f"{_W_NS}pBdr")
        if p_bdr is not None:
            left = p_bdr.find(f"{_W_NS}left")
            if left is not None and (left.get(f"{_W_NS}color") or "").upper() == "3B6EA5":
                has_tool_border = True
    colors = {
        str(r.font.color.rgb).upper()
        for r in paragraph.runs
        if r.font.color is not None and r.font.color.rgb is not None
    }
    return has_tool_border and ("1B365D" in colors)


def _normalize_heading_key(text: str) -> str:
    """Strip numbering prefix like 'A. ' or '1.2 ' and punctuation for heading matching."""
    cleaned = text.strip().lower().rstrip(":")
    cleaned = re.sub(r"^(?:[a-z]\.|[ivxlcdm]+\.|\d+(?:\.\d+)*\.?)\s+", "", cleaned)
    return cleaned.strip()


def _infer_heading_level(paragraph: Paragraph, text: str) -> int:
    """Infer hierarchical heading level (1 = top section, 2 = subsection, 3 = sub-subsection, etc.)."""
    # Authoritative multi-level numeric prefixes ("5.4 ...", "2.3.1 ...") override flattened Word styles
    # (authors frequently leave "5.4 Subheading" styled as Heading 1).
    m_multi = re.match(r"^\s*(\d+(?:\.\d+)+)\.?\s+\S", text)
    if m_multi:
        depth = len([seg for seg in m_multi.group(1).split(".") if seg])
        return max(2, min(6, depth))

    style_name = (paragraph.style.name if paragraph.style else "") or ""
    m_style = re.search(r"heading\s*(\d+)", style_name, re.IGNORECASE)
    if m_style:
        return max(1, min(6, int(m_style.group(1))))
    if "title" in style_name.lower() and "subtitle" not in style_name.lower():
        return 1
    if "subtitle" in style_name.lower():
        return 2

    # Single-level numbered headings ("5. Methodology") -> 1
    if re.match(r"^\s*\d+\.?\s+\S", text):
        return 1
    # Roman numeral top-level headings ("I. Introduction") vs lettered subheadings ("A. Setup")
    if re.match(r"^\s*[IVXLCDM]+\.\s+[A-Z]", text):
        return 1
    if re.match(r"^\s*[A-Z]\.\s+[A-Z]", text):
        return 2
    return 1


def _classify_paragraph(
    paragraph: Paragraph,
    text: str,
    *,
    in_references: bool,
    active_skip_section: BlockType | None,
    seen_body_start: bool,
) -> tuple[BlockType, bool, BlockType | None, bool]:
    """Classify a DOCX paragraph and maintain section-level skip state."""
    if not text:
        return "empty", in_references, active_skip_section, seen_body_start

    style_name = (paragraph.style.name if paragraph.style else "Normal") or "Normal"
    style_lower = style_name.lower()
    word_count = len(text.split())

    # 1. Previously generated suggestions (Amendment 10)
    if _is_previous_suggestion_paragraph(paragraph, text):
        return "previous_suggestion", in_references, active_skip_section, seen_body_start

    # 2. Equations (OOXML math or formula lines)
    if _has_equation_xml(paragraph):
        return "equation", in_references, active_skip_section, seen_body_start

    # 3. Word TOC field XML or dot-leader TOC lines
    if _has_toc_field_xml(paragraph) or "toc" in style_lower or _TOC_LEADER_RE.search(text) or _TOC_TAB_PAGE_RE.search(text):
        return "toc_entry", in_references, active_skip_section, seen_body_start

    is_heading_style = any(k in style_lower for k in ("heading", "title", "subtitle"))
    norm_exact = text.strip().lower().rstrip(":")
    norm_key = _normalize_heading_key(text)

    # 4. Reference section entry
    if (norm_exact in _REFERENCE_HEADINGS or norm_key in _REFERENCE_HEADINGS) and word_count <= 4:
        return "heading", True, None, True

    # 5. Special non-body section headings (Declaration, Certificate, TOC, List of Tables/Figures, Keywords, Signature Record)
    if word_count <= 5 and (norm_exact in _SKIP_SECTION_HEADINGS or norm_key in _SKIP_SECTION_HEADINGS):
        skip_kind = _SKIP_SECTION_HEADINGS.get(norm_exact) or _SKIP_SECTION_HEADINGS[norm_key]
        return "heading", False, skip_kind, seen_body_start

    # 6. Body start headings (Abstract, 1. Introduction, etc.) exit front-matter / skip sections
    if is_heading_style or (word_count <= 10 and _NUMBERED_HEADING_RE.match(text)):
        if norm_exact in _BODY_START_HEADINGS or norm_key in _BODY_START_HEADINGS:
            return "heading", False, None, True
        if in_references and any(k in norm_key for k in ("appendix", "supplementary")):
            return "heading", False, None, True
        if not in_references:
            return "heading", False, None, True

    # 7. Signature lines always classify as 'signature' (even inside Declaration / Certificate)
    if _SIGNATURE_RE.search(text):
        return "signature", in_references, active_skip_section, seen_body_start

    # 8. Inside References section
    if in_references:
        return "reference", True, None, seen_body_start

    # 9. Inside a non-body section (Declaration, Certificate, TOC, List of Tables, Keywords, Signature Record)
    if active_skip_section is not None:
        return active_skip_section, False, active_skip_section, seen_body_start

    # 10. Direct pattern detections even without an explicit section heading
    if _CERTIFICATE_BODY_RE.search(text):
        return "certificate", False, active_skip_section, seen_body_start
    if _DECLARATION_BODY_RE.search(text):
        return "declaration", False, active_skip_section, seen_body_start
    if _PLACEHOLDER_RE.match(text):
        return "placeholder", False, active_skip_section, seen_body_start
    if word_count <= 10 and text.isupper() and any(c.isalpha() for c in text):
        return "heading", False, active_skip_section, seen_body_start
    if _CAPTION_RE.match(text) or "caption" in style_lower:
        return "caption", False, active_skip_section, seen_body_start
    if "footnote" in style_lower or "endnote" in style_lower:
        return "footnote", False, active_skip_section, seen_body_start
    if text.lower().startswith("keywords:"):
        return "keywords", False, active_skip_section, seen_body_start
    if word_count <= 14 and _EQUATION_RE.match(text):
        return "equation", False, active_skip_section, seen_body_start
    if "list" in style_lower or _has_list_numbering(paragraph):
        return "list_item", False, active_skip_section, seen_body_start

    # 10. Cover page / front-matter lines before Abstract/Introduction if very short or institutional
    if not seen_body_start and word_count < 16:
        return "front_matter", False, active_skip_section, seen_body_start

    return "body", False, None, seen_body_start


def read_docx(path: str | Path, config: HumaniserConfig) -> DocumentModel:
    """Extract all body-level paragraphs from a DOCX file into a DocumentModel."""
    doc_path = Path(path)
    if not doc_path.exists():
        raise FileNotFoundError(f"Input document not found: {doc_path}")
    if doc_path.suffix.lower() != ".docx":
        raise ValueError(
            f"Only .docx files are supported currently; received: {doc_path.suffix}"
        )

    doc = Document(str(doc_path))
    blocks: list[DocumentBlock] = []
    in_references = False
    active_skip_section: BlockType | None = None
    seen_body_start = False
    current_section = ""
    heading_stack: list[tuple[int, str]] = []

    # If the document has no front-matter headings (like a plain 3-paragraph doc), treat body as started immediately
    has_formal_front_matter = any(
        (p.text.strip().lower().rstrip(":") in _SKIP_SECTION_HEADINGS)
        for p in doc.paragraphs[:60]
    )
    if not has_formal_front_matter:
        seen_body_start = True

    para_section_paths: dict[int, tuple[str, list[str]]] = {}

    for idx, para in enumerate(doc.paragraphs):
        raw_text = _visible_paragraph_text(para)
        block_type, in_references, active_skip_section, seen_body_start = _classify_paragraph(
            para,
            raw_text,
            in_references=in_references,
            active_skip_section=active_skip_section,
            seen_body_start=seen_body_start,
        )
        style_name = (para.style.name if para.style else "Normal") or "Normal"
        run_style = _extract_dominant_run_style(para)
        has_prot_xml = _has_protected_inline_xml(para)

        if block_type == "heading" and raw_text:
            h_level = _infer_heading_level(para, raw_text)
            while heading_stack and heading_stack[-1][0] >= h_level:
                heading_stack.pop()
            heading_stack.append((h_level, raw_text))
            current_section = raw_text

        sec_level = heading_stack[-1][0] if heading_stack else 0
        sec_path = [title for _, title in heading_stack]
        para_section_paths[idx] = (current_section, list(sec_path))

        word_count = len(raw_text.split())
        should_humanise = False
        skip_reason: str | None = None

        if block_type == "body":
            if word_count < config.min_paragraph_words:
                skip_reason = f"too_short ({word_count} words < {config.min_paragraph_words})"
            else:
                should_humanise = True
        elif block_type == "list_item" and config.humanise_list_items:
            if word_count < config.min_paragraph_words:
                skip_reason = f"too_short ({word_count} words)"
            else:
                should_humanise = True
        else:
            skip_reason = f"block_type:{block_type}"

        blocks.append(
            DocumentBlock(
                block_id=f"p_{idx:04d}",
                paragraph_index=idx,
                block_type=block_type,
                text=raw_text,
                style_name=style_name,
                section_title=current_section,
                section_level=sec_level,
                section_path=sec_path,
                run_style=run_style,
                has_protected_xml=has_prot_xml,
                should_humanise=should_humanise,
                skip_reason=skip_reason,
            )
        )

    # Map every DOCX table to its exact enclosing section_path in body XML order
    section_tables: list[dict[str, object]] = []
    p_cursor = 0
    t_cursor = 0
    cur_tbl_sec = ""
    cur_tbl_path: list[str] = []
    for child in doc.element.body.iterchildren():
        if child.tag == f"{_W_NS}p":
            if p_cursor in para_section_paths:
                cur_tbl_sec, cur_tbl_path = para_section_paths[p_cursor]
            p_cursor += 1
        elif child.tag == f"{_W_NS}tbl":
            if t_cursor < len(doc.tables):
                tbl = doc.tables[t_cursor]
                rows_text: list[list[str]] = []
                flat_cells: list[str] = []
                for row in tbl.rows:
                    cells = [" ".join(c.text.split()) for c in row.cells]
                    rows_text.append(cells)
                    flat_cells.extend(c for c in cells if c)
                section_tables.append(
                    {
                        "table_index": t_cursor,
                        "section_title": cur_tbl_sec,
                        "section_path": list(cur_tbl_path),
                        "text": " ".join(flat_cells),
                        "row_count": len(rows_text),
                    }
                )
            t_cursor += 1

    # Extract global abbreviation glossary from tables, headings, paragraphs & dedicated abbreviation sections
    abbr_glossary: dict[str, str] = {}
    abbr_paren_re = re.compile(
        r"\b([A-Za-z][A-Za-z\-]+(?:\s+(?:and|of|for|the|in|to|on|&|[A-Za-z][A-Za-z\-]+)){1,7})\s*\(([A-Z]{2,8})\)"
    )
    abbr_colon_re = re.compile(r"^\s*([A-Z]{2,8})\s*[:\-–—]\s*([A-Z][A-Za-z\s,&/()-]{3,80})$")
    _abbr_connectors = {"and", "of", "for", "the", "in", "to", "on", "&", "with", "by"}

    def _align_expansion_to_abbr(raw_phrase: str, abbr: str) -> str | None:
        """Trim leading unrelated words and verify initial-letter alignment (fixes 'Department of Artificial Intelligence (AI)')."""
        tokens = raw_phrase.strip().split()
        if not tokens or not abbr.isalpha() or len(abbr) < 2:
            return None
        abbr_up = abbr.upper()
        # Try every possible suffix starting at a word whose first letter (or 'Ex'->'X') matches abbr[0]
        best: str | None = None
        for start in range(len(tokens) - 1, -1, -1):
            w0 = tokens[start]
            if w0.lower() in _abbr_connectors:
                continue
            w0_up = w0.upper()
            starts_ok = w0_up.startswith(abbr_up[0]) or (abbr_up[0] == "X" and w0_up.startswith("EX"))
            if not starts_ok:
                continue
            cand_tokens = tokens[start:]
            sig_words = [t for t in cand_tokens if t.lower() not in _abbr_connectors]
            if len(sig_words) < max(2, len(abbr_up) - 1) or len(sig_words) > len(abbr_up) + 2:
                continue
            # Check ordered letter match against significant words
            ai = 0
            for sw in sig_words:
                if ai >= len(abbr_up):
                    break
                sw_up = sw.upper()
                if sw_up.startswith(abbr_up[ai]) or (abbr_up[ai] == "X" and sw_up.startswith("EX")):
                    ai += 1
                    # Also handle hyphenated or compound words contributing 2 initials (e.g., "Cross-Validation")
                    if "-" in sw_up and ai < len(abbr_up):
                        for part in sw_up.split("-")[1:]:
                            if ai < len(abbr_up) and part.startswith(abbr_up[ai]):
                                ai += 1
            if ai == len(abbr_up) and len(sig_words) <= len(abbr_up) + 1:
                best = " ".join(cand_tokens).strip()
                break
        return best

    # 1. Tables (recognizes 2-column Abbreviation|Meaning tables + inline Full Form (ABBR) in any cell)
    for tbl in doc.tables:
        if not tbl.rows:
            continue
        header_cells = [c.text.strip().lower() for c in tbl.rows[0].cells]
        is_abbr_table = (
            len(header_cells) >= 2
            and any(k in header_cells[0] for k in ("abbr", "acronym", "term", "short"))
            and any(k in header_cells[1] for k in ("meaning", "expansion", "definition", "full", "description"))
        )
        for r_idx, row in enumerate(tbl.rows):
            cells = [" ".join(c.text.split()) for c in row.cells]
            if is_abbr_table and r_idx > 0 and len(cells) >= 2:
                k, v = cells[0].strip(), cells[1].strip()
                if re.fullmatch(r"[A-Z]{2,8}", k) and len(v) >= 3:
                    abbr_glossary.setdefault(k, v)
            for cell_txt in cells:
                for full_form, abbr in abbr_paren_re.findall(cell_txt):
                    aligned = _align_expansion_to_abbr(full_form, abbr)
                    if aligned:
                        abbr_glossary.setdefault(abbr, aligned)
                m_col = abbr_colon_re.match(cell_txt)
                if m_col:
                    abbr_glossary.setdefault(m_col.group(1), m_col.group(2).strip())

    # 2. Paragraphs, headings, and dedicated Abbreviations sections
    for b in blocks:
        if not b.text:
            continue
        for full_form, abbr in abbr_paren_re.findall(b.text):
            aligned = _align_expansion_to_abbr(full_form, abbr)
            if aligned:
                abbr_glossary.setdefault(abbr, aligned)
        m_col = abbr_colon_re.match(b.text)
        if m_col:
            abbr_glossary.setdefault(m_col.group(1), m_col.group(2).strip())

    core = doc.core_properties
    metadata = {
        "title": core.title or "",
        "author": core.author or "",
        "total_paragraphs": len(blocks),
        "target_paragraphs": sum(1 for b in blocks if b.should_humanise),
        "table_count": len(doc.tables),
        "abbreviations": abbr_glossary,
        "section_tables": section_tables,
    }
    return DocumentModel(source_path=str(doc_path), blocks=blocks, metadata=metadata)
