"""XML-safe DOCX writer preserving hyperlinks, fields, citations, cross-references, formatting & numbering (v3)."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from docx.text.paragraph import Paragraph

from humaniser.config import HumaniserConfig
from humaniser.structure.models import DocumentBlock, DocumentModel, RunStyle

_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _build_styled_run_element(
    text: str,
    run_style: RunStyle,
    *,
    accent_inserted: bool = False,
) -> OxmlElement:
    """Construct a <w:r> element with captured font/size/bold/italic/color properties."""
    r = OxmlElement("w:r")
    r_pr = OxmlElement("w:rPr")
    has_pr = False

    if run_style.font_name:
        r_fonts = OxmlElement("w:rFonts")
        r_fonts.set(qn("w:ascii"), run_style.font_name)
        r_fonts.set(qn("w:hAnsi"), run_style.font_name)
        r_pr.append(r_fonts)
        has_pr = True
    if run_style.font_size_pt:
        half_pts = str(int(round(run_style.font_size_pt * 2)))
        sz = OxmlElement("w:sz")
        sz.set(qn("w:val"), half_pts)
        sz_cs = OxmlElement("w:szCs")
        sz_cs.set(qn("w:val"), half_pts)
        r_pr.append(sz)
        r_pr.append(sz_cs)
        has_pr = True
    if run_style.bold:
        r_pr.append(OxmlElement("w:b"))
        has_pr = True
    if run_style.italic:
        r_pr.append(OxmlElement("w:i"))
        has_pr = True

    if accent_inserted:
        color = OxmlElement("w:color")
        color.set(qn("w:val"), "1B365D")
        r_pr.append(color)
        has_pr = True
    elif run_style.color_rgb and len(run_style.color_rgb) == 6:
        color = OxmlElement("w:color")
        color.set(qn("w:val"), run_style.color_rgb)
        r_pr.append(color)
        has_pr = True

    if has_pr:
        r.append(r_pr)

    t = OxmlElement("w:t")
    if text.startswith(" ") or text.endswith(" "):
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    t.text = text
    r.append(t)
    return r


def _apply_run_style(
    paragraph: Paragraph,
    text: str,
    run_style: RunStyle,
    *,
    accent_inserted: bool = False,
) -> None:
    run = paragraph.add_run(text)
    if run_style.font_name:
        run.font.name = run_style.font_name
    if run_style.font_size_pt:
        run.font.size = Pt(run_style.font_size_pt)
    if run_style.bold is not None:
        run.bold = run_style.bold
    if run_style.italic is not None:
        run.italic = run_style.italic

    if accent_inserted:
        run.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)
    elif run_style.color_rgb and len(run_style.color_rgb) == 6:
        try:
            run.font.color.rgb = RGBColor.from_string(run_style.color_rgb)
        except ValueError:
            pass


def _add_subtle_left_border(paragraph: Paragraph) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    p_bdr = OxmlElement("w:pBdr")
    left = OxmlElement("w:left")
    left.set(qn("w:val"), "single")
    left.set(qn("w:sz"), "12")
    left.set(qn("w:space"), "8")
    left.set(qn("w:color"), "3B6EA5")
    p_bdr.append(left)
    p_pr.append(p_bdr)
    paragraph.paragraph_format.left_indent = Inches(0.2)


def _insert_paragraph_after(
    anchor: Paragraph,
    text: str,
    style_name: str,
    run_style: RunStyle,
    *,
    style_differently: bool,
) -> Paragraph:
    new_p_elem = OxmlElement("w:p")
    anchor._p.addnext(new_p_elem)
    new_para = Paragraph(new_p_elem, anchor._parent)
    try:
        new_para.style = style_name
    except KeyError:
        pass
    if anchor.alignment is not None:
        new_para.alignment = anchor.alignment
    _apply_run_style(new_para, text, run_style, accent_inserted=style_differently)
    if style_differently:
        _add_subtle_left_border(new_para)
    return new_para


def _visible_text_of_elements(elements: list[Any]) -> str:
    """Concatenate all <w:t> text inside a list of OOXML elements."""
    parts: list[str] = []
    for el in elements:
        for node in el.iter(f"{_W_NS}t"):
            if node.text:
                parts.append(node.text)
    return "".join(parts)


def _extract_protected_inline_groups(paragraph: Paragraph) -> tuple[list[tuple[str, list[Any]]], list[Any]]:
    """Extract inline hyperlinks, fldSimple, and complex fldChar field groups plus bookmarks.

    Returns:
      - protected_inline: list of (visible_display_text, [deepcopied XML elements])
      - non_text_anchors: list of preserved bookmark/comment elements (bookmarkStart/End)
    """
    p_el = paragraph._p
    children = list(p_el)

    protected_inline: list[tuple[str, list[Any]]] = []
    non_text_anchors: list[Any] = []

    i = 0
    while i < len(children):
        child = children[i]
        tag = child.tag

        if tag == f"{_W_NS}pPr":
            i += 1
            continue

        if tag in (f"{_W_NS}bookmarkStart", f"{_W_NS}bookmarkEnd", f"{_W_NS}commentRangeStart", f"{_W_NS}commentRangeEnd"):
            non_text_anchors.append(deepcopy(child))
            i += 1
            continue

        if tag in (f"{_W_NS}hyperlink", f"{_W_NS}fldSimple"):
            vis = _visible_text_of_elements([child])
            protected_inline.append((vis, [deepcopy(child)]))
            i += 1
            continue

        # Detect start of a complex Word field (<w:r><w:fldChar w:fldCharType="begin"/></w:r> ... end)
        if tag == f"{_W_NS}r":
            fld_char = child.find(f"{_W_NS}fldChar")
            if fld_char is not None and fld_char.get(f"{_W_NS}fldCharType") == "begin":
                group = [deepcopy(child)]
                depth = 1
                j = i + 1
                while j < len(children) and depth > 0:
                    nxt = children[j]
                    group.append(deepcopy(nxt))
                    for fc in nxt.iter(f"{_W_NS}fldChar"):
                        ftype = fc.get(f"{_W_NS}fldCharType")
                        if ftype == "begin":
                            depth += 1
                        elif ftype == "end":
                            depth -= 1
                    j += 1
                vis = _visible_text_of_elements(group)
                protected_inline.append((vis, group))
                i = j
                continue

        i += 1

    return protected_inline, non_text_anchors


def _replace_paragraph_text_preserving_xml(
    paragraph: Paragraph,
    new_text: str,
    run_style: RunStyle,
) -> bool:
    """Replace text inside a paragraph while preserving w:pPr, numbering, bookmarks, hyperlinks & Word fields.

    If an inline hyperlink or Word field's display text cannot be matched safely inside `new_text`,
    the original paragraph XML is left completely untouched and False is returned.
    """
    p_el = paragraph._p
    protected_inline, non_text_anchors = _extract_protected_inline_groups(paragraph)

    # Locate each protected inline element's visible text sequentially inside new_text
    segments: list[tuple[str, Any]] = []  # ("text", str) or ("xml", [elements])
    cursor = 0
    for vis_text, xml_nodes in protected_inline:
        if not vis_text:
            # Zero-width field (e.g., hidden XE/TC index field): attach safely at current cursor
            segments.append(("xml", xml_nodes))
            continue
        pos = new_text.find(vis_text, cursor)
        if pos == -1:
            # Safety rule (Amendment 5): NEVER destroy a hyperlink, citation field, or cross-reference!
            return False
        if pos > cursor:
            segments.append(("text", new_text[cursor:pos]))
        segments.append(("xml", xml_nodes))
        cursor = pos + len(vis_text)

    if cursor < len(new_text):
        segments.append(("text", new_text[cursor:]))

    # Clear all non-pPr children of <w:p> (preserving <w:pPr>, style, alignment, numbering <w:numPr>)
    for child in list(p_el):
        if child.tag != f"{_W_NS}pPr":
            p_el.remove(child)

    # Re-attach preserved bookmarks at start/end
    starts = [a for a in non_text_anchors if a.tag.endswith("Start")]
    ends = [a for a in non_text_anchors if a.tag.endswith("End")]

    for a in starts:
        p_el.append(a)

    for kind, payload in segments:
        if kind == "text" and payload:
            p_el.append(_build_styled_run_element(payload, run_style, accent_inserted=False))
        elif kind == "xml":
            for node in payload:
                p_el.append(node)

    for a in ends:
        p_el.append(a)

    return True


def _is_block_eligible_for_writeback(block: DocumentBlock) -> bool:
    """Enforce Amendments 1 & 12: NEVER write back a rejected or factually-invalid candidate."""
    if not block.should_humanise or not block.humanised_text:
        return False
    if block.approval_status != "approved":
        return False
    if block.factual_validation and not block.factual_validation.get("passed", False):
        return False
    return True


def write_docx(
    model: DocumentModel,
    output_path: str | Path,
    config: HumaniserConfig,
) -> Path:
    """Write ONLY approved, factually-validated paragraphs into a new DOCX copy (never overwrites source)."""
    src_resolved = Path(model.source_path).resolve()
    out = Path(output_path)
    if out.resolve() == src_resolved:
        raise ValueError(
            "Refusing to overwrite the original source DOCX file. Choose a separate output path."
        )
    out.parent.mkdir(parents=True, exist_ok=True)

    doc = Document(model.source_path)
    orig_paragraphs = list(doc.paragraphs)
    mode = config.normalized_writeback_mode()

    eligible_blocks = [b for b in model.blocks if _is_block_eligible_for_writeback(b)]

    if mode == "replace":
        for block in eligible_blocks:
            para = orig_paragraphs[block.paragraph_index]
            ok = _replace_paragraph_text_preserving_xml(
                para,
                block.humanised_text or block.text,
                block.run_style,
            )
            if not ok:
                # Safely kept original paragraph XML untouched because a protected field/hyperlink couldn't be spliced
                block.approval_status = "kept_original"
                block.quality_warnings.append(
                    "XML_PRESERVATION_GUARD: kept original paragraph to protect inline hyperlink/field."
                )

    elif mode == "insert_after":
        for block in eligible_blocks:
            anchor = orig_paragraphs[block.paragraph_index]
            final_text = f"{config.insert_prefix}{block.humanised_text}"
            _insert_paragraph_after(
                anchor=anchor,
                text=final_text,
                style_name=block.style_name,
                run_style=block.run_style,
                style_differently=config.style_inserted_differently,
            )

    elif mode == "append":
        doc.add_page_break()
        doc.add_heading("Revised Version", level=1)
        for block in eligible_blocks:
            p = doc.add_paragraph()
            try:
                p.style = block.style_name
            except KeyError:
                pass
            _apply_run_style(
                p,
                f"{config.insert_prefix}{block.humanised_text}",
                block.run_style,
                accent_inserted=False,
            )
    else:
        raise ValueError(f"Unsupported writeback_mode: {mode}")

    doc.save(str(out))
    return out
