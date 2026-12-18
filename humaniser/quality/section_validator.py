"""Phase 9: Section-level consistency validation (review flags ONLY — never auto-rewrites sections)."""

from __future__ import annotations

import re
from typing import Any

from humaniser.config import HumaniserConfig
from humaniser.protect.masker import mask_protected_spans
from humaniser.quality.metrics import semantic_similarity
from humaniser.semantic.entailment import score_entailment_pairs
from humaniser.structure.models import DocumentBlock, DocumentModel

_ABBR_DEF_RE = re.compile(r"\b[A-Z][A-Za-z]+(?:\s+(?:and|of|for|the|[A-Z][A-Za-z]+)){1,5}\s*\(([A-Z]{2,8})\)")
_ABBR_USE_RE = re.compile(r"\b([A-Z]{2,6})\b")
_SECTION_REF_RE = re.compile(r"\b(?:Section|Chapter)\s+(\d+(?:\.\d+)?)\b", re.IGNORECASE)
_COMMON_WELL_KNOWN_ABBRS = {"PDF", "URL", "API", "HTML", "JSON", "XML", "CSV", "HTTP", "HTTPS", "CPU", "GPU", "RAM", "USB", "UI", "UX", "ID", "AI", "ML", "II", "III", "IV"}

# Known technical naming variant pairs that indicate inconsistent terminology across a section
_TERM_VARIANT_GROUPS: list[tuple[str, list[str]]] = [
    ("tally_xml_naming", ["TallyPrime XML", "Tally XML"]),
    ("ocr_engine_naming", ["PaddleOCR", "Tesseract OCR", "EasyOCR"]),
    ("pdf_parser_naming", ["PDF.js", "PyMuPDF"]),
    ("coord_naming", ["x-y coordinates", "x-y positions", "bounding-box coordinates"]),
]


def _effective_text(block: DocumentBlock) -> str:
    if block.approval_status in ("approved", "pending", "needs_review") and block.humanised_text:
        return block.humanised_text
    return block.text


def validate_sections(
    model: DocumentModel,
    config: HumaniserConfig,
) -> list[dict[str, Any]]:
    """Inspect each section holistically and return review flags (never mutates text)."""
    findings: list[dict[str, Any]] = []

    # Collect defined abbreviations from global document metadata (tables + headings + paragraphs + abbreviation sections)
    defined_abbrs: set[str] = set(_COMMON_WELL_KNOWN_ABBRS)
    defined_abbrs.update(model.metadata.get("abbreviations", {}).keys())
    reported_undefined_abbrs: set[str] = set()
    heading_numbers: set[str] = set()
    for blk in model.blocks:
        if blk.block_type == "heading":
            m_num = re.match(r"^(\d+(?:\.\d+)?)\b", blk.text.strip())
            if m_num:
                heading_numbers.add(m_num.group(1))
        for abbr in _ABBR_DEF_RE.findall(blk.text):
            defined_abbrs.add(abbr)
        if blk.block_type == "toc_entry" and "abbreviations" in blk.section_title.lower():
            for abbr in _ABBR_USE_RE.findall(blk.text):
                defined_abbrs.add(abbr)

    # Group target paragraphs by section
    by_section: dict[str, list[DocumentBlock]] = {}
    for blk in model.target_blocks:
        by_section.setdefault(blk.section_title or "Body", []).append(blk)

    for sec_title, blocks in by_section.items():
        texts = [_effective_text(b) for b in blocks]
        sec_joined = " ".join(texts)

        # 1. Repeated explanations & missing transitions between consecutive blocks (list-item aware!)
        for i in range(len(blocks) - 1):
            t1, t2 = texts[i], texts[i + 1]
            is_list_boundary = (blocks[i].block_type == "list_item") or (blocks[i + 1].block_type == "list_item")
            sim, _ = semantic_similarity(t1, t2, config)
            if sim >= 0.82:
                findings.append(
                    {
                        "section": sec_title,
                        "kind": "repeated_explanation",
                        "severity": "review",
                        "blocks": [blocks[i].block_id, blocks[i + 1].block_id],
                        "confidence": round(sim, 2),
                        "message": (
                            f"Blocks {blocks[i].block_id} and {blocks[i + 1].block_id} have high overlap "
                            f"(sim={sim:.2f}); check for redundant explanation."
                        ),
                    }
                )
            elif sim < 0.18 and not is_list_boundary:
                # Independent list/bullet items do NOT require prose transitions between consecutive bullets
                findings.append(
                    {
                        "section": sec_title,
                        "kind": "missing_transition",
                        "severity": "info",
                        "blocks": [blocks[i].block_id, blocks[i + 1].block_id],
                        "confidence": round(1.0 - sim, 2),
                        "message": (
                            f"Low topical link between {blocks[i].block_id} and {blocks[i + 1].block_id} "
                            f"(sim={sim:.2f}); consider adding a contextual transition."
                        ),
                    }
                )

            # 2. Cross-paragraph contradiction check when consecutive paragraphs share entities
            e1 = set(mask_protected_spans(t1).entities.keys())
            e2 = set(mask_protected_spans(t2).entities.keys())
            shared = e1 & e2
            if shared and config.use_nli:
                sc = score_entailment_pairs([(t1, t2)], config)[0]
                if sc.contradiction >= config.nli_contradiction_fail:
                    findings.append(
                        {
                            "section": sec_title,
                            "kind": "section_contradiction",
                            "severity": "warn",
                            "blocks": [blocks[i].block_id, blocks[i + 1].block_id],
                            "confidence": round(sc.contradiction, 2),
                            "message": (
                                f"Possible contradiction between {blocks[i].block_id} and {blocks[i + 1].block_id} "
                                f"on shared entities ({', '.join(sorted(shared)[:3])}; p_contra={sc.contradiction:.2f})."
                            ),
                        }
                    )

        # 3. Terminology inconsistency inside a section
        for group_name, variants in _TERM_VARIANT_GROUPS:
            present = [v for v in variants if re.search(rf"(?<!\w){re.escape(v)}(?!\w)", sec_joined)]
            if len(present) >= 2:
                findings.append(
                    {
                        "section": sec_title,
                        "kind": "terminology_inconsistency",
                        "severity": "review",
                        "blocks": [b.block_id for b in blocks],
                        "confidence": 0.90,
                        "message": (
                            f"Mixed terminology ({group_name}) inside '{sec_title}': "
                            f"uses both {', '.join(present)}."
                        ),
                    }
                )

        # 4. Unexplained abbreviations (report each genuinely undefined abbreviation ONCE at first occurrence!)
        for blk, txt in zip(blocks, texts):
            unexplained = []
            for abbr in sorted(set(_ABBR_USE_RE.findall(txt))):
                if abbr not in defined_abbrs and abbr not in reported_undefined_abbrs and len(abbr) >= 3:
                    unexplained.append(abbr)
                    reported_undefined_abbrs.add(abbr)
            if unexplained:
                findings.append(
                    {
                        "section": sec_title,
                        "kind": "unexplained_abbreviation",
                        "severity": "info",
                        "blocks": [blk.block_id],
                        "confidence": 0.75,
                        "message": f"Abbreviation(s) {', '.join(unexplained[:4])} first used in {blk.block_id} without an expansion in tables or text.",
                    }
                )

            # 5. Broken section cross-references (e.g. "Section 9" when no Section 9 exists)
            for ref_num in _SECTION_REF_RE.findall(txt):
                if heading_numbers and ref_num not in heading_numbers and ref_num.split(".")[0] not in heading_numbers:
                    findings.append(
                        {
                            "section": sec_title,
                            "kind": "invalid_section_reference",
                            "severity": "warn",
                            "blocks": [blk.block_id],
                            "confidence": 0.95,
                            "message": f"{blk.block_id} references 'Section {ref_num}', which does not match any document heading.",
                        }
                    )

    return findings
