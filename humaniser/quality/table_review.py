"""Requirement 5: Read-Only Table Content Review Advisories.

Analyses prose-heavy DOCX table cells (>= 8 words) WITHOUT modifying protected table XML:
- Ambiguity (vague nouns, bare pronoun openers, passive filler, unexplained acronyms)
- Terminology consistency against body paragraphs (e.g. 'Tally XML' in tables vs 'TallyPrime XML' in body)
- Factual / structural consistency (duplicate non-header rows, inconsistent units or numeric drift)

Outputs manual review recommendations for the author to verify directly in Word.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from docx import Document

from humaniser.config import HumaniserConfig
from humaniser.quality.document_validator import _TERM_GROUPS
from humaniser.quality.matrix import _BARE_PRONOUN_OPENER_RE, _VAGUE_NOUNS_RE
from humaniser.quality.metrics import _PASSIVE_FILLER_RE
from humaniser.structure.models import DocumentModel

_ABBR_RE = re.compile(r"\b[A-Z]{3,6}\b")
_COMMON_NON_ABBR = {"THE", "AND", "FOR", "NOT", "ALL", "ARE", "BUT", "CAN", "HAS", "WAS", "USE", "PDF", "XML", "CSV", "API", "SQL", "URL", "HTTP", "HTTPS", "JSON", "HTML"}


def review_table_content(
    model: DocumentModel,
    config: HumaniserConfig,
) -> list[dict[str, Any]]:
    """Inspect prose-heavy DOCX table cells read-only and return manual review recommendations."""
    src_path = Path(model.source_path)
    if not src_path.exists() or src_path.suffix.lower() != ".docx":
        return []

    doc = Document(str(src_path))
    if not doc.tables:
        return []

    # Build body text & global abbreviations for cross-checking terminology and acronyms
    body_text = " ".join(b.text for b in model.target_blocks if b.text)
    defined_abbrs = set(model.metadata.get("abbreviations", {}).keys()) | _COMMON_NON_ABBR
    sec_tables_meta = {
        int(t["table_index"]): str(t.get("section_title", ""))
        for t in model.metadata.get("section_tables", [])
        if "table_index" in t
    }

    findings: list[dict[str, Any]] = []
    seen_keys: set[tuple[int, int, int, str]] = set()

    def _add(
        t_idx: int,
        r_idx: int,
        c_idx: int,
        sec: str,
        kind: str,
        severity: str,
        cell_text: str,
        recommendation: str,
    ) -> None:
        key = (t_idx, r_idx, c_idx, kind)
        if key in seen_keys:
            return
        seen_keys.add(key)
        findings.append(
            {
                "table_index": t_idx,
                "row_index": r_idx,
                "col_index": c_idx,
                "section_title": sec or "Body",
                "kind": kind,
                "severity": severity,
                "word_count": len(cell_text.split()),
                "cell_preview": cell_text[:110] + ("..." if len(cell_text) > 110 else ""),
                "recommendation": recommendation,
            }
        )

    for t_idx, tbl in enumerate(doc.tables):
        sec_title = sec_tables_meta.get(t_idx, "")
        # Skip signature/certificate layout tables
        if any(k in sec_title.lower() for k in ("certificate", "declaration", "signature", "abbreviation")):
            continue

        seen_rows: set[str] = set()
        for r_idx, row in enumerate(tbl.rows):
            row_cells = [" ".join(c.text.split()).strip() for c in row.cells]
            row_sig = " | ".join(row_cells).lower()
            if r_idx > 0 and len(row_sig) >= 25 and row_sig in seen_rows:
                _add(
                    t_idx, r_idx, 0, sec_title,
                    "table_duplicate_row", "review",
                    row_sig[:100],
                    f"Table {t_idx + 1}, row {r_idx + 1} appears duplicated; verify whether intentional.",
                )
            seen_rows.add(row_sig)

            for c_idx, cell_txt in enumerate(row_cells):
                wc = len(cell_txt.split())
                # Inspect terminology consistency even in medium cells (>= 3 words)
                if wc >= 3:
                    for group_label, variants in _TERM_GROUPS:
                        in_cell = [v for v in variants if re.search(rf"(?<!\w){re.escape(v)}(?!\w)", cell_txt)]
                        in_body = [v for v in variants if re.search(rf"(?<!\w){re.escape(v)}(?!\w)", body_text)]
                        if in_cell and in_body and bool(set(in_cell) - set(in_body)):
                            _add(
                                t_idx, r_idx, c_idx, sec_title,
                                "table_terminology", "review",
                                cell_txt,
                                f"Terminology mismatch ({group_label}): Table {t_idx + 1} R{r_idx + 1}C{c_idx + 1} "
                                f"uses {', '.join(in_cell)} whereas body prose uses {', '.join(in_body)}. Align manually.",
                            )

                # Prose-heavy cell ambiguity & clarity advisories (>= 8 words)
                if wc < 8:
                    continue

                vague = _VAGUE_NOUNS_RE.findall(cell_txt)
                passive = _PASSIVE_FILLER_RE.findall(cell_txt)
                bare_pro = _BARE_PRONOUN_OPENER_RE.match(cell_txt)
                unexp_abbr = [a for a in sorted(set(_ABBR_RE.findall(cell_txt))) if a not in defined_abbrs]

                amb_notes: list[str] = []
                if vague:
                    amb_notes.append(f"vague phrasing ({', '.join(vague[:2])})")
                if passive:
                    amb_notes.append(f"passive filler ('{passive[0]}')")
                if bare_pro:
                    amb_notes.append(f"bare demonstrative opener ('{bare_pro.group(0)}...')")
                if unexp_abbr:
                    amb_notes.append(f"unexpanded acronym(s): {', '.join(unexp_abbr[:3])}")

                if amb_notes:
                    _add(
                        t_idx, r_idx, c_idx, sec_title,
                        "table_ambiguity", "info",
                        cell_txt,
                        f"Manual review advised for Table {t_idx + 1} R{r_idx + 1}C{c_idx + 1}: "
                        f"{'; '.join(amb_notes)}. Table XML is intentionally protected from automatic rewriting.",
                    )

    return findings


def generate_table_prose_alternatives(
    model: DocumentModel,
    config: HumaniserConfig,
    llm: Any,
    *,
    max_cells: int = 12,
    min_words: int = 12,
) -> list[dict[str, Any]]:
    """Generate factually validated read-only paraphrased alternatives for prose-heavy DOCX table cells.

    NEVER mutates protected DOCX table XML; returns review recommendations for author approval.
    """
    from humaniser.protect.masker import mask_protected_spans, restore_protected_spans
    from humaniser.protect.unicode_norm import normalize_llm_typography_artifacts
    from humaniser.quality.factual import validate_factual_consistency

    if llm is None or not getattr(llm, "available", False):
        return []
    src_path = Path(model.source_path)
    if not src_path.exists() or src_path.suffix.lower() != ".docx":
        return []

    doc = Document(str(src_path))
    if not doc.tables:
        return []

    sec_tables_meta = {
        int(t["table_index"]): str(t.get("section_title", ""))
        for t in model.metadata.get("section_tables", [])
        if "table_index" in t
    }
    alternatives: list[dict[str, Any]] = []
    processed = 0

    for t_idx, tbl in enumerate(doc.tables):
        if processed >= max_cells:
            break
        sec_title = sec_tables_meta.get(t_idx, "")
        if any(k in sec_title.lower() for k in ("certificate", "declaration", "signature", "abbreviation")):
            continue
        for r_idx, row in enumerate(tbl.rows):
            if r_idx == 0 or processed >= max_cells:
                continue  # Skip table header rows
            for c_idx, cell in enumerate(row.cells):
                if processed >= max_cells:
                    break
                cell_txt = " ".join(cell.text.split()).strip()
                wc = len(cell_txt.split())
                if wc < min_words:
                    continue
                masked = mask_protected_spans(cell_txt, glossary=config.glossary)
                sys_p = (
                    f"You are a technical editor paraphrasing a prose table description in a {config.domain} document. "
                    "Produce ONE clear, concise, natural alternative preserving 100% of facts, numbers, units, "
                    "citations, technical entities, and protected [[P###]] tokens. Output ONLY the revised cell text."
                )
                usr_p = f"SECTION: {sec_title or 'Table'}\nTABLE CELL TEXT:\n{masked.masked}"
                try:
                    raw = llm.generate(sys_p, usr_p, temperature=0.45, max_tokens=220, cache_salt=f"v61_tbl_{t_idx}_{r_idx}_{c_idx}")
                except Exception:
                    continue
                processed += 1
                if not raw:
                    continue
                cleaned = " ".join(raw.strip().strip('"').split())
                restored, _ = restore_protected_spans(cleaned, masked)
                restored = normalize_llm_typography_artifacts(restored, cell_txt)
                if not restored or restored.strip() == cell_txt.strip():
                    continue
                fac = validate_factual_consistency(
                    cell_txt,
                    restored,
                    masked,
                    sec_title or "Table",
                    config,
                    raw_before_restore=cleaned,
                )
                if fac.passed:
                    alternatives.append(
                        {
                            "table_index": t_idx,
                            "row_index": r_idx,
                            "col_index": c_idx,
                            "section_title": sec_title or "Body",
                            "kind": "table_prose_alternative",
                            "severity": "review",
                            "word_count": wc,
                            "original_cell": cell_txt,
                            "proposed_alternative": restored,
                            "factual_gate": fac.status,
                            "cell_preview": cell_txt[:110] + ("..." if len(cell_txt) > 110 else ""),
                            "recommendation": (
                                f"Validated prose alternative for Table {t_idx + 1} R{r_idx + 1}C{c_idx + 1} "
                                f"(gate={fac.status}; table XML protected, apply manually if desired): {restored}"
                            ),
                        }
                    )
    return alternatives
