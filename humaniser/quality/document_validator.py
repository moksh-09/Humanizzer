"""Phase 10: Global document-level consistency and DOCX export integrity validator."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from docx import Document

from humaniser.config import HumaniserConfig
from humaniser.protect.masker import mask_protected_spans
from humaniser.semantic.entailment import score_entailment_pairs
from humaniser.structure.models import DocumentBlock, DocumentModel

_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_M_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
_A_NS = "{http://schemas.openxmlformats.org/drawingml/2006/main}"

_TERM_GROUPS: list[tuple[str, list[str]]] = [
    ("Tally export format", ["TallyPrime XML", "Tally XML"]),
    ("Coordinate naming", ["x-y coordinates", "x-y positions", "bounding-box coordinates"]),
]

# Illustrative-example cues so examples ("via email, WhatsApp, or scans", "shared on WhatsApp", "such as X") are NOT mistaken for system requirements
_EXAMPLE_CONTEXT_RE = re.compile(
    r"(?:\b(?:such\s+as|for\s+example|for\s+instance|e\.g\.|including|like|via|through|from|"
    r"shared\s+on|arrive\s+as|may\s+(?:arrive|send|receive|contain|include)|can\s+contain)\b[^.;]{0,95})",
    re.IGNORECASE,
)
_IN_TEXT_CITE_RE = re.compile(
    r"\[\d+(?:\s*[-–,]\s*\d+)*\]|\([A-Z][A-Za-z\-]+(?:\s+(?:et\s+al\.|&\s+[A-Z][A-Za-z\-]+))?,?\s*(?:19|20)\d{2}[a-z]?\)"
)
_STRONG_PERF_CLAIM_RE = re.compile(
    r"\b(?:outperforms?|superior\s+(?:accuracy|performance)|high\s+accuracy|significantly\s+(?:improves?|reduces?|faster)|"
    r"state-of-the-art|highly\s+accurate|reliable\s+extraction)\b",
    re.IGNORECASE,
)
_QUANT_EVIDENCE_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?\s*%|\b(?:accuracy|precision|recall|f1|rmse|mae|auc|latency|ms|sec|seconds|samples?|invoices?|cases?)\b[^.\n]{0,20}\d|\b\d+\s+(?:invoices?|documents?|samples?|records?|tests?|trials?)\b)",
    re.IGNORECASE,
)
_METHOD_DETAIL_RE = re.compile(
    r"\b(?:dataset|corpus|input|schema|metric|accuracy|precision|recall|validation|threshold|algorithm|architecture|pipeline|stage|module|test\s+matrix|benchmark)\b",
    re.IGNORECASE,
)
_LIMITATION_DISCLOSURE_RE = re.compile(
    r"\b(?:limitation|constraint|threat\s+to\s+validity|prototype|not\s+production|future\s+(?:work|scope)|edge\s+case|remaining\s+challenge)\b",
    re.IGNORECASE,
)


def _effective_text(block: DocumentBlock) -> str:
    if block.approval_status in ("approved", "pending", "needs_review") and block.humanised_text:
        return block.humanised_text
    return block.text


def _path_matches_keywords(section_path: list[str], section_title: str, keywords: tuple[str, ...]) -> bool:
    """Match ANY ancestor in the hierarchical heading path (e.g. parent section rolls up all child subsections)."""
    candidates = [s.lower() for s in section_path if s] if section_path else [(section_title or "").lower()]
    return any(k in anc for anc in candidates for k in keywords)


def _blocks_matching(model: DocumentModel, keywords: tuple[str, ...]) -> list[DocumentBlock]:
    """Return all body, list/bullet, and caption blocks in matching parent sections AND all descendant subsections."""
    out: list[DocumentBlock] = []
    for b in model.blocks:
        if b.block_type not in ("body", "list_item", "caption"):
            continue
        if _path_matches_keywords(b.section_path, b.section_title, keywords):
            out.append(b)
    return out


def _tables_matching(model: DocumentModel, keywords: tuple[str, ...]) -> list[dict[str, Any]]:
    """Return all DOCX tables situated inside matching parent sections or any descendant subsection."""
    out: list[dict[str, Any]] = []
    for tbl in model.metadata.get("section_tables", []):
        path = list(tbl.get("section_path", []))
        title = str(tbl.get("section_title", ""))
        if _path_matches_keywords(path, title, keywords):
            out.append(tbl)
    return out


def _canonical_entity(literal: str) -> str:
    """Normalize plural uppercase acronyms ('PDFs' -> 'PDF', 'APIs' -> 'API') for cross-section comparison."""
    if len(literal) >= 3 and literal.endswith("s") and literal[:-1].isupper():
        return literal[:-1]
    return literal


def _entities_in_section_scope(
    blocks: list[DocumentBlock],
    tables: list[dict[str, Any]] | None = None,
    *,
    exclude_illustrative_examples: bool = False,
) -> set[str]:
    """Aggregate semantic entities across body paragraphs, bullet points, semantic propositions, and tables.

    When `exclude_illustrative_examples=True`, entities appearing ONLY inside illustrative example clauses
    (e.g. 'via email, WhatsApp, or paper scans', 'such as ...', 'e.g., ...', or `example`-modality propositions)
    are excluded from mandatory implementation-requirement coverage checks.
    """
    ents: set[str] = set()
    example_only_ents: set[str] = set()
    non_example_ents: set[str] = set()
    texts: list[str] = []

    for b in blocks:
        txt = _effective_text(b)
        texts.append(txt)
        ex_spans_b = [mo.span() for mo in _EXAMPLE_CONTEXT_RE.finditer(txt)]
        sg = b.semantic_graph or {}
        for p in sg.get("propositions", []):
            if isinstance(p, dict):
                is_ex = p.get("modality") == "example"
                for ent in p.get("entities", []):
                    ce = _canonical_entity(str(ent))
                    ents.add(ce)
                    if exclude_illustrative_examples:
                        occ = [mo.start() for mo in re.finditer(rf"(?<!\w){re.escape(str(ent))}(?!\w)", txt)]
                        only_in_ex_span = bool(occ) and all(any(s <= pos <= e for s, e in ex_spans_b) for pos in occ)
                        if is_ex or only_in_ex_span:
                            example_only_ents.add(ce)
                        else:
                            non_example_ents.add(ce)
    for tbl in tables or []:
        t_txt = str(tbl.get("text", "")).strip()
        if t_txt:
            texts.append(t_txt)

    for txt in texts:
        m = mask_protected_spans(txt)
        ex_spans = [mo.span() for mo in _EXAMPLE_CONTEXT_RE.finditer(txt)]
        for k, v in m.entities.items():
            if v.level == "semantic" and v.category in ("software_library", "abbreviation", "glossary"):
                ce = _canonical_entity(k)
                ents.add(ce)
                if exclude_illustrative_examples:
                    # Check whether EVERY occurrence of `k` in this text lies inside an illustrative example span
                    occ_positions = [mo.start() for mo in re.finditer(rf"(?<!\w){re.escape(k)}(?!\w)", txt)]
                    if occ_positions and all(any(s <= pos <= e for s, e in ex_spans) for pos in occ_positions):
                        example_only_ents.add(ce)
                    else:
                        non_example_ents.add(ce)

    if exclude_illustrative_examples:
        return {e for e in ents if not (e in example_only_ents and e not in non_example_ents)}
    return ents


def _entity_covered_in_text(entity: str, target_ents: set[str], target_text_lower: str, abbr_glossary: dict[str, str]) -> bool:
    """Return True if entity is present directly, via its glossary expansion, or via canonical term-group alias."""
    if entity in target_ents:
        return True
    exp = abbr_glossary.get(entity)
    if exp and exp.lower() in target_text_lower:
        return True
    for _, variants in _TERM_GROUPS:
        if entity in variants and any(v in target_ents or v.lower() in target_text_lower for v in variants):
            return True
    return False


def _combined_section_text(blocks: list[DocumentBlock], tables: list[dict[str, Any]] | None = None) -> str:
    parts = [_effective_text(b) for b in blocks if _effective_text(b).strip()]
    for tbl in tables or []:
        t_txt = str(tbl.get("text", "")).strip()
        if t_txt:
            parts.append(t_txt)
    return " ".join(parts)


def validate_document_globally(
    model: DocumentModel,
    config: HumaniserConfig,
) -> list[dict[str, Any]]:
    """Evaluate global cross-section consistency with automatic parent->child subsection, bullet, and table aggregation."""
    findings: list[dict[str, Any]] = []

    abs_kw = ("abstract", "executive summary", "summary")
    obj_kw = ("objective", "introduction", "problem", "motivation", "overview", "background")
    meth_kw = ("method", "design", "architecture", "pipeline", "implementation", "validation", "approach", "system", "proposed")
    res_kw = ("result", "evaluation", "experiment", "finding", "performance", "benchmark")
    conc_kw = ("conclusion", "future", "discussion", "limitation", "recommendation")

    abs_blocks, abs_tables = _blocks_matching(model, abs_kw), _tables_matching(model, abs_kw)
    obj_blocks, obj_tables = _blocks_matching(model, obj_kw), _tables_matching(model, obj_kw)
    meth_blocks, meth_tables = _blocks_matching(model, meth_kw), _tables_matching(model, meth_kw)
    res_blocks, res_tables = _blocks_matching(model, res_kw), _tables_matching(model, res_kw)
    conc_blocks, conc_tables = _blocks_matching(model, conc_kw), _tables_matching(model, conc_kw)

    abbr_glossary = dict(model.metadata.get("abbreviations", {}))
    meth_text_lower = _combined_section_text(meth_blocks, meth_tables).lower()

    # 1. Abstract <-> Methodology entity alignment (aggregates child subsections, bullets, propositions, tables & glossary aliases)
    if (abs_blocks or abs_tables) and (meth_blocks or meth_tables):
        abs_ents = _entities_in_section_scope(abs_blocks, abs_tables, exclude_illustrative_examples=True)
        meth_ents = _entities_in_section_scope(meth_blocks, meth_tables)
        missing_in_meth = sorted(
            e for e in abs_ents if not _entity_covered_in_text(e, meth_ents, meth_text_lower, abbr_glossary)
        )
        if missing_in_meth:
            findings.append(
                {
                    "kind": "abstract_methodology_gap",
                    "severity": "review",
                    "confidence": 0.72,
                    "message": (
                        f"Abstract mentions technical term(s) ({', '.join(missing_in_meth[:5])}) "
                        "not explicitly referenced in Methodology sections, subsections, bullets, or tables."
                    ),
                }
            )

    # 2. Objectives <-> Implementation coverage (excludes illustrative examples like 'via email, WhatsApp, or scans')
    if (obj_blocks or obj_tables) and (meth_blocks or meth_tables):
        obj_ents = _entities_in_section_scope(obj_blocks, obj_tables, exclude_illustrative_examples=True)
        meth_ents = _entities_in_section_scope(meth_blocks, meth_tables)
        unmatched = sorted(
            e for e in obj_ents if not _entity_covered_in_text(e, meth_ents, meth_text_lower, abbr_glossary)
        )
        if len(unmatched) >= 2:
            findings.append(
                {
                    "kind": "objectives_implementation_gap",
                    "severity": "info",
                    "confidence": 0.65,
                    "message": (
                        f"Implementation terms introduced in Introduction/Objectives ({', '.join(unmatched[:5])}) "
                        "do not appear in Methodology/Implementation sections, subsections, bullets, or tables; verify coverage."
                    ),
                }
            )

    # 3. Implementation <-> Results alignment
    if (meth_blocks or meth_tables) and (res_blocks or res_tables):
        res_text = _combined_section_text(res_blocks, res_tables)
        meth_ents = _entities_in_section_scope(meth_blocks, meth_tables)
        res_ents = _entities_in_section_scope(res_blocks, res_tables)
        if meth_ents and not (meth_ents & res_ents):
            findings.append(
                {
                    "kind": "implementation_results_disconnect",
                    "severity": "review",
                    "confidence": 0.70,
                    "message": "Results section shares no key technical entities with Methodology/Implementation; verify alignment.",
                }
            )

        # 4. Results <-> Conclusions contradiction check (NLI)
        if conc_blocks and config.use_nli:
            conc_text = _combined_section_text(conc_blocks, conc_tables)
            sc = score_entailment_pairs([(res_text[:1200], conc_text[:1200])], config)[0]
            if sc.contradiction >= config.nli_contradiction_fail:
                findings.append(
                    {
                        "kind": "results_conclusion_contradiction",
                        "severity": "warn",
                        "confidence": round(sc.contradiction, 2),
                        "message": (
                            f"Possible contradiction between Results and Conclusion/Future Scope "
                            f"(p_contra={sc.contradiction:.2f}); review conclusions for overstatement."
                        ),
                    }
                )

    # 5. Limitations <-> Future Work alignment
    all_target_text = " ".join(_effective_text(b) for b in model.target_blocks)
    if "prototype" in all_target_text.lower() and conc_blocks:
        conc_low = " ".join(_effective_text(b) for b in conc_blocks).lower()
        if not any(k in conc_low for k in ("future", "broader", "further", "limitation", "extend", "next")):
            findings.append(
                {
                    "kind": "limitations_future_work_gap",
                    "severity": "info",
                    "confidence": 0.68,
                    "message": "Document reports prototype limitations but Conclusion lacks explicit future-work follow-up.",
                }
            )

    # 6. Global terminology consistency across sections
    for label, variants in _TERM_GROUPS:
        found = [v for v in variants if re.search(rf"(?<!\w){re.escape(v)}(?!\w)", all_target_text)]
        if len(found) >= 2:
            findings.append(
                {
                    "kind": "global_terminology_drift",
                    "severity": "review",
                    "confidence": 0.90,
                    "message": f"Inconsistent {label} across sections: found both {', '.join(found)}.",
                }
            )

    # 7. Exact duplicate target paragraphs check
    seen_texts: Counter[str] = Counter(
        _effective_text(b).strip() for b in model.target_blocks if _effective_text(b).strip()
    )
    for txt, cnt in seen_texts.items():
        if cnt > 1:
            findings.append(
                {
                    "kind": "duplicate_paragraph",
                    "severity": "warn",
                    "confidence": 1.0,
                    "message": f"Identical paragraph appears {cnt} times: '{txt[:80]}...'",
                }
            )

    # 8. Requirement 9: Read-only Academic Integrity Advisories (flag missing evidence; NEVER invent citations/metrics!)
    if config.domain in ("academic", "technical") and len(model.target_blocks) >= 3:
        ref_blocks = [b for b in model.blocks if b.block_type == "reference" and b.text.strip()]
        lit_blocks = _blocks_matching(model, ("literature", "related work", "background"))
        intext_cites = _IN_TEXT_CITE_RE.findall(all_target_text)
        if (ref_blocks or lit_blocks) and not intext_cites:
            findings.append(
                {
                    "kind": "academic_missing_citation_coverage",
                    "severity": "review",
                    "confidence": 0.88,
                    "message": (
                        f"Document includes {'a References list (' + str(len(ref_blocks)) + ' entries)' if ref_blocks else 'a Literature Review'} "
                        "but body prose contains no in-text citation markers (e.g. [1] or (Author, Year)). "
                        "Add verified author citations manually where claims rely on prior work."
                    ),
                }
            )

        res_and_conc_text = _combined_section_text(res_blocks + conc_blocks, res_tables + conc_tables)
        if res_blocks and _STRONG_PERF_CLAIM_RE.search(res_and_conc_text) and not _QUANT_EVIDENCE_RE.search(res_and_conc_text):
            findings.append(
                {
                    "kind": "academic_unsupported_performance_claim",
                    "severity": "review",
                    "confidence": 0.78,
                    "message": (
                        "Results/Conclusion contains qualitative performance claims without accompanying quantitative "
                        "measurements or sample counts; author should verify or supply empirical evidence manually."
                    ),
                }
            )

        if meth_blocks and len(_METHOD_DETAIL_RE.findall(meth_text_lower)) < 2:
            findings.append(
                {
                    "kind": "academic_methodological_clarity_advisory",
                    "severity": "info",
                    "confidence": 0.70,
                    "message": (
                        "Methodology section has limited detail on inputs, validation criteria, or evaluation metrics; "
                        "consider clarifying reproducibility details manually."
                    ),
                }
            )

        has_limitation_heading = any(
            b.block_type == "heading"
            and any(k in b.text.lower() for k in ("limitation", "threat", "constraint"))
            for b in model.blocks
        )
        if (res_blocks or conc_blocks) and not has_limitation_heading and not _LIMITATION_DISCLOSURE_RE.search(all_target_text):
            findings.append(
                {
                    "kind": "academic_missing_limitations_disclosure",
                    "severity": "info",
                    "confidence": 0.75,
                    "message": (
                        "Document reports results/conclusions without an explicit limitations or scope-boundary disclosure; "
                        "consider stating constraints or threats to validity."
                    ),
                }
            )

    return findings


def _docx_xml_signature(doc: Document) -> dict[str, Any]:
    """Deterministic XML inventory of headings, tables, images, numbering, hyperlinks, fields & equations."""
    headings = [
        p.text.strip()
        for p in doc.paragraphs
        if p.style and "heading" in (p.style.name or "").lower() and p.text.strip()
    ]
    hyperlinks = sum(1 for p in doc.paragraphs for _ in p._p.iter(f"{_W_NS}hyperlink"))
    fields = sum(
        1
        for p in doc.paragraphs
        for el in p._p.iter()
        if el.tag in (f"{_W_NS}fldSimple", f"{_W_NS}fldChar")
    )
    equations = sum(
        1
        for p in doc.paragraphs
        for el in p._p.iter()
        if el.tag in (f"{_M_NS}oMath", f"{_M_NS}oMathPara")
    )
    images = sum(
        1
        for p in doc.paragraphs
        for el in p._p.iter()
        if el.tag in (f"{_W_NS}drawing", f"{_A_NS}blip")
    )
    numbered_paragraphs = sum(
        1 for p in doc.paragraphs if p._p.pPr is not None and p._p.pPr.numPr is not None
    )
    list_formatting: list[tuple[int, str, str, str, str, str]] = []
    for idx, p in enumerate(doc.paragraphs):
        p_pr = p._p.pPr
        style_name = (p.style.name if p.style else "") or ""
        num_pr = p_pr.numPr if p_pr is not None else None
        if num_pr is not None or "list" in style_name.lower():
            ilvl_el = num_pr.find(f"{_W_NS}ilvl") if num_pr is not None else None
            num_id_el = num_pr.find(f"{_W_NS}numId") if num_pr is not None else None
            ind_el = p_pr.find(f"{_W_NS}ind") if p_pr is not None else None
            list_formatting.append(
                (
                    idx,
                    style_name,
                    (num_id_el.get(f"{_W_NS}val") or "") if num_id_el is not None else "",
                    (ilvl_el.get(f"{_W_NS}val") or "") if ilvl_el is not None else "",
                    (ind_el.get(f"{_W_NS}left") or "") if ind_el is not None else "",
                    (ind_el.get(f"{_W_NS}hanging") or "") if ind_el is not None else "",
                )
            )
    table_cells_text = [
        " ".join(c.text.split())
        for tbl in doc.tables
        for row in tbl.rows
        for c in row.cells
    ]
    return {
        "paragraph_count": len(doc.paragraphs),
        "table_count": len(doc.tables),
        "table_cells_text": table_cells_text,
        "headings": headings,
        "hyperlinks": hyperlinks,
        "fields": fields,
        "equations": equations,
        "images": images,
        "numbered_paragraphs": numbered_paragraphs,
        "list_formatting": list_formatting,
    }


def verify_exported_docx_integrity(
    source_docx: str | Path,
    exported_docx: str | Path,
    manifest_path: str | Path | None = None,
    *,
    writeback_mode: str = "replace",
) -> list[dict[str, Any]]:
    """Deterministic post-export verification comparing source DOCX, exported DOCX, and manifest."""
    findings: list[dict[str, Any]] = []
    src_doc = Document(str(source_docx))
    exp_doc = Document(str(exported_docx))

    s_sig = _docx_xml_signature(src_doc)
    e_sig = _docx_xml_signature(exp_doc)

    if writeback_mode == "replace" and s_sig["paragraph_count"] != e_sig["paragraph_count"]:
        findings.append(
            {
                "kind": "paragraph_count_mismatch",
                "severity": "error",
                "confidence": 1.0,
                "message": (
                    f"Accidental paragraph insertion/deletion in replace mode: "
                    f"source={s_sig['paragraph_count']}, exported={e_sig['paragraph_count']}."
                ),
            }
        )
    if s_sig["table_count"] != e_sig["table_count"]:
        findings.append(
            {
                "kind": "table_count_mismatch",
                "severity": "error",
                "confidence": 1.0,
                "message": f"Table count changed: source={s_sig['table_count']}, exported={e_sig['table_count']}.",
            }
        )
    if s_sig["headings"] != e_sig["headings"]:
        findings.append(
            {
                "kind": "headings_altered",
                "severity": "error",
                "confidence": 1.0,
                "message": "Document headings in exported DOCX differ from source headings.",
            }
        )
    if e_sig["hyperlinks"] < s_sig["hyperlinks"]:
        findings.append(
            {
                "kind": "hyperlinks_lost",
                "severity": "error",
                "confidence": 1.0,
                "message": f"Hyperlinks lost during write-back: source={s_sig['hyperlinks']}, exported={e_sig['hyperlinks']}.",
            }
        )
    if e_sig["fields"] < s_sig["fields"]:
        findings.append(
            {
                "kind": "fields_lost",
                "severity": "error",
                "confidence": 1.0,
                "message": f"Word fields/cross-references lost: source={s_sig['fields']}, exported={e_sig['fields']}.",
            }
        )
    if e_sig["equations"] < s_sig["equations"]:
        findings.append(
            {
                "kind": "equations_lost",
                "severity": "error",
                "confidence": 1.0,
                "message": f"Equations lost: source={s_sig['equations']}, exported={e_sig['equations']}.",
            }
        )
    if e_sig["images"] < s_sig["images"]:
        findings.append(
            {
                "kind": "images_lost",
                "severity": "error",
                "confidence": 1.0,
                "message": f"Embedded images/drawings lost: source={s_sig['images']}, exported={e_sig['images']}.",
            }
        )
    if e_sig["numbered_paragraphs"] < s_sig["numbered_paragraphs"]:
        findings.append(
            {
                "kind": "numbering_lost",
                "severity": "error",
                "confidence": 1.0,
                "message": (
                    f"List numbering lost: source={s_sig['numbered_paragraphs']}, "
                    f"exported={e_sig['numbered_paragraphs']}."
                ),
            }
        )
    if writeback_mode == "replace" and e_sig["list_formatting"] != s_sig["list_formatting"]:
        findings.append(
            {
                "kind": "list_hierarchy_altered",
                "severity": "error",
                "confidence": 1.0,
                "message": (
                    "List numbering, indentation, or hierarchy (<w:numPr>/<w:ind>) changed in exported DOCX."
                ),
            }
        )
    if e_sig["table_cells_text"] != s_sig["table_cells_text"]:
        findings.append(
            {
                "kind": "table_content_altered",
                "severity": "error",
                "confidence": 1.0,
                "message": "Table cell text in exported DOCX differs from source DOCX.",
            }
        )

    # Check exported paragraphs against manifest using full OOXML visible text (<w:t>, incl. hyperlinks & fields)
    exported_texts = [
        "".join(node.text for node in p._p.iter(f"{_W_NS}t") if node.text).strip() or p.text.strip()
        for p in exp_doc.paragraphs
    ]
    full_exported = "\n".join(exported_texts)

    if "[[P" in full_exported:
        findings.append(
            {
                "kind": "leaked_placeholder_in_docx",
                "severity": "error",
                "confidence": 1.0,
                "message": "Raw [[P###]] placeholder token detected in exported DOCX!",
            }
        )

    if manifest_path is not None and Path(manifest_path).exists():
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        for entry in manifest.get("blocks", []):
            p_idx = int(entry["paragraph_index"])
            if p_idx >= len(exported_texts):
                continue
            status = entry.get("approval_status", "pending")
            factual_ok = bool(entry.get("factual_validation", {}).get("passed", False))
            if (status != "approved" or not factual_ok) and writeback_mode == "replace":
                if exported_texts[p_idx] != entry["original_text"].strip():
                    findings.append(
                        {
                            "kind": "unapproved_or_rejected_exported",
                            "severity": "error",
                            "confidence": 1.0,
                            "message": f"Block {entry['block_id']} was not approved/valid but differs from original in exported DOCX.",
                        }
                    )
            elif status == "approved" and factual_ok and writeback_mode == "replace":
                expected_prop = entry["proposed_text"].strip()
                if expected_prop and exported_texts[p_idx] != expected_prop:
                    findings.append(
                        {
                            "kind": "approved_text_missing_in_export",
                            "severity": "error",
                            "confidence": 1.0,
                            "message": f"Approved block {entry['block_id']} text did not match proposed_text in exported DOCX.",
                        }
                    )

    return findings
