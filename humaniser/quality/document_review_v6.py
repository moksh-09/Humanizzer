"""Phase 12 — V6 Domain-General Document-Wide Post-Reconstruction Review.

Extends V5.1 section/document validation with:
1. Domain-general dynamic terminology inconsistency detection (replaces FinBotics-only hardcoding!).
2. Strict Abstract vs Methodology/Results/Conclusion alignment (fixes Appendix 'Team Contribution Summary' false positive!).
3. Author perspective consistency audit across document sections.
4. Repeated cross-section explanation detection.
5. Undefined abbreviation, unclear technical claim, and missing citation coverage advisories.
6. Read-only bullet & prose-heavy table advisories (never alters protected XML/tables).
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from humaniser.config import HumaniserConfig
from humaniser.linguistic.multilevel import DocumentLinguisticProfile, analyze_document_l6
from humaniser.quality.document_validator import validate_document_globally
from humaniser.quality.section_validator import validate_sections
from humaniser.segment.splitter import split_sentences, word_count
from humaniser.structure.models import DocumentModel

_STRICT_ABSTRACT_RE = re.compile(r"^(?:\d+(?:\.\d+)*\s*)?(?:abstract|executive\s+summary)$", re.IGNORECASE)
_UNSUPPORTED_PERF_RE = re.compile(
    r"\b(?:significantly\s+(?:improves?|outperforms?|reduces?)|state-of-the-art|best-in-class|"
    r"always\s+(?:achieves?|guarantees?)|100%\s+accurate|zero\s+errors?)\b",
    re.IGNORECASE,
)
_CITATION_PRESENT_RE = re.compile(r"\[\d+(?:\s*[-–,]\s*\d+)*\]|\([A-Z][A-Za-z\-]+(?:\s+et\s+al\.)?,?\s*\d{4}[a-z]?\)")
_FIRST_PERSON_RE = re.compile(r"\b(?:we|our|ours|us)\b", re.IGNORECASE)
_FIRST_PERSON_SG_RE = re.compile(r"\b(?:i|my|mine|me)\b", re.IGNORECASE)


def _effective_text(block) -> str:
    return (getattr(block, "humanised_text", None) or block.text or "").strip()


def run_v6_document_review(
    parsed: DocumentModel,
    config: HumaniserConfig,
    doc_profile: DocumentLinguisticProfile | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], DocumentLinguisticProfile]:
    """Execute complete Phase 12 document-wide post-reconstruction review (read-only advisories)."""
    sec_findings = validate_sections(parsed, config)
    raw_doc_findings = validate_document_globally(parsed, config)

    # Filter out false-positive where an Appendix 'Team Contribution Summary' table matched Abstract!
    has_real_abstract = any(
        _STRICT_ABSTRACT_RE.match((b.section_title or "").strip())
        for b in parsed.blocks
        if b.block_type in ("body", "heading")
    )
    doc_findings: list[dict[str, Any]] = []
    for f in raw_doc_findings:
        kind = str(f.get("kind", ""))
        msg = str(f.get("message", ""))
        if kind == "abstract_methodology_gap" and ("Team Contribution" in msg or not has_real_abstract):
            continue
        doc_findings.append(f)

    # Recompute post-reconstruction L6 linguistic profile on effective text
    prose_tuples = [
        (b.block_id, b.section_title or "Document", _effective_text(b))
        for b in parsed.blocks
        if b.block_type in ("body", "list_item") and word_count(_effective_text(b)) >= 12
    ]
    post_profile = analyze_document_l6(prose_tuples)

    # 1. Domain-general dynamic terminology inconsistencies (works on ANY technical domain!)
    for canon, forms in list(post_profile.terminology_variants.items())[:8]:
        affected_blocks = [
            bid
            for bid, _sec, txt in prose_tuples
            if any(re.search(rf"\b{re.escape(alt)}\b", txt) for alt in forms[1:])
        ]
        doc_findings.append(
            {
                "kind": "terminology_inconsistency_v6",
                "severity": "review",
                "confidence": 0.85,
                "sections": sorted({sec for bid, sec, _ in prose_tuples if bid in affected_blocks})[:6],
                "block_ids": affected_blocks[:6],
                "message": f"Inconsistent technical spelling detected across document: {', '.join(forms[:4])} (recommend standardizing on '{canon}').",
            }
        )

    # 2. Cross-paragraph repeated explanations
    for rep in post_profile.repeated_explanation_pairs[:5]:
        doc_findings.append(
            {
                "kind": "repeated_explanation_v6",
                "severity": "info",
                "confidence": 0.80,
                "sections": sorted({rep["section_a"], rep["section_b"]}),
                "block_ids": [rep["block_a"], rep["block_b"]],
                "message": (
                    f"High content overlap ({rep['overlap']:.0%}) between {rep['block_a']} ({rep['section_a']}) "
                    f"and {rep['block_b']} ({rep['section_b']}); review whether explanation is unnecessarily repeated."
                ),
            }
        )

    # 3. Author perspective consistency across sections
    sec_persp: dict[str, set[str]] = defaultdict(set)
    for _bid, sec, txt in prose_tuples:
        if _FIRST_PERSON_SG_RE.search(txt):
            sec_persp[sec].add("first_person_singular")
        elif _FIRST_PERSON_RE.search(txt):
            sec_persp[sec].add("first_person_plural")
        else:
            sec_persp[sec].add("third_person")
    if post_profile.total_prose_paragraphs >= 5:
        all_persps = {p for s in sec_persp.values() for p in s}
        if "first_person_singular" in all_persps and "first_person_plural" in all_persps:
            doc_findings.append(
                {
                    "kind": "perspective_inconsistency_v6",
                    "severity": "review",
                    "confidence": 0.82,
                    "sections": sorted(sec_persp.keys())[:6],
                    "block_ids": [],
                    "message": "Document mixes first-person singular ('I/my') and first-person plural ('we/our'); align author perspective.",
                }
            )

    # 4. Unclear / unsupported performance claims & missing citation coverage advisories
    for b in parsed.blocks:
        if b.block_type not in ("body", "list_item"):
            continue
        txt = _effective_text(b)
        if not txt:
            continue
        m_perf = _UNSUPPORTED_PERF_RE.search(txt)
        if m_perf and not _CITATION_PRESENT_RE.search(txt) and not re.search(r"\b\d+(?:\.\d+)?\s*%", txt):
            doc_findings.append(
                {
                    "kind": "unclear_or_unsupported_claim_v6",
                    "severity": "review",
                    "confidence": 0.78,
                    "sections": [b.section_title or "Document"],
                    "block_ids": [b.block_id],
                    "message": (
                        f"Block {b.block_id} makes a strong claim ('{m_perf.group(0)}') without a supporting citation "
                        "or quantitative metric; author review recommended."
                    ),
                }
            )

    # 5. Read-only bullet-point editorial advisories (when list editing is off)
    if not config.humanise_list_items:
        bullet_issues = 0
        for b in parsed.blocks:
            if b.block_type == "list_item" and word_count(b.text) >= 15:
                sents = split_sentences(b.text)
                if any(word_count(s) >= 34 for s in sents):
                    bullet_issues += 1
                    if bullet_issues <= 4:
                        doc_findings.append(
                            {
                                "kind": "bullet_review_advisory_v6",
                                "severity": "info",
                                "confidence": 0.85,
                                "sections": [b.section_title or "Document"],
                                "block_ids": [b.block_id],
                                "message": f"Protected list item {b.block_id} contains a dense sentence (>=34w); review manually or enable --humanise-list-items.",
                            }
                        )

    return sec_findings, doc_findings, post_profile
