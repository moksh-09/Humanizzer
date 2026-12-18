"""Requirement 6: Academic Reference Document Evaluation (Read-Only, Strictly Isolated).

Evaluates academic PDFs and DOCXs (e.g. Learnova 77-page report, FinBotics, unseen technical documents)
across five transparent academic-writing dimensions:
1. Structural completeness (canonical academic sections present)
2. Technical explanation clarity (acronym definitions, sentence rhythm, concrete vs filler ratio)
3. Evidence presentation (tables, figures, quantitative metrics, equations per 1,000 words)
4. Citation density & bibliography alignment (IEEE / APA markers vs References entries)
5. Methodological clarity (datasets/inputs, evaluation metrics, reproducibility details, limitations)

STRICT PROVENANCE & ISOLATION GUARANTEES:
- Strictly keeps `verified_human_author` baselines separate from `academic_reference_unverified_authorship`
  documents (such as `Learnova IPD Group 1.pdf`, whose 77-page authorship history is unknown).
- Zero imports from `humaniser/`; never feeds into rewriting, candidate ranking, or detector optimisation.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from research.detector_eval.study import LEARNOVA_PROVENANCE_METADATA, RESEARCH_DISCLAIMER

_CANONICAL_SECTIONS: dict[str, tuple[str, ...]] = {
    "abstract": ("abstract", "executive summary"),
    "introduction": ("introduction", "background", "problem statement", "overview"),
    "literature_review": ("literature review", "related work", "literature survey", "prior work"),
    "methodology": ("methodology", "proposed system", "system architecture", "system design", "approach"),
    "implementation": ("implementation", "experimental setup", "system modules", "module design", "pipeline"),
    "results_evaluation": ("results", "evaluation", "experiments", "performance", "testing", "findings"),
    "limitations": ("limitations", "threats to validity", "constraints", "challenges"),
    "conclusion_future_work": ("conclusion", "conclusions", "future work", "future scope"),
    "references": ("references", "bibliography", "works cited"),
}

_IEEE_CITE_RE = re.compile(r"\[(?:\d+(?:\s*[-–,]\s*\d+)*)\]")
_APA_CITE_RE = re.compile(
    r"\([A-Z][A-Za-z-]+(?:\s+(?:et\s+al\.|&\s+[A-Z][A-Za-z-]+))?,\s*(?:19|20)\d{2}[a-z]?\)"
)
_TABLE_REF_RE = re.compile(r"\b(?:Table|Tbl\.)\s+\d+", re.IGNORECASE)
_FIG_REF_RE = re.compile(r"\b(?:Figure|Fig\.)\s+\d+", re.IGNORECASE)
_QUANT_METRIC_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?\s*%|\b(?:accuracy|precision|recall|f1|rmse|mae|auc|latency|throughput|ms|sec|gb|mb|fps|bleu|rouge)\b[^.\n]{0,20}\d)",
    re.IGNORECASE,
)
_ABBR_DEF_RE = re.compile(
    r"\b([A-Z][A-Za-z]+(?:\s+(?:and|of|for|the|[A-Z][A-Za-z]+)){1,6})\s*\(([A-Z]{2,8})\)"
)
_ABBR_USE_RE = re.compile(r"\b[A-Z]{3,7}\b")
_COMMON_CAPS = {
    "THE", "AND", "FOR", "NOT", "ALL", "ARE", "BUT", "CAN", "HAS", "WAS", "USE",
    "PDF", "XML", "CSV", "API", "SQL", "URL", "HTTP", "HTTPS", "JSON", "HTML",
    "IEEE", "FIG", "TBL", "VOL", "NO", "PP", "DOI", "ISBN", "ISSN",
}
_PASSIVE_FILLER_RE = re.compile(
    r"\b(?:it is important to note|it should be noted|it can be seen|it is worth noting|"
    r"plays a crucial role|in today's digital|serves as a testament|delve into|comprehensive overview)\b",
    re.IGNORECASE,
)
_METHOD_SIGNALS: dict[str, re.Pattern[str]] = {
    "dataset_or_input_spec": re.compile(r"\b(?:dataset|corpus|sample size|input schema|benchmark|ground truth|test set)\b", re.IGNORECASE),
    "evaluation_metrics": re.compile(r"\b(?:accuracy|precision|recall|f1-score|f1 score|latency|error rate|confusion matrix|p-value|spearman|rmse|bleu)\b", re.IGNORECASE),
    "baseline_comparison": re.compile(r"\b(?:baseline|ablation|compared against|comparison with|outperforms|benchmarking)\b", re.IGNORECASE),
    "reproducibility_details": re.compile(r"\b(?:version|python|parameter|hyperparameter|threshold|configuration|architecture|algorithm|pipeline)\b", re.IGNORECASE),
    "explicit_limitations": re.compile(r"\b(?:limitation|constraint|threat to validity|failure mode|edge case|scope boundary|prototype)\b", re.IGNORECASE),
}

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def _extract_document_text_and_structure(path: Path) -> dict[str, Any]:
    """Read raw text, headings/short lines, paragraphs, and table/page counts from PDF or DOCX."""
    suffix = path.suffix.lower()
    paragraphs: list[str] = []
    heading_candidates: list[str] = []
    page_count: int | None = None
    table_count = 0

    if suffix == ".pdf":
        import pymupdf

        doc = pymupdf.open(str(path))
        page_count = len(doc)
        for page in doc:
            for blk in page.get_text("blocks"):
                raw = str(blk[4]).strip()
                if not raw:
                    continue
                for line in raw.splitlines():
                    clean_line = " ".join(line.split())
                    if 2 <= len(clean_line) <= 95 and len(clean_line.split()) <= 10:
                        heading_candidates.append(clean_line)
                clean_blk = " ".join(raw.split())
                if len(clean_blk.split()) >= 15 and "...." not in clean_blk and ". . ." not in clean_blk:
                    paragraphs.append(clean_blk)
            try:
                tabs = page.find_tables()
                table_count += len(tabs.tables) if tabs else 0
            except Exception:
                pass
        full_text = "\n".join(page.get_text("text") for page in doc)
        doc.close()
    elif suffix == ".docx":
        from docx import Document

        doc = Document(str(path))
        table_count = len(doc.tables)
        parts: list[str] = []
        for p in doc.paragraphs:
            txt = " ".join(p.text.split())
            if not txt:
                continue
            parts.append(txt)
            style = (p.style.name if p.style else "").lower()
            if "heading" in style or "title" in style or (len(txt.split()) <= 10 and not txt.endswith(".")):
                heading_candidates.append(txt)
            elif len(txt.split()) >= 15:
                paragraphs.append(txt)
        full_text = "\n".join(parts)
    else:
        raise ValueError(f"Unsupported reference document format: {suffix} (expected .pdf or .docx)")

    return {
        "full_text": full_text,
        "paragraphs": paragraphs,
        "heading_candidates": heading_candidates,
        "page_count": page_count,
        "table_count": table_count,
    }


def evaluate_academic_reference(
    document_path: str | Path,
    *,
    provenance_tier: str = "academic_reference_unverified_authorship",
    provenance_notes: str = "",
) -> dict[str, Any]:
    """Evaluate a single PDF or DOCX across five academic quality dimensions (read-only)."""
    path = Path(document_path)
    if not path.exists():
        raise FileNotFoundError(f"Reference document not found: {path}")

    extracted = _extract_document_text_and_structure(path)
    full_text: str = extracted["full_text"]
    paragraphs: list[str] = extracted["paragraphs"]
    headings_lower = [h.lower() for h in extracted["heading_candidates"]]
    full_lower = full_text.lower()
    total_words = max(len(full_text.split()), 1)

    # 1. Structural completeness
    sections_found: dict[str, bool] = {}
    for sec_key, keywords in _CANONICAL_SECTIONS.items():
        found = any(
            any(re.search(rf"\b{re.escape(kw)}\b", h) for kw in keywords)
            for h in headings_lower
        )
        if not found and sec_key in ("limitations", "abstract", "references"):
            found = any(re.search(rf"(?m)^\s*(?:\d+(?:\.\d+)*\.?\s+)?{re.escape(kw)}\b", full_lower) for kw in keywords)
        sections_found[sec_key] = found
    structural_score = round(sum(sections_found.values()) / len(_CANONICAL_SECTIONS), 3)

    # 2. Technical explanation clarity
    prose_text = " ".join(paragraphs)
    sentences = [s.strip() for s in _SENT_SPLIT_RE.split(prose_text) if len(s.split()) >= 5]
    sent_lens = [len(s.split()) for s in sentences]
    mean_sent = round(sum(sent_lens) / max(len(sent_lens), 1), 2)
    std_sent = (
        math.sqrt(sum((x - mean_sent) ** 2 for x in sent_lens) / len(sent_lens))
        if len(sent_lens) >= 2
        else 0.0
    )
    sent_cv = round(std_sent / max(mean_sent, 1.0), 3)

    defined_abbrs = {abbr for _, abbr in _ABBR_DEF_RE.findall(full_text)}
    used_abbr_counts: dict[str, int] = {}
    for tok in _ABBR_USE_RE.findall(prose_text):
        if tok not in _COMMON_CAPS:
            used_abbr_counts[tok] = used_abbr_counts.get(tok, 0) + 1
    repeated_abbrs = {k for k, v in used_abbr_counts.items() if v >= 3}
    abbr_def_rate = (
        round(len(repeated_abbrs & defined_abbrs) / len(repeated_abbrs), 3)
        if repeated_abbrs
        else 1.0
    )
    filler_hits = len(_PASSIVE_FILLER_RE.findall(prose_text))
    filler_per_1k = round(filler_hits / max(len(prose_text.split()), 1) * 1000.0, 2)

    # 3. Evidence presentation
    table_refs = sorted(set(m.group(0).lower() for m in _TABLE_REF_RE.finditer(full_text)))
    fig_refs = sorted(set(m.group(0).lower() for m in _FIG_REF_RE.finditer(full_text)))
    quant_hits = len(_QUANT_METRIC_RE.findall(full_text))
    quant_per_1k = round(quant_hits / total_words * 1000.0, 2)

    # 4. Citation density & preservation readiness (count in-text markers BEFORE the References section)
    ref_match = list(re.finditer(r"(?im)^\s*(?:\d+\.?\s+)?(?:references|bibliography)\s*$", full_text))
    body_before_refs = full_text[: ref_match[-1].start()] if ref_match else full_text
    ieee_cites = _IEEE_CITE_RE.findall(body_before_refs)
    apa_cites = _APA_CITE_RE.findall(body_before_refs)
    total_intext_cites = len(ieee_cites) + len(apa_cites)
    cites_per_1k = round(total_intext_cites / max(len(body_before_refs.split()), 1) * 1000.0, 2)

    # Estimate reference-list size after last "References" heading
    ref_entries_est = 0
    if ref_match:
        tail = full_text[ref_match[-1].end():]
        ref_lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
        ref_entries_est = sum(
            1
            for ln in ref_lines
            if re.match(r"^(?:\[\d+\]|\d+\.\s+[A-Z]|[A-Z][a-z]+,\s+[A-Z]\.)", ln)
        )

    # 5. Methodological clarity
    method_hits = {k: len(pat.findall(full_text)) for k, pat in _METHOD_SIGNALS.items()}
    method_coverage = round(sum(1 for v in method_hits.values() if v > 0) / len(_METHOD_SIGNALS), 3)

    is_learnova = "learnova" in path.name.lower()
    prov_record: dict[str, Any] = {
        "provenance_tier": provenance_tier,
        "authorship_verified": provenance_tier == "verified_human_author",
        "notes": provenance_notes or (
            LEARNOVA_PROVENANCE_METADATA["full_report"]["notes"] if is_learnova else ""
        ),
    }
    if is_learnova:
        prov_record["learnova_metadata"] = LEARNOVA_PROVENANCE_METADATA

    return {
        "document": path.name,
        "path": str(path.resolve()),
        "format": path.suffix.lower().lstrip("."),
        "page_count": extracted["page_count"],
        "total_words": total_words,
        "prose_paragraphs_analysed": len(paragraphs),
        "tables_detected": extracted["table_count"],
        "provenance": prov_record,
        "structural_completeness": {
            "score": structural_score,
            "sections_present": sections_found,
            "missing_sections": [k for k, ok in sections_found.items() if not ok],
        },
        "technical_explanation": {
            "mean_sentence_words": mean_sent,
            "sentence_length_cv": sent_cv,
            "repeated_acronyms_count": len(repeated_abbrs),
            "defined_acronyms_count": len(defined_abbrs),
            "repeated_acronym_definition_rate": abbr_def_rate,
            "cliche_filler_hits": filler_hits,
            "cliche_filler_per_1k_words": filler_per_1k,
        },
        "evidence_presentation": {
            "tables_detected": extracted["table_count"],
            "distinct_table_references": len(table_refs),
            "distinct_figure_references": len(fig_refs),
            "quantitative_evidence_mentions": quant_hits,
            "quantitative_per_1k_words": quant_per_1k,
        },
        "citation_readiness": {
            "ieee_in_text_markers": len(ieee_cites),
            "apa_in_text_markers": len(apa_cites),
            "total_in_text_citations": total_intext_cites,
            "citations_per_1k_words": cites_per_1k,
            "estimated_bibliography_entries": ref_entries_est,
        },
        "methodological_clarity": {
            "coverage_score": method_coverage,
            "signal_counts": method_hits,
        },
        "disclaimer": RESEARCH_DISCLAIMER,
    }


def compare_documents_by_provenance(
    evaluations: list[dict[str, Any]],
) -> dict[str, Any]:
    """Group academic reference evaluations strictly by provenance tier without mixing unknown and verified cohorts."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for ev in evaluations:
        tier = str(ev.get("provenance", {}).get("provenance_tier", "unknown"))
        grouped.setdefault(tier, []).append(ev)

    tier_summaries: dict[str, Any] = {}
    for tier, docs in grouped.items():
        n = len(docs)
        tier_summaries[tier] = {
            "document_count": n,
            "documents": [d["document"] for d in docs],
            "authorship_verified_cohort": tier == "verified_human_author",
            "avg_structural_completeness": round(
                sum(d["structural_completeness"]["score"] for d in docs) / n, 3
            ),
            "avg_methodological_clarity": round(
                sum(d["methodological_clarity"]["coverage_score"] for d in docs) / n, 3
            ),
            "avg_citations_per_1k_words": round(
                sum(d["citation_readiness"]["citations_per_1k_words"] for d in docs) / n, 2
            ),
            "avg_quantitative_per_1k_words": round(
                sum(d["evidence_presentation"]["quantitative_per_1k_words"] for d in docs) / n, 2
            ),
            "avg_sentence_length_cv": round(
                sum(d["technical_explanation"]["sentence_length_cv"] for d in docs) / n, 3
            ),
        }

    return {
        "provenance_segregation_enforced": True,
        "tier_summaries": tier_summaries,
        "individual_evaluations": evaluations,
        "disclaimer": RESEARCH_DISCLAIMER,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Optional standalone academic reference evaluator.")
    parser.add_argument(
        "--doc",
        default="research/archive/reference_fixtures/Learnova IPD Group 1.pdf",
        help="Optional PDF or DOCX reference path.",
    )
    args = parser.parse_args()
    p = Path(args.doc)
    if p.exists():
        print(json.dumps(evaluate_academic_reference(p), indent=2))
    else:
        print(f"Optional reference document not present at {p}; skipping.")
