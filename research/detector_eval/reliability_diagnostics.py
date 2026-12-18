"""Read-only Detector Reliability & Platform-Eligibility Diagnostics (Track A).

Strictly isolated under `research/detector_eval/` — NEVER imported by `humaniser/`.
Evaluates:
- Publicly disclosed minimum-length eligibility (Turnitin >=300 words guidance; Copyleaks >=350 characters)
- Provenance-segregated summaries (verified_author vs reference_unverified vs synthetic_draft vs ai_assisted)
- Cross-level granularity inconsistency (sentence vs paragraph vs document)
- Length sensitivity across word-count buckets
- Optional DOCX-vs-PDF extraction drift attachment.

NEVER treats detector classifications as proof of authorship or incorporates them into rewriting.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from research.detector_eval.extraction_audit import audit_docx_vs_pdf_extraction
from research.detector_eval.study import (
    LEARNOVA_PROVENANCE_METADATA,
    RESEARCH_DISCLAIMER,
    LabelledSample,
    _entropy_proxy_score,
    evaluate_detector_reliability,
)

# Publicly disclosed minimum-length guidelines (informational diagnostics only)
TURNITIN_MIN_WORDS_GUIDANCE = 300
COPYLEAKS_MIN_CHARS_GUIDANCE = 350


def check_disclosed_eligibility(text: str, *, label: str = "passage") -> dict[str, Any]:
    """Report whether a passage meets publicly disclosed minimum-length thresholds."""
    words = len(text.split())
    chars = len(text.strip())
    advisories: list[str] = []
    if words < TURNITIN_MIN_WORDS_GUIDANCE:
        advisories.append(
            f"Below Turnitin's disclosed {TURNITIN_MIN_WORDS_GUIDANCE}-word guidance ({words} words); "
            "higher false-positive risk on short passages."
        )
    if chars < COPYLEAKS_MIN_CHARS_GUIDANCE:
        advisories.append(
            f"Below Copyleaks' disclosed {COPYLEAKS_MIN_CHARS_GUIDANCE}-character minimum ({chars} chars); "
            "classifier confidence unreliable."
        )
    return {
        "label": label,
        "words": words,
        "characters": chars,
        "meets_turnitin_300w_guidance": words >= TURNITIN_MIN_WORDS_GUIDANCE,
        "meets_copyleaks_350c_minimum": chars >= COPYLEAKS_MIN_CHARS_GUIDANCE,
        "advisories": advisories,
    }


def run_reliability_diagnostics(
    samples: list[LabelledSample],
    *,
    source_docx: str | Path | None = None,
    exported_pdf: str | Path | None = None,
    threshold: float = 0.55,
) -> dict[str, Any]:
    """Run read-only, provenance-segregated reliability & eligibility diagnostics."""
    # Group strictly by authorship provenance label so unknown references never mix with verified human samples!
    by_label: dict[str, list[LabelledSample]] = {}
    for s in samples:
        by_label.setdefault(s.label, []).append(s)

    provenance_groups: dict[str, Any] = {}
    for lbl, grp in by_label.items():
        ev = evaluate_detector_reliability(grp, threshold=threshold)
        elig = [check_disclosed_eligibility(s.text, label=s.sample_id) for s in grp]
        below_300w = sum(1 for e in elig if not e["meets_turnitin_300w_guidance"])
        below_350c = sum(1 for e in elig if not e["meets_copyleaks_350c_minimum"])
        # Document-level concatenation check vs paragraph-level majority
        joined = " ".join(s.text for s in grp)
        doc_score = _entropy_proxy_score(joined)
        para_scores = [row["score"] for row in ev["samples"]]
        mean_para = round(sum(para_scores) / max(len(para_scores), 1), 4)
        provenance_groups[lbl] = {
            "sample_count": len(grp),
            "summary": ev["summary"],
            "document_concat_score": doc_score,
            "mean_paragraph_score": mean_para,
            "doc_vs_para_drift": round(doc_score - mean_para, 4),
            "passages_below_300w": below_300w,
            "passages_below_350_chars": below_350c,
        }

    extraction = None
    if source_docx is not None and exported_pdf is not None:
        extraction = audit_docx_vs_pdf_extraction(source_docx, exported_pdf)

    return {
        "mode": "read_only_reliability_diagnostics",
        "disclaimer": RESEARCH_DISCLAIMER,
        "learnova_provenance_record": LEARNOVA_PROVENANCE_METADATA,
        "disclosed_thresholds": {
            "turnitin_min_words": TURNITIN_MIN_WORDS_GUIDANCE,
            "turnitin_suppressed_band": "1%-19% reported as '*%' (exact value undisclosed)",
            "copyleaks_min_chars": COPYLEAKS_MIN_CHARS_GUIDANCE,
        },
        "provenance_groups": provenance_groups,
        "extraction_audit": extraction,
    }


def save_reliability_diagnostic_report(
    report: dict[str, Any],
    output_json: str | Path,
) -> Path:
    out = Path(output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
