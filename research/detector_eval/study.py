"""Phase 11: Standalone Independent Detector Reliability Research Package.

ISOLATION GUARANTEE:
- This package is strictly independent of `humaniser/engine/`, `humaniser/stages/`, and
  the writing optimisation loop. No editing module is permitted to import this package.
- Detector predictions are NEVER treated as proof of authorship or used as rewriting rewards.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from wordfreq import zipf_frequency

RESEARCH_DISCLAIMER = (
    "INDEPENDENT DETECTOR RELIABILITY STUDY: Predictions from local statistical or neural "
    "classifiers are NOT proof of authorship. Technical prose frequently triggers high "
    "false-positive rates depending on length, domain vocabulary, and extraction format."
)

# Verified provenance metadata for the Learnova reference documents (Requirement 1)
LEARNOVA_PROVENANCE_METADATA: dict[str, Any] = {
    "full_report": {
        "filename": "Learnova IPD Group 1.pdf",
        "page_count": 77,
        "authorship_status": "unverified_reference",
        "turnitin_verified": False,
        "notes": "77-page academic project report; authorship history unknown. Do NOT label as Turnitin-verified.",
    },
    "ieee_paper_turnitin_report": {
        "filename": "learnova_ieee-1.pdf",
        "page_count": 8,
        "word_count": 6276,
        "turnitin_similarity_pct": 7,
        "turnitin_ai_indicator": "*% (<20%, exact percentage undisclosed)",
        "assumed_zero_percent_ai": False,
        "is_verified_authorship_proof": False,
        "notes": (
            "Turnitin report applies exclusively to the 8-page paper learnova_ieee-1.pdf (6,276 words), "
            "NOT the 77-page project report. The '*%' indicator denotes below 20% with exact value undisclosed; "
            "it is neither 0% AI nor proof of human authorship."
        ),
    },
}


@dataclass
class LabelledSample:
    sample_id: str
    label: str  # "human" | "ai_generated" | "ai_assisted" | "reference_unverified"
    provenance: str
    granularity: str  # "sentence" | "paragraph" | "section" | "document"
    text: str


@dataclass
class DetectorMetrics:
    classifier_name: str
    sample_count: int
    false_positive_rate: float | None
    false_negative_rate: float | None
    accuracy: float | None
    length_sensitivity: dict[str, float] = field(default_factory=dict)
    cross_level_inconsistency_rate: float = 0.0
    disclaimer: str = RESEARCH_DISCLAIMER


def _entropy_proxy_score(text: str) -> float:
    """Simple transparent local predictability score (0..1, higher = more predictable/uniform)."""
    words = [w.lower() for w in re.findall(r"[A-Za-z]{3,}", text)]
    if len(words) < 5:
        return 0.5
    surprisals = [(9.0 - max(1.5, min(zipf_frequency(w, "en"), 8.0))) * math.log2(10.0) for w in words]
    mean_s = sum(surprisals) / len(surprisals)
    var_s = sum((x - mean_s) ** 2 for x in surprisals) / len(surprisals)
    # Lower entropy & lower variance -> higher predictability proxy
    pred = 1.0 / (1.0 + math.exp((mean_s - 13.5) * 0.45 + (math.sqrt(var_s) - 3.0) * 0.35))
    return round(pred, 4)


def extract_pdf_reference_samples(
    pdf_path: str | Path,
    *,
    provenance: str = (
        "reference_unverified_authorship (Learnova IPD Group 1.pdf, 77 pages; NOT Turnitin-verified as a whole; "
        "separate Turnitin report applies only to learnova_ieee-1.pdf: 8 pages, 6,276 words, 7% similarity, *% <20% AI undisclosed)"
    ),
    max_paragraphs: int = 20,
) -> list[LabelledSample]:
    """Extract clean prose paragraphs from a reference PDF for multi-level reliability measurement."""
    import pymupdf

    doc = pymupdf.open(str(pdf_path))
    samples: list[LabelledSample] = []
    for page in doc:
        for blk in page.get_text("blocks"):
            txt = " ".join(str(blk[4]).split())
            if len(txt.split()) < 35 or "...." in txt or ". . ." in txt:
                continue
            if txt.lower().startswith(("table ", "figure ", "list of ", "references")):
                continue
            samples.append(
                LabelledSample(
                    sample_id=f"ref_p{len(samples) + 1:03d}",
                    label="reference_unverified",
                    provenance=provenance,
                    granularity="paragraph",
                    text=txt,
                )
            )
            if len(samples) >= max_paragraphs:
                break
        if len(samples) >= max_paragraphs:
            break
    doc.close()
    return samples


def evaluate_detector_reliability(
    samples: list[LabelledSample],
    *,
    threshold: float = 0.55,
) -> dict[str, Any]:
    """Evaluate predictability classifier behaviour across length buckets and granularities."""
    tp = fp = tn = fn = 0
    by_len_bucket: dict[str, list[float]] = {"short(<40w)": [], "medium(40-90w)": [], "long(>90w)": []}
    cross_level_flips = 0
    cross_level_total = 0
    rows: list[dict[str, Any]] = []

    for s in samples:
        score = _entropy_proxy_score(s.text)
        pred_ai = score >= threshold
        wc = len(s.text.split())
        bucket = "short(<40w)" if wc < 40 else ("medium(40-90w)" if wc <= 90 else "long(>90w)")
        by_len_bucket[bucket].append(score)

        # Only compute FPR/FNR/accuracy on genuinely labelled human vs ai_generated samples
        if s.label == "human":
            if pred_ai:
                fp += 1
            else:
                tn += 1
        elif s.label in ("ai_generated", "ai_assisted"):
            if pred_ai:
                tp += 1
            else:
                fn += 1

        # Measure sentence-vs-paragraph classification inconsistency on multi-sentence samples
        sents = [seg.strip() for seg in re.split(r"(?<=[.!?])\s+", s.text) if len(seg.split()) >= 8]
        if len(sents) >= 2:
            cross_level_total += 1
            sent_preds = [_entropy_proxy_score(seg) >= threshold for seg in sents]
            if any(p != pred_ai for p in sent_preds):
                cross_level_flips += 1

        rows.append(
            {
                "sample_id": s.sample_id,
                "label": s.label,
                "provenance": s.provenance,
                "words": wc,
                "score": score,
                "predicted_flag": pred_ai,
            }
        )

    fpr = round(fp / (fp + tn), 3) if (fp + tn) > 0 else None
    fnr = round(fn / (fn + tp), 3) if (fn + tp) > 0 else None
    acc = round((tp + tn) / (tp + tn + fp + fn), 3) if (tp + tn + fp + fn) > 0 else None
    len_sens = {
        k: round(sum(v) / len(v), 3)
        for k, v in by_len_bucket.items()
        if v
    }
    inconsistency = round(cross_level_flips / max(cross_level_total, 1), 3)

    summary = DetectorMetrics(
        classifier_name="local_entropy_predictability_proxy",
        sample_count=len(samples),
        false_positive_rate=fpr,
        false_negative_rate=fnr,
        accuracy=acc,
        length_sensitivity=len_sens,
        cross_level_inconsistency_rate=inconsistency,
    )
    return {"summary": asdict(summary), "samples": rows}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Optional standalone detector reliability study.")
    parser.add_argument(
        "--pdf",
        default="research/archive/reference_fixtures/Learnova IPD Group 1.pdf",
        help="Optional reference PDF path.",
    )
    args = parser.parse_args()
    pdf = Path(args.pdf)
    if pdf.exists():
        ref_samples = extract_pdf_reference_samples(pdf, max_paragraphs=15)
        print(json.dumps(evaluate_detector_reliability(ref_samples)["summary"], indent=2))
    else:
        print(f"Optional reference PDF not present at {pdf}; skipping.")
