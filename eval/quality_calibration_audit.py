"""Requirement 2: Quality Metric Calibration & Dimension-Correlation Audit.

Evaluates whether individual V4.2 quality dimensions correlate with independent rubric assessments
of clarity, coherence, and technical accuracy across 20 diverse multi-tier paragraphs (tiers 1..4),
and measures saturation rates (fraction >= 0.98).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

from humaniser.config import HumaniserConfig
from humaniser.quality.matrix import evaluate_stylistic_quality
from humaniser.style.profile import StyleProfile


@dataclass
class RatedSample:
    sample_id: str
    tier: int  # 1 (poor) .. 4 (strong)
    clarity_ref: float  # independent 1..5 rating
    coherence_ref: float  # independent 1..5 rating
    tech_accuracy_ref: float  # independent 1..5 rating
    overall_ref: float  # independent 1..5 rating
    section_title: str
    text: str


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 3:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0 or dy == 0:
        return 0.0
    return round(num / (dx * dy), 3)


def _ranks(vals: list[float]) -> list[float]:
    indexed = sorted(enumerate(vals), key=lambda kv: kv[1])
    out = [0.0] * len(vals)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            out[indexed[k][0]] = avg_rank
        i = j + 1
    return out


def _spearman(xs: list[float], ys: list[float]) -> float:
    return _pearson(_ranks(xs), _ranks(ys))


def build_calibration_corpus() -> list[RatedSample]:
    """20 independent multi-domain paragraphs spanning poor AI fluff (tier 1) to crisp technical prose (tier 4)."""
    return [
        # Tier 1: AI clichés, vague nouns, repetitive openers, passive filler, buzzword triads
        RatedSample(
            "t1_ai_systems", 1, 1.5, 1.5, 1.5, 1.5, "1. Introduction",
            "In today's rapidly evolving landscape, it is important to note that this system plays a crucial role. "
            "The system is utilized to leverage seamless, robust, and scalable things in order to process data. "
            "The system is designed to handle various aspects. The system is intended to enable multiple elements.",
        ),
        RatedSample(
            "t1_ai_biz", 1, 1.5, 2.0, 1.5, 1.5, "1. Executive Summary",
            "Furthermore, it can be noted that our platform delivers innovative, holistic, and transformative solutions. "
            "This ensures that different types of things are streamlined in order to improve productivity. "
            "This helps teams leverage several factors. This allows managers to address certain cases.",
        ),
        RatedSample(
            "t1_ai_med", 1, 2.0, 1.5, 2.0, 1.8, "1. Introduction",
            "It is crucial to note that diagnostic imaging plays a pivotal role in modern healthcare. "
            "The method is utilized to process various aspects of patient scans in order to produce outputs. "
            "The method is designed to handle multiple elements. The method is intended to support different types of things.",
        ),
        RatedSample(
            "t1_ai_gen", 1, 1.8, 1.8, 1.5, 1.7, "1. Overview",
            "In essence, urban transit plays a vital role in today's fast-paced cities. "
            "Additionally, it is important to note that planners must leverage efficient, sustainable, and reliable solutions. "
            "By doing so, various aspects are improved. Moreover, several factors are addressed.",
        ),
        RatedSample(
            "t1_ai_wordy", 1, 2.0, 2.0, 2.0, 2.0, "2. Background",
            "Due to the fact that a large number of sensors transmit records for the purpose of monitoring, "
            "the process of storing telemetry is utilized to support certain cases. "
            "In terms of performance, it is possible to observe various aspects with respect to latency.",
        ),
        # Tier 2: Factually concrete but monotone, repetitive openers, or wall-of-text sentences
        RatedSample(
            "t2_monotone_sys", 2, 2.8, 2.5, 3.5, 2.8, "3. Architecture",
            "The worker reads incoming events from Kafka topics every second. "
            "The worker validates schema headers against the registry before decoding. "
            "The worker writes normalized rows into PostgreSQL tables after verification.",
        ),
        RatedSample(
            "t2_long_sentence_med", 2, 2.5, 3.0, 3.8, 2.9, "2. Methods",
            "Blood samples were collected from all 412 enrolled adult participants across six regional teaching hospitals during morning fasting visits before centrifugation at 3000 rpm and immediate frozen storage at minus eighty degrees Celsius for subsequent batch analysis. "
            "All assays were run in duplicate by technicians who were blinded to treatment assignment and clinical outcomes across both study arms.",
        ),
        RatedSample(
            "t2_uniform_biz", 2, 3.0, 2.8, 3.3, 3.0, "2. Operations",
            "North American hubs processed 42,000 wholesale shipments during the second fiscal quarter. "
            "European warehouses fulfilled 31,500 regional retail orders within the same reporting period. "
            "Asian distribution centres dispatched 28,900 container lots under revised carrier contracts.",
        ),
        RatedSample(
            "t2_passive_gen", 2, 2.8, 2.8, 3.0, 2.8, "2. Policy",
            "Smart-card boarding logs were collected by transit agencies across fourteen bus corridors. "
            "Peak crowding intervals were calculated by transport analysts during winter weekday mornings. "
            "Updated timetables were published by municipal schedulers before the spring service change.",
        ),
        RatedSample(
            "t2_bare_pronoun", 2, 2.9, 2.4, 3.2, 2.8, "3. Design",
            "FastAPI parses webhook requests and checks HMAC signatures against rotated secrets. "
            "This helps prevent forged requests from reaching payment workers. "
            "It allows downstream queues to stay clean under load.",
        ),
        # Tier 3: Clean, defect-free, straightforward competent prose
        RatedSample(
            "t3_clean_sys", 3, 3.8, 3.8, 4.0, 3.8, "3. Architecture",
            "Kafka buffers burst telemetry from 12,000 field gateways. When traffic spikes, consumer workers scale horizontally without dropping packets. Settled batches flush to PostgreSQL every 60 seconds.",
        ),
        RatedSample(
            "t3_clean_med", 3, 3.9, 3.8, 4.2, 3.9, "3. Results",
            "Among the 412 participants, the low-sodium group lost 3.2 kg on average over 12 weeks. Systolic blood pressure also declined by 6.4 mmHg compared with controls (p < 0.01). Adverse events remained mild in both arms.",
        ),
        RatedSample(
            "t3_clean_biz", 3, 3.7, 3.7, 3.9, 3.8, "1. Summary",
            "Annual recurring revenue rose 18.4% to 3.8 million USD in Q3. Enterprise retention stayed strong at 97.9%, offsetting slower mid-market bookings. Operating margin expanded two points after cloud spend dropped.",
        ),
        RatedSample(
            "t3_clean_gen", 3, 3.8, 3.9, 3.6, 3.8, "2. Analysis",
            "Electric buses cut downtown tailpipe emissions quickly. However, depot charging requires costly transformer upgrades that can delay fleet rollouts by 18 months. Cities with phased grid plans avoid those bottlenecks.",
        ),
        RatedSample(
            "t3_clean_plain", 3, 3.6, 3.6, 3.5, 3.6, "4. Discussion",
            "Field sensors operate reliably during dry months, though coastal humidity corrodes exposed connectors after one year. Replacing open housings with sealed gaskets cut maintenance visits in half.",
        ),
        # Tier 4: Crisp, varied rhythm, cohesive, active, high technical specificity
        RatedSample(
            "t4_crisp_sys", 4, 4.7, 4.7, 4.9, 4.8, "4. Evaluation",
            "Async index compaction eliminated write stalls under burst loads. At 2,500 requests per second, p99 latency fell from 84 ms to 19 ms while CPU headroom stayed above 35%. Because Redis absorbs hot session reads, PostgreSQL handles transactional ledger commits without lock contention.",
        ),
        RatedSample(
            "t4_crisp_med", 4, 4.8, 4.6, 4.9, 4.8, "4. Discussion",
            "The plasma biomarker detected early-stage fibrosis with 91% sensitivity across Cohort A (n = 320). Specificity narrowed to 78% in patients over 75, pointing to age-related renal confounding. Prospective validation in multi-centre clinics must confirm those cutoffs before routine screening.",
        ),
        RatedSample(
            "t4_crisp_biz", 4, 4.6, 4.7, 4.7, 4.7, "2. Operations",
            "Port congestion pushed Q3 fulfilment costs up 14% across coastal lanes. By shifting 22% of bulk freight to inland rail hubs, regional teams trimmed average transit delays from nine days to four. Finance will audit carrier detention fees weekly until dwell times normalize.",
        ),
        RatedSample(
            "t4_crisp_gen", 4, 4.7, 4.8, 4.5, 4.7, "3. Findings",
            "Early snowmelt reshaped spring runoff across the basin. Because snowpack receded three weeks ahead of schedule, downstream reservoirs dropped 18% below seasonal norms by July. Canal operators responded by staggering irrigation releases across high-evaporation weeks.",
        ),
        RatedSample(
            "t4_crisp_design", 4, 4.6, 4.6, 4.8, 4.7, "3. Failover",
            "Standby promotion runs strictly on heartbeat timeouts. If the primary node stays silent for 15 seconds, the coordinator fences its storage lease and promotes the freshest replica. That lease boundary prevents split-brain writes even during asymmetric network partitions.",
        ),
    ]


def run_quality_calibration_audit() -> dict[str, Any]:
    """Evaluate V4.2 dimension correlations against independent quality ratings and measure saturation."""
    cfg = HumaniserConfig(engine="v4", use_nli=False, use_embeddings=False)
    prof = StyleProfile()
    corpus = build_calibration_corpus()

    rows: list[dict[str, Any]] = []
    for item in corpus:
        q = evaluate_stylistic_quality(item.text, item.text, item.section_title, cfg, prof)
        rows.append(
            {
                "sample_id": item.sample_id,
                "tier": item.tier,
                "ref_clarity": item.clarity_ref,
                "ref_coherence": item.coherence_ref,
                "ref_tech": item.tech_accuracy_ref,
                "ref_overall": item.overall_ref,
                "overall_score": q.overall_score,
                "defect_free_score": q.defect_free_score,
                "positive_quality_score": q.positive_quality_score,
                "clarity": q.clarity,
                "readability": q.readability,
                "coherence": q.coherence,
                "grammar": q.grammar,
                "conciseness": q.conciseness,
                "technical_precision": q.technical_precision,
                "style_alignment": q.style_alignment,
                "issue_density": q.issue_density_per_100w,
            }
        )

    dims = [
        "overall_score",
        "defect_free_score",
        "positive_quality_score",
        "clarity",
        "readability",
        "coherence",
        "grammar",
        "conciseness",
        "technical_precision",
        "style_alignment",
    ]
    correlations: dict[str, dict[str, float]] = {}
    for d in dims:
        vals = [r[d] for r in rows]
        correlations[d] = {
            "spearman_vs_overall": _spearman(vals, [r["ref_overall"] for r in rows]),
            "pearson_vs_overall": _pearson(vals, [r["ref_overall"] for r in rows]),
            "spearman_vs_clarity": _spearman(vals, [r["ref_clarity"] for r in rows]),
            "spearman_vs_coherence": _spearman(vals, [r["ref_coherence"] for r in rows]),
            "spearman_vs_tech": _spearman(vals, [r["ref_tech"] for r in rows]),
        }

    tier_means: dict[str, dict[str, float]] = {}
    for tier in (1, 2, 3, 4):
        sub = [r for r in rows if r["tier"] == tier]
        tier_means[f"tier_{tier}"] = {
            "n": len(sub),
            "mean_overall": round(sum(r["overall_score"] for r in sub) / len(sub), 3),
            "mean_defect_free": round(sum(r["defect_free_score"] for r in sub) / len(sub), 3),
            "mean_positive_quality": round(sum(r["positive_quality_score"] for r in sub) / len(sub), 3),
            "mean_issue_density": round(sum(r["issue_density"] for r in sub) / len(sub), 2),
        }

    overall_vals = [r["overall_score"] for r in rows]
    return {
        "sample_count": len(rows),
        "calibration_status": "provisional_uncalibrated",
        "overall_range": [min(overall_vals), max(overall_vals)],
        "saturated_count_ge_098": sum(1 for v in overall_vals if v >= 0.98),
        "tier_means": tier_means,
        "dimension_correlations": correlations,
    }


if __name__ == "__main__":
    print(json.dumps(run_quality_calibration_audit(), indent=2))
