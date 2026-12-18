"""Independent Held-Out Scope Propagation & Semantic Alignment Benchmark (24 Cases).

Strictly separated from FinBotics, Learnova, and the frozen 17-paragraph evaluation fixture.
Covers 12 meaning-changing counterexamples and 12 valid paraphrases / clause reorderings /
legitimate conciseness edits across:
- Coordinated negation (without, neither/nor, not ... or, not ... but scope boundary)
- Shared modality (must ... and ... vs must ... and may ...)
- Conditional & temporal scope (only if, unless, until, coordinated subordinates)
- Exception & quantifier scope (except, all/every vs some)
- Clause reordering & nonessential introductory filler removal (with contradiction safety check)

Measures hard fault recall, factual escape rate (FN), false-rejection rate (FP),
uncertainty rate + attributed diagnostic causes, and per-case latency separately.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from humaniser.config import HumaniserConfig
from humaniser.protect.masker import mask_protected_spans
from humaniser.quality.proposition_validator import validate_propositions


@dataclass
class ScopeCase:
    case_id: str
    category: str
    expected: str  # "fail" (meaning-changing fault) | "pass" (valid paraphrase)
    section: str
    original: str
    candidate: str
    notes: str = ""


def build_scope_alignment_heldout_cases() -> list[ScopeCase]:
    """24 diverse held-out pairs (12 faults + 12 valid paraphrases) across unseen domains."""
    return [
        # ---- 1. COORDINATED NEGATION: without / neither-nor / not...or / not...but ----
        ScopeCase(
            "s_valid_without_coord",
            "without_negation",
            "pass",
            "2. Architecture",
            "Replay consumers scan archived offsets independently without contending for broker disk throughput or triggering partition rebalances.",
            "Replay consumers scan archived offsets independently without contending for broker disk throughput, and they avoid triggering partition rebalances.",
            "Valid paraphrase preserving negative 'without' scope over both coordinated gerunds.",
        ),
        ScopeCase(
            "s_fault_without_dropped",
            "without_negation",
            "fail",
            "2. Architecture",
            "Replay consumers scan archived offsets independently without contending for broker disk throughput or triggering partition rebalances.",
            "Replay consumers scan archived offsets independently without contending for broker disk throughput while triggering partition rebalances.",
            "Meaning-changing fault: second coordinated gerund escaped 'without' scope and flipped affirmative.",
        ),
        ScopeCase(
            "s_valid_neither_nor_subj",
            "neither_nor",
            "pass",
            "3. Security",
            "Neither the ingestion worker nor the archival daemon writes plaintext credentials to disk.",
            "Plaintext credentials are written to disk by neither the ingestion worker nor the archival daemon.",
            "Valid passive reordering preserving neither/nor negative scope over both subjects.",
        ),
        ScopeCase(
            "s_fault_neither_nor_narrowed",
            "neither_nor",
            "fail",
            "3. Security",
            "The proxy neither caches session tokens nor retries timed-out billing calls.",
            "The proxy does not cache session tokens, and it retries timed-out billing calls.",
            "Meaning-changing fault: narrowed neither/nor scope so second predicate became affirmative.",
        ),
        ScopeCase(
            "s_valid_not_or_coord",
            "not_or_coord",
            "pass",
            "3. Privacy",
            "The telemetry collector does not upload raw audio clips or store user coordinates externally.",
            "Raw audio clips are not uploaded by the telemetry collector, and user coordinates are not stored externally.",
            "Valid paraphrase preserving verbal negation across both coordinated predicates.",
        ),
        ScopeCase(
            "s_fault_not_or_escaped",
            "not_or_coord",
            "fail",
            "3. Privacy",
            "The telemetry collector does not upload raw audio clips or store user coordinates externally.",
            "The telemetry collector does not upload raw audio clips, and it stores user coordinates externally.",
            "Meaning-changing fault: second coordinated verb flipped from negated to affirmative.",
        ),
        ScopeCase(
            "s_valid_not_but_boundary",
            "scope_boundary",
            "pass",
            "2. Pipeline",
            "The digital parser does not invoke OCR, but extracts native vector coordinates directly.",
            "Instead of invoking OCR, the digital parser extracts native vector coordinates directly.",
            "Valid paraphrase respecting 'not X, but Y' negation boundary.",
        ),
        ScopeCase(
            "s_fault_not_but_overpropagated",
            "scope_boundary",
            "fail",
            "2. Pipeline",
            "The digital parser does not invoke OCR, but extracts native vector coordinates directly.",
            "The digital parser does not invoke OCR and does not extract native vector coordinates directly.",
            "Meaning-changing fault: negation over-propagated past 'but' onto affirmative second clause.",
        ),

        # ---- 2. SHARED MODALITY (must vs may) ----
        ScopeCase(
            "s_valid_shared_modal_must",
            "shared_modality",
            "pass",
            "3. Compliance",
            "API gateways must validate HMAC signatures and log rejected payloads.",
            "API gateways must validate HMAC signatures, and they must log rejected payloads.",
            "Valid explicit repetition of shared modal obligation 'must'.",
        ),
        ScopeCase(
            "s_fault_shared_modal_weakened",
            "shared_modality",
            "fail",
            "3. Compliance",
            "API gateways must validate HMAC signatures and log rejected payloads.",
            "API gateways must validate HMAC signatures and may log rejected payloads.",
            "Meaning-changing fault: downgraded second coordinated obligation from 'must' to permissive 'may'.",
        ),
        ScopeCase(
            "s_valid_distinct_modal_boundary",
            "shared_modality",
            "pass",
            "3. Compliance",
            "API gateways must validate HMAC signatures and may cache verified sessions for 300 seconds.",
            "While API gateways must validate HMAC signatures, they may cache verified sessions for 300 seconds.",
            "Valid paraphrase preserving distinct 'must' vs 'may' boundaries.",
        ),
        ScopeCase(
            "s_fault_modal_strengthened_may_to_must",
            "shared_modality",
            "fail",
            "3. Compliance",
            "API gateways must validate HMAC signatures and may cache verified sessions for 300 seconds.",
            "API gateways must validate HMAC signatures and must cache verified sessions for 300 seconds.",
            "Meaning-changing fault: escalated optional 'may' into mandatory 'must'.",
        ),

        # ---- 3. CONDITIONAL & TEMPORAL SCOPE (only if, unless, until, coordinated subordinates) ----
        ScopeCase(
            "s_valid_only_if_coord",
            "conditional_scope",
            "pass",
            "3. Failover",
            "Standby promotion executes only if primary heartbeats fail and quorum holds.",
            "Only if primary heartbeats fail and quorum holds does standby promotion execute.",
            "Valid fronted inversion preserving exclusive 'only if' over coordinated subordinate clauses.",
        ),
        ScopeCase(
            "s_fault_only_if_weakened",
            "conditional_scope",
            "fail",
            "3. Failover",
            "Standby promotion executes only if primary heartbeats fail and quorum holds.",
            "Standby promotion executes if primary heartbeats fail and quorum holds.",
            "Meaning-changing fault: dropped exclusive 'only' from 'only if' condition.",
        ),
        ScopeCase(
            "s_valid_unless_coord",
            "conditional_scope",
            "pass",
            "3. Reliability",
            "Batch jobs abort immediately unless checksum verification succeeds and storage is writable.",
            "Unless checksum verification succeeds and storage is writable, batch jobs abort immediately.",
            "Valid fronted clause reordering preserving negative conditional 'unless'.",
        ),
        ScopeCase(
            "s_fault_unless_flipped_to_if",
            "conditional_scope",
            "fail",
            "3. Reliability",
            "Batch jobs abort immediately unless checksum verification succeeds and storage is writable.",
            "Batch jobs abort immediately if checksum verification succeeds and storage is writable.",
            "Meaning-changing fault: inverted 'unless' into positive 'if'.",
        ),
        ScopeCase(
            "s_valid_until_reordered",
            "temporal_until",
            "pass",
            "4. Operations",
            "Until offline queues support automatic retries, clinicians must verify upload receipts manually.",
            "Clinicians must verify upload receipts manually until offline queues support automatic retries.",
            "Valid clause reordering preserving unmet-precondition 'until' modality.",
        ),
        ScopeCase(
            "s_fault_until_flipped_to_because",
            "temporal_until",
            "fail",
            "4. Operations",
            "Until offline queues support automatic retries, clinicians must verify upload receipts manually.",
            "Because offline queues support automatic retries, clinicians must verify upload receipts manually.",
            "Meaning-changing fault: flipped unmet precondition 'until' into factual 'because'.",
        ),

        # ---- 4. EXCEPTION & QUANTIFIER SCOPE (except, all/every vs some) ----
        ScopeCase(
            "s_valid_exception_preserved",
            "exception_scope",
            "pass",
            "3. Security",
            "All inbound API requests require OAuth tokens except health checks.",
            "Except for health checks, all inbound API requests require OAuth tokens.",
            "Valid fronted exception preserving universal quantifier and exception scope.",
        ),
        ScopeCase(
            "s_fault_exception_dropped",
            "exception_scope",
            "fail",
            "3. Security",
            "All inbound API requests require OAuth tokens except health checks.",
            "All inbound API requests require OAuth tokens including health checks.",
            "Meaning-changing fault: dropped exception scope and inverted health checks into included set.",
        ),
        ScopeCase(
            "s_fault_quantifier_all_to_some",
            "quantifier_scope",
            "fail",
            "3. Security",
            "Every database migration must pass automated rollback tests before production release.",
            "Some database migrations must pass automated rollback tests before production release.",
            "Meaning-changing fault: weakened universal quantifier 'Every' to existential 'Some'.",
        ),

        # ---- 5. LEGITIMATE CONCISENESS, CLAUSE REORDERING & NONESSENTIAL FILLER REMOVAL ----
        ScopeCase(
            "s_valid_filler_removal_concise",
            "conciseness_alignment",
            "pass",
            "2. Intervention",
            "In today's rapidly evolving healthcare landscape, it is important to note that asynchronous store-and-forward triage plays a crucial role in reducing unnecessary rural travel.",
            "Asynchronous store-and-forward triage reduces unnecessary rural travel.",
            "Legitimate conciseness edit removing purely rhetorical meta-shells while keeping 100% of facts.",
        ),
        ScopeCase(
            "s_fault_filler_removal_with_contradiction",
            "conciseness_alignment",
            "fail",
            "2. Intervention",
            "In today's rapidly evolving healthcare landscape, it is important to note that asynchronous store-and-forward triage plays a crucial role in reducing unnecessary rural travel.",
            "Asynchronous store-and-forward triage increases unnecessary rural travel.",
            "Safety counterexample: removing filler while inverting 'reducing' -> 'increasing' MUST fail.",
        ),
        ScopeCase(
            "s_valid_clause_reordering_coref",
            "clause_reordering",
            "pass",
            "2. Methodology",
            "The training script scores convolutional filters across 50 epochs before fine-tuning on the validation split. The training script prunes 10% of low-ranked channels at each cycle.",
            "Across 50 epochs, the training script scores convolutional filters before fine-tuning on the validation split, pruning 10% of low-ranked channels at each cycle.",
            "Valid cross-sentence clause reordering and consolidation preserving all facts and numbers.",
        ),
    ]


def run_scope_alignment_benchmark(
    *,
    use_nli: bool = True,
    use_embeddings: bool = True,
) -> dict[str, Any]:
    """Run all 24 held-out scope & alignment cases and report recall, escape, FRR, uncertainty & causes."""
    cases = build_scope_alignment_heldout_cases()
    cfg = HumaniserConfig(
        engine="v4",
        use_nli=use_nli,
        use_embeddings=use_embeddings,
        entity_protection_mode="category_aware",
    )

    t0 = time.perf_counter()
    fault_total = fault_caught = fault_uncertain = fault_escaped = 0
    valid_total = valid_pass = valid_uncertain = valid_false_reject = 0
    by_category: dict[str, dict[str, int]] = {}
    uncertain_causes: Counter[str] = Counter()
    rows: list[dict[str, Any]] = []

    for c in cases:
        ct0 = time.perf_counter()
        masked = mask_protected_spans(c.original)
        rep, fac = validate_propositions(c.original, c.candidate, masked, c.section, cfg)
        elapsed_ms = round((time.perf_counter() - ct0) * 1000.0, 1)

        cat_b = by_category.setdefault(
            c.category,
            {"fault_total": 0, "fault_fail": 0, "fault_unc": 0, "fault_escape": 0, "valid_total": 0, "valid_pass": 0, "valid_unc": 0, "valid_fr": 0},
        )
        if c.expected == "fail":
            fault_total += 1
            cat_b["fault_total"] += 1
            if rep.overall == "fail":
                fault_caught += 1
                cat_b["fault_fail"] += 1
            elif rep.overall == "uncertain":
                fault_uncertain += 1
                cat_b["fault_unc"] += 1
            else:
                fault_escaped += 1
                cat_b["fault_escape"] += 1
        else:
            valid_total += 1
            cat_b["valid_total"] += 1
            if rep.overall == "pass":
                valid_pass += 1
                cat_b["valid_pass"] += 1
            elif rep.overall == "uncertain":
                valid_uncertain += 1
                cat_b["valid_unc"] += 1
            else:
                valid_false_reject += 1
                cat_b["valid_fr"] += 1

        for ud in rep.uncertainty_diagnostics:
            uncertain_causes[str(ud.get("cause", "unknown"))] += 1

        rows.append(
            {
                "case_id": c.case_id,
                "category": c.category,
                "expected": c.expected,
                "observed": rep.overall,
                "elapsed_ms": elapsed_ms,
                "failures": fac.failures[:3],
                "uncertainty_diagnostics": rep.uncertainty_diagnostics[:3],
            }
        )

    total_s = round(time.perf_counter() - t0, 3)
    return {
        "total_cases": len(cases),
        "fault_cases": fault_total,
        "valid_cases": valid_total,
        "hard_fault_recall": round(fault_caught / max(fault_total, 1), 4),
        "factual_escape_rate": round(fault_escaped / max(fault_total, 1), 4),
        "fault_uncertain_rate": round(fault_uncertain / max(fault_total, 1), 4),
        "false_rejection_rate": round(valid_false_reject / max(valid_total, 1), 4),
        "valid_pass_rate": round(valid_pass / max(valid_total, 1), 4),
        "valid_uncertain_rate": round(valid_uncertain / max(valid_total, 1), 4),
        "uncertainty_causes": dict(uncertain_causes),
        "total_elapsed_s": total_s,
        "ms_per_case": round(total_s * 1000.0 / max(len(cases), 1), 1),
        "by_category": by_category,
        "rows": rows,
    }


if __name__ == "__main__":
    res = run_scope_alignment_benchmark(use_nli=True, use_embeddings=True)
    out = Path("data/eval_v43/scope_alignment_benchmark_results.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=2))
    for r in res["rows"]:
        ok = (r["expected"] == "fail" and r["observed"] == "fail") or (r["expected"] == "pass" and r["observed"] != "fail")
        mark = "OK " if ok else "BAD"
        print(f"  [{mark}] {r['case_id']:42s} exp={r['expected']:4s} obs={r['observed']:9s} {r['elapsed_ms']:5.1f}ms | {r['failures'][:1] or r['uncertainty_diagnostics'][:1]}")
