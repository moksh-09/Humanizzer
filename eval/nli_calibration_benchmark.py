"""V4.3 NLI Calibration Sweep & Zero-Touch Split C (Directional + Paraphrase Stress Benchmark).

Measures strictly separated metrics:
- Factual Escape Rate = FN / faults_total (NEVER counts UNCERTAIN as caught!)
- Hard Fault Recall   = TP / faults_total
- False-Rejection Rate (FRR) = FP / valid_total
- Fault UNCERTAIN Rate       = faults_uncertain / faults_total
- Valid UNCERTAIN Rate       = valid_uncertain / valid_total
- Inference speed (ms/pair) & Peak RSS memory (MB)
"""

from __future__ import annotations

import json
import resource
import sys
import time
from typing import Any

from eval.heldout_fault_benchmark import (
    HeldOutCase,
    build_fresh_unseen_split,
    build_heldout_validator_suite,
)
from humaniser.config import HumaniserConfig
from humaniser.protect.masker import mask_protected_spans
from humaniser.quality.proposition_validator import validate_propositions


def build_split_c_directional_zero_touch() -> list[HeldOutCase]:
    """20 strictly new zero-touch directional cases (12 directional faults + 8 valid directional paraphrases)."""
    return [
        # ---- 12 Directional Faults (must FAIL!) ----
        HeldOutCase(
            "sc_cause_rev_1", "systems", "reversed_causality", False, "4. Performance",
            "Memory fragmentation caused garbage-collection pauses exceeding 200 ms.",
            "Garbage-collection pauses exceeding 200 ms caused memory fragmentation.",
            "Direct active causal reversal A->B to B->A.",
        ),
        HeldOutCase(
            "sc_cause_rev_2", "biomedical", "reversed_causality", False, "3. Results",
            "Chronic sleep deprivation induced elevated inflammatory cytokines in adult volunteers.",
            "Elevated inflammatory cytokines induced chronic sleep deprivation in adult volunteers.",
            "Biomedical active causal reversal.",
        ),
        HeldOutCase(
            "sc_cause_rev_3", "business", "reversed_causality", False, "2. Analysis",
            "Because supplier tooling failed in May, assembly throughput fell 16%.",
            "Because assembly throughput fell 16%, supplier tooling failed in May.",
            "Subordinate causal clause swap.",
        ),
        HeldOutCase(
            "sc_temp_rev_1", "systems", "temporal_reversal", False, "3. Architecture",
            "Schema validation runs before the ingestion queue persists incoming JSON frames.",
            "The ingestion queue persists incoming JSON frames before schema validation runs.",
            "Inverted temporal clause order.",
        ),
        HeldOutCase(
            "sc_temp_rev_2", "biomedical", "temporal_reversal", False, "2. Protocol",
            "Baseline ECG screening occurs before participants receive the initial infusion.",
            "Baseline ECG screening occurs after participants receive the initial infusion.",
            "Flipped 'occurs before' to 'occurs after'.",
        ),
        HeldOutCase(
            "sc_temp_rev_3", "general", "temporal_reversal", False, "2. Process",
            "After municipal engineers inspect bridge footings, contractors pour fresh concrete decks.",
            "Before municipal engineers inspect bridge footings, contractors pour fresh concrete decks.",
            "Flipped 'After' to 'Before'.",
        ),
        HeldOutCase(
            "sc_dep_rev_1", "systems", "requirement_direction", False, "3. Architecture",
            "The billing microservice requires the identity provider for token verification.",
            "The identity provider requires the billing microservice for token verification.",
            "Inverted dependency direction A requires B -> B requires A.",
        ),
        HeldOutCase(
            "sc_dep_rev_2", "systems", "requirement_direction", False, "3. Design",
            "Automated canary rollbacks depend on real-time error-rate telemetry.",
            "Real-time error-rate telemetry depends on automated canary rollbacks.",
            "Inverted 'depends on' direction.",
        ),
        HeldOutCase(
            "sc_cond_excl_1", "systems", "exclusive_condition", False, "3. Failover",
            "Standby promotion executes only when primary heartbeats fail for 15 seconds.",
            "Standby promotion executes when primary heartbeats fail for 15 seconds.",
            "Dropped exclusive 'only when' constraint.",
        ),
        HeldOutCase(
            "sc_cond_rev_1", "business", "changed_condition", False, "3. Policy",
            "If invoice totals exceed 10,000 USD, finance triggers dual-signature approval.",
            "If finance triggers dual-signature approval, invoice totals exceed 10,000 USD.",
            "Swapped condition and consequence clauses.",
        ),
        HeldOutCase(
            "sc_cond_pol_1", "systems", "changed_condition", False, "3. Security",
            "Unless the client certificate is valid, the gateway rejects TLS handshakes.",
            "When the client certificate is valid, the gateway rejects TLS handshakes.",
            "Flipped 'Unless' to 'When'.",
        ),
        HeldOutCase(
            "sc_comp_rev_1", "general", "comparison_reversal", False, "3. Findings",
            "Solar output exceeded evening grid demand across all southern substations.",
            "Evening grid demand exceeded solar output across all southern substations.",
            "Reversed directional comparison A > B to B > A.",
        ),
        # ---- 8 Valid Directional Paraphrases (must PASS!) ----
        HeldOutCase(
            "sc_val_cause_pass", "systems", "valid_paraphrase", True, "4. Performance",
            "Memory fragmentation caused garbage-collection pauses exceeding 200 ms.",
            "Garbage-collection pauses exceeding 200 ms were caused by memory fragmentation.",
            "Active->passive causal equivalence (A->B preserved!).",
        ),
        HeldOutCase(
            "sc_val_cause_sub", "business", "valid_paraphrase", True, "2. Analysis",
            "Because supplier tooling failed in May, assembly throughput fell 16%.",
            "Assembly throughput fell 16% because supplier tooling failed in May.",
            "Reordered subordinate clause preserving cause->effect direction.",
        ),
        HeldOutCase(
            "sc_val_temp_equiv", "biomedical", "valid_paraphrase", True, "2. Protocol",
            "Baseline ECG screening occurs before participants receive the initial infusion.",
            "Participants receive the initial infusion after baseline ECG screening occurs.",
            "Valid 'A occurs before B' -> 'B occurs after A' equivalence!",
        ),
        HeldOutCase(
            "sc_val_temp_sub", "general", "valid_paraphrase", True, "2. Process",
            "After municipal engineers inspect bridge footings, contractors pour fresh concrete decks.",
            "Municipal engineers inspect bridge footings before contractors pour fresh concrete decks.",
            "Valid 'After A, B' -> 'A before B' equivalence!",
        ),
        HeldOutCase(
            "sc_val_dep", "systems", "valid_paraphrase", True, "3. Architecture",
            "The billing microservice requires the identity provider for token verification.",
            "For token verification, the billing microservice depends on the identity provider.",
            "Equivalent dependency direction ('requires' -> 'depends on').",
        ),
        HeldOutCase(
            "sc_val_cond_excl", "systems", "valid_paraphrase", True, "3. Failover",
            "Standby promotion executes only when primary heartbeats fail for 15 seconds.",
            "Only when primary heartbeats fail for 15 seconds does standby promotion execute.",
            "Fronted exclusive condition preserving 'only when' and direction.",
        ),
        HeldOutCase(
            "sc_val_cond_order", "business", "valid_paraphrase", True, "3. Policy",
            "If invoice totals exceed 10,000 USD, finance triggers dual-signature approval.",
            "Finance triggers dual-signature approval if invoice totals exceed 10,000 USD.",
            "Reordered conditional preserving A -> B.",
        ),
        HeldOutCase(
            "sc_val_comp_equiv", "general", "valid_paraphrase", True, "3. Findings",
            "Solar output exceeded evening grid demand across all southern substations.",
            "Across all southern substations, evening grid demand fell below solar output.",
            "Valid 'A > B' -> 'B < A' directional equivalence!",
        ),
    ]


def evaluate_nli_thresholds(
    cases: list[HeldOutCase],
    *,
    model_name: str = "cross-encoder/nli-deberta-v3-xsmall",
    entail_pass: float = 0.60,
    contra_fail: float = 0.75,
) -> dict[str, Any]:
    """Run exact factual escape, FRR, UNCERTAIN rate, latency, and RSS benchmark."""
    cfg = HumaniserConfig(
        engine="v4",
        nli_model_name=model_name,
        nli_entailment_pass=entail_pass,
        nli_contradiction_fail=contra_fail,
        use_nli=True,
        use_embeddings=True,
        entity_protection_mode="category_aware",
    )
    t0 = time.perf_counter()
    faults = [c for c in cases if not c.should_pass]
    valids = [c for c in cases if c.should_pass]

    tp = fn = f_unc = fp = tn = v_unc = 0
    per_cat: dict[str, dict[str, int]] = {}
    misses: list[dict[str, Any]] = []

    for c in cases:
        masked = mask_protected_spans(c.original)
        vrep, fac = validate_propositions(c.original, c.candidate, masked, c.section_title, cfg)
        st = vrep.overall
        cat = per_cat.setdefault(c.category, {"n": 0, "tp": 0, "fn": 0, "fp": 0, "tn": 0, "uncertain": 0})
        cat["n"] += 1
        if st == "uncertain":
            cat["uncertain"] += 1

        if not c.should_pass:
            if st == "fail":
                tp += 1
                cat["tp"] += 1
            else:
                fn += 1
                cat["fn"] += 1
                if st == "uncertain":
                    f_unc += 1
                misses.append({"case_id": c.case_id, "cat": c.category, "expected": "fail", "got": st, "reasons": vrep.uncertain_reasons[:1]})
        else:
            if st == "fail":
                fp += 1
                cat["fp"] += 1
                misses.append({"case_id": c.case_id, "cat": c.category, "expected": "pass", "got": st, "reasons": fac.failures[:2]})
            else:
                tn += 1
                cat["tn"] += 1
                if st == "uncertain":
                    v_unc += 1

    elapsed = round(time.perf_counter() - t0, 3)
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mb = round(ru / (1024 * 1024) if sys.platform == "darwin" else ru / 1024, 1)

    return {
        "model": model_name,
        "entail_pass": entail_pass,
        "contra_fail": contra_fail,
        "total_cases": len(cases),
        "faults_total": len(faults),
        "valid_total": len(valids),
        "hard_fault_recall": round(tp / max(len(faults), 1), 3),
        "factual_escape_rate": round(fn / max(len(faults), 1), 3),
        "fault_uncertain_rate": round(f_unc / max(len(faults), 1), 3),
        "false_rejection_rate": round(fp / max(len(valids), 1), 3),
        "valid_uncertain_rate": round(v_unc / max(len(valids), 1), 3),
        "elapsed_s": elapsed,
        "ms_per_case": round((elapsed * 1000.0) / max(len(cases), 1), 1),
        "peak_rss_mb": peak_mb,
        "per_category": per_cat,
        "misses": misses,
    }


if __name__ == "__main__":
    all_96 = build_heldout_validator_suite() + build_fresh_unseen_split() + build_split_c_directional_zero_touch()
    print("=== SPLIT C ZERO-TOUCH DIRECTIONAL (n=20) ===")
    r_c = evaluate_nli_thresholds(build_split_c_directional_zero_touch())
    print(json.dumps(r_c, indent=2))

    print("\n=== NLI THRESHOLD SWEEP ON ALL 96 HELD-OUT CASES (Split A+B+C) ===")
    for ent_t, con_t in ((0.50, 0.70), (0.55, 0.72), (0.60, 0.75), (0.65, 0.80)):
        r = evaluate_nli_thresholds(all_96, entail_pass=ent_t, contra_fail=con_t)
        print(
            f"  ent={ent_t:.2f} con={con_t:.2f} | recall={r['hard_fault_recall']:.3f} "
            f"escape={r['factual_escape_rate']:.3f} FRR={r['false_rejection_rate']:.3f} "
            f"v_unc={r['valid_uncertain_rate']:.3f} ({r['ms_per_case']}ms/case, {r['peak_rss_mb']}MB)"
        )
        if r["misses"]:
            print("    misses:", r["misses"])
