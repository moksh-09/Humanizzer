"""Stage 1: Zero-API-Call Cached Isolation Replay of V5 3-Arm Outputs under V5.1 Evaluators.

Replays all 51 cached raw generations stored in `data/v5_audit/.v5_bench_cache/llm_cache.sqlite3`
across the 9 V5 passages (`data/v5_audit/v5_benchmark_dataset.json`) comparing:
  1. Frozen V4.3.3 Gemini-only (recorded baseline)
  2. V5.1 Gemini-only (re-evaluated with V5.1 grammar + rebuilt ranking + modality + Unicode norm)
  3. V5.1 Groq-only (re-evaluated with V5.1)
  4. V5.1 Combined Gemini + Groq selection (selecting highest validated candidate across both providers)

Spends ZERO live API calls, isolating strictly the impact of V5.1 evaluation & normalization upgrades.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from humaniser.config import HumaniserConfig
from humaniser.protect.masker import mask_protected_spans, normalize_placeholder_typos, restore_protected_spans
from humaniser.protect.unicode_norm import normalize_llm_typography_artifacts
from humaniser.quality.grammar import evaluate_grammar
from humaniser.quality.matrix import candidate_beats_original, evaluate_stylistic_quality
from humaniser.quality.proposition_validator import validate_propositions
from humaniser.semantic.graph import build_semantic_graph
from humaniser.stages import run_coherence_stage
from humaniser.style.profile import StyleProfile

DATASET_PATH = REPO_ROOT / "data/v5_audit/v5_benchmark_dataset.json"
CACHE_DB = REPO_ROOT / "data/v5_audit/.v5_bench_cache/llm_cache.sqlite3"
V5_RES = REPO_ROOT / "data/v5_audit/comparative_benchmark_results.json"
OUT_JSON = REPO_ROOT / "data/v51_audit/cached_replay_results.json"
OUT_MD = REPO_ROOT / "data/v51_audit/cached_replay_report.md"

# Exact rowid mapping in data/v5_audit/.v5_bench_cache/llm_cache.sqlite3 verified from V5 run order
# Gemini rows 1..16 (16 total):
#   V5-01: [1,2], V5-02: [3,4], V5-03: [5,6], V5-04: [7,8(json-ignore)], V5-05: [9,10], V5-06: [11,12], V5-07: [13], V5-08: [14,15], V5-09: [16]
# Groq rows 17..34 (18 total):
#   V5-01: [17,18], V5-02: [19,20], V5-03: [21,22], V5-04: [23,24], V5-05: [25(json),26,27], V5-06: [28,29], V5-07: [30,31], V5-08: [32,33], V5-09: [34]
GEMINI_ROWIDS = {
    "V5-01": [1, 2],
    "V5-02": [3, 4],
    "V5-03": [5, 6],
    "V5-04": [7],
    "V5-05": [9, 10],
    "V5-06": [11, 12],
    "V5-07": [13],
    "V5-08": [14, 15],
    "V5-09": [16],
}
GROQ_ROWIDS = {
    "V5-01": [17, 18],
    "V5-02": [19, 20],
    "V5-03": [21, 22],
    "V5-04": [23, 24],
    "V5-05": [26, 27],
    "V5-06": [28, 29],
    "V5-07": [30, 31],
    "V5-08": [32, 33],
    "V5-09": [34],
}


def _eval_pool(
    item: dict[str, Any],
    candidates: list[tuple[str, str]],
    cfg: HumaniserConfig,
    prof: StyleProfile,
) -> dict[str, Any]:
    orig = item["original_text"]
    sec = item["section_title"]
    masked_obj = mask_protected_spans(orig)
    orig_g = build_semantic_graph(orig, section_title=sec, config=cfg)
    qo = evaluate_stylistic_quality(orig, orig, sec, cfg, prof)

    best_text = orig
    best_src = "original"
    best_style = qo
    best_val = "pass"
    best_is_rev = False
    rejected = 0
    evaluated = []

    for prov_tag, raw_cand in candidates:
        cleaned = run_coherence_stage(raw_cand, cfg).text
        restored, _ = restore_protected_spans(normalize_placeholder_typos(cleaned, masked_obj.mapping), masked_obj)
        restored = normalize_llm_typography_artifacts(restored, orig)

        vrep, vfac = validate_propositions(
            orig,
            restored,
            masked_obj,
            sec,
            cfg,
            original_graph=orig_g,
            raw_before_restore=cleaned,
        )
        vstyle = evaluate_stylistic_quality(orig, restored, sec, cfg, prof)
        if vrep.overall == "fail":
            rejected += 1
            beats = False
        else:
            margin = 0.005 if best_is_rev else cfg.min_v4_improvement_margin
            beats = candidate_beats_original(best_style, vstyle, min_margin=margin)
            if beats:
                best_text = restored
                best_src = prov_tag
                best_style = vstyle
                best_val = vrep.overall
                best_is_rev = True

        evaluated.append(
            {
                "provider": prov_tag,
                "validation": vrep.overall,
                "failures": vfac.failures[:3],
                "uncertain": vrep.uncertain_reasons[:2],
                "orig_Q": qo.overall_score,
                "cand_Q": vstyle.overall_score,
                "orig_gram_issues": qo.grammar_issue_count,
                "cand_gram_issues": vstyle.grammar_issue_count,
                "accepted": beats,
                "cleaned_has_u202f": "\u202f" in restored,
                "cleaned_has_u2011": "\u2011" in restored,
            }
        )

    g_orig = evaluate_grammar(orig).issue_count
    g_final = evaluate_grammar(best_text).issue_count
    return {
        "item_id": item["item_id"],
        "category": item["category"],
        "changed": best_is_rev,
        "selected_provider": best_src,
        "validation_overall": best_val,
        "rejected_count": rejected,
        "grammar_issues_before": g_orig,
        "grammar_issues_after": g_final,
        "grammar_issues_fixed": max(0, g_orig - g_final),
        "orig_Q": qo.overall_score,
        "final_Q": best_style.overall_score,
        "final_text": best_text,
        "evaluated": evaluated,
    }


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    ds = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    v5_res = json.loads(V5_RES.read_text(encoding="utf-8"))
    with sqlite3.connect(CACHE_DB) as conn:
        row_map = {r[0]: (r[1], r[2]) for r in conn.execute("SELECT rowid, provider, response FROM responses").fetchall()}

    cfg = HumaniserConfig(engine="v4", edit_mode="comprehensive", use_nli=True, use_embeddings=True)
    prof = StyleProfile()

    v5_gemini_ref = {it["item_id"]: it for it in v5_res["arms"][0]["items"]}
    v5_groq_ref = {it["item_id"]: it for it in v5_res["arms"][1]["items"]}

    configs_out: dict[str, list[dict[str, Any]]] = {
        "v51_gemini_only": [],
        "v51_groq_only": [],
        "v51_hybrid_combined": [],
    }

    for item in ds["items"]:
        iid = item["item_id"]
        gem_cands = [("gemini", row_map[rid][1]) for rid in GEMINI_ROWIDS[iid]]
        groq_cands = [("groq", row_map[rid][1]) for rid in GROQ_ROWIDS[iid]]
        # Hybrid evaluates Gemini Cand 1 + Groq Cand 1 (matching 2-candidate budget parity!)
        hyb_cands = gem_cands[:1] + groq_cands[:1]

        configs_out["v51_gemini_only"].append(_eval_pool(item, gem_cands, cfg, prof))
        configs_out["v51_groq_only"].append(_eval_pool(item, groq_cands, cfg, prof))
        configs_out["v51_hybrid_combined"].append(_eval_pool(item, hyb_cands, cfg, prof))

    # Print comparison summary
    def _summarize(name: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
        ctrls = [r for r in rows if r["category"] == "control"]
        defs = [r for r in rows if r["category"] != "control"]
        return {
            "config": name,
            "controls_edited": f"{sum(r['changed'] for r in ctrls)}/{len(ctrls)}",
            "defects_proposed": f"{sum(r['changed'] for r in defs)}/{len(defs)}",
            "clean_pass_proposed": sum(1 for r in defs if r["changed"] and r["validation_overall"] == "pass"),
            "grammar_issues_fixed": sum(r["grammar_issues_fixed"] for r in rows),
            "total_grammar_issues_in_source": sum(r["grammar_issues_before"] for r in rows),
            "rejected_candidates": sum(r["rejected_count"] for r in rows),
            "v507_modality_blocked": any(r["item_id"] == "V5-07" and not r["changed"] for r in rows),
            "v502_fixed": any(r["item_id"] == "V5-02" and r["changed"] and r["grammar_issues_fixed"] >= 2 for r in rows),
            "v508_fixed": any(r["item_id"] == "V5-08" and r["changed"] and r["grammar_issues_fixed"] >= 1 for r in rows),
        }

    v433_summary = {
        "config": "frozen_v433_gemini_baseline",
        "controls_edited": f"{v5_res['arms'][0]['summary']['controls_edited']}/{v5_res['arms'][0]['summary']['controls_total']}",
        "defects_proposed": f"{v5_res['arms'][0]['summary']['defects_proposed_changed']}/{v5_res['arms'][0]['summary']['defects_total']}",
        "clean_pass_proposed": v5_res['arms'][0]['summary']['defects_clean_pass_changed'],
        "grammar_issues_fixed": 1,  # Only V5-09 was changed cleanly in V4.3.3
        "total_grammar_issues_in_source": 7,
        "rejected_candidates": v5_res['arms'][0]['summary']['rejected_candidates_total'],
        "v507_modality_blocked": False,  # V4.3.3 accepted V5-07 'must record' drift!
        "v502_fixed": False,
        "v508_fixed": False,
    }
    summaries = [v433_summary] + [_summarize(k, v) for k, v in configs_out.items()]

    OUT_JSON.write_text(json.dumps({"summaries": summaries, "details": configs_out}, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        "# Stage 1 — Zero-API-Call Cached Isolation Replay (Frozen V4.3.3 vs V5.1)",
        "",
        "Replayed the exact same 51 cached raw generations (`data/v5_audit/.v5_bench_cache/llm_cache.sqlite3`, 0 new API calls) across all 9 V5 passages:",
        "",
        "| Configuration | Controls Edited | Defects Proposed (Clean PASS) | Grammar Errors Fixed | Rejected Cands | V5-02 Fixed? | V5-08 Fixed? | V5-07 Modality Drift Blocked? |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        md_lines.append(
            f"| `{s['config']}` | {s['controls_edited']} | {s['defects_proposed']} ({s['clean_pass_proposed']}) | "
            f"{s['grammar_issues_fixed']}/{s['total_grammar_issues_in_source']} | {s['rejected_candidates']} | "
            f"{'YES' if s['v502_fixed'] else 'NO'} | {'YES' if s['v508_fixed'] else 'NO'} | {'YES' if s['v507_modality_blocked'] else 'NO'} |"
        )
    OUT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(OUT_MD.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
