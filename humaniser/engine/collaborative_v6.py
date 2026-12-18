"""Phase 6 — V6 Collaborative Multi-Approach Generation & Cross-Model Critique Engine.

Coordinates Gemini and Groq (or single-provider / local Ollama fallback) across:
  1. Six-level linguistic diagnosis (L1-L6) & verified Phase-10 semantic graph.
  2. Multi-approach candidate generation (Approaches A-E: Structural Reconstruction, Plain-Language
     Simplification, Technical Precision, Sentence/Paragraph Coherence, Comprehensive Editorial).
  3. Cross-model structured peer critique (Gemini critiques Groq candidates; Groq critiques Gemini
     candidates for factual shifts, omissions, grammar weaknesses, and coherence problems).
  4. Critique-driven targeted revision rounds with convergence early stopping.
  5. Zero-cumulative-drift selection strictly anchored to Candidate 0 (Original) via 12-dim V6 quality
     and mandatory Phase-10 factual/proposition/NLI/graph safeguards.

Cache hits NEVER consume the live API call budget; quota exhaustion on one provider degrades
cleanly to the surviving provider without aborting the document.
"""

from __future__ import annotations

import json
import re
from collections import Counter

from humaniser.config import HumaniserConfig
from humaniser.engine.editor_v4 import V4EditResult
from humaniser.engine.reconstructor_v6 import (
    build_v6_approach_prompt,
    build_v6_critique_revision_prompt,
    build_v6_cross_critique_prompt,
)
from humaniser.engine.sentence_group_v6 import reconstruct_paragraph_by_groups
from humaniser.linguistic.diagnostics_v6 import compute_linguistic_diagnostics
from humaniser.linguistic.multilevel import (
    DocumentLinguisticProfile,
    analyze_paragraph_multilevel,
)
from humaniser.llm.provider import LLMProvider, QuotaExhaustedError
from humaniser.protect.masker import mask_protected_spans, restore_protected_spans
from humaniser.protect.unicode_norm import normalize_llm_typography_artifacts
from humaniser.quality.experimental import measure_experimental_signals
from humaniser.quality.proposition_validator import validate_propositions
from humaniser.quality.ranking_v6 import (
    V6QualityScore,
    evaluate_v6_quality,
    select_best_v6_candidate,
)
from humaniser.segment.splitter import split_sentences
from humaniser.semantic.graph import build_semantic_graph
from humaniser.structure.models import (
    ContextPack,
    EditPlan,
    FactualValidationResult,
    RevisionEntry,
    ValidationReport,
)
from humaniser.style.profile import StyleProfile


def _norm_dedup(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _parse_critique_json(raw: str) -> dict:
    """Safely parse a structured JSON critique returned by Gemini or Groq."""
    if not raw:
        return {}
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
    return {}


def _clean_llm_output(raw: str) -> str:
    txt = raw.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```[a-z]*\s*|\s*```$", "", txt, flags=re.IGNORECASE | re.DOTALL).strip()
    if len(txt) >= 2 and ((txt[0] == '"' and txt[-1] == '"') or (txt[0] == "'" and txt[-1] == "'")):
        txt = txt[1:-1].strip()
    # Collapse accidental multi-paragraph breaks inside a single-paragraph reconstruction
    txt = re.sub(r"\s*\n+\s*", " ", txt)
    return re.sub(r"\s+", " ", txt).strip()


def _call_provider_counted(
    provider: LLMProvider,
    system: str,
    user: str,
    *,
    temperature: float,
    max_tokens: int,
    json_mode: bool = False,
    cache_salt: str = "",
) -> tuple[str | None, bool]:
    """Call provider and return (raw_text, consumed_live_network_call). Cache hits return consumed=False!"""
    before_calls = provider.quota.calls_made_session if provider.quota is not None else 0
    raw = provider.generate(
        system,
        user,
        temperature=temperature,
        max_tokens=max_tokens,
        json_mode=json_mode,
        cache_salt=cache_salt,
    )
    if provider.quota is not None:
        consumed_live = provider.quota.calls_made_session > before_calls
    else:
        consumed_live = bool(raw)
    return raw, consumed_live


def edit_paragraph_v6(
    original_text: str,
    context_pack: ContextPack,
    config: HumaniserConfig,
    llm: LLMProvider,
    profile: StyleProfile,
    recent_families: list[str],
    doc_opener_counts: Counter[str],
    *,
    remaining_call_budget: int = 80,
    block_type: str = "body",
    secondary_llm: LLMProvider | None = None,
    tertiary_llm: LLMProvider | None = None,
    doc_profile: DocumentLinguisticProfile | None = None,
) -> V4EditResult:
    """Execute full V6/V6.1 L1-L6 analysis, contextual 2-3 sentence-group reconstruction, tri-model critique, and zero-drift selection."""
    section_title = context_pack.section_title
    is_comp_para = config.edit_mode == "comprehensive_paraphrase"
    mlx_scorer = next(
        (p for p in (llm, secondary_llm, tertiary_llm) if p is not None and p.name.startswith("mlx:") and p.available),
        None,
    )
    orig_analysis = analyze_paragraph_multilevel(
        original_text,
        section_title=section_title,
        config=config,
        doc_profile=doc_profile,
        block_type=block_type,
        include_predictability_diagnostic=True,
    )
    orig_graph = build_semantic_graph(
        original_text,
        section_title=section_title,
        config=config,
        llm=llm if config.enable_llm_decomposition else None,
    )
    masked_obj = mask_protected_spans(
        original_text,
        glossary=config.glossary,
    )

    orig_v6 = evaluate_v6_quality(
        original_text,
        original_text,
        section_title,
        config,
        profile,
        doc_profile=doc_profile,
        orig_analysis=orig_analysis,
        cand_analysis=orig_analysis,
        block_type=block_type,
    )
    assert orig_v6.stylistic_compat is not None
    stylistic_before = orig_v6.stylistic_compat

    orig_report, orig_factual = validate_propositions(
        original_text,
        original_text,
        masked_obj,
        section_title,
        config,
        original_graph=orig_graph,
    )

    # Compatibility EditPlan for manifest & HTML UI
    compat_level = (
        "keep"
        if orig_analysis.plan.level == "keep"
        else ("sentence" if orig_analysis.plan.level == "targeted_polish" else "paragraph")
    )
    planned_budget = (
        0
        if orig_analysis.plan.level == "keep"
        else max(config.num_candidates + config.v6_critique_rounds * 2 + config.max_rounds, config.num_candidates)
    )
    edit_plan = EditPlan(
        level=compat_level,  # type: ignore[arg-type]
        issue_density_per_100w=stylistic_before.issue_density_per_100w,
        reasons=list(orig_analysis.plan.editorial_diagnostics[:4]) or [f"v6_{orig_analysis.plan.level}"],
        target_sentences=list(orig_analysis.plan.target_sentences),
        call_budget=planned_budget,
    )

    history: list[RevisionEntry] = [
        RevisionEntry(
            round_num=0,
            candidate_id="r0_c0_original",
            text=original_text,
            factual=orig_factual,
            stylistic=stylistic_before,
            accepted=True,
            reason=(
                f"Baseline unchanged original (V6 Q={orig_v6.overall_score:.3f}, "
                f"defects={orig_v6.total_defects}, structural={orig_v6.structural_defects})"
            ),
            validation_report=orig_report.to_dict(),
        )
    ]

    orig_diag_v61 = compute_linguistic_diagnostics(
        original_text,
        mlx_scorer=mlx_scorer if config.enable_experimental_signals else None,
    )
    trace: list[dict] = [
        {
            "stage": "v6_multilevel_before",
            "data": orig_analysis.to_dict(),
        },
        {
            "stage": "v6_quality_before",
            "data": orig_v6.to_dict(),
        },
        {
            "stage": "v61_diagnostics_before",
            "data": orig_diag_v61.to_dict(),
        },
    ]

    # Triage keep shortcut (0 API calls when truly clean in conservative mode or budget exhausted)
    if orig_analysis.plan.level == "keep" or not llm.available or remaining_call_budget <= 0:
        exp_sig = measure_experimental_signals(original_text, config)
        return V4EditResult(
            original_text=original_text,
            final_text=original_text,
            accepted_revision=False,
            needs_human_review=False,
            retention_reason="triage_keep" if orig_analysis.plan.level == "keep" else "budget_exhausted",
            rejected_candidates_count=0,
            edit_plan=edit_plan,
            semantic_graph=orig_graph,
            validation_report=orig_report,
            factual=orig_factual,
            stylistic_before=stylistic_before,
            stylistic_after=stylistic_before,
            experimental=exp_sig,
            api_calls_used=0,
            api_call_breakdown={},
            revision_history=history,
            trace=trace,
        )

    live_calls_used = 0
    call_breakdown: dict[str, int] = {
        "round_0_initial": 0,
        "v61_sentence_group": 0,
        "v6_cross_critique": 0,
        "round_1_repair": 0,
        "round_2_repair": 0,
    }
    quota_exhausted_flag = False
    has_secondary = bool(secondary_llm is not None and secondary_llm.available)
    has_tertiary = bool(tertiary_llm is not None and tertiary_llm.available)
    active_providers: list[LLMProvider] = [llm]
    if has_secondary and secondary_llm is not None:
        active_providers.append(secondary_llm)
    if has_tertiary and tertiary_llm is not None:
        active_providers.append(tertiary_llm)
    exhausted_names: set[str] = set()
    sentence_group_traces: list[dict] = []

    def _can_spend() -> bool:
        return live_calls_used < remaining_call_budget

    def _is_alive(prov: LLMProvider | None) -> bool:
        return bool(prov is not None and prov.available and prov.name not in exhausted_names)

    seen_candidates: set[str] = {_norm_dedup(original_text)}
    # Track all evaluated non-original candidates: (cid, text, provider_tag, vrep, vfac, v6_score, analysis)
    pool: list[tuple[str, str, str, ValidationReport, FactualValidationResult, V6QualityScore, object]] = []
    critiques_log: list[dict] = []

    def _register_candidate(cid: str, restored: str, prov_name: str, raw_before_restore: str | None = None) -> None:
        if not restored or _norm_dedup(restored) in seen_candidates:
            return
        seen_candidates.add(_norm_dedup(restored))
        vrep, vfac = validate_propositions(
            original_text,
            restored,
            masked_obj,
            section_title,
            config,
            original_graph=orig_graph,
            raw_before_restore=raw_before_restore,
        )
        c_ana = analyze_paragraph_multilevel(
            restored,
            section_title=section_title,
            config=config,
            doc_profile=doc_profile,
            original_text=original_text,
            block_type=block_type,
            include_predictability_diagnostic=True,
        )
        v6_sc = evaluate_v6_quality(
            original_text,
            restored,
            section_title,
            config,
            profile,
            doc_profile=doc_profile,
            orig_analysis=orig_analysis,
            cand_analysis=c_ana,
            block_type=block_type,
        )
        pool.append((cid, restored, prov_name, vrep, vfac, v6_sc, c_ana))

    # ---- SECTION 4 & 6 ROUND 0: Contextual 2-3 Sentence-Group Reconstruction + Multi-Provider Approaches ----
    approaches = list(orig_analysis.plan.suggested_approaches)
    for fallback_app in (
        "structural_reconstruction",
        "technical_precision",
        "plain_language_simplification",
        "sentence_paragraph_coherence",
        "comprehensive_editorial",
    ):
        if fallback_app not in approaches:
            approaches.append(fallback_app)
    n_cands = max(len(active_providers), min(config.num_candidates, len(approaches)))

    for c_idx in range(n_cands):
        if not _can_spend():
            break
        approach_id = approaches[c_idx % len(approaches)]
        alive_provs = [p for p in active_providers if _is_alive(p)]
        if not alive_provs:
            quota_exhausted_flag = True
            break
        cand_provider = alive_provs[c_idx % len(alive_provs)]
        prov_short = cand_provider.name.split(":", 1)[0]

        # Use contextual 2-3 sentence-group reconstruction for fine-tuned local MLX (its trained specialty)
        # or single-provider >=4-sentence paragraphs, while allowing cloud peers (Gemini/Groq) in tri-model
        # local_hybrid to ALSO contribute whole-paragraph reconstructions so both strategies compete holistically!
        use_sent_groups = bool(
            config.v6_sentence_group_mode
            and (
                cand_provider.name.startswith("mlx:")
                or (len(alive_provs) == 1 and orig_analysis.sentence_count >= 4 and c_idx == 0)
            )
        )

        temp = min(0.70, config.llm_temperature + 0.05 * (c_idx % 3))
        if use_sent_groups:
            try:
                stitched, g_traces, g_live, g_logical = reconstruct_paragraph_by_groups(
                    original_text,
                    orig_graph,
                    orig_analysis,
                    context_pack,
                    config,
                    cand_provider,
                    remaining_budget=max(1, remaining_call_budget - live_calls_used),
                    temperature=temp,
                    cache_salt_prefix=f"v61_sg_r0_{c_idx}_{approach_id}",
                    comprehensive_paraphrase=is_comp_para,
                    doc_profile=doc_profile,
                )
            except QuotaExhaustedError:
                exhausted_names.add(cand_provider.name)
                if not any(_is_alive(p) for p in active_providers):
                    quota_exhausted_flag = True
                    break
                continue
            live_calls_used += g_live
            call_breakdown["v61_sentence_group"] += g_logical
            call_breakdown["round_0_initial"] += g_logical
            pk = f"provider:{cand_provider.name}"
            call_breakdown[pk] = call_breakdown.get(pk, 0) + g_logical
            sentence_group_traces.append(
                {"candidate_idx": c_idx + 1, "provider": cand_provider.name, "groups": g_traces}
            )
            if stitched:
                cid = f"v61_r0_c{c_idx + 1}_sentgroup_{prov_short}"
                _register_candidate(cid, stitched, cand_provider.name, raw_before_restore=None)
            continue

        sys_p, usr_p = build_v6_approach_prompt(
            approach_id,
            masked_obj,
            orig_analysis,
            context_pack,
            orig_graph,
            config,
            doc_profile=doc_profile,
        )
        try:
            raw_out, spent_live = _call_provider_counted(
                cand_provider,
                sys_p,
                usr_p,
                temperature=temp,
                max_tokens=1100,
                cache_salt=f"v6_r0_{c_idx}_{approach_id}_{context_pack.pack_hash}",
            )
        except QuotaExhaustedError:
            exhausted_names.add(cand_provider.name)
            if not any(_is_alive(p) for p in active_providers):
                quota_exhausted_flag = True
                break
            continue

        if spent_live:
            live_calls_used += 1
        call_breakdown["round_0_initial"] += 1
        pk = f"provider:{cand_provider.name}"
        call_breakdown[pk] = call_breakdown.get(pk, 0) + 1

        if not raw_out:
            continue
        cleaned = _clean_llm_output(raw_out)
        restored, _ = restore_protected_spans(cleaned, masked_obj)
        restored = normalize_llm_typography_artifacts(restored, original_text)
        cid = f"v6_r0_c{c_idx + 1}_{approach_id}_{prov_short}"
        _register_candidate(cid, restored, cand_provider.name, raw_before_restore=cleaned)

    # ---- SECTION 6 MULTI-MODEL CROSS-CRITIQUE (Local MLX + Gemini Technical/Coherence + Groq Grammar) ----
    def _has_perfect_clean_winner() -> bool:
        if is_comp_para and config.v6_critique_rounds >= 2:
            return False  # Allow specialized cross-model refinement when multi-round review is requested
        for _cid, _t, _p, rep, _f, sc, _a in pool:
            if (
                rep.overall == "pass"
                and sc.total_defects == 0
                and sc.overall_score >= orig_v6.overall_score + 0.03
            ):
                return True
        return False

    critique_rounds = max(0, config.v6_critique_rounds)
    if pool and critique_rounds > 0 and _can_spend() and not _has_perfect_clean_winner():
        for cr_idx in range(critique_rounds):
            if not _can_spend():
                break

            # Build role-specialized cross-model critique jobs:
            # - Gemini -> technical_coherence audit of best Local MLX (or Groq) candidate
            # - Groq   -> grammar_syntax audit of best Local MLX (or Gemini) candidate
            critique_jobs: list[tuple[LLMProvider, tuple, str]] = []
            gemini_prov = next((p for p in active_providers if p.name.startswith("gemini:") and _is_alive(p)), None)
            groq_prov = next((p for p in active_providers if p.name.startswith("groq:") and _is_alive(p)), None)
            mlx_prov = next((p for p in active_providers if p.name.startswith("mlx:") and _is_alive(p)), None)

            def _best_from(items: list[tuple]) -> tuple:
                return max(items, key=lambda x: (2 if x[3].overall == "pass" else (1 if x[3].overall == "uncertain" else 0), x[5].overall_score))

            if mlx_prov is not None and (gemini_prov is not None or groq_prov is not None):
                mlx_cands = [x for x in pool if x[2] == mlx_prov.name]
                best_target = _best_from(mlx_cands) if mlx_cands else _best_from(pool)
                if gemini_prov is not None:
                    # Gemini reviews Local MLX (or non-Gemini best) for technical accuracy & coherence
                    non_gem = [x for x in pool if x[2] != gemini_prov.name]
                    critique_jobs.append((gemini_prov, _best_from(non_gem) if non_gem else best_target, "technical_coherence"))
                if groq_prov is not None:
                    # Groq critiques Local MLX / Gemini for grammatical construction & syntax
                    non_groq = [x for x in pool if x[2] != groq_prov.name]
                    critique_jobs.append((groq_prov, _best_from(non_groq) if non_groq else best_target, "grammar_syntax"))
            elif gemini_prov is not None and groq_prov is not None:
                gem_cands = [x for x in pool if x[2] == gemini_prov.name]
                groq_cands = [x for x in pool if x[2] == groq_prov.name]
                if groq_cands:
                    critique_jobs.append((gemini_prov, _best_from(groq_cands), "technical_coherence"))
                if gem_cands:
                    critique_jobs.append((groq_prov, _best_from(gem_cands), "grammar_syntax"))
            elif _is_alive(llm):
                critique_jobs.append((llm, _best_from(pool), "full"))

            aggregated_fixes: list[str] = []
            for critic_prov, target_item, focus_role in critique_jobs:
                if not _can_spend():
                    break
                t_cid, t_text, t_prov_name, _t_rep, _t_fac, _t_sc, t_ana = target_item
                c_sys, c_usr = build_v6_cross_critique_prompt(
                    original_text,
                    t_text,
                    f"{t_cid} ({t_prov_name})",
                    section_title,
                    orig_graph,
                    orig_analysis,
                    t_ana,  # type: ignore[arg-type]
                    focus=focus_role,
                )
                try:
                    raw_crit, spent_live = _call_provider_counted(
                        critic_prov,
                        c_sys,
                        c_usr,
                        temperature=0.15,
                        max_tokens=550,
                        json_mode=True,
                        cache_salt=f"v61_crit_{cr_idx}_{focus_role}_{t_cid}_{context_pack.pack_hash}",
                    )
                except QuotaExhaustedError:
                    exhausted_names.add(critic_prov.name)
                    continue

                if spent_live:
                    live_calls_used += 1
                call_breakdown["v6_cross_critique"] += 1
                pk = f"provider:{critic_prov.name}"
                call_breakdown[pk] = call_breakdown.get(pk, 0) + 1

                parsed = _parse_critique_json(raw_crit or "")
                critiques_log.append(
                    {
                        "round": cr_idx + 1,
                        "critic_provider": critic_prov.name,
                        "critic_role": focus_role,
                        "reviewed_candidate": t_cid,
                        "reviewed_provider": t_prov_name,
                        "verdict": parsed.get("verdict", "unparsed"),
                        "factual_changes": parsed.get("factual_changes", []),
                        "omissions": parsed.get("omissions", []),
                        "grammar_weaknesses": parsed.get("grammar_weaknesses", []),
                        "coherence_problems": parsed.get("coherence_problems", []),
                        "actionable_fixes": parsed.get("actionable_fixes", []),
                    }
                )
                for key in ("factual_changes", "omissions", "grammar_weaknesses", "actionable_fixes"):
                    vals = parsed.get(key)
                    if isinstance(vals, list):
                        for item in vals[:2]:
                            if isinstance(item, str) and item.strip():
                                aggregated_fixes.append(f"[{focus_role}] {item.strip()}")

            # Trigger targeted critique-driven revision round if substantive feedback exists and max_rounds permits
            if config.max_rounds > 0 and _can_spend():
                seed = max(pool, key=lambda x: (2 if x[3].overall == "pass" else (1 if x[3].overall == "uncertain" else 0), x[5].overall_score))
                seed_cid, seed_text, _seed_prov, seed_rep, seed_fac, seed_sc, _seed_ana = seed
                val_issues = list(seed_fac.failures[:3]) + list(seed_rep.uncertain_reasons[:2])
                if not aggregated_fixes and not val_issues and seed_sc.total_defects == 0 and seed_rep.overall == "pass":
                    break

                # Prefer cloud reviewers (Gemini -> Groq) then Local MLX for synthesis repair
                rev_providers: list[LLMProvider] = [
                    p for p in (gemini_prov, groq_prov, mlx_prov, llm) if p is not None and _is_alive(p)
                ]
                seen_rp: set[str] = set()
                rev_providers = [p for p in rev_providers if not (p.name in seen_rp or seen_rp.add(p.name))]

                prev_best_q = max((x[5].overall_score for x in pool if x[3].overall != "fail"), default=orig_v6.overall_score)
                improved_in_round = False

                for r_i, rev_prov in enumerate(rev_providers[: config.max_rounds]):
                    if not _can_spend():
                        break
                    seed_masked = mask_protected_spans(
                        seed_text, glossary=config.glossary
                    ).masked
                    r_sys, r_usr = build_v6_critique_revision_prompt(
                        masked_obj,
                        seed_masked,
                        aggregated_fixes,
                        val_issues,
                        orig_analysis,
                        context_pack,
                        orig_graph,
                        config,
                    )
                    try:
                        raw_rev, spent_live = _call_provider_counted(
                            rev_prov,
                            r_sys,
                            r_usr,
                            temperature=max(0.2, config.llm_temperature - 0.1),
                            max_tokens=1100,
                            cache_salt=f"v61_rev_c{cr_idx}_r{r_i}_{seed_cid}_{context_pack.pack_hash}",
                        )
                    except QuotaExhaustedError:
                        exhausted_names.add(rev_prov.name)
                        continue

                    if spent_live:
                        live_calls_used += 1
                    rk = f"round_{min(r_i + 1, 2)}_repair"
                    call_breakdown[rk] = call_breakdown.get(rk, 0) + 1
                    pk = f"provider:{rev_prov.name}"
                    call_breakdown[pk] = call_breakdown.get(pk, 0) + 1

                    if not raw_rev:
                        continue
                    r_clean = _clean_llm_output(raw_rev)
                    r_rest, _ = restore_protected_spans(r_clean, masked_obj)
                    r_rest = normalize_llm_typography_artifacts(r_rest, original_text)
                    prov_short = rev_prov.name.split(":", 1)[0]
                    r_cid = f"v6_crit_r{cr_idx + 1}_{r_i + 1}_{prov_short}"
                    prev_len = len(pool)
                    _register_candidate(r_cid, r_rest, rev_prov.name, raw_before_restore=r_clean)
                    if len(pool) > prev_len:
                        added_rep, added_sc = pool[-1][3], pool[-1][5]
                        if added_rep.overall != "fail" and added_sc.overall_score > prev_best_q + 0.01:
                            improved_in_round = True

                # Early stop on convergence if critique revision yielded no further editorial gain
                if not improved_in_round:
                    trace.append(
                        {
                            "stage": "v6_convergence_stop",
                            "changes": [f"Stopped after critique round {cr_idx + 1}: no further quality gain."],
                        }
                    )
                    break

    # ---- PHASE 11 ZERO-DRIFT SELECTION STRICTLY AGAINST ORIGINAL ----
    eval_tuples = [(cid, txt, rep, sc) for cid, txt, _prov, rep, _fac, sc, _ana in pool]
    best_idx, decisions = select_best_v6_candidate(
        orig_v6,
        eval_tuples,
        min_margin=config.min_v4_improvement_margin,
        comprehensive_paraphrase=is_comp_para,
        original_text=original_text,
    )

    rejected_count = 0
    for idx, (cid, txt, prov_name, rep, fac, sc, _ana) in enumerate(pool):
        ok, sel_reason = decisions[idx]
        is_winner = best_idx is not None and idx == best_idx
        if rep.overall == "fail":
            rejected_count += 1
            entry_reason = f"REJECTED [{prov_name}] (factual/proposition gate failed): {'; '.join(fac.failures[:2])}"
        elif is_winner:
            entry_reason = (
                f"SELECTED [{prov_name}] ({sel_reason}; gate={rep.overall}, "
                f"V6 Q: {orig_v6.overall_score:.3f} -> {sc.overall_score:.3f}, "
                f"defects: {orig_v6.total_defects} -> {sc.total_defects})"
            )
        elif ok:
            entry_reason = (
                f"Runner-up [{prov_name}] ({sel_reason}; gate={rep.overall}, V6 Q={sc.overall_score:.3f})"
            )
        else:
            entry_reason = (
                f"Retained Original over [{prov_name}] "
                f"(V6 Q={sc.overall_score:.3f} vs {orig_v6.overall_score:.3f}; veto={sel_reason})"
            )

        assert sc.stylistic_compat is not None
        rnd_num = 0 if cid.startswith("v6_r0_") else 1
        history.append(
            RevisionEntry(
                round_num=rnd_num,
                candidate_id=cid,
                text=txt,
                factual=fac,
                stylistic=sc.stylistic_compat,
                accepted=is_winner,
                reason=entry_reason,
                validation_report=rep.to_dict(),
            )
        )

    if best_idx is not None:
        win_cid, win_text, _win_prov, win_rep, win_fac, win_sc, win_ana = pool[best_idx]
        history[0].accepted = False
        assert win_sc.stylistic_compat is not None
        final_text = win_text
        final_report = win_rep
        final_factual = win_fac
        final_style = win_sc.stylistic_compat
        final_v6 = win_sc
        final_ana = win_ana
        retention_reason = "proposed"
    else:
        final_text = original_text
        final_report = orig_report
        final_factual = orig_factual
        final_style = stylistic_before
        final_v6 = orig_v6
        final_ana = orig_analysis
        if quota_exhausted_flag and not pool:
            retention_reason = "quota_exhausted"
        elif pool and all(x[3].overall == "fail" for x in pool):
            retention_reason = "all_candidates_rejected"
        else:
            retention_reason = "no_quality_gain"

    # Update cross-paragraph opener counts for L5/L6 tracking (fixes Audit #10)
    final_sents = split_sentences(final_text)
    if final_sents:
        lead = final_sents[0].split()[0].lower() if final_sents[0].split() else ""
        if lead:
            doc_opener_counts[lead] += 1

    # Record complete V6 / V6.1 side-by-side diagnostics & sentence reconstruction summary in trace
    final_diag_v61 = (
        orig_diag_v61
        if final_text.strip() == original_text.strip()
        else compute_linguistic_diagnostics(
            final_text,
            mlx_scorer=mlx_scorer if config.enable_experimental_signals else None,
        )
    )
    trace.extend(
        [
            {"stage": "v6_multilevel_after", "data": final_ana.to_dict()},  # type: ignore[union-attr]
            {"stage": "v6_quality_after", "data": final_v6.to_dict()},
            {"stage": "v61_diagnostics_after", "data": final_diag_v61.to_dict()},
            {"stage": "v61_sentence_groups", "data": sentence_group_traces},
            {"stage": "v61_alternatives_count", "data": len(pool)},
            {
                "stage": "v6_sentence_reconstruction",
                "data": {
                    "sentences_before": orig_analysis.sentence_count,
                    "sentences_after": final_ana.sentence_count,  # type: ignore[union-attr]
                    "sentence_delta": final_ana.sentence_count - orig_analysis.sentence_count,  # type: ignore[union-attr]
                    "lengths_before": orig_analysis.sentence_lengths,
                    "lengths_after": final_ana.sentence_lengths,  # type: ignore[union-attr]
                    "cv_before": round(orig_analysis.length_cv, 3),
                    "cv_after": round(final_ana.length_cv, 3),  # type: ignore[union-attr]
                    "words_before": orig_analysis.word_count,
                    "words_after": final_ana.word_count,  # type: ignore[union-attr]
                    "predictability_info_before": (
                        round(orig_analysis.diagnostic_predictability, 4)
                        if orig_analysis.diagnostic_predictability is not None
                        else None
                    ),
                    "predictability_info_after": (
                        round(final_ana.diagnostic_predictability, 4)  # type: ignore[union-attr]
                        if final_ana.diagnostic_predictability is not None  # type: ignore[union-attr]
                        else None
                    ),
                },
            },
            {"stage": "v6_cross_model_critiques", "data": critiques_log},
        ]
    )

    exp_sig = measure_experimental_signals(final_text, config)
    accepted_rev = bool(best_idx is not None and final_text.strip() != original_text.strip())
    needs_rev = bool(accepted_rev and final_report.overall == "uncertain")
    return V4EditResult(
        original_text=original_text,
        final_text=final_text,
        accepted_revision=accepted_rev,
        needs_human_review=needs_rev,
        retention_reason=retention_reason,
        rejected_candidates_count=rejected_count,
        edit_plan=edit_plan,
        semantic_graph=orig_graph,
        validation_report=final_report,
        factual=final_factual,
        stylistic_before=stylistic_before,
        stylistic_after=final_style,
        experimental=exp_sig,
        api_calls_used=live_calls_used,
        api_call_breakdown=call_breakdown,
        revision_history=history,
        trace=trace,
    )
