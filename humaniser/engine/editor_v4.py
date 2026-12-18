"""Phase 5 & 7: Context-aware Hierarchical Semantic Editing Engine (V4).

Key properties:
- Uses adaptive triage to skip already-satisfactory paragraphs (0 API calls) or run minimal/sentence edits.
- Feeds compact L4–L6 ContextPack + L1 category-aware entities + L3 semantic propositions/relations + StyleProfile.
- Always includes the UNCHANGED ORIGINAL PARAGRAPH as Candidate 0 during selection.
- Validates every candidate and repair round against the ORIGINAL paragraph via three-valued proposition validation.
- Keeps original whenever candidates fail validation or offer no meaningful stylistic improvement.
- Optional blinded pairwise LLM judge is disabled by default (Decision 5).
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from dataclasses import dataclass, field

from humaniser.config import HumaniserConfig
from humaniser.engine.optimizer import (
    _apply_json_sentence_repairs,
    _offline_deterministic_candidate,
)
from humaniser.engine.triage import triage_paragraph
from humaniser.llm.provider import LLMProvider, QuotaExhaustedError
from humaniser.protect.masker import mask_protected_spans, restore_protected_spans
from humaniser.protect.unicode_norm import normalize_llm_typography_artifacts
from humaniser.quality.experimental import measure_experimental_signals
from humaniser.quality.matrix import (
    evaluate_candidate_selection,
    evaluate_stylistic_quality,
)
from humaniser.quality.proposition_validator import validate_propositions
from humaniser.segment.splitter import split_sentences
from humaniser.semantic.graph import build_semantic_graph
from humaniser.stages import run_ai_tell_removal, run_coherence_stage
from humaniser.structure.models import (
    ContextPack,
    EditPlan,
    ExperimentalSignalResult,
    FactualValidationResult,
    MaskedText,
    RevisionEntry,
    SemanticGraph,
    StylisticQualityResult,
    ValidationReport,
)
from humaniser.style.profile import StyleProfile

_V4_ANGLES = [
    (
        "clarity_direct",
        "Rewrite for maximum technical clarity and directness: lead with concrete system actions, "
        "tighten wordy clauses, and preserve every fact, qualifier, requirement, and limitation.",
        0.0,
    ),
    (
        "coherence_flow",
        "Improve logical organisation and flow with surrounding paragraphs: vary sentence rhythm, "
        "eliminate repetitive openers, and keep every proposition and logical relationship intact.",
        0.15,
    ),
]


@dataclass
class V4EditResult:
    """Complete result of V4 hierarchical semantic editing for one paragraph."""

    original_text: str
    final_text: str
    accepted_revision: bool
    needs_human_review: bool
    retention_reason: str
    rejected_candidates_count: int
    edit_plan: EditPlan
    semantic_graph: SemanticGraph
    validation_report: ValidationReport
    factual: FactualValidationResult
    stylistic_before: StylisticQualityResult
    stylistic_after: StylisticQualityResult
    experimental: ExperimentalSignalResult
    api_calls_used: int = 0
    api_call_breakdown: dict[str, int] = field(default_factory=dict)
    revision_history: list[RevisionEntry] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)


def _format_proposition_checklist(graph: SemanticGraph) -> str:
    lines: list[str] = []
    for p in list(graph.propositions.values())[:8]:
        flags = [p.modality]
        if p.negated:
            flags.append("NEGATED")
        if p.qualifiers:
            flags.append(f"qualifiers={','.join(p.qualifiers[:3])}")
        lines.append(f"- {p.prop_id} [{' | '.join(flags)}]: {p.text}")
    if graph.relations:
        rel_summary = ", ".join(
            f"{r.src_id}--{r.rel_type}({r.cue_text})->{r.dst_id}"
            for r in graph.relations[:6]
        )
        lines.append(f"Key logical relationships to preserve: {rel_summary}")
    return "\n".join(lines)


def _format_entity_rules(masked_obj: MaskedText) -> str:
    strict_lits = [k for k, v in masked_obj.entities.items() if v.level == "strict"]
    sem_lits = [k for k, v in masked_obj.entities.items() if v.level == "semantic"]
    parts = []
    if strict_lits:
        parts.append(f"STRICT (exact value & exact count): {', '.join(strict_lits[:12])}")
    if sem_lits:
        parts.append(
            f"SEMANTIC (preserve identity & facts; never substitute or duplicate like X—X): {', '.join(sem_lits[:12])}"
        )
    return "\n".join(parts) or "None."


def _build_v4_paragraph_prompt(
    original_text: str,
    masked_obj: MaskedText,
    context_pack: ContextPack,
    graph: SemanticGraph,
    angle_instr: str,
    config: HumaniserConfig,
    profile: StyleProfile,
    triage_reasons: list[str],
    repair_instructions: list[str] | None = None,
) -> tuple[str, str]:
    """Context-aware V4 editing prompt prioritizing factual correctness and concrete diagnosed issues."""
    allow_hedge = config.section_allows_hedging(context_pack.section_title)
    hedge_rule = (
        "Keep hedging minimal (0–10%) and preserve original uncertainty/limitations faithfully."
        if allow_hedge
        else "Keep factual statements direct; NEVER add new uncertainty hedges ('likely', 'probably', 'might')."
    )
    concrete_issues = list(repair_instructions or []) or list(triage_reasons) or ["clarity and flow"]
    issues_block = "\n".join(f"- {item}" for item in concrete_issues[:5])
    is_comprehensive_review = (
        config.edit_mode == "comprehensive"
        and not repair_instructions
        and any("comprehensive_mode" in r for r in triage_reasons)
    )
    closing_rule = (
        "Improve clarity, grammatical naturalness, smooth inter-sentence transitions, technical precision, and "
        "meaningful conciseness. When removing empty filler or clichés (e.g., 'In today's rapidly evolving X landscape, "
        "it is important to note that...'), rewrite the entire sentence smoothly rather than leaving orphaned fragments "
        "or abrupt transitions. Do NOT make cosmetic synonym swaps, do NOT add Markdown/LaTeX ($...$, **...**), and "
        "do NOT introduce first-person pronouns ('we', 'our') unless present in the original. "
        "If the paragraph is already clear and well-organised, return the ORIGINAL paragraph verbatim. "
        "Output ONLY the paragraph text."
        if is_comprehensive_review
        else (
            "Write ONE complete, natural, grammatically smooth revised paragraph fixing the issues above. "
            "When removing filler or clichés, rewrite the full sentence cleanly for smooth flow rather than leaving "
            "orphaned openers or abrupt transitions. Preserve the author's grammatical voice (never inject 'we'/'our' "
            "into third-person prose), plain DOCX formatting (never add $...$ or **...**), and all facts/numbers/citations. "
            "Output ONLY the paragraph text."
        )
    )

    system = (
        "You are a senior academic and technical editor.\n"
        "CORE GOALS (in priority order):\n"
        "1. Preserve every factual claim, scope operator (not/without/neither-nor/must-may/only if/unless/until/except), "
        "conditional/hypothetical/intent modality (NEVER turn 'is intended to' into an assertion or 'would need to' into 'must'), "
        "requirement, limitation, qualifier, number, citation, and technical term exactly.\n"
        "2. Write crisp, grammatically natural prose with smooth inter-sentence flow and plain accurate verbs.\n"
        "3. Preserve the author's perspective and consistency with neighbouring paragraphs.\n\n"
        f"{profile.to_prompt_guidance()}\n"
        f"APPROACH: {angle_instr}\n"
        f"ISSUES TO FIX:\n{issues_block}\n"
        f"HEDGING: {hedge_rule}\n"
        f"CONTRACTIONS: {'Avoid casual contractions.' if not config.allow_contractions else 'Natural contractions allowed.'}\n"
        f"ENTITIES:\n{_format_entity_rules(masked_obj)}\n"
        f"PROPOSITIONS TO PRESERVE:\n{_format_proposition_checklist(graph)}\n\n"
        f"{closing_rule}"
    )

    user = (
        f"{context_pack.to_prompt_block()}\n\n"
        f"ORIGINAL PARAGRAPH TO REVISE:\n{original_text}\n\n"
        "REVISED PARAGRAPH:"
    )
    return system, user


def _build_v4_paragraph_repair_prompt(
    original_text: str,
    prev_candidate: str,
    feedback: list[str],
    masked_obj: MaskedText,
    context_pack: ContextPack,
    graph: SemanticGraph,
    config: HumaniserConfig,
    profile: StyleProfile,
) -> tuple[str, str]:
    """Targeted paragraph-level repair prompt feeding back exact factual or stylistic diagnostics."""
    fb_block = "\n".join(f"- {item}" for item in feedback[:5])
    system = (
        "You are revising a previous edit attempt in a Hierarchical Semantic Editing Engine.\n"
        "Fix EVERY diagnostic issue listed below while keeping 100% factual fidelity to the ORIGINAL paragraph.\n"
        f"{profile.to_prompt_guidance()}\n"
        "PROTECTED ENTITIES:\n"
        f"{_format_entity_rules(masked_obj)}\n\n"
        "MANDATORY SEMANTIC PROPOSITIONS (must remain true vs ORIGINAL):\n"
        f"{_format_proposition_checklist(graph)}\n\n"
        f"CONTRACTIONS: {'Do NOT use casual contractions.' if not config.allow_contractions else 'Natural contractions allowed.'}\n"
        "Return ONLY the revised paragraph text with no preamble or commentary."
    )
    user = (
        f"Section: {context_pack.section_title} ({context_pack.section_purpose})\n\n"
        f"ORIGINAL PARAGRAPH:\n{original_text}\n\n"
        f"PREVIOUS ATTEMPT:\n{prev_candidate}\n\n"
        f"DIAGNOSTIC FEEDBACK TO FIX:\n{fb_block}\n\n"
        "REPAIRED PARAGRAPH:"
    )
    return system, user


def _build_v4_sentence_prompt(
    current_text: str,
    target_indices: list[int],
    instructions: list[str],
    masked_obj: MaskedText,
    context_pack: ContextPack,
    config: HumaniserConfig,
) -> tuple[str, str]:
    sents = split_sentences(current_text)
    numbered = "\n".join(f"S{i + 1}: {s}" for i, s in enumerate(sents))
    targets = [f"S{i + 1}" for i in target_indices if 0 <= i < len(sents)] or ["S1"]
    inst_block = "\n".join(f"- {ins}" for ins in instructions[:4])

    system = (
        "You are a precise academic and technical editor repairing ONLY the specified sentences in context.\n"
        "RULES:\n"
        "- Preserve ALL facts, scope operators, conditional/hypothetical/intent modality (never convert 'is intended to' into assertion or 'would need to' into 'must'), qualifiers, limitations, negations, numbers, citations, and protected entities.\n"
        f"- {_format_entity_rules(masked_obj)}\n"
        "- When tightening filler or clichés, rewrite the sentence cleanly so grammar and transition from neighboring sentences remain smooth (do not leave dangling meta-openers or abrupt jumps).\n"
        "- Preserve original grammatical voice (do not introduce 'we'/'our' into third-person prose), do not duplicate/substitute technical terms, and never add Markdown/LaTeX ($...$, **...**).\n"
        f"- {'Do NOT use casual contractions.' if not config.allow_contractions else ''}\n"
        '- Return ONLY valid JSON mapping repaired sentence IDs to revised strings, e.g. {"S2": "..."}.'
    )
    user = (
        f"Section: {context_pack.section_title} ({context_pack.section_purpose})\n"
        f"Paragraph:\n{numbered}\n\n"
        f"Target sentences: {', '.join(targets)}\n"
        f"Improvements needed:\n{inst_block}\n\n"
        "JSON:"
    )
    return system, user


def _blinded_llm_judge_prefers_candidate(
    original: str,
    candidate: str,
    llm: LLMProvider,
    rng: random.Random,
) -> bool:
    """Optional blinded, order-randomised pairwise LLM judge (OFF by default per Decision 5)."""
    if not llm.available:
        return True
    flip = rng.random() < 0.5
    text_a, text_b = (candidate, original) if flip else (original, candidate)
    system = (
        "Compare Paragraph A and Paragraph B strictly on technical clarity, conciseness, and factual accuracy. "
        'Reply ONLY with JSON: {"winner": "A"|"B"|"TIE"}.'
    )
    raw = llm.generate(
        system,
        f"Paragraph A:\n{text_a}\n\nParagraph B:\n{text_b}",
        temperature=0.0,
        max_tokens=40,
        json_mode=True,
        cache_salt=f"judge_{int(flip)}",
    )
    if not raw:
        return True
    m = re.search(r'"winner"\s*:\s*"(A|B|TIE)"', raw, re.IGNORECASE)
    if not m:
        return True
    winner = m.group(1).upper()
    if flip:
        return winner == "A"
    return winner == "B"


def edit_paragraph_v4(
    original_text: str,
    *,
    context_pack: ContextPack,
    config: HumaniserConfig,
    llm: LLMProvider,
    profile: StyleProfile,
    recent_families: list[str],
    doc_opener_counts: Counter[str],
    remaining_call_budget: int = 80,
    seed: int = 42,
    block_type: str = "body",
    secondary_llm: LLMProvider | None = None,
) -> V4EditResult:
    """Run the full V4 hierarchical edit loop for a single paragraph or list item."""
    rng = random.Random(seed)
    section_title = context_pack.section_title
    masked_obj = mask_protected_spans(original_text, glossary=config.glossary)

    # Phase 7: Adaptive Triage FIRST (local, 0 API calls) — avoid unnecessary graph work if budget exhausted
    plan, stylistic_before = triage_paragraph(
        original_text,
        section_title=section_title,
        config=config,
        profile=profile,
        block_type=block_type,
    )

    # L3 Semantic Decomposition & Graph (local spaCy + rules, 0 API calls by default; reused across all candidates)
    orig_graph = build_semantic_graph(
        original_text, section_title=section_title, config=config, llm=llm
    )

    orig_val_report, orig_factual = validate_propositions(
        original_text,
        original_text,
        masked_obj,
        section_title,
        config,
        original_graph=orig_graph,
    )
    exp_orig = measure_experimental_signals(original_text, config)
    call_breakdown: dict[str, int] = {
        "targeted_sentence": 0,
        "round_0_initial": 0,
        "round_1_repair": 0,
        "round_2_repair": 0,
        "llm_judge": 0,
    }

    # Record Original as Candidate 0!
    history: list[RevisionEntry] = [
        RevisionEntry(
            round_num=0,
            candidate_id="r0_c0_original",
            text=original_text,
            factual=orig_factual,
            stylistic=stylistic_before,
            accepted=True,
            reason=f"Baseline unchanged original (Q={stylistic_before.overall_score:.3f}, issues={stylistic_before.issue_density_per_100w:.1f}/100w)",
            validation_report=orig_val_report.to_dict(),
        )
    ]
    trace: list[dict] = [{"stage": "triage", "changes": [f"level={plan.level}: {'; '.join(plan.reasons)}"]}]

    # Short-circuit: already satisfactory OR document API call budget exhausted -> retain original (0 calls, no PyTorch load!)
    if plan.level == "keep" or (llm.available and remaining_call_budget <= 0):
        ret_reason = "triage_keep" if plan.level == "keep" else "budget_exhausted"
        reason = (
            "Retained original (triage=keep; 0 API calls)."
            if plan.level == "keep"
            else "Retained original (document API call budget reached)."
        )
        trace.append({"stage": "editor_v4", "changes": [reason]})
        return V4EditResult(
            original_text=original_text,
            final_text=original_text,
            accepted_revision=False,
            needs_human_review=False,
            retention_reason=ret_reason,
            rejected_candidates_count=0,
            edit_plan=plan,
            semantic_graph=orig_graph,
            validation_report=orig_val_report,
            factual=orig_factual,
            stylistic_before=stylistic_before,
            stylistic_after=stylistic_before,
            experimental=exp_orig,
            api_calls_used=0,
            api_call_breakdown=call_breakdown,
            revision_history=history,
            trace=trace,
        )

    # Now that this paragraph will be edited, compute full embedding-backed stylistic_before so
    # original and candidates are compared on IDENTICAL full metrics (lazy loading without weakening scoring!).
    if config.use_embeddings:
        stylistic_before = evaluate_stylistic_quality(
            original_text,
            original_text,
            section_title,
            config,
            profile,
            block_type=block_type,
            defer_embeddings=False,
        )
        history[0].stylistic = stylistic_before
        history[0].reason = (
            f"Baseline unchanged original (Q={stylistic_before.overall_score:.3f}, "
            f"issues={stylistic_before.issue_density_per_100w:.1f}/100w)"
        )

    calls_used = 0
    best_text = original_text
    best_report = orig_val_report
    best_factual = orig_factual
    best_style = stylistic_before
    best_is_revised = False

    def _norm_dedup(txt: str) -> str:
        return re.sub(r"\s+", " ", txt.strip().lower())

    seen_candidates: set[str] = {_norm_dedup(original_text)}

    def _can_spend() -> bool:
        return (not llm.available) or (calls_used < min(remaining_call_budget, max(plan.call_budget, 1)))

    # ---- ROUND 0: Minimal / Sentence / Paragraph candidate generation ----
    has_active_secondary = bool(secondary_llm is not None and secondary_llm.available)
    escalate_to_paragraph = has_active_secondary and plan.level in ("minimal", "sentence")
    if escalate_to_paragraph:
        plan.call_budget = max(plan.call_budget, config.num_candidates)
    if plan.level in ("minimal", "sentence") and llm.available and _can_spend() and not has_active_secondary:
        sys_s, usr_s = _build_v4_sentence_prompt(
            original_text,
            plan.target_sentences,
            stylistic_before.repair_instructions or plan.reasons,
            masked_obj,
            context_pack,
            config,
        )
        calls_used += 1
        call_breakdown["targeted_sentence"] += 1
        raw_json = llm.generate(
            sys_s,
            usr_s,
            temperature=max(0.2, config.llm_temperature - 0.25),
            max_tokens=700,
            json_mode=True,
            cache_salt=f"v4_{plan.level}_{context_pack.pack_hash}",
        )
        if raw_json:
            spliced = _apply_json_sentence_repairs(original_text, raw_json)
            if spliced and spliced != original_text:
                cleaned = run_coherence_stage(spliced, config).text
                restored, _ = restore_protected_spans(cleaned, masked_obj)
                restored = normalize_llm_typography_artifacts(restored, original_text)
                vrep, vfac = validate_propositions(
                    original_text,
                    restored,
                    masked_obj,
                    section_title,
                    config,
                    original_graph=orig_graph,
                    raw_before_restore=cleaned,
                )
                vstyle = evaluate_stylistic_quality(
                    original_text, restored, section_title, config, profile, block_type=block_type
                )
                sel_ok, sel_reason = evaluate_candidate_selection(
                    stylistic_before, vstyle, min_margin=config.min_v4_improvement_margin
                )
                beats = (vrep.overall != "fail") and sel_ok
                if beats:
                    best_text, best_report, best_factual, best_style = restored, vrep, vfac, vstyle
                    best_is_revised = True
                    reason = f"Selected targeted {plan.level} edit (gate={vrep.overall}, Q={vstyle.overall_score:.3f})"
                else:
                    reason = (
                        f"REJECTED ({vrep.overall}): {'; '.join(vfac.failures[:2])}"
                        if vrep.overall == "fail"
                        else f"Kept original (Q={vstyle.overall_score:.3f} vs {stylistic_before.overall_score:.3f}; veto={sel_reason})"
                    )
                history.append(
                    RevisionEntry(
                        round_num=0,
                        candidate_id=f"r0_{plan.level}",
                        text=restored,
                        factual=vfac,
                        stylistic=vstyle,
                        accepted=beats,
                        reason=reason,
                        validation_report=vrep.to_dict(),
                    )
                )
        # Escalate to paragraph-level synthesis ONLY if an actionable writing defect remains on a prose paragraph
        if (
            not best_is_revised
            and block_type != "list_item"
            and (stylistic_before.issue_density_per_100w > 0.0 or stylistic_before.defect_free_score < 0.94)
            and remaining_call_budget - calls_used >= 1
        ):
            escalate_to_paragraph = True
            plan.call_budget = max(plan.call_budget, calls_used + config.num_candidates)

    if plan.level == "paragraph" or escalate_to_paragraph or (plan.level in ("minimal", "sentence") and not llm.available):
        # Full paragraph-level context-aware candidates (default 2 candidates; hybrid uses primary + secondary_llm)
        has_secondary = bool(secondary_llm is not None and secondary_llm.available)
        n_cands = max(1, config.num_candidates) if (llm.available or has_secondary) else 1
        hybrid_quota_errors: list[QuotaExhaustedError] = []
        active_providers = (
            [p for p in (llm, secondary_llm) if p is not None and p.available]
            if has_secondary
            else ([llm] if llm.available else [])
        )
        for c_idx in range(n_cands):
            if not _can_spend():
                break
            angle_id, angle_instr, t_delta = _V4_ANGLES[c_idx % len(_V4_ANGLES)]

            if active_providers:
                cand_provider = active_providers[c_idx % len(active_providers)]
                sys_p, usr_p = _build_v4_paragraph_prompt(
                    original_text,
                    masked_obj,
                    context_pack,
                    orig_graph,
                    angle_instr,
                    config,
                    profile,
                    plan.reasons,
                    stylistic_before.repair_instructions,
                )
                calls_used += 1
                call_breakdown["round_0_initial"] += 1
                prov_key = f"provider:{cand_provider.name}"
                call_breakdown[prov_key] = call_breakdown.get(prov_key, 0) + 1
                try:
                    raw_cand = cand_provider.generate(
                        sys_p,
                        usr_p,
                        temperature=min(0.95, config.llm_temperature + t_delta),
                        max_tokens=900,
                        cache_salt=f"v41_r0_{angle_id}_{c_idx}_{context_pack.pack_hash}",
                    )
                except QuotaExhaustedError as exc:
                    if not has_secondary or len(active_providers) == 1:
                        raise
                    hybrid_quota_errors.append(exc)
                    trace.append(
                        {
                            "stage": "hybrid_quota_resilience",
                            "changes": [f"Secondary/provider {cand_provider.name} hit quota on C{c_idx + 1}; continuing cleanly."],
                        }
                    )
                    if len(hybrid_quota_errors) >= len(active_providers):
                        raise
                    continue
                if not raw_cand:
                    continue
                cleaned = run_coherence_stage(raw_cand, config).text
            else:
                cand_provider = llm
                e1 = run_ai_tell_removal(masked_obj.masked, config)
                cleaned = _offline_deterministic_candidate(
                    e1.text,
                    section_title,
                    config,
                    llm,
                    rng,
                    list(recent_families),
                    Counter(doc_opener_counts),
                )

            restored, _ = restore_protected_spans(cleaned, masked_obj)
            restored = normalize_llm_typography_artifacts(restored, original_text)
            # If the model deliberately returned the original verbatim (e.g. comprehensive mode deemed original clearest),
            # record cleanly and stop wasting further calls on an already-strong paragraph!
            if _norm_dedup(restored) == _norm_dedup(original_text):
                history.append(
                    RevisionEntry(
                        round_num=0,
                        candidate_id=f"r0_c{c_idx + 1}_{angle_id}_{cand_provider.name.split(':', 1)[0]}",
                        text=original_text,
                        factual=orig_factual,
                        stylistic=stylistic_before,
                        accepted=False,
                        reason=f"Model ({cand_provider.name}) returned original verbatim (original already clearest).",
                        validation_report=orig_val_report.to_dict(),
                    )
                )
                if config.edit_mode == "comprehensive" and stylistic_before.issue_density_per_100w == 0.0 and not has_secondary:
                    trace.append(
                        {
                            "stage": "comprehensive_keep_original",
                            "changes": [f"Candidate {c_idx + 1} kept original verbatim; stopping early."],
                        }
                    )
                    break
                continue
            seen_candidates.add(_norm_dedup(restored))
            vrep, vfac = validate_propositions(
                original_text,
                restored,
                masked_obj,
                section_title,
                config,
                original_graph=orig_graph,
                raw_before_restore=cleaned,
            )
            vstyle = evaluate_stylistic_quality(
                original_text, restored, section_title, config, profile, block_type=block_type
            )

            accepted = False
            if vrep.overall == "fail":
                reason = f"REJECTED [{cand_provider.name}] (factual/proposition gate failed): {'; '.join(vfac.failures[:2])}"
            else:
                sel_ok, sel_reason = evaluate_candidate_selection(
                    best_style, vstyle, min_margin=(0.005 if best_is_revised else config.min_v4_improvement_margin)
                )
                if sel_ok:
                    best_text, best_report, best_factual, best_style = restored, vrep, vfac, vstyle
                    best_is_revised = True
                    accepted = True
                    reason = f"Selected candidate [{cand_provider.name}] ({angle_id}, gate={vrep.overall}, Q={vstyle.overall_score:.3f})"
                else:
                    reason = (
                        f"Kept baseline over [{cand_provider.name}] "
                        f"(Q={vstyle.overall_score:.3f} vs {best_style.overall_score:.3f}; veto={sel_reason})"
                    )

            history.append(
                RevisionEntry(
                    round_num=0,
                    candidate_id=f"r0_c{c_idx + 1}_{angle_id}_{cand_provider.name.split(':', 1)[0]}",
                    text=restored,
                    factual=vfac,
                    stylistic=vstyle,
                    accepted=accepted,
                    reason=reason,
                    validation_report=vrep.to_dict(),
                )
            )
            # Early stop in Round 0 ONLY on single-provider mode when all defects are resolved cleanly
            # (In hybrid mode, allow both Gemini and Groq to propose before selecting the best validated output)
            if (
                not has_secondary
                and config.early_stop_on_clean_win
                and best_is_revised
                and best_report.overall == "pass"
                and not best_style.repair_instructions
                and best_style.issue_density_per_100w == 0.0
                and best_style.defect_free_score >= 0.985
            ):
                trace.append(
                    {
                        "stage": "early_stop_clean_win",
                        "changes": [
                            f"Stopped after R0 candidate {c_idx + 1}: clean PASS with 0 remaining defects (Q={best_style.overall_score:.3f})."
                        ],
                    }
                )
                break

    # ---- ROUNDS 1..max_rounds (default max 2): Targeted factual OR stylistic repair with convergence early-stopping ----
    # Stop early when no actionable improvement remains or repeated repair attempts produce equivalent candidates.
    skip_repairs_no_defect = (
        not best_is_revised
        and stylistic_before.issue_density_per_100w == 0.0
        and stylistic_before.defect_free_score >= 0.96
        and all(h.factual.passed for h in history[1:])
    )
    if llm.available and config.max_rounds > 0 and not skip_repairs_no_defect:
        prev_best_attempt_q = max(
            (h.stylistic.overall_score for h in history[1:] if h.factual.passed),
            default=stylistic_before.overall_score,
        )
        for rnd in range(1, config.max_rounds + 1):
            if not _can_spend():
                break
            rnd_key = f"round_{min(rnd, 2)}_repair"

            if best_is_revised:
                if (
                    not best_style.repair_instructions
                    or best_style.overall_score >= 0.95
                    or (best_style.issue_density_per_100w == 0.0 and best_style.defect_free_score >= 0.985)
                ):
                    break
                # Sentence-level polish on already-winning candidate
                sys_r, usr_r = _build_v4_sentence_prompt(
                    best_text,
                    best_style.flagged_sentences,
                    best_style.repair_instructions,
                    masked_obj,
                    context_pack,
                    config,
                )
                calls_used += 1
                call_breakdown[rnd_key] += 1
                raw_rep = llm.generate(
                    sys_r,
                    usr_r,
                    temperature=max(0.2, config.llm_temperature - 0.15),
                    max_tokens=700,
                    json_mode=True,
                    cache_salt=f"v41_rep_s_r{rnd}_{context_pack.pack_hash}",
                )
                if not raw_rep:
                    break
                spliced = _apply_json_sentence_repairs(best_text, raw_rep)
                if not spliced or _norm_dedup(spliced) in seen_candidates:
                    trace.append({"stage": "repair_convergence", "changes": [f"Early stop at R{rnd}: equivalent candidate."]})
                    break
                applied_instr = list(best_style.repair_instructions)
                cand_raw = spliced
            else:
                # Round 0 did not beat original: feed back EXACT failure/style diagnosis for paragraph repair!
                non_orig = history[1:]
                if not non_orig:
                    break
                valid_attempts = [h for h in non_orig if h.factual.passed]
                seed_entry = (
                    max(valid_attempts, key=lambda h: h.stylistic.overall_score)
                    if valid_attempts
                    else non_orig[-1]
                )
                feedback: list[str] = []
                if not seed_entry.factual.passed:
                    feedback.extend(
                        f"FACTUAL FAILURE TO FIX: {err}" for err in seed_entry.factual.failures[:3]
                    )
                if seed_entry.stylistic.repair_instructions:
                    feedback.extend(seed_entry.stylistic.repair_instructions[:3])
                elif stylistic_before.repair_instructions:
                    feedback.extend(stylistic_before.repair_instructions[:3])
                else:
                    feedback.extend(plan.reasons[:3])
                if not feedback:
                    break

                sys_r, usr_r = _build_v4_paragraph_repair_prompt(
                    original_text,
                    seed_entry.text,
                    feedback,
                    masked_obj,
                    context_pack,
                    orig_graph,
                    config,
                    profile,
                )
                calls_used += 1
                call_breakdown[rnd_key] += 1
                raw_rep = llm.generate(
                    sys_r,
                    usr_r,
                    temperature=min(0.85, config.llm_temperature + 0.1),
                    max_tokens=900,
                    cache_salt=f"v41_rep_p_r{rnd}_{context_pack.pack_hash}",
                )
                if not raw_rep or _norm_dedup(raw_rep) in seen_candidates:
                    trace.append({"stage": "repair_convergence", "changes": [f"Early stop at R{rnd}: equivalent candidate."]})
                    break
                applied_instr = feedback
                cand_raw = raw_rep

            rep_clean = run_coherence_stage(cand_raw, config).text
            rep_restored, _ = restore_protected_spans(rep_clean, masked_obj)
            rep_restored = normalize_llm_typography_artifacts(rep_restored, original_text)
            if _norm_dedup(rep_restored) in seen_candidates:
                trace.append({"stage": "repair_convergence", "changes": [f"Early stop at R{rnd}: duplicate normalized text."]})
                break
            seen_candidates.add(_norm_dedup(rep_restored))

            # ALWAYS validate repaired paragraph against ORIGINAL source paragraph!
            r_rep, r_fac = validate_propositions(
                original_text,
                rep_restored,
                masked_obj,
                section_title,
                config,
                original_graph=orig_graph,
                raw_before_restore=rep_clean,
            )
            r_style = evaluate_stylistic_quality(
                original_text, rep_restored, section_title, config, profile, block_type=block_type
            )

            margin = config.min_improvement_delta if best_is_revised else config.min_v4_improvement_margin
            sel_ok, sel_reason = evaluate_candidate_selection(best_style, r_style, min_margin=margin)
            improved = (r_rep.overall != "fail") and sel_ok
            if r_rep.overall == "fail":
                accepted = False
                reason = f"ROLLED BACK (factual/proposition gate failed vs original): {'; '.join(r_fac.failures[:2])}"
            elif improved:
                accepted = True
                reason = f"ACCEPTED repair round {rnd} (gate={r_rep.overall}, Q: {best_style.overall_score:.3f} -> {r_style.overall_score:.3f})"
                best_text, best_report, best_factual, best_style = rep_restored, r_rep, r_fac, r_style
                best_is_revised = True
            else:
                accepted = False
                reason = f"ROLLED BACK (Q={r_style.overall_score:.3f} vs {best_style.overall_score:.3f}; veto={sel_reason})"

            history.append(
                RevisionEntry(
                    round_num=rnd,
                    candidate_id=f"r{rnd}_repair",
                    text=rep_restored,
                    factual=r_fac,
                    stylistic=r_style,
                    accepted=accepted,
                    reason=reason,
                    instructions_applied=applied_instr,
                    validation_report=r_rep.to_dict(),
                )
            )
            if best_is_revised and not best_style.repair_instructions:
                break
            # Early stop on convergence: valid attempt produced no meaningful improvement over previous round!
            if r_rep.overall != "fail" and not accepted:
                if r_style.overall_score <= prev_best_attempt_q + config.min_improvement_delta:
                    trace.append(
                        {
                            "stage": "repair_convergence",
                            "changes": [
                                f"Early stop after R{rnd}: converged with no meaningful gain "
                                f"(Q={r_style.overall_score:.3f} vs prev_best={prev_best_attempt_q:.3f})."
                            ],
                        }
                    )
                    break
            if r_rep.overall != "fail":
                prev_best_attempt_q = max(prev_best_attempt_q, r_style.overall_score)

    # Optional difficult-passage editorial review (when enabled, <= 1 extra context-aware pass, still 100% gate-validated!)
    is_difficult_case = (
        config.enable_difficult_passage_review
        and llm.available
        and remaining_call_budget - calls_used >= 1
        and len(history) > 1
        and (
            (not best_is_revised and stylistic_before.issue_density_per_100w > 0.0)
            or (best_is_revised and best_report.overall == "uncertain")
        )
    )
    if is_difficult_case:
        non_orig_rev = history[1:]
        seed_rev = (
            max([h for h in non_orig_rev if h.factual.passed], key=lambda h: h.stylistic.overall_score, default=non_orig_rev[-1])
        )
        diag_feedback = []
        if not seed_rev.factual.passed:
            diag_feedback.extend(f"FACTUAL DEFECT TO AVOID: {f}" for f in seed_rev.factual.failures[:3])
        if best_is_revised and best_report.uncertain_reasons:
            diag_feedback.extend(f"UNCERTAIN MODALITY/SCOPE: {u}" for u in best_report.uncertain_reasons[:2])
        if stylistic_before.repair_instructions:
            diag_feedback.extend(stylistic_before.repair_instructions[:3])
        if diag_feedback:
            sys_d, usr_d = _build_v4_paragraph_repair_prompt(
                original_text,
                best_text if best_is_revised else seed_rev.text,
                diag_feedback,
                masked_obj,
                context_pack,
                orig_graph,
                config,
                profile,
            )
            calls_used += 1
            call_breakdown["difficult_passage_review"] = call_breakdown.get("difficult_passage_review", 0) + 1
            prov_key = f"provider:{llm.name}"
            call_breakdown[prov_key] = call_breakdown.get(prov_key, 0) + 1
            raw_diff = llm.generate(
                sys_d,
                usr_d,
                temperature=max(0.25, config.llm_temperature - 0.15),
                max_tokens=900,
                cache_salt=f"v51_diff_review_{context_pack.pack_hash}",
            )
            if raw_diff:
                diff_clean = run_coherence_stage(raw_diff, config).text
                diff_restored, _ = restore_protected_spans(diff_clean, masked_obj)
                diff_restored = normalize_llm_typography_artifacts(diff_restored, original_text)
                if _norm_dedup(diff_restored) not in seen_candidates:
                    seen_candidates.add(_norm_dedup(diff_restored))
                    d_rep, d_fac = validate_propositions(
                        original_text,
                        diff_restored,
                        masked_obj,
                        section_title,
                        config,
                        original_graph=orig_graph,
                        raw_before_restore=diff_clean,
                    )
                    d_style = evaluate_stylistic_quality(
                        original_text, diff_restored, section_title, config, profile, block_type=block_type
                    )
                    d_margin = 0.005 if best_is_revised else config.min_v4_improvement_margin
                    d_ok, d_sel_reason = evaluate_candidate_selection(best_style, d_style, min_margin=d_margin)
                    d_acc = (d_rep.overall != "fail") and d_ok
                    if d_rep.overall == "fail":
                        d_reason = f"REJECTED difficult-passage review: {'; '.join(d_fac.failures[:2])}"
                    elif d_acc:
                        best_text, best_report, best_factual, best_style = diff_restored, d_rep, d_fac, d_style
                        best_is_revised = True
                        d_reason = f"ACCEPTED difficult-passage review (gate={d_rep.overall}, Q={d_style.overall_score:.3f})"
                    else:
                        d_reason = (
                            f"Retained baseline over difficult-passage review "
                            f"(Q={d_style.overall_score:.3f} vs {best_style.overall_score:.3f}; veto={d_sel_reason})"
                        )
                    history.append(
                        RevisionEntry(
                            round_num=99,
                            candidate_id="v51_difficult_review",
                            text=diff_restored,
                            factual=d_fac,
                            stylistic=d_style,
                            accepted=d_acc,
                            reason=d_reason,
                            instructions_applied=diag_feedback,
                            validation_report=d_rep.to_dict(),
                        )
                    )

    # Optional blinded pairwise LLM judge (OFF by default per Decision 5)
    if config.enable_llm_judge and best_is_revised and llm.available and _can_spend():
        calls_used += 1
        call_breakdown["llm_judge"] += 1
        if not _blinded_llm_judge_prefers_candidate(original_text, best_text, llm, rng):
            best_text = original_text
            best_report = orig_val_report
            best_factual = orig_factual
            best_style = stylistic_before
            best_is_revised = False
            trace.append({"stage": "llm_judge", "changes": ["Blinded judge preferred original; kept original."]})

    # Count rejected candidates across all evaluated non-original entries
    generated_entries = history[1:]
    rejected_cnt = sum(1 for h in generated_entries if not h.factual.passed)

    # Fix 1 (Candidate-to-Validation Consistency):
    # When original is retained, validation_report & factual MUST correspond to the ACTUAL selected
    # text (original -> PASS), while rejected candidate failures stay cleanly in revision_history!
    if not best_is_revised:
        all_rejected = bool(generated_entries) and (rejected_cnt == len(generated_entries))
        ret_reason = "all_candidates_rejected" if all_rejected else "no_quality_gain"
        trace.append(
            {
                "stage": "editor_v4",
                "changes": [
                    f"Retained original ({ret_reason}; rejected_candidates={rejected_cnt}/{len(generated_entries)}, Q={stylistic_before.overall_score:.3f}, calls={calls_used})."
                ],
            }
        )
        return V4EditResult(
            original_text=original_text,
            final_text=original_text,
            accepted_revision=False,
            needs_human_review=False,
            retention_reason=ret_reason,
            rejected_candidates_count=rejected_cnt,
            edit_plan=plan,
            semantic_graph=orig_graph,
            validation_report=orig_val_report,
            factual=orig_factual,
            stylistic_before=stylistic_before,
            stylistic_after=stylistic_before,
            experimental=exp_orig,
            api_calls_used=calls_used,
            api_call_breakdown=call_breakdown,
            revision_history=history,
            trace=trace,
        )

    needs_review = best_report.overall == "uncertain"
    ret_reason = "uncertain_review" if needs_review else "proposed"
    exp_final = measure_experimental_signals(best_text, config)
    trace.append(
        {
            "stage": "editor_v4",
            "changes": [
                f"Proposed V4 edit (gate={best_report.overall}, Q: {stylistic_before.overall_score:.3f} -> {best_style.overall_score:.3f}, calls={calls_used})."
            ],
        }
    )

    return V4EditResult(
        original_text=original_text,
        final_text=best_text,
        accepted_revision=True,
        needs_human_review=needs_review,
        retention_reason=ret_reason,
        rejected_candidates_count=rejected_cnt,
        edit_plan=plan,
        semantic_graph=orig_graph,
        validation_report=best_report,
        factual=best_factual,
        stylistic_before=stylistic_before,
        stylistic_after=best_style,
        experimental=exp_final,
        api_calls_used=calls_used,
        api_call_breakdown=call_breakdown,
        revision_history=history,
        trace=trace,
    )
