"""Automatic multi-candidate revision loop with separated Factual Hard Gate & Stylistic Quality Matrix (v3).

Enforces Amendments 1, 2, 3, 4, 6, 7, 8, 9, and 12:
- Starts with `num_candidates` (default 2) and at most `max_rounds` (default 2) repair rounds.
- Validates EVERY candidate and EVERY repaired revision against the ORIGINAL source paragraph.
- Never lets a factually-failed candidate win or reach write-back; keeps original if none pass.
- Optimizes strictly for clarity, readability, coherence, grammar, conciseness & author style.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from dataclasses import dataclass, field

from humaniser.config import HumaniserConfig
from humaniser.llm.provider import LLMProvider
from humaniser.protect.masker import mask_protected_spans, restore_protected_spans
from humaniser.quality.experimental import measure_experimental_signals
from humaniser.quality.factual import validate_factual_consistency
from humaniser.quality.matrix import evaluate_stylistic_quality
from humaniser.segment.splitter import join_sentences, split_sentences
from humaniser.stages import (
    run_ai_tell_removal,
    run_coherence_stage,
    run_hedging_stage,
    run_length_variation_stage,
    run_pointing_out_stage,
    run_varied_openers_stage,
)
from humaniser.structure.models import (
    ExperimentalSignalResult,
    FactualValidationResult,
    MaskedText,
    RevisionEntry,
    StylisticQualityResult,
)
from humaniser.style.profile import StyleProfile

_CANDIDATE_ANGLES = [
    (
        "colleague_direct",
        "Explain the paragraph clearly as a knowledgeable engineer briefing a teammate: lead with concrete actions, "
        "combine closely related points, and keep every technical detail exact.",
        0.0,
    ),
    (
        "structured_concise",
        "Restructure the paragraph so the main point lands cleanly, sentence lengths vary naturally, and consecutive "
        "sentences never repeat the same opening pattern.",
        0.15,
    ),
    (
        "outcome_first",
        "Lead with the key result or technical outcome first, then briefly explain how the components achieve it.",
        0.20,
    ),
    (
        "design_log",
        "Write in crisp engineering design-log prose using direct active verbs and natural transitions.",
        0.25,
    ),
]


@dataclass
class OptimizationResult:
    """Complete outcome of revising a single paragraph across candidates and repair rounds."""

    original_text: str
    final_text: str
    accepted_revision: bool
    factual: FactualValidationResult
    stylistic_before: StylisticQualityResult
    stylistic_after: StylisticQualityResult
    experimental: ExperimentalSignalResult
    revision_history: list[RevisionEntry] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)


def _build_candidate_prompts(
    masked_paragraph: str,
    masked_obj: MaskedText,
    section_title: str,
    angle_instruction: str,
    config: HumaniserConfig,
    profile: StyleProfile,
) -> tuple[str, str]:
    """Concise, clean prompt (no bloated 30-rule list) with style profile and section policy."""
    sents = split_sentences(masked_paragraph)
    allow_hedge = config.section_allows_hedging(section_title)
    is_short = len(sents) < config.pointing_out_min_sentences

    hedge_rule = (
        "Keep hedging minimal (0–10%, at most one subtle qualifier only for genuinely uncertain future scope)."
        if allow_hedge
        else "State concrete facts directly with ZERO hedging words ('likely', 'probably', 'might', 'seems to')."
    )
    short_rule = (
        "Do NOT add templated observational openers like 'Worth noting here is...'."
        if is_short
        else "Avoid repetitive templated transitions."
    )
    legend = (
        ", ".join(f"{tok}={val}" for tok, val in masked_obj.mapping.items())
        if masked_obj.mapping
        else "none"
    )

    system = (
        "You are a senior technical and academic editor revising a paragraph for clarity, conciseness, "
        "coherence, and natural human cadence.\n"
        f"{profile.to_prompt_guidance()}\n\n"
        "CORE RULES:\n"
        f"1. Editorial approach: {angle_instruction}\n"
        "2. Preserve ALL facts, requirements ('must'/'required'), negations ('not'/'cannot'), limitations/caveats, "
        "citations, numbers, and technical entities with their exact occurrence counts. Do NOT add unsupported claims "
        "or section/table-of-contents descriptions.\n"
        "3. Use plain, accurate technical terms (never spin verbs into thesaurus words like 'extricate', 'ascertain', "
        "'ameliorate', 'utilize', or 'leverage'). Avoid passive-voice filler and three-part 'X, Y, and Z' lists.\n"
        f"4. {hedge_rule} {short_rule}\n"
        f"5. {'Do NOT use casual contractions.' if not config.allow_contractions else 'Natural contractions are fine.'}\n"
        f"6. Protected tokens (keep exact [[P###]] codes OR exact literal values once per occurrence; never duplicate or invent): {legend}.\n"
        "Return ONLY the revised paragraph as plain prose."
    )

    user = (
        f"Section: {section_title or 'Body'}\n"
        f"Paragraph:\n{masked_paragraph}\n\n"
        "Revised paragraph:"
    )
    return system, user


def _build_sentence_repair_prompts(
    current_paragraph: str,
    flagged_indices: list[int],
    instructions: list[str],
    masked_obj: MaskedText,
    section_title: str,
    config: HumaniserConfig,
) -> tuple[str, str]:
    """Build targeted JSON sentence-repair prompt fixing ONLY flagged sentences in context."""
    sents = split_sentences(current_paragraph)
    numbered = "\n".join(f"S{i + 1}: {s}" for i, s in enumerate(sents))
    target_labels = [f"S{i + 1}" for i in flagged_indices if 0 <= i < len(sents)]
    if not target_labels:
        target_labels = [f"S{i + 1}" for i in range(min(2, len(sents)))]

    inst_block = "\n".join(f"- {ins}" for ins in instructions)
    protected_list = ", ".join(sorted(masked_obj.expected_counts.keys())) or "none"

    system = (
        "You are a precise technical editor repairing ONLY the specified sentences inside a paragraph.\n"
        "RULES:\n"
        "- Modify ONLY the requested sentence IDs while keeping surrounding context coherent.\n"
        "- Preserve ALL facts, numbers, citations, negations, limitations, and technical terms verbatim "
        f"(protected terms: {protected_list}). Never duplicate or drop any protected term.\n"
        "- Use plain, clear, active technical English with no inflated thesaurus words or boilerplate.\n"
        f"- {'Do NOT use casual contractions.' if not config.allow_contractions else ''}\n"
        "- Return ONLY valid JSON mapping each repaired sentence ID to its revised text, e.g. "
        '{"S2": "...", "S3": "..."}.'
    )
    user = (
        f"Section: {section_title or 'Body'}\n"
        f"Full paragraph:\n{numbered}\n\n"
        f"Sentences to repair: {', '.join(target_labels)}\n"
        f"Specific improvements required:\n{inst_block}\n\n"
        "JSON output:"
    )
    return system, user


def _apply_json_sentence_repairs(current_paragraph: str, raw_json: str) -> str | None:
    """Splice JSON sentence repairs ('S2': '...') back into the paragraph cleanly."""
    match = re.search(r"\{.*\}", raw_json, re.DOTALL)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
    except Exception:
        return None
    if not isinstance(parsed, dict) or not parsed:
        return None

    sents = split_sentences(current_paragraph)
    changed = False
    for key, val in parsed.items():
        m = re.match(r"^S?(\d+)$", str(key).strip(), re.IGNORECASE)
        if not m or not isinstance(val, str) or not val.strip():
            continue
        idx = int(m.group(1)) - 1
        if 0 <= idx < len(sents):
            sents[idx] = val.strip()
            changed = True
    return join_sentences(sents) if changed else None


def _offline_deterministic_candidate(
    masked_text: str,
    section_title: str,
    config: HumaniserConfig,
    llm: LLMProvider,
    rng: random.Random,
    recent_families: list[str],
    doc_opener_counts: Counter[str],
) -> str:
    """Deterministic fallback pipeline when --backend none is selected."""
    cur = run_ai_tell_removal(masked_text, config).text
    cur = run_hedging_stage(cur, config, llm, rng, section_title=section_title).text
    cur = run_pointing_out_stage(cur, config, llm, rng, recent_families).text
    cur = run_varied_openers_stage(cur, config, llm, rng, doc_opener_counts).text
    cur = run_length_variation_stage(cur, config, llm, rng).text
    cur = run_coherence_stage(cur, config).text
    return cur


def optimize_paragraph(
    original_text: str,
    *,
    section_title: str,
    config: HumaniserConfig,
    llm: LLMProvider,
    profile: StyleProfile,
    recent_families: list[str],
    doc_opener_counts: Counter[str],
    seed: int = 42,
) -> OptimizationResult:
    """Generate candidates, enforce mandatory factual validation, and iteratively improve stylistic quality."""
    rng = random.Random(seed)
    masked_obj = mask_protected_spans(original_text, glossary=config.glossary)
    stylistic_before = evaluate_stylistic_quality(
        original_text, original_text, section_title, config, profile
    )

    history: list[RevisionEntry] = []
    trace: list[dict] = []

    # Pre-clean obvious AI filler on masked text before candidate synthesis
    e1 = run_ai_tell_removal(masked_obj.masked, config)
    base_masked = e1.text
    if e1.changes:
        trace.append({"stage": e1.stage_name, "changes": e1.changes})

    best_text: str | None = None
    best_factual: FactualValidationResult | None = None
    best_style: StylisticQualityResult | None = None

    # ---- ROUND 0: Generate `num_candidates` (default 2) distinct candidates ----
    n_cands = max(1, config.num_candidates) if llm.available else 1
    for c_idx in range(n_cands):
        angle_id, angle_instr, temp_delta = _CANDIDATE_ANGLES[c_idx % len(_CANDIDATE_ANGLES)]

        if llm.available:
            sys_p, usr_p = _build_candidate_prompts(
                base_masked, masked_obj, section_title, angle_instr, config, profile
            )
            temp = min(1.05, config.llm_temperature + temp_delta)
            raw_cand = llm.generate(
                sys_p,
                usr_p,
                temperature=temp,
                max_tokens=900,
                cache_salt=f"r0_{angle_id}_{c_idx}",
            )
            if not raw_cand:
                continue
            cleaned = run_coherence_stage(raw_cand, config).text
        else:
            cleaned = _offline_deterministic_candidate(
                base_masked,
                section_title,
                config,
                llm,
                rng,
                list(recent_families),
                Counter(doc_opener_counts),
            )

        restored, _ = restore_protected_spans(cleaned, masked_obj)

        # MANDATORY HARD GATE: Factual validation against ORIGINAL source paragraph (Amendments 1 & 9)
        factual = validate_factual_consistency(
            original_text, restored, masked_obj, section_title, config
        )
        style = evaluate_stylistic_quality(
            original_text, restored, section_title, config, profile
        )

        accepted = False
        if not factual.passed:
            reason = f"REJECTED (factual gate failed): {'; '.join(factual.failures[:2])}"
        elif best_style is None or style.overall_score > best_style.overall_score:
            best_text = restored
            best_factual = factual
            best_style = style
            accepted = True
            reason = f"Selected factually-valid candidate ({angle_id}, Q={style.overall_score:.3f})"
        else:
            reason = f"Factually valid but lower stylistic score (Q={style.overall_score:.3f} <= {best_style.overall_score:.3f})"

        history.append(
            RevisionEntry(
                round_num=0,
                candidate_id=f"r0_c{c_idx + 1}_{angle_id}",
                text=restored,
                factual=factual,
                stylistic=style,
                accepted=accepted,
                reason=reason,
            )
        )

    # ---- ROUNDS 1..max_rounds (default max 2): Targeted sentence-level repair loop ----
    if llm.available and best_text is not None and best_style is not None:
        for rnd in range(1, max(0, config.max_rounds) + 1):
            if (
                best_style.overall_score >= config.target_stylistic_score
                and not best_style.repair_instructions
            ):
                break
            if not best_style.repair_instructions:
                break

            sys_r, usr_r = _build_sentence_repair_prompts(
                best_text,
                best_style.flagged_sentences,
                best_style.repair_instructions,
                masked_obj,
                section_title,
                config,
            )
            raw_repair = llm.generate(
                sys_r,
                usr_r,
                temperature=max(0.25, config.llm_temperature - 0.15),
                max_tokens=700,
                json_mode=True,
                cache_salt=f"repair_r{rnd}",
            )
            if not raw_repair:
                break

            spliced = _apply_json_sentence_repairs(best_text, raw_repair)
            if not spliced or spliced == best_text:
                break

            repaired_clean = run_coherence_stage(spliced, config).text
            repaired_restored, _ = restore_protected_spans(repaired_clean, masked_obj)

            # Amendment 9: ALWAYS validate repaired paragraph against the ORIGINAL source paragraph!
            rep_factual = validate_factual_consistency(
                original_text, repaired_restored, masked_obj, section_title, config
            )
            rep_style = evaluate_stylistic_quality(
                original_text, repaired_restored, section_title, config, profile
            )

            improved = rep_style.overall_score >= best_style.overall_score + config.min_improvement_delta
            if not rep_factual.passed:
                accepted = False
                reason = f"ROLLED BACK (factual gate failed vs original): {'; '.join(rep_factual.failures[:2])}"
            elif improved:
                accepted = True
                delta = rep_style.overall_score - best_style.overall_score
                reason = f"ACCEPTED repair round {rnd} (Q: {best_style.overall_score:.3f} -> {rep_style.overall_score:.3f}, +{delta:.3f})"
                best_text = repaired_restored
                best_factual = rep_factual
                best_style = rep_style
            else:
                accepted = False
                reason = (
                    f"ROLLED BACK (no meaningful quality gain: {rep_style.overall_score:.3f} vs {best_style.overall_score:.3f})"
                )

            history.append(
                RevisionEntry(
                    round_num=rnd,
                    candidate_id=f"r{rnd}_repair",
                    text=repaired_restored,
                    factual=rep_factual,
                    stylistic=rep_style,
                    accepted=accepted,
                    reason=reason,
                    instructions_applied=list(best_style.repair_instructions),
                )
            )
            if not accepted:
                break

    # Amendment 1 & 12: If NO candidate passed factual validation, keep ORIGINAL untouched
    # and report the failed factual validation so rejected candidates can never be exported!
    if best_text is None or best_factual is None or best_style is None or not best_factual.passed:
        failed_factual = (
            history[-1].factual
            if history
            else FactualValidationResult(
                passed=False,
                failures=["No factually-valid candidate could be generated; original preserved."],
            )
        )
        trace.append(
            {
                "stage": "factual_hard_gate",
                "changes": ["All candidates failed factual validation; original paragraph preserved untouched."],
            }
        )
        exp = measure_experimental_signals(original_text, config)
        return OptimizationResult(
            original_text=original_text,
            final_text=original_text,
            accepted_revision=False,
            factual=failed_factual,
            stylistic_before=stylistic_before,
            stylistic_after=stylistic_before,
            experimental=exp,
            revision_history=history,
            trace=trace,
        )

    trace.append(
        {
            "stage": "optimizer",
            "changes": [
                f"Rounds evaluated: {len(history)} | Stylistic Q: {stylistic_before.overall_score:.3f} -> {best_style.overall_score:.3f}"
            ],
        }
    )

    # Separate informational-only experimental measurement (NEVER used in selection above!)
    exp = measure_experimental_signals(best_text, config)

    return OptimizationResult(
        original_text=original_text,
        final_text=best_text,
        accepted_revision=True,
        factual=best_factual,
        stylistic_before=stylistic_before,
        stylistic_after=best_style,
        experimental=exp,
        revision_history=history,
        trace=trace,
    )
