"""Core Paragraph-Level Synthesis stage: reorders ideas, combines facts, and enforces plain technical prose."""

from __future__ import annotations

import re

from humaniser.config import HumaniserConfig
from humaniser.llm.provider import LLMProvider
from humaniser.protect.masker import normalize_placeholder_typos
from humaniser.segment.splitter import split_sentences
from humaniser.stages.common import (
    StageResult,
    capitalize_initial,
    ensure_terminal_punctuation,
    has_dangling_ending,
)
from humaniser.stages.s4_length_variation import length_cv
from humaniser.structure.models import MaskedText

_LEAKED_TOKEN_RE = re.compile(r"\[\[P\d{3}\]\]")


def build_synthesis_prompt(
    masked_paragraph: str,
    section_title: str,
    config: HumaniserConfig,
    token_mapping: dict[str, str] | None = None,
    retry_feedback: str = "",
) -> tuple[str, str]:
    """Construct the section-aware, anti-filler paragraph synthesis system & user prompts."""
    sents = split_sentences(masked_paragraph)
    allow_hedge = config.section_allows_hedging(section_title)
    is_short = len(sents) < config.pointing_out_min_sentences

    if allow_hedge:
        hedge_rule = (
            "- HEDGING (Discussion/Limitations/Future Work): Keep hedging minimal (0–10%, "
            "at most ONE subtle qualifier like 'may' or 'likely' only where an outcome is uncertain). "
            "Keep established findings direct."
        )
    else:
        hedge_rule = (
            "- HEDGING (DISABLED for this section): State concrete facts, technical operations, "
            "and system behavior directly with ZERO uncertainty hedges ('likely', 'probably', "
            "'arguably', 'appears to', 'seems to')."
        )

    if is_short:
        pointing_rule = (
            "- NO TEMPLATED OPENERS: This is a short paragraph. Do NOT insert observational filler "
            "such as 'Worth noting here is...', 'One pattern that stands out...', or 'A closer look indicates...'."
        )
    else:
        pointing_rule = (
            "- OBSERVATIONAL FRAMING: Keep transitions organic. Avoid repetitive templated cues like "
            "'Worth noting here is...' unless genuinely natural (at most once)."
        )

    contraction_rule = (
        "- Do NOT use casual contractions (write 'do not', 'it is', 'cannot')."
        if not config.allow_contractions
        else "- Natural contractions are allowed where appropriate."
    )

    if token_mapping:
        legend_pairs = ", ".join(f"{tok}={val}" for tok, val in token_mapping.items())
        token_rule = (
            "- PROTECTED TOKENS: Keep every [[P###]] token verbatim in your rewrite (or its exact literal "
            "value from the legend without changing spelling/casing). Do NOT drop, alter, or invent tokens.\n"
            f"  Legend: {legend_pairs}\n"
        )
    else:
        token_rule = "- Do NOT add any bracketed codes, tags, or new citations.\n"

    feedback_block = (
        f"\nCORRECTION REQUIRED FROM PREVIOUS ATTEMPT:\n{retry_feedback}\n"
        if retry_feedback
        else ""
    )

    system = (
        "You are a senior technical and academic editor rewriting a full paragraph for clarity, "
        "natural human rhythm, and direct prose.\n"
        "SYNTHESIS GOALS:\n"
        "- Synthesize at the PARAGRAPH level: combine closely related facts, reorder the flow of ideas "
        "where it reads more naturally, and vary where the main point lands.\n"
        "- Vary sentence lengths organically (mix crisp direct statements with longer explanatory sentences) "
        "and vary grammatical openings (introductory clauses, dependent clauses, direct subjects) so two "
        "consecutive sentences NEVER share the same syntactic starter (never start consecutive sentences "
        "with 'The system...', 'The module...', or 'This...').\n"
        "STRICT PROHIBITIONS:\n"
        "- FORBIDDEN — Passive-voice filler: never write 'is utilized to', 'is designed to be', "
        "'is employed to', 'it can be seen that', 'it is important to note that'. Use clear active verbs.\n"
        "- FORBIDDEN — Three-part parallel lists: avoid AI-style 'X, Y, and Z' triads; split or restructure them.\n"
        "- FORBIDDEN — Inflated thesaurus/spinner words: NEVER replace plain verbs/nouns with rare or pompous "
        "words (never use 'extricate', 'ascertain', 'ameliorate', 'alacrity', 'delve', 'tapestry', 'pivotal', "
        "'underscore', 'elucidate', 'corroborate', 'obfuscate', 'utilize', 'leverage', 'myriad', 'plethora', "
        "'salient', 'efficacious', 'multifaceted'). Prefer plain, accurate technical terms ('extract', 'check', "
        "'use', 'parse', 'map', 'store').\n"
        "- FORBIDDEN — Repetitive AI transitions: never open with 'Furthermore,', 'Moreover,', 'Additionally,', "
        "'In conclusion,', or 'Overall,'.\n"
        f"{hedge_rule}\n"
        f"{pointing_rule}\n"
        f"{contraction_rule}\n"
        f"{token_rule}"
        "- Keep ALL technical meaning and factual relationships intact. Do NOT invent new claims or numbers.\n"
        "- Return ONLY the rewritten paragraph as a single block of prose."
        f"{feedback_block}"
    )

    section_label = section_title or "General Body"
    user = (
        f"Section: {section_label}\n"
        f"Original paragraph:\n{masked_paragraph}\n\n"
        "Rewritten paragraph:"
    )
    return system, user


def _verify_protected_spans_intact(
    raw_output: str,
    masked_obj: MaskedText,
) -> tuple[bool, str, list[str]]:
    """Repair minor bracket typos, restore spans, and verify 100% of protected literals survived."""
    repaired = normalize_placeholder_typos(raw_output, masked_obj.mapping)
    # Reject any invented/hallucinated [[P###]] tokens that weren't in our mapping
    unknown_tokens = [
        tok for tok in _LEAKED_TOKEN_RE.findall(repaired) if tok not in masked_obj.mapping
    ]
    if unknown_tokens:
        return False, repaired, [f"invented:{t}" for t in unknown_tokens]

    restored_preview = masked_obj.restore(repaired)
    missing_literals = [
        val for val in masked_obj.mapping.values() if val not in restored_preview
    ]
    if missing_literals:
        return False, repaired, missing_literals

    return True, repaired, []


def run_paragraph_synthesis_stage(
    masked_paragraph: str,
    section_title: str,
    config: HumaniserConfig,
    llm: LLMProvider,
    masked_obj: MaskedText | None = None,
    retry_feedback: str = "",
) -> StageResult:
    """Synthesize a full masked paragraph in one coherent LLM pass."""
    if not llm.available:
        return StageResult(
            stage_name="s_paragraph_synthesis",
            text=masked_paragraph,
            changes=["skipped (no LLM backend; deterministic stages active)"],
        )

    mapping = masked_obj.mapping if masked_obj is not None else {}
    system, user = build_synthesis_prompt(
        masked_paragraph,
        section_title,
        config,
        token_mapping=mapping,
        retry_feedback=retry_feedback,
    )
    raw = llm.generate(
        system,
        user,
        temperature=config.llm_temperature,
        max_tokens=900,
    )
    if not raw:
        return StageResult(
            stage_name="s_paragraph_synthesis",
            text=masked_paragraph,
            changes=["LLM returned empty; kept input"],
        )

    sents = split_sentences(raw)
    if not sents:
        return StageResult(
            stage_name="s_paragraph_synthesis",
            text=masked_paragraph,
            changes=["LLM returned invalid sentences; kept input"],
        )

    if any(has_dangling_ending(s) for s in sents):
        return StageResult(
            stage_name="s_paragraph_synthesis",
            text=masked_paragraph,
            changes=["rejected LLM synthesis with dangling sentence ending"],
        )

    if masked_obj is not None:
        ok, repaired, issues = _verify_protected_spans_intact(raw, masked_obj)
        if not ok:
            return StageResult(
                stage_name="s_paragraph_synthesis",
                text=masked_paragraph,
                changes=[f"rejected LLM synthesis (protected span issue: {', '.join(issues[:3])})"],
            )
        raw = repaired

    cleaned = ensure_terminal_punctuation(capitalize_initial(raw))
    return StageResult(
        stage_name="s_paragraph_synthesis",
        text=cleaned,
        changes=[
            f"paragraph-level synthesis ({len(split_sentences(masked_paragraph))} -> {len(sents)} sentences, "
            f"hedging={'0-10%' if config.section_allows_hedging(section_title) else 'disabled'})"
        ],
        metrics={
            "length_cv": round(length_cv(sents), 3),
            "sentence_count": float(len(sents)),
        },
    )
