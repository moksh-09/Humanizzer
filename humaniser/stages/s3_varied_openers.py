"""Stage 3: Eliminate repetitive openers/closers via introductory, dependent, and inverted structures."""

from __future__ import annotations

import random
import re
from collections import Counter

from humaniser.config import HumaniserConfig
from humaniser.llm.provider import LLMProvider
from humaniser.segment.splitter import join_sentences, split_sentences, word_count
from humaniser.stages.common import (
    StageResult,
    capitalize_initial,
    ensure_terminal_punctuation,
    has_dangling_ending,
    lowercase_initial_if_safe,
    placeholder_prompt_rule,
    placeholders_preserved,
)
from humaniser.stages.s2_pointing_out import POINTING_OUT_DETECT_RE

_FORMULAIC_OPENER_RE = re.compile(
    r"^(furthermore|moreover|additionally|in addition|besides|consequently|"
    r"therefore|thus|hence|however|nonetheless|nevertheless|firstly|secondly|"
    r"thirdly|lastly|finally),?\s+",
    re.IGNORECASE,
)

_FORMULAIC_CLOSER_RE = re.compile(
    r"^(in conclusion|in summary|to summarize|to conclude|overall|ultimately|"
    r"taken together|all in all|in short|on the whole|to sum up),?\s+",
    re.IGNORECASE,
)

_SUBORDINATE_MID_RE = re.compile(
    r"^(.{15,}?)\s+(because|although|though|while|whereas|when|since|if)\s+(.{10,}?)([.!?]?)$",
    re.IGNORECASE,
)

_OPENER_STRATEGIES = [
    (
        "dependent_clause",
        "Begin with a dependent/subordinate clause (e.g., 'Although ...', 'While ...', 'Because ...', 'Whereas ...', 'When ...').",
    ),
    (
        "introductory_clause",
        "Begin with a concise introductory prepositional or participial clause (e.g., 'Within this context, ...', 'Given these patterns, ...', 'Examining these dynamics, ...').",
    ),
    (
        "inverted_structure",
        "Use a scholarly inverted structure (e.g., 'Equally important is ...', 'Central to this shift is ...', 'Rarely does ...', 'Only under such conditions does ...').",
    ),
]

_INTRO_PREFIXES = [
    "Within this context,",
    "Given these conditions,",
    "In light of these patterns,",
    "Across this body of work,",
    "From an analytical standpoint,",
    "Under these circumstances,",
]


def opener_bigram(sentence: str) -> str:
    """Extract normalized first two lexical tokens of a sentence."""
    words = re.findall(r"[A-Za-z0-9]+", sentence.lower())
    return " ".join(words[:2]) if len(words) >= 2 else (words[0] if words else "")


def opener_diversity(sentences: list[str]) -> float:
    """Ratio of unique sentence-opening bigrams to total sentences."""
    if not sentences:
        return 1.0
    bigrams = [opener_bigram(s) for s in sentences]
    return len(set(bigrams)) / len(sentences)


def _rule_based_restructure(
    sentence: str,
    strategy: str,
    rng: random.Random,
    used_prefixes: set[str],
    is_last: bool,
) -> str:
    """Deterministic opener/closer restructuring fallback."""
    cleaned = sentence.strip()
    # Strip formulaic closers on the final sentence
    if is_last and _FORMULAIC_CLOSER_RE.match(cleaned):
        cleaned = capitalize_initial(_FORMULAIC_CLOSER_RE.sub("", cleaned))
    # Strip repetitive AI discourse openers
    if _FORMULAIC_OPENER_RE.match(cleaned):
        cleaned = capitalize_initial(_FORMULAIC_OPENER_RE.sub("", cleaned))

    # Try fronting an existing subordinate clause ("A because B." -> "Because B, A.")
    sub_match = _SUBORDINATE_MID_RE.match(cleaned)
    if sub_match and strategy in ("dependent_clause", "introductory_clause"):
        main_clause = sub_match.group(1).rstrip(",; ")
        conj = sub_match.group(2)
        sub_clause = sub_match.group(3).rstrip(".!? ")
        punct = sub_match.group(4) or "."
        fronted = f"{capitalize_initial(conj)} {sub_clause}, {lowercase_initial_if_safe(main_clause)}{punct}"
        return ensure_terminal_punctuation(fronted)

    # Inverted structure heuristic for predicative "X is <adj> ..." sentences
    if strategy == "inverted_structure":
        inv_match = re.match(
            r"^([A-Z][^,.;]{4,45}?)\s+(is|are|remains?)\s+(particularly\s+|especially\s+|equally\s+|crucially\s+)?(notable|significant|central|evident|important|critical|relevant|essential)\b(.*)$",
            cleaned,
        )
        if inv_match:
            subj, verb, adv, adj, rest = inv_match.groups()
            adv = adv or ""
            rebuilt = f"{capitalize_initial(adv + adj).strip()} {verb} {lowercase_initial_if_safe(subj)}{rest}"
            return ensure_terminal_punctuation(rebuilt)

    # Introductory clause fallback
    available = [p for p in _INTRO_PREFIXES if p not in used_prefixes]
    prefix = rng.choice(available or _INTRO_PREFIXES)
    used_prefixes.add(prefix)
    return ensure_terminal_punctuation(f"{prefix} {lowercase_initial_if_safe(cleaned)}")


def _llm_restructure(
    sentence: str,
    strategy_name: str,
    strategy_instruction: str,
    avoid_bigrams: set[str],
    is_last: bool,
    llm: LLMProvider,
    config: HumaniserConfig,
) -> str | None:
    """Use the LLM to rewrite the sentence opener/closer syntactically."""
    if not llm.available:
        return None
    closer_rule = (
        "- This is the closing sentence of a paragraph: remove any formulaic summary phrase "
        "('In conclusion', 'Overall', 'In summary') and end on a concrete, specific point.\n"
        if is_last
        else ""
    )
    avoid_list = ", ".join(sorted(b for b in avoid_bigrams if b)[:8]) or "none"
    system = (
        "You are an academic syntax editor. Restructure ONLY the opening/clause order of the "
        "given sentence to improve syntactic variety.\n"
        "RULES:\n"
        f"- Target structure ({strategy_name}): {strategy_instruction}\n"
        f"- Do NOT start with any of these overused openings: {avoid_list}.\n"
        "- Do NOT start with 'Furthermore', 'Moreover', 'Additionally', or 'In conclusion'.\n"
        f"{closer_rule}"
        f"{placeholder_prompt_rule(sentence)}"
        "- Ensure the rewritten sentence is a complete, grammatical sentence.\n"
        "- Keep formal academic tone with NO contractions.\n"
        "- Return ONLY the single rewritten sentence."
    )
    user = f"Original sentence: {sentence}\nRewritten sentence:"
    out = llm.generate(system, user, temperature=min(config.llm_temperature, 0.55), max_tokens=260)
    if not out:
        return None
    if len(split_sentences(out)) > 2 or has_dangling_ending(out):
        return None
    if not placeholders_preserved(sentence, out):
        return None
    return ensure_terminal_punctuation(capitalize_initial(out))


def run_varied_openers_stage(
    text: str,
    config: HumaniserConfig,
    llm: LLMProvider,
    rng: random.Random,
    doc_opener_counts: Counter[str],
) -> StageResult:
    """Stage 3: Enforce non-repetitive openings/closings with varied syntactic structures."""
    sentences = split_sentences(text)
    if not sentences:
        return StageResult(stage_name="s3_varied_openers", text=text)

    changes: list[str] = []
    para_bigrams: Counter[str] = Counter(opener_bigram(s) for s in sentences)
    used_prefixes: set[str] = set()
    used_bigrams_so_far: set[str] = set()

    # Determine which sentences need syntactic opener/closer restructuring
    strategies = list(_OPENER_STRATEGIES)
    rng.shuffle(strategies)
    strat_cursor = 0

    for idx, sent in enumerate(sentences):
        is_last = idx == len(sentences) - 1
        bg = opener_bigram(sent)

        is_formulaic_opener = bool(_FORMULAIC_OPENER_RE.match(sent))
        is_formulaic_closer = is_last and bool(_FORMULAIC_CLOSER_RE.match(sent))
        is_repeated_para = bg in used_bigrams_so_far or para_bigrams[bg] > 1
        is_overused_doc = doc_opener_counts[bg] >= 2
        is_pointing_out = bool(POINTING_OUT_DETECT_RE.search(sent))

        # Also diversify ~40% of plain non-pointing-out sentences so dependent/introductory/inverted
        # structures actually appear even when openers weren't strictly duplicated
        needs_structural_variety = (
            not is_pointing_out
            and word_count(sent) >= 9
            and idx % 2 == 1
        )

        should_rewrite = (
            is_formulaic_opener
            or is_formulaic_closer
            or is_repeated_para
            or is_overused_doc
            or needs_structural_variety
        )

        # Keep pointing-out sentences intact unless they are formulaic or duplicate
        if is_pointing_out and not (is_repeated_para or is_formulaic_opener or is_formulaic_closer):
            should_rewrite = False

        if should_rewrite:
            strat_name, strat_instr = strategies[strat_cursor % len(strategies)]
            strat_cursor += 1
            avoid = used_bigrams_so_far | {k for k, v in doc_opener_counts.items() if v >= 2}

            rewritten = _llm_restructure(
                sent, strat_name, strat_instr, avoid, is_last, llm, config
            )
            if rewritten is None:
                rewritten = _rule_based_restructure(
                    sent, strat_name, rng, used_prefixes, is_last
                )

            if rewritten != sent and placeholders_preserved(sent, rewritten):
                sentences[idx] = rewritten
                changes.append(f"s{idx + 1}: {strat_name}")

        final_bg = opener_bigram(sentences[idx])
        used_bigrams_so_far.add(final_bg)
        doc_opener_counts[final_bg] += 1

    final_text = join_sentences(sentences)
    return StageResult(
        stage_name="s3_varied_openers",
        text=final_text,
        changes=changes,
        metrics={"opener_diversity": round(opener_diversity(sentences), 3)},
    )
