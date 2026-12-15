"""Stage 1 (v2): Section-aware subtle hedging (0–10%, Discussion/Limitations/Future Work only)."""

from __future__ import annotations

import random
import re

import nltk

from humaniser.config import HumaniserConfig
from humaniser.llm.provider import LLMProvider
from humaniser.segment.splitter import join_sentences, split_sentences, word_count
from humaniser.stages.common import (
    StageResult,
    lowercase_initial_if_safe,
    placeholders_preserved,
)

# Subtle, non-spinner academic hedges (used ONLY in Discussion/Limitations/Future Work)
SUBTLE_HEDGES = [
    "likely",
    "may",
    "could",
    "in part",
    "to some extent",
]

ALL_HEDGE_PATTERN = re.compile(
    r"\b("
    r"likely|probably|perhaps|possibly|presumably|plausibly|arguably|potentially|"
    r"ostensibly|seemingly|apparently|tentatively|may|might|could|"
    r"appears?\s+to|seems?\s+to|tends?\s+to|suggests?\s+that|indicates?\s+that|"
    r"to\s+some\s+extent|not\s+entirely\s+clear|remains?\s+(?:somewhat\s+)?unclear|"
    r"remains?\s+uncertain|in\s+part"
    r")\b",
    re.IGNORECASE,
)

_AUX_VERB_RE = re.compile(r"\b(is|are|was|were|will|can)\b", re.IGNORECASE)


def has_hedge(sentence: str) -> bool:
    """Return True if the sentence contains an epistemic hedge."""
    return bool(ALL_HEDGE_PATTERN.search(sentence))


def hedge_density(sentences: list[str]) -> float:
    """Fraction of sentences containing at least one epistemic hedge."""
    if not sentences:
        return 0.0
    return sum(1 for s in sentences if has_hedge(s)) / len(sentences)


def run_hedging_stage(
    text: str,
    config: HumaniserConfig,
    llm: LLMProvider,
    rng: random.Random,
    *,
    section_title: str = "",
) -> StageResult:
    """Stage 1: Dialed-back 0–10% hedging, strictly restricted to Discussion/Limitations/Future Work."""
    sentences = split_sentences(text)
    if not sentences:
        return StageResult(stage_name="s1_hedging", text=text)

    current_density = hedge_density(sentences)

    # NEVER hedge Methodology, Functional Requirements, Architecture, Implementation, Results, etc.
    if not config.section_allows_hedging(section_title):
        return StageResult(
            stage_name="s1_hedging",
            text=text,
            changes=[f"skipped (section '{section_title or 'unspecified'}' requires direct factual prose)"],
            metrics={"hedge_density": round(current_density, 3)},
        )

    # Already within or above 0–10% cap? Do NOT add more hedges.
    max_hedged = max(1, int(len(sentences) * config.hedge_density_max)) if len(sentences) >= 5 else (
        1 if config.hedge_density_max > 0 and len(sentences) >= 3 else 0
    )
    already_hedged = sum(1 for s in sentences if has_hedge(s))
    if already_hedged >= max_hedged or max_hedged == 0:
        return StageResult(
            stage_name="s1_hedging",
            text=text,
            metrics={"hedge_density": round(current_density, 3)},
        )

    # Add at most ONE light hedge on the final interpretive sentence of a Discussion/Limitations paragraph
    candidates = [
        i for i, s in enumerate(sentences) if not has_hedge(s) and word_count(s) >= 8
    ]
    if not candidates:
        return StageResult(
            stage_name="s1_hedging",
            text=text,
            metrics={"hedge_density": round(current_density, 3)},
        )

    idx = candidates[-1]
    orig = sentences[idx]
    rewritten = orig
    match = _AUX_VERB_RE.search(orig)
    if match and match.start() > 0:
        after = orig[match.end() :].lstrip()
        if not after.lower().startswith(("not ", "never ", "no ")):
            rewritten = f"{orig[: match.end()]} likely {after}"
    else:
        tokens = orig.split()
        try:
            tagged = nltk.pos_tag(tokens)
            for pos_i, (tok, tag) in enumerate(tagged):
                if pos_i > 0 and tag in ("VBZ", "VBP", "VBD") and "[[P" not in tok:
                    tokens.insert(pos_i, "likely")
                    rewritten = " ".join(tokens)
                    break
        except Exception:
            rewritten = f"To some extent, {lowercase_initial_if_safe(orig)}"

    changes: list[str] = []
    if rewritten != orig and placeholders_preserved(orig, rewritten):
        sentences[idx] = rewritten
        changes.append(f"s{idx + 1}: added subtle hedge in '{section_title}' section")

    final_text = join_sentences(sentences)
    return StageResult(
        stage_name="s1_hedging",
        text=final_text,
        changes=changes,
        metrics={"hedge_density": round(hedge_density(sentences), 3)},
    )
