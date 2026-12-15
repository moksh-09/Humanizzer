"""Stylistic Quality Matrix: clarity, readability, coherence, grammar, conciseness, and author preferences (Amendment 2).

Strictly separated from Mandatory Factual Validation (quality/factual.py) and
from Experimental AI-text classifier measurements (quality/experimental.py).
"""

from __future__ import annotations

import re

from humaniser.config import HumaniserConfig
from humaniser.quality.metrics import (
    _PASSIVE_FILLER_RE,
    _TRIAD_RE,
    analyze_review_flags,
    detect_consecutive_syntax_repeats,
    find_introduced_inflated_words,
    flesch_kincaid_grade,
)
from humaniser.segment.splitter import split_sentences, word_count
from humaniser.stages.common import has_dangling_ending
from humaniser.stages.s3_varied_openers import opener_diversity
from humaniser.stages.s4_length_variation import length_cv
from humaniser.structure.models import StylisticQualityResult
from humaniser.style.profile import StyleProfile

# Expanded LLM cliché / boilerplate phrase detector (clarity & conciseness)
_AI_CLICHE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bthis\s+ensures\s+that\b", re.IGNORECASE),
    re.compile(r"\bplays?\s+a\s+(?:crucial|pivotal|vital|key)\s+role\b", re.IGNORECASE),
    re.compile(r"\bby\s+doing\s+so,?\b", re.IGNORECASE),
    re.compile(r"\bin\s+essence,?\b", re.IGNORECASE),
    re.compile(r"\bseamlessly\b", re.IGNORECASE),
    re.compile(r"\brobust\b", re.IGNORECASE),
    re.compile(r"\bin\s+today's\s+(?:rapidly\s+evolving|fast-paced)\s+\w+\b", re.IGNORECASE),
    re.compile(r"\bit\s+is\s+(?:important|crucial|worth)\s+to\s+note\s+that\b", re.IGNORECASE),
    re.compile(r"\bfurthermore,|\bmoreover,|\badditionally,", re.IGNORECASE),
    re.compile(r"\bin\s+conclusion,|\boverall,", re.IGNORECASE),
]

_DUP_WORD_RE = re.compile(r"\b([A-Za-z]{2,})\s+\1\b", re.IGNORECASE)
_CONTRACTION_RE = re.compile(
    r"\b(?:can't|won't|don't|doesn't|didn't|isn't|aren't|wasn't|weren't|it's|that's|there's|they're|we're)\b",
    re.IGNORECASE,
)


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


def evaluate_stylistic_quality(
    original: str,
    candidate: str,
    section_title: str,
    config: HumaniserConfig,
    profile: StyleProfile | None = None,
) -> StylisticQualityResult:
    """Score candidate on clarity, readability, coherence, grammar, conciseness, and author style.

    Automatically derives concrete sentence-level repair instructions from any failing metrics.
    """
    prof = profile or StyleProfile()
    sents = split_sentences(candidate)
    n_sents = max(len(sents), 1)

    repair_instructions: list[str] = []
    flagged_sentences: set[int] = set()

    # 1. CLARITY (inflated words, passive filler, AI cliché phrases)
    inflated = find_introduced_inflated_words(original, candidate, config.language)
    passive_hits = _PASSIVE_FILLER_RE.findall(candidate)

    cliche_hits: list[tuple[int, str]] = []
    for s_idx, s in enumerate(sents):
        for pat in _AI_CLICHE_PATTERNS:
            m = pat.search(s)
            if m:
                cliche_hits.append((s_idx, m.group(0)))
                flagged_sentences.add(s_idx)

    clarity_penalty = 0.35 * len(inflated) + 0.20 * len(passive_hits) + 0.14 * len(cliche_hits)
    clarity = _clamp01(1.0 - clarity_penalty)

    if inflated:
        repair_instructions.append(
            f"Replace inflated thesaurus word(s) ({', '.join(inflated[:4])}) with plain, accurate technical terms."
        )
    if passive_hits:
        repair_instructions.append(
            f"Replace passive-voice filler ('{passive_hits[0]}') with direct active verbs."
        )
    if cliche_hits:
        s_i, phrase = cliche_hits[0]
        repair_instructions.append(
            f"In S{s_i + 1}, remove boilerplate phrasing ('{phrase}') and state the point directly."
        )

    # 2. READABILITY (Flesch-Kincaid grade + run-on sentence length guard)
    fk = flesch_kincaid_grade(candidate)
    # Ideal engineering/academic clarity band: FK grade 9–14
    if 9.0 <= fk <= 14.5:
        fk_score = 1.0
    elif fk < 9.0:
        fk_score = _clamp01(1.0 - (9.0 - fk) * 0.08)
    else:
        fk_score = _clamp01(1.0 - (fk - 14.5) * 0.09)

    long_sents = [i for i, s in enumerate(sents) if word_count(s) > 36]
    for i in long_sents:
        flagged_sentences.add(i)
        repair_instructions.append(
            f"S{i + 1} is {word_count(sents[i])} words long; split it into two crisper sentences for readability."
        )
    readability = _clamp01(fk_score - 0.15 * len(long_sents))

    # 3. COHERENCE (opener diversity + zero consecutive identical-syntax repeats)
    op_div = opener_diversity(sents)
    syntax_flags = detect_consecutive_syntax_repeats(
        candidate, max_consecutive=config.max_consecutive_same_syntax
    )
    for sf in syntax_flags:
        for idx in sf.get("sentence_indices", []):
            flagged_sentences.add(idx)
        repair_instructions.append(sf["message"])

    coherence = _clamp01(0.55 * op_div + 0.45 * _clamp01(1.0 - 0.35 * len(syntax_flags)))

    # 4. GRAMMATICAL ACCURACY (dangling endings, duplicate adjacent words, punctuation, contractions)
    grammar_issues = 0
    for i, s in enumerate(sents):
        if has_dangling_ending(s):
            grammar_issues += 1
            flagged_sentences.add(i)
            repair_instructions.append(f"S{i + 1} ends abruptly on a dangling word; complete the clause cleanly.")
        dups = _DUP_WORD_RE.findall(s)
        if dups:
            grammar_issues += len(dups)
            flagged_sentences.add(i)
            repair_instructions.append(f"Remove duplicated adjacent word '{dups[0]} {dups[0]}' in S{i + 1}.")
        if not config.allow_contractions and _CONTRACTION_RE.search(s):
            grammar_issues += 1
            flagged_sentences.add(i)
            repair_instructions.append(f"Expand casual contraction in S{i + 1} to formal academic form.")
    grammar = _clamp01(1.0 - 0.28 * grammar_issues)

    # 5. CONCISENESS (length drift vs original + three-part parallel lists)
    orig_wc = max(word_count(original), 1)
    cand_wc = word_count(candidate)
    drift = abs(cand_wc - orig_wc) / orig_wc
    triad_sents = [i for i, s in enumerate(sents) if _TRIAD_RE.search(s)]
    for i in triad_sents:
        flagged_sentences.add(i)
        repair_instructions.append(
            f"Restructure the three-part parallel list ('X, Y, and Z') in S{i + 1} into more natural prose."
        )
    drift_pen = max(0.0, (drift - 0.15) * 1.5)
    conciseness = _clamp01(1.0 - drift_pen - 0.18 * len(triad_sents))
    if drift > 0.25:
        direction = "tighter and more concise" if cand_wc > orig_wc else "slightly more complete"
        repair_instructions.append(
            f"Paragraph length drifted {drift * 100:.0f}% from original ({orig_wc}w -> {cand_wc}w); make it {direction}."
        )

    # 6. AUTHOR-APPROVED WRITING PREFERENCES (StyleProfile alignment: length CV & mean length)
    cv = length_cv(sents)
    mean_w = cand_wc / n_sents
    target_cv = max(config.length_cv_min, prof.sentence_length_cv)
    cv_score = _clamp01(cv / max(target_cv, 0.25)) if n_sents >= 2 else 1.0
    len_dist = abs(mean_w - prof.mean_sentence_words) / max(prof.mean_sentence_words, 10.0)
    mean_score = _clamp01(1.0 - len_dist * 0.7)
    style_alignment = _clamp01(0.65 * cv_score + 0.35 * mean_score)

    if n_sents >= 3 and cv < config.length_cv_min:
        # Flag two adjacent sentences with closest word counts
        lengths = [word_count(s) for s in sents]
        closest_pair = min(
            range(len(lengths) - 1),
            key=lambda i: abs(lengths[i] - lengths[i + 1]),
        )
        flagged_sentences.add(closest_pair)
        flagged_sentences.add(closest_pair + 1)
        repair_instructions.append(
            f"Sentence-length rhythm is too uniform (CV={cv:.2f} < {config.length_cv_min:.2f}); "
            f"vary the lengths of S{closest_pair + 1} and S{closest_pair + 2} (merge or split cleanly)."
        )

    # Weighted Writing-Quality Objective Q (Amendment 2: NO AI-detector scores included!)
    overall_score = (
        0.22 * clarity
        + 0.16 * readability
        + 0.18 * coherence
        + 0.16 * grammar
        + 0.14 * conciseness
        + 0.14 * style_alignment
    )

    review_flags = analyze_review_flags(original, candidate, section_title, config)

    return StylisticQualityResult(
        overall_score=round(overall_score, 4),
        clarity=clarity,
        readability=readability,
        coherence=coherence,
        grammar=grammar,
        conciseness=conciseness,
        style_alignment=style_alignment,
        length_cv=cv,
        opener_diversity=op_div,
        fk_grade=fk,
        syntax_repeat_runs=len(syntax_flags),
        ai_cliche_count=len(cliche_hits),
        inflated_word_count=len(inflated),
        passive_filler_count=len(passive_hits),
        triad_count=len(triad_sents),
        flagged_sentences=sorted(flagged_sentences),
        repair_instructions=repair_instructions[:5],
        review_flags=review_flags,
    )
