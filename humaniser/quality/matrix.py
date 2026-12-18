"""Stylistic Quality Matrix (v4 — non-saturated issue-density + technical precision + pairwise comparison).

Fixes Audit Finding 1 (V3 score saturation at 1.00 across all 15 FinBotics paragraphs):
- Computes concrete issue density per 100 words (long clauses, vague filler, weak nominalizations,
  ambiguous pronoun openers, passive filler, AI clichés, repeated syntax, triads, contractions).
- Scores clarity, grammar, coherence, conciseness, technical precision, and author-style alignment
  with real discriminative range instead of saturating at 1.00.
- Strictly separated from Mandatory Factual Validation and from Experimental AI-Text Signals.
"""

from __future__ import annotations

import math
import re

import numpy as np
from nltk.corpus import stopwords

from humaniser.config import HumaniserConfig
from humaniser.protect.unicode_norm import normalize_for_validation
from humaniser.quality.grammar import evaluate_grammar
from humaniser.quality.metrics import (
    _PASSIVE_FILLER_RE,
    _TRIAD_RE,
    analyze_review_flags,
    detect_consecutive_syntax_repeats,
    encode_text_cached,
    find_introduced_inflated_words,
    flesch_kincaid_grade,
)
from humaniser.segment.splitter import split_sentences, word_count
from humaniser.stages.common import has_dangling_ending
from humaniser.stages.s3_varied_openers import opener_diversity
from humaniser.stages.s4_length_variation import length_cv
from humaniser.structure.models import StylisticQualityResult
from humaniser.style.profile import StyleProfile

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

# Wordiness / vague technical imprecision patterns (gives real non-saturated signal on technical drafts)
_WORDY_PHRASES_RE = re.compile(
    r"\b(in\s+order\s+to|due\s+to\s+the\s+fact\s+that|for\s+the\s+purpose\s+of|"
    r"a\s+large\s+number\s+of|the\s+process\s+of|on\s+the\s+basis\s+of|"
    r"in\s+terms\s+of|with\s+respect\s+to|it\s+is\s+possible\s+to|"
    r"with\s+the\s+(?:aim|goal|objective|purpose)\s+of|"
    r"at\s+this\s+point\s+in\s+time|in\s+the\s+event\s+that)\b",
    re.IGNORECASE,
)

# Heavy nominalisation / buried-verb constructions common in muddy academic & business drafts
_NOMINALIZATION_RE = re.compile(
    r"\b(?:(?:perform|conduct|carry\s+out|execute|make|provide|achieve)\w*\s+(?:an?\s+)?"
    r"(?:analysis|evaluation|assessment|implementation|reduction|improvement|determination|"
    r"investigation|examination|comparison|explanation|optimization|optimisation|review)\s+(?:of|in)|"
    r"(?:was|were|is|are)\s+(?:performed|conducted|carried\s+out|executed|undertaken)\s+by|"
    r"there\s+(?:is|are)\s+a\s+(?:need|requirement)\s+(?:for|to)|"
    r"it\s+is\s+(?:necessary|essential|evident|imperative)\s+(?:for\s+\w+\s+)?(?:to|that))\b",
    re.IGNORECASE,
)

_VAGUE_NOUNS_RE = re.compile(
    r"\b(things?|stuff|various\s+aspects|several\s+factors|multiple\s+elements|"
    r"different\s+types\s+of|certain\s+cases)\b",
    re.IGNORECASE,
)

# Ambiguous bare demonstrative openers ("This helps...", "It allows...", "It still supports...") without a noun head
_BARE_PRONOUN_OPENER_RE = re.compile(
    r"^(This|That|It)\s+(?:(?:still|also|only|directly|frequently|automatically)\s+)?"
    r"(is|was|makes?|helps?|allows?|lets?|enables?|reduces?|improves?|ensures?|avoids?|supports?|handles?|provides?)\b"
)

# Explicit discourse connectives and noun-headed anaphoric bridges ("This architecture...", "However,", "Because...")
_DISCOURSE_BRIDGE_RE = re.compile(
    r"^(?:however|yet|by\s+contrast|instead|nonetheless|nevertheless|on\s+the\s+other\s+hand|"
    r"therefore|consequently|as\s+a\s+result|thus|hence|because|since|although|though|while|whereas|"
    r"if|when|whenever|unless|after|before|downstream|next|then|subsequently|finally|first|second|"
    r"for\s+example|for\s+instance|specifically|in\s+particular|meanwhile|together|"
    r"(?:this|that|these|those|such)\s+[A-Za-z][A-Za-z0-9_\-]{2,})\b",
    re.IGNORECASE,
)

_DUP_WORD_RE = re.compile(r"\b([A-Za-z]{2,})\s+\1\b", re.IGNORECASE)
_CONTRACTION_RE = re.compile(
    r"\b(?:can't|won't|don't|doesn't|didn't|isn't|aren't|wasn't|weren't|it's|that's|there's|they're|we're)\b",
    re.IGNORECASE,
)

# General passive-voice detection (be + past participle) excluding common stative adjectives
_PASSIVE_CLAUSE_RE = re.compile(
    r"\b(?:is|are|was|were|be|been|being)\s+(?:[a-z]+ly\s+)?"
    r"(?!(?:based|related|located|able|available|present|similar|different|common|useful|ready|"
    r"wrong|right|high|low|clear|simple|open|free|full|short|long|new|old|good|bad|better|best)\b)"
    r"([a-z]{3,}(?:ed|en|wn|ht|lt))\b",
    re.IGNORECASE,
)
_EN_STOPWORDS = set(stopwords.words("english"))


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


def _content_word_stems(text: str) -> list[str]:
    return [
        w.lower()[:5]
        for w in re.findall(r"[A-Za-z]{3,}", text)
        if w.lower() not in _EN_STOPWORDS
    ]


def _discourse_coherence_signal(
    sents: list[str],
    config: HumaniserConfig,
    *,
    is_short_unit: bool = False,
    defer_embeddings: bool = False,
) -> float:
    """Measure discourse-level coherence combining cached embedding flow, entity-grid bridges, and discourse markers."""
    if len(sents) < 2:
        # Single-sentence bullets, captions, objectives & concise requirements should NOT be penalized for having 1 sentence
        return 0.90 if is_short_unit else 0.85

    # 1. Optional dense embedding semantic continuity across adjacent sentences (cached per sentence; deferred during triage)
    emb_sims: list[float] | None = None
    if config.use_embeddings and not defer_embeddings:
        try:
            embs = [
                np.asarray(encode_text_cached(config.embedding_model_name, s), dtype=np.float32)
                for s in sents
            ]
            emb_sims = [float(np.dot(embs[i], embs[i + 1])) for i in range(len(sents) - 1)]
        except Exception:
            emb_sims = None

    pair_scores: list[float] = []
    for i in range(len(sents) - 1):
        s1_stems = set(_content_word_stems(sents[i]))
        s2_stems = set(_content_word_stems(sents[i + 1]))
        # Entity/topic continuity (Centering Theory proxy: shared stems OR shared capitalized entity)
        s1_ents = set(re.findall(r"\b[A-Z][A-Za-z0-9._\-]{1,}\b", sents[i]))
        s2_ents = set(re.findall(r"\b[A-Z][A-Za-z0-9._\-]{1,}\b", sents[i + 1]))
        has_entity_link = bool(s1_ents & s2_ents)
        jaccard = len(s1_stems & s2_stems) / max(len(s1_stems | s2_stems), 1) if (s1_stems and s2_stems) else 0.0
        has_bridge = bool(_DISCOURSE_BRIDGE_RE.match(sents[i + 1].strip()))
        bare_pronoun = bool(_BARE_PRONOUN_OPENER_RE.match(sents[i + 1].strip()))

        # Lexical + entity-grid + bridge subscore
        if has_bridge or has_entity_link or 0.12 <= jaccard <= 0.48:
            bridge_sc = 1.0 if (has_bridge and (has_entity_link or jaccard >= 0.08)) else 0.88
        elif jaccard < 0.12:
            bridge_sc = _clamp01(0.42 + (jaccard / 0.12) * 0.45)
        else:
            # Excessively repetitive lexical cloning (>0.48 jaccard)
            bridge_sc = _clamp01(1.0 - (jaccard - 0.48) * 1.1)

        if bare_pronoun:
            bridge_sc = max(0.0, bridge_sc - 0.25)

        if emb_sims is not None:
            sim = emb_sims[i]
            if 0.30 <= sim <= 0.78:
                sem_sc = 1.0
            elif sim < 0.30:
                sem_sc = _clamp01(0.35 + (sim / 0.30) * 0.65)
            else:
                # Near-duplicate paraphrase repetition (>0.85)
                sem_sc = _clamp01(1.0 - (sim - 0.78) * 1.4)
            pair_scores.append(0.30 * sem_sc + 0.70 * bridge_sc)
        else:
            pair_scores.append(bridge_sc)

    return sum(pair_scores) / len(pair_scores)


def _lexical_diversity_signal(text: str) -> float:
    """Root Type-Token Ratio (RTTR) on content words — measures concreteness without rewarding rare spinner words."""
    toks = [w.lower() for w in re.findall(r"[A-Za-z]{3,}", text) if w.lower() not in _EN_STOPWORDS]
    if len(toks) < 6:
        return 0.65
    rttr = len(set(toks)) / math.sqrt(len(toks))
    # Technical/academic paragraphs typically range RTTR 2.5..6.0
    return _clamp01((rttr - 2.2) / 3.6)


_GENERIC_FLUFF_WORDS = {
    "system", "process", "aspects", "factors", "elements", "things", "various", "several",
    "multiple", "different", "certain", "important", "crucial", "pivotal", "vital",
    "seamless", "seamlessly", "robust", "scalable", "innovative", "holistic", "dynamic",
    "leverage", "utilize", "utilized", "landscape", "evolving", "designed", "intended",
    "ensure", "ensures", "enable", "enables", "furthermore", "moreover", "additionally",
    "overall", "essence", "modern", "solutions", "capabilities",
}


_SCOPE_QUANTIFIER_WORDS_RE = re.compile(
    r"\b(only|merely|solely|exclusively|primarily|mainly|mostly|most|some|many|several|few|"
    r"typically|generally|often|usually|approximately|roughly|about|intended|designed|proposed|"
    r"hypothetical|optional|optionally|illustrative|potential|potentially|likely|probably)\b",
    re.IGNORECASE,
)
_LOGICAL_CONNECTIVE_RE = re.compile(
    r"\b(however|although|though|whereas|while|yet|instead|nevertheless|nonetheless|"
    r"therefore|consequently|thus|hence|because|since|unless|until|except)\b",
    re.IGNORECASE,
)
_INTENT_MOD_CHECK_RE = re.compile(
    r"\b(?:is|are|was|were)\s+(?:intended|designed|meant|expected|planned|supposed|proposed)\s+to\b|"
    r"\b(?:aims?|seeks?|attempts?|would\s+need|could\s+require|would|could|might|may)\b",
    re.IGNORECASE,
)
_FIRST_PERSON_RE = re.compile(r"\b(we|our|ours|us|i|my|me)\b", re.IGNORECASE)
_FIRST_PERSON_SUBJECT_RE = re.compile(r"\b(we|us|i|me)\b", re.IGNORECASE)
_FIRST_PERSON_POSSESSIVE_RE = re.compile(r"\b(our|ours|my)\b", re.IGNORECASE)


def _anchored_technical_precision(
    original: str,
    candidate: str,
    *,
    vague_hits: list[str],
    inflated: list[str],
) -> tuple[float, float]:
    """Source-anchored technical precision without shrinking-denominator artifacts (V5.1).

    Returns (technical_precision, tech_defect_free).
    Measures retention of concrete technical terms, numbers/units, and scope/quantifier words
    from `original` rather than dividing by candidate length.
    """
    norm_orig = normalize_for_validation(original)
    norm_cand = normalize_for_validation(candidate, reference_text=original)

    orig_terms = {
        w.lower()
        for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9._\-]*", norm_orig)
        if w.lower() not in _GENERIC_FLUFF_WORDS
        and (
            any(ch.isdigit() for ch in w)
            or (len(w) >= 2 and any(ch.isupper() for ch in w[1:]))
            or (len(w) >= 6 and w.lower() not in _EN_STOPWORDS)
        )
    }
    cand_terms = {
        w.lower()
        for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9._\-]*", norm_cand)
        if w.lower() not in _GENERIC_FLUFF_WORDS
        and (
            any(ch.isdigit() for ch in w)
            or (len(w) >= 2 and any(ch.isupper() for ch in w[1:]))
            or (len(w) >= 6 and w.lower() not in _EN_STOPWORDS)
        )
    }
    orig_stems = {t[:4] for t in orig_terms}
    cand_stems = {t[:4] for t in cand_terms}
    term_ret = (
        max(
            len(orig_terms & cand_terms) / len(orig_terms),
            len(orig_stems & cand_stems) / len(orig_stems),
        )
        if orig_terms
        else 1.0
    )

    orig_quals = {m.group(0).lower() for m in _SCOPE_QUANTIFIER_WORDS_RE.finditer(norm_orig)}
    cand_quals = {m.group(0).lower() for m in _SCOPE_QUANTIFIER_WORDS_RE.finditer(norm_cand)}
    qual_ret = (len(orig_quals & cand_quals) / len(orig_quals)) if orig_quals else 1.0

    # Mild positive penalty on generic fluff density relative to SOURCE length (immune to candidate cuts!)
    fluff_hits = sum(
        1 for w in re.findall(r"[A-Za-z]{4,}", norm_cand.lower()) if w in _GENERIC_FLUFF_WORDS
    )
    src_wc = max(word_count(norm_orig), 1)
    fluff_rate = fluff_hits / src_wc
    fluff_pen = max(0.0, (fluff_rate - 0.04) * 1.4)

    tech_df = _clamp01(1.0 - 0.18 * len(vague_hits) - 0.22 * len(inflated))
    anchor_score = _clamp01(0.55 * term_ret + 0.45 * qual_ret - fluff_pen)
    technical_precision = _clamp01(0.72 * tech_df + 0.28 * anchor_score)
    return technical_precision, tech_df


def _terminology_consistency(original: str, candidate: str) -> float:
    """Verify key technical acronyms and multi-word domain heads stay consistent from source to candidate."""
    norm_orig = normalize_for_validation(original)
    norm_cand = normalize_for_validation(candidate, reference_text=original)
    orig_acr = {a.rstrip("s") for a in re.findall(r"\b[A-Z]{2,}(?:[-/][A-Z0-9]+)?s?\b", norm_orig)}
    cand_acr = {a.rstrip("s") for a in re.findall(r"\b[A-Z]{2,}(?:[-/][A-Z0-9]+)?s?\b", norm_cand)}
    if not orig_acr:
        return 0.96
    retained = len(orig_acr & cand_acr) / len(orig_acr)
    invented = len(cand_acr - orig_acr)
    return _clamp01(0.98 * retained - 0.18 * invented)


def _author_intent_preservation(original: str, candidate: str) -> float:
    """Measure retention of intent/hypothetical framing, connectives, qualifiers, and authorial voice."""
    if original.strip() == candidate.strip():
        return 0.98
    norm_orig = normalize_for_validation(original)
    norm_cand = normalize_for_validation(candidate, reference_text=original)
    score = 0.98

    orig_intent = {m.group(0).lower() for m in _INTENT_MOD_CHECK_RE.finditer(norm_orig)}
    cand_intent = {m.group(0).lower() for m in _INTENT_MOD_CHECK_RE.finditer(norm_cand)}
    if orig_intent and not cand_intent:
        score -= 0.32

    orig_quals = {m.group(0).lower() for m in _SCOPE_QUANTIFIER_WORDS_RE.finditer(norm_orig)}
    cand_quals = {m.group(0).lower() for m in _SCOPE_QUANTIFIER_WORDS_RE.finditer(norm_cand)}
    dropped_quals = len(orig_quals - cand_quals)
    if dropped_quals:
        score -= min(0.24, dropped_quals * 0.10)

    # Voice preservation:
    # - Unprompted 1st-person injection ("The model" -> "We" / "Our model") is a hard veto (-0.16).
    # - Dropping explicit 1st-person subject agency ("We plan..." -> "The system...") is a hard veto (-0.16).
    # - Normalizing only a possessive determiner ("Our prototype" -> "The prototype", with no I/we agency)
    #   incurs a mild stylistic penalty (-0.03): cosmetic-only swaps still fail selection, while genuine
    #   validated clarity improvements (e.g. splitting a 36w sentence) are not falsely vetoed.
    orig_fp = bool(_FIRST_PERSON_RE.search(norm_orig))
    cand_fp = bool(_FIRST_PERSON_RE.search(norm_cand))
    orig_fp_subj = bool(_FIRST_PERSON_SUBJECT_RE.search(norm_orig))
    cand_fp_subj = bool(_FIRST_PERSON_SUBJECT_RE.search(norm_cand))
    orig_fp_poss = bool(_FIRST_PERSON_POSSESSIVE_RE.search(norm_orig))
    if not orig_fp and cand_fp:
        score -= 0.16
    elif orig_fp_subj and not cand_fp_subj:
        score -= 0.16
    elif not orig_fp_subj and orig_fp_poss and not cand_fp:
        score -= 0.03

    return _clamp01(score)


def _specificity_signal(text: str) -> float:
    """Concrete lexical specificity (ratio of concrete non-fluff nouns/terms/numbers vs filler)."""
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9._\-]*", text)
    if not words:
        return 0.5
    specific = sum(
        1
        for w in words
        if w.lower() not in _GENERIC_FLUFF_WORDS
        and (
            any(ch.isdigit() for ch in w)
            or (len(w) >= 2 and any(ch.isupper() for ch in w[1:]))
            or (len(w) >= 6 and w.lower() not in _EN_STOPWORDS)
        )
    )
    ratio = specific / len(words)
    # Healthy concrete technical prose sits ~0.24..0.52; generic fluff scores much lower
    return _clamp01((ratio - 0.12) / 0.36)


_SHORT_UNIT_SECTION_KEYWORDS = (
    "objective",
    "requirement",
    "checklist",
    "deliverable",
    "milestone",
    "scope",
)


def _is_short_structural_unit(block_type: str, section_title: str, sentence_count: int) -> bool:
    """Return True for bullets, captions, or concise single-sentence objectives/requirements."""
    if block_type in ("list_item", "caption", "table_cell"):
        return True
    sec_low = (section_title or "").lower()
    if sentence_count <= 1 and any(k in sec_low for k in _SHORT_UNIT_SECTION_KEYWORDS):
        return True
    return False


def evaluate_stylistic_quality(
    original: str,
    candidate: str,
    section_title: str,
    config: HumaniserConfig,
    profile: StyleProfile | None = None,
    *,
    block_type: str = "body",
    defer_embeddings: bool = False,
) -> StylisticQualityResult:
    """Score candidate on clarity, readability, coherence, grammar, conciseness, technical precision & author style.

    Applies block-type-aware expectations:
    - Single-sentence blocks, bullets, captions, and concise requirements never incur sentence-length CV penalties.
    - Rhythm variation requires >= 3 sentences in prose body paragraphs; otherwise treated as not applicable.
    - Sentence splitting is NEVER rewarded unless it eliminates a real clarity/readability defect without hurting coherence.
    """
    prof = profile or StyleProfile()
    orig_sents = split_sentences(original)
    sents = split_sentences(candidate)
    n_sents = max(len(sents), 1)
    cand_wc = max(word_count(candidate), 1)
    is_short_unit = _is_short_structural_unit(block_type, section_title, len(sents))
    rhythm_applicable = (len(sents) >= 3) and (not is_short_unit)

    repair_instructions: list[str] = []
    flagged_sentences: set[int] = set()
    total_issues = 0

    # 1. CLARITY (inflated words, passive filler, AI clichés, wordy phrases, heavy nominalisations, choppy fragment guard)
    inflated = find_introduced_inflated_words(original, candidate, config.language)
    passive_hits = _PASSIVE_FILLER_RE.findall(candidate)
    wordy_hits = _WORDY_PHRASES_RE.findall(candidate)
    nom_hits = _NOMINALIZATION_RE.findall(candidate)

    cliche_hits: list[tuple[int, str]] = []
    for s_idx, s in enumerate(sents):
        for pat in _AI_CLICHE_PATTERNS:
            m = pat.search(s)
            if m:
                cliche_hits.append((s_idx, m.group(0)))
                flagged_sentences.add(s_idx)

    # Detect choppy ultra-short stubs (<7 words) newly introduced by unnecessary sentence splitting
    orig_choppy = sum(1 for s in orig_sents if word_count(s) < 7)
    cand_choppy = sum(1 for s in sents if word_count(s) < 7) if len(sents) >= 2 else 0
    choppy_introduced = max(0, cand_choppy - orig_choppy)

    total_issues += (
        len(inflated) * 2
        + len(passive_hits)
        + len(cliche_hits)
        + len(wordy_hits)
        + len(nom_hits)
        + choppy_introduced
    )

    # Positive writing-quality signals (distinct from merely "no heuristic defects detected"!)
    passive_clauses = len(_PASSIVE_CLAUSE_RE.findall(candidate))
    active_voice_sig = _clamp01(1.0 - (passive_clauses / n_sents) * 0.45)
    lex_div_sig = _lexical_diversity_signal(candidate)
    cohesion_sig = _discourse_coherence_signal(
        sents, config, is_short_unit=is_short_unit, defer_embeddings=defer_embeddings
    )

    # Logical connective retention prevents silent removal of 'however/although/therefore/instead/because'
    orig_conns = {m.group(0).lower() for m in _LOGICAL_CONNECTIVE_RE.finditer(original)}
    cand_conns = {m.group(0).lower() for m in _LOGICAL_CONNECTIVE_RE.finditer(candidate)}
    conn_ret = (len(orig_conns & cand_conns) / len(orig_conns)) if orig_conns else 1.0
    # Ensure triage (`defer_embeddings=True`) and candidate scoring (`defer_embeddings=False`) use an identical
    # baseline when embeddings are disabled or unavailable, while avoiding false coherence penalties on disjoint NPs.
    cohesion_floor = cohesion_sig if (config.use_embeddings and not defer_embeddings and len(sents) >= 2) else max(cohesion_sig, 0.58)
    discourse_continuity = _clamp01(0.75 * cohesion_floor + 0.25 * conn_ret)

    # CLARITY: strictly driven by clarity defects, active directness, and density (NO shortening bonus!)
    avg_words_per_sent = cand_wc / n_sents
    density_penalty = max(0.0, (avg_words_per_sent - 27.0) * 0.012)
    clarity_df = _clamp01(
        1.0
        - 0.35 * len(inflated)
        - 0.18 * len(passive_hits)
        - 0.14 * len(cliche_hits)
        - 0.08 * len(wordy_hits)
        - 0.07 * len(nom_hits)
        - 0.10 * choppy_introduced
        - density_penalty
    )
    clarity = _clamp01(0.80 * clarity_df + 0.20 * active_voice_sig)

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
    if wordy_hits:
        repair_instructions.append(
            f"Tighten wordy phrasing ('{wordy_hits[0]}') into direct wording."
        )
    if nom_hits:
        repair_instructions.append(
            f"Replace indirect nominalisation ('{nom_hits[0]}') with a direct active verb and concrete subject."
        )

    # 2. READABILITY (Diagnostic only: FK grade centrality + run-on sentence detection >34 words)
    fk = flesch_kincaid_grade(candidate)
    fk_centrality = _clamp01(1.0 - max(0.0, abs(fk - 11.5) - 0.8) * 0.045)
    if 9.0 <= fk <= 15.5:
        fk_df = 1.0
    elif fk < 9.0:
        fk_df = _clamp01(1.0 - (9.0 - fk) * 0.06)
    else:
        fk_df = _clamp01(1.0 - (fk - 15.5) * 0.08)

    long_sent_threshold = 38 if is_short_unit else 34
    long_sents = [i for i, s in enumerate(sents) if word_count(s) > long_sent_threshold]
    total_issues += len(long_sents)
    for i in long_sents:
        flagged_sentences.add(i)
        repair_instructions.append(
            f"S{i + 1} is {word_count(sents[i])} words long; split or tighten it for readability."
        )
    readability_df = _clamp01(fk_df - 0.12 * len(long_sents))
    readability = _clamp01(0.70 * readability_df + 0.30 * fk_centrality)

    # 3. LOGICAL COHERENCE & DISCOURSE CONTINUITY (demotes surface opener diversity; rewards entity/connective flow)
    op_div = opener_diversity(sents) if len(sents) >= 2 else 1.0
    syntax_flags = detect_consecutive_syntax_repeats(
        candidate, max_consecutive=config.max_consecutive_same_syntax
    )
    bare_pronouns = [i for i, s in enumerate(sents) if _BARE_PRONOUN_OPENER_RE.match(s.strip())]
    total_issues += len(syntax_flags) * 2 + len(bare_pronouns)

    for sf in syntax_flags:
        for idx in sf.get("sentence_indices", []):
            flagged_sentences.add(idx)
        repair_instructions.append(sf["message"])
    for idx in bare_pronouns:
        flagged_sentences.add(idx)
        repair_instructions.append(
            f"S{idx + 1} begins with a bare demonstrative pronoun ('This/It ...'); name the concrete subject."
        )

    opener_monotony_pen = max(0.0, (0.55 - op_div) * 0.55) if len(sents) >= 3 else 0.0
    coherence_df = _clamp01(
        1.0
        - 0.42 * len(syntax_flags)
        - 0.28 * len(bare_pronouns)
        - 0.16 * choppy_introduced
        - opener_monotony_pen
    )
    # Also ensure discourse continuity incorporates bare-pronoun penalties smoothly without over-triggering on clean 3-sentence blocks
    if bare_pronouns:
        discourse_continuity = _clamp01(discourse_continuity - 0.12 * len(bare_pronouns))
    coherence = _clamp01(0.50 * discourse_continuity + 0.50 * coherence_df)

    # 4. CONTEXT-SENSITIVE GRAMMATICAL CORRECTNESS (V5.1 — real spaCy + 8 linguistic rule classes)
    gram_eval = evaluate_grammar(
        candidate,
        allow_contractions=config.allow_contractions,
        block_type=block_type,
    )
    grammar = gram_eval.score
    grammar_issues = gram_eval.issue_count
    total_issues += grammar_issues * 2
    for s_idx in gram_eval.flagged_sentences:
        flagged_sentences.add(s_idx)
    for instr in gram_eval.repair_instructions:
        if instr not in repair_instructions:
            repair_instructions.append(instr)
    grammar_df = _clamp01(1.0 - min(0.85, 0.28 * grammar_issues))

    # 5. CONCISENESS WITHOUT INFORMATION LOSS (symmetric neutral band; penalize unexplained deletion!)
    orig_wc = max(word_count(original), 1)
    word_change_ratio = (cand_wc - orig_wc) / orig_wc
    orig_fluff_count = (
        len(_PASSIVE_FILLER_RE.findall(original))
        + len(_WORDY_PHRASES_RE.findall(original))
        + len(_NOMINALIZATION_RE.findall(original))
        + sum(1 for s in orig_sents for p in _AI_CLICHE_PATTERNS if p.search(s))
    )
    cand_fluff_count = len(passive_hits) + len(wordy_hits) + len(nom_hits) + len(cliche_hits)
    fluff_removed = max(0, orig_fluff_count - cand_fluff_count)

    # Neither shorter nor slightly expanded explanations are inherently penalized/rewarded.
    # Unjustified heavy cutting (<-14% without removing explicit fluff phrases) incurs an info-loss penalty!
    if word_change_ratio > 0.12:
        drift_pen = (word_change_ratio - 0.12) * 1.4
    elif word_change_ratio < -0.14 and fluff_removed == 0:
        drift_pen = (-word_change_ratio - 0.14) * 1.5
    elif word_change_ratio < -0.26:
        drift_pen = (-word_change_ratio - 0.26) * 1.2
    else:
        drift_pen = 0.0

    triad_sents = [i for i, s in enumerate(sents) if _TRIAD_RE.search(s)]
    total_issues += len(triad_sents)
    for i in triad_sents:
        flagged_sentences.add(i)
        repair_instructions.append(
            f"Restructure the three-part parallel list ('X, Y, and Z') in S{i + 1} into more natural prose."
        )
    conciseness_df = _clamp01(
        1.0 - drift_pen - 0.14 * len(triad_sents) - 0.08 * len(wordy_hits) - 0.06 * len(nom_hits)
    )
    conciseness = _clamp01(0.78 * conciseness_df + 0.22 * lex_div_sig)

    # 6. TECHNICAL PRECISION, TERMINOLOGY CONSISTENCY & AUTHOR INTENT PRESERVATION (Source-anchored!)
    vague_hits = _VAGUE_NOUNS_RE.findall(candidate)
    total_issues += len(vague_hits)
    technical_precision, tech_df = _anchored_technical_precision(
        original, candidate, vague_hits=vague_hits, inflated=inflated
    )
    terminology_consistency = _terminology_consistency(original, candidate)
    author_intent_preservation = _author_intent_preservation(original, candidate)

    # 7. AUTHOR-APPROVED STYLE CONSISTENCY (rhythm N/A under NoProfile or <3 sentences)
    cv = length_cv(sents) if rhythm_applicable else 0.0
    if not rhythm_applicable:
        cv_score = 0.90
        if is_short_unit:
            mean_score = 0.90
        else:
            len_dist = abs(avg_words_per_sent - prof.mean_sentence_words) / max(prof.mean_sentence_words, 10.0)
            mean_score = _clamp01(1.0 - max(0.0, len_dist - 0.25) * 0.50)
        style_alignment = _clamp01(0.50 * cv_score + 0.50 * mean_score)
    else:
        target_cv = max(config.length_cv_min, prof.sentence_length_cv)
        cv_score = _clamp01(cv / max(target_cv, 0.25))
        len_dist = abs(avg_words_per_sent - prof.mean_sentence_words) / max(prof.mean_sentence_words, 10.0)
        mean_score = _clamp01(1.0 - len_dist * 0.65)
        style_alignment = _clamp01(0.55 * cv_score + 0.45 * mean_score)

        # Only flag truly monotonous multi-sentence paragraphs (>=4 sentences, very flat CV < 0.18)
        if len(sents) >= 4 and cv < 0.18 and prof.sample_count > 0:
            lengths = [word_count(s) for s in sents]
            closest_pair = min(
                range(len(lengths) - 1),
                key=lambda i: abs(lengths[i] - lengths[i + 1]),
            )
            flagged_sentences.add(closest_pair)
            flagged_sentences.add(closest_pair + 1)
            len_desc = ", ".join(f"S{idx + 1}={w}w" for idx, w in enumerate(lengths))
            repair_instructions.append(
                f"Sentence-length rhythm is very uniform across {len(sents)} sentences ({len_desc}; CV={cv:.2f}). "
                f"Tighten or merge a verbose sentence for natural flow without introducing choppy fragments."
            )

    issue_density = (total_issues * 100.0) / cand_wc

    # Explicitly separate "no detected defects" vs "positive prose quality evidence"
    defect_free_score = (
        0.22 * clarity_df
        + 0.12 * readability_df
        + 0.20 * coherence_df
        + 0.20 * grammar_df
        + 0.13 * conciseness_df
        + 0.13 * tech_df
    )
    positive_quality_score = (
        0.24 * active_voice_sig
        + 0.34 * discourse_continuity
        + 0.20 * lex_div_sig
        + 0.22 * terminology_consistency
    )

    # V5.1 Multi-Dimensional Editorial Quality Score (NO mechanical shortening bonus, NO AI-detector signals!)
    structural_defect_penalty = min(0.36, 0.08 * len(long_sents) + 0.14 * grammar_issues + 0.08 * choppy_introduced)
    has_custom_profile = bool(prof.sample_count > 0)
    if has_custom_profile:
        overall_score = _clamp01(
            0.20 * grammar
            + 0.20 * clarity
            + 0.17 * coherence
            + 0.13 * technical_precision
            + 0.10 * conciseness
            + 0.07 * terminology_consistency
            + 0.06 * author_intent_preservation
            + 0.07 * style_alignment
            - structural_defect_penalty
        )
    else:
        overall_score = _clamp01(
            0.22 * grammar
            + 0.22 * clarity
            + 0.18 * coherence
            + 0.14 * technical_precision
            + 0.10 * conciseness
            + 0.07 * terminology_consistency
            + 0.07 * author_intent_preservation
            - structural_defect_penalty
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
        technical_precision=technical_precision,
        defect_free_score=round(defect_free_score, 4),
        positive_quality_score=round(positive_quality_score, 4),
        calibration_status="provisional_uncalibrated",
        sentence_count=len(sents),
        rhythm_applicable=rhythm_applicable,
        bare_pronoun_count=len(bare_pronouns),
        choppy_fragment_count=cand_choppy,
        block_type=block_type,
        grammar_issue_count=grammar_issues,
        grammar_issues_detail=[iss.to_dict() for iss in gram_eval.issues],
        discourse_continuity=round(discourse_continuity, 4),
        terminology_consistency=round(terminology_consistency, 4),
        author_intent_preservation=round(author_intent_preservation, 4),
        word_change_ratio=round(word_change_ratio, 4),
        issue_density_per_100w=round(issue_density, 2),
        length_cv=cv,
        opener_diversity=op_div,
        fk_grade=fk,
        syntax_repeat_runs=len(syntax_flags),
        ai_cliche_count=len(cliche_hits),
        inflated_word_count=len(inflated),
        passive_filler_count=len(passive_hits),
        triad_count=len(triad_sents),
        flagged_sentences=sorted(flagged_sentences),
        repair_instructions=repair_instructions[:6],
        review_flags=review_flags,
    )


def _core_prose_score(q: StylisticQualityResult) -> float:
    """Substantive writing-quality core excluding rhythm/CV style_alignment."""
    return (
        0.24 * q.grammar
        + 0.24 * q.clarity
        + 0.20 * q.coherence
        + 0.16 * q.technical_precision
        + 0.10 * q.conciseness
        + 0.06 * q.terminology_consistency
    )


def evaluate_candidate_selection(
    orig_style: StylisticQualityResult,
    cand_style: StylisticQualityResult,
    *,
    min_margin: float = 0.03,
) -> tuple[bool, str]:
    """Return (accepted, reason) indicating whether candidate meaningfully improves on original/baseline."""
    # 1. Hard non-regression vetoes: never trade new grammar/precision/intent/defect regressions for style tweaks
    if cand_style.grammar_issue_count > orig_style.grammar_issue_count:
        return (
            False,
            f"grammar_regression ({cand_style.grammar_issue_count} > {orig_style.grammar_issue_count} issues)",
        )
    if cand_style.technical_precision < orig_style.technical_precision - 0.05:
        return (
            False,
            f"technical_precision_drop ({cand_style.technical_precision:.3f} < {orig_style.technical_precision - 0.05:.3f})",
        )
    if cand_style.author_intent_preservation < orig_style.author_intent_preservation - 0.04:
        return (
            False,
            f"author_intent_preservation_drop ({cand_style.author_intent_preservation:.3f} < {orig_style.author_intent_preservation - 0.04:.3f})",
        )
    if cand_style.defect_free_score < orig_style.defect_free_score - 0.015:
        return (
            False,
            f"defect_free_regression ({cand_style.defect_free_score:.3f} < {orig_style.defect_free_score - 0.015:.3f})",
        )
    # 2. Never reward sentence splitting that degrades discourse coherence (e.g. FinBotics p_0087, p_0120)
    if cand_style.coherence < orig_style.coherence - 0.025:
        return (
            False,
            f"coherence_regression ({cand_style.coherence:.3f} < {orig_style.coherence - 0.025:.3f})",
        )
    # 3. Never accept candidates that introduce new bare demonstrative pronoun openers ("It still supports...")
    if cand_style.bare_pronoun_count > orig_style.bare_pronoun_count:
        return (
            False,
            f"bare_pronoun_opener_introduced ({cand_style.bare_pronoun_count} > {orig_style.bare_pronoun_count})",
        )
    # 4. Never accept newly introduced choppy <7-word stubs on already clean prose
    if (
        cand_style.choppy_fragment_count > orig_style.choppy_fragment_count
        and orig_style.issue_density_per_100w <= 0.5
    ):
        return (
            False,
            f"choppy_fragment_introduced ({cand_style.choppy_fragment_count} > {orig_style.choppy_fragment_count})",
        )

    # 5. Verified grammatical correction path (V5.1): fixing real grammatical defects without regressions is recognized!
    fixed_grammar = cand_style.grammar_issue_count < orig_style.grammar_issue_count
    if fixed_grammar and cand_style.overall_score >= orig_style.overall_score + 0.015:
        return True, "verified_grammar_improvement"

    orig_core = _core_prose_score(orig_style)
    cand_core = _core_prose_score(cand_style)
    removed_defect = cand_style.issue_density_per_100w <= orig_style.issue_density_per_100w - 1.0

    # 6. Require genuine improvement in substantive clarity/grammar/coherence/conciseness/precision
    if not removed_defect and cand_core < orig_core + 0.012:
        return (
            False,
            f"insufficient_core_prose_gain (core={cand_core:.3f} vs {orig_core:.3f})",
        )

    headroom = max(0.0, 1.0 - orig_style.overall_score)
    effective_margin = min(min_margin, max(0.015, headroom * 0.25))
    if cand_style.overall_score >= orig_style.overall_score + effective_margin:
        return True, "quality_margin_met"
    if removed_defect and cand_style.overall_score >= orig_style.overall_score + 0.005:
        return True, "defect_removed_with_gain"
    return (
        False,
        f"below_quality_margin (Q={cand_style.overall_score:.3f} vs {orig_style.overall_score:.3f}, need +{effective_margin:.3f})",
    )


def candidate_beats_original(
    orig_style: StylisticQualityResult,
    cand_style: StylisticQualityResult,
    *,
    min_margin: float = 0.03,
) -> bool:
    """Return True ONLY when candidate meaningfully improves grammar, clarity, coherence, or precision."""
    accepted, _ = evaluate_candidate_selection(orig_style, cand_style, min_margin=min_margin)
    return accepted
