"""Section 7 — Comprehensive Diagnostic Linguistic Analysis for V6.1.

Computes all 8 required diagnostic linguistic dimensions strictly for editorial visibility
and writing-problem diagnosis (NEVER as substitutes for factual preservation or editorial quality):
  1. Sentence-length distributions (lengths, mean, SD, CV, short/medium/long bands)
  2. Lexical diversity (MATTR-50, root TTR, content-word ratio)
  3. Syntactic diversity (POS trigram entropy, dependency-relation entropy)
  4. Vocabulary complexity (mean word length, polysyllabic ratio, inflated-word count)
  5. Sentence-opening repetition (opener diversity, repeated opening bigrams, opening POS entropy)
  6. Clause distribution (independent, subordinate, relative, participial, clauses/sentence)
  7. Paragraph rhythm (adjacent word-count deltas, flat-rhythm indicator, rhythm pattern)
  8. Discourse coherence (adjacent lexical/entity overlap, explicit transition rate, bare demonstratives)

Optionally attaches local MLX neural perplexity & opening-surprisal diagnostics when an
already-loaded LocalMLXProvider is supplied (explicitly labelled `diagnostic_only=True`).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from humaniser.linguistic.multilevel import (
    _DISCOURSE_TRANSITION_RE,
    _EN_STOPWORDS,
    _INFLATED_LEXICAL_RE,
    compute_diagnostic_predictability,
)
from humaniser.segment.splitter import split_sentences, word_count
from humaniser.semantic.decomposer import _load_spacy
from humaniser.stages.s3_varied_openers import opener_diversity
from humaniser.stages.s4_length_variation import length_cv

_WORD_ALPHA_RE = re.compile(r"[A-Za-z]+")
_VOWEL_GROUP_RE = re.compile(r"[aeiouy]+", re.IGNORECASE)


def _shannon_entropy(counts: Counter) -> float:
    total = sum(counts.values())
    if total <= 1:
        return 0.0
    ent = 0.0
    for c in counts.values():
        p = c / total
        ent -= p * math.log2(p)
    return ent


def _syllable_estimate(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if len(w) <= 3:
        return 1
    w = re.sub(r"e$", "", w)
    groups = _VOWEL_GROUP_RE.findall(w)
    return max(1, len(groups))


def _mattr(tokens: list[str], window: int = 50) -> float:
    if not tokens:
        return 0.0
    if len(tokens) <= window:
        return len(set(tokens)) / len(tokens)
    vals = [len(set(tokens[i : i + window])) / window for i in range(len(tokens) - window + 1)]
    return sum(vals) / len(vals)


@dataclass
class LinguisticDiagnosticsReport:
    """Structured 8-dimension linguistic diagnostic profile for a paragraph or document."""

    sentence_length_distribution: dict[str, Any]
    lexical_diversity: dict[str, Any]
    syntactic_diversity: dict[str, Any]
    vocabulary_complexity: dict[str, Any]
    sentence_opening_repetition: dict[str, Any]
    clause_distribution: dict[str, Any]
    paragraph_rhythm: dict[str, Any]
    discourse_coherence: dict[str, Any]
    diagnostic_perplexity: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "diagnostic_only_notice": (
                "Diagnostic linguistic metrics identify structural writing patterns; "
                "factual fidelity, grammar, clarity, and coherence remain authoritative."
            ),
            "sentence_length_distribution": self.sentence_length_distribution,
            "lexical_diversity": self.lexical_diversity,
            "syntactic_diversity": self.syntactic_diversity,
            "vocabulary_complexity": self.vocabulary_complexity,
            "sentence_opening_repetition": self.sentence_opening_repetition,
            "clause_distribution": self.clause_distribution,
            "paragraph_rhythm": self.paragraph_rhythm,
            "discourse_coherence": self.discourse_coherence,
            "diagnostic_perplexity": self.diagnostic_perplexity,
        }


def compute_linguistic_diagnostics(
    text: str,
    *,
    mlx_scorer: Any | None = None,
) -> LinguisticDiagnosticsReport:
    """Compute all 8 diagnostic linguistic metrics (plus optional local neural perplexity)."""
    sents = split_sentences(text)
    sent_lens = [word_count(s) for s in sents]
    n_sents = len(sents)

    # 1. Sentence-length distribution
    mean_len = sum(sent_lens) / n_sents if n_sents else 0.0
    sd_len = (
        math.sqrt(sum((x - mean_len) ** 2 for x in sent_lens) / n_sents)
        if n_sents >= 2
        else 0.0
    )
    cv = length_cv(sents) if n_sents >= 3 else (sd_len / mean_len if (n_sents == 2 and mean_len > 0) else 0.0)
    short_n = sum(1 for x in sent_lens if x <= 12)
    med_n = sum(1 for x in sent_lens if 13 <= x <= 25)
    long_n = sum(1 for x in sent_lens if x >= 26)
    sl_dist = {
        "sentence_count": n_sents,
        "lengths": sent_lens,
        "mean": round(mean_len, 2),
        "sd": round(sd_len, 2),
        "cv": round(cv, 3),
        "min": min(sent_lens) if sent_lens else 0,
        "max": max(sent_lens) if sent_lens else 0,
        "short_pct": round(short_n / max(n_sents, 1) * 100.0, 1),
        "medium_pct": round(med_n / max(n_sents, 1) * 100.0, 1),
        "long_pct": round(long_n / max(n_sents, 1) * 100.0, 1),
    }

    # 2. Lexical diversity
    alpha_words = [w.lower() for w in _WORD_ALPHA_RE.findall(text)]
    n_tok = len(alpha_words)
    content_words = [w for w in alpha_words if w not in _EN_STOPWORDS and len(w) > 2]
    mattr_50 = _mattr(alpha_words, 50)
    root_ttr = len(set(alpha_words)) / math.sqrt(max(n_tok, 1)) if n_tok else 0.0
    lex_div = {
        "total_words": n_tok,
        "unique_words": len(set(alpha_words)),
        "mattr_50": round(mattr_50, 3),
        "root_ttr": round(root_ttr, 3),
        "content_word_ratio": round(len(content_words) / max(n_tok, 1), 3),
    }

    # 3, 5, 6. Syntactic diversity, opening POS entropy & clause distribution via spaCy
    nlp = _load_spacy()
    pos_trigrams: Counter[tuple[str, str, str]] = Counter()
    dep_counts: Counter[str] = Counter()
    opening_pos: Counter[str] = Counter()
    clause_counts: Counter[str] = Counter()
    bare_demo_count = 0

    for s in sents:
        doc = nlp(s)
        pos_seq = [t.pos_ for t in doc if not t.is_space and not t.is_punct]
        for i in range(len(pos_seq) - 2):
            pos_trigrams[(pos_seq[i], pos_seq[i + 1], pos_seq[i + 2])] += 1
        if pos_seq:
            opening_pos[pos_seq[0]] += 1
        for t in doc:
            if t.is_space or t.is_punct:
                continue
            dep_counts[t.dep_] += 1
            if t.dep_ == "ROOT":
                clause_counts["independent"] += 1
            elif t.dep_ in ("advcl", "ccomp", "xcomp", "csubj"):
                clause_counts["subordinate"] += 1
            elif t.dep_ == "relcl":
                clause_counts["relative"] += 1
            elif t.dep_ == "acl":
                clause_counts["participial"] += 1
            if (
                t.i == 0
                and t.lower_ in ("this", "that", "these", "those", "it")
                and t.dep_ in ("nsubj", "nsubjpass")
            ):
                bare_demo_count += 1

    total_clauses = sum(clause_counts.values())
    syn_div = {
        "pos_trigram_entropy": round(_shannon_entropy(pos_trigrams), 3),
        "unique_pos_trigrams": len(pos_trigrams),
        "dep_relation_entropy": round(_shannon_entropy(dep_counts), 3),
    }

    # 4. Vocabulary complexity
    avg_wlen = sum(len(w) for w in alpha_words) / max(n_tok, 1)
    polysyl = sum(1 for w in alpha_words if _syllable_estimate(w) >= 3)
    inflated = [m.group(0).lower() for m in _INFLATED_LEXICAL_RE.finditer(text)]
    vocab_comp = {
        "mean_word_length": round(avg_wlen, 2),
        "polysyllabic_ratio": round(polysyl / max(n_tok, 1), 3),
        "inflated_cliche_count": len(inflated),
        "inflated_terms": sorted(set(inflated))[:8],
    }

    # 5. Sentence-opening repetition
    opener_bigrams: Counter[str] = Counter()
    first_words: list[str] = []
    for s in sents:
        ws = _WORD_ALPHA_RE.findall(s.lower())
        if ws:
            first_words.append(ws[0])
            opener_bigrams[" ".join(ws[:2])] += 1
    rep_openers = {k: v for k, v in opener_bigrams.items() if v >= 2}
    adj_same_first = sum(1 for i in range(len(first_words) - 1) if first_words[i] == first_words[i + 1])
    op_rep = {
        "opener_diversity": round(opener_diversity(sents) if sents else 1.0, 3),
        "opening_pos_entropy": round(_shannon_entropy(opening_pos), 3),
        "repeated_opening_bigrams": rep_openers,
        "adjacent_identical_first_word": adj_same_first,
    }

    # 6. Clause distribution
    clause_dist = {
        "independent": clause_counts["independent"],
        "subordinate": clause_counts["subordinate"],
        "relative": clause_counts["relative"],
        "participial": clause_counts["participial"],
        "total_clauses": total_clauses,
        "clauses_per_sentence": round(total_clauses / max(n_sents, 1), 2),
    }

    # 7. Paragraph rhythm
    adj_deltas = [abs(sent_lens[i + 1] - sent_lens[i]) for i in range(n_sents - 1)]
    mean_adj_delta = sum(adj_deltas) / len(adj_deltas) if adj_deltas else 0.0
    rhythm_tags = ["S" if x <= 12 else ("M" if x <= 25 else "L") for x in sent_lens]
    flat_rhythm = bool(n_sents >= 3 and cv < 0.19 and mean_len >= 12.0)
    para_rhythm = {
        "rhythm_pattern": "-".join(rhythm_tags) if rhythm_tags else "none",
        "adjacent_length_deltas": adj_deltas,
        "mean_adjacent_delta": round(mean_adj_delta, 2),
        "flat_rhythm": flat_rhythm,
    }

    # 8. Discourse coherence
    overlaps: list[float] = []
    transitions = 0
    for i in range(n_sents - 1):
        w1 = {w for w in _WORD_ALPHA_RE.findall(sents[i].lower()) if w not in _EN_STOPWORDS and len(w) > 2}
        w2 = {w for w in _WORD_ALPHA_RE.findall(sents[i + 1].lower()) if w not in _EN_STOPWORDS and len(w) > 2}
        ov = len(w1 & w2) / max(min(len(w1), len(w2)), 1) if (w1 and w2) else 0.0
        overlaps.append(ov)
        if _DISCOURSE_TRANSITION_RE.match(sents[i + 1].strip()):
            transitions += 1
    disc_coh = {
        "mean_adjacent_lexical_overlap": round(sum(overlaps) / len(overlaps), 3) if overlaps else 1.0,
        "explicit_transition_count": transitions,
        "explicit_transition_ratio": round(transitions / max(n_sents - 1, 1), 3) if n_sents >= 2 else 0.0,
        "bare_demonstrative_openers": bare_demo_count,
    }

    # Diagnostic perplexity (local neural MLX forward pass if available, else lexical predictability proxy)
    ppl_info: dict[str, Any] = {
        "diagnostic_only": True,
        "lexical_predictability_proxy": round(compute_diagnostic_predictability(text), 4),
    }
    if mlx_scorer is not None and hasattr(mlx_scorer, "score_text_perplexity"):
        neural = mlx_scorer.score_text_perplexity(text)
        if neural.get("available"):
            ppl_info["neural_mlx"] = neural

    return LinguisticDiagnosticsReport(
        sentence_length_distribution=sl_dist,
        lexical_diversity=lex_div,
        syntactic_diversity=syn_div,
        vocabulary_complexity=vocab_comp,
        sentence_opening_repetition=op_rep,
        clause_distribution=clause_dist,
        paragraph_rhythm=para_rhythm,
        discourse_coherence=disc_coh,
        diagnostic_perplexity=ppl_info,
    )
