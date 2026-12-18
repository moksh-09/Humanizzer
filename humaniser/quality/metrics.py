"""Quality metrics, simplicity checks, embedding semantic similarity, and human-in-the-loop review flags."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

import nltk
import numpy as np
from wordfreq import zipf_frequency

from humaniser.config import HumaniserConfig
from humaniser.segment.splitter import split_sentences, word_count
from humaniser.stages.s1_hedging import hedge_density
from humaniser.stages.s3_varied_openers import opener_diversity
from humaniser.stages.s4_length_variation import adjacent_similar_ratio, length_cv

# Inflated thesaurus / automated text-spinner vocabulary to REJECT when newly introduced
INFLATED_THESAURUS_WORDS: set[str] = {
    "extricate", "extricates", "extricated", "extricating",
    "ascertain", "ascertains", "ascertained", "ascertaining",
    "ameliorate", "ameliorates", "ameliorated", "ameliorating",
    "alacrity", "delve", "delves", "delved", "delving",
    "tapestry", "pivotal", "underscore", "underscores", "underscored", "underscoring",
    "elucidate", "elucidates", "elucidated", "elucidating",
    "corroborate", "corroborates", "corroborated", "corroborating",
    "substantiate", "substantiates", "substantiated",
    "obfuscate", "obfuscates", "obfuscated", "obfuscating",
    "utilize", "utilizes", "utilized", "utilizing", "utilization",
    "leverage", "leverages", "leveraged", "leveraging",
    "myriad", "plethora", "multifaceted", "salient", "efficacious",
    "perspicuous", "ubiquitous", "paramount", "burgeoning", "labyrinthine",
    "dichotomy", "compendium", "apparatus", "erstwhile", "heretofore",
    "ratiocination", "engender", "engenders", "engendered",
    "obviate", "obviates", "obviated", "circumscribe", "circumscribes",
    "expound", "expounds", "delineate", "delineates", "delineated",
    "scrutinize", "scrutinizes", "scrutinized", "evince", "evinces", "evinced",
    "salutary", "pellucid", "diminutive", "concomitant", "reiterative",
    "unbeknownst", "aforementioned", "herein", "therein", "whereby",
}

_PASSIVE_FILLER_RE = re.compile(
    r"\b(?:is|are|was|were|be|been)\s+(?:utilized|employed|designed|intended|observed|seen)\s+(?:to|that|for)\b"
    r"|\bit\s+(?:can|may|should)\s+be\s+(?:seen|noted|observed)\s+that\b",
    re.IGNORECASE,
)

# Flag ONLY rhetorical AI buzzword triads (e.g. "seamless, robust, and scalable"),
# NEVER legitimate technical enumerations like "bills, shop receipts, and GST invoices" or "CSV, Excel, and XML"!
_BUZZWORD = (
    r"(?:seamless|robust|scalable|innovative|efficient|effective|comprehensive|dynamic|"
    r"streamlined|actionable|holistic|transformative|pivotal|transparent|reliable|"
    r"efficiency|reliability|scalability|flexibility|usability|sustainability|productivity|innovation)"
)
_TRIAD_RE = re.compile(
    rf"\b{_BUZZWORD}\s*,\s*{_BUZZWORD}\s*,\s*and\s+{_BUZZWORD}\b",
    re.IGNORECASE,
)

_VOWEL_GROUP_RE = re.compile(r"[aeiouy]+", re.IGNORECASE)


@lru_cache(maxsize=2)
def _load_embedding_model(model_name: str):
    """Lazily load and cache the sentence-transformers embedding model (local cache first to avoid Hub network latency)."""
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name)


def is_embedding_model_loaded() -> bool:
    """Return True if a sentence-transformers embedding model has been loaded in this process."""
    return _load_embedding_model.cache_info().currsize > 0


@lru_cache(maxsize=2048)
def encode_text_cached(model_name: str, text: str) -> tuple[float, ...]:
    """Encode and cache a normalized dense embedding vector for reuse across validators and coherence checks."""
    model = _load_embedding_model(model_name)
    vec = model.encode([text], normalize_embeddings=True, show_progress_bar=False)[0]
    return tuple(float(x) for x in vec)


def _count_syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w or len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    return max(1, len(_VOWEL_GROUP_RE.findall(w)))


def flesch_kincaid_grade(text: str) -> float:
    """Compute Flesch-Kincaid readability grade level."""
    sents = split_sentences(text)
    words = re.findall(r"[A-Za-z]+", text)
    if not sents or not words:
        return 0.0
    syllables = sum(_count_syllables(w) for w in words)
    grade = 0.39 * (len(words) / len(sents)) + 11.8 * (syllables / len(words)) - 15.59
    return round(max(0.0, grade), 2)


def find_introduced_inflated_words(original: str, humanised: str, lang: str = "en") -> list[str]:
    """Return inflated thesaurus/spinner words introduced in `humanised` that were not in `original`."""
    orig_words = {w.lower() for w in re.findall(r"[A-Za-z]+", original)}
    hum_words = re.findall(r"[A-Za-z]+", humanised)

    flagged: list[str] = []
    seen: set[str] = set()
    for w in hum_words:
        low = w.lower()
        if low in orig_words or low in seen:
            continue
        if low in INFLATED_THESAURUS_WORDS:
            flagged.append(low)
            seen.add(low)
            continue
        # Catch newly invented archaic/ultra-rare lowercase English prose words (Zipf < 2.2)
        if w.islower() and len(w) >= 8:
            z = zipf_frequency(low, lang)
            if 0.0 < z < 2.2:
                flagged.append(low)
                seen.add(low)
    return flagged


def _sentence_syntax_signature(sentence: str) -> tuple[str, str]:
    """Return (lexical_starter_class, pos_trigram_signature) for syntax repetition checks."""
    tokens = re.findall(r"[A-Za-z0-9]+", sentence)
    if not tokens:
        return "", ""

    low = [t.lower() for t in tokens]
    # Explicit lexical starter family (catches "The system...", "The module...", "This...")
    if len(low) >= 2 and low[0] == "the":
        starter = f"the {low[1]}"
    elif low[0] in ("this", "these", "that", "those", "it", "they"):
        starter = low[0]
    else:
        starter = " ".join(low[:2])

    try:
        tagged = nltk.pos_tag(tokens[:4])
        # Coarsen POS tags (e.g. VBZ/VBP/VBD -> VB, NNS/NNP -> NN) so structural clones match
        coarse = []
        for _, tag in tagged[:3]:
            if tag.startswith("NN"):
                coarse.append("NN")
            elif tag.startswith("VB"):
                coarse.append("VB")
            elif tag.startswith("JJ"):
                coarse.append("JJ")
            elif tag.startswith("RB"):
                coarse.append("RB")
            else:
                coarse.append(tag)
        pos_sig = "-".join(coarse)
    except Exception:
        pos_sig = starter

    return starter, pos_sig


def detect_consecutive_syntax_repeats(
    text: str,
    max_consecutive: int = 2,
) -> list[dict[str, Any]]:
    """Flag consecutive sentences sharing identical starter patterns or opening syntax structures."""
    sents = split_sentences(text)
    if len(sents) < 2:
        return []

    sigs = [_sentence_syntax_signature(s) for s in sents]
    flags: list[dict[str, Any]] = []

    # 1. Exact lexical starter repeats on >= 2 consecutive sentences (e.g. "The system...", "The system..." or "This...", "This...")
    i = 0
    while i < len(sigs):
        j = i + 1
        while j < len(sigs) and sigs[j][0] and sigs[j][0] == sigs[i][0]:
            j += 1
        run_len = j - i
        if run_len >= max_consecutive:
            flags.append(
                {
                    "kind": "consecutive_starter_repeat",
                    "severity": "review",
                    "sentence_indices": list(range(i, j)),
                    "pattern": sigs[i][0],
                    "message": (
                        f"Sentences {i + 1}–{j} start identically ('{sigs[i][0]}...'). "
                        "Consider combining or varying the opening."
                    ),
                }
            )
        i = j

    # 2. Identical POS opening syntax on >= 3 consecutive sentences (e.g. "The system extracts...", "The parser maps...", "The service writes...")
    covered = {idx for f in flags for idx in f["sentence_indices"]}
    i = 0
    while i < len(sigs):
        j = i + 1
        while j < len(sigs) and sigs[j][1] and sigs[j][1] == sigs[i][1]:
            j += 1
        run_len = j - i
        if run_len >= max(3, max_consecutive + 1):
            run_indices = list(range(i, j))
            if not set(run_indices).issubset(covered):
                flags.append(
                    {
                        "kind": "consecutive_syntax_repeat",
                        "severity": "review",
                        "sentence_indices": run_indices,
                        "pattern": sigs[i][1],
                        "message": (
                            f"Sentences {i + 1}–{j} share identical opening syntax ({sigs[i][1]}). "
                            "Vary clause order or merge related points."
                        ),
                    }
                )
        i = j

    return flags


def analyze_review_flags(
    original: str,
    humanised: str,
    section_title: str,
    config: HumaniserConfig,
) -> list[dict[str, Any]]:
    """Collect all human-in-the-loop review flags for the HTML scorecard."""
    flags: list[dict[str, Any]] = []

    # 1. Consecutive identical syntax structures
    flags.extend(
        detect_consecutive_syntax_repeats(humanised, max_consecutive=config.max_consecutive_same_syntax)
    )

    # 2. Inflated thesaurus / spinner words
    inflated = find_introduced_inflated_words(original, humanised, config.language)
    if inflated:
        flags.append(
            {
                "kind": "inflated_thesaurus",
                "severity": "warn",
                "sentence_indices": [],
                "pattern": ", ".join(inflated),
                "message": f"Introduced inflated/spinner word(s): {', '.join(inflated)}. Replace with plain terms.",
            }
        )

    # 3. Passive-voice filler
    passive_hits = _PASSIVE_FILLER_RE.findall(humanised)
    if passive_hits:
        flags.append(
            {
                "kind": "passive_filler",
                "severity": "review",
                "sentence_indices": [],
                "pattern": passive_hits[0],
                "message": f"Passive-voice filler detected ('{passive_hits[0]}'). Prefer active voice.",
            }
        )

    # 4. Three-part parallel lists ("X, Y, and Z")
    sents = split_sentences(humanised)
    triad_indices = [idx for idx, s in enumerate(sents) if _TRIAD_RE.search(s)]
    if triad_indices:
        flags.append(
            {
                "kind": "three_part_list",
                "severity": "review",
                "sentence_indices": triad_indices,
                "pattern": "X, Y, and Z",
                "message": (
                    f"Sentence(s) {', '.join(str(i + 1) for i in triad_indices)} contain a three-part "
                    "parallel list ('X, Y, and Z')."
                ),
            }
        )

    # 5. Unwanted hedging in factual technical sections
    if not config.section_allows_hedging(section_title):
        hd = hedge_density(sents)
        if hd > 0.0:
            flags.append(
                {
                    "kind": "unexpected_hedging",
                    "severity": "review",
                    "sentence_indices": [],
                    "pattern": f"{hd * 100:.0f}%",
                    "message": (
                        f"Hedging detected ({hd * 100:.0f}%) inside factual section "
                        f"'{section_title or 'Body'}'. Verify claims remain concrete."
                    ),
                }
            )

    return flags


def semantic_similarity(
    original: str,
    humanised: str,
    config: HumaniserConfig,
) -> tuple[float, str]:
    """Compute semantic similarity using sentence-transformers embeddings (with TF-IDF fallback)."""
    if not original.strip() or not humanised.strip():
        return 0.0, "empty"

    if config.use_embeddings:
        try:
            e1 = np.asarray(encode_text_cached(config.embedding_model_name, original), dtype=np.float32)
            e2 = np.asarray(encode_text_cached(config.embedding_model_name, humanised), dtype=np.float32)
            sim = float(np.dot(e1, e2))
            return round(min(1.0, max(0.0, sim)), 3), "embeddings"
        except Exception:
            pass

    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        mat = vec.fit_transform([original.lower(), humanised.lower()])
        sim = float(cosine_similarity(mat[0:1], mat[1:2])[0, 0])
        return round(min(1.0, max(0.0, sim)), 3), "tfidf_fallback"
    except Exception:
        return 0.5, "fallback"


def compute_paragraph_metrics(text: str, config: HumaniserConfig) -> dict[str, float]:
    """Compute tracked clarity, rhythm, and syntactic diversity metrics (no rarity optimization)."""
    sents = split_sentences(text)
    syntax_flags = detect_consecutive_syntax_repeats(
        text, max_consecutive=config.max_consecutive_same_syntax
    )
    return {
        "sentence_count": float(len(sents)),
        "word_count": float(word_count(text)),
        "hedge_density": round(hedge_density(sents), 3),
        "opener_diversity": round(opener_diversity(sents), 3),
        "length_cv": round(length_cv(sents), 3),
        "adjacent_similar_ratio": round(
            adjacent_similar_ratio(sents, config.adjacent_word_diff_min), 3
        ),
        "syntax_repeat_flags": float(len(syntax_flags)),
        "fk_grade": flesch_kincaid_grade(text),
    }


def evaluate_quality_gates(
    original: str,
    humanised: str,
    missing_tokens: list[str],
    section_title: str,
    config: HumaniserConfig,
) -> tuple[bool, list[str], dict[str, float], dict[str, float], list[dict[str, Any]]]:
    """Enforce simplicity, protected tech tokens, semantic preservation, and review flags."""
    before = compute_paragraph_metrics(original, config)
    after = compute_paragraph_metrics(humanised, config)

    sim, sim_method = semantic_similarity(original, humanised, config)
    after["semantic_similarity"] = sim
    after["used_embeddings"] = 1.0 if sim_method == "embeddings" else 0.0

    inflated = find_introduced_inflated_words(original, humanised, config.language)
    after["inflated_words_count"] = float(len(inflated))

    drift = (
        abs(after["word_count"] - before["word_count"]) / before["word_count"]
        if before["word_count"] > 0
        else 0.0
    )
    after["length_drift_pct"] = round(drift * 100.0, 2)

    review_flags = analyze_review_flags(original, humanised, section_title, config)
    warnings: list[str] = []
    hard_fail = False

    # Hard Gate 1: 100% protected tokens intact (citations, numbers, libraries, schema keys)
    if missing_tokens:
        hard_fail = True
        warnings.append(f"HARD_FAIL: missing protected tokens {missing_tokens}")

    # Hard Gate 2: Simplicity — reject inflated thesaurus / spinner words
    if len(inflated) > config.max_inflated_words:
        hard_fail = True
        warnings.append(
            f"SIMPLICITY_FAIL: introduced inflated thesaurus word(s): {', '.join(inflated)}"
        )

    # Hard Gate 3: Semantic preservation via embeddings
    if sim < config.min_semantic_similarity:
        hard_fail = True
        warnings.append(
            f"SEMANTIC_FAIL: similarity {sim:.2f} ({sim_method}) < {config.min_semantic_similarity:.2f}"
        )

    # Soft Gate 4: Section-aware hedging cap (0–10% in Discussion/Limitations; 0% elsewhere)
    if not config.section_allows_hedging(section_title) and after["hedge_density"] > 0.0:
        warnings.append(
            f"hedging {after['hedge_density'] * 100:.0f}% in factual section '{section_title}'"
        )
    elif config.section_allows_hedging(section_title) and after["hedge_density"] > max(
        config.hedge_density_max, 0.20
    ):
        warnings.append(
            f"hedge_density {after['hedge_density'] * 100:.0f}% exceeds 0–10% target"
        )

    # Soft Gate 5: Length drift
    if drift > config.max_length_drift:
        warnings.append(
            f"length_drift {drift * 100:.1f}% > {config.max_length_drift * 100:.0f}%"
        )

    # Soft Gate 6: Consecutive syntax repeats (flagged for human review)
    if after["syntax_repeat_flags"] > 0:
        warnings.append(
            f"consecutive_syntax_repeats: {int(after['syntax_repeat_flags'])} run(s) flagged for review"
        )

    passed = (not hard_fail) and (len(warnings) == 0)
    return passed, warnings, before, after, review_flags
