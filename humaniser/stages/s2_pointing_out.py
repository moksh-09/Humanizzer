"""Stage 2 (v2): Pointing-out framing — disabled on short paragraphs (< 5 sentences)."""

from __future__ import annotations

import random
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from humaniser.config import HumaniserConfig
from humaniser.llm.provider import LLMProvider
from humaniser.segment.splitter import join_sentences, split_sentences, word_count
from humaniser.stages.common import (
    StageResult,
    capitalize_initial,
    ensure_terminal_punctuation,
    lowercase_initial_if_safe,
    placeholders_preserved,
)

# Restrained, non-repetitive observation cues (used ONLY on long paragraphs >= 5 sentences)
POINTING_OUT_FAMILIES: list[tuple[str, list[str]]] = [
    ("notable_detail", ["One practical detail here is that", "A notable detail here is that"]),
    ("closer_inspection", ["On closer inspection,", "Looking at the underlying behavior,"]),
    ("key_point", ["In practice, this means that", "The practical consequence is that"]),
]

POINTING_OUT_DETECT_RE = re.compile(
    r"\b("
    r"worth\s+noting|stands?\s+out|points?\s+toward|closer\s+look|"
    r"closer\s+inspection|looking\s+more\s+closely|of\s+particular\s+interest|"
    r"especially\s+notable|particularly\s+notable|becomes?\s+apparent|"
    r"central\s+observation|one\s+practical\s+detail|notable\s+detail|"
    r"practical\s+consequence|in\s+practice,\s+this\s+means"
    r")\b",
    re.IGNORECASE,
)


def count_pointing_out(sentences: list[str]) -> int:
    """Count sentences using pointing-out / observational framing."""
    return sum(1 for s in sentences if POINTING_OUT_DETECT_RE.search(s))


def _rank_central_sentences(sentences: list[str]) -> list[int]:
    if len(sentences) <= 1:
        return list(range(len(sentences)))
    try:
        vec = TfidfVectorizer(stop_words="english")
        mat = vec.fit_transform(sentences)
        centroid = mat.mean(axis=0)
        sims = cosine_similarity(mat, centroid.A).ravel()
        return sorted(range(len(sentences)), key=lambda i: float(sims[i]), reverse=True)
    except Exception:
        return sorted(range(len(sentences)), key=lambda i: word_count(sentences[i]), reverse=True)


def run_pointing_out_stage(
    text: str,
    config: HumaniserConfig,
    llm: LLMProvider,
    rng: random.Random,
    recent_families: list[str],
) -> StageResult:
    """Stage 2: Disabled on short paragraphs (< pointing_out_min_sentences) to prevent templated filler."""
    sentences = split_sentences(text)
    if not sentences:
        return StageResult(stage_name="s2_pointing_out", text=text)

    existing = count_pointing_out(sentences)
    if len(sentences) < config.pointing_out_min_sentences:
        return StageResult(
            stage_name="s2_pointing_out",
            text=text,
            changes=[
                f"disabled on short paragraph ({len(sentences)} sentences < {config.pointing_out_min_sentences})"
            ],
            metrics={"pointing_out_count": float(existing)},
        )

    if existing >= config.pointing_out_max_per_para or config.pointing_out_max_per_para <= 0:
        return StageResult(
            stage_name="s2_pointing_out",
            text=text,
            metrics={"pointing_out_count": float(existing)},
        )

    ranked = _rank_central_sentences(sentences)
    eligible = [
        i
        for i in ranked
        if not POINTING_OUT_DETECT_RE.search(sentences[i]) and word_count(sentences[i]) >= 8
    ]
    if not eligible:
        return StageResult(
            stage_name="s2_pointing_out",
            text=text,
            metrics={"pointing_out_count": float(existing)},
        )

    idx = eligible[0]
    available_families = [f for f in POINTING_OUT_FAMILIES if f[0] not in recent_families[-2:]]
    fam_id, phrases = rng.choice(available_families or POINTING_OUT_FAMILIES)
    frame = rng.choice(phrases)

    orig = sentences[idx]
    rewritten = ensure_terminal_punctuation(
        capitalize_initial(f"{frame} {lowercase_initial_if_safe(orig)}")
    )
    changes: list[str] = []
    if rewritten != orig and placeholders_preserved(orig, rewritten):
        sentences[idx] = rewritten
        recent_families.append(fam_id)
        changes.append(f"s{idx + 1}: framed via '{fam_id}'")

    final_text = join_sentences(sentences)
    return StageResult(
        stage_name="s2_pointing_out",
        text=final_text,
        changes=changes,
        metrics={"pointing_out_count": float(count_pointing_out(sentences))},
    )
