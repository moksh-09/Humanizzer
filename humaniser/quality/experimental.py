"""Separate Experimental AI-Text Signal Module (Amendment 3).

STRICT GOVERNANCE RULE:
- Outputs of this module are INFORMATIONAL ONLY.
- They are NEVER included in the writing optimisation objective (quality/matrix.py),
  NEVER used to select or rank candidates in engine/optimizer.py, and MUST NOT be
  treated as proof of human or AI authorship.
"""

from __future__ import annotations

import math
import re

from wordfreq import zipf_frequency

from humaniser.config import HumaniserConfig
from humaniser.segment.splitter import split_sentences
from humaniser.structure.models import ExperimentalSignalResult

EXPERIMENTAL_DISCLAIMER = (
    "Experimental statistical predictability signals are reported for informational inspection "
    "only. They have known false-positive and false-negative limitations on technical reports, "
    "are strictly excluded from the writing optimisation objective, and must not be treated "
    "as proof of authorship."
)


def measure_experimental_signals(
    text: str,
    config: HumaniserConfig,
) -> ExperimentalSignalResult:
    """Optionally compute lightweight local predictability statistics (disabled by default)."""
    if not config.enable_experimental_signals:
        return ExperimentalSignalResult(
            enabled=False,
            model_name="disabled",
            disclaimer=EXPERIMENTAL_DISCLAIMER,
        )

    sents = split_sentences(text)
    if not sents:
        return ExperimentalSignalResult(
            enabled=True,
            model_name="local_unigram_entropy_proxy",
            disclaimer=EXPERIMENTAL_DISCLAIMER,
        )

    # Lightweight local lexical predictability & cross-sentence variance (informational only)
    sent_entropies: list[float] = []
    for s in sents:
        words = [w.lower() for w in re.findall(r"[A-Za-z]{3,}", s)]
        if not words:
            continue
        surprisals = [
            (9.0 - max(1.5, min(zipf_frequency(w, config.language), 8.0))) * math.log2(10.0)
            for w in words
        ]
        sent_entropies.append(sum(surprisals) / len(surprisals))

    if not sent_entropies:
        return ExperimentalSignalResult(
            enabled=True,
            model_name="local_unigram_entropy_proxy",
            disclaimer=EXPERIMENTAL_DISCLAIMER,
        )

    mean_ent = sum(sent_entropies) / len(sent_entropies)
    var_ent = (
        sum((e - mean_ent) ** 2 for e in sent_entropies) / len(sent_entropies)
        if len(sent_entropies) > 1
        else 0.0
    )

    return ExperimentalSignalResult(
        enabled=True,
        ai_probability=None,  # Deliberately uncalibrated; never treated as authorship verdict
        predictability_score=round(mean_ent, 3),
        predictability_variance=round(var_ent, 3),
        model_name="local_unigram_entropy_proxy (informational only)",
        disclaimer=EXPERIMENTAL_DISCLAIMER,
    )
