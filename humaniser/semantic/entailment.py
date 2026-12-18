"""Local Natural Language Inference (NLI) cross-encoder wrapper for bidirectional entailment (Phase 6)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from functools import lru_cache

from nltk.corpus import stopwords

from humaniser.config import HumaniserConfig

_EN_STOPWORDS = set(stopwords.words("english"))


@dataclass
class NLIScore:
    """Softmax probabilities for a single (premise, hypothesis) pair."""

    entailment: float
    contradiction: float
    neutral: float
    method: str = "nli"

    @property
    def label(self) -> str:
        if self.contradiction >= self.entailment and self.contradiction >= self.neutral:
            return "contradiction"
        if self.entailment >= self.neutral:
            return "entailment"
        return "neutral"


@lru_cache(maxsize=2)
def _load_nli_model(model_name: str):
    """Lazily load DeBERTa NLI cross-encoder (tries local cache first to avoid HF Hub cold-start latency)."""
    from sentence_transformers import CrossEncoder

    try:
        return CrossEncoder(model_name, local_files_only=True)
    except Exception:
        return CrossEncoder(model_name)


def is_nli_model_loaded() -> bool:
    """Return True if the local DeBERTa NLI model has been loaded in this process."""
    return _load_nli_model.cache_info().currsize > 0


def _softmax(vals: list[float]) -> list[float]:
    m = max(vals)
    exps = [math.exp(v - m) for v in vals]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def _lexical_fallback_score(premise: str, hypothesis: str) -> NLIScore:
    """Fast deterministic token-overlap proxy when config.use_nli=False (e.g., offline unit tests)."""
    p_toks = {w for w in re.findall(r"[a-z0-9]{3,}", premise.lower()) if w not in _EN_STOPWORDS}
    h_toks = {w for w in re.findall(r"[a-z0-9]{3,}", hypothesis.lower()) if w not in _EN_STOPWORDS}
    if not h_toks:
        return NLIScore(entailment=0.75, contradiction=0.05, neutral=0.20, method="lexical_fallback")
    # Stem-like 5-char match so morphological paraphrases still register
    p_stems = {w[:5] for w in p_toks}
    h_stems = {w[:5] for w in h_toks}
    recall = len(p_stems & h_stems) / len(h_stems)
    ent = min(0.95, max(0.05, recall))
    return NLIScore(entailment=round(ent, 3), contradiction=0.05, neutral=round(max(0.0, 0.95 - ent), 3), method="lexical_fallback")


def score_entailment_pairs(
    pairs: list[tuple[str, str]],
    config: HumaniserConfig,
) -> list[NLIScore]:
    """Batch-score (premise, hypothesis) pairs using local DeBERTa-v3 NLI cross-encoder."""
    if not pairs:
        return []

    if not config.use_nli:
        return [_lexical_fallback_score(p, h) for p, h in pairs]

    try:
        model = _load_nli_model(config.nli_model_name)
        id2label = {int(k): str(v).lower() for k, v in model.model.config.id2label.items()}
        raw_logits = model.predict(pairs)
        results: list[NLIScore] = []
        for row in raw_logits:
            probs = _softmax([float(x) for x in row])
            by_lbl = {id2label[i]: probs[i] for i in range(len(probs))}
            results.append(
                NLIScore(
                    entailment=round(by_lbl.get("entailment", 0.0), 4),
                    contradiction=round(by_lbl.get("contradiction", 0.0), 4),
                    neutral=round(by_lbl.get("neutral", 0.0), 4),
                    method="nli",
                )
            )
        return results
    except Exception:
        return [_lexical_fallback_score(p, h) for p, h in pairs]
