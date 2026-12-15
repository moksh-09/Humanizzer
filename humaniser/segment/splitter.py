"""Academic-aware sentence segmentation and word counting."""

from __future__ import annotations

import re

from nltk.tokenize import sent_tokenize

# Common academic abbreviations whose trailing period should never end a sentence
_ABBREV_PATTERNS = [
    r"\be\.g\.",
    r"\bi\.e\.",
    r"\bet\s+al\.",
    r"\bFig\.",
    r"\bFigs\.",
    r"\bEq\.",
    r"\bEqs\.",
    r"\bSec\.",
    r"\bCh\.",
    r"\bVol\.",
    r"\bNo\.",
    r"\bpp\.",
    r"\bp\.",
    r"\bcf\.",
    r"\bvs\.",
    r"\bDr\.",
    r"\bProf\.",
    r"\bMr\.",
    r"\bMrs\.",
    r"\bMs\.",
    r"\bSt\.",
    r"\bapprox\.",
    r"\bInc\.",
    r"\bLtd\.",
]

_ABBREV_RE = re.compile("|".join(_ABBREV_PATTERNS), re.IGNORECASE)
_DOT_SENTINEL = "\u2024"  # One dot leader, restored after tokenization
_WORD_RE = re.compile(r"\[\[P\d{3}\]\]|[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")


def split_sentences(text: str) -> list[str]:
    """Split a paragraph into sentences while respecting academic abbreviations."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []

    def _shield(match: re.Match[str]) -> str:
        return match.group(0).replace(".", _DOT_SENTINEL)

    shielded = _ABBREV_RE.sub(_shield, cleaned)
    # Also shield periods inside parentheses (e.g., "(Smith et al., 2020)")
    shielded = re.sub(
        r"\([^)]*\)",
        lambda m: m.group(0).replace(".", _DOT_SENTINEL),
        shielded,
    )

    raw_sentences = sent_tokenize(shielded)
    restored = [s.replace(_DOT_SENTINEL, ".").strip() for s in raw_sentences if s.strip()]
    return restored


def join_sentences(sentences: list[str]) -> str:
    """Re-join sentences into a cleanly spaced paragraph."""
    cleaned = [re.sub(r"\s+", " ", s).strip() for s in sentences if s and s.strip()]
    return " ".join(cleaned)


def word_count(sentence: str) -> int:
    """Count lexical words in a sentence (excluding pure punctuation)."""
    return len(_WORD_RE.findall(sentence))
