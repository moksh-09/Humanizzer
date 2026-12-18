"""Academic-aware sentence segmentation and word counting."""

from __future__ import annotations

import re

from nltk.tokenize import sent_tokenize

# Lowercase Latin/academic abbreviations (case-insensitive)
_CI_ABBREV_PATTERNS = [
    r"\be\.g\.",
    r"\bi\.e\.",
    r"\bet\s+al\.",
    r"\betc\.",
    r"\bpp\.",
    r"\bcf\.",
    r"\bvs\.",
    r"\bapprox\.",
    r"\bca\.",
]
# Capitalized titles, corporate & structural abbreviations (strictly case-sensitive so "45 ms." != "Ms.")
_CS_ABBREV_PATTERNS = [
    r"\bFig\.",
    r"\bFigs\.",
    r"\bEq\.",
    r"\bEqs\.",
    r"\bSec\.",
    r"\bCh\.",
    r"\bVol\.",
    r"\bNo\.",
    r"\bRef\.",
    r"\bRefs\.",
    r"\bApp\.",
    r"\bEd\.",
    r"\bEds\.",
    r"\bVer\.",
    r"\bDr\.",
    r"\bProf\.",
    r"\bMr\.",
    r"\bMrs\.",
    r"\bMs\.",
    r"\bSt\.",
    r"\bCo\.",
    r"\bCorp\.",
    r"\bInc\.",
    r"\bLtd\.",
    r"\bJr\.",
    r"\bSr\.",
    r"\bDept\.",
    r"\bGov\.",
    r"\bSen\.",
    r"\bRep\.",
    r"\bU\.S\.A\.",
    r"\bU\.S\.",
    r"\bU\.K\.",
    r"\bPh\.D\.",
    r"\bM\.Sc\.",
    r"\bB\.Tech\.",
    r"\bJan\.",
    r"\bFeb\.",
    r"\bMar\.",
    r"\bApr\.",
    r"\bAug\.",
    r"\bSept?\.",
    r"\bOct\.",
    r"\bNov\.",
    r"\bDec\.",
]

_CI_ABBREV_RE = re.compile("|".join(_CI_ABBREV_PATTERNS), re.IGNORECASE)
_CS_ABBREV_RE = re.compile("|".join(_CS_ABBREV_PATTERNS))
# Ensure measurement units at sentence end ("45 ms. Future work...") always split cleanly
_UNIT_SENT_BOUNDARY_RE = re.compile(
    r"(\b\d+(?:\.\d+)?\s*(?:ns|μs|us|ms|sec|hr|s|kg|mg|g|km|m|cm|mm|Hz|kHz|MHz|GHz|GB|MB|TB|GWh|MWh|kWh|Mbps|Gbps|fps|dB|W|dpi|px|rpm|USD|EUR|INR)\.)\s+(?=[A-Z])"
)
_DOT_SENTINEL = "\u2024"  # One dot leader, restored after tokenization
_WORD_RE = re.compile(r"\[\[P\d{3}\]\]|\d+(?:\.\d+)+|[A-Za-z0-9]+(?:[.'’-][A-Za-z0-9]+)*")


def shield_abbreviations(text: str) -> str:
    """Replace periods inside known academic, title, and corporate abbreviations with a sentinel."""
    def _shield(match: re.Match[str]) -> str:
        return match.group(0).replace(".", _DOT_SENTINEL)

    shielded = _CI_ABBREV_RE.sub(_shield, text)
    shielded = _CS_ABBREV_RE.sub(_shield, shielded)
    return shielded


def unshield_abbreviations(text: str) -> str:
    """Restore shielded abbreviation periods."""
    return text.replace(_DOT_SENTINEL, ".")


def split_sentences(text: str) -> list[str]:
    """Split a paragraph into sentences while respecting academic abbreviations and measurement units."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []

    shielded = shield_abbreviations(cleaned)
    # Also shield periods inside parentheses (e.g., "(Smith et al., 2020)")
    shielded = re.sub(
        r"\([^)]*\)",
        lambda m: m.group(0).replace(".", _DOT_SENTINEL),
        shielded,
    )

    raw_sentences = sent_tokenize(shielded)
    restored: list[str] = []
    for s in raw_sentences:
        s_clean = s.replace(_DOT_SENTINEL, ".").strip()
        if not s_clean:
            continue
        # Repair cases where Punkt suppresses a split after a lowercase unit ("45 ms. Future...")
        sub_parts = _UNIT_SENT_BOUNDARY_RE.split(s_clean)
        if len(sub_parts) > 1:
            buf = ""
            for idx, part in enumerate(sub_parts):
                buf += part
                if idx % 2 == 1:
                    if buf.strip():
                        restored.append(buf.strip())
                    buf = ""
            if buf.strip():
                restored.append(buf.strip())
        else:
            restored.append(s_clean)
    return restored


def join_sentences(sentences: list[str]) -> str:
    """Re-join sentences into a cleanly spaced paragraph."""
    cleaned = [re.sub(r"\s+", " ", s).strip() for s in sentences if s and s.strip()]
    return " ".join(cleaned)


def word_count(sentence: str) -> int:
    """Count lexical words in a sentence (excluding pure punctuation)."""
    return len(_WORD_RE.findall(sentence))
