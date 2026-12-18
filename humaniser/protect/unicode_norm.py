"""Safe, targeted Unicode typography normalization for validation comparisons and LLM output cleanup.

Addresses synthetic Unicode whitespace/hyphen injections (notably Groq gpt-oss-120b injecting
U+202F narrow no-break spaces before '%' / '[' / section numbers and U+2011 non-breaking hyphens)
WITHOUT indiscriminately converting text to ASCII:
- Preserves math symbols (×, − U+2212, ⁻, ², ³, ≤, ≥, ±, °), Greek letters, en/em dashes (–, —),
  currency symbols, and accented Latin letters.
- Only collapses '<digit> %' -> '<digit>%' when the reference/original text uses '<digit>%'.
"""

from __future__ import annotations

import re

# Only visually invisible/equivalent space-separator & hyphen variants (NEVER math minus U+2212 or –/—!)
_EQUIV_SPACES: dict[str, str] = {
    "\u202f": " ",  # Narrow no-break space
    "\u00a0": " ",  # Non-breaking space
    "\u2009": " ",  # Thin space
    "\u2007": " ",  # Figure space
}
_EQUIV_HYPHENS: dict[str, str] = {
    "\u2011": "-",  # Non-breaking hyphen
    "\u2010": "-",  # Unicode hyphen
}
_SPACE_TRANS = str.maketrans({**_EQUIV_SPACES, **_EQUIV_HYPHENS})
_PCT_WITH_SPACE_RE = re.compile(r"(\d)\s+%")
_PCT_NO_SPACE_RE = re.compile(r"\d%")


def normalize_for_validation(text: str, *, reference_text: str | None = None) -> str:
    """Normalize semantically equivalent spacing/hyphen typography strictly for validation comparisons.

    - Converts U+202F / U+00A0 / U+2009 / U+2007 -> ' '.
    - Converts U+2011 / U+2010 -> '-'.
    - Collapses '<digit> %' -> '<digit>%' ONLY when `reference_text` uses unspaced '<digit>%' (and
      conversely preserves spaced '%' if the original wrote '80 %').
    - Preserves math symbols (×, −, ⁻, ², ≤, ≥, °), en/em dashes (–, —), accented chars, and scripts.
    """
    if not text:
        return text
    out = text.translate(_SPACE_TRANS)
    if reference_text is not None:
        ref_norm = reference_text.translate(_SPACE_TRANS)
        if _PCT_NO_SPACE_RE.search(ref_norm) and not _PCT_WITH_SPACE_RE.search(ref_norm):
            out = _PCT_WITH_SPACE_RE.sub(r"\1%", out)
    return out


def normalize_llm_typography_artifacts(candidate: str, original: str) -> str:
    """Strip synthetic U+202F/U+2011 artifacts injected by an LLM unless intentionally present in original.

    Preserves all genuine typography, math symbols, accents, em/en dashes, and source-present chars.
    """
    if not candidate:
        return candidate
    out = candidate
    for ch, repl in {**_EQUIV_SPACES, **_EQUIV_HYPHENS}.items():
        if ch in out and ch not in original:
            out = out.replace(ch, repl)
    # Collapse LLM-introduced space before '%' (e.g., '80 %' or '80\u202f%' -> '80%') when original wrote '80%'
    if _PCT_NO_SPACE_RE.search(original) and not _PCT_WITH_SPACE_RE.search(original.translate(_SPACE_TRANS)):
        out = _PCT_WITH_SPACE_RE.sub(r"\1%", out)
    return out
