"""Extra Stage E2: Academic/technical register polish, contraction expansion, and passive-filler cleanup."""

from __future__ import annotations

import re

from humaniser.config import HumaniserConfig
from humaniser.segment.splitter import shield_abbreviations, unshield_abbreviations
from humaniser.stages.common import StageResult, fix_indefinite_articles

_CONTRACTION_EXPANSIONS: list[tuple[str, str]] = [
    (r"\bcan't\b", "cannot"),
    (r"\bwon't\b", "will not"),
    (r"\bdon't\b", "do not"),
    (r"\bdoesn't\b", "does not"),
    (r"\bdidn't\b", "did not"),
    (r"\bisn't\b", "is not"),
    (r"\baren't\b", "are not"),
    (r"\bwasn't\b", "was not"),
    (r"\bweren't\b", "were not"),
    (r"\bhasn't\b", "has not"),
    (r"\bhaven't\b", "have not"),
    (r"\bhadn't\b", "had not"),
    (r"\bshouldn't\b", "should not"),
    (r"\bwouldn't\b", "would not"),
    (r"\bcouldn't\b", "could not"),
    (r"\bit's\b", "it is"),
    (r"\bthat's\b", "that is"),
    (r"\bthere's\b", "there is"),
    (r"\bthey're\b", "they are"),
    (r"\bwe're\b", "we are"),
    (r"\bthey've\b", "they have"),
    (r"\bwe've\b", "we have"),
]

# Remove common passive-voice / inflated filler constructions
_PASSIVE_FILLER_FIXES: list[tuple[str, str]] = [
    (r"\bis utilized to\b", "is used to"),
    (r"\bare utilized to\b", "are used to"),
    (r"\bwas utilized to\b", "was used to"),
    (r"\bis employed to\b", "is used to"),
    (r"\bare employed to\b", "are used to"),
    (r"\bit can be observed that\s+", ""),
    (r"\bit can be seen that\s+", ""),
    (r"\bit should be noted that\s+", ""),
    (r"\bit is worth noting that\s+", ""),
]


def _expand_contractions(text: str) -> tuple[str, int]:
    count = 0
    updated = text
    for pat, repl in _CONTRACTION_EXPANSIONS:
        regex = re.compile(pat, re.IGNORECASE)

        def _sub(m: re.Match[str], r: str = repl) -> str:
            nonlocal count
            count += 1
            raw = m.group(0)
            return r[0].upper() + r[1:] if raw[0].isupper() else r

        updated = regex.sub(_sub, updated)
    return updated, count


def _clean_typography(text: str) -> str:
    t = re.sub(r"\s{2,}", " ", text).strip()
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)
    t = re.sub(r",\s*,+", ",", t)
    t = re.sub(r"\.\s*\.+", ".", t)
    t = re.sub(r";\s*,", ";", t)
    t = re.sub(r":\s*,", ":", t)
    t = re.sub(r"\bthat,\s+(?=[a-z])", "that ", t)
    t = fix_indefinite_articles(t)
    # Shield periods inside known abbreviations ('Co.', 'Inc.', 'Dr.', 'et al.', 'e.g.', 'Fig.', etc.)
    # BEFORE sentence-initial capitalization so 'Commonwealth Edison Co. was' NEVER becomes 'Co. Was'!
    t = shield_abbreviations(t)
    t = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), t)
    t = unshield_abbreviations(t)
    return t


def run_coherence_stage(
    text: str,
    config: HumaniserConfig,
) -> StageResult:
    """Enforce direct academic/technical register and clean punctuation seams."""
    changes: list[str] = []
    updated = text

    for pat, repl in _PASSIVE_FILLER_FIXES:
        regex = re.compile(pat, re.IGNORECASE)
        if regex.search(updated):
            updated = regex.sub(repl, updated)
            changes.append(f"cleaned passive filler: '{pat}'")

    if not config.allow_contractions:
        updated, expanded = _expand_contractions(updated)
        if expanded:
            changes.append(f"expanded {expanded} contraction(s)")

    updated = _clean_typography(updated)
    return StageResult(
        stage_name="e2_coherence",
        text=updated,
        changes=changes,
    )
