"""Extra Stage E1: Remove stereotypical AI-tell vocabulary and inflated filler."""

from __future__ import annotations

import re

from humaniser.config import HumaniserConfig
from humaniser.stages.common import StageResult, capitalize_initial

# Phrase-level AI filler removals / academic replacements
_PHRASE_REPLACEMENTS: list[tuple[str, str]] = [
    (r"\bit is important to note that\s+", ""),
    (r"\bit is worth mentioning that\s+", ""),
    (r"\bin today's rapidly evolving landscape,?\s*", "in contemporary practice, "),
    (r"\bin today's fast-paced world,?\s*", "under current conditions, "),
    (r"\bserves as a testament to\b", "reflects"),
    (r"\bstands as a testament to\b", "reflects"),
    (r"\bplays a pivotal role in\b", "contributes centrally to"),
    (r"\bplays a crucial role in\b", "contributes substantially to"),
    (r"\bdelve into\b", "examine"),
    (r"\bdelves into\b", "examines"),
    (r"\bdelving into\b", "examining"),
    (r"\bdelved into\b", "examined"),
    (r"\btapestry of\b", "interplay of"),
    (r"\bmyriad of\b", "wide range of"),
    (r"\bplethora of\b", "large number of"),
    (r"\bunlock the potential of\b", "realize the capacity of"),
    (r"\bpave the way for\b", "enable"),
    (r"\bat the forefront of\b", "central to"),
    (r"\bin the realm of\b", "within"),
    (r"\bnavigating the complexities of\b", "addressing"),
    (r"\bnavigate the complexities of\b", "address"),
    (r"\bfoster a sense of\b", "encourage"),
    (r"\bshed light on\b", "clarify"),
    (r"\bunderscore the importance of\b", "highlight the role of"),
    (r"\bunderscores the importance of\b", "highlights the role of"),
]

# Word-level AI-tell replacements (preserving case)
_WORD_REPLACEMENTS: dict[str, str] = {
    "delve": "examine",
    "delves": "examines",
    "delving": "examining",
    "pivotal": "central",
    "tapestry": "composition",
    "underscore": "highlight",
    "underscores": "highlights",
    "underscored": "highlighted",
    "underscoring": "highlighting",
    "seamless": "smooth",
    "seamlessly": "smoothly",
    "game-changer": "major shift",
    "transformative": "far-reaching",
    "groundbreaking": "novel",
    "unparalleled": "unmatched",
    "multifaceted": "complex",
    "ever-evolving": "changing",
    "leverage": "use",
    "leverages": "uses",
    "leveraging": "using",
    "leveraged": "used",
    "utilize": "use",
    "utilizes": "uses",
    "utilizing": "using",
    "utilized": "used",
}


def _match_case(original: str, replacement: str) -> str:
    if not replacement:
        return ""
    if original.isupper():
        return replacement.upper()
    if original[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


def run_ai_tell_removal(text: str, config: HumaniserConfig) -> StageResult:
    """Clean out well-known AI phrasing before structural & lexical stages."""
    if not config.enable_ai_tell_removal:
        return StageResult(stage_name="e1_ai_tells", text=text)

    updated = text
    changes: list[str] = []

    for pattern, repl in _PHRASE_REPLACEMENTS:
        regex = re.compile(pattern, re.IGNORECASE)
        matches = regex.findall(updated)
        if matches:
            def _sub_phrase(m: re.Match[str], r: str = repl) -> str:
                return _match_case(m.group(0), r) if r else ""

            updated = regex.sub(_sub_phrase, updated)
            changes.append(f"phrase: '{matches[0].strip()}' -> '{repl.strip() or '<removed>'}'")

    for word, repl in _WORD_REPLACEMENTS.items():
        regex = re.compile(rf"\b{re.escape(word)}\b", re.IGNORECASE)
        if regex.search(updated):
            updated = regex.sub(lambda m, r=repl: _match_case(m.group(0), r), updated)
            changes.append(f"word: '{word}' -> '{repl}'")

    # Clean whitespace and ensure sentence capitalization after removals
    updated = re.sub(r"\s{2,}", " ", updated).strip()
    updated = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), updated)
    updated = capitalize_initial(updated)

    return StageResult(
        stage_name="e1_ai_tells",
        text=updated,
        changes=changes,
        metrics={"ai_tells_removed": float(len(changes))},
    )
