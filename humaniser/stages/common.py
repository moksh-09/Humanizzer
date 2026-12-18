"""Shared helpers and result models for humanisation pipeline stages."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

_TOKEN_RE = re.compile(r"\[\[P\d{3}\]\]")
_DANGLING_END_RE = re.compile(
    r"\b(that|which|whether|who|whom|whose|because|although|while|whereas|if|unless|"
    r"of|to|in|for|with|by|from|into|onto|upon|and|or|but|as|the|a|an)\s*[.!?]?$",
    re.IGNORECASE,
)


@dataclass
class StageResult:
    """Output of a single pipeline stage."""

    stage_name: str
    text: str
    changes: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)


def extract_placeholders(text: str) -> list[str]:
    """Return all [[P###]] placeholder tokens in order of appearance."""
    return _TOKEN_RE.findall(text)


def placeholders_preserved(before: str, after: str) -> bool:
    """Verify exact multiset equality of [[P###]] placeholders (no drops, duplicates, or inventions)."""
    return Counter(extract_placeholders(before)) == Counter(extract_placeholders(after))


def placeholder_prompt_rule(text: str) -> str:
    """Return a targeted placeholder preservation rule ONLY when the text contains placeholders."""
    tokens = sorted(set(extract_placeholders(text)))
    if not tokens:
        return "- Do NOT add any bracketed codes, tags, or new citations.\n"
    joined = ", ".join(tokens)
    return (
        f"- Keep these EXACT placeholder tokens unchanged and do NOT duplicate or invent any others: {joined}.\n"
    )


def has_dangling_ending(sentence: str) -> bool:
    """Return True if a sentence ends abruptly on a conjunction, complementizer, or preposition."""
    return bool(_DANGLING_END_RE.search(sentence.strip()))


def lowercase_initial_if_safe(sentence: str) -> str:
    """Lowercase the first character of a sentence unless it is an acronym, I, or placeholder."""
    s = sentence.strip()
    if not s:
        return s
    if s.startswith("[[P"):
        return s
    first_word = s.split()[0].strip(".,;:!?\"'()")
    if first_word == "I" or (len(first_word) >= 2 and first_word.isupper()):
        return s
    if any(ch.isupper() for ch in first_word[1:]):
        return s
    return s[0].lower() + s[1:]


def capitalize_initial(sentence: str) -> str:
    """Ensure a sentence starts with an uppercase letter if it begins with a letter."""
    s = sentence.strip()
    if not s or s.startswith("[[P"):
        return s
    if s[0].isalpha():
        return s[0].upper() + s[1:]
    return s


def ensure_terminal_punctuation(sentence: str) -> str:
    """Ensure a sentence ends with proper punctuation."""
    s = sentence.strip()
    if not s:
        return s
    if s[-1] not in ".!?":
        return f"{s}."
    return s


def fix_indefinite_articles(text: str) -> str:
    """Correct 'a'/'an' before the following word after lexical substitutions."""
    vowel_sound_exceptions_an = ("honest", "hour", "honor", "honour", "heir", "herb")
    consonant_sound_exceptions_a = (
        "uni",
        "use",
        "user",
        "usual",
        "util",
        "eu",
        "one",
        "once",
        "ubiquit",
        "unanim",
    )

    def _fix(match: re.Match[str]) -> str:
        article = match.group(1)
        next_word = match.group(2)
        lower_next = next_word.lower()
        if next_word.startswith("[[P"):
            return match.group(0)
        # Preserve author/LLM article choice before acronyms/alphanumeric model codes (e.g. 'an STM32H7', 'a URL', 'an HTTP')
        if len(next_word) >= 2 and (next_word[:2].isupper() or any(ch.isdigit() for ch in next_word)):
            return match.group(0)

        needs_an = lower_next[0] in "aeiou"
        if lower_next.startswith(vowel_sound_exceptions_an):
            needs_an = True
        if lower_next.startswith(consonant_sound_exceptions_a):
            needs_an = False

        target = "an" if needs_an else "a"
        if article[0].isupper():
            target = target.capitalize()
        return f"{target} {next_word}"

    return re.sub(r"\b(a|an|A|An)\s+([A-Za-z][A-Za-z'-]*)", _fix, text)
