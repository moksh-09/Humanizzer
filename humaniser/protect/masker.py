"""Protection layer masking citations, numbers, quotes, code, libraries & schema keys with exact occurrence counts (v3)."""

from __future__ import annotations

import re
from collections import Counter

from humaniser.structure.models import MaskedText

# 1. Backticked inline code
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")

# 2. Direct quotes
_QUOTE_RE = re.compile(r'("[^"\n]{2,}"|“[^”\n]{2,}”)')

# 3. URLs, DOIs, API routes, and file names/paths
_URL_DOI_RE = re.compile(
    r"(?:https?://\S+|www\.\S+|doi:\s*10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)",
    re.IGNORECASE,
)
_API_OR_FILE_RE = re.compile(
    r"(?:(?<!\w)/[A-Za-z0-9_.\-]+(?:/[A-Za-z0-9_.\-{}]+)+|"
    r"\b[A-Za-z0-9_\-]+\.(?:py|js|ts|tsx|jsx|json|xml|yaml|yml|csv|docx|pdf|sql|html|env|toml|sh)\b)"
)

# 4. XML / HTML tags
_XML_TAG_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9_:\-]*\s*/?>")

# 5. Academic citations
_PAREN_CITATION_RE = re.compile(
    r"\((?:[A-Z][A-Za-z\-]+(?:\s+(?:et\s+al\.|&\s+[A-Z][A-Za-z\-]+|and\s+[A-Z][A-Za-z\-]+))?,?\s*\d{4}[a-z]?(?:;\s*)?)+\)"
)
_BRACKET_CITATION_RE = re.compile(r"\[\d+(?:\s*[-–,]\s*\d+)*\]")

# 6. Well-known software stacks, libraries, protocols & multi-word tech names
_KNOWN_TECH_TERMS = [
    "TallyPrime XML",
    "Tally XML",
    "TallyPrime",
    "FinBotics",
    "PDF.js",
    "Node.js",
    "Next.js",
    "Vue.js",
    "React.js",
    "Three.js",
    "D3.js",
    "PaddleOCR",
    "EasyOCR",
    "Tesseract OCR",
    "OpenCV",
    "PyMuPDF",
    "FastAPI",
    "PostgreSQL",
    "MySQL",
    "MongoDB",
    "SQLite",
    "Redis",
    "GraphQL",
    "REST API",
    "gRPC",
    "WebSocket",
    "OAuth 2.0",
    "JSON-LD",
    "TensorFlow",
    "PyTorch",
    "Hugging Face",
    "LangChain",
    "scikit-learn",
    "NumPy",
    "Pandas",
    "spaCy",
    "Docker",
    "Kubernetes",
    "BigQuery",
    "Cloud Run",
    "WhatsApp",
    "Excel",
    "x-y coordinates",
    "x-y coordinate",
    "bounding-box coordinates",
    "bounding box",
    "bounding boxes",
]
_KNOWN_TECH_RE = re.compile(
    r"(?<!\w)(?:"
    + "|".join(re.escape(t) for t in sorted(_KNOWN_TECH_TERMS, key=len, reverse=True))
    + r")(?!\w)"
)

# 7. General library/framework & schema key patterns
_DOT_LIB_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9]*\.(?:js|ts|py|NET|io|ai)\b")
_CAMEL_TECH_RE = re.compile(
    r"\b(?:[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[a-z]+[A-Z][A-Za-z0-9]*)\b"
)
_SNAKE_KEY_RE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")

# 8. Statistical expressions & numbers with optional units
_STAT_RE = re.compile(
    r"\b(?:p|n|N|r|R|R²|R2|t|F|z|χ2|chi2)\s*[=<>≤≥]\s*[-+]?\d+(?:\.\d+)?%?"
)
_NUMBER_UNIT_RE = re.compile(
    r"(?<![A-Za-z0-9_])[-+]?\d{1,3}(?:,\d{3})*(?:\.\d+)?(?:\s*(?:%|°C|°F|kg|mg|g|km|m|cm|mm|ms|s|Hz|kHz|MHz|GHz|GB|MB|TB|px|dpi|USD|EUR|INR))?"
    r"(?![A-Za-z0-9_])"
)

# 9. Acronyms & standard codes (GST, OCR, PDF, CSV, XML, JSON, UTF-8, ISO-8601)
_ACRONYM_RE = re.compile(r"\b[A-Z]{2,}(?:[-–/][A-Z0-9]+)?\b")

# 10. Mid-sentence multi-word proper nouns
_MID_SENTENCE_PROPER_RE = re.compile(
    r"(?<=[a-z,]\s)(?:[A-Z][a-z]+(?:\s+(?:of|the|for|and|in)\s+)?){1,3}[A-Z][a-z]+\b"
)


def _mask_with_regex(
    text: str,
    pattern: re.Pattern[str],
    mapping: dict[str, str],
    counter: list[int],
) -> str:
    def _replace(match: re.Match[str]) -> str:
        span = match.group(0)
        if "[[P" in span or "]]" in span:
            return span
        counter[0] += 1
        token = f"[[P{counter[0]:03d}]]"
        mapping[token] = span
        return token

    return pattern.sub(_replace, text)


def count_literal_occurrences(text: str, literal: str) -> int:
    """Count exact non-overlapping occurrences of a protected literal respecting boundaries."""
    if not literal:
        return 0
    # Use word-like boundaries when literal starts/ends with alphanumeric characters
    left = r"(?<![A-Za-z0-9_])" if literal[0].isalnum() else ""
    right = r"(?![A-Za-z0-9_])" if literal[-1].isalnum() else ""
    return len(re.findall(f"{left}{re.escape(literal)}{right}", text))


def mask_protected_spans(
    text: str,
    glossary: list[str] | None = None,
) -> MaskedText:
    """Replace protected spans with [[P###]] tokens and record expected occurrence counts (Amendment 4)."""
    mapping: dict[str, str] = {}
    counter = [0]
    masked = text

    if glossary:
        for term in sorted({t.strip() for t in glossary if t.strip()}, key=len, reverse=True):
            term_re = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE)
            masked = _mask_with_regex(masked, term_re, mapping, counter)

    masked = _mask_with_regex(masked, _INLINE_CODE_RE, mapping, counter)
    masked = _mask_with_regex(masked, _QUOTE_RE, mapping, counter)
    masked = _mask_with_regex(masked, _URL_DOI_RE, mapping, counter)
    masked = _mask_with_regex(masked, _XML_TAG_RE, mapping, counter)
    masked = _mask_with_regex(masked, _PAREN_CITATION_RE, mapping, counter)
    masked = _mask_with_regex(masked, _BRACKET_CITATION_RE, mapping, counter)
    masked = _mask_with_regex(masked, _KNOWN_TECH_RE, mapping, counter)
    masked = _mask_with_regex(masked, _DOT_LIB_RE, mapping, counter)
    masked = _mask_with_regex(masked, _API_OR_FILE_RE, mapping, counter)
    masked = _mask_with_regex(masked, _CAMEL_TECH_RE, mapping, counter)
    masked = _mask_with_regex(masked, _SNAKE_KEY_RE, mapping, counter)
    masked = _mask_with_regex(masked, _STAT_RE, mapping, counter)
    masked = _mask_with_regex(masked, _NUMBER_UNIT_RE, mapping, counter)
    masked = _mask_with_regex(masked, _ACRONYM_RE, mapping, counter)
    masked = _mask_with_regex(masked, _MID_SENTENCE_PROPER_RE, mapping, counter)

    # Amendment 4: record exact expected occurrence count of each distinct protected literal in original text
    expected_counts: dict[str, int] = {}
    for literal in set(mapping.values()):
        expected_counts[literal] = count_literal_occurrences(text, literal)

    return MaskedText(
        original=text,
        masked=masked,
        mapping=mapping,
        expected_counts=expected_counts,
    )


def normalize_placeholder_typos(text: str, mapping: dict[str, str]) -> str:
    """Repair minor whitespace/bracket drift an LLM may introduce around [[P001]]."""
    fixed = text
    for token in mapping:
        code = token.strip("[]")
        variant_re = re.compile(rf"[\[\(\s]{{1,3}}{re.escape(code)}[\]\)\s]{{1,3}}")

        def _repair(m: re.Match[str]) -> str:
            raw = m.group(0)
            lead = " " if raw.startswith(" ") else ""
            trail = " " if raw.endswith(" ") else ""
            return f"{lead}{token}{trail}"

        if token not in fixed:
            fixed = variant_re.sub(_repair, fixed)
    return fixed


def check_entity_occurrence_counts(
    candidate_text: str,
    masked_obj: MaskedText,
) -> list[str]:
    """Verify each protected technical entity/citation/number preserves its exact expected occurrence count."""
    mismatches: list[str] = []
    # Check longest literals first so e.g. 'TallyPrime XML' is validated cleanly alongside sub-terms
    for literal, expected in sorted(
        masked_obj.expected_counts.items(), key=lambda kv: len(kv[0]), reverse=True
    ):
        actual = count_literal_occurrences(candidate_text, literal)
        if actual != expected:
            mismatches.append(f"'{literal}': expected {expected}x, found {actual}x")
    return mismatches


def restore_protected_spans(text: str, masked_obj: MaskedText) -> tuple[str, list[str]]:
    """Restore all protected placeholders, deduplicate literal echoes, and report occurrence mismatches."""
    repaired = normalize_placeholder_typos(text, masked_obj.mapping)
    restored = masked_obj.restore(repaired)

    # Clean accidental echoes when an LLM wrote both the literal term and its placeholder
    for val in sorted(set(masked_obj.mapping.values()), key=len, reverse=True):
        esc = re.escape(val)
        restored = re.sub(rf"{esc}\s*\(\s*{esc}\s*\)", val, restored)
        restored = re.sub(rf"\(\s*{esc}\s*\)\s*{esc}", f"({val})", restored)
        restored = re.sub(rf"{esc}\s+{esc}", val, restored)
        parts = val.split()
        if len(parts) >= 2:
            tail = re.escape(parts[-1])
            restored = re.sub(rf"{esc}\s+{tail}\b", val, restored)

    restored = re.sub(r"\s{2,}", " ", restored).strip()
    restored = re.sub(r"\s+([,.;:!?])", r"\1", restored)

    # Report missing or duplicated protected literals via expected occurrence counts (Amendment 4)
    mismatches = check_entity_occurrence_counts(restored, masked_obj)
    return restored, mismatches
