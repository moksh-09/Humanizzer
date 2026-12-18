"""Category-aware entity protection (STRICT / SEMANTIC / FLEXIBLE) with non-overlapping counting (v4).

Fixes the V3 audit bugs:
1. Longest-match-first non-overlapping span counting (so 'PDF.js' is NEVER double-counted as 'PDF').
2. Plural inflection normalization for SEMANTIC abbreviations ('PDFs' <-> 'PDF files').
3. Separate placeholder integrity validation vs final category-aware entity validation.
4. Backward-compatible optional 'strict' exact-count mode.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from humaniser.protect.unicode_norm import normalize_for_validation
from humaniser.structure.models import EntityProtectionLevel, EntitySpan, GateStatus, MaskedText

# ---- STRICT protection patterns (exact value + exact count required) ----
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_QUOTE_RE = re.compile(r'("[^"\n]{2,}"|“[^”\n]{2,}”)')
_URL_DOI_RE = re.compile(
    r"(?:https?://\S+|www\.\S+|doi:\s*10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)",
    re.IGNORECASE,
)
_XML_TAG_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9_:\-]*\s*/?>")
_PAREN_CITATION_RE = re.compile(
    r"\((?:[A-Z][A-Za-z\-]+(?:\s+(?:et\s+al\.|&\s+[A-Z][A-Za-z\-]+|and\s+[A-Z][A-Za-z\-]+))?,?\s*\d{4}[a-z]?(?:;\s*)?)+\)"
)
_BRACKET_CITATION_RE = re.compile(r"\[\d+(?:\s*[-–,]\s*\d+)*\]")
_API_OR_FILE_RE = re.compile(
    r"(?:(?<!\w)/[A-Za-z0-9_\-]+(?:\.[A-Za-z0-9_\-]+)*(?:/[A-Za-z0-9_\-{}]+(?:\.[A-Za-z0-9_\-{}]+)*)+|"
    r"\b[A-Za-z0-9_\-]+\.(?:py|ts|tsx|jsx|json|xml|yaml|yml|csv|docx|pdf|sql|html|env|toml|sh)\b)"
)
_SNAKE_KEY_RE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")
_LOWER_CAMEL_KEY_RE = re.compile(r"\b[a-z]+[A-Z][A-Za-z0-9]*\b")
_STAT_RE = re.compile(
    r"\b(?:p|n|N|r|R|R²|R2|t|F|z|χ2|chi2)\s*[=<>≤≥]\s*[-+]?\d+(?:\.\d+)?%?"
)
_NUMBER_UNIT_RE = re.compile(
    r"(?<![A-Za-z0-9_])[-+]?\d{1,3}(?:,\d{3})*(?:\.\d+)?(?:\s*(?:%|°C|°F|kg|mg|g|km|m|cm|mm|ms|s|Hz|kHz|MHz|GHz|GB|MB|TB|px|dpi|USD|EUR|INR))?"
    r"(?![A-Za-z0-9_])"
)

# ---- SEMANTIC protection patterns (identity & facts preserved; count may adapt with justification) ----
_KNOWN_TECH_TERMS = [
    "TallyPrime XML",
    "Tally XML",
    "TallyPrime",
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
    "Tesseract",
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
    "x-y positions",
    "bounding-box coordinates",
    "bounding box",
    "bounding boxes",
]
_KNOWN_TECH_RE = re.compile(
    r"(?<!\w)(?:"
    + "|".join(re.escape(t) for t in sorted(_KNOWN_TECH_TERMS, key=len, reverse=True))
    + r")(?!\w)"
)
_DOT_LIB_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9]*\.(?:js|ts|py|NET|io|ai)\b")
_UPPER_CAMEL_TECH_RE = re.compile(r"\b[A-Z][a-z]+[A-Z][A-Za-z0-9]*\b")
# Technical abbreviations allowing optional plural 's' (e.g. PDFs, APIs, URLs, XMLs)
_ACRONYM_RE = re.compile(r"\b[A-Z]{2,}(?:[-–/][A-Z0-9]+)?s?\b")
_MID_SENTENCE_PROPER_RE = re.compile(
    r"(?<=[a-z,]\s)(?:[A-Z][a-z]+(?:\s+(?:of|the|for|and|in)\s+)?){1,3}[A-Z][a-z]+\b"
)

_LEAKED_PLACEHOLDER_RE = re.compile(r"\[{1,2}\s*P\d{3}\s*\]{1,2}")
_PRONOUN_REF_RE = re.compile(
    r"\b(it|its|they|their|them|this\s+(?:library|tool|engine|pipeline|module|system|platform|prototype|format)|"
    r"the\s+(?:library|tool|engine|pipeline|module|system|platform|prototype))\b",
    re.IGNORECASE,
)


@dataclass
class EntityValidationOutcome:
    """Result of category-aware (or strict) protected entity validation."""

    status: GateStatus  # pass | fail | uncertain
    failures: list[str] = field(default_factory=list)
    uncertain_reasons: list[str] = field(default_factory=list)
    audit: list[dict[str, Any]] = field(default_factory=list)


def _canonical_semantic_form(literal: str) -> str:
    """Normalize plural abbreviation inflections like 'PDFs' -> 'PDF', 'APIs' -> 'API'."""
    if len(literal) >= 3 and literal.endswith("s") and literal[:-1].isupper():
        return literal[:-1]
    return literal


def _pattern_for_literal(literal: str, *, allow_plural_abbr: bool = False) -> re.Pattern[str]:
    left = r"(?<![A-Za-z0-9_])" if literal[0].isalnum() else ""
    right = r"(?![A-Za-z0-9_])" if literal[-1].isalnum() else ""
    # Prevent 'PDF' from matching inside 'PDF.js' (dot followed by letters),
    # while STILL matching sentence-ending 'OCR.' and hyphenated 'OCR-only'!
    if literal.isupper() and literal.isalpha():
        right = r"(?![A-Za-z0-9_]|\.[A-Za-z])"
        if allow_plural_abbr:
            return re.compile(f"{left}{re.escape(literal)}s?{right}")
    return re.compile(f"{left}{re.escape(literal)}{right}")


def count_non_overlapping_occurrences(
    text: str,
    literals: list[str],
    *,
    semantic_literals: set[str] | None = None,
) -> dict[str, int]:
    """Count occurrences longest-match-first without overlapping character spans.

    Ensures 'PDF.js' claims its characters first so standalone 'PDF' is NOT falsely incremented.
    """
    sem_set = semantic_literals or set()
    norm_text = normalize_for_validation(text)
    norm_sem_set = {normalize_for_validation(s) for s in sem_set}
    ordered = sorted(set(literals), key=len, reverse=True)
    occupied: list[tuple[int, int]] = []
    counts: dict[str, int] = {lit: 0 for lit in ordered}

    def _overlaps(s: int, e: int) -> bool:
        for os_, oe in occupied:
            if s < oe and e > os_:
                return True
        return False

    for lit in ordered:
        if not lit:
            continue
        norm_lit = normalize_for_validation(lit)
        allow_plural = (lit in sem_set or norm_lit in norm_sem_set) and norm_lit.isupper() and norm_lit.isalpha()
        pat = _pattern_for_literal(norm_lit, allow_plural_abbr=allow_plural)
        for m in pat.finditer(norm_text):
            s, e = m.start(), m.end()
            if not _overlaps(s, e):
                occupied.append((s, e))
                counts[lit] += 1
    return counts


def count_literal_occurrences(text: str, literal: str, *, all_literals: list[str] | None = None) -> int:
    """Count exact non-overlapping occurrences of `literal` (respecting longer known entities like PDF.js)."""
    if not literal:
        return 0
    pool = list(set((all_literals or []) + [literal]))
    # Always include known longer tech terms that contain this literal (e.g. PDF.js when counting PDF)
    for term in _KNOWN_TECH_TERMS:
        if literal in term and term != literal:
            pool.append(term)
    counts = count_non_overlapping_occurrences(text, pool)
    return counts.get(literal, 0)


def _detect_accidental_duplication(text: str, literal: str, original_text: str = "") -> str | None:
    """Detect accidental duplication like 'PDF.js—PDF.js', 'PDF.js and PDF.js', 'OpenCV (OpenCV)', 'TallyPrime XML XML'."""
    esc = re.escape(literal)
    patterns = [
        re.compile(rf"(?<!\w){esc}\s*(?:[-–—/,;:]\s*)?{esc}(?!\w)", re.IGNORECASE),
        re.compile(rf"(?<!\w){esc}\s+(?:and|or)\s+{esc}(?!\w)", re.IGNORECASE),
        re.compile(rf"(?<!\w){esc}\s*\(\s*{esc}\s*\)", re.IGNORECASE),
    ]
    for pat in patterns:
        m = pat.search(text)
        if m and (not original_text or not pat.search(original_text)):
            return m.group(0)
    # Multi-word tail duplication (e.g., "TallyPrime XML XML")
    parts = literal.split()
    if len(parts) >= 2:
        tail = re.escape(parts[-1])
        pat2 = re.compile(rf"(?<!\w){esc}\s+{tail}\b", re.IGNORECASE)
        m2 = pat2.search(text)
        if m2 and (not original_text or not pat2.search(original_text)):
            return m2.group(0)
    return None


def _mask_with_category(
    text: str,
    pattern: re.Pattern[str],
    level: EntityProtectionLevel,
    category: str,
    mapping: dict[str, str],
    meta: dict[str, tuple[EntityProtectionLevel, str]],
    counter: list[int],
) -> str:
    def _replace(match: re.Match[str]) -> str:
        span = match.group(0)
        if "[[P" in span or "]]" in span:
            return span
        counter[0] += 1
        token = f"[[P{counter[0]:03d}]]"
        mapping[token] = span
        canonical = _canonical_semantic_form(span) if level == "semantic" else span
        if canonical not in meta:
            meta[canonical] = (level, category)
        return token

    return pattern.sub(_replace, text)


def mask_protected_spans(
    text: str,
    glossary: list[str] | None = None,
) -> MaskedText:
    """Mask protected spans and assign STRICT vs SEMANTIC category protection metadata."""
    mapping: dict[str, str] = {}
    meta: dict[str, tuple[EntityProtectionLevel, str]] = {}
    counter = [0]
    masked = text

    # User glossary -> SEMANTIC domain terminology (unless explicitly code/path/number)
    if glossary:
        for term in sorted({t.strip() for t in glossary if t.strip()}, key=len, reverse=True):
            term_re = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE)
            lvl: EntityProtectionLevel = (
                "strict" if ("_" in term or "/" in term or term.startswith("<")) else "semantic"
            )
            masked = _mask_with_category(masked, term_re, lvl, "glossary", mapping, meta, counter)

    # STRICT spans first (exact values, paths, citations, code, numbers, schema keys, XML tags)
    strict_rules: list[tuple[re.Pattern[str], str]] = [
        (_INLINE_CODE_RE, "inline_code"),
        (_QUOTE_RE, "quote"),
        (_URL_DOI_RE, "url_doi"),
        (_XML_TAG_RE, "xml_tag"),
        (_PAREN_CITATION_RE, "citation"),
        (_BRACKET_CITATION_RE, "citation"),
        (_API_OR_FILE_RE, "api_or_file"),
        (_SNAKE_KEY_RE, "schema_key"),
        (_LOWER_CAMEL_KEY_RE, "schema_key"),
    ]
    for pat, cat in strict_rules:
        masked = _mask_with_category(masked, pat, "strict", cat, mapping, meta, counter)

    # SEMANTIC software/library names before raw numbers so 'OAuth 2.0' stays grouped
    semantic_rules: list[tuple[re.Pattern[str], str]] = [
        (_KNOWN_TECH_RE, "software_library"),
        (_DOT_LIB_RE, "software_library"),
        (_UPPER_CAMEL_TECH_RE, "software_library"),
    ]
    for pat, cat in semantic_rules:
        masked = _mask_with_category(masked, pat, "semantic", cat, mapping, meta, counter)

    # STRICT numerical & statistical values
    masked = _mask_with_category(masked, _STAT_RE, "strict", "stat", mapping, meta, counter)
    masked = _mask_with_category(masked, _NUMBER_UNIT_RE, "strict", "number_unit", mapping, meta, counter)

    # SEMANTIC abbreviations & proper nouns
    masked = _mask_with_category(masked, _ACRONYM_RE, "semantic", "abbreviation", mapping, meta, counter)
    masked = _mask_with_category(masked, _MID_SENTENCE_PROPER_RE, "semantic", "proper_noun", mapping, meta, counter)

    # Build canonical EntitySpan inventory with non-overlapping counts
    canonical_tokens: dict[str, list[str]] = {}
    for tok, span in mapping.items():
        lvl = meta.get(span, meta.get(_canonical_semantic_form(span), ("semantic", "entity")))[0]
        canon = _canonical_semantic_form(span) if lvl == "semantic" else span
        canonical_tokens.setdefault(canon, []).append(tok)

    semantic_set = {c for c, (lvl, _) in meta.items() if lvl == "semantic"}
    non_overlap_counts = count_non_overlapping_occurrences(
        text, list(canonical_tokens.keys()), semantic_literals=semantic_set
    )

    entities: dict[str, EntitySpan] = {}
    expected_counts: dict[str, int] = {}
    for canon, toks in canonical_tokens.items():
        lvl, cat = meta.get(canon, ("semantic", "entity"))
        cnt = max(1, non_overlap_counts.get(canon, len(toks)))
        entities[canon] = EntitySpan(
            literal=canon,
            level=lvl,
            category=cat,
            expected_count=cnt,
            tokens=toks,
        )
        expected_counts[canon] = cnt

    return MaskedText(
        original=text,
        masked=masked,
        mapping=mapping,
        expected_counts=expected_counts,
        entities=entities,
    )


def check_placeholder_integrity(raw_text: str, masked_obj: MaskedText) -> list[str]:
    """Validate placeholder token integrity SEPARATELY from final entity occurrence counts."""
    errors: list[str] = []
    found_tokens = _LEAKED_PLACEHOLDER_RE.findall(raw_text)
    for tok in found_tokens:
        normalized = f"[[{tok.strip('[] ')}]]"
        if normalized not in masked_obj.mapping:
            errors.append(f"Invented/corrupted placeholder token: '{tok}'")
    return errors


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


def validate_protected_entities(
    original_text: str,
    candidate_text: str,
    masked_obj: MaskedText,
    *,
    mode: str = "category_aware",
) -> EntityValidationOutcome:
    """Validate protected entities under category-aware (STRICT/SEMANTIC) or strict legacy mode."""
    failures: list[str] = []
    uncertain: list[str] = []
    audit: list[dict[str, Any]] = []

    # Always check for leaked raw placeholders in final restored text
    leaked = _LEAKED_PLACEHOLDER_RE.findall(candidate_text)
    if leaked:
        failures.append(f"Leaked placeholder token(s): {', '.join(leaked)}")

    # Identity validation rule: when original and candidate are identical, relative entity preservation MUST pass!
    if not failures and original_text.strip() == candidate_text.strip():
        for canon, span in sorted(masked_obj.entities.items(), key=lambda kv: len(kv[0]), reverse=True):
            audit.append(
                {
                    "entity": canon,
                    "level": span.level,
                    "expected": span.expected_count,
                    "actual": span.expected_count,
                    "status": "pass",
                    "detail": "identical_source",
                }
            )
        return EntityValidationOutcome(status="pass", failures=[], uncertain_reasons=[], audit=audit)

    all_tracked = list(masked_obj.entities.keys())
    semantic_set = {k for k, v in masked_obj.entities.items() if v.level == "semantic"}

    # Include known tech terms in the non-overlapping scan so we detect UNSUPPORTED substitutions
    # (e.g. turning "PDFs" into "PDF.js files" or introducing "Tesseract" when original had "PaddleOCR")
    norm_orig = normalize_for_validation(original_text)
    norm_cand = normalize_for_validation(candidate_text, reference_text=original_text)
    scan_pool = list(set(all_tracked) | set(_KNOWN_TECH_TERMS))
    cand_counts = count_non_overlapping_occurrences(
        norm_cand, scan_pool, semantic_literals=semantic_set | set(_KNOWN_TECH_TERMS)
    )
    orig_known_counts = count_non_overlapping_occurrences(
        norm_orig, _KNOWN_TECH_TERMS, semantic_literals=set(_KNOWN_TECH_TERMS)
    )

    # 1. Detect unsupported software/library substitutions introduced in candidate
    for term in _KNOWN_TECH_TERMS:
        if orig_known_counts.get(term, 0) == 0 and cand_counts.get(term, 0) > 0:
            failures.append(
                f"Unsupported entity substitution/addition: '{term}' was not in original paragraph."
            )
            audit.append({"entity": term, "level": "semantic", "status": "fail", "detail": "unsupported_addition"})

    # 2. Check each tracked entity according to its protection level
    for canon, span in sorted(masked_obj.entities.items(), key=lambda kv: len(kv[0]), reverse=True):
        expected = span.expected_count
        actual = cand_counts.get(canon, 0)

        # Always detect accidental duplication (e.g. "PDF.js—PDF.js", "OpenCV and OpenCV", "Redis (Redis)")
        dup_hit = _detect_accidental_duplication(norm_cand, normalize_for_validation(canon), norm_orig)
        if dup_hit:
            failures.append(f"Accidental duplication detected: '{dup_hit}'.")
            audit.append({"entity": canon, "level": span.level, "expected": expected, "actual": actual, "status": "fail", "detail": f"duplication:{dup_hit}"})
            continue

        if mode == "strict" or span.level == "strict":
            # STRICT rule: exact occurrence count required
            if actual != expected:
                failures.append(
                    f"[STRICT:{span.category}] '{canon}': expected {expected}x, found {actual}x."
                )
                audit.append({"entity": canon, "level": span.level, "expected": expected, "actual": actual, "status": "fail", "detail": "count_mismatch"})
            else:
                audit.append({"entity": canon, "level": span.level, "expected": expected, "actual": actual, "status": "pass", "detail": "exact"})
            continue

        # SEMANTIC rule (category_aware mode):
        if actual == expected:
            audit.append({"entity": canon, "level": "semantic", "expected": expected, "actual": actual, "status": "pass", "detail": "exact"})
        elif 1 <= actual < expected:
            # Legitimate sentence consolidation / redundancy removal (still present at least once!)
            audit.append({"entity": canon, "level": "semantic", "expected": expected, "actual": actual, "status": "pass", "detail": "consolidated"})
        elif actual == 0:
            # Entity disappeared completely: fail unless unambiguous pronoun reference is plausible -> flag UNCERTAIN
            if span.category in ("software_library", "glossary") and expected >= 1:
                failures.append(
                    f"[SEMANTIC:{span.category}] Core technical entity '{canon}' was omitted (expected {expected}x, found 0x)."
                )
                audit.append({"entity": canon, "level": "semantic", "expected": expected, "actual": 0, "status": "fail", "detail": "omitted"})
            elif _PRONOUN_REF_RE.search(candidate_text):
                uncertain.append(
                    f"[SEMANTIC:{span.category}] '{canon}' replaced by descriptive/pronoun reference; verify unambiguous meaning."
                )
                audit.append({"entity": canon, "level": "semantic", "expected": expected, "actual": 0, "status": "uncertain", "detail": "pronoun_ref_review"})
            else:
                failures.append(
                    f"[SEMANTIC:{span.category}] '{canon}' dropped without clear reference (expected {expected}x, found 0x)."
                )
                audit.append({"entity": canon, "level": "semantic", "expected": expected, "actual": 0, "status": "fail", "detail": "dropped"})
        else:
            # actual > expected for a SEMANTIC entity:
            # Catch misuse like "PDF.js files" / "PDF.js documents" when original only used PDF.js as a tool
            if re.search(rf"{re.escape(canon)}\s+(?:files?|documents?|uploads?)\b", candidate_text, re.IGNORECASE) and not re.search(
                rf"{re.escape(canon)}\s+(?:files?|documents?|uploads?)\b", original_text, re.IGNORECASE
            ):
                failures.append(
                    f"[SEMANTIC] Misattributed library as file format: '{canon} files/documents'."
                )
                audit.append({"entity": canon, "level": "semantic", "expected": expected, "actual": actual, "status": "fail", "detail": "misattributed_type"})
            elif actual > expected + 1:
                failures.append(
                    f"[SEMANTIC:{span.category}] Excess repetition of '{canon}' (expected {expected}x, found {actual}x)."
                )
                audit.append({"entity": canon, "level": "semantic", "expected": expected, "actual": actual, "status": "fail", "detail": "excess_repetition"})
            else:
                # +1 non-adjacent repetition (e.g. splitting a sentence to repeat subject cleanly): flag UNCERTAIN for review or allow if justified
                uncertain.append(
                    f"[SEMANTIC:{span.category}] '{canon}' count increased ({expected}x -> {actual}x); verify reference is justified."
                )
                audit.append({"entity": canon, "level": "semantic", "expected": expected, "actual": actual, "status": "uncertain", "detail": "count_increased"})

    status: GateStatus = "fail" if failures else ("uncertain" if uncertain else "pass")
    return EntityValidationOutcome(
        status=status,
        failures=failures,
        uncertain_reasons=uncertain,
        audit=audit,
    )


def check_entity_occurrence_counts(
    candidate_text: str,
    masked_obj: MaskedText,
    *,
    mode: str = "strict",
) -> list[str]:
    """Backward-compatible wrapper returning blocking entity failure messages."""
    outcome = validate_protected_entities(
        masked_obj.original, candidate_text, masked_obj, mode=mode
    )
    return outcome.failures


def restore_protected_spans(text: str, masked_obj: MaskedText) -> tuple[str, list[str]]:
    """Restore placeholders and clean harmless adjacent literal echoes."""
    repaired = normalize_placeholder_typos(text, masked_obj.mapping)
    restored = masked_obj.restore(repaired)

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

    outcome = validate_protected_entities(
        masked_obj.original, restored, masked_obj, mode="category_aware"
    )
    return restored, outcome.failures
