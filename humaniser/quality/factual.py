"""Mandatory Factual Validation hard gate — strictly separate from stylistic quality (Amendments 1, 4, 6, 9, 12)."""

from __future__ import annotations

import re
from collections import Counter

from nltk.corpus import stopwords

from humaniser.config import HumaniserConfig
from humaniser.protect.masker import (
    _KNOWN_TECH_RE,
    _NUMBER_UNIT_RE,
    _PAREN_CITATION_RE,
    _BRACKET_CITATION_RE,
    _STAT_RE,
    check_entity_occurrence_counts,
)
from humaniser.quality.metrics import semantic_similarity
from humaniser.segment.splitter import split_sentences
from humaniser.stages.s1_hedging import ALL_HEDGE_PATTERN, hedge_density
from humaniser.structure.models import FactualValidationResult, MaskedText

_EN_STOPWORDS = set(stopwords.words("english"))

_LEAKED_PLACEHOLDER_RE = re.compile(r"\[{1,2}\s*P\d{3}\s*\]{1,2}")

# Requirement modality tokens
_MANDATORY_RE = re.compile(r"\b(must|shall|required|mandatory|obligatory)\b", re.IGNORECASE)
_OPTIONAL_RE = re.compile(r"\b(optional|optionally|may\s+optionally)\b", re.IGNORECASE)
_WEAK_MODAL_RE = re.compile(r"\b(may|might|could|optionally)\b", re.IGNORECASE)

# Negation / exclusion polarity tokens
_NEGATION_RE = re.compile(
    r"\b(not|never|cannot|can't|no|none|without|neither|nor|skips?|bypasses?|fails?|unable|non-production|rather\s+than|instead\s+of|as\s+opposed\s+to)\b",
    re.IGNORECASE,
)

# Directional / comparative antonym pairs
_DIRECTION_ANTONYMS: list[tuple[str, str]] = [
    ("below", "above"),
    ("under", "over"),
    ("less", "more"),
    ("lower", "higher"),
    ("fewer", "greater"),
    ("before", "after"),
    ("increase", "decrease"),
    ("increases", "decreases"),
    ("reduce", "increase"),
    ("reduces", "increases"),
    ("faster", "slower"),
    ("drops", "rises"),
    ("degrades", "improves"),
    ("smaller", "larger"),
]

# Limitation / caveat indicators (prevents FinBotics V2 "missing limitations" regression!)
_LIMITATION_CUES_RE = re.compile(
    r"\b("
    r"limitation|limitations|prototype|not\s+production|depends?\s+on|degrades?|"
    r"fails?|still\s+trigger|needs?\s+further|requires?\s+further|cannot|challenging|"
    r"trade-offs?|caveat|constraint|constraints|edge\s+cases?|manual\s+review|"
    r"human\s+review|low-contrast|blurry|difficult|narrow|restricted"
    r")\b",
    re.IGNORECASE,
)

# Hallucinated Table-of-Contents / section meta-descriptions (FinBotics V2 regression!)
_HALLUCINATED_TOC_RE = re.compile(
    r"\b("
    r"table\s+of\s+contents|this\s+(?:chapter|section)\s+(?:outlines|covers|introduces|discusses|presents)|"
    r"as\s+listed\s+in\s+the\s+contents|section\s+\d+\s+(?:outlines|covers|discusses)|"
    r"chapter\s+\d+\s+(?:outlines|covers|discusses)"
    r")\b",
    re.IGNORECASE,
)

# Duplicated adjacent library / acronym / technical noun check (FinBotics V2 regression!)
_ADJACENT_DUP_TECH_RE = re.compile(
    r"\b([A-Za-z][A-Za-z0-9.]*(?:OCR|CV|XML|PDF|API|SQL|GST|js|Prime|Botics))\s+\1\b",
    re.IGNORECASE,
)


def _extract_citations(text: str) -> Counter[str]:
    hits = _PAREN_CITATION_RE.findall(text) + _BRACKET_CITATION_RE.findall(text)
    return Counter(h.strip() for h in hits)


def _extract_numbers(text: str) -> Counter[str]:
    # Extract normalized numeric cores (ignoring citations already checked)
    no_cit = _PAREN_CITATION_RE.sub("", text)
    no_cit = _BRACKET_CITATION_RE.sub("", no_cit)
    stats = _STAT_RE.findall(no_cit)
    nums = _NUMBER_UNIT_RE.findall(no_cit)
    return Counter(n.strip() for n in (stats + nums) if n.strip())


def _extract_content_terms(text: str) -> set[str]:
    """Extract normalized core content words (nouns/verbs/adjectives >= 4 chars) for claim coverage."""
    tokens = re.findall(r"[A-Za-z]{4,}", text.lower())
    return {t for t in tokens if t not in _EN_STOPWORDS}


def _check_changed_requirements(original: str, candidate: str) -> list[str]:
    issues: list[str] = []
    orig_mand = len(_MANDATORY_RE.findall(original))
    cand_mand = len(_MANDATORY_RE.findall(candidate))
    orig_opt = len(_OPTIONAL_RE.findall(original))
    cand_opt = len(_OPTIONAL_RE.findall(candidate))
    cand_weak = len(_WEAK_MODAL_RE.findall(candidate))
    orig_weak = len(_WEAK_MODAL_RE.findall(original))

    if orig_mand > 0 and cand_mand == 0 and cand_weak > orig_weak:
        issues.append(
            "Mandatory requirement ('must'/'shall'/'required') was weakened into optional/tentative wording."
        )
    if orig_opt > 0 and cand_opt == 0 and cand_mand > orig_mand:
        issues.append(
            "Optional behavior was erroneously turned into a mandatory requirement ('must'/'shall')."
        )
    return issues


def _check_contradictions(original: str, candidate: str) -> list[str]:
    issues: list[str] = []
    orig_negs = _NEGATION_RE.findall(original)
    cand_negs = _NEGATION_RE.findall(candidate)

    # Strong polarity flip: original explicitly negates a claim, candidate removes all negation
    if len(orig_negs) > 0 and len(cand_negs) == 0:
        issues.append(
            f"Negation polarity dropped (original contained {sorted({n.lower() for n in orig_negs})}, candidate has none)."
        )
    elif len(orig_negs) == 0 and len(cand_negs) > 0:
        # Allow benign 'bypass'/'skip' only if original implied it; flag direct 'not'/'never'/'cannot'
        hard_added = [n.lower() for n in cand_negs if n.lower() in ("not", "never", "cannot", "no", "without")]
        if hard_added:
            issues.append(
                f"Candidate introduced negation ({sorted(set(hard_added))}) absent from original."
            )

    # Comparative direction flips (e.g. "below 150 dpi" -> "above 150 dpi")
    orig_low = set(re.findall(r"[a-z]+", original.lower()))
    cand_low = set(re.findall(r"[a-z]+", candidate.lower()))
    for a, b in _DIRECTION_ANTONYMS:
        if a in orig_low and a not in cand_low and b in cand_low and b not in orig_low:
            issues.append(f"Directional contradiction: '{a}' flipped to '{b}'.")
        elif b in orig_low and b not in cand_low and a in cand_low and a not in orig_low:
            issues.append(f"Directional contradiction: '{b}' flipped to '{a}'.")

    # Symbol inequality flip (< vs >)
    if "<" in original and "<" not in candidate and ">" in candidate and ">" not in original:
        issues.append("Inequality sign flipped from '<' to '>'.")
    if ">" in original and ">" not in candidate and "<" in candidate and "<" not in original:
        issues.append("Inequality sign flipped from '>' to '<'.")

    return issues


def _check_altered_certainty_and_limitations(
    original: str,
    candidate: str,
    section_title: str,
    config: HumaniserConfig,
) -> list[str]:
    issues: list[str] = []

    # 1. Missing limitations / prototype caveats (FinBotics V2 regression!)
    orig_lims = {m.group(0).lower() for m in _LIMITATION_CUES_RE.finditer(original)}
    cand_lims = {m.group(0).lower() for m in _LIMITATION_CUES_RE.finditer(candidate)}
    if orig_lims and not cand_lims:
        issues.append(
            f"Missing limitation/caveat: original stated constraints ({', '.join(sorted(orig_lims)[:3])}) "
            "that disappeared in candidate."
        )

    # Specifically guard "not production" / "college prototype" scope claims
    if "not production" in original.lower() and not re.search(
        r"\b(not|rather\s+than|instead\s+of|non-production)\b", candidate.lower()
    ):
        issues.append("Dropped 'not production' prototype boundary limitation.")

    # 2. Section-inappropriate hedging added to factual engineering/methodology sections
    orig_hedges = {m.group(0).lower() for m in ALL_HEDGE_PATTERN.finditer(original)}
    cand_hedges = {m.group(0).lower() for m in ALL_HEDGE_PATTERN.finditer(candidate)}
    added_hedges = cand_hedges - orig_hedges
    if not config.section_allows_hedging(section_title) and added_hedges:
        issues.append(
            f"Altered certainty in factual section '{section_title or 'Body'}': added hedges {sorted(added_hedges)}."
        )
    elif config.section_allows_hedging(section_title):
        cand_hd = hedge_density(split_sentences(candidate))
        orig_hd = hedge_density(split_sentences(original))
        if cand_hd > max(config.hedge_density_max, orig_hd + 0.15, 0.25):
            issues.append(
                f"Excessive certainty shift in '{section_title}': hedge density {cand_hd*100:.0f}% exceeds 0-10% target."
            )

    return issues


def _check_omitted_claims_and_additions(
    original: str,
    candidate: str,
    config: HumaniserConfig,
) -> tuple[list[str], list[str]]:
    omitted: list[str] = []
    additions: list[str] = []

    # 1. Claim content recall (guards against silently dropping clauses/sentences)
    orig_terms = _extract_content_terms(original)
    cand_terms = _extract_content_terms(candidate)
    if orig_terms:
        overlap = len(orig_terms & cand_terms) / len(orig_terms)
        # Also allow shorter stem overlap (first 5 chars) so morphologic edits ('extracts' -> 'extraction') count
        orig_stems = {t[:5] for t in orig_terms}
        cand_stems = {t[:5] for t in cand_terms}
        stem_overlap = len(orig_stems & cand_stems) / len(orig_stems)
        effective_recall = max(overlap, stem_overlap)
        if effective_recall < config.min_claim_coverage:
            missing_sample = sorted(orig_terms - cand_terms)[:6]
            omitted.append(
                f"Low factual claim coverage ({effective_recall:.2f} < {config.min_claim_coverage:.2f}); "
                f"potentially omitted concepts: {', '.join(missing_sample)}."
            )

    # 2. Unsupported new technical libraries/tools not present in original
    orig_tech = {m.group(0) for m in _KNOWN_TECH_RE.finditer(original)}
    cand_tech = {m.group(0) for m in _KNOWN_TECH_RE.finditer(candidate)}
    invented_tech = cand_tech - orig_tech
    if invented_tech:
        additions.append(
            f"Unsupported technical entities added: {', '.join(sorted(invented_tech))}."
        )

    # 3. Unsupported new numbers/stats not present in original
    orig_nums = _extract_numbers(original)
    cand_nums = _extract_numbers(candidate)
    invented_nums = [n for n, cnt in cand_nums.items() if cnt > orig_nums.get(n, 0)]
    if invented_nums:
        additions.append(
            f"Unsupported/extra numbers added: {', '.join(invented_nums[:5])}."
        )

    # 4. Unsupported new citations not present in original
    orig_cits = _extract_citations(original)
    cand_cits = _extract_citations(candidate)
    invented_cits = [c for c, cnt in cand_cits.items() if cnt > orig_cits.get(c, 0)]
    if invented_cits:
        additions.append(
            f"Unsupported/extra citations added: {', '.join(invented_cits[:4])}."
        )

    # 5. Hallucinated TOC / section meta-descriptions (FinBotics V2 regression!)
    if not _HALLUCINATED_TOC_RE.search(original) and _HALLUCINATED_TOC_RE.search(candidate):
        hit = _HALLUCINATED_TOC_RE.search(candidate)
        additions.append(
            f"Hallucinated TOC/section description introduced: '{hit.group(0) if hit else ''}'."
        )

    return omitted, additions


def validate_factual_consistency(
    original: str,
    candidate: str,
    masked_obj: MaskedText,
    section_title: str,
    config: HumaniserConfig,
) -> FactualValidationResult:
    """Run ALL mandatory factual validation checks against the ORIGINAL source paragraph (Amendments 1, 4, 6, 9).

    Embedding similarity alone NEVER determines acceptance: every factual pillar must pass.
    """
    placeholder_errors: list[str] = []
    leaked = _LEAKED_PLACEHOLDER_RE.findall(candidate)
    if leaked:
        placeholder_errors.append(f"Leaked placeholder tokens: {', '.join(leaked)}")

    # Amendment 4: Preserve exact expected occurrence count of every protected technical entity/literal
    entity_mismatches = check_entity_occurrence_counts(candidate, masked_obj)

    # Also catch duplicated adjacent technical names (FinBotics V2 regression!)
    dup_tech = _ADJACENT_DUP_TECH_RE.findall(candidate)
    for d in dup_tech:
        entity_mismatches.append(f"Duplicated technical entity: '{d} {d}'")

    # Explicit citation & number preservation checks
    orig_cits = _extract_citations(original)
    cand_cits = _extract_citations(candidate)
    missing_citations = [
        f"{c} (expected {cnt}x, found {cand_cits.get(c, 0)}x)"
        for c, cnt in orig_cits.items()
        if cand_cits.get(c, 0) != cnt
    ]

    orig_nums = _extract_numbers(original)
    cand_nums = _extract_numbers(candidate)
    missing_numbers = [
        f"{n} (expected {cnt}x, found {cand_nums.get(n, 0)}x)"
        for n, cnt in orig_nums.items()
        if cand_nums.get(n, 0) < cnt
    ]

    changed_requirements = _check_changed_requirements(original, candidate)
    contradictions = _check_contradictions(original, candidate)
    altered_certainty = _check_altered_certainty_and_limitations(
        original, candidate, section_title, config
    )
    omitted_claims, unsupported_additions = _check_omitted_claims_and_additions(
        original, candidate, config
    )

    sim, sim_method = semantic_similarity(original, candidate, config)

    failures: list[str] = []
    failures.extend(f"[placeholder] {e}" for e in placeholder_errors)
    failures.extend(f"[entity_count] {e}" for e in entity_mismatches)
    failures.extend(f"[citation] {e}" for e in missing_citations)
    failures.extend(f"[number] {e}" for e in missing_numbers)
    failures.extend(f"[requirement] {e}" for e in changed_requirements)
    failures.extend(f"[contradiction] {e}" for e in contradictions)
    failures.extend(f"[certainty] {e}" for e in altered_certainty)
    failures.extend(f"[omitted_claim] {e}" for e in omitted_claims)
    failures.extend(f"[unsupported_addition] {e}" for e in unsupported_additions)

    effective_sim_floor = (
        config.min_semantic_similarity
        if sim_method == "embeddings"
        else min(config.min_semantic_similarity, 0.35)
    )
    if sim < effective_sim_floor:
        failures.append(
            f"[semantic_floor] similarity {sim:.2f} ({sim_method}) < {effective_sim_floor:.2f}"
        )

    return FactualValidationResult(
        passed=(len(failures) == 0),
        failures=failures,
        placeholder_errors=placeholder_errors,
        entity_count_mismatches=entity_mismatches,
        missing_citations=missing_citations,
        missing_numbers=missing_numbers,
        omitted_claims=omitted_claims,
        unsupported_additions=unsupported_additions,
        changed_requirements=changed_requirements,
        altered_certainty=altered_certainty,
        contradictions=contradictions,
        semantic_similarity=sim,
        similarity_method=sim_method,
    )
