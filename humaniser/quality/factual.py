"""Mandatory Factual Validation hard gate with category-aware entity protection & qualifier checks (v3 + v4)."""

from __future__ import annotations

import re
from collections import Counter

from nltk.corpus import stopwords

from humaniser.config import HumaniserConfig
from humaniser.protect.masker import (
    _BRACKET_CITATION_RE,
    _KNOWN_TECH_RE,
    _NUMBER_UNIT_RE,
    _PAREN_CITATION_RE,
    _STAT_RE,
    check_placeholder_integrity,
    validate_protected_entities,
)
from humaniser.protect.unicode_norm import normalize_for_validation
from humaniser.quality.metrics import semantic_similarity
from humaniser.segment.splitter import split_sentences
from humaniser.stages.s1_hedging import ALL_HEDGE_PATTERN, hedge_density
from humaniser.structure.models import FactualValidationResult, GateStatus, MaskedText

_EN_STOPWORDS = set(stopwords.words("english"))

_MANDATORY_RE = re.compile(r"\b(must|shall|required|mandatory|obligatory)\b", re.IGNORECASE)
_OPTIONAL_RE = re.compile(r"\b(optional|optionally|may\s+optionally)\b", re.IGNORECASE)
_WEAK_MODAL_RE = re.compile(r"\b(may|might|could|optionally)\b", re.IGNORECASE)

_NEGATION_RE = re.compile(
    r"\b(not|never|cannot|can't|no|none|without|neither|nor|unless|skips?|bypasses?|avoids?|fails?|"
    r"unable|non-production|rather\s+than|instead\s+of|as\s+opposed\s+to)\b",
    re.IGNORECASE,
)

# Restrictive / scope qualifiers whose removal silently strengthens a claim (Audit Finding 5)
_SCOPE_QUALIFIER_GROUPS: list[tuple[str, re.Pattern[str]]] = [
    ("restrictive_only", re.compile(r"\b(only|merely|solely|exclusively|just)\b", re.IGNORECASE)),
    ("temporal_so_far", re.compile(r"\b(so\s+far|currently|at\s+its\s+current|at\s+present|still|for\s+now)\b", re.IGNORECASE)),
    ("uncertainty_may", re.compile(r"\b(may|might|could|likely|probably|possibly|potentially)\b", re.IGNORECASE)),
    ("partial_scope", re.compile(r"\b(primarily|mainly|partially|in\s+part|mostly|for\s+small\s+businesses)\b", re.IGNORECASE)),
]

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

_LIMITATION_CUES_RE = re.compile(
    r"\b("
    r"limitation|limitations|prototype|not\s+production|depends?\s+on|degrades?|"
    r"fails?|still\s+trigger|needs?\s+further|requires?\s+further|cannot|can't|unable|challenging|"
    r"trade-offs?|caveat|constraint|constraints|edge\s+cases?|manual\s+review|"
    r"human\s+review|low-contrast|blurry|difficult|narrow|restricted"
    r")\b",
    re.IGNORECASE,
)

_HALLUCINATED_TOC_RE = re.compile(
    r"\b("
    r"table\s+of\s+contents|this\s+(?:chapter|section)\s+(?:outlines|covers|introduces|discusses|presents)|"
    r"as\s+listed\s+in\s+the\s+contents|section\s+\d+\s+(?:outlines|covers|discusses)|"
    r"chapter\s+\d+\s+(?:outlines|covers|discusses)"
    r")\b",
    re.IGNORECASE,
)


def _extract_citations(text: str, *, reference_text: str | None = None) -> Counter[str]:
    norm = normalize_for_validation(text, reference_text=reference_text)
    hits = _PAREN_CITATION_RE.findall(norm) + _BRACKET_CITATION_RE.findall(norm)
    return Counter(re.sub(r"\s+", " ", h.strip()) for h in hits)


def _extract_numbers(text: str, *, reference_text: str | None = None) -> Counter[str]:
    norm = normalize_for_validation(text, reference_text=reference_text)
    no_cit = _PAREN_CITATION_RE.sub("", norm)
    no_cit = _BRACKET_CITATION_RE.sub("", no_cit)
    stats = _STAT_RE.findall(no_cit)
    nums = _NUMBER_UNIT_RE.findall(no_cit)
    return Counter(re.sub(r"\s+", " ", n.strip()) for n in (stats + nums) if n.strip())


def _extract_content_terms(text: str) -> set[str]:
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


def _check_contradictions(
    original: str,
    candidate: str,
    *,
    skip_temporal_antonyms: bool = False,
) -> list[str]:
    issues: list[str] = []
    orig_negs = _NEGATION_RE.findall(original)
    cand_negs = _NEGATION_RE.findall(candidate)

    if len(orig_negs) > 0 and len(cand_negs) == 0:
        issues.append(
            f"Negation polarity dropped (original contained {sorted({n.lower() for n in orig_negs})}, candidate has none)."
        )
    elif len(orig_negs) == 0 and len(cand_negs) > 0:
        hard_added = [n.lower() for n in cand_negs if n.lower() in ("not", "never", "cannot", "no", "without")]
        if hard_added:
            issues.append(
                f"Candidate introduced negation ({sorted(set(hard_added))}) absent from original."
            )

    orig_low = set(re.findall(r"[a-z]+", original.lower()))
    cand_low = set(re.findall(r"[a-z]+", candidate.lower()))
    for a, b in _DIRECTION_ANTONYMS:
        # In V4, true directed temporal order (A before B <-> B after A) is validated by semantic/graph.py
        if skip_temporal_antonyms and (a, b) == ("before", "after"):
            continue
        if a in orig_low and a not in cand_low and b in cand_low and b not in orig_low:
            issues.append(f"Directional contradiction: '{a}' flipped to '{b}'.")
        elif b in orig_low and b not in cand_low and a in cand_low and a not in orig_low:
            issues.append(f"Directional contradiction: '{b}' flipped to '{a}'.")

    if "<" in original and "<" not in candidate and ">" in candidate and ">" not in original:
        issues.append("Inequality sign flipped from '<' to '>'.")
    if ">" in original and ">" not in candidate and "<" in candidate and "<" not in original:
        issues.append("Inequality sign flipped from '>' to '<'.")

    return issues


_INTENT_FRAME_RE = re.compile(
    r"\b(?:is|are|was|were)\s+(?:intended|designed|meant|expected|planned|supposed|proposed)\s+to\b|"
    r"\b(?:aims?|seeks?|attempts?|tries?|plans?|intends?|proposes?)\s+to\b|"
    r"\b(?:intended|designed|meant)\s+(?:as|for)\b",
    re.IGNORECASE,
)
_PURPOSE_CUE_RE = re.compile(
    r"\b(?:intended|designed|meant|planned|supposed|proposed|aims?|seeks?|attempts?|tries?|plans?|intends?|"
    r"goal|purpose|objective|designed\s+for|intended\s+for|for\s+the\s+purpose\s+of|future\s+work)\b|"
    r"\bexpected\s+to\b",
    re.IGNORECASE,
)
_COND_NECESSITY_RE = re.compile(
    r"\b(?:would|could|might)\s+(?:need\s+to|have\s+to|require|be\s+required\s+to)\b|"
    r"\b(?:would|could)\s+(?:compare|record|include|evaluate|measure|verify|test|support)\b",
    re.IGNORECASE,
)
_STRICT_MANDATORY_RE = re.compile(r"\b(?:must|shall|mandatory|obligatory)\b", re.IGNORECASE)
_PROPOSED_HYP_RE = re.compile(
    r"\b(?:proposed|hypothetical|conceptual|illustrative|prototype|planned|future\s+implementation|not\s+observed)\b",
    re.IGNORECASE,
)
_IMPLEMENTED_CLAIMS_RE = re.compile(
    r"\b(?:implemented\s+in\s+practice|deployed|in\s+production|observed\s+results|actual\s+results|verified\s+in\s+practice)\b",
    re.IGNORECASE,
)
_RECOMMEND_RE = re.compile(r"\b(?:should|recommended|advised|ought\s+to|preferable)\b", re.IGNORECASE)
_POSSIBILITY_MODAL_RE = re.compile(
    r"\b(?:may|might|could|possibly|potentially|likely|probably|perhaps|appears?\s+to|seems?\s+to|suggests?\s+that)\b",
    re.IGNORECASE,
)
_CERTAINTY_ESCALATION_RE = re.compile(
    r"\b(?:will|always|guarantees?|guaranteed|proves?|definitely|certainly|inevitably)\b",
    re.IGNORECASE,
)
_CONDITIONAL_MARKER_RE = re.compile(
    r"\b(?:would|could|might|may|if|unless|whether|hypothetical|proposed|planned|future|intended|not\s+observed)\b",
    re.IGNORECASE,
)


def _check_epistemic_and_modality_shifts(
    original: str,
    candidate: str,
) -> tuple[list[str], list[str]]:
    """Detect intent-to-assertion, conditional-to-mandatory, proposed-to-implemented, and epistemic drift (V5.1)."""
    issues: list[str] = []
    uncertain: list[str] = []

    # 1. Intent / design-goal turned into flat asserted reality ("is intended to isolate" -> "isolates")
    if _INTENT_FRAME_RE.search(original):
        orig_intent_sents = [s for s in split_sentences(original) if _INTENT_FRAME_RE.search(s)]
        if orig_intent_sents and not _PURPOSE_CUE_RE.search(candidate):
            issues.append(
                "Intent/goal modality shifted into asserted fact: original stated intent/design goal "
                "('intended/designed/aims to'), which disappeared in candidate."
            )

    # 2. Conditional / hypothetical necessity turned into mandatory requirement ("would need to record" -> "must record")
    orig_strict_mand = len(_STRICT_MANDATORY_RE.findall(original))
    cand_strict_mand = len(_STRICT_MANDATORY_RE.findall(candidate))
    if _COND_NECESSITY_RE.search(original):
        if not _COND_NECESSITY_RE.search(candidate) and cand_strict_mand > orig_strict_mand:
            issues.append(
                "Conditional/hypothetical necessity ('would need to/could...') escalated into a mandatory requirement ('must/shall')."
            )
        elif not _CONDITIONAL_MARKER_RE.search(candidate):
            issues.append(
                "Hypothetical/conditional statement ('would/could...') converted into categorical indicative assertion."
            )

    # 3. Proposed / hypothetical / prototype status turned into implemented / observed reality
    orig_prop = {m.group(0).lower() for m in _PROPOSED_HYP_RE.finditer(original)}
    cand_prop = {m.group(0).lower() for m in _PROPOSED_HYP_RE.finditer(candidate)}
    if orig_prop and not cand_prop:
        issues.append(
            f"Proposed/hypothetical framing ({', '.join(sorted(orig_prop)[:3])}) dropped, altering implementation status."
        )
    if orig_prop:
        orig_impl = {m.group(0).lower() for m in _IMPLEMENTED_CLAIMS_RE.finditer(original)}
        cand_impl = {m.group(0).lower() for m in _IMPLEMENTED_CLAIMS_RE.finditer(candidate)}
        new_impl = cand_impl - orig_impl
        if new_impl:
            issues.append(
                f"Introduced implemented/observed claim ({', '.join(sorted(new_impl))}) on a proposed/hypothetical source."
            )

    # 4. Recommendation ("should/recommended") or optional capability ("can/is able to") escalated to mandatory requirement ("must/shall")
    if _RECOMMEND_RE.search(original) and not _RECOMMEND_RE.search(candidate) and cand_strict_mand > orig_strict_mand:
        issues.append(
            "Advisory recommendation ('should/recommended') escalated into mandatory requirement ('must/shall')."
        )
    elif (
        re.search(r"\b(?:can|is\s+able\s+to|are\s+able\s+to|optionally)\b", original, re.IGNORECASE)
        and cand_strict_mand > orig_strict_mand
        and not re.search(r"\b(?:must|shall|required|mandatory|needs?\s+to|has\s+to|have\s+to)\b", original, re.IGNORECASE)
    ):
        issues.append(
            "Capability/optional statement ('can/is able to') escalated into mandatory requirement ('must/shall')."
        )

    # 5. Possibility / epistemic uncertainty turned into categorical certainty
    if _POSSIBILITY_MODAL_RE.search(original) and not _POSSIBILITY_MODAL_RE.search(candidate):
        orig_cert = len(_CERTAINTY_ESCALATION_RE.findall(original))
        cand_cert = len(_CERTAINTY_ESCALATION_RE.findall(candidate))
        if cand_cert > orig_cert:
            issues.append(
                "Epistemic possibility ('may/might/could/likely') escalated into categorical certainty ('will/always/guarantees')."
            )
        else:
            uncertain.append(
                "Possibility/epistemic qualification was removed; verify claim certainty did not increase."
            )

    return issues, uncertain


def _check_altered_certainty_and_limitations(
    original: str,
    candidate: str,
    section_title: str,
    config: HumaniserConfig,
) -> tuple[list[str], list[str]]:
    """Return (blocking_issues, uncertain_review_reasons) for certainty, qualifiers, and limitations."""
    issues: list[str] = []
    uncertain: list[str] = []

    orig_lims = {m.group(0).lower() for m in _LIMITATION_CUES_RE.finditer(original)}
    cand_lims = {m.group(0).lower() for m in _LIMITATION_CUES_RE.finditer(candidate)}
    if orig_lims and not cand_lims:
        issues.append(
            f"Missing limitation/caveat: original stated constraints ({', '.join(sorted(orig_lims)[:3])}) "
            "that disappeared in candidate."
        )

    if "not production" in original.lower() and not re.search(
        r"\b(not|rather\s+than|instead\s+of|non-production)\b", candidate.lower()
    ):
        issues.append("Dropped 'not production' prototype boundary limitation.")

    # Preserve unmet-precondition modality: 'Until X, Y' presupposes NOT X yet; turning it into 'Because X, Y' flips truth!
    if re.search(r"\buntil\b", original, re.IGNORECASE) and not re.search(
        r"\b(?:until|before|not\s+yet|do\s+not|does\s+not|cannot|lack|lacks|lacking|pending|unless|without)\b",
        candidate,
        re.IGNORECASE,
    ):
        issues.append(
            "Dropped unmet-precondition cue ('until'): candidate altered whether the precondition currently holds."
        )

    # Check REMOVED scope/certainty qualifiers (Audit Finding 5: e.g. dropping 'only', 'so far', 'may', 'likely')
    for group_name, pat in _SCOPE_QUALIFIER_GROUPS:
        orig_hits = {m.group(0).lower() for m in pat.finditer(original)}
        cand_hits = {m.group(0).lower() for m in pat.finditer(candidate)}
        if orig_hits and not cand_hits:
            if group_name in ("restrictive_only", "temporal_so_far"):
                issues.append(
                    f"Removed scope qualifier ({group_name}: {', '.join(sorted(orig_hits))}), strengthening the claim."
                )
            else:
                uncertain.append(
                    f"Qualifier group '{group_name}' ({', '.join(sorted(orig_hits))}) was dropped; verify certainty did not shift."
                )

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

    mod_issues, mod_uncertain = _check_epistemic_and_modality_shifts(original, candidate)
    issues.extend(mod_issues)
    uncertain.extend(mod_uncertain)

    return issues, uncertain


# Narrow nonessential rhetorical/meta introductory frames that carry zero factual content.
# NEVER strips negations, modals, quantifiers, exceptions, conditions, qualifiers, numbers, or factual claims!
_NONESSENTIAL_LEAD_FRAME_RE = re.compile(
    r"^(?:(?:in\s+today's\s+(?:rapidly\s+evolving|fast-paced|modern)\s+[a-z\-]+\s+landscape,?\s*)|"
    r"(?:furthermore|moreover|additionally|in\s+essence|overall),?\s*|"
    r"(?:it\s+is\s+(?:important|worth|crucial|essential|interesting)\s+to\s+note\s+that\s+)|"
    r"(?:it\s+(?:can|may|should)\s+be\s+(?:noted|seen|observed)\s+that\s+))+",
    re.IGNORECASE,
)
_EMPTY_ROLE_SHELL_RE = re.compile(
    r"\bplays?\s+a\s+(?:crucial|pivotal|vital|key|important)\s+role\s+in\s+([a-z]+ing)\b",
    re.IGNORECASE,
)
_EMPTY_UTIL_SHELL_RE = re.compile(
    r"\b(?:is|are|was|were)\s+(?:utilized|employed)\s+to\b",
    re.IGNORECASE,
)
_WORDY_CONNECTOR_RES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bdue\s+to\s+the\s+fact\s+that\b", re.IGNORECASE), "because"),
    (re.compile(r"\bin\s+order\s+to\b", re.IGNORECASE), "to"),
]


def strip_nonessential_discourse_frame(text: str) -> str:
    """Remove purely empty meta-rhetorical shells to expose the core factual claim."""
    t = text.strip()
    prev = None
    while prev != t:
        prev = t
        t = _NONESSENTIAL_LEAD_FRAME_RE.sub("", t).strip()
    t = _EMPTY_ROLE_SHELL_RE.sub(r"helps in \1", t)
    t = _EMPTY_UTIL_SHELL_RE.sub("used to", t)
    for pat, repl in _WORDY_CONNECTOR_RES:
        t = pat.sub(repl, t)
    if t and t[0].islower():
        t = t[0].upper() + t[1:]
    return t


def _check_omitted_claims_and_additions(
    original: str,
    candidate: str,
    config: HumaniserConfig,
) -> tuple[list[str], list[str]]:
    omitted: list[str] = []
    additions: list[str] = []

    orig_terms = _extract_content_terms(original)
    cand_terms = _extract_content_terms(candidate)
    if orig_terms:
        def _recall(src_terms: set[str]) -> float:
            if not src_terms:
                return 1.0
            ov = len(src_terms & cand_terms) / len(src_terms)
            s_stems = {t[:5] for t in src_terms}
            c_stems = {t[:5] for t in cand_terms}
            st_ov = len(s_stems & c_stems) / len(s_stems)
            return max(ov, st_ov)

        effective_recall = _recall(orig_terms)
        # Do not falsely penalize legitimate conciseness edits that strip ONLY empty meta-rhetorical shells!
        orig_core_text = " ".join(
            strip_nonessential_discourse_frame(s) for s in split_sentences(original)
        ).strip()
        if orig_core_text and orig_core_text != original.strip():
            orig_core_terms = _extract_content_terms(orig_core_text)
            if orig_core_terms and len(orig_core_terms) < len(orig_terms):
                effective_recall = max(effective_recall, _recall(orig_core_terms))

        if effective_recall < config.min_claim_coverage:
            missing_sample = sorted(orig_terms - cand_terms)[:6]
            omitted.append(
                f"Low factual claim coverage ({effective_recall:.2f} < {config.min_claim_coverage:.2f}); "
                f"potentially omitted concepts: {', '.join(missing_sample)}."
            )

    orig_tech = {m.group(0) for m in _KNOWN_TECH_RE.finditer(original)}
    cand_tech = {m.group(0) for m in _KNOWN_TECH_RE.finditer(candidate)}
    invented_tech = cand_tech - orig_tech
    if invented_tech:
        additions.append(
            f"Unsupported technical entities added: {', '.join(sorted(invented_tech))}."
        )

    orig_nums = _extract_numbers(original, reference_text=original)
    cand_nums = _extract_numbers(candidate, reference_text=original)
    invented_nums = [n for n, cnt in cand_nums.items() if cnt > orig_nums.get(n, 0)]
    if invented_nums:
        additions.append(
            f"Unsupported/extra numbers added: {', '.join(invented_nums[:5])}."
        )

    orig_cits = _extract_citations(original, reference_text=original)
    cand_cits = _extract_citations(candidate, reference_text=original)
    invented_cits = [c for c, cnt in cand_cits.items() if cnt > orig_cits.get(c, 0)]
    if invented_cits:
        additions.append(
            f"Unsupported/extra citations added: {', '.join(invented_cits[:4])}."
        )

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
    *,
    raw_before_restore: str | None = None,
) -> FactualValidationResult:
    """Run mandatory factual validation against the ORIGINAL source paragraph.

    Supports both `category_aware` (STRICT/SEMANTIC/FLEXIBLE) and backward-compatible `strict` mode.
    """
    # 1. Separate placeholder integrity check
    placeholder_errors = (
        check_placeholder_integrity(raw_before_restore, masked_obj)
        if raw_before_restore is not None
        else []
    )

    # Identity validation rule: identical original and candidate MUST pass all relative factual checks!
    if not placeholder_errors and original.strip() == candidate.strip():
        return FactualValidationResult(
            passed=True,
            status="pass",
            semantic_similarity=1.0,
            similarity_method="identity",
        )

    # 2. Category-aware (or strict) protected entity validation (with safe Unicode comparison normalization)
    norm_orig = normalize_for_validation(original)
    norm_cand = normalize_for_validation(candidate, reference_text=original)

    ent_outcome = validate_protected_entities(
        original,
        candidate,
        masked_obj,
        mode=config.entity_protection_mode,
    )
    entity_mismatches = list(ent_outcome.failures)
    uncertain_reasons = list(ent_outcome.uncertain_reasons)

    # 3. Citations & numbers (STRICT, normalized against synthetic U+202F/U+2011 artifacts)
    orig_cits = _extract_citations(norm_orig, reference_text=original)
    cand_cits = _extract_citations(norm_cand, reference_text=original)
    missing_citations = [
        f"{c} (expected {cnt}x, found {cand_cits.get(c, 0)}x)"
        for c, cnt in orig_cits.items()
        if cand_cits.get(c, 0) != cnt
    ]

    orig_nums = _extract_numbers(norm_orig, reference_text=original)
    cand_nums = _extract_numbers(norm_cand, reference_text=original)
    missing_numbers = [
        f"{n} (expected {cnt}x, found {cand_nums.get(n, 0)}x)"
        for n, cnt in orig_nums.items()
        if cand_nums.get(n, 0) < cnt
    ]
    # Also flag fabricated multi-digit / decimal / percentage quantities absent from original
    for n, cnt in cand_nums.items():
        if orig_nums.get(n, 0) == 0 and (len(n) >= 2 or "." in n or "%" in n):
            # Ignore simple cardinal spelled-out conversions (e.g. 'ten' -> '10')
            missing_numbers.append(f"fabricated numerical value '{n}' absent from original")

    changed_requirements = _check_changed_requirements(norm_orig, norm_cand)
    contradictions = _check_contradictions(
        norm_orig, norm_cand, skip_temporal_antonyms=(config.engine in ("v4", "v6"))
    )
    altered_certainty, cert_uncertain = _check_altered_certainty_and_limitations(
        norm_orig, norm_cand, section_title, config
    )
    uncertain_reasons.extend(cert_uncertain)

    omitted_claims, unsupported_additions = _check_omitted_claims_and_additions(
        norm_orig, norm_cand, config
    )

    # 4. DOCX plain-text markup & grammatical perspective safeguards (from blind human audit PAIR-32 / PAIR-38)
    format_artifacts: list[str] = []
    for label, pat in (
        ("LaTeX math ($...$)", r"\$[A-Za-z\\][^$\n]{0,45}\$"),
        ("Markdown bold (**...**)", r"\*\*[^*\n]{1,60}\*\*"),
        ("Markdown code (`...`)", r"`[^`\n]{1,60}`"),
    ):
        if re.search(pat, candidate) and not re.search(pat, original):
            format_artifacts.append(f"Introduced raw {label} formatting absent from source DOCX text.")

    perspective_drifts: list[str] = []
    if config.preserve_third_person_voice:
        fp_src_re = re.compile(r"\b(we|our|ours|us|i|my)\b", re.IGNORECASE)
        fp_cand_re = re.compile(r"\b(we|our|ours|us)\b", re.IGNORECASE)
        if not fp_src_re.search(original):
            added_fp = sorted({m.group(0).lower() for m in fp_cand_re.finditer(candidate)})
            if added_fp:
                perspective_drifts.append(
                    f"Introduced unprompted first-person perspective ({', '.join(added_fp)}) into third-person prose."
                )

    sim, sim_method = semantic_similarity(original, candidate, config)

    failures: list[str] = []
    failures.extend(f"[placeholder] {e}" for e in placeholder_errors)
    failures.extend(f"[entity] {e}" for e in entity_mismatches)
    failures.extend(f"[citation] {e}" for e in missing_citations)
    failures.extend(f"[number] {e}" for e in missing_numbers)
    failures.extend(f"[requirement] {e}" for e in changed_requirements)
    failures.extend(f"[contradiction] {e}" for e in contradictions)
    failures.extend(f"[certainty] {e}" for e in altered_certainty)
    failures.extend(f"[omitted_claim] {e}" for e in omitted_claims)
    failures.extend(f"[unsupported_addition] {e}" for e in unsupported_additions)
    failures.extend(f"[format_artifact] {e}" for e in format_artifacts)
    failures.extend(f"[perspective] {e}" for e in perspective_drifts)

    effective_sim_floor = (
        config.min_semantic_similarity
        if sim_method == "embeddings"
        else min(config.min_semantic_similarity, 0.35)
    )
    if sim < effective_sim_floor:
        failures.append(
            f"[semantic_floor] similarity {sim:.2f} ({sim_method}) < {effective_sim_floor:.2f}"
        )

    status: GateStatus = "fail" if failures else ("uncertain" if uncertain_reasons else "pass")
    return FactualValidationResult(
        passed=(len(failures) == 0),
        status=status,
        failures=failures,
        uncertain_reasons=uncertain_reasons,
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
