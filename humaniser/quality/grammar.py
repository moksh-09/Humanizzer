"""Context-sensitive academic grammatical evaluation using spaCy + linguistic rules (V5.1).

Replaces the saturated constant 0.94 regex check with real detection across 8 defect classes:
1. Duplicate determiners ('a the', 'the a')
2. Indefinite article phonological agreement ('a integrated' vs 'a URL', 'an XML', 'an hour')
3. Missing grammatical connectors ('data such CharlieCard IDs')
4. Subject-verb agreement (coordinated plural subjects, clear singular/plural mismatches)
5. Pronoun-number agreement ('its GPS reading ... sends them') & intra-sentence coordinated tense flips
6. Incomplete/dangling sentences (>6 words lacking finite verb, excluding headings/bullets/hanging clauses)
7. Punctuation defects (asymmetric hyphen spacing like 'Jan- March', doubled punctuation, unbalanced brackets)
8. Adjacent duplicate words, awkward constructions ('one-year of', 'more better'), and disallowed contractions

Explicitly protects academic/technical terminology, math expressions, citations, URLs, and code spans.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from nltk.corpus import wordnet as _wn

from humaniser.segment.splitter import split_sentences
from humaniser.semantic.decomposer import _load_spacy
from humaniser.stages.common import has_dangling_ending

Severity = Literal["major", "moderate", "minor"]

_SEVERITY_WEIGHTS: dict[Severity, float] = {
    "major": 0.16,
    "moderate": 0.10,
    "minor": 0.06,
}

# Pre-masking spans that must NEVER trigger spurious grammar/punctuation errors
_PREMASK_RE = re.compile(
    r"`[^`\n]+`"
    r"|https?://\S+|www\.\S+"
    r"|\[\[P\d{3}\]\]"
    r"|\[\d+(?:\s*[-–,]\s*\d+)*\]"
    r"|\((?:[A-Z][A-Za-z\-]+(?:\s+(?:et\s+al\.|&\s+[A-Z][A-Za-z\-]+|and\s+[A-Z][A-Za-z\-]+))?,?\s*\d{4}[a-z]?(?:;\s*)?)+\)"
    r"|\b(?:[A-Z]\.){2,}"
    r"|[A-Za-z0-9_]+\.(?:js|ts|py|xml|json|csv|pdf|docx|xlsx|html|css|sql|yaml|yml|md|io|ai|org|com|edu|gov|net|\d+[A-Za-z0-9_.]*)\b"
)

_DUP_WORD_RE = re.compile(r"\b([A-Za-z]{2,})\s+\1\b", re.IGNORECASE)
_DUP_DET_RE = re.compile(
    r"\b(?:a|an)\s+the\b|\bthe\s+(?:a|an)\b|\b(?:a|an)\s+(?:a|an)\b|"
    r"\bthe\s+(?:this|that|these|those)\b|\bthis\s+the\b",
    re.IGNORECASE,
)
_CONTRACTION_RE = re.compile(
    r"\b(?:can't|won't|don't|doesn't|didn't|isn't|aren't|wasn't|weren't|it's|that's|there's|they're|we're)\b",
    re.IGNORECASE,
)
_AWKWARD_RES: list[tuple[re.Pattern[str], str, Severity]] = [
    (
        re.compile(r"\b(?:one|two|three|four|five|six|ten)-(?:year|month|week|day|hour|minute|second)\s+of\b", re.IGNORECASE),
        "Hyphenated duration modifier used as noun before 'of' (prefer 'one year of' or drop 'of').",
        "moderate",
    ),
    (
        re.compile(r"\b(?:more\s+better|most\s+optimal|less\s+worse|can\s+able\s+to|will\s+able\s+to|despite\s+of|reason\s+is\s+because)\b", re.IGNORECASE),
        "Non-standard comparative or redundant modal/prepositional construction.",
        "major",
    ),
]

# Asymmetric hyphen spacing like "Jan- March" (never matches hanging coordinations like "input- and output-side")
_ASYM_HYPHEN_RE = re.compile(r"\b([A-Za-z]{2,})-\s+(?!and\b|or\b|to\b)([A-Za-z]{2,})\b")
_DOUBLE_PUNCT_RE = re.compile(r"(?:,,|;;|(?<!\.)\.\.(?!\.))")

# Phonological article exceptions
_CONSONANT_SOUND_VOWELS = (
    "use", "user", "used", "using", "usual", "usually", "useful", "useless", "utility",
    "utilize", "utilized", "utilizing", "utilisation", "utilization", "unique", "uniquely",
    "unit", "units", "unity", "unite", "united", "unify", "unified", "uniform", "uniformly",
    "union", "universe", "universal", "universally", "university", "unilateral", "unary",
    "ubiquitous", "uranium", "urea", "utensil", "eulogy", "euphem", "euphor", "euro",
    "euthan", "one", "ones", "once", "one-",
)
_SILENT_H_WORDS = ("hour", "hourly", "hours", "honest", "honestly", "honesty", "honor", "honour", "honorary", "honorable", "heir", "heiress", "heirloom")
_HERB_AMBIGUOUS = ("herb", "herbs", "herbal", "historic", "historical", "hypothesis")

# Acronyms starting with vowel letter sound when spelled out letter-by-letter
_VOWEL_SOUND_ACRONYM_LETTERS = set("AEFHILMNORSX")
# Pronounceable or variably read acronyms where either 'a' or 'an' is attested in academic writing
_FLEXIBLE_ACRONYMS = {"SQL", "FAQ", "GUI", "LAN", "WAN", "RAM", "ROM", "PIN", "SIM", "CAD", "LED", "LASER", "SAR", "SARIMA", "ARIMA", "URL"}
_FLEXIBLE_ACRONYMS_SAFE = _FLEXIBLE_ACRONYMS - {"URL"}  # URL is consistently 'a URL' (/juː-ɑːr-ɛl/)

_VALID_AFTER_SUCH = {
    "a", "an", "the", "as", "that", "which", "things", "cases", "systems", "models",
    "methods", "approaches", "issues", "errors", "conditions", "situations", "concerns",
    "features", "metrics", "data", "work", "research", "changes", "steps", "tools",
    "libraries", "algorithms", "techniques", "materials", "values", "measurements",
    "observations", "factors", "elements", "variables", "devices", "components", "events",
    "patterns", "records", "documents", "invoices", "bills", "receipts", "inputs", "outputs",
}

_COLLECTIVE_OR_INVARIANT_PLURALS = {
    "data", "media", "series", "species", "means", "news", "physics", "mathematics",
    "statistics", "economics", "analytics", "electronics", "optics", "mechanics",
    "dynamics", "acoustics", "logistics", "ethics", "politics", "robotics", "photovoltaics",
    "contents", "staff", "team", "crew", "group", "committee", "faculty", "crowd",
    "family", "government", "public", "audience", "class", "criteria", "phenomena",
    "bacteria", "software", "hardware", "metadata", "feedback", "information", "equipment",
    "research", "evidence", "knowledge", "work", "progress", "telemetry", "headway",
    "furniture", "machinery", "baggage", "luggage", "traffic", "advice", "clothing",
}
_MEASUREMENT_PLURALS = {
    "seconds", "milliseconds", "minutes", "hours", "days", "weeks", "months", "years",
    "percent", "litres", "liters", "meters", "metres", "kilometers", "kilometres",
    "grams", "kilograms", "bytes", "kilobytes", "megabytes", "gigabytes", "records",
    "samples", "dollars", "euros", "units", "watts", "kilowatts", "volts",
}
_TEMPORAL_SHIFT_MARKERS = re.compile(
    r"\b(?:now|currently|today|previously|formerly|originally|earlier|later|then|since|until|before|after|when|while)\b",
    re.IGNORECASE,
)


@dataclass
class GrammarIssue:
    """Single contextual grammatical or punctuation finding."""

    rule_id: str
    category: str
    sentence_idx: int
    span: str
    message: str
    severity: Severity = "moderate"

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "category": self.category,
            "sentence_idx": self.sentence_idx,
            "span": self.span,
            "message": self.message,
            "severity": self.severity,
        }


@dataclass
class GrammarAssessment:
    """Aggregated context-sensitive grammar evaluation for a paragraph/block."""

    score: float
    issue_count: int
    issues: list[GrammarIssue] = field(default_factory=list)
    flagged_sentences: list[int] = field(default_factory=list)
    repair_instructions: list[str] = field(default_factory=list)


def _replace_technical_spans_with_tokens(sent: str) -> str:
    """Mask inline code/citations/URLs/dotted identifiers with neutral proper-noun tokens before parsing."""
    counter = [0]

    def _rep(m: re.Match[str]) -> str:
        tok_txt = m.group(0)
        counter[0] += 1
        # Keep bracket/paren citations replaced with neutral citation token or omit cleanly
        if tok_txt.startswith("[") or tok_txt.startswith("("):
            return f"CiteRef{counter[0]}"
        return f"TechRef{counter[0]}"

    return _PREMASK_RE.sub(_rep, sent)


def _check_indefinite_articles(sent: str, sent_idx: int) -> list[GrammarIssue]:
    issues: list[GrammarIssue] = []
    # Match word boundary 'a' or 'an' followed by dotted initialism (e.g. 'U.S.') or next word token
    for m in re.finditer(r"\b(a|an)\s+((?:[A-Za-z]\.){2,}|[A-Za-z][A-Za-z0-9\-]*)(?=\s|$|[,.;:!?)\]])", sent):
        art = m.group(1)
        nxt = m.group(2)
        nxt_low = nxt.lower()
        # Skip single uppercase 'A' followed by conjunction/prep/number (e.g. 'A and B', 'Plan A')
        if art == "A" and len(nxt) == 1:
            continue
        # Skip 'a' when clearly part of enumerations/variables like 'variable a takes' (preceded by noun)
        if m.start() >= 2 and art == "a":
            before = sent[: m.start()].rstrip().lower()
            if before.endswith(("grade", "type", "phase", "option", "appendices", "appendix", "section", "part", "table", "figure", "case", "class", "step", "model", "version")):
                continue
        if nxt_low in ("the", "a", "an", "and", "or", "to", "of", "in", "on", "for"):
            continue

        # Acronym / dotted-initialism handling: all caps >= 2 letters (e.g. 'URL', 'XML', 'U.S.', 'U.K.')
        core_acr = nxt.replace(".", "").rstrip("s")
        is_acronym = len(core_acr) >= 2 and core_acr.replace("-", "").isupper()
        if is_acronym:
            if core_acr in _FLEXIBLE_ACRONYMS_SAFE:
                continue
            lead_ch = core_acr[0]
            if core_acr.startswith("U"):
                expected = "a"
            elif lead_ch in _VOWEL_SOUND_ACRONYM_LETTERS:
                expected = "an"
            else:
                expected = "a"
        else:
            if nxt_low in _HERB_AMBIGUOUS:
                continue
            if nxt_low in _SILENT_H_WORDS:
                expected = "an"
            elif nxt_low.startswith(_CONSONANT_SOUND_VOWELS):
                expected = "a"
            elif nxt_low[0] in "aeiou":
                expected = "an"
            else:
                expected = "a"

        if art.lower() != expected:
            issues.append(
                GrammarIssue(
                    rule_id="indefinite_article",
                    category="articles",
                    sentence_idx=sent_idx,
                    span=f"{art} {nxt}",
                    message=f"Incorrect article '{art} {nxt}' in S{sent_idx + 1} (expected '{expected} {nxt}').",
                    severity="major",
                )
            )
    return issues


def _has_finite_verb(doc) -> bool:
    for i, tok in enumerate(doc):
        if tok.tag_ in ("VBZ", "VBP", "VBD", "MD"):
            return True
        if tok.pos_ in ("VERB", "AUX") and ("VerbForm=Fin" in str(tok.morph)):
            return True
        if tok.dep_ == "ROOT" and tok.tag_ in ("VB", "VBG") and i == 0:
            return True
        # Guard against spaCy mistagging regular finite verbs after OOV technical nouns ("OpenCV checks ...", "Kafka buffers ...")
        if i > 0 and tok.tag_ == "NNS" and tok.lower_.endswith(("s", "es")):
            try:
                if _wn.morphy(tok.lower_, _wn.VERB) is not None and not tok.text[0].isupper():
                    return True
            except Exception:
                pass
    # Imperative / header-lead instruction starting with a capitalized base verb (e.g. "Stabilize requirements...")
    if len(doc) >= 2 and doc[0].text[0].isupper():
        if doc[0].lower_.endswith(("ize", "ise", "ate", "ify")):
            return True
        try:
            if _wn.morphy(doc[0].lower_, _wn.VERB) == doc[0].lower_:
                return True
        except Exception:
            pass
    return False


def _is_plural_coord_subject(subj) -> bool:
    conjs = [c for c in subj.children if c.dep_ == "conj"]
    ccs = [c.lower_ for c in subj.children if c.dep_ == "cc"]
    # Also handle spaCy pattern: 'data such CharlieCard IDs and payment data' where 'such' precedes appos
    if not conjs:
        for app in subj.children:
            if app.dep_ == "appos" and any(c.lower_ == "such" for c in app.children):
                app_conjs = [c for c in app.children if c.dep_ == "conj"]
                app_ccs = [c.lower_ for c in app.children if c.dep_ == "cc"]
                if app_conjs and "and" in app_ccs:
                    return True
        # Handle 'Sensitive data such as X and Y' (prep='as'/'like' -> pobj -> conj='and')
        for prep in subj.children:
            if prep.dep_ == "prep" and prep.lower_ in ("as", "like"):
                for pobj in prep.children:
                    if pobj.dep_ == "pobj" and any(gc.dep_ == "conj" for gc in pobj.children) and any(
                        cc.lower_ == "and" for cc in pobj.children if cc.dep_ == "cc"
                    ):
                        return True
        return False
    if "and" not in ccs:
        return False
    # Exclude "the X and Y" sharing a single determiner without a determiner/modifier on Y
    has_shared_det = any(c.dep_ == "det" for c in subj.children) and not any(
        c.dep_ in ("det", "poss", "amod", "compound", "nummod") for cj in conjs for c in cj.children
    )
    if has_shared_det:
        return False
    return True


def _has_coord_premodifier(subj) -> bool:
    """Return True when a singular head noun has distributive coordinated pre-modifiers joined by 'and'.

    Examples: 'regional-language and handwriting support are not in place yet',
    'hardware and software verification are required', 'input, schema, and output validation are performed'.
    Such noun phrases are elliptical plural coordinations ('X [head] and Y head') and accept both
    plural ('are') and singular ('is') verbs in formal technical English.
    """
    for child in subj.children:
        if child.dep_ not in ("nmod", "compound", "amod"):
            continue
        # Walk conjunction chain on pre-head modifier (handles 2-part and 3+ part coordinated modifiers)
        stack = [child]
        visited: set[int] = set()
        has_conj = False
        has_and = False
        while stack:
            node = stack.pop()
            if node.i in visited:
                continue
            visited.add(node.i)
            for gc in node.children:
                if gc.dep_ == "conj":
                    has_conj = True
                    stack.append(gc)
                elif gc.dep_ == "cc" and gc.lower_ == "and":
                    has_and = True
        if has_conj and has_and:
            return True
    return False


_KNOWN_VERB_LOOKALIKES_AS_NNS = {
    "behaves", "means", "requires", "specifies", "communicates", "records", "lowers",
    "processes", "handles", "works", "runs", "operates", "depends", "stores", "sends",
}


def _check_spacy_sentence_grammar(sent: str, sent_idx: int, *, block_type: str = "body") -> list[GrammarIssue]:
    nlp = _load_spacy()
    if nlp is None:
        return []

    masked_for_parse = _replace_technical_spans_with_tokens(sent)
    doc = nlp(masked_for_parse)
    issues: list[GrammarIssue] = []

    # 1. Incomplete verbless fragment check (>=7 words, prose body only, zero VERB/AUX/morphy-verb tokens)
    alpha_words = [t for t in doc if t.is_alpha]
    if (
        block_type == "body"
        and len(alpha_words) >= 7
        and not sent.rstrip().endswith(":")
        and not any(t.pos_ in ("VERB", "AUX") for t in doc)
        and not _has_finite_verb(doc)
    ):
        issues.append(
            GrammarIssue(
                rule_id="incomplete_sentence",
                category="completeness",
                sentence_idx=sent_idx,
                span=sent[:60],
                message=f"S{sent_idx + 1} appears to lack a verb; check sentence completeness.",
                severity="moderate",
            )
        )

    # 2. Missing connector: '<NOUN> such <PROPN/NOUN>' missing 'as' (catches 'data such CharlieCard IDs')
    for idx, tok in enumerate(doc[:-1]):
        if tok.lower_ != "such" or idx == 0:
            continue
        prev_tok = doc[idx - 1]
        nxt_tok = doc[idx + 1]
        if prev_tok.pos_ not in ("NOUN", "PROPN"):
            continue
        if nxt_tok.lower_ in _VALID_AFTER_SUCH:
            continue
        if nxt_tok.pos_ in ("PROPN", "NOUN") and nxt_tok.is_alpha:
            issues.append(
                GrammarIssue(
                    rule_id="missing_connector",
                    category="connectors",
                    sentence_idx=sent_idx,
                    span=f"{prev_tok.text} {tok.text} {nxt_tok.text}",
                    message=f"Possible missing connector in S{sent_idx + 1}: use 'such as {nxt_tok.text}' after '{prev_tok.text}'.",
                    severity="major",
                )
            )

    # 3. Subject-verb agreement via dependency parse (checking both direct finite verbs and aux/auxpass heads)
    for tok in doc:
        if tok.pos_ not in ("VERB", "AUX") or tok.tag_ not in ("VBZ", "VBP"):
            continue
        # Finite auxiliary on a passive/participle verb gets its subject from tok.head!
        if tok.dep_ in ("aux", "auxpass"):
            clause_head = tok.head
            subjs = [c for c in clause_head.children if c.dep_ in ("nsubj", "nsubjpass")]
            agreement_verb = tok
        else:
            # Skip non-finite base VBP when governed by another auxiliary (e.g. 'can handle')
            if tok.tag_ == "VBP" and any(c.dep_ in ("aux", "auxpass") for c in tok.children):
                continue
            subjs = [c for c in tok.children if c.dep_ in ("nsubj", "nsubjpass")]
            agreement_verb = tok
        if not subjs:
            continue
        subj = subjs[0]
        subj_low = subj.lower_

        # Skip relative/expletive pronouns, but explicitly catch clear personal-pronoun SVA defects ('They is', 'it are')
        if subj.pos_ == "PRON":
            if subj_low in ("they", "we", "you") and agreement_verb.lower_ in ("is", "was", "has", "does"):
                issues.append(
                    GrammarIssue(
                        rule_id="subject_verb_agreement",
                        category="agreement",
                        sentence_idx=sent_idx,
                        span=f"{subj.text} {agreement_verb.text}",
                        message=f"Subject-verb disagreement in S{sent_idx + 1}: plural pronoun '{subj.text}' paired with singular '{agreement_verb.text}'.",
                        severity="major",
                    )
                )
            elif subj_low in ("it", "he", "she") and agreement_verb.lower_ in ("are", "were", "have", "do"):
                # Allow subjunctive "if it were" / "as though it were"
                is_subjunctive_were = agreement_verb.lower_ == "were" and any(
                    t.lower_ in ("if", "whether", "though", "wish") for t in doc[max(0, subj.i - 4) : subj.i]
                )
                if not is_subjunctive_were:
                    issues.append(
                        GrammarIssue(
                            rule_id="subject_verb_agreement",
                            category="agreement",
                            sentence_idx=sent_idx,
                            span=f"{subj.text} {agreement_verb.text}",
                            message=f"Subject-verb disagreement in S{sent_idx + 1}: singular pronoun '{subj.text}' paired with plural '{agreement_verb.text}'.",
                            severity="major",
                        )
                    )
            continue
        if any(c.lower_ in ("how", "what", "whether", "why") for c in subj.children):
            continue
        if subj_low in _COLLECTIVE_OR_INVARIANT_PLURALS and not _is_plural_coord_subject(subj):
            continue
        if subj.tag_ == "CD" or subj_low in _MEASUREMENT_PLURALS:
            continue
        if subj.text.startswith(("TechRef", "CiteRef")):
            continue

        is_coord_plural = _is_plural_coord_subject(subj)
        verb_is_singular = agreement_verb.tag_ == "VBZ" or agreement_verb.lower_ in ("is", "was", "has", "does")
        verb_is_plural = agreement_verb.lower_ in ("are", "were", "have", "do")

        # Coordinated plural subject ("X and Y") + singular verb ("is/was/has")
        if is_coord_plural and verb_is_singular:
            issues.append(
                GrammarIssue(
                    rule_id="subject_verb_agreement",
                    category="agreement",
                    sentence_idx=sent_idx,
                    span=f"{subj.text} ... {agreement_verb.text}",
                    message=f"Subject-verb disagreement in S{sent_idx + 1}: coordinated subject takes plural verb rather than '{agreement_verb.text}'.",
                    severity="major",
                )
            )
            continue

        if is_coord_plural or any(c.dep_ == "conj" for c in subj.children):
            continue

        # Clear singular noun (NN) + clear plural auxiliary/verb (are/were/have)
        if subj.tag_ == "NN" and verb_is_plural:
            if subj_low in ("number", "variety", "majority", "lot", "plenty", "percent", "pair", "couple", "portion", "subset", "series"):
                continue
            if _has_coord_premodifier(subj):
                continue
            if any(
                c.dep_ == "prep"
                and c.lower_ == "of"
                and any(
                    gc.tag_ == "NNS"
                    or (
                        gc.dep_ == "pobj"
                        and any(ggc.dep_ == "conj" for ggc in gc.children)
                        and any(cc.lower_ == "and" for cc in gc.children if cc.dep_ == "cc")
                    )
                    for gc in c.children
                )
                for c in subj.children
            ):
                continue
            if agreement_verb.lower_ == "were" and any(c.lower_ in ("if", "whether", "though") for c in clause_head.children if tok.dep_ in ("aux", "auxpass")) or (agreement_verb.lower_ == "were" and any(c.lower_ in ("if", "whether", "though") for c in agreement_verb.children)):
                continue
            issues.append(
                GrammarIssue(
                    rule_id="subject_verb_agreement",
                    category="agreement",
                    sentence_idx=sent_idx,
                    span=f"{subj.text} {agreement_verb.text}",
                    message=f"Subject-verb disagreement in S{sent_idx + 1}: singular subject '{subj.text}' paired with plural '{agreement_verb.text}'.",
                    severity="major",
                )
            )
        elif subj.tag_ == "NNS" and verb_is_singular:
            # Guard capitalized software/product/discipline proper names ('Transformers is', 'Photovoltaics is')
            if subj.text[0].isupper() or subj_low in _KNOWN_VERB_LOOKALIKES_AS_NNS:
                continue
            # Guard embedded infinitive/participial dobj misattached as nsubj ("A form ... used to make filters has caused")
            if subj.i >= 3 and any(t.pos_ == "VERB" and t.i < subj.i for t in doc[: subj.i]):
                continue
            if any(c.tag_ == "CD" for c in subj.children):
                continue
            issues.append(
                GrammarIssue(
                    rule_id="subject_verb_agreement",
                    category="agreement",
                    sentence_idx=sent_idx,
                    span=f"{subj.text} {agreement_verb.text}",
                    message=f"Subject-verb disagreement in S{sent_idx + 1}: plural subject '{subj.text}' paired with singular '{agreement_verb.text}'.",
                    severity="major",
                )
            )

    # 4. Pronoun-number agreement ("its [mod] <singular noun> ... sends them")
    for pm in re.finditer(
        r"\b[Ii]ts\s+(?:[A-Za-z]+\s+){0,2}?([a-z]{3,})\s+(?:every|each|once|per|to|on|in|for|before|after|,|\band\b|\bthen\b)[^.?!]{0,90}\b(?:and|then)\s+[a-z]+\s+(them|themselves)\b",
        sent,
    ):
        head_noun = pm.group(1)
        head_low = head_noun.lower()
        if head_low in ("own", "every", "each"):
            continue
        # Verify head_noun is clearly singular (does not end in 's' and not collective/plural) and no non-unit plural precedes 'them'
        if not head_low.endswith("s") and head_low not in _COLLECTIVE_OR_INVARIANT_PLURALS:
            prefix_seg = sent[pm.start() : pm.end() - len(pm.group(2))]
            pdoc = nlp(prefix_seg)
            other_non_unit_plurals = [
                t for t in pdoc
                if t.tag_ == "NNS"
                and not t.text.isupper()
                and t.lower_ not in _MEASUREMENT_PLURALS
                and t.lower_ != head_low
            ]
            # Exclude mistagged finite verbs like 'stores'
            other_non_unit_plurals = [t for t in other_non_unit_plurals if t.lower_ not in _KNOWN_VERB_LOOKALIKES_AS_NNS]
            if not other_non_unit_plurals:
                issues.append(
                    GrammarIssue(
                        rule_id="pronoun_number_agreement",
                        category="agreement",
                        sentence_idx=sent_idx,
                        span=f"its {head_noun} ... {pm.group(2)}",
                        message=f"Pronoun number mismatch in S{sent_idx + 1}: singular 'its {head_noun}' paired with plural '{pm.group(2)}'.",
                        severity="moderate",
                    )
                )
                break

    # 5. Intra-sentence coordinated finite verb tense inconsistency (without temporal contrast cues)
    if not _TEMPORAL_SHIFT_MARKERS.search(sent):
        for tok in doc:
            if tok.pos_ == "VERB" and tok.tag_ in ("VBD", "VBZ", "VBP"):
                conjs = [c for c in tok.children if c.dep_ == "conj" and c.pos_ == "VERB" and c.tag_ in ("VBD", "VBZ", "VBP")]
                ccs = [c.lower_ for c in tok.children if c.dep_ == "cc"]
                if "and" not in ccs:
                    continue
                for cj in conjs:
                    # Only compare past (VBD) vs present (VBZ/VBP) on explicit finite lexical verbs sharing a subject
                    if (tok.tag_ == "VBD" and cj.tag_ in ("VBZ", "VBP")) or (
                        tok.tag_ in ("VBZ", "VBP") and cj.tag_ == "VBD"
                    ):
                        # Ignore ambiguous identical surface forms (e.g. 'set', 'read', 'cost', 'split', 'put', 'cut')
                        if tok.lower_ in ("set", "read", "cost", "split", "put", "cut", "hit", "let", "beat") or cj.lower_ in ("set", "read", "cost", "split", "put", "cut", "hit", "let", "beat"):
                            continue
                        if any(c.dep_ in ("aux", "auxpass") for c in tok.children) or any(c.dep_ in ("aux", "auxpass") for c in cj.children):
                            continue
                        issues.append(
                            GrammarIssue(
                                rule_id="tense_inconsistency",
                                category="tense",
                                sentence_idx=sent_idx,
                                span=f"{tok.text} ... {cj.text}",
                                message=f"Tense shift in coordinated verbs in S{sent_idx + 1}: '{tok.text}' ({tok.tag_}) vs '{cj.text}' ({cj.tag_}).",
                                severity="moderate",
                            )
                        )
                        break

    return issues


def _check_punctuation_and_surface(sent: str, sent_idx: int, *, allow_contractions: bool) -> list[GrammarIssue]:
    issues: list[GrammarIssue] = []
    # Strip citations/URLs/code before checking punctuation balance & doubled marks
    clean_surface = _PREMASK_RE.sub(" REF ", sent)

    if has_dangling_ending(sent):
        issues.append(
            GrammarIssue(
                rule_id="incomplete_sentence",
                category="completeness",
                sentence_idx=sent_idx,
                span=sent[-30:],
                message=f"S{sent_idx + 1} ends abruptly on a dangling word; complete the clause cleanly.",
                severity="moderate",
            )
        )

    for m in _DUP_DET_RE.finditer(clean_surface):
        issues.append(
            GrammarIssue(
                rule_id="duplicate_determiner",
                category="determiners",
                sentence_idx=sent_idx,
                span=m.group(0),
                message=f"Remove duplicate determiner '{m.group(0)}' in S{sent_idx + 1}.",
                severity="major",
            )
        )

    for m in _DUP_WORD_RE.finditer(clean_surface):
        # Skip if already caught as duplicate determiner
        if _DUP_DET_RE.fullmatch(m.group(0)):
            continue
        issues.append(
            GrammarIssue(
                rule_id="duplicate_word",
                category="repetition",
                sentence_idx=sent_idx,
                span=m.group(0),
                message=f"Remove duplicated adjacent word '{m.group(0)}' in S{sent_idx + 1}.",
                severity="major",
            )
        )

    for pat, desc, sev in _AWKWARD_RES:
        m = pat.search(clean_surface)
        if m:
            issues.append(
                GrammarIssue(
                    rule_id="awkward_construction",
                    category="construction",
                    sentence_idx=sent_idx,
                    span=m.group(0),
                    message=f"Awkward construction '{m.group(0)}' in S{sent_idx + 1}: {desc}",
                    severity=sev,
                )
            )

    for m in _ASYM_HYPHEN_RE.finditer(sent):
        issues.append(
            GrammarIssue(
                rule_id="punctuation_error",
                category="punctuation",
                sentence_idx=sent_idx,
                span=m.group(0),
                message=f"Fix asymmetric hyphen spacing '{m.group(0)}' in S{sent_idx + 1}.",
                severity="minor",
            )
        )

    if _DOUBLE_PUNCT_RE.search(clean_surface):
        issues.append(
            GrammarIssue(
                rule_id="punctuation_error",
                category="punctuation",
                sentence_idx=sent_idx,
                span=",,",
                message=f"Remove doubled punctuation in S{sent_idx + 1}.",
                severity="minor",
            )
        )

    # Bracket/paren balance check after removing list/citation prefixes
    no_list_prefix = re.sub(r"^\s*(?:\([A-Za-z0-9]+\)|[A-Za-z0-9]+[.)])\s+", "", sent)
    no_cits = re.sub(r"\[\d+(?:\s*[-–,]\s*\d+)*\]", "", no_list_prefix)
    if no_cits.count("(") != no_cits.count(")") or no_cits.count("[") != no_cits.count("]"):
        issues.append(
            GrammarIssue(
                rule_id="punctuation_error",
                category="punctuation",
                sentence_idx=sent_idx,
                span="unbalanced brackets",
                message=f"Unbalanced parentheses or brackets detected in S{sent_idx + 1}.",
                severity="minor",
            )
        )

    if not allow_contractions and _CONTRACTION_RE.search(sent):
        issues.append(
            GrammarIssue(
                rule_id="academic_contraction",
                category="register",
                sentence_idx=sent_idx,
                span=_CONTRACTION_RE.search(sent).group(0),  # type: ignore[union-attr]
                message=f"Expand casual contraction in S{sent_idx + 1} to formal academic form.",
                severity="moderate",
            )
        )

    return issues


def evaluate_grammar(
    text: str,
    *,
    allow_contractions: bool = False,
    block_type: str = "body",
) -> GrammarAssessment:
    """Evaluate grammatical correctness across 8 linguistic dimensions with zero domain-term penalties."""
    sents = split_sentences(text)
    if not sents:
        return GrammarAssessment(score=0.96, issue_count=0)

    all_issues: list[GrammarIssue] = []
    seen_keys: set[tuple[str, int, str]] = set()

    for idx, sent in enumerate(sents):
        candidates = (
            _check_punctuation_and_surface(sent, idx, allow_contractions=allow_contractions)
            + _check_indefinite_articles(sent, idx)
            + _check_spacy_sentence_grammar(sent, idx, block_type=block_type)
        )
        for iss in candidates:
            key = (iss.rule_id, iss.sentence_idx, iss.span.lower())
            if key not in seen_keys:
                seen_keys.add(key)
                all_issues.append(iss)

    total_penalty = sum(_SEVERITY_WEIGHTS[i.severity] for i in all_issues)
    score = max(0.0, round(0.96 - total_penalty, 4))
    flagged = sorted({i.sentence_idx for i in all_issues})
    instructions = [i.message for i in all_issues[:6]]
    return GrammarAssessment(
        score=score,
        issue_count=len(all_issues),
        issues=all_issues,
        flagged_sentences=flagged,
        repair_instructions=instructions,
    )
