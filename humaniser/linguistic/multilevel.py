"""Phase 4 — Six-Level Hierarchical Linguistic Analysis (L1 Words -> L6 Documents).

Analyses every eligible prose paragraph across:
  L1 — Words: precision, inflated words, weak verbs, redundant adverbs, informal register, MATTR-50,
       plus optional informational-only reference predictability (NEVER used for candidate ranking!).
  L2 — Phrases: redundancy, wordy constructions, heavy nominalizations, bloated noun stacks, passive filler.
  L3 — Clauses: subordination depth, clause overload, repeated subordinators ('While ... while ...'),
       semantically mismatched connectives ('Although ... also', spurious causal ', so '), preserved hedges/plans.
  L4 — Sentences: length stats (mean, SD, CV), syntactic opener families, dependency-based bare-demonstrative
       subjects ('This gives...'), split candidates, and choppy merge candidates.
  L5 — Paragraphs: topic progression, discourse continuity, flat rhythm (profile-independent), actionable plan.
  L6 — Documents: dynamic domain-general terminology variant clusters, author perspective consistency,
       and cross-paragraph repetition context.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Literal

from nltk.corpus import stopwords

from humaniser.config import HumaniserConfig
from humaniser.quality.grammar import evaluate_grammar
from humaniser.quality.metrics import (
    _PASSIVE_FILLER_RE,
    _TRIAD_RE,
    detect_consecutive_syntax_repeats,
    find_introduced_inflated_words,
    flesch_kincaid_grade,
)
from humaniser.segment.splitter import split_sentences, word_count
from humaniser.semantic.decomposer import _load_spacy
from humaniser.stages.s3_varied_openers import opener_diversity
from humaniser.stages.s4_length_variation import length_cv

_EN_STOPWORDS = set(stopwords.words("english"))

# L1 — Informal / colloquial academic phrasing & weak filler
_COLLOQUIAL_ACADEMIC_RE = re.compile(
    r"\b(?:are\s+not\s+in\s+place\s+yet|not\s+in\s+place\s+yet|proper\s+[a-z]+\s+security|"
    r"creep\s+in\s+easily|simply\s+do\s+not|sit\s+around\s+the\s+same|"
    r"gives?\s+both\s+\w+\s+the\s+same\s+way|the\s+route\s+it\s+came\s+from|"
    r"remains?\s+to\s+be\s+done\s+as\s+well|a\s+lot\s+of|lots\s+of|kind\s+of|sort\s+of|"
    r"pretty\s+much|basically|actually|literally|really\s+(?:good|bad|big|small|fast|slow|important)|"
    r"very\s+(?:good|bad|big|small|important|easy|hard)|get\s+rid\s+of|come\s+up\s+with|"
    r"figure\s+out|deal\s+with|big\s+problem|good\s+enough|stuff|things?)\b",
    re.IGNORECASE,
)
_REDUNDANT_ADVERB_RE = re.compile(
    r"\b(?:completely\s+eliminate|totally\s+unique|very\s+unique|absolutely\s+essential|"
    r"actually\s+perform|basically\s+means|literally\s+every|currently\s+at\s+this\s+time|"
    r"directly\s+straight|newly\s+created\s+new|past\s+history|future\s+plans)\b",
    re.IGNORECASE,
)
_INFLATED_LEXICAL_RE = re.compile(
    r"\b(?:utilize|utilizes|utilized|utilizing|utilization|leverage|leverages|leveraged|leveraging|"
    r"facilitate|facilitates|facilitated|facilitating|aforementioned|heretofore|endeavor|endeavors|"
    r"ascertain|elucidate|delve|delves|delving|paramount|pivotal|tapestry|cornerstone|"
    r"seamlessly|synergy|holistic|transformative|multifaceted|commence|commences|terminate)\b",
    re.IGNORECASE,
)

# L2 — Redundant phrases, wordiness, heavy nominalizations, cliché meta-framing
_WORDY_PHRASE_RE = re.compile(
    r"\b(?:in\s+order\s+to|due\s+to\s+the\s+fact\s+that|for\s+the\s+purpose\s+of|"
    r"a\s+large\s+number\s+of|the\s+process\s+of|on\s+the\s+basis\s+of|"
    r"in\s+terms\s+of|with\s+respect\s+to|it\s+is\s+possible\s+to|"
    r"with\s+the\s+(?:aim|goal|objective|purpose)\s+of|at\s+this\s+point\s+in\s+time|"
    r"in\s+the\s+event\s+that|whose\s+text\s+can\s+be\s+selected\s+and\s+copied|"
    r"according\s+to\s+the\s+layout\s+of\s+the|it\s+is\s+(?:important|crucial|worth)\s+to\s+note\s+that|"
    r"in\s+today's\s+(?:rapidly\s+evolving|fast-paced)|by\s+doing\s+so,?|in\s+essence,?|"
    r"plays?\s+a\s+(?:crucial|pivotal|vital|key)\s+role|this\s+ensures\s+that)\b",
    re.IGNORECASE,
)
_NOMINALIZATION_RE = re.compile(
    r"\b(?:(?:perform|conduct|carry\s+out|execute|make|provide|achieve)\w*\s+(?:an?\s+)?"
    r"(?:analysis|evaluation|assessment|implementation|reduction|improvement|determination|"
    r"investigation|examination|comparison|explanation|optimization|optimisation|review|verification)\s+(?:of|in)|"
    r"(?:was|were|is|are)\s+(?:performed|conducted|carried\s+out|executed|undertaken)\s+by|"
    r"there\s+(?:is|are)\s+a\s+(?:need|requirement)\s+(?:for|to)|"
    r"it\s+is\s+(?:necessary|essential|evident|imperative)\s+(?:for\s+\w+\s+)?(?:to|that))\b",
    re.IGNORECASE,
)

# L3 — Semantically mismatched connectives & repeated subordinators
_ALTHOUGH_ALSO_RE = re.compile(
    r"\b(?:although|though|even\s+though)\b[^.;!?]{5,120},\s+(?:it|they|this|the\s+\w+|we)\s+also\b",
    re.IGNORECASE,
)
_SPURIOUS_PLAN_SO_RE = re.compile(
    r"\b(?:plan|plans|planned|intend|intends|aim|aims)\s+to\b[^.;!?]{5,120},\s+so\s+"
    r"(?:we|they|the\s+\w+)\s+(?:also\s+)?(?:plan|intend|aim|will|want)\b",
    re.IGNORECASE,
)
_REPEATED_SUBORD_RE = re.compile(
    r"\b(while|although|whereas|because|since)\b[^.;!?]{5,140}\b\1\b",
    re.IGNORECASE,
)
_PRESERVED_QUALIFIER_RE = re.compile(
    r"\b(?:likely|probably|may|might|could|would|unless|except|only|prototype|limitation|"
    r"planned|proposed|intended|hypothetical|not\s+production|remains?\s+to\s+be|"
    r"plan\s+to|intend\s+to|currently|at\s+this\s+stage|depends?\s+on)\b",
    re.IGNORECASE,
)

# L4/L6 — Perspective & transition checks
_FIRST_PERSON_PLURAL_RE = re.compile(r"\b(?:we|our|ours|us)\b", re.IGNORECASE)
_FIRST_PERSON_SING_RE = re.compile(r"\b(?:i|my|mine|me)\b", re.IGNORECASE)
_DISCOURSE_TRANSITION_RE = re.compile(
    r"^(?:however|yet|instead|by\s+contrast|conversely|nevertheless|nonetheless|"
    r"therefore|consequently|as\s+a\s+result|thus|hence|because|since|although|though|"
    r"while|whereas|if|when|whenever|unless|after|before|downstream|next|then|"
    r"subsequently|finally|first|second|for\s+example|for\s+instance|specifically|"
    r"in\s+particular|meanwhile|together|similarly|unlike|"
    r"(?:this|that|these|those|such)\s+[A-Za-z][A-Za-z0-9_\-]{2,})\b",
    re.IGNORECASE,
)

_TECH_TOKEN_RE = re.compile(
    r"\b(?:[A-Z]{2,}(?:[-/][A-Z0-9]+)?|[A-Za-z]+(?:[._-][A-Za-z0-9]+)+|[a-z]+[A-Z][A-Za-z0-9]*)\b"
)

V6PlanLevel = Literal["keep", "targeted_polish", "structural_reconstruct"]


@dataclass
class DocumentLinguisticProfile:
    """L6 — Document-wide terminology, perspective, and repetition context (domain-general)."""

    dominant_perspective: Literal["first_person_plural", "first_person_singular", "third_person", "mixed"] = "third_person"
    first_person_paragraphs: int = 0
    third_person_paragraphs: int = 0
    terminology_variants: dict[str, list[str]] = field(default_factory=dict)
    canonical_glossary: list[str] = field(default_factory=list)
    repeated_explanation_pairs: list[dict] = field(default_factory=list)
    section_count: int = 0
    total_prose_paragraphs: int = 0

    def to_dict(self) -> dict:
        return {
            "dominant_perspective": self.dominant_perspective,
            "first_person_paragraphs": self.first_person_paragraphs,
            "third_person_paragraphs": self.third_person_paragraphs,
            "terminology_variants": self.terminology_variants,
            "canonical_glossary": self.canonical_glossary[:40],
            "repeated_explanation_pairs": self.repeated_explanation_pairs[:12],
            "section_count": self.section_count,
            "total_prose_paragraphs": self.total_prose_paragraphs,
        }


@dataclass
class ReconstructionPlan:
    """Actionable editing blueprint derived from L1-L6 linguistic diagnostics."""

    level: V6PlanLevel
    allow_sentence_count_change: bool = False
    target_sentences: list[int] = field(default_factory=list)
    suggested_approaches: list[str] = field(default_factory=list)
    editorial_diagnostics: list[str] = field(default_factory=list)
    defect_count: int = 0
    structural_defect_count: int = 0

    def to_dict(self) -> dict:
        return {
            "level": self.level,
            "allow_sentence_count_change": self.allow_sentence_count_change,
            "target_sentences": self.target_sentences,
            "suggested_approaches": self.suggested_approaches,
            "editorial_diagnostics": self.editorial_diagnostics,
            "defect_count": self.defect_count,
            "structural_defect_count": self.structural_defect_count,
        }


@dataclass
class MultilevelAnalysis:
    """Complete L1-L6 linguistic analysis for a single prose paragraph."""

    # L1 — Words
    word_count: int = 0
    mattr_50: float = 0.0
    inflated_words: list[str] = field(default_factory=list)
    colloquial_phrases: list[str] = field(default_factory=list)
    redundant_adverbs: list[str] = field(default_factory=list)
    diagnostic_predictability: float | None = None  # Informational-only; NEVER used for ranking!

    # L2 — Phrases
    wordy_phrases: list[str] = field(default_factory=list)
    nominalizations: list[str] = field(default_factory=list)
    passive_fillers: list[str] = field(default_factory=list)
    bloated_noun_stacks: list[str] = field(default_factory=list)

    # L3 — Clauses
    max_clause_depth: int = 1
    avg_clauses_per_sentence: float = 1.0
    clause_overloaded_sentences: list[int] = field(default_factory=list)
    repeated_subordinators: list[dict] = field(default_factory=list)
    mismatched_connectives: list[dict] = field(default_factory=list)
    preserved_qualifiers: list[str] = field(default_factory=list)

    # L4 — Sentences
    sentence_count: int = 0
    sentence_lengths: list[int] = field(default_factory=list)
    mean_sentence_length: float = 0.0
    sd_sentence_length: float = 0.0
    length_cv: float = 0.0
    opener_diversity: float = 1.0
    fk_grade: float = 10.0
    grammar_score: float = 0.96
    grammar_issues: list[dict] = field(default_factory=list)
    bare_demonstrative_sentences: list[dict] = field(default_factory=list)
    split_candidates: list[int] = field(default_factory=list)
    merge_candidate_pairs: list[tuple[int, int]] = field(default_factory=list)
    syntax_repeat_runs: int = 0
    triad_sentences: list[int] = field(default_factory=list)

    # L5 — Paragraphs
    flat_rhythm: bool = False
    weak_transition_pairs: list[tuple[int, int]] = field(default_factory=list)
    discourse_continuity_local: float = 0.85
    perspective: str = "third_person"

    # L6 — Document alignment flags on this paragraph
    terminology_inconsistencies: list[str] = field(default_factory=list)
    perspective_drift: bool = False

    # Synthesized reconstruction plan
    plan: ReconstructionPlan = field(default_factory=lambda: ReconstructionPlan(level="keep"))

    def to_dict(self) -> dict:
        return {
            "L1_words": {
                "word_count": self.word_count,
                "mattr_50": round(self.mattr_50, 4),
                "inflated_words": self.inflated_words,
                "colloquial_phrases": self.colloquial_phrases,
                "redundant_adverbs": self.redundant_adverbs,
                "diagnostic_predictability_info_only": (
                    round(self.diagnostic_predictability, 4) if self.diagnostic_predictability is not None else None
                ),
            },
            "L2_phrases": {
                "wordy_phrases": self.wordy_phrases,
                "nominalizations": self.nominalizations,
                "passive_fillers": self.passive_fillers,
                "bloated_noun_stacks": self.bloated_noun_stacks,
            },
            "L3_clauses": {
                "max_clause_depth": self.max_clause_depth,
                "avg_clauses_per_sentence": round(self.avg_clauses_per_sentence, 2),
                "clause_overloaded_sentences": self.clause_overloaded_sentences,
                "repeated_subordinators": self.repeated_subordinators,
                "mismatched_connectives": self.mismatched_connectives,
                "preserved_qualifiers": self.preserved_qualifiers,
            },
            "L4_sentences": {
                "sentence_count": self.sentence_count,
                "sentence_lengths": self.sentence_lengths,
                "mean_sentence_length": round(self.mean_sentence_length, 2),
                "sd_sentence_length": round(self.sd_sentence_length, 2),
                "length_cv": round(self.length_cv, 3),
                "opener_diversity": round(self.opener_diversity, 3),
                "fk_grade": round(self.fk_grade, 2),
                "grammar_score": round(self.grammar_score, 4),
                "grammar_issue_count": len(self.grammar_issues),
                "grammar_issues": self.grammar_issues,
                "bare_demonstrative_sentences": self.bare_demonstrative_sentences,
                "split_candidates": self.split_candidates,
                "merge_candidate_pairs": [list(p) for p in self.merge_candidate_pairs],
                "syntax_repeat_runs": self.syntax_repeat_runs,
                "triad_sentences": self.triad_sentences,
            },
            "L5_paragraphs": {
                "flat_rhythm": self.flat_rhythm,
                "weak_transition_pairs": [list(p) for p in self.weak_transition_pairs],
                "discourse_continuity_local": round(self.discourse_continuity_local, 3),
                "perspective": self.perspective,
            },
            "L6_document": {
                "terminology_inconsistencies": self.terminology_inconsistencies,
                "perspective_drift": self.perspective_drift,
            },
            "reconstruction_plan": self.plan.to_dict(),
        }


def _mattr(words: list[str], window: int = 50) -> float:
    """Moving-Average Type-Token Ratio (length-invariant lexical diversity)."""
    if not words:
        return 0.0
    if len(words) <= window:
        return len(set(words)) / len(words)
    total = 0.0
    n_win = len(words) - window + 1
    for i in range(n_win):
        total += len(set(words[i : i + window])) / window
    return total / n_win


def _content_stems(text: str) -> set[str]:
    return {
        w.lower()[:5]
        for w in re.findall(r"[A-Za-z]{3,}", text)
        if w.lower() not in _EN_STOPWORDS
    }


def compute_diagnostic_predictability(text: str) -> float:
    """Informational-only lexical predictability proxy (bits/token via wordfreq Zipf; NEVER used in ranking).

    Higher values indicate higher lexical unpredictability/surprisal on content words.
    Explicitly isolated from candidate selection per Phases 1 & 11.
    """
    try:
        from wordfreq import zipf_frequency
    except Exception:
        return 0.0
    words = [w.lower() for w in re.findall(r"[A-Za-z]{3,}", text) if w.lower() not in _EN_STOPWORDS]
    if not words:
        return 0.0
    # Zipf scale is log10(freq per billion); surprisal proxy ~ max(0, 9 - zipf) * log2(10)
    surprisals = []
    for w in words:
        z = zipf_frequency(w, "en")
        if z > 0.0:
            surprisals.append(max(0.5, (9.0 - z) * 3.3219))
        else:
            # OOV/domain term: treat neutrally rather than inflating predictability proxy!
            surprisals.append(12.0)
    return sum(surprisals) / len(surprisals)


def _detect_perspective(text: str) -> str:
    has_pl = bool(_FIRST_PERSON_PLURAL_RE.search(text))
    has_sg = bool(_FIRST_PERSON_SING_RE.search(text))
    if has_pl and has_sg:
        return "mixed"
    if has_pl:
        return "first_person_plural"
    if has_sg:
        return "first_person_singular"
    return "third_person"


def analyze_document_l6(blocks: list[tuple[str, str, str]]) -> DocumentLinguisticProfile:
    """Build a domain-general L6 DocumentLinguisticProfile from (block_id, section_title, text) tuples."""
    term_forms: dict[str, Counter[str]] = defaultdict(Counter)
    fp_pl = 0
    fp_sg = 0
    tp = 0
    sections: set[str] = set()
    stems_by_block: list[tuple[str, str, set[str]]] = []

    for bid, sec, text in blocks:
        if not text or word_count(text) < 12:
            continue
        sections.add(sec or "Document")
        persp = _detect_perspective(text)
        if persp == "first_person_plural":
            fp_pl += 1
        elif persp == "first_person_singular":
            fp_sg += 1
        elif persp == "mixed":
            fp_pl += 1
            fp_sg += 1
        else:
            tp += 1

        # Dynamically cluster technical terms by normalized alphanumeric key (catches hyphen/case/spacing drift)
        for m in _TECH_TOKEN_RE.finditer(text):
            raw = m.group(0).strip(".,;:")
            if len(raw) < 3:
                continue
            norm_key = re.sub(r"[-_.\s]+", "", raw.lower())
            if len(norm_key) >= 3 and norm_key not in _EN_STOPWORDS:
                term_forms[norm_key][raw] += 1

        # Also catch hyphenated vs fused/spaced compound variants (e.g. "real-time" vs "realtime" vs "real time")
        for m in re.finditer(r"\b([A-Za-z]{3,})-([A-Za-z]{3,})\b", text):
            raw = m.group(0)
            norm_key = (m.group(1) + m.group(2)).lower()
            term_forms[norm_key][raw.lower()] += 1

        stems_by_block.append((bid, sec, _content_stems(text)))

    # Second pass: match fused/spaced lowercase counterparts (e.g. 'realtime' / 'real time' against 'real-time')
    hyphen_keys = {
        nk: next(iter(ctr.keys()))
        for nk, ctr in term_forms.items()
        if any("-" in f for f in ctr)
    }
    if hyphen_keys:
        for _bid, _sec, text in blocks:
            if not text:
                continue
            low = text.lower()
            for nk, hyph_form in hyphen_keys.items():
                if re.search(rf"\b{re.escape(nk)}\b", low):
                    term_forms[nk][nk] += 1
                spaced = hyph_form.replace("-", " ")
                if spaced != hyph_form and re.search(rf"\b{re.escape(spaced)}\b", low):
                    term_forms[nk][spaced] += 1

    # Identify real terminology variant clusters (2+ distinct spellings of same normalized key)
    variants: dict[str, list[str]] = {}
    canonical: list[str] = []
    for norm_key, ctr in term_forms.items():
        # Ignore purely title-case sentence-start capitalization ("Data" vs "data") unless an acronym/compound
        forms = [f for f, _ in ctr.most_common()]
        if forms:
            if ctr[forms[0]] >= 2 or any(ch.isupper() for ch in forms[0][1:]) or "-" in forms[0] or "." in forms[0]:
                canonical.append(forms[0])
        if len(forms) >= 2:
            # Check if difference is nontrivial (hyphen/punctuation/internal case, not just initial cap)
            lowered = {f.lower() for f in forms}
            has_punct_diff = len(lowered) >= 2
            has_internal_case_diff = len({f[1:] for f in forms}) >= 2
            if has_punct_diff or has_internal_case_diff:
                variants[forms[0]] = forms

    # Detect cross-paragraph repeated explanations (high Jaccard overlap >= 0.55 across different blocks)
    repeated_pairs: list[dict] = []
    for i in range(len(stems_by_block)):
        bid1, sec1, s1 = stems_by_block[i]
        if len(s1) < 12:
            continue
        for j in range(i + 1, len(stems_by_block)):
            bid2, sec2, s2 = stems_by_block[j]
            if len(s2) < 12:
                continue
            union = len(s1 | s2)
            jacc = len(s1 & s2) / union if union else 0.0
            if jacc >= 0.55:
                repeated_pairs.append(
                    {
                        "block_a": bid1,
                        "section_a": sec1,
                        "block_b": bid2,
                        "section_b": sec2,
                        "overlap": round(jacc, 3),
                    }
                )

    total_p = fp_pl + fp_sg + tp
    if total_p == 0:
        dom = "third_person"
    elif fp_pl > tp and fp_pl >= fp_sg:
        dom = "first_person_plural"
    elif fp_sg > tp and fp_sg > fp_pl:
        dom = "first_person_singular"
    elif tp >= max(fp_pl, fp_sg) * 1.5:
        dom = "third_person"
    else:
        dom = "mixed"

    return DocumentLinguisticProfile(
        dominant_perspective=dom,  # type: ignore[arg-type]
        first_person_paragraphs=fp_pl + fp_sg,
        third_person_paragraphs=tp,
        terminology_variants=variants,
        canonical_glossary=canonical[:40],
        repeated_explanation_pairs=repeated_pairs[:12],
        section_count=len(sections),
        total_prose_paragraphs=total_p,
    )


def _spacy_clause_and_demo_analysis(
    sents: list[str],
) -> tuple[int, float, list[int], list[dict], list[str]]:
    """Use spaCy to measure clause depth, overloaded sentences, bare demonstratives, and bloated noun stacks."""
    nlp = _load_spacy()
    if nlp is None or not sents:
        return 1, 1.0, [], [], []

    max_depth = 1
    clause_counts: list[int] = []
    overloaded: list[int] = []
    bare_demos: list[dict] = []
    noun_stacks: list[str] = []

    for idx, sent in enumerate(sents):
        doc = nlp(sent)
        # Count finite/subordinate clausal heads (ROOT + advcl + relcl + ccomp + conj-verb)
        clausal_deps = {"ROOT", "advcl", "relcl", "ccomp", "acl"}
        clauses_in_s = sum(
            1
            for t in doc
            if t.pos_ in ("VERB", "AUX")
            and (t.dep_ in clausal_deps or (t.dep_ == "conj" and t.head.pos_ in ("VERB", "AUX")))
        )
        clauses_in_s = max(1, clauses_in_s)
        clause_counts.append(clauses_in_s)

        # Compute max syntactic clause nesting depth
        s_depth = 1
        for t in doc:
            if t.pos_ in ("VERB", "AUX") and t.dep_ in ("advcl", "relcl", "ccomp", "acl"):
                d = 1
                cur = t
                while cur.head != cur:
                    cur = cur.head
                    if cur.pos_ in ("VERB", "AUX") and cur.dep_ in ("ROOT", "advcl", "relcl", "ccomp", "acl"):
                        d += 1
                s_depth = max(s_depth, d)
        max_depth = max(max_depth, s_depth)

        wc = word_count(sent)
        if (clauses_in_s >= 3 and wc >= 29) or (s_depth >= 3 and wc >= 27) or wc >= 34:
            overloaded.append(idx)

        # Full syntactic bare-demonstrative subject detection ('This gives...', 'That creates...', 'It still supports...')
        if len(doc) >= 2:
            first_tok = doc[0]
            if (
                first_tok.lower_ in ("this", "that", "it", "these", "those")
                and first_tok.dep_ in ("nsubj", "nsubjpass")
                and first_tok.pos_ == "PRON"
            ):
                # Exempt idiomatic weather/extraposition ("It is not possible", "It remains to be seen", "It is intended as")
                head_lem = first_tok.head.lemma_.lower()
                next_slice = sent[:36].lower()
                is_expletive_or_clear_proto = (
                    first_tok.lower_ == "it"
                    and (
                        re.match(r"^it\s+(?:is|was|remains?)\s+(?:intended|designed|not|possible|important|unclear|clear)\b", next_slice)
                        or head_lem in ("remain", "seem", "appear")
                    )
                )
                if not is_expletive_or_clear_proto and (idx > 0 or first_tok.lower_ in ("this", "that")):
                    bare_demos.append(
                        {
                            "sentence_idx": idx,
                            "span": f"{first_tok.text} {doc[1].text}",
                            "message": f"S{idx + 1} opens with bare demonstrative pronoun '{first_tok.text} {doc[1].text}'; add a concrete noun head (e.g. 'This workflow/schema...').",
                        }
                    )

        # Bloated noun stack detection (>= 5 consecutive NOUN/PROPN/ADJ modifiers excluding technical lists)
        run: list[str] = []
        for t in doc:
            if t.pos_ in ("NOUN", "PROPN") and not t.is_punct:
                run.append(t.text)
            else:
                if len(run) >= 5:
                    noun_stacks.append(" ".join(run))
                run = []
        if len(run) >= 5:
            noun_stacks.append(" ".join(run))

    avg_c = sum(clause_counts) / max(len(clause_counts), 1)
    return max_depth, avg_c, overloaded, bare_demos, noun_stacks[:4]


def analyze_paragraph_multilevel(
    text: str,
    *,
    section_title: str = "",
    config: HumaniserConfig | None = None,
    doc_profile: DocumentLinguisticProfile | None = None,
    original_text: str | None = None,
    block_type: str = "body",
    include_predictability_diagnostic: bool = True,
) -> MultilevelAnalysis:
    """Run full L1-L6 hierarchical linguistic analysis and generate a ReconstructionPlan."""
    cfg = config or HumaniserConfig()
    sents = split_sentences(text)
    wc = word_count(text)
    words_alpha = [w.lower() for w in re.findall(r"[A-Za-z]+", text)]

    # ---- L1: Words ----
    mattr_50 = _mattr(words_alpha, 50)
    inflated = sorted({m.group(0).lower() for m in _INFLATED_LEXICAL_RE.finditer(text)})
    if original_text and original_text != text:
        extra_inf = find_introduced_inflated_words(original_text, text, cfg.language)
        inflated = sorted(set(inflated) | set(extra_inf))
    colloquials = [m.group(0) for m in _COLLOQUIAL_ACADEMIC_RE.finditer(text)]
    red_adverbs = [m.group(0) for m in _REDUNDANT_ADVERB_RE.finditer(text)]
    pred_diag = compute_diagnostic_predictability(text) if include_predictability_diagnostic else None

    # ---- L2: Phrases ----
    wordy = [m.group(0) for m in _WORDY_PHRASE_RE.finditer(text)]
    noms = [m.group(0) for m in _NOMINALIZATION_RE.finditer(text)]
    passive_fillers = [m.group(0) for m in _PASSIVE_FILLER_RE.finditer(text)]

    # ---- L3 & L4 (spaCy + Grammar) ----
    max_depth, avg_clauses, overloaded_sents, bare_demos, noun_stacks = _spacy_clause_and_demo_analysis(sents)

    repeated_subords: list[dict] = []
    mismatched_conns: list[dict] = []
    for idx, s in enumerate(sents):
        m_rep = _REPEATED_SUBORD_RE.search(s)
        if m_rep:
            repeated_subords.append(
                {
                    "sentence_idx": idx,
                    "subordinator": m_rep.group(1).lower(),
                    "message": f"S{idx + 1} repeats subordinator '{m_rep.group(1).lower()}' inside one sentence; split or restructure.",
                }
            )
        if _ALTHOUGH_ALSO_RE.search(s):
            mismatched_conns.append(
                {
                    "sentence_idx": idx,
                    "kind": "concessive_additive_clash",
                    "message": f"S{idx + 1} pairs concessive 'Although/Though' with additive 'also'; replace with an additive/sequential link.",
                }
            )
        if _SPURIOUS_PLAN_SO_RE.search(s):
            mismatched_conns.append(
                {
                    "sentence_idx": idx,
                    "kind": "spurious_causal_so",
                    "message": f"S{idx + 1} joins independent future-plan items with causal ', so '; replace with additive coordination ('and' / separate sentence).",
                }
            )

    preserved_quals = sorted({m.group(0).lower() for m in _PRESERVED_QUALIFIER_RE.finditer(text)})

    # ---- L4: Sentences ----
    sent_lens = [word_count(s) for s in sents]
    mean_sl = (sum(sent_lens) / len(sent_lens)) if sent_lens else 0.0
    sd_sl = (
        math.sqrt(sum((x - mean_sl) ** 2 for x in sent_lens) / len(sent_lens))
        if len(sent_lens) >= 2
        else 0.0
    )
    cv = length_cv(sents) if len(sents) >= 3 else 0.0
    op_div = opener_diversity(sents) if sents else 1.0
    fk = flesch_kincaid_grade(text)

    gram = evaluate_grammar(text, allow_contractions=cfg.allow_contractions, block_type=block_type)
    gram_dicts = [iss.to_dict() for iss in gram.issues]
    syntax_flags = detect_consecutive_syntax_repeats(text)
    triads = [i for i, s in enumerate(sents) if _TRIAD_RE.search(s)]

    split_cands = sorted(set(overloaded_sents) | {i for i, sl in enumerate(sent_lens) if sl >= 33})
    merge_pairs: list[tuple[int, int]] = []
    for i in range(len(sents) - 1):
        if sent_lens[i] <= 11 and sent_lens[i + 1] <= 11 and (sent_lens[i] + sent_lens[i + 1]) <= 24:
            st1, st2 = _content_stems(sents[i]), _content_stems(sents[i + 1])
            if (st1 & st2) or (sent_lens[i] <= 8 and sent_lens[i + 1] <= 8):
                merge_pairs.append((i, i + 1))

    # ---- L5: Paragraphs ----
    # Profile-independent flat-rhythm detection for >=3 sentences with tightly clustered lengths (e.g. 20w/20w/20w)
    flat_rhythm = bool(block_type == "body" and len(sents) >= 3 and cv < 0.19 and mean_sl >= 12.0)

    weak_transitions: list[tuple[int, int]] = []
    adj_scores: list[float] = []
    for i in range(len(sents) - 1):
        st1, st2 = _content_stems(sents[i]), _content_stems(sents[i + 1])
        ov = len(st1 & st2) / max(min(len(st1), len(st2)), 1) if (st1 and st2) else 0.0
        has_bridge = bool(_DISCOURSE_TRANSITION_RE.match(sents[i + 1].strip()))
        pair_sc = min(1.0, ov * 1.4 + (0.35 if has_bridge else 0.0))
        adj_scores.append(pair_sc)
        if ov == 0.0 and not has_bridge:
            weak_transitions.append((i, i + 1))
    disc_cont_local = (sum(adj_scores) / len(adj_scores)) if adj_scores else 0.85

    persp = _detect_perspective(text)

    # ---- L6: Document consistency alignment ----
    term_inconsist: list[str] = []
    persp_drift = False
    if doc_profile is not None:
        for canon, forms in doc_profile.terminology_variants.items():
            for alt in forms[1:]:
                if re.search(rf"\b{re.escape(alt)}\b", text):
                    term_inconsist.append(f"Use canonical '{canon}' instead of variant '{alt}'")
        if (
            doc_profile.dominant_perspective in ("first_person_plural", "third_person")
            and persp not in (doc_profile.dominant_perspective, "mixed")
            and doc_profile.total_prose_paragraphs >= 5
        ):
            # Only flag perspective drift if the document overwhelmingly uses one voice (>= 80%)
            dom_cnt = (
                doc_profile.first_person_paragraphs
                if doc_profile.dominant_perspective == "first_person_plural"
                else doc_profile.third_person_paragraphs
            )
            if dom_cnt / max(doc_profile.total_prose_paragraphs, 1) >= 0.80:
                persp_drift = True

    # ---- Build Actionable ReconstructionPlan ----
    diagnostics: list[str] = []
    target_sents: set[int] = set()
    approaches: list[str] = []

    for iss in gram.issues:
        diagnostics.append(f"[L4/Grammar] {iss.message}")
        target_sents.add(iss.sentence_idx)
    for mc in mismatched_conns:
        diagnostics.append(f"[L3/Connective] {mc['message']}")
        target_sents.add(mc["sentence_idx"])
    for rs in repeated_subords:
        diagnostics.append(f"[L3/Subordination] {rs['message']}")
        target_sents.add(rs["sentence_idx"])
    for bd in bare_demos:
        diagnostics.append(f"[L4/Reference] {bd['message']}")
        target_sents.add(bd["sentence_idx"])
    for si in split_cands:
        diagnostics.append(f"[L4/ClauseOverload] S{si + 1} ({sent_lens[si]} words) packs multiple ideas; consider splitting cleanly.")
        target_sents.add(si)
    for a, b in merge_pairs:
        diagnostics.append(f"[L4/Choppy] S{a + 1} ({sent_lens[a]}w) and S{b + 1} ({sent_lens[b]}w) are short and related; consider merging.")
        target_sents.update((a, b))
    if colloqs := colloquials[:3]:
        diagnostics.append(f"[L1/Register] Replace informal/colloquial phrasing ({', '.join(repr(x) for x in colloqs)}) with precise academic phrasing.")
    if inflated:
        diagnostics.append(f"[L1/Vocabulary] Replace inflated jargon ({', '.join(inflated[:3])}) with clearer direct wording.")
    if wordy:
        diagnostics.append(f"[L2/Wordiness] Tighten wordy phrase(s): {', '.join(repr(x) for x in wordy[:3])}.")
    if noms:
        diagnostics.append(f"[L2/Nominalization] Unpack buried-verb nominalization(s): {', '.join(repr(x) for x in noms[:2])}.")
    if passive_fillers:
        diagnostics.append(f"[L2/Filler] Remove empty passive filler: {', '.join(repr(x) for x in passive_fillers[:2])}.")
    if flat_rhythm:
        diagnostics.append(f"[L5/Rhythm] Sentence lengths are overly uniform ({sent_lens}; CV={cv:.2f}); vary structure naturally by idea complexity.")
    if syntax_flags:
        diagnostics.append("[L4/Openers] Consecutive sentences repeat the same syntactic opening; diversify sentence starts.")
    if triads:
        diagnostics.append(f"[L4/Parallelism] Restructure formulaic three-part list in S{triads[0] + 1}.")
    if len(weak_transitions) >= 2:
        diagnostics.append(f"[L5/Cohesion] Strengthen topic links between adjacent sentences ({weak_transitions[:2]}).")
    if term_inconsist:
        diagnostics.append(f"[L6/Terminology] {'; '.join(term_inconsist[:2])}.")

    structural_defects = (
        len(gram.issues)
        + len(mismatched_conns)
        + len(repeated_subords)
        + len(bare_demos)
        + len(split_cands)
        + len(merge_pairs)
        + len(colloquials)
        + (1 if flat_rhythm else 0)
        + len(syntax_flags)
    )
    lexical_phrase_defects = (
        len(inflated) + len(red_adverbs) + len(wordy) + len(noms) + len(passive_fillers) + len(triads)
    )
    total_defects = structural_defects + lexical_phrase_defects + len(term_inconsist)

    # Choose editorial approaches cleanly based on diagnosed L1-L6 defects
    if split_cands or merge_pairs or flat_rhythm or repeated_subords or syntax_flags:
        approaches.append("structural_reconstruction")
    if inflated or wordy or noms or passive_fillers or red_adverbs:
        approaches.append("plain_language_simplification")
    if gram.issues or colloqs or mismatched_conns or term_inconsist:
        approaches.append("technical_precision")
    if bare_demos or weak_transitions or len(sents) >= 3:
        approaches.append("sentence_paragraph_coherence")
    approaches.append("comprehensive_editorial")
    # Deduplicate preserving order
    seen_app: set[str] = set()
    ordered_approaches = [a for a in approaches if not (a in seen_app or seen_app.add(a))]

    # Determine V6 plan level (honors conservative vs comprehensive vs structural vs comprehensive_paraphrase!)
    edit_mode = getattr(cfg, "edit_mode", "conservative")
    if edit_mode == "comprehensive_paraphrase":
        # Dedicated comprehensive paraphrasing mode: NEVER skip eligible prose even when 0 grammar defects exist
        if len(sents) >= 2:
            level = "structural_reconstruct"
        else:
            level = "targeted_polish"
    elif block_type in ("list_item", "caption", "table_cell") and total_defects == 0:
        level = "keep"
    elif edit_mode == "structural":
        # Structural mode reconstructs whenever any real L1-L6 defect or multi-sentence flow opportunity exists
        if total_defects >= 2 or structural_defects >= 1 or (len(sents) >= 3 and len(weak_transitions) >= 1):
            level = "structural_reconstruct"
        elif total_defects >= 1 or len(sents) >= 2:
            level = "targeted_polish"
        else:
            level = "keep"
    elif edit_mode == "comprehensive":
        if structural_defects >= 2 or (structural_defects >= 1 and lexical_phrase_defects >= 1):
            level = "structural_reconstruct"
        elif total_defects >= 1 or wc >= 25:
            level = "targeted_polish"
        else:
            level = "keep"
    else:
        # Conservative defect-driven V6 triage (fixes V5.1 blindness without forcing edits on genuinely clean prose!)
        if structural_defects >= 2 or (len(split_cands) >= 1 and (flat_rhythm or len(mismatched_conns) >= 1)):
            level = "structural_reconstruct"
        elif structural_defects >= 1 or lexical_phrase_defects >= 2 or len(gram.issues) >= 1:
            level = "targeted_polish"
        else:
            level = "keep"

    allow_sc_change = bool(
        level == "structural_reconstruct"
        or split_cands
        or merge_pairs
        or repeated_subords
        or flat_rhythm
    )

    plan = ReconstructionPlan(
        level=level,
        allow_sentence_count_change=allow_sc_change,
        target_sentences=sorted(target_sents),
        suggested_approaches=ordered_approaches,
        editorial_diagnostics=diagnostics[:10],
        defect_count=total_defects,
        structural_defect_count=structural_defects,
    )

    return MultilevelAnalysis(
        word_count=wc,
        mattr_50=mattr_50,
        inflated_words=inflated,
        colloquial_phrases=colloquials,
        redundant_adverbs=red_adverbs,
        diagnostic_predictability=pred_diag,
        wordy_phrases=wordy,
        nominalizations=noms,
        passive_fillers=passive_fillers,
        bloated_noun_stacks=noun_stacks,
        max_clause_depth=max_depth,
        avg_clauses_per_sentence=avg_clauses,
        clause_overloaded_sentences=overloaded_sents,
        repeated_subordinators=repeated_subords,
        mismatched_connectives=mismatched_conns,
        preserved_qualifiers=preserved_quals,
        sentence_count=len(sents),
        sentence_lengths=sent_lens,
        mean_sentence_length=mean_sl,
        sd_sentence_length=sd_sl,
        length_cv=cv,
        opener_diversity=op_div,
        fk_grade=fk,
        grammar_score=gram.score,
        grammar_issues=gram_dicts,
        bare_demonstrative_sentences=bare_demos,
        split_candidates=split_cands,
        merge_candidate_pairs=merge_pairs,
        syntax_repeat_runs=len(syntax_flags),
        triad_sentences=triads,
        flat_rhythm=flat_rhythm,
        weak_transition_pairs=weak_transitions,
        discourse_continuity_local=disc_cont_local,
        perspective=persp,
        terminology_inconsistencies=term_inconsist,
        perspective_drift=persp_drift,
        plan=plan,
    )
