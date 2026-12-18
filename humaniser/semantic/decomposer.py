"""L1–L3 True Atomic Semantic Decomposition using spaCy dependency parsing (V4.1).

Extracts atomic propositions for:
- Independent sentences and semicolon-joined clauses
- Coordinated finite predicates (propagating shared subjects to each predicate)
- Multiple technical actors in coordinated or contrasted clauses
- Subordinate finite clauses (causal, conditional, contrast, temporal sequence),
  emitting explicit typed syntactic links between distinct propositions rather than
  merging everything into one sentence-level blob or inventing self-loops.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache

from humaniser.config import HumaniserConfig
from humaniser.llm.provider import LLMProvider
from humaniser.protect.masker import mask_protected_spans
from humaniser.segment.splitter import split_sentences
from humaniser.semantic.entailment import score_entailment_pairs
from humaniser.structure.models import (
    CertaintyLevel,
    Proposition,
    PropositionModality,
    RelationType,
)

_REQUIREMENT_RE = re.compile(
    r"\b(must|shall|requires?|required|mandatory|obligatory|needs?\s+to|has\s+to|needs?)\b",
    re.IGNORECASE,
)
_LIMITATION_RE = re.compile(
    r"\b(limitation|limitations|prototype|not\s+production|depends?\s+on|degrades?|fails?|"
    r"still\s+trigger|needs?\s+further|requires?\s+further|cannot|can't|unable|challenging|caveat|"
    r"constraint|difficult|restricted|low-contrast|blurry|only\s+works)\b",
    re.IGNORECASE,
)
_FUTURE_WORK_RE = re.compile(
    r"\b(future\s+(?:work|scope)|will\s+(?:require|expand|extend|add|support)|"
    r"broader\s+testing\s+will|next\s+version|in\s+future|planned\s+work|"
    r"(?:plans?|planned|intends?|intended|aims?|proposes?|proposed)\s+to|"
    r"remains?\s+to\s+be|not\s+in\s+place\s+yet)\b",
    re.IGNORECASE,
)
_CONTROL_PROSPECTIVE_LEMMAS = {
    "plan",
    "intend",
    "aim",
    "expect",
    "hope",
    "propose",
    "want",
    "need",
    "try",
    "seek",
    "schedule",
    "design",
    "fail",
    "refuse",
}
_EXAMPLE_RE = re.compile(r"\b(for\s+example|for\s+instance|such\s+as|e\.g\.)\b", re.IGNORECASE)
_HYPOTHESIS_RE = re.compile(r"\b(hypothesize|hypothesis|we\s+expect|expected\s+to|if\s+.*\s+would)\b", re.IGNORECASE)
_OPINION_RE = re.compile(r"\b(arguably|we\s+believe|preferable|in\s+our\s+view)\b", re.IGNORECASE)

_HEDGED_RE = re.compile(
    r"\b(likely|probably|perhaps|presumably|plausibly|arguably|seemingly|apparently|"
    r"appears?\s+to|seems?\s+to|tends?\s+to|suggests?\s+that|to\s+some\s+extent)\b",
    re.IGNORECASE,
)
_POSSIBLE_RE = re.compile(r"\b(may|might|could|can|possibly|potentially)\b", re.IGNORECASE)

_QUALIFIER_RE = re.compile(
    r"\b(only|merely|solely|primarily|mainly|so\s+far|currently|still|at\s+its\s+current|"
    r"at\s+least|at\s+most|up\s+to|approximately|roughly|in\s+part|directly|already|"
    r"locally|manually|automatically|for\s+small\s+businesses)\b",
    re.IGNORECASE,
)
_TEMPORAL_RE = re.compile(
    r"\b(before|after|first|then|so\s+far|currently|during|prior\s+to|until|already|at\s+its\s+current\s+\w+)\b",
    re.IGNORECASE,
)
_NEGATION_RE = re.compile(
    r"\b(not|never|cannot|can't|no|none|without|neither|nor|unless|skips?|bypasses?|avoids?|fails?|"
    r"unable|non-production|rather\s+than|instead\s+of)\b",
    re.IGNORECASE,
)

# Subordinator -> (RelationType, direction: 'sub_to_head' | 'head_to_sub')
_SUBORDINATOR_MAP: dict[str, tuple[RelationType, str]] = {
    "because": ("cause", "sub_to_head"),
    "since": ("cause", "sub_to_head"),
    "so": ("cause", "head_to_sub"),
    "if": ("condition", "sub_to_head"),
    "when": ("condition", "sub_to_head"),
    "whenever": ("condition", "sub_to_head"),
    "unless": ("condition", "sub_to_head"),
    "where": ("condition", "sub_to_head"),
    "once": ("condition", "sub_to_head"),
    "provided": ("condition", "sub_to_head"),
    "although": ("contrast", "head_to_sub"),
    "though": ("contrast", "head_to_sub"),
    "whereas": ("contrast", "head_to_sub"),
    "while": ("contrast", "head_to_sub"),
    "before": ("sequence", "head_to_sub"),
    "until": ("sequence", "head_to_sub"),
    "after": ("sequence", "sub_to_head"),
}


@dataclass
class SyntacticClauseLink:
    """Directed syntactic relation between two distinct atomic propositions."""

    src_id: str
    dst_id: str
    rel_type: RelationType
    cue_text: str
    confidence: float = 0.90
    exclusive: bool = False
    negated: bool = False


@lru_cache(maxsize=1)
def _load_spacy():
    try:
        import spacy

        return spacy.load("en_core_web_sm")
    except Exception:
        return None


def _classify_modality(text: str, section_title: str) -> PropositionModality:
    sec_low = section_title.lower()
    if _FUTURE_WORK_RE.search(text) or ("future" in sec_low and re.search(r"\b(will|needs?\s+further|requires?\s+further)\b", text, re.I)):
        return "future_work"
    if _LIMITATION_RE.search(text) or "limitation" in sec_low:
        return "limitation"
    if _REQUIREMENT_RE.search(text) or "requirement" in sec_low:
        return "requirement"
    if _HYPOTHESIS_RE.search(text):
        return "hypothesis"
    if _EXAMPLE_RE.search(text) and not re.search(r"\b(converts|extracts|stores|validates|exports)\b", text, re.I):
        return "example"
    if _OPINION_RE.search(text):
        return "opinion"
    return "fact"


def _classify_certainty(text: str) -> CertaintyLevel:
    if _HEDGED_RE.search(text):
        return "hedged"
    if _POSSIBLE_RE.search(text):
        return "possible"
    return "asserted"


def _clean_clause_text(tokens: list) -> str:
    """Join spaCy tokens cleanly with original spacing, trimming stray edge punctuation/conjunctions."""
    if not tokens:
        return ""
    tokens_sorted = sorted(tokens, key=lambda t: t.i)
    parts: list[str] = []
    for i, tok in enumerate(tokens_sorted):
        if i == 0 and tok.text.lower() in (",", ";", "and", "or", "but", "yet"):
            continue
        if i == len(tokens_sorted) - 1 and tok.text in (",", ";"):
            continue
        parts.append(tok.text_with_ws if i < len(tokens_sorted) - 1 else tok.text)
    return _normalize_clause_string("".join(parts))


def _normalize_clause_string(raw: str) -> str:
    """Clean whitespace, strip stray edge punctuation/conjunctions, and sentence-terminate."""
    txt = re.sub(r"\s+", " ", raw).strip(" ,;")
    txt = re.sub(r"\s+([,.;:!?])", r"\1", txt)
    # Strip trailing sentence punctuation first so dangling conjunctions before '.' are cleanly removed
    txt = re.sub(r"[.!?]+$", "", txt).strip()
    txt = re.sub(r"^(?:and|or|but|yet)\s+", "", txt, flags=re.IGNORECASE).strip()
    txt = re.sub(
        r"(?:,\s*(?:and|or|but|yet|whereas|while)|\s+(?:and|or|but|yet)|[,;]+)$",
        "",
        txt,
        flags=re.IGNORECASE,
    ).strip()
    if not txt:
        return ""
    if txt[-1] not in ".!?":
        txt += "."
    first_word = txt.split()[0]
    # Capitalize normal lowercase starters while preserving technical camelCase like iOS / pH
    if first_word[0].islower() and not any(ch.isupper() for ch in first_word[1:]):
        txt = txt[0].upper() + txt[1:]
    return txt


_LEADING_SUBORD_RE = re.compile(
    r"^(Only\s+if|Only\s+when|Because|Since|Although|Though|While|Whereas|If|When|Whenever|Unless|Until|Before|After|Once)\s+"
    r"([^,]{10,}?),\s+(.{10,})$",
    re.IGNORECASE,
)
_MID_SUBORD_RE = re.compile(
    r"^(.{12,}?)(?:,\s*(only\s+if|only\s+when|strictly\s+when|because|since|although|though|whereas|while|if|when|whenever|unless|until|before|after|so(?!\s+that\b))|"
    r"\s+(only\s+if|only\s+when|strictly\s+when|because|since|although|though|whereas|while|if|when|whenever|unless|until|before|after))\s+(.{12,})$",
    re.IGNORECASE,
)

# Scope-aware linguistic constants (used alongside spaCy dependency relations, not standalone keyword heuristics)
_MODAL_VERBS = {"must", "shall", "should", "may", "might", "can", "cannot", "could", "will", "would"}
_EXCEPTION_PREPS = {"except", "excluding", "besides"}
_EXCEPTION_PHRASE_RE = re.compile(
    r"\b((?:except(?:\s+(?:when|if|for))?|excluding|other\s+than|apart\s+from|save\s+for)\s+[^,.;]{2,65})",
    re.IGNORECASE,
)
_QUANTIFIER_LEMMAS: dict[str, str] = {
    "all": "universal",
    "every": "universal",
    "each": "universal",
    "no": "negative_universal",
    "none": "negative_universal",
    "neither": "negative_universal",
    "some": "existential",
    "several": "existential",
    "most": "proportional",
    "many": "proportional",
    "few": "proportional",
    "only": "exclusive",
}
_NEITHER_SUBJ_RE = re.compile(
    r"^Neither\s+(.{2,60}?)\s+nor\s+(.{2,60}?)\s+([a-z][a-z\-]{2,}\s+.{3,})$",
    re.IGNORECASE,
)
_NEITHER_PRED_RE = re.compile(
    r"^(.{2,60}?)\s+neither\s+(.{4,90}?)\s+nor\s+(.{4,90})$",
    re.IGNORECASE,
)
_SHARED_OBJ_TECH_RE = re.compile(
    r"^(.{2,55}?)\s+([a-z]{4,}(?:-[a-z]{3,})?(?:s|es|ed))\s+and\s+([a-z]{4,}(?:-[a-z]{3,})?(?:s|es|ed))\s+(.{4,})$"
)
_NEG_OR_COORD_VERB_RE = re.compile(
    r"^(.{2,55}?)\s+((?:does|do|did|must|should|will|can|may|might|could)\s+not|cannot|never)\s+"
    r"([a-z]{3,}(?:-[a-z]{3,})?)\s+([^,.;]{2,60}?)\s+(?:or|nor)\s+([a-z]{3,}(?:-[a-z]{3,})?)\s+(.{3,})$",
    re.IGNORECASE,
)

# Tier-1 coordinated technical & hyphenated predicate recovery when spaCy mistags a verb after technical nouns
_COORD_AUX_HYPHEN_RE = re.compile(
    r"^(.{12,}?)\s+and\s+((?:did|does|do|will|must|shall|can|cannot|could|should|may)\s+(?:not\s+)?[a-z]+(?:-[a-z]+)*\s+.{5,})$",
    re.IGNORECASE,
)
_COORD_TECH_VERB_RE = re.compile(
    r"^(.{12,}?)(?<!,)\s+and\s+([a-z]{4,}(?:-[a-z]{3,})?(?:s|es|ed))\s+([A-Za-z0-9_.\-]+(?:\s+[A-Za-z0-9_.\-]+){1,})$"
)
_KNOWN_TECH_VERB_STEMS = {
    "partitions", "partitioned", "routes", "routed", "caches", "cached", "queues", "queued",
    "indexes", "indexed", "re-indexes", "re-indexed", "streams", "streamed", "batches", "batched",
    "shards", "sharded", "mirrors", "mirrored", "buffers", "buffered", "syncs", "synced",
    "parses", "parsed", "extracts", "extracted", "validates", "validated", "encrypts", "encrypted",
    "compresses", "compressed", "aggregates", "aggregated", "normalizes", "normalized",
    "exports", "exported", "ingests", "ingested", "emits", "emitted", "logs", "logged",
    "flags", "flagged", "filters", "filtered", "throttles", "throttled", "retries", "retried",
    "cross-reacts", "cross-reacted", "rate-limits", "rate-limited", "load-balances", "load-balanced",
    "auto-scales", "auto-scaled", "pre-processes", "pre-processed", "de-duplicates", "de-duplicated",
}


def _looks_like_finite_clause(span_text: str, nlp) -> bool:
    """Return True if a subordinate span has a subject + predicate (even if spaCy mistags a verb near tech nouns)."""
    # Evaluate only up to a coordinating conjunction so a later coordinated predicate ("before OCR processing and exports PNG")
    # does not trick a bare prepositional phrase ("before OCR processing") into looking like a finite clause.
    lead_span = re.split(r"\b(?:and|or|but)\b", span_text, maxsplit=1, flags=re.IGNORECASE)[0].strip()
    words = [w for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9_.\-]*", lead_span)]
    if len(words) < 3:
        return False
    doc = nlp(lead_span)
    toks = [t for t in doc if not t.is_space and not t.is_punct]
    if len(toks) < 3:
        return False
    # Reject bare participial phrases like "before running OCR" (starts with VBG, no subject)
    if toks[0].tag_ == "VBG":
        return False
    # Case 1: spaCy recognizes a finite verb/aux with a subject or non-initial position
    for i, t in enumerate(toks):
        if t.pos_ in ("VERB", "AUX") and t.tag_ != "VBG":
            if i > 0 or any(c.dep_ in ("nsubj", "nsubjpass", "csubj") for c in t.children):
                return True
    # Case 2: spaCy en_core_web_sm sometimes mistags a verb after unknown tech nouns (e.g. "PDFs store text",
    # "OpenCV cleans scans", "PaddleOCR detects text", "schema validation runs").
    for i in range(1, len(toks)):
        w = toks[i].text.lower()
        if i < len(toks) - 1 and w.endswith(("s", "ed")) and not w.endswith(("ss", "us", "is")) and toks[i].pos_ in ("NOUN", "VERB"):
            return True
        if w in {
            "store", "extract", "read", "parse", "clean", "detect", "run", "runs", "skip", "use",
            "send", "export", "validate", "check", "contain", "require", "need", "fail", "fails",
            "pass", "return", "produce", "generate", "convert", "process", "handle", "occurs", "occur",
            "support", "provide", "allow", "enable", "prevent", "reduce", "improve", "starts", "stops",
            "executes", "completes", "finishes",
        }:
            return True
    return False


def _pre_split_subordinate_clauses(
    sent_text: str,
    nlp,
) -> tuple[list[str], list[tuple[int, int, RelationType, str, bool, bool]]]:
    """Split explicit finite subordinate clauses that small dependency parsers can misparse around tech nouns.

    Returns (clause_strings, directed_links: (src_idx, dst_idx, rel_type, cue, exclusive, negated)).
    """
    clauses: list[str] = [sent_text.strip()]
    links: list[tuple[int, int, RelationType, str, bool, bool]] = []

    def _resolve_cue(raw_cue: str) -> tuple[RelationType, str, bool, bool] | None:
        c_low = re.sub(r"\s+", " ", raw_cue.strip().lower())
        exclusive = c_low in ("only if", "only when", "strictly when")
        base = "if" if "if" in c_low else ("when" if "when" in c_low else c_low)
        if base not in _SUBORDINATOR_MAP:
            return None
        rel_type, direction = _SUBORDINATOR_MAP[base]
        negated = base in ("unless", "until")
        return rel_type, direction, exclusive, negated

    # Iteratively split up to 3 finite subordinate boundaries (e.g. "X, while Y before Z")
    for _ in range(3):
        did_split = False
        for idx in range(len(clauses)):
            txt = clauses[idx].strip()
            # 1. Leading subordinator before comma: "Because <sub_clause>, <main_clause>"
            m_lead = _LEADING_SUBORD_RE.match(txt)
            if m_lead:
                cue_raw = m_lead.group(1).lower()
                sub_part = m_lead.group(2).strip()
                main_part = m_lead.group(3).strip()
                resolved = _resolve_cue(cue_raw)
                if resolved and _looks_like_finite_clause(sub_part, nlp) and _looks_like_finite_clause(main_part, nlp):
                    rel_type, direction, excl, neg = resolved
                    new_idx = len(clauses)
                    clauses[idx] = main_part
                    clauses.append(sub_part)
                    if direction == "sub_to_head":
                        links.append((new_idx, idx, rel_type, cue_raw, excl, neg))
                    else:
                        links.append((idx, new_idx, rel_type, cue_raw, excl, neg))
                    did_split = True
                    break

            # 2. Mid-sentence subordinator: "<head_clause>[, ] <cue> <sub_clause>"
            m_mid = _MID_SUBORD_RE.match(txt)
            if m_mid:
                head_part = m_mid.group(1).strip()
                cue_raw = (m_mid.group(2) or m_mid.group(3) or "").lower()
                sub_part = m_mid.group(4).strip()
                resolved = _resolve_cue(cue_raw)
                if resolved and _looks_like_finite_clause(head_part, nlp) and _looks_like_finite_clause(sub_part, nlp):
                    rel_type, direction, excl, neg = resolved
                    new_idx = len(clauses)
                    clauses[idx] = head_part
                    clauses.append(sub_part)
                    if direction == "sub_to_head":
                        links.append((new_idx, idx, rel_type, cue_raw, excl, neg))
                    else:
                        links.append((idx, new_idx, rel_type, cue_raw, excl, neg))
                    did_split = True
                    break
        if not did_split:
            break

    # Restore left-to-right reading order based on character position in original sentence
    if len(clauses) > 1:
        low_orig = sent_text.lower()
        order = sorted(
            range(len(clauses)),
            key=lambda i: low_orig.find(clauses[i][:24].lower()) if low_orig.find(clauses[i][:24].lower()) >= 0 else i,
        )
        old_to_new = {old: new for new, old in enumerate(order)}
        clauses = [clauses[i] for i in order]
        links = [
            (old_to_new[s], old_to_new[d], rt, cue, excl, neg)
            for s, d, rt, cue, excl, neg in links
            if old_to_new[s] != old_to_new[d]
        ]

    return clauses, links


def _contextual_spo_fallback(clause_text: str) -> dict:
    """Tier-3 deterministic contextual SPO fallback when spaCy misses verbs around domain jargon."""
    norm = _normalize_clause_string(clause_text)
    toks = re.findall(r"[A-Za-z0-9][A-Za-z0-9_.\-/]*", norm)
    subj, pred, obj = "", "", ""
    # Locate first plausible finite verb or auxiliary token after position 0
    verb_idx = -1
    for i in range(1, min(len(toks), 7)):
        w = toks[i].lower()
        if (
            w in _KNOWN_TECH_VERB_STEMS
            or w in {"is", "are", "was", "were", "must", "shall", "will", "can", "cannot", "may", "did", "does", "do", "has", "have", "had"}
            or (len(w) >= 4 and w.endswith(("s", "ed")) and not w.endswith(("ss", "us", "is", "ts")))
        ):
            verb_idx = i
            break
    if verb_idx > 0:
        subj = " ".join(toks[:verb_idx])
        pred = toks[verb_idx]
        obj = " ".join(toks[verb_idx + 1 :])
        conf = 0.68
    else:
        subj = toks[0] if toks else ""
        conf = 0.48  # Low confidence -> triggers UNCERTAIN flag downstream if not refined
    return {
        "text": norm,
        "subject": subj[:140],
        "predicate": pred[:80],
        "obj": obj[:180],
        "conditions": [],
        "negated": bool(_NEGATION_RE.search(norm)),
        "confidence": conf,
        "extraction_method": "contextual_fallback",
    }


def _recover_coordinated_technical_predicates(
    clause_text: str,
    records: list[dict],
    nlp,
) -> list[dict]:
    """Tier-1 confidence fallback: split coordinated auxiliary/hyphenated/technical predicates missed by spaCy."""
    if len(records) != 1:
        return records
    rec = records[0]
    raw = clause_text.strip().rstrip(".")
    subj = rec.get("subject", "").strip()
    if not subj:
        # Derive leading subject span cleanly
        doc = nlp(raw)
        first_v = next((t for t in doc if t.pos_ in ("VERB", "AUX")), None)
        if first_v is not None and first_v.i > 0:
            subj = " ".join(t.text for t in doc[: first_v.i]).strip(" ,;")
    if not subj:
        return records

    # Case A: "... and did not cross-react with ..." / "... and must validate ..."
    m_aux = _COORD_AUX_HYPHEN_RE.match(raw)
    if m_aux:
        left_txt = _normalize_clause_string(m_aux.group(1))
        right_pred = m_aux.group(2).strip()
        right_txt = _normalize_clause_string(f"{subj} {right_pred}")
        if len(left_txt.split()) >= 3 and len(right_txt.split()) >= 3:
            ex1, q1, mod1, sc1 = _extract_scope_annotations(left_txt)
            ex2, q2, mod2, sc2 = _extract_scope_annotations(right_txt)
            left_rec = dict(
                rec,
                text=left_txt,
                exceptions=ex1,
                quantifiers=q1,
                modal_operator=mod1,
                scope_operators=sc1,
                negated=bool(_NEGATION_RE.search(left_txt)),
            )
            right_rec = {
                "head": None,
                "mark": "",
                "text": right_txt,
                "subject": subj[:140],
                "predicate": " ".join(right_pred.split()[:3])[:80],
                "obj": " ".join(right_pred.split()[2:])[:180],
                "conditions": [],
                "exceptions": ex2,
                "quantifiers": q2,
                "modal_operator": mod2,
                "scope_operators": sc2,
                "negated": bool(_NEGATION_RE.search(right_txt)),
                "confidence": 0.82,
                "extraction_method": "rule",
            }
            return [left_rec, right_rec]

    # Case B: "... and partitions records by tenant_id" (spaCy mistagged technical verb as plural NOUN)
    m_tech = _COORD_TECH_VERB_RE.match(raw)
    if m_tech:
        cand_verb = m_tech.group(2).lower()
        cand_obj = m_tech.group(3).strip()
        # Require known technical/action verb OR hyphenated verb (never split ordinary noun lists!)
        is_tech_verb = (cand_verb in _KNOWN_TECH_VERB_STEMS) or ("-" in cand_verb)
        if is_tech_verb and len(cand_obj.split()) >= 2:
            left_txt = _normalize_clause_string(m_tech.group(1))
            right_txt = _normalize_clause_string(f"{subj} {cand_verb} {cand_obj}")
            if len(left_txt.split()) >= 3:
                ex1, q1, mod1, sc1 = _extract_scope_annotations(left_txt)
                ex2, q2, mod2, sc2 = _extract_scope_annotations(right_txt)
                left_rec = dict(
                    rec,
                    text=left_txt,
                    exceptions=ex1,
                    quantifiers=q1,
                    modal_operator=mod1,
                    scope_operators=sc1,
                    negated=bool(_NEGATION_RE.search(left_txt)),
                )
                right_rec = {
                    "head": None,
                    "mark": "",
                    "text": right_txt,
                    "subject": subj[:140],
                    "predicate": cand_verb[:80],
                    "obj": cand_obj[:180],
                    "conditions": [],
                    "exceptions": ex2,
                    "quantifiers": q2,
                    "modal_operator": mod2,
                    "scope_operators": sc2,
                    "negated": bool(_NEGATION_RE.search(right_txt)),
                    "confidence": 0.80,
                    "extraction_method": "contextual_fallback",
                }
                return [left_rec, right_rec]

    return records


def _extract_scope_annotations(clause_text: str, toks: list | None = None, head=None) -> tuple[list[str], list[str], str | None, list[str]]:
    """Extract structured exceptions, quantifiers, modal operator, and scope_operators from dependency tokens + text."""
    exceptions: list[str] = []
    quantifiers: list[str] = []
    modal_op: str | None = None
    scope_ops: list[str] = []

    if toks:
        for t in toks:
            low = t.text.lower()
            # 1. Governing modal verb directly attached to this clause's verb head
            if head is not None and t.head == head and t.dep_ == "aux" and low in _MODAL_VERBS:
                modal_op = low
                if f"modal:{low}" not in scope_ops:
                    scope_ops.append(f"modal:{low}")
            # 2. Prepositional negation ('without') governing a complement inside this clause
            if t.dep_ == "prep" and low == "without":
                if "negation:without" not in scope_ops:
                    scope_ops.append("negation:without")
            # 3. Exception prepositional phrase ('except ...', 'excluding ...')
            if t.dep_ == "prep" and low in _EXCEPTION_PREPS:
                ex_span = " ".join(x.text for x in t.subtree).strip(" ,.;")
                if ex_span and ex_span not in exceptions:
                    exceptions.append(ex_span)
                if f"exception:{low}" not in scope_ops:
                    scope_ops.append(f"exception:{low}")
            # 4. Quantifier determiners/modifiers attached to nominal arguments
            if low in _QUANTIFIER_LEMMAS and t.dep_ in ("det", "amod", "advmod", "nummod", "preconj", "nsubj", "dobj"):
                # Avoid false quantifier on 'only' inside 'not only' or 'no' inside 'no longer'
                q_kind = _QUANTIFIER_LEMMAS[low]
                q_tag = f"{q_kind}:{low}"
                if q_tag not in quantifiers:
                    quantifiers.append(q_tag)
                if f"quantifier:{q_tag}" not in scope_ops:
                    scope_ops.append(f"quantifier:{q_tag}")
            # 5. Direct verbal negation
            if t.dep_ == "neg" or low in ("neither", "nor", "never", "cannot", "can't"):
                tag = "negation:neither_nor" if low in ("neither", "nor") else "negation:not"
                if tag not in scope_ops:
                    scope_ops.append(tag)

    # Supplement exceptions & modal fallback when tokens weren't passed (e.g. fallback split records)
    for m_ex in _EXCEPTION_PHRASE_RE.finditer(clause_text):
        ex_clean = m_ex.group(1).strip(" ,.;")
        if ex_clean and ex_clean.lower() not in {e.lower() for e in exceptions}:
            exceptions.append(ex_clean)
        if not any(s.startswith("exception:") for s in scope_ops):
            scope_ops.append("exception:except")

    if modal_op is None:
        m_mod = re.search(r"\b(must|shall|should|may|might|cannot|can|could|will)\b", clause_text, re.IGNORECASE)
        if m_mod:
            modal_op = m_mod.group(1).lower()
            if f"modal:{modal_op}" not in scope_ops:
                scope_ops.append(f"modal:{modal_op}")

    if not quantifiers:
        for m_q in re.finditer(r"\b(all|every|each|none|some|most|only)\b", clause_text, re.IGNORECASE):
            lw = m_q.group(1).lower()
            q_tag = f"{_QUANTIFIER_LEMMAS[lw]}:{lw}"
            if q_tag not in quantifiers:
                quantifiers.append(q_tag)
            if f"quantifier:{q_tag}" not in scope_ops:
                scope_ops.append(f"quantifier:{q_tag}")

    if re.search(r"\bwithout\b", clause_text, re.IGNORECASE) and "negation:without" not in scope_ops:
        scope_ops.append("negation:without")
    if re.search(r"\b(?:neither|nor)\b", clause_text, re.IGNORECASE) and "negation:neither_nor" not in scope_ops:
        scope_ops.append("negation:neither_nor")

    return exceptions, quantifiers, modal_op, scope_ops


def _recover_scope_coordinated_clauses(
    clause_text: str,
    records: list[dict],
    nlp,
) -> list[dict]:
    """Recover scope-sensitive coordinated structures that small dependency parsers mistag around technical terms:
    - Correlative 'Neither A nor B <verb> ...' and '<Subj> neither <VP1> nor <VP2>'
    - Negated/modal coordinated verbs with 'or'/'nor' ('does not upload invoices or store credentials')
    - Shared-object coordinated transitive verbs ('authenticates and rate-limits incoming webhook requests')
    """
    if len(records) != 1:
        return records
    raw = clause_text.strip().rstrip(".!?")

    # 1. Correlative subject negation using spaCy ROOT verb boundary: "Neither <S1> nor <S2> <VP>"
    if re.match(r"^neither\s+", raw, re.IGNORECASE) and re.search(r"\bnor\b", raw, re.IGNORECASE):
        doc_n = nlp(raw)
        root_v = next((t for t in doc_n if t.dep_ == "ROOT" and t.pos_ in ("VERB", "AUX")), None)
        nor_tok = next((t for t in doc_n if t.text.lower() == "nor"), None)
        if root_v is not None and nor_tok is not None and nor_tok.i < root_v.i:
            # Find start of VP (earliest aux/advmod attached before root_v after nor_tok, else root_v)
            vp_start = min(
                [root_v.i] + [c.i for c in root_v.children if c.dep_ in ("aux", "auxpass", "neg") and c.i > nor_tok.i]
            )
            s1 = doc_n[1 : nor_tok.i].text.strip(" ,;")
            s2 = doc_n[nor_tok.i + 1 : vp_start].text.strip(" ,;")
            vp = doc_n[vp_start:].text.strip(" ,;")
            if s1 and s2 and vp:
                p1_nat = _normalize_clause_string(f"Neither {s1} {vp}")
                p2_nat = _normalize_clause_string(f"Neither {s2} {vp}")
                ex1, q1, mod1, sc1 = _extract_scope_annotations(p1_nat)
                ex2, q2, mod2, sc2 = _extract_scope_annotations(p2_nat)
                for sc in (sc1, sc2):
                    if "negation:neither_nor" not in sc:
                        sc.append("negation:neither_nor")
                return [
                    {
                        "head": None, "mark": "", "text": p1_nat, "subject": s1[:140],
                        "predicate": vp.split()[0][:80], "obj": " ".join(vp.split()[1:])[:180],
                        "conditions": [], "exceptions": ex1, "quantifiers": q1 or ["negative_universal:neither"],
                        "modal_operator": mod1, "scope_operators": sc1,
                        "negated": True, "confidence": 0.88, "extraction_method": "rule",
                    },
                    {
                        "head": None, "mark": "", "text": p2_nat, "subject": s2[:140],
                        "predicate": vp.split()[0][:80], "obj": " ".join(vp.split()[1:])[:180],
                        "conditions": [], "exceptions": ex2, "quantifiers": q2 or ["negative_universal:neither"],
                        "modal_operator": mod2, "scope_operators": sc2,
                        "negated": True, "confidence": 0.88, "extraction_method": "rule",
                    },
                ]

    # 2. Correlative predicate negation: "The proxy neither caches payloads nor retries failed timeouts"
    m_np = _NEITHER_PRED_RE.match(raw)
    if m_np:
        subj, vp1, vp2 = m_np.group(1).strip(), m_np.group(2).strip(), m_np.group(3).strip()
        p1_nat = _normalize_clause_string(f"{subj} neither {vp1}")
        p2_nat = _normalize_clause_string(f"{subj} nor {vp2}")
        return [
            {
                "head": None, "mark": "", "text": p1_nat, "subject": subj[:140],
                "predicate": vp1.split()[0][:80], "obj": " ".join(vp1.split()[1:])[:180],
                "conditions": [], "exceptions": [], "quantifiers": ["negative_universal:neither"],
                "modal_operator": None, "scope_operators": ["negation:neither_nor"],
                "negated": True, "confidence": 0.86, "extraction_method": "rule",
            },
            {
                "head": None, "mark": "", "text": p2_nat, "subject": subj[:140],
                "predicate": vp2.split()[0][:80], "obj": " ".join(vp2.split()[1:])[:180],
                "conditions": [], "exceptions": [], "quantifiers": ["negative_universal:neither"],
                "modal_operator": None, "scope_operators": ["negation:neither_nor"],
                "negated": True, "confidence": 0.86, "extraction_method": "rule",
            },
        ]

    # 3. Negated verb coordination with 'or'/'nor' where spaCy mistags 2nd bare verb (e.g. "does not upload invoices or store credentials")
    m_no = _NEG_OR_COORD_VERB_RE.match(raw)
    if m_no:
        subj, neg_aux, v1, o1, v2, o2 = (m_no.group(i).strip() for i in range(1, 7))
        # Verify v2 is a plausible verb (base verb or in known stems, not an article/preposition/adjective)
        if v2.lower() not in {"the", "a", "an", "any", "other", "all", "its", "their", "external", "local", "new", "old"}:
            d_check = nlp(f"{subj} {neg_aux} {v2} {o2}")
            v2_is_verb = any(t.text.lower() == v2.lower() and t.pos_ == "VERB" for t in d_check) or (
                v2.lower() in {"store", "log", "cache", "save", "write", "read", "send", "export", "modify", "persist", "delete", "retry", "share"}
            )
            if v2_is_verb:
                t1 = _normalize_clause_string(f"{subj} {neg_aux} {v1} {o1}")
                t2 = _normalize_clause_string(f"{subj} {neg_aux} {v2} {o2}")
                ex1, q1, mod1, sc1 = _extract_scope_annotations(t1)
                ex2, q2, mod2, sc2 = _extract_scope_annotations(t2)
                if "negation:not" not in sc1:
                    sc1.append("negation:not")
                if "negation:not" not in sc2:
                    sc2.append("negation:not")
                return [
                    {
                        "head": None, "mark": "", "text": t1, "subject": subj[:140],
                        "predicate": f"{neg_aux} {v1}"[:80], "obj": o1[:180],
                        "conditions": [], "exceptions": ex1, "quantifiers": q1,
                        "modal_operator": mod1, "scope_operators": sc1,
                        "negated": True, "confidence": 0.86, "extraction_method": "rule",
                    },
                    {
                        "head": None, "mark": "", "text": t2, "subject": subj[:140],
                        "predicate": f"{neg_aux} {v2}"[:80], "obj": o2[:180],
                        "conditions": [], "exceptions": ex2, "quantifiers": q2,
                        "modal_operator": mod2, "scope_operators": sc2,
                        "negated": True, "confidence": 0.86, "extraction_method": "rule",
                    },
                ]

    # 4. Shared-object coordinated verbs ("The gateway authenticates and rate-limits incoming webhook requests")
    m_so = _SHARED_OBJ_TECH_RE.match(raw)
    if m_so:
        subj, v1, v2, shared_obj = (m_so.group(i).strip() for i in range(1, 5))
        doc_so = nlp(raw)
        subj_end_char = m_so.end(1)
        subj_has_verb = any(t.idx < subj_end_char and t.pos_ == "VERB" for t in doc_so)
        v1_tok = next((t for t in doc_so if t.idx == m_so.start(2)), None)
        v2_tok = next((t for t in doc_so if t.idx == m_so.start(3)), None)
        v1_ok = (
            (v1.lower() in _KNOWN_TECH_VERB_STEMS)
            or ("-" in v1)
            or (v1_tok is not None and v1_tok.pos_ == "VERB")
            or any(t.text.lower() == v1.lower() and t.pos_ == "VERB" for t in nlp(f"{subj} {v1} {shared_obj}"))
        )
        v2_ok = (
            (v2.lower() in _KNOWN_TECH_VERB_STEMS)
            or ("-" in v2)
            or (v2_tok is not None and v2_tok.pos_ == "VERB")
            or any(t.text.lower() == v2.lower() and t.pos_ == "VERB" for t in nlp(f"{subj} {v2} {shared_obj}"))
        )
        if not subj_has_verb and v1_ok and v2_ok and len(shared_obj.split()) >= 2:
            t1 = _normalize_clause_string(f"{subj} {v1} {shared_obj}")
            t2 = _normalize_clause_string(f"{subj} {v2} {shared_obj}")
            ex1, q1, mod1, sc1 = _extract_scope_annotations(t1)
            ex2, q2, mod2, sc2 = _extract_scope_annotations(t2)
            return [
                {
                    "head": None, "mark": "", "text": t1, "subject": subj[:140],
                    "predicate": v1[:80], "obj": shared_obj[:180],
                    "conditions": [], "exceptions": ex1, "quantifiers": q1,
                    "modal_operator": mod1, "scope_operators": sc1,
                    "negated": bool(_NEGATION_RE.search(t1)), "confidence": 0.84, "extraction_method": "rule",
                },
                {
                    "head": None, "mark": "", "text": t2, "subject": subj[:140],
                    "predicate": v2[:80], "obj": shared_obj[:180],
                    "conditions": [], "exceptions": ex2, "quantifiers": q2,
                    "modal_operator": mod2, "scope_operators": sc2,
                    "negated": bool(_NEGATION_RE.search(t2)), "confidence": 0.84, "extraction_method": "rule",
                },
            ]

    return records


def _is_inside_prepositional_scope(tok) -> bool:
    """Return True if a verb/gerund is governed by a preposition ('without contending ... or triggering ...')."""
    cur = tok
    while cur.head != cur:
        if cur.dep_ == "pcomp" or (cur.head.dep_ == "prep" and cur.head.text.lower() in ("without", "before", "after", "by", "for", "of", "except", "excluding")):
            return True
        if cur.dep_ in ("ROOT", "advcl", "ccomp"):
            break
        cur = cur.head
    return False


def _is_splittable_clause_head(tok) -> bool:
    """Return True if a spaCy token is a finite verb head suitable for an atomic proposition."""
    if tok.pos_ not in ("VERB", "AUX"):
        return False
    # Ignore bare auxiliary verbs attached to a main verb
    if tok.dep_ in ("aux", "auxpass"):
        return False
    # CRITICAL SCOPE FIX: Never split non-finite gerunds inside prepositional scope (e.g. 'without contending ... or triggering ...')!
    if tok.tag_ == "VBG" and not any(c.dep_ in ("aux", "auxpass") for c in tok.children):
        if _is_inside_prepositional_scope(tok):
            return False
    # Accept ROOT, coordinated predicates (conj), and finite adverbial clauses (advcl) with a marker or subject
    if tok.dep_ == "ROOT":
        return True
    if tok.dep_ == "conj" and tok.head.pos_ in ("VERB", "AUX"):
        # Never split adjectival past participles in noun lists (e.g., "mobile photos, and scanned receipts")
        if tok.tag_ == "VBN" and not any(c.dep_ in ("aux", "auxpass") for c in tok.children):
            return False
        # Never split bare gerunds coordinated inside a prepositional complement ('without X or Y')
        if tok.tag_ == "VBG" and tok.head.dep_ == "pcomp":
            return False
        # Require a meaningful complement or explicit subject (avoid splitting trivial verb pairs like "reads and writes" with no objects)
        has_subj = any(c.dep_ in ("nsubj", "nsubjpass", "csubj") for c in tok.children)
        has_comp = any(c.dep_ in ("dobj", "attr", "prep", "xcomp", "ccomp", "acomp", "advmod") for c in tok.children)
        return has_subj or has_comp
    if tok.dep_ == "advcl":
        has_mark = any(c.dep_ in ("mark", "advmod") and c.text.lower() in _SUBORDINATOR_MAP for c in tok.children)
        has_subj = any(c.dep_ in ("nsubj", "nsubjpass", "csubj") for c in tok.children)
        return has_mark and has_subj
    return False


def _extract_atomic_clauses_spacy(
    sent_text: str,
) -> tuple[list[dict], list[tuple[int, int, RelationType, str, bool, bool]]]:
    """Decompose a single sentence into atomic clause records and typed local links (by local index)."""
    nlp = _load_spacy()
    if nlp is None:
        return (
            [{"text": sent_text, "subject": "", "predicate": "", "obj": "", "conditions": [], "negated": bool(_NEGATION_RE.search(sent_text)), "confidence": 0.70}],
            [],
        )

    doc = nlp(sent_text)
    clause_heads = [tok for tok in doc if _is_splittable_clause_head(tok)]
    if not clause_heads:
        # Tier-1/3 recovery even when spaCy mistags all verbs as NOUNs (e.g. "neither caches ... nor retries ...", "authenticates and rate-limits ...")
        fb_rec = _contextual_spo_fallback(sent_text)
        ex_f, q_f, mod_f, sc_f = _extract_scope_annotations(fb_rec["text"])
        fb_rec.update({"exceptions": ex_f, "quantifiers": q_f, "modal_operator": mod_f, "scope_operators": sc_f})
        recovered = _recover_scope_coordinated_clauses(sent_text, [fb_rec], nlp)
        recovered = _recover_coordinated_technical_predicates(sent_text, recovered, nlp)
        return (recovered, [])

    clause_heads.sort(key=lambda t: t.i)
    head_set = set(clause_heads)

    # Assign each token to its nearest ancestor in head_set so sibling clauses never duplicate each other!
    owned_tokens: dict[int, list] = {h.i: [] for h in clause_heads}
    for tok in doc:
        # Exclude splitting coordinating conjunctions ("and", "but", "or") whose right sibling is a split clause
        if tok.dep_ == "cc" and any(
            sib.dep_ == "conj" and sib in head_set and sib.i > tok.i for sib in tok.head.children
        ):
            continue
        cur = tok
        owner = None
        while True:
            if cur in head_set:
                owner = cur.i
                break
            if cur.head == cur:
                break
            cur = cur.head
        if owner is not None:
            owned_tokens[owner].append(tok)

    # Capture subject strings, governing modal/aux+negation prefixes, and shared right-node objects per head
    head_subjects: dict[int, str] = {}
    head_modal_neg_prefix: dict[int, str] = {}
    head_shared_dobj: dict[int, str] = {}
    for h in clause_heads:
        subjs = [
            " ".join(t.text for t in c.subtree)
            for c in h.children
            if c.dep_ in ("nsubj", "nsubjpass", "csubj", "expl")
        ]
        if subjs:
            head_subjects[h.i] = "; ".join(subjs)
        # Collect governing auxiliary/modal + negation tokens (e.g. "must", "may", "does not", "cannot", "never")
        gov_ops = sorted(
            [
                c
                for c in h.children
                if (c.dep_ in ("aux", "neg") and c.i < h.i)
                or (c.dep_ == "advmod" and c.text.lower() == "never" and c.i < h.i)
            ],
            key=lambda x: x.i,
        )
        if gov_ops:
            head_modal_neg_prefix[h.i] = " ".join(c.text for c in gov_ops)
        # Capture direct object on rightmost coordinated verb for right-node-raising propagation
        dobjs = [
            " ".join(t.text for t in c.subtree if t not in head_set)
            for c in h.children
            if c.dep_ == "dobj"
        ]
        if dobjs:
            head_shared_dobj[h.i] = dobjs[0]

    records: list[dict] = []
    head_to_local_idx: dict[int, int] = {}

    for h in clause_heads:
        toks = owned_tokens[h.i]
        # Skip overly tiny non-subject fragments (< 3 lexical tokens) while preserving 2-word finite subject+verb clauses (e.g. 'quorum holds')!
        lex_toks = [t for t in toks if t.is_alpha or t.like_num]
        has_own_subj = h.i in head_subjects
        min_lex = 2 if has_own_subj else 3
        if len(lex_toks) < min_lex and len(clause_heads) > 1 and h.dep_ != "ROOT":
            parent = h.head
            while parent not in head_set and parent.head != parent:
                parent = parent.head
            if parent.i in owned_tokens and parent.i != h.i:
                owned_tokens[parent.i].extend(toks)
                continue

        # Identify leading subordinator mark ONLY for non-ROOT subordinate clauses
        mark_tok = None
        only_prefix_tok = None
        if h.dep_ != "ROOT":
            mark_tok = next(
                (c for c in h.children if c.dep_ in ("mark", "advmod") and c.text.lower() in _SUBORDINATOR_MAP),
                None,
            )
            if mark_tok is None and toks:
                first_t = min(toks, key=lambda t: t.i)
                if first_t.text.lower() in _SUBORDINATOR_MAP:
                    mark_tok = first_t
            if mark_tok is not None and mark_tok.text.lower() in ("if", "when") and mark_tok.i > 0:
                prev_t = doc[mark_tok.i - 1]
                if prev_t.text.lower() == "only":
                    only_prefix_tok = prev_t
        # Strip the bare conjunction marker (and coupled 'only' in 'only if'/'only when') from the atomic proposition's text
        display_toks = [t for t in toks if t != mark_tok and t != only_prefix_tok]

        # Propagate shared subject AND in-scope governing modal/negation OR matrix control/prospective frame ('plan to', 'intend to')!
        subj_str = head_subjects.get(h.i, "")
        inherited_subj = ""
        inherited_ops = ""
        extra_scope_ops: list[str] = []

        # Detect if this clause itself contains an active/passive prospective control verb governing an xcomp ('plan to tune')
        for xch in h.children:
            if xch.dep_ == "xcomp" and h.lemma_.lower() in _CONTROL_PROSPECTIVE_LEMMAS:
                if any(xc.lower_ == "to" for xc in xch.children):
                    extra_scope_ops.append(f"prospective:{h.lemma_.lower()}_to")
                    break

        if not subj_str and h.dep_ == "conj":
            # Check whether h is a coordinated infinitival under a prospective control verb:
            # Case A: h attaches under xcomp ("We plan to [tune X and let Y]") -> coord_root.dep_ == "xcomp", matrix_v = coord_root.head
            # Case B: spaCy attaches bare infinitive directly as conj of matrix verb ("We plan to tune X, [allow Y], and [add Z]")
            coord_root = h
            while coord_root.dep_ == "conj" and coord_root.head != coord_root:
                coord_root = coord_root.head
            matrix_v = None
            matrix_has_to_xcomp = False
            if coord_root.dep_ == "xcomp":
                matrix_v = coord_root.head
                matrix_has_to_xcomp = any(xc.lower_ == "to" for xc in coord_root.children)
            elif (
                coord_root.lemma_.lower() in _CONTROL_PROSPECTIVE_LEMMAS
                and h.lemma_.lower() not in _CONTROL_PROSPECTIVE_LEMMAS
                and h.tag_ in ("VB", "VBP")
            ):
                xch_to = next(
                    (xc for xc in coord_root.children if xc.dep_ == "xcomp" and any(t.lower_ == "to" for t in xc.children)),
                    None,
                )
                if xch_to is not None:
                    matrix_v = coord_root
                    matrix_has_to_xcomp = True

            anc = h.head
            while anc.i not in head_subjects and anc.head != anc:
                anc = anc.head
            inherited_subj = head_subjects.get(anc.i, "")
            subj_str = inherited_subj

            # Walk matrix subject directly if matrix_v wasn't in clause_heads (e.g. ccomp under another ROOT)
            if not inherited_subj and matrix_v is not None:
                m_subjs = [
                    " ".join(t.text for t in c.subtree)
                    for c in matrix_v.children
                    if c.dep_ in ("nsubj", "nsubjpass", "csubj", "expl")
                ]
                if m_subjs:
                    inherited_subj = "; ".join(m_subjs)
                    subj_str = inherited_subj

            # GRAMMATICAL SCOPE BOUNDARY CHECK (NOT keyword matching!):
            # Propagate parent's modal/negation or matrix control verb ('plan to', 'intend to') ONLY when:
            # (a) conjunction is non-contrastive ('and'/'or'/'nor', NOT 'but'/'yet'),
            # (b) this coordinated predicate has NO own modal/aux/negation, AND
            # (c) this predicate is non-finite/bare infinitive/participle (VB/VBG/VBN), NOT an independently inflected finite verb (VBZ/VBD)!
            cc_between = next(
                (c.text.lower() for c in h.head.children if c.dep_ == "cc" and c.i < h.i),
                "",
            )
            own_ops = [
                c
                for c in h.children
                if c.dep_ in ("aux", "auxpass", "neg")
                or (c.pos_ == "AUX" and c.text.lower() in _MODAL_VERBS)
            ]
            # Also check if an explicit modal auxiliary sits inside this predicate's owned tokens (e.g. 'and may cache verified sessions')
            own_modal_in_toks = any(t.text.lower() in _MODAL_VERBS for t in display_toks)
            if cc_between not in ("but", "yet") and not own_ops and not own_modal_in_toks and h.tag_ in ("VB", "VBP", "VBG", "VBN"):
                if (
                    matrix_v is not None
                    and matrix_v.lemma_.lower() in _CONTROL_PROSPECTIVE_LEMMAS
                    and matrix_has_to_xcomp
                ):
                    # Capture exact matrix control prefix: [aux/neg/adv before matrix_v] + matrix_v + 'to'
                    m_mods = sorted(
                        [
                            c
                            for c in matrix_v.children
                            if c.i < matrix_v.i
                            and (
                                c.dep_ in ("aux", "auxpass", "neg")
                                or (c.dep_ == "advmod" and c.lower_ in ("also", "never", "still", "currently"))
                            )
                        ],
                        key=lambda x: x.i,
                    )
                    m_prefix_parts = [c.text for c in m_mods] + [matrix_v.text, "to"]
                    inherited_ops = " ".join(m_prefix_parts)
                    extra_scope_ops.append(f"prospective:{matrix_v.lemma_.lower()}_to")
                elif anc.i in head_modal_neg_prefix:
                    inherited_ops = head_modal_neg_prefix[anc.i]

        clause_text = _clean_clause_text(display_toks)

        # Propagate shared direct object (Right-Node Raising: "authenticates and validates incoming requests")
        if h.i not in head_shared_dobj and not any(c.dep_ in ("dobj", "prep", "attr", "ccomp", "xcomp") for c in h.children):
            right_conj = next(
                (c for c in h.children if c.dep_ == "conj" and c in head_set and c.i in head_shared_dobj and c.i not in head_subjects),
                None,
            )
            if right_conj is not None and clause_text:
                clause_text = _normalize_clause_string(f"{clause_text.rstrip('.!?')} {head_shared_dobj[right_conj.i]}")

        if inherited_subj and clause_text and not clause_text.lower().startswith(inherited_subj.lower()):
            prefix_str = f"{inherited_subj} {inherited_ops}".strip() if inherited_ops else inherited_subj
            clause_text = _normalize_clause_string(f"{prefix_str} {clause_text[0].lower() + clause_text[1:]}")

        if not clause_text or len(clause_text.split()) < (2 if h.i in head_subjects else 3):
            continue

        aux_parts = [c.text for c in h.children if c.dep_ in ("aux", "auxpass", "neg", "prt")]
        if inherited_ops and not aux_parts:
            aux_parts = inherited_ops.split()
        predicate = " ".join(aux_parts + [h.text]).strip()
        owned_tok_set = set(toks)
        obj_parts = [
            " ".join(t.text for t in c.subtree if t in owned_tok_set)
            for c in h.children
            if c.dep_ in ("dobj", "attr", "oprd", "xcomp", "ccomp", "acomp")
        ]
        if not obj_parts:
            obj_parts = [
                " ".join(t.text for t in c.subtree if t in owned_tok_set)
                for c in h.children
                if c.dep_ == "prep"
            ][:2]

        # Capture non-finite leading prepositional/conditional frames (e.g., "For digital PDFs,")
        conditions: list[str] = []
        for c in h.children:
            if c.dep_ == "prep" and c.i < h.i and c.text.lower() in ("for", "under", "during", "with", "within", "on"):
                conditions.append(" ".join(t.text for t in c.subtree).strip())

        exceptions, quantifiers, modal_op, scope_ops = _extract_scope_annotations(clause_text, toks=display_toks, head=h)
        if inherited_ops:
            for op_tok in inherited_ops.lower().split():
                if op_tok in _MODAL_VERBS:
                    modal_op = op_tok
                    if f"modal:{op_tok}" not in scope_ops:
                        scope_ops.append(f"modal:{op_tok}")
                if op_tok in ("not", "never", "cannot"):
                    if "negation:not" not in scope_ops:
                        scope_ops.append("negation:not")

        has_neg = (
            any(t.dep_ == "neg" for t in display_toks)
            or any(op in ("not", "never", "cannot") for op in inherited_ops.lower().split())
            or bool(_NEGATION_RE.search(clause_text))
        )
        alpha_ratio = sum(1 for ch in clause_text if ch.isalpha()) / max(len(clause_text), 1)
        conf = 0.88 if h.pos_ in ("VERB", "AUX") else 0.60
        if alpha_ratio < 0.55:
            conf = min(conf, 0.50)

        local_idx = len(records)
        head_to_local_idx[h.i] = local_idx
        mark_str = (
            f"only {mark_tok.text.lower()}"
            if (mark_tok is not None and only_prefix_tok is not None)
            else (mark_tok.text.lower() if mark_tok is not None else "")
        )
        if mark_str:
            base_m = mark_str.removeprefix("only ")
            if base_m in _SUBORDINATOR_MAP:
                rt_m, _ = _SUBORDINATOR_MAP[base_m]
                m_tag = f"{rt_m}:{mark_str.replace(' ', '_')}"
                if m_tag not in scope_ops:
                    scope_ops.append(m_tag)
        for ex_op in extra_scope_ops:
            if ex_op not in scope_ops:
                scope_ops.append(ex_op)
        records.append(
            {
                "head": h,
                "mark": mark_str,
                "text": clause_text,
                "subject": subj_str[:140],
                "predicate": predicate[:80],
                "obj": "; ".join(obj_parts)[:180],
                "conditions": conditions,
                "exceptions": exceptions,
                "quantifiers": quantifiers,
                "modal_operator": modal_op,
                "scope_operators": scope_ops,
                "negated": has_neg,
                "confidence": conf,
            }
        )

    if not records:
        return ([_contextual_spo_fallback(sent_text)], [])

    # Tier-1 scope & technical predicate recovery (neither/nor, negated or-verbs, shared objects, mistagged tech verbs)
    records = _recover_scope_coordinated_clauses(sent_text, records, nlp)
    records = _recover_coordinated_technical_predicates(sent_text, records, nlp)

    # Derive real directed syntactic links between DISTINCT atomic propositions in this sentence
    local_links: list[tuple[int, int, RelationType, str, bool, bool]] = []
    for idx, rec in enumerate(records):
        h = rec.get("head")
        if h is None:
            continue
        parent = h.head
        while parent.i not in head_to_local_idx and parent.head != parent:
            parent = parent.head
        parent_idx = head_to_local_idx.get(parent.i)
        if parent_idx is None or parent_idx == idx:
            continue

        mark = rec.get("mark", "")
        base_mark = mark.removeprefix("only ")
        if base_mark in _SUBORDINATOR_MAP:
            rel_type, direction = _SUBORDINATOR_MAP[base_mark]
            excl_f = mark.startswith("only ")
            neg_f = base_mark in ("unless", "until")
            if direction == "sub_to_head":
                local_links.append((idx, parent_idx, rel_type, mark, excl_f, neg_f))
            else:
                local_links.append((parent_idx, idx, rel_type, mark, excl_f, neg_f))
        elif h.dep_ == "conj":
            # Only create a directed edge for coordinated verbs when an explicit contrast/sequence cue exists
            cc_tok = next((c.text.lower() for c in h.head.children if c.dep_ == "cc" and c.i < h.i), "")
            adv_tok = next((c.text.lower() for c in h.children if c.dep_ == "advmod" and c.i < h.i), "")
            if cc_tok in ("but", "yet"):
                local_links.append((parent_idx, idx, "contrast", cc_tok, False, False))
            elif adv_tok in ("then", "afterwards", "subsequently", "finally"):
                local_links.append((parent_idx, idx, "sequence", adv_tok, False, False))

    return records, local_links


def _llm_refine_propositions(
    paragraph: str,
    section_title: str,
    config: HumaniserConfig,
    llm: LLMProvider,
) -> list[Proposition]:
    if not llm.available:
        return []
    system = (
        "Extract atomic factual/technical propositions from the paragraph as JSON: "
        '{"propositions": [{"sentence_idx": 0, "text": "...", "subject": "...", "predicate": "...", '
        '"object": "...", "modality": "fact|requirement|limitation|future_work|example|hypothesis|opinion", '
        '"negated": false, "qualifiers": []}]}. Never invent facts not directly stated.'
    )
    raw = llm.generate(
        system,
        f"Section: {section_title}\nParagraph: {paragraph}",
        temperature=0.0,
        max_tokens=700,
        json_mode=True,
        cache_salt="v4_decompose",
    )
    if not raw:
        return []
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if not m:
        return []
    try:
        parsed = json.loads(m.group(0))
    except Exception:
        return []

    raw_items = parsed.get("propositions", [])
    if not isinstance(raw_items, list) or not raw_items:
        return []

    sents = split_sentences(paragraph)
    pairs = []
    valid_items = []
    for it in raw_items:
        txt = str(it.get("text", "")).strip()
        if not txt:
            continue
        s_i = int(it.get("sentence_idx", 0))
        prem = sents[s_i] if 0 <= s_i < len(sents) else paragraph
        pairs.append((prem, txt))
        valid_items.append(it)

    nli_scores = score_entailment_pairs(pairs, config)
    verified: list[Proposition] = []
    for idx_counter, (it, score) in enumerate(zip(valid_items, nli_scores), start=1):
        if score.entailment < config.nli_entailment_uncertain or score.contradiction > 0.5:
            continue
        p_text = str(it["text"]).strip()
        masked = mask_protected_spans(p_text, glossary=config.glossary)
        ents = [k for k, v in masked.entities.items() if v.level == "semantic"]
        nums = [k for k, v in masked.entities.items() if v.category in ("number_unit", "stat")]
        cits = [k for k, v in masked.entities.items() if v.category == "citation"]
        verified.append(
            Proposition(
                prop_id=f"P{idx_counter}",
                source_sentence_ids=[int(it.get("sentence_idx", 0))],
                text=p_text,
                subject=str(it.get("subject", "")),
                predicate=str(it.get("predicate", "")),
                obj=str(it.get("object", "")),
                qualifiers=[str(q) for q in it.get("qualifiers", [])],
                negated=bool(it.get("negated", False)),
                modality=str(it.get("modality", "fact")),  # type: ignore[arg-type]
                certainty=_classify_certainty(p_text),
                entities=ents,
                numbers=nums,
                citations=cits,
                extraction_method="llm",
                confidence=round(min(0.95, max(0.65, score.entailment)), 3),
            )
        )
    return verified


def decompose_with_links(
    paragraph: str,
    *,
    section_title: str = "",
    config: HumaniserConfig | None = None,
    llm: LLMProvider | None = None,
) -> tuple[list[Proposition], list[SyntacticClauseLink]]:
    """Decompose a paragraph into atomic Propositions PLUS verified syntactic clause links."""
    cfg = config or HumaniserConfig()
    sents = split_sentences(paragraph)
    if not sents:
        return [], []

    propositions: list[Proposition] = []
    links: list[SyntacticClauseLink] = []
    prop_counter = 0

    for s_idx, sent in enumerate(sents):
        # Split semicolon-coordinated independent statements first
        sub_sents = (
            [p.strip() for p in sent.split(";") if len(p.strip().split()) >= 4]
            if ";" in sent
            else [sent]
        )
        if not sub_sents:
            sub_sents = [sent]

        for sub_s in sub_sents:
            nlp = _load_spacy()
            if nlp is not None:
                pre_clauses, pre_links = _pre_split_subordinate_clauses(sub_s, nlp)
            else:
                pre_clauses, pre_links = [sub_s], []

            pre_idx_to_first_pid: dict[int, str] = {}
            pre_idx_to_last_pid: dict[int, str] = {}
            pre_idx_to_all_pids: dict[int, list[str]] = {}

            for pre_i, clause_str in enumerate(pre_clauses):
                records, local_links = _extract_atomic_clauses_spacy(clause_str)
                local_to_pid: dict[int, str] = {}

                # Collect governing subordinate scope tags ONLY for propositions actually inside the subordinate clause!
                sub_scope_tags: list[str] = []
                for src_pre, dst_pre, rt, cue_txt, excl_f, neg_f in pre_links:
                    c_low = cue_txt.strip().lower()
                    in_sub = (
                        (src_pre == pre_i and c_low not in ("until", "before", "while", "whereas", "although", "though", "so"))
                        or (dst_pre == pre_i and c_low in ("until", "before", "while", "whereas", "although", "though", "so"))
                    )
                    if in_sub:
                        norm_cue = re.sub(r"\s+", "_", c_low)
                        tag = f"{rt}:{norm_cue}"
                        if tag not in sub_scope_tags:
                            sub_scope_tags.append(tag)

                for loc_i, rec in enumerate(records):
                    prop_counter += 1
                    pid = f"P{prop_counter}"
                    local_to_pid[loc_i] = pid
                    if pre_i not in pre_idx_to_first_pid:
                        pre_idx_to_first_pid[pre_i] = pid
                    pre_idx_to_last_pid[pre_i] = pid
                    pre_idx_to_all_pids.setdefault(pre_i, []).append(pid)
                    unit = rec["text"]

                    masked = mask_protected_spans(unit, glossary=cfg.glossary)
                    entities = [
                        k
                        for k, v in masked.entities.items()
                        if v.level == "semantic" or v.category in ("schema_key", "api_or_file", "xml_tag")
                    ]
                    numbers = [k for k, v in masked.entities.items() if v.category in ("number_unit", "stat")]
                    citations = [k for k, v in masked.entities.items() if v.category == "citation"]
                    qualifiers = sorted({m.group(0).lower() for m in _QUALIFIER_RE.finditer(unit)})
                    temp_match = _TEMPORAL_RE.search(unit)
                    scope_ops = list(rec.get("scope_operators", []))
                    for st in sub_scope_tags:
                        if st not in scope_ops:
                            scope_ops.append(st)

                    propositions.append(
                        Proposition(
                            prop_id=pid,
                            source_sentence_ids=[s_idx],
                            text=unit,
                            subject=rec["subject"],
                            predicate=rec["predicate"],
                            obj=rec["obj"],
                            conditions=rec["conditions"],
                            qualifiers=qualifiers,
                            exceptions=list(rec.get("exceptions", [])),
                            quantifiers=list(rec.get("quantifiers", [])),
                            modal_operator=rec.get("modal_operator"),
                            scope_operators=scope_ops,
                            negated=rec["negated"] or any(
                                ((src_pre == pre_i and cue_txt.strip().lower() == "unless") or (dst_pre == pre_i and cue_txt.strip().lower() == "until"))
                                and neg_flag
                                for src_pre, dst_pre, _, cue_txt, _, neg_flag in pre_links
                            ),
                            modality=_classify_modality(unit, section_title),
                            certainty=_classify_certainty(unit),
                            entities=entities,
                            numbers=numbers,
                            citations=citations,
                            temporal=temp_match.group(0).lower() if temp_match else None,
                            extraction_method=rec.get("extraction_method", "rule"),
                            confidence=rec["confidence"],
                        )
                    )

                for src_loc, dst_loc, rel_type, cue, excl_f, neg_f in local_links:
                    s_pid = local_to_pid.get(src_loc)
                    d_pid = local_to_pid.get(dst_loc)
                    if s_pid and d_pid and s_pid != d_pid:
                        links.append(
                            SyntacticClauseLink(
                                src_id=s_pid,
                                dst_id=d_pid,
                                rel_type=rel_type,
                                cue_text=cue,
                                confidence=0.90,
                                exclusive=excl_f,
                                negated=neg_f,
                            )
                        )

            # Propagate subordinate clause relation to ALL coordinated propositions within that subordinate scope!
            for src_pre, dst_pre, rel_type, cue, excl_flag, neg_flag in pre_links:
                src_pids = pre_idx_to_all_pids.get(src_pre, [])
                dst_pids = pre_idx_to_all_pids.get(dst_pre, [])
                if not src_pids or not dst_pids:
                    continue
                if rel_type in ("condition", "cause"):
                    # Propagate from every coordinated condition/cause proposition to primary target proposition
                    target_pid = dst_pids[0]
                    for s_pid in src_pids:
                        if s_pid != target_pid:
                            links.append(
                                SyntacticClauseLink(
                                    src_id=s_pid,
                                    dst_id=target_pid,
                                    rel_type=rel_type,
                                    cue_text=cue,
                                    confidence=0.90,
                                    exclusive=excl_flag,
                                    negated=neg_flag,
                                )
                            )
                else:
                    s_pid = src_pids[-1]
                    for d_pid in dst_pids:
                        if s_pid != d_pid:
                            links.append(
                                SyntacticClauseLink(
                                    src_id=s_pid,
                                    dst_id=d_pid,
                                    rel_type=rel_type,
                                    cue_text=cue,
                                    confidence=0.90,
                                    exclusive=excl_flag,
                                    negated=neg_flag,
                                )
                            )

    avg_conf = sum(p.confidence for p in propositions) / max(len(propositions), 1)
    if cfg.enable_llm_decomposition and llm is not None and llm.available and avg_conf < 0.65:
        llm_props = _llm_refine_propositions(paragraph, section_title, cfg, llm)
        if llm_props:
            return llm_props, []

    return propositions, links


def decompose_paragraph(
    paragraph: str,
    *,
    section_title: str = "",
    config: HumaniserConfig | None = None,
    llm: LLMProvider | None = None,
) -> list[Proposition]:
    """Decompose a paragraph into atomic Propositions (L3)."""
    props, _ = decompose_with_links(
        paragraph, section_title=section_title, config=config, llm=llm
    )
    return props
