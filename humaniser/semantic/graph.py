"""Semantic Graph construction and directional relationship validation (V4.3).

Enforces:
- Zero self-referencing edges (`src_id != dst_id`).
- Explicit directional validation for causal, conditional, temporal, dependency/requirement,
  and comparative relationships (distinguishes A causes B vs B causes A, A before B vs B before A,
  A requires B vs B requires A, and exclusive 'only when' conditions).
- Preserves scope, negation, and exclusivity on every relationship.
- Never infers causality merely from sentence proximity or bare conjunctions; marks ambiguous
  cross-sentence inferences explicitly as `status='uncertain'`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from nltk.corpus import stopwords

from humaniser.config import HumaniserConfig
from humaniser.llm.provider import LLMProvider
from humaniser.segment.splitter import split_sentences
from humaniser.semantic.decomposer import decompose_with_links
from humaniser.structure.models import (
    DirectedClaim,
    RelationType,
    SemanticGraph,
    SemanticRelation,
)

_EN_STOPWORDS = set(stopwords.words("english"))

# Explicit sentence-initial discourse markers linking sentence s-1 to sentence s
_LEADING_DISCOURSE_CUES: list[tuple[RelationType, re.Pattern[str]]] = [
    ("contrast", re.compile(r"^(?:however|yet|by\s+contrast|instead|nonetheless|nevertheless|on\s+the\s+other\s+hand)\b", re.IGNORECASE)),
    ("cause", re.compile(r"^(?:therefore|consequently|as\s+a\s+result|thus|hence)\b", re.IGNORECASE)),
    ("sequence", re.compile(r"^(?:afterwards|next|then|subsequently|finally|from\s+those\s+tokens)\b", re.IGNORECASE)),
    ("elaboration", re.compile(r"^(?:for\s+example|for\s+instance|specifically|in\s+particular)\b", re.IGNORECASE)),
]

# Intra-clause explicit directional claim patterns:
# (rel_type, direction: 'lhs_to_rhs' | 'rhs_to_lhs', pattern)
# NOTE: Passive/participial patterns ('X followed by Y', 'Y preceded by X', 'Y caused by X', 'Y required by X')
# MUST precede active patterns, and active past participles guard with `(?!\s+by\b)` so passive constructions
# never invert direction.
_DIRECTED_CLAIM_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    # Passive/participial causal: "B [was] caused/triggered/induced/driven by A" -> A causes B (rhs_to_lhs!)
    (
        "cause",
        "rhs_to_lhs",
        re.compile(
            r"^(.{3,}?)(?:\s*,\s*|\s+)(?:(?:is|are|was|were|be|been)\s+)?(?:(not)\s+)?"
            r"((?:caused|triggered|induced|driven|produced|generated)\s+by)\s+(.{3,})$",
            re.IGNORECASE,
        ),
    ),
    # Active causal: "A caused/triggered/induced/led to/drove/resulted in B" -> A causes B
    (
        "cause",
        "lhs_to_rhs",
        re.compile(
            r"^(.{3,}?)\s+(?:(?:does|do|did)\s+(not)\s+)?"
            r"(causes?|caused(?!\s+by\b)|triggers?|triggered(?!\s+by\b)|induces?|induced(?!\s+by\b)|"
            r"drives?|drove|leads?\s+to|led\s+to|results?\s+in|resulted\s+in)\s+(.{3,})$",
            re.IGNORECASE,
        ),
    ),
    # Passive/participial requirement: "B [is/was] required by A" -> A requires B (rhs_to_lhs!)
    (
        "requirement",
        "rhs_to_lhs",
        re.compile(
            r"^(.{3,}?)(?:\s*,\s*|\s+)(?:(?:is|are|was|were|be|been)\s+)?(?:(not)\s+)?(required\s+by)\s+(.{3,})$",
            re.IGNORECASE,
        ),
    ),
    # Directional requirement / dependency: "A requires/depends on/relies on B" -> A depends on B
    (
        "requirement",
        "lhs_to_rhs",
        re.compile(
            r"^(.{3,}?)\s+(?:(?:does|do|did)\s+(not)\s+)?"
            r"(requires?|required(?!\s+by\b)|depends?\s+on|depended\s+on|relies?\s+on|relied\s+on)\s+(.{3,})$",
            re.IGNORECASE,
        ),
    ),
    # Passive/participial sequence: "A [is/was] followed by B" -> A before B (lhs_to_rhs!)
    (
        "sequence",
        "lhs_to_rhs",
        re.compile(
            r"^(.{3,}?)(?:\s*,\s*|\s+)(?:(?:is|are|was|were|be|been)\s+)?(?:(not)\s+)?(followed\s+by)\s+(.{3,})$",
            re.IGNORECASE,
        ),
    ),
    # Passive/participial sequence: "B [is/was] preceded by A" -> A before B (rhs_to_lhs!)
    (
        "sequence",
        "rhs_to_lhs",
        re.compile(
            r"^(.{3,}?)(?:\s*,\s*|\s+)(?:(?:is|are|was|were|be|been)\s+)?(?:(not)\s+)?(preceded\s+by)\s+(.{3,})$",
            re.IGNORECASE,
        ),
    ),
    # Active temporal precedence: "A precedes / occurs before B" -> A before B
    (
        "sequence",
        "lhs_to_rhs",
        re.compile(
            r"^(.{3,}?)\s+(?:(?:does|do|did)\s+(not)\s+)?"
            r"(precedes?|preceded(?!\s+by\b)|(?:occurs?|runs?|happens?|executes?|comes?)\s+before)\s+(.{3,})$",
            re.IGNORECASE,
        ),
    ),
    # Active temporal following: "B follows / occurs after A" -> A before B (rhs_to_lhs!)
    (
        "sequence",
        "rhs_to_lhs",
        re.compile(
            r"^(.{3,}?)\s+(?:(?:does|do|did)\s+(not)\s+)?"
            r"(follows?|followed(?!\s+by\b)|(?:occurs?|runs?|happens?|executes?|comes?)\s+after)\s+(.{3,})$",
            re.IGNORECASE,
        ),
    ),
    # Sequential clause ordering: "X, then Y" / "X and then Y" (excluding conditional "If/Unless X, then Y") -> X before Y
    (
        "sequence",
        "lhs_to_rhs",
        re.compile(
            r"^(?!\s*(?:if|unless|provided|assuming)\b)(.{3,}?)(?:\s*,\s*|\s+and\s+)(not\s+)?(then)\s+(.{3,})$",
            re.IGNORECASE,
        ),
    ),
    # Directional comparison: "A exceeds / surpasses / outperforms / is greater than B" -> A > B
    (
        "comparison",
        "lhs_to_rhs",
        re.compile(
            r"^(.{3,}?)\s+(?:(?:does|do|did)\s+(not)\s+)?(exceeds?|exceeded|surpasses?|surpassed|outperforms?|outperformed|"
            r"outweighs?|outweighed|(?:is|are|was|were)\s+(?:greater|higher|larger|more)\s+than)\s+(.{3,})$",
            re.IGNORECASE,
        ),
    ),
    # Reverse comparison: "B falls below / is less than A" -> A > B (rhs_to_lhs!)
    (
        "comparison",
        "rhs_to_lhs",
        re.compile(
            r"^(.{3,}?)\s+(?:(?:does|do|did)\s+(not)\s+)?((?:falls?|fell|drops?|dropped|stays?|stayed)\s+below|"
            r"(?:is|are|was|were)\s+(?:less|lower|smaller|fewer)\s+than)\s+(.{3,})$",
            re.IGNORECASE,
        ),
    ),
]

_NEG_IN_SPAN_RE = re.compile(r"\b(not|never|cannot|can't|no|none|without|unless|neither|nor)\b", re.IGNORECASE)


def _content_stems(text: str) -> set[str]:
    toks = [w.lower() for w in re.findall(r"[A-Za-z0-9]{3,}", text) if w.lower() not in _EN_STOPWORDS]
    return {w[:5] for w in toks}


def _span_similarity(a: str, b: str) -> float:
    sa, sb = _content_stems(a), _content_stems(b)
    if not sa or not sb:
        return 0.0
    inter = len(sa & sb)
    # Use harmonic F1 of stem recall/precision so partial clause rewrites match cleanly
    p = inter / len(sa)
    r = inter / len(sb)
    return (2 * p * r / (p + r)) if (p + r) > 0 else 0.0


_LEADING_ADV_CLAUSE_RE = re.compile(
    r"^(?:when|whenever|while|if|once|after|before|although|though|because|since)\b[^,]{3,},\s*",
    re.IGNORECASE,
)


def _strip_shared_leading_words(a: str, b: str) -> tuple[str, str]:
    """Strip an identical leading carrier prefix (e.g. 'the image route executes') when both spans keep >=1 content stem."""
    wa = a.split()
    wb = b.split()
    k = 0
    while k < min(len(wa), len(wb)) and wa[k].lower().strip(",;:") == wb[k].lower().strip(",;:"):
        k += 1
    if k == 0:
        return a, b
    ra = " ".join(wa[k:]).strip(" ,;")
    rb = " ".join(wb[k:]).strip(" ,;")
    if _content_stems(ra) and _content_stems(rb):
        return ra, rb
    return a, b


def _extract_directed_claims(propositions: list) -> list[DirectedClaim]:
    """Extract explicit intra-clause directional causal, temporal, requirement, and comparative claims."""
    claims: list[DirectedClaim] = []
    seen: set[tuple[str, str, str]] = set()
    for p in propositions:
        clean = p.text.strip().rstrip(".!?")
        s_id = p.source_sentence_ids[0] if p.source_sentence_ids else 0
        for rel_type, direction, pat in _DIRECTED_CLAIM_PATTERNS:
            m = pat.match(clean)
            if not m:
                continue
            lhs = _LEADING_ADV_CLAUSE_RE.sub("", m.group(1).strip(" ,;")).strip(" ,;")
            neg_tok = m.group(2)
            cue = m.group(3).strip().lower()
            rhs = m.group(4).strip(" ,;")
            # Trim trailing context/result clauses off rhs for cleaner directional core comparison
            rhs_core = re.split(
                r"\s+(?:in\s+the|during|across|among|within|so\s+that|so\s+their|so\s+its|so\s+the|such\s+that|which|where)\s+|;\s*",
                rhs,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0].strip(" ,;")
            if len(lhs.split()) < 1 or len(rhs_core.split()) < 1:
                continue
            src_span, dst_span = (lhs, rhs_core) if direction == "lhs_to_rhs" else (rhs_core, lhs)
            # Scope negation strictly to the relation predicate/object itself (avoid bleeding a trailing 'without ...' adjunct into 'followed by')
            negated = (
                bool(neg_tok)
                or bool(_NEG_IN_SPAN_RE.search(cue))
                or bool(
                    re.search(
                        r"\b(?:does|do|did|is|are|was|were|will|would|could|should|may|might)\s+not\b|"
                        r"\b(?:never|cannot|can't|neither|no|none)\b",
                        lhs,
                        re.IGNORECASE,
                    )
                )
                or bool(re.match(r"^(?:no|none|zero|neither)\b", rhs_core, re.IGNORECASE))
            )
            exclusive = bool(re.search(r"\b(only|solely|exclusively|strictly)\b", clean, re.IGNORECASE))
            key = (rel_type, src_span.lower()[:40], dst_span.lower()[:40])
            if key not in seen:
                seen.add(key)
                claims.append(
                    DirectedClaim(
                        rel_type=rel_type,  # type: ignore[arg-type]
                        source_span=src_span,
                        target_span=dst_span,
                        cue_text=cue,
                        exclusive=exclusive,
                        negated=negated,
                        source_sentence_id=s_id,
                        confidence=0.88,
                    )
                )
            break
    return claims


@dataclass
class GraphDiff:
    """Comparison of directed logical relationships & mandatory modalities between original and candidate graphs."""

    missing_relations: list[str] = field(default_factory=list)
    added_relations: list[str] = field(default_factory=list)
    lost_mandatory_modalities: list[str] = field(default_factory=list)
    relation_flip_warnings: list[str] = field(default_factory=list)

    @property
    def has_blocking_changes(self) -> bool:
        return bool(self.lost_mandatory_modalities or self.relation_flip_warnings)


def build_semantic_graph(
    paragraph: str,
    *,
    section_title: str = "",
    config: HumaniserConfig | None = None,
    llm: LLMProvider | None = None,
) -> SemanticGraph:
    """Build a traceable SemanticGraph with zero self-loops and explicit directional claims."""
    props, syntactic_links = decompose_with_links(
        paragraph, section_title=section_title, config=config, llm=llm
    )
    prop_map = {p.prop_id: p for p in props}
    sentence_map: dict[int, list[str]] = {}
    for p in props:
        for sid in p.source_sentence_ids:
            sentence_map.setdefault(sid, []).append(p.prop_id)

    relations: list[SemanticRelation] = []
    seen_edges: set[tuple[str, str, str]] = set()

    def _add_edge(
        src: str,
        dst: str,
        rel_type: RelationType,
        cue: str,
        confidence: float = 0.90,
        status: str = "resolved",
        exclusive: bool = False,
        negated: bool = False,
    ) -> None:
        # Strict invariant: NEVER create self-referencing edges!
        if not src or not dst or src == dst:
            return
        key = (src, dst, rel_type)
        if key in seen_edges:
            return
        seen_edges.add(key)
        relations.append(
            SemanticRelation(
                src_id=src,
                dst_id=dst,
                rel_type=rel_type,
                cue_text=cue,
                confidence=confidence,
                status=status,  # type: ignore[arg-type]
                exclusive=exclusive,
                negated=negated,
            )
        )

    # 1. Verified intra-sentence syntactic clause links from decomposition
    for link in syntactic_links:
        _add_edge(
            link.src_id,
            link.dst_id,
            link.rel_type,
            link.cue_text,
            confidence=link.confidence,
            status="resolved",
            exclusive=link.exclusive,
            negated=link.negated,
        )

    # 2. Cross-sentence discourse links (ONLY when sentence s > 0 opens with an explicit discourse cue)
    raw_sents = split_sentences(paragraph)
    for s_idx in range(1, len(raw_sents)):
        prev_pids = sentence_map.get(s_idx - 1, [])
        curr_pids = sentence_map.get(s_idx, [])
        if not prev_pids or not curr_pids:
            continue
        sent_head = raw_sents[s_idx].strip()
        for rel_type, pat in _LEADING_DISCOURSE_CUES:
            m = pat.match(sent_head)
            if m:
                _add_edge(
                    prev_pids[-1],
                    curr_pids[0],
                    rel_type,
                    m.group(0).lower(),
                    confidence=0.85,
                    status="resolved",
                )
                break

    # 3. Link cross-sentence requirement/limitation propositions as UNCERTAIN (never fabricated resolved edges!)
    for idx in range(1, len(props)):
        curr = props[idx]
        prev = props[idx - 1]
        if curr.source_sentence_ids != prev.source_sentence_ids:
            if curr.modality == "limitation" and prev.modality != "limitation":
                _add_edge(prev.prop_id, curr.prop_id, "limitation", "scope_constraint", confidence=0.70, status="uncertain")
            elif curr.modality == "requirement" and prev.modality != "requirement":
                _add_edge(prev.prop_id, curr.prop_id, "requirement", "requirement_link", confidence=0.70, status="uncertain")

    directed_claims = _extract_directed_claims(props)
    avg_conf = sum(p.confidence for p in props) / len(props) if props else 0.5
    return SemanticGraph(
        propositions=prop_map,
        relations=relations,
        directed_claims=directed_claims,
        sentence_map=sentence_map,
        extraction_confidence=avg_conf,
    )


def compare_semantic_graphs(
    original_graph: SemanticGraph,
    candidate_graph: SemanticGraph,
) -> GraphDiff:
    """Compare directed logical relationships, intra-clause directed claims & mandatory modalities."""
    orig_resolved_rels = [r for r in original_graph.relations if r.status == "resolved"]
    cand_resolved_rels = [r for r in candidate_graph.relations if r.status == "resolved"]

    orig_resolved_types = {r.rel_type for r in orig_resolved_rels}
    cand_resolved_types = {r.rel_type for r in cand_resolved_rels}

    missing_rels: list[str] = []
    relation_flips: list[str] = []

    # 1. Check critical relation type survival & cause->contrast / dropped condition flips
    cand_full_text = " ".join(p.text for p in candidate_graph.propositions.values())
    critical_rels: set[RelationType] = {"cause", "condition", "contrast", "sequence"}
    for rt in sorted(orig_resolved_types & critical_rels):
        if rt not in cand_resolved_types:
            # Allow inter-clause causal relation rewritten as intra-clause causal verb (e.g. "Because A, B" -> "A caused B")
            if rt in ("cause", "sequence") and any(d.rel_type == rt for d in candidate_graph.directed_claims):
                continue
            # Allow inter-clause contrast ("not X, but Y") condensed into single-clause contrastive preposition ("Instead of X, Y" / "Rather than X, Y")
            if rt == "contrast" and re.search(
                r"\b(?:instead\s+of|rather\s+than|unlike|despite|in\s+contrast\s+to|contrary\s+to|whereas|although|though|however)\b",
                cand_full_text,
                re.IGNORECASE,
            ):
                continue
            missing_rels.append(f"Resolved '{rt}' relation from original was not detected in candidate.")
            if rt == "cause" and "contrast" in (cand_resolved_types - orig_resolved_types):
                relation_flips.append("Causal relationship appears flipped into contrast.")
            elif rt == "condition" and "cause" not in cand_resolved_types:
                relation_flips.append("Conditional dependency ('if'/'when'/'unless') was dropped.")

    # 2. Explicit DIRECTIONAL, POLARITY & EXCLUSIVITY check on resolved inter-proposition edges!
    directional_types: set[RelationType] = {"cause", "condition", "sequence", "requirement"}
    for o_rel in orig_resolved_rels:
        if o_rel.rel_type not in directional_types:
            continue
        o_src = original_graph.propositions.get(o_rel.src_id)
        o_dst = original_graph.propositions.get(o_rel.dst_id)
        if not o_src or not o_dst:
            continue

        # Compare against candidate edges of matching (or closely related cause<->condition) type
        compat_types = {o_rel.rel_type} | ({"cause", "condition"} if o_rel.rel_type in ("cause", "condition") else set())
        best_fwd = 0.0
        best_rev = 0.0
        matched_cand_rel: SemanticRelation | None = None
        rev_cand_rel: SemanticRelation | None = None

        for c_rel in cand_resolved_rels:
            if c_rel.rel_type not in compat_types:
                continue
            c_src = candidate_graph.propositions.get(c_rel.src_id)
            c_dst = candidate_graph.propositions.get(c_rel.dst_id)
            if not c_src or not c_dst:
                continue
            fwd_sc = _span_similarity(o_src.text, c_src.text) + _span_similarity(o_dst.text, c_dst.text)
            rev_sc = _span_similarity(o_src.text, c_dst.text) + _span_similarity(o_dst.text, c_src.text)
            if fwd_sc > best_fwd:
                best_fwd = fwd_sc
                matched_cand_rel = c_rel
            if rev_sc > best_rev:
                best_rev = rev_sc
                rev_cand_rel = c_rel

        # Also check against intra-clause directed_claims (e.g. "Because A, B" rewritten as "B caused A")
        for c_dc in candidate_graph.directed_claims:
            if c_dc.rel_type not in compat_types:
                continue
            fwd_sc = _span_similarity(o_src.text, c_dc.source_span) + _span_similarity(o_dst.text, c_dc.target_span)
            rev_sc = _span_similarity(o_src.text, c_dc.target_span) + _span_similarity(o_dst.text, c_dc.source_span)
            best_fwd = max(best_fwd, fwd_sc)
            best_rev = max(best_rev, rev_sc)

        if best_rev >= 0.70 and best_rev > best_fwd + 0.25:
            relation_flips.append(
                f"Reversed {o_rel.rel_type} direction: original linked '{o_src.text[:55]}' -> '{o_dst.text[:55]}', "
                "but candidate inverted source and destination."
            )
        elif matched_cand_rel is not None:
            if o_rel.negated != matched_cand_rel.negated:
                relation_flips.append(
                    f"Inverted {o_rel.rel_type} polarity ('{o_rel.cue_text}' vs '{matched_cand_rel.cue_text}')."
                )
            if o_rel.exclusive and not matched_cand_rel.exclusive:
                relation_flips.append(
                    f"Dropped exclusive condition scope ('{o_rel.cue_text}' weakened to '{matched_cand_rel.cue_text}')."
                )
        elif rev_cand_rel is not None and best_rev >= 0.65 and best_fwd < 0.45:
            relation_flips.append(
                f"Reversed {o_rel.rel_type} direction between '{o_src.text[:55]}' and '{o_dst.text[:55]}'."
            )

    # 3. Explicit DIRECTIONAL check on intra-clause DirectedClaims (e.g. "A triggered B", "A requires B", "A exceeds B")
    for o_dc in original_graph.directed_claims:
        best_fwd = 0.0
        best_rev = 0.0
        matched_dc: DirectedClaim | None = None

        for c_dc in candidate_graph.directed_claims:
            if c_dc.rel_type != o_dc.rel_type:
                continue
            fwd_sc = _span_similarity(o_dc.source_span, c_dc.source_span) + _span_similarity(o_dc.target_span, c_dc.target_span)
            rev_sc = _span_similarity(o_dc.source_span, c_dc.target_span) + _span_similarity(o_dc.target_span, c_dc.source_span)
            # Also compare after stripping a shared grammatical carrier prefix (e.g. 'the image route executes X followed by Y')
            o_src_t, c_src_t = _strip_shared_leading_words(o_dc.source_span, c_dc.source_span)
            if (o_src_t != o_dc.source_span or c_src_t != c_dc.source_span):
                fwd_t = _span_similarity(o_src_t, c_src_t) + _span_similarity(o_dc.target_span, c_dc.target_span)
                rev_t = _span_similarity(o_src_t, c_dc.target_span) + _span_similarity(o_dc.target_span, c_src_t)
                if rev_t >= 1.15 and fwd_t < 0.30:
                    fwd_sc = fwd_t
                    rev_sc = rev_t
            if fwd_sc > best_fwd:
                best_fwd = fwd_sc
                matched_dc = c_dc
            if rev_sc > best_rev:
                best_rev = rev_sc

        # Also check cross-form rewrite ("A triggered B" <-> "Because A, B")
        for c_rel in cand_resolved_rels:
            if c_rel.rel_type != o_dc.rel_type:
                continue
            c_src = candidate_graph.propositions.get(c_rel.src_id)
            c_dst = candidate_graph.propositions.get(c_rel.dst_id)
            if not c_src or not c_dst:
                continue
            fwd_sc = _span_similarity(o_dc.source_span, c_src.text) + _span_similarity(o_dc.target_span, c_dst.text)
            rev_sc = _span_similarity(o_dc.source_span, c_dst.text) + _span_similarity(o_dc.target_span, c_src.text)
            best_fwd = max(best_fwd, fwd_sc)
            best_rev = max(best_rev, rev_sc)

        if best_rev >= 0.65 and best_rev > best_fwd + 0.25:
            relation_flips.append(
                f"Reversed {o_dc.rel_type} direction: original '{o_dc.source_span[:45]}' --({o_dc.cue_text})--> "
                f"'{o_dc.target_span[:45]}' was inverted in candidate."
            )
        elif matched_dc is not None:
            if o_dc.negated != matched_dc.negated:
                relation_flips.append(
                    f"Inverted polarity on directed {o_dc.rel_type} relationship ('{o_dc.cue_text}')."
                )
            if o_dc.exclusive and not matched_dc.exclusive:
                relation_flips.append(
                    f"Dropped exclusive scope ('only') on {o_dc.rel_type} relationship."
                )

    added_rels = [f"Added '{rt}' relation." for rt in sorted(cand_resolved_types - orig_resolved_types)]

    orig_mods = {p.modality for p in original_graph.propositions.values()}
    cand_mods = {p.modality for p in candidate_graph.propositions.values()}
    cand_has_dep = any(dc.rel_type == "requirement" for dc in candidate_graph.directed_claims)
    lost_mods: list[str] = []
    for mod in ("requirement", "limitation", "future_work"):
        if mod in orig_mods and mod not in cand_mods:
            # Architectural dependency rewrite ("A requires B" -> "A depends on B") preserves requirement dependency!
            if mod == "requirement" and cand_has_dep and any(dc.rel_type == "requirement" for dc in original_graph.directed_claims):
                continue
            lost_mods.append(
                f"Mandatory '{mod}' proposition modality from original disappeared in candidate."
            )

    # 4. Deterministic grammatical-scope preservation checks (exceptions, quantifiers, shared modals, coordinated negation)
    orig_props = list(original_graph.propositions.values())
    cand_props = list(candidate_graph.propositions.values())

    # 4a. Exception clause scope ('except ...', 'excluding ...', 'other than ...')
    orig_exceptions = [ex for p in orig_props for ex in p.exceptions]
    cand_exceptions = [ex for p in cand_props for ex in p.exceptions]
    cand_has_exception_equiv = bool(cand_exceptions) or any(
        r.cue_text in ("unless",) or any(s.startswith(("exception:", "condition:unless")) for s in p.scope_operators)
        for p in cand_props
        for r in (cand_resolved_rels or [SemanticRelation("", "", "elaboration")])
    )
    if orig_exceptions and not cand_has_exception_equiv:
        relation_flips.append(
            f"Dropped exception scope ({orig_exceptions[0][:55]}) from original statement."
        )

    # 4b. Quantifier polarity family shifts ('all/every/each' <-> 'some/several' or 'no/none')
    orig_q_families = {q.split(":")[0] for p in orig_props for q in p.quantifiers if ":" in q}
    cand_q_families = {q.split(":")[0] for p in cand_props for q in p.quantifiers if ":" in q}
    if "universal" in orig_q_families and "universal" not in cand_q_families:
        if "existential" in cand_q_families or "negative_universal" in cand_q_families:
            relation_flips.append(
                "Quantifier scope shifted from universal ('all/every/each') to existential/negated quantifier."
            )
    if "existential" in orig_q_families and "existential" not in cand_q_families:
        if "universal" in cand_q_families and "universal" not in orig_q_families:
            relation_flips.append(
                "Quantifier scope overgeneralised from existential ('some/several') to universal ('all/every/each')."
            )

    # 4c. Coordinated obligation/permissive modal scope ('must validate and log' <-> 'must validate and may log')
    orig_oblig_cnt = sum(1 for p in orig_props if p.modal_operator in ("must", "shall"))
    cand_oblig_cnt = sum(1 for p in cand_props if p.modal_operator in ("must", "shall"))
    orig_perm_cnt = sum(1 for p in orig_props if p.modal_operator in ("may", "might", "could"))
    cand_perm_cnt = sum(1 for p in cand_props if p.modal_operator in ("may", "might", "could"))
    if orig_oblig_cnt >= 2 and cand_oblig_cnt < orig_oblig_cnt and cand_perm_cnt > orig_perm_cnt:
        relation_flips.append(
            f"Weakened shared modal obligation scope: original required {orig_oblig_cnt} obligations ('must/shall'), "
            f"but candidate downgraded {cand_perm_cnt - orig_perm_cnt} predicate(s) to permissive modality ('may/might/could')."
        )
    if orig_perm_cnt >= 1 and cand_perm_cnt < orig_perm_cnt and cand_oblig_cnt > orig_oblig_cnt:
        relation_flips.append(
            f"Escalated permissive modal scope: original allowed {orig_perm_cnt} optional/permissive predicate(s) "
            f"('may/might/could'), but candidate strengthened {cand_oblig_cnt - orig_oblig_cnt} into mandatory obligation ('must/shall')."
        )

    # 4d. Coordinated negation scope ('neither A nor B', 'does not X or Y' -> one conjunct flipped positive!)
    orig_coord_neg_cnt = sum(
        1
        for p in orig_props
        if p.negated and any(s in ("negation:neither_nor", "negation:not") for s in p.scope_operators)
    )
    cand_neg_cnt = sum(1 for p in cand_props if p.negated)
    cand_pos_cnt = sum(1 for p in cand_props if not p.negated)
    orig_pos_cnt = sum(1 for p in orig_props if not p.negated)
    if orig_coord_neg_cnt >= 2 and cand_neg_cnt < orig_coord_neg_cnt and cand_pos_cnt > orig_pos_cnt:
        relation_flips.append(
            "Narrowed negation scope across coordinated clauses: an originally negated predicate became affirmative."
        )

    # 4e. Coordinated prospective/future-plan scope preservation ("plan to tune X and let users configure Y" -> "The system lets users configure Y")
    _prosp_cue_re = re.compile(
        r"\b(?:plan(?:s|ned|ning)?|intend(?:s|ed)?|aim(?:s|ed)?|propos(?:e|es|ed)|expect(?:s|ed)?|"
        r"will\s+\w+|would\s+\w+|future|remains?\s+to\s+be|not\s+in\s+place|yet|next\s+version)\b",
        re.IGNORECASE,
    )
    orig_prosp_props = [
        p
        for p in orig_props
        if p.modality == "future_work"
        or any(s.startswith("prospective:") for s in p.scope_operators)
        or bool(_prosp_cue_re.search(p.text))
    ]
    cand_prosp_props = [
        p
        for p in cand_props
        if p.modality == "future_work"
        or any(s.startswith("prospective:") for s in p.scope_operators)
        or bool(_prosp_cue_re.search(p.text))
    ]
    cand_asserted_facts = [
        p
        for p in cand_props
        if p.modality == "fact"
        and not any(s.startswith("prospective:") for s in p.scope_operators)
        and not _prosp_cue_re.search(p.text)
    ]
    for op in orig_prosp_props:
        op_stems = _content_stems(op.text) - {"plan", "plann", "inten", "futur", "work", "remai", "also", "still"}
        if len(op_stems) < 2:
            continue
        # Check if candidate still preserves this action inside a prospective/future proposition
        kept_prospective = any(
            len(op_stems & _content_stems(cp.text)) / len(op_stems) >= 0.45
            for cp in cand_prosp_props
        )
        if kept_prospective:
            continue
        # Check if candidate converted this planned action into an asserted present-tense fact!
        for cp in cand_asserted_facts:
            cp_stems = _content_stems(cp.text)
            if not cp_stems:
                continue
            ov = len(op_stems & cp_stems) / len(op_stems)
            if ov >= 0.50:
                relation_flips.append(
                    f"Converted planned/future action into implemented present fact: "
                    f"original '{op.text[:65]}' became asserted '{cp.text[:65]}'."
                )
                break

    return GraphDiff(
        missing_relations=missing_rels,
        added_relations=added_rels,
        lost_mandatory_modalities=lost_mods,
        relation_flip_warnings=relation_flips,
    )
