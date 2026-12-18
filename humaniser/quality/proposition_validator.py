"""Phase 6 (V4.1): Proposition-level three-valued validation with sentence-window aligned NLI.

Fixes discovered in the FinBotics V4 audit:
1. Identity short-circuit: identical source & candidate ALWAYS pass all relative factual checks.
2. Sentence/window-aligned NLI: never dumps a 150-word paragraph as one NLI premise (which collapsed
   DeBERTa-v3-xsmall entailment on identical sentences to 0.01!). Instead matches each atomic
   proposition against its top-2 best-overlapping target sentences + best 2-sentence window,
   plus an exact/normalized substring fast-path.
3. Clean three-way distinction: Contradiction (FAIL) vs Missing/Unsupported (FAIL) vs
   Insufficient Model Confidence (UNCERTAIN -> human review).
"""

from __future__ import annotations

import re

import numpy as np
from nltk.corpus import stopwords

from humaniser.config import HumaniserConfig
from humaniser.protect.masker import check_placeholder_integrity, validate_protected_entities
from humaniser.protect.unicode_norm import normalize_for_validation
from humaniser.quality.factual import (
    strip_nonessential_discourse_frame as _strip_nonessential_discourse_frame,
    validate_factual_consistency,
)
from humaniser.quality.metrics import _load_embedding_model
from humaniser.segment.splitter import split_sentences
from humaniser.semantic.entailment import NLIScore, score_entailment_pairs
from humaniser.semantic.graph import build_semantic_graph, compare_semantic_graphs
from humaniser.structure.models import (
    FactualValidationResult,
    GateResult,
    GateStatus,
    MaskedText,
    Proposition,
    SemanticGraph,
    ValidationReport,
)

_EN_STOPWORDS = set(stopwords.words("english"))

# Generic technical pipeline verbs shared by many components; do not treat bare verb overlap
# as an attribution swap unless the specific target object/action also migrates between actors.
_GENERIC_ACTION_STEMS = {
    "extra", "reads", "read", "parse", "detec", "proce", "handl", "check", "valid",
    "runs", "run", "uses", "use", "gener", "produ", "retur", "provi", "suppo",
}


def _norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _content_stems(s: str) -> set[str]:
    toks = [w for w in re.findall(r"[a-z0-9]{3,}", s.lower()) if w not in _EN_STOPWORDS]
    return {w[:5] for w in toks}


def _token_recall(premise: str, hypothesis: str) -> float:
    h = _content_stems(hypothesis)
    if not h:
        return 1.0
    p = _content_stems(premise)
    return len(p & h) / len(h)


def _select_aligned_premises(
    sents: list[str],
    prop: Proposition,
    *,
    emb_scores: list[float] | None = None,
    full_text: str = "",
) -> list[str]:
    """Select top lexical + embedding + positional single sentences, best 2-sentence window, and compact paragraph context."""
    if not sents:
        return [""]
    if len(sents) == 1:
        return sents

    scored_single = sorted(
        ((_token_recall(s, prop.text), i, s) for i, s in enumerate(sents)),
        key=lambda x: x[0],
        reverse=True,
    )
    chosen: list[str] = []
    seen: set[str] = set()
    # 1. Top-2 lexical overlap sentences
    for _, _, s in scored_single[:2]:
        if s not in seen:
            chosen.append(s)
            seen.add(s)

    # 2. Top-1 embedding similarity sentence (catches synonym paraphrases with low lexical overlap!)
    if emb_scores and len(emb_scores) == len(sents):
        best_emb_idx = max(range(len(sents)), key=lambda i: emb_scores[i])
        if sents[best_emb_idx] not in seen:
            chosen.append(sents[best_emb_idx])
            seen.add(sents[best_emb_idx])
    elif prop.source_sentence_ids:
        # Lightweight positional alignment fallback when embeddings are disabled
        pos_idx = min(prop.source_sentence_ids[0], len(sents) - 1)
        if sents[pos_idx] not in seen:
            chosen.append(sents[pos_idx])
            seen.add(sents[pos_idx])

    # 3. Best adjacent 2-sentence window in case a claim was split/reordered across 2 sentences
    windows = [f"{sents[i]} {sents[i + 1]}" for i in range(len(sents) - 1)]
    if windows:
        if emb_scores and len(emb_scores) == len(sents):
            best_win_idx = max(
                range(len(windows)),
                key=lambda i: max(_token_recall(windows[i], prop.text), max(emb_scores[i], emb_scores[i + 1])),
            )
            best_win = windows[best_win_idx]
        else:
            best_win = max(windows, key=lambda w: _token_recall(w, prop.text))
        if best_win not in seen:
            chosen.append(best_win)
            seen.add(best_win)

    # 4. Complete compact paragraph context when paragraph is <= 4 sentences & <= 140 words
    # (recovers cross-sentence coreference & clause reordering without collapsing long paragraphs!)
    if full_text and 2 <= len(sents) <= 4 and len(full_text.split()) <= 140:
        ft = full_text.strip()
        if ft not in seen:
            chosen.append(ft)
            seen.add(ft)
    return chosen


def _evaluate_propositions_aligned_nli(
    target_text: str,
    propositions: list[Proposition],
    config: HumaniserConfig,
    *,
    allow_discourse_frame_alignment: bool = False,
) -> list[tuple[Proposition, NLIScore, float, float]]:
    """Evaluate every proposition against its complete semantic context in ONE batched NLI pass.

    Returns list of (prop, chosen_nli_score, max_context_lex_recall, best_single_sentence_lex_recall).
    NEVER overrides contradictions using lexical similarity or discourse-frame stripping.
    """
    norm_target = _norm_text(target_text)
    sents = split_sentences(target_text) or [target_text]
    results: list[tuple[Proposition, NLIScore, float, float] | None] = [None] * len(propositions)

    # Compute fast vectorized sentence-vs-proposition embedding alignment matrix ONCE per paragraph (<3ms)
    emb_matrix: list[list[float]] | None = None
    if config.use_embeddings and len(sents) > 1 and propositions:
        try:
            model = _load_embedding_model(config.embedding_model_name)
            all_embs = model.encode(
                sents + [p.text for p in propositions],
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            sent_embs = all_embs[: len(sents)]
            prop_embs = all_embs[len(sents) :]
            sim_mat = np.dot(prop_embs, sent_embs.T)
            emb_matrix = sim_mat.tolist()
        except Exception:
            emb_matrix = None

    batch_pairs: list[tuple[str, str]] = []
    # Map each proposition index -> (idx, raw_start, raw_end, stripped_end, max_lex_recall, single_sent_lex_recall)
    batch_slices: list[tuple[int, int, int, int, float, float]] = []

    for idx, prop in enumerate(propositions):
        norm_prop = _norm_text(prop.text)
        # Fast-path 1: exact normalized proposition text already appears verbatim in target!
        if norm_prop and norm_prop in norm_target:
            results[idx] = (
                prop,
                NLIScore(entailment=1.0, contradiction=0.0, neutral=0.0, method="exact_match"),
                1.0,
                1.0,
            )
            continue

        row_emb = emb_matrix[idx] if emb_matrix is not None else None
        premises = _select_aligned_premises(sents, prop, emb_scores=row_emb, full_text=target_text)
        single_sent_lex = max(_token_recall(s, prop.text) for s in sents)
        lex_recall = max(_token_recall(prem, prop.text) for prem in premises)

        raw_start = len(batch_pairs)
        for prem in premises:
            batch_pairs.append((prem, prop.text))
        raw_end = len(batch_pairs)

        stripped_end = raw_end
        if allow_discourse_frame_alignment:
            stripped = _strip_nonessential_discourse_frame(prop.text)
            if stripped and stripped != prop.text and len(stripped.split()) >= 4:
                # Recompute lexical recall against stripped factual core too (only if non-empty core)
                lex_recall = max(lex_recall, max(_token_recall(prem, stripped) for prem in premises))
                for prem in premises[:3]:
                    batch_pairs.append((prem, stripped))
                stripped_end = len(batch_pairs)

        batch_slices.append((idx, raw_start, raw_end, stripped_end, lex_recall, single_sent_lex))

    if batch_pairs:
        all_scores = score_entailment_pairs(batch_pairs, config)
        for idx, raw_start, raw_end, stripped_end, lex_recall, single_sent_lex in batch_slices:
            raw_scores = all_scores[raw_start:raw_end]
            strip_scores = all_scores[raw_end:stripped_end]
            combined_scores = raw_scores + strip_scores

            best_raw_ent = max(raw_scores, key=lambda sc: sc.entailment)
            max_raw_contra = max(raw_scores, key=lambda sc: sc.contradiction)
            max_all_contra = max(combined_scores, key=lambda sc: sc.contradiction)

            # IRON SAFETY RULE: NEVER override a genuine contradiction via discourse-frame stripping or lexical overlap!
            if (
                max_raw_contra.contradiction >= config.nli_contradiction_fail
                and best_raw_ent.entailment < config.nli_entailment_pass
            ):
                chosen_sc = max_raw_contra
            elif (
                strip_scores
                and max_all_contra.contradiction >= config.nli_contradiction_fail
                and max(combined_scores, key=lambda sc: sc.entailment).entailment < config.nli_entailment_pass
            ):
                chosen_sc = max_all_contra
            else:
                chosen_sc = max(combined_scores, key=lambda sc: sc.entailment)
            results[idx] = (propositions[idx], chosen_sc, lex_recall, single_sent_lex)

    return [r for r in results if r is not None]


def _extract_actor_object_pairs(graph: SemanticGraph) -> set[tuple[str, str, str]]:
    """General-purpose actor->(verb_stem, obj_stem) extraction from semantic propositions."""
    pairs: set[tuple[str, str, str]] = set()
    for p in graph.propositions.values():
        if not p.subject or not p.predicate:
            continue
        # Require subject to reference a technical entity (proper noun / tech component in p.entities)
        actor = next((e.lower() for e in p.entities if e.lower() in p.subject.lower()), "")
        if not actor:
            continue
        verb_words = [w.lower() for w in re.findall(r"[A-Za-z]{3,}", p.predicate) if w.lower() not in _EN_STOPWORDS]
        obj_words = [w.lower() for w in re.findall(r"[A-Za-z]{4,}", p.obj) if w.lower() not in _EN_STOPWORDS]
        if not verb_words:
            continue
        v_stem = verb_words[-1][:5]
        o_stem = obj_words[0][:5] if obj_words else ""
        pairs.add((actor, v_stem, o_stem))
    return pairs


def _check_technical_attribution(orig_g: SemanticGraph, cand_g: SemanticGraph) -> list[str]:
    """Detect genuine actor-swap attribution shifts without false collisions on generic pipeline verbs."""
    orig_pairs = _extract_actor_object_pairs(orig_g)
    cand_pairs = _extract_actor_object_pairs(cand_g)
    orig_actors = {a for a, _, _ in orig_pairs}
    issues: list[str] = []

    for actor, v_stem, o_stem in cand_pairs - orig_pairs:
        if actor not in orig_actors:
            continue
        # Only flag if (a) a NON-generic verb migrated from another actor, OR
        # (b) an identical (verb, distinctive object) migrated from another actor!
        if v_stem not in _GENERIC_ACTION_STEMS:
            owners = sorted({a for a, v, _ in orig_pairs if v == v_stem})
            if owners and actor not in owners:
                issues.append(
                    f"Attribution shift: '{actor}' given action '{v_stem}*' originally attributed to {', '.join(owners)}."
                )
        elif o_stem:
            owners = sorted({a for a, v, o in orig_pairs if v == v_stem and o == o_stem})
            if owners and actor not in owners:
                issues.append(
                    f"Attribution shift: '{actor}' assigned '{v_stem}* {o_stem}*' originally attributed to {', '.join(owners)}."
                )
    return issues


def validate_propositions(
    original: str,
    candidate: str,
    masked_obj: MaskedText,
    section_title: str,
    config: HumaniserConfig,
    *,
    original_graph: SemanticGraph | None = None,
    raw_before_restore: str | None = None,
) -> tuple[ValidationReport, FactualValidationResult]:
    """Validate candidate against original paragraph's semantic graph & deterministic hard gates."""
    orig_g = original_graph or build_semantic_graph(
        original, section_title=section_title, config=config
    )

    # ---- FIX 1: Identity short-circuit (identical source & candidate MUST pass all relative checks!) ----
    ph_errors = (
        check_placeholder_integrity(raw_before_restore, masked_obj)
        if raw_before_restore is not None
        else []
    )
    if not ph_errors and original.strip() == candidate.strip():
        ent_id = validate_protected_entities(
            original, candidate, masked_obj, mode=config.entity_protection_mode
        )
        gates = [
            GateResult(name="placeholder_integrity", status="pass", blocking=True),
            GateResult(name="protected_entities", status="pass", blocking=True),
            GateResult(name="citations_and_numbers", status="pass", blocking=True),
            GateResult(name="requirements_negation_certainty", status="pass", blocking=True),
            GateResult(name="proposition_entailment", status="pass", blocking=True),
            GateResult(name="semantic_graph_relations", status="pass", blocking=True),
        ]
        rep = ValidationReport(
            overall="pass",
            gates=gates,
            preserved_claims=[f"{p.prop_id}: {p.text}" for p in orig_g.propositions.values()],
            entity_audit=ent_id.audit,
            semantic_similarity=1.0,
            similarity_method="identity",
        )
        fac = FactualValidationResult(
            passed=True,
            status="pass",
            semantic_similarity=1.0,
            similarity_method="identity",
        )
        return rep, fac

    norm_orig = normalize_for_validation(original)
    norm_cand = normalize_for_validation(candidate, reference_text=original)
    cand_g = build_semantic_graph(norm_cand, section_title=section_title, config=config)

    # 1. Deterministic factual hard gates
    det_factual = validate_factual_consistency(
        original,
        candidate,
        masked_obj,
        section_title,
        config,
        raw_before_restore=raw_before_restore,
    )
    ent_outcome = validate_protected_entities(
        original, candidate, masked_obj, mode=config.entity_protection_mode
    )
    attribution_errors = _check_technical_attribution(orig_g, cand_g)

    gates = [
        GateResult(
            name="placeholder_integrity",
            status="fail" if ph_errors else "pass",
            blocking=True,
            evidence=ph_errors,
        ),
        GateResult(
            name="protected_entities",
            status=ent_outcome.status,
            blocking=True,
            evidence=ent_outcome.failures or ent_outcome.uncertain_reasons,
        ),
        GateResult(
            name="citations_and_numbers",
            status="fail" if (det_factual.missing_citations or det_factual.missing_numbers) else "pass",
            blocking=True,
            evidence=det_factual.missing_citations + det_factual.missing_numbers,
        ),
        GateResult(
            name="requirements_negation_certainty",
            status="fail"
            if (
                det_factual.changed_requirements
                or det_factual.contradictions
                or det_factual.altered_certainty
                or attribution_errors
            )
            else ("uncertain" if det_factual.uncertain_reasons else "pass"),
            blocking=True,
            evidence=(
                det_factual.changed_requirements
                + det_factual.contradictions
                + det_factual.altered_certainty
                + attribution_errors
                + det_factual.uncertain_reasons
            ),
        ),
    ]

    # 2. Complete-context aligned bidirectional NLI + Diagnostic Uncertainty Attribution (Req 2 & Req 3)
    preserved_claims: list[str] = []
    missing_claims: list[str] = []
    unsupported_claims: list[str] = []
    nli_contradictions: list[str] = []
    uncertain_reasons: list[str] = list(det_factual.uncertain_reasons)
    uncertainty_diagnostics: list[dict[str, Any]] = [
        {"cause": "entity_or_qualifier_shift", "target": "deterministic_qualifiers", "detail": u}
        for u in det_factual.uncertain_reasons
    ]
    if ent_outcome.status == "uncertain":
        for u in ent_outcome.uncertain_reasons:
            uncertain_reasons.append(u)
            uncertainty_diagnostics.append(
                {"cause": "entity_or_qualifier_shift", "target": "protected_entities", "detail": u}
            )

    def _classify_nli_uncertainty_cause(
        prop: Proposition,
        *,
        is_source: bool,
        sc: NLIScore,
        lex_recall: float,
        single_sent_lex: float,
        other_graph: SemanticGraph,
    ) -> str:
        """Attribute exact root cause of validation uncertainty without masking factual errors."""
        if prop.confidence < 0.70 or prop.extraction_method == "contextual_fallback":
            return "source_decomposition" if is_source else "candidate_decomposition"
        other_scopes = {s for p in other_graph.propositions.values() for s in p.scope_operators}
        if prop.scope_operators and not any(s in other_scopes for s in prop.scope_operators):
            return "grammatical_scope"
        if single_sent_lex < 0.45 and det_factual.semantic_similarity >= 0.84:
            return "proposition_matching"
        if lex_recall >= 0.60 and sc.contradiction < 0.25:
            return "nli_model_limitation"
        return "proposition_matching" if single_sent_lex < lex_recall - 0.15 else "nli_model_limitation"

    fwd_eval = _evaluate_propositions_aligned_nli(
        norm_cand,
        list(orig_g.propositions.values()),
        config,
        allow_discourse_frame_alignment=True,
    )
    rev_eval = _evaluate_propositions_aligned_nli(
        norm_orig,
        list(cand_g.propositions.values()),
        config,
        allow_discourse_frame_alignment=False,
    )

    for prop, sc, lex_recall, single_sent_lex in fwd_eval:
        if sc.contradiction >= config.nli_contradiction_fail and sc.entailment < 0.45:
            nli_contradictions.append(
                f"Contradicts {prop.prop_id} (p_contra={sc.contradiction:.2f}): '{prop.text[:90]}'"
            )
        elif sc.entailment >= config.nli_entailment_pass:
            preserved_claims.append(f"{prop.prop_id}: {prop.text}")
        elif sc.entailment >= config.nli_entailment_uncertain:
            preserved_claims.append(f"{prop.prop_id} [low-conf={sc.entailment:.2f}]: {prop.text}")
            cause = _classify_nli_uncertainty_cause(
                prop, is_source=True, sc=sc, lex_recall=lex_recall, single_sent_lex=single_sent_lex, other_graph=cand_g
            )
            msg = f"[{cause}] Insufficient NLI confidence for {prop.prop_id} (entail={sc.entailment:.2f}, lex={lex_recall:.2f}): '{prop.text[:75]}'"
            uncertain_reasons.append(msg)
            uncertainty_diagnostics.append({"cause": cause, "target": prop.prop_id, "detail": msg})
        elif lex_recall >= 0.72 and sc.contradiction < 0.35:
            # High lexical/entity overlap + no contradiction -> UNCERTAIN (human review), NOT false FAIL!
            preserved_claims.append(f"{prop.prop_id} [uncertain-nli={sc.entailment:.2f}]: {prop.text}")
            cause = _classify_nli_uncertainty_cause(
                prop, is_source=True, sc=sc, lex_recall=lex_recall, single_sent_lex=single_sent_lex, other_graph=cand_g
            )
            msg = f"[{cause}] Model uncertain on technical paraphrase of {prop.prop_id} (entail={sc.entailment:.2f}, lex={lex_recall:.2f}); verify meaning."
            uncertain_reasons.append(msg)
            uncertainty_diagnostics.append({"cause": cause, "target": prop.prop_id, "detail": msg})
        else:
            if prop.modality in ("fact", "requirement", "limitation", "future_work"):
                missing_claims.append(
                    f"Missing {prop.modality} {prop.prop_id} (entail={sc.entailment:.2f}, lex={lex_recall:.2f}): '{prop.text[:90]}'"
                )
            else:
                cause = _classify_nli_uncertainty_cause(
                    prop, is_source=True, sc=sc, lex_recall=lex_recall, single_sent_lex=single_sent_lex, other_graph=cand_g
                )
                msg = f"[{cause}] Weakly entailed {prop.modality} {prop.prop_id} ({sc.entailment:.2f}): '{prop.text[:75]}'"
                uncertain_reasons.append(msg)
                uncertainty_diagnostics.append({"cause": cause, "target": prop.prop_id, "detail": msg})

    for prop, sc, lex_recall, single_sent_lex in rev_eval:
        if sc.contradiction >= config.nli_contradiction_fail and sc.entailment < 0.45:
            nli_contradictions.append(
                f"Candidate claim contradicts source (p_contra={sc.contradiction:.2f}): '{prop.text[:90]}'"
            )
        elif sc.entailment >= config.nli_entailment_pass:
            continue
        elif (sc.entailment >= config.nli_entailment_uncertain or lex_recall >= 0.72) and sc.contradiction < 0.35:
            cause = _classify_nli_uncertainty_cause(
                prop, is_source=False, sc=sc, lex_recall=lex_recall, single_sent_lex=single_sent_lex, other_graph=orig_g
            )
            msg = f"[{cause}] Candidate phrasing needs verification (entail={sc.entailment:.2f}, lex={lex_recall:.2f}): '{prop.text[:75]}'"
            uncertain_reasons.append(msg)
            uncertainty_diagnostics.append({"cause": cause, "target": f"cand_{prop.prop_id}", "detail": msg})
        else:
            unsupported_claims.append(
                f"Unsupported candidate claim (entail={sc.entailment:.2f}, lex={lex_recall:.2f}): '{prop.text[:90]}'"
            )

    if orig_g.extraction_confidence < 0.60:
        msg = f"[source_decomposition] Low source semantic parse confidence ({orig_g.extraction_confidence:.2f}); manual review recommended."
        uncertain_reasons.append(msg)
        uncertainty_diagnostics.append({"cause": "source_decomposition", "target": "orig_graph", "detail": msg})
    if cand_g.extraction_confidence < 0.60:
        msg = f"[candidate_decomposition] Low candidate semantic parse confidence ({cand_g.extraction_confidence:.2f}); manual review recommended."
        uncertain_reasons.append(msg)
        uncertainty_diagnostics.append({"cause": "candidate_decomposition", "target": "cand_graph", "detail": msg})

    prop_gate_status: GateStatus = (
        "fail"
        if (missing_claims or unsupported_claims or nli_contradictions)
        else ("uncertain" if uncertain_reasons else "pass")
    )
    gates.append(
        GateResult(
            name="proposition_entailment",
            status=prop_gate_status,
            blocking=True,
            evidence=missing_claims + unsupported_claims + nli_contradictions + uncertain_reasons[:3],
        )
    )

    # 3. Semantic Graph relation, scope & modality diff
    gdiff = compare_semantic_graphs(orig_g, cand_g)
    if gdiff.has_blocking_changes:
        graph_status: GateStatus = "fail"
        graph_ev = gdiff.lost_mandatory_modalities + gdiff.relation_flip_warnings
    elif gdiff.missing_relations:
        graph_status = "uncertain"
        graph_ev = gdiff.missing_relations
        for mr in gdiff.missing_relations:
            uncertain_reasons.append(f"[grammatical_scope] {mr}")
            uncertainty_diagnostics.append({"cause": "grammatical_scope", "target": "semantic_graph_relations", "detail": mr})
    else:
        graph_status = "pass"
        graph_ev = []
    gates.append(
        GateResult(
            name="semantic_graph_relations",
            status=graph_status,
            blocking=True,
            evidence=graph_ev,
        )
    )

    all_failures = list(det_factual.failures)
    all_failures.extend(f"[attribution] {a}" for a in attribution_errors)
    all_failures.extend(f"[nli_missing] {m}" for m in missing_claims)
    all_failures.extend(f"[nli_unsupported] {u}" for u in unsupported_claims)
    all_failures.extend(f"[nli_contradiction] {c}" for c in nli_contradictions)
    for g in gates:
        if g.name == "semantic_graph_relations" and g.status == "fail":
            all_failures.extend(f"[graph] {e}" for e in g.evidence)

    dedup_failures = list(dict.fromkeys(all_failures))
    dedup_uncertain = list(dict.fromkeys(uncertain_reasons))
    overall: GateStatus = (
        "fail" if dedup_failures else ("uncertain" if dedup_uncertain else "pass")
    )

    report = ValidationReport(
        overall=overall,
        gates=gates,
        preserved_claims=preserved_claims,
        missing_claims=missing_claims,
        unsupported_claims=unsupported_claims + det_factual.unsupported_additions,
        contradictions=det_factual.contradictions + nli_contradictions,
        entity_audit=ent_outcome.audit,
        uncertain_reasons=dedup_uncertain,
        uncertainty_diagnostics=uncertainty_diagnostics,
        semantic_similarity=det_factual.semantic_similarity,
        similarity_method=det_factual.similarity_method,
    )

    merged_factual = FactualValidationResult(
        passed=(overall != "fail"),
        status=overall,
        failures=dedup_failures,
        uncertain_reasons=dedup_uncertain,
        placeholder_errors=det_factual.placeholder_errors,
        entity_count_mismatches=det_factual.entity_count_mismatches,
        missing_citations=det_factual.missing_citations,
        missing_numbers=det_factual.missing_numbers,
        omitted_claims=det_factual.omitted_claims + missing_claims,
        unsupported_additions=det_factual.unsupported_additions + unsupported_claims,
        changed_requirements=det_factual.changed_requirements,
        altered_certainty=det_factual.altered_certainty,
        contradictions=det_factual.contradictions + nli_contradictions,
        semantic_similarity=det_factual.semantic_similarity,
        similarity_method=det_factual.similarity_method,
    )
    return report, merged_factual
