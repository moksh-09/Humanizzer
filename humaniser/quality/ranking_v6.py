"""Phase 11 — V6 12-Dimension Editorial Quality & Candidate Selection.

Evaluates every candidate (including Candidate 0 = unchanged Original) across 12 explicit dimensions:
  1. clarity
  2. grammar
  3. readability
  4. vocabulary_precision
  5. sentence_structure
  6. paragraph_coherence
  7. discourse_continuity
  8. conciseness
  9. technical_accuracy
 10. author_intent_preservation
 11. document_consistency
 12. editorial_preference_alignment

STRICT INVARIANTS:
- NEVER selects or weights candidates using AI-detector probabilities, perplexity maximization, or artificial randomness.
- ALWAYS compares every candidate directly against Candidate 0 (Original) for non-regression vetoes (zero cumulative drift!).
- ALWAYS disqualifies factual/proposition `fail` candidates and strictly prioritizes `pass` over `uncertain`.
- Recognizes real L1-L6 structural defect reduction without forcing unnecessary rewrites on satisfactory paragraphs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from humaniser.config import HumaniserConfig
from humaniser.linguistic.multilevel import (
    DocumentLinguisticProfile,
    MultilevelAnalysis,
    analyze_paragraph_multilevel,
)
from humaniser.quality.matrix import evaluate_stylistic_quality
from humaniser.structure.models import StylisticQualityResult, ValidationReport
from humaniser.style.profile import StyleProfile


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


@dataclass
class V6QualityScore:
    """Complete 12-dimension editorial evaluation for a V6 candidate."""

    overall_score: float
    clarity: float
    grammar: float
    readability: float
    vocabulary_precision: float
    sentence_structure: float
    paragraph_coherence: float
    discourse_continuity: float
    conciseness: float
    technical_accuracy: float
    author_intent_preservation: float
    document_consistency: float
    editorial_preference_alignment: float

    # Diagnostic counts (grounded in MultilevelAnalysis, never saturated at 1.0)
    total_defects: int = 0
    structural_defects: int = 0
    grammar_issue_count: int = 0
    sentence_count: int = 0
    word_change_ratio: float = 0.0
    calibration_status: str = "provisional_v6_multilevel"
    diagnostic_predictability_info_only: float | None = None
    stylistic_compat: StylisticQualityResult | None = None
    analysis_summary: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "overall_score": round(self.overall_score, 4),
            "dimensions": {
                "clarity": round(self.clarity, 4),
                "grammar": round(self.grammar, 4),
                "readability": round(self.readability, 4),
                "vocabulary_precision": round(self.vocabulary_precision, 4),
                "sentence_structure": round(self.sentence_structure, 4),
                "paragraph_coherence": round(self.paragraph_coherence, 4),
                "discourse_continuity": round(self.discourse_continuity, 4),
                "conciseness": round(self.conciseness, 4),
                "technical_accuracy": round(self.technical_accuracy, 4),
                "author_intent_preservation": round(self.author_intent_preservation, 4),
                "document_consistency": round(self.document_consistency, 4),
                "editorial_preference_alignment": round(self.editorial_preference_alignment, 4),
            },
            "total_defects": self.total_defects,
            "structural_defects": self.structural_defects,
            "grammar_issue_count": self.grammar_issue_count,
            "sentence_count": self.sentence_count,
            "word_change_ratio": round(self.word_change_ratio, 4),
            "calibration_status": self.calibration_status,
            "diagnostic_predictability_info_only": (
                round(self.diagnostic_predictability_info_only, 4)
                if self.diagnostic_predictability_info_only is not None
                else None
            ),
        }


def evaluate_v6_quality(
    original: str,
    candidate: str,
    section_title: str,
    config: HumaniserConfig,
    profile: StyleProfile | None = None,
    *,
    doc_profile: DocumentLinguisticProfile | None = None,
    orig_analysis: MultilevelAnalysis | None = None,
    cand_analysis: MultilevelAnalysis | None = None,
    block_type: str = "body",
) -> V6QualityScore:
    """Evaluate candidate across all 12 V6 editorial dimensions (zero detector/perplexity optimization)."""
    o_ana = orig_analysis or analyze_paragraph_multilevel(
        original, section_title=section_title, config=config, doc_profile=doc_profile, block_type=block_type
    )
    c_ana = cand_analysis or analyze_paragraph_multilevel(
        candidate,
        section_title=section_title,
        config=config,
        doc_profile=doc_profile,
        original_text=original,
        block_type=block_type,
    )
    base_style = evaluate_stylistic_quality(
        original, candidate, section_title, config, profile, block_type=block_type
    )

    # 1. Clarity: combines base clarity with explicit L2 phrase & L3 clause-overload penalties
    clarity = _clamp01(
        0.55 * base_style.clarity
        + 0.45
        * _clamp01(
            1.0
            - 0.14 * len(c_ana.wordy_phrases)
            - 0.12 * len(c_ana.nominalizations)
            - 0.14 * len(c_ana.passive_fillers)
            - 0.16 * len(c_ana.clause_overloaded_sentences)
            - 0.10 * len(c_ana.bloated_noun_stacks)
        )
    )

    # 2. Grammar (fixed V6 context-sensitive spaCy evaluator)
    grammar = c_ana.grammar_score

    # 3. Readability (domain-appropriate grade band without rewarding choppy stubs)
    fk = c_ana.fk_grade
    target_lo, target_hi = (9.5, 16.5) if config.domain == "academic" else (8.0, 14.5)
    if target_lo <= fk <= target_hi:
        read_band = 0.96
    elif fk < target_lo:
        read_band = _clamp01(0.96 - (target_lo - fk) * 0.05)
    else:
        read_band = _clamp01(0.96 - (fk - target_hi) * 0.04)
    readability = _clamp01(read_band - 0.12 * base_style.choppy_fragment_count)

    # 4. Vocabulary precision (penalizes colloquialisms, inflated jargon, redundant adverbs; never rewards rare synonyms!)
    vocab_precision = _clamp01(
        0.96
        - 0.14 * len(c_ana.colloquial_phrases)
        - 0.12 * len(c_ana.inflated_words)
        - 0.10 * len(c_ana.redundant_adverbs)
        - 0.08 * base_style.inflated_word_count
    )

    # 5. Sentence structure (clause load, repeated subordinators, openers, natural rhythm flexibility)
    rhythm_pen = 0.14 if c_ana.flat_rhythm else 0.0
    sent_structure = _clamp01(
        0.96
        - 0.15 * len(c_ana.split_candidates)
        - 0.10 * len(c_ana.merge_candidate_pairs)
        - 0.16 * len(c_ana.repeated_subordinators)
        - 0.12 * c_ana.syntax_repeat_runs
        - 0.10 * len(c_ana.triad_sentences)
        - 0.10 * base_style.choppy_fragment_count
        - rhythm_pen
    )

    # 6. Paragraph coherence (connective semantics + bare-demonstrative avoidance + base coherence)
    para_coherence = _clamp01(
        0.50 * base_style.coherence
        + 0.50
        * _clamp01(
            0.96
            - 0.22 * len(c_ana.mismatched_connectives)
            - 0.18 * len(c_ana.bare_demonstrative_sentences)
            - 0.08 * max(0, len(c_ana.weak_transition_pairs) - 1)
        )
    )

    # 7. Discourse continuity (adjacent sentence semantic & entity-grid flow)
    discourse_continuity = _clamp01(0.60 * base_style.discourse_continuity + 0.40 * c_ana.discourse_continuity_local)

    # 8. Conciseness without information loss (symmetric neutral band from V5.1 matrix)
    conciseness = base_style.conciseness

    # 9. Technical accuracy (source-anchored precision + terminology retention)
    technical_accuracy = _clamp01(0.70 * base_style.technical_precision + 0.30 * base_style.terminology_consistency)

    # 10. Author-intent preservation (hedges, qualifiers, future plans, subject agency)
    author_intent = base_style.author_intent_preservation

    # 11. Document-level consistency (L6 dynamic terminology & perspective alignment)
    doc_consistency = _clamp01(
        0.98
        - 0.15 * len(c_ana.terminology_inconsistencies)
        - (0.10 if c_ana.perspective_drift else 0.0)
    )

    # 12. Editorial preference alignment (genuine structural defect elimination + faithful concise flow;
    #     explicitly NO detector or perplexity term!)
    defect_delta = o_ana.plan.defect_count - c_ana.plan.defect_count
    struct_delta = o_ana.plan.structural_defect_count - c_ana.plan.structural_defect_count
    if original.strip() == candidate.strip():
        pref_align = _clamp01(0.88 - 0.07 * c_ana.plan.structural_defect_count - 0.04 * max(0, c_ana.plan.defect_count - c_ana.plan.structural_defect_count))
    else:
        pref_align = _clamp01(
            0.84
            + min(0.14, max(-0.25, 0.07 * struct_delta + 0.03 * defect_delta))
            - 0.08 * c_ana.plan.structural_defect_count
            - (0.12 if base_style.word_change_ratio < -0.18 and defect_delta <= 0 else 0.0)
        )

    # Weighted 12-dimension overall editorial quality score (weights sum to 1.00)
    overall = _clamp01(
        0.12 * clarity
        + 0.14 * grammar
        + 0.06 * readability
        + 0.09 * vocab_precision
        + 0.11 * sent_structure
        + 0.11 * para_coherence
        + 0.07 * discourse_continuity
        + 0.06 * conciseness
        + 0.09 * technical_accuracy
        + 0.07 * author_intent
        + 0.04 * doc_consistency
        + 0.04 * pref_align
    )

    # Sync updated overall & defect diagnostics onto StylisticQualityResult for manifest/HTML compatibility
    base_style.overall_score = round(overall, 4)
    base_style.clarity = round(clarity, 4)
    base_style.coherence = round(para_coherence, 4)
    base_style.grammar = round(grammar, 4)
    base_style.readability = round(readability, 4)
    base_style.technical_precision = round(technical_accuracy, 4)
    base_style.discourse_continuity = round(discourse_continuity, 4)
    base_style.calibration_status = "provisional_v6_multilevel"

    return V6QualityScore(
        overall_score=round(overall, 4),
        clarity=clarity,
        grammar=grammar,
        readability=readability,
        vocabulary_precision=vocab_precision,
        sentence_structure=sent_structure,
        paragraph_coherence=para_coherence,
        discourse_continuity=discourse_continuity,
        conciseness=conciseness,
        technical_accuracy=technical_accuracy,
        author_intent_preservation=author_intent,
        document_consistency=doc_consistency,
        editorial_preference_alignment=pref_align,
        total_defects=c_ana.plan.defect_count,
        structural_defects=c_ana.plan.structural_defect_count,
        grammar_issue_count=len(c_ana.grammar_issues),
        sentence_count=c_ana.sentence_count,
        word_change_ratio=base_style.word_change_ratio,
        diagnostic_predictability_info_only=c_ana.diagnostic_predictability,
        stylistic_compat=base_style,
        analysis_summary=c_ana.to_dict(),
    )


def evaluate_v6_candidate_against_original(
    orig_score: V6QualityScore,
    cand_score: V6QualityScore,
    cand_report: ValidationReport,
    *,
    min_margin: float = 0.025,
    comprehensive_paraphrase: bool = False,
    edit_ratio: float | None = None,
) -> tuple[bool, str]:
    """Check whether a single candidate validly beats Original (zero cumulative drift!)."""
    if cand_report.overall == "fail":
        return False, "factual_validation_failed"

    # Hard non-regression vetoes anchored STRICTLY to Original (never chained across intermediate candidates!)
    if cand_score.grammar_issue_count > orig_score.grammar_issue_count:
        return False, f"grammar_regression ({cand_score.grammar_issue_count} > {orig_score.grammar_issue_count})"
    if cand_score.stylistic_compat and orig_score.stylistic_compat:
        if (
            comprehensive_paraphrase
            and cand_score.stylistic_compat.inflated_word_count > orig_score.stylistic_compat.inflated_word_count
        ):
            return False, "inflated_cliche_introduced"
        if cand_score.stylistic_compat.bare_pronoun_count > orig_score.stylistic_compat.bare_pronoun_count:
            return False, "bare_pronoun_opener_introduced"
        if (
            cand_score.stylistic_compat.choppy_fragment_count > orig_score.stylistic_compat.choppy_fragment_count
            and orig_score.total_defects == 0
        ):
            return False, "choppy_fragment_introduced_on_clean_prose"
    tech_tol = 0.08 if (comprehensive_paraphrase and cand_score.technical_accuracy >= 0.88) else 0.05
    if cand_score.technical_accuracy < orig_score.technical_accuracy - tech_tol:
        return False, f"technical_accuracy_drop ({cand_score.technical_accuracy:.3f} < {orig_score.technical_accuracy - tech_tol:.3f})"
    if cand_score.author_intent_preservation < orig_score.author_intent_preservation - 0.04:
        return False, f"author_intent_preservation_drop ({cand_score.author_intent_preservation:.3f} < {orig_score.author_intent_preservation - 0.04:.3f})"
    coh_tol = 0.06 if (comprehensive_paraphrase and cand_score.paragraph_coherence >= 0.85) else 0.035
    if cand_score.paragraph_coherence < orig_score.paragraph_coherence - coh_tol:
        return False, f"paragraph_coherence_regression ({cand_score.paragraph_coherence:.3f} < {orig_score.paragraph_coherence - coh_tol:.3f})"

    # Path 1: Verified grammar fix
    if cand_score.grammar_issue_count < orig_score.grammar_issue_count and cand_score.overall_score >= orig_score.overall_score + 0.01:
        return True, "verified_grammar_fix"

    # Path 2: Verified L1-L6 structural defect elimination (breaks V5.1 saturation lock-out!)
    reduced_structural = cand_score.structural_defects < orig_score.structural_defects
    reduced_total = cand_score.total_defects < orig_score.total_defects
    if reduced_structural and cand_score.overall_score >= orig_score.overall_score + 0.012:
        return True, f"structural_defects_reduced ({orig_score.structural_defects}->{cand_score.structural_defects})"
    if reduced_total and cand_score.overall_score >= orig_score.overall_score + 0.018:
        return True, f"linguistic_defects_reduced ({orig_score.total_defects}->{cand_score.total_defects})"

    # Path 3: Dedicated Comprehensive Paraphrasing Mode (Section 5)
    # Do NOT discard a genuinely faithful, readable, structurally distinct alternative merely because
    # the original paragraph had zero grammatical errors; present it cleanly for mandatory human review!
    if comprehensive_paraphrase:
        meaningful_change = True if edit_ratio is None else (edit_ratio >= 0.12)
        if (
            meaningful_change
            and cand_score.overall_score >= max(0.84, orig_score.overall_score - 0.045)
            and cand_score.structural_defects <= orig_score.structural_defects
        ):
            return True, "comprehensive_paraphrase_alternative"

    # Path 4: Clean prose improvement on zero-defect paragraphs requires a meaningful strict margin (prevents forced rewrites!)
    strict_margin = max(min_margin, 0.035 if orig_score.total_defects == 0 else min_margin)
    if cand_score.overall_score >= orig_score.overall_score + strict_margin:
        return True, "meaningful_editorial_gain"

    return (
        False,
        f"insufficient_editorial_gain (Q={cand_score.overall_score:.3f} vs orig={orig_score.overall_score:.3f}, "
        f"defects={cand_score.total_defects} vs {orig_score.total_defects})",
    )


def select_best_v6_candidate(
    orig_score: V6QualityScore,
    evaluated_candidates: list[tuple[str, str, ValidationReport, V6QualityScore]],
    *,
    min_margin: float = 0.025,
    comprehensive_paraphrase: bool = False,
    original_text: str | None = None,
) -> tuple[int | None, list[tuple[bool, str]]]:
    """Select the single best candidate across all approaches/rounds with zero cumulative drift.

    `evaluated_candidates`: list of (candidate_id, text, validation_report, v6_score).
    Returns (best_index_or_None_for_original, per_candidate_decisions).
    Prioritizes gate='pass' strictly over gate='uncertain', then highest overall_score, then fewest defects.
    """
    from humaniser.training.dataset_pipeline import normalized_token_edit_ratio

    decisions: list[tuple[bool, str]] = []
    eligible: list[tuple[tuple[int, float, int, int, float], int]] = []

    for idx, (_cid, txt, rep, sc) in enumerate(evaluated_candidates):
        er = normalized_token_edit_ratio(original_text, txt) if original_text else None
        ok, reason = evaluate_v6_candidate_against_original(
            orig_score,
            sc,
            rep,
            min_margin=min_margin,
            comprehensive_paraphrase=comprehensive_paraphrase,
            edit_ratio=er,
        )
        decisions.append((ok, reason))
        if ok:
            gate_rank = 2 if rep.overall == "pass" else 1  # Strictly prefer clean PASS over UNCERTAIN!
            # In comprehensive mode, among factually-equal high-quality alternatives, slightly reward
            # substantive structural variety (capped at 0.35 so quality/defects remain dominant!)
            struct_bonus = min(0.35, er or 0.0) * 0.04 if comprehensive_paraphrase else 0.0
            sort_key = (
                gate_rank,
                round(sc.overall_score + struct_bonus, 4),
                -sc.structural_defects,
                -sc.total_defects,
                round(sc.sentence_structure, 4),
            )
            eligible.append((sort_key, idx))

    if not eligible:
        return None, decisions

    eligible.sort(key=lambda x: x[0], reverse=True)
    best_idx = eligible[0][1]
    return best_idx, decisions
