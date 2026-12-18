"""Phase 7: Adaptive editing strategy — classifies each paragraph to select the smallest sufficient edit."""

from __future__ import annotations

from humaniser.config import HumaniserConfig
from humaniser.quality.matrix import evaluate_stylistic_quality
from humaniser.structure.models import EditPlan, StylisticQualityResult
from humaniser.style.profile import StyleProfile


def triage_paragraph(
    original_text: str,
    *,
    section_title: str,
    config: HumaniserConfig,
    profile: StyleProfile,
    stylistic_before: StylisticQualityResult | None = None,
    block_type: str = "body",
) -> tuple[EditPlan, StylisticQualityResult]:
    """Classify a paragraph or list item locally (0 API calls) and choose the smallest sufficient edit.

    Edit depth modes (V4.3.1):
    - conservative (default): defect-driven adaptive triage; keeps clean blocks unchanged (0 API calls).
    - comprehensive: evaluates all eligible prose body paragraphs for substantive clarity, coherence,
      organisation, conciseness, and technical precision (original stays Candidate 0 and wins unless
      a factually validated candidate genuinely improves prose quality).
    - Defers heavy embedding model loading during pure triage so keep-only runs stay fast.
    """
    q = stylistic_before or evaluate_stylistic_quality(
        original_text,
        original_text,
        section_title,
        config,
        profile,
        block_type=block_type,
        defer_embeddings=True,
    )

    reasons: list[str] = []
    # Calibrated against context-sensitive V5.1 grammar evaluation (defect-free score = 0.96)
    has_grammar = (q.grammar_issue_count > 0) or (q.grammar < 0.90)
    has_cliche_or_passive = (q.ai_cliche_count > 0) or (q.passive_filler_count > 0)
    has_syntax_repeat = q.syntax_repeat_runs > 0
    has_bare_pronoun = q.bare_pronoun_count > 0
    has_coherence_issue = (
        has_syntax_repeat
        or has_bare_pronoun
        or (q.sentence_count >= 2 and q.coherence < 0.72)
        or (q.sentence_count >= 2 and q.opener_diversity < config.opener_diversity_min)
    )
    # Readability (FK) is a diagnostic only; trigger clarity edits on concrete defects (clarity, triads, flagged long/wordy sentences)
    has_clarity_or_triad = (
        (q.clarity < 0.80)
        or (q.triad_count > 0)
        or (q.defect_free_score < 0.94)
        or (len(q.flagged_sentences) > 0 and q.issue_density_per_100w > 0.0)
    )
    # Rhythm variation is ONLY statistically applicable with a custom StyleProfile on >= 4 prose sentences
    has_uniform_rhythm = bool(
        profile.sample_count > 0 and q.rhythm_applicable and q.sentence_count >= 4 and q.length_cv < 0.18
    )

    if has_grammar:
        reasons.append(f"grammar={q.grammar:.2f}")
    if has_cliche_or_passive:
        reasons.append(f"cliches={q.ai_cliche_count}, passive_filler={q.passive_filler_count}")
    if has_syntax_repeat:
        reasons.append(f"syntax_repeat_runs={q.syntax_repeat_runs}")
    if has_bare_pronoun:
        reasons.append(f"bare_pronoun_openers={q.bare_pronoun_count}")
    if has_clarity_or_triad:
        reasons.append(
            f"clarity={q.clarity:.2f}, issue_density={q.issue_density_per_100w:.1f}/100w, triads={q.triad_count}"
        )
    if has_uniform_rhythm:
        reasons.append(f"uniform_sentence_rhythm (n={q.sentence_count}, CV={q.length_cv:.2f})")

    # 1. Already satisfactory (no detected surface defects)
    if (
        q.issue_density_per_100w <= config.triage_keep_max_issue_density
        and not has_grammar
        and not has_cliche_or_passive
        and not has_syntax_repeat
        and not has_coherence_issue
        and not has_clarity_or_triad
        and not has_uniform_rhythm
    ):
        # In comprehensive mode, still evaluate eligible multi-sentence/substantive prose body paragraphs
        # for clarity, organisation, conciseness, and precision (never forcing edits if original is strongest!).
        is_eligible_prose_for_comprehensive = (
            config.edit_mode == "comprehensive"
            and block_type == "body"
            and (q.sentence_count >= 2 or len(original_text.split()) >= 25)
        )
        if is_eligible_prose_for_comprehensive:
            return (
                EditPlan(
                    level="paragraph",
                    issue_density_per_100w=q.issue_density_per_100w,
                    reasons=[
                        "comprehensive_mode: evaluate substantive clarity, coherence, organisation, "
                        "conciseness, and technical precision (retain original if already clearest)."
                    ],
                    target_sentences=[],
                    call_budget=max(1, config.num_candidates),
                ),
                q,
            )

        keep_note = (
            f"Already satisfactory ({block_type}, {q.sentence_count} sentence(s)): "
            "no actionable writing defects."
        )
        return (
            EditPlan(
                level="keep",
                issue_density_per_100w=q.issue_density_per_100w,
                reasons=[keep_note],
                target_sentences=[],
                call_budget=0,
            ),
            q,
        )

    # 2. Minor grammar problem only -> minimal targeted edit (1 call)
    if has_grammar and not has_coherence_issue and not has_clarity_or_triad and not has_cliche_or_passive:
        return (
            EditPlan(
                level="minimal",
                issue_density_per_100w=q.issue_density_per_100w,
                reasons=reasons,
                target_sentences=list(q.flagged_sentences),
                call_budget=1,
            ),
            q,
        )

    # 3. Localized 1-2 sentence defect (e.g. a single 38-word run-on or bare pronoun or single-sentence bullet defect) -> targeted sentence edit (1 call)
    if (
        (block_type == "list_item" and q.sentence_count <= 2 and not has_syntax_repeat)
        or (
            0 < len(q.flagged_sentences) <= 2
            and not has_syntax_repeat
            and not has_uniform_rhythm
            and (has_clarity_or_triad or has_cliche_or_passive or has_bare_pronoun or q.issue_density_per_100w > config.triage_keep_max_issue_density)
        )
    ):
        return (
            EditPlan(
                level="sentence",
                issue_density_per_100w=q.issue_density_per_100w,
                reasons=reasons or [f"localized_issue_density={q.issue_density_per_100w:.2f}/100w"],
                target_sentences=list(q.flagged_sentences) or [0],
                call_budget=1,
            ),
            q,
        )

    # 4. Paragraph-level coherence / multi-sentence structural issues -> full context-aware paragraph edit
    return (
        EditPlan(
            level="paragraph",
            issue_density_per_100w=q.issue_density_per_100w,
            reasons=reasons or [f"issue_density={q.issue_density_per_100w:.2f}/100w"],
            target_sentences=list(q.flagged_sentences),
            call_budget=max(1, config.num_candidates) + max(0, config.max_rounds),
        ),
        q,
    )
