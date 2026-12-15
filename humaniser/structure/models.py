"""Core document, validation, quality, and revision-history data structures (v3)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

BlockType = Literal[
    "heading",
    "body",
    "list_item",
    "table_cell",
    "caption",
    "footnote",
    "reference",
    "declaration",
    "certificate",
    "signature",
    "toc_entry",
    "front_matter",
    "keywords",
    "equation",
    "placeholder",
    "previous_suggestion",
    "empty",
]

ApprovalStatus = Literal["pending", "approved", "rejected", "kept_original"]


@dataclass
class RunStyle:
    """Dominant character-level formatting captured from a DOCX paragraph."""

    font_name: str | None = None
    font_size_pt: float | None = None
    bold: bool | None = None
    italic: bool | None = None
    color_rgb: str | None = None


@dataclass
class FactualValidationResult:
    """Mandatory hard-gate factual consistency & preservation check (separate from style)."""

    passed: bool
    failures: list[str] = field(default_factory=list)
    placeholder_errors: list[str] = field(default_factory=list)
    entity_count_mismatches: list[str] = field(default_factory=list)
    missing_citations: list[str] = field(default_factory=list)
    missing_numbers: list[str] = field(default_factory=list)
    omitted_claims: list[str] = field(default_factory=list)
    unsupported_additions: list[str] = field(default_factory=list)
    changed_requirements: list[str] = field(default_factory=list)
    altered_certainty: list[str] = field(default_factory=list)
    contradictions: list[str] = field(default_factory=list)
    semantic_similarity: float = 0.0
    similarity_method: str = "tfidf"

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "failures": list(self.failures),
            "placeholder_errors": list(self.placeholder_errors),
            "entity_count_mismatches": list(self.entity_count_mismatches),
            "missing_citations": list(self.missing_citations),
            "missing_numbers": list(self.missing_numbers),
            "omitted_claims": list(self.omitted_claims),
            "unsupported_additions": list(self.unsupported_additions),
            "changed_requirements": list(self.changed_requirements),
            "altered_certainty": list(self.altered_certainty),
            "contradictions": list(self.contradictions),
            "semantic_similarity": self.semantic_similarity,
            "similarity_method": self.similarity_method,
        }


@dataclass
class StylisticQualityResult:
    """Writing-quality evaluation matrix (clarity, readability, coherence, grammar, conciseness, style)."""

    overall_score: float
    clarity: float
    readability: float
    coherence: float
    grammar: float
    conciseness: float
    style_alignment: float
    length_cv: float
    opener_diversity: float
    fk_grade: float
    syntax_repeat_runs: int
    ai_cliche_count: int
    inflated_word_count: int
    passive_filler_count: int
    triad_count: int
    flagged_sentences: list[int] = field(default_factory=list)
    repair_instructions: list[str] = field(default_factory=list)
    review_flags: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall_score": round(self.overall_score, 4),
            "clarity": round(self.clarity, 3),
            "readability": round(self.readability, 3),
            "coherence": round(self.coherence, 3),
            "grammar": round(self.grammar, 3),
            "conciseness": round(self.conciseness, 3),
            "style_alignment": round(self.style_alignment, 3),
            "length_cv": round(self.length_cv, 3),
            "opener_diversity": round(self.opener_diversity, 3),
            "fk_grade": round(self.fk_grade, 2),
            "syntax_repeat_runs": self.syntax_repeat_runs,
            "ai_cliche_count": self.ai_cliche_count,
            "inflated_word_count": self.inflated_word_count,
            "passive_filler_count": self.passive_filler_count,
            "triad_count": self.triad_count,
            "flagged_sentences": list(self.flagged_sentences),
            "repair_instructions": list(self.repair_instructions),
            "review_flags": list(self.review_flags),
        }


@dataclass
class ExperimentalSignalResult:
    """Informational-only experimental AI-text measurement — EXCLUDED from optimization objective."""

    enabled: bool = False
    ai_probability: float | None = None
    predictability_score: float | None = None
    predictability_variance: float | None = None
    model_name: str = "disabled"
    disclaimer: str = (
        "Experimental AI-text classifier metrics are informational only, exhibit high "
        "false-positive rates on technical prose, are excluded from the writing optimisation "
        "objective, and must not be treated as proof of authorship."
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "ai_probability": self.ai_probability,
            "predictability_score": self.predictability_score,
            "predictability_variance": self.predictability_variance,
            "model_name": self.model_name,
            "disclaimer": self.disclaimer,
        }


@dataclass
class RevisionEntry:
    """Single candidate/round snapshot recorded for full revision history."""

    round_num: int
    candidate_id: str
    text: str
    factual: FactualValidationResult
    stylistic: StylisticQualityResult
    accepted: bool
    reason: str
    instructions_applied: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_num": self.round_num,
            "candidate_id": self.candidate_id,
            "text": self.text,
            "factual": self.factual.to_dict(),
            "stylistic": self.stylistic.to_dict(),
            "accepted": self.accepted,
            "reason": self.reason,
            "instructions_applied": list(self.instructions_applied),
        }


@dataclass
class DocumentBlock:
    """A single structural text block extracted from a DOCX document."""

    block_id: str
    paragraph_index: int
    block_type: BlockType
    text: str
    style_name: str = "Normal"
    section_title: str = ""
    run_style: RunStyle = field(default_factory=RunStyle)
    has_protected_xml: bool = False
    should_humanise: bool = False
    skip_reason: str | None = None
    humanised_text: str | None = None
    approval_status: ApprovalStatus = "pending"
    factual_validation: dict[str, Any] = field(default_factory=dict)
    stylistic_before: dict[str, Any] = field(default_factory=dict)
    stylistic_after: dict[str, Any] = field(default_factory=dict)
    experimental_signals: dict[str, Any] = field(default_factory=dict)
    revision_history: list[dict[str, Any]] = field(default_factory=list)
    stage_trace: list[dict[str, Any]] = field(default_factory=list)
    metrics_before: dict[str, float] = field(default_factory=dict)
    metrics_after: dict[str, float] = field(default_factory=dict)
    quality_passed: bool = True
    quality_warnings: list[str] = field(default_factory=list)
    review_flags: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class DocumentModel:
    """In-memory representation of a DOCX document."""

    source_path: str
    blocks: list[DocumentBlock] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def target_blocks(self) -> list[DocumentBlock]:
        """Blocks selected for revision."""
        return [b for b in self.blocks if b.should_humanise]


@dataclass
class MaskedText:
    """Text with protected spans replaced by deterministic placeholders and occurrence counts."""

    original: str
    masked: str
    mapping: dict[str, str] = field(default_factory=dict)
    expected_counts: dict[str, int] = field(default_factory=dict)

    def restore(self, text: str) -> str:
        """Restore all placeholders back to their original protected strings."""
        restored = text
        for token, original_span in sorted(
            self.mapping.items(), key=lambda kv: len(kv[0]), reverse=True
        ):
            restored = restored.replace(token, original_span)
        return restored

    def missing_tokens(self, text: str) -> list[str]:
        """Return any protected tokens that were dropped or altered."""
        return [tok for tok in self.mapping if tok not in text]
