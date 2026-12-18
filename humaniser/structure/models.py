"""Core document, semantic graph, validation, quality, and revision-history data structures (v3 + v4)."""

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

ApprovalStatus = Literal["pending", "approved", "rejected", "kept_original", "needs_review"]
EntityProtectionLevel = Literal["strict", "semantic", "flexible"]
GateStatus = Literal["pass", "fail", "uncertain"]
EditLevel = Literal["keep", "minimal", "sentence", "paragraph", "section_flag"]

PropositionModality = Literal[
    "fact",
    "requirement",
    "limitation",
    "hypothesis",
    "example",
    "future_work",
    "opinion",
]
CertaintyLevel = Literal["asserted", "hedged", "possible"]
RelationType = Literal[
    "cause",
    "condition",
    "contrast",
    "sequence",
    "comparison",
    "elaboration",
    "requirement",
    "limitation",
]


@dataclass
class RunStyle:
    """Dominant character-level formatting captured from a DOCX paragraph."""

    font_name: str | None = None
    font_size_pt: float | None = None
    bold: bool | None = None
    italic: bool | None = None
    color_rgb: str | None = None


@dataclass
class EntitySpan:
    """Category-aware protected entity entry (STRICT / SEMANTIC / FLEXIBLE)."""

    literal: str
    level: EntityProtectionLevel
    category: str
    expected_count: int
    tokens: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "literal": self.literal,
            "level": self.level,
            "category": self.category,
            "expected_count": self.expected_count,
            "tokens": list(self.tokens),
        }


@dataclass
class Proposition:
    """Atomic semantic unit extracted from a sentence/paragraph (L3)."""

    prop_id: str
    source_sentence_ids: list[int]
    text: str
    subject: str = ""
    predicate: str = ""
    obj: str = ""
    conditions: list[str] = field(default_factory=list)
    qualifiers: list[str] = field(default_factory=list)
    exceptions: list[str] = field(default_factory=list)
    quantifiers: list[str] = field(default_factory=list)
    modal_operator: str | None = None
    scope_operators: list[str] = field(default_factory=list)
    negated: bool = False
    modality: PropositionModality = "fact"
    certainty: CertaintyLevel = "asserted"
    entities: list[str] = field(default_factory=list)
    numbers: list[str] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    temporal: str | None = None
    extraction_method: Literal["rule", "contextual_fallback", "llm"] = "rule"
    confidence: float = 0.85

    def to_dict(self) -> dict[str, Any]:
        return {
            "prop_id": self.prop_id,
            "source_sentence_ids": list(self.source_sentence_ids),
            "text": self.text,
            "subject": self.subject,
            "predicate": self.predicate,
            "object": self.obj,
            "conditions": list(self.conditions),
            "qualifiers": list(self.qualifiers),
            "exceptions": list(self.exceptions),
            "quantifiers": list(self.quantifiers),
            "modal_operator": self.modal_operator,
            "scope_operators": list(self.scope_operators),
            "negated": self.negated,
            "modality": self.modality,
            "certainty": self.certainty,
            "entities": list(self.entities),
            "numbers": list(self.numbers),
            "citations": list(self.citations),
            "temporal": self.temporal,
            "extraction_method": self.extraction_method,
            "confidence": round(self.confidence, 3),
        }


@dataclass
class SemanticRelation:
    """Directed logical relationship edge between two distinct propositions."""

    src_id: str
    dst_id: str
    rel_type: RelationType
    cue_text: str = ""
    confidence: float = 0.90
    status: Literal["resolved", "uncertain"] = "resolved"
    exclusive: bool = False
    negated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "src_id": self.src_id,
            "dst_id": self.dst_id,
            "rel_type": self.rel_type,
            "cue_text": self.cue_text,
            "confidence": round(self.confidence, 3),
            "status": self.status,
            "exclusive": self.exclusive,
            "negated": self.negated,
        }


@dataclass
class DirectedClaim:
    """Intra-clause directed causal, temporal, requirement, conditional, or comparative relationship."""

    rel_type: Literal["cause", "condition", "sequence", "requirement", "comparison"]
    source_span: str
    target_span: str
    cue_text: str
    exclusive: bool = False
    negated: bool = False
    source_sentence_id: int = 0
    confidence: float = 0.88

    def to_dict(self) -> dict[str, Any]:
        return {
            "rel_type": self.rel_type,
            "source_span": self.source_span,
            "target_span": self.target_span,
            "cue_text": self.cue_text,
            "exclusive": self.exclusive,
            "negated": self.negated,
            "source_sentence_id": self.source_sentence_id,
            "confidence": round(self.confidence, 3),
        }


@dataclass
class SemanticGraph:
    """Graph of atomic propositions (nodes) and logical relationships (edges) for a paragraph."""

    propositions: dict[str, Proposition] = field(default_factory=dict)
    relations: list[SemanticRelation] = field(default_factory=list)
    directed_claims: list[DirectedClaim] = field(default_factory=list)
    sentence_map: dict[int, list[str]] = field(default_factory=dict)
    extraction_confidence: float = 0.85

    def to_dict(self) -> dict[str, Any]:
        return {
            "propositions": [p.to_dict() for p in self.propositions.values()],
            "relations": [r.to_dict() for r in self.relations],
            "directed_claims": [d.to_dict() for d in self.directed_claims],
            "sentence_map": {str(k): list(v) for k, v in self.sentence_map.items()},
            "extraction_confidence": round(self.extraction_confidence, 3),
        }


@dataclass
class ContextPack:
    """Hierarchical L4–L6 compact context pack cached per paragraph/section/document hash."""

    block_id: str
    section_title: str
    section_purpose: str
    prev_summary: str = ""
    next_summary: str = ""
    doc_summary: str = ""
    glossary: dict[str, str] = field(default_factory=dict)
    defined_abbreviations: dict[str, str] = field(default_factory=dict)
    pack_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id,
            "section_title": self.section_title,
            "section_purpose": self.section_purpose,
            "prev_summary": self.prev_summary,
            "next_summary": self.next_summary,
            "doc_summary": self.doc_summary,
            "glossary": dict(self.glossary),
            "defined_abbreviations": dict(self.defined_abbreviations),
            "pack_hash": self.pack_hash,
        }

    def to_prompt_block(self) -> str:
        lines = [
            f"DOCUMENT CONTEXT (L6): {self.doc_summary or 'Technical report.'}",
            f"SECTION CONTEXT (L5): {self.section_title or 'Body'} — {self.section_purpose}",
        ]
        if self.prev_summary:
            lines.append(f"PRECEDING PARAGRAPH: {self.prev_summary}")
        if self.next_summary:
            lines.append(f"FOLLOWING PARAGRAPH: {self.next_summary}")
        if self.defined_abbreviations:
            abbrs = ", ".join(f"{k}={v}" for k, v in list(self.defined_abbreviations.items())[:8])
            lines.append(f"DEFINED ABBREVIATIONS: {abbrs}")
        return "\n".join(lines)


@dataclass
class GateResult:
    """Single mandatory or advisory three-valued validation gate outcome."""

    name: str
    status: GateStatus
    blocking: bool = True
    evidence: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "blocking": self.blocking,
            "evidence": list(self.evidence),
        }


@dataclass
class ValidationReport:
    """Three-valued V4 proposition-level validation report (pass / fail / uncertain)."""

    overall: GateStatus
    gates: list[GateResult] = field(default_factory=list)
    preserved_claims: list[str] = field(default_factory=list)
    missing_claims: list[str] = field(default_factory=list)
    unsupported_claims: list[str] = field(default_factory=list)
    contradictions: list[str] = field(default_factory=list)
    entity_audit: list[dict[str, Any]] = field(default_factory=list)
    uncertain_reasons: list[str] = field(default_factory=list)
    uncertainty_diagnostics: list[dict[str, Any]] = field(default_factory=list)
    semantic_similarity: float = 0.0
    similarity_method: str = "tfidf"

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall": self.overall,
            "gates": [g.to_dict() for g in self.gates],
            "preserved_claims": list(self.preserved_claims),
            "missing_claims": list(self.missing_claims),
            "unsupported_claims": list(self.unsupported_claims),
            "contradictions": list(self.contradictions),
            "entity_audit": list(self.entity_audit),
            "uncertain_reasons": list(self.uncertain_reasons),
            "uncertainty_diagnostics": list(self.uncertainty_diagnostics),
            "semantic_similarity": self.semantic_similarity,
            "similarity_method": self.similarity_method,
        }


@dataclass
class EditPlan:
    """Adaptive triage plan choosing the smallest sufficient edit level."""

    level: EditLevel
    issue_density_per_100w: float
    reasons: list[str] = field(default_factory=list)
    target_sentences: list[int] = field(default_factory=list)
    call_budget: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "issue_density_per_100w": round(self.issue_density_per_100w, 2),
            "reasons": list(self.reasons),
            "target_sentences": list(self.target_sentences),
            "call_budget": self.call_budget,
        }


@dataclass
class FactualValidationResult:
    """Mandatory hard-gate factual consistency & preservation check (v3 + v4 compatible)."""

    passed: bool
    status: GateStatus = "pass"
    failures: list[str] = field(default_factory=list)
    uncertain_reasons: list[str] = field(default_factory=list)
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

    def __post_init__(self) -> None:
        if not self.passed and self.status == "pass":
            self.status = "fail"

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "status": self.status,
            "failures": list(self.failures),
            "uncertain_reasons": list(self.uncertain_reasons),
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
    issue_density_per_100w: float = 0.0
    technical_precision: float = 1.0
    defect_free_score: float = 1.0
    positive_quality_score: float = 0.0
    calibration_status: str = "provisional_uncalibrated"
    sentence_count: int = 1
    rhythm_applicable: bool = False
    bare_pronoun_count: int = 0
    choppy_fragment_count: int = 0
    block_type: str = "body"
    grammar_issue_count: int = 0
    grammar_issues_detail: list[dict[str, Any]] = field(default_factory=list)
    discourse_continuity: float = 1.0
    terminology_consistency: float = 1.0
    author_intent_preservation: float = 1.0
    word_change_ratio: float = 0.0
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
            "technical_precision": round(self.technical_precision, 3),
            "defect_free_score": round(self.defect_free_score, 3),
            "positive_quality_score": round(self.positive_quality_score, 3),
            "calibration_status": self.calibration_status,
            "sentence_count": self.sentence_count,
            "rhythm_applicable": self.rhythm_applicable,
            "bare_pronoun_count": self.bare_pronoun_count,
            "choppy_fragment_count": self.choppy_fragment_count,
            "block_type": self.block_type,
            "grammar_issue_count": self.grammar_issue_count,
            "grammar_issues_detail": list(self.grammar_issues_detail),
            "discourse_continuity": round(self.discourse_continuity, 3),
            "terminology_consistency": round(self.terminology_consistency, 3),
            "author_intent_preservation": round(self.author_intent_preservation, 3),
            "word_change_ratio": round(self.word_change_ratio, 3),
            "issue_density_per_100w": round(self.issue_density_per_100w, 2),
            "length_cv": round(self.length_cv, 3) if self.rhythm_applicable else None,
            "length_cv_raw": round(self.length_cv, 3),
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
    validation_report: dict[str, Any] = field(default_factory=dict)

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
            "validation_report": dict(self.validation_report),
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
    section_level: int = 0
    section_path: list[str] = field(default_factory=list)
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
    # V4 Hierarchical Semantic Editing fields
    retention_reason: str = ""
    rejected_candidates_count: int = 0
    edit_plan: dict[str, Any] = field(default_factory=dict)
    context_pack: dict[str, Any] = field(default_factory=dict)
    semantic_graph: dict[str, Any] = field(default_factory=dict)
    validation_report: dict[str, Any] = field(default_factory=dict)


@dataclass
class DocumentModel:
    """In-memory representation of a DOCX document."""

    source_path: str
    blocks: list[DocumentBlock] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    section_findings: list[dict[str, Any]] = field(default_factory=list)
    document_findings: list[dict[str, Any]] = field(default_factory=list)
    table_review_findings: list[dict[str, Any]] = field(default_factory=list)
    document_coverage: dict[str, Any] = field(default_factory=dict)

    @property
    def target_blocks(self) -> list[DocumentBlock]:
        """Blocks selected for revision."""
        return [b for b in self.blocks if b.should_humanise]


@dataclass
class MaskedText:
    """Text with protected spans replaced by deterministic placeholders and category-aware entity metadata."""

    original: str
    masked: str
    mapping: dict[str, str] = field(default_factory=dict)
    expected_counts: dict[str, int] = field(default_factory=dict)
    entities: dict[str, EntitySpan] = field(default_factory=dict)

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
