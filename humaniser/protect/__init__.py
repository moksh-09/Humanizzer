from humaniser.protect.masker import (
    EntityValidationOutcome,
    check_entity_occurrence_counts,
    check_placeholder_integrity,
    count_literal_occurrences,
    count_non_overlapping_occurrences,
    mask_protected_spans,
    normalize_placeholder_typos,
    restore_protected_spans,
    validate_protected_entities,
)

from humaniser.protect.unicode_norm import (
    normalize_for_validation,
    normalize_llm_typography_artifacts,
)

__all__ = [
    "EntityValidationOutcome",
    "check_entity_occurrence_counts",
    "check_placeholder_integrity",
    "count_literal_occurrences",
    "count_non_overlapping_occurrences",
    "mask_protected_spans",
    "normalize_for_validation",
    "normalize_llm_typography_artifacts",
    "normalize_placeholder_typos",
    "restore_protected_spans",
    "validate_protected_entities",
]
