"""Requirement 3 & 7: Complete Document Coverage Report (by paragraphs/blocks, words, and sections).

Distinguishes transparent categories without forcing rewrites:
1. Content analysed (all non-empty paragraphs + tables inspected)
2. Content eligible for editing (qualifying body paragraphs + optional list items if enabled)
3. Content actually modified — cleanly separating:
   - Proposed modifications (AI proposals awaiting or past review)
   - Human-approved modifications (explicitly approved by the author)
   - Final exported modifications (verified written into the exported DOCX)
4. Content intentionally protected (headings, TOC, declarations, certificates, signatures,
   captions, references, keywords, front matter, placeholders, protected tables, disabled list items)
5. Content requiring manual review (UNCERTAIN candidates, protected-XML blocks, prose-heavy table advisories)
6. Content excluded as short content (body paragraphs or opted-in list items below min_paragraph_words)
7. Content excluded due to unsupported formatting (equations, image-only/empty layout blocks)
"""

from __future__ import annotations

from typing import Any

from humaniser.structure.models import DocumentModel

_INTENTIONALLY_PROTECTED_TYPES = {
    "heading",
    "declaration",
    "certificate",
    "signature",
    "toc_entry",
    "caption",
    "footnote",
    "reference",
    "front_matter",
    "keywords",
    "placeholder",
    "previous_suggestion",
}


def compute_document_coverage(
    model: DocumentModel,
    *,
    table_findings: list[dict[str, Any]] | None = None,
    exported_block_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Compute mutually consistent coverage metrics by paragraphs/blocks, words, and document sections."""
    t_findings = table_findings if table_findings is not None else model.table_review_findings
    sec_tables = list(model.metadata.get("section_tables", []))
    exported_ids = set(exported_block_ids or set())

    # Document-level counters
    analysed_blocks = 0
    analysed_words = 0

    eligible_blocks = 0
    eligible_words = 0

    proposed_blocks = 0
    proposed_words = 0
    approved_blocks = 0
    approved_words = 0
    pending_blocks = 0
    exported_blocks = 0
    exported_words = 0

    protected_blocks = 0
    protected_words = 0

    manual_review_blocks = 0
    manual_review_words = 0

    excluded_short_blocks = 0
    excluded_short_words = 0
    excluded_fmt_blocks = 0
    excluded_fmt_words = 0

    by_block_type: dict[str, dict[str, int]] = {}
    by_section: dict[str, dict[str, int]] = {}

    def _sec_bucket(sec_name: str) -> dict[str, int]:
        key = sec_name or "Front Matter / Body"
        return by_section.setdefault(
            key,
            {
                "analysed_blocks": 0,
                "analysed_words": 0,
                "eligible_blocks": 0,
                "eligible_words": 0,
                "modified_blocks": 0,
                "modified_words": 0,
                "approved_blocks": 0,
                "exported_blocks": 0,
                "protected_blocks": 0,
                "protected_words": 0,
                "manual_review_items": 0,
                "excluded_short_blocks": 0,
                "excluded_short_words": 0,
                "excluded_formatting_blocks": 0,
                "excluded_formatting_words": 0,
            },
        )

    for b in model.blocks:
        wc = len(b.text.split())
        sb = _sec_bucket(b.section_title)

        if b.block_type == "empty":
            # Image-only or blank formatting spacer -> unsupported formatting bucket
            excluded_fmt_blocks += 1
            sb["excluded_formatting_blocks"] += 1
            bt = by_block_type.setdefault("empty_or_image_only", {"blocks": 0, "words": 0})
            bt["blocks"] += 1
            continue

        analysed_blocks += 1
        analysed_words += wc
        sb["analysed_blocks"] += 1
        sb["analysed_words"] += wc

        bt_key = "eligible_list_item" if (b.block_type == "list_item" and b.should_humanise) else b.block_type
        bt = by_block_type.setdefault(bt_key, {"blocks": 0, "words": 0})
        bt["blocks"] += 1
        bt["words"] += wc

        if b.should_humanise:
            eligible_blocks += 1
            eligible_words += wc
            sb["eligible_blocks"] += 1
            sb["eligible_words"] += wc

            is_mod = bool(b.humanised_text and b.humanised_text.strip() != b.text.strip())
            if is_mod:
                proposed_blocks += 1
                proposed_words += wc
                sb["modified_blocks"] += 1
                sb["modified_words"] += wc
                if b.approval_status == "approved":
                    approved_blocks += 1
                    approved_words += wc
                    sb["approved_blocks"] += 1
                elif b.approval_status == "pending":
                    pending_blocks += 1
                if b.block_id in exported_ids:
                    exported_blocks += 1
                    exported_words += wc
                    sb["exported_blocks"] += 1

            if b.approval_status == "needs_review" or b.has_protected_xml:
                manual_review_blocks += 1
                manual_review_words += wc
                sb["manual_review_items"] += 1
        elif b.skip_reason and b.skip_reason.startswith("too_short"):
            # Separate short-content exclusions from unsupported formatting (Requirement 7)
            excluded_short_blocks += 1
            excluded_short_words += wc
            sb["excluded_short_blocks"] += 1
            sb["excluded_short_words"] += wc
        elif b.block_type == "equation":
            excluded_fmt_blocks += 1
            excluded_fmt_words += wc
            sb["excluded_formatting_blocks"] += 1
            sb["excluded_formatting_words"] += wc
        elif b.block_type in _INTENTIONALLY_PROTECTED_TYPES or b.block_type == "list_item":
            protected_blocks += 1
            protected_words += wc
            sb["protected_blocks"] += 1
            sb["protected_words"] += wc
        else:
            excluded_fmt_blocks += 1
            excluded_fmt_words += wc
            sb["excluded_formatting_blocks"] += 1
            sb["excluded_formatting_words"] += wc

    # Account for protected DOCX tables (analysed read-only, never auto-rewritten!)
    table_count = len(sec_tables) if sec_tables else int(model.metadata.get("table_count", 0))
    table_words = sum(len(str(t.get("text", "")).split()) for t in sec_tables)
    analysed_words += table_words
    protected_words += table_words
    for t in sec_tables:
        tw = len(str(t.get("text", "")).split())
        sb = _sec_bucket(str(t.get("section_title", "")))
        sb["analysed_words"] += tw
        sb["protected_words"] += tw

    # Add prose-heavy table cells flagged for manual author review
    table_manual_items = len(t_findings)
    table_manual_words = sum(int(f.get("word_count", 0)) for f in t_findings)
    for f in t_findings:
        sb = _sec_bucket(str(f.get("section_title", "")))
        sb["manual_review_items"] += 1

    # Section 5 — Five-tier explicit reconstruction coverage counters
    alt_gen_blocks = 0
    alt_gen_words = 0
    validated_clean_blocks = 0
    validated_uncertain_blocks = 0
    validated_words = 0
    for b in model.blocks:
        if not b.should_humanise:
            continue
        wc_b = len(b.text.split())
        non_orig_entries = [
            r for r in (b.revision_history or [])
            if isinstance(r, dict) and r.get("candidate_id") != "r0_c0_original"
        ]
        if non_orig_entries:
            alt_gen_blocks += 1
            alt_gen_words += wc_b
        is_mod = bool(b.humanised_text and b.humanised_text.strip() != b.text.strip())
        if is_mod and b.quality_passed:
            validated_words += wc_b
            gate = (b.validation_report or {}).get("overall", "pass")
            if gate == "uncertain" or b.approval_status == "needs_review":
                validated_uncertain_blocks += 1
            else:
                validated_clean_blocks += 1

    table_alt_items = sum(1 for f in t_findings if isinstance(f, dict) and f.get("kind") == "table_prose_alternative")
    table_alt_words = sum(
        int(f.get("word_count", 0)) for f in t_findings if isinstance(f, dict) and f.get("kind") == "table_prose_alternative"
    )
    validated_total_blocks = validated_clean_blocks + validated_uncertain_blocks

    total_words = max(analysed_words, 1)
    return {
        "summary": {
            "v61_five_tier_coverage": {
                "1_total_document_coverage": {
                    "paragraphs": analysed_blocks,
                    "tables": table_count,
                    "words": analysed_words,
                },
                "2_eligible_prose_coverage": {
                    "blocks": eligible_blocks,
                    "words": eligible_words,
                    "table_prose_alternatives_reviewed": table_alt_items,
                    "pct_of_document_words": round(eligible_words / total_words * 100.0, 1),
                },
                "3_alternative_generation_coverage": {
                    "blocks": alt_gen_blocks,
                    "words": alt_gen_words,
                    "table_prose_alternatives": table_alt_items,
                    "pct_of_eligible_blocks": round(alt_gen_blocks / max(eligible_blocks, 1) * 100.0, 1),
                    "pct_of_eligible_words": round(alt_gen_words / max(eligible_words, 1) * 100.0, 1),
                },
                "4_validated_reconstruction_coverage": {
                    "blocks": validated_total_blocks,
                    "clean_pass_blocks": validated_clean_blocks,
                    "uncertain_review_blocks": validated_uncertain_blocks,
                    "table_prose_validated": table_alt_items,
                    "words": validated_words + table_alt_words,
                    "pct_of_eligible_blocks": round(validated_total_blocks / max(eligible_blocks, 1) * 100.0, 1),
                    "pct_of_eligible_words": round(validated_words / max(eligible_words, 1) * 100.0, 1),
                },
                "5_approved_replacement_coverage": {
                    "approved_blocks": approved_blocks,
                    "approved_words": approved_words,
                    "exported_blocks": exported_blocks,
                    "exported_words": exported_words,
                    "pct_approved_of_eligible_blocks": round(approved_blocks / max(eligible_blocks, 1) * 100.0, 1),
                    "pct_exported_of_eligible_words": round(exported_words / max(eligible_words, 1) * 100.0, 1),
                },
            },
            "content_analysed": {
                "paragraphs": analysed_blocks,
                "tables": table_count,
                "words": analysed_words,
            },
            "content_eligible_for_editing": {
                "paragraphs": eligible_blocks,
                "words": eligible_words,
                "pct_of_words": round(eligible_words / total_words * 100.0, 1),
            },
            "content_actually_modified": {
                "paragraphs": proposed_blocks,
                "proposed_paragraphs": proposed_blocks,
                "proposed_words": proposed_words,
                "approved_paragraphs": approved_blocks,
                "human_approved_paragraphs": approved_blocks,
                "human_approved_words": approved_words,
                "pending_paragraphs": pending_blocks,
                "final_exported_paragraphs": exported_blocks,
                "final_exported_words": exported_words,
                "words": proposed_words,
                "pct_of_eligible_words": round(proposed_words / max(eligible_words, 1) * 100.0, 1),
                "pct_of_total_words": round(proposed_words / total_words * 100.0, 1),
                "pct_exported_of_total_words": round(exported_words / total_words * 100.0, 1),
            },
            "content_intentionally_protected": {
                "paragraphs": protected_blocks,
                "tables": table_count,
                "words": protected_words,
                "pct_of_words": round(protected_words / total_words * 100.0, 1),
            },
            "content_requiring_manual_review": {
                "paragraph_blocks": manual_review_blocks,
                "table_cell_advisories": table_manual_items,
                "total_items": manual_review_blocks + table_manual_items,
                "words": manual_review_words + table_manual_words,
            },
            "content_excluded_short_content": {
                "blocks": excluded_short_blocks,
                "words": excluded_short_words,
                "pct_of_words": round(excluded_short_words / total_words * 100.0, 1),
            },
            "content_excluded_unsupported_formatting": {
                "blocks": excluded_fmt_blocks,
                "words": excluded_fmt_words,
                "pct_of_words": round(excluded_fmt_words / total_words * 100.0, 1),
            },
        },
        "by_block_type": by_block_type,
        "by_section": by_section,
    }
