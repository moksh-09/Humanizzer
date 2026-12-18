"""Phase 14 — V6 Companion Analysis Reports (Side-by-Side Linguistic, Sentence Reconstruction, Semantic Validation, API/Resource)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from humaniser.config import HumaniserConfig
from humaniser.linguistic.multilevel import DocumentLinguisticProfile
from humaniser.structure.models import DocumentModel


def _find_trace_stage(stage_trace: list[dict], stage_name: str) -> Any:
    for item in stage_trace or []:
        if item.get("stage") == stage_name:
            return item.get("data")
    return None


def write_v6_companion_reports(
    model: DocumentModel,
    config: HumaniserConfig,
    out_docx_path: Path,
    api_usage: dict[str, Any],
    doc_profile: DocumentLinguisticProfile | None = None,
) -> dict[str, Path]:
    """Write V6 Phase 14 companion reports alongside the manifest & HTML approval UI."""
    stem = out_docx_path.stem
    parent = out_docx_path.parent
    parent.mkdir(parents=True, exist_ok=True)

    ling_path = parent / f"{stem}_linguistic_comparison.md"
    recon_path = parent / f"{stem}_sentence_reconstruction.md"
    sem_path = parent / f"{stem}_semantic_validation.md"
    usage_path = parent / f"{stem}_api_resource_usage.json"

    targets = model.target_blocks

    # 1. Side-by-Side Linguistic Comparison (L1-L6 + informational-only predictability diagnostic)
    ling_lines = [
        f"# V6 Side-by-Side Linguistic Comparison — `{Path(model.source_path).name}`",
        "",
        f"**Engine:** `{config.engine}` (`edit_mode={config.edit_mode}`, `backend={config.llm_backend}`)  ",
        "**Note:** Reference predictability is strictly an informational research metric and has `0.0` weight in candidate ranking.",
        "",
        "| Block | Section | Outcome | V6 Q (Before -> After) | Defects (Before -> After) | MATTR-50 (B -> A) | Info Predictability (B -> A) |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for b in targets:
        q_b = _find_trace_stage(b.stage_trace, "v6_quality_before") or {}
        q_a = _find_trace_stage(b.stage_trace, "v6_quality_after") or {}
        m_b = _find_trace_stage(b.stage_trace, "v6_multilevel_before") or {}
        m_a = _find_trace_stage(b.stage_trace, "v6_multilevel_after") or {}
        qb = q_b.get("overall_score", (b.stylistic_before or {}).get("overall_score", 0.0))
        qa = q_a.get("overall_score", (b.stylistic_after or {}).get("overall_score", qb))
        db = q_b.get("total_defects", 0)
        da = q_a.get("total_defects", db)
        mb = m_b.get("L1_words", {}).get("mattr_50", 0.0)
        ma = m_a.get("L1_words", {}).get("mattr_50", mb)
        pb = m_b.get("L1_words", {}).get("diagnostic_predictability_info_only")
        pa = m_a.get("L1_words", {}).get("diagnostic_predictability_info_only")
        p_str = f"{pb:.2f} -> {pa:.2f}" if (pb is not None and pa is not None) else "n/a"
        ling_lines.append(
            f"| `{b.block_id}` | {b.section_title or 'Body'} | `{b.retention_reason}` | "
            f"`{qb:.3f}` -> `{qa:.3f}` | `{db}` -> `{da}` | `{mb:.3f}` -> `{ma:.3f}` | `{p_str}` |"
        )
    if doc_profile is not None:
        ling_lines.extend(
            [
                "",
                "## L6 Document Linguistic Profile",
                f"- **Dominant perspective:** `{doc_profile.dominant_perspective}` (`first_person={doc_profile.first_person_paragraphs}`, `third_person={doc_profile.third_person_paragraphs}`)",
                f"- **Dynamic terminology variant clusters:** `{len(doc_profile.terminology_variants)}`",
                f"- **Repeated explanation pairs (`>=55%` overlap):** `{len(doc_profile.repeated_explanation_pairs)}`",
            ]
        )
    five_tier = ((model.document_coverage or {}).get("summary") or {}).get("v61_five_tier_coverage")
    if isinstance(five_tier, dict):
        ling_lines.extend(
            [
                "",
                "## V6.1 Five-Tier Reconstruction Coverage",
                f"- **1. Total Document Coverage:** `{five_tier['1_total_document_coverage']['paragraphs']}` paragraphs, `{five_tier['1_total_document_coverage']['tables']}` tables, `{five_tier['1_total_document_coverage']['words']}` words",
                f"- **2. Eligible Prose Coverage:** `{five_tier['2_eligible_prose_coverage']['blocks']}` blocks (`{five_tier['2_eligible_prose_coverage']['words']}` words, `{five_tier['2_eligible_prose_coverage']['pct_of_document_words']}%` of document)",
                f"- **3. Alternative-Generation Coverage:** `{five_tier['3_alternative_generation_coverage']['blocks']}` blocks (`{five_tier['3_alternative_generation_coverage']['pct_of_eligible_blocks']}%` of eligible) + `{five_tier['3_alternative_generation_coverage']['table_prose_alternatives']}` table prose alternatives",
                f"- **4. Validated Reconstruction Coverage:** `{five_tier['4_validated_reconstruction_coverage']['blocks']}` blocks (`{five_tier['4_validated_reconstruction_coverage']['clean_pass_blocks']}` clean pass, `{five_tier['4_validated_reconstruction_coverage']['uncertain_review_blocks']}` review-flagged; `{five_tier['4_validated_reconstruction_coverage']['pct_of_eligible_blocks']}%` of eligible)",
                f"- **5. Approved Replacement Coverage:** `{five_tier['5_approved_replacement_coverage']['approved_blocks']}` approved (`{five_tier['5_approved_replacement_coverage']['exported_blocks']}` exported to DOCX)",
            ]
        )
    ling_path.write_text("\n".join(ling_lines) + "\n", encoding="utf-8")

    # 2. Sentence Reconstruction Analysis
    recon_lines = [
        f"# V6 Sentence Reconstruction Analysis — `{Path(model.source_path).name}`",
        "",
        "| Block | Outcome | Sentences (B -> A, Delta) | Words (B -> A) | Length CV (B -> A) | Lengths Before -> After |",
        "| :--- | :--- | :---: | :---: | :---: | :--- |",
    ]
    for b in targets:
        sr = _find_trace_stage(b.stage_trace, "v6_sentence_reconstruction")
        if not sr:
            continue
        sb, sa, sd = sr["sentences_before"], sr["sentences_after"], sr["sentence_delta"]
        wb, wa = sr["words_before"], sr["words_after"]
        cb, ca = sr["cv_before"], sr["cv_after"]
        recon_lines.append(
            f"| `{b.block_id}` | `{b.retention_reason}` | `{sb}` -> `{sa}` (`{sd:+d}`) | "
            f"`{wb}` -> `{wa}` | `{cb:.2f}` -> `{ca:.2f}` | `{sr['lengths_before']}` -> `{sr['lengths_after']}` |"
        )
    recon_path.write_text("\n".join(recon_lines) + "\n", encoding="utf-8")

    # 3. Semantic Validation & Cross-Model Critique Report
    sem_lines = [
        f"# V6 Semantic Validation & Cross-Model Critique Report — `{Path(model.source_path).name}`",
        "",
        "| Block | Final Gate | Similarity | Rejected Cands | Cross-Model Critiques | Validation Notes |",
        "| :--- | :---: | :---: | :---: | :---: | :--- |",
    ]
    for b in targets:
        vrep = b.validation_report or {}
        gate = vrep.get("overall", "pass")
        sim = vrep.get("semantic_similarity", 1.0)
        crits = _find_trace_stage(b.stage_trace, "v6_cross_model_critiques") or []
        notes = "; ".join((vrep.get("uncertain_reasons") or [])[:2] + (b.quality_warnings or [])[:2]) or "clean"
        sem_lines.append(
            f"| `{b.block_id}` | `{gate}` | `{sim:.3f}` | `{b.rejected_candidates_count}` | `{len(crits)}` | {notes} |"
        )
    if model.document_findings:
        sem_lines.extend(["", "## Phase 12 Document-Wide Advisories"])
        for df in model.document_findings[:15]:
            sev = str(df.get("severity", "info")).upper() if isinstance(df, dict) else "INFO"
            kind = str(df.get("kind", "finding")) if isinstance(df, dict) else "finding"
            msg = str(df.get("message", df)) if isinstance(df, dict) else str(df)
            sem_lines.append(f"- **[{sev}] `{kind}`**: {msg}")
    sem_path.write_text("\n".join(sem_lines) + "\n", encoding="utf-8")

    # 4. API & Resource Usage JSON
    usage_path.write_text(json.dumps(api_usage, indent=2), encoding="utf-8")

    return {
        "linguistic_comparison_md": ling_path,
        "sentence_reconstruction_md": recon_path,
        "semantic_validation_md": sem_path,
        "api_resource_usage_json": usage_path,
    }
