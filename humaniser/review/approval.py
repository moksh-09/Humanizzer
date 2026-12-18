"""Human approval workflow, Manifest 4.0 (reconciled summary stats), and post-export integrity verification."""

from __future__ import annotations

import datetime
import difflib
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from humaniser.config import (
    ENGINE_VERSION_V3,
    ENGINE_VERSION_V4,
    ENGINE_VERSION_V6,
    PROMPT_VERSION_V3,
    PROMPT_VERSION_V4,
    PROMPT_VERSION_V6,
    HumaniserConfig,
)
from humaniser.ingest.docx_reader import read_docx
from humaniser.structure.models import DocumentBlock, DocumentModel
from humaniser.writeback.docx_writer import write_docx


def _get_git_commit() -> str:
    """Return short Git commit hash for manifest reproducibility (safe 'unknown' fallback)."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(Path(__file__).resolve().parents[2]),
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
        return out.decode("utf-8").strip() or "unknown"
    except Exception:
        return "unknown"


def _file_sha256(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file for tamper-evident provenance records."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        return ""
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_summary_stats(blocks: list[DocumentBlock]) -> dict[str, int]:
    """Compute mutually exclusive, fully reconciled dashboard statistics across target blocks (Fix 7)."""
    stats = {
        "total_target_paragraphs": len(blocks),
        "retained_by_triage": 0,
        "retained_no_quality_gain": 0,
        "retained_all_candidates_rejected": 0,
        "retained_other": 0,
        "proposed_replacements": 0,
        "uncertain_candidates": 0,
        "human_approved": 0,
        "total_rejected_candidates_evaluated": 0,
    }
    for blk in blocks:
        is_changed = bool(blk.humanised_text and blk.humanised_text.strip() != blk.text.strip())
        rej_hist = sum(
            1
            for h in blk.revision_history
            if h.get("candidate_id") != "r0_c0_original" and not h.get("factual", {}).get("passed", True)
        )
        stats["total_rejected_candidates_evaluated"] += max(blk.rejected_candidates_count, rej_hist)

        if is_changed and blk.approval_status == "needs_review":
            stats["uncertain_candidates"] += 1
        elif is_changed and blk.approval_status in ("pending", "approved"):
            stats["proposed_replacements"] += 1
            if blk.approval_status == "approved":
                stats["human_approved"] += 1
        else:
            reason = blk.retention_reason
            if reason == "triage_keep" or blk.edit_plan.get("level") == "keep":
                stats["retained_by_triage"] += 1
            elif reason == "all_candidates_rejected":
                stats["retained_all_candidates_rejected"] += 1
            elif reason == "no_quality_gain":
                stats["retained_no_quality_gain"] += 1
            else:
                stats["retained_other"] += 1
    return stats


def save_approval_manifest(
    model: DocumentModel,
    config: HumaniserConfig,
    manifest_path: str | Path,
    *,
    recommended_output_docx: str | Path,
    llm_used: str,
    quota_halted: bool = False,
    api_usage: dict[str, Any] | None = None,
) -> Path:
    """Persist complete revision history, reconciled summary stats, semantic graphs, and approval status."""
    out = Path(manifest_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    summary_stats = compute_summary_stats(model.target_blocks)

    if config.engine == "v6":
        schema_ver, eng_ver, prm_ver = "6.0", ENGINE_VERSION_V6, PROMPT_VERSION_V6
    elif config.engine == "v4":
        schema_ver, eng_ver, prm_ver = "4.0", ENGINE_VERSION_V4, PROMPT_VERSION_V4
    else:
        schema_ver, eng_ver, prm_ver = "3.0", ENGINE_VERSION_V3, PROMPT_VERSION_V3

    payload: dict[str, Any] = {
        "schema_version": schema_ver,
        "engine": config.engine,
        "engine_version": eng_ver,
        "prompt_version": prm_ver,
        "git_commit": _get_git_commit(),
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "source_path": str(Path(model.source_path).resolve()),
        "source_sha256": _file_sha256(model.source_path),
        "recommended_output_docx": str(Path(recommended_output_docx).resolve()),
        "llm_used": llm_used,
        "quota_halted": quota_halted,
        "writeback_mode": config.normalized_writeback_mode(),
        "api_usage": api_usage or {},
        "summary_stats": summary_stats,
        "document_coverage": dict(model.document_coverage),
        "table_review_findings": list(model.table_review_findings),
        "global_abbreviations": dict(model.metadata.get("abbreviations", {})),
        "config_summary": {
            "engine": config.engine,
            "engine_version": ENGINE_VERSION_V4 if config.engine == "v4" else ENGINE_VERSION_V3,
            "prompt_version": PROMPT_VERSION_V4 if config.engine == "v4" else PROMPT_VERSION_V3,
            "edit_mode": config.edit_mode,
            "domain": config.domain,
            "entity_protection_mode": config.entity_protection_mode,
            "humanise_list_items": config.humanise_list_items,
            "style_profile_path": config.style_profile_path,
            "num_candidates": config.num_candidates,
            "max_rounds": config.max_rounds,
            "max_document_api_calls": config.max_document_api_calls,
            "early_stop_on_clean_win": config.early_stop_on_clean_win,
            "min_semantic_similarity": config.min_semantic_similarity,
            "use_nli": config.use_nli,
            "enable_llm_judge": config.enable_llm_judge,
            "enable_llm_summaries": config.enable_llm_summaries,
            "enable_experimental_signals": config.enable_experimental_signals,
        },
        "full_config": config.model_dump(),
        "section_findings": list(model.section_findings),
        "document_findings": list(model.document_findings),
        "blocks": [],
    }

    for blk in model.target_blocks:
        payload["blocks"].append(
            {
                "block_id": blk.block_id,
                "block_type": blk.block_type,
                "paragraph_index": blk.paragraph_index,
                "section_title": blk.section_title,
                "has_protected_xml": blk.has_protected_xml,
                "approval_status": blk.approval_status,
                "retention_reason": blk.retention_reason,
                "rejected_candidates_count": blk.rejected_candidates_count,
                "original_text": blk.text,
                "proposed_text": blk.humanised_text or blk.text,
                "edit_plan": blk.edit_plan,
                "context_pack_hash": blk.context_pack.get("pack_hash", ""),
                "semantic_graph": blk.semantic_graph,
                "validation_report": blk.validation_report,
                "factual_validation": blk.factual_validation,
                "stylistic_before": blk.stylistic_before,
                "stylistic_after": blk.stylistic_after,
                "experimental_signals": blk.experimental_signals,
                "revision_history": blk.revision_history,
            }
        )

    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def load_approval_manifest(manifest_path: str | Path) -> dict[str, Any]:
    return json.loads(Path(manifest_path).read_text(encoding="utf-8"))


def apply_approval_manifest(
    manifest_path: str | Path,
    *,
    output_path: str | Path | None = None,
    decisions_path: str | Path | None = None,
    writeback_mode: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Apply ONLY human-approved AND factually-valid revisions (reads both Schema 3.0 & 4.0)."""
    manifest = load_approval_manifest(manifest_path)

    decisions_map: dict[str, dict[str, Any]] = {}
    if decisions_path is not None:
        dec_data = json.loads(Path(decisions_path).read_text(encoding="utf-8"))
        if isinstance(dec_data, dict):
            raw_items = dec_data.get("decisions", dec_data)
            if isinstance(raw_items, dict):
                decisions_map = raw_items

    mode = writeback_mode or manifest.get("writeback_mode", "replace")
    cfg_sum = manifest.get("config_summary", {})
    include_lists = bool(
        cfg_sum.get("humanise_list_items", False)
        or cfg_sum.get("edit_mode") == "comprehensive_paraphrase"
    )
    cfg = HumaniserConfig(
        writeback_mode=mode,
        llm_backend="none",
        verify_api_preflight=False,
        humanise_list_items=include_lists,
    )
    model = read_docx(manifest["source_path"], cfg)
    block_by_id = {b.block_id: b for b in model.blocks}

    counts: dict[str, Any] = {
        "approved_applied": 0,
        "rejected_or_pending": 0,
        "blocked_factual": 0,
        "integrity_errors": [],
    }

    for entry in manifest.get("blocks", []):
        bid = entry["block_id"]
        blk = block_by_id.get(bid)
        if blk is None:
            continue

        status = entry.get("approval_status", "pending")
        proposed = entry.get("proposed_text", blk.text)

        if bid in decisions_map:
            dec = decisions_map[bid]
            status = dec.get("approval_status", status)
            if dec.get("edited_text"):
                proposed = str(dec["edited_text"]).strip()

        factual_ok = bool(entry.get("factual_validation", {}).get("passed", False))
        vrep = entry.get("validation_report") or {}
        if vrep.get("overall") == "fail":
            factual_ok = False
        # Also block if ALL generated candidates were rejected (retention_reason == all_candidates_rejected)
        if entry.get("retention_reason") == "all_candidates_rejected" and proposed.strip() == entry.get("original_text", "").strip():
            factual_ok = False
        blk.factual_validation = entry.get("factual_validation", {})

        if status == "approved" and not factual_ok:
            blk.approval_status = "kept_original"
            blk.humanised_text = blk.text
            counts["blocked_factual"] += 1
        elif status == "approved" and factual_ok and proposed.strip() != blk.text.strip():
            blk.approval_status = "approved"
            blk.humanised_text = proposed
            counts["approved_applied"] += 1
        else:
            blk.approval_status = "rejected" if status == "rejected" else "kept_original"
            blk.humanised_text = blk.text
            counts["rejected_or_pending"] += 1

    target_out = Path(output_path) if output_path else Path(manifest["recommended_output_docx"])
    written = write_docx(model, target_out, cfg)

    from humaniser.quality.document_validator import verify_exported_docx_integrity

    integrity = verify_exported_docx_integrity(
        manifest["source_path"],
        written,
        manifest_path=manifest_path if decisions_path is None else None,
        writeback_mode=cfg.normalized_writeback_mode(),
    )
    counts["integrity_errors"] = [f["message"] for f in integrity]
    counts["exported_sha256"] = _file_sha256(written)
    counts["exported_block_ids"] = [
        b.block_id
        for b in model.target_blocks
        if b.approval_status == "approved"
        and b.humanised_text
        and b.humanised_text.strip() != b.text.strip()
    ]
    return written, counts


def export_authorship_disclosure(
    manifest_path: str | Path,
    *,
    decisions_path: str | Path | None = None,
    exported_docx: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Requirement 7: Generate transparent institutional AI-assistance disclosure & diff audit (JSON + Markdown).

    Preserves original draft hashes, AI-assisted proposals, human approval decisions, human manual overrides,
    complete document coverage breakdown, and paragraph-by-paragraph diffs without claiming detector outcomes.
    """
    m_path = Path(manifest_path)
    manifest = load_approval_manifest(m_path)

    decisions_map: dict[str, dict[str, Any]] = {}
    if decisions_path is not None and Path(decisions_path).exists():
        dec_data = json.loads(Path(decisions_path).read_text(encoding="utf-8"))
        if isinstance(dec_data, dict):
            raw_items = dec_data.get("decisions", dec_data)
            if isinstance(raw_items, dict):
                decisions_map = raw_items

    src_path = Path(manifest.get("source_path", ""))
    src_sha = manifest.get("source_sha256") or _file_sha256(src_path)
    exp_path = (
        Path(exported_docx)
        if exported_docx is not None
        else Path(manifest.get("recommended_output_docx", ""))
    )
    exp_exists = exp_path.exists() if str(exp_path) else False
    exp_sha = _file_sha256(exp_path) if exp_exists else ""

    records: list[dict[str, Any]] = []
    counts = {
        "total_eligible_blocks": 0,
        "ai_proposed_changes": 0,
        "human_approved_changes": 0,
        "human_edited_overrides": 0,
        "human_rejected_or_kept_original": 0,
        "blocked_by_factual_gate": 0,
        "words_in_approved_blocks_original": 0,
        "words_in_approved_blocks_final": 0,
    }

    for entry in manifest.get("blocks", []):
        counts["total_eligible_blocks"] += 1
        bid = entry["block_id"]
        orig = str(entry.get("original_text", "")).strip()
        ai_prop = str(entry.get("proposed_text", orig)).strip()
        status = str(entry.get("approval_status", "pending"))
        final_text = ai_prop
        human_override = False

        if bid in decisions_map:
            dec = decisions_map[bid]
            status = str(dec.get("approval_status", status))
            edited = str(dec.get("edited_text", "")).strip()
            if edited and edited != ai_prop:
                final_text = edited
                human_override = True

        factual_ok = bool(entry.get("factual_validation", {}).get("passed", False))
        vrep = entry.get("validation_report") or {}
        if vrep.get("overall") == "fail":
            factual_ok = False

        ai_changed = ai_prop != orig
        if ai_changed:
            counts["ai_proposed_changes"] += 1

        if status == "approved" and not factual_ok:
            applied_status = "blocked_by_factual_gate"
            final_text = orig
            counts["blocked_by_factual_gate"] += 1
        elif status == "approved" and final_text != orig:
            applied_status = "approved"
            counts["human_approved_changes"] += 1
            if human_override:
                counts["human_edited_overrides"] += 1
            counts["words_in_approved_blocks_original"] += len(orig.split())
            counts["words_in_approved_blocks_final"] += len(final_text.split())
        else:
            applied_status = "rejected" if status == "rejected" else "kept_original"
            final_text = orig
            counts["human_rejected_or_kept_original"] += 1

        orig_words = orig.split()
        final_words = final_text.split()
        sm = difflib.SequenceMatcher(None, orig_words, final_words)
        added_w = sum(j2 - j1 for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag in ("insert", "replace"))
        removed_w = sum(i2 - i1 for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag in ("delete", "replace"))

        records.append(
            {
                "block_id": bid,
                "block_type": entry.get("block_type", "body"),
                "section_title": entry.get("section_title", ""),
                "ai_proposed_change": ai_changed,
                "human_decision": applied_status,
                "human_edited_override": human_override,
                "factual_gate_status": vrep.get("overall") or ("pass" if factual_ok else "fail"),
                "revision_candidates_evaluated": len(entry.get("revision_history", [])),
                "words_added": added_w,
                "words_removed": removed_w,
                "original_text": orig,
                "ai_proposed_text": ai_prop,
                "final_text": final_text,
            }
        )

    cov = manifest.get("document_coverage") or {}
    cfg_sum = manifest.get("config_summary") or {}
    disclosure_statement = (
        f"AI writing assistance ({manifest.get('llm_used', 'configured LLM')}, Document Humaniser "
        f"{str(manifest.get('engine', 'v4')).upper()}) was used strictly for clarity and stylistic "
        f"editing under deterministic factual/citation/entity safeguards. "
        f"Out of {counts['total_eligible_blocks']} eligible paragraphs/items analysed, "
        f"{counts['ai_proposed_changes']} received AI revision proposals and "
        f"{counts['human_approved_changes']} were explicitly approved by the human author "
        f"({counts['human_edited_overrides']} manually edited). "
        f"The original unmodified draft (SHA-256: {src_sha[:16] or 'unavailable'}) and complete "
        f"paragraph-level revision history are preserved for institutional inspection."
    )

    payload: dict[str, Any] = {
        "disclosure_schema_version": "1.0",
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "manifest_path": str(m_path.resolve()),
        "decisions_path": str(Path(decisions_path).resolve()) if decisions_path else None,
        "original_draft": {
            "path": str(src_path),
            "sha256": src_sha,
            "preserved_unmodified": True,
        },
        "exported_document": {
            "path": str(exp_path) if str(exp_path) else None,
            "exists": exp_exists,
            "sha256": exp_sha,
        },
        "tool_configuration": {
            "engine": manifest.get("engine", "v4"),
            "engine_version": manifest.get("engine_version", ENGINE_VERSION_V4),
            "prompt_version": manifest.get("prompt_version", PROMPT_VERSION_V4),
            "edit_mode": cfg_sum.get("edit_mode", "conservative"),
            "git_commit": manifest.get("git_commit", "unknown"),
            "llm_used": manifest.get("llm_used", ""),
            "entity_protection_mode": cfg_sum.get("entity_protection_mode", ""),
            "humanise_list_items": cfg_sum.get("humanise_list_items", False),
            "style_profile_path": cfg_sum.get("style_profile_path"),
            "writeback_mode": manifest.get("writeback_mode", "replace"),
        },
        "disclosure_statement": disclosure_statement,
        "change_summary": counts,
        "document_coverage": cov,
        "table_review_advisories_count": len(manifest.get("table_review_findings", [])),
        "paragraph_audit_trail": records,
    }

    dest_dir = Path(output_dir) if output_dir else m_path.parent
    dest_dir.mkdir(parents=True, exist_ok=True)
    stem = m_path.stem.replace("_review_manifest", "")
    json_path = dest_dir / f"{stem}_authorship_disclosure.json"
    md_path = dest_dir / f"{stem}_authorship_disclosure.md"

    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Render concise human-readable Markdown disclosure & diff report
    md_lines = [
        "# AI-Assistance & Authorship Transparency Disclosure",
        "",
        f"- **Generated (UTC):** `{payload['generated_at']}`",
        f"- **Original Draft (Untouched):** `{src_path.name}` (SHA-256: `{src_sha or 'N/A'}`)",
        f"- **Exported Document:** `{exp_path.name if str(exp_path) else 'Not yet exported'}` (SHA-256: `{exp_sha or 'N/A'}`)",
        f"- **Editing Tool & Model:** Document Humaniser `{manifest.get('engine', 'v4').upper()}` via `{manifest.get('llm_used', 'N/A')}`",
        f"- **List Item Editing Enabled:** `{cfg_sum.get('humanise_list_items', False)}`",
        "",
        "## Institutional Disclosure Statement",
        "",
        f"> {disclosure_statement}",
        "",
        "## Revision & Human Approval Summary",
        "",
        "| Metric | Count |",
        "|---|---:|",
        f"| Eligible paragraphs / list items analysed | {counts['total_eligible_blocks']} |",
        f"| AI-proposed changes | {counts['ai_proposed_changes']} |",
        f"| Human-approved changes applied | {counts['human_approved_changes']} |",
        f"| Human manual text overrides | {counts['human_edited_overrides']} |",
        f"| Human-rejected or kept original | {counts['human_rejected_or_kept_original']} |",
        f"| Blocked by mandatory factual gates | {counts['blocked_by_factual_gate']} |",
        f"| Read-only table manual review advisories | {len(manifest.get('table_review_findings', []))} |",
        "",
    ]

    cov_sum = cov.get("summary") or {}
    if cov_sum:
        mod_c = cov_sum.get("content_actually_modified", {})
        short_c = cov_sum.get("content_excluded_short_content", {"blocks": 0, "words": 0, "pct_of_words": 0.0})
        fmt_c = cov_sum.get("content_excluded_unsupported_formatting", {"blocks": 0, "words": 0, "pct_of_words": 0.0})
        md_lines.extend(
            [
                "## Document Coverage Breakdown",
                "",
                "| Category | Blocks / Tables | Words | Share of Total Words |",
                "|---|---:|---:|---:|",
                f"| Content analysed | {cov_sum['content_analysed']['paragraphs']} para + {cov_sum['content_analysed']['tables']} tables | {cov_sum['content_analysed']['words']} | 100.0% |",
                f"| Eligible for editing | {cov_sum['content_eligible_for_editing']['paragraphs']} | {cov_sum['content_eligible_for_editing']['words']} | {cov_sum['content_eligible_for_editing']['pct_of_words']}% |",
                f"| Proposed modifications | {mod_c.get('proposed_paragraphs', mod_c.get('paragraphs', 0))} | {mod_c.get('proposed_words', mod_c.get('words', 0))} | {mod_c.get('pct_of_total_words', 0.0)}% |",
                f"| Human-approved modifications | {mod_c.get('human_approved_paragraphs', mod_c.get('approved_paragraphs', 0))} | {mod_c.get('human_approved_words', 0)} | — |",
                f"| Final exported modifications | {mod_c.get('final_exported_paragraphs', 0)} | {mod_c.get('final_exported_words', 0)} | {mod_c.get('pct_exported_of_total_words', 0.0)}% |",
                f"| Intentionally protected | {cov_sum['content_intentionally_protected']['paragraphs']} para + {cov_sum['content_intentionally_protected']['tables']} tables | {cov_sum['content_intentionally_protected']['words']} | {cov_sum['content_intentionally_protected']['pct_of_words']}% |",
                f"| Requiring manual review | {cov_sum['content_requiring_manual_review']['total_items']} items | {cov_sum['content_requiring_manual_review']['words']} | — |",
                f"| Excluded (short content) | {short_c['blocks']} | {short_c['words']} | {short_c['pct_of_words']}% |",
                f"| Excluded (unsupported formatting) | {fmt_c['blocks']} | {fmt_c['words']} | {fmt_c['pct_of_words']}% |",
                "",
            ]
        )

    md_lines.extend(["## Approved & Changed Paragraphs (Diff Audit)", ""])
    approved_recs = [r for r in records if r["human_decision"] == "approved"]
    if not approved_recs:
        md_lines.append("_No paragraphs have been marked as human-approved in this disclosure record yet._")
    else:
        for r in approved_recs:
            md_lines.extend(
                [
                    f"### `{r['block_id']}` ({r['block_type']}) — {r['section_title'] or 'Body'}",
                    f"- **Decision:** `{r['human_decision']}` | **Gate:** `{r['factual_gate_status']}` | **Word delta:** `+{r['words_added']} / -{r['words_removed']}` | **Human edited override:** `{r['human_edited_override']}`",
                    f"- **Original:** {r['original_text']}",
                    f"- **Final:** {r['final_text']}",
                    "",
                ]
            )

    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return json_path, md_path
