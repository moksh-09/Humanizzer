"""Human approval workflow and complete revision history manifest (Amendment 11)."""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any

from humaniser.config import HumaniserConfig
from humaniser.ingest.docx_reader import read_docx
from humaniser.structure.models import DocumentModel
from humaniser.writeback.docx_writer import write_docx


def save_approval_manifest(
    model: DocumentModel,
    config: HumaniserConfig,
    manifest_path: str | Path,
    *,
    recommended_output_docx: str | Path,
    llm_used: str,
    quota_halted: bool = False,
) -> Path:
    """Persist complete revision history, factual/stylistic scores, and approval status to JSON."""
    out = Path(manifest_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "schema_version": "3.0",
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "source_path": str(Path(model.source_path).resolve()),
        "recommended_output_docx": str(Path(recommended_output_docx).resolve()),
        "llm_used": llm_used,
        "quota_halted": quota_halted,
        "writeback_mode": config.normalized_writeback_mode(),
        "config_summary": {
            "domain": config.domain,
            "num_candidates": config.num_candidates,
            "max_rounds": config.max_rounds,
            "min_semantic_similarity": config.min_semantic_similarity,
            "enable_experimental_signals": config.enable_experimental_signals,
        },
        "blocks": [],
    }

    for blk in model.target_blocks:
        payload["blocks"].append(
            {
                "block_id": blk.block_id,
                "paragraph_index": blk.paragraph_index,
                "section_title": blk.section_title,
                "has_protected_xml": blk.has_protected_xml,
                "approval_status": blk.approval_status,
                "original_text": blk.text,
                "proposed_text": blk.humanised_text or blk.text,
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
) -> tuple[Path, dict[str, int]]:
    """Apply ONLY human-approved AND factually-valid revisions to a new DOCX copy (preserving original)."""
    manifest = load_approval_manifest(manifest_path)

    # Merge optional decisions JSON exported from the interactive HTML approval page
    decisions_map: dict[str, dict[str, Any]] = {}
    if decisions_path is not None:
        dec_data = json.loads(Path(decisions_path).read_text(encoding="utf-8"))
        if isinstance(dec_data, dict):
            raw_items = dec_data.get("decisions", dec_data)
            if isinstance(raw_items, dict):
                decisions_map = raw_items

    mode = writeback_mode or manifest.get("writeback_mode", "replace")
    cfg = HumaniserConfig(writeback_mode=mode, llm_backend="none", verify_api_preflight=False)
    model = read_docx(manifest["source_path"], cfg)
    block_by_id = {b.block_id: b for b in model.blocks}

    counts = {"approved_applied": 0, "rejected_or_pending": 0, "blocked_factual": 0}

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
        blk.factual_validation = entry.get("factual_validation", {})

        # Amendment 1 & 12: NEVER apply a factually-failed candidate into exported DOCX!
        if status == "approved" and not factual_ok:
            blk.approval_status = "kept_original"
            blk.humanised_text = blk.text
            counts["blocked_factual"] += 1
        elif status == "approved" and factual_ok:
            blk.approval_status = "approved"
            blk.humanised_text = proposed
            counts["approved_applied"] += 1
        else:
            blk.approval_status = "rejected" if status == "rejected" else "kept_original"
            blk.humanised_text = blk.text
            counts["rejected_or_pending"] += 1

    target_out = Path(output_path) if output_path else Path(manifest["recommended_output_docx"])
    written = write_docx(model, target_out, cfg)
    return written, counts
