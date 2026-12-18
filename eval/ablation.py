"""Controlled Ablation Study (Configs A, A+, B, C, D, E) and Seed Gold-Set Exporter (Phase 13)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from eval.fault_injector import run_fault_injection_benchmark
from humaniser.config import HumaniserConfig
from humaniser.ingest.docx_reader import read_docx
from humaniser.pipeline import HumaniserPipeline
from humaniser.quality.document_validator import validate_document_globally
from humaniser.quality.section_validator import validate_sections
from humaniser.semantic.context import build_context_packs
from humaniser.semantic.graph import build_semantic_graph


def export_seed_gold_set_from_manifest(
    manifest_path: str | Path,
    out_json: str | Path,
    out_csv: str | Path,
) -> dict[str, Any]:
    """Export an inspectable seed gold-set + 5-question rubric CSV from V3 FinBotics candidates.

    Provenance is explicitly recorded as 'agent_audited_v4_seed' (not human-blinded labels).
    """
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = []
    for blk in manifest.get("blocks", []):
        orig = blk["original_text"]
        for h in blk.get("revision_history", []):
            cand = h["text"]
            fv = h.get("factual", {})
            items.append(
                {
                    "block_id": blk["block_id"],
                    "section": blk.get("section_title", ""),
                    "candidate_id": h.get("candidate_id", ""),
                    "original_text": orig,
                    "candidate_text": cand,
                    "v3_factual_passed": fv.get("passed", False),
                    "v3_failures": "; ".join(fv.get("failures", [])),
                    "human_meaning_preserved": "",
                    "human_qualifier_intact": "",
                    "human_preferred": "",  # original | candidate | tie
                    "notes": "",
                }
            )

    payload = {
        "provenance": "agent_audited_v4_seed (unlabelled human fields ready for V5 manual review)",
        "source_manifest": str(manifest_path),
        "candidate_count": len(items),
        "items": items,
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    with Path(out_csv).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(items[0].keys()) if items else ["block_id"])
        writer.writeheader()
        writer.writerows(items)

    return {"count": len(items), "json": str(out_json), "csv": str(out_csv)}


def run_ablation_matrix(
    docx_path: str | Path,
    *,
    use_nli: bool = True,
    use_embeddings: bool = True,
) -> dict[str, Any]:
    """Compare A (V3 strict), A+ (V3 + category_aware), B (+ decomposition), C (+ prop NLI), D (+ section), E (+ doc).

    Runs deterministically (0 external API calls for validator/structural comparison) and reports
    exact measured counts with zero unverified claims.
    """
    # 1. Validator ablation on the fault-injection suite: A (strict V3) vs A+ (category_aware V3) vs C (V4 prop+NLI)
    bench_A = run_fault_injection_benchmark(
        validator_mode="v3", use_nli=False, use_embeddings=use_embeddings, entity_mode="strict"
    )
    bench_A_plus = run_fault_injection_benchmark(
        validator_mode="v3", use_nli=False, use_embeddings=use_embeddings, entity_mode="category_aware"
    )
    bench_C = run_fault_injection_benchmark(
        validator_mode="v4", use_nli=use_nli, use_embeddings=use_embeddings, entity_mode="category_aware"
    )

    # 2. Structural & triage ablation on the target DOCX (offline deterministic measurement)
    cfg_v4 = HumaniserConfig(
        engine="v4",
        llm_backend="none",
        verify_api_preflight=False,
        use_nli=use_nli,
        use_embeddings=use_embeddings,
        require_human_approval=True,
    )
    model = read_docx(docx_path, cfg_v4)
    packs = build_context_packs(model, cfg_v4)

    # B: semantic decomposition coverage & confidence
    graphs = [
        build_semantic_graph(b.text, section_title=b.section_title, config=cfg_v4)
        for b in model.target_blocks
    ]
    total_props = sum(len(g.propositions) for g in graphs)
    total_rels = sum(len(g.relations) for g in graphs)
    low_conf_blocks = sum(1 for g in graphs if g.extraction_confidence < 0.60)

    # D & E: section & document validators + triage keep rate
    res_e = HumaniserPipeline(cfg_v4).process_document(
        docx_path,
        output_path=Path(docx_path).with_name("_tmp_ablation_out.docx"),
        generate_report=False,
    )
    triage_counts: dict[str, int] = {}
    for b in res_e.model.target_blocks:
        lvl = b.edit_plan.get("level", "unknown")
        triage_counts[lvl] = triage_counts.get(lvl, 0) + 1

    # Clean up temporary manifest created by dry run
    try:
        res_e.manifest_json.unlink(missing_ok=True)
    except Exception:
        pass

    return {
        "document": str(docx_path),
        "target_paragraphs": len(model.target_blocks),
        "configs": {
            "A_v3_strict": {
                "fault_recall": bench_A["fault_recall"],
                "false_rejection_rate": bench_A["false_rejection_rate"],
            },
            "A_plus_v3_category_aware": {
                "fault_recall": bench_A_plus["fault_recall"],
                "false_rejection_rate": bench_A_plus["false_rejection_rate"],
            },
            "B_semantic_decomposition": {
                "propositions_extracted": total_props,
                "relations_extracted": total_rels,
                "low_confidence_paragraphs": low_conf_blocks,
                "low_confidence_rate": round(low_conf_blocks / max(len(graphs), 1), 3),
            },
            "C_proposition_nli_validation": {
                "fault_recall": bench_C["fault_recall"],
                "false_rejection_rate": bench_C["false_rejection_rate"],
                "valid_uncertain_flags": bench_C["valid_uncertain"],
                "per_category": bench_C["per_category"],
            },
            "D_section_context_and_validator": {
                "context_packs_built": len(packs),
                "section_findings": len(validate_sections(model, cfg_v4)),
                "triage_breakdown": triage_counts,
            },
            "E_document_validator": {
                "document_findings": len(validate_document_globally(model, cfg_v4)),
            },
        },
        "note": (
            "Validator recall and false-rejection metrics are measured on the 18-case fault-injection suite; "
            "live LLM generation ablations across multiple unseen documents require labelled human evaluation."
        ),
    }


if __name__ == "__main__":
    import sys

    target = sys.argv[1] if len(sys.argv) > 1 else "data/samples/sample_engineering_report.docx"
    print(json.dumps(run_ablation_matrix(target, use_nli=True, use_embeddings=True), indent=2))
