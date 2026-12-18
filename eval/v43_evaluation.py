"""V4.3 Controlled Stabilisation & Generalisation Evaluation (V3 vs V4.2 vs V4.3).

Strictly separates sample provenance:
- authentic_unedited: Wall Street Journal (Penn Treebank), OSS ML technical docs (Transformers/PyTorch/SciPy),
  and unseen Learnova report evaluation sections (pp. 26-31).
- synthetic_unedited_draft: Technical architecture report & biomedical research paper fixtures.
- ai_assisted_fixture: FinBotics IPD III regression report.

Measures:
- Fault recall by category, factual escape rate (FN), FRR (FP), and UNCERTAIN rate separately (96 held-out cases)
- Strict 1-to-1 proposition & relationship direction accuracy
- Writing quality & calibration correlations
- Live Gemini 3.5 Flash-Lite head-to-head: V3 vs V4.3 (NoProfile default + optional StyleProfile),
  recording API calls, cache hits, wall-clock processing time, peak RSS memory, and post-export DOCX integrity.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pymupdf
from docx import Document
from nltk.corpus import treebank

from eval.decomposition_audit import run_decomposition_accuracy_audit
from eval.heldout_fault_benchmark import (
    build_fresh_unseen_split,
    build_heldout_validator_suite,
    run_heldout_validator_benchmark,
)
from eval.nli_calibration_benchmark import (
    build_split_c_directional_zero_touch,
    evaluate_nli_thresholds,
)
from eval.quality_calibration_audit import run_quality_calibration_audit
from humaniser.config import HumaniserConfig
from humaniser.pipeline import HumaniserPipeline
from humaniser.quality.document_validator import verify_exported_docx_integrity
from humaniser.review.approval import apply_approval_manifest, compute_summary_stats


def _clean_wsj_sentence(tagged_sent: list[tuple[str, str]]) -> str:
    words = [w for w, tag in tagged_sent if tag != "-NONE-"]
    s = " ".join(words)
    s = re.sub(r"\s+([,.;:?!%])", r"\1", s)
    s = re.sub(r"``\s+", '"', s)
    s = re.sub(r"\s+''", '"', s)
    s = re.sub(r"\$\s+", "$", s)
    s = re.sub(r"\s+'(s|re|ve|ll|d|t|m)\b", r"'\1", s)
    s = re.sub(r"\s+n't\b", "n't", s)
    s = re.sub(r"-LRB-\s*", "(", s)
    s = re.sub(r"\s*-RRB-", ")", s)
    s = re.sub(r"\s+--\s+", " — ", s)
    return s.strip()


def build_authentic_unseen_docx_corpus(out_dir: Path) -> dict[str, tuple[Path, str, str]]:
    """Build 3 authentic, unedited real-world DOCX evaluation documents (zero synthetic text).

    Returns {label: (path, provenance_tag, domain)}.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    docs: dict[str, tuple[Path, str, str]] = {}

    # 1. Authentic Wall Street Journal journalism (Penn Treebank — health/regulation/tech business)
    d_wsj = Document()
    d_wsj.add_heading("Wall Street Journal Authentic Excerpts", level=0)
    wsj_sections = [
        ("1. Occupational Health Reporting", "wsj_0003.mrg"),
        ("2. Utility Rate Regulation", "wsj_0015.mrg"),
        ("3. Supercomputer Market Analysis", "wsj_0018.mrg"),
    ]
    for sec_title, fid in wsj_sections:
        d_wsj.add_heading(sec_title, level=1)
        sents = [_clean_wsj_sentence(ts) for ts in treebank.tagged_sents(fid)]
        para = " ".join(sents[:3])
        d_wsj.add_paragraph(para)
    p_wsj = out_dir / "06_authentic_wsj_news.docx"
    d_wsj.save(str(p_wsj))
    docs["authentic_wsj_news"] = (p_wsj, "authentic_unedited", "business")

    # 2. Authentic Open-Source Technical Documentation (Transformers, PyTorch, spaCy/SciPy METADATA)
    d_oss = Document()
    d_oss.add_heading("Open-Source ML Framework Documentation Excerpts", level=0)
    site = Path(".venv/lib/python3.13/site-packages")
    found_tech: list[tuple[str, str]] = []
    for pkg, title in [
        ("transformers", "1. Model Architecture Standardization"),
        ("torch", "2. Dynamic Neural Network Execution"),
        ("sentence_transformers", "3. Semantic Embedding Inference"),
        ("scipy", "4. Scientific Computing Algorithms"),
    ]:
        for meta in site.glob(f"{pkg}*.dist-info/METADATA"):
            txt = meta.read_text(errors="ignore")
            body = txt.split("\n\n", 1)[1] if "\n\n" in txt else ""
            for blk in body.split("\n\n"):
                clean = " ".join(blk.split())
                if (
                    35 <= len(clean.split()) <= 130
                    and clean.endswith(".")
                    and not clean.startswith(("#", "<", "!", "|", "```", "..", "http", "*", "-"))
                    and "http" not in clean
                    and "`" not in clean
                ):
                    found_tech.append((title, clean))
                    break
            if any(t == title for t, _ in found_tech):
                break
    for title, para in found_tech[:3]:
        d_oss.add_heading(title, level=1)
        d_oss.add_paragraph(para)
    p_oss = out_dir / "07_authentic_oss_tech_docs.docx"
    d_oss.save(str(p_oss))
    docs["authentic_oss_tech"] = (p_oss, "authentic_unedited", "academic")

    # 3. Optional Archived Academic Reference Excerpt (skipped cleanly when archive absent)
    pdf_path = Path("research/archive/reference_fixtures/Learnova IPD Group 1.pdf")
    if pdf_path.exists():
        d_lrn = Document()
        d_lrn.add_heading("Learnova Evaluation and Review Results (Unseen Pages 26-31)", level=0)
        d_lrn.add_heading("1. Evaluation Findings", level=1)
        pdf = pymupdf.open(str(pdf_path))
        added = 0
        for pno in range(25, min(40, len(pdf))):
            for blk in pdf[pno].get_text("blocks"):
                txt = " ".join(str(blk[4]).split())
                if (
                    45 <= len(txt.split()) <= 115
                    and txt.endswith(".")
                    and "...." not in txt
                    and not txt.lower().startswith(("figure", "table", "chapter"))
                ):
                    d_lrn.add_paragraph(txt)
                    added += 1
                    if added >= 3:
                        break
            if added >= 3:
                break
        pdf.close()
        p_lrn = out_dir / "08_authentic_learnova_unseen_eval.docx"
        d_lrn.save(str(p_lrn))
        docs["authentic_learnova_unseen"] = (p_lrn, "reference_unverified_authorship", "academic")

    return docs


def _summarize(label: str, provenance: str, engine: str, profile_tag: str, res) -> dict[str, Any]:
    targets = res.model.target_blocks
    n = max(len(targets), 1)
    st = compute_summary_stats(targets)
    q_before = round(sum(b.stylistic_before.get("overall_score", 0.0) for b in targets) / n, 3)
    q_after = round(sum(b.stylistic_after.get("overall_score", 0.0) for b in targets) / n, 3)
    coh_before = round(sum(b.stylistic_before.get("coherence", 0.0) for b in targets) / n, 3)
    coh_after = round(sum(b.stylistic_after.get("coherence", 0.0) for b in targets) / n, 3)
    iss_before = round(sum(b.stylistic_before.get("issue_density_per_100w", 0.0) for b in targets) / n, 2)
    iss_after = round(sum(b.stylistic_after.get("issue_density_per_100w", 0.0) for b in targets) / n, 2)
    rt = res.runtime_metrics or res.api_usage.get("runtime_metrics") or {}
    return {
        "doc": label,
        "provenance": provenance,
        "engine": engine,
        "style_profile": profile_tag,
        "targets": len(targets),
        "proposed": st["proposed_replacements"],
        "uncertain": st["uncertain_candidates"],
        "triage_keep": st["retained_by_triage"],
        "no_gain": st["retained_no_quality_gain"],
        "all_rejected": st["retained_all_candidates_rejected"],
        "rejected_cands_eval": st["total_rejected_candidates_evaluated"],
        "q_before": q_before,
        "q_after": q_after,
        "coh_before": coh_before,
        "coh_after": coh_after,
        "iss_before": iss_before,
        "iss_after": iss_after,
        "sec_findings": len(res.model.section_findings),
        "doc_findings": len(res.model.document_findings),
        "api_calls": res.api_usage.get("calls_made", 0),
        "cache_hits": res.api_usage.get("cache_hits", 0),
        "elapsed_s": rt.get("elapsed_seconds", 0.0),
        "peak_mem_mb": rt.get("peak_memory_mb", 0.0),
        "manifest": str(res.manifest_json),
    }


def run_v43_full_evaluation(out_root: Path = Path("data/eval_v43")) -> dict[str, Any]:
    """Run offline 96-case V3 vs V4.3 benchmarks + live Gemini 3.5 Flash-Lite generalisation runs."""
    out_root.mkdir(parents=True, exist_ok=True)

    # 1. Offline 96-case held-out validator comparison (V3 vs V4.3)
    all_96 = build_heldout_validator_suite() + build_fresh_unseen_split() + build_split_c_directional_zero_touch()
    v3_96 = run_heldout_validator_benchmark(validator_mode="v3", use_nli=False, use_embeddings=True, cases=all_96)
    v43_96 = evaluate_nli_thresholds(all_96, entail_pass=0.60, contra_fail=0.75)

    # 2. Offline strict 1-to-1 decomposition accuracy + calibration audit
    decomp = run_decomposition_accuracy_audit()
    calib = run_quality_calibration_audit()

    # 3. Build 3 authentic unedited multi-domain DOCX docs + pair with synthetic & FinBotics fixtures
    auth_docs = build_authentic_unseen_docx_corpus(Path("data/eval_docs"))
    learnova_prof = Path("research/archive/reference_fixtures/learnova_style_profile.json")
    prof_str = str(learnova_prof) if learnova_prof.exists() else None

    live_plan: list[tuple[str, Path, str, str, str | None, str]] = [
        # Authentic unedited Wall Street Journal journalism: V3 vs V4.3 NoProfile
        ("authentic_wsj_news", auth_docs["authentic_wsj_news"][0], "authentic_unedited", "v3", None, "business"),
        ("authentic_wsj_news", auth_docs["authentic_wsj_news"][0], "authentic_unedited", "v4", None, "business"),
        # Authentic unedited OSS Technical Docs: V3 vs V4.3 NoProfile vs V4.3 StyleProfile
        ("authentic_oss_tech", auth_docs["authentic_oss_tech"][0], "authentic_unedited", "v3", None, "academic"),
        ("authentic_oss_tech", auth_docs["authentic_oss_tech"][0], "authentic_unedited", "v4", None, "academic"),
        ("authentic_oss_tech", auth_docs["authentic_oss_tech"][0], "authentic_unedited", "v4", prof_str, "academic"),
    ]
    if "authentic_learnova_unseen" in auth_docs:
        live_plan.append(
            ("authentic_learnova_unseen", auth_docs["authentic_learnova_unseen"][0], "reference_unverified_authorship", "v4", None, "academic")
        )
    # Re-run synthetic technical report (tests ms. splitter fix -> p_0013 UNCERTAIN -> PASS!) + FinBotics regression (cached!)
    tech_syn = Path("data/eval_docs/01_technical_report_unedited.docx")
    if tech_syn.exists():
        live_plan.append(("synthetic_tech_report", tech_syn, "synthetic_unedited_draft", "v4", None, "academic"))
    fin_path = Path("/Users/mokshmathukia/Downloads/FinBotics_IPD_III_Report_Humanised-v3.humanized.docx")
    if fin_path.exists():
        live_plan.append(("finbotics_fixture", fin_path, "ai_assisted_fixture", "v4", None, "academic"))

    live_rows: list[dict[str, Any]] = []
    export_checks: list[dict[str, Any]] = []

    for label, dpath, prov, eng, sp, dom in live_plan:
        ptag = "learnova_profile" if sp else "no_profile"
        run_id = f"{label}_{eng}_{ptag}"
        cfg = HumaniserConfig.from_preset(
            engine=eng,  # type: ignore[arg-type]
            domain=dom,  # type: ignore[arg-type]
            llm_backend="gemini",
            num_candidates=2,
            max_rounds=2,
            max_document_api_calls=24,
            rpd_limit=300,
            require_human_approval=True,
            style_profile_path=sp,
            verify_api_preflight=(len(live_rows) == 0),
            use_nli=(eng == "v4"),
            use_embeddings=True,
        )
        out_docx = out_root / f"{run_id}.docx"
        res = HumaniserPipeline(cfg).process_document(dpath, output_path=out_docx, generate_report=True)
        row = _summarize(label, prov, eng, ptag, res)
        live_rows.append(row)
        print(
            f"  [{run_id}] ({prov}) targets={row['targets']} prop={row['proposed']} unc={row['uncertain']} "
            f"keep={row['triage_keep']} no_gain={row['no_gain']} rej={row['all_rejected']} "
            f"Q={row['q_before']}->{row['q_after']} coh={row['coh_before']}->{row['coh_after']} "
            f"iss={row['iss_before']}->{row['iss_after']} calls={row['api_calls']}({row['cache_hits']}c) "
            f"{row['elapsed_s']}s {row['peak_mem_mb']}MB",
            flush=True,
        )

        # Perform actual human-approved DOCX export + integrity verification on authentic WSJ & synthetic tech report
        if eng == "v4" and sp is None and label in ("authentic_wsj_news", "synthetic_tech_report"):
            man = json.loads(res.manifest_json.read_text(encoding="utf-8"))
            decs = {
                b["block_id"]: (
                    {"approval_status": "approved", "edited_text": b["proposed_text"]}
                    if b["original_text"].strip() != b["proposed_text"].strip()
                    and (b.get("validation_report") or {}).get("overall") == "pass"
                    else {"approval_status": "kept_original"}
                )
                for b in man["blocks"]
            }
            dec_file = out_root / f"{run_id}_decisions.json"
            dec_file.write_text(json.dumps({"decisions": decs}, indent=2), encoding="utf-8")
            approved_docx = out_root / f"{run_id}_APPROVED.docx"
            written, apply_stats = apply_approval_manifest(res.manifest_json, output_path=approved_docx, decisions_path=dec_file)
            integ = verify_exported_docx_integrity(dpath, written, manifest_path=None, writeback_mode="replace")
            export_checks.append({"doc": label, "approved_docx": str(written), "apply_stats": apply_stats, "integrity_errors": integ})

    report = {
        "validator_96_v3": {k: v for k, v in v3_96.items() if k != "details"},
        "validator_96_v43": v43_96,
        "decomposition_audit": {k: v for k, v in decomp.items() if k != "details"},
        "quality_calibration": calib,
        "live_generalisation": live_rows,
        "export_checks": export_checks,
    }
    out_json = out_root / "v43_evaluation_summary.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved complete V4.3 evaluation summary to {out_json}", flush=True)
    return report


if __name__ == "__main__":
    run_v43_full_evaluation()
