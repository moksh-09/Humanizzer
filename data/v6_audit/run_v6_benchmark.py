"""Phase 13 & Phase 9 — V6 Multi-Source Comparative Benchmark (4 Arms + Unseen + FinBotics Regression + Blind UI + DOCX Export).

Compares:
  Arm 1: V5.1 baseline (`engine="v4"`, conservative, Gemini-only)
  Arm 2: V6 structural editing (`engine="v6"`, structural, Gemini-only, 2 approaches, 0 critique)
  Arm 3: V6 collaborative Gemini + Groq (`engine="v6"`, structural, hybrid, 2 approaches + cross-model critique + targeted revision)
  Arm 4: V6 local Apple M4 Ollama `gemma3:4b` (`engine="v6"`, structural, 0 cloud calls)

Strictly separates unseen multi-provenance passages (`U6-01..U6-06`) from the `FinBotics` regression
fixture (`FB-p0081`, `FB-p0106`, `FB-p0121`), enforces `$0.00` free-tier caps, verifies 0 overlap vs
all 4 prior project datasets, runs real DOCX + Phase 14 companion report export, and writes a
zero-leak blind human evaluation HTML UI (`blind_eval_v6.html`).
"""

from __future__ import annotations

import datetime
import hashlib
import html as html_lib
import json
import os
import random
import re
import resource
import sys
import time
import tracemalloc
from collections import Counter
from pathlib import Path
from typing import Any

import docx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from humaniser.config import HumaniserConfig
from humaniser.engine.collaborative_v6 import edit_paragraph_v6
from humaniser.engine.editor_v4 import edit_paragraph_v4
from humaniser.linguistic.multilevel import analyze_document_l6, analyze_paragraph_multilevel
from humaniser.llm.provider import (
    DiskResponseCache,
    GeminiProvider,
    GroqProvider,
    OllamaProvider,
    QuotaTracker,
    _load_dotenv_if_present,
)
from humaniser.mlx_recipe import export_verified_human_sft_jsonl
from humaniser.pipeline import HumaniserPipeline
from humaniser.review.approval import apply_approval_manifest
from humaniser.structure.models import ContextPack
from humaniser.style.profile import StyleProfile

AUDIT_DIR = ROOT / "data" / "v6_audit"
CACHE_DIR = AUDIT_DIR / ".v6_bench_cache"
DOCX_VERIFY_DIR = AUDIT_DIR / ".v6_docx_verify"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
DOCX_VERIFY_DIR.mkdir(parents=True, exist_ok=True)

PRIOR_DATASETS = [
    ROOT / "data/release_v432/human_eval/annotation_dataset.json",
    ROOT / "data/release_v432/final_eval_sample_20.json",
    ROOT / "data/v5_audit/v5_benchmark_dataset.json",
    ROOT / "data/v51_audit/v51_heldout_dataset.json",
]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip().lower()


def _sha(s: str) -> str:
    return hashlib.sha256(_norm(s).encode("utf-8")).hexdigest()[:16]


def _collect_prior_hashes() -> set[str]:
    hashes: set[str] = set()
    for p in PRIOR_DATASETS:
        if not p.exists():
            continue
        raw = json.loads(p.read_text(encoding="utf-8"))
        items = raw.get("items") or raw.get("pairs") or (raw if isinstance(raw, list) else [])
        for it in items:
            for k in ("original_text", "original", "source_text", "text"):
                if isinstance(it, dict) and it.get(k):
                    hashes.add(_sha(str(it[k])))
    return hashes


def _pick_unseen_para(doc_path: Path, prior_hashes: set[str], *, min_words: int = 40, max_words: int = 160, skip_n: int = 0) -> tuple[str, str]:
    d = docx.Document(doc_path)
    sec = "Body"
    found = 0
    for idx, p in enumerate(d.paragraphs):
        txt = re.sub(r"\s+", " ", p.text).strip()
        if not txt:
            continue
        style = (p.style.name if p.style else "").lower()
        if "heading" in style or (len(txt.split()) <= 10 and re.match(r"^\d+(\.\d+)*\s+[A-Z]", txt)):
            sec = txt
            continue
        wc = len(txt.split())
        if min_words <= wc <= max_words and _sha(txt) not in prior_hashes:
            if found == skip_n:
                return sec, txt
            found += 1
    raise RuntimeError(f"Could not find unseen paragraph in {doc_path} (skip_n={skip_n})")


def _build_v6_dataset(gemini_llm: GeminiProvider) -> list[dict[str, Any]]:
    prior_hashes = _collect_prior_hashes()
    doc_dir = ROOT / "data/release_v432/final_eval_docs"

    sec_nasa, txt_nasa = _pick_unseen_para(doc_dir / "doc2_nasa_human_sec10.docx", prior_hashes, min_words=45, max_words=110, skip_n=1)
    prior_hashes.add(_sha(txt_nasa))
    sec_spr, txt_spr = _pick_unseen_para(doc_dir / "doc1_springer_human_excerpt.docx", prior_hashes, min_words=55, max_words=140, skip_n=0)
    prior_hashes.add(_sha(txt_spr))
    sec_gpt1, txt_gpt1 = _pick_unseen_para(doc_dir / "doc4_technical_ai_chatgpt.docx", prior_hashes, min_words=45, max_words=120, skip_n=0)
    prior_hashes.add(_sha(txt_gpt1))
    sec_gpt2, txt_gpt2 = _pick_unseen_para(doc_dir / "doc4_technical_ai_chatgpt.docx", prior_hashes, min_words=45, max_words=120, skip_n=1)
    prior_hashes.add(_sha(txt_gpt2))
    sec_mit, txt_mit = _pick_unseen_para(doc_dir / "doc5_mit_mixed_authorship.docx", prior_hashes, min_words=45, max_words=120, skip_n=2)
    prior_hashes.add(_sha(txt_mit))

    # Generate 1 fresh Gemini-authored technical paragraph (genuine live Gemini provenance!)
    gem_raw = gemini_llm.generate(
        "You are a technical author writing a 90-word engineering report paragraph on Raft log replication and leader election.",
        "Write one cohesive technical paragraph (about 85-100 words, 4-5 sentences) explaining how Raft maintains replicated logs across 5 nodes, handles leader failure within a 300 ms election timeout, and preserves safety during network partitions. Output only the paragraph.",
        temperature=0.5,
        max_tokens=300,
        cache_salt="v6_eval_source_gemini_raft_v1",
    )
    txt_gem = re.sub(r"\s+", " ", (gem_raw or "").strip())
    if not txt_gem:
        raise RuntimeError("Failed to generate live Gemini source paragraph for U6-06.")

    # Load exact FinBotics regression passages (strictly separate split!)
    fb_manifest = json.loads(Path("/Users/mokshmathukia/Downloads/FinBotics_V51_review_manifest.json").read_text(encoding="utf-8"))
    fb_by_id = {b["block_id"]: b for b in fb_manifest["blocks"]}

    items = [
        {
            "item_id": "U6-01",
            "split": "unseen",
            "provenance": "verified_human_historical_nasa",
            "role": "clean_control",
            "section_title": sec_nasa,
            "original_text": txt_nasa,
            "sha256": _sha(txt_nasa),
        },
        {
            "item_id": "U6-02",
            "split": "unseen",
            "provenance": "verified_human_academic_springer",
            "role": "academic_technical",
            "section_title": sec_spr,
            "original_text": txt_spr,
            "sha256": _sha(txt_spr),
        },
        {
            "item_id": "U6-03",
            "split": "unseen",
            "provenance": "ai_generated_chatgpt_2026_12_17",
            "role": "chatgpt_technical_prose",
            "section_title": sec_gpt1,
            "original_text": txt_gpt1,
            "sha256": _sha(txt_gpt1),
        },
        {
            "item_id": "U6-04",
            "split": "unseen",
            "provenance": "ai_generated_chatgpt_2026_12_17",
            "role": "chatgpt_technical_prose",
            "section_title": sec_gpt2,
            "original_text": txt_gpt2,
            "sha256": _sha(txt_gpt2),
        },
        {
            "item_id": "U6-05",
            "split": "unseen",
            "provenance": "transparent_ai_assisted_mit",
            "role": "mixed_ai_assisted",
            "section_title": sec_mit,
            "original_text": txt_mit,
            "sha256": _sha(txt_mit),
        },
        {
            "item_id": "U6-06",
            "split": "unseen",
            "provenance": "ai_generated_gemini_35_flash_lite_live",
            "role": "gemini_technical_prose",
            "section_title": "3. Consensus & Replication",
            "original_text": txt_gem,
            "sha256": _sha(txt_gem),
        },
        # FinBotics regression fixture (reported separately!)
        {
            "item_id": "FB-p0081",
            "split": "finbotics_regression",
            "provenance": "finbotics_regression_fixture",
            "role": "mismatched_connective_although_also",
            "section_title": fb_by_id["p_0081"]["section_title"],
            "original_text": fb_by_id["p_0081"]["original_text"],
            "sha256": _sha(fb_by_id["p_0081"]["original_text"]),
        },
        {
            "item_id": "FB-p0106",
            "split": "finbotics_regression",
            "provenance": "finbotics_regression_fixture",
            "role": "overloaded_clause_and_followed_by_seq",
            "section_title": fb_by_id["p_0106"]["section_title"],
            "original_text": fb_by_id["p_0106"]["original_text"],
            "sha256": _sha(fb_by_id["p_0106"]["original_text"]),
        },
        {
            "item_id": "FB-p0121",
            "split": "finbotics_regression",
            "provenance": "finbotics_regression_fixture",
            "role": "spurious_so_and_coord_future_plan",
            "section_title": fb_by_id["p_0121"]["section_title"],
            "original_text": fb_by_id["p_0121"]["original_text"],
            "sha256": _sha(fb_by_id["p_0121"]["original_text"]),
        },
    ]

    ds_payload = {
        "schema_version": "v6_eval_dataset_v1",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "claude_availability_note": (
            "No authentic Claude-authored DOCX or ANTHROPIC_API_KEY was present locally; "
            "Claude prose was NOT fabricated or mislabeled. Dataset covers Verified Human (NASA, Springer), "
            "ChatGPT (Dec-2026), Live Gemini (3.5 Flash-Lite), Transparent AI-Assisted (MIT), and separate FinBotics regression."
        ),
        "overlap_verified_zero_for_unseen_vs": [str(p.relative_to(ROOT)) for p in PRIOR_DATASETS],
        "items": items,
    }
    (AUDIT_DIR / "v6_eval_dataset.json").write_text(json.dumps(ds_payload, indent=2), encoding="utf-8")
    return items


def _find_stage(trace: list[dict], name: str) -> Any:
    for s in trace or []:
        if s.get("stage") == name:
            return s.get("data")
    return None


def _run_arm(
    arm_id: str,
    label: str,
    items: list[dict[str, Any]],
    cfg: HumaniserConfig,
    llm: Any,
    secondary_llm: Any = None,
) -> dict[str, Any]:
    print(f"Running {arm_id} ({label})...", flush=True)
    prof = StyleProfile()
    doc_prof = analyze_document_l6([(it["item_id"], it["section_title"], it["original_text"]) for it in items])

    t0 = time.perf_counter()
    if not tracemalloc.is_tracing():
        tracemalloc.start()
    else:
        tracemalloc.reset_peak()

    start_calls_p = llm.quota.calls_made_session if llm.quota else 0
    start_hits_p = llm.quota.cache_hits_session if llm.quota else 0
    start_calls_s = secondary_llm.quota.calls_made_session if (secondary_llm and secondary_llm.quota) else 0
    start_hits_s = secondary_llm.quota.cache_hits_session if (secondary_llm and secondary_llm.quota) else 0

    results: list[dict[str, Any]] = []
    doc_opener_counts: Counter[str] = Counter()

    for idx, it in enumerate(items):
        orig = it["original_text"]
        sec = it["section_title"]
        pack = ContextPack(
            block_id=it["item_id"],
            section_title=sec,
            section_purpose="Technical academic exposition.",
            doc_summary="Multi-provenance technical evaluation passage.",
            pack_hash=it["sha256"],
        )
        orig_ana = analyze_paragraph_multilevel(orig, section_title=sec, config=cfg, doc_profile=doc_prof)

        if cfg.engine == "v6":
            res = edit_paragraph_v6(
                orig,
                context_pack=pack,
                config=cfg,
                llm=llm,
                profile=prof,
                recent_families=[],
                doc_opener_counts=doc_opener_counts,
                remaining_call_budget=10,
                secondary_llm=secondary_llm,
                doc_profile=doc_prof,
            )
        else:
            res = edit_paragraph_v4(
                orig,
                context_pack=pack,
                config=cfg,
                llm=llm,
                profile=prof,
                recent_families=[],
                doc_opener_counts=doc_opener_counts,
                remaining_call_budget=4,
                seed=42 + idx * 17,
                secondary_llm=secondary_llm,
            )

        fin_ana = analyze_paragraph_multilevel(
            res.final_text, section_title=sec, config=cfg, doc_profile=doc_prof, original_text=orig
        )
        changed = res.final_text.strip() != orig.strip()
        crits = _find_stage(res.trace, "v6_cross_model_critiques") or []
        results.append(
            {
                "item_id": it["item_id"],
                "split": it["split"],
                "provenance": it["provenance"],
                "role": it["role"],
                "original_text": orig,
                "final_text": res.final_text,
                "changed": changed,
                "retention_reason": res.retention_reason,
                "validation_overall": res.validation_report.overall,
                "factual_passed": res.factual.passed,
                "factual_failures": list(res.factual.failures),
                "rejected_candidates": res.rejected_candidates_count,
                "numbers_lost": len(res.factual.missing_numbers),
                "citations_lost": len(res.factual.missing_citations),
                "orig_Q": res.stylistic_before.overall_score,
                "final_Q": res.stylistic_after.overall_score,
                "defects_before": orig_ana.plan.defect_count,
                "defects_after": fin_ana.plan.defect_count,
                "struct_defects_before": orig_ana.plan.structural_defect_count,
                "struct_defects_after": fin_ana.plan.structural_defect_count,
                "sentences_before": orig_ana.sentence_count,
                "sentences_after": fin_ana.sentence_count,
                "cv_before": round(orig_ana.length_cv, 3),
                "cv_after": round(fin_ana.length_cv, 3),
                "predictability_info_before": round(orig_ana.diagnostic_predictability or 0.0, 3),
                "predictability_info_after": round(fin_ana.diagnostic_predictability or 0.0, 3),
                "cross_critiques_count": len(crits),
                "cross_critiques": crits,
                "api_calls_used": res.api_calls_used,
            }
        )

    elapsed = round(time.perf_counter() - t0, 2)
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_mb = round(ru / (1024 * 1024) if sys.platform == "darwin" else ru / 1024, 1)
    _, peak_tm = tracemalloc.get_traced_memory()
    peak_tm_mb = round(peak_tm / (1024 * 1024), 2)

    live_calls = (
        ((llm.quota.calls_made_session if llm.quota else 0) - start_calls_p)
        + ((secondary_llm.quota.calls_made_session if (secondary_llm and secondary_llm.quota) else 0) - start_calls_s)
    )
    cache_hits = (
        ((llm.quota.cache_hits_session if llm.quota else 0) - start_hits_p)
        + ((secondary_llm.quota.cache_hits_session if (secondary_llm and secondary_llm.quota) else 0) - start_hits_s)
    )

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "count": len(sub),
            "proposed": sum(1 for x in sub if x["changed"]),
            "clean_pass_proposed": sum(1 for x in sub if x["changed"] and x["validation_overall"] == "pass"),
            "controls_edited": sum(1 for x in sub if x["role"] == "clean_control" and x["changed"]),
            "controls_total": sum(1 for x in sub if x["role"] == "clean_control"),
            "defects_before_total": sum(x["defects_before"] for x in sub),
            "defects_after_total": sum(x["defects_after"] for x in sub),
            "struct_defects_before_total": sum(x["struct_defects_before"] for x in sub),
            "struct_defects_after_total": sum(x["struct_defects_after"] for x in sub),
            "sentence_count_changes": sum(1 for x in sub if x["sentences_before"] != x["sentences_after"]),
            "factual_fails_selected": sum(1 for x in sub if not x["factual_passed"]),
            "rejected_candidates_blocked": sum(x["rejected_candidates"] for x in sub),
            "numbers_lost": sum(x["numbers_lost"] for x in sub),
            "citations_lost": sum(x["citations_lost"] for x in sub),
            "cross_critiques_total": sum(x["cross_critiques_count"] for x in sub),
        }

    unseen_sub = [x for x in results if x["split"] == "unseen"]
    fb_sub = [x for x in results if x["split"] == "finbotics_regression"]

    summary = {
        "unseen": _agg(unseen_sub),
        "finbotics_regression": _agg(fb_sub),
        "all": _agg(results),
        "live_calls": live_calls,
        "cache_hits": cache_hits,
        "elapsed_seconds": elapsed,
        "peak_rss_mb": peak_rss_mb,
        "peak_tracemalloc_mb": peak_tm_mb,
    }
    print(f"  -> {arm_id}: unseen_proposed={summary['unseen']['proposed']}/{summary['unseen']['count']} "
          f"fb_proposed={summary['finbotics_regression']['proposed']}/{summary['finbotics_regression']['count']} "
          f"defects={summary['all']['defects_before_total']}->{summary['all']['defects_after_total']} "
          f"calls={live_calls} cache={cache_hits} time={elapsed}s", flush=True)
    return {"arm_id": arm_id, "label": label, "summary": summary, "items": results}


def _verify_v6_docx_export(items: list[dict[str, Any]], hybrid_arm: dict[str, Any]) -> dict[str, Any]:
    src = DOCX_VERIFY_DIR / "v6_bundle_source.docx"
    d = docx.Document()
    d.add_heading("1. Unseen Technical Evaluation Bundle", level=1)
    for it in items[:4]:
        d.add_paragraph(it["original_text"])
    tbl = d.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Metric"
    tbl.cell(0, 1).text = "Threshold"
    tbl.cell(1, 0).text = "Election Timeout"
    tbl.cell(1, 1).text = "300 ms"
    d.save(src)

    # Create a manifest via offline V6 mock applying Arm 3's exact validated outputs so we exercise real pipeline + companion reports + DOCX writeback!
    arm_map = {x["item_id"]: x for x in hybrid_arm["items"]}
    cfg = HumaniserConfig(
        engine="v6",
        edit_mode="structural",
        llm_backend="none",
        use_nli=False,
        use_embeddings=False,
        verify_api_preflight=False,
        require_human_approval=True,
    )
    res = HumaniserPipeline(cfg).process_document(src, output_path=DOCX_VERIFY_DIR / "v6_bundle_out.docx")
    man = json.loads(res.manifest_json.read_text(encoding="utf-8"))

    # Inject Arm 3's real validated outputs into the manifest & approve changed blocks to verify DOCX write-back!
    decisions: dict[str, Any] = {}
    for idx, blk in enumerate(man["blocks"][:4]):
        src_it = arm_map[items[idx]["item_id"]]
        if src_it["changed"] and src_it["factual_passed"]:
            blk["proposed_text"] = src_it["final_text"]
            blk["factual_validation"] = {"passed": True, "status": "pass", "failures": []}
            blk["validation_report"] = {"overall": src_it["validation_overall"]}
            blk["retention_reason"] = "proposed"
            decisions[blk["block_id"]] = {"approval_status": "approved"}
    res.manifest_json.write_text(json.dumps(man, indent=2), encoding="utf-8")
    dec_path = DOCX_VERIFY_DIR / "v6_decisions.json"
    dec_path.write_text(json.dumps({"decisions": decisions}, indent=2), encoding="utf-8")

    final_docx, stats = apply_approval_manifest(
        res.manifest_json, output_path=DOCX_VERIFY_DIR / "v6_bundle_final.docx", decisions_path=dec_path
    )
    out_doc = docx.Document(final_docx)
    return {
        "exported_docx": str(final_docx.relative_to(ROOT)),
        "approved_applied": stats["approved_applied"],
        "blocked_factual": stats["blocked_factual"],
        "integrity_errors": stats["integrity_errors"],
        "tables_preserved": len(out_doc.tables),
        "table_cell_check": out_doc.tables[0].cell(1, 1).text if out_doc.tables else "",
        "companion_reports_generated": sorted(res.v6_companion_reports.keys()),
    }


def _render_v6_blind_html(items: list[dict[str, Any]], arms: list[dict[str, Any]]) -> None:
    rng = random.Random(20261218)
    arm_by_id = {a["arm_id"]: {x["item_id"]: x for x in a["items"]} for a in arms}
    key_map: list[dict[str, Any]] = []
    cards: list[str] = []

    for it in items:
        iid = it["item_id"]
        orig = it["original_text"]
        # Collect unique non-identical candidate texts across arms without exposing arm/provider names!
        options: list[tuple[str, str]] = [("original", orig)]
        seen_t = {_norm(orig)}
        for aid in ("arm1_v51_baseline_gemini", "arm2_v6_structural_gemini", "arm3_v6_collaborative_hybrid", "arm4_v6_local_ollama"):
            cand = arm_by_id[aid][iid]["final_text"]
            if _norm(cand) not in seen_t:
                seen_t.add(_norm(cand))
                options.append((aid, cand))
        rng.shuffle(options)
        labels = ["Option A", "Option B", "Option C", "Option D", "Option E"][: len(options)]
        mapping = {labels[i]: options[i][0] for i in range(len(options))}
        key_map.append({"item_id": iid, "split": it["split"], "mapping": mapping})

        opt_html = "".join(
            f"<div class='opt'><h4>{labels[i]}</h4><p>{html_lib.escape(options[i][1])}</p></div>"
            for i in range(len(options))
        )
        radio_html = "".join(
            f"<label><input type='radio' name='pref_{iid}' value='{labels[i]}'> {labels[i]}</label> "
            for i in range(len(options))
        ) + f"<label><input type='radio' name='pref_{iid}' value='Equal'> Equal</label> <label><input type='radio' name='pref_{iid}' value='Unable'> Unable to Judge</label>"
        cards.append(
            f"<section class='card'><h3>Passage {html_lib.escape(iid)} — {html_lib.escape(it['section_title'])}</h3>"
            f"<div class='grid'>{opt_html}</div>"
            f"<div class='vote'><strong>Best Editorial Quality &amp; Factual Preservation:</strong> {radio_html}<br>"
            f"<input type='text' id='note_{iid}' placeholder='Optional reviewer comment...' style='width:95%;margin-top:6px'></div></section>"
        )

    doc_html = (
        "<!doctype html><html><head><meta charset='utf-8'><title>Blind Editorial Evaluation — V6</title>"
        "<style>body{font-family:system-ui,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;background:#f8fafc;color:#0f172a}"
        ".card{background:#fff;border:1px solid #cbd5e1;border-radius:10px;padding:18px;margin-bottom:18px}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px}"
        ".opt{background:#f1f5f9;padding:12px;border-radius:8px;border:1px solid #e2e8f0}.vote{margin-top:12px;padding-top:10px;border-top:1px solid #e2e8f0}"
        "button{background:#0f172a;color:#fff;border:none;padding:10px 18px;border-radius:8px;cursor:pointer;font-size:15px}</style></head>"
        "<body><h1>Blind Editorial Quality Evaluation</h1>"
        "<p>Compare the randomized options below strictly on factual accuracy, clarity, grammar, coherence, and natural flow. "
        "All source and system identifiers are hidden.</p>"
        + "".join(cards)
        + "<button onclick='exportJSON()'>Export Human Annotations JSON</button>"
        "<script>function exportJSON(){const out={exported_utc:new Date().toISOString(),annotations:[]};"
        "document.querySelectorAll('.card').forEach(c=>{const id=c.querySelector('h3').textContent.split(' ')[1];"
        "const sel=c.querySelector('input[type=radio]:checked');const note=document.getElementById('note_'+id).value;"
        "out.annotations.push({item_id:id,preferred:sel?sel.value:null,comment:note});});"
        "const b=new Blob([JSON.stringify(out,null,2)],{type:'application/json'});const a=document.createElement('a');"
        "a.href=URL.createObjectURL(b);a.download='v6_human_annotations.json';a.click();}</script></body></html>"
    )
    (AUDIT_DIR / "blind_eval_v6.html").write_text(doc_html, encoding="utf-8")
    (AUDIT_DIR / "blind_eval_v6_key.json").write_text(
        json.dumps({"created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "items": key_map}, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    _load_dotenv_if_present()
    cache = DiskResponseCache(CACHE_DIR, enabled=True)
    gem_quota = QuotaTracker(CACHE_DIR, rpm_limit=10, rpd_limit=190, provider_key="v6_bench_gemini")
    groq_quota = QuotaTracker(CACHE_DIR, rpm_limit=4, rpd_limit=90, provider_key="v6_bench_groq")
    ollama_quota = QuotaTracker(CACHE_DIR, rpm_limit=60, rpd_limit=500, provider_key="v6_bench_ollama")

    gem = GeminiProvider(
        model="gemini-3.5-flash-lite",
        api_key=os.environ.get("GEMINI_API_KEY", ""),
        cache=cache,
        quota=gem_quota,
        max_backoff_retries=2,
    )
    groq = GroqProvider(
        model="openai/gpt-oss-120b",
        api_key=os.environ.get("GROQ_API_KEY", ""),
        cache=cache,
        quota=groq_quota,
        max_backoff_retries=2,
    )
    ollama = OllamaProvider(
        model="gemma3:4b",
        base_url="http://localhost:11434",
        cache=cache,
    )
    ollama.quota = ollama_quota

    items = _build_v6_dataset(gem)

    # Arm 1: V5.1 baseline (engine="v4", conservative, Gemini-only)
    cfg1 = HumaniserConfig(
        engine="v4", edit_mode="conservative", llm_backend="gemini",
        num_candidates=2, max_rounds=1, use_nli=True, use_embeddings=True, verify_api_preflight=False,
    )
    arm1 = _run_arm("arm1_v51_baseline_gemini", "V5.1 Baseline (v4 conservative, Gemini)", items, cfg1, gem)

    # Arm 2: V6 Structural Editing (Gemini-only, 2 approaches, 0 cross-critique)
    cfg2 = HumaniserConfig(
        engine="v6", edit_mode="structural", llm_backend="gemini",
        num_candidates=2, max_rounds=1, v6_critique_rounds=0, use_nli=True, use_embeddings=True, verify_api_preflight=False,
    )
    arm2 = _run_arm("arm2_v6_structural_gemini", "V6 Structural (Gemini-only, 2 approaches)", items, cfg2, gem)

    # Arm 3: V6 Collaborative Gemini + Groq (2 approaches + 1 cross-model critique round + 1 critique-driven revision)
    cfg3 = HumaniserConfig(
        engine="v6", edit_mode="structural", llm_backend="hybrid",
        num_candidates=2, max_rounds=1, v6_critique_rounds=1, use_nli=True, use_embeddings=True, verify_api_preflight=False,
    )
    arm3 = _run_arm("arm3_v6_collaborative_hybrid", "V6 Collaborative (Gemini+Groq + Cross-Critique)", items, cfg3, gem, secondary_llm=groq)

    # Arm 4: Phase 9 Local Apple M4 Ollama gemma3:4b (0 cloud API calls, 0 GB extra disk)
    cfg4 = HumaniserConfig(
        engine="v6", edit_mode="structural", llm_backend="ollama", ollama_model="gemma3:4b",
        num_candidates=2, max_rounds=0, v6_critique_rounds=0, use_nli=True, use_embeddings=True, verify_api_preflight=False,
    )
    arm4 = _run_arm("arm4_v6_local_ollama", "V6 Local Apple M4 (Ollama gemma3:4b, 0 cloud calls)", items, cfg4, ollama)

    arms = [arm1, arm2, arm3, arm4]
    docx_ver = _verify_v6_docx_export(items, arm3)
    _render_v6_blind_html(items, arms)

    # Phase 9 MLX QLoRA verified human data audit export (reusing existing project owner blind annotations — factually passing human-preferred pairs ONLY)
    owner_ann = json.loads((ROOT / "data/release_v432/human_eval/blind_eval_owner.json").read_text(encoding="utf-8"))
    owner_ds = json.loads((ROOT / "data/release_v432/human_eval/annotation_dataset.json").read_text(encoding="utf-8"))
    owner_key = json.loads((ROOT / "data/release_v432/human_eval/blinding_key.json").read_text(encoding="utf-8"))
    ds_map = {p["pair_id"]: p for p in owner_ds.get("items", owner_ds.get("pairs", []))}
    key_map = owner_key.get("keys", {})
    ann_records = owner_ann.get("annotations", {})
    if isinstance(ann_records, dict):
        ann_iter = ann_records.values()
    else:
        ann_iter = ann_records
    verified_pairs: list[dict[str, str]] = []
    for rec in ann_iter:
        pid = rec.get("pair_id")
        pref = rec.get("overall_preference")
        if pid in ds_map and pid in key_map and pref in ("A", "B"):
            pair_obj = ds_map[pid]
            k_obj = key_map[pid]
            # Only export factually-valid human-preferred candidate revisions (never factually failing pairs!)
            if k_obj.get("candidate_position") == pref and k_obj.get("validation_gate") != "fail":
                txt_a = pair_obj.get("text_a") or pair_obj.get("option_a") or ""
                txt_b = pair_obj.get("text_b") or pair_obj.get("option_b") or ""
                orig_txt = txt_a if k_obj.get("original_position") == "A" else txt_b
                cand_txt = txt_a if pref == "A" else txt_b
                verified_pairs.append({"source": orig_txt, "target": cand_txt, "provenance": f"v432_owner_human_{pid}"})
    mlx_sft_check = export_verified_human_sft_jsonl(verified_pairs, ROOT / "data/v6_research/mlx_sft_preview")

    # Read cumulative live calls from quota_state files so cache-replayed runs retain exact live call accounting!
    gem_qstate = json.loads((CACHE_DIR / "quota_state_v6_bench_gemini.json").read_text(encoding="utf-8")) if (CACHE_DIR / "quota_state_v6_bench_gemini.json").exists() else {}
    groq_qstate = json.loads((CACHE_DIR / "quota_state_v6_bench_groq.json").read_text(encoding="utf-8")) if (CACHE_DIR / "quota_state_v6_bench_groq.json").exists() else {}
    ollama_total_calls = sum(x["api_calls_used"] for x in arm4["items"])

    ledger = {
        "gemini": {
            "live_calls_session": gem.quota.calls_made_session,
            "live_calls_cumulative_benchmark": int(gem_qstate.get("count", gem.quota.calls_made_session)),
            "cache_hits_session": gem.quota.cache_hits_session,
            "prompt_tokens_session": gem.quota.prompt_tokens_session,
            "completion_tokens_session": gem.quota.completion_tokens_session,
            "total_tokens_session": gem.quota.total_tokens_session,
            "retries": gem.quota.retries_session,
            "daily_remaining": gem.quota.daily_remaining,
        },
        "groq": {
            "live_calls_session": groq.quota.calls_made_session,
            "live_calls_cumulative_benchmark": int(groq_qstate.get("count", groq.quota.calls_made_session)),
            "cache_hits_session": groq.quota.cache_hits_session,
            "prompt_tokens_session": groq.quota.prompt_tokens_session,
            "completion_tokens_session": groq.quota.completion_tokens_session,
            "total_tokens_session": groq.quota.total_tokens_session,
            "retries": groq.quota.retries_session,
            "daily_remaining": groq.quota.daily_remaining,
        },
        "ollama_local": {
            "logical_calls": ollama_total_calls,
            "cache_hits_session": ollama.quota.cache_hits_session,
            "cost_usd": 0.0,
        },
    }

    payload = {
        "schema_version": "v6_benchmark_results_v1",
        "executed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "total_cloud_live_calls": ledger["gemini"]["live_calls_cumulative_benchmark"] + ledger["groq"]["live_calls_cumulative_benchmark"],
        "estimated_cost_usd": 0.0,
        "provider_ledger": ledger,
        "docx_export_verification": docx_ver,
        "mlx_sft_verified_human_data_check": mlx_sft_check,
        "arms": arms,
    }
    (AUDIT_DIR / "v6_benchmark_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Quick markdown summary table
    md = [
        "# V6 Phase 13 Comparative Benchmark Summary (4 Arms)",
        "",
        f"**Executed (UTC):** {payload['executed_utc']}  ",
        f"**Total Cloud Live Calls:** `{payload['total_cloud_live_calls']}` (`$0.00` free tier) | **Local Ollama Calls:** `{ledger['ollama_local']['logical_calls']}`  ",
        f"**DOCX Export Check:** applied=`{docx_ver['approved_applied']}`, integrity_errors=`{len(docx_ver['integrity_errors'])}`, tables=`{docx_ver['tables_preserved']}`, companion_reports=`{len(docx_ver['companion_reports_generated'])}`",
        "",
        "| Metric | Arm 1: V5.1 Baseline (Gemini) | Arm 2: V6 Structural (Gemini) | Arm 3: V6 Collaborative (Gemini+Groq+Critique) | Arm 4: V6 Local (Ollama gemma3:4b) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    def _row(title: str, fn) -> str:
        return f"| {title} | " + " | ".join(str(fn(a)) for a in arms) + " |"

    md.extend(
        [
            _row("Unseen Proposed (Clean PASS)", lambda a: f"{a['summary']['unseen']['proposed']}/6 ({a['summary']['unseen']['clean_pass_proposed']})"),
            _row("Unseen Clean Control Edited", lambda a: f"{a['summary']['unseen']['controls_edited']}/{a['summary']['unseen']['controls_total']}"),
            _row("FinBotics Regression Proposed (Clean PASS)", lambda a: f"{a['summary']['finbotics_regression']['proposed']}/3 ({a['summary']['finbotics_regression']['clean_pass_proposed']})"),
            _row("Total L1-L6 Defects (Before -> After)", lambda a: f"{a['summary']['all']['defects_before_total']} -> {a['summary']['all']['defects_after_total']}"),
            _row("Structural Defects (Before -> After)", lambda a: f"{a['summary']['all']['struct_defects_before_total']} -> {a['summary']['all']['struct_defects_after_total']}"),
            _row("Flexible Sentence-Count Changes", lambda a: a["summary"]["all"]["sentence_count_changes"]),
            _row("Cross-Model Critiques Run", lambda a: a["summary"]["all"]["cross_critiques_total"]),
            _row("Selected Factual Fails", lambda a: a["summary"]["all"]["factual_fails_selected"]),
            _row("Flawed Candidates Blocked", lambda a: a["summary"]["all"]["rejected_candidates_blocked"]),
            _row("Numbers / Citations Lost", lambda a: f"{a['summary']['all']['numbers_lost']}/{a['summary']['all']['citations_lost']}"),
            _row("Live Calls (Cache Hits)", lambda a: f"{a['summary']['live_calls']} ({a['summary']['cache_hits']})"),
            _row("Runtime (s) / Peak RSS (MB)", lambda a: f"{a['summary']['elapsed_seconds']}s / {a['summary']['peak_rss_mb']} MB"),
        ]
    )
    (AUDIT_DIR / "v6_benchmark_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nDONE! Saved {AUDIT_DIR / 'v6_benchmark_results.json'} (cloud_calls={payload['total_cloud_live_calls']}, ollama={ledger['ollama_local']['logical_calls']}).")


if __name__ == "__main__":
    main()
