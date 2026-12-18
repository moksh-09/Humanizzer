"""Section 9 — Five-Arm Comparative Benchmark for V6.1 Specialized Linguistic Reconstruction Engine.

Compares all 5 required arms on strictly unseen multi-provenance passages (verified 0 overlap with
data/v6_training/mlx_sft/train.jsonl) + separate FinBotics regression controls, under identical
V6/V6.1 deterministic factual, proposition, NLI, entity, numerical, and citation safeguards:

  Arm A: Existing V6 Gemini          (--engine v6 --backend gemini --edit-mode structural)
  Arm B: Existing V6 Groq            (--engine v6 --backend groq --edit-mode structural)
  Arm C: Existing V6 Hybrid          (--engine v6 --backend hybrid --edit-mode structural)
  Arm D: Fine-Tuned Local Apple MLX  (--engine v6 --backend mlx --edit-mode comprehensive_paraphrase)
  Arm E: Fine-Tuned Local MLX + Gemini + Groq Collaboration
                                     (--engine v6 --backend local_hybrid --edit-mode comprehensive_paraphrase)

Also runs an end-to-end comprehensive DOCX write-back + 5-tier coverage + table prose alternative
integrity test and generates a zero-leak blind human evaluation HTML UI (blind_eval_v61.html).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import resource
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from docx import Document

from humaniser.config import HumaniserConfig
from humaniser.engine.collaborative_v6 import edit_paragraph_v6
from humaniser.linguistic.diagnostics_v6 import compute_linguistic_diagnostics
from humaniser.linguistic.multilevel import analyze_document_l6, analyze_paragraph_multilevel
from humaniser.llm.mlx_provider import DEFAULT_MLX_ADAPTER_PATH, DEFAULT_MLX_MODEL, LocalMLXProvider
from humaniser.llm.provider import (
    DiskResponseCache,
    GeminiProvider,
    GroqProvider,
    QuotaTracker,
)
from humaniser.pipeline import HumaniserPipeline
from humaniser.quality.document_validator import verify_exported_docx_integrity
from humaniser.quality.ranking_v6 import evaluate_v6_quality
from humaniser.review.approval import apply_approval_manifest
from humaniser.structure.models import ContextPack
from humaniser.style.profile import StyleProfile
from humaniser.training.dataset_pipeline import sha256_norm

OUT_DIR = Path("data/v61_audit")
CACHE_DIR = OUT_DIR / ".v61_bench_cache"
EVAL_DATASET = Path("data/v6_audit/v6_eval_dataset.json")
TRAIN_JSONL = Path("data/v6_training/mlx_sft/train.jsonl")


def _load_env_file() -> None:
    env_p = Path(".env")
    if not env_p.exists():
        return
    for line in env_p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def _verify_zero_train_overlap(passages: list[dict[str, Any]]) -> dict[str, Any]:
    if not TRAIN_JSONL.exists():
        return {"train_jsonl_exists": False, "overlap_count": 0}
    train_hashes: set[str] = set()
    for line in TRAIN_JSONL.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        for m in row.get("messages", []):
            if m.get("role") in ("user", "assistant"):
                train_hashes.add(sha256_norm(str(m.get("content", ""))))
    overlaps = [p["id"] for p in passages if sha256_norm(p["text"]) in train_hashes]
    return {
        "train_jsonl_exists": True,
        "train_signatures_checked": len(train_hashes),
        "overlap_count": len(overlaps),
        "overlapping_ids": overlaps,
    }


def _rss_mb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(ru / (1024 * 1024) if sys.platform == "darwin" else ru / 1024, 1)


def _run_arm(
    arm_id: str,
    arm_label: str,
    passages: list[dict[str, Any]],
    cfg: HumaniserConfig,
    primary_llm: Any,
    secondary_llm: Any | None,
    tertiary_llm: Any | None,
    ref_ppl_scorer: LocalMLXProvider | None,
) -> dict[str, Any]:
    doc_prof = analyze_document_l6([(p["id"], p["section"], p["text"]) for p in passages])
    profile = StyleProfile()
    recent_fam: list[str] = []
    opener_cnt: Counter[str] = Counter()

    t0 = time.perf_counter()
    prov_before = {
        p.name: (p.quota.calls_made_session if p.quota else 0, p.quota.cache_hits_session if p.quota else 0)
        for p in (primary_llm, secondary_llm, tertiary_llm)
        if p is not None
    }

    entries: list[dict[str, Any]] = []
    for p in passages:
        pack = ContextPack(
            block_id=p["id"],
            section_title=p["section"],
            section_purpose=p.get("purpose", "Technical explanation."),
            doc_summary=p.get("doc_summary", "Technical document."),
        )
        res = edit_paragraph_v6(
            p["text"],
            context_pack=pack,
            config=cfg,
            llm=primary_llm,
            profile=profile,
            recent_families=recent_fam,
            doc_opener_counts=opener_cnt,
            remaining_call_budget=18,
            block_type="body",
            secondary_llm=secondary_llm,
            tertiary_llm=tertiary_llm,
            doc_profile=doc_prof,
        )
        orig_ana = analyze_paragraph_multilevel(p["text"], section_title=p["section"], config=cfg, doc_profile=doc_prof)
        fin_ana = analyze_paragraph_multilevel(res.final_text, section_title=p["section"], config=cfg, doc_profile=doc_prof, original_text=p["text"])
        orig_q = evaluate_v6_quality(p["text"], p["text"], p["section"], cfg, profile, doc_profile=doc_prof, orig_analysis=orig_ana, cand_analysis=orig_ana)
        fin_q = evaluate_v6_quality(p["text"], res.final_text, p["section"], cfg, profile, doc_profile=doc_prof, orig_analysis=orig_ana, cand_analysis=fin_ana)

        diag_b = compute_linguistic_diagnostics(p["text"], mlx_scorer=ref_ppl_scorer).to_dict()
        diag_a = (
            diag_b
            if res.final_text.strip() == p["text"].strip()
            else compute_linguistic_diagnostics(res.final_text, mlx_scorer=ref_ppl_scorer).to_dict()
        )
        alts_n = next((s["data"] for s in res.trace if s["stage"] == "v61_alternatives_count"), 0)
        crits = next((s["data"] for s in res.trace if s["stage"] == "v6_cross_model_critiques"), [])

        entries.append(
            {
                "id": p["id"],
                "split": p["split"],
                "provenance": p["provenance"],
                "section": p["section"],
                "original": p["text"],
                "final": res.final_text,
                "changed": res.accepted_revision and res.final_text.strip() != p["text"].strip(),
                "gate": res.validation_report.overall,
                "retention_reason": res.retention_reason,
                "alternatives_generated": int(alts_n),
                "rejected_candidates": res.rejected_candidates_count,
                "cross_model_critiques": len(crits),
                "factual_passed": res.factual.passed,
                "numbers_lost": len(res.factual.missing_numbers),
                "citations_lost": len(res.factual.missing_citations),
                "q_before": orig_q.overall_score,
                "q_after": fin_q.overall_score,
                "defects_before": orig_q.total_defects,
                "defects_after": fin_q.total_defects,
                "grammar_issues_before": orig_q.grammar_issue_count,
                "grammar_issues_after": fin_q.grammar_issue_count,
                "sents_before": orig_ana.sentence_count,
                "sents_after": fin_ana.sentence_count,
                "cv_before": diag_b["sentence_length_distribution"]["cv"],
                "cv_after": diag_a["sentence_length_distribution"]["cv"],
                "opener_div_before": diag_b["sentence_opening_repetition"]["opener_diversity"],
                "opener_div_after": diag_a["sentence_opening_repetition"]["opener_diversity"],
                "mattr_before": diag_b["lexical_diversity"]["mattr_50"],
                "mattr_after": diag_a["lexical_diversity"]["mattr_50"],
                "pos_entropy_before": diag_b["syntactic_diversity"]["pos_trigram_entropy"],
                "pos_entropy_after": diag_a["syntactic_diversity"]["pos_trigram_entropy"],
                "ref_para_ppl_before": diag_b["diagnostic_perplexity"].get("neural_mlx", {}).get("paragraph_perplexity"),
                "ref_para_ppl_after": diag_a["diagnostic_perplexity"].get("neural_mlx", {}).get("paragraph_perplexity"),
                "ref_open_ppl_before": diag_b["diagnostic_perplexity"].get("neural_mlx", {}).get("mean_sentence_opening_perplexity"),
                "ref_open_ppl_after": diag_a["diagnostic_perplexity"].get("neural_mlx", {}).get("mean_sentence_opening_perplexity"),
                "live_calls_used": res.api_calls_used,
            }
        )

    elapsed_s = round(time.perf_counter() - t0, 2)
    prov_delta: dict[str, dict[str, int]] = {}
    for p in (primary_llm, secondary_llm, tertiary_llm):
        if p is None:
            continue
        b_calls, b_hits = prov_before[p.name]
        a_calls = p.quota.calls_made_session if p.quota else 0
        a_hits = p.quota.cache_hits_session if p.quota else 0
        prov_delta[p.name] = {"live_calls": a_calls - b_calls, "cache_hits": a_hits - b_hits}

    unseen = [e for e in entries if e["split"] == "unseen"]
    fb = [e for e in entries if e["split"] == "finbotics_regression"]

    def _avg(lst: list[float | None]) -> float | None:
        vals = [float(x) for x in lst if x is not None]
        return round(sum(vals) / len(vals), 3) if vals else None

    summary = {
        "arm_id": arm_id,
        "arm_label": arm_label,
        "unseen_total": len(unseen),
        "unseen_alts_generated": sum(1 for e in unseen if e["alternatives_generated"] > 0),
        "unseen_proposed": sum(1 for e in unseen if e["changed"]),
        "unseen_clean_pass": sum(1 for e in unseen if e["changed"] and e["gate"] == "pass"),
        "unseen_uncertain_review": sum(1 for e in unseen if e["changed"] and e["gate"] == "uncertain"),
        "finbotics_total": len(fb),
        "finbotics_proposed": sum(1 for e in fb if e["changed"]),
        "finbotics_clean_pass": sum(1 for e in fb if e["changed"] and e["gate"] == "pass"),
        "selected_factual_failures": sum(1 for e in entries if not e["factual_passed"]),
        "blocked_defective_candidates": sum(e["rejected_candidates"] for e in entries),
        "numbers_lost": sum(e["numbers_lost"] for e in entries),
        "citations_lost": sum(e["citations_lost"] for e in entries),
        "grammar_issues_before": sum(e["grammar_issues_before"] for e in entries),
        "grammar_issues_after": sum(e["grammar_issues_after"] for e in entries),
        "defects_before": sum(e["defects_before"] for e in entries),
        "defects_after": sum(e["defects_after"] for e in entries),
        "mean_q_before": _avg([e["q_before"] for e in entries]),
        "mean_q_after": _avg([e["q_after"] for e in entries]),
        "mean_cv_before": _avg([e["cv_before"] for e in unseen]),
        "mean_cv_after": _avg([e["cv_after"] for e in unseen]),
        "mean_opener_div_before": _avg([e["opener_div_before"] for e in unseen]),
        "mean_opener_div_after": _avg([e["opener_div_after"] for e in unseen]),
        "mean_mattr_before": _avg([e["mattr_before"] for e in unseen]),
        "mean_mattr_after": _avg([e["mattr_after"] for e in unseen]),
        "mean_pos_entropy_before": _avg([e["pos_entropy_before"] for e in unseen]),
        "mean_pos_entropy_after": _avg([e["pos_entropy_after"] for e in unseen]),
        "mean_ref_para_ppl_before_diag": _avg([e["ref_para_ppl_before"] for e in unseen]),
        "mean_ref_para_ppl_after_diag": _avg([e["ref_para_ppl_after"] for e in unseen]),
        "mean_ref_open_ppl_before_diag": _avg([e["ref_open_ppl_before"] for e in unseen]),
        "mean_ref_open_ppl_after_diag": _avg([e["ref_open_ppl_after"] for e in unseen]),
        "sentence_count_changes": sum(1 for e in entries if e["sents_before"] != e["sents_after"]),
        "cross_model_critiques": sum(e["cross_model_critiques"] for e in entries),
        "provider_calls": prov_delta,
        "elapsed_seconds": elapsed_s,
        "peak_rss_mb": _rss_mb(),
    }
    return {"summary": summary, "entries": entries}


def _run_comprehensive_docx_verification(
    mlx_prov: LocalMLXProvider,
    gem_prov: GeminiProvider,
    groq_prov: GroqProvider,
) -> dict[str, Any]:
    verify_dir = OUT_DIR / ".v61_docx_verify"
    verify_dir.mkdir(parents=True, exist_ok=True)
    in_docx = verify_dir / "v61_comprehensive_input.docx"
    out_docx = verify_dir / "v61_comprehensive_final.docx"

    doc = Document()
    doc.add_heading("1. System Architecture and Processing", level=1)
    doc.add_paragraph(
        "The telemetry gateway ingests sensor frames at 100 Hz and validates checksum fields before persisting batches to PostgreSQL. "
        "When network bandwidth drops below 5 Mbps, edge buffers retain packets locally for up to 15 minutes so measurements are not discarded. "
        "After connectivity recovers, background workers replay queued frames in strict timestamp order."
    )
    doc.add_paragraph(
        "Although the prototype parses native invoices with PDF.js, it also extracts rasterized tables through PaddleOCR after OpenCV deskews each scan. "
        "This gives downstream validators consistent JSON payloads, and our team plans to add schema checks in future releases."
    )
    doc.add_paragraph(
        "Automated health checks monitor worker queue depth every 30 seconds and emit structured alerts whenever latency exceeds 400 ms.",
        style="List Bullet",
    )
    tbl = doc.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Subsystem"
    tbl.cell(0, 1).text = "Operational Behavior"
    tbl.cell(1, 0).text = "Edge Buffer"
    tbl.cell(1, 1).text = (
        "The local edge buffer stores incoming sensor packets during 5 Mbps network drops to protect PostgreSQL ingestion stability."
    )
    doc.save(str(in_docx))

    cfg = HumaniserConfig(
        engine="v6",
        llm_backend="local_hybrid",
        edit_mode="comprehensive_paraphrase",
        num_candidates=3,
        max_rounds=1,
        v6_critique_rounds=1,
        max_document_api_calls=40,
        cache_dir=str(CACHE_DIR),
        enable_disk_cache=True,
        verify_api_preflight=False,
        require_human_approval=True,
        use_embeddings=True,
        use_nli=True,
    )
    pipe = HumaniserPipeline(cfg, llm=mlx_prov, secondary_llm=gem_prov, tertiary_llm=groq_prov)
    res = pipe.process_document(in_docx, output_path=out_docx, generate_report=True)

    # Simulate author approving every clean-PASS proposed block
    approvals = {}
    for b in res.model.target_blocks:
        if b.humanised_text and b.humanised_text.strip() != b.text.strip() and b.approval_status == "pending":
            approvals[b.block_id] = {"approval_status": "approved"}
    app_json = verify_dir / "v61_approvals.json"
    app_json.write_text(json.dumps({"decisions": approvals}, indent=2), encoding="utf-8")

    written_docx, apply_summary = apply_approval_manifest(
        res.manifest_json,
        output_path=out_docx,
        decisions_path=app_json,
    )
    out_doc = Document(str(written_docx))
    tbl_preserved = len(out_doc.tables) == 1 and "5 Mbps" in out_doc.tables[0].cell(1, 1).text
    tbl_alts = [f for f in res.model.table_review_findings if f.get("kind") == "table_prose_alternative"]

    return {
        "eligible_blocks": len(res.model.target_blocks),
        "five_tier_coverage": res.model.document_coverage["summary"]["v61_five_tier_coverage"],
        "table_prose_alternatives_generated": len(tbl_alts),
        "table_xml_intact": tbl_preserved,
        "applied_count": apply_summary.get("approved_applied", 0),
        "blocked_factual": apply_summary.get("blocked_factual", 0),
        "integrity_errors": list(apply_summary.get("integrity_errors", [])),
        "companion_reports": sorted(res.v6_companion_reports.keys()),
    }


def _generate_blind_html(arms_data: dict[str, Any]) -> None:
    """Create zero-leak blind human evaluation HTML comparing Original vs Arm C vs Arm D vs Arm E."""
    rng = random.Random(20261218)
    items = []
    key_map = {}

    arm_c = {e["id"]: e for e in arms_data["arm_C_v6_hybrid"]["entries"]}
    arm_d = {e["id"]: e for e in arms_data["arm_D_local_mlx"]["entries"]}
    arm_e = {e["id"]: e for e in arms_data["arm_E_local_hybrid"]["entries"]}

    for pid, ec in arm_c.items():
        if ec["split"] != "unseen":
            continue
        options = [
            ("original", ec["original"]),
            ("arm_C", ec["final"]),
            ("arm_D", arm_d[pid]["final"]),
            ("arm_E", arm_e[pid]["final"]),
        ]
        # Deduplicate identical texts while tracking which arms produced each unique option
        by_txt: dict[str, list[str]] = {}
        for tag, txt in options:
            by_txt.setdefault(txt.strip(), []).append(tag)
        unique_opts = list(by_txt.items())
        rng.shuffle(unique_opts)
        labels = ["Option A", "Option B", "Option C", "Option D"]
        blinded = []
        key_map[pid] = {}
        for lbl, (txt, tags) in zip(labels, unique_opts):
            blinded.append({"label": lbl, "text": txt})
            key_map[pid][lbl] = tags
        items.append({"id": pid, "section": ec["section"], "options": blinded})

    (OUT_DIR / "blind_eval_v61_key.json").write_text(json.dumps(key_map, indent=2), encoding="utf-8")

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Editorial Blind Preference Review</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;max-width:980px;margin:24px auto;padding:0 16px;background:#f8fafc;color:#0f172a;}}
.card{{background:#fff;border:1px solid #cbd5e1;border-radius:10px;padding:18px;margin-bottom:20px;box-shadow:0 1px 2px rgba(0,0,0,.04);}}
.opt{{border:1px solid #e2e8f0;border-radius:8px;padding:12px;margin:10px 0;background:#f8fafc;}}
.lbl{{font-weight:700;color:#1e293b;margin-bottom:6px;}}
button{{background:#0f172a;color:#fff;border:none;border-radius:8px;padding:10px 18px;font-size:15px;cursor:pointer;}}
select,textarea{{width:100%;padding:8px;margin-top:6px;border:1px solid #cbd5e1;border-radius:6px;}}
</style></head><body>
<h1>Blind Editorial Quality Preference Review</h1>
<p>All provider and system identifiers are hidden. Compare the passage options strictly on factual fidelity, grammar, clarity, natural rhythm, and coherence.</p>
<div id="root"></div>
<button onclick="exportJson()">Export Human Annotations JSON</button>
<script>
const ITEMS = {json.dumps(items, ensure_ascii=False)};
const state = JSON.parse(localStorage.getItem('blind_editorial_review_state') || '{{}}');
function render() {{
  const root = document.getElementById('root');
  root.innerHTML = ITEMS.map((it, idx) => {{
    const s = state[it.id] || {{best:'', factual_ok:'yes', notes:''}};
    const optsHtml = it.options.map(o => `<div class="opt"><div class="lbl">${{o.label}}</div><div>${{o.text}}</div></div>`).join('');
    const selOpts = [''].concat(it.options.map(o => o.label)).concat(['Equal / No Preference', 'Unable to Judge'])
      .map(v => `<option value="${{v}}" ${{s.best===v?'selected':''}}>${{v||'-- Select preferred option --'}}</option>`).join('');
    return `<div class="card"><h3>Passage ${{idx+1}} — ${{it.section}} (${{it.id}})</h3>${{optsHtml}}
      <label><b>Preferred Option:</b><select onchange="upd('${{it.id}}','best',this.value)">${{selOpts}}</select></label>
      <label><b>Factual Meaning Preserved?</b><select onchange="upd('${{it.id}}','factual_ok',this.value)">
        <option value="yes" ${{s.factual_ok==='yes'?'selected':''}}>Yes</option>
        <option value="partial" ${{s.factual_ok==='partial'?'selected':''}}>Minor shift / uncertain</option>
        <option value="no" ${{s.factual_ok==='no'?'selected':''}}>No — factual error</option>
      </select></label>
      <label><b>Reviewer Notes:</b><textarea rows="2" onchange="upd('${{it.id}}','notes',this.value)">${{s.notes||''}}</textarea></label>
    </div>`;
  }}).join('');
}}
function upd(id, k, v) {{ state[id] = state[id] || {{}}; state[id][k] = v; localStorage.setItem('blind_editorial_review_state', JSON.stringify(state)); }}
function exportJson() {{
  const blob = new Blob([JSON.stringify({{reviewer:'human_reviewer', annotations: state}}, null, 2)], {{type:'application/json'}});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'editorial_human_annotations.json'; a.click();
}}
render();
</script></body></html>"""
    (OUT_DIR / "blind_eval_v61.html").write_text(html, encoding="utf-8")


def main() -> None:
    _load_env_file()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    raw_ds = json.loads(EVAL_DATASET.read_text(encoding="utf-8"))
    items = raw_ds["items"]
    unseen_rows = [
        {
            "id": r["item_id"],
            "split": "unseen",
            "provenance": r["provenance"],
            "section": r["section_title"],
            "text": r["original_text"],
            "purpose": r.get("role", "Technical explanation."),
        }
        for r in items
        if r.get("split") == "unseen"
    ]
    fb_rows = [
        {
            "id": r["item_id"],
            "split": "finbotics_regression",
            "provenance": r["provenance"],
            "section": r["section_title"],
            "text": r["original_text"],
            "purpose": r.get("role", "Technical explanation."),
        }
        for r in items
        if r.get("split") != "unseen" and r["item_id"] in ("FB-p0106", "FB-p0121")
    ]
    passages = unseen_rows + fb_rows

    leak_audit = _verify_zero_train_overlap(passages)
    assert leak_audit["overlap_count"] == 0, f"Train/eval overlap detected: {leak_audit}"

    cache = DiskResponseCache(CACHE_DIR, enabled=True)
    gem_q = QuotaTracker(CACHE_DIR, rpm_limit=10, rpd_limit=190, provider_key="gemini_v61")
    groq_q = QuotaTracker(CACHE_DIR, rpm_limit=4, rpd_limit=90, provider_key="groq_v61")
    mlx_q = QuotaTracker(CACHE_DIR, rpm_limit=200, rpd_limit=10000, provider_key="mlx_v61")

    gemini = GeminiProvider(model="gemini-3.5-flash-lite", cache=cache, quota=gem_q, max_backoff_retries=1, timeout=25.0)
    groq = GroqProvider(model="openai/gpt-oss-120b", cache=cache, quota=groq_q, max_backoff_retries=1, timeout=25.0)
    mlx_ft = LocalMLXProvider(model=DEFAULT_MLX_MODEL, adapter_path=DEFAULT_MLX_ADAPTER_PATH, cache=cache, quota=mlx_q)
    # Frozen BASE MLX model used strictly as an independent reference perplexity diagnostic scorer!
    mlx_ref_base = LocalMLXProvider(model=DEFAULT_MLX_MODEL, adapter_path=None, cache=None, quota=None)

    base_kw: dict[str, Any] = dict(
        engine="v6",
        cache_dir=str(CACHE_DIR),
        enable_disk_cache=True,
        use_embeddings=True,
        use_nli=True,
        verify_api_preflight=False,
        max_document_api_calls=120,
        max_backoff_retries=1,
        llm_timeout_seconds=25.0,
    )

    arms_results: dict[str, Any] = {}

    # Arm A: Existing V6 Gemini
    print("[1/6] Running Arm A (Existing V6 Gemini)...", flush=True)
    cfg_a = HumaniserConfig(**base_kw, llm_backend="gemini", edit_mode="structural", num_candidates=2, max_rounds=1, v6_critique_rounds=0)
    arms_results["arm_A_v6_gemini"] = _run_arm("A", "Existing V6 Gemini", passages, cfg_a, gemini, None, None, mlx_ref_base)

    # Arm B: Existing V6 Groq
    print("[2/6] Running Arm B (Existing V6 Groq)...", flush=True)
    cfg_b = HumaniserConfig(**base_kw, llm_backend="groq", edit_mode="structural", num_candidates=2, max_rounds=1, v6_critique_rounds=0)
    arms_results["arm_B_v6_groq"] = _run_arm("B", "Existing V6 Groq", passages, cfg_b, groq, None, None, mlx_ref_base)

    # Arm C: Existing V6 Hybrid (Gemini + Groq)
    print("[3/6] Running Arm C (Existing V6 Hybrid)...", flush=True)
    cfg_c = HumaniserConfig(**base_kw, llm_backend="hybrid", edit_mode="structural", num_candidates=2, max_rounds=1, v6_critique_rounds=1)
    arms_results["arm_C_v6_hybrid"] = _run_arm("C", "Existing V6 Hybrid (Gemini+Groq)", passages, cfg_c, gemini, groq, None, mlx_ref_base)

    # Arm D: Fine-Tuned Local Apple MLX (Comprehensive Sentence-Group Reconstruction, 0 cloud calls)
    print("[4/6] Running Arm D (Fine-Tuned Local Apple MLX)...", flush=True)
    cfg_d = HumaniserConfig(**base_kw, llm_backend="mlx", edit_mode="comprehensive_paraphrase", num_candidates=2, max_rounds=0, v6_critique_rounds=0)
    arms_results["arm_D_local_mlx"] = _run_arm("D", "Fine-Tuned Local Apple MLX (QLoRA)", passages, cfg_d, mlx_ft, None, None, mlx_ref_base)

    # Arm E: Fine-Tuned Local MLX + Gemini + Groq Collaboration (Comprehensive Reconstruction)
    print("[5/6] Running Arm E (Local MLX + Gemini + Groq)...", flush=True)
    cfg_e = HumaniserConfig(**base_kw, llm_backend="local_hybrid", edit_mode="comprehensive_paraphrase", num_candidates=3, max_rounds=1, v6_critique_rounds=1)
    arms_results["arm_E_local_hybrid"] = _run_arm("E", "Fine-Tuned Local MLX + Gemini + Groq", passages, cfg_e, mlx_ft, gemini, groq, mlx_ref_base)

    print("[6/6] Running Comprehensive DOCX Verification & Blind UI...", flush=True)
    docx_check = _run_comprehensive_docx_verification(mlx_ft, gemini, groq)
    _generate_blind_html(arms_results)

    payload = {
        "anti_leakage_audit": leak_audit,
        "mlx_adapter_loaded": mlx_ft.adapter_path,
        "arms": arms_results,
        "docx_comprehensive_verification": docx_check,
        "session_provider_totals": {
            "gemini": {"calls": gem_q.calls_made_session, "cache_hits": gem_q.cache_hits_session, "daily_remaining": gem_q.daily_remaining},
            "groq": {"calls": groq_q.calls_made_session, "cache_hits": groq_q.cache_hits_session, "daily_remaining": groq_q.daily_remaining},
            "mlx_local": {"calls": mlx_q.calls_made_session, "cache_hits": mlx_q.cache_hits_session},
        },
    }
    (OUT_DIR / "v61_benchmark_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Write concise markdown summary table
    lines = [
        "# V6.1 Five-Arm Comparative Benchmark Summary",
        "",
        f"- **Zero Train/Eval Leakage Verified:** `{leak_audit['overlap_count']}` overlaps across `{leak_audit.get('train_signatures_checked', 0)}` training signatures.",
        f"- **Fine-Tuned Local MLX Adapter:** `{mlx_ft.name}` (`{mlx_ft.adapter_path}`).",
        "",
        "| Metric | Arm A: V6 Gemini | Arm B: V6 Groq | Arm C: V6 Hybrid | Arm D: Local MLX (FT) | Arm E: Local MLX+Gemini+Groq |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    ordered = [
        arms_results["arm_A_v6_gemini"]["summary"],
        arms_results["arm_B_v6_groq"]["summary"],
        arms_results["arm_C_v6_hybrid"]["summary"],
        arms_results["arm_D_local_mlx"]["summary"],
        arms_results["arm_E_local_hybrid"]["summary"],
    ]

    def _row(lbl: str, fn) -> str:
        return "| **" + lbl + "** | " + " | ".join(str(fn(s)) for s in ordered) + " |"

    lines.extend(
        [
            _row("Unseen Alts Generated", lambda s: f"`{s['unseen_alts_generated']}/{s['unseen_total']}`"),
            _row("Unseen Validated Proposed (Clean PASS)", lambda s: f"`{s['unseen_proposed']}/{s['unseen_total']} ({s['unseen_clean_pass']})`"),
            _row("FinBotics Proposed (Clean PASS)", lambda s: f"`{s['finbotics_proposed']}/{s['finbotics_total']} ({s['finbotics_clean_pass']})`"),
            _row("Selected Factual Fails / Blocked", lambda s: f"`{s['selected_factual_failures']}` / `{s['blocked_defective_candidates']}`"),
            _row("Numbers / Citations Lost", lambda s: f"`{s['numbers_lost']}` / `{s['citations_lost']}`"),
            _row("Grammar Issues (B -> A)", lambda s: f"`{s['grammar_issues_before']} -> {s['grammar_issues_after']}`"),
            _row("L1-L6 Defects (B -> A)", lambda s: f"`{s['defects_before']} -> {s['defects_after']}`"),
            _row("Mean V6 Quality (B -> A)", lambda s: f"`{s['mean_q_before']:.3f} -> {s['mean_q_after']:.3f}`"),
            _row("Unseen Length CV (B -> A)", lambda s: f"`{s['mean_cv_before']} -> {s['mean_cv_after']}`"),
            _row("Unseen Opener Diversity (B -> A)", lambda s: f"`{s['mean_opener_div_before']} -> {s['mean_opener_div_after']}`"),
            _row("Unseen MATTR-50 (B -> A)", lambda s: f"`{s['mean_mattr_before']} -> {s['mean_mattr_after']}`"),
            _row("Diag Base-MLX Para PPL (B -> A)", lambda s: f"`{s['mean_ref_para_ppl_before_diag']} -> {s['mean_ref_para_ppl_after_diag']}`"),
            _row("Diag Base-MLX Opening PPL (B -> A)", lambda s: f"`{s['mean_ref_open_ppl_before_diag']} -> {s['mean_ref_open_ppl_after_diag']}`"),
            _row("Sentence-Count Changes", lambda s: f"`{s['sentence_count_changes']}`"),
            _row("Cross-Model Critiques", lambda s: f"`{s['cross_model_critiques']}`"),
            _row("Elapsed Time (s) / Peak RSS (MB)", lambda s: f"`{s['elapsed_seconds']}s` / `{s['peak_rss_mb']} MB`"),
        ]
    )
    (OUT_DIR / "v61_benchmark_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("\nDOCX VERIFICATION:", json.dumps(docx_check, indent=2))
    print("SESSION TOTALS:", json.dumps(payload["session_provider_totals"], indent=2))


if __name__ == "__main__":
    main()
