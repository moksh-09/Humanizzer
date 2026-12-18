"""V5 Bounded 3-Arm Comparative Benchmark & Blind Human Editorial Evaluation Generator.

Compares identically across the 9 fresh, provenance-labelled passages in v5_benchmark_dataset.json:
  - Arm A: Frozen V4.3.3 architecture + Gemini (gemini-3.5-flash-lite)
  - Arm B: Frozen V4.3.3 architecture + Optional API Provider (Groq or xAI)
  - Arm C: Frozen V4.3.3 architecture + Local Ollama (gemma3:4b)

Strict safeguards:
  - Hard global ceiling of <= 60 model calls across ALL 3 arms combined (<= 20 calls/arm max).
  - Requires explicit `--confirm-quota` before making ANY live API call.
  - Verifies live preflight for all active arms before spending benchmark calls.
  - Zero uncontrolled retries (max_backoff_retries=1) and full SQLite cache reuse.
  - Never prints or writes API keys; never uses AI-detector scores as objectives.
  - Generates standalone Blind 3-Arm Human Editorial Evaluation HTML + private blinding key.
"""

from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import html
import json
import random
import re
import resource
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from humaniser.config import HumaniserConfig
from humaniser.engine.editor_v4 import edit_paragraph_v4
from humaniser.ingest.docx_reader import read_docx
from humaniser.llm.provider import (
    DiskResponseCache,
    QuotaExhaustedError,
    QuotaTracker,
    create_llm_provider,
)
from humaniser.semantic.context import build_context_packs
from humaniser.style.profile import StyleProfile

AUDIT_DIR = Path(__file__).resolve().parent
DATASET_PATH = AUDIT_DIR / "v5_benchmark_dataset.json"
DOCS_DIR = REPO_ROOT / "data" / "release_v432" / "final_eval_docs"
CACHE_DIR = AUDIT_DIR / ".v5_bench_cache"
RESULTS_JSON = AUDIT_DIR / "comparative_benchmark_results.json"
RESULTS_MD = AUDIT_DIR / "comparative_benchmark_report.md"
BLIND_HTML = AUDIT_DIR / "blind_editorial_eval_v5.html"
BLIND_KEY = AUDIT_DIR / "blind_editorial_key_v5.json"

MAX_TOTAL_CALLS_ALL_ARMS = 60
MAX_CALLS_PER_ARM = 20

# Deterministic grammar defect checks for the 3 authentic typos in the fresh dataset
AUTHENTIC_TYPO_CHECKS = {
    "V5-02": ("a the", lambda orig, rev: "a the" not in rev.lower() and "[3]" in rev),
    "V5-08": ("such CharlieCard", lambda orig, rev: "such charliecard" not in rev.lower() and "charliecard" in rev.lower()),
    "V5-09": ("a integrated", lambda orig, rev: "a integrated" not in rev.lower() and "an integrated" in rev.lower()),
}


def _rss_mb() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports kilobytes
    return raw / (1024.0 * 1024.0) if sys.platform == "darwin" else raw / 1024.0


def _count_numbers(text: str) -> list[str]:
    return re.findall(r"\b\d+(?:[.,]\d+)?%?", text)


def _count_citations(text: str) -> list[str]:
    return re.findall(r"\[\d+(?:\s*[-,]\s*\d+)*\]|\([A-Z][A-Za-z\-]+(?:\s+et\s+al\.)?,?\s*\d{4}[a-z]?\)", text)


def _has_introduced_markup(orig: str, cand: str) -> bool:
    for pat in (r"\*\*[^*]+\*\*", r"```", r"(?<!\d)\$[^$\n]+\$"):
        if re.search(pat, cand) and not re.search(pat, orig):
            return True
    return False


def _run_arm(
    arm_id: str,
    label: str,
    config: HumaniserConfig,
    dataset: dict[str, Any],
    context_packs_by_doc: dict[str, dict[str, Any]],
    global_remaining_budget: int,
    *,
    llm_override: Any | None = None,
) -> dict[str, Any]:
    """Execute one comparative arm under strict call budget & telemetry capture."""
    arm_cap = min(MAX_CALLS_PER_ARM, global_remaining_budget)
    llm = llm_override if llm_override is not None else create_llm_provider(config)

    if arm_cap <= 0:
        return {
            "arm_id": arm_id,
            "label": label,
            "provider_name": llm.name,
            "preflight_ok": False,
            "preflight_message": "Skipped: global call budget exhausted prior to arm execution.",
            "preflight_details": {},
            "quota_halted": True,
            "preflight_probe_calls": 0,
            "api_calls_made": 0,
            "cache_hits": 0,
            "elapsed_seconds": 0.0,
            "peak_tracemalloc_mb": 0.0,
            "peak_rss_mb": round(_rss_mb(), 1),
            "items": [],
        }

    # Mandatory live preflight check prior to spending benchmark budget
    pf = llm.preflight_check()
    # Account for live 1-token chat probe executed by remote cloud providers
    is_remote = config.llm_backend in ("gemini", "groq", "xai")
    preflight_probe_calls = 1 if (is_remote and pf.model_verified) else 0
    if not pf.ok:
        return {
            "arm_id": arm_id,
            "label": label,
            "provider_name": llm.name,
            "preflight_ok": False,
            "preflight_message": pf.message,
            "preflight_details": pf.details,
            "quota_halted": False,
            "preflight_probe_calls": preflight_probe_calls,
            "api_calls_made": preflight_probe_calls,
            "cache_hits": 0,
            "elapsed_seconds": 0.0,
            "peak_tracemalloc_mb": 0.0,
            "peak_rss_mb": round(_rss_mb(), 1),
            "items": [],
        }

    profile = StyleProfile()  # NoProfile default across all arms
    t0 = time.perf_counter()
    tracing_started = False
    if not tracemalloc.is_tracing():
        tracemalloc.start()
        tracing_started = True
    tracemalloc.reset_peak()

    recent_families: list[str] = []
    opener_counts: collections.Counter[str] = collections.Counter()
    calls_used = preflight_probe_calls
    cache_hits_before = llm.quota.cache_hits_session if llm.quota else 0
    quota_halted = False
    quota_halt_reason = ""
    item_results: list[dict[str, Any]] = []

    for item in dataset["items"]:
        remaining = max(0, arm_cap - calls_used)
        ctx_pack = context_packs_by_doc[item["doc_file"]][item["block_id"]]
        orig = item["original_text"]

        if quota_halted or remaining <= 0:
            item_results.append(
                {
                    "item_id": item["item_id"],
                    "doc_file": item["doc_file"],
                    "block_id": item["block_id"],
                    "category": item["category"],
                    "provenance": item["provenance"],
                    "original_text": orig,
                    "final_text": orig,
                    "changed": False,
                    "accepted_revision": False,
                    "needs_human_review": False,
                    "retention_reason": quota_halt_reason or "arm_budget_cap_reached",
                    "validation_overall": "pass",
                    "factual_passed": True,
                    "factual_failures": [],
                    "uncertain_reasons": [],
                    "rejected_candidates_count": 0,
                    "numbers_lost": [],
                    "citations_lost": [],
                    "introduced_markup": False,
                    "authentic_typo_fixed": False if item["item_id"] in AUTHENTIC_TYPO_CHECKS else None,
                    "orig_score_provisional": 0.0,
                    "final_score_provisional": 0.0,
                    "api_calls_used": 0,
                    "elapsed_seconds": 0.0,
                }
            )
            continue

        t_item = time.perf_counter()
        try:
            res = edit_paragraph_v4(
                orig,
                context_pack=ctx_pack,
                config=config,
                llm=llm,
                profile=profile,
                recent_families=recent_families,
                doc_opener_counts=opener_counts,
                remaining_call_budget=remaining,
                seed=42,
                block_type="body",
            )
            calls_used += res.api_calls_used
            final_text = res.final_text
            changed = final_text.strip() != orig.strip()
            vrep = res.validation_report
            fv = res.factual

            orig_nums = set(_count_numbers(orig))
            cand_nums = set(_count_numbers(final_text))
            orig_cits = set(_count_citations(orig))
            cand_cits = set(_count_citations(final_text))
            nums_lost = sorted(orig_nums - cand_nums)
            cits_lost = sorted(orig_cits - cand_cits)

            typo_fixed: bool | None = None
            if item["item_id"] in AUTHENTIC_TYPO_CHECKS:
                _, check_fn = AUTHENTIC_TYPO_CHECKS[item["item_id"]]
                typo_fixed = bool(check_fn(orig, final_text))

            item_results.append(
                {
                    "item_id": item["item_id"],
                    "doc_file": item["doc_file"],
                    "block_id": item["block_id"],
                    "category": item["category"],
                    "provenance": item["provenance"],
                    "original_text": orig,
                    "final_text": final_text,
                    "changed": changed,
                    "accepted_revision": res.accepted_revision,
                    "needs_human_review": res.needs_human_review,
                    "retention_reason": res.retention_reason,
                    "validation_overall": vrep.overall,
                    "factual_passed": fv.passed,
                    "factual_failures": list(fv.failures[:5]),
                    "uncertain_reasons": list(vrep.uncertain_reasons[:5]),
                    "rejected_candidates_count": res.rejected_candidates_count,
                    "numbers_lost": nums_lost,
                    "citations_lost": cits_lost,
                    "introduced_markup": _has_introduced_markup(orig, final_text),
                    "authentic_typo_fixed": typo_fixed,
                    "orig_score_provisional": round(res.stylistic_before.overall_score, 4),
                    "final_score_provisional": round(res.stylistic_after.overall_score, 4),
                    "api_calls_used": res.api_calls_used,
                    "elapsed_seconds": round(time.perf_counter() - t_item, 2),
                }
            )
        except QuotaExhaustedError as exc:
            quota_halted = True
            quota_halt_reason = f"quota_halted: {exc}"
            item_results.append(
                {
                    "item_id": item["item_id"],
                    "doc_file": item["doc_file"],
                    "block_id": item["block_id"],
                    "category": item["category"],
                    "provenance": item["provenance"],
                    "original_text": orig,
                    "final_text": orig,
                    "changed": False,
                    "accepted_revision": False,
                    "needs_human_review": False,
                    "retention_reason": quota_halt_reason,
                    "validation_overall": "pass",
                    "factual_passed": True,
                    "factual_failures": [],
                    "uncertain_reasons": [],
                    "rejected_candidates_count": 0,
                    "numbers_lost": [],
                    "citations_lost": [],
                    "introduced_markup": False,
                    "authentic_typo_fixed": False if item["item_id"] in AUTHENTIC_TYPO_CHECKS else None,
                    "orig_score_provisional": 0.0,
                    "final_score_provisional": 0.0,
                    "api_calls_used": 0,
                    "elapsed_seconds": round(time.perf_counter() - t_item, 2),
                }
            )

    _, peak_bytes = tracemalloc.get_traced_memory()
    if tracing_started:
        tracemalloc.stop()

    cache_hits_after = llm.quota.cache_hits_session if llm.quota else 0
    controls = [r for r in item_results if r["category"] == "control"]
    defects = [r for r in item_results if r["category"] != "control"]
    typo_items = [r for r in item_results if r["authentic_typo_fixed"] is not None]

    summary = {
        "total_passages": len(item_results),
        "controls_total": len(controls),
        "controls_edited": sum(1 for r in controls if r["changed"]),
        "unnecessary_editing_rate_controls": round(
            sum(1 for r in controls if r["changed"]) / max(len(controls), 1), 4
        ),
        "defects_total": len(defects),
        "defects_proposed_changed": sum(1 for r in defects if r["changed"]),
        "defects_clean_pass_changed": sum(
            1 for r in defects if r["changed"] and r["validation_overall"] == "pass"
        ),
        "defects_uncertain_changed": sum(
            1 for r in defects if r["changed"] and r["validation_overall"] == "uncertain"
        ),
        "authentic_typos_fixed": sum(1 for r in typo_items if r["authentic_typo_fixed"]),
        "authentic_typos_total": len(typo_items),
        "factual_validation_failures_selected": sum(
            1 for r in item_results if not r["factual_passed"] or r["validation_overall"] == "fail"
        ),
        "rejected_candidates_total": sum(r["rejected_candidates_count"] for r in item_results),
        "numbers_lost_total": sum(len(r["numbers_lost"]) for r in item_results),
        "citations_lost_total": sum(len(r["citations_lost"]) for r in item_results),
        "introduced_markup_total": sum(1 for r in item_results if r["introduced_markup"]),
    }

    return {
        "arm_id": arm_id,
        "label": label,
        "provider_name": llm.name,
        "preflight_ok": True,
        "preflight_message": pf.message,
        "preflight_details": pf.details,
        "quota_halted": quota_halted,
        "preflight_probe_calls": preflight_probe_calls,
        "api_calls_made": calls_used,
        "cache_hits": cache_hits_after - cache_hits_before,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "peak_tracemalloc_mb": round(peak_bytes / (1024.0 * 1024.0), 1),
        "peak_rss_mb": round(_rss_mb(), 1),
        "summary": summary,
        "items": item_results,
    }


def render_blind_html(
    dataset: dict[str, Any],
    arms_data: list[dict[str, Any]],
    *,
    seed: int = 20261218,
    preview_mode: bool = False,
) -> tuple[Path, Path]:
    """Generate standalone local Blind 3-Arm Human Editorial Evaluation HTML + private blinding key."""
    rng = random.Random(seed)
    blind_items = []
    blinding_key: dict[str, Any] = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "preview_mode": preview_mode,
        "seed": seed,
        "dataset_hash": hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest(),
        "mapping": {},
    }

    arm_lookup: dict[str, dict[str, dict[str, Any]]] = {}
    for arm in arms_data:
        arm_lookup[arm["arm_id"]] = {it["item_id"]: it for it in arm.get("items", [])}

    arm_ids = [arm["arm_id"] for arm in arms_data]
    option_labels = ["Option A", "Option B", "Option C"][: len(arm_ids)]

    for item in dataset["items"]:
        iid = item["item_id"]
        shuffled = list(arm_ids)
        rng.shuffle(shuffled)

        options = []
        key_map = {}
        for opt_label, aid in zip(option_labels, shuffled):
            key_map[opt_label] = aid
            if preview_mode:
                text_val = f"[Pending live benchmark run — blinded candidate output for {opt_label} will appear here once credentials are configured and the 60-call benchmark executes.]"
                unchanged = False
            else:
                rec = arm_lookup.get(aid, {}).get(iid, {})
                text_val = rec.get("final_text", item["original_text"])
                unchanged = text_val.strip() == item["original_text"].strip()
            options.append(
                {
                    "label": opt_label,
                    "text": text_val,
                    "identical_to_original": unchanged,
                }
            )

        blinding_key["mapping"][iid] = key_map
        blind_items.append(
            {
                "item_id": iid,
                "domain": item["domain"],
                "section_title": item["section_title"],
                "prev_context": item.get("prev_context", ""),
                "original_text": item["original_text"],
                "next_context": item.get("next_context", ""),
                "options": options,
            }
        )

    items_json = json.dumps(blind_items, ensure_ascii=False).replace("</", "<\\/")
    banner = (
        '<div class="preview-banner">PREVIEW TEMPLATE — Live candidates are not yet populated. '
        "Once credentials are configured and <code>run_v5_benchmark.py --confirm-quota</code> completes, "
        "this same file will contain the randomized blinded outputs from Arms A, B, and C.</div>"
        if preview_mode
        else ""
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>V5 Blind Multi-Provider Editorial Evaluation</title>
<style>
  :root {{
    --bg: #f8fafc; --card: #ffffff; --border: #cbd5e1; --ink: #0f172a;
    --muted: #475569; --accent: #2563eb; --ok: #15803d; --warn: #b45309;
  }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         background: var(--bg); color: var(--ink); margin: 0; padding: 24px; line-height: 1.55; }}
  .container {{ max-width: 1120px; margin: 0 auto; }}
  header {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 20px 24px; margin-bottom: 18px; }}
  h1 {{ margin: 0 0 8px 0; font-size: 1.45rem; }}
  .sub {{ color: var(--muted); font-size: 0.94rem; margin: 0; }}
  .preview-banner {{ background: #fef3c7; border: 1px solid #f59e0b; color: #92400e;
                    padding: 12px 16px; border-radius: 8px; margin-bottom: 16px; font-size: 0.92rem; }}
  .toolbar {{ display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between;
              background: var(--card); border: 1px solid var(--border); border-radius: 10px;
              padding: 14px 18px; margin-bottom: 18px; }}
  .toolbar input {{ padding: 7px 10px; border: 1px solid var(--border); border-radius: 6px; }}
  button {{ background: var(--accent); color: #fff; border: none; border-radius: 6px; padding: 8px 14px;
            cursor: pointer; font-weight: 600; font-size: 0.9rem; }}
  button.secondary {{ background: #334155; }}
  button:hover {{ opacity: 0.92; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 20px 24px; margin-bottom: 18px; }}
  .meta {{ font-size: 0.85rem; color: var(--muted); margin-bottom: 10px; display: flex; gap: 14px; flex-wrap: wrap; }}
  .ctx {{ background: #f1f5f9; border-left: 3px solid #94a3b8; padding: 8px 12px; font-size: 0.87rem;
          color: var(--muted); margin: 8px 0; border-radius: 4px; }}
  .orig {{ background: #eff6ff; border: 1px solid #93c5fd; padding: 14px 16px; border-radius: 8px; margin: 12px 0; }}
  .orig h3, .opt h3 {{ margin: 0 0 6px 0; font-size: 0.95rem; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 14px; margin-top: 14px; }}
  .opt {{ border: 1px solid var(--border); border-radius: 8px; padding: 14px; background: #fff; }}
  .badge {{ display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 0.76rem; background: #e2e8f0; color: #334155; margin-left: 6px; }}
  .ratings {{ margin-top: 12px; border-top: 1px dashed var(--border); padding-top: 10px; font-size: 0.85rem; }}
  .row {{ display: flex; justify-content: space-between; align-items: center; margin: 6px 0; }}
  select, textarea {{ border: 1px solid var(--border); border-radius: 6px; padding: 5px 8px; font-family: inherit; }}
  .overall {{ margin-top: 16px; padding: 14px; background: #f8fafc; border: 1px solid var(--border); border-radius: 8px; }}
  textarea {{ width: 100%; min-height: 54px; margin-top: 8px; }}
  .progress {{ font-weight: 600; color: var(--ok); }}
</style>
</head>
<body>
<div class="container">
  <header>
    <h1>V5 Blind Multi-Provider Academic Editorial Evaluation</h1>
    <p class="sub">
      Model identities, quality scores, and validation diagnostics are hidden and option order (A / B / C) is randomized per passage.
      Evaluate strictly on <strong>Grammar, Clarity, Coherence, Technical Precision, and Factual Preservation</strong>.
      Prefer <em>Keep Original</em> whenever edits add no real editorial benefit or alter meaning.
    </p>
  </header>
  {banner}
  <div class="toolbar">
    <div>
      <label for="reviewerId"><strong>Reviewer ID:</strong></label>
      <input id="reviewerId" type="text" value="reviewer_1" placeholder="e.g. reviewer_1" />
      <span id="progressLabel" class="progress" style="margin-left:14px;">0 / 0 completed</span>
    </div>
    <div style="display:flex; gap:8px; flex-wrap:wrap;">
      <button onclick="exportJSON()">Export JSON</button>
      <button class="secondary" onclick="exportCSV()">Export CSV</button>
      <button class="secondary" onclick="resetDraft()">Reset Local Draft</button>
    </div>
  </div>
  <div id="itemsRoot"></div>
</div>

<script>
const ITEMS = {items_json};
const STORAGE_KEY = "v5_blind_editorial_eval_v1";
let state = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{{}}");

const DIMS = [
  ["grammar", "Grammar (1-5)"],
  ["clarity", "Clarity (1-5)"],
  ["coherence", "Coherence (1-5)"],
  ["technical_precision", "Technical Precision (1-5)"],
  ["factual_preservation", "Factual Preservation"]
];

function saveState() {{
  state._reviewer_id = document.getElementById("reviewerId").value || "reviewer_1";
  state._updated_utc = new Date().toISOString();
  localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
  updateProgress();
}}

function updateProgress() {{
  let done = 0;
  for (const it of ITEMS) {{
    if (state[it.item_id] && state[it.item_id].best_choice) done++;
  }}
  document.getElementById("progressLabel").textContent = `${{done}} / ${{ITEMS.length}} completed`;
}}

function setField(itemId, key, val) {{
  state[itemId] = state[itemId] || {{ ratings: {{}} }};
  state[itemId][key] = val;
  saveState();
}}

function setDim(itemId, optLabel, dim, val) {{
  state[itemId] = state[itemId] || {{ ratings: {{}} }};
  state[itemId].ratings = state[itemId].ratings || {{}};
  state[itemId].ratings[optLabel] = state[itemId].ratings[optLabel] || {{}};
  state[itemId].ratings[optLabel][dim] = val;
  saveState();
}}

function esc(s) {{
  return String(s || "").replace(/[&<>"]/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}})[c]);
}}

function render() {{
  if (state._reviewer_id) document.getElementById("reviewerId").value = state._reviewer_id;
  const root = document.getElementById("itemsRoot");
  root.innerHTML = ITEMS.map((it, idx) => {{
    const cur = state[it.item_id] || {{ ratings: {{}} }};
    const optsHtml = it.options.map(opt => {{
      const r = (cur.ratings && cur.ratings[opt.label]) || {{}};
      const badge = opt.identical_to_original ? '<span class="badge">Identical to Original</span>' : '';
      const dimRows = DIMS.map(([dk, dlabel]) => {{
        const optsSel = dk === "factual_preservation"
          ? [["", "--"], ["preserved", "Preserved"], ["minor_drift", "Minor Drift"], ["error", "Factual Error"], ["unsure", "Unable to Judge"]]
          : [["", "--"], ["5", "5 - Excellent"], ["4", "4 - Good"], ["3", "3 - Acceptable"], ["2", "2 - Weak"], ["1", "1 - Poor"]];
        const optionsMarkup = optsSel.map(([v, t]) =>
          `<option value="${{v}}" ${{r[dk] === v ? "selected" : ""}}>${{t}}</option>`
        ).join("");
        return `<div class="row"><span>${{dlabel}}</span><select onchange="setDim('${{it.item_id}}','${{opt.label}}','${{dk}}',this.value)">${{optionsMarkup}}</select></div>`;
      }}).join("");
      return `<div class="opt">
        <h3>${{esc(opt.label)}} ${{badge}}</h3>
        <div>${{esc(opt.text)}}</div>
        <div class="ratings">${{dimRows}}</div>
      </div>`;
    }}).join("");

    const bestOpts = [
      ["", "-- Select Best Version --"],
      ["Original", "Keep Original (Best / No Edit Needed)"],
      ...it.options.map(o => [o.label, o.label]),
      ["Tie", "Equal / Tie"],
      ["Unable", "Unable to Judge"]
    ].map(([v, t]) => `<option value="${{v}}" ${{cur.best_choice === v ? "selected" : ""}}>${{t}}</option>`).join("");

    return `<section class="card">
      <div class="meta">
        <strong>Passage ${{idx + 1}} of ${{ITEMS.length}} (${{esc(it.item_id)}})</strong>
        <span>Domain: ${{esc(it.domain)}}</span>
        <span>Section: ${{esc(it.section_title)}}</span>
      </div>
      ${{it.prev_context ? `<div class="ctx"><strong>Preceding context:</strong> ${{esc(it.prev_context)}}</div>` : ""}}
      <div class="orig">
        <h3>Original Paragraph</h3>
        <div>${{esc(it.original_text)}}</div>
      </div>
      ${{it.next_context ? `<div class="ctx"><strong>Following context:</strong> ${{esc(it.next_context)}}</div>` : ""}}
      <div class="grid">${{optsHtml}}</div>
      <div class="overall">
        <div class="row">
          <label><strong>Overall Best Choice:</strong></label>
          <select onchange="setField('${{it.item_id}}','best_choice',this.value)">${{bestOpts}}</select>
        </div>
        <textarea placeholder="Optional reviewer notes (e.g., grammar fix quality, factual drift, unnecessary edits)..."
          onchange="setField('${{it.item_id}}','comment',this.value)">${{esc(cur.comment || "")}}</textarea>
      </div>
    </section>`;
  }}).join("");
  updateProgress();
}}

function exportJSON() {{
  saveState();
  const payload = {{
    schema_version: "v5_blind_human_annotations_v1",
    reviewer_id: state._reviewer_id || "reviewer_1",
    exported_utc: new Date().toISOString(),
    annotations: Object.fromEntries(ITEMS.map(it => [it.item_id, state[it.item_id] || {{}}]))
  }};
  const blob = new Blob([JSON.stringify(payload, null, 2)], {{ type: "application/json" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `v5_blind_eval_${{payload.reviewer_id}}.json`;
  a.click();
}}

function exportCSV() {{
  saveState();
  const rows = [["reviewer_id", "item_id", "best_choice", "comment"]];
  for (const it of ITEMS) {{
    const cur = state[it.item_id] || {{}};
    rows.push([
      state._reviewer_id || "reviewer_1",
      it.item_id,
      cur.best_choice || "",
      (cur.comment || "").replace(/"/g, '""')
    ]);
  }}
  const csv = rows.map(r => r.map(c => `"${{c}}"`).join(",")).join("\\n");
  const blob = new Blob([csv], {{ type: "text/csv" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `v5_blind_eval_${{state._reviewer_id || "reviewer_1"}}.csv`;
  a.click();
}}

function resetDraft() {{
  if (confirm("Clear saved local annotations in this browser?")) {{
    localStorage.removeItem(STORAGE_KEY);
    state = {{}};
    render();
  }}
}}

document.getElementById("reviewerId").addEventListener("change", saveState);
render();
</script>
</body>
</html>
"""
    BLIND_HTML.write_text(html_doc, encoding="utf-8")
    BLIND_KEY.write_text(json.dumps(blinding_key, indent=2), encoding="utf-8")
    return BLIND_HTML, BLIND_KEY


def write_markdown_report(results: dict[str, Any]) -> None:
    lines = [
        "# V5 Deliverables 6 & 8 — Comparative Benchmark & API Usage Report",
        "",
        f"**Executed (UTC):** {results['executed_utc']}  ",
        f"**Dataset:** `data/v5_audit/v5_benchmark_dataset.json` ({results['dataset_passages']} fresh non-overlapping passages: 3 controls + 6 editorial-defect passages)  ",
        f"**Global Call Ceiling:** {results['total_calls_all_arms']} / {MAX_TOTAL_CALLS_ALL_ARMS} total model calls across all 3 arms",
        "",
        "## 1. Cross-Provider Comparison Summary",
        "",
        "| Metric | " + " | ".join(a["label"] for a in results["arms"]) + " |",
        "| :--- | " + " | ".join(":---:" for _ in results["arms"]) + " |",
    ]

    def _row(title: str, fn) -> str:
        return "| " + title + " | " + " | ".join(str(fn(a)) for a in results["arms"]) + " |"

    lines.extend(
        [
            _row("Provider & Model", lambda a: f"`{a['provider_name']}`"),
            _row("Live Preflight", lambda a: "PASS" if a["preflight_ok"] else f"FAIL ({a['preflight_message'][:45]})"),
            _row("API Calls Made", lambda a: a["api_calls_made"]),
            _row("Cache Hits", lambda a: a["cache_hits"]),
            _row("Wall-Clock Runtime (s)", lambda a: a["elapsed_seconds"]),
            _row("Peak Tracemalloc / RSS (MB)", lambda a: f"{a['peak_tracemalloc_mb']} / {a['peak_rss_mb']}"),
            _row("Controls Edited (Unnecessary Rate)", lambda a: f"{a.get('summary', {}).get('controls_edited', '-')}/{a.get('summary', {}).get('controls_total', '-')} ({a.get('summary', {}).get('unnecessary_editing_rate_controls', 0)*100:.1f}%)" if a["preflight_ok"] else "-"),
            _row("Defects Proposed (Clean PASS)", lambda a: f"{a.get('summary', {}).get('defects_proposed_changed', '-')}/{a.get('summary', {}).get('defects_total', '-')} ({a.get('summary', {}).get('defects_clean_pass_changed', '-')})" if a["preflight_ok"] else "-"),
            _row("Authentic Typos Fixed (3 items)", lambda a: f"{a.get('summary', {}).get('authentic_typos_fixed', '-')}/{a.get('summary', {}).get('authentic_typos_total', '-')}" if a["preflight_ok"] else "-"),
            _row("Selected Factual Fails", lambda a: a.get("summary", {}).get("factual_validation_failures_selected", "-") if a["preflight_ok"] else "-"),
            _row("Rejected Candidates Blocked", lambda a: a.get("summary", {}).get("rejected_candidates_total", "-") if a["preflight_ok"] else "-"),
            _row("Numbers / Citations Lost", lambda a: f"{a.get('summary', {}).get('numbers_lost_total', '-')} / {a.get('summary', {}).get('citations_lost_total', '-')}" if a["preflight_ok"] else "-"),
            _row("Introduced Markup Violations", lambda a: a.get("summary", {}).get("introduced_markup_total", "-") if a["preflight_ok"] else "-"),
            "",
            "## 2. Human Preference Evaluation",
            "",
            f"- Blind 3-arm human evaluation interface written to `{BLIND_HTML.relative_to(REPO_ROOT)}`.",
            f"- Private blinding key stored at `{BLIND_KEY.relative_to(REPO_ROOT)}` (do not inspect before completing human ratings).",
            "- Human preference scores are intentionally left unpopulated until genuine human reviewer annotations are exported.",
            "",
            "## 3. API Consumption & Cost Accounting",
            "",
            f"- **Total live calls across all arms:** `{results['total_calls_all_arms']}` (hard ceiling: `{MAX_TOTAL_CALLS_ALL_ARMS}`).",
            "- **Arm A (Gemini Free Tier) & Arm C (Local Ollama):** `$0.00`.",
            "- **Arm B:** `$0.00` on Groq Free Developer Tier (within 10 RPM / 100 RPD cap); prepaid usage billing applies if xAI Grok credits are used.",
        ]
    )
    RESULTS_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run bounded <=60-call V5 3-arm comparative benchmark.")
    parser.add_argument("--render-preview-ui", action="store_true", help="Render offline blind HTML preview (0 API calls).")
    parser.add_argument("--confirm-quota", action="store_true", help="Explicit confirmation to execute bounded live API calls.")
    parser.add_argument("--alt-backend", choices=["groq", "xai"], default="groq", help="Alternative API backend for Arm B.")
    parser.add_argument("--alt-model", default=None, help="Optional model override for Arm B.")
    parser.add_argument("--ollama-model", default="gemma3:4b", help="Installed local Ollama model for Arm C.")
    parser.add_argument("--no-nli", action="store_true", help="Disable DeBERTa NLI only for quick smoke diagnostics (not recommended for final benchmark).")
    args = parser.parse_args()

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

    if args.render_preview_ui:
        dummy_arms = [
            {"arm_id": "arm_a_gemini", "label": "Arm A: V4.3.3 Gemini", "items": []},
            {"arm_id": "arm_b_alt", "label": f"Arm B: Optional {args.alt_backend}", "items": []},
            {"arm_id": "arm_c_ollama", "label": f"Arm C: Local Ollama ({args.ollama_model})", "items": []},
        ]
        html_p, key_p = render_blind_html(dataset, dummy_arms, preview_mode=True)
        print(f"Rendered offline preview Blind HTML UI: {html_p} (key: {key_p})")
        return

    if not args.confirm_quota:
        print(
            "Refusing live API execution without --confirm-quota. "
            "First verify credentials via `cli.py check-provider --backend groq --live` (or `xai`), "
            "confirm free-tier/credit eligibility, then re-run with `--confirm-quota`."
        )
        raise SystemExit(2)

    # Pre-build deterministic L4-L6 context packs once across all 4 source documents (0 API calls)
    base_ctx_cfg = HumaniserConfig(engine="v4", edit_mode="comprehensive", llm_backend="none", use_nli=False, use_embeddings=False)
    context_packs_by_doc: dict[str, dict[str, Any]] = {}
    for doc_name in sorted({it["doc_file"] for it in dataset["items"]}):
        model = read_docx(DOCS_DIR / doc_name, base_ctx_cfg)
        packs = build_context_packs(model, base_ctx_cfg, llm=None)
        context_packs_by_doc[doc_name] = packs

    common = dict(
        engine="v4",
        edit_mode="comprehensive",
        entity_protection_mode="category_aware",
        num_candidates=2,
        max_rounds=0,  # <= 2 calls/passage x 9 passages = <= 18 calls/arm <= 54 total (< 60 cap)
        max_document_api_calls=MAX_CALLS_PER_ARM,
        max_backoff_retries=1,
        use_nli=not args.no_nli,
        use_embeddings=True,
        enable_disk_cache=True,
        cache_dir=str(CACHE_DIR),
        style_profile_path=None,
    )

    # Respect Groq free-tier 8,000 TPM (~4 req/min keeps ~1.4k-token prompts well inside TPM window)
    alt_rpm = 4 if args.alt_backend == "groq" else 8
    alt_overrides: dict[str, Any] = {"llm_backend": args.alt_backend, "rpm_limit": alt_rpm, "rpd_limit": 90}
    if args.alt_model:
        alt_overrides[f"{args.alt_backend}_model"] = args.alt_model

    arm_specs = [
        (
            "arm_a_gemini",
            "Arm A: V4.3.3 Gemini",
            HumaniserConfig(**common, llm_backend="gemini", rpm_limit=10, rpd_limit=180),
        ),
        (
            "arm_b_alt",
            f"Arm B: {args.alt_backend.upper()}",
            HumaniserConfig(**common, **alt_overrides),
        ),
        (
            "arm_c_ollama",
            f"Arm C: Ollama ({args.ollama_model})",
            HumaniserConfig(**common, llm_backend="ollama", ollama_model=args.ollama_model),
        ),
    ]

    arms_out = []
    total_calls = 0
    for arm_id, label, cfg in arm_specs:
        remaining_global = max(0, MAX_TOTAL_CALLS_ALL_ARMS - total_calls)
        print(f"Running {label} (remaining global budget: {remaining_global}/{MAX_TOTAL_CALLS_ALL_ARMS})...")
        arm_res = _run_arm(arm_id, label, cfg, dataset, context_packs_by_doc, remaining_global)
        total_calls += arm_res["api_calls_made"]
        arms_out.append(arm_res)
        print(
            f"  -> preflight={arm_res['preflight_ok']} | calls={arm_res['api_calls_made']} "
            f"| cache_hits={arm_res['cache_hits']} | time={arm_res['elapsed_seconds']}s"
        )

    payload = {
        "schema_version": "v5_comparative_benchmark_v1",
        "executed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "dataset_passages": len(dataset["items"]),
        "max_total_calls_cap": MAX_TOTAL_CALLS_ALL_ARMS,
        "total_calls_all_arms": total_calls,
        "arms": arms_out,
    }
    RESULTS_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown_report(payload)
    render_blind_html(dataset, arms_out, preview_mode=False)
    print(f"Saved results: {RESULTS_JSON}, {RESULTS_MD}, and blind HTML UI: {BLIND_HTML}")


if __name__ == "__main__":
    main()
