"""Interactive Human-in-the-Loop HTML Approval Interface, Diff & Revision History Report (v3)."""

from __future__ import annotations

import difflib
import html
import json
from pathlib import Path

from humaniser.config import HumaniserConfig
from humaniser.segment.splitter import split_sentences
from humaniser.structure.models import DocumentModel


def _inline_word_diff(original: str, revised: str) -> tuple[str, str]:
    a_words = original.split()
    b_words = revised.split()
    matcher = difflib.SequenceMatcher(None, a_words, b_words)
    left_parts: list[str] = []
    right_parts: list[str] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        a_seg = html.escape(" ".join(a_words[i1:i2]))
        b_seg = html.escape(" ".join(b_words[j1:j2]))
        if tag == "equal":
            left_parts.append(a_seg)
            right_parts.append(b_seg)
        elif tag == "delete":
            left_parts.append(f'<span class="del">{a_seg}</span>')
        elif tag == "insert":
            right_parts.append(f'<span class="ins">{b_seg}</span>')
        elif tag == "replace":
            left_parts.append(f'<span class="del">{a_seg}</span>')
            right_parts.append(f'<span class="ins">{b_seg}</span>')

    return " ".join(left_parts), " ".join(right_parts)


def _render_syntax_annotated(text: str, review_flags: list[dict]) -> str:
    sents = split_sentences(text)
    flagged_reasons: dict[int, list[str]] = {}
    for flag in review_flags:
        for idx in flag.get("sentence_indices", []):
            flagged_reasons.setdefault(idx, []).append(flag.get("message", "Review syntax"))

    rendered: list[str] = []
    for idx, sent in enumerate(sents):
        escaped = html.escape(sent)
        if idx in flagged_reasons:
            tip = html.escape(" | ".join(flagged_reasons[idx]))
            rendered.append(
                f'<span class="syntax-flag" title="{tip}">'
                f'<sup class="snum">S{idx + 1}</sup> {escaped}</span>'
            )
        else:
            rendered.append(f'<span class="s-ok"><sup class="snum">S{idx + 1}</sup> {escaped}</span>')
    return " ".join(rendered)


def generate_html_report(
    model: DocumentModel,
    config: HumaniserConfig,
    report_path: str | Path,
) -> Path:
    """Generate the interactive v3 Human Approval & Revision History HTML report.

    Explicitly separates:
      1. Mandatory Factual Validation Gate (hard pass/fail)
      2. Stylistic Quality Matrix (clarity, readability, coherence, grammar, conciseness, style)
      3. Experimental AI-Text Signals (informational only, with limitations disclaimer)
    """
    out = Path(report_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    targets = model.target_blocks
    count = len(targets)
    factual_passed_count = sum(1 for b in targets if b.factual_validation.get("passed", False))
    avg_q_before = (
        round(sum(b.stylistic_before.get("overall_score", 0.0) for b in targets) / count, 3)
        if count
        else 0.0
    )
    avg_q_after = (
        round(sum(b.stylistic_after.get("overall_score", 0.0) for b in targets) / count, 3)
        if count
        else 0.0
    )
    avg_sem = (
        round(sum(b.factual_validation.get("semantic_similarity", 0.0) for b in targets) / count, 2)
        if count
        else 0.0
    )

    initial_decisions: dict[str, dict[str, str]] = {}
    cards_html: list[str] = []

    for idx, block in enumerate(targets, start=1):
        revised_text = block.humanised_text or block.text
        left_diff, right_diff = _inline_word_diff(block.text, revised_text)
        fv = block.factual_validation or {}
        sb = block.stylistic_before or {}
        sa = block.stylistic_after or {}
        exp = block.experimental_signals or {}
        flags = sa.get("review_flags", block.review_flags)
        syntax_view = _render_syntax_annotated(revised_text, flags)

        fact_ok = bool(fv.get("passed", False))
        fact_badge = (
            '<span class="badge pass">FACTUAL: PASS</span>'
            if fact_ok
            else '<span class="badge fail">FACTUAL: BLOCKED (KEPT ORIGINAL)</span>'
        )
        default_status = block.approval_status if fact_ok else "kept_original"
        initial_decisions[block.block_id] = {
            "approval_status": default_status,
            "edited_text": revised_text,
        }

        fact_failures_html = ""
        if fv.get("failures"):
            items = "".join(f"<li>{html.escape(f)}</li>" for f in fv["failures"])
            fact_failures_html = f"<div class='warnings'><strong>Mandatory Factual Gate Failures:</strong><ul>{items}</ul></div>"

        review_box = ""
        if flags:
            f_items = "".join(
                f"<li><strong>[{html.escape(f.get('kind', 'review'))}]</strong> {html.escape(f.get('message', ''))}</li>"
                for f in flags
            )
            review_box = f"<div class='review-box'><strong>Stylistic Review Flags:</strong><ul>{f_items}</ul></div>"

        # Revision History table (all candidates & repair rounds)
        hist_rows = []
        for h in block.revision_history:
            hf = h.get("factual", {})
            hs = h.get("stylistic", {})
            st_lbl = "ACCEPTED" if h.get("accepted") else ("FACTUAL FAIL" if not hf.get("passed") else "DISCARDED")
            st_cls = "pass" if h.get("accepted") else ("fail" if not hf.get("passed") else "muted-badge")
            hist_rows.append(
                f"<tr>"
                f"<td>R{h.get('round_num', 0)}</td>"
                f"<td><code>{html.escape(str(h.get('candidate_id', '')))}</code></td>"
                f"<td><span class='badge {st_cls}'>{st_lbl}</span></td>"
                f"<td>{hs.get('overall_score', 0):.3f}</td>"
                f"<td>{hf.get('semantic_similarity', 0):.2f}</td>"
                f"<td>{html.escape(str(h.get('reason', '')))}</td>"
                f"</tr>"
            )
        hist_table = (
            "<table class='hist'><thead><tr><th>Round</th><th>Candidate</th><th>Outcome</th>"
            "<th>Style Q</th><th>Sem Sim</th><th>Reason</th></tr></thead>"
            f"<tbody>{''.join(hist_rows)}</tbody></table>"
            if hist_rows
            else "<p class='muted'>No candidate rounds recorded.</p>"
        )

        # Experimental signals (strictly separate, informational only)
        exp_html = ""
        if exp.get("enabled"):
            exp_html = (
                f"<div class='exp-box'>"
                f"<strong>Experimental Predictability Signal (Informational Only — Excluded from Optimisation):</strong> "
                f"Mean entropy: <b>{exp.get('predictability_score')}</b> &middot; "
                f"Cross-sentence variance: <b>{exp.get('predictability_variance')}</b> "
                f"<div class='muted'>{html.escape(exp.get('disclaimer', ''))}</div>"
                f"</div>"
            )

        # Interactive approval controls (disabled for factually-blocked paragraphs so rejected candidates cannot be exported!)
        if fact_ok:
            controls_html = f"""
            <div class="approve-bar" data-block="{html.escape(block.block_id)}">
              <label>Human Decision:</label>
              <button type="button" class="btn btn-approve" onclick="setDecision('{html.escape(block.block_id)}', 'approved')">Approve</button>
              <button type="button" class="btn btn-reject" onclick="setDecision('{html.escape(block.block_id)}', 'rejected')">Reject (Keep Original)</button>
              <span class="status-pill" id="status-{html.escape(block.block_id)}">{html.escape(default_status.upper())}</span>
            </div>
            """
        else:
            controls_html = (
                "<div class='approve-bar locked'>"
                "<strong>Locked to Original:</strong> Candidate failed mandatory factual validation and is blocked from export."
                "</div>"
            )

        cards_html.append(
            f"""
            <section class="card" id="card-{html.escape(block.block_id)}">
              <div class="card-head">
                <div>
                  <h3>Paragraph {idx} <span class="muted">({html.escape(block.block_id)})</span></h3>
                  <div class="sec-tag">Section: <b>{html.escape(block.section_title or 'Body')}</b> &middot; Protected XML: {'Yes' if block.has_protected_xml else 'No'}</div>
                </div>
                <div>{fact_badge}</div>
              </div>

              <div class="matrix-grid">
                <div class="m-cell"><span>Style Q</span><b>{sb.get('overall_score', 0):.3f} &rarr; {sa.get('overall_score', 0):.3f}</b></div>
                <div class="m-cell"><span>Clarity</span><b>{sa.get('clarity', 0):.2f}</b></div>
                <div class="m-cell"><span>Readability</span><b>{sa.get('readability', 0):.2f} (FK {sa.get('fk_grade', 0):.1f})</b></div>
                <div class="m-cell"><span>Coherence</span><b>{sa.get('coherence', 0):.2f}</b></div>
                <div class="m-cell"><span>Grammar</span><b>{sa.get('grammar', 0):.2f}</b></div>
                <div class="m-cell"><span>Conciseness</span><b>{sa.get('conciseness', 0):.2f}</b></div>
                <div class="m-cell"><span>Author Style</span><b>{sa.get('style_alignment', 0):.2f} (CV {sa.get('length_cv', 0):.2f})</b></div>
                <div class="m-cell"><span>Semantic Sim</span><b>{fv.get('semantic_similarity', 0):.2f} ({html.escape(str(fv.get('similarity_method', '')))})</b></div>
              </div>

              {fact_failures_html}
              {review_box}
              {exp_html}
              {controls_html}

              <div class="grid">
                <div class="col">
                  <div class="col-label">Original (Preserved Untouched in Source File)</div>
                  <p>{left_diff}</p>
                </div>
                <div class="col">
                  <div class="col-label">Proposed Replacement (Word Diff)</div>
                  <p>{right_diff}</p>
                </div>
              </div>

              <div class="syntax-panel">
                <div class="col-label">Sentence Syntax Inspection (amber = repeated consecutive syntax / AI list)</div>
                <p>{syntax_view}</p>
              </div>

              <details>
                <summary>Complete Revision History ({len(block.revision_history)} candidate evaluation(s))</summary>
                {hist_table}
              </details>
            </section>
            """
        )

    decisions_json = json.dumps(initial_decisions, ensure_ascii=False).replace("</", "<\\/")

    doc_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Document Humaniser v3 — Human Approval &amp; Quality Scorecard</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 24px; background: #f6f8fa; color: #1f2328; }}
  h1 {{ margin-bottom: 4px; }}
  .sub {{ color: #57606a; margin-bottom: 18px; }}
  .toolbar {{ display: flex; gap: 10px; align-items: center; background: #fff; border: 1px solid #d0d7de; padding: 12px 16px; border-radius: 8px; margin-bottom: 18px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 22px; }}
  .kpi {{ background: #fff; border: 1px solid #d0d7de; border-radius: 8px; padding: 14px; }}
  .kpi-val {{ font-size: 21px; font-weight: 700; color: #0969da; }}
  .kpi-lbl {{ font-size: 11px; color: #57606a; text-transform: uppercase; letter-spacing: 0.04em; }}
  .card {{ background: #fff; border: 1px solid #d0d7de; border-radius: 8px; padding: 16px; margin-bottom: 18px; }}
  .card-head {{ display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 10px; }}
  .card-head h3 {{ margin: 0 0 2px 0; }}
  .sec-tag {{ font-size: 12px; color: #57606a; }}
  .badge {{ padding: 3px 10px; border-radius: 12px; font-size: 12px; font-weight: 600; white-space: nowrap; }}
  .badge.pass {{ background: #dafbe1; color: #116329; }}
  .badge.fail {{ background: #ffebe9; color: #82071e; }}
  .badge.muted-badge {{ background: #eaeef2; color: #57606a; }}
  .matrix-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 8px; background: #f6f8fa; padding: 10px; border-radius: 6px; margin-bottom: 12px; font-size: 12px; }}
  .m-cell span {{ display: block; color: #57606a; font-size: 11px; }}
  .review-box {{ background: #fff8c5; border-left: 4px solid #bf8700; padding: 8px 12px; border-radius: 4px; font-size: 13px; margin-bottom: 10px; }}
  .warnings {{ background: #ffebe9; border-left: 4px solid #cf222e; padding: 8px 12px; border-radius: 4px; font-size: 13px; margin-bottom: 10px; }}
  .exp-box {{ background: #f0f6fc; border-left: 4px solid #0969da; padding: 8px 12px; border-radius: 4px; font-size: 12px; margin-bottom: 10px; }}
  .approve-bar {{ display: flex; gap: 10px; align-items: center; padding: 8px 12px; background: #f6f8fa; border: 1px solid #d0d7de; border-radius: 6px; margin-bottom: 12px; font-size: 13px; }}
  .approve-bar.locked {{ background: #ffebe9; border-color: #f3c1c6; color: #82071e; }}
  .btn {{ border: 1px solid #d0d7de; padding: 5px 12px; border-radius: 6px; cursor: pointer; font-weight: 600; font-size: 12px; background: #fff; }}
  .btn-approve:hover {{ background: #dafbe1; border-color: #1a7f37; }}
  .btn-reject:hover {{ background: #ffebe9; border-color: #cf222e; }}
  .btn-primary {{ background: #0969da; color: #fff; border-color: #0969da; }}
  .status-pill {{ font-weight: 700; font-size: 12px; padding: 2px 8px; border-radius: 10px; background: #eaeef2; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
  .col {{ background: #fafbfc; border: 1px solid #e1e4e8; border-radius: 6px; padding: 12px; line-height: 1.6; }}
  .syntax-panel {{ margin-top: 10px; background: #fff; border: 1px dashed #d0d7de; border-radius: 6px; padding: 10px 12px; line-height: 1.65; }}
  .col-label {{ font-size: 11px; font-weight: 700; text-transform: uppercase; color: #57606a; margin-bottom: 6px; }}
  .del {{ background: #ffebe9; color: #82071e; padding: 1px 2px; border-radius: 3px; text-decoration: line-through; }}
  .ins {{ background: #dafbe1; color: #116329; padding: 1px 2px; border-radius: 3px; }}
  .syntax-flag {{ background: #fff3b0; border-bottom: 2px solid #d97706; padding: 2px 4px; border-radius: 3px; }}
  .snum {{ font-size: 10px; color: #6e7781; font-weight: 700; margin-right: 2px; }}
  table.hist {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 12px; }}
  table.hist th, table.hist td {{ border: 1px solid #d0d7de; padding: 6px 8px; text-align: left; }}
  table.hist th {{ background: #f6f8fa; }}
  details {{ margin-top: 10px; font-size: 13px; }}
  .muted {{ color: #6e7781; font-size: 12px; }}
</style>
</head>
<body>
  <h1>Document Humaniser v3 — Human Approval &amp; Quality Scorecard</h1>
  <div class="sub">
    Source: <code>{html.escape(model.source_path)}</code> &middot;
    Write-back: <b>{html.escape(config.normalized_writeback_mode())}</b> &middot;
    Candidates: <b>{config.num_candidates}</b> &middot;
    Max Rounds: <b>{config.max_rounds}</b>
  </div>

  <div class="toolbar">
    <button type="button" class="btn btn-approve" onclick="approveAllValid()">Approve All Factually Valid</button>
    <button type="button" class="btn btn-reject" onclick="rejectAll()">Reject All</button>
    <button type="button" class="btn btn-primary" onclick="downloadDecisions()">Download approved_decisions.json</button>
    <span class="muted">Apply downloaded decisions via: <code>.venv/bin/python cli.py apply &lt;manifest.json&gt; --decisions approved_decisions.json</code></span>
  </div>

  <div class="kpis">
    <div class="kpi"><div class="kpi-val">{count}</div><div class="kpi-lbl">Target Paragraphs</div></div>
    <div class="kpi"><div class="kpi-val">{factual_passed_count}/{count}</div><div class="kpi-lbl">Factual Gate Passed</div></div>
    <div class="kpi"><div class="kpi-val">{avg_q_before:.3f} &rarr; {avg_q_after:.3f}</div><div class="kpi-lbl">Avg Stylistic Quality Q</div></div>
    <div class="kpi"><div class="kpi-val">{avg_sem:.2f}</div><div class="kpi-lbl">Avg Semantic Sim</div></div>
  </div>

  {"".join(cards_html)}

<script>
const decisions = {decisions_json};
function setDecision(bid, status) {{
  if (!decisions[bid]) return;
  decisions[bid].approval_status = status;
  const pill = document.getElementById('status-' + bid);
  if (pill) pill.textContent = status.toUpperCase();
}}
function approveAllValid() {{
  Object.keys(decisions).forEach(bid => {{
    if (decisions[bid].approval_status !== 'kept_original') setDecision(bid, 'approved');
  }});
}}
function rejectAll() {{
  Object.keys(decisions).forEach(bid => {{
    if (decisions[bid].approval_status !== 'kept_original') setDecision(bid, 'rejected');
  }});
}}
function downloadDecisions() {{
  const blob = new Blob([JSON.stringify({{ decisions }}, null, 2)], {{ type: 'application/json' }});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'approved_decisions.json';
  a.click();
}}
</script>
</body>
</html>
"""
    out.write_text(doc_html, encoding="utf-8")
    return out
