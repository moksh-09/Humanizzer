"""Phase 12: Interactive Human Approval HTML Report with Propositions, Entity Audit, Section & Document Findings."""

from __future__ import annotations

import difflib
import html
import json
from pathlib import Path
from typing import Any

from humaniser.config import HumaniserConfig
from humaniser.review.approval import compute_summary_stats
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
    *,
    api_usage: dict[str, Any] | None = None,
) -> Path:
    """Generate interactive HTML approval & full V3/V4 diagnostic report."""
    out = Path(report_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    targets = model.target_blocks
    count = len(targets)
    usage = api_usage or {}
    stats = compute_summary_stats(targets)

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

    # Section-level & Document-level findings banners (Phases 9 & 10)
    sec_findings_html = ""
    if model.section_findings:
        rows = "".join(
            f"<li><strong>[{html.escape(str(f.get('section', '')))} &middot; {html.escape(str(f.get('kind', '')))}]</strong> "
            f"{html.escape(str(f.get('message', '')))} <span class='muted'>(conf={f.get('confidence', '-')})</span></li>"
            for f in model.section_findings
        )
        sec_findings_html = f"<section class='card'><h3>Section-Level Consistency Findings ({len(model.section_findings)})</h3><ul>{rows}</ul></section>"

    doc_findings_html = ""
    if model.document_findings:
        rows = "".join(
            f"<li><strong>[{html.escape(str(f.get('severity', 'info')).upper())} &middot; {html.escape(str(f.get('kind', '')))}]</strong> "
            f"{html.escape(str(f.get('message', '')))} <span class='muted'>(conf={f.get('confidence', '-')})</span></li>"
            for f in model.document_findings
        )
        doc_findings_html = f"<section class='card'><h3>Global Document Consistency &amp; Integrity Findings ({len(model.document_findings)})</h3><ul>{rows}</ul></section>"

    # Requirement 3 & 7: Complete Document Coverage Panel (separates Proposed/Approved/Exported & Short vs Unsupported Formatting)
    coverage_html = ""
    cov_sum = (model.document_coverage or {}).get("summary") or {}
    if cov_sum:
        mod_c = cov_sum.get("content_actually_modified", {})
        short_c = cov_sum.get("content_excluded_short_content", {"blocks": 0, "words": 0, "pct_of_words": 0.0})
        fmt_c = cov_sum.get("content_excluded_unsupported_formatting", {"blocks": 0, "words": 0, "pct_of_words": 0.0})
        sec_cov_rows = "".join(
            f"<tr><td>{html.escape(str(sec))}</td>"
            f"<td>{d['analysed_blocks']} ({d['analysed_words']}w)</td>"
            f"<td>{d['eligible_blocks']} ({d['eligible_words']}w)</td>"
            f"<td>{d['modified_blocks']}p / {d.get('approved_blocks', 0)}a / {d.get('exported_blocks', 0)}e</td>"
            f"<td>{d['protected_blocks']} ({d['protected_words']}w)</td>"
            f"<td>{d['manual_review_items']}</td>"
            f"<td>{d.get('excluded_short_blocks', 0)} ({d.get('excluded_short_words', 0)}w)</td>"
            f"<td>{d.get('excluded_formatting_blocks', 0)} ({d.get('excluded_formatting_words', 0)}w)</td></tr>"
            for sec, d in (model.document_coverage.get("by_section") or {}).items()
        )
        coverage_html = (
            "<section class='card'>"
            "<h3>Document Coverage Summary (Complete Accounting — No Forced Rewriting)</h3>"
            "<table class='hist'><thead><tr><th>Coverage Category</th><th>Blocks / Tables</th><th>Words</th><th>Share of Total Words</th></tr></thead><tbody>"
            f"<tr><td><b>Content analysed</b></td><td>{cov_sum['content_analysed']['paragraphs']} paragraphs + {cov_sum['content_analysed']['tables']} tables</td><td>{cov_sum['content_analysed']['words']}</td><td>100.0%</td></tr>"
            f"<tr><td><b>Eligible for editing</b></td><td>{cov_sum['content_eligible_for_editing']['paragraphs']} blocks</td><td>{cov_sum['content_eligible_for_editing']['words']}</td><td>{cov_sum['content_eligible_for_editing']['pct_of_words']}%</td></tr>"
            f"<tr><td><b>Proposed modifications</b></td><td>{mod_c.get('proposed_paragraphs', mod_c.get('paragraphs', 0))} blocks</td><td>{mod_c.get('proposed_words', mod_c.get('words', 0))}</td><td>{mod_c.get('pct_of_total_words', 0.0)}%</td></tr>"
            f"<tr><td><b>Human-approved modifications</b></td><td>{mod_c.get('human_approved_paragraphs', mod_c.get('approved_paragraphs', 0))} blocks</td><td>{mod_c.get('human_approved_words', 0)}</td><td>—</td></tr>"
            f"<tr><td><b>Final exported modifications</b></td><td>{mod_c.get('final_exported_paragraphs', 0)} blocks</td><td>{mod_c.get('final_exported_words', 0)}</td><td>{mod_c.get('pct_exported_of_total_words', 0.0)}%</td></tr>"
            f"<tr><td><b>Intentionally protected</b></td><td>{cov_sum['content_intentionally_protected']['paragraphs']} paragraphs + {cov_sum['content_intentionally_protected']['tables']} tables</td><td>{cov_sum['content_intentionally_protected']['words']}</td><td>{cov_sum['content_intentionally_protected']['pct_of_words']}%</td></tr>"
            f"<tr><td><b>Requiring manual review</b></td><td>{cov_sum['content_requiring_manual_review']['paragraph_blocks']} blocks + {cov_sum['content_requiring_manual_review']['table_cell_advisories']} table cells</td><td>{cov_sum['content_requiring_manual_review']['words']}</td><td>—</td></tr>"
            f"<tr><td><b>Excluded (short content)</b></td><td>{short_c['blocks']} blocks</td><td>{short_c['words']}</td><td>{short_c['pct_of_words']}%</td></tr>"
            f"<tr><td><b>Excluded (unsupported formatting)</b></td><td>{fmt_c['blocks']} blocks</td><td>{fmt_c['words']}</td><td>{fmt_c['pct_of_words']}%</td></tr>"
            "</tbody></table>"
            "<details><summary>Coverage Breakdown by Section</summary>"
            "<table class='hist'><thead><tr><th>Section</th><th>Analysed</th><th>Eligible</th><th>Mod (Prop/Appr/Exp)</th><th>Protected</th><th>Manual Review</th><th>Short Excl</th><th>Fmt Excl</th></tr></thead>"
            f"<tbody>{sec_cov_rows}</tbody></table></details>"
            "</section>"
        )

    # Requirement 5: Read-Only Table Content Review Advisories
    table_review_html = ""
    if model.table_review_findings:
        t_rows = "".join(
            f"<li><strong>[Table {int(f['table_index']) + 1} R{int(f['row_index']) + 1}C{int(f['col_index']) + 1} &middot; {html.escape(str(f['kind']))}]</strong> "
            f"{html.escape(str(f['recommendation']))} "
            f"<div class='muted'>Cell: &ldquo;{html.escape(str(f['cell_preview']))}&rdquo;</div></li>"
            for f in model.table_review_findings
        )
        table_review_html = (
            f"<section class='card'><h3>Table Content Review Advisories ({len(model.table_review_findings)} Read-Only Recommendations)</h3>"
            f"<p class='muted'>Protected table structures are never automatically rewritten; review these prose-heavy cells manually in Word.</p>"
            f"<ul>{t_rows}</ul></section>"
        )

    initial_decisions: dict[str, dict[str, str]] = {}
    cards_html: list[str] = []

    for idx, block in enumerate(targets, start=1):
        revised_text = block.humanised_text or block.text
        left_diff, right_diff = _inline_word_diff(block.text, revised_text)
        fv = block.factual_validation or {}
        vrep = block.validation_report or {}
        sb = block.stylistic_before or {}
        sa = block.stylistic_after or {}
        exp = block.experimental_signals or {}
        ep = block.edit_plan or {}
        sg = block.semantic_graph or {}
        flags = sa.get("review_flags", block.review_flags)
        syntax_view = _render_syntax_annotated(revised_text, flags)

        gate_status = vrep.get("overall") or fv.get("status") or ("pass" if fv.get("passed", False) else "fail")
        is_changed = revised_text.strip() != block.text.strip()
        fact_ok = gate_status != "fail" and bool(fv.get("passed", False))
        ret_label = block.retention_reason or ("proposed" if is_changed else "kept_original")

        if not is_changed:
            if ret_label == "triage_keep":
                fact_badge = '<span class="badge muted-badge">RETAINED: TRIAGE KEEP (0 CALLS)</span>'
            elif ret_label == "all_candidates_rejected":
                fact_badge = f'<span class="badge fail">RETAINED: ALL {block.rejected_candidates_count} CANDIDATE(S) REJECTED</span>'
            else:
                fact_badge = '<span class="badge muted-badge">RETAINED: ORIGINAL STRONGEST</span>'
        elif gate_status == "pass":
            fact_badge = '<span class="badge pass">PROPOSED: VALIDATION PASS</span>'
        elif gate_status == "uncertain":
            fact_badge = '<span class="badge warn-badge">PROPOSED: UNCERTAIN (HUMAN REVIEW)</span>'
        else:
            fact_badge = '<span class="badge fail">BLOCKED (KEPT ORIGINAL)</span>'

        default_status = block.approval_status if (fact_ok and is_changed) else "kept_original"
        initial_decisions[block.block_id] = {
            "approval_status": default_status,
            "edited_text": revised_text,
        }

        # Triage banner
        triage_html = ""
        if ep:
            triage_html = (
                f"<div class='triage-bar'>Triage: <b>{html.escape(str(ep.get('level', '-')).upper())}</b> "
                f"&middot; Issue density: <b>{ep.get('issue_density_per_100w', 0)}/100w</b> "
                f"&middot; {html.escape('; '.join(ep.get('reasons', [])))}</div>"
            )

        # Factual failures & uncertain warnings
        fact_failures_html = ""
        if fv.get("failures"):
            items = "".join(f"<li>{html.escape(f)}</li>" for f in fv["failures"])
            fact_failures_html = f"<div class='warnings'><strong>Mandatory Gate Failures:</strong><ul>{items}</ul></div>"

        uncertain_html = ""
        u_reasons = vrep.get("uncertain_reasons") or fv.get("uncertain_reasons") or []
        u_diags = vrep.get("uncertainty_diagnostics") or []
        if u_diags:
            u_items = "".join(
                f"<li><strong>[{html.escape(str(d.get('cause', 'uncertain')))} &middot; {html.escape(str(d.get('target', '')))}]</strong> "
                f"{html.escape(str(d.get('detail', '')))}</li>"
                for d in u_diags
            )
            uncertain_html = f"<div class='review-box'><strong>Uncertain Validation Flags &amp; Attributed Causes (Verify Before Approving):</strong><ul>{u_items}</ul></div>"
        elif u_reasons:
            u_items = "".join(f"<li>{html.escape(u)}</li>" for u in u_reasons)
            uncertain_html = f"<div class='review-box'><strong>Uncertain Validation Flags (Verify Before Approving):</strong><ul>{u_items}</ul></div>"

        # Contradictions & missing/unsupported claims panel (Phase 12)
        claims_html = ""
        pres = vrep.get("preserved_claims", [])
        miss = vrep.get("missing_claims", [])
        unsup = vrep.get("unsupported_claims", [])
        contras = vrep.get("contradictions", [])
        if pres or miss or unsup or contras or sg.get("propositions"):
            prop_rows = "".join(
                f"<li><code>{html.escape(str(p.get('prop_id')))}</code> "
                f"[<b>{html.escape(str(p.get('modality')))}</b>"
                f"{' &middot; NEGATED' if p.get('negated') else ''}] "
                f"{html.escape(str(p.get('text', '')))}</li>"
                for p in sg.get("propositions", [])
            )
            miss_rows = "".join(f"<li class='err-txt'>MISSING: {html.escape(m)}</li>" for m in miss)
            unsup_rows = "".join(f"<li class='err-txt'>UNSUPPORTED: {html.escape(u)}</li>" for u in unsup)
            contra_rows = "".join(f"<li class='err-txt'>CONTRADICTION: {html.escape(c)}</li>" for c in contras)
            ent_rows = "".join(
                f"<tr><td><code>{html.escape(str(e.get('entity')))}</code></td>"
                f"<td>{html.escape(str(e.get('level', '')).upper())}</td>"
                f"<td>{e.get('expected', '-')} &rarr; {e.get('actual', '-')}</td>"
                f"<td>{html.escape(str(e.get('status', '')).upper())} ({html.escape(str(e.get('detail', '')))})</td></tr>"
                for e in vrep.get("entity_audit", [])
            )
            ent_tbl = (
                "<table class='hist'><thead><tr><th>Entity</th><th>Protection Level</th><th>Count</th><th>Audit</th></tr></thead>"
                f"<tbody>{ent_rows}</tbody></table>"
                if ent_rows
                else ""
            )
            claims_html = (
                f"<details><summary>Semantic Propositions ({len(sg.get('propositions', []))}) &amp; Entity Validation Audit</summary>"
                f"<ul>{prop_rows}{miss_rows}{unsup_rows}{contra_rows}</ul>{ent_tbl}</details>"
            )

        review_box = ""
        if flags:
            f_items = "".join(
                f"<li><strong>[{html.escape(f.get('kind', 'review'))}]</strong> {html.escape(f.get('message', ''))}</li>"
                for f in flags
            )
            review_box = f"<div class='review-box'><strong>Stylistic Review Flags:</strong><ul>{f_items}</ul></div>"

        # Complete Revision History
        hist_rows = []
        for h in block.revision_history:
            hf = h.get("factual", {})
            hs = h.get("stylistic", {})
            hstatus = hf.get("status", "pass" if hf.get("passed") else "fail")
            st_lbl = "ACCEPTED" if h.get("accepted") else (f"GATE:{hstatus.upper()}" if hstatus != "pass" else "DISCARDED")
            st_cls = "pass" if h.get("accepted") else ("fail" if hstatus == "fail" else "muted-badge")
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

        exp_html = ""
        if exp.get("enabled"):
            exp_html = (
                f"<div class='exp-box'>"
                f"<strong>Experimental Predictability Signal (Informational Only — Excluded from Optimisation):</strong> "
                f"Mean entropy: <b>{exp.get('predictability_score')}</b> &middot; "
                f"Variance: <b>{exp.get('predictability_variance')}</b> "
                f"<div class='muted'>{html.escape(exp.get('disclaimer', ''))}</div>"
                f"</div>"
            )

        if fact_ok and is_changed:
            controls_html = f"""
            <div class="approve-bar" data-block="{html.escape(block.block_id)}">
              <label>Human Decision:</label>
              <button type="button" class="btn btn-approve" onclick="setDecision('{html.escape(block.block_id)}', 'approved')">Approve</button>
              <button type="button" class="btn btn-reject" onclick="setDecision('{html.escape(block.block_id)}', 'rejected')">Reject (Keep Original)</button>
              <span class="status-pill" id="status-{html.escape(block.block_id)}">{html.escape(default_status.upper())}</span>
            </div>
            """
        elif not is_changed:
            controls_html = (
                f"<div class='approve-bar'>"
                f"<strong>Original Retained:</strong> {html.escape(ret_label)} "
                f"(rejected candidates evaluated: {block.rejected_candidates_count})."
                f"</div>"
            )
        else:
            controls_html = (
                "<div class='approve-bar locked'>"
                "<strong>Locked to Original:</strong> Candidate failed mandatory validation and is blocked from export."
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

              {triage_html}

              <div class="matrix-grid">
                <div class="m-cell"><span>Style Q (Provisional)</span><b>{sb.get('overall_score', 0):.3f} &rarr; {sa.get('overall_score', 0):.3f}</b></div>
                <div class="m-cell"><span>Defect-Free / Pos Quality</span><b>{sa.get('defect_free_score', 1.0):.2f} / {sa.get('positive_quality_score', 0.0):.2f}</b></div>
                <div class="m-cell"><span>Issue Density</span><b>{sb.get('issue_density_per_100w', 0):.1f} &rarr; {sa.get('issue_density_per_100w', 0):.1f}/100w</b></div>
                <div class="m-cell"><span>Clarity</span><b>{sa.get('clarity', 0):.2f}</b></div>
                <div class="m-cell"><span>Coherence (Discourse)</span><b>{sa.get('coherence', 0):.2f}</b></div>
                <div class="m-cell"><span>Readability (Diagnostic)</span><b>{sa.get('readability', 0):.2f} (FK {sa.get('fk_grade', 0):.1f})</b></div>
                <div class="m-cell"><span>Grammar (Diagnostic)</span><b>{sa.get('grammar', 0):.2f}</b></div>
                <div class="m-cell"><span>Semantic Sim</span><b>{fv.get('semantic_similarity', 0):.2f} ({html.escape(str(fv.get('similarity_method', '')))})</b></div>
              </div>

              {fact_failures_html}
              {uncertain_html}
              {review_box}
              {exp_html}
              {controls_html}

              <div class="grid">
                <div class="col">
                  <div class="col-label">Original (Source File Untouched)</div>
                  <p>{left_diff}</p>
                </div>
                <div class="col">
                  <div class="col-label">Proposed Text (Word Diff)</div>
                  <p>{right_diff}</p>
                </div>
              </div>

              <div class="syntax-panel">
                <div class="col-label">Sentence Syntax Inspection</div>
                <p>{syntax_view}</p>
              </div>

              {claims_html}

              <details>
                <summary>Complete Revision History ({len(block.revision_history)} evaluation(s))</summary>
                {hist_table}
              </details>
            </section>
            """
        )

    decisions_json = json.dumps(initial_decisions, ensure_ascii=False).replace("</", "<\\/")
    rt = usage.get("runtime_metrics") or {}
    rt_str = (
        f" | {rt.get('elapsed_seconds', 0):.1f}s | peak {rt.get('peak_memory_mb', 0):.0f} MB"
        if rt
        else ""
    )
    api_summary = (
        f"{usage.get('calls_made', 0)} calls ({usage.get('cache_hits', 0)} cached / budget {usage.get('budget_limit', config.max_document_api_calls)}{rt_str})"
    )

    doc_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Document Humaniser ({html.escape(config.engine.upper())}) — Human Approval &amp; Semantic Audit Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 24px; background: #f6f8fa; color: #1f2328; }}
  h1 {{ margin-bottom: 4px; }}
  .sub {{ color: #57606a; margin-bottom: 18px; }}
  .toolbar {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; background: #fff; border: 1px solid #d0d7de; padding: 12px 16px; border-radius: 8px; margin-bottom: 18px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); gap: 12px; margin-bottom: 20px; }}
  .kpi {{ background: #fff; border: 1px solid #d0d7de; border-radius: 8px; padding: 14px; }}
  .kpi-val {{ font-size: 19px; font-weight: 700; color: #0969da; }}
  .kpi-lbl {{ font-size: 11px; color: #57606a; text-transform: uppercase; letter-spacing: 0.04em; }}
  .card {{ background: #fff; border: 1px solid #d0d7de; border-radius: 8px; padding: 16px; margin-bottom: 18px; }}
  .card-head {{ display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 10px; }}
  .card-head h3 {{ margin: 0 0 2px 0; }}
  .sec-tag {{ font-size: 12px; color: #57606a; }}
  .triage-bar {{ font-size: 12px; background: #eef4fb; color: #0b3d91; padding: 6px 10px; border-radius: 6px; margin-bottom: 10px; }}
  .badge {{ padding: 3px 10px; border-radius: 12px; font-size: 12px; font-weight: 600; white-space: nowrap; }}
  .badge.pass {{ background: #dafbe1; color: #116329; }}
  .badge.warn-badge {{ background: #fff8c5; color: #7d4e00; }}
  .badge.fail {{ background: #ffebe9; color: #82071e; }}
  .badge.muted-badge {{ background: #eaeef2; color: #57606a; }}
  .matrix-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(135px, 1fr)); gap: 8px; background: #f6f8fa; padding: 10px; border-radius: 6px; margin-bottom: 12px; font-size: 12px; }}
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
  .err-txt {{ color: #82071e; font-weight: 600; }}
  table.hist {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 12px; }}
  table.hist th, table.hist td {{ border: 1px solid #d0d7de; padding: 6px 8px; text-align: left; }}
  table.hist th {{ background: #f6f8fa; }}
  details {{ margin-top: 10px; font-size: 13px; }}
  .muted {{ color: #6e7781; font-size: 12px; }}
</style>
</head>
<body>
  <h1>Document Humaniser ({html.escape(config.engine.upper())}) — Human Approval &amp; Semantic Audit</h1>
  <div class="sub">
    Source: <code>{html.escape(model.source_path)}</code> &middot;
    Engine: <b>{html.escape(config.engine)}</b> &middot;
    Edit Mode: <b>{html.escape(config.edit_mode)}</b> &middot;
    Entity Protection: <b>{html.escape(config.entity_protection_mode)}</b> &middot;
    Write-back: <b>{html.escape(config.normalized_writeback_mode())}</b> &middot;
    API Usage: <b>{html.escape(api_summary)}</b>
  </div>

  <div class="toolbar">
    <button type="button" class="btn btn-approve" onclick="approveAllValid()">Approve All Valid</button>
    <button type="button" class="btn btn-reject" onclick="rejectAll()">Reject All</button>
    <button type="button" class="btn btn-primary" onclick="downloadDecisions()">Download approved_decisions.json</button>
    <span class="muted">Apply via: <code>.venv/bin/python cli.py apply &lt;manifest.json&gt; --decisions approved_decisions.json</code></span>
  </div>

  <div class="kpis">
    <div class="kpi"><div class="kpi-val">{stats['total_target_paragraphs']}</div><div class="kpi-lbl">Target Paragraphs</div></div>
    <div class="kpi"><div class="kpi-val">{stats['proposed_replacements']} ({stats['human_approved']} approved)</div><div class="kpi-lbl">Proposed Replacements</div></div>
    <div class="kpi"><div class="kpi-val">{stats['uncertain_candidates']}</div><div class="kpi-lbl">Uncertain (Human Review)</div></div>
    <div class="kpi"><div class="kpi-val">{stats['retained_by_triage']}</div><div class="kpi-lbl">Retained by Triage</div></div>
    <div class="kpi"><div class="kpi-val">{stats['retained_no_quality_gain']}</div><div class="kpi-lbl">Retained (No Gain)</div></div>
    <div class="kpi"><div class="kpi-val">{stats['retained_all_candidates_rejected']} ({stats['total_rejected_candidates_evaluated']} cands)</div><div class="kpi-lbl">Retained (All Rejected)</div></div>
    <div class="kpi"><div class="kpi-val">{avg_q_before:.3f} &rarr; {avg_q_after:.3f}</div><div class="kpi-lbl">Avg Style Q</div></div>
    <div class="kpi"><div class="kpi-val">{len(model.section_findings)} / {len(model.document_findings)}</div><div class="kpi-lbl">Section / Doc Flags</div></div>
  </div>

  {coverage_html}
  {table_review_html}
  {doc_findings_html}
  {sec_findings_html}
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
