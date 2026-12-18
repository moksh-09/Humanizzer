"""Requirement 5 & 7: Diverse Unseen Multi-Domain Generalisation Suite (V3 vs V4.2, with/without StyleProfile).

Generates 5 unseen DOCX evaluation fixtures (zero FinBotics text, zero document-specific configuration):
1. 01_technical_report_unedited.docx — Unedited systems architecture report (hierarchical 1/2/2.1/2.2/3, tables, bullets, hyperlink, field, embedded image)
2. 02_research_paper_unedited.docx   — Unedited biomedical study (citations, stats, limitations, long sentences)
3. 03_business_memo_unedited.docx    — Unedited corporate operations review (AI buzzword triads, vague nouns, financial metrics, table)
4. 04_general_essay_unedited.docx    — Unedited general English essay (repetitive openers, monotone rhythm, passive filler)
5. 05_learnova_human_excerpt.docx    — Real reference prose extracted from Learnova IPD Group 1.pdf
"""

from __future__ import annotations

import base64
import json
import struct
import zlib
from pathlib import Path
from typing import Any

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches

from humaniser.config import HumaniserConfig
from humaniser.pipeline import HumaniserPipeline
from humaniser.review.approval import compute_summary_stats
from research.detector_eval.study import extract_pdf_reference_samples


def _make_tiny_png(path: Path) -> Path:
    """Create a valid 16x16 PNG image for embedded-figure preservation testing."""
    width, height = 16, 16
    raw = b"".join(b"\x00" + b"\x3b\x6e\xa5" * width for _ in range(height))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw)) + _chunk(b"IEND", b"")
    path.write_bytes(png)
    return path


def _add_hyperlink_and_field_paragraph(doc: Document, prefix: str, link_text: str, middle: str, field_text: str, suffix: str) -> None:
    p = doc.add_paragraph()
    p.add_run(prefix)

    hl = OxmlElement("w:hyperlink")
    hl.set(qn("w:anchor"), "arch_spec")
    hr = OxmlElement("w:r")
    ht = OxmlElement("w:t")
    ht.text = link_text
    hr.append(ht)
    hl.append(hr)
    p._p.append(hl)

    p.add_run(middle)

    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "REF Table2 \\h")
    fr = OxmlElement("w:r")
    ft = OxmlElement("w:t")
    ft.text = field_text
    fr.append(ft)
    fld.append(fr)
    p._p.append(fld)

    r_end = p.add_run(suffix)
    r_end.italic = False


def build_unseen_docx_corpus(out_dir: Path) -> dict[str, Path]:
    """Generate the 5 diverse unseen DOCX evaluation documents."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # ---- 1. Unedited Technical Engineering Report (with hierarchy, tables, bullets, hyperlink, field, embedded image) ----
    d1 = Document()
    d1.add_heading("Distributed Telemetry Ingestion Pipeline", level=0)
    d1.add_heading("List of Abbreviations", level=1)
    t_abbr = d1.add_table(rows=4, cols=2)
    for idx, (a, m) in enumerate([("Abbreviation", "Meaning"), ("SLA", "Service Level Agreement"), ("TLS", "Transport Layer Security"), ("HMAC", "Hash-based Message Authentication Code")]):
        t_abbr.cell(idx, 0).text = a
        t_abbr.cell(idx, 1).text = m

    d1.add_heading("Abstract", level=1)
    d1.add_paragraph(
        "In today's rapidly evolving cloud landscape, it is important to note that telemetry ingestion plays a crucial role in fleet monitoring. "
        "This report describes an ingestion service built with FastAPI, Redis, and PostgreSQL that handles 2,500 requests per second at /api/v2/ingest. "
        "The system is utilized to deliver seamless, robust, and scalable collection while keeping median latency below 19 ms."
    )

    d1.add_heading("1. System Architecture", level=1)
    d1.add_paragraph(
        "The ingestion service receives signed JSON payloads over TLS at /api/v2/ingest. "
        "The ingestion service verifies HMAC headers before placing events into Redis queues. "
        "The ingestion service rejects malformed packets in order to protect downstream workers."
    )
    d1.add_heading("1.1 Storage and Failover Design", level=2)
    _add_hyperlink_and_field_paragraph(
        d1,
        "Due to the fact that burst traffic can saturate disk writes, Redis buffers incoming records before PostgreSQL commits settled batches; see ",
        "FastAPI ingestion spec",
        " and ",
        "Table 2",
        " for exact SLA limits. If primary node heartbeats stop for 15 seconds, the coordinator must promote a standby replica automatically.",
    )
    # Bullet list + Table + Embedded PNG figure under subsection 1.1 (tests hierarchical rollup + XML preservation!)
    b1 = d1.add_paragraph("Edge gateways sign every telemetry batch with rotated HMAC keys.", style="List Bullet")
    _ = b1
    d1.add_paragraph("Dead-letter payloads archive to immutable cold storage after 3 retries.", style="List Bullet")
    t_sla = d1.add_table(rows=3, cols=3)
    for r_i, row in enumerate([("Component", "Role", "Target SLA"), ("Redis", "Hot session and burst queue buffer", "99.95%"), ("PostgreSQL", "Transactional ledger storage", "19 ms p50")]):
        for c_i, val in enumerate(row):
            t_sla.cell(r_i, c_i).text = val
    png_path = _make_tiny_png(out_dir / "_fig1_arch.png")
    fig_p = d1.add_paragraph()
    fig_p.add_run().add_picture(str(png_path), width=Inches(1.0))
    d1.add_paragraph("Figure 1: Telemetry ingestion and failover flow.")

    d1.add_heading("2. Evaluation and Limitations", level=1)
    d1.add_paragraph(
        "So far, the prototype has been tested only on single-region clusters and cannot yet perform cross-region active failover. "
        "At 2,500 requests per second, median latency stayed at 19 ms under sustained load, although disk compaction still causes brief tail spikes above 45 ms. "
        "Future work will extend replication across multi-region zones."
    )
    p1 = out_dir / "01_technical_report_unedited.docx"
    d1.save(str(p1))
    paths["technical_report"] = p1

    # ---- 2. Unedited Academic Research Paper ----
    d2 = Document()
    d2.add_heading("Plasma Biomarker Screening for Early Fibrosis", level=0)
    d2.add_heading("Abstract", level=1)
    d2.add_paragraph(
        "It is crucial to note that early detection of hepatic fibrosis plays a vital role in clinical hepatology. "
        "We evaluated a non-invasive plasma assay across n = 412 adult participants at 6 teaching hospitals between 2021 and 2023 (Chen et al., 2022). "
        "The assay achieved 91.4% sensitivity in Cohort A, although specificity declined in patients older than 75 years."
    )
    d2.add_heading("1. Methods", level=1)
    d2.add_paragraph(
        "Blood samples were collected from all n = 412 enrolled adult participants across six regional teaching hospitals during morning fasting visits before centrifugation at 3000 rpm and immediate frozen storage at minus eighty degrees Celsius for subsequent batch analysis (Chen et al., 2022). "
        "All assays were run in duplicate by laboratory staff who were blinded to treatment assignment in order to prevent observer bias during scoring."
    )
    d2.add_heading("2. Results", level=1)
    d2.add_paragraph(
        "The biomarker reached 91.4% sensitivity across Cohort A (p < 0.01). "
        "The biomarker showed 78.2% specificity among patients aged over 75 years. "
        "The biomarker remained stable across frozen storage intervals up to 180 days."
    )
    d2.add_heading("3. Limitations and Future Work", level=1)
    d2.add_paragraph(
        "At its current stage, this screening protocol remains an investigational prototype and is not approved for routine clinical triage. "
        "Because specificity drops in older adults with renal impairment, prospective multi-centre trials are required before hospital deployment."
    )
    p2 = out_dir / "02_research_paper_unedited.docx"
    d2.save(str(p2))
    paths["research_paper"] = p2

    # ---- 3. Unedited Corporate Business Operations Memo ----
    d3 = Document()
    d3.add_heading("Q3 Regional Supply Chain and SLA Review", level=0)
    d3.add_heading("1. Executive Summary", level=1)
    d3.add_paragraph(
        "Furthermore, it can be noted that our fulfilment network delivers seamless, robust, and scalable logistics for enterprise buyers. "
        "Annual recurring revenue grew 18.4% to 3.8 million USD in Q3 while customer churn remained at 2.1%. "
        "This ensures that various aspects of regional distribution stay competitive in order to protect operating margins."
    )
    d3.add_heading("2. Regional Operations", level=1)
    d3.add_paragraph(
        "North American hubs processed 42,000 wholesale shipments during the third fiscal quarter. "
        "European warehouses fulfilled 31,500 regional retail orders within the same reporting period. "
        "Asian distribution centres dispatched 28,900 container lots under revised carrier contracts."
    )
    d3.add_heading("3. Risk Controls and Compliance", level=1)
    d3.add_paragraph(
        "Due to the fact that port congestion increased warehouse overtime by 22%, regional managers must audit carrier detention invoices weekly. "
        "Regional branches cannot approve wire transfers above 25,000 USD without treasury sign-off. "
        "When monthly uptime drops below 99.9%, enterprise accounts receive a 10% service credit."
    )
    p3 = out_dir / "03_business_memo_unedited.docx"
    d3.save(str(p3))
    paths["business_memo"] = p3

    # ---- 4. Unedited General English Essay ----
    d4 = Document()
    d4.add_heading("Urban Bus Electrification and Grid Readiness", level=0)
    d4.add_heading("1. Introduction", level=1)
    d4.add_paragraph(
        "In essence, urban transit electrification plays a pivotal role in lowering municipal air pollution. "
        "Electric buses cut downtown tailpipe emissions quickly, but municipal depots require costly transformer upgrades that can delay fleet rollouts by 18 months. "
        "Moreover, it is worth noting that planners must coordinate various aspects of utility schedules in order to avoid depot bottlenecks."
    )
    d4.add_heading("2. Grid Capacity Constraints", level=1)
    d4.add_paragraph(
        "The transit agency collects smart-card boarding logs across fourteen dense commuter corridors every weekday. "
        "The transit agency estimates that regional storage capacity must reach 140 GWh by 2030 to balance evening charging peaks. "
        "The transit agency faces higher demand charges whenever fleets plug in simultaneously after 7 PM."
    )
    d4.add_heading("3. Phased Transition Policy", level=1)
    d4.add_paragraph(
        "Staggered overnight charging schedules were adopted by three pilot depots during winter operations. "
        "Peak transformer loads were reduced by 27% without cancelling early-morning commuter departures. "
        "Because phased upgrades spread capital spending across four budget cycles, mid-sized cities avoid emergency substation surcharges."
    )
    p4 = out_dir / "04_general_essay_unedited.docx"
    d4.save(str(p4))
    paths["general_essay"] = p4

    # ---- 5. Optional Archived Reference Excerpt (skipped cleanly when archive absent) ----
    pdf_path = Path("research/archive/reference_fixtures/Learnova IPD Group 1.pdf")
    if pdf_path.exists():
        d5 = Document()
        d5.add_heading("Learnova Reference Report Excerpt", level=0)
        d5.add_heading("1. Selected Body Paragraphs", level=1)
        samples = extract_pdf_reference_samples(pdf_path, max_paragraphs=4)
        for s in samples:
            d5.add_paragraph(s.text)
        p5 = out_dir / "05_learnova_human_excerpt.docx"
        d5.save(str(p5))
        paths["learnova_reference"] = p5

    return paths


def _summarize_run(label: str, engine: str, profile_name: str, res) -> dict[str, Any]:
    targets = res.model.target_blocks
    n = max(len(targets), 1)
    st = compute_summary_stats(targets)
    q_before = round(sum(b.stylistic_before.get("overall_score", 0.0) for b in targets) / n, 3)
    q_after = round(sum(b.stylistic_after.get("overall_score", 0.0) for b in targets) / n, 3)
    iss_before = round(sum(b.stylistic_before.get("issue_density_per_100w", 0.0) for b in targets) / n, 2)
    iss_after = round(sum(b.stylistic_after.get("issue_density_per_100w", 0.0) for b in targets) / n, 2)
    rt = res.runtime_metrics or res.api_usage.get("runtime_metrics") or {}
    return {
        "doc": label,
        "engine": engine,
        "style_profile": profile_name,
        "target_paragraphs": len(targets),
        "proposed": st["proposed_replacements"],
        "uncertain": st["uncertain_candidates"],
        "retained_triage": st["retained_by_triage"],
        "retained_no_gain": st["retained_no_quality_gain"],
        "retained_all_rejected": st["retained_all_candidates_rejected"],
        "rejected_cands_eval": st["total_rejected_candidates_evaluated"],
        "q_before": q_before,
        "q_after": q_after,
        "q_delta": round(q_after - q_before, 3),
        "issues_before_100w": iss_before,
        "issues_after_100w": iss_after,
        "section_findings": len(res.model.section_findings),
        "document_findings": len(res.model.document_findings),
        "api_calls": res.api_usage.get("calls_made", 0),
        "cache_hits": res.api_usage.get("cache_hits", 0),
        "elapsed_s": rt.get("elapsed_seconds", 0.0),
        "peak_mem_mb": rt.get("peak_memory_mb", 0.0),
        "manifest": str(res.manifest_json),
        "report_html": str(res.report_html),
    }


def run_generalisation_suite(
    *,
    backend: str = "gemini",
    max_calls_per_doc: int = 30,
    out_root: Path = Path("data/eval_runs"),
) -> dict[str, Any]:
    """Execute controlled V3 vs V4.2 and NoProfile vs StyleProfile runs on diverse unseen DOCX fixtures."""
    docs = build_unseen_docx_corpus(Path("data/eval_docs"))
    out_root.mkdir(parents=True, exist_ok=True)
    learnova_prof = Path("research/archive/reference_fixtures/learnova_style_profile.json")
    prof_str = str(learnova_prof) if learnova_prof.exists() else None

    plan: list[tuple[str, Path, str, str | None, str]] = [
        # V3 vs V4.2 direct head-to-head on diverse unedited documents (zero doc-specific config!)
        ("technical_report", docs["technical_report"], "v3", None, "academic"),
        ("technical_report", docs["technical_report"], "v4", None, "academic"),
        ("research_paper", docs["research_paper"], "v4", None, "academic"),
        ("research_paper", docs["research_paper"], "v4", prof_str, "academic"),
        ("business_memo", docs["business_memo"], "v3", None, "business"),
        ("business_memo", docs["business_memo"], "v4", None, "business"),
        ("general_essay", docs["general_essay"], "v4", None, "general"),
        ("general_essay", docs["general_essay"], "v4", prof_str, "general"),
    ]
    if "learnova_reference" in docs:
        plan.append(("learnova_reference", docs["learnova_reference"], "v4", None, "academic"))

    finbotics_path = Path("/Users/mokshmathukia/Downloads/FinBotics_IPD_III_Report_Humanised-v3.humanized.docx")
    if finbotics_path.exists():
        plan.append(("finbotics_regression", finbotics_path, "v4", None, "academic"))

    results: list[dict[str, Any]] = []
    for doc_label, doc_path, eng, style_p, dom in plan:
        prof_tag = "learnova_profile" if style_p else "no_profile"
        run_tag = f"{doc_label}_{eng}_{prof_tag}"
        cfg = HumaniserConfig.from_preset(
            engine=eng,  # type: ignore[arg-type]
            domain=dom,  # type: ignore[arg-type]
            llm_backend=backend,  # type: ignore[arg-type]
            num_candidates=2,
            max_rounds=2,
            max_document_api_calls=max_calls_per_doc,
            require_human_approval=True,
            style_profile_path=style_p,
            verify_api_preflight=(len(results) == 0 and backend == "gemini"),
            use_nli=(eng == "v4"),
            use_embeddings=True,
        )
        out_docx = out_root / f"{run_tag}.docx"
        pipe = HumaniserPipeline(cfg)
        res = pipe.process_document(doc_path, output_path=out_docx, generate_report=True)
        row = _summarize_run(doc_label, eng, prof_tag, res)
        results.append(row)
        print(
            f"  [{run_tag}] targets={row['target_paragraphs']} proposed={row['proposed']} "
            f"unc={row['uncertain']} triage_keep={row['retained_triage']} no_gain={row['retained_no_gain']} "
            f"rej={row['retained_all_rejected']} Q={row['q_before']}->{row['q_after']} "
            f"iss={row['issues_before_100w']}->{row['issues_after_100w']} "
            f"secF={row['section_findings']} docF={row['document_findings']} "
            f"calls={row['api_calls']}({row['cache_hits']}c) {row['elapsed_s']}s {row['peak_mem_mb']}MB",
            flush=True,
        )

    summary_path = out_root / "generalisation_summary.json"
    summary_path.write_text(json.dumps({"runs": results}, indent=2), encoding="utf-8")
    return {"summary_path": str(summary_path), "runs": results}


if __name__ == "__main__":
    run_generalisation_suite(backend="gemini", max_calls_per_doc=30)
