"""V4 Hierarchical Semantic Editing Engine tests, Phase 13 regressions, and architectural isolation checks."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from docx import Document

from eval.decomposition_audit import run_decomposition_accuracy_audit
from eval.fault_injector import run_fault_injection_benchmark
from eval.heldout_fault_benchmark import (
    build_fresh_unseen_split,
    run_heldout_validator_benchmark,
)
from eval.nli_calibration_benchmark import (
    build_split_c_directional_zero_touch,
    evaluate_nli_thresholds,
)
from humaniser.config import HumaniserConfig
from humaniser.engine.editor_v4 import edit_paragraph_v4
from humaniser.engine.triage import triage_paragraph
from humaniser.ingest.docx_reader import read_docx
from humaniser.llm.provider import DiskResponseCache, LLMProvider, PreflightResult
from humaniser.pipeline import HumaniserPipeline
from humaniser.protect.masker import (
    count_literal_occurrences,
    mask_protected_spans,
    validate_protected_entities,
)
from humaniser.quality.document_validator import (
    validate_document_globally,
    verify_exported_docx_integrity,
)
from humaniser.quality.factual import validate_factual_consistency
from humaniser.quality.matrix import evaluate_stylistic_quality
from humaniser.quality.metrics import analyze_review_flags
from humaniser.quality.proposition_validator import validate_propositions
from humaniser.quality.section_validator import validate_sections
from humaniser.review.approval import apply_approval_manifest, compute_summary_stats
from humaniser.semantic.context import build_context_packs
from humaniser.semantic.graph import build_semantic_graph, compare_semantic_graphs
from humaniser.structure.models import ContextPack
from humaniser.style.profile import StyleProfile


class ScriptedV4LLM(LLMProvider):
    name = "mock:gemini-3.5-flash-lite"

    def __init__(self, responses: list[str], *, cache_dir: Path | None = None) -> None:
        cache = DiskResponseCache(cache_dir or ".tmp_v4_cache", enabled=cache_dir is not None)
        super().__init__(cache=cache)
        self._responses = list(responses)
        self.calls = 0

    def preflight_check(self) -> PreflightResult:
        return PreflightResult(True, self.name, "gemini-3.5-flash-lite", True, True, "OK")

    def _call(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> str | None:
        self.calls += 1
        return self._responses.pop(0) if self._responses else None


def test_default_engine_remains_v3_and_v4_flags_off_by_default() -> None:
    cfg = HumaniserConfig()
    assert cfg.engine == "v3"
    assert cfg.entity_protection_mode == "category_aware"
    assert cfg.max_document_api_calls == 80
    assert cfg.enable_llm_judge is False
    assert cfg.enable_llm_summaries is False
    assert cfg.enable_llm_decomposition is False


def test_category_aware_entity_protection_strict_semantic_and_overlap_fix() -> None:
    # 1. Overlap bug fix: PDF inside PDF.js must NOT be double-counted!
    text = "PDF.js reads a PDF directly. Another PDF is scanned."
    assert count_literal_occurrences(text, "PDF") == 2
    assert count_literal_occurrences(text, "PDF.js") == 1

    # 2. Legitimate SEMANTIC consolidation (2x PDF.js -> 1x PDF.js) PASSES under category_aware, FAILS under strict
    orig = "PDF.js parses digital invoices at 300 dpi. PDF.js also returns x-y coordinates (Patel et al., 2023)."
    masked = mask_protected_spans(orig)
    assert masked.entities["PDF.js"].level == "semantic"
    assert masked.entities["300 dpi"].level == "strict"
    assert masked.entities["(Patel et al., 2023)"].level == "strict"

    consolidated = "PDF.js parses digital invoices at 300 dpi and returns x-y coordinates (Patel et al., 2023)."
    assert validate_protected_entities(orig, consolidated, masked, mode="category_aware").status == "pass"
    assert validate_protected_entities(orig, consolidated, masked, mode="strict").status == "fail"

    # 3. FinBotics p_0082 plural inflection ('PDFs' -> 'PDF files') PASSES under category_aware
    p82_orig = "With digital PDFs, this task is simpler. Direct PDF extraction avoids extra work."
    p82_cand = "With digital PDF files, this task is simpler. Direct PDF extraction avoids extra work."
    m82 = mask_protected_spans(p82_orig)
    assert validate_protected_entities(p82_orig, p82_cand, m82, mode="category_aware").status == "pass"

    # 4. FinBotics p_0066 substitution ('PDFs' -> 'PDF.js files') FAILS
    p66_orig = "Computer-generated PDFs contain selectable text, and PDF.js reads x-y positions."
    p66_bad = "Computer-generated PDF.js files contain selectable text, and PDF.js reads x-y positions."
    m66 = mask_protected_spans(p66_orig)
    assert validate_protected_entities(p66_orig, p66_bad, m66, mode="category_aware").status == "fail"

    # 5. Accidental duplication ('PDF.js—PDF.js') FAILS
    dup = "PDF.js—PDF.js parses digital invoices at 300 dpi and returns x-y coordinates (Patel et al., 2023)."
    assert validate_protected_entities(orig, dup, masked, mode="category_aware").status == "fail"

    # 6. STRICT numerical modification (300 dpi -> 600 dpi) FAILS even under category_aware
    bad_num = "PDF.js parses digital invoices at 600 dpi and returns x-y coordinates (Patel et al., 2023)."
    assert validate_protected_entities(orig, bad_num, masked, mode="category_aware").status == "fail"


def test_semantic_decomposer_and_graph_preserve_dependencies_and_detect_flips() -> None:
    cfg = HumaniserConfig(engine="v4", use_nli=False, use_embeddings=False)
    orig = (
        "Because digital PDFs store selectable text, FinBotics skips OCR. "
        "At its current stage, the system remains a college prototype and must flag low-confidence rows."
    )
    g_orig = build_semantic_graph(orig, section_title="5. Methodology", config=cfg)
    # Atomic clause decomposition splits: causal clause, main clause, limitation predicate, requirement predicate
    assert len(g_orig.propositions) == 4
    assert any(p.modality == "limitation" for p in g_orig.propositions.values())
    assert any(p.modality == "requirement" for p in g_orig.propositions.values())
    assert any(r.rel_type == "cause" and r.src_id != r.dst_id for r in g_orig.relations)
    assert all(r.src_id != r.dst_id for r in g_orig.relations)

    # Flipped graph dropping limitation and cause -> detected by compare_semantic_graphs
    broken = "Although digital PDFs store text, FinBotics runs OCR. The system is production ready."
    g_bad = build_semantic_graph(broken, section_title="5. Methodology", config=cfg)
    diff = compare_semantic_graphs(g_orig, g_bad)
    assert diff.has_blocking_changes


def test_fault_injection_meets_provisional_recall_and_false_rejection_targets() -> None:
    # Live local DeBERTa-v3 NLI + all-MiniLM-L6-v2 embeddings on all 18 Phase 13 fault/paraphrase cases
    res = run_fault_injection_benchmark(
        validator_mode="v4", use_nli=True, use_embeddings=True, entity_mode="category_aware"
    )
    assert res["fault_recall"] >= 0.90, f"Fault recall {res['fault_recall']} < 0.90: {res['details']}"
    assert res["false_rejection_rate"] <= 0.10, f"FRR {res['false_rejection_rate']} > 0.10: {res['details']}"


def test_triage_keeps_satisfactory_paragraph_unchanged_with_zero_api_calls() -> None:
    cfg = HumaniserConfig(engine="v4", llm_backend="gemini", use_nli=False, use_embeddings=False)
    clean_para = (
        "We built FinBotics to speed up manual invoice entry. "
        "Digital PDFs bypass OCR completely. "
        "Scanned bills pass through OpenCV before PaddleOCR extracts text coordinates at 300 dpi."
    )
    plan, q = triage_paragraph(clean_para, section_title="1. Introduction", config=cfg, profile=StyleProfile())
    assert plan.level == "keep"
    assert plan.call_budget == 0

    llm = ScriptedV4LLM(["Should never be called"])
    pack = ContextPack("p_0001", "1. Introduction", "Motivates solution.")
    res = edit_paragraph_v4(
        clean_para,
        context_pack=pack,
        config=cfg,
        llm=llm,
        profile=StyleProfile(),
        recent_families=[],
        doc_opener_counts=Counter(),
    )
    assert llm.calls == 0
    assert res.final_text == clean_para
    assert res.accepted_revision is False


def test_v4_context_cache_idempotence_and_section_document_validators(tmp_path: Path) -> None:
    doc = Document()
    doc.add_heading("1. Introduction", level=1)
    doc.add_paragraph(
        "The system ingests PDF files through /api/v1/extract. "
        "The system validates file signatures, MIME headers, and page counts before queuing jobs. "
        "The system exports normalized records into TallyPrime XML envelopes."
    )
    doc.add_heading("2. Methodology", level=1)
    doc.add_paragraph(
        "As described in Section 9, OpenCV removes tilt before PaddleOCR extracts bounding boxes at 300 dpi. "
        "The pipeline exports validated invoices as Tally XML and TallyPrime XML."
    )
    doc.add_paragraph(
        "As described in Section 9, OpenCV removes tilt before PaddleOCR extracts bounding boxes at 300 dpi. "
        "The pipeline exports validated invoices as Tally XML and TallyPrime XML."
    )
    src = tmp_path / "inconsistent.docx"
    doc.save(str(src))

    cfg = HumaniserConfig(
        engine="v4",
        llm_backend="none",
        verify_api_preflight=False,
        use_nli=False,
        use_embeddings=False,
        cache_dir=str(tmp_path / "cache"),
        require_human_approval=False,
    )
    model = read_docx(src, cfg)
    packs = build_context_packs(model, cfg)
    assert len(packs) == 3

    # Section validator catches repeated explanation, mixed Tally XML/TallyPrime XML, and invalid Section 9 ref!
    sec_flags = validate_sections(model, cfg)
    sec_kinds = {f["kind"] for f in sec_flags}
    assert "repeated_explanation" in sec_kinds
    assert "terminology_inconsistency" in sec_kinds
    assert "invalid_section_reference" in sec_kinds

    # Document validator catches global terminology drift & exact duplicate paragraph
    doc_flags = validate_document_globally(model, cfg)
    doc_kinds = {f["kind"] for f in doc_flags}
    assert "global_terminology_drift" in doc_kinds
    assert "duplicate_paragraph" in doc_kinds

    # Repeated processing idempotence with persistent disk cache
    out1 = tmp_path / "run1.docx"
    out2 = tmp_path / "run2.docx"
    cache_dir = tmp_path / "llm_cache"
    good_rewrite = (
        "Through /api/v1/extract, the ingestion service accepts PDF uploads and checks file signatures, "
        "MIME headers, and page counts before queuing work. Validated records export into TallyPrime XML envelopes."
    )
    cfg_cached = HumaniserConfig(
        engine="v4",
        llm_backend="gemini",
        num_candidates=1,
        max_rounds=0,
        verify_api_preflight=False,
        use_nli=False,
        use_embeddings=False,
        cache_dir=str(cache_dir),
        require_human_approval=False,
    )
    llm1 = ScriptedV4LLM([good_rewrite, good_rewrite, good_rewrite], cache_dir=cache_dir)
    r1 = HumaniserPipeline(cfg_cached, llm=llm1).process_document(src, out1)
    assert r1.output_docx is not None and r1.output_docx.exists()
    # Post-export integrity check passes cleanly (zero paragraph count drift, zero leaked placeholders)
    integ = verify_exported_docx_integrity(src, r1.output_docx, r1.manifest_json)
    assert integ == []

    # Second run with same cache makes ZERO new LLM calls!
    llm2 = ScriptedV4LLM([], cache_dir=cache_dir)
    r2 = HumaniserPipeline(cfg_cached, llm=llm2).process_document(src, out2)
    assert llm2.calls == 0
    assert r2.output_docx is not None


def test_architectural_isolation_editing_never_imports_detector_research() -> None:
    """Build-failing guardrail: NO file under humaniser/ may import research/."""
    root = Path(__file__).resolve().parents[1] / "humaniser"
    for py_file in root.rglob("*.py"):
        src = py_file.read_text(encoding="utf-8")
        assert "research.detector_eval" not in src, f"Forbidden import in {py_file}"
        assert "from research" not in src and "import research" not in src, f"Forbidden import in {py_file}"


def test_v41_identity_validation_and_ocr_punctuation_hyphen_counting() -> None:
    """Regression for p_0066 ('OCR.') and p_0087 ('OCR-only'): identical text must ALWAYS pass."""
    cfg = HumaniserConfig(engine="v4", use_nli=False, use_embeddings=False)

    # 1. Trailing sentence period ("OCR.") and hyphenated compound ("OCR-only")
    p66 = "For digital PDFs, FinBotics extracts selectable text directly and does not run OCR."
    p87 = "Traditional OCR-only tools struggle when lighting degrades scan clarity."
    assert count_literal_occurrences(p66, "OCR") == 1
    assert count_literal_occurrences(p87, "OCR") == 1
    # Overlap guard still prevents matching "PDF" inside "PDF.js"
    assert count_literal_occurrences("PDF.js parses PDF files.", "PDF") == 1
    assert count_literal_occurrences("PDF.js parses PDF files.", "PDF.js") == 1

    # 2. Identity validation passes across entity validator, factual validator, and proposition validator
    for sample in (p66, p87):
        masked = mask_protected_spans(sample)
        ev = validate_protected_entities(sample, sample, masked, mode="category_aware")
        assert ev.status == "pass" and not ev.failures and not ev.uncertain_reasons
        fv = validate_factual_consistency(sample, sample, masked, "1. Introduction", cfg)
        assert fv.passed and fv.status == "pass"
        vrep, _ = validate_propositions(sample, sample, masked, section_title="1. Introduction", config=cfg)
        assert vrep.overall == "pass"
        assert not [g for g in vrep.gates if g.status == "fail"]
        assert not vrep.uncertain_reasons


def test_v41_atomic_decomposition_coordinated_predicates_and_zero_self_loops() -> None:
    """True atomic extraction: shared-subject coordinated predicates, multi-actor clauses, and zero self-loops."""
    cfg = HumaniserConfig(engine="v4", use_nli=False, use_embeddings=False)
    multi = (
        "PDF.js reads digital PDFs and extracts x-y coordinates, "
        "while OpenCV cleans scans before PaddleOCR detects text."
    )
    g = build_semantic_graph(multi, section_title="5. Methodology", config=cfg)
    assert len(g.propositions) == 4
    # Shared subject propagated onto coordinated predicate
    prop_texts = [p.text for p in g.propositions.values()]
    assert any("PDF.js" in t and "reads" in t for t in prop_texts)
    assert any("PDF.js" in t and "extracts" in t for t in prop_texts)
    assert any("OpenCV" in t for t in prop_texts)
    assert any("PaddleOCR" in t for t in prop_texts)
    # Zero self-referencing edges anywhere
    assert all(r.src_id != r.dst_id for r in g.relations)
    assert any(r.rel_type == "contrast" and r.status == "resolved" for r in g.relations)
    assert any(r.rel_type == "sequence" and r.status == "resolved" for r in g.relations)

    # Bare coordinating "and" in a technical noun list must NOT invent logical relations
    noun_list = "Small firms receive bills, shop receipts, and GST invoices every week."
    g_list = build_semantic_graph(noun_list, section_title="1. Introduction", config=cfg)
    assert len(g_list.propositions) == 1
    assert g_list.relations == []


def test_v41_sentence_aligned_nli_avoids_long_paragraph_collapse_and_catches_contradictions() -> None:
    """Sentence-aligned NLI passes valid paraphrases of long paragraphs while still rejecting contradictions."""
    cfg = HumaniserConfig(engine="v4", use_nli=True, use_embeddings=True)
    long_orig = (
        "This report documents FinBotics, an automated invoice extraction system built for small Indian businesses. "
        "Businesses receive documents as PDFs, mobile photos, and scanned receipts that must be entered into accounting software. "
        "Manual entry takes significant time and frequently introduces GSTIN and total errors. "
        "Because digital PDFs contain selectable text, PDF.js reads coordinates directly and skips OCR. "
        "For scanned images, OpenCV corrects tilt before PaddleOCR extracts text fields. "
        "FinBotics validates GST totals and flags low-confidence invoices for human review."
    )
    masked = mask_protected_spans(long_orig)

    # 1. Identical long paragraph -> PASS
    rep_same, _ = validate_propositions(long_orig, long_orig, masked, section_title="Abstract", config=cfg)
    assert rep_same.overall == "pass"

    # 2. Clean faithful paraphrase -> MUST PASS (no whole-paragraph NLI collapse!)
    faithful_para = (
        "This report presents FinBotics, an automated invoice extraction system designed for small Indian businesses. "
        "Firms receive bills as PDFs, phone photos, and scanned receipts that require entry into accounting software. "
        "Typing those records by hand is slow and often creates GSTIN and total mistakes. "
        "Since digital PDFs already hold selectable text, PDF.js extracts coordinates directly without running OCR. "
        "When handling scanned images, OpenCV fixes tilt before PaddleOCR detects text fields. "
        "FinBotics checks GST totals and marks low-confidence invoices for manual review."
    )
    rep_good, _ = validate_propositions(long_orig, faithful_para, masked, section_title="Abstract", config=cfg)
    failed_ev = [g.evidence for g in rep_good.gates if g.status == "fail"]
    assert rep_good.overall in ("pass", "uncertain"), f"Valid paraphrase falsely rejected: {failed_ev}"
    assert rep_good.overall == "pass", f"Expected clean pass on faithful paraphrase, got {rep_good.overall}: {rep_good.uncertain_reasons}"

    # 3. Direct contradiction (claims PDF.js runs OCR on digital PDFs) -> MUST FAIL
    contradicted = long_orig.replace(
        "PDF.js reads coordinates directly and skips OCR.",
        "PDF.js converts every digital PDF into an image and always runs OCR.",
    )
    rep_bad, _ = validate_propositions(long_orig, contradicted, masked, section_title="Abstract", config=cfg)
    assert rep_bad.overall == "fail"


def test_v41_global_abbreviation_extraction_from_tables_and_deduplicated_warnings(tmp_path: Path) -> None:
    """Abbreviations defined in DOCX tables, headings, or text must suppress false/repeated warnings."""
    doc = Document()
    doc.add_heading("List of Abbreviations", level=1)
    tbl = doc.add_table(rows=4, cols=2)
    rows_data = [
        ("Abbreviation", "Meaning"),
        ("OCR", "Optical Character Recognition"),
        ("GST", "Goods and Services Tax"),
        ("PDF", "Portable Document Format"),
    ]
    for r_idx, (abbr, meaning) in enumerate(rows_data):
        tbl.cell(r_idx, 0).text = abbr
        tbl.cell(r_idx, 1).text = meaning

    doc.add_heading("1. Introduction", level=1)
    doc.add_paragraph(
        "Our pipeline converts PDF invoices with OCR and validates GST totals using Structured Query Language (SQL). "
        "It also computes XYZQ scores for internal audits."
    )
    doc.add_heading("2. Methodology", level=1)
    doc.add_paragraph(
        "During evaluation, OCR accuracy and GST extraction were verified alongside XYZQ metrics and XYZQ thresholds."
    )
    src = tmp_path / "abbr_glossary.docx"
    doc.save(str(src))

    cfg = HumaniserConfig(engine="v4", use_nli=False, use_embeddings=False)
    model = read_docx(src, cfg)
    global_abbrs = model.metadata.get("abbreviations", {})
    for expected in ("OCR", "GST", "PDF", "SQL"):
        assert expected in global_abbrs, f"Missing {expected} from extracted glossary: {global_abbrs}"

    findings = validate_sections(model, cfg)
    abbr_findings = [f for f in findings if f["kind"] == "unexplained_abbreviation"]
    flagged_tokens = [f["message"] for f in abbr_findings]
    # Defined abbreviations (OCR, GST, PDF, SQL) produce ZERO warnings
    for defined in ("OCR", "GST", "PDF", "SQL"):
        assert not any(defined in d for d in flagged_tokens), f"False warning for defined {defined}: {flagged_tokens}"
    # Truly undefined XYZQ (used 3 times across 2 sections) is reported ONCE, not repeatedly
    xyzq_warnings = [d for d in flagged_tokens if "XYZQ" in d]
    assert len(xyzq_warnings) == 1


def test_v41_technical_enumerations_not_penalized_as_rhetorical_triads() -> None:
    """Legitimate technical enumerations must not trigger rhetorical triad penalties."""
    cfg = HumaniserConfig(engine="v4", use_nli=False, use_embeddings=False)
    tech_list = (
        "Small firms process bills, shop receipts, and GST invoices, then export CSV, Excel, or TallyPrime XML. "
        "OpenCV checks blur, brightness, contrast, and tilt before extraction."
    )
    tech_flags = analyze_review_flags(tech_list, tech_list, "5. Methodology", cfg)
    assert not any(f["kind"] == "three_part_list" for f in tech_flags)
    q_tech = evaluate_stylistic_quality(tech_list, tech_list, "5. Methodology", cfg, StyleProfile())
    assert q_tech.issue_density_per_100w == 0.0

    ai_buzz = "The platform delivers seamless, robust, and scalable automation for modern teams."
    buzz_flags = analyze_review_flags(ai_buzz, ai_buzz, "1. Introduction", cfg)
    assert any(f["kind"] == "three_part_list" for f in buzz_flags)


def test_v41_candidate_to_validation_consistency_and_reconciled_summary_stats(tmp_path: Path) -> None:
    """Validation status must match the actual selected text, and summary stats must reconcile 100%."""
    doc = Document()
    doc.add_heading("1. Introduction", level=1)
    # Block 1: genuinely clean -> triage=keep
    doc.add_paragraph(
        "We built FinBotics to speed up manual invoice entry. "
        "Digital PDFs bypass OCR completely. "
        "Scanned bills pass through OpenCV before PaddleOCR extracts text coordinates at 300 dpi."
    )
    # Block 2: repetitive opener triggers edit, but scripted LLM returns factually broken candidates -> retained (all rejected)
    doc.add_paragraph(
        "The system validates invoice totals at 300 dpi. "
        "The system logs OCR errors locally. "
        "The system exports approved files to TallyPrime XML."
    )
    # Block 3: repetitive opener triggers edit, scripted LLM returns faithful improvement -> proposed replacement
    doc.add_paragraph(
        "The pipeline reads incoming files via /api/v1/extract. "
        "The pipeline checks MIME headers before queuing jobs. "
        "The pipeline records validation latency in milliseconds."
    )
    # Block 4: repetitive opener triggers edit, scripted LLM returns low-overlap paraphrase with NLI off -> uncertain_review
    doc.add_paragraph(
        "The worker queues batch jobs via /api/v1/jobs. "
        "The worker retries failed HTTP calls automatically. "
        "The worker writes status snapshots to disk."
    )
    src = tmp_path / "consistency.docx"
    doc.save(str(src))

    broken_cand = (
        "Our cloud engine validates invoice totals at 600 dpi and skips TallyPrime XML completely."
    )
    improved_cand = (
        "Through /api/v1/extract, the pipeline reads incoming files and checks MIME headers before queuing jobs. "
        "It also records validation latency in milliseconds."
    )
    uncertain_cand = (
        "Batch jobs enter the worker via /api/v1/jobs, where failed HTTP calls retry automatically. "
        "Every cycle saves status snapshots to disk."
    )

    cfg = HumaniserConfig(
        engine="v4",
        llm_backend="gemini",
        num_candidates=1,
        max_rounds=0,
        verify_api_preflight=False,
        use_nli=False,
        use_embeddings=False,
        cache_dir=str(tmp_path / "cache"),
        require_human_approval=True,
    )
    # Block 2 -> broken_cand, Block 3 -> improved_cand, Block 4 -> uncertain_cand
    llm = ScriptedV4LLM([broken_cand, improved_cand, uncertain_cand], cache_dir=tmp_path / "cache")
    res = HumaniserPipeline(cfg, llm=llm).process_document(src, tmp_path / "out.docx")
    manifest = json.loads(res.manifest_json.read_text(encoding="utf-8"))

    blocks_by_idx = manifest["blocks"]
    assert len(blocks_by_idx) == 4

    # Block 1: retained by triage
    b0 = blocks_by_idx[0]
    assert b0["retention_reason"] == "triage_keep"
    assert b0["proposed_text"] == b0["original_text"]
    assert b0["validation_report"]["overall"] == "pass"

    # Block 2: all candidates rejected -> selected text IS original, so top-level validation is PASS (consistent with selected text!),
    # while rejected_candidates_count >= 1 and retention_reason == "all_candidates_rejected"
    b1 = blocks_by_idx[1]
    assert b1["retention_reason"] == "all_candidates_rejected"
    assert b1["rejected_candidates_count"] >= 1
    assert b1["proposed_text"] == b1["original_text"]
    assert b1["validation_report"]["overall"] == "pass"
    assert b1["factual_validation"]["passed"] is True

    # Block 3: valid proposed replacement
    b2 = blocks_by_idx[2]
    assert b2["retention_reason"] == "proposed"
    assert b2["proposed_text"] != b2["original_text"]
    assert b2["validation_report"]["overall"] == "pass"

    # Block 4: uncertain candidate flagged for human verification
    b3 = blocks_by_idx[3]
    assert b3["retention_reason"] == "uncertain_review"
    assert b3["validation_report"]["overall"] == "uncertain"

    # Reconciled summary_stats sum EXACTLY to total_target_paragraphs
    stats = manifest["summary_stats"]
    assert stats["total_target_paragraphs"] == 4
    assert stats["retained_by_triage"] == 1
    assert stats["retained_all_candidates_rejected"] == 1
    assert stats["proposed_replacements"] == 1
    assert stats["uncertain_candidates"] == 1
    assert stats["retained_no_quality_gain"] == 0
    assert stats["retained_other"] == 0
    assert stats["human_approved"] == 0
    assert stats["total_rejected_candidates_evaluated"] >= 1
    assert (
        stats["retained_by_triage"]
        + stats["retained_no_quality_gain"]
        + stats["retained_all_candidates_rejected"]
        + stats["retained_other"]
        + stats["uncertain_candidates"]
        + stats["proposed_replacements"]
    ) == stats["total_target_paragraphs"]
    assert compute_summary_stats(res.model.target_blocks) == stats


def test_v42_hierarchical_section_aggregation_rolls_up_subsections_bullets_and_tables(tmp_path: Path) -> None:
    """Parent sections must automatically aggregate descendant subsections (even mis-styled), bullets, and tables."""
    doc = Document()
    doc.add_heading("Abstract", level=1)
    doc.add_paragraph(
        "Our platform uses FastAPI, Redis, and PostgreSQL to process 2,500 events per second reliably."
    )
    doc.add_heading("3. Methodology and Architecture", level=1)
    doc.add_paragraph("The system separates ingestion from durable ledger writes across layered modules.")
    # Deliberately mis-styled as Heading 1 despite dotted number '3.1' — hierarchy must still roll up!
    doc.add_heading("3.1 Storage Layer", level=1)
    doc.add_paragraph("FastAPI validates webhook signatures before queuing payloads.", style="List Bullet")
    tbl = doc.add_table(rows=3, cols=2)
    tbl.cell(0, 0).text, tbl.cell(0, 1).text = "Component", "Role"
    tbl.cell(1, 0).text, tbl.cell(1, 1).text = "Redis", "In-memory burst buffer"
    tbl.cell(2, 0).text, tbl.cell(2, 1).text = "PostgreSQL", "Transactional ledger store"

    src = tmp_path / "hier.docx"
    doc.save(str(src))
    cfg = HumaniserConfig(engine="v4", use_nli=False, use_embeddings=False)
    model = read_docx(src, cfg)

    sub_bullets = [b for b in model.blocks if b.block_type == "list_item"]
    assert sub_bullets and sub_bullets[0].section_path == ["3. Methodology and Architecture", "3.1 Storage Layer"]
    tbl_meta = model.metadata.get("section_tables", [])
    assert tbl_meta and tbl_meta[0]["section_path"] == ["3. Methodology and Architecture", "3.1 Storage Layer"]

    # Abstract entities FastAPI (bullet), Redis & PostgreSQL (table under 3.1) all resolve under parent Methodology!
    findings = validate_document_globally(model, cfg)
    assert not any(f["kind"] == "abstract_methodology_gap" for f in findings), f"Unexpected gap: {findings}"


def test_v42_non_saturated_quality_calibration_and_provisional_label() -> None:
    """Distinguish defect-free prose from saturated 1.00 perfection and label scores provisional."""
    cfg = HumaniserConfig(engine="v4", use_nli=False, use_embeddings=False)
    plain = (
        "Kafka buffers burst telemetry from 12,000 field gateways. "
        "When traffic spikes, workers scale horizontally without dropping packets. "
        "Settled batches flush to PostgreSQL every 60 seconds."
    )
    flawed = (
        "In today's rapidly evolving landscape, it is important to note that this system plays a crucial role. "
        "The system is utilized to leverage seamless, robust, and scalable things in order to process data. "
        "The system is designed to handle various aspects."
    )
    q_plain = evaluate_stylistic_quality(plain, plain, "3. Architecture", cfg, StyleProfile())
    q_flawed = evaluate_stylistic_quality(flawed, flawed, "1. Introduction", cfg, StyleProfile())

    assert q_plain.calibration_status == "provisional_uncalibrated"
    assert q_plain.defect_free_score >= 0.95
    assert q_plain.overall_score < 0.98  # No trivial 1.00 ceiling saturation!
    assert q_flawed.overall_score < 0.78
    assert q_plain.overall_score > q_flawed.overall_score + 0.12


def test_v42_repair_convergence_early_stopping_strict_budget_and_runtime_telemetry(tmp_path: Path) -> None:
    """Repair loop must stop early on non-improving/duplicate rounds and never exceed user max_document_api_calls."""
    doc = Document()
    doc.add_heading("1. Overview", level=1)
    for i in range(3):
        doc.add_paragraph(
            f"The worker validates batch {i + 1} headers via /api/v2/ingest. "
            f"The worker stores batch {i + 1} records locally. "
            f"The worker emits batch {i + 1} metrics every 60 seconds."
        )
    src = tmp_path / "budget.docx"
    doc.save(str(src))

    # 1. Strict user cap test: max_document_api_calls=2 must NEVER be exceeded on a 3-paragraph doc!
    cfg_cap = HumaniserConfig(
        engine="v4",
        llm_backend="gemini",
        num_candidates=2,
        max_rounds=2,
        max_document_api_calls=2,
        verify_api_preflight=False,
        use_nli=False,
        use_embeddings=False,
        cache_dir=str(tmp_path / "cap_cache"),
    )
    llm_cap = ScriptedV4LLM(["cand1", "cand2", "cand3", "cand4", "cand5"], cache_dir=tmp_path / "cap_cache")
    res = HumaniserPipeline(cfg_cap, llm=llm_cap).process_document(src, tmp_path / "out.docx")
    assert llm_cap.calls <= 2
    assert res.api_usage["budget_limit"] == 2
    assert res.runtime_metrics["elapsed_seconds"] >= 0.0
    assert res.runtime_metrics["peak_memory_mb"] > 0.0

    # 2. Repair convergence early stopping: if R1 produces an equivalent/non-improving valid candidate, skip R2!
    orig_p = (
        "The service validates incoming files at /api/v2/ingest. "
        "The service checks signatures before queuing jobs. "
        "The service logs latency in milliseconds."
    )
    same_q_cand = (
        "The service validates incoming files at /api/v2/ingest. "
        "The service checks signatures before queuing tasks. "
        "The service logs latency in milliseconds."
    )
    cfg_conv = HumaniserConfig(
        engine="v4",
        llm_backend="gemini",
        num_candidates=1,
        max_rounds=2,
        verify_api_preflight=False,
        use_nli=False,
        use_embeddings=False,
    )
    llm_conv = ScriptedV4LLM([same_q_cand, same_q_cand, "should_never_be_called_r2"])
    pack = ContextPack("p_0001", "1. Overview", "System overview.")
    edit_res = edit_paragraph_v4(
        orig_p,
        context_pack=pack,
        config=cfg_conv,
        llm=llm_conv,
        profile=StyleProfile(),
        recent_families=[],
        doc_opener_counts=Counter(),
    )
    assert llm_conv.calls == 2  # R0 (1 call) + R1 (1 call, duplicate -> early stop; R2 never called!)
    assert edit_res.final_text == orig_p


def test_v42_heldout_zero_touch_split_b_meets_recall_and_frr_targets() -> None:
    """Strictly zero-touch 24-case multi-domain Split B meets provisional recall >=0.90 and FRR <=0.10."""
    res = run_heldout_validator_benchmark(
        validator_mode="v4",
        use_nli=True,
        use_embeddings=True,
        entity_mode="category_aware",
        cases=build_fresh_unseen_split(),
    )
    assert res["fault_recall"] >= 0.90, f"Split B recall {res['fault_recall']} < 0.90"
    assert res["false_rejection_rate"] <= 0.10, f"Split B FRR {res['false_rejection_rate']} > 0.10"


def test_v42_visible_hyperlink_field_and_image_preserved_on_approved_export(tmp_path: Path) -> None:
    """End-to-end DOCX read -> approved write-back -> integrity check preserves hyperlinks, fields, bullets & images."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    doc = Document()
    doc.add_heading("1. Design", level=1)
    p = doc.add_paragraph()
    p.add_run("The worker reads payloads; see ")
    hl = OxmlElement("w:hyperlink")
    hl.set(qn("w:anchor"), "spec")
    hr = OxmlElement("w:r")
    ht = OxmlElement("w:t")
    ht.text = "API Spec"
    hr.append(ht)
    hl.append(hr)
    p._p.append(hl)
    p.add_run(" and ")
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "REF T1 \\h")
    fr = OxmlElement("w:r")
    ft = OxmlElement("w:t")
    ft.text = "Table 1"
    fr.append(ft)
    fld.append(fr)
    p._p.append(fld)
    p.add_run(". The worker validates tokens. The worker logs retries.")

    doc.add_paragraph("Bullet item preserved intact.", style="List Bullet")
    src = tmp_path / "rich.docx"
    doc.save(str(src))

    cfg = HumaniserConfig(
        engine="v4",
        llm_backend="gemini",
        num_candidates=1,
        max_rounds=0,
        verify_api_preflight=False,
        use_nli=False,
        use_embeddings=False,
        require_human_approval=True,
    )
    # Full visible text MUST include "API Spec" and "Table 1"!
    m = read_docx(src, cfg)
    assert "API Spec" in m.target_blocks[0].text and "Table 1" in m.target_blocks[0].text

    rewritten = (
        "Incoming payloads enter the worker for token validation and retry logging; "
        "consult API Spec and Table 1 for details."
    )
    llm = ScriptedV4LLM([rewritten])
    res = HumaniserPipeline(cfg, llm=llm).process_document(src, tmp_path / "staged.docx")
    manifest = json.loads(res.manifest_json.read_text(encoding="utf-8"))
    bid = manifest["blocks"][0]["block_id"]
    dec_path = tmp_path / "decisions.json"
    dec_path.write_text(
        json.dumps({"decisions": {bid: {"approval_status": "approved", "edited_text": rewritten}}}),
        encoding="utf-8",
    )
    out_docx, stats = apply_approval_manifest(res.manifest_json, output_path=tmp_path / "approved.docx", decisions_path=dec_path)
    assert stats["approved_applied"] == 1
    assert stats["integrity_errors"] == []
    assert verify_exported_docx_integrity(src, out_docx, manifest_path=None, writeback_mode="replace") == []


def test_v43_directional_causal_temporal_dependency_conditional_and_comparison_validation() -> None:
    """Explicit directional validation distinguishes A->B from B->A across cause, time, dependency, condition & comparison."""
    cfg = HumaniserConfig(engine="v4", use_nli=False, use_embeddings=False)

    # 1. Reversed active causality -> FAIL; valid active->passive -> PASS
    c_orig = "Memory fragmentation caused garbage-collection pauses exceeding 200 ms."
    c_rev = "Garbage-collection pauses exceeding 200 ms caused memory fragmentation."
    c_pass = "Garbage-collection pauses exceeding 200 ms were caused by memory fragmentation."
    assert validate_propositions(c_orig, c_rev, mask_protected_spans(c_orig), "4. Performance", cfg)[0].overall == "fail"
    assert validate_propositions(c_orig, c_pass, mask_protected_spans(c_orig), "4. Performance", cfg)[0].overall != "fail"

    # 2. Reversed subordinate causality -> FAIL
    sc_orig = "Because supplier tooling failed in May, assembly throughput fell 16%."
    sc_rev = "Because assembly throughput fell 16%, supplier tooling failed in May."
    assert validate_propositions(sc_orig, sc_rev, mask_protected_spans(sc_orig), "2. Analysis", cfg)[0].overall == "fail"

    # 3. Temporal reversal -> FAIL; valid before<->after equivalence -> PASS
    t_orig = "Baseline ECG screening occurs before participants receive the initial infusion."
    t_rev = "Baseline ECG screening occurs after participants receive the initial infusion."
    t_eq = "Participants receive the initial infusion after baseline ECG screening occurs."
    assert validate_propositions(t_orig, t_rev, mask_protected_spans(t_orig), "2. Protocol", cfg)[0].overall == "fail"
    assert validate_propositions(t_orig, t_eq, mask_protected_spans(t_orig), "2. Protocol", cfg)[0].overall != "fail"

    # 4. Dependency / requirement direction reversal -> FAIL; valid requires->depends on -> PASS
    d_orig = "The billing microservice requires the identity provider for token verification."
    d_rev = "The identity provider requires the billing microservice for token verification."
    d_eq = "For token verification, the billing microservice depends on the identity provider."
    assert validate_propositions(d_orig, d_rev, mask_protected_spans(d_orig), "3. Architecture", cfg)[0].overall == "fail"
    assert validate_propositions(d_orig, d_eq, mask_protected_spans(d_orig), "3. Architecture", cfg)[0].overall != "fail"

    # 5. Exclusive conditional ("only when") dropped -> FAIL
    e_orig = "Standby promotion executes only when primary heartbeats fail for 15 seconds."
    e_drop = "Standby promotion executes when primary heartbeats fail for 15 seconds."
    assert validate_propositions(e_orig, e_drop, mask_protected_spans(e_orig), "3. Failover", cfg)[0].overall == "fail"

    # 6. Comparison reversal -> FAIL; valid A>B <-> B<A equivalence -> PASS
    cmp_orig = "Solar output exceeded evening grid demand across southern substations."
    cmp_rev = "Evening grid demand exceeded solar output across southern substations."
    cmp_eq = "Across southern substations, evening grid demand fell below solar output."
    assert validate_propositions(cmp_orig, cmp_rev, mask_protected_spans(cmp_orig), "3. Findings", cfg)[0].overall == "fail"
    assert validate_propositions(cmp_orig, cmp_eq, mask_protected_spans(cmp_orig), "3. Findings", cfg)[0].overall != "fail"


def test_v43_confidence_aware_parser_fallback_coordinated_and_hyphenated_predicates() -> None:
    """Parser fallback recovers mistagged technical verbs & hyphenated verbs with 100% strict 1-to-1 audit accuracy."""
    cfg = HumaniserConfig(engine="v4", use_nli=False, use_embeddings=False)
    g1 = build_semantic_graph("Kafka ingests telemetry events and partitions records by tenant_id.", config=cfg)
    assert len(g1.propositions) == 2
    assert all("Kafka" in p.text for p in g1.propositions.values())

    g2 = build_semantic_graph(
        "The secondary assay detected viral RNA accurately and did not cross-react with seasonal coronaviruses.",
        config=cfg,
    )
    assert len(g2.propositions) == 2
    assert any(p.negated and "cross-react" in p.text for p in g2.propositions.values())

    audit = run_decomposition_accuracy_audit()
    assert audit["proposition_recall"] == 1.0
    assert audit["relation_recall"] == 1.0
    assert audit["incorrect_attributions"] == 0
    assert audit["duplicated_propositions"] == 0
    assert audit["self_loops"] == 0


def test_v43_measurement_unit_sentence_splitting_noprofile_default_and_discourse_coherence() -> None:
    """Case-sensitive abbreviations keep 'Ms.' intact while splitting after '45 ms.'; NoProfile remains default."""
    from humaniser.segment.splitter import split_sentences

    cfg = HumaniserConfig()
    assert cfg.style_profile_path is None  # NoProfile is default operating mode

    sents = split_sentences("Latency stayed below 45 ms. Future work extends replication. Ms. Patel audited 12 kg. Next steps follow.")
    assert len(sents) == 4
    assert sents[0].endswith("45 ms.")
    assert sents[2].startswith("Ms. Patel")

    # Discourse coherence rewards explicit bridges & penalizes bare pronoun openers ("It still supports...")
    bridged = (
        "Async index compaction eliminated write stalls under load. "
        "Because Redis absorbs hot reads, PostgreSQL handles ledger commits cleanly."
    )
    bare = (
        "Async index compaction eliminated write stalls under load. "
        "It still supports legacy clients. This helps operators."
    )
    q_b = evaluate_stylistic_quality(bridged, bridged, "4. Evaluation", cfg, StyleProfile())
    q_p = evaluate_stylistic_quality(bare, bare, "4. Evaluation", cfg, StyleProfile())
    assert q_b.coherence > q_p.coherence


def test_v43_split_c_directional_benchmark_zero_factual_escape() -> None:
    """Zero-touch Split C directional stress benchmark achieves 0% factual escape rate."""
    res = evaluate_nli_thresholds(build_split_c_directional_zero_touch(), entail_pass=0.60, contra_fail=0.75)
    assert res["hard_fault_recall"] == 1.0
    assert res["factual_escape_rate"] == 0.0
    assert res["fault_uncertain_rate"] == 0.0


def test_v43_learnova_provenance_metadata_and_reference_segregation(tmp_path: Path) -> None:
    """Learnova 77-page report is never marked Turnitin-verified; verified and unknown cohorts remain segregated."""
    from research.detector_eval.reference_eval import (
        compare_documents_by_provenance,
        evaluate_academic_reference,
    )
    from research.detector_eval.study import LEARNOVA_PROVENANCE_METADATA

    assert LEARNOVA_PROVENANCE_METADATA["full_report"]["page_count"] == 77
    assert LEARNOVA_PROVENANCE_METADATA["full_report"]["turnitin_verified"] is False
    ieee = LEARNOVA_PROVENANCE_METADATA["ieee_paper_turnitin_report"]
    assert ieee["filename"] == "learnova_ieee-1.pdf"
    assert ieee["page_count"] == 8
    assert ieee["word_count"] == 6276
    assert ieee["turnitin_similarity_pct"] == 7
    assert ieee["assumed_zero_percent_ai"] is False
    assert ieee["is_verified_authorship_proof"] is False

    # Create two small DOCX fixtures with different provenance tiers
    d1 = Document()
    d1.add_heading("Abstract", level=1)
    d1.add_paragraph("We evaluate neural machine translation on 1,200 sentences achieving 92.4% accuracy [1].")
    d1.add_heading("Methodology", level=1)
    d1.add_paragraph("The experimental pipeline compares our Transformer baseline against a recurrent model using BLEU metrics.")
    d1.add_heading("References", level=1)
    d1.add_paragraph("[1] Vaswani et al., Attention Is All You Need, 2017.")
    p1 = tmp_path / "verified_sample.docx"
    d1.save(str(p1))

    d2 = Document()
    d2.add_heading("1. Introduction", level=1)
    d2.add_paragraph("Optical Character Recognition (OCR) extracts fields from scanned vouchers as shown in Table 1.")
    p2 = tmp_path / "unverified_ref.docx"
    d2.save(str(p2))

    ev1 = evaluate_academic_reference(p1, provenance_tier="verified_human_author")
    ev2 = evaluate_academic_reference(p2, provenance_tier="academic_reference_unverified_authorship")
    cmp = compare_documents_by_provenance([ev1, ev2])

    assert cmp["provenance_segregation_enforced"] is True
    assert set(cmp["tier_summaries"].keys()) == {
        "verified_human_author",
        "academic_reference_unverified_authorship",
    }
    assert cmp["tier_summaries"]["verified_human_author"]["authorship_verified_cohort"] is True
    assert cmp["tier_summaries"]["academic_reference_unverified_authorship"]["authorship_verified_cohort"] is False
    assert ev1["structural_completeness"]["sections_present"]["abstract"] is True
    assert ev1["citation_readiness"]["ieee_in_text_markers"] == 1


def test_v43_extraction_audit_and_reliability_diagnostics(tmp_path: Path) -> None:
    """DOCX-vs-PDF audit detects missing paragraphs, repeated footers & malformed glyphs read-only."""
    import pymupdf
    from research.detector_eval.extraction_audit import audit_docx_vs_pdf_extraction
    from research.detector_eval.reliability_diagnostics import (
        check_disclosed_eligibility,
        run_reliability_diagnostics,
    )
    from research.detector_eval.study import LabelledSample

    src_docx = tmp_path / "source.docx"
    doc = Document()
    doc.add_heading("1. Architecture", level=1)
    doc.add_paragraph(
        "The parser extracts structured transaction records from native PDF invoices using PDF.js coordinates."
    )
    doc.add_paragraph(
        "A dedicated validation engine verifies GST totals and reconciles line items before TallyPrime XML export."
    )
    doc.save(str(src_docx))

    # Build a 3-page PDF missing paragraph 2, adding repeated footer + hyphen wrap + object replacement char
    pdf_path = tmp_path / "exported.pdf"
    pdf = pymupdf.open()
    for pno in range(3):
        page = pdf.new_page()
        if pno == 0:
            page.insert_text(
                (72, 72),
                "1. Architecture\n"
                "The parser extracts struc-\ntured transaction records from native PDF invoices using PDF.js coordinates.\n"
                "Artifact glyph: \ufffc",
            )
        else:
            page.insert_text((72, 72), f"Appendix notes for page {pno + 1}.")
        page.insert_text((72, 760), "Department of Computer Engineering")
    pdf.save(str(pdf_path))
    pdf.close()

    audit = audit_docx_vs_pdf_extraction(src_docx, pdf_path)
    assert audit["mode"] == "read_only_extraction_audit"
    assert audit["missing_content"]["missing_body_paragraphs_count"] == 1
    assert any(
        "Department of Computer Engineering" in f["text"]
        for f in audit["duplicated_content"]["repeated_headers_footers"]
    )
    assert audit["malformed_characters"]["line_wrap_hyphens"] >= 1

    # Eligibility & provenance-segregated reliability diagnostics
    short_elig = check_disclosed_eligibility("Short technical snippet under fifty words.")
    assert short_elig["meets_turnitin_300w_guidance"] is False
    assert short_elig["meets_copyleaks_350c_minimum"] is False

    samples = [
        LabelledSample("h1", "human", "verified_pre_llm", "paragraph", "Analysts measured quarterly yields across twelve regional branches before revising municipal risk tables."),
        LabelledSample("r1", "reference_unverified", "learnova_77p", "paragraph", "The adaptive quiz engine computes mastery scores after each assessment round across student cohorts."),
    ]
    diag = run_reliability_diagnostics(samples, source_docx=src_docx, exported_pdf=pdf_path)
    assert set(diag["provenance_groups"].keys()) == {"human", "reference_unverified"}
    assert diag["extraction_audit"] is not None
    assert diag["learnova_provenance_record"]["full_report"]["turnitin_verified"] is False


def test_v43_document_coverage_accounting_and_no_forced_rewriting(tmp_path: Path) -> None:
    """Document coverage accounts for all 6 buckets by blocks, words, and sections without forcing edits."""
    from humaniser.quality.coverage import compute_document_coverage
    from humaniser.quality.table_review import review_table_content

    doc = Document()
    doc.add_heading("1. Introduction", level=1)
    doc.add_paragraph(
        "The invoice platform processes vendor statements, validates arithmetic sums, and prepares accounting records for review."
    )
    doc.add_paragraph("Short note.")  # below min_paragraph_words -> excluded as short_content
    doc.add_paragraph("")  # blank formatting spacer -> excluded as unsupported_formatting
    doc.add_paragraph("Bullet item detailing validation rules across incoming vendor bills and tax schedules.", style="List Bullet")
    tbl = doc.add_table(rows=2, cols=2)
    tbl.rows[0].cells[0].text = "Component"
    tbl.rows[0].cells[1].text = "Notes"
    tbl.rows[1].cells[0].text = "Parser"
    tbl.rows[1].cells[1].text = "This handles various things and important stuff for invoice extraction."
    src = tmp_path / "cov.docx"
    doc.save(str(src))

    cfg_default = HumaniserConfig(humanise_list_items=False)
    m_def = read_docx(src, cfg_default)
    t_find = review_table_content(m_def, cfg_default)
    cov = compute_document_coverage(m_def, table_findings=t_find)
    s = cov["summary"]

    assert s["content_analysed"]["tables"] == 1
    assert s["content_eligible_for_editing"]["paragraphs"] == 1  # only the long body paragraph
    assert s["content_actually_modified"]["paragraphs"] == 0  # no forced rewriting
    assert s["content_intentionally_protected"]["tables"] == 1
    assert s["content_requiring_manual_review"]["table_cell_advisories"] >= 1
    assert s["content_excluded_short_content"]["blocks"] >= 1
    assert s["content_excluded_short_content"]["words"] == 2
    assert s["content_excluded_unsupported_formatting"]["blocks"] >= 1
    assert s["content_actually_modified"]["proposed_paragraphs"] == 0
    assert s["content_actually_modified"]["human_approved_paragraphs"] == 0
    assert s["content_actually_modified"]["final_exported_paragraphs"] == 0
    assert "1. Introduction" in cov["by_section"]

    # Enabling humanise_list_items promotes the qualifying 12+ word bullet into eligible_for_editing
    cfg_lists = HumaniserConfig(humanise_list_items=True)
    m_lst = read_docx(src, cfg_lists)
    cov_lst = compute_document_coverage(m_lst, table_findings=t_find)
    assert cov_lst["summary"]["content_eligible_for_editing"]["paragraphs"] == 2
    assert "eligible_list_item" in cov_lst["by_block_type"]


def test_v43_optional_bullet_editing_preserves_hierarchy_and_defaults_disabled(tmp_path: Path) -> None:
    """List editing is disabled by default; when opted in, it preserves numId/ilvl/indent and enforces factual gates."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    assert HumaniserConfig().humanise_list_items is False

    doc = Document()
    doc.add_heading("2. Workflow", level=1)

    def _add_nested_bullet(text: str, num_id: str, ilvl: str, left_twips: str) -> None:
        p = doc.add_paragraph(text, style="List Bullet")
        p_pr = p._p.get_or_add_pPr()
        num_pr = OxmlElement("w:numPr")
        il = OxmlElement("w:ilvl")
        il.set(qn("w:val"), ilvl)
        nid = OxmlElement("w:numId")
        nid.set(qn("w:val"), num_id)
        num_pr.append(il)
        num_pr.append(nid)
        p_pr.append(num_pr)
        ind = OxmlElement("w:ind")
        ind.set(qn("w:left"), left_twips)
        ind.set(qn("w:hanging"), "360")
        p_pr.append(ind)

    _add_nested_bullet(
        "The worker reads 240 invoices per batch. The worker validates totals. The worker exports TallyPrime XML.",
        num_id="5",
        ilvl="0",
        left_twips="720",
    )
    _add_nested_bullet(
        "The sub-step enforces 18% GST checks on every verified line item before posting to ledger queues.",
        num_id="5",
        ilvl="1",
        left_twips="1440",
    )
    src = tmp_path / "bullets.docx"
    doc.save(str(src))

    # Default config MUST skip both list items
    assert len(read_docx(src, HumaniserConfig()).target_blocks) == 0

    cfg = HumaniserConfig(
        engine="v4",
        llm_backend="gemini",
        humanise_list_items=True,
        num_candidates=1,
        max_rounds=0,
        verify_api_preflight=False,
        use_nli=False,
        use_embeddings=False,
        require_human_approval=True,
    )
    valid_bullet_1 = (
        "Each batch of 240 invoices passes through the worker for total validation before TallyPrime XML export."
    )
    corrupted_bullet_2 = (
        "The sub-step enforces 99% GST checks on every verified line item before posting to ledger queues."
    )
    llm = ScriptedV4LLM([valid_bullet_1, corrupted_bullet_2])
    res = HumaniserPipeline(cfg, llm=llm).process_document(src, tmp_path / "staged.docx")

    manifest = json.loads(res.manifest_json.read_text(encoding="utf-8"))
    assert manifest["config_summary"]["humanise_list_items"] is True
    assert len(manifest["blocks"]) == 2
    b1, b2 = manifest["blocks"][0], manifest["blocks"][1]
    assert b1["block_type"] == "list_item"
    assert b2["block_type"] == "list_item"
    # Second bullet had corrupted percentage (18% -> 99%) so MUST stay original!
    assert b2["proposed_text"] == b2["original_text"]

    dec_path = tmp_path / "bullet_decisions.json"
    dec_path.write_text(
        json.dumps(
            {
                "decisions": {
                    b1["block_id"]: {"approval_status": "approved", "edited_text": valid_bullet_1},
                    b2["block_id"]: {"approval_status": "approved"},
                }
            }
        ),
        encoding="utf-8",
    )
    out_docx, stats = apply_approval_manifest(
        res.manifest_json, output_path=tmp_path / "approved_bullets.docx", decisions_path=dec_path
    )
    assert stats["approved_applied"] == 1
    assert stats["integrity_errors"] == []

    # Verify exact XML numbering, hierarchy level (ilvl 0 & 1), and indentation preserved!
    exp_doc = Document(str(out_docx))
    assert exp_doc.paragraphs[1].text.strip() == valid_bullet_1
    assert "18%" in exp_doc.paragraphs[2].text  # corrupted 99% was NEVER written
    w_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    for p_idx, exp_ilvl, exp_left in [(1, "0", "720"), (2, "1", "1440")]:
        p_pr = exp_doc.paragraphs[p_idx]._p.pPr
        assert p_pr is not None and p_pr.numPr is not None
        assert p_pr.numPr.find(f"{w_ns}numId").get(f"{w_ns}val") == "5"
        assert p_pr.numPr.find(f"{w_ns}ilvl").get(f"{w_ns}val") == exp_ilvl
        assert p_pr.find(f"{w_ns}ind").get(f"{w_ns}left") == exp_left


def test_v43_read_only_table_review_flags_terminology_and_ambiguity_without_modifying_xml(tmp_path: Path) -> None:
    """Table review flags terminology drift, ambiguity & duplicate rows while leaving table XML untouched."""
    from humaniser.quality.table_review import review_table_content

    doc = Document()
    doc.add_heading("4. Implementation", level=1)
    doc.add_paragraph(
        "The backend exports validated accounting vouchers directly into TallyPrime XML for downstream ledger import."
    )
    tbl = doc.add_table(rows=4, cols=2)
    tbl.rows[0].cells[0].text = "Stage"
    tbl.rows[0].cells[1].text = "Description"
    tbl.rows[1].cells[0].text = "Export"
    tbl.rows[1].cells[1].text = "Generates structured Tally XML payloads for automated accounting ingestion."
    tbl.rows[2].cells[0].text = "Review"
    tbl.rows[2].cells[1].text = "This handles various things and important stuff with ZQXF routing checks."
    tbl.rows[3].cells[0].text = "Export"
    tbl.rows[3].cells[1].text = "Generates structured Tally XML payloads for automated accounting ingestion."
    src = tmp_path / "tables.docx"
    doc.save(str(src))

    cfg = HumaniserConfig(engine="v4", llm_backend="none", verify_api_preflight=False, use_nli=False, use_embeddings=False)
    model = read_docx(src, cfg)
    findings = review_table_content(model, cfg)
    kinds = {f["kind"] for f in findings}
    assert "table_terminology" in kinds
    assert "table_ambiguity" in kinds
    assert "table_duplicate_row" in kinds

    # Run full pipeline with auto-approve and verify table cell text is 100% unchanged in exported DOCX
    cfg_auto = HumaniserConfig(
        engine="v4",
        llm_backend="none",
        verify_api_preflight=False,
        use_nli=False,
        use_embeddings=False,
        require_human_approval=False,
    )
    res = HumaniserPipeline(cfg_auto).process_document(src, tmp_path / "out.docx")
    assert res.output_docx is not None
    assert verify_exported_docx_integrity(src, res.output_docx, writeback_mode="replace") == []
    assert len(res.model.table_review_findings) >= 3


def test_v43_authorship_transparency_disclosure_export(tmp_path: Path) -> None:
    """Authorship disclosure exports tamper-evident SHA-256 provenance, coverage, and per-block approval diffs."""
    from humaniser.review.approval import export_authorship_disclosure

    doc = Document()
    doc.add_heading("1. Overview", level=1)
    doc.add_paragraph(
        "The service parses invoices. The service checks totals. The service writes verified records to disk."
    )
    src = tmp_path / "draft.docx"
    doc.save(str(src))

    cfg = HumaniserConfig(
        engine="v4",
        llm_backend="gemini",
        num_candidates=1,
        max_rounds=0,
        verify_api_preflight=False,
        use_nli=False,
        use_embeddings=False,
        require_human_approval=True,
    )
    ai_prop = "Incoming invoices are parsed and checked for arithmetic accuracy before the service writes verified records to disk."
    human_override = "The service parses incoming invoices, checks totals, and writes verified records directly to disk."
    res = HumaniserPipeline(cfg, llm=ScriptedV4LLM([ai_prop])).process_document(src, tmp_path / "staged.docx")

    manifest = json.loads(res.manifest_json.read_text(encoding="utf-8"))
    bid = manifest["blocks"][0]["block_id"]
    dec_path = tmp_path / "decisions.json"
    dec_path.write_text(
        json.dumps({"decisions": {bid: {"approval_status": "approved", "edited_text": human_override}}}),
        encoding="utf-8",
    )
    out_docx, stats = apply_approval_manifest(res.manifest_json, output_path=tmp_path / "final.docx", decisions_path=dec_path)
    assert stats["approved_applied"] == 1
    assert stats["integrity_errors"] == []

    json_path, md_path = export_authorship_disclosure(
        res.manifest_json, decisions_path=dec_path, exported_docx=out_docx
    )
    assert json_path.exists() and md_path.exists()
    disc = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(disc["original_draft"]["sha256"]) == 64
    assert disc["exported_document"]["sha256"] == stats["exported_sha256"]
    assert disc["change_summary"]["human_approved_changes"] == 1
    assert disc["change_summary"]["human_edited_overrides"] == 1
    assert disc["paragraph_audit_trail"][0]["final_text"] == human_override
    assert "summary" in disc["document_coverage"]
    md_text = md_path.read_text(encoding="utf-8")
    assert "Institutional Disclosure Statement" in md_text
    assert "Document Coverage Breakdown" in md_text
    assert human_override in md_text


def test_v431_single_sentence_and_bullet_triage_avoids_rhythm_penalty() -> None:
    """Single-sentence paragraphs, concise objectives, and clean bullets treat rhythm as N/A and keep unchanged (0 calls)."""
    cfg = HumaniserConfig(engine="v4", use_nli=False, use_embeddings=False)
    prof = StyleProfile()

    clean_bullets = [
        ("1.1 Objectives", "Extract text and its position on the page using the pipeline that fits the file."),
        ("1.1 Objectives", "Run GST and arithmetic checks on totals before the user exports the data."),
        ("4. Novelty", "Low confidence scores, GST rules, and total checks alert the reviewer early."),
        ("A. Submission Checklist", "Attach the final plagiarism report, as required by the institution (below 10%)."),
    ]
    for sec, txt in clean_bullets:
        plan, q = triage_paragraph(txt, section_title=sec, config=cfg, profile=prof, block_type="list_item")
        assert q.rhythm_applicable is False
        assert q.to_dict()["length_cv"] is None
        assert plan.level == "keep", f"Expected keep for clean bullet in {sec}, got {plan.level}: {plan.reasons}"
        assert plan.call_budget == 0

    # A single-sentence bullet WITH a concrete cliché/filler defect DOES route to targeted 1-call sentence edit!
    flawed_bullet = "In today's rapidly evolving landscape, it is important to note that this module handles various things."
    plan_f, q_f = triage_paragraph(flawed_bullet, section_title="1.1 Objectives", config=cfg, profile=prof, block_type="list_item")
    assert q_f.rhythm_applicable is False
    assert plan_f.level == "sentence"
    assert plan_f.call_budget == 1


def test_v431_ranking_blocks_choppy_splits_and_rewards_real_clarity_gain() -> None:
    """Regression suite on Report1 p_0082, p_0087, p_0106, p_0120 patterns: reject coherence-hurting splits, reward run-on fix."""
    from humaniser.quality.matrix import candidate_beats_original

    cfg = HumaniserConfig(engine="v4", use_nli=False, use_embeddings=False)
    prof = StyleProfile()

    # 1. p_0082 pattern (clean 2-sentence prose): keep unchanged; choppy 6-word opener split must NOT beat original
    p82_orig = (
        "With digital PDFs, this task is simpler because the file already stores text objects and their coordinates, "
        "which lets us group rows and columns directly. Direct PDF extraction paired with an OCR route for images "
        "avoids extra work on digital files and still supports scanned copies."
    )
    p82_chop = (
        "Digital PDFs make this task simpler. Because the file already stores text objects and their coordinates, "
        "we can group rows and columns directly. Direct PDF extraction paired with an OCR route for images "
        "avoids extra work on digital files and still supports scanned copies."
    )
    plan82, q82_o = triage_paragraph(p82_orig, section_title="2. Literature Review", config=cfg, profile=prof)
    q82_c = evaluate_stylistic_quality(p82_orig, p82_chop, "2. Literature Review", cfg, prof)
    assert plan82.level == "keep" and plan82.call_budget == 0
    assert candidate_beats_original(q82_o, q82_c, min_margin=cfg.min_v4_improvement_margin) is False

    # 2. p_0087 pattern (clean 3-sentence colon prose): keep unchanged; coherence-dropping split must NOT beat original
    p87_orig = (
        "An OCR-only pipeline treats a native digital PDF no differently from a scanned bill or phone photo. "
        "By contrast, FinBotics splits ingestion: PDF.js reads digital PDFs directly, while OpenCV and PaddleOCR handle scans and photos. "
        "After extraction, both routes output a common token format so the parser, arithmetic checks, and review screen work the same way for PDFs and images alike."
    )
    p87_split = (
        "An OCR-only pipeline treats a native digital PDF no differently from a scanned bill or phone photo. "
        "By contrast, our FinBotics system splits ingestion. PDF.js reads digital PDFs directly, while OpenCV and PaddleOCR handle scans and photos. "
        "After extraction, both routes output a common token format so the parser, arithmetic checks, and review screen work the same way for PDFs and images alike."
    )
    plan87, q87_o = triage_paragraph(p87_orig, section_title="4. Novelty", config=cfg, profile=prof)
    q87_c = evaluate_stylistic_quality(p87_orig, p87_split, "4. Novelty", cfg, prof)
    assert plan87.level == "keep" and plan87.call_budget == 0
    assert candidate_beats_original(q87_o, q87_c, min_margin=cfg.min_v4_improvement_margin) is False

    # 3. p_0120 pattern (clean 2-sentence conclusion): keep unchanged; bare-pronoun stub split must NOT beat original
    p120_orig = (
        "While PDF.js reads digital files and OpenCV paired with PaddleOCR handles scans and photos, "
        "FinBotics preserves native text when it is available while still supporting image-based bills. "
        "Downstream, a common token format connects both routes to the same row-and-column grouping, validation warnings, and review screen in the accounting workflow."
    )
    p120_stub = (
        "While PDF.js reads digital files and OpenCV paired with PaddleOCR handles scans and photos, "
        "FinBotics preserves native text when it is available. It still supports image-based bills. "
        "Downstream, a common token format connects both routes to the same row-and-column grouping, validation warnings, and review screen in the accounting workflow."
    )
    plan120, q120_o = triage_paragraph(p120_orig, section_title="8. Conclusion", config=cfg, profile=prof)
    q120_c = evaluate_stylistic_quality(p120_orig, p120_stub, "8. Conclusion", cfg, prof)
    assert plan120.level == "keep" and plan120.call_budget == 0
    assert q120_c.bare_pronoun_count > q120_o.bare_pronoun_count
    assert candidate_beats_original(q120_o, q120_c, min_margin=cfg.min_v4_improvement_margin) is False

    # 4. p_0106 pattern (genuine 38-word run-on sentence): triages to targeted 1-call sentence edit & clean split WINS!
    p106_orig = (
        "Our prototype shows that different invoice formats route through a shared workflow. "
        "PDF.js extracts native text and coordinates directly from digital PDFs without invoking OCR. "
        "When scanned bills or phone photos arrive, the image route executes quality checks followed by OpenCV cleanup and PaddleOCR processing so their text boxes and confidence scores feed candidate invoice fields onto the same review screen."
    )
    p106_fix = (
        "Our prototype shows that different invoice formats route through a shared workflow. "
        "PDF.js extracts native text and coordinates directly from digital PDFs without invoking OCR. "
        "When scanned bills or phone photos arrive, the image route executes quality checks followed by OpenCV cleanup and PaddleOCR processing. "
        "These steps feed text boxes and confidence scores as candidate invoice fields onto the same review screen."
    )
    plan106, q106_o = triage_paragraph(p106_orig, section_title="6. Results", config=cfg, profile=prof)
    q106_c = evaluate_stylistic_quality(p106_orig, p106_fix, "6. Results", cfg, prof)
    assert plan106.level == "sentence" and plan106.call_budget == 1
    assert candidate_beats_original(q106_o, q106_c, min_margin=cfg.min_v4_improvement_margin) is True


def test_v431_abbreviation_alignment_list_coherence_examples_and_manifest_provenance(tmp_path: Path) -> None:
    """Abbreviation alignment trims prefixes, list bullets skip missing_transition, examples excluded, provenance recorded."""
    doc = Document()
    doc.add_paragraph("Department of Artificial Intelligence (AI) & Data Science")
    doc.add_paragraph("Extensible Markup Language (XML) and Optical Character Recognition (OCR) Overview")
    doc.add_heading("1. Introduction", level=1)
    doc.add_paragraph(
        "Small teams receive invoices via email, WhatsApp, or paper scans before transferring totals into accounting ledgers."
    )
    doc.add_heading("1.1 Objectives", level=2)
    doc.add_paragraph("Extract bounding-box coordinates from digital documents using PDF.js parsers reliably.", style="List Bullet")
    doc.add_paragraph("Validate Goods and Services Tax (GST) totals before exporting records to CSV files.", style="List Bullet")
    doc.add_heading("2. Literature Review", level=1)
    doc.add_paragraph(
        "Prior document processing studies compare layout-aware parsers with pure OCR pipelines across scanned financial tables."
    )
    doc.add_heading("3. Methodology", level=1)
    doc.add_paragraph(
        "The pipeline extracts layout coordinates with PDF.js and validates GST totals before CSV export."
    )
    doc.add_heading("References", level=1)
    doc.add_paragraph("[1] Smith et al., Document Layout Extraction, 2023.")
    src = tmp_path / "academic_report.docx"
    doc.save(str(src))

    cfg = HumaniserConfig(
        engine="v4",
        domain="academic",
        llm_backend="none",
        humanise_list_items=True,
        verify_api_preflight=False,
        use_nli=False,
        use_embeddings=False,
        require_human_approval=True,
    )
    res = HumaniserPipeline(cfg).process_document(src, tmp_path / "staged.docx")

    # 1. Abbreviation extraction trims "Department of " -> "Artificial Intelligence"
    abbrs = res.model.metadata["abbreviations"]
    assert abbrs.get("AI") == "Artificial Intelligence"
    assert abbrs.get("XML") == "Extensible Markup Language"
    assert abbrs.get("OCR") == "Optical Character Recognition"

    # 2. List-aware section coherence: NO missing_transition between independent Objective bullets!
    assert not any(
        f["kind"] == "missing_transition" and f["section"] == "1.1 Objectives"
        for f in res.model.section_findings
    )

    # 3. Illustrative example ('WhatsApp' in 'via email, WhatsApp, or paper scans') NOT flagged as implementation gap
    assert not any(
        f["kind"] == "objectives_implementation_gap" and "WhatsApp" in f["message"]
        for f in res.model.document_findings
    )

    # 4. Academic integrity check flags missing in-text citations when References + Literature Review exist
    assert any(f["kind"] == "academic_missing_citation_coverage" for f in res.model.document_findings)

    # 5. Manifest records exact engine_version, prompt_version, git_commit, full_config, and API efficiency breakdown
    from humaniser.config import ENGINE_VERSION_V4, PROMPT_VERSION_V4

    manifest = json.loads(res.manifest_json.read_text(encoding="utf-8"))
    assert manifest["engine_version"] == ENGINE_VERSION_V4
    assert manifest["prompt_version"] == PROMPT_VERSION_V4
    assert isinstance(manifest["git_commit"], str) and len(manifest["git_commit"]) > 0
    assert isinstance(manifest["full_config"], dict) and manifest["full_config"]["engine"] == "v4"
    assert "efficiency_breakdown" in manifest["api_usage"]


def test_v431_reference_independent_execution_across_four_domains(tmp_path: Path, monkeypatch) -> None:
    """Engine runs cleanly across academic, technical, business & general DOCX without Learnova, FinBotics, or PDFs."""
    monkeypatch.chdir(tmp_path)  # Completely empty working directory: ZERO reference files or PDFs!

    domain_texts = {
        "academic": (
            "1. Findings",
            "Regional precipitation records from 14 weather stations show a 12% seasonal shift between 2015 and 2024 [1]. "
            "Catchment runoff models incorporate soil permeability parameters to estimate downstream storage capacity.",
        ),
        "technical": (
            "1. Architecture",
            "The ingestion worker reads telemetry frames over gRPC and writes partitioned Parquet batches every 30 seconds. "
            "Retry queues isolate malformed payloads so downstream aggregators remain unaffected.",
        ),
        "business": (
            "1. Quarterly Summary",
            "Operating margins rose 3.4% during Q3 after warehouse consolidation reduced regional freight mileage. "
            "Procurement teams renegotiated packaging contracts across four distribution hubs.",
        ),
        "general": (
            "1. Notes",
            "Neighborhood libraries expanded evening study hours after student attendance climbed steadily through autumn. "
            "Volunteers reorganized reading rooms to separate quiet desks from group tables.",
        ),
    }

    for dom, (heading, body) in domain_texts.items():
        d = Document()
        d.add_heading(heading, level=1)
        d.add_paragraph(body)
        src = tmp_path / f"{dom}.docx"
        d.save(str(src))

        cfg = HumaniserConfig(
            engine="v4",
            domain=dom,  # type: ignore[arg-type]
            llm_backend="none",
            verify_api_preflight=False,
            use_nli=False,
            use_embeddings=False,
            require_human_approval=False,
            cache_dir=str(tmp_path / f"cache_{dom}"),
        )
        assert cfg.style_profile_path is None  # NoProfile default
        res = HumaniserPipeline(cfg).process_document(src, tmp_path / f"{dom}_out.docx")
        assert res.output_docx is not None and res.output_docx.exists()
        assert verify_exported_docx_integrity(src, res.output_docx, writeback_mode="replace") == []
        assert res.model.document_coverage["summary"]["content_analysed"]["paragraphs"] >= 2


def test_v431_early_stopping_on_clean_win_reduces_redundant_calls() -> None:
    """When Candidate 1 cleanly resolves all defects and passes validation, early_stop_on_clean_win skips Candidate 2 & repairs."""
    orig = (
        "The worker reads telemetry payloads. "
        "The worker validates schema headers. "
        "The worker writes metrics to disk."
    )
    clean_fix = (
        "After reading telemetry payloads, the worker validates schema headers and writes metrics to disk."
    )
    cfg = HumaniserConfig(
        engine="v4",
        llm_backend="gemini",
        num_candidates=2,
        max_rounds=2,
        early_stop_on_clean_win=True,
        verify_api_preflight=False,
        use_nli=False,
        use_embeddings=False,
    )
    llm = ScriptedV4LLM([clean_fix, "should_not_be_called_c2", "should_not_be_called_r1"])
    pack = ContextPack("p_0001", "2. Architecture", "Pipeline overview.")
    res = edit_paragraph_v4(
        orig,
        context_pack=pack,
        config=cfg,
        llm=llm,
        profile=StyleProfile(),
        recent_families=[],
        doc_opener_counts=Counter(),
    )
    assert res.accepted_revision is True
    assert llm.calls == 1  # Stopped early after Candidate 1 resolved every defect cleanly!
    assert res.api_call_breakdown["round_0_initial"] == 1
    assert res.api_call_breakdown["round_1_repair"] == 0


def test_v431_configurable_edit_mode_conservative_vs_comprehensive() -> None:
    """Default edit_mode is conservative; comprehensive evaluates eligible prose without forcing edits or weakening gates."""
    assert HumaniserConfig().edit_mode == "conservative"

    # Subtle prose paragraph with 0 crude regex defects (conservative keeps; comprehensive evaluates)
    prose = (
        "The regional hospital archive stores scanned admission charts from 2012 through 2024 on local NAS servers. "
        "Clinical auditors inspect discharged patient summaries quarterly before submitting aggregate occupancy counts."
    )
    bullet = "Export verified patient counts to CSV format after quarterly audit sign-off."

    cfg_cons = HumaniserConfig(engine="v4", edit_mode="conservative", use_nli=False, use_embeddings=False)
    cfg_comp = HumaniserConfig(engine="v4", edit_mode="comprehensive", use_nli=False, use_embeddings=False)
    prof = StyleProfile()

    p_cons, _ = triage_paragraph(prose, section_title="2. Operations", config=cfg_cons, profile=prof)
    p_comp, _ = triage_paragraph(prose, section_title="2. Operations", config=cfg_comp, profile=prof)
    p_bul, _ = triage_paragraph(bullet, section_title="2. Operations", config=cfg_comp, profile=prof, block_type="list_item")

    assert p_cons.level == "keep" and p_cons.call_budget == 0
    assert p_comp.level == "paragraph" and p_comp.call_budget >= 1
    assert p_bul.level == "keep" and p_bul.call_budget == 0  # Clean bullets stay untouched even in comprehensive!

    # Comprehensive mode NEVER forces edits when LLM returns original verbatim (and stops after 1 call!)
    llm_keep = ScriptedV4LLM([prose, "should_never_be_called"])
    res_keep = edit_paragraph_v4(
        prose,
        context_pack=ContextPack("p_0001", "2. Operations", "Operational overview."),
        config=cfg_comp,
        llm=llm_keep,
        profile=prof,
        recent_families=[],
        doc_opener_counts=Counter(),
    )
    assert res_keep.accepted_revision is False
    assert res_keep.final_text == prose
    assert llm_keep.calls == 1

    # Comprehensive mode STILL blocks factual corruption (changing 2012->2010)!
    corrupted = prose.replace("2012", "2010")
    llm_bad = ScriptedV4LLM([corrupted, corrupted])
    res_bad = edit_paragraph_v4(
        prose,
        context_pack=ContextPack("p_0001", "2. Operations", "Operational overview."),
        config=cfg_comp,
        llm=llm_bad,
        profile=prof,
        recent_families=[],
        doc_opener_counts=Counter(),
    )
    assert res_bad.accepted_revision is False
    assert res_bad.final_text == prose


def test_v431_post_abbreviation_capitalisation_preserved() -> None:
    """Coherence typography polish must not capitalize lowercase continuations after Co., Inc., et al., e.g., etc."""
    from humaniser.stages.e2_coherence import run_coherence_stage

    cfg = HumaniserConfig(allow_contractions=False)
    cases = [
        (
            "Commonwealth Edison Co. was ordered to refund ratepayers.",
            "Commonwealth Edison Co. was ordered to refund ratepayers.",
        ),
        (
            "Smith et al. demonstrated lower latency using e.g. batching and Acme Inc. adopted it.",
            "Smith et al. demonstrated lower latency using e.g. batching and Acme Inc. adopted it.",
        ),
        (
            "median latency fell below 12 ms. next batches completed cleanly.",
            "Median latency fell below 12 ms. Next batches completed cleanly.",
        ),
    ]
    for src, expected in cases:
        out = run_coherence_stage(src, cfg).text
        assert out == expected, f"Expected {expected!r}, got {out!r}"


def test_v431_lazy_nlp_loading_avoids_eager_loads_on_triage_keep() -> None:
    """In a clean subprocess, conservative triage=keep must NOT load sentence-transformers or DeBERTa NLI models."""
    import subprocess
    import sys

    code = (
        "from collections import Counter\n"
        "from humaniser.config import HumaniserConfig\n"
        "from humaniser.engine.editor_v4 import edit_paragraph_v4\n"
        "from humaniser.llm.provider import NullProvider\n"
        "from humaniser.quality.metrics import is_embedding_model_loaded\n"
        "from humaniser.semantic.entailment import is_nli_model_loaded\n"
        "from humaniser.structure.models import ContextPack\n"
        "from humaniser.style.profile import StyleProfile\n"
        "cfg = HumaniserConfig(engine='v4', edit_mode='conservative', llm_backend='none', use_embeddings=True, use_nli=True)\n"
        "txt = 'Kafka buffers burst telemetry from 12,000 gateways. Workers scale horizontally during traffic spikes.'\n"
        "res = edit_paragraph_v4(txt, context_pack=ContextPack('p1', '1. Design', 'System design.'), "
        "config=cfg, llm=NullProvider(), profile=StyleProfile(), recent_families=[], doc_opener_counts=Counter())\n"
        "assert res.retention_reason == 'triage_keep'\n"
        "assert not is_embedding_model_loaded(), 'Embeddings loaded unnecessarily on triage_keep!'\n"
        "assert not is_nli_model_loaded(), 'NLI model loaded unnecessarily on triage_keep!'\n"
        "print('LAZY_OK')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "LAZY_OK" in proc.stdout


def test_v431_academic_integrity_advisories_flag_gaps_without_false_positives(tmp_path: Path) -> None:
    """Academic checks flag missing citations/evidence/methodology/limitations on weak drafts and stay silent on strong papers."""
    # Weak academic draft: missing in-text citations, vague methodology, unsupported perf claim, no limitations
    weak = Document()
    weak.add_heading("1. Literature Review", level=1)
    weak.add_paragraph(
        "Prior educational technology studies evaluated automated essay grading software across secondary school classrooms and writing programs."
    )
    weak.add_heading("2. Methodology", level=1)
    weak.add_paragraph(
        "Our project team constructed a web service to receive student submissions and return automated scores to instructors directly."
    )
    weak.add_heading("3. Results", level=1)
    weak.add_paragraph(
        "The grading platform achieves high accuracy and significantly improves scoring consistency across everyday classroom assignments."
    )
    weak.add_heading("4. Conclusion", level=1)
    weak.add_paragraph(
        "School administrators and teachers can adopt the automated grading service immediately for routine classroom assessments across departments."
    )
    weak.add_heading("References", level=1)
    weak.add_paragraph("[1] Doe et al., Automated Essay Scoring, 2022.")
    p_weak = tmp_path / "weak_academic.docx"
    weak.save(str(p_weak))

    # Well-evidenced academic paper: cites [1], specifies dataset & validation metrics, reports numbers, states limitations
    strong = Document()
    strong.add_heading("1. Literature Review", level=1)
    strong.add_paragraph("Prior automated grading benchmarks compared lexical features with neural encoders [1].")
    strong.add_heading("2. Methodology", level=1)
    strong.add_paragraph(
        "The evaluation pipeline scores a 400-essay benchmark dataset using five-fold cross-validation and quadratic kappa metrics."
    )
    strong.add_heading("3. Results", level=1)
    strong.add_paragraph(
        "Across 400 test essays, the model reached 86.4% agreement and 18 ms median latency relative to human rubrics [1]."
    )
    strong.add_heading("4. Limitations and Conclusion", level=1)
    strong.add_paragraph(
        "A key limitation is that this prototype covers English persuasive essays only; future work will extend testing to multilingual corpora."
    )
    strong.add_heading("References", level=1)
    strong.add_paragraph("[1] Doe et al., Automated Essay Scoring, 2022.")
    p_strong = tmp_path / "strong_academic.docx"
    strong.save(str(p_strong))

    cfg = HumaniserConfig(engine="v4", domain="academic", llm_backend="none", use_nli=False, use_embeddings=False)
    weak_kinds = {f["kind"] for f in validate_document_globally(read_docx(p_weak, cfg), cfg)}
    strong_kinds = {f["kind"] for f in validate_document_globally(read_docx(p_strong, cfg), cfg)}

    for expected_flag in (
        "academic_missing_citation_coverage",
        "academic_unsupported_performance_claim",
        "academic_methodological_clarity_advisory",
        "academic_missing_limitations_disclosure",
    ):
        assert expected_flag in weak_kinds, f"Missing {expected_flag} on weak draft; got {weak_kinds}"
        assert expected_flag not in strong_kinds, f"False positive {expected_flag} on strong paper!"


def test_v431_until_precondition_flip_blocked_and_acronym_article_preserved() -> None:
    """Replacing 'Until X, Y' with 'Because X, Y' fails factual validation; 'an STM32H7' article stays intact."""
    from humaniser.stages.e2_coherence import run_coherence_stage

    cfg = HumaniserConfig(engine="v4", use_nli=False, use_embeddings=False)
    orig = (
        "Until offline synchronization queues support automatic resumable transfers, "
        "nurses must verify submission receipts manually at the end of each shift."
    )
    flipped = (
        "Because offline synchronization queues support automatic resumable transfers, "
        "nurses must verify submission receipts manually at the end of each shift."
    )
    valid = (
        "Nurses must verify submission receipts manually at the end of each shift "
        "until offline synchronization queues support automatic resumable transfers."
    )
    assert validate_propositions(orig, flipped, mask_protected_spans(orig), "4. Trade-Offs", cfg)[0].overall == "fail"
    assert validate_propositions(orig, valid, mask_protected_spans(orig), "4. Trade-Offs", cfg)[0].overall != "fail"

    assert "an STM32H7 board" in run_coherence_stage("Evaluates latency on an STM32H7 board.", cfg).text


def test_v432_grammatical_scope_propagation_all_nine_operators() -> None:
    """Dependency-driven scope propagation handles without, neither/nor, not, must, may, unless, until, except, only if."""
    cfg = HumaniserConfig(engine="v4", use_nli=False, use_embeddings=False)

    # 1. 'without' preserves scope over coordinated gerunds (no un-negated fragment!)
    g_wo = build_semantic_graph(
        "Replay consumers scan offsets without contending for broker disk throughput or triggering partition rebalances.",
        config=cfg,
    )
    assert len(g_wo.propositions) == 1
    p_wo = next(iter(g_wo.propositions.values()))
    assert p_wo.negated is True and "negation:without" in p_wo.scope_operators

    # 2. Shared verbal negation ('does not ... or ...') propagates to 2nd predicate; 'not ..., but ...' does NOT!
    g_no = build_semantic_graph("The parser does not upload invoices or store credentials externally.", config=cfg)
    assert len(g_no.propositions) == 2 and all(p.negated for p in g_no.propositions.values())

    g_nb = build_semantic_graph("The parser does not call OCR, but writes tokens directly to disk.", config=cfg)
    ps_nb = list(g_nb.propositions.values())
    assert len(ps_nb) == 2 and ps_nb[0].negated is True and ps_nb[1].negated is False

    # 3. Shared modal ('must ... and ...') propagates obligation; distinct 'must ... and may ...' respects boundary!
    g_mm = build_semantic_graph("Workers must validate HMAC signatures and log rejected payloads.", config=cfg)
    assert len(g_mm.propositions) == 2 and all(p.modal_operator == "must" for p in g_mm.propositions.values())

    g_my = build_semantic_graph("Workers must validate HMAC signatures and may cache verified sessions.", config=cfg)
    ps_my = list(g_my.propositions.values())
    assert len(ps_my) == 2 and ps_my[0].modal_operator == "must" and ps_my[1].modal_operator == "may"

    # 4. Correlative 'neither ... nor ...' negates both subjects/predicates
    g_nn = build_semantic_graph("Neither the ingestion worker nor the archival daemon writes plaintext keys.", config=cfg)
    assert len(g_nn.propositions) == 2 and all(p.negated and "negation:neither_nor" in p.scope_operators for p in g_nn.propositions.values())

    # 5. Exception & universal quantifier extraction
    g_ex = build_semantic_graph("All requests require OAuth tokens except health checks.", config=cfg)
    p_ex = next(iter(g_ex.propositions.values()))
    assert p_ex.exceptions and "universal:all" in p_ex.quantifiers

    # 6. Coordinated subordinates propagate 'only if', 'unless', and 'until' links
    g_oi = build_semantic_graph("Standby promotion executes only if primary heartbeats fail and quorum holds.", config=cfg)
    assert sum(1 for r in g_oi.relations if r.rel_type == "condition" and r.exclusive) == 2

    g_un = build_semantic_graph("Jobs abort immediately unless checksum verification succeeds and storage is writable.", config=cfg)
    assert sum(1 for r in g_un.relations if r.rel_type == "condition" and r.negated) == 2

    g_ut = build_semantic_graph("Nurses must verify receipts manually until offline queues support automatic retries.", config=cfg)
    ps_ut = list(g_ut.propositions.values())
    assert ps_ut[0].negated is False and ps_ut[1].negated is True and any(r.cue_text == "until" for r in g_ut.relations)


def test_v432_semantic_alignment_filler_removal_and_contradiction_preservation() -> None:
    """Removing nonessential introductory filler passes NLI alignment while real contradiction STILL hard-fails."""
    cfg = HumaniserConfig(engine="v4", use_nli=True, use_embeddings=True)
    orig = (
        "In today's rapidly evolving healthcare landscape, it is important to note that asynchronous "
        "store-and-forward triage plays a crucial role in reducing unnecessary rural travel."
    )
    concise_valid = "Asynchronous store-and-forward triage reduces unnecessary rural travel."
    concise_contra = "Asynchronous store-and-forward triage increases unnecessary rural travel."

    rep_ok, fac_ok = validate_propositions(orig, concise_valid, mask_protected_spans(orig), "2. Intervention", cfg)
    rep_bad, fac_bad = validate_propositions(orig, concise_contra, mask_protected_spans(orig), "2. Intervention", cfg)

    assert rep_ok.overall != "fail" and fac_ok.passed is True
    assert rep_bad.overall == "fail" and fac_bad.passed is False


def test_v432_confidence_aware_uncertainty_diagnostics_recorded() -> None:
    """ValidationReport records explicit diagnostic cause categories whenever validation is uncertain."""
    cfg = HumaniserConfig(engine="v4", use_nli=False, use_embeddings=False)
    orig = "Because disk latency spiked above 50 ms, workers throttled writes. Metrics stayed visible."
    # Drops the explicit causal subordinator while keeping both facts -> semantic_graph_relations uncertain
    cand = "Disk latency spiked above 50 ms. Workers throttled writes. Metrics stayed visible."
    rep, _ = validate_propositions(orig, cand, mask_protected_spans(orig), "4. Monitoring", cfg)
    assert rep.overall == "uncertain"
    causes = {d["cause"] for d in rep.uncertainty_diagnostics}
    assert "grammatical_scope" in causes


def test_v432_scope_alignment_heldout_benchmark_zero_factual_escape() -> None:
    """Independent 24-case scope & alignment benchmark achieves 0% factual escape and <=10% FRR with local NLI."""
    from eval.scope_alignment_benchmark import run_scope_alignment_benchmark

    res = run_scope_alignment_benchmark(use_nli=True, use_embeddings=True)
    assert res["factual_escape_rate"] == 0.0, f"Factual escape detected: {[r for r in res['rows'] if r['expected']=='fail' and r['observed']=='pass']}"
    assert res["hard_fault_recall"] >= 0.90, f"Hard fault recall {res['hard_fault_recall']} < 0.90"
    assert res["false_rejection_rate"] <= 0.10, f"FRR {res['false_rejection_rate']} > 0.10"


def test_v433_blocks_introduced_latex_markdown_markup_while_allowing_currency() -> None:
    """Reject newly introduced LaTeX/Markdown delimiters ($p < 0.01$, **bold**) without breaking currency ($45 to $50)."""
    cfg = HumaniserConfig(engine="v4", use_nli=False, use_embeddings=False)
    orig_stat = "The biomarker reached 91.4% sensitivity across Cohort A (p < 0.01)."
    cand_latex = "The biomarker reached 91.4% sensitivity across Cohort A ($p < 0.01$)."
    res_latex = validate_factual_consistency(orig_stat, cand_latex, mask_protected_spans(orig_stat), "3. Results", cfg)
    assert res_latex.passed is False
    assert any("[format_artifact]" in f for f in res_latex.failures)

    orig_curr = "Judge Curry ordered average refunds of about $45 to $50 per customer."
    cand_curr = "Judge Curry ordered refunds averaging about $45 to $50 per customer."
    res_curr = validate_factual_consistency(orig_curr, cand_curr, mask_protected_spans(orig_curr), "1. Summary", cfg)
    assert not any("[format_artifact]" in f for f in res_curr.failures)


def test_v433_blocks_unprompted_first_person_drift_on_third_person_source() -> None:
    """Block unprompted 'we'/'our' injection on impersonal source text while keeping genuine first-person originals valid."""
    cfg = HumaniserConfig(engine="v4", use_nli=False, use_embeddings=False)
    orig_3p = "Transformers is the model-definition framework for machine learning models in text and vision tasks."
    cand_1p = "Transformers serves as our model-definition framework for machine learning models in text and vision tasks."
    res_drift = validate_factual_consistency(orig_3p, cand_1p, mask_protected_spans(orig_3p), "1. Overview", cfg)
    assert res_drift.passed is False
    assert any("[perspective]" in f for f in res_drift.failures)

    orig_1p = "We evaluated the assay across 6 teaching hospitals between 2021 and 2023."
    cand_keep_1p = "We tested the assay across 6 teaching hospitals between 2021 and 2023."
    res_ok = validate_factual_consistency(orig_1p, cand_keep_1p, mask_protected_spans(orig_1p), "2. Methods", cfg)
    assert not any("[perspective]" in f for f in res_ok.failures)
