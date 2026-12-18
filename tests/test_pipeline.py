"""Comprehensive v3 test suite covering Amendments 1–13 and FinBotics V2 regressions."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

from humaniser.config import HumaniserConfig
from humaniser.engine.optimizer import optimize_paragraph
from humaniser.ingest.docx_reader import read_docx
from humaniser.llm.provider import (
    DiskResponseCache,
    GeminiProvider,
    LLMProvider,
    PreflightResult,
    QuotaExhaustedError,
    QuotaTracker,
)
from humaniser.pipeline import HumaniserPipeline
from humaniser.protect.masker import mask_protected_spans, restore_protected_spans
from humaniser.quality.experimental import EXPERIMENTAL_DISCLAIMER, measure_experimental_signals
from humaniser.quality.factual import validate_factual_consistency
from humaniser.quality.matrix import evaluate_stylistic_quality
from humaniser.review.approval import apply_approval_manifest
from humaniser.style.profile import StyleProfile, extract_style_profile_from_paragraphs
from humaniser.writeback.docx_writer import _replace_paragraph_text_preserving_xml

_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_M_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"


class MockScriptedLLM(LLMProvider):
    """Deterministic scripted LLM for testing candidate loops, repairs, and quota exhaustion."""

    name = "mock:gemini-3.5-flash-lite"

    def __init__(self, responses: list[str | Exception], *, preflight_ok: bool = True) -> None:
        super().__init__(cache=DiskResponseCache(".tmp_cache", enabled=False))
        self._responses = list(responses)
        self._preflight_ok = preflight_ok
        self.calls = 0

    def preflight_check(self) -> PreflightResult:
        return PreflightResult(
            ok=self._preflight_ok,
            provider=self.name,
            model="gemini-3.5-flash-lite",
            model_verified=self._preflight_ok,
            quota_verified=self._preflight_ok,
            message="Mock preflight OK" if self._preflight_ok else "Mock invalid model / quota exhausted",
        )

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
        if not self._responses:
            return None
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _build_complex_docx(path: Path) -> Path:
    """Create a DOCX containing every skipped block type (Amendment 10) plus protected XML elements."""
    doc = Document()

    # Front matter, Declaration, Certificate, Signatures, TOC
    doc.add_paragraph("DECLARATION")
    doc.add_paragraph(
        "We have properly cited and referenced every source used in preparing this report in partial fulfillment of the requirements."
    )
    doc.add_paragraph("1) ____________________ Moksh Mathukia")
    doc.add_paragraph("Date: ____________________")

    doc.add_paragraph("CERTIFICATE")
    doc.add_paragraph(
        'This is to certify that the project titled "FinBotics" is a bonafide record of academic work.'
    )
    doc.add_paragraph("Examiner Name & Signature")

    doc.add_paragraph("Table of Contents")
    doc.add_paragraph("1. Introduction . . . . . . . . . . . . . . . . . . . . 1")
    doc.add_paragraph("2. Methodology . . . . . . . . . . . . . . . . . . . . 4")

    # Body start
    doc.add_heading("1. Introduction", level=1)
    doc.add_paragraph(
        "PDF.js reads digital invoices directly and extracts text along with x-y coordinates. "
        "By contrast, scanned bills pass through OpenCV before PaddleOCR extracts text boxes at 300 dpi (Patel et al., 2023)."
    )

    # Previously generated suggestion (Amendment 10)
    prev_sugg = doc.add_paragraph("[Humanised] Previously generated suggestion that must be skipped automatically.")
    assert prev_sugg is not None

    # Equation paragraph with real OOXML m:oMath element (Amendment 10)
    eq_p = doc.add_paragraph()
    omath = OxmlElement("m:oMath")
    eq_p._p.append(omath)
    eq_p.add_run("F1 = 2PR / (P + R)")

    # Caption (Amendment 10)
    doc.add_paragraph("Figure 1: Hybrid invoice extraction pipeline.")

    # Body paragraph under Results with explicit limitation (FinBotics V2 regression target)
    doc.add_heading("2. Results", level=1)
    doc.add_paragraph(
        "At its current implementation stage, FinBotics remains a college prototype and is not production accounting software. "
        "Accuracy drops below 150 dpi on low-contrast thermal receipts, so validation checks must flag ambiguous totals for manual review."
    )

    # References (Amendment 10)
    doc.add_heading("References", level=1)
    doc.add_paragraph("1. Mozilla. PDF.js: JavaScript PDF rendering library. https://mozilla.github.io/pdf.js/")

    doc.save(str(path))
    return path


def test_defaults_follow_amendments() -> None:
    cfg = HumaniserConfig()
    assert cfg.writeback_mode == "replace"
    assert cfg.llm_backend == "gemini"
    assert cfg.gemini_model == "gemini-3.5-flash-lite"
    assert cfg.num_candidates == 2
    assert cfg.max_rounds == 2
    assert cfg.require_human_approval is True
    assert cfg.enable_experimental_signals is False


def test_amendment_10_skips_declarations_certificates_signatures_toc_equations_and_suggestions(tmp_path: Path) -> None:
    src = _build_complex_docx(tmp_path / "full_report.docx")
    model = read_docx(src, HumaniserConfig())

    types = {b.block_type for b in model.blocks}
    assert "declaration" in types
    assert "certificate" in types
    assert "signature" in types
    assert "toc_entry" in types
    assert "equation" in types
    assert "caption" in types
    assert "reference" in types
    assert "previous_suggestion" in types

    # Only the 2 real body paragraphs should be targeted!
    assert len(model.target_blocks) == 2
    assert all(b.block_type == "body" for b in model.target_blocks)


def test_amendment_4_expected_entity_occurrence_counts_and_finbotics_duplicated_library_regression() -> None:
    cfg_strict = HumaniserConfig(use_embeddings=False, entity_protection_mode="strict")
    cfg_cat = HumaniserConfig(use_embeddings=False, entity_protection_mode="category_aware")
    # PDF.js appears TWICE in original; OpenCV appears ONCE
    orig = (
        "PDF.js parses native digital invoices quickly, and PDF.js also returns x-y coordinates. "
        "Scanned pages are cleaned by OpenCV before export."
    )
    masked = mask_protected_spans(orig)
    assert masked.expected_counts["PDF.js"] == 2
    assert masked.expected_counts["OpenCV"] == 1

    # Valid rewrite preserving exact 2x PDF.js and 1x OpenCV -> PASS in both modes
    valid = (
        "For native digital invoices, PDF.js parses text quickly while PDF.js supplies exact x-y coordinates. "
        "OpenCV cleans scanned pages before export."
    )
    res_ok = validate_factual_consistency(orig, valid, masked, "2. Methodology", cfg_strict)
    assert res_ok.passed, res_ok.failures

    # Consolidated 2x PDF.js -> 1x PDF.js: FAILS in strict mode, PASSES in category_aware mode!
    dropped = (
        "For native digital invoices, PDF.js parses text quickly and returns x-y coordinates. "
        "OpenCV cleans scanned pages before export."
    )
    res_drop_strict = validate_factual_consistency(orig, dropped, masked, "2. Methodology", cfg_strict)
    assert not res_drop_strict.passed
    assert any("PDF.js" in e for e in res_drop_strict.entity_count_mismatches)
    res_drop_cat = validate_factual_consistency(orig, dropped, masked, "2. Methodology", cfg_cat)
    assert res_drop_cat.passed

    # FinBotics V2 regression: duplicated library name ("OpenCV OpenCV") -> FAIL in BOTH modes
    dup = (
        "For native digital invoices, PDF.js parses text quickly while PDF.js returns x-y coordinates. "
        "OpenCV OpenCV cleans scanned pages before export."
    )
    res_dup = validate_factual_consistency(orig, dup, masked, "2. Methodology", cfg_cat)
    assert not res_dup.passed
    assert any("OpenCV" in e for e in res_dup.entity_count_mismatches)


def test_amendment_6_and_12_factual_checks_catch_finbotics_regressions_beyond_embeddings() -> None:
    cfg = HumaniserConfig(use_embeddings=False)
    orig = (
        "At its current stage, FinBotics remains a college prototype and is not production accounting software. "
        "The validator must check totals when scan resolution falls below 150 dpi (Patel et al., 2023)."
    )
    masked = mask_protected_spans(orig)

    # 1. FinBotics V2 regression: Missing limitation ("not production" / "college prototype" dropped)
    missing_lim = (
        "At its current stage, FinBotics is production accounting software. "
        "The validator must check totals when scan resolution falls below 150 dpi (Patel et al., 2023)."
    )
    r_lim = validate_factual_consistency(orig, missing_lim, masked, "6. Results", cfg)
    assert not r_lim.passed
    assert r_lim.contradictions or r_lim.altered_certainty

    # 2. FinBotics V2 regression: Hallucinated TOC description
    hallucinated_toc = (
        "Section 6 outlines the prototype findings. "
        "At its current stage, FinBotics remains a college prototype and is not production accounting software. "
        "The validator must check totals when scan resolution falls below 150 dpi (Patel et al., 2023)."
    )
    r_toc = validate_factual_consistency(orig, hallucinated_toc, masked, "6. Results", cfg)
    assert not r_toc.passed
    assert any("Hallucinated TOC" in a for a in r_toc.unsupported_additions)

    # 3. Changed requirement modality ("must" downgraded to "may optionally")
    weakened_req = (
        "At its current stage, FinBotics remains a college prototype and is not production accounting software. "
        "The validator may optionally check totals when scan resolution falls below 150 dpi (Patel et al., 2023)."
    )
    r_req = validate_factual_consistency(orig, weakened_req, masked, "6. Results", cfg)
    assert not r_req.passed
    assert r_req.changed_requirements

    # 4. Directional contradiction ("below 150 dpi" -> "above 150 dpi")
    flipped = (
        "At its current stage, FinBotics remains a college prototype and is not production accounting software. "
        "The validator must check totals when scan resolution rises above 150 dpi (Patel et al., 2023)."
    )
    r_flip = validate_factual_consistency(orig, flipped, masked, "6. Results", cfg)
    assert not r_flip.passed
    assert any("below" in c for c in r_flip.contradictions)

    # 5. Altered certainty: hedging added inside factual Results section
    hedged = (
        "At its current stage, FinBotics likely remains a college prototype and is not production accounting software. "
        "The validator must check totals when scan resolution falls below 150 dpi (Patel et al., 2023)."
    )
    r_hedge = validate_factual_consistency(orig, hedged, masked, "6. Results", cfg)
    assert not r_hedge.passed
    assert r_hedge.altered_certainty


def test_amendment_5_xml_safe_replacement_preserves_hyperlinks_fields_bookmarks_and_numbering(tmp_path: Path) -> None:
    doc = Document()
    p = doc.add_paragraph()

    # Add numbering (w:numPr), bookmarkStart/End, plain run, hyperlink, and fldSimple cross-reference
    p_pr = p._p.get_or_add_pPr()
    num_pr = OxmlElement("w:numPr")
    p_pr.append(num_pr)

    bm_start = OxmlElement("w:bookmarkStart")
    bm_start.set(qn("w:id"), "0")
    bm_start.set(qn("w:name"), "sec_intro")
    p._p.append(bm_start)

    p.add_run("See ")

    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("w:anchor"), "pdfjs_ref")
    h_r = OxmlElement("w:r")
    h_t = OxmlElement("w:t")
    h_t.text = "PDF.js docs"
    h_r.append(h_t)
    hyperlink.append(h_r)
    p._p.append(hyperlink)

    p.add_run(" and ")

    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "REF Fig1 \\h")
    f_r = OxmlElement("w:r")
    f_t = OxmlElement("w:t")
    f_t.text = "Figure 1"
    f_r.append(f_t)
    fld.append(f_r)
    p._p.append(fld)

    p.add_run(" for details.")

    bm_end = OxmlElement("w:bookmarkEnd")
    bm_end.set(qn("w:id"), "0")
    p._p.append(bm_end)

    # Replace text while keeping both protected inline elements intact
    from humaniser.structure.models import RunStyle

    from humaniser.writeback.docx_writer import _visible_text_of_elements

    ok = _replace_paragraph_text_preserving_xml(
        p,
        "Consult PDF.js docs alongside Figure 1 for full extraction details.",
        RunStyle(font_name="Calibri", font_size_pt=11.0),
    )
    assert ok is True
    # Verify full OOXML visible text (including inside <w:hyperlink> and <w:fldSimple>)
    assert _visible_text_of_elements([p._p]) == "Consult PDF.js docs alongside Figure 1 for full extraction details."
    assert p._p.find(f"{_W_NS}pPr/{_W_NS}numPr") is not None
    assert p._p.find(f"{_W_NS}hyperlink") is not None
    assert p._p.find(f"{_W_NS}fldSimple") is not None
    assert p._p.find(f"{_W_NS}bookmarkStart") is not None
    assert p._p.find(f"{_W_NS}bookmarkEnd") is not None

    # If candidate drops a hyperlink's visible text, XML guard MUST abort and leave paragraph intact!
    ok_unsafe = _replace_paragraph_text_preserving_xml(
        p,
        "Consult external docs for full extraction details.",
        RunStyle(),
    )
    assert ok_unsafe is False
    assert "PDF.js docs" in p.text


def test_amendments_1_2_3_7_9_optimizer_validates_against_original_and_blocks_rejected_candidates() -> None:
    cfg = HumaniserConfig(
        llm_backend="gemini",
        num_candidates=2,
        max_rounds=2,
        use_embeddings=False,
        enable_experimental_signals=True,
    )
    orig = (
        "The system ingests PDF files through /api/v1/extract. "
        "The system extracts x-y coordinates using PDF.js. "
        "The system exports validated invoices into TallyPrime XML."
    )
    # Candidate 1: FAILS factual validation (drops TallyPrime XML)
    bad_cand = "PDF.js reads /api/v1/extract uploads and extracts x-y coordinates."
    # Candidate 2: PASSES factual validation (has repetitive starter so Round 1 triggers)
    good_cand = (
        "The system accepts PDF files through /api/v1/extract. "
        "The system extracts x-y coordinates with PDF.js. "
        "Validated invoices then export to TallyPrime XML."
    )
    # Round 1 repair: drifts factually from ORIGINAL (drops x-y coordinates & adds unsupported number 999) -> MUST ROLL BACK!
    bad_repair = json.dumps({"S2": "Using PDF.js, the pipeline extracts 999 fields."})

    llm = MockScriptedLLM([bad_cand, good_cand, bad_repair])
    opt = optimize_paragraph(
        orig,
        section_title="2. Methodology",
        config=cfg,
        llm=llm,
        profile=StyleProfile(),
        recent_families=[],
        doc_opener_counts=Counter(),
    )

    assert opt.accepted_revision is True
    assert opt.factual.passed is True
    assert opt.final_text == good_cand  # Rolled back bad repair, kept Round 0 valid winner!
    assert len(opt.revision_history) == 3
    assert opt.revision_history[0].factual.passed is False
    assert opt.revision_history[2].accepted is False
    assert "ROLLED BACK" in opt.revision_history[2].reason

    # Amendment 3: Experimental signals are strictly informational with disclaimer
    assert opt.experimental.enabled is True
    assert "must not be treated as proof of authorship" in opt.experimental.disclaimer
    exp_off = measure_experimental_signals(orig, HumaniserConfig(enable_experimental_signals=False))
    assert exp_off.enabled is False
    assert exp_off.disclaimer == EXPERIMENTAL_DISCLAIMER


def test_amendments_8_11_12_13_preflight_quota_approval_and_no_rejected_exports(tmp_path: Path) -> None:
    src = _build_complex_docx(tmp_path / "finbotics_sample.docx")

    # Amendment 13: Preflight failure halts before processing any paragraph
    cfg_fail = HumaniserConfig(llm_backend="gemini", verify_api_preflight=True, use_embeddings=False)
    bad_preflight_llm = MockScriptedLLM([], preflight_ok=False)
    with pytest.raises(RuntimeError, match="Preflight verification failed"):
        HumaniserPipeline(cfg_fail, llm=bad_preflight_llm).process_document(src)
    assert bad_preflight_llm.calls == 0

    # Amendment 13: GeminiProvider without GEMINI_API_KEY fails preflight cleanly
    no_key = GeminiProvider(model="gemini-3.5-flash-lite", api_key="")
    pf = no_key.preflight_check()
    assert pf.ok is False
    assert "GEMINI_API_KEY" in pf.message

    # Amendment 8: Persistent disk cache + QuotaTracker RPD exhaustion
    cache = DiskResponseCache(tmp_path / "cache", enabled=True)
    cache.set("k1", "gemini:3.5", "cached_reply")
    cache2 = DiskResponseCache(tmp_path / "cache", enabled=True)
    assert cache2.get("k1") == "cached_reply"

    qt = QuotaTracker(tmp_path / "qcache", rpm_limit=10, rpd_limit=1)
    qt.acquire()
    with pytest.raises(QuotaExhaustedError):
        qt.acquire()

    # Amendment 12: If ALL candidates fail factual gate for paragraph 1, and paragraph 2 hits QuotaExhaustedError,
    # pipeline finishes gracefully, stages approval manifest, and NEVER exports any rejected candidate!
    cfg_stage = HumaniserConfig(
        llm_backend="gemini",
        num_candidates=2,
        max_rounds=0,
        require_human_approval=True,
        use_embeddings=False,
        cache_dir=str(tmp_path / "run_cache"),
    )
    scripted = MockScriptedLLM(
        [
            "Hallucinated TOC: Section 1 outlines PDF.js OpenCV OpenCV.",  # P1 C1 -> factual FAIL
            "Missing everything and wrong numbers 999.",  # P1 C2 -> factual FAIL
            QuotaExhaustedError("429 RESOURCE_EXHAUSTED"),  # P2 -> graceful halt
        ],
        preflight_ok=True,
    )
    out_docx = tmp_path / "finbotics_sample_humanised.docx"
    res = HumaniserPipeline(cfg_stage, llm=scripted).process_document(src, out_docx)
    assert res.awaiting_approval is True
    assert res.output_docx is None  # Waits for human approval!
    assert res.quota_halted is True
    assert res.manifest_json.exists()
    assert res.report_html is not None and res.report_html.exists()

    # Even if someone tries to force-approve the factually-failed block in decisions JSON,
    # apply_approval_manifest MUST block it and preserve original text!
    manifest = json.loads(res.manifest_json.read_text(encoding="utf-8"))
    p1_id = manifest["blocks"][0]["block_id"]
    dec_file = tmp_path / "forced_decisions.json"
    dec_file.write_text(
        json.dumps({"decisions": {p1_id: {"approval_status": "approved"}}}),
        encoding="utf-8",
    )
    written_docx, stats = apply_approval_manifest(
        res.manifest_json, output_path=out_docx, decisions_path=dec_file
    )
    assert written_docx.exists()
    assert stats["approved_applied"] == 0
    assert stats["blocked_factual"] == 1

    # Verify exported DOCX has exact same paragraph count (replace mode, no duplicates!) & zero rejected text
    orig_doc = Document(str(src))
    new_doc = Document(str(written_docx))
    assert len(new_doc.paragraphs) == len(orig_doc.paragraphs)
    full_exported = "\n".join(p.text for p in new_doc.paragraphs)
    assert "Hallucinated TOC" not in full_exported
    assert "OpenCV OpenCV" not in full_exported
    assert "Missing everything" not in full_exported


def test_real_style_profile_extraction_and_stylistic_matrix() -> None:
    samples = [
        "We built FinBotics to reduce manual billing work. After checking the uploaded file type, the system skips OCR on digital PDFs so they process faster; scans go through OpenCV first.",
        "Validation checks point out likely mistakes, while final judgement stays with the accountant. They verify that mandatory fields are present and numeric totals match.",
    ]
    prof = extract_style_profile_from_paragraphs(samples, name="author")
    assert prof.sample_count == 2
    assert prof.first_person_plural_rate >= 0.5
    assert "AUTHOR STYLE PREFERENCES" in prof.to_prompt_guidance()

    cfg = HumaniserConfig(use_embeddings=False)
    q = evaluate_stylistic_quality(samples[0], samples[0], "1. Introduction", cfg, prof)
    assert 0.0 <= q.overall_score <= 1.0
    assert q.clarity >= 0.8
