"""V5.1 Offline Regression & Validation Suite.

Covers all essential editorial, grammatical, semantic-modality, Unicode-normalization,
and Hybrid Gemini+Groq multi-provider safeguards without spending live API calls.
"""

from __future__ import annotations

import json
import zipfile
from collections import Counter
from pathlib import Path

import docx
import httpx
import pytest

from humaniser.config import HumaniserConfig
from humaniser.engine.editor_v4 import edit_paragraph_v4
from humaniser.engine.triage import triage_paragraph
from humaniser.llm import DiskResponseCache, GeminiProvider, GroqProvider, QuotaTracker, create_llm_provider
from humaniser.pipeline import HumaniserPipeline
from humaniser.protect.masker import mask_protected_spans, validate_protected_entities
from humaniser.protect.unicode_norm import normalize_for_validation, normalize_llm_typography_artifacts
from humaniser.quality.factual import validate_factual_consistency
from humaniser.quality.grammar import evaluate_grammar
from humaniser.quality.matrix import (
    candidate_beats_original,
    evaluate_candidate_selection,
    evaluate_stylistic_quality,
)
from humaniser.quality.proposition_validator import validate_propositions
from humaniser.semantic.graph import build_semantic_graph, compare_semantic_graphs
from humaniser.review.approval import apply_approval_manifest
from humaniser.structure.models import ContextPack
from humaniser.style.profile import StyleProfile


# ---- 1. Context-Sensitive Grammar Evaluation (All 8 Defect Classes + Technical Non-Penalization) ----

def test_v51_grammar_detects_all_eight_defect_classes() -> None:
    cases = [
        ("In [3] the authors proposed a the nonlinear neural network.", "duplicate_determiner"),
        ("MassRTTC is a integrated real-time control system.", "indefinite_article"),
        ("Sensitive data such CharlieCard IDs cannot leak.", "missing_connector"),
        ("Sensitive data such as CharlieCard IDs and payment data is not sent over the network.", "subject_verb_agreement"),
        ("Each bus stores its GPS reading every 5 seconds and sends them in batches.", "pronoun_number_agreement"),
        ("The manager reviewed every report and approves the changes immediately.", "tense_inconsistency"),
        ("The automated extraction pipeline for digital PDFs across multiple accounting departments.", "incomplete_sentence"),
        ("Normalized mean square error was measured in Jan- March during peak output.", "punctuation_error"),
        ("The model used one-year of historical irradiance records.", "awkward_construction"),
    ]
    for txt, expected_rule in cases:
        g = evaluate_grammar(txt, allow_contractions=False)
        rules = [i.rule_id for i in g.issues]
        assert expected_rule in rules, f"Expected {expected_rule} on {txt!r}, got {rules}"
        assert g.score < 0.96, f"Expected penalized grammar score on {txt!r}, got {g.score}"


def test_v51_grammar_protects_legitimate_academic_and_math_conventions() -> None:
    clean_technical = [
        "We exposed a URL and an XML schema for each an HTML report at an hourly interval.",
        "In [3], the authors achieved 16.51 × 10⁻³ NMSE using a uniform 80% split with a SARIMA baseline.",
        "Development of the new machine and its balance sheet are tied directly to the hardware design.",
        "The data shows that 10 seconds is sufficient when OpenCV checks blur, brightness, and contrast.",
        "Photovoltaic (PV) systems convert solar radiation into electricity reliably (Smith et al., 2024).",
    ]
    for txt in clean_technical:
        g = evaluate_grammar(txt, allow_contractions=False)
        assert g.issue_count == 0, f"Unexpected grammar false positive on {txt!r}: {g.issues}"
        assert g.score == 0.96


# ---- 2. Rebuilt Editorial Ranking & Triage ----

def test_v51_ranking_rewards_valid_grammar_fixes_and_blocks_shortening_and_qualifier_inflation() -> None:
    cfg = HumaniserConfig(engine="v4", edit_mode="conservative", use_nli=False, use_embeddings=False)
    prof = StyleProfile()

    # Valid V5-02 fix (minimal word delta, fixes 3 grammar issues) MUST trigger minimal triage & beat original!
    v502_orig = (
        "In [3] the authors proposed a the nonlinear auto-regressive neural network for predicting the irradiance at Sepang. "
        "They set the training sample size to 80%, validation sample size to 10% and testing sample size to 10% of "
        "one-year of historical global horizontal irradiance data. They achieved NMSE of 16.51 × 10⁻³ in Jan- March."
    )
    v502_fix = (
        "In [3], the authors proposed a nonlinear auto-regressive neural network for predicting irradiance at Sepang. "
        "They set the training sample size to 80%, validation sample size to 10%, and testing sample size to 10% of "
        "one year of historical global horizontal irradiance data. They achieved NMSE of 16.51 × 10⁻³ in Jan–March."
    )
    plan2, q2_o = triage_paragraph(v502_orig, section_title="2. Literature", config=cfg, profile=prof)
    q2_f = evaluate_stylistic_quality(v502_orig, v502_fix, "2. Literature", cfg, prof)
    assert plan2.level in ("minimal", "sentence", "paragraph") and plan2.call_budget >= 1
    assert q2_o.grammar_issue_count >= 3 and q2_f.grammar_issue_count == 0
    assert candidate_beats_original(q2_o, q2_f) is True

    # Valid V5-08 fix (Groq cached clean grammar repair, 0 word deletion) MUST beat original!
    v508_orig = (
        "Our system addresses some security concerns. Sensitive data such CharlieCard IDs and payment data is not sent "
        "over the network. Video frames, which can have identifying information, are not stored on the servers."
    )
    v508_fix = (
        "Our system addresses some security concerns. Sensitive data such as CharlieCard IDs and payment data are not sent "
        "over the network. Video frames, which can contain identifying information, are not stored on the servers."
    )
    plan8, q8_o = triage_paragraph(v508_orig, section_title="4.3 Security", config=cfg, profile=prof)
    q8_f = evaluate_stylistic_quality(v508_orig, v508_fix, "4.3 Security", cfg, prof)
    assert plan8.call_budget >= 1
    assert q8_o.grammar_issue_count == 2 and q8_f.grammar_issue_count == 0
    assert candidate_beats_original(q8_o, q8_f) is True

    # Qualifier deletion (PAIR-36 pattern: dropping 'Most' + heavy cut) MUST NOT inflate technical precision or intent!
    p36_orig = (
        "Most frameworks such as TensorFlow, Theano, Caffe, and CNTK construct a static computation graph once before running data."
    )
    p36_cut = "TensorFlow, Theano, Caffe, and CNTK construct a static computation graph before running data."
    q36_o = evaluate_stylistic_quality(p36_orig, p36_orig, "2. Background", cfg, prof)
    q36_c = evaluate_stylistic_quality(p36_orig, p36_cut, "2. Background", cfg, prof)
    assert q36_c.technical_precision <= q36_o.technical_precision
    assert q36_c.author_intent_preservation < q36_o.author_intent_preservation
    assert candidate_beats_original(q36_o, q36_c) is False


# ---- 3. Modality, Hypothetical, Intent & Epistemic Safeguards ----

def test_v51_modality_and_epistemic_shifts_blocked_while_preserving_valid_paraphrases() -> None:
    cfg = HumaniserConfig(engine="v4", use_nli=False, use_embeddings=False)

    # Regressions observed in V5-07 (Gemini option)
    src_v507 = (
        "The following matrix specifies hypothetical test inputs and expected outputs, not observed results. "
        "Each case is intended to isolate a distinct requirement. A successful future implementation would need to record "
        "the actual output, timestamp and pass or fail status for every execution."
    )
    bad_v507 = (
        "The following matrix specifies hypothetical test inputs and expected outputs, rather than observed results. "
        "Each test case isolates a distinct requirement. A successful future implementation must record "
        "the actual output, timestamp, and pass or fail status for every execution."
    )
    fv_bad = validate_factual_consistency(src_v507, bad_v507, mask_protected_spans(src_v507), "6. Verification", cfg)
    assert not fv_bad.passed
    combined_bad = " ".join(fv_bad.altered_certainty).lower()
    assert "intent/goal modality" in combined_bad
    assert "mandatory requirement" in combined_bad

    # Proposed / hypothetical vs implemented / observed status flip
    src_prop = "The proposed prototype uses an ultrasonic sensor and calibration would compare estimated volume against a graduated container."
    bad_prop = "calibration compares estimated volume against a graduated container in production with observed results."
    fv_prop = validate_factual_consistency(src_prop, bad_prop, mask_protected_spans(src_prop), "4. Design", cfg)
    assert not fv_prop.passed

    # Recommendation ('should') escalated to mandatory ('must')
    src_rec = "Operators should inspect low-confidence rows before export."
    bad_rec = "Operators must inspect low-confidence rows before export."
    fv_rec = validate_factual_consistency(src_rec, bad_rec, mask_protected_spans(src_rec), "5. Workflow", cfg)
    assert not fv_rec.passed

    # Possibility ('may') escalated to certainty ('guarantees'/'always') vs dropped (UNCERTAIN)
    src_pos = "Network jitter may delay batch uploads on congested links."
    bad_cert = "Network jitter always delays batch uploads on congested links."
    fv_cert = validate_factual_consistency(src_pos, bad_cert, mask_protected_spans(src_pos), "4. Network", cfg)
    assert not fv_cert.passed

    unc_drop = "Network jitter delays batch uploads on congested links."
    fv_unc = validate_factual_consistency(src_pos, unc_drop, mask_protected_spans(src_pos), "4. Network", cfg)
    assert fv_unc.status == "uncertain" and len(fv_unc.uncertain_reasons) >= 1

    # Valid intent paraphrase ('is designed to provide' -> 'aims to provide') MUST PASS!
    src_ok = "MassRTTC is an integrated control system that is designed to provide frequent service and maintain passenger comfort."
    cand_ok = "MassRTTC, an integrated control system, aims to provide frequent service while maintaining passenger comfort."
    fv_ok = validate_factual_consistency(src_ok, cand_ok, mask_protected_spans(src_ok), "5. Conclusion", cfg)
    assert fv_ok.passed and fv_ok.status == "pass", f"Unexpected rejection: {fv_ok.failures}"


# ---- 4. Targeted Unicode Normalization ----

def test_v51_unicode_normalization_fixes_groq_artifacts_without_corrupting_math_or_hiding_edits() -> None:
    orig = (
        "In [3], the authors set training to 80% in Jan–March and achieved 16.51 × 10⁻³ NMSE "
        "at ≤ 25 °C across Deutsche\u2014Bücher curves."
    )
    groq_equiv = (
        "In\u202f[3], the authors set training to 80\u202f% in Jan\u2011March and achieved 16.51 × 10⁻³ NMSE "
        "at ≤ 25 °C across Deutsche\u2014Bücher curves."
    )
    # 1. Math/accented chars/en-em dashes MUST survive verbatim
    norm = normalize_for_validation(groq_equiv, reference_text=orig)
    assert "×" in norm and "⁻³" in norm and "≤" in norm and "°C" in norm and "ü" in norm and "\u2014" in norm
    assert "In [3]" in norm and "80%" in norm

    # 2. Validation passes on Groq synthetic U+202F/U+2011 typography
    cfg = HumaniserConfig(engine="v4", use_nli=False, use_embeddings=False)
    fv_eq = validate_factual_consistency(orig, groq_equiv, mask_protected_spans(orig), "2. Review", cfg)
    assert fv_eq.passed, f"Unicode-equivalent Groq output falsely failed: {fv_eq.failures}"

    # 3. Real numeric changes wrapped in U+202F MUST STILL FAIL!
    groq_bad_num = groq_equiv.replace("80\u202f%", "75\u202f%")
    fv_bad = validate_factual_consistency(orig, groq_bad_num, mask_protected_spans(orig), "2. Review", cfg)
    assert not fv_bad.passed and fv_bad.missing_numbers

    # 4. Candidate artifact cleanup removes synthetic U+202F/U+2011 while preserving original-present chars
    cleaned = normalize_llm_typography_artifacts(groq_equiv, orig)
    assert "\u202f" not in cleaned and "\u2011" not in cleaned
    assert "×" in cleaned and "⁻³" in cleaned and "\u2014" in cleaned


# ---- 5. Hybrid Gemini + Groq Workflow & Mocked End-to-End Pipeline ----

def test_v51_hybrid_gemini_groq_selection_quota_resilience_and_docx_safety(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("humaniser.llm.provider.time.sleep", lambda _s: None)

    src_docx = tmp_path / "v51_hybrid.docx"
    doc = docx.Document()
    doc.add_heading("1. Security Architecture", level=1)
    doc.add_paragraph(
        "Our system addresses some security concerns. Sensitive data such CharlieCard IDs and payment data is not sent "
        "over the network. Video frames, which can have identifying information, are not stored on the servers."
    )
    doc.add_paragraph(
        "Kafka buffers burst telemetry from 12,000 gateways reliably. Workers scale horizontally during traffic spikes."
    )
    doc.save(src_docx)

    cache = DiskResponseCache(tmp_path / "cache", enabled=False)
    gem_quota = QuotaTracker(tmp_path / "cache", rpm_limit=30, rpd_limit=50, provider_key="gemini_t")
    groq_quota = QuotaTracker(tmp_path / "cache", rpm_limit=30, rpd_limit=50, provider_key="groq_t")

    class _MockGemini(GeminiProvider):
        def __init__(self) -> None:
            super().__init__(model="gemini-3.5-flash-lite", api_key="AIzaCANARY_HYBRID_01", cache=cache, quota=gem_quota)
            self._client = None

        @property
        def available(self) -> bool:
            return True

        def preflight_check(self):
            from humaniser.llm import PreflightResult
            return PreflightResult(ok=True, provider=self.name, model=self.model, model_verified=True, quota_verified=True, message="OK")

        def _call(self, system_prompt: str, user_prompt: str, *, temperature: float, max_tokens: int, json_mode: bool) -> str | None:
            self.quota.acquire()
            self.quota.record_usage(120, 45, 165)
            # Gemini makes a weak/noisy edit that leaves 'such' unfixed -> lower editorial score
            return (
                "Our system addresses some security concerns. Sensitive data such CharlieCard IDs and payment data is not "
                "transmitted across the network. Video frames are never saved on servers."
            )

    def groq_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "openai/gpt-oss-120b"}]})
        body = json.loads(req.content.decode("utf-8"))
        if "Reply with OK" in body["messages"][-1]["content"]:
            return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})
        # Groq returns a clean fix WITH synthetic U+2011 hyphen to test normalization + best-model selection!
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": (
                                "Our system addresses some real\u2011world security concerns. Sensitive data such as "
                                "CharlieCard IDs and payment data are not sent over the network. Video frames, which "
                                "can have identifying information, are not stored on the servers."
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 110, "completion_tokens": 42, "total_tokens": 152},
            },
        )

    gem = _MockGemini()
    groq = GroqProvider(
        model="openai/gpt-oss-120b",
        api_key="gsk_CANARY_HYBRID_01",
        cache=cache,
        quota=groq_quota,
        transport=httpx.MockTransport(groq_handler),
    )
    cfg = HumaniserConfig(
        engine="v4",
        edit_mode="conservative",
        llm_backend="hybrid",
        num_candidates=2,
        max_rounds=0,
        use_nli=False,
        use_embeddings=False,
        require_human_approval=True,
        cache_dir=str(tmp_path / "cache"),
    )
    res = HumaniserPipeline(cfg, llm=gem, secondary_llm=groq).process_document(src_docx, output_path=tmp_path / "out.docx")
    man = json.loads(res.manifest_json.read_text(encoding="utf-8"))

    # Block 0 (genuine grammar bugs) fixed by Groq candidate with synthetic U+2011 normalized away!
    b0, b1 = man["blocks"][0], man["blocks"][1]
    assert b0["retention_reason"] == "proposed"
    assert "such as CharlieCard IDs and payment data are not" in b0["proposed_text"]
    assert "\u2011" not in b0["proposed_text"]
    # Block 1 (clean control) stays triage=keep with 0 API calls
    assert b1["retention_reason"] == "triage_keep" and b1["proposed_text"] == b1["original_text"]

    # Token telemetry & per-provider isolation recorded cleanly without secrets
    provs = res.api_usage["providers"]
    assert provs[gem.name]["total_tokens"] == 165
    assert provs[groq.name]["total_tokens"] == 152
    assert "AIzaCANARY" not in json.dumps(man) and "gsk_CANARY" not in json.dumps(man)

    # Apply approval & check DOCX XML integrity
    dec = tmp_path / "dec.json"
    dec.write_text(json.dumps({"decisions": {b0["block_id"]: {"approval_status": "approved"}}}), encoding="utf-8")
    out_docx, stats = apply_approval_manifest(res.manifest_json, output_path=tmp_path / "final.docx", decisions_path=dec)
    assert out_docx.exists() and stats["integrity_errors"] == []
    with zipfile.ZipFile(out_docx) as zf:
        xml_txt = zf.read("word/document.xml").decode("utf-8", errors="ignore")
    assert "such as CharlieCard IDs and payment data are not" in xml_txt
    assert "\u2011" not in xml_txt

    # Resilience: if secondary Groq raises 429 on candidate 2, Hybrid continues cleanly via Gemini!
    def groq_429(req: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "limit hit"}})

    groq_fail = GroqProvider(
        model="openai/gpt-oss-120b",
        api_key="gsk_CANARY_HYBRID_02",
        cache=DiskResponseCache(tmp_path / "c2", enabled=False),
        quota=QuotaTracker(tmp_path / "c2", provider_key="groq_429"),
        max_backoff_retries=0,
        transport=httpx.MockTransport(groq_429),
    )
    res_half = edit_paragraph_v4(
        "The worker queues batch jobs via /api/v1/jobs. The worker retries failed HTTP calls. The worker writes logs.",
        context_pack=ContextPack("p1", "1. Workers", "Explain workers."),
        config=HumaniserConfig(engine="v4", num_candidates=2, max_rounds=0, use_nli=False, use_embeddings=False),
        llm=gem,
        secondary_llm=groq_fail,
        profile=StyleProfile(),
        recent_families=[],
        doc_opener_counts=Counter(),
    )
    assert res_half.api_calls_used >= 1 and res_half.factual.passed


# ---- 7. Bounded V5.1 Bug-Fix Pass (FinBotics_V51_review_manifest.json + Unseen Technical Prose) ----

def test_v51_bugfix_p0106_passive_followed_by_sequence_and_true_reversals() -> None:
    """Passive 'X followed by Y' extracts X->Y; faithful 'first X, then Y' passes; true reversals still FAIL."""
    cfg = HumaniserConfig(engine="v4", edit_mode="conservative", use_nli=False, use_embeddings=False)

    # Exact FinBotics p_0106 original vs faithful Groq paraphrase vs genuinely reversed candidates
    p106_orig = (
        "Our prototype shows that different invoice formats route through a shared workflow. "
        "PDF.js extracts native text and coordinates directly from digital PDFs without invoking OCR. "
        "When scanned bills or phone photos arrive, the image route executes quality checks followed by "
        "OpenCV cleanup and PaddleOCR processing so their text boxes and confidence scores feed candidate "
        "invoice fields onto the same review screen."
    )
    p106_groq_faithful = (
        "Our prototype shows that different invoice formats route through a shared workflow. "
        "PDF.js extracts native text and coordinates directly from digital PDFs without invoking OCR. "
        "When scanned bills or phone photos arrive, the image route first performs quality checks, "
        "then applies OpenCV cleanup and PaddleOCR processing; the resulting text boxes and confidence "
        "scores populate candidate invoice fields on the same review screen."
    )
    p106_reversed_then = (
        "Our prototype shows that different invoice formats route through a shared workflow. "
        "PDF.js extracts native text and coordinates directly from digital PDFs without invoking OCR. "
        "When scanned bills or phone photos arrive, the image route first applies OpenCV cleanup and "
        "PaddleOCR processing, then executes quality checks so their text boxes and confidence scores "
        "feed candidate invoice fields onto the same review screen."
    )
    p106_reversed_followed = (
        "Our prototype shows that different invoice formats route through a shared workflow. "
        "PDF.js extracts native text and coordinates directly from digital PDFs without invoking OCR. "
        "When scanned bills or phone photos arrive, the image route executes OpenCV cleanup and "
        "PaddleOCR processing followed by quality checks so their text boxes and confidence scores "
        "feed candidate invoice fields onto the same review screen."
    )

    masked = mask_protected_spans(p106_orig)
    g_orig = build_semantic_graph(p106_orig, section_title="6. Results", config=cfg)
    assert any(
        dc.rel_type == "sequence"
        and "quality checks" in dc.source_span.lower()
        and "opencv" in dc.target_span.lower()
        for dc in g_orig.directed_claims
    ), f"Expected quality checks -> OpenCV sequence, got {g_orig.directed_claims}"

    rep_groq, _ = validate_propositions(p106_orig, p106_groq_faithful, masked, "6. Results", cfg, original_graph=g_orig)
    assert rep_groq.overall == "pass", f"Faithful Groq sequence falsely rejected: {rep_groq.gates}"

    for bad_label, bad_text in [("rev_then", p106_reversed_then), ("rev_followed", p106_reversed_followed)]:
        rep_bad, fac_bad = validate_propositions(p106_orig, bad_text, masked, "6. Results", cfg, original_graph=g_orig)
        assert rep_bad.overall == "fail", f"True sequence reversal ({bad_label}) escaped validation!"
        assert any("reversed sequence" in f.lower() for f in fac_bad.failures)

    # Unseen technical passages: passive 'followed by', 'preceded by', 'caused by', 'required by'
    unseen_pairs = [
        (
            "When a telemetry packet arrives, the gateway executes CRC verification followed by AES-GCM decryption before archival.",
            "When a telemetry packet arrives, the gateway first performs CRC verification, then runs AES-GCM decryption before archival.",
            "When a telemetry packet arrives, the gateway first runs AES-GCM decryption, then performs CRC verification before archival.",
        ),
        (
            "In the LLVM backend, register allocation is preceded by instruction selection during code generation.",
            "In the LLVM backend, instruction selection occurs before register allocation during code generation.",
            "In the LLVM backend, register allocation occurs before instruction selection during code generation.",
        ),
        (
            "Kernel panic, triggered by memory exhaustion, halts the worker node.",
            "Memory exhaustion triggers a kernel panic that halts the worker node.",
            "Kernel panic triggers memory exhaustion on the worker node.",
        ),
    ]
    for src, good, bad in unseen_pairs:
        g_s = build_semantic_graph(src, section_title="3. Architecture", config=cfg)
        d_good = compare_semantic_graphs(g_s, build_semantic_graph(good, section_title="3. Architecture", config=cfg))
        d_bad = compare_semantic_graphs(g_s, build_semantic_graph(bad, section_title="3. Architecture", config=cfg))
        assert not d_good.relation_flip_warnings, f"Valid unseen passive rewrite flagged: {d_good.relation_flip_warnings}"
        assert d_bad.relation_flip_warnings, f"Reversed unseen passive relation escaped: {bad!r}"


def test_v51_bugfix_p0106_possessive_voice_normalization_and_veto_reason_reporting() -> None:
    """Possessive 'Our X -> The X' does not veto genuine clarity fixes, while agency drops & injections stay vetoed."""
    cfg = HumaniserConfig(engine="v4", edit_mode="conservative", use_nli=False, use_embeddings=False)
    prof = StyleProfile()

    p106_orig = (
        "Our prototype shows that different invoice formats route through a shared workflow. "
        "PDF.js extracts native text and coordinates directly from digital PDFs without invoking OCR. "
        "When scanned bills or phone photos arrive, the image route executes quality checks followed by "
        "OpenCV cleanup and PaddleOCR processing so their text boxes and confidence scores feed candidate "
        "invoice fields onto the same review screen."
    )
    p106_gem = (
        "The prototype shows that different invoice formats route through a shared workflow. "
        "PDF.js extracts native text and coordinates directly from digital PDFs without invoking OCR. "
        "When scanned bills or phone photos arrive, the image route executes quality checks followed by "
        "OpenCV cleanup and PaddleOCR processing. These steps allow text boxes and confidence scores to "
        "feed candidate invoice fields onto the same review screen."
    )
    p106_cosmetic = p106_orig.replace("Our prototype", "The prototype")

    q_o = evaluate_stylistic_quality(p106_orig, p106_orig, "6. Results", cfg, prof)
    q_g = evaluate_stylistic_quality(p106_orig, p106_gem, "6. Results", cfg, prof)
    q_c = evaluate_stylistic_quality(p106_orig, p106_cosmetic, "6. Results", cfg, prof)

    ok_g, reason_g = evaluate_candidate_selection(q_o, q_g, min_margin=cfg.min_v4_improvement_margin)
    assert ok_g is True, f"Expected p_0106 Gemini fix to beat original, vetoed by: {reason_g}"
    assert q_g.author_intent_preservation == pytest.approx(0.95, abs=0.01)

    ok_c, _ = evaluate_candidate_selection(q_o, q_c, min_margin=cfg.min_v4_improvement_margin)
    assert ok_c is False, "Cosmetic-only 'Our -> The' edit must NOT be accepted!"

    # Explicit 1st-person subject agency drop ("We plan..." -> "The system...") MUST remain hard-vetoed with clear reason!
    p121_orig = (
        "We also plan to tune confidence thresholds and let users configure validation rules, "
        "so we intend to add proper login security."
    )
    p121_agency_drop = (
        "The system lets users configure validation rules. Plans also include tuning confidence thresholds "
        "and adding proper login security."
    )
    q121_o = evaluate_stylistic_quality(p121_orig, p121_orig, "8. Conclusion", cfg, prof)
    q121_c = evaluate_stylistic_quality(p121_orig, p121_agency_drop, "8. Conclusion", cfg, prof)
    ok_drop, why_drop = evaluate_candidate_selection(q121_o, q121_c, min_margin=cfg.min_v4_improvement_margin)
    assert ok_drop is False and "author_intent_preservation_drop" in why_drop

    # Unprompted 1st-person injection ("The scheduler..." -> "We designed the scheduler...") MUST remain hard-vetoed!
    unseen_3p = (
        "The distributed scheduler partitions incoming telemetry queues across regional brokers so consumer lag stays bounded "
        "during peak ingestion bursts across multiple availability zones and failover scenarios."
    )
    unseen_1p_injected = (
        "We designed the distributed scheduler to partition incoming telemetry queues across regional brokers. "
        "This design keeps consumer lag bounded during peak ingestion bursts across availability zones and failovers."
    )
    qu_o = evaluate_stylistic_quality(unseen_3p, unseen_3p, "3. Design", cfg, prof)
    qu_c = evaluate_stylistic_quality(unseen_3p, unseen_1p_injected, "3. Design", cfg, prof)
    ok_inj, why_inj = evaluate_candidate_selection(qu_o, qu_c, min_margin=cfg.min_v4_improvement_margin)
    assert ok_inj is False and "author_intent_preservation_drop" in why_inj


def test_v51_bugfix_p0121_coord_premodifier_agreement_and_unseen_technical_passages() -> None:
    """Coordinated pre-modifiers ('regional-language and handwriting support are') are valid; true SVA defects still fail."""
    # Valid coordinated pre-modifier constructions (FinBotics p_0121 + unseen technical prose)
    valid_coord_premod = [
        "On the recognition side, regional-language and handwriting support are not in place yet.",
        "On the recognition side, regional-language and handwriting support is not in place yet.",
        "Hardware and software verification are required before flight readiness review.",
        "Input, schema, and output validation are executed on every RPC boundary.",
        "Static and dynamic analysis are combined in the CI pipeline to bound latency.",
    ]
    for sent in valid_coord_premod:
        g = evaluate_grammar(sent, allow_contractions=False)
        assert g.issue_count == 0, f"False positive grammar issue on {sent!r}: {g.issues}"
        assert g.score == 0.96

    # Genuine subject-verb disagreement MUST STILL BE CAUGHT!
    invalid_sva = [
        "The system support are not in place yet.",
        "This neural classifier are sensitive to lighting artifacts.",
        "Regional-language support and handwriting support is not in place yet.",
        "Static analysis and dynamic profiling is required before release.",
        "The telemetry buffer and audit log is flushed every 10 seconds.",
    ]
    for sent in invalid_sva:
        g = evaluate_grammar(sent, allow_contractions=False)
        rules = [i.rule_id for i in g.issues]
        assert "subject_verb_agreement" in rules, f"Missed genuine SVA defect on {sent!r}: {rules}"

    # Verify full p_0121 triages cleanly to 'keep' (no spurious grammar call spent!)
    cfg = HumaniserConfig(engine="v4", edit_mode="conservative", use_nli=False, use_embeddings=False)
    p121 = (
        "Broader testing will require a larger collection of real invoices gathered with consent, while table parsing "
        "for difficult multi-line bills needs further work. On the recognition side, regional-language and handwriting "
        "support are not in place yet. We also plan to tune confidence thresholds and let users configure validation "
        "rules, so we intend to add proper login security. Direct XML import testing inside TallyPrime remains to be done as well."
    )
    plan, q = triage_paragraph(p121, section_title="8. Conclusion & Future Scope", config=cfg, profile=StyleProfile())
    assert q.grammar_issue_count == 0 and plan.level == "keep" and plan.call_budget == 0
