"""V6 Comprehensive Linguistic & Semantic Editing Engine — Offline Regression Suite.

Tests:
1. Phase 10 coordinated future-plan scope propagation ('plan to tune X and let users configure Y')
   + active prospective-to-implemented fact blocking + Phase 3 grammar audit fixes.
2. Phase 4 six-level linguistic analysis (L1-L6): mismatched connectives ('Although...also',
   spurious causal ', so '), bare demonstrative subjects ('This gives...'), repeated subordinators,
   colloquial register, flat rhythm, and domain-general L6 dynamic terminology clustering.
3. Phase 11 12-dimension quality ranking & zero-cumulative-drift selection (pass > uncertain > fail,
   zero perplexity/detector optimization).
4. Phase 5, 6, 12, 14 end-to-end mocked Gemini + Groq multi-approach reconstruction, cross-model
   critique, critique-driven revision, Phase 12 document-wide review, companion report generation,
   human approval & DOCX XML integrity verification, and Phase 9 MLX QLoRA JSONL recipe export.
"""

from __future__ import annotations

import json
import zipfile
from collections import Counter
from pathlib import Path

import docx
import httpx

from humaniser.config import HumaniserConfig
from humaniser.engine.collaborative_v6 import edit_paragraph_v6
from humaniser.linguistic.multilevel import analyze_document_l6, analyze_paragraph_multilevel
from humaniser.llm import DiskResponseCache, GeminiProvider, GroqProvider, QuotaTracker
from humaniser.mlx_recipe import export_verified_human_sft_jsonl
from humaniser.pipeline import HumaniserPipeline
from humaniser.protect.masker import mask_protected_spans
from humaniser.quality.grammar import evaluate_grammar
from humaniser.quality.proposition_validator import validate_propositions
from humaniser.quality.ranking_v6 import evaluate_v6_quality, select_best_v6_candidate
from humaniser.review.approval import apply_approval_manifest
from humaniser.semantic.graph import build_semantic_graph
from humaniser.structure.models import ContextPack, ValidationReport
from humaniser.style.profile import StyleProfile


# ---- 1. Phase 10 Coordinated Future-Plan Scope Propagation & Grammar Audit Fixes ----

def test_v6_phase10_coordinated_future_plan_scope_blocks_implemented_hallucination() -> None:
    cfg = HumaniserConfig(engine="v6", use_nli=False, use_embeddings=False)
    src = (
        "Broader testing will require a larger collection of real invoices gathered with consent, while table parsing "
        "for difficult multi-line bills needs further work. On the recognition side, regional-language and handwriting "
        "support are not in place yet. We also plan to tune confidence thresholds and let users configure validation "
        "rules, so we intend to add proper login security. Direct XML import testing inside TallyPrime remains to be done as well."
    )
    halluc = (
        "Broader testing will require a larger collection of real invoices gathered with consent, while table parsing "
        "for difficult multi-line bills needs further work. On the recognition side, regional-language and handwriting "
        "support are not in place. The system lets users configure validation rules. Plans also include tuning confidence "
        "thresholds and adding proper login security, while direct XML import testing inside TallyPrime remains to be done as well."
    )
    faithful = (
        "Broader testing will require a larger collection of real invoices gathered with consent, while table parsing "
        "for difficult multi-line bills needs further work. On the recognition side, regional-language and handwriting "
        "support are not yet implemented. We also plan to tune confidence thresholds, allow users to configure validation "
        "rules, and add authentication security. Direct XML import testing inside TallyPrime remains to be completed."
    )
    g_src = build_semantic_graph(src, section_title="8. Conclusion & Future Scope", config=cfg)
    prosp_texts = [p.text.lower() for p in g_src.propositions.values() if "prospective:plan_to" in p.scope_operators]
    assert any("tune confidence thresholds" in t for t in prosp_texts)
    assert any("let users configure validation rules" in t for t in prosp_texts)

    masked = mask_protected_spans(src)
    rep_bad, fac_bad = validate_propositions(src, halluc, masked, "8. Conclusion & Future Scope", cfg, original_graph=g_src)
    assert rep_bad.overall == "fail"
    assert any("planned/future action into implemented present fact" in f.lower() for f in fac_bad.failures)

    rep_ok, fac_ok = validate_propositions(src, faithful, masked, "8. Conclusion & Future Scope", cfg, original_graph=g_src)
    assert rep_ok.overall != "fail", f"Faithful 3-item plan rewrite falsely failed: {fac_ok.failures}"


def test_v6_phase3_grammar_audit_fixes_of_pp_us_initialism_and_pronouns() -> None:
    # Previously false positives: MUST now score 0.96 with 0 issues
    for clean in [
        "The evaluation of precision and recall is reported in Table 2.",
        "Development of the new machine and its balance sheet are tied directly to the hardware design.",
        "The telemetry module complies with a U.S. standard for encrypted storage.",
    ]:
        g = evaluate_grammar(clean, allow_contractions=False)
        assert g.issue_count == 0 and g.score == 0.96, f"Unexpected FP on {clean!r}: {g.issues}"

    # Previously missed personal-pronoun SVA defects: MUST now catch BOTH!
    g_bad = evaluate_grammar("They is running locally and it are fast.", allow_contractions=False)
    spans = [i.span for i in g_bad.issues if i.rule_id == "subject_verb_agreement"]
    assert "They is" in spans and "it are" in spans


# ---- 2. Phase 4 Multilevel Analysis (L1-L6) & Phase 11 12-Dim Zero-Drift Ranking ----

def test_v6_multilevel_l1_to_l6_detects_real_structural_defects_without_flagging_clean_prose() -> None:
    cfg = HumaniserConfig(engine="v6", edit_mode="conservative", use_nli=False, use_embeddings=False)
    # Domain-general L6 dynamic terminology clustering (non-FinBotics distributed-systems doc!)
    doc_blocks = [
        ("b1", "1. Intro", "The real-time scheduler dispatches telemetry packets across regional Kafka brokers with bounded latency."),
        ("b2", "2. Design", "Our realtime scheduler relies on PostgreSQL checkpoints. Although the broker stores offsets, it also compacts expired segments."),
        ("b3", "3. Details", "This gives operators a simple way to inspect queue lag. The metric logs sit around the same bucket."),
    ]
    l6 = analyze_document_l6(doc_blocks)
    assert any("real-time" in forms and "realtime" in forms for forms in l6.terminology_variants.values())

    ana_b2 = analyze_paragraph_multilevel(doc_blocks[1][2], section_title="2. Design", config=cfg, doc_profile=l6)
    assert any(m["kind"] == "concessive_additive_clash" for m in ana_b2.mismatched_connectives)
    assert ana_b2.terminology_inconsistencies
    assert ana_b2.plan.level in ("targeted_polish", "structural_reconstruct")

    ana_b3 = analyze_paragraph_multilevel(doc_blocks[2][2], section_title="3. Details", config=cfg, doc_profile=l6)
    assert any(bd["span"] == "This gives" for bd in ana_b3.bare_demonstrative_sentences)
    assert ana_b3.colloquial_phrases

    # Clean, concise technical paragraph stays 'keep' (0 forced edits!)
    clean_p = (
        "At its current implementation stage, this remains a research prototype rather than production software. "
        "Extraction accuracy depends on scan quality and template layout, so manual verification is required before export."
    )
    ana_clean = analyze_paragraph_multilevel(clean_p, section_title="6. Limitations", config=cfg, doc_profile=l6)
    assert ana_clean.plan.level == "keep" and ana_clean.plan.structural_defect_count == 0


def test_v6_ranking_zero_drift_prefers_pass_over_uncertain_and_rewards_structural_repair() -> None:
    cfg = HumaniserConfig(engine="v6", edit_mode="structural", use_nli=False, use_embeddings=False)
    orig = (
        "Although an OCR tool locates text regions and recognizes their characters, it also assigns a confidence score to each word. "
        "This gives reviewers a fast way to check low-quality scans."
    )
    fixed = (
        "An OCR engine locates text regions, recognizes their characters, and assigns a confidence score to each word. "
        "These confidence scores allow reviewers to audit low-quality scans quickly."
    )
    q_o = evaluate_v6_quality(orig, orig, "2. Literature", cfg)
    q_f = evaluate_v6_quality(orig, fixed, "2. Literature", cfg)
    assert q_f.structural_defects < q_o.structural_defects
    assert q_f.overall_score > q_o.overall_score

    rep_pass = ValidationReport(overall="pass", semantic_similarity=0.95)
    rep_unc = ValidationReport(overall="uncertain", semantic_similarity=0.94, uncertain_reasons=["check"])
    rep_fail = ValidationReport(overall="fail", semantic_similarity=0.80)

    # Even if an uncertain candidate ties or slightly edges out a clean pass candidate, clean PASS MUST win!
    best_idx, _ = select_best_v6_candidate(
        q_o,
        [
            ("c_fail", fixed, rep_fail, q_f),
            ("c_unc", fixed, rep_unc, q_f),
            ("c_pass", fixed, rep_pass, q_f),
        ],
    )
    assert best_idx == 2


# ---- 3. Phases 5, 6, 12, 14 End-to-End Collaborative V6 Pipeline + Companion Reports + MLX Recipe ----

def test_v6_end_to_end_collaborative_critique_companion_reports_and_docx_export(tmp_path: Path) -> None:
    src_docx = tmp_path / "unseen_telemetry.docx"
    d = docx.Document()
    d.add_heading("1. Architecture", level=1)
    p0 = (
        "When a telemetry packet arrives, the gateway executes CRC verification followed by AES-GCM decryption "
        "so verified frames reach the storage ring without stalling upstream ingestion brokers or dropping audit tags. "
        "This gives operators a simple way to inspect queue latency."
    )
    p1 = (
        "At its current stage, this gateway remains a laboratory prototype rather than flight-qualified software. "
        "Throughput depends on link noise, so manual review is required before release."
    )
    d.add_paragraph(p0)
    d.add_paragraph(p1)
    tbl = d.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Stage"
    tbl.cell(0, 1).text = "Latency"
    tbl.cell(1, 0).text = "CRC + AES-GCM"
    tbl.cell(1, 1).text = "4.2 ms"
    d.save(src_docx)

    p0_masked = mask_protected_spans(p0)
    def _remask(s: str) -> str:
        out = s
        for tok, orig_val in p0_masked.mapping.items():
            out = out.replace(orig_val, tok)
        return out

    gem_c1 = _remask(
        "When a telemetry packet arrives, the gateway performs CRC verification followed by AES-GCM decryption. "
        "Verified frames then reach the storage ring without stalling upstream ingestion brokers or dropping audit tags. "
        "This pipeline gives operators a direct way to inspect queue latency."
    )
    groq_c2 = _remask(
        "When a telemetry packet arrives, the gateway first performs CRC verification, then applies AES-GCM decryption. "
        "Verified frames enter the storage ring without stalling upstream ingestion brokers or dropping audit tags. "
        "This architecture enables operators to monitor queue latency directly."
    )
    critique_json = json.dumps(
        {
            "factual_changes": [],
            "omissions": [],
            "grammar_weaknesses": [],
            "coherence_problems": ["S3 can be slightly tighter."],
            "actionable_fixes": ["Tighten S3 while keeping CRC -> AES-GCM order intact."],
            "verdict": "strong",
        }
    )

    class _MockProvider(GeminiProvider):
        def __init__(self, name_label: str, responses: list[str]) -> None:
            self._label = name_label
            self._responses = list(responses)
            self._idx = 0
            self.quota = QuotaTracker(tmp_path / f"q_{name_label}", provider_key=name_label)
            self.cache = DiskResponseCache(tmp_path / f"c_{name_label}", enabled=False)

        @property
        def available(self) -> bool:
            return True

        @property
        def name(self) -> str:
            return self._label

        @property
        def upgrade_hint(self) -> str | None:
            return None

        def generate(self, system_prompt: str, user_prompt: str, **kwargs) -> str:
            self.quota.calls_made_session += 1
            self.quota.prompt_tokens_session += 200
            self.quota.completion_tokens_session += 60
            self.quota.total_tokens_session += 260
            out = self._responses[min(self._idx, len(self._responses) - 1)]
            self._idx += 1
            return out

    mock_gem = _MockProvider("gemini:mock-v6", [gem_c1, critique_json, groq_c2])
    mock_groq = _MockProvider("groq:mock-v6", [groq_c2, critique_json])

    cfg = HumaniserConfig(
        engine="v6",
        edit_mode="conservative",
        llm_backend="hybrid",
        num_candidates=2,
        max_rounds=1,
        v6_critique_rounds=1,
        use_nli=False,
        use_embeddings=False,
        require_human_approval=True,
        verify_api_preflight=False,
        cache_dir=str(tmp_path / "cache"),
    )
    res = HumaniserPipeline(cfg, llm=mock_gem, secondary_llm=mock_groq).process_document(
        src_docx, output_path=tmp_path / "out_v6.docx"
    )
    assert res.engine == "v6"
    assert res.manifest_json.exists() and res.report_html is not None and res.report_html.exists()
    assert len(res.v6_companion_reports) == 4
    for p in res.v6_companion_reports.values():
        assert p.exists(), f"Missing companion report: {p}"

    man = json.loads(res.manifest_json.read_text(encoding="utf-8"))
    assert man["schema_version"] == "6.0" and man["engine"] == "v6"
    b0, b1 = man["blocks"][0], man["blocks"][1]
    assert b0["retention_reason"] == "proposed"
    assert b0["validation_report"]["overall"] == "pass"
    # Verify cross-model critiques actually ran between Gemini and Groq!
    crit_stages = [s["data"] for s in b0.get("stage_trace", []) if s.get("stage") == "v6_cross_model_critiques"]
    # (stage_trace is preserved on DocumentBlock in memory; also verify clean control b1 stayed triage_keep!)
    assert b1["retention_reason"] == "triage_keep" and b1["proposed_text"] == b1["original_text"]
    assert any(
        s.get("stage") == "v6_cross_model_critiques" and len(s.get("data", [])) >= 1
        for s in res.model.target_blocks[0].stage_trace
    )

    # Apply human approval & verify zero DOCX XML integrity errors + table preservation
    dec = tmp_path / "dec.json"
    dec.write_text(json.dumps({"decisions": {b0["block_id"]: {"approval_status": "approved"}}}), encoding="utf-8")
    final_docx, stats = apply_approval_manifest(res.manifest_json, output_path=tmp_path / "final_v6.docx", decisions_path=dec)
    assert final_docx.exists() and stats["approved_applied"] == 1 and stats["integrity_errors"] == []
    out_doc = docx.Document(final_docx)
    assert len(out_doc.tables) == 1 and out_doc.tables[0].cell(1, 1).text == "4.2 ms"

    # Phase 9 MLX QLoRA recipe & JSONL exporter smoke test
    sft_meta = export_verified_human_sft_jsonl(
        [
            {"source": p0, "target": groq_c2, "provenance": "verified_human_unit_test"},
            {"source": p0, "target": groq_c2, "provenance": "duplicate_filtered"},
        ],
        tmp_path / "sft_export",
    )
    assert sft_meta["total_unique_pairs"] == 1
    assert sft_meta["sufficient_for_production_sft"] is False
    assert Path(sft_meta["recipe_yaml"]).exists()
