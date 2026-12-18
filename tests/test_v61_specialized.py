"""V6.1 Specialized Linguistic Reconstruction Engine — Comprehensive Unit & Integration Tests."""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document

from humaniser.config import HumaniserConfig
from humaniser.engine.collaborative_v6 import edit_paragraph_v6
from humaniser.engine.sentence_group_v6 import partition_sentence_groups
from humaniser.linguistic.diagnostics_v6 import compute_linguistic_diagnostics
from humaniser.linguistic.multilevel import analyze_paragraph_multilevel
from humaniser.llm.provider import LLMProvider, PreflightResult
from humaniser.pipeline import HumaniserPipeline
from humaniser.protect.masker import mask_protected_spans
from humaniser.quality.factual import validate_factual_consistency
from humaniser.quality.ranking_v6 import evaluate_v6_quality, select_best_v6_candidate
from humaniser.segment.splitter import split_sentences
from humaniser.semantic.graph import build_semantic_graph
from humaniser.structure.models import ContextPack
from humaniser.style.profile import StyleProfile
from humaniser.training.dataset_pipeline import (
    overlaps_excluded,
    pair_preserves_numbers,
    scrub_pii,
    sha256_norm,
    word_ngrams,
)


class _MockNamedProvider(LLMProvider):
    """Deterministic stub provider supporting named provider families (mlx / gemini / groq)."""

    def __init__(self, provider_name: str, responses: dict[str, str]) -> None:
        super().__init__(cache=None, quota=None)
        self.name = provider_name
        self._responses = responses
        self.calls: list[tuple[str, str, bool]] = []

    @property
    def available(self) -> bool:
        return True

    def preflight_check(self) -> PreflightResult:
        return PreflightResult(ok=True, provider=self.name, model=self.name, model_verified=True, quota_verified=True)

    def _call(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> str | None:
        self.calls.append((system_prompt, user_prompt, json_mode))
        if json_mode:
            return self._responses.get("json", '{"factual_changes":[],"omissions":[],"grammar_weaknesses":[],"coherence_problems":[],"actionable_fixes":[],"verdict":"strong"}')
        for key, val in self._responses.items():
            if key != "json" and key in user_prompt:
                return val
        return self._responses.get("default")


def test_v61_dataset_pii_scrubbing_number_filter_and_anti_leakage() -> None:
    """Section 1: Verify PII scrubber, numerical-preservation filter, and exact/5-gram anti-leakage."""
    dirty = "Contact alice@example.org or u/dev_user12 (@handle_x) at 555-234-5678 or https://secret.test/a (IP 192.168.1.4)."
    cleaned, redactions = scrub_pii(dirty)
    assert redactions >= 6
    assert "alice@example.org" not in cleaned
    assert "u/dev_user12" not in cleaned
    assert "@handle_x" not in cleaned
    assert "https://" not in cleaned
    assert "555-234-5678" not in cleaned
    assert "192.168.1.4" not in cleaned

    assert pair_preserves_numbers("Latency dropped by 18.5% over 400 runs.", "Across 400 runs, latency fell by 18.5%.")
    assert not pair_preserves_numbers("Latency dropped by 18.5% over 400 runs.", "Across 400 runs, latency fell by 22.0%.")

    bench_txt = "The storage engine compacts immutable write-ahead logs after 256 megabytes accumulate in memory."
    excl_h = {sha256_norm(bench_txt)}
    excl_ng = [word_ngrams(bench_txt, 5)]
    assert overlaps_excluded(bench_txt, excl_h, excl_ng)
    assert not overlaps_excluded("Photovoltaic inverters convert direct current into grid-synchronized alternating output.", excl_h, excl_ng)


def test_v61_sentence_group_partitioning_no_orphan_tails() -> None:
    """Section 4: Multi-sentence paragraphs partition cleanly into 2-3 sentence contextual groups."""
    cfg = HumaniserConfig(engine="v6", use_embeddings=False, use_nli=False)
    for n_sents in (2, 3, 4, 5, 6):
        para = " ".join(f"Module M{i} validates batch {i} metrics before flushing records to disk." for i in range(1, n_sents + 1))
        sents = split_sentences(para)
        graph = build_semantic_graph(para, section_title="Architecture", config=cfg)
        groups = partition_sentence_groups(sents, graph)
        covered = [idx for g in groups for idx in g.sentence_indices]
        assert covered == list(range(len(sents)))
        if n_sents >= 4:
            assert all(2 <= len(g.sentences) <= 3 for g in groups), f"Bad group sizes for n={n_sents}: {[len(g.sentences) for g in groups]}"


def test_v61_strengthened_factual_safeguards() -> None:
    """Section 8: Reject entity duplication ('and'/parens), fabricated numbers, and capability->mandatory escalation."""
    cfg = HumaniserConfig(engine="v6", use_embeddings=False, use_nli=False)

    orig1 = "The parser invokes PDF.js to extract character coordinates before OpenCV runs."
    m1 = mask_protected_spans(orig1)
    # Adjacent conjunction duplication & parenthetical duplication
    f_dup_and = validate_factual_consistency(
        orig1,
        "The parser invokes PDF.js and PDF.js to extract character coordinates before OpenCV runs.",
        m1, "Methodology", cfg,
    )
    assert not f_dup_and.passed
    f_dup_par = validate_factual_consistency(
        orig1,
        "The parser invokes PDF.js to extract character coordinates before OpenCV (OpenCV) runs.",
        m1, "Methodology", cfg,
    )
    assert not f_dup_par.passed

    # Fabricated number absent from original
    f_fab_num = validate_factual_consistency(
        orig1,
        "The parser invokes PDF.js to extract 98.5% of character coordinates before OpenCV runs.",
        m1, "Methodology", cfg,
    )
    assert not f_fab_num.passed and any("fabricated" in e for e in f_fab_num.missing_numbers)

    # Capability ("can support") escalated to mandatory ("must support")
    orig2 = "The ingestion pipeline can support asynchronous batch retries during peak traffic."
    m2 = mask_protected_spans(orig2)
    f_esc = validate_factual_consistency(
        orig2,
        "The ingestion pipeline must support asynchronous batch retries during peak traffic.",
        m2, "Design", cfg,
    )
    assert not f_esc.passed and any("Capability/optional" in c for c in f_esc.altered_certainty)


def test_v61_comprehensive_paraphrase_accepts_faithful_clean_alternative_and_blocks_cliches() -> None:
    """Section 5: Comprehensive paraphrasing does not discard valid alternatives on clean prose, yet blocks clichés."""
    cfg = HumaniserConfig(engine="v6", edit_mode="comprehensive_paraphrase", use_embeddings=False, use_nli=False)
    clean_orig = (
        "Distributed caches reduce read latency by serving frequently accessed entries from volatile memory. "
        "When an entry expires after 60 seconds, the gateway queries PostgreSQL and repopulates the cache."
    )
    ana = analyze_paragraph_multilevel(clean_orig, section_title="Architecture", config=cfg)
    assert ana.plan.level == "structural_reconstruct"  # Never triage_keep in comprehensive_paraphrase!

    faithful_alt = (
        "Serving hot records directly from volatile memory lets distributed caches lower read latency. "
        "Once a cached item reaches its 60-second limit, the gateway fetches fresh data from PostgreSQL and updates the store."
    )
    cliche_alt = (
        "In today's rapidly evolving landscape, distributed caches delve into volatile memory to seamlessly lower read latency. "
        "Once a cached item reaches its 60-second limit, the gateway queries PostgreSQL and updates the store."
    )
    orig_sc = evaluate_v6_quality(clean_orig, clean_orig, "Architecture", cfg, StyleProfile())
    alt_sc = evaluate_v6_quality(clean_orig, faithful_alt, "Architecture", cfg, StyleProfile())
    cliche_sc = evaluate_v6_quality(clean_orig, cliche_alt, "Architecture", cfg, StyleProfile())

    from humaniser.structure.models import ValidationReport
    pass_rep = ValidationReport(overall="pass", semantic_similarity=0.92)
    best_idx, decisions = select_best_v6_candidate(
        orig_sc,
        [("c1_faithful", faithful_alt, pass_rep, alt_sc), ("c2_cliche", cliche_alt, pass_rep, cliche_sc)],
        comprehensive_paraphrase=True,
        original_text=clean_orig,
    )
    assert best_idx == 0, f"Expected faithful clean alternative accepted, got decisions={decisions}"
    assert decisions[0][0] is True
    assert decisions[1][0] is False and "cliche" in decisions[1][1]


def test_v61_tri_model_collaboration_diagnostics_and_five_tier_coverage(tmp_path: Path) -> None:
    """Sections 4-7: Verify Local MLX + Gemini (tech/coherence) + Groq (grammar) + 5-tier coverage + table prose review."""
    docx_in = tmp_path / "sample_v61.docx"
    doc = Document()
    doc.add_heading("1. System Overview", level=1)
    p1 = (
        "The ingestion service parses uploaded receipts with PDF.js before queuing normalized records in Redis. "
        "Because peak traffic fluctuates sharply, workers scale automatically across 4 nodes to preserve 250 ms response times. "
        "Failed jobs move to a dead-letter queue for manual inspection by operations staff. "
        "Audit logs store every retry timestamp alongside the corresponding batch identifier."
    )
    doc.add_paragraph(p1)
    bullet = doc.add_paragraph(
        "The worker pool retries transient PostgreSQL timeouts up to 3 times with exponential backoff.",
        style="List Bullet",
    )
    _ = bullet
    tbl = doc.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Component"
    tbl.cell(0, 1).text = "Description"
    tbl.cell(1, 0).text = "Redis Queue"
    tbl.cell(1, 1).text = (
        "This queue temporarily buffers incoming PDF.js parsing requests so burst workloads do not overwhelm PostgreSQL."
    )
    doc.save(str(docx_in))

    mlx_stub = _MockNamedProvider(
        "mlx:Qwen2.5-3B-Instruct-4bit+lora:v6_mlx_adapter",
        {
            "SOURCE TEXT:\nThe ingestion": "Using [[P001]], the ingestion service extracts data from uploaded receipts and places normalized records into [[P002]]. Workers scale automatically across [[P003]] during sharp traffic spikes, keeping response latency at [[P004]].",
            "SOURCE TEXT:\nFailed jobs": "Operations staff inspect failed jobs routed to a dead-letter queue. Every retry timestamp and its matching batch identifier are recorded in the audit logs.",
            "SOURCE TEXT:\nThe worker pool": "Transient [[P001]] timeouts trigger up to [[P002]] worker retries using exponential backoff.",
        },
    )
    gem_stub = _MockNamedProvider(
        "gemini:gemini-3.5-flash-lite",
        {
            "TABLE CELL TEXT": (
                "Incoming [[P001]] parsing jobs are buffered in this queue so burst traffic does not overwhelm [[P002]]."
            ),
            "GROUP TO RECONSTRUCT:\nFailed jobs": (
                "Unsuccessful jobs route to a dead-letter queue for operator review, while audit logs pair each retry timestamp with its batch identifier."
            ),
            "GROUP TO RECONSTRUCT:\nThe ingestion": (
                "Using [[P001]], the ingestion service parses uploaded receipts before queuing normalized entries in [[P002]]. "
                "When traffic spikes sharply, workers scale across [[P003]] to maintain [[P004]] latency."
            ),
            "ORIGINAL PARAGRAPH TO RECONSTRUCT:\nThe worker pool": "Using exponential backoff, the worker pool retries transient [[P001]] timeouts up to [[P002]].",
            "GROUP TO RECONSTRUCT:\nThe worker pool": "Using exponential backoff, the worker pool retries transient [[P001]] timeouts up to [[P002]].",
            "json": json.dumps(
                {
                    "factual_changes": [],
                    "omissions": [],
                    "grammar_weaknesses": [],
                    "coherence_problems": ["Smooth transition between scaling and dead-letter handling."],
                    "actionable_fixes": ["Keep concise phrasing while preserving every technical entity."],
                    "verdict": "strong",
                }
            ),
        },
    )
    groq_stub = _MockNamedProvider(
        "groq:openai/gpt-oss-120b",
        {
            "GROUP TO RECONSTRUCT:\nFailed jobs": (
                "Failed jobs move to a dead-letter queue for operations review. Audit logs record every retry timestamp with its batch identifier."
            ),
            "GROUP TO RECONSTRUCT:\nThe ingestion": (
                "Uploaded receipts pass through [[P001]] in the ingestion service before normalized entries enter [[P002]]. "
                "To hold latency at [[P004]] during traffic surges, workers scale across [[P003]]."
            ),
            "ORIGINAL PARAGRAPH TO RECONSTRUCT:\nThe worker pool": "The worker pool handles transient [[P001]] timeouts by retrying up to [[P002]] with exponential backoff.",
            "GROUP TO RECONSTRUCT:\nThe worker pool": "The worker pool handles transient [[P001]] timeouts by retrying up to [[P002]] with exponential backoff.",
            "json": json.dumps(
                {
                    "factual_changes": [],
                    "omissions": [],
                    "grammar_weaknesses": [],
                    "coherence_problems": [],
                    "actionable_fixes": [],
                    "verdict": "strong",
                }
            ),
        },
    )

    cfg = HumaniserConfig(
        engine="v6",
        edit_mode="comprehensive_paraphrase",
        num_candidates=3,
        max_rounds=1,
        v6_critique_rounds=1,
        use_embeddings=False,
        use_nli=False,
        enable_disk_cache=False,
        verify_api_preflight=True,
        require_human_approval=True,
    )
    pipe = HumaniserPipeline(cfg, llm=mlx_stub, secondary_llm=gem_stub, tertiary_llm=groq_stub)
    res = pipe.process_document(docx_in, output_path=tmp_path / "out_v61.docx", generate_report=False)

    # 1. Both body paragraph AND prose bullet item were eligible in comprehensive_paraphrase mode!
    assert len(res.model.target_blocks) == 2
    assert any(b.block_type == "list_item" for b in res.model.target_blocks)

    # 2. Verify tri-model specialized critiques executed (Gemini technical_coherence + Groq grammar_syntax)
    body_block = next(b for b in res.model.target_blocks if b.block_type == "body")
    crit_stage = next((s["data"] for s in body_block.stage_trace if s["stage"] == "v6_cross_model_critiques"), [])
    roles = {c.get("critic_role") for c in crit_stage}
    assert "technical_coherence" in roles and "grammar_syntax" in roles

    # 3. Verify 2-3 sentence group trace & Section 7 8-dimension diagnostics recorded
    sg_stage = next((s["data"] for s in body_block.stage_trace if s["stage"] == "v61_sentence_groups"), [])
    assert len(sg_stage) >= 1 and len(sg_stage[0]["groups"]) == 2  # 4 sentences -> 2+2 groups!
    diag_after = next((s["data"] for s in body_block.stage_trace if s["stage"] == "v61_diagnostics_after"), None)
    assert diag_after is not None
    for k in (
        "sentence_length_distribution",
        "lexical_diversity",
        "syntactic_diversity",
        "vocabulary_complexity",
        "sentence_opening_repetition",
        "clause_distribution",
        "paragraph_rhythm",
        "discourse_coherence",
    ):
        assert k in diag_after

    # 4. Verify read-only validated table prose alternative was generated without mutating table XML
    tbl_alts = [f for f in res.model.table_review_findings if f.get("kind") == "table_prose_alternative"]
    assert len(tbl_alts) == 1
    assert "PDF.js" in tbl_alts[0]["proposed_alternative"] and "PostgreSQL" in tbl_alts[0]["proposed_alternative"]

    # 5. Verify 5-tier coverage metrics exist and are consistent
    five = res.model.document_coverage["summary"]["v61_five_tier_coverage"]
    assert five["2_eligible_prose_coverage"]["blocks"] == 2
    assert five["3_alternative_generation_coverage"]["blocks"] == 2
    assert five["3_alternative_generation_coverage"]["table_prose_alternatives"] == 1
    assert five["4_validated_reconstruction_coverage"]["blocks"] >= 1
    assert five["5_approved_replacement_coverage"]["approved_blocks"] == 0  # Human approval required!

    # Standalone diagnostic function sanity check
    d_rep = compute_linguistic_diagnostics(p1).to_dict()
    assert d_rep["sentence_length_distribution"]["sentence_count"] == 4
    assert d_rep["clause_distribution"]["independent"] >= 4
