"""End-to-end Document Humaniser orchestrator supporting --engine v3 (default) and --engine v4 (Hierarchical Semantic Editing)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
import resource
import sys
import time
import tracemalloc
from typing import Any, Callable

from humaniser.config import HumaniserConfig
from humaniser.engine.collaborative_v6 import edit_paragraph_v6
from humaniser.engine.editor_v4 import edit_paragraph_v4
from humaniser.engine.optimizer import optimize_paragraph
from humaniser.ingest.docx_reader import read_docx
from humaniser.linguistic.multilevel import DocumentLinguisticProfile, analyze_document_l6
from humaniser.llm.provider import (
    LLMProvider,
    PreflightResult,
    QuotaExhaustedError,
    create_hybrid_providers,
    create_llm_provider,
    create_tri_hybrid_providers,
)
from humaniser.quality.coverage import compute_document_coverage
from humaniser.quality.document_review_v6 import run_v6_document_review
from humaniser.quality.document_validator import (
    validate_document_globally,
    verify_exported_docx_integrity,
)
from humaniser.quality.metrics import is_embedding_model_loaded
from humaniser.quality.report import generate_html_report
from humaniser.quality.section_validator import validate_sections
from humaniser.quality.table_review import (
    generate_table_prose_alternatives,
    review_table_content,
)
from humaniser.quality.v6_reports import write_v6_companion_reports
from humaniser.review.approval import save_approval_manifest
from humaniser.semantic.context import build_context_packs
from humaniser.semantic.entailment import is_nli_model_loaded
from humaniser.structure.models import ContextPack, DocumentModel
from humaniser.style.profile import StyleProfile
from humaniser.writeback.docx_writer import write_docx


@dataclass
class PipelineResult:
    """Artifacts and status returned by a V3 or V4 pipeline run."""

    model: DocumentModel
    output_docx: Path | None
    manifest_json: Path
    report_html: Path | None
    llm_used: str
    preflight: PreflightResult
    engine: str = "v3"
    api_usage: dict[str, Any] = field(default_factory=dict)
    runtime_metrics: dict[str, Any] = field(default_factory=dict)
    quota_halted: bool = False
    awaiting_approval: bool = False
    upgrade_hint: str | None = None
    v6_companion_reports: dict[str, Path] = field(default_factory=dict)


class HumaniserPipeline:
    """Orchestrates V3 (stable default) or V4 (Hierarchical Semantic Editing Engine)."""

    def __init__(
        self,
        config: HumaniserConfig,
        llm: LLMProvider | None = None,
        profile: StyleProfile | None = None,
        secondary_llm: LLMProvider | None = None,
        tertiary_llm: LLMProvider | None = None,
    ) -> None:
        self.config = config
        if llm is not None:
            self.llm = llm
            self.secondary_llm = secondary_llm
            self.tertiary_llm = tertiary_llm
        elif config.llm_backend == "local_hybrid":
            self.llm, self.secondary_llm, self.tertiary_llm = create_tri_hybrid_providers(config)
        elif config.llm_backend == "hybrid":
            self.llm, self.secondary_llm = create_hybrid_providers(config)
            self.tertiary_llm = None
        else:
            self.llm = create_llm_provider(config)
            self.secondary_llm = secondary_llm
            self.tertiary_llm = tertiary_llm
        if profile is not None:
            self.profile = profile
        elif config.style_profile_path and Path(config.style_profile_path).exists():
            self.profile = StyleProfile.load(config.style_profile_path)
        else:
            self.profile = StyleProfile()

    def process_document(
        self,
        input_path: str | Path,
        output_path: str | Path | None = None,
        report_path: str | Path | None = None,
        manifest_path: str | Path | None = None,
        *,
        generate_report: bool = True,
        on_progress: Callable[[int, int, str], None] | None = None,
    ) -> PipelineResult:
        """Execute preflight, V3 or V4 paragraph revision, section/document validation, and approval staging."""
        t_start = time.perf_counter()
        tracing_started = False
        if not tracemalloc.is_tracing():
            tracemalloc.start()
            tracing_started = True
        else:
            tracemalloc.reset_peak()

        in_path = Path(input_path)
        out_path = (
            in_path.with_name(f"{in_path.stem}_humanised.docx")
            if output_path is None
            else Path(output_path)
        )
        man_path = (
            Path(manifest_path)
            if manifest_path is not None
            else out_path.with_name(f"{out_path.stem}_review_manifest.json")
        )
        rep_path = (
            Path(report_path)
            if report_path is not None
            else out_path.with_name(f"{out_path.stem}_approval.html")
        )

        # Preflight model & live quota check BEFORE processing
        preflight = (
            self.llm.preflight_check()
            if self.config.verify_api_preflight
            else PreflightResult(
                ok=True,
                provider=self.llm.name,
                model=self.llm.name,
                model_verified=True,
                quota_verified=True,
                message="Preflight verification skipped by config.",
            )
        )
        if not preflight.ok:
            raise RuntimeError(f"Preflight verification failed: {preflight.message}")
        active_secondary = self.secondary_llm
        active_tertiary = self.tertiary_llm
        if active_secondary is not None and self.config.verify_api_preflight:
            secondary_preflight = active_secondary.preflight_check()
            if not secondary_preflight.ok:
                if self.config.engine == "v6":
                    # Graceful degradation in V6 hybrid/local_hybrid: continue with verified providers
                    active_secondary = None
                else:
                    raise RuntimeError(
                        f"Secondary hybrid provider preflight failed ({active_secondary.name}): {secondary_preflight.message}"
                    )
        if active_tertiary is not None and self.config.verify_api_preflight:
            tertiary_preflight = active_tertiary.preflight_check()
            if not tertiary_preflight.ok:
                active_tertiary = None

        # In dedicated comprehensive_paraphrase mode, include qualifying prose bullets while preserving hierarchy
        ingest_cfg = self.config
        if self.config.engine == "v6" and self.config.edit_mode == "comprehensive_paraphrase" and not self.config.humanise_list_items:
            ingest_cfg = self.config.model_copy(update={"humanise_list_items": True})
        model = read_docx(in_path, ingest_cfg)
        targets = model.target_blocks

        # Phase 2 (V4/V6): Build cached L4–L6 hierarchical context packs (0 API calls by default)
        context_packs: dict[str, ContextPack] = (
            build_context_packs(model, self.config, llm=self.llm)
            if self.config.engine in ("v4", "v6")
            else {}
        )
        doc_ling_profile: DocumentLinguisticProfile | None = (
            analyze_document_l6([(b.block_id, b.section_title or "Document", b.text) for b in targets])
            if self.config.engine == "v6"
            else None
        )

        recent_families: list[str] = []
        doc_opener_counts: Counter[str] = Counter()
        quota_halted = False
        doc_calls_used = 0
        calls_by_round: Counter[str] = Counter()
        calls_by_outcome: Counter[str] = Counter()
        per_paragraph_calls: list[dict[str, Any]] = []
        # Dynamic API budget NEVER exceeds the user's configured max_document_api_calls or daily quota cap
        per_para_allowance = self.config.num_candidates + self.config.max_rounds + 1
        dynamic_estimate = max(1, len(targets) * per_para_allowance)
        effective_doc_budget = min(
            self.config.max_document_api_calls,
            self.config.rpd_limit,
            max(self.config.max_document_api_calls, 0),
        )
        # Keep effective budget strictly bounded by user limit while noting dynamic estimate in telemetry
        _ = dynamic_estimate

        for idx, block in enumerate(targets, start=1):
            if on_progress:
                on_progress(idx, len(targets), block.block_id)

            if quota_halted:
                block.approval_status = "kept_original"
                block.retention_reason = "quota_exhausted"
                block.humanised_text = block.text
                block.quality_warnings.append("Skipped gracefully due to exhausted API quota.")
                continue

            try:
                if self.config.engine in ("v4", "v6"):
                    pack = context_packs.get(
                        block.block_id,
                        ContextPack(
                            block_id=block.block_id,
                            section_title=block.section_title or "Body",
                            section_purpose="Technical explanation.",
                        ),
                    )
                    remaining = max(0, effective_doc_budget - doc_calls_used)
                    if self.config.engine == "v6":
                        v4_res = edit_paragraph_v6(
                            block.text,
                            context_pack=pack,
                            config=self.config,
                            llm=self.llm,
                            profile=self.profile,
                            recent_families=recent_families,
                            doc_opener_counts=doc_opener_counts,
                            remaining_call_budget=remaining,
                            block_type=block.block_type,
                            secondary_llm=active_secondary,
                            tertiary_llm=active_tertiary,
                            doc_profile=doc_ling_profile,
                        )
                    else:
                        v4_res = edit_paragraph_v4(
                            block.text,
                            context_pack=pack,
                            config=self.config,
                            llm=self.llm,
                            profile=self.profile,
                            recent_families=recent_families,
                            doc_opener_counts=doc_opener_counts,
                            remaining_call_budget=remaining,
                            seed=self.config.seed + idx * 31,
                            block_type=block.block_type,
                            secondary_llm=active_secondary,
                        )
                    doc_calls_used += v4_res.api_calls_used
                    for rk, rv in (v4_res.api_call_breakdown or {}).items():
                        calls_by_round[rk] += rv
                    if v4_res.retention_reason == "triage_keep":
                        outcome_cat = "triage_keep"
                    elif v4_res.accepted_revision:
                        outcome_cat = "successful_edit"
                    elif v4_res.retention_reason == "all_candidates_rejected":
                        outcome_cat = "difficult_semantic_case"
                    else:
                        outcome_cat = "no_gain_retained_original"
                    calls_by_outcome[outcome_cat] += v4_res.api_calls_used
                    rep_calls = int((v4_res.api_call_breakdown or {}).get("round_1_repair", 0)) + int(
                        (v4_res.api_call_breakdown or {}).get("round_2_repair", 0)
                    )
                    if rep_calls > 0 and not v4_res.accepted_revision:
                        calls_by_outcome["unsuccessful_repairs"] += rep_calls
                    per_paragraph_calls.append(
                        {
                            "block_id": block.block_id,
                            "block_type": block.block_type,
                            "triage_level": v4_res.edit_plan.level,
                            "calls_used": v4_res.api_calls_used,
                            "outcome": outcome_cat,
                            "rejected_candidates": v4_res.rejected_candidates_count,
                        }
                    )

                    block.humanised_text = v4_res.final_text
                    block.retention_reason = v4_res.retention_reason
                    block.rejected_candidates_count = v4_res.rejected_candidates_count
                    block.edit_plan = v4_res.edit_plan.to_dict()
                    block.context_pack = pack.to_dict()
                    block.semantic_graph = v4_res.semantic_graph.to_dict()
                    block.validation_report = v4_res.validation_report.to_dict()
                    block.factual_validation = v4_res.factual.to_dict()
                    block.stylistic_before = v4_res.stylistic_before.to_dict()
                    block.stylistic_after = v4_res.stylistic_after.to_dict()
                    block.experimental_signals = v4_res.experimental.to_dict()
                    block.revision_history = [r.to_dict() for r in v4_res.revision_history]
                    block.stage_trace = v4_res.trace
                    block.review_flags = v4_res.stylistic_after.review_flags
                    block.quality_passed = v4_res.factual.passed
                    block.quality_warnings = list(v4_res.factual.failures)

                    if not v4_res.accepted_revision or not v4_res.factual.passed:
                        block.approval_status = "kept_original"
                        block.humanised_text = block.text
                    elif v4_res.needs_human_review:
                        block.approval_status = "needs_review"
                    elif self.config.require_human_approval:
                        block.approval_status = "pending"
                    else:
                        block.approval_status = "approved"
                else:
                    # V3 stable default path (unchanged behaviour)
                    opt = optimize_paragraph(
                        block.text,
                        section_title=block.section_title,
                        config=self.config,
                        llm=self.llm,
                        profile=self.profile,
                        recent_families=recent_families,
                        doc_opener_counts=doc_opener_counts,
                        seed=self.config.seed + idx * 31,
                    )
                    block.humanised_text = opt.final_text
                    block.factual_validation = opt.factual.to_dict()
                    block.stylistic_before = opt.stylistic_before.to_dict()
                    block.stylistic_after = opt.stylistic_after.to_dict()
                    block.experimental_signals = opt.experimental.to_dict()
                    block.revision_history = [r.to_dict() for r in opt.revision_history]
                    block.stage_trace = opt.trace
                    block.review_flags = opt.stylistic_after.review_flags
                    block.quality_passed = opt.factual.passed and opt.accepted_revision
                    block.quality_warnings = list(opt.factual.failures)

                    block.rejected_candidates_count = sum(
                        1 for r in opt.revision_history if not r.factual.passed
                    )
                    if not opt.accepted_revision or not opt.factual.passed:
                        block.approval_status = "kept_original"
                        block.retention_reason = (
                            "all_candidates_rejected"
                            if block.rejected_candidates_count > 0
                            else "no_quality_gain"
                        )
                        block.humanised_text = block.text
                    elif self.config.require_human_approval:
                        block.approval_status = "pending"
                        block.retention_reason = "proposed"
                    else:
                        block.approval_status = "approved"
                        block.retention_reason = "proposed"
            except QuotaExhaustedError as exc:
                quota_halted = True
                block.approval_status = "kept_original"
                block.retention_reason = "quota_exhausted"
                block.humanised_text = block.text
                block.quality_warnings.append(f"Quota exhausted: {exc}")
                continue

        # Phases 9/10 (V4) & Phase 12 (V6): Section-level and global document-level consistency review (flags only)
        if self.config.engine == "v6":
            sec_f, doc_f, doc_ling_profile = run_v6_document_review(
                model, self.config, doc_profile=doc_ling_profile
            )
            if self.config.enable_section_validation:
                model.section_findings = sec_f
            if self.config.enable_document_validation:
                model.document_findings = doc_f
        elif self.config.engine == "v4":
            if self.config.enable_section_validation:
                model.section_findings = validate_sections(model, self.config)
            if self.config.enable_document_validation:
                model.document_findings = validate_document_globally(model, self.config)

        # Requirements 3 & 5: Read-only prose table advisories (+ validated alternatives in comprehensive_paraphrase)
        model.table_review_findings = review_table_content(model, self.config)
        if self.config.engine == "v6" and (
            self.config.edit_mode == "comprehensive_paraphrase" or self.config.v6_table_prose_alternatives
        ):
            table_llm = active_secondary or self.llm
            table_alts = generate_table_prose_alternatives(model, self.config, table_llm)
            model.table_review_findings.extend(table_alts)
        model.document_coverage = compute_document_coverage(
            model, table_findings=model.table_review_findings
        )

        elapsed_s = round(time.perf_counter() - t_start, 3)
        ru_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_rss_mb = round(ru_rss / (1024 * 1024) if sys.platform == "darwin" else ru_rss / 1024, 1)
        _, peak_tm_bytes = tracemalloc.get_traced_memory()
        if tracing_started:
            tracemalloc.stop()
        peak_py_mb = round(peak_tm_bytes / (1024 * 1024), 2)

        runtime_metrics = {
            "elapsed_seconds": elapsed_s,
            "peak_memory_mb": peak_rss_mb,
            "peak_python_alloc_mb": peak_py_mb,
            "target_paragraphs": len(targets),
            "seconds_per_paragraph": round(elapsed_s / max(len(targets), 1), 3),
            "loaded_nlp_models": {
                "embeddings": is_embedding_model_loaded(),
                "nli": is_nli_model_loaded(),
            },
        }

        def _provider_usage_dict(prov: LLMProvider) -> dict[str, Any]:
            q = prov.quota
            if q is None:
                return {"provider": prov.name, "calls_made": 0, "cache_hits": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "retries": 0, "daily_remaining": None}
            return {
                "provider": prov.name,
                "calls_made": q.calls_made_session,
                "cache_hits": q.cache_hits_session,
                "prompt_tokens": q.prompt_tokens_session,
                "completion_tokens": q.completion_tokens_session,
                "total_tokens": q.total_tokens_session,
                "retries": q.retries_session,
                "daily_remaining": q.daily_remaining,
            }

        provider_breakdown: dict[str, Any] = {self.llm.name: _provider_usage_dict(self.llm)}
        if self.secondary_llm is not None:
            provider_breakdown[self.secondary_llm.name] = _provider_usage_dict(self.secondary_llm)
        if self.tertiary_llm is not None:
            provider_breakdown[self.tertiary_llm.name] = _provider_usage_dict(self.tertiary_llm)

        total_prov_calls = sum(v["calls_made"] for v in provider_breakdown.values()) or doc_calls_used
        total_cache_hits = sum(v["cache_hits"] for v in provider_breakdown.values())
        active_names = [self.llm.name]
        if active_secondary is not None:
            active_names.append(active_secondary.name)
        if active_tertiary is not None:
            active_names.append(active_tertiary.name)
        llm_label = "+".join(active_names)

        api_usage = {
            "calls_made": total_prov_calls,
            "cache_hits": total_cache_hits,
            "budget_limit": effective_doc_budget,
            "daily_remaining": self.llm.quota.daily_remaining if self.llm.quota is not None else None,
            "providers": provider_breakdown,
            "runtime_metrics": runtime_metrics,
            "efficiency_breakdown": {
                "total_logical_llm_attempts": doc_calls_used,
                "calls_by_round": dict(calls_by_round),
                "calls_by_outcome": dict(calls_by_outcome),
                "per_paragraph_calls": per_paragraph_calls,
            },
        }

        written_manifest = save_approval_manifest(
            model,
            self.config,
            man_path,
            recommended_output_docx=out_path,
            llm_used=llm_label,
            quota_halted=quota_halted,
            api_usage=api_usage,
        )

        written_docx: Path | None = None
        awaiting = self.config.require_human_approval
        if not awaiting:
            written_docx = write_docx(model, out_path, self.config)
            exported_ids = {
                b.block_id
                for b in model.target_blocks
                if b.approval_status == "approved"
                and b.humanised_text
                and b.humanised_text.strip() != b.text.strip()
            }
            model.document_coverage = compute_document_coverage(
                model,
                table_findings=model.table_review_findings,
                exported_block_ids=exported_ids,
            )
            if self.config.engine in ("v4", "v6") and self.config.enable_document_validation:
                export_findings = verify_exported_docx_integrity(
                    in_path,
                    written_docx,
                    manifest_path=written_manifest,
                    writeback_mode=self.config.normalized_writeback_mode(),
                )
                model.document_findings.extend(export_findings)
                # Re-save manifest with post-export integrity findings & refreshed coverage included
                save_approval_manifest(
                    model,
                    self.config,
                    man_path,
                    recommended_output_docx=out_path,
                    llm_used=llm_label,
                    quota_halted=quota_halted,
                    api_usage=api_usage,
                )

        written_report: Path | None = None
        if generate_report:
            written_report = generate_html_report(
                model, self.config, rep_path, api_usage=api_usage
            )

        v6_reports: dict[str, Path] = {}
        if self.config.engine == "v6" and self.config.v6_generate_companion_reports:
            v6_reports = write_v6_companion_reports(
                model, self.config, out_path, api_usage=api_usage, doc_profile=doc_ling_profile
            )

        return PipelineResult(
            model=model,
            output_docx=written_docx,
            manifest_json=written_manifest,
            report_html=written_report,
            llm_used=llm_label,
            preflight=preflight,
            engine=self.config.engine,
            api_usage=api_usage,
            runtime_metrics=runtime_metrics,
            quota_halted=quota_halted,
            awaiting_approval=awaiting,
            upgrade_hint=self.llm.upgrade_hint,
            v6_companion_reports=v6_reports,
        )
