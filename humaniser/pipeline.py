"""End-to-end Document Humaniser v3 pipeline orchestrator.

Enforces Amendments 1–13:
- Preflight model + live quota verification before starting.
- Strict separation of Mandatory Factual Validation from Stylistic Quality Matrix.
- Separate informational-only experimental signals (never part of optimisation objective).
- Replace mode by default (preserving XML hyperlinks/fields/numbering and original source file).
- Human approval workflow + complete revision history manifest + graceful quota exhaustion handling.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from humaniser.config import HumaniserConfig
from humaniser.engine.optimizer import optimize_paragraph
from humaniser.ingest.docx_reader import read_docx
from humaniser.llm.provider import (
    LLMProvider,
    PreflightResult,
    QuotaExhaustedError,
    create_llm_provider,
)
from humaniser.quality.report import generate_html_report
from humaniser.review.approval import save_approval_manifest
from humaniser.structure.models import DocumentModel
from humaniser.style.profile import StyleProfile
from humaniser.writeback.docx_writer import write_docx


@dataclass
class PipelineResult:
    """Artifacts and status returned by a full v3 pipeline run."""

    model: DocumentModel
    output_docx: Path | None
    manifest_json: Path
    report_html: Path | None
    llm_used: str
    preflight: PreflightResult
    quota_halted: bool = False
    awaiting_approval: bool = False
    upgrade_hint: str | None = None


class HumaniserPipeline:
    """Runs preflight, extraction, multi-candidate factual+stylistic optimization, approval staging, and write-back."""

    def __init__(
        self,
        config: HumaniserConfig,
        llm: LLMProvider | None = None,
        profile: StyleProfile | None = None,
    ) -> None:
        self.config = config
        self.llm = llm if llm is not None else create_llm_provider(config)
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
        """Execute preflight, paragraph optimization, revision logging, and gated DOCX export."""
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

        # Amendment 13: Verify configured model ID & live API quota BEFORE starting document processing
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

        model = read_docx(in_path, self.config)
        targets = model.target_blocks

        recent_families: list[str] = []
        doc_opener_counts: Counter[str] = Counter()
        quota_halted = False

        for idx, block in enumerate(targets, start=1):
            if on_progress:
                on_progress(idx, len(targets), block.block_id)

            if quota_halted:
                block.approval_status = "kept_original"
                block.humanised_text = block.text
                block.quality_warnings.append("Skipped gracefully due to exhausted API quota.")
                continue

            try:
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
            except QuotaExhaustedError as exc:
                # Amendment 8: Graceful exhaustion handling — preserve completed work & keep remaining intact
                quota_halted = True
                block.approval_status = "kept_original"
                block.humanised_text = block.text
                block.quality_warnings.append(f"Quota exhausted: {exc}")
                continue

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

            # Enforce Amendment 1 & Amendment 11 approval states
            if not opt.accepted_revision or not opt.factual.passed:
                block.approval_status = "kept_original"
                block.humanised_text = block.text
            elif self.config.require_human_approval:
                block.approval_status = "pending"
            else:
                block.approval_status = "approved"

        # Always save complete revision history & approval manifest (Amendment 11)
        written_manifest = save_approval_manifest(
            model,
            self.config,
            man_path,
            recommended_output_docx=out_path,
            llm_used=self.llm.name,
            quota_halted=quota_halted,
        )

        written_report: Path | None = None
        if generate_report:
            written_report = generate_html_report(model, self.config, rep_path)

        # Write final DOCX only when human approval is granted (or auto-approved explicitly)
        written_docx: Path | None = None
        awaiting = self.config.require_human_approval
        if not awaiting:
            written_docx = write_docx(model, out_path, self.config)

        return PipelineResult(
            model=model,
            output_docx=written_docx,
            manifest_json=written_manifest,
            report_html=written_report,
            llm_used=self.llm.name,
            preflight=preflight,
            quota_halted=quota_halted,
            awaiting_approval=awaiting,
            upgrade_hint=self.llm.upgrade_hint,
        )
