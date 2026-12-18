"""Command-line interface for Document Humaniser (v3 stable default + v4 Hierarchical Semantic Editing Engine)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn
from rich.table import Table

from humaniser.config import (
    DomainTone,
    EditMode,
    EngineVersion,
    EntityProtectionMode,
    HumaniserConfig,
    Intensity,
    LLMBackend,
    WriteBackMode,
)
from humaniser.ingest.docx_reader import read_docx
from humaniser.llm.provider import create_llm_provider, detect_alternative_provider_from_env
from humaniser.pipeline import HumaniserPipeline
from humaniser.quality.coverage import compute_document_coverage
from humaniser.quality.table_review import review_table_content
from humaniser.review.approval import (
    apply_approval_manifest,
    compute_summary_stats,
    export_authorship_disclosure,
    load_approval_manifest,
)
from humaniser.style.profile import (
    extract_style_profile_from_docx,
    extract_style_profile_from_pdf,
)

app = typer.Typer(
    name="humaniser",
    help="Document Humaniser (V3 default + V4 Hierarchical Semantic Editing Engine via --engine v4).",
    add_completion=False,
)
console = Console()


@app.command()
def humanise(
    input_file: Path = typer.Argument(..., exists=True, help="Input .docx file to revise."),
    output: Optional[Path] = typer.Option(
        None, "-o", "--output", help="Output .docx path (default: <name>_humanised.docx; original untouched)."
    ),
    engine: EngineVersion = typer.Option(
        "v3", "--engine", help="Editing engine: v3 (stable default), v4 (V5.1 semantic engine), or v6 (Comprehensive Linguistic & Structural Engine)."
    ),
    edit_mode: EditMode = typer.Option(
        "conservative",
        "--edit-mode",
        help="Editing depth: conservative, comprehensive, structural (V6), or comprehensive_paraphrase (V6.1 full prose + bullets + table prose alternatives).",
    ),
    entity_mode: EntityProtectionMode = typer.Option(
        "category_aware",
        "--entity-mode",
        help="Entity protection: category_aware (STRICT/SEMANTIC/FLEXIBLE default) or strict (exact counts for all).",
    ),
    mode: WriteBackMode = typer.Option(
        "replace",
        "--mode",
        help="Write-back mode: replace (default, no duplicates), review/insert_after, or append.",
    ),
    intensity: Intensity = typer.Option(
        "medium", "--intensity", help="Revision intensity: light, medium, strong."
    ),
    domain: DomainTone = typer.Option(
        "academic", "--domain", help="Domain tone: academic (default), technical, business, general."
    ),
    backend: LLMBackend = typer.Option(
        "gemini",
        "--backend",
        help="LLM backend: gemini (default), groq, xai, hybrid (Gemini+Groq), mlx (local fine-tuned Apple MLX), local_hybrid (MLX+Gemini+Groq), ollama (local), or none (offline).",
    ),
    model: Optional[str] = typer.Option(
        None,
        "--model",
        help="Model ID override (defaults: gemini-3.5-flash-lite, openai/gpt-oss-120b for groq, grok-4.7 for xai, Qwen2.5-3B-Instruct-4bit for mlx, gemma3:12b for ollama).",
    ),
    mlx_adapter: Optional[Path] = typer.Option(
        None,
        "--mlx-adapter",
        help="Path to fine-tuned Apple MLX LoRA adapter directory (default: models/v6_mlx_adapter).",
    ),
    candidates: int = typer.Option(
        2, "--candidates", min=1, max=6, help="Initial candidates / V6 approaches per paragraph (default: 2; up to 5 approaches in V6)."
    ),
    max_rounds: int = typer.Option(
        2, "--max-rounds", min=0, max=5, help="Max targeted repair/revision rounds per paragraph (default: 2)."
    ),
    critique_rounds: int = typer.Option(
        1, "--critique-rounds", min=0, max=3, help="V6 cross-model critique rounds (Gemini <-> Groq; default: 1)."
    ),
    max_calls: int = typer.Option(
        80, "--max-calls", min=1, help="Per-document API call budget (default: 80; increase for V6 high-quality passes)."
    ),
    style_profile: Optional[Path] = typer.Option(
        None, "--style-profile", help="Path to author style_profile.json created via `cli.py profile`."
    ),
    glossary: Optional[str] = typer.Option(
        None, "--glossary", help="Comma-separated technical terms/schema keys to protect."
    ),
    rpm_limit: int = typer.Option(12, "--rpm-limit", help="Requests-per-minute quota throttle."),
    rpd_limit: int = typer.Option(200, "--rpd-limit", help="Daily request budget cap."),
    auto_approve: bool = typer.Option(
        False,
        "--auto-approve",
        help="Write approved factually-valid revisions immediately (UNCERTAIN blocks still held for review).",
    ),
    humanise_list_items: bool = typer.Option(
        False,
        "--humanise-list-items/--no-humanise-list-items",
        help="Optionally edit qualifying bullet/numbered list items while preserving hierarchy & safeguards (disabled by default).",
    ),
    llm_judge: bool = typer.Option(
        False, "--llm-judge", help="Enable optional blinded pairwise LLM judge (disabled by default)."
    ),
    llm_summaries: bool = typer.Option(
        False, "--llm-summaries", help="Enable optional LLM L5/L6 context summaries (extractive 0-call default)."
    ),
    llm_decompose: bool = typer.Option(
        False, "--llm-decompose", help="Enable optional LLM proposition extraction on low-confidence paragraphs."
    ),
    difficult_review: bool = typer.Option(
        False,
        "--difficult-review/--no-difficult-review",
        help="Allow at most 1 optional extra editorial review pass on unresolved difficult passages.",
    ),
    nli: bool = typer.Option(
        True, "--nli/--no-nli", help="Use local DeBERTa-v3 NLI cross-encoder in V4 proposition validation."
    ),
    experimental_signals: bool = typer.Option(
        False,
        "--experimental-signals",
        help="Record informational-only predictability metrics (excluded from optimisation objective).",
    ),
    embeddings: bool = typer.Option(
        True,
        "--embeddings/--no-embeddings",
        help="Use sentence-transformers embeddings as supporting similarity signal.",
    ),
    skip_preflight: bool = typer.Option(
        False, "--skip-preflight", help="Skip live API model/quota preflight check."
    ),
    report: bool = typer.Option(
        True, "--report/--no-report", help="Generate interactive HTML approval & audit report."
    ),
) -> None:
    """Revise a DOCX document using V3 (default) or V4 (--engine v4) with human approval."""
    glossary_terms = [t.strip() for t in glossary.split(",") if t.strip()] if glossary else []
    overrides: dict[str, object] = {
        "edit_mode": edit_mode,
        "entity_protection_mode": entity_mode,
        "num_candidates": candidates,
        "max_rounds": max_rounds,
        "v6_critique_rounds": critique_rounds,
        "max_document_api_calls": max_calls,
        "glossary": glossary_terms,
        "rpm_limit": rpm_limit,
        "rpd_limit": rpd_limit,
        "require_human_approval": not auto_approve,
        "humanise_list_items": humanise_list_items,
        "enable_llm_judge": llm_judge,
        "enable_llm_summaries": llm_summaries,
        "enable_llm_decomposition": llm_decompose,
        "enable_difficult_passage_review": difficult_review,
        "use_nli": nli,
        "enable_experimental_signals": experimental_signals,
        "use_embeddings": embeddings,
        "verify_api_preflight": not skip_preflight,
        "style_profile_path": str(style_profile) if style_profile else None,
    }
    if model:
        if backend == "gemini":
            overrides["gemini_model"] = model
        elif backend == "groq":
            overrides["groq_model"] = model
        elif backend == "xai":
            overrides["xai_model"] = model
        elif backend in ("mlx", "local_hybrid"):
            overrides["mlx_model"] = model
        elif backend == "ollama":
            overrides["ollama_model"] = model
    if mlx_adapter:
        overrides["mlx_adapter_path"] = str(mlx_adapter)

    config = HumaniserConfig.from_preset(
        engine=engine,
        intensity=intensity,
        domain=domain,
        writeback_mode=mode,
        llm_backend=backend,
        **overrides,
    )

    pipeline = HumaniserPipeline(config)
    prov_names = [pipeline.llm.name]
    if pipeline.secondary_llm:
        prov_names.append(pipeline.secondary_llm.name)
    if pipeline.tertiary_llm:
        prov_names.append(pipeline.tertiary_llm.name)
    llm_display = "+".join(prov_names)
    console.print(
        f"[bold cyan]Document Humaniser ({config.engine.upper()})[/bold cyan] "
        f"| LLM: [green]{llm_display}[/green] "
        f"| Edit Mode: [yellow]{config.edit_mode}[/yellow] "
        f"| Entities: [yellow]{config.entity_protection_mode}[/yellow] "
        f"| Mode: [yellow]{config.normalized_writeback_mode()}[/yellow] "
        f"| Budget: [yellow]{config.max_document_api_calls} calls[/yellow]"
    )
    if pipeline.llm.upgrade_hint:
        console.print(f"[dim yellow]Note:[/dim yellow] [dim]{pipeline.llm.upgrade_hint}[/dim]")
    if pipeline.profile.provenance_warning:
        console.print(f"[dim yellow]Style Profile Note:[/dim yellow] [dim]{pipeline.profile.provenance_warning}[/dim]")

    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            console=console,
        ) as progress:
            task_id = progress.add_task("Processing paragraphs...", total=1)

            def _cb(done: int, total: int, block_id: str) -> None:
                progress.update(
                    task_id,
                    total=max(total, 1),
                    completed=done - 1,
                    description=f"Processing {block_id}...",
                )
                console.print(f"[dim]  [{done}/{total}] Processing {block_id}...[/dim]")

            result = pipeline.process_document(
                input_file,
                output_path=output,
                generate_report=report,
                on_progress=_cb,
            )
            targets = result.model.target_blocks
            progress.update(task_id, total=max(len(targets), 1), completed=len(targets))
    except RuntimeError as exc:
        console.print(f"[bold red]Stopped before processing:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title=f"Validation & Quality Summary ({config.engine.upper()})")
    table.add_column("Block", style="cyan")
    table.add_column("Section")
    if config.engine in ("v4", "v6"):
        table.add_column("Triage", justify="center")
    table.add_column("Gate", justify="center")
    table.add_column("Style Q", justify="right")
    table.add_column("Issues/100w", justify="right")
    table.add_column("Sem Sim", justify="right")
    table.add_column("Status", justify="center")

    for blk in result.model.target_blocks:
        fv = blk.factual_validation
        vrep = blk.validation_report
        sb = blk.stylistic_before
        sa = blk.stylistic_after
        g_status = (vrep.get("overall") if vrep else None) or fv.get("status") or ("pass" if fv.get("passed") else "fail")
        g_str = (
            "[green]PASS[/green]"
            if g_status == "pass"
            else ("[yellow]UNCERTAIN[/yellow]" if g_status == "uncertain" else "[red]BLOCKED[/red]")
        )
        sec_short = (blk.section_title[:20] + "...") if len(blk.section_title) > 23 else (blk.section_title or "-")
        row = [blk.block_id, sec_short]
        if config.engine in ("v4", "v6"):
            row.append(str(blk.edit_plan.get("level", "-")).upper())
        row.extend(
            [
                g_str,
                f"{sb.get('overall_score', 0):.3f} -> {sa.get('overall_score', 0):.3f}",
                f"{sb.get('issue_density_per_100w', 0):.1f} -> {sa.get('issue_density_per_100w', 0):.1f}",
                f"{fv.get('semantic_similarity', 0):.2f}",
                blk.approval_status.upper(),
            ]
        )
        table.add_row(*row)

    console.print(table)
    if config.engine in ("v4", "v6"):
        st = compute_summary_stats(result.model.target_blocks)
        console.print(
            f"[cyan]Breakdown:[/cyan] Proposed={st['proposed_replacements']} (Approved={st['human_approved']}) | "
            f"Uncertain={st['uncertain_candidates']} | "
            f"Retained(triage)={st['retained_by_triage']} | "
            f"Retained(no gain)={st['retained_no_quality_gain']} | "
            f"Retained(rejected)={st['retained_all_candidates_rejected']} | "
            f"Rejected cands={st['total_rejected_candidates_evaluated']}"
        )
        rt = result.runtime_metrics or result.api_usage.get("runtime_metrics") or {}
        console.print(
            f"[cyan]Section Findings:[/cyan] {len(result.model.section_findings)} | "
            f"[cyan]Document Findings:[/cyan] {len(result.model.document_findings)} | "
            f"[cyan]API Calls:[/cyan] {result.api_usage.get('calls_made', 0)} "
            f"(cached: {result.api_usage.get('cache_hits', 0)}, cap: {result.api_usage.get('budget_limit', config.max_document_api_calls)}) | "
            f"[cyan]Runtime:[/cyan] {rt.get('elapsed_seconds', 0):.1f}s, peak {rt.get('peak_memory_mb', 0):.0f} MB"
        )

    cov_sum = (result.model.document_coverage or {}).get("summary") or {}
    if cov_sum:
        mod_c = cov_sum["content_actually_modified"]
        short_c = cov_sum.get("content_excluded_short_content", {"words": 0, "blocks": 0})
        fmt_c = cov_sum["content_excluded_unsupported_formatting"]
        console.print(
            f"[cyan]Coverage:[/cyan] Analysed={cov_sum['content_analysed']['words']}w "
            f"({cov_sum['content_analysed']['paragraphs']} para + {cov_sum['content_analysed']['tables']} tables) | "
            f"Eligible={cov_sum['content_eligible_for_editing']['words']}w ({cov_sum['content_eligible_for_editing']['pct_of_words']}%) | "
            f"Proposed={mod_c['proposed_paragraphs']}p / Approved={mod_c['human_approved_paragraphs']}p / Exported={mod_c['final_exported_paragraphs']}p | "
            f"Protected={cov_sum['content_intentionally_protected']['words']}w | "
            f"ShortExcl={short_c['blocks']}b/{short_c['words']}w | FmtExcl={fmt_c['blocks']}b/{fmt_c['words']}w | "
            f"Manual={cov_sum['content_requiring_manual_review']['total_items']} ({len(result.model.table_review_findings)} table)"
        )

    if result.quota_halted:
        console.print(
            "[bold yellow]Quota exhausted mid-document:[/bold yellow] Completed revisions were saved and "
            "remaining paragraphs were kept untouched."
        )

    console.print(f"[bold green]Saved Revision Manifest:[/bold green] {result.manifest_json}")
    if result.report_html:
        console.print(f"[bold green]Saved Interactive Approval Report:[/bold green] {result.report_html}")
    for rep_label, rep_p in (result.v6_companion_reports or {}).items():
        console.print(f"[bold green]Saved V6 {rep_label}:[/bold green] {rep_p}")

    if result.output_docx:
        console.print(f"[bold green]Saved Output DOCX:[/bold green] {result.output_docx}")
    else:
        console.print(
            "\n[bold cyan]Human Approval Required before final DOCX replacement:[/bold cyan]\n"
            f"  1. Open {result.report_html} to review diffs/propositions & download approved_decisions.json\n"
            f"  2. Apply: [green].venv/bin/python cli.py apply {result.manifest_json} --decisions approved_decisions.json[/green]\n"
            f"  (Or approve interactively in terminal: [green].venv/bin/python cli.py approve {result.manifest_json}[/green])"
        )


@app.command()
def approve(
    manifest_file: Path = typer.Argument(..., exists=True, help="Review manifest JSON (v3 or v4) to approve interactively."),
    output: Optional[Path] = typer.Option(None, "-o", "--output", help="Optional output .docx path."),
) -> None:
    """Interactively review and approve/reject each factually-valid paragraph in the terminal, then write DOCX."""
    manifest = load_approval_manifest(manifest_file)
    decisions: dict[str, dict[str, str]] = {}

    for entry in manifest.get("blocks", []):
        bid = entry["block_id"]
        fv = entry.get("factual_validation", {})
        vrep = entry.get("validation_report") or {}
        if not fv.get("passed", False) or vrep.get("overall") == "fail":
            console.print(f"[red][{bid}] Blocked by mandatory validation gate (keeping original).[/red]")
            decisions[bid] = {"approval_status": "kept_original"}
            continue
        if entry["original_text"].strip() == entry["proposed_text"].strip():
            decisions[bid] = {"approval_status": "kept_original"}
            continue

        console.rule(f"{bid} — {entry.get('section_title', 'Body')} ({vrep.get('overall', 'pass').upper()})")
        if vrep.get("uncertain_reasons"):
            console.print(f"[yellow]Uncertain flags:[/yellow] {'; '.join(vrep['uncertain_reasons'][:2])}")
        console.print(f"[dim]ORIGINAL:[/dim] {entry['original_text']}\n")
        console.print(f"[green]PROPOSED:[/green] {entry['proposed_text']}\n")
        choice = typer.prompt("Approve this replacement? [y/n/a(ll valid)/q(uit)]", default="y").strip().lower()
        if choice == "q":
            break
        if choice == "a":
            for rem in manifest.get("blocks", []):
                rb = rem["block_id"]
                rfv = rem.get("factual_validation", {})
                rv = rem.get("validation_report") or {}
                if rb not in decisions and rfv.get("passed", False) and rv.get("overall") != "fail":
                    if rem["original_text"].strip() != rem["proposed_text"].strip():
                        decisions[rb] = {"approval_status": "approved"}
            break
        decisions[bid] = {"approval_status": "approved" if choice == "y" else "rejected"}

    dec_path = manifest_file.with_name(f"{manifest_file.stem}_decisions.json")
    dec_path.write_text(json.dumps({"decisions": decisions}, indent=2), encoding="utf-8")
    out_docx, stats = apply_approval_manifest(manifest_file, output_path=output, decisions_path=dec_path)
    console.print(
        f"[bold green]Saved Approved DOCX:[/bold green] {out_docx} "
        f"(applied={stats['approved_applied']}, kept_original={stats['rejected_or_pending']}, factual_blocked={stats['blocked_factual']})"
    )
    if stats.get("integrity_errors"):
        console.print(f"[bold red]Integrity warnings:[/bold red] {stats['integrity_errors']}")


@app.command("apply")
def apply_cmd(
    manifest_file: Path = typer.Argument(..., exists=True, help="Review manifest JSON (v3 or v4)."),
    decisions: Optional[Path] = typer.Option(
        None, "--decisions", exists=True, help="Decisions JSON exported from HTML approval report."
    ),
    output: Optional[Path] = typer.Option(None, "-o", "--output", help="Output .docx path."),
    mode: Optional[WriteBackMode] = typer.Option(None, "--mode", help="Override write-back mode."),
) -> None:
    """Apply approved revisions from a review manifest (+ optional HTML decisions JSON) into a new DOCX."""
    out_docx, stats = apply_approval_manifest(
        manifest_file,
        output_path=output,
        decisions_path=decisions,
        writeback_mode=mode,
    )
    console.print(
        f"[bold green]Saved Approved DOCX:[/bold green] {out_docx} "
        f"(applied={stats['approved_applied']}, kept_original={stats['rejected_or_pending']}, factual_blocked={stats['blocked_factual']})"
    )
    if stats.get("integrity_errors"):
        console.print(f"[bold red]Integrity warnings:[/bold red] {stats['integrity_errors']}")


@app.command()
def profile(
    source_file: Path = typer.Argument(..., exists=True, help="Reference DOCX or PDF report to extract style preferences from."),
    output: Path = typer.Option(Path("data/style_profile.json"), "-o", "--output", help="Destination JSON path."),
    name: Optional[str] = typer.Option(None, "--name", help="Profile label."),
) -> None:
    """Extract an author writing-style profile from a reference DOCX or PDF report."""
    if source_file.suffix.lower() == ".pdf":
        prof = extract_style_profile_from_pdf(source_file, name=name)
    else:
        prof = extract_style_profile_from_docx(source_file, name=name)
    saved = prof.save(output)
    console.print(
        f"[bold green]Saved Style Profile:[/bold green] {saved} "
        f"({prof.sample_count} paragraphs | mean={prof.mean_sentence_words}w | CV={prof.sentence_length_cv} | we_rate={prof.first_person_plural_rate})"
    )
    if prof.provenance_warning:
        console.print(f"[yellow]Warning:[/yellow] {prof.provenance_warning}")


@app.command()
def disclosure(
    manifest_file: Path = typer.Argument(..., exists=True, help="Review manifest JSON (v3 or v4)."),
    decisions: Optional[Path] = typer.Option(
        None, "--decisions", exists=True, help="Optional decisions JSON exported from HTML approval report."
    ),
    exported_docx: Optional[Path] = typer.Option(
        None, "--exported-docx", exists=True, help="Optional exported DOCX path for SHA-256 verification."
    ),
    output_dir: Optional[Path] = typer.Option(
        None, "-o", "--output-dir", help="Destination folder for JSON + Markdown disclosure files."
    ),
) -> None:
    """Export transparent institutional AI-assistance disclosure & paragraph-level diff audit (JSON + Markdown)."""
    json_path, md_path = export_authorship_disclosure(
        manifest_file,
        decisions_path=decisions,
        exported_docx=exported_docx,
        output_dir=output_dir,
    )
    console.print(f"[bold green]Saved Authorship Disclosure JSON:[/bold green] {json_path}")
    console.print(f"[bold green]Saved Authorship Disclosure Markdown:[/bold green] {md_path}")


@app.command()
def inspect(
    input_file: Path = typer.Argument(..., exists=True, help="DOCX file to inspect."),
    humanise_list_items: bool = typer.Option(
        False,
        "--humanise-list-items/--no-humanise-list-items",
        help="Preview coverage with optional bullet/list item editing enabled.",
    ),
) -> None:
    """Preview document structure, complete coverage breakdown, read-only table advisories, and target blocks."""
    config = HumaniserConfig(humanise_list_items=humanise_list_items)
    model = read_docx(input_file, config)
    table_findings = review_table_content(model, config)
    coverage = compute_document_coverage(model, table_findings=table_findings)

    table = Table(title=f"Document Structure: {input_file.name}")
    table.add_column("ID", style="cyan")
    table.add_column("Section")
    table.add_column("Type")
    table.add_column("XML Guard")
    table.add_column("Action")
    table.add_column("Preview")

    for b in model.blocks:
        if b.block_type == "empty":
            continue
        action = "[green]TARGET[/green]" if b.should_humanise else f"[dim]skip ({b.skip_reason})[/dim]"
        xml_str = "[yellow]YES[/yellow]" if b.has_protected_xml else "-"
        preview = b.text[:55] + ("..." if len(b.text) > 55 else "")
        table.add_row(b.block_id, b.section_title or "-", b.block_type, xml_str, action, preview)

    console.print(table)
    cov_sum = coverage["summary"]
    console.print(
        f"Total blocks: {len(model.blocks)} | Targets: {len(model.target_blocks)} | Tables: {model.metadata.get('table_count', 0)} | "
        f"Table Advisories: {len(table_findings)}"
    )
    short_c = cov_sum.get("content_excluded_short_content", {"blocks": 0, "words": 0, "pct_of_words": 0.0})
    fmt_c = cov_sum["content_excluded_unsupported_formatting"]
    console.print(
        f"[cyan]Coverage:[/cyan] Analysed={cov_sum['content_analysed']['words']}w | "
        f"Eligible={cov_sum['content_eligible_for_editing']['words']}w ({cov_sum['content_eligible_for_editing']['pct_of_words']}%) | "
        f"Protected={cov_sum['content_intentionally_protected']['words']}w ({cov_sum['content_intentionally_protected']['pct_of_words']}%) | "
        f"ShortExcl={short_c['blocks']}b/{short_c['words']}w | FmtExcl={fmt_c['blocks']}b/{fmt_c['words']}w"
    )


@app.command("check-provider")
def check_provider(
    backend: LLMBackend = typer.Option(
        "groq",
        "--backend",
        help="Provider to verify: gemini, groq, xai, ollama, or none.",
    ),
    model: Optional[str] = typer.Option(
        None, "--model", help="Optional model ID override for preflight verification."
    ),
    live: bool = typer.Option(
        False,
        "--live",
        help="Execute live GET /models + minimal 1-token preflight probe (off by default to avoid unexpected API calls).",
    ),
) -> None:
    """Safely check provider configuration and optional live preflight without exposing API keys."""
    env_status = detect_alternative_provider_from_env()
    env_table = Table(title="Alternative API Credential Detection (Values Never Displayed)")
    env_table.add_column("Provider", style="cyan")
    env_table.add_column("Env Variable")
    env_table.add_column("Present")
    env_table.add_column("Prefix Match")
    for prov, info in env_status.items():
        env_table.add_row(
            prov,
            info["env_var"],
            "[green]YES[/green]" if info["present"] else "[dim]no[/dim]",
            "[green]yes[/green]" if info["expected_prefix_match"] else "[dim]-[/dim]",
        )
    console.print(env_table)

    overrides: dict[str, object] = {}
    if model:
        if backend == "gemini":
            overrides["gemini_model"] = model
        elif backend == "groq":
            overrides["groq_model"] = model
        elif backend == "xai":
            overrides["xai_model"] = model
        elif backend == "ollama":
            overrides["ollama_model"] = model

    cfg = HumaniserConfig.from_preset(llm_backend=backend, **overrides)
    prov = create_llm_provider(cfg)
    console.print(f"[cyan]Selected Provider:[/cyan] {prov.name} | configured={prov.available}")
    if not live:
        console.print("[dim]Pass --live to run live model-list + 1-token quota preflight.[/dim]")
        return

    res = prov.preflight_check()
    color = "green" if res.ok else "red"
    console.print(
        f"[bold {color}]Preflight {'PASSED' if res.ok else 'FAILED'}:[/bold {color}] {res.message}"
    )
    if res.details:
        console.print(f"[dim]Details: {json.dumps(res.details, indent=2)}[/dim]")
    if not res.ok:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
