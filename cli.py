"""Command-line interface for Document Humaniser v3 (Gemini 3.5 Flash-Lite, Factual Gate, Human Approval)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from docx import Document
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn
from rich.table import Table

from humaniser.config import DomainTone, HumaniserConfig, Intensity, LLMBackend, WriteBackMode
from humaniser.ingest.docx_reader import read_docx
from humaniser.pipeline import HumaniserPipeline
from humaniser.review.approval import apply_approval_manifest, load_approval_manifest
from humaniser.style.profile import extract_style_profile_from_docx

app = typer.Typer(
    name="humaniser",
    help="Document Humaniser v3: factual validation gate, clarity quality matrix, Gemini 3.5 Flash-Lite & human approval.",
    add_completion=False,
)
console = Console()


@app.command()
def humanise(
    input_file: Path = typer.Argument(..., exists=True, help="Input .docx file to revise."),
    output: Optional[Path] = typer.Option(
        None, "-o", "--output", help="Output .docx path (default: <name>_humanised.docx; original untouched)."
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
        help="LLM backend: gemini (default: gemini-3.5-flash-lite), ollama (local), or none (offline).",
    ),
    model: Optional[str] = typer.Option(
        None,
        "--model",
        help="Model ID override (default: gemini-3.5-flash-lite for gemini; gemma3:12b for ollama).",
    ),
    candidates: int = typer.Option(
        2, "--candidates", min=1, max=6, help="Number of initial candidates per paragraph (default: 2)."
    ),
    max_rounds: int = typer.Option(
        2, "--max-rounds", min=0, max=5, help="Maximum targeted repair rounds per paragraph (default: 2)."
    ),
    style_profile: Optional[Path] = typer.Option(
        None, "--style-profile", help="Path to author style_profile.json created via `cli.py profile`."
    ),
    glossary: Optional[str] = typer.Option(
        None, "--glossary", help="Comma-separated technical terms/schema keys to lock."
    ),
    rpm_limit: int = typer.Option(12, "--rpm-limit", help="Requests-per-minute quota throttle."),
    rpd_limit: int = typer.Option(200, "--rpd-limit", help="Daily request budget cap."),
    auto_approve: bool = typer.Option(
        False,
        "--auto-approve",
        help="Write approved factually-valid revisions immediately instead of staging for human approval.",
    ),
    experimental_signals: bool = typer.Option(
        False,
        "--experimental-signals",
        help="Record informational-only predictability metrics (excluded from optimisation objective).",
    ),
    embeddings: bool = typer.Option(
        True,
        "--embeddings/--no-embeddings",
        help="Use sentence-transformers embeddings inside factual validation.",
    ),
    skip_preflight: bool = typer.Option(
        False, "--skip-preflight", help="Skip live API model/quota preflight check."
    ),
    report: bool = typer.Option(
        True, "--report/--no-report", help="Generate interactive HTML approval & revision-history report."
    ),
) -> None:
    """Revise a DOCX document with separated factual validation, clarity optimization, and human approval."""
    glossary_terms = [t.strip() for t in glossary.split(",") if t.strip()] if glossary else []
    overrides: dict[str, object] = {
        "num_candidates": candidates,
        "max_rounds": max_rounds,
        "glossary": glossary_terms,
        "rpm_limit": rpm_limit,
        "rpd_limit": rpd_limit,
        "require_human_approval": not auto_approve,
        "enable_experimental_signals": experimental_signals,
        "use_embeddings": embeddings,
        "verify_api_preflight": not skip_preflight,
        "style_profile_path": str(style_profile) if style_profile else None,
    }
    if model:
        if backend == "gemini":
            overrides["gemini_model"] = model
        elif backend == "ollama":
            overrides["ollama_model"] = model

    config = HumaniserConfig.from_preset(
        intensity=intensity,
        domain=domain,
        writeback_mode=mode,
        llm_backend=backend,
        **overrides,
    )

    pipeline = HumaniserPipeline(config)
    console.print(
        f"[bold cyan]Document Humaniser v3[/bold cyan] "
        f"| LLM: [green]{pipeline.llm.name}[/green] "
        f"| Mode: [yellow]{config.normalized_writeback_mode()}[/yellow] "
        f"| Candidates: [yellow]{config.num_candidates}[/yellow] "
        f"| Max Rounds: [yellow]{config.max_rounds}[/yellow]"
    )
    if pipeline.llm.upgrade_hint:
        console.print(f"[dim yellow]Note:[/dim yellow] [dim]{pipeline.llm.upgrade_hint}[/dim]")

    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            console=console,
        ) as progress:
            task_id = progress.add_task("Revising paragraphs...", total=1)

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

    table = Table(title="Factual Validation & Stylistic Quality Summary")
    table.add_column("Block", style="cyan")
    table.add_column("Section")
    table.add_column("Factual Gate", justify="center")
    table.add_column("Style Q", justify="right")
    table.add_column("Sem Sim", justify="right")
    table.add_column("Rounds", justify="center")
    table.add_column("Status", justify="center")

    for blk in result.model.target_blocks:
        fv = blk.factual_validation
        sb = blk.stylistic_before
        sa = blk.stylistic_after
        f_ok = fv.get("passed", False)
        f_str = "[green]PASS[/green]" if f_ok else "[red]BLOCKED[/red]"
        sec_short = (blk.section_title[:22] + "...") if len(blk.section_title) > 25 else (blk.section_title or "-")
        table.add_row(
            blk.block_id,
            sec_short,
            f_str,
            f"{sb.get('overall_score', 0):.3f} -> {sa.get('overall_score', 0):.3f}",
            f"{fv.get('semantic_similarity', 0):.2f}",
            str(len(blk.revision_history)),
            blk.approval_status.upper(),
        )

    console.print(table)
    if result.quota_halted:
        console.print(
            "[bold yellow]Quota exhausted mid-document:[/bold yellow] Completed revisions were saved and "
            "remaining paragraphs were kept untouched. Re-run later to resume from disk cache."
        )

    console.print(f"[bold green]Saved Revision Manifest:[/bold green] {result.manifest_json}")
    if result.report_html:
        console.print(f"[bold green]Saved Interactive Approval Report:[/bold green] {result.report_html}")

    if result.output_docx:
        console.print(f"[bold green]Saved Output DOCX:[/bold green] {result.output_docx}")
    else:
        console.print(
            "\n[bold cyan]Human Approval Required before final DOCX replacement:[/bold cyan]\n"
            f"  1. Open {result.report_html} in your browser to inspect diffs, approve/reject, and download approved_decisions.json\n"
            f"  2. Apply approved replacements: [green].venv/bin/python cli.py apply {result.manifest_json} --decisions approved_decisions.json[/green]\n"
            f"  (Or approve interactively in terminal: [green].venv/bin/python cli.py approve {result.manifest_json}[/green])"
        )


@app.command()
def approve(
    manifest_file: Path = typer.Argument(..., exists=True, help="Review manifest JSON to approve interactively."),
    output: Optional[Path] = typer.Option(None, "-o", "--output", help="Optional output .docx path."),
) -> None:
    """Interactively review and approve/reject each factually-valid paragraph in the terminal, then write DOCX."""
    manifest = load_approval_manifest(manifest_file)
    decisions: dict[str, dict[str, str]] = {}

    for entry in manifest.get("blocks", []):
        bid = entry["block_id"]
        fv = entry.get("factual_validation", {})
        if not fv.get("passed", False):
            console.print(f"[red][{bid}] Blocked by factual gate (keeping original).[/red]")
            decisions[bid] = {"approval_status": "kept_original"}
            continue

        console.rule(f"{bid} — {entry.get('section_title', 'Body')}")
        console.print(f"[dim]ORIGINAL:[/dim] {entry['original_text']}\n")
        console.print(f"[green]PROPOSED:[/green] {entry['proposed_text']}\n")
        choice = typer.prompt("Approve this replacement? [y/n/a(ll)/q(uit)]", default="y").strip().lower()
        if choice == "q":
            break
        if choice == "a":
            for rem in manifest.get("blocks", []):
                rb = rem["block_id"]
                if rb not in decisions and rem.get("factual_validation", {}).get("passed", False):
                    decisions[rb] = {"approval_status": "approved"}
            break
        decisions[bid] = {"approval_status": "approved" if choice == "y" else "rejected"}

    # Persist decisions into a companion file and apply cleanly
    dec_path = manifest_file.with_name(f"{manifest_file.stem}_decisions.json")
    import json

    dec_path.write_text(json.dumps({"decisions": decisions}, indent=2), encoding="utf-8")
    out_docx, stats = apply_approval_manifest(manifest_file, output_path=output, decisions_path=dec_path)
    console.print(
        f"[bold green]Saved Approved DOCX:[/bold green] {out_docx} "
        f"(applied={stats['approved_applied']}, kept_original={stats['rejected_or_pending']}, factual_blocked={stats['blocked_factual']})"
    )


@app.command("apply")
def apply_cmd(
    manifest_file: Path = typer.Argument(..., exists=True, help="Review manifest JSON."),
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


@app.command()
def profile(
    source_docx: Path = typer.Argument(..., exists=True, help="Author-written DOCX to extract style preferences from."),
    output: Path = typer.Option(Path("data/style_profile.json"), "-o", "--output", help="Destination JSON path."),
    name: Optional[str] = typer.Option(None, "--name", help="Profile label."),
) -> None:
    """Extract an author writing-style profile from your own prior DOCX report."""
    prof = extract_style_profile_from_docx(source_docx, name=name)
    saved = prof.save(output)
    console.print(
        f"[bold green]Saved Style Profile:[/bold green] {saved} "
        f"({prof.sample_count} paragraphs | mean={prof.mean_sentence_words}w | CV={prof.sentence_length_cv} | we_rate={prof.first_person_plural_rate})"
    )


@app.command()
def inspect(
    input_file: Path = typer.Argument(..., exists=True, help="DOCX file to inspect."),
) -> None:
    """Preview document structure, skipped front-matter/TOC/declarations/equations, and target body paragraphs."""
    config = HumaniserConfig()
    model = read_docx(input_file, config)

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
    console.print(
        f"Total blocks: {len(model.blocks)} | Targets: {len(model.target_blocks)} | Tables: {model.metadata.get('table_count', 0)}"
    )


if __name__ == "__main__":
    app()
