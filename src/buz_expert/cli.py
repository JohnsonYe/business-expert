"""CLI entry point using Typer."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

app = typer.Typer(
    name="buz-expert",
    help="AI code reviewer grounded in business knowledge.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def ingest(
    force: bool = typer.Option(False, "--force", help="Full re-ingest (delete + rebuild)"),
    domain: str | None = typer.Option(None, "--domain", help="Ingest only this domain"),
) -> None:
    """Ingest business documents from knowledge_base/."""
    from buz_expert.app import get_agent_registry, get_knowledge_store, get_llm_provider, get_settings
    from buz_expert.ingestion.pipeline import IngestionPipeline

    settings = get_settings()
    kb_dir = Path(settings.ingestion.knowledge_base_dir)
    if not kb_dir.exists():
        console.print(f"[red]Knowledge base directory not found: {kb_dir}[/red]")
        raise typer.Exit(1)

    pipeline = IngestionPipeline(
        knowledge_store=get_knowledge_store(),
        registry=get_agent_registry(),
        llm=get_llm_provider("classifier"),
        settings=settings,
    )
    result = pipeline.run(kb_dir, force=force, domain_filter=domain)
    console.print(f"[green]Ingestion complete:[/green] {result}")


@app.command()
def validate() -> None:
    """Validate ingestion quality."""
    from buz_expert.app import get_knowledge_store, get_agent_registry
    from buz_expert.evaluation.validator import IngestionValidator

    validator = IngestionValidator(
        store=get_knowledge_store(),
        registry=get_agent_registry(),
    )
    report = validator.validate()
    console.print(report)


@app.command()
def review(
    path: str = typer.Argument(..., help="File, directory, or --diff"),
    diff: bool = typer.Option(False, "--diff", help="Review git diff"),
    format: str = typer.Option("rich", "--format", help="Output format: rich or json"),
) -> None:
    """Review code against business knowledge."""
    from buz_expert.app import get_agent_registry, get_knowledge_store, get_llm_provider, get_settings
    from buz_expert.review.pipeline import ReviewPipeline

    settings = get_settings()
    pipeline = ReviewPipeline(
        knowledge_store=get_knowledge_store(),
        registry=get_agent_registry(),
        llm=get_llm_provider("reviewer"),
        router_llm=get_llm_provider("router"),
        settings=settings,
    )
    report = pipeline.run(path=path, diff_mode=diff)

    if format == "json":
        console.print(report.model_dump_json(indent=2))
    else:
        from buz_expert.review.pipeline import format_rich_output
        format_rich_output(report, console)


@app.command()
def domains() -> None:
    """List domains with stats."""
    from buz_expert.app import get_agent_registry

    registry = get_agent_registry()
    agents = registry.list_all()
    if not agents:
        console.print("[yellow]No domains registered yet. Run 'buz-expert ingest' first.[/yellow]")
        return
    for agent in agents:
        status_color = {"ACTIVE": "green", "UPDATING": "yellow", "RETIRED": "dim", "ERROR": "red"}.get(
            agent.status.value, "white"
        )
        console.print(
            f"  [{status_color}]{agent.status.value:8}[/{status_color}] "
            f"[bold]{agent.display_name}[/bold] ({agent.domain_id}) — "
            f"{agent.chunk_count} chunks, {agent.doc_count} docs, v{agent.version}"
        )


@app.command()
def config() -> None:
    """Show current configuration."""
    from buz_expert.app import get_settings

    settings = get_settings()
    console.print(settings.model_dump_json(indent=2))


if __name__ == "__main__":
    app()
