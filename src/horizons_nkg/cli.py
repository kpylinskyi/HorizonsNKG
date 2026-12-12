"""Command-line interface: `horizons ...`."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from horizons_nkg import __version__
from horizons_nkg.config import ConfigError, Settings, load_settings
from horizons_nkg.graph import GraphError, NKGStore
from horizons_nkg.llm import LLMClient, LLMError

app = typer.Typer(no_args_is_help=True, add_completion=False)
graph_app = typer.Typer(no_args_is_help=True, help="Inspect, load and export the graph.")
app.add_typer(graph_app, name="graph")

ConfigOption = Annotated[
    Path | None,
    typer.Option("--config", "-c", help="Config file (default: ./config.toml)."),
]


def _version(value: bool) -> None:
    if value:
        typer.echo(f"horizons {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option("--version", callback=_version, is_eager=True, help="Show the version."),
    ] = False,
) -> None:
    """Horizons: a narrative knowledge graph between you and a local LLM."""


def _fail(message: str) -> typer.Exit:
    typer.echo(f"Error: {message}", err=True)
    return typer.Exit(code=1)


def _settings(config_file: Path | None) -> Settings:
    try:
        return load_settings(config_file)
    except ConfigError as e:
        raise _fail(str(e)) from e


@app.command()
def config(config_file: ConfigOption = None) -> None:
    """Show the settings in use and where they come from."""
    settings = _settings(config_file)
    typer.echo(f"Read from: {settings.source or 'built-in defaults'}")
    typer.echo(f"Server:    {settings.llm.base_url}")
    typer.echo(f"Model:     {settings.llm.model}")
    typer.echo(f"Timeout:   {settings.llm.timeout:g} s")
    typer.echo(f"Retries:   {settings.llm.max_retries}")
    typer.echo(f"Store:     {settings.store.path}")


@app.command()
def ping(config_file: ConfigOption = None) -> None:
    """Check that the model server runs and the model answers."""
    settings = _settings(config_file)
    client = LLMClient(settings.llm)
    typer.echo(f"Server: {settings.llm.base_url}")

    try:
        models = client.list_models()
    except LLMError as e:
        raise _fail(str(e)) from e
    typer.echo(f"Models: {', '.join(models) if models else '(none)'}")
    if settings.llm.model not in models:
        typer.echo(
            f"Note: {settings.llm.model!r} is not in that list. With Ollama, run "
            f"`ollama pull {settings.llm.model}`; with llama.cpp, set `model` to a listed name."
        )

    typer.echo(f"Asking {settings.llm.model} for a one-word reply...")
    try:
        result = client.ping()
    except LLMError as e:
        raise _fail(str(e)) from e
    typer.echo(f"Reply in {result.seconds:.1f} s: {result.reply}")
    typer.echo("OK: the model server works.")


def _store(settings: Settings, *, create: bool = False) -> NKGStore:
    try:
        return NKGStore.open(settings.store.path, create=create)
    except GraphError as e:
        raise _fail(str(e)) from e


@graph_app.command("stats")
def graph_stats(config_file: ConfigOption = None) -> None:
    """Count the triples in each named graph."""
    settings = _settings(config_file)
    counts = _store(settings).stats()
    typer.echo(f"Store: {settings.store.path}")
    for graph, n in counts.items():
        typer.echo(f"{n:>7}  {graph}")
    typer.echo(f"{sum(counts.values()):>7}  total")


@graph_app.command("check")
def graph_check(config_file: ConfigOption = None) -> None:
    """Check the graph against the data model."""
    problems = _store(_settings(config_file)).check()
    for problem in problems:
        typer.echo(problem)
    if problems:
        raise _fail(f"{len(problems)} problem(s) found.")
    typer.echo("OK: no problems found.")


@graph_app.command("load")
def graph_load(
    file: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="A TriG file.")],
    config_file: ConfigOption = None,
) -> None:
    """Add the contents of a TriG file to the graph."""
    store = _store(_settings(config_file), create=True)
    before = len(store)
    try:
        store.load_trig(file.read_bytes())
    except GraphError as e:
        raise _fail(str(e)) from e
    store.flush()
    typer.echo(f"Loaded {len(store) - before} new triples from {file}.")


@graph_app.command("export")
def graph_export(
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="File to write (default: print).")
    ] = None,
    config_file: ConfigOption = None,
) -> None:
    """Write the graph as TriG, without the vocabulary."""
    data = _store(_settings(config_file)).export_trig()
    if output is None:
        typer.echo(data.decode(), nl=False)
    else:
        output.write_bytes(data)
        typer.echo(f"Wrote {output}.")
