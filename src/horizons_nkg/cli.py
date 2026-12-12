"""Command-line interface: `horizons ...`."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from horizons_nkg import __version__
from horizons_nkg.config import ConfigError, Settings, load_settings
from horizons_nkg.llm import LLMClient, LLMError

app = typer.Typer(
    help="Horizons: a narrative knowledge graph between you and a local LLM.",
    no_args_is_help=True,
    add_completion=False,
)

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
    typer.echo(f"Reply in {result.seconds:.1f} s: {result.reply or '(empty)'}")
    typer.echo("OK: the model server works.")
