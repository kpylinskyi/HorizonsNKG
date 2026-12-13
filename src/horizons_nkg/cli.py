"""Command-line interface: `horizons ...`."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import pyoxigraph as ox
import typer
from pydantic import ValidationError

from horizons_nkg import __version__
from horizons_nkg.config import ASSISTANT_NAME, ChatSettings, ConfigError, Settings, load_settings
from horizons_nkg.evaluate import Gold, replay, score
from horizons_nkg.extract import Extractor, LLMExtractor, check_prompt
from horizons_nkg.graph import GraphError, NKGStore
from horizons_nkg.hybrid import HybridExtractor
from horizons_nkg.llm import LLMClient, LLMError
from horizons_nkg.loop import Chat
from horizons_nkg.rules import RuleExtractor, RulesUnavailable
from horizons_nkg.spelling import SpellingCorrector

app = typer.Typer(no_args_is_help=True, add_completion=False)
graph_app = typer.Typer(no_args_is_help=True, help="Inspect, load and export the graph.")
app.add_typer(graph_app, name="graph")

ConfigOption = Annotated[
    Path | None,
    typer.Option("--config", "-c", help="Config file (default: ./config.toml)."),
]
GraphOption = Annotated[
    str | None,
    typer.Option("--graph", "-g", help="Graph name (default: [store] graph in config)."),
]
MethodOption = Annotated[
    str | None,
    typer.Option("--method", "-m", help='"llm", "rules" or "hybrid" (default: [extract] method).'),
]
ClaimsOption = Annotated[
    str | None,
    typer.Option("--claims", help='Hybrid: "rules", "confirmed" or "both" (default: config).'),
]
SpellingOption = Annotated[
    bool | None,
    typer.Option("--spelling/--no-spelling", help="Rules: fix typos with the model first."),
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
    typer.echo(f"Graph:     {settings.store.graph}")
    chat = settings.chat
    typer.echo(f"Speaker:   {chat.speaker} ({chat.speaker_name or 'name from graph'})")
    off = "" if settings.extract.enabled else " (off in chat)"
    typer.echo(f"Extractor: {_extractor_name(settings)}{off}")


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


def _store(settings: Settings, graph: str | None, *, create: bool = False) -> NKGStore:
    try:
        return NKGStore.open(settings.store.graph_path(graph), create=create)
    except (ConfigError, GraphError) as e:
        raise _fail(str(e)) from e


@graph_app.command("list")
def graph_list(config_file: ConfigOption = None) -> None:
    """List the graphs in the store folder; * marks the default one."""
    settings = _settings(config_file)
    root = settings.store.path
    names = sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    if not names:
        typer.echo(f"No graphs in {root} yet.")
    for name in names:
        typer.echo(f"{'*' if name == settings.store.graph else ' '} {name}")


@graph_app.command("stats")
def graph_stats(graph: GraphOption = None, config_file: ConfigOption = None) -> None:
    """Count the triples in each named graph."""
    settings = _settings(config_file)
    counts = _store(settings, graph).stats()
    typer.echo(f"Graph: {settings.store.graph_path(graph)}")
    for graph, n in counts.items():
        typer.echo(f"{n:>7}  {graph}")
    typer.echo(f"{sum(counts.values()):>7}  total")


@graph_app.command("check")
def graph_check(graph: GraphOption = None, config_file: ConfigOption = None) -> None:
    """Check the graph against the data model."""
    problems = _store(_settings(config_file), graph).check()
    for problem in problems:
        typer.echo(problem)
    if problems:
        raise _fail(f"{len(problems)} problem(s) found.")
    typer.echo("OK: no problems found.")


@graph_app.command("load")
def graph_load(
    file: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="A TriG file.")],
    graph: GraphOption = None,
    config_file: ConfigOption = None,
) -> None:
    """Add the contents of a TriG file to the graph, creating it if needed."""
    store = _store(_settings(config_file), graph, create=True)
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
    graph: GraphOption = None,
    config_file: ConfigOption = None,
) -> None:
    """Write the graph as TriG, without the vocabulary."""
    data = _store(_settings(config_file), graph).export_trig()
    if output is None:
        typer.echo(data.decode(), nl=False)
    else:
        output.write_bytes(data)
        typer.echo(f"Wrote {output}.")


def _options(settings: Settings, method=None, spelling=None, claims=None) -> None:
    """Apply --method, --spelling and --claims to the settings."""
    given = {"method": method, "spelling": spelling, "claims": claims}
    data = settings.extract.model_dump() | {k: v for k, v in given.items() if v is not None}
    try:
        settings.extract = settings.extract.model_validate(data)
    except ValidationError as e:
        raise _fail(f"Invalid --{e.errors()[0]['loc'][0]}: {e.errors()[0]['msg']}") from e
    if spelling and settings.extract.method == "llm":
        raise _fail("--spelling applies only to the rules and hybrid methods.")
    if claims and settings.extract.method != "hybrid":
        raise _fail("--claims applies only to the hybrid method.")


def _extractor_name(settings: Settings) -> str:
    x, model = settings.extract, settings.llm.model
    rules = f"rules ({x.spacy_model})" + (f", spelling by {model}" if x.spelling else "")
    if x.method == "hybrid":
        return f"hybrid ({model} + {rules}, claims: {x.claims})"
    return rules if x.method == "rules" else model


def _extractor(store: NKGStore, client: LLMClient, settings: Settings, prompt=None) -> Extractor:
    x = settings.extract
    options = {"retries": x.retries, "think": x.think, "max_tokens": x.max_tokens}
    llm = LLMExtractor(store, client, prompt=prompt, **options)
    if x.method == "llm":
        return llm
    name = _extractor_name(settings)
    fix = SpellingCorrector(client) if x.spelling else None
    try:
        rules = RuleExtractor(store, model=x.spacy_model, corrector=fix, agent=name)
    except RulesUnavailable as e:
        raise _fail(str(e)) from e
    return (
        rules if x.method == "rules" else HybridExtractor(llm, rules, claims=x.claims, agent=name)
    )


@app.command()
def chat(
    graph: GraphOption = None,
    speaker: Annotated[str | None, typer.Option(help="Your short id, e.g. kyrylo.")] = None,
    name: Annotated[str | None, typer.Option(help="Your display name.")] = None,
    config_file: ConfigOption = None,
) -> None:
    """Talk to the model; the conversation is stored in the graph."""
    settings = _settings(config_file)
    if speaker is not None:
        settings.chat.speaker = speaker
    if name is not None:
        settings.chat.speaker_name = name
    try:
        settings.chat = ChatSettings.model_validate(settings.chat.model_dump())
    except ValidationError as e:
        raise _fail(f"Invalid --speaker: {e.errors()[0]['msg']}") from e

    store = _store(settings, graph, create=True)
    client = LLMClient(settings.llm)
    extractor = _extractor(store, client, settings) if settings.extract.enabled else None
    session = Chat(
        store,
        client,
        speaker=settings.chat.speaker,
        speaker_name=settings.chat.speaker_name,
        history=settings.chat.history,
        extractor=extractor,
    )
    earlier = store.conversation()
    if earlier:
        typer.echo(f"Continuing the conversation ({len(earlier)} earlier messages):")
        for u in earlier[-6:]:
            typer.echo(f"  {u['speaker']}: {u['text']}")
    typer.echo("Type a message; /quit or Ctrl-D to stop, Ctrl-C to cancel an answer.")

    while True:
        try:
            text = input(f"{session.speaker_name}> ").strip()
        except (EOFError, KeyboardInterrupt):
            typer.echo()
            break
        if text in ("/quit", "/exit"):
            break
        if not text:
            continue
        try:
            answer = session.turn(text)
        except LLMError as e:
            typer.echo(f"Error: {e}", err=True)
            continue
        except KeyboardInterrupt:
            typer.echo("\nStopped. Your message is saved without an answer.")
            continue
        if session.last_outcome is not None:
            typer.echo(f"  ({session.last_outcome.summary()})")
        typer.echo(f"{ASSISTANT_NAME}> {answer}")


@app.command()
def extract(
    graph: GraphOption = None,
    show: Annotated[bool, typer.Option("--show", help="Print what the model extracted.")] = False,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Extract but write nothing to the graph.")
    ] = False,
    all_: Annotated[
        bool, typer.Option("--all", help="Include extracted messages (needs --dry-run).")
    ] = False,
    method: MethodOption = None,
    spelling: SpellingOption = None,
    claims: ClaimsOption = None,
    config_file: ConfigOption = None,
) -> None:
    """Extract stored messages that have not been extracted yet, and report the rate."""
    if all_ and not dry_run:
        raise _fail("--all would extract messages a second time; use it with --dry-run.")
    settings = _settings(config_file)
    _options(settings, method, spelling, claims)
    store = _store(settings, graph)
    extractor = _extractor(store, LLMClient(settings.llm), settings)
    pending = store.unextracted(include_extracted=all_)
    if not pending:
        typer.echo("Nothing to extract: every message has been extracted.")
        return
    first_try = done = tried = 0
    for i, u in enumerate(pending, start=1):
        try:
            outcome = extractor.process(
                u["text"],
                speaker=u["perspective"].rsplit(":", 1)[1],
                speaker_name=u["speaker"],
                utterance=ox.NamedNode(u["utterance"]),
                write=not dry_run,
            )
        except LLMError as e:
            raise _fail(str(e)) from e
        except KeyboardInterrupt:
            typer.echo("\nStopped; the remaining messages stay unextracted.")
            break
        tried += 1
        done += outcome.ok
        first_try += outcome.ok and outcome.attempts == 1
        typer.echo(f"[{i}/{len(pending)}] message {u['order']}: {outcome.summary()}")
        if show and outcome.extraction is not None:
            typer.echo(outcome.extraction.model_dump_json(indent=2, exclude_defaults=True))
    if tried:
        typer.echo(
            f"Extracted {done} of {tried} messages ({done / tried:.0%}); "
            f"{first_try} on the first try." + (" Dry run: nothing was written." if dry_run else "")
        )


@app.command("eval")
def evaluate(
    file: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="A gold JSON file.")],
    prompt: Annotated[Path | None, typer.Option(exists=True, help="A prompt file to try.")] = None,
    show: Annotated[bool, typer.Option("--show", help="Print what the model extracted.")] = False,
    method: MethodOption = None,
    spelling: SpellingOption = None,
    claims: ClaimsOption = None,
    config_file: ConfigOption = None,
) -> None:
    """Replay a gold conversation into an empty graph and score the extraction."""
    settings = _settings(config_file)
    _options(settings, method, spelling, claims)
    if prompt is not None and settings.extract.method == "rules":
        raise _fail("--prompt applies only to the llm and hybrid methods.")
    try:
        gold = Gold.load(file)
    except ValidationError as e:
        raise _fail(f"{file}: {e.errors()[0]['msg']}") from e
    template = None
    if prompt is not None:
        try:
            template = prompt.read_text(encoding="utf-8")
            check_prompt(template)
        except (OSError, ValueError) as e:
            raise _fail(f"{prompt}: {e}") from e
    client, n = LLMClient(settings.llm), len(gold.messages)
    who = _extractor_name(settings)
    if settings.extract.method == "llm":
        who += f", prompt {prompt.name}" if prompt else ", the built-in prompt"
    typer.echo(f"Replaying {n} messages from {file.name} with {who}.")
    extractions = []

    def make(store: NKGStore) -> Extractor:
        return _extractor(store, client, settings, template)

    try:
        for i, outcome in enumerate(replay(gold, make), 1):
            typer.echo(f"[{i}/{n}] {outcome.summary()}")
            if show and outcome.extraction is not None:
                typer.echo(outcome.extraction.model_dump_json(indent=2, exclude_defaults=True))
            extractions.append(outcome.extraction)
    except LLMError as e:
        raise _fail(str(e)) from e
    except KeyboardInterrupt:
        raise _fail("Stopped before the end; nothing was scored.") from None
    for line in score(gold, extractions).lines():
        typer.echo(line)
