# Horizons

[![CI](https://github.com/kpylinskyi/HorizonsNKG/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/kpylinskyi/HorizonsNKG/actions/workflows/ci.yml)

Horizons is a research prototype of a **Human–LLM–NKG** interaction system.
A person talks to a local language model, and a **Narrative Knowledge Graph
(NKG)** keeps track of whose story is being told: who said what, from which
perspective, through which metaphor, and how the story has changed. Before
each answer the model receives this context, and afterwards the answer is
written back to the graph.

The name refers to Gadamer's "fusion of horizons". The graph does not
understand anything itself; it records the space where the person's
perspective and the model's meet, without merging them and without keeping
them apart.

> **Status:** early development (see the roadmap).

## How it works

1. The person sends a message.
2. A local LLM extracts events, claims, perspectives and metaphors as JSON.
3. The extraction is written to the NKG (RDF 1.2, stored with pyoxigraph).
4. SPARQL queries select the relevant context from the graph.
5. The LLM answers with that context.
6. The LLM checks its answer against the person's framing.
7. The answer is shown and stored in the graph.

The model runs locally via [Ollama](https://ollama.com) or llama.cpp's `llama-server`.

## Quick start

You need [uv](https://docs.astral.sh/uv/) and a local model server.

```bash
ollama pull qwen3:8b                  # with Ollama running
uv sync                               # install dependencies
cp config.example.toml config.toml    # optional: edit settings
uv run horizons ping                  # check that the model answers
uv run horizons chat --graph my-chat  # talk; messages and their claims are stored
uv run horizons extract -g my-chat    # extract older messages; prints the success rate
uv run horizons eval eval/gold/thesis-sleep.json  # score extraction against a gold chat
```

Extraction without the LLM, by spaCy's parser and rules, is optional. It needs PyTorch
and a transformer model (about 2 GB):

```sh
uv sync --extra rules
uv run horizons eval eval/gold/thesis-sleep.json --method rules
```

`horizons config` shows the settings. `horizons graph list|stats|check|load|export`
work on one graph, chosen with `--graph NAME` (default: `default`). For llama.cpp,
set `base_url = "http://localhost:8080/v1"`.

Checks run by CI:

```bash
uv run ruff format --check && uv run ruff check && uv run pytest
```

## Repository layout

Standard `src` layout: the installed package is `src/horizons_nkg/`; development
files stay at the top level. Most of it is planned (see the roadmap).

```text
HorizonsNKG/
├── README.md
├── LICENSE                    # MIT
├── CITATION.cff               # how to cite the project
├── pyproject.toml             # metadata; uv, ruff, pytest settings
├── uv.lock                    # pinned dependency versions
├── config.example.toml        # settings template
├── .github/
│   └── workflows/ci.yml       # lint and tests
├── docs/
│   └── report/                # LaTeX sources and PDF of the report
├── src/
│   └── horizons_nkg/          # the package
│       ├── __init__.py
│       ├── __main__.py        # `python -m horizons_nkg`
│       ├── config.py          # settings
│       ├── llm.py             # model client
│       ├── schemas.py         # Pydantic models for extraction and checks
│       ├── extract.py         # turn -> TurnExtraction
│       ├── rules.py           # turn -> TurnExtraction by parser and rules, no LLM
│       ├── evaluate.py        # score extraction against gold answers
│       ├── graph.py           # write RDF 1.2 to pyoxigraph, versions, checks
│       ├── context.py         # SPARQL templates -> context block
│       ├── loop.py            # one turn of the Human-LLM-NKG loop
│       ├── cli.py             # `horizons` commands
│       ├── domain/            # Wikidata stand-in, SNOMED CT adapter (local only)
│       ├── ontology/
│       │   └── nkg.ttl        # the nkg: vocabulary
│       ├── queries/           # SPARQL query templates (.rq)
│       └── prompts/           # prompt templates
├── tests/
│   └── fixtures/              # small TriG graphs and recorded LLM replies
└── eval/
    ├── personas/              # scripted conversations
    └── gold/                  # hand-annotated chats: what extraction should find
```

Installed as `horizons-nkg`, imported as `horizons_nkg`, run as `horizons`.

## Report

[The report](docs/report/pylinskyi-2026-narratives-in-knowledge-graphs.pdf) compares
Semantic Web models for narratives and proposes the design Horizons implements.
Build it with `latexmk -pdf main.tex` in `docs/report/latex/`.

## Roadmap

| Milestone | Content |
| --- | --- |
| M0 | Project setup, local model running |
| M1 | NKG core: vocabulary, store, tests on a small synthetic graph |
| M2 | Chat loop with stored answers |
| M3 | Extraction with JSON schemas |
| M4 | Context selection, first release v0.1.0 |
| M5 | Metaphorical frames, versions, answer check |
| M6 | Evaluation against an LLM without the NKG |
| M7 | Documentation and demo |

## Background

The NKG idea comes from Lippolis and Do Valle Miranda, *From Fact to
Feeling: Narrative Knowledge Graphs for Human–AI Interaction* (SEMANTiCS
2026).

## License

Code: MIT (see [LICENSE](LICENSE)).
