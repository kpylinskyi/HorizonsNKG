# Horizons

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

> **Status:** early development. The design and the literature review are
> done; the code is being written. See the roadmap below.

## How it works

1. The person sends a message.
2. A local LLM extracts events, claims, perspectives and metaphors as JSON.
3. The extraction is written to the NKG (RDF 1.2, stored with pyoxigraph).
4. SPARQL queries select the relevant context from the graph.
5. The LLM answers with that context.
6. The LLM checks its answer against the person's framing.
7. The answer is shown and stored in the graph.

The model runs locally through an OpenAI-compatible API, so either
[Ollama](https://ollama.com) or the llama.cpp server can be used.

## Quick start

You need [uv](https://docs.astral.sh/uv/) and a local model server.

```bash
# 1. Start Ollama (open the app, or run `ollama serve`) and download the model
ollama pull qwen3:8b

# 2. Install Horizons and its dependencies (uv also fetches Python 3.12 if needed)
uv sync

# 3. Optional: copy the example settings and edit them
cp config.example.toml config.toml

# 4. Check that the model answers
uv run horizons ping
```

`horizons ping` lists the models on the server, asks the model for a one-word
reply and reports how long it took. `horizons config` shows which settings are
in use. To use the llama.cpp server instead of Ollama, start `llama-server`
with your model and set `base_url = "http://localhost:8080/v1"` in
`config.toml`.

To run the checks that CI runs:

```bash
uv run ruff format --check && uv run ruff check && uv run pytest
```

## Repository layout

The project uses the standard Python `src` layout. Everything the installed
program needs lives in `src/horizons_nkg/`; files used only during development
(tests, evaluation, documentation) stay at the top level.

```text
horizons-nkg/
├── README.md                  # what it is, a demo GIF, quick start, citation
├── LICENSE                    # MIT
├── CITATION.cff               # how to cite the project
├── pyproject.toml             # package metadata (PyPI name horizons-nkg); uv, ruff and pytest settings
├── uv.lock                    # pinned dependency versions
├── config.example.toml        # server URL, model, store path (copy to config.toml, which stays local)
├── .github/
│   └── workflows/ci.yml       # ruff and pytest on every push
├── docs/
│   └── report/                # LaTeX sources and PDF of the report
├── src/
│   └── horizons_nkg/          # installed package: `import horizons_nkg`
│       ├── __init__.py
│       ├── __main__.py        # `python -m horizons_nkg`
│       ├── llm.py             # OpenAI-compatible client (Ollama / llama.cpp)
│       ├── schemas.py         # Pydantic models for extraction and checks
│       ├── extract.py         # turn -> TurnExtraction
│       ├── graph.py           # write RDF 1.2 to pyoxigraph, versions, checks
│       ├── context.py         # SPARQL templates -> context block
│       ├── loop.py            # one turn of the Human-LLM-NKG loop
│       ├── cli.py             # `horizons chat`, `horizons eval`, `horizons export`
│       ├── domain/            # Wikidata stand-in, SNOMED CT adapter (local only)
│       ├── ontology/
│       │   └── nkg.ttl        # the nkg: vocabulary v0.1, documented
│       ├── queries/           # SPARQL query templates (.rq)
│       └── prompts/           # prompt templates as plain text files
├── tests/                     # pytest; mirrors the modules in src/horizons_nkg/
│   └── fixtures/              # small TriG graphs and recorded LLM replies
└── eval/
    ├── personas/              # scripted conversations
    ├── gold/                  # hand-annotated expected graphs (TriG)
    └── run_eval.py
```

Most of this is planned and will appear milestone by milestone (see the roadmap below).

The package is installed as `horizons-nkg`, imported as `horizons_nkg` and run as `horizons`.

## Report

The report compares Semantic Web models for narratives (SEM, DOLCE/DUL,
CIDOC-CRM, FARO, the Narrative Ontology, polyvocal and perspective models)
and proposes the design that Horizons implements:
[`docs/report/ExploringNKG_Kyrylo_Pylinskyi_Report.pdf`](docs/report/ExploringNKG_Kyrylo_Pylinskyi_Report.pdf).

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
