"""Settings from a TOML file, with environment overrides.

The file is ``--config``, else ``$HORIZONS_CONFIG``, else ``./config.toml``;
without one, the defaults below apply. ``ENV_OVERRIDES`` lists the variables
that override single values. A relative store path is resolved against the file.
"""

from __future__ import annotations

import os
import re
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

DEFAULT_CONFIG_FILE = Path("config.toml")
CONFIG_ENV_VAR = "HORIZONS_CONFIG"
ENV_OVERRIDES: dict[str, tuple[str, str]] = {
    "HORIZONS_BASE_URL": ("llm", "base_url"),
    "HORIZONS_MODEL": ("llm", "model"),
    "HORIZONS_API_KEY": ("llm", "api_key"),
    "HORIZONS_GRAPH": ("store", "graph"),
}
ID_PATTERN = r"^[a-z0-9][a-z0-9-]*$"
"""Graph names and speaker ids: lowercase letters, digits and hyphens."""
ASSISTANT = "assistant"
"""Speaker id reserved for the model."""
ASSISTANT_NAME = "Horizons"


class ConfigError(Exception):
    """The configuration file is missing, unreadable or invalid."""


class LLMSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str = "http://localhost:11434/v1"
    model: str = "qwen3:8b"
    api_key: str = "local"
    timeout: float = Field(default=120.0, gt=0)
    max_retries: int = Field(default=0, ge=0)


class StoreSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: Path = Path("data/graph")
    """Folder that holds all graphs, one subfolder each."""
    graph: str = Field(default="default", pattern=ID_PATTERN)

    def graph_path(self, name: str | None = None) -> Path:
        """Folder of graph ``name``, or of the configured graph."""
        name = name or self.graph
        if not re.fullmatch(ID_PATTERN, name):
            raise ConfigError(
                f"Invalid graph name {name!r}: use lowercase letters, digits and hyphens."
            )
        return self.path / name


class ChatSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    speaker: str = Field(default="user", pattern=ID_PATTERN)
    """Short id of the person typing, e.g. "kyrylo"."""
    speaker_name: str | None = None
    """Display name; if unset, an existing name is kept, else the id is used."""
    history: int = Field(default=20, ge=1)
    """How many earlier messages the model sees."""

    @field_validator("speaker")
    @classmethod
    def _not_the_assistant(cls, speaker: str) -> str:
        if speaker == ASSISTANT:
            raise ValueError(f'"{ASSISTANT}" is reserved for the model; choose another id')
        return speaker


class ExtractSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    """Extract each chat message before answering."""
    method: Literal["llm", "rules", "hybrid"] = "llm"
    """The model, spaCy's parser and rules, or both (rules and hybrid need the ``rules`` extra)."""
    claims: Literal["rules", "confirmed", "both"] = "rules"
    """Hybrid: the rules' claims, the model's claims with a linking word, or both."""
    spacy_model: str = "en_core_web_trf"
    """The spaCy model the rules use."""
    spelling: bool = False
    """Let the model fix typos before the rules parse; only small changes inside words stay."""
    retries: int = Field(default=2, ge=0)
    """How often to ask again when the model's JSON is unusable."""
    think: bool = False
    """Let reasoning models think first; off, because thinking can stall JSON output."""
    max_tokens: int = Field(default=2048, ge=256)
    """Upper limit on the reply, so a runaway generation stops."""


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    llm: LLMSettings = Field(default_factory=LLMSettings)
    store: StoreSettings = Field(default_factory=StoreSettings)
    chat: ChatSettings = Field(default_factory=ChatSettings)
    extract: ExtractSettings = Field(default_factory=ExtractSettings)
    source: Path | None = Field(default=None, exclude=True)
    """File the settings came from; None for defaults."""


def find_config_file(
    explicit: Path | None = None, environ: Mapping[str, str] | None = None
) -> Path | None:
    """Return the config file to use, or None if there is none."""
    environ = os.environ if environ is None else environ
    for candidate, origin in (
        (explicit, "--config"),
        (Path(environ[CONFIG_ENV_VAR]) if environ.get(CONFIG_ENV_VAR) else None, CONFIG_ENV_VAR),
    ):
        if candidate is not None:
            if not candidate.is_file():
                raise ConfigError(f"Config file from {origin} not found: {candidate}")
            return candidate
    return DEFAULT_CONFIG_FILE if DEFAULT_CONFIG_FILE.is_file() else None


def load_settings(path: Path | None = None, environ: Mapping[str, str] | None = None) -> Settings:
    """Read the settings from the config file and the environment."""
    environ = os.environ if environ is None else environ
    source = find_config_file(path, environ)

    data: dict[str, Any] = {}
    if source is not None:
        try:
            with source.open("rb") as f:
                data = tomllib.load(f)
        except tomllib.TOMLDecodeError as e:
            raise ConfigError(f"{source} is not valid TOML: {e}") from e

    for var, (section, key) in ENV_OVERRIDES.items():
        if environ.get(var):
            data.setdefault(section, {})[key] = environ[var]

    try:
        settings = Settings.model_validate(data)
    except ValidationError as e:
        where = source or "the environment"
        raise ConfigError(f"Invalid settings in {where}:\n{e}") from e
    settings.source = source
    settings.store.path = settings.store.path.expanduser()
    if source is not None and not settings.store.path.is_absolute():
        settings.store.path = source.resolve().parent / settings.store.path
    return settings
