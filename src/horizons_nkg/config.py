"""Settings, read from a TOML file with a few environment overrides.

Where the file comes from, first match wins:

1. the path given on the command line (``--config``),
2. the path in the ``HORIZONS_CONFIG`` environment variable,
3. ``config.toml`` in the current directory.

With no file, the defaults below are used (Ollama on its standard port).
A relative ``[store] path`` is taken relative to the config file, so the
graph is the same whichever folder you run ``horizons`` from; with no file,
it is relative to the current folder.
``HORIZONS_BASE_URL``, ``HORIZONS_MODEL`` and ``HORIZONS_API_KEY`` override
the matching ``[llm]`` values, which is handy for trying another model once.
"""

from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

DEFAULT_CONFIG_FILE = Path("config.toml")
CONFIG_ENV_VAR = "HORIZONS_CONFIG"
ENV_OVERRIDES: dict[str, tuple[str, str]] = {
    "HORIZONS_BASE_URL": ("llm", "base_url"),
    "HORIZONS_MODEL": ("llm", "model"),
    "HORIZONS_API_KEY": ("llm", "api_key"),
}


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


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    llm: LLMSettings = Field(default_factory=LLMSettings)
    store: StoreSettings = Field(default_factory=StoreSettings)
    source: Path | None = Field(default=None, exclude=True)
    """The file the settings were read from, or None for the defaults."""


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
