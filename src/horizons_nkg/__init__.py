"""Horizons: a Human-LLM-NKG system."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("horizons-nkg")
except PackageNotFoundError:  # running from a source tree without installing
    __version__ = "0.0.0"
