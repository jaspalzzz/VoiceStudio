"""Runtime configuration.

All tunables come from environment variables (prefix ``VIBE_VOICE_``) with
sensible defaults, so nothing is hardcoded in the service or CLI layers.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ENV_PREFIX = "VIBE_VOICE_"

# Chatterbox model families. "multilingual" covers 23 languages incl. Hindi;
# "turbo" is English-only but smaller and faster.
MODEL_MULTILINGUAL = "multilingual"
MODEL_TURBO = "turbo"
SUPPORTED_MODELS = (MODEL_MULTILINGUAL, MODEL_TURBO)

DEVICE_AUTO = "auto"
SUPPORTED_DEVICES = (DEVICE_AUTO, "mps", "cuda", "cpu")

DEFAULT_LANGUAGE = "en"

# Upper bound on the characters handed to the model in one pass. Memory in the
# s3gen flow decoder grows with the square of a chunk's length, so this is the
# main lever on peak accelerator memory. See chunking.DEFAULT_MAX_CHARS.
DEFAULT_MAX_CHUNK_CHARS = 200
DEFAULT_VOICES_DIR = "voices"
DEFAULT_OUTPUT_DIR = "output"


def _env(name: str, default: str) -> str:
    return os.environ.get(f"{ENV_PREFIX}{name}", default)


def _env_int(name: str, default: int) -> int:
    """Read an integer setting, failing at startup rather than mid-generation."""
    raw = _env(name, str(default))
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{ENV_PREFIX}{name} must be an integer, got {raw!r}") from exc


def _project_root() -> Path:
    # src/vibe_voice/config.py -> project root is three levels up.
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    """Immutable settings snapshot, resolved once at startup."""

    model: str = field(default_factory=lambda: _env("MODEL", MODEL_MULTILINGUAL))
    device: str = field(default_factory=lambda: _env("DEVICE", DEVICE_AUTO))
    language: str = field(default_factory=lambda: _env("LANGUAGE", DEFAULT_LANGUAGE))
    max_chunk_chars: int = field(
        default_factory=lambda: _env_int("MAX_CHUNK_CHARS", DEFAULT_MAX_CHUNK_CHARS)
    )
    voices_dir: Path = field(
        default_factory=lambda: Path(_env("VOICES_DIR", str(_project_root() / DEFAULT_VOICES_DIR)))
    )
    output_dir: Path = field(
        default_factory=lambda: Path(_env("OUTPUT_DIR", str(_project_root() / DEFAULT_OUTPUT_DIR)))
    )

    def __post_init__(self) -> None:
        if self.model not in SUPPORTED_MODELS:
            raise ValueError(f"Unsupported model {self.model!r}; expected one of {SUPPORTED_MODELS}")
        if self.device not in SUPPORTED_DEVICES:
            raise ValueError(f"Unsupported device {self.device!r}; expected one of {SUPPORTED_DEVICES}")
        if self.max_chunk_chars <= 0:
            raise ValueError(f"max_chunk_chars must be positive, got {self.max_chunk_chars}")


def load_settings() -> Settings:
    """Build and validate settings from the environment."""
    return Settings()
