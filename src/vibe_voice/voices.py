"""Voice library: maps a human-friendly voice name to a reference audio clip.

Reference clips live in ``voices_dir`` as ``<name>.wav`` (e.g. ``voices/priya.wav``).
Roughly 10 seconds of clean, single-speaker speech is enough for cloning.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    import numpy as np

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = (".wav", ".mp3", ".flac")
# Stored reference clips are normalised to mono at this rate (Chatterbox output rate).
REFERENCE_SAMPLE_RATE = 24_000
MIN_REFERENCE_SECONDS = 3.0
MAX_REFERENCE_SECONDS = 60.0
_VOICE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def is_valid_voice_name(name: str) -> bool:
    return bool(_VOICE_NAME_RE.match(name))


class VoiceNotFoundError(LookupError):
    """Raised when a requested voice has no reference clip."""


class InvalidVoiceError(ValueError):
    """Raised when a voice name or reference clip is unusable."""


@dataclass(frozen=True)
class Voice:
    name: str
    path: Path


class VoiceLibrary:
    def __init__(self, voices_dir: Path) -> None:
        self._dir = voices_dir

    @property
    def directory(self) -> Path:
        return self._dir

    def list(self) -> list[Voice]:
        if not self._dir.is_dir():
            logger.warning("Voices directory does not exist: %s", self._dir)
            return []
        voices = [
            Voice(name=p.stem, path=p)
            for p in sorted(self._dir.iterdir())
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        return voices

    def get(self, name: str) -> Voice:
        # Reject path traversal / odd characters before touching the filesystem.
        if not is_valid_voice_name(name):
            raise VoiceNotFoundError(f"Invalid voice name: {name!r}")
        for ext in SUPPORTED_EXTENSIONS:
            candidate = self._dir / f"{name}{ext}"
            if candidate.is_file():
                return Voice(name=name, path=candidate)
        available = ", ".join(v.name for v in self.list()) or "(none)"
        raise VoiceNotFoundError(f"Voice {name!r} not found in {self._dir}. Available: {available}")

    def add(self, name: str, sample_rate: int, samples: "np.ndarray", *, overwrite: bool = False) -> Voice:
        """Store a reference clip as ``<name>.wav`` (mono, 24 kHz)."""
        import numpy as np
        import soundfile as sf
        import torch
        import torchaudio

        if not is_valid_voice_name(name):
            raise InvalidVoiceError("Voice name may only contain letters, digits, '-' and '_'.")
        if np.issubdtype(samples.dtype, np.integer):
            samples = samples / np.iinfo(samples.dtype).max
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
        samples = samples.astype(np.float32)
        peak = float(np.abs(samples).max()) if samples.size else 0.0
        if peak > 1.0:
            samples = samples / peak

        duration = samples.shape[0] / sample_rate
        if duration < MIN_REFERENCE_SECONDS:
            raise InvalidVoiceError(f"Clip is {duration:.1f}s; need at least {MIN_REFERENCE_SECONDS:.0f}s.")
        if duration > MAX_REFERENCE_SECONDS:
            raise InvalidVoiceError(f"Clip is {duration:.1f}s; keep it under {MAX_REFERENCE_SECONDS:.0f}s.")
        if sample_rate != REFERENCE_SAMPLE_RATE:
            samples = torchaudio.functional.resample(
                torch.from_numpy(samples), sample_rate, REFERENCE_SAMPLE_RATE
            ).numpy()

        self._dir.mkdir(parents=True, exist_ok=True)
        target = self._dir / f"{name}.wav"
        if not overwrite and any((self._dir / f"{name}{ext}").exists() for ext in SUPPORTED_EXTENSIONS):
            raise InvalidVoiceError(f"Voice {name!r} already exists.")
        sf.write(target, samples, REFERENCE_SAMPLE_RATE, subtype="PCM_16")
        logger.info("Saved voice %r (%.1fs) to %s", name, duration, target)
        return Voice(name=name, path=target)

    def delete(self, name: str) -> None:
        voice = self.get(name)
        voice.path.unlink()
        logger.info("Deleted voice %r (%s)", name, voice.path)
