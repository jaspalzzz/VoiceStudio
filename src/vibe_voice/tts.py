"""TTS service wrapping Chatterbox.

The model is loaded lazily on first use and cached for the lifetime of the
service, so a long-running process (CLI batch, future API server) pays the
load cost once.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torchaudio

from .chunking import MIN_MAX_CHARS, chunk_text
from .config import DEVICE_AUTO, MODEL_MULTILINGUAL, MODEL_TURBO, Settings

logger = logging.getLogger(__name__)

# Generation knobs exposed by Chatterbox; defaults match upstream recommendations.
DEFAULT_EXAGGERATION = 0.5
DEFAULT_CFG_WEIGHT = 0.5
DEFAULT_TEMPERATURE = 0.8

# Silence inserted between chunks so stitched speech breathes at the seams.
CHUNK_GAP_SECONDS = 0.25

# Accelerator exhaustion surfaces as a plain RuntimeError whose text differs by
# backend, so it is identified by message rather than by exception type.
_OOM_MARKERS = ("out of memory", "can't allocate", "cannot allocate")


# Distinguishes "no voice applied yet" from "the built-in voice is applied",
# which is itself represented by a key of None.
_UNSET = object()


def supports_expression_controls(model: str) -> bool:
    """Whether ``exaggeration`` and ``cfg_weight`` affect this model.

    Turbo ignores both, so they are withheld there rather than silently doing
    nothing. This is measured, not inferred from the warning Turbo logs:

    * ``tts_turbo.py`` sets ``hp.emotion_adv = False`` when it builds the Turbo
      hyperparameters, overriding the ``T3Config`` default. The cond encoder
      therefore never builds ``emotion_adv_fc``, and the conditioning embedding
      is bit-identical across exaggeration values.
    * ``T3.inference_turbo`` has no ``cfg_weight`` parameter at all and calls
      ``prepare_input_embeds`` with a hardcoded ``cfg_weight=0.0``.

    A seeded A/B over identical conditioning - with a negative control (same
    inputs twice) and a positive control (temperature 0.8 vs 0.3) - produced
    bit-identical waveforms for exaggeration 0.5 vs 0.9 and for cfg_weight
    0.0 vs 1.0. ``temperature`` is honoured by every model and always passed.
    """
    return model == MODEL_MULTILINGUAL


def is_out_of_memory(error: BaseException) -> bool:
    message = str(error).lower()
    return any(marker in message for marker in _OOM_MARKERS)


def release_device_cache(device: str) -> None:
    """Return cached accelerator memory to the OS.

    Without this, per-chunk allocations accumulate across a multi-chunk run.
    On memory-constrained machines that pushes the process into swap, where
    throughput collapses by orders of magnitude.
    """
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def resolve_device(requested: str) -> str:
    """Pick the best available accelerator when ``auto`` is requested."""
    if requested != DEVICE_AUTO:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass(frozen=True)
class GenerationResult:
    output_path: Path
    duration_seconds: float
    generation_seconds: float
    sample_rate: int
    chunks: int = 1


class TTSService:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._device = resolve_device(settings.device)
        self._model: Any | None = None
        self._builtin_conds: Any | None = None
        self._voice_key: Any = _UNSET

    @property
    def device(self) -> str:
        return self._device

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model

        started = time.perf_counter()
        logger.info("Loading Chatterbox %s on %s ...", self._settings.model, self._device)

        if self._settings.model == MODEL_MULTILINGUAL:
            from chatterbox.mtl_tts import ChatterboxMultilingualTTS

            self._model = ChatterboxMultilingualTTS.from_pretrained(device=self._device)
        elif self._settings.model == MODEL_TURBO:
            from chatterbox.tts_turbo import ChatterboxTurboTTS

            self._model = ChatterboxTurboTTS.from_pretrained(device=self._device)
        else:  # pragma: no cover - guarded by Settings validation
            raise ValueError(f"Unknown model {self._settings.model!r}")

        # prepare_conditionals() overwrites the model's conditioning in place,
        # so snapshot the shipped default before any voice replaces it.
        self._builtin_conds = getattr(self._model, "conds", None)

        logger.info("Model loaded in %.1fs", time.perf_counter() - started)
        return self._model

    def _apply_voice(self, model: Any, voice_path: Path | None, exaggeration: float) -> None:
        """Condition the model on a voice, reusing the embedding where possible.

        Chatterbox re-embeds the reference clip on every ``generate`` call it is
        handed an ``audio_prompt_path`` - several seconds of work for a clip of
        any length. Doing it once per voice instead of once per chunk takes that
        cost out of every chunk after the first.

        This also keeps the built-in voice usable. ``prepare_conditionals``
        replaces the model's conditioning in place, so without restoring the
        snapshot taken at load time, selecting the built-in voice after a cloned
        one would silently keep speaking in the clone.
        """
        key = None if voice_path is None else (voice_path, exaggeration)
        if key == self._voice_key:
            return

        if voice_path is None:
            if self._builtin_conds is None:
                raise ValueError(
                    f"The {self._settings.model} model ships no built-in voice; "
                    "select a cloned voice instead."
                )
            model.conds = self._builtin_conds
        else:
            started = time.perf_counter()
            model.prepare_conditionals(str(voice_path), exaggeration=exaggeration)
            logger.info(
                "Embedded reference voice %s in %.1fs",
                voice_path.name,
                time.perf_counter() - started,
            )
        # Only recorded on success, so a failed embedding is retried next time.
        self._voice_key = key

    def _generate_chunk(self, model: Any, chunk: str, kwargs: dict[str, Any]) -> torch.Tensor:
        """Generate one chunk, halving and retrying if the accelerator runs out.

        The s3gen flow decoder holds an attention matrix quadratic in chunk
        length, so a chunk that will not fit usually succeeds at half the size.
        Recovering here keeps a long take from being lost to a single
        over-large sentence; the alternative is discarding the whole request.
        """
        # Start each pass from a clean allocator so the previous chunk's
        # cached blocks are not counted against this one's headroom.
        release_device_cache(self._device)
        try:
            return model.generate(chunk, **kwargs).cpu()
        except (RuntimeError, MemoryError) as error:
            if not is_out_of_memory(error) or len(chunk) <= MIN_MAX_CHARS:
                raise
            release_device_cache(self._device)
            halves = chunk_text(chunk, max(MIN_MAX_CHARS, len(chunk) // 2))
            if len(halves) < 2:
                raise
            logger.warning(
                "Out of memory on a %d-char chunk; retrying it as %d smaller parts",
                len(chunk),
                len(halves),
            )
            return torch.cat([self._generate_chunk(model, half, kwargs) for half in halves], dim=-1)

    def synthesize(
        self,
        text: str,
        *,
        voice_path: Path | None,
        output_path: Path,
        language: str | None = None,
        exaggeration: float = DEFAULT_EXAGGERATION,
        cfg_weight: float = DEFAULT_CFG_WEIGHT,
        temperature: float = DEFAULT_TEMPERATURE,
        max_chunk_chars: int | None = None,
    ) -> GenerationResult:
        text = text.strip()
        if not text:
            raise ValueError("Text to synthesize is empty")
        if voice_path is not None and not voice_path.is_file():
            raise FileNotFoundError(f"Reference voice clip not found: {voice_path}")

        model = self._load_model()
        # Conditioning is applied once here rather than per chunk via
        # audio_prompt_path, which would re-embed the clip on every pass.
        self._apply_voice(model, voice_path, exaggeration)

        kwargs: dict[str, Any] = {"temperature": temperature}
        if supports_expression_controls(self._settings.model):
            # Passing exaggeration here as well as to _apply_voice is what lets
            # this model honour a change against an existing conditioning -
            # including the built-in voice, which is never re-embedded.
            kwargs["exaggeration"] = exaggeration
            kwargs["cfg_weight"] = cfg_weight
        if self._settings.model == MODEL_MULTILINGUAL:
            kwargs["language_id"] = language or self._settings.language

        chunks = chunk_text(text, max_chunk_chars or self._settings.max_chunk_chars)
        logger.info(
            "Synthesizing %d chars in %d chunk(s) (voice=%s)",
            len(text),
            len(chunks),
            voice_path.name if voice_path else "default",
        )

        started = time.perf_counter()
        gap = torch.zeros(1, int(CHUNK_GAP_SECONDS * model.sr))
        segments: list[torch.Tensor] = []
        for index, chunk in enumerate(chunks, start=1):
            if len(chunks) > 1:
                logger.info("  chunk %d/%d (%d chars)", index, len(chunks), len(chunk))
            wav = self._generate_chunk(model, chunk, kwargs)
            if segments:
                segments.append(gap)
            segments.append(wav)
        audio = torch.cat(segments, dim=-1)
        generation_seconds = time.perf_counter() - started

        output_path.parent.mkdir(parents=True, exist_ok=True)
        torchaudio.save(str(output_path), audio, model.sr)

        release_device_cache(self._device)

        duration = audio.shape[-1] / model.sr
        logger.info(
            "Wrote %s (%.1fs audio in %.1fs, %.2fx realtime)",
            output_path,
            duration,
            generation_seconds,
            duration / generation_seconds if generation_seconds else 0.0,
        )
        return GenerationResult(
            output_path=output_path,
            duration_seconds=duration,
            generation_seconds=generation_seconds,
            sample_rate=model.sr,
            chunks=len(chunks),
        )
