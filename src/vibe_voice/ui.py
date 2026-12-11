"""Local web UI (Gradio) for generating speech and managing cloned voices.

The model is loaded once per process and reused across generations, so the
UI avoids the per-call model-load cost of the CLI.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

import gradio as gr
import numpy as np

from .config import ENV_PREFIX, MODEL_MULTILINGUAL, Settings
from .tts import (
    DEFAULT_CFG_WEIGHT,
    DEFAULT_EXAGGERATION,
    DEFAULT_TEMPERATURE,
    TTSService,
    is_out_of_memory,
    supports_expression_controls,
)
from .voices import (
    MAX_REFERENCE_SECONDS,
    MIN_REFERENCE_SECONDS,
    InvalidVoiceError,
    VoiceLibrary,
    VoiceNotFoundError,
)

logger = logging.getLogger(__name__)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 7860
BUILTIN_VOICE_LABEL = "(built-in default)"


def _language_choices() -> list[tuple[str, str]]:
    from chatterbox.mtl_tts import SUPPORTED_LANGUAGES

    return sorted((label, code) for code, label in SUPPORTED_LANGUAGES.items())


def _output_path(output_dir: Path, voice: str | None) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    suffix = f"-{voice}" if voice else ""
    return output_dir / f"{stamp}{suffix}.wav"


class VibeVoiceUI:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._library = VoiceLibrary(settings.voices_dir)
        self._service = TTSService(settings)

    # -- helpers -----------------------------------------------------------

    def _voice_choices(self) -> list[str]:
        return [BUILTIN_VOICE_LABEL] + [v.name for v in self._library.list()]

    def _voice_table(self) -> list[list[str]]:
        import soundfile as sf

        rows = []
        for voice in self._library.list():
            try:
                info = sf.info(str(voice.path))
                duration = f"{info.duration:.1f}s"
            except Exception:  # noqa: BLE001 - unreadable file is still worth listing
                duration = "?"
            rows.append([voice.name, duration, voice.path.name])
        return rows

    # -- event handlers ----------------------------------------------------

    def generate(
        self,
        text: str,
        voice_name: str,
        language: str,
        exaggeration: float,
        cfg_weight: float,
        temperature: float,
    ) -> tuple[str, str]:
        voice = None if voice_name in (None, "", BUILTIN_VOICE_LABEL) else self._library.get(voice_name)
        try:
            result = self._service.synthesize(
                text,
                voice_path=voice.path if voice else None,
                output_path=_output_path(self._settings.output_dir, voice.name if voice else None),
                language=language,
                exaggeration=exaggeration,
                cfg_weight=cfg_weight,
                temperature=temperature,
            )
        except (ValueError, FileNotFoundError, VoiceNotFoundError) as exc:
            raise gr.Error(str(exc)) from exc
        except (RuntimeError, MemoryError) as exc:
            if not is_out_of_memory(exc):
                raise
            raise gr.Error(
                "Ran out of memory on this device. Close other apps and try shorter text, "
                f"or lower {ENV_PREFIX}MAX_CHUNK_CHARS "
                f"(currently {self._settings.max_chunk_chars})."
            ) from exc

        status = (
            f"{result.duration_seconds:.1f}s of audio in {result.generation_seconds:.0f}s "
            f"on {self._service.device} → {result.output_path.name}"
        )
        return str(result.output_path), status

    def add_voice(self, name: str, audio: tuple[int, np.ndarray] | None, overwrite: bool):
        if audio is None:
            raise gr.Error("Record or upload a clip first.")
        sample_rate, samples = audio
        try:
            voice = self._library.add(name.strip(), sample_rate, samples, overwrite=overwrite)
        except InvalidVoiceError as exc:
            raise gr.Error(str(exc)) from exc
        return (
            f"Saved voice '{voice.name}'.",
            self._voice_table(),
            gr.update(choices=self._voice_choices(), value=voice.name),
            gr.update(choices=[v.name for v in self._library.list()], value=None),
        )

    def delete_voice(self, name: str | None):
        if not name:
            raise gr.Error("Select a voice to delete.")
        try:
            self._library.delete(name)
        except VoiceNotFoundError as exc:
            raise gr.Error(str(exc)) from exc
        return (
            f"Deleted voice '{name}'.",
            self._voice_table(),
            gr.update(choices=self._voice_choices(), value=BUILTIN_VOICE_LABEL),
            gr.update(choices=[v.name for v in self._library.list()], value=None),
        )

    # -- layout ------------------------------------------------------------

    def build(self) -> gr.Blocks:
        multilingual = self._settings.model == MODEL_MULTILINGUAL
        expressive = supports_expression_controls(self._settings.model)

        with gr.Blocks(title="Vibe-Voice") as app:
            gr.Markdown(
                f"# Vibe-Voice\nFree, offline text-to-speech with voice cloning · "
                f"model **{self._settings.model}** on **{self._service.device}**"
            )

            with gr.Tab("Generate"):
                with gr.Row():
                    with gr.Column(scale=2):
                        text = gr.Textbox(label="Text", lines=6, placeholder="Type or paste your script…")
                        with gr.Row():
                            voice_dd = gr.Dropdown(
                                label="Voice",
                                choices=self._voice_choices(),
                                value=BUILTIN_VOICE_LABEL,
                            )
                            language_dd = gr.Dropdown(
                                label="Language",
                                choices=_language_choices() if multilingual else [("English", "en")],
                                value=self._settings.language,
                                interactive=multilingual,
                            )
                        ignored = "" if expressive else " — ignored by this model"
                        with gr.Row():
                            exaggeration = gr.Slider(
                                0.0, 1.0, value=DEFAULT_EXAGGERATION, step=0.05,
                                label=f"Exaggeration (emotion){ignored}",
                                interactive=expressive,
                            )
                            cfg_weight = gr.Slider(
                                0.0, 1.0, value=DEFAULT_CFG_WEIGHT, step=0.05,
                                label=f"CFG weight (lower = slower pacing){ignored}",
                                interactive=expressive,
                            )
                        temperature = gr.Slider(
                            0.1, 1.2, value=DEFAULT_TEMPERATURE, step=0.05,
                            label="Temperature (higher = more variation)",
                        )
                        if not expressive:
                            gr.Markdown(
                                f"_The **{self._settings.model}** model ignores exaggeration and CFG "
                                "weight — verified by seeded A/B, output is bit-identical across "
                                "both. Temperature is the live control here; for emotion control, "
                                f"run with `{ENV_PREFIX}MODEL=multilingual`._"
                            )
                        generate_btn = gr.Button("Generate", variant="primary")
                    with gr.Column(scale=1):
                        audio_out = gr.Audio(label="Output", type="filepath", autoplay=True)
                        status = gr.Markdown()

                generate_btn.click(
                    self.generate,
                    inputs=[text, voice_dd, language_dd, exaggeration, cfg_weight, temperature],
                    outputs=[audio_out, status],
                )

            with gr.Tab("Voices"):
                gr.Markdown(
                    f"Record or upload **{MIN_REFERENCE_SECONDS:.0f}–{MAX_REFERENCE_SECONDS:.0f} seconds** "
                    "of clean, single-speaker speech (about 10 s is ideal). No music, no other voices."
                )
                with gr.Row():
                    with gr.Column():
                        new_name = gr.Textbox(label="Voice name", placeholder="e.g. jaspal")
                        new_audio = gr.Audio(
                            label="Reference clip",
                            sources=["microphone", "upload"],
                            type="numpy",
                        )
                        overwrite = gr.Checkbox(label="Overwrite if the name exists", value=False)
                        add_btn = gr.Button("Save voice", variant="primary")
                    with gr.Column():
                        voice_table = gr.Dataframe(
                            headers=["Name", "Duration", "File"],
                            value=self._voice_table(),
                            interactive=False,
                            label="Saved voices",
                        )
                        delete_dd = gr.Dropdown(
                            label="Delete voice",
                            choices=[v.name for v in self._library.list()],
                            value=None,
                        )
                        delete_btn = gr.Button("Delete", variant="stop")
                voice_status = gr.Markdown()

                add_btn.click(
                    self.add_voice,
                    inputs=[new_name, new_audio, overwrite],
                    outputs=[voice_status, voice_table, voice_dd, delete_dd],
                )
                delete_btn.click(
                    self.delete_voice,
                    inputs=[delete_dd],
                    outputs=[voice_status, voice_table, voice_dd, delete_dd],
                )

        return app


def launch(settings: Settings, *, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, share: bool = False) -> None:
    ui = VibeVoiceUI(settings)
    app = ui.build()
    logger.info("Starting UI at http://%s:%d", host, port)
    app.launch(server_name=host, server_port=port, share=share, inbrowser=True)
