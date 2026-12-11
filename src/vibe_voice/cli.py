"""Command-line interface.

    vibe-voice voices                      # list cloned voices
    vibe-voice speak "Hello" --voice priya # synthesize with a cloned voice
    vibe-voice speak --text-file s.txt     # read text from a file
    vibe-voice ui                          # local web UI
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from .config import load_settings
from .tts import DEFAULT_CFG_WEIGHT, DEFAULT_EXAGGERATION, DEFAULT_TEMPERATURE, TTSService
from .voices import VoiceLibrary, VoiceNotFoundError

logger = logging.getLogger("vibe_voice")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vibe-voice", description="Free TTS with voice cloning.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("voices", help="List available cloned voices.")

    speak = sub.add_parser("speak", help="Synthesize speech.")
    text_src = speak.add_mutually_exclusive_group(required=True)
    text_src.add_argument("text", nargs="?", help="Text to speak.")
    text_src.add_argument("--text-file", type=Path, help="Read text from a UTF-8 file.")
    speak.add_argument("--voice", help="Voice name from the voices directory (omit for the built-in default voice).")
    speak.add_argument("--language", help="Language code, e.g. en, hi (multilingual model only).")
    speak.add_argument("-o", "--output", type=Path, help="Output WAV path (default: output/<timestamp>.wav).")
    speak.add_argument("--exaggeration", type=float, default=DEFAULT_EXAGGERATION, help="Emotion intensity 0-1.")
    speak.add_argument("--cfg-weight", type=float, default=DEFAULT_CFG_WEIGHT, help="Pacing/guidance 0-1.")
    speak.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help="Sampling variation; higher is more expressive but less stable.",
    )

    ui = sub.add_parser("ui", help="Start the local web UI.")
    ui.add_argument("--host", default=None, help="Bind address (default: localhost only).")
    ui.add_argument("--port", type=int, default=None, help="Port (default: 7860).")
    ui.add_argument("--share", action="store_true", help="Create a temporary public Gradio link.")
    return parser


def _default_output_path(output_dir: Path, voice: str | None) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    suffix = f"-{voice}" if voice else ""
    return output_dir / f"{stamp}{suffix}.wav"


def _read_text(args: argparse.Namespace) -> str:
    if args.text_file is not None:
        return args.text_file.read_text(encoding="utf-8")
    return args.text


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    try:
        settings = load_settings()
        library = VoiceLibrary(settings.voices_dir)

        if args.command == "voices":
            voices = library.list()
            if not voices:
                print(f"No voices found. Add a ~10s clean WAV to {library.directory}/<name>.wav")
                return 0
            for voice in voices:
                print(f"{voice.name}\t{voice.path}")
            return 0

        if args.command == "speak":
            voice = library.get(args.voice) if args.voice else None
            service = TTSService(settings)
            result = service.synthesize(
                _read_text(args),
                voice_path=voice.path if voice else None,
                output_path=args.output or _default_output_path(settings.output_dir, args.voice),
                language=args.language,
                exaggeration=args.exaggeration,
                cfg_weight=args.cfg_weight,
                temperature=args.temperature,
            )
            print(result.output_path)
            return 0

        if args.command == "ui":
            from .ui import DEFAULT_HOST, DEFAULT_PORT, launch

            launch(settings, host=args.host or DEFAULT_HOST, port=args.port or DEFAULT_PORT, share=args.share)
            return 0

        return 2
    except (VoiceNotFoundError, FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
