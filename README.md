# Vibe-Voice

Free, self-hosted text-to-speech with zero-shot **voice cloning**, built on
[Chatterbox](https://github.com/resemble-ai/chatterbox) (MIT). Runs offline on
Apple Silicon (MPS), NVIDIA (CUDA) or CPU. No API keys, no per-character billing.

## Requirements

- macOS on Apple Silicon (8 GB RAM is enough), Linux, or Windows
- [uv](https://docs.astral.sh/uv/) — installs Python 3.11 automatically

## Setup

```bash
uv sync
```

The first `speak` downloads model weights (~1–2 GB) into the Hugging Face cache.

## Web UI

```bash
uv run vibe-voice ui
```

Opens http://127.0.0.1:7860 in your browser (localhost only). **Generate** tab:
text → voice → language → play/download. **Voices** tab: record from the
microphone or upload a clip, name it, save; delete voices you no longer need.
The model stays loaded between generations.

## CLI

Add a voice: drop a clean, single-speaker clip of roughly **10 seconds** into
`voices/<name>.wav` (mp3/flac also work). No background music, no other
speakers.

```bash
uv run vibe-voice voices                                   # list voices
uv run vibe-voice speak "Hello world" --voice priya        # clone `voices/priya.wav`
uv run vibe-voice speak --text-file script.txt --voice priya --language hi
uv run vibe-voice speak "Hello" -o output/hello.wav        # built-in default voice
```

Tuning:

| Flag | Range | Effect |
|---|---|---|
| `--exaggeration` | 0–1 (default 0.5) | Emotional intensity. Ignored by `turbo` |
| `--cfg-weight` | 0–1 (default 0.5) | Lower = slower, more deliberate pacing. Ignored by `turbo` |
| `--language` | `en`, `hi`, `fr`, … | Multilingual model only |

## Configuration

Environment variables (all optional):

| Variable | Default | Values |
|---|---|---|
| `VIBE_VOICE_MODEL` | `multilingual` | `multilingual` (23 langs incl. Hindi), `turbo` (English, faster) |
| `VIBE_VOICE_DEVICE` | `auto` | `auto`, `mps`, `cuda`, `cpu` |
| `VIBE_VOICE_LANGUAGE` | `en` | Default language code |
| `VIBE_VOICE_MAX_CHUNK_CHARS` | `200` | Characters per generation pass. Lower it if generation runs out of memory; raise it for smoother prosody on a larger machine |
| `VIBE_VOICE_VOICES_DIR` | `./voices` | Reference clip directory |
| `VIBE_VOICE_OUTPUT_DIR` | `./output` | Generated audio directory |

## Layout

```
src/vibe_voice/
  config.py   settings from env
  voices.py   voice library (name -> reference clip)
  tts.py      TTSService: lazy model load, synthesis
  ui.py       Gradio web UI
  cli.py      command-line entry point
voices/       your reference clips (git-ignored)
output/       generated WAVs (git-ignored)
```

## Responsible use

Only clone voices you own or have explicit permission to use.
