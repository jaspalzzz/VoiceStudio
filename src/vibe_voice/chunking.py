"""Split long text into generation-sized chunks.

Chatterbox is autoregressive with a bounded step budget: past roughly 20-25
seconds of audio it stops emitting EOS reliably and degenerates into token
repetition (audible as garbled noise at the end of a take). Generating one
chunk at a time and concatenating keeps every pass well inside that budget.
"""

from __future__ import annotations

import re

# Chosen so a chunk stays near ~14s of speech at a normal speaking rate:
# comfortably inside the model's reliable range, and short enough that the
# s3gen flow decoder's attention matrix - quadratic in chunk length - fits in
# the accelerator memory of an 8 GB unified-memory machine.
DEFAULT_MAX_CHARS = 200

# Floor for the out-of-memory retry in the TTS service. Below this a chunk is
# only a few words, where further splitting costs more prosody than it saves
# memory, so an OOM at this size is a genuine failure rather than a big take.
MIN_MAX_CHARS = 80

# Sentence end: ., !, ?, Devanagari danda, or an ellipsis, plus closing quotes.
_SENTENCE_END = re.compile(r'(?<=[.!?।])["\')\]]*\s+')
_WHITESPACE = re.compile(r"\s+")


def _split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE_END.split(text) if p.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def _split_long_sentence(sentence: str, max_chars: int) -> list[str]:
    """Break a single over-long sentence on commas, then on word boundaries."""
    pieces: list[str] = []
    for clause in re.split(r"(?<=[,;:—])\s+", sentence):
        clause = clause.strip()
        if not clause:
            continue
        if len(clause) <= max_chars:
            pieces.append(clause)
            continue
        words, current = clause.split(), ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if len(candidate) > max_chars and current:
                pieces.append(current)
                current = word
            else:
                current = candidate
        if current:
            pieces.append(current)
    return pieces


def chunk_text(text: str, max_chars: int = DEFAULT_MAX_CHARS) -> list[str]:
    """Group ``text`` into chunks of at most ``max_chars``, preferring sentence breaks."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")

    text = _WHITESPACE.sub(" ", text).strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    current = ""
    for sentence in _split_sentences(text):
        for piece in (
            [sentence] if len(sentence) <= max_chars else _split_long_sentence(sentence, max_chars)
        ):
            candidate = f"{current} {piece}".strip()
            if len(candidate) > max_chars and current:
                chunks.append(current)
                current = piece
            else:
                current = candidate
    if current:
        chunks.append(current)
    return chunks
