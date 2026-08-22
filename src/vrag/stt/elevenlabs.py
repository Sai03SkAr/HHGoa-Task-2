"""ElevenLabs Scribe speech-to-text.

Current default provider (docs/DECISIONS.md D-007): published realtime latency of
~150ms p50 / 250ms p95 / 400ms p99, and measured network RTT from this machine is
equal to Sarvam's, so the earlier "India hosting wins" argument does not hold.

This implements the batch REST endpoint, which is what the benchmark and the
request/response API path use. Realtime WebSocket streaming is the frontend's
path and is documented in docs/STT.md.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
import uuid

from vrag.contracts import Transcript

STT_URL = "https://api.elevenlabs.io/v1/speech-to-text"
DEFAULT_MODEL = "scribe_v1"

# Filename extension per container. The multipart filename was hardcoded to
# "audio.wav" while the browser sends WebM/Opus, so an upload arrived claiming to
# be a WAV and disagreeing with its own bytes. Providers that route on the
# filename or the declared type will reject or mis-decode that.
_MIME_EXT = {
    "audio/wav": "wav", "audio/x-wav": "wav", "audio/wave": "wav",
    "audio/webm": "webm", "video/webm": "webm",
    "audio/ogg": "ogg", "audio/opus": "opus",
    "audio/mpeg": "mp3", "audio/mp3": "mp3",
    "audio/mp4": "mp4", "audio/x-m4a": "m4a", "audio/aac": "aac",
    "audio/flac": "flac", "audio/x-flac": "flac",
}


def _filename_for(mime: str) -> str:
    """'audio/webm;codecs=opus' -> 'audio.webm'. Unknown types keep .bin so the
    provider sniffs the bytes rather than trusting a wrong extension."""
    base = (mime or "").split(";")[0].strip().lower()
    return f"audio.{_MIME_EXT.get(base, 'bin')}"


def _multipart(fields: dict[str, str], file_field: str, filename: str, data: bytes, mime: str):
    boundary = f"----vrag{uuid.uuid4().hex}"
    body = bytearray()
    for k, v in fields.items():
        body += f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
    body += (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"{file_field}\"; "
        f"filename=\"{filename}\"\r\nContent-Type: {mime}\r\n\r\n"
    ).encode()
    body += data + f"\r\n--{boundary}--\r\n".encode()
    return bytes(body), f"multipart/form-data; boundary={boundary}"


class ElevenLabsSTT:
    name = "elevenlabs"

    def __init__(self, api_key: str | None = None, model: str | None = None, timeout_s: float = 15.0):
        self.api_key = api_key or os.getenv("ELEVENLABS_API_KEY", "")
        self.model = model or os.getenv("ELEVENLABS_STT_MODEL", DEFAULT_MODEL)
        self.timeout_s = timeout_s

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def transcribe(self, audio_bytes: bytes, language: str = "en-IN", mime: str = "audio/wav") -> Transcript:
        if not self.available:
            raise RuntimeError("ELEVENLABS_API_KEY not set")
        fields = {"model_id": self.model}
        # ElevenLabs expects ISO-639: "en-IN" -> "eng"/"en".
        lang = (language or "en").split("-")[0]
        if lang:
            fields["language_code"] = lang
        body, content_type = _multipart(
            fields, "file", _filename_for(mime), audio_bytes, mime
        )
        req = urllib.request.Request(
            STT_URL, data=body, headers={"xi-api-key": self.api_key, "Content-Type": content_type}
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                payload = json.loads(r.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"ElevenLabs STT HTTP {e.code}: {detail}") from e
        t1 = time.perf_counter()

        text = (payload.get("text") or "").strip()
        # Scribe returns per-word logprobs; average them into one confidence.
        # VERIFIED against a live key (Aug 2026, real+synthetic clips): the
        # `+ 1.0` mapping produces sane values for clear speech (~0.999) and
        # a truncated/cut-off clip (~0.997 — Scribe silently drops the
        # inaudible tail rather than returning it with low confidence, so
        # this signal reflects confidence in what WAS transcribed, not how
        # much of the audio was unclear).
        #
        # Real bug this testing surfaced: non-speech audio (tested with
        # heavy noise) comes back as `text: "[static]"` with a *word* entry
        # of `type: "audio_event"`, not `type: "word"`, and logprob -0.13 -
        # i.e. Scribe is very confident it heard static. Averaging that
        # logprob in the same pool as real words let noise pass the
        # MIN_TRANSCRIPT_CONFIDENCE gate as if it were a genuine transcript.
        # Only word-typed entries count toward confidence now; if a clip
        # produced no actual words (only audio events / silence), the
        # transcript is treated as unclear regardless of what the API's own
        # confidence would suggest, so it correctly falls through to
        # RefusalReason.TRANSCRIPT_UNCLEAR instead of reaching retrieval.
        words = payload.get("words") or []
        word_entries = [w for w in words if w.get("type") == "word"]
        confs = [w.get("logprob") for w in word_entries if isinstance(w.get("logprob"), (int, float))]
        if words and not word_entries:
            # The API gave us a breakdown and none of it was real speech
            # (only audio_event entries) - that's evidence of non-speech
            # audio, not just missing per-word metadata.
            confidence = 0.0
        elif not confs:
            confidence = 0.99
        else:
            confidence = max(0.0, min(1.0, sum(confs) / len(confs) + 1.0))
        return Transcript(
            text=text,
            lang=payload.get("language_code") or language,
            confidence=confidence if text else 0.0,
            is_final=True,
            provider=self.name,
            audio_end_ms=t0 * 1000,
            final_ms=t1 * 1000,
        )
