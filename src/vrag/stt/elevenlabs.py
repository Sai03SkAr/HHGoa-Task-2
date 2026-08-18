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
        body, content_type = _multipart(fields, "file", "audio.wav", audio_bytes, mime)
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
        # UNVERIFIED heuristic (PERSON_A.md A1): the `+ 1.0` assumes logprobs sit
        # in roughly [-1, 0]. Confirm against real clear vs. mumbled audio before
        # trusting MIN_TRANSCRIPT_CONFIDENCE gating on this value.
        words = payload.get("words") or []
        confs = [w.get("logprob") for w in words if isinstance(w.get("logprob"), (int, float))]
        confidence = 0.99 if not confs else max(0.0, min(1.0, sum(confs) / len(confs) + 1.0))
        return Transcript(
            text=text,
            lang=payload.get("language_code") or language,
            confidence=confidence if text else 0.0,
            is_final=True,
            provider=self.name,
            audio_end_ms=t0 * 1000,
            final_ms=t1 * 1000,
        )
