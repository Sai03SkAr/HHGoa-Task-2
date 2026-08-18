"""Sarvam AI speech-to-text (saaras / saarika).

Implemented as the alternate provider. Sarvam's genuine advantage is Indic
accuracy and code-mixed Hinglish, which matters because MSMARCO-XI is an Indic
corpus - so if `bench/stt` shows ElevenLabs losing accuracy on Hindi audio, this
is a one-env-var switch (STT_PROVIDER=sarvam), not a rewrite.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
import uuid

from vrag.contracts import Transcript

STT_URL = "https://api.sarvam.ai/speech-to-text"
DEFAULT_MODEL = "saaras:v3"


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


class SarvamSTT:
    name = "sarvam"

    def __init__(self, api_key: str | None = None, model: str = DEFAULT_MODEL,
                 timeout_s: float = 15.0, mode: str = "transcribe"):
        self.api_key = api_key or os.getenv("SARVAM_API_KEY", "")
        self.model = model
        self.timeout_s = timeout_s
        self.mode = mode

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def transcribe(self, audio_bytes: bytes, language: str = "en-IN", mime: str = "audio/wav") -> Transcript:
        if not self.available:
            raise RuntimeError("SARVAM_API_KEY not set")
        fields = {"model": self.model, "language_code": language or "unknown"}
        body, content_type = _multipart(fields, "file", "audio.wav", audio_bytes, mime)
        req = urllib.request.Request(
            STT_URL,
            data=body,
            headers={"api-subscription-key": self.api_key, "Content-Type": content_type},
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            payload = json.loads(r.read())
        t1 = time.perf_counter()

        text = (payload.get("transcript") or "").strip()
        return Transcript(
            text=text,
            lang=payload.get("language_code") or language,
            # Sarvam's REST response carries no per-token confidence; a non-empty
            # transcript is treated as usable and the retrieval gate becomes the
            # real safety net.
            confidence=0.9 if text else 0.0,
            is_final=True,
            provider=self.name,
            audio_end_ms=t0 * 1000,
            final_ms=t1 * 1000,
        )
