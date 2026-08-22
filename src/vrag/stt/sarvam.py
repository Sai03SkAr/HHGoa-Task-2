"""Sarvam AI speech-to-text (saarika).

Implemented as the alternate provider. Sarvam's genuine advantage is Indic
accuracy and code-mixed Hinglish, which matters because MSMARCO-XI is an Indic
corpus - so if `bench/stt` shows ElevenLabs losing accuracy on Hindi audio, this
is a one-env-var switch (STT_PROVIDER=sarvam), not a rewrite.

Model note: Sarvam ships two separate model families behind two separate
endpoints - `saarika` transcribes speech in its original language on
`/speech-to-text`, while `saaras` *translates* speech to English on
`/speech-to-text-translate`. We want the transcript in the query's own
language (Hindi stays Hindi), so this hits `/speech-to-text` with a
`saarika` model. An earlier version of this file paired the transcribe
endpoint with a `saaras` (translate) model name, which is the family
`/speech-to-text` does not accept - the kind of endpoint/model mismatch
PERSON_A.md warns to expect. Unverified against a live key; if the model
name has moved on, override with SARVAM_STT_MODEL rather than editing here.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
import uuid

from vrag.contracts import Transcript
from vrag.stt.elevenlabs import _filename_for

STT_URL = "https://api.sarvam.ai/speech-to-text"
DEFAULT_MODEL = "saarika:v2.3"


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

    def __init__(self, api_key: str | None = None, model: str | None = None,
                 timeout_s: float = 15.0, mode: str = "transcribe"):
        self.api_key = api_key or os.getenv("SARVAM_API_KEY", "")
        self.model = model or os.getenv("SARVAM_STT_MODEL", DEFAULT_MODEL)
        self.timeout_s = timeout_s
        self.mode = mode

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def transcribe(self, audio_bytes: bytes, language: str = "en-IN", mime: str = "audio/wav") -> Transcript:
        if not self.available:
            raise RuntimeError("SARVAM_API_KEY not set")
        fields = {"model": self.model, "language_code": language or "unknown"}
        # Same fix as ElevenLabs: the browser records WebM/Opus, so a hardcoded
        # "audio.wav" made the filename contradict both the declared type and the
        # bytes. Shared helper so the two providers cannot drift.
        body, content_type = _multipart(
            fields, "file", _filename_for(mime), audio_bytes, mime
        )
        req = urllib.request.Request(
            STT_URL,
            data=body,
            headers={"api-subscription-key": self.api_key, "Content-Type": content_type},
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                payload = json.loads(r.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Sarvam STT HTTP {e.code}: {detail}") from e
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
