"""Speech-to-text provider interface.

Both ElevenLabs and Sarvam are implemented behind this one protocol so the choice
is a config value, not an architectural commitment. `bench/stt` measures them on
identical audio; see docs/DECISIONS.md D-007 for the current default and why.
"""

from __future__ import annotations

import time
from typing import Protocol

from vrag.contracts import Transcript


class STTProvider(Protocol):
    name: str

    @property
    def available(self) -> bool: ...

    def transcribe(self, audio_bytes: bytes, language: str = "en-IN", mime: str = "audio/wav") -> Transcript: ...


class MockSTT:
    """Deterministic STT for tests and keyless runs."""

    name = "mock"

    def __init__(self, text: str = "what is a corporation", confidence: float = 0.95,
                 fail: bool = False, delay_ms: float = 0.0, lang: str = "en-IN"):
        self.text = text
        self.confidence = confidence
        self.fail = fail
        self.delay_ms = delay_ms
        self.lang = lang

    @property
    def available(self) -> bool:
        return True

    def transcribe(self, audio_bytes: bytes, language: str = "en-IN", mime: str = "audio/wav") -> Transcript:
        if self.fail:
            raise RuntimeError("mock STT forced failure")
        t0 = time.perf_counter()
        if self.delay_ms:
            time.sleep(self.delay_ms / 1000.0)
        return Transcript(
            text=self.text,
            lang=self.lang,
            confidence=self.confidence,
            is_final=True,
            provider=self.name,
            audio_end_ms=t0 * 1000,
            final_ms=time.perf_counter() * 1000,
        )
