from __future__ import annotations

import os

from vrag.stt.base import MockSTT, STTProvider
from vrag.stt.elevenlabs import ElevenLabsSTT
from vrag.stt.sarvam import SarvamSTT

__all__ = ["STTProvider", "MockSTT", "ElevenLabsSTT", "SarvamSTT", "get_stt"]


def get_stt(name: str | None = None) -> STTProvider:
    """Resolve the STT provider.

    Order: explicit arg -> STT_PROVIDER env -> whichever key is present -> mock.
    Falling back to mock keeps the whole pipeline runnable with no credentials.
    """
    name = (name or os.getenv("STT_PROVIDER", "")).lower()
    if name == "elevenlabs":
        return ElevenLabsSTT()
    if name == "sarvam":
        return SarvamSTT()
    if name == "mock":
        return MockSTT()
    if os.getenv("ELEVENLABS_API_KEY"):
        return ElevenLabsSTT()
    if os.getenv("SARVAM_API_KEY"):
        return SarvamSTT()
    return MockSTT()
