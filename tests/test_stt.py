"""Offline tests for the STT providers.

Mocks `urllib.request.urlopen` so these run in the normal suite with no
network access and no API keys - see PERSON_A.md A1. They assert that a
realistic provider response parses into a correct Transcript; they cannot
prove the *request* we send matches what the live API expects (field
names, auth headers) since that requires a real key. See docs/DECISIONS.md
D-007 for what remains unverified.
"""

from __future__ import annotations

import json
import urllib.error

import pytest

from vrag.stt import get_stt
from vrag.stt.elevenlabs import ElevenLabsSTT
from vrag.stt.sarvam import SarvamSTT


class _FakeResponse:
    def __init__(self, payload: dict):
        self._body = json.dumps(payload).encode()

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _http_error(code: int, body: str) -> urllib.error.HTTPError:
    err = urllib.error.HTTPError(
        url="https://example.invalid", code=code, msg="error", hdrs=None, fp=None
    )
    err.read = lambda: body.encode()
    return err


class TestElevenLabsSTT:
    def test_requires_api_key(self):
        p = ElevenLabsSTT(api_key="")
        assert p.available is False
        with pytest.raises(RuntimeError):
            p.transcribe(b"audio")

    def test_parses_realistic_response(self, monkeypatch):
        # Shape confirmed against a live key, Aug 2026 (see docs/DECISIONS.md
        # D-007 addendum): real word entries carry type="word".
        payload = {
            "text": "what is a corporation",
            "language_code": "en",
            "words": [
                {"text": "what", "type": "word", "logprob": -0.02},
                {"text": "is", "type": "word", "logprob": -0.01},
                {"text": "a", "type": "word", "logprob": -0.03},
                {"text": "corporation", "type": "word", "logprob": -0.10},
            ],
        }
        monkeypatch.setattr(
            "vrag.stt.elevenlabs.urllib.request.urlopen",
            lambda req, timeout=None: _FakeResponse(payload),
        )
        p = ElevenLabsSTT(api_key="fake-key")
        t = p.transcribe(b"audio-bytes", language="en-IN")
        assert t.text == "what is a corporation"
        assert t.provider == "elevenlabs"
        assert t.lang == "en"
        assert 0.0 <= t.confidence <= 1.0
        assert t.confidence > 0.8  # small negative logprobs -> high confidence

    def test_empty_words_falls_back_to_high_confidence(self, monkeypatch):
        payload = {"text": "hello", "language_code": "en", "words": []}
        monkeypatch.setattr(
            "vrag.stt.elevenlabs.urllib.request.urlopen",
            lambda req, timeout=None: _FakeResponse(payload),
        )
        t = ElevenLabsSTT(api_key="fake-key").transcribe(b"audio")
        assert t.confidence == 0.99

    def test_empty_text_gets_zero_confidence(self, monkeypatch):
        payload = {"text": "", "language_code": "en", "words": []}
        monkeypatch.setattr(
            "vrag.stt.elevenlabs.urllib.request.urlopen",
            lambda req, timeout=None: _FakeResponse(payload),
        )
        t = ElevenLabsSTT(api_key="fake-key").transcribe(b"audio")
        assert t.confidence == 0.0

    def test_audio_event_only_forces_zero_confidence(self, monkeypatch):
        # Real bug, found live Aug 2026: noisy/non-speech audio comes back as
        # e.g. text="[static]" with a *high*-confidence audio_event entry
        # (Scribe is very sure it heard static). Averaging that logprob in
        # with real words let noise pass MIN_TRANSCRIPT_CONFIDENCE as if it
        # were a genuine transcript. No type="word" entries at all -> the
        # gate must treat this as unclear regardless of the raw logprob.
        payload = {
            "text": "[static]",
            "language_code": "eng",
            "words": [{"text": "[static]", "type": "audio_event", "logprob": -0.13}],
        }
        monkeypatch.setattr(
            "vrag.stt.elevenlabs.urllib.request.urlopen",
            lambda req, timeout=None: _FakeResponse(payload),
        )
        t = ElevenLabsSTT(api_key="fake-key").transcribe(b"audio")
        assert t.text == "[static]"
        assert t.confidence == 0.0

    def test_audio_event_excluded_when_mixed_with_real_words(self, monkeypatch):
        # A clip with both real speech and a noise annotation should be
        # scored on the real words only, not diluted by the audio_event.
        payload = {
            "text": "hello [music]",
            "language_code": "en",
            "words": [
                {"text": "hello", "type": "word", "logprob": -0.02},
                {"text": "[music]", "type": "audio_event", "logprob": -5.0},
            ],
        }
        monkeypatch.setattr(
            "vrag.stt.elevenlabs.urllib.request.urlopen",
            lambda req, timeout=None: _FakeResponse(payload),
        )
        t = ElevenLabsSTT(api_key="fake-key").transcribe(b"audio")
        # Driven only by "hello"'s -0.02 logprob; the -5.0 audio_event must
        # not drag this down.
        assert t.confidence > 0.9

    def test_http_error_surfaces_response_body(self, monkeypatch):
        def raise_http_error(req, timeout=None):
            raise _http_error(422, '{"detail": "invalid model_id"}')

        monkeypatch.setattr("vrag.stt.elevenlabs.urllib.request.urlopen", raise_http_error)
        p = ElevenLabsSTT(api_key="fake-key")
        with pytest.raises(RuntimeError, match="invalid model_id"):
            p.transcribe(b"audio")

    def test_model_overridable_via_env(self, monkeypatch):
        monkeypatch.setenv("ELEVENLABS_STT_MODEL", "scribe_v1_experimental")
        assert ElevenLabsSTT(api_key="k").model == "scribe_v1_experimental"


class TestSarvamSTT:
    def test_requires_api_key(self):
        p = SarvamSTT(api_key="")
        assert p.available is False
        with pytest.raises(RuntimeError):
            p.transcribe(b"audio")

    def test_parses_realistic_response(self, monkeypatch):
        payload = {"transcript": "भारत की राजधानी क्या है", "language_code": "hi-IN"}
        monkeypatch.setattr(
            "vrag.stt.sarvam.urllib.request.urlopen",
            lambda req, timeout=None: _FakeResponse(payload),
        )
        p = SarvamSTT(api_key="fake-key")
        t = p.transcribe(b"audio-bytes", language="hi-IN")
        assert t.text == "भारत की राजधानी क्या है"
        assert t.provider == "sarvam"
        assert t.lang == "hi-IN"
        assert t.confidence == 0.9  # no per-token confidence in the REST response

    def test_empty_transcript_gets_zero_confidence(self, monkeypatch):
        payload = {"transcript": "", "language_code": "en-IN"}
        monkeypatch.setattr(
            "vrag.stt.sarvam.urllib.request.urlopen",
            lambda req, timeout=None: _FakeResponse(payload),
        )
        t = SarvamSTT(api_key="fake-key").transcribe(b"audio")
        assert t.confidence == 0.0

    def test_http_error_surfaces_response_body(self, monkeypatch):
        def raise_http_error(req, timeout=None):
            raise _http_error(400, '{"error": "unsupported model for this endpoint"}')

        monkeypatch.setattr("vrag.stt.sarvam.urllib.request.urlopen", raise_http_error)
        p = SarvamSTT(api_key="fake-key")
        with pytest.raises(RuntimeError, match="unsupported model"):
            p.transcribe(b"audio")

    def test_default_model_is_transcribe_family_not_translate(self):
        # saaras translates to English; saarika transcribes in the source
        # language. /speech-to-text needs the latter - see module docstring.
        assert SarvamSTT(api_key="k").model.startswith("saarika")

    def test_model_overridable_via_env(self, monkeypatch):
        monkeypatch.setenv("SARVAM_STT_MODEL", "saarika:v2")
        assert SarvamSTT(api_key="k").model == "saarika:v2"


class TestGetSTT:
    def test_no_keys_falls_back_to_mock(self, monkeypatch):
        monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
        monkeypatch.delenv("SARVAM_API_KEY", raising=False)
        monkeypatch.delenv("STT_PROVIDER", raising=False)
        assert get_stt().name == "mock"

    def test_explicit_provider_wins_over_env(self, monkeypatch):
        monkeypatch.setenv("SARVAM_API_KEY", "k")
        assert get_stt("elevenlabs").name == "elevenlabs"

    def test_env_provider_selects_sarvam(self, monkeypatch):
        monkeypatch.setenv("STT_PROVIDER", "sarvam")
        assert get_stt().name == "sarvam"

    def test_elevenlabs_key_present_selects_elevenlabs_by_default(self, monkeypatch):
        monkeypatch.delenv("STT_PROVIDER", raising=False)
        monkeypatch.delenv("SARVAM_API_KEY", raising=False)
        monkeypatch.setenv("ELEVENLABS_API_KEY", "k")
        assert get_stt().name == "elevenlabs"
