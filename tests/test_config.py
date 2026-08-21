"""Tests for the `.env` loader in `vrag/__init__.py`.

The bug this guards against was silent and cost real debugging time: a live
`ELEVENLABS_API_KEY` sat in `.env` while `/health` reported `"stt": "mock"`,
because nothing in the codebase ever read the file. Every assertion below is a
property the server's credential resolution depends on.
"""

import os

import pytest

from vrag import find_dotenv, load_dotenv


@pytest.fixture
def envfile(tmp_path):
    def write(body: str):
        p = tmp_path / ".env"
        p.write_text(body, encoding="utf-8")
        return p
    return write


class TestParsing:
    def test_basic_assignment(self, envfile, monkeypatch):
        monkeypatch.delenv("VRAG_TEST_A", raising=False)
        applied = load_dotenv(envfile("VRAG_TEST_A=hello\n"))
        assert applied == {"VRAG_TEST_A": "hello"}
        assert os.environ["VRAG_TEST_A"] == "hello"

    def test_comments_and_blank_lines_ignored(self, envfile, monkeypatch):
        monkeypatch.delenv("VRAG_TEST_B", raising=False)
        applied = load_dotenv(envfile("# a comment\n\n   \nVRAG_TEST_B=v\n"))
        assert applied == {"VRAG_TEST_B": "v"}

    def test_commented_out_assignment_is_not_applied(self, envfile, monkeypatch):
        """`.env` ships `# STT_PROVIDER=sarvam` as documentation. Applying it
        would silently switch the STT provider on everyone who copied the file."""
        monkeypatch.delenv("STT_PROVIDER", raising=False)
        assert load_dotenv(envfile("# STT_PROVIDER=sarvam\n")) == {}
        assert "STT_PROVIDER" not in os.environ

    def test_export_prefix_accepted(self, envfile, monkeypatch):
        monkeypatch.delenv("VRAG_TEST_C", raising=False)
        assert load_dotenv(envfile("export VRAG_TEST_C=v\n")) == {"VRAG_TEST_C": "v"}

    def test_quotes_are_stripped(self, envfile, monkeypatch):
        monkeypatch.delenv("VRAG_TEST_D", raising=False)
        monkeypatch.delenv("VRAG_TEST_E", raising=False)
        applied = load_dotenv(envfile('VRAG_TEST_D="dq"\nVRAG_TEST_E=\'sq\'\n'))
        assert applied == {"VRAG_TEST_D": "dq", "VRAG_TEST_E": "sq"}

    def test_hash_inside_quoted_value_is_kept(self, envfile, monkeypatch):
        """FLY_API_TOKEN is quoted precisely because tokens contain punctuation.
        Treating a quoted '#' as a comment would truncate the credential."""
        monkeypatch.delenv("VRAG_TEST_F", raising=False)
        applied = load_dotenv(envfile('VRAG_TEST_F="abc#def"\n'))
        assert applied["VRAG_TEST_F"] == "abc#def"

    def test_unquoted_inline_comment_is_stripped(self, envfile, monkeypatch):
        monkeypatch.delenv("VRAG_TEST_G", raising=False)
        applied = load_dotenv(envfile("VRAG_TEST_G=val   # trailing note\n"))
        assert applied["VRAG_TEST_G"] == "val"

    def test_value_containing_equals_is_preserved(self, envfile, monkeypatch):
        """Base64 secrets end in '='. Splitting on every '=' would corrupt them."""
        monkeypatch.delenv("VRAG_TEST_H", raising=False)
        applied = load_dotenv(envfile("VRAG_TEST_H=a=b==\n"))
        assert applied["VRAG_TEST_H"] == "a=b=="


class TestPrecedence:
    def test_real_environment_wins(self, envfile, monkeypatch):
        """Deployment sets real env vars; the file must never clobber them."""
        monkeypatch.setenv("VRAG_TEST_I", "from-environment")
        load_dotenv(envfile("VRAG_TEST_I=from-file\n"))
        assert os.environ["VRAG_TEST_I"] == "from-environment"

    def test_override_flag_forces_the_file(self, envfile, monkeypatch):
        monkeypatch.setenv("VRAG_TEST_J", "from-environment")
        load_dotenv(envfile("VRAG_TEST_J=from-file\n"), override=True)
        assert os.environ["VRAG_TEST_J"] == "from-file"

    def test_empty_assignment_never_shadows_a_real_key(self, envfile, monkeypatch):
        """`.env.example` ships bare `GROQ_API_KEY=`. If that were applied under
        override it would blank a working credential and silently downgrade the
        fallback chain to the extractive tier."""
        monkeypatch.setenv("VRAG_TEST_K", "real-key")
        load_dotenv(envfile("VRAG_TEST_K=\n"), override=True)
        assert os.environ["VRAG_TEST_K"] == "real-key"


class TestResilience:
    def test_missing_file_is_not_an_error(self, tmp_path):
        assert load_dotenv(tmp_path / "nope.env") == {}

    def test_malformed_lines_are_skipped_not_raised(self, envfile, monkeypatch):
        """One stray line must not take the server down at startup."""
        monkeypatch.delenv("VRAG_TEST_L", raising=False)
        applied = load_dotenv(envfile("garbage line\n!!!=x\nVRAG_TEST_L=ok\n"))
        assert applied == {"VRAG_TEST_L": "ok"}

    def test_find_dotenv_returns_path_or_none(self):
        found = find_dotenv()
        assert found is None or found.name == ".env"
