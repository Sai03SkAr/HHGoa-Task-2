"""Keep the suite hermetic.

`vrag/__init__.py` loads `.env` on import so the server and the benchmark CLIs
pick up credentials without a wrapper script. That is right for an entry point
and wrong for a test run: whether `tests/test_stt.py::test_defaults_to_mock`
passes would otherwise depend on whether the person running it happens to have
an untracked `ELEVENLABS_API_KEY` on disk.

This must run before anything imports `vrag`, which is why it lives in a
conftest — pytest imports conftest files ahead of test modules.
"""

import os

os.environ["VRAG_SKIP_DOTENV"] = "1"
