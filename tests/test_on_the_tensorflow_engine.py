"""The tests that need Keras on the TensorFlow engine, run in a process of their own.

Keras binds ONE engine per process, at its first import, and in a full run the Keras tests bind it to torch: every
test marked ``requires_tensorflow`` is then skipped. This one runs them again with ``KERAS_BACKEND=tensorflow``, so a
full run, here and in CI, covers them. By hand::

    KERAS_BACKEND=tensorflow pytest tests/test_tensorflow_detector.py
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

#: The files written for that engine: a new ``test_tensorflow_*.py`` joins by its name.
ON_TENSORFLOW = sorted(str(path.relative_to(ROOT)) for path in (ROOT / "tests").glob("test_tensorflow_*.py"))


@pytest.mark.skipif(importlib.util.find_spec("tensorflow") is None, reason="needs raidar[tensorflow]")
@pytest.mark.skipif(os.environ.get("KERAS_BACKEND") == "tensorflow", reason="this run is on that engine: they run")
def test_the_tensorflow_tests_pass_on_their_engine() -> None:
    ran = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", *ON_TENSORFLOW],
        cwd=ROOT,
        env={**os.environ, "KERAS_BACKEND": "tensorflow"},
        capture_output=True,
        text=True,
        timeout=900,
    )
    said = ran.stdout[-6000:] + ran.stderr[-2000:]
    assert ran.returncode == 0, said
    assert "SKIPPED" not in ran.stdout, f"a test for the TensorFlow engine was skipped on it:\n{said}"
