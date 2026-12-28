"""PyCharm entry point.

Open the project folder in PyCharm, select a Python 3.10+ interpreter, install
``requirements.txt``, and run this file.  When the project-local ``.venv-libs``
folder exists (as in the packaged offline environment), it is prepended to
``sys.path`` so no global installation is required.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
LOCAL_LIBS = ROOT / ".venv-libs"
if LOCAL_LIBS.exists():
    sys.path.insert(0, str(LOCAL_LIBS))

from src.main import cli  # noqa: E402

if __name__ == "__main__":
    cli()
