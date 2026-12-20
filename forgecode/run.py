#!/usr/bin/env python3
"""Launcher script for ForgeCode."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from forgecode.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
