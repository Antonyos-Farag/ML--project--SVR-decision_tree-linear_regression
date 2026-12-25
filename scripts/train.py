#!/usr/bin/env python3
"""Train and evaluate all surge-pricing regression models (alias for train_all.py)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_all import main

if __name__ == "__main__":
    raise SystemExit(main())
