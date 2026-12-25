#!/usr/bin/env python3
"""Generate all 20 publication-grade figures and bar charts into docs/images/."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline import run_pipeline


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate all 20 color figures and bar charts.")
    parser.add_argument("--fast", action="store_true", help="Use fast 8,000-row SVR training.")
    args = parser.parse_args()

    res = run_pipeline(
        fast_mode=args.fast,
        save_artifacts=True,
        make_plots=True,
        run_deep_eval=True,
        verbose=True,
    )
    print(f"\nDone! Generated {len(res['artifacts'].get('plots', []))} PNG files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
