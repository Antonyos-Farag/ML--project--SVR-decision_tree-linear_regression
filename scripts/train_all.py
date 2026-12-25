#!/usr/bin/env python3
"""Train and evaluate all three regression models (Linear Regression, Decision Tree, SVR).

Usage:
    python scripts/train_all.py          # Full training + deep evaluation + all 20 plots
    python scripts/train_all.py --fast   # Fast subsample mode (SVR on 8,000 rows)
    python scripts/train_all.py --no-plots
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline import run_pipeline


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate all surge-pricing regression models.")
    parser.add_argument("--fast", action="store_true", help="Fit SVR on an 8,000-row subsample for speed.")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating PNG charts.")
    parser.add_argument("--no-deep-eval", action="store_true", help="Skip 4-fold chronological CV.")
    args = parser.parse_args()

    results = run_pipeline(
        fast_mode=args.fast,
        save_artifacts=True,
        make_plots=not args.no_plots,
        run_deep_eval=not args.no_deep_eval,
        verbose=True,
    )
    print("\nPaired error win rates (test set):")
    for k, v in results["win_rates"].items():
        print(f"  {k:20s}: {v:.2f}%")
    print(f"\nGenerated {len(results['artifacts'].get('plots', []))} plots and saved all artifacts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
