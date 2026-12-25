#!/usr/bin/env python3
"""Predict surge multipliers using any or all saved models (Linear, Decision Tree, SVR).

Examples:
    # Predict with all three models (using day of week)
    python scripts/predict.py --demand 18 --supply 10 --temp 13 --rain 1 --day fri

    # Predict with explicit weekend flag
    python scripts/predict.py --demand 14 --supply 8 --temp-c 20 --rain 0 --weekend 1

    # Predict with a single specific model
    python scripts/predict.py --model tree --demand 12 --supply 8 --temp 15 --rain 1 --day mon

    # Batch predict from CSV
    python scripts/predict.py --input data/new_rows.csv --output predictions.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import FEATURES, LINEAR_MODEL_PATH, MODEL_SPECS, SVR_MODEL_PATH, TREE_MODEL_PATH
from src.data import build_feature_row
from src.models import load_linear_model, load_model, predict_surge

DAY_MAP = {
    "mon": 0, "monday": 0, "0": 0,
    "tue": 1, "tuesday": 1, "1": 1,
    "wed": 2, "wednesday": 2, "2": 2,
    "thu": 3, "thursday": 3, "3": 3,
    "fri": 4, "friday": 4, "4": 4,
    "sat": 5, "saturday": 5, "5": 5,
    "sun": 6, "sunday": 6, "6": 6,
}


def load_all_models() -> dict:
    loaded = {}
    if LINEAR_MODEL_PATH.exists():
        m, feats = load_linear_model(LINEAR_MODEL_PATH)
        loaded["linear"] = (MODEL_SPECS["linear"]["label"], m, feats)
    if TREE_MODEL_PATH.exists():
        m = load_model(TREE_MODEL_PATH)
        loaded["tree"] = (MODEL_SPECS["tree"]["label"], m, list(getattr(m, "feature_names_in_", FEATURES)))
    if SVR_MODEL_PATH.exists():
        m = load_model(SVR_MODEL_PATH)
        loaded["svr"] = (MODEL_SPECS["svr"]["label"], m, list(getattr(m, "feature_names_in_", FEATURES)))
    return loaded


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["all", "tree", "svr", "linear"], default="all", help="Which model to run (default: all)")
    parser.add_argument("--input", type=str, default=None, help="CSV of raw rows to score")
    parser.add_argument("--output", type=str, default=None, help="Output CSV path for batch scoring")
    parser.add_argument("--demand", type=float, help="Ride requests in the zone")
    parser.add_argument("--supply", type=float, help="Available drivers in the zone (> 0)")
    parser.add_argument("--temp", "--temp-c", dest="temp_c", type=float, help="Temperature in °C")
    parser.add_argument("--rain", type=int, choices=[0, 1], help="1 if raining, else 0")
    parser.add_argument("--day", type=str, default=None, help="Day of week (mon..sun or 0..6)")
    parser.add_argument("--weekend", type=int, choices=[0, 1], default=None, help="1 if Saturday/Sunday, else 0")
    args = parser.parse_args()

    models = load_all_models()
    if not models:
        raise SystemExit("No trained models found in models/. Run `python scripts/train_all.py` first.")

    if args.model != "all":
        models = {args.model: models[args.model]}

    if args.input:
        df = pd.read_csv(args.input)
        required = {"demand", "supply", "temp_c", "rain", "is_weekend"}
        missing = required - set(df.columns)
        if missing:
            raise SystemExit(f"Input CSV is missing columns: {sorted(missing)}")
        X = pd.DataFrame(
            {
                "demand_supply_ratio": df["demand"] / df["supply"],
                "rain": df["rain"],
                "temp_c": df["temp_c"],
                "log_demand": np.log1p(df["demand"]),
                "log_supply": np.log1p(df["supply"]),
                "is_weekend": df["is_weekend"],
            }
        )[FEATURES]
        for key, (label, mdl, feats) in models.items():
            df[f"pred_{key}"] = predict_surge(mdl, X[feats])
        out = args.output or "predictions.csv"
        df.to_csv(out, index=False)
        print(f"Wrote {len(df):,} predictions to {out}")
        return 0

    is_weekend = args.weekend
    if args.day is not None:
        day_key = args.day.strip().lower()
        if day_key not in DAY_MAP:
            raise SystemExit(f"Unrecognized --day '{args.day}'. Use mon..sun or 0..6.")
        is_weekend = 1 if DAY_MAP[day_key] >= 5 else 0

    if None in (args.demand, args.supply, args.temp_c, args.rain, is_weekend):
        raise SystemExit("Provide --input, or all of --demand --supply --temp/--temp-c --rain and --day/--weekend")

    X = build_feature_row(args.demand, args.supply, args.temp_c, args.rain, is_weekend)
    ratio = args.demand / args.supply
    print(
        f"Inputs: demand={args.demand:.0f}, supply={args.supply:.0f} (ratio={ratio:.2f}), "
        f"temp={args.temp_c:.1f}°C, rain={args.rain}, weekend={is_weekend}"
    )
    print("-" * 52)
    for key, (label, mdl, feats) in models.items():
        val = float(predict_surge(mdl, X[feats])[0])
        print(f"  {label:20s} : ×{val:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
