#!/usr/bin/env python3
"""Flask Web Application — Surge Price Estimator.

Serves the interactive multi-model Surge Price Estimator web interface and JSON API:
    GET  /                 -> Main web UI (app/templates/index.html)
    POST /predict          -> Real-time predictions from all three models + extrapolation warning
    GET  /code/<key>       -> Clean Python source code of the selected model script
    GET  /api/metrics      -> Holdout evaluation metrics for all loaded models

Usage:
    python app/flask_app.py
    python app/flask_app.py --port 5000 --open
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import webbrowser
from pathlib import Path

# Allow running directly via `python app/flask_app.py` from any working directory.
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Must be set before importing numpy/sklearn to prevent OpenBLAS thread allocation
# errors on Windows and keep inference lightweight in containers.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

from src.config import (
    FEATURES,
    LINEAR_MODEL_PATH,
    MIN_SURGE,
    MODEL_SPECS,
    RESULTS_DIR,
    SCRIPTS_DIR,
    SVR_MODEL_PATH,
    TREE_MODEL_PATH,
    TRAINING_BOUNDS,
)
from src.data import build_feature_row
from src.models import load_linear_model, load_model

APP_DIR = Path(__file__).resolve().parent

# Canonical display order: Winner first, then close runner-up, then interpretable baseline.
MODEL_ORDER = ["tree", "svr", "linear"]

# Fallback holdout metrics in case evaluation_summary.json has not been generated yet.
DEFAULT_TEST_METRICS = {
    "tree": {"r2": 0.9739, "rmse": 0.0238, "mae": 0.0183, "acc5": 97.18},
    "svr": {"r2": 0.9724, "rmse": 0.0245, "mae": 0.0196, "acc5": 97.49},
    "linear": {"r2": 0.8919, "rmse": 0.0484, "mae": 0.0376, "acc5": 72.79},
}


def _load_test_metrics() -> dict[str, dict[str, float]]:
    """Read holdout test metrics from docs/results/evaluation_summary.json if available."""
    metrics: dict[str, dict[str, float]] = {k: dict(v) for k, v in DEFAULT_TEST_METRICS.items()}
    summary_path = RESULTS_DIR / "evaluation_summary.json"
    if summary_path.is_file():
        try:
            data = json.loads(summary_path.read_text(encoding="utf-8"))
            m = data.get("metrics", {})
            mapping = {
                "tree": "Decision Tree | test",
                "svr": "SVR | test",
                "linear": "Linear Regression (clipped) | test",
            }
            for key, score_key in mapping.items():
                if score_key in m:
                    s = m[score_key]
                    metrics[key] = {
                        "r2": round(float(s["R2"]), 4),
                        "rmse": round(float(s["RMSE"]), 4),
                        "mae": round(float(s["MAE"]), 4),
                        "acc5": round(float(s["Acc5_pct"]), 2),
                    }
        except Exception:
            pass
    return metrics


def load_models() -> dict[str, dict]:
    """Load all available trained regression models from models/."""
    loaded: dict[str, dict] = {}
    eval_metrics = _load_test_metrics()

    for key in MODEL_ORDER:
        spec = MODEL_SPECS[key]
        path = Path(spec["model_path"])
        if not path.is_file():
            continue
        if key == "linear":
            model, features = load_linear_model(path)
        else:
            model = load_model(path)
            features = list(getattr(model, "feature_names_in_", FEATURES))
        loaded[key] = {
            "key": key,
            "label": spec["label"],
            "short_label": spec["short_label"],
            "badge": "Best overall" if key == "tree" else ("Best smooth" if key == "svr" else "Baseline"),
            "code_file": spec["code_file"],
            "model": model,
            "features": features,
            "metrics": eval_metrics.get(key, {}),
        }
    return loaded


def build_features(demand: float, supply: float, temp_c: float, rain: int, day_of_week: int) -> pd.DataFrame:
    """Reconstruct the exact 6-feature DataFrame used during training."""
    return build_feature_row(
        demand=demand,
        supply=supply,
        temp_c=temp_c,
        rain=rain,
        is_weekend=int(day_of_week >= 5),
    )


def create_app(models_override: dict[str, dict] | None = None) -> Flask:
    """Application factory for Flask web app (also used directly by pytest)."""
    app = Flask(
        __name__,
        template_folder=str(APP_DIR / "templates"),
        static_folder=str(APP_DIR / "static"),
    )
    models = models_override if models_override is not None else load_models()
    app.config["MODELS"] = models

    @app.route("/")
    def index():
        model_list = [
            {
                "key": k,
                "label": m["label"],
                "badge": m["badge"],
                "r2": m["metrics"].get("r2"),
            }
            for k, m in models.items()
        ]
        return render_template("index.html", models=model_list)

    @app.route("/api/metrics")
    def api_metrics():
        return jsonify(
            models={
                k: {
                    "label": m["label"],
                    "badge": m["badge"],
                    "metrics": m["metrics"],
                }
                for k, m in models.items()
            }
        )

    @app.route("/code/<key>")
    def model_code(key: str):
        model = models.get(key)
        if model is None:
            return jsonify(error="Unknown model."), 404
        path = SCRIPTS_DIR / model["code_file"]
        if not path.is_file():
            return jsonify(error=f"Source file scripts/{model['code_file']} was not found."), 404
        return jsonify(
            label=model["label"],
            filename=model["code_file"],
            code=path.read_text(encoding="utf-8"),
        )

    @app.route("/predict", methods=["POST"])
    def predict():
        if not models:
            return jsonify(error="No trained models are loaded. Run `python scripts/train_all.py` first."), 503

        data = request.get_json(silent=True) or {}
        try:
            demand = float(data["demand"])
            supply = float(data["supply"])
            temp_c = float(data["temp_c"])
            rain = int(data["rain"])
            day_of_week = int(data["day_of_week"])
        except (KeyError, TypeError, ValueError):
            return jsonify(error="Please provide valid numeric values for every field."), 400

        if demand < 0:
            return jsonify(error="Ride requests (demand) cannot be negative."), 400
        if supply <= 0:
            return jsonify(error="Available drivers (supply) must be greater than 0."), 400
        if rain not in (0, 1):
            return jsonify(error="Rain must be 0 (dry) or 1 (rain)."), 400
        if day_of_week not in range(7):
            return jsonify(error="Day of week must be an integer from 0 (Monday) to 6 (Sunday)."), 400
        if not np.isfinite(demand) or not np.isfinite(supply) or not np.isfinite(temp_c):
            return jsonify(error="Inputs must be finite numbers."), 400

        row = build_features(demand, supply, temp_c, rain, day_of_week)
        ratio = demand / supply

        predictions = {}
        for key, m in models.items():
            raw = float(m["model"].predict(row[m["features"]])[0])
            predictions[key] = {
                "label": m["label"],
                "badge": m["badge"],
                "r2": m["metrics"].get("r2"),
                "multiplier": round(max(raw, MIN_SURGE), 3),
                "raw": round(raw, 3),
            }

        bounds = TRAINING_BOUNDS
        warning = None
        if (
            ratio > bounds["ratio_max"]
            or ratio < bounds["ratio_min"]
            or supply < bounds["supply_min"]
            or demand > bounds["demand_max"]
            or temp_c < bounds["temp_min"]
            or temp_c > bounds["temp_max"]
        ):
            warning = (
                "These inputs fall outside the training distribution "
                "(demand/supply ratio 0.20–1.86, at least 5 drivers, temperature −5°C to 35°C). "
                "Estimates are extrapolations and should be interpreted with caution."
            )

        return jsonify(predictions=predictions, ratio=round(ratio, 2), warning=warning)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Surge Price Estimator Flask Web Application.")
    parser.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"), help="Host interface (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "5000")), help="Port number (default: 5000)")
    parser.add_argument("--open", action="store_true", help="Automatically open the app in your browser.")
    parser.add_argument("--debug", action="store_true", help="Enable Flask debug mode.")
    args = parser.parse_args()

    app = create_app()
    loaded = app.config["MODELS"]
    print(f"Loaded {len(loaded)} models: {', '.join(m['label'] for m in loaded.values()) or 'NONE'}")
    print(f"Starting Surge Price Estimator at http://127.0.0.1:{args.port}")

    if args.open:
        threading.Timer(1.0, lambda: webbrowser.open(f"http://127.0.0.1:{args.port}")).start()

    app.run(host=args.host, port=args.port, debug=args.debug, use_reloader=False)


if __name__ == "__main__":
    main()
