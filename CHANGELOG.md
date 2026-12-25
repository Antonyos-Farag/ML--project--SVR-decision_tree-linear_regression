# Changelog

All notable changes to this project are documented in this file following [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) conventions and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [2.0.0] - 2026-12-25

### Added
- **Complete 3-Model Comparative Architecture** (`Linear Regression`, `Decision Tree (CART)`, `SVR (RBF)`):
  - Unified modular `src/` package (`config.py`, `data.py`, `splits.py`, `metrics.py`, `models.py`, `model.py`, `tuning.py`, `evaluate.py`, `pipeline.py`).
  - Standalone reproducible training & evaluation scripts for every algorithm (`scripts/linear_regression.py`, `scripts/decision_tree.py`, `scripts/svr.py`, `scripts/train_all.py`, `scripts/evaluate_all.py`, `scripts/generate_plots.py`, `scripts/predict.py`, `scripts/tune.py`).
  - Serialized trained models for all three algorithms in `models/`.
- **Full Evaluation & Diagnostics Suite (`docs/results/`):**
  - 12-metric holdout evaluation (`model_scores.csv`), computational efficiency benchmark (`efficiency_benchmark.csv`), subgroup & ratio regime error breakdown (`regime_errors.csv`), day-by-day holdout stability (`daily_errors.csv`), SVR & Decision Tree tuning grids (`tuning_svr.csv`, `tuning_tree.csv`), 4-fold expanding-window chronological cross-validation (`chronological_cv.csv`), and machine-readable `evaluation_summary.json`.
- **22 High-DPI Color Visualizations (`docs/images/`):**
  - Recreated all 15 figures of the original 23-page project report (`Surge_Pricing_ML_Report (1).pdf`) in color, plus dedicated per-algorithm bar charts (`fig_bar_linear_regression.png`, `fig_bar_decision_tree.png`, `fig_bar_svr.png`), Decision Tree tuning heatmap (`fig09b`), learned surge curves (`fig16`), and accuracy-vs-efficiency trade-off (`fig17`).
- **Upgraded Live Web GUI (`app/`):**
  - New Flask Web Application (`app/flask_app.py`, `templates/index.html`, `static/style.css`, `static/app.js`) featuring simultaneous live 3-model predictions, Test R² badges, quick scenario presets, warm cream/coffee Light & Dark themes, syntax-highlighted `< /> View model code` modal for all 3 algorithms, `/api/metrics` endpoint, and real-time extrapolation safety warnings.
  - Upgraded `app/streamlit_app.py` to live 3-model comparison.
  - Captured 4 real high-DPI browser screenshots of the running Flask GUI in `docs/screenshots/`.
- **Comprehensive English Documentation & Developer Tooling:**
  - `docs/ALGORITHMS_DEEP_DIVE.md` (mathematical derivations, code walkthroughs, pros/cons, and winner verdict).
  - `docs/METHODOLOGY.md`, `docs/DATA_DICTIONARY.md`, `docs/MODEL_CARD.md`, `docs/VISUAL_STORYBOOK.md`.
  - Executed end-to-end Jupyter notebook (`notebooks/surge_pricing_ml_comparison.ipynb`).
  - Expanded `pytest` suite covering data, chronological splits, metrics, all 3 models, pipeline, and Flask routes/API.
  - Added `pyproject.toml`, `requirements.txt`, `requirements-dev.txt`, `Makefile`, `CONTRIBUTING.md`, and GitHub Actions CI workflow (`.github/workflows/ci.yml`).

### Fixed
- **Temporal leakage in Decision Tree script:** Replaced random `train_test_split` with strict chronological 80/20 split.
- **Decision Tree overfitting:** Tuned regularization (`max_depth=8, min_samples_leaf=20`) to lift holdout Test R² from `0.9640` to **`0.9739`** (#1 model).
- **Unphysical negative surge predictions in Linear Regression:** Added physical domain clipping (`≥ 1.0`), lifting Test R² from `0.8615` to `0.8919`.
- **Legacy timestamp noise (`2008` & `2022` rows):** Filtered cleanly to `timestamp >= 2023-01-01` (`35` stray legacy rows removed).
- **Direct script execution import path in `app/flask_app.py`:** Added repository root to `sys.path` and configured `OPENBLAS_NUM_THREADS=1` for cross-platform stability.
- **Plot label collisions & float-parsing bug in `src/evaluate.py`:** Fixed legend/leaf overlaps and `max_depth` CSV float coercion.

---

## [1.0.0] - 2026-12-02

### Added
- Initial SVR-focused surge pricing repository with `data/pricing_dataset.csv`, Colab notebook, Streamlit app, and initial Flask light/dark web GUI.
