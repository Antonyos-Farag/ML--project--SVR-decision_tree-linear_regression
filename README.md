# Urban Ride-Hailing Surge Pricing — 3-Model Machine Learning Benchmark & Live Web GUI

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Flask](https://img.shields.io/badge/Flask-Web%20GUI-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Tests](https://img.shields.io/badge/pytest-passing-2ea44f?logo=pytest&logoColor=white)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **A complete, publication-grade English Machine Learning repository comparing Linear Regression, Decision Tree (CART), and Support Vector Regression (SVR with RBF Kernel) on 71,499 real hourly urban surge-pricing observations — complete with leak-free chronological evaluation, 22 high-DPI color charts, a live 3-model Flask & Streamlit GUI with real browser screenshots, an executed Jupyter notebook, and comprehensive unit tests.**

---

## 🏆 Headline Verdict: Which Algorithm Is Best?

**The regularized Decision Tree (`max_depth=8, min_samples_leaf=20`) is the clear overall winner.**

| Rank | Model | Test R² | Test RMSE | Test MAE | MAPE | Acc@5% | Surge Det. | Train Time | Batch Inference | Model Size |
|:---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **🥇 1st** | **Decision Tree (`depth=8, leaf=20`)** | **0.9739** | **0.0238** | **0.0183** | **1.62%** | 97.18% | 95.43% | **0.072 s** | **1.26 ms** | **35.3 KB** |
| **🥈 2nd** | **SVR (RBF, `C=1, ε=0.02`)** | 0.9724 | 0.0245 | 0.0196 | 1.76% | **97.49%** | **95.45%** | 241.65 s | 7,081 ms | 1,420 KB |
| **🥉 3rd** | **Linear Regression (clipped ≥ 1.0)** | 0.8919 | 0.0484 | 0.0376 | 3.36% | 72.79% | 78.89% | **0.008 s** | **0.70 ms** | **1.1 KB** |
| — | *Mean Baseline (Reference)* | −0.0000 | 0.1474 | 0.1187 | 10.23% | 14.44% | 43.19% | 0.017 s | 0.10 ms | 0.5 KB |

**Why Decision Tree wins:**
- **Highest accuracy & lowest error** across RMSE (`0.0238`), MAE (`0.0183`), MAPE (`1.62%`), and Test R² (`0.9739`).
- **#1 across all 4 chronological cross-validation folds** (`R² = 0.9732 ± 0.0010`, 1st in every fold) and beats SVR on **58.38%** of unseen test rows.
- **Dominates every operational slice**: beats both SVR and Linear Regression in Clear weather, Rainy weather, and all four demand/supply ratio regimes.
- **3,375× faster training, 5,600× faster batch inference, 40× smaller footprint** than SVR, while remaining directly interpretable as `if/then` pricing rules.
- **Read the full mathematical derivations, code walkthroughs, pros/cons, and verdict in [`docs/ALGORITHMS_DEEP_DIVE.md`](docs/ALGORITHMS_DEEP_DIVE.md).**

---

## 📸 Live Web GUI (Real Running Application Screenshots)

The repository ships with a polished **3-Model Live Surge Estimator** built with Flask (`app/flask_app.py`) and Streamlit (`app/streamlit_app.py`), featuring instant simultaneous predictions from all three algorithms, Test R² badges, quick scenario presets, warm cream/coffee **Light & Dark themes**, a built-in syntax-highlighted **`< /> View model code`** viewer, and real-time **extrapolation safety warnings**.

### Light Mode — Rainy Rush Hour & Live 3-Model Comparison
![Live Flask GUI — Light Mode](docs/screenshots/gui_light_mode.png)

### Dark Mode — Weekend Peak & Smooth SVR Estimate
![Live Flask GUI — Dark Mode](docs/screenshots/gui_dark_mode.png)

### Built-In Model Source Code Viewer & Real-Time Extrapolation Warning
| `< /> View model code` Modal | Live Extrapolation Safety Warning |
|---|---|
| ![View Model Code Modal](docs/screenshots/gui_view_code.png) | ![Extrapolation Warning Banner](docs/screenshots/gui_extrapolation_warning.png) |

---

## 📊 Visual Evaluation & Per-Algorithm Bar Charts

### Head-to-Head Model Comparison (R², RMSE, MAE, Acc@5%, Surge Detection)
![Head-to-Head Model Comparison Bars](docs/images/fig10_model_comparison_bars.png)

### Accuracy vs. Computational Efficiency Trade-Off
![Accuracy vs Efficiency Trade-Off](docs/images/fig17_accuracy_vs_efficiency_tradeoff.png)

### Per-Algorithm Performance & Diagnostic Bar Charts

| Linear Regression (Baseline) | Decision Tree (Winner 🏆) | SVR RBF (Smoothest Curve) |
|---|---|---|
| ![Linear Regression Bar Chart](docs/images/fig_bar_linear_regression.png) | ![Decision Tree Bar Chart](docs/images/fig_bar_decision_tree.png) | ![SVR Bar Chart](docs/images/fig_bar_svr.png) |

### Learned Surge Curves Across Clear & Rainy Conditions
![Learned Surge Curves](docs/images/fig16_learned_surge_curves.png)

> **Explore all 22 color figures** (recreating every figure from the original 23-page report `Surge_Pricing_ML_Report (1).pdf` plus new comparative charts) in **[`docs/VISUAL_STORYBOOK.md`](docs/VISUAL_STORYBOOK.md)**.

---

## 🧠 The Three Algorithms at a Glance

For complete mathematical derivations, line-by-line code walkthroughs, pros/cons, and deep diagnostics, see **[`docs/ALGORITHMS_DEEP_DIVE.md`](docs/ALGORITHMS_DEEP_DIVE.md)**.

### 1. Linear Regression (OLS Baseline) — [`scripts/linear_regression.py`](scripts/linear_regression.py)
- **Math:** Solves the Normal Equation $\hat{\boldsymbol{\beta}} = (\mathbf{X}^\top \mathbf{X})^{-1} \mathbf{X}^\top \mathbf{y}$ by minimizing MSE, with physical domain clipping $\hat{y} = \max(1.0, \mathbf{x}^\top \hat{\boldsymbol{\beta}})$.
- **Pros:** Exact deterministic optimum, 8 ms training, 1.1 KB size, fully readable equation (`ratio +0.949`, `rain +0.101`).
- **Cons:** Cannot bend around the `ratio ≈ 0.89` kink or model rain×ratio interactions; explodes linearly outside training bounds (`×6.13` at `demand=45, supply=6`).

### 2. Decision Tree Regression (CART — 🥇 Winner) — [`scripts/decision_tree.py`](scripts/decision_tree.py)
- **Math:** Recursively splits feature space to minimize weighted child MSE impurity $H(R_m) = \frac{1}{N_m}\sum_{i \in R_m}(y_i - \bar{y}_m)^2$, predicting leaf means with regularization (`max_depth=8, min_samples_leaf=20`).
- **Pros:** Best accuracy (`R² = 0.9739`, `RMSE = 0.0238`), captures sharp kinks & rain interactions natively, readable `if/then` rules, 72 ms training, 35 KB size, bounded safe extrapolation.
- **Cons:** Piecewise-constant step predictions; requires depth/leaf regularization to prevent overfitting.

### 3. Support Vector Regression (SVR, RBF Kernel) — [`scripts/svr.py`](scripts/svr.py)
- **Math:** Fits a smooth regression surface inside an $\epsilon$-insensitive tube ($\epsilon = 0.02$) using the Gaussian RBF kernel $K(x, x') = \exp(-\gamma\|x - x'\|^2)$ over standardized features with $C = 1.0$.
- **Pros:** Strictly smooth continuous curves, robust to observation noise, highest Acc@5% (`97.49%`) and lowest worst-case error (`0.1114`).
- **Cons:** Quadratic/cubic scaling (`241.6 s` training, `21,355` support vectors, `1.39 MB`), black-box interpretability, slightly blurs sharp transitions near `ratio ≈ 0.89`.

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
# Or with development/testing tools:
pip install -r requirements-dev.txt
```

### 2. Launch the Live Web GUI (Recommended)

**Flask Web Application (3-Model Coffee/Cream Studio — Light & Dark Mode):**
```bash
python app/flask_app.py --host 0.0.0.0 --port 5000
# Then open http://127.0.0.1:5000 in your browser
```

**Streamlit Interactive Dashboard (3-Model Comparison):**
```bash
streamlit run app/streamlit_app.py
```

### 3. Train, Evaluate, Tune, Plot & Predict from the Command Line
```bash
# Train all three standalone models (saves into models/)
python scripts/train_all.py

# Train any individual algorithm standalone
python scripts/linear_regression.py
python scripts/decision_tree.py
python scripts/svr.py

# Run full evaluation, hyperparameter grids & 4-fold chronological CV
python scripts/evaluate_all.py

# Regenerate all 22 color figures in docs/images/
python scripts/generate_plots.py

# Predict surge multipliers for custom zone conditions (all 3 models)
python scripts/predict.py --demand 18 --supply 10 --temp 13 --rain 1 --day fri
```

### 4. Run the Test Suite & Explore the Notebook
```bash
# Run full pytest suite (data, splits, metrics, models, pipeline, Flask API)
pytest -v

# Launch the executed Jupyter notebook
jupyter notebook notebooks/surge_pricing_ml_comparison.ipynb
```

---

## 📁 Repository Structure

```text
ML--project---SVM-SVR/
├── app/
│   ├── flask_app.py                # Live 3-model Flask Web App (factory + CLI)
│   ├── streamlit_app.py            # Live 3-model Streamlit dashboard
│   ├── templates/index.html        # Accessible English HTML UI + code viewer modal
│   └── static/                     # style.css (coffee/cream light & dark) + app.js
├── data/
│   └── pricing_dataset.csv         # 71,534 raw hourly observations (Jan 2023 clean panel)
├── docs/
│   ├── ALGORITHMS_DEEP_DIVE.md     # Math, code walkthroughs, pros/cons & winner verdict
│   ├── METHODOLOGY.md              # Leak-free chronological split, metrics & report alignment
│   ├── DATA_DICTIONARY.md          # Full raw schema, engineered features & valid bounds
│   ├── MODEL_CARD.md               # Production model card, failure modes & ethics
│   ├── VISUAL_STORYBOOK.md         # Complete visual gallery of all 22 figures & 4 screenshots
│   ├── images/                     # 22 high-DPI color PNG charts (fig01–fig17 + per-model bars)
│   ├── screenshots/                # 4 live high-DPI screenshots of running Flask GUI
│   └── results/                    # Saved CSV/JSON evaluation, CV, tuning & regime tables
├── models/
│   ├── linear_regression_model.pkl
│   ├── decision_tree_surge_model.joblib
│   └── svr_demand_surge_model.joblib
├── notebooks/
│   ├── surge_pricing_ml_comparison.ipynb   # Executed end-to-end 3-model notebook
│   └── original/                           # Preserved original Colab notebook
├── scripts/
│   ├── linear_regression.py        # Standalone OLS training & evaluation script
│   ├── decision_tree.py            # Standalone CART Decision Tree training & eval script
│   ├── svr.py                      # Standalone RBF-SVR training & eval script
│   ├── train_all.py / train.py     # Unified & backward-compatible model training CLI
│   ├── evaluate_all.py             # Full metrics, tuning & 4-fold chronological CV runner
│   ├── generate_plots.py           # Reproducible generator for all 22 color figures
│   ├── tune.py / predict.py        # Hyperparameter search & 3-model live prediction CLI
├── src/                            # Modular ML package (config, data, splits, metrics, models, pipeline, evaluate)
├── tests/                          # Comprehensive pytest suite (data, splits, metrics, models, pipeline, Flask)
├── .github/workflows/ci.yml        # Automated GitHub Actions CI (pytest + smoke test)
├── Makefile / pyproject.toml       # Developer shortcuts & project metadata
├── CONTRIBUTING.md / CHANGELOG.md  # Contribution guide & release history
└── README.md
```

---

## 📚 Documentation Hub

| Document | What You Will Learn |
|---|---|
| **[Algorithms Deep Dive](docs/ALGORITHMS_DEEP_DIVE.md)** | Exact mathematical derivations, code walkthroughs, pros, cons, bar charts, and winner verdict for Linear Regression, Decision Tree, and SVR. |
| **[Methodology & Report Alignment](docs/METHODOLOGY.md)** | Data cleaning, leak-free chronological splitting, all 12 evaluation metrics, regime error analysis, and fixes applied to the original project. |
| **[Visual Storybook](docs/VISUAL_STORYBOOK.md)** | All 22 color figures (mapped 1-to-1 with the original 23-page report `Surge_Pricing_ML_Report (1).pdf`) + all 4 live GUI screenshots. |
| **[Data Dictionary](docs/DATA_DICTIONARY.md)** | Complete schema of `pricing_dataset.csv`, engineered features, correlations, and safe extrapolation bounds. |
| **[Model Card](docs/MODEL_CARD.md)** | Responsible ML documentation: intended use, out-of-scope use, subgroup reliability, failure modes, and ethical guidelines. |
| **[Changelog](CHANGELOG.md)** | Summary of upgrades from `v1.0.0` to `v2.0.0`. |

---

## 📄 License

Released under the [MIT License](LICENSE). Built and maintained by [Antonyos-Farag](https://github.com/Antonyos-Farag).
