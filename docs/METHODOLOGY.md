# Machine Learning Methodology & Evaluation Protocol

This document details the complete machine learning engineering methodology behind the **Urban Ride-Hailing Surge Pricing ML** repository — from raw data cleaning and leak-free chronological validation to feature engineering, evaluation metrics, hyperparameter tuning, and alignment with the original 23-page project report (`Surge_Pricing_ML_Report (1).pdf`).

---

## 1. Problem Framing

In urban ride-hailing platforms (such as Uber, Careem, or DiDi), **dynamic surge pricing** adjusts the fare multiplier $y \in [1.0, \infty)$ in each geographic zone and hour to balance passenger ride requests (**demand**) against active nearby drivers (**supply**) while responding to exogenous shocks such as **rain**.

**Supervised Regression Objective:**
Given observed zone-hour features $\mathbf{x} \in \mathbb{R}^6$, learn a predictive mapping $f: \mathbb{R}^6 \to [1.0, \infty)$ that estimates the realized surge multiplier `surge_multiplier_noisy` accurately, reliably across weather and demand regimes, and fast enough for real-time serving.

![Why Dynamic Surge Pricing Matters](images/fig01_surge_concept.png)

![End-to-End System Architecture](images/fig02_system_architecture.png)

---

## 2. Data Cleaning & Exploratory Data Analysis (EDA)

### 2.1 Raw Dataset Audit (`data/pricing_dataset.csv`)
- **Raw observations:** `71,534` rows, `12` columns, `0` missing values.
- **Temporal anomaly caught during audit:** Timestamps span `2008-12-31 23:00:00` to `2023-02-01 00:00:00`, but only **`35` stray legacy rows** exist before `2023-01-01` (scattered in 2008 and late 2022). Removing rows with `timestamp < 2023-01-01` yields a clean, continuous, dense **1-month hourly panel**:
  - **Clean rows:** `71,499`
  - **Date range:** `2023-01-01 00:00:00` to `2023-02-01 00:00:00` (`745` unique hours)
  - **Spatial coverage:** `257` distinct urban zones
  - **Target (`surge_multiplier_noisy`):** mean `1.1102`, std `0.1483`, median `1.0315`, min `1.0000`, max `1.7598`, right-skewed (`skewness = +1.458`, `kurtosis = +1.326`), with **`28.54%` of all zone-hours at exact base fare `1.00×`**.

### 2.2 Key Empirical Findings from EDA

![Exploratory Data Analysis Overview](images/fig03_eda_overview.png)

![Demand and Supply vs. Surge Multiplier](images/fig04_demand_supply_vs_surge.png)

![Feature Correlation Heatmap](images/fig05b_correlation_heatmap.png)

1. **Strong kinked relationship between `demand_supply_ratio` and surge:** Pearson correlation with target is **`r = +0.7716`**. When `ratio ≤ 0.85`, surge stays flat near `1.00×` (`47.5%` are exactly `1.0000`). Above `ratio ≈ 0.89`, surge rises sharply and nonlinearly up to `1.76×`.
2. **Strong rainfall amplification (`r = +0.3339`):**
   - Clear hours (`rain = 0`, `n = 43,551`): mean surge **`1.0705`** (std `0.1075`, max `1.5817`, `33.48%` exact `1.0`).
   - Rainy hours (`rain = 1`, `n = 27,948`): mean surge **`1.1720`** (std `0.1789`, max `1.7598`, only `20.84%` exact `1.0`) — nearly **+10% higher average surge** and substantially higher volatility!
3. **Temperature (`temp_c`, `r = −0.0083`) and weekend indicator (`is_weekend`, `r = +0.0218`)** have very weak linear correlation with surge (weekday mean `1.1081` vs weekend mean `1.1152`). Keeping them in the shared 6-feature set ensures strict comparability with the original report while allowing nonlinear models to quantify their true near-zero predictive value explicitly.

---

## 3. Strict Chronological Split (Preventing Temporal Leakage)

A common mistake in time-indexed ML projects is applying a random `train_test_split`. In hourly urban mobility data, adjacent hours in the same zone are strongly autocorrelated — randomly splitting allows the model to see `14:00` and `16:00` in training while predicting `15:00` in testing, producing overly optimistic scores.

**Our Leak-Free Protocol:**
1. Sort all `71,499` observations strictly by `timestamp`.
2. Split **by unique chronological hour** at the 80th percentile (`2023-01-25 20:00:00`):
   - **Training set (`80.3%`, `57,418` rows):** `2023-01-01 00:00:00` → `2023-01-25 19:00:00`
   - **Holdout Test set (`19.7%`, `14,081` rows):** `2023-01-25 20:00:00` → `2023-02-01 00:00:00`
3. Every hour stays strictly intact on one side of the cutoff, simulating true real-world deployment where future surge pricing must be predicted from historical data only.

![Chronological Train/Test Split](images/fig05_chronological_split.png)

**Leak-Free Hyperparameter Tuning & Cross-Validation:**
- **Tuning split:** Inside the training window (`Jan 01 00:00` → `Jan 25 19:00`), the SVR (`C, ε`) and Decision Tree (`max_depth, min_samples_leaf`) grids are evaluated on the **last 20% of the training window** (`Jan 21` → `Jan 25 19:00`), keeping the final `Jan 25 20:00` → `Feb 01` test set **100% untouched during model selection**.
- **4-Fold Expanding-Window Chronological Cross-Validation:** To verify stability beyond a single split, we also evaluate all three models across 4 strictly forward-in-time expanding folds (`docs/results/chronological_cv.csv`), where Fold 4 is the exact final holdout test set.

---

## 4. Shared 6-Feature Engineering Pipeline

All three models (`scripts/linear_regression.py`, `scripts/decision_tree.py`, `scripts/svr.py`), the CLI (`scripts/predict.py`), and both web apps (`app/flask_app.py`, `app/streamlit_app.py`) share **one single source of truth** (`src/data.py`):

| # | Feature | Formula / Source | Rationale |
|---|---|---|---|
| 1 | `demand_supply_ratio` | `demand / supply` | Core economic driver of surge imbalance (`r = +0.772`). |
| 2 | `rain` | Binary `{0, 1}` | Captures weather shock and driver-supply friction (`r = +0.334`). |
| 3 | `temp_c` | `temp − 273.15` | Converts raw Kelvin temperature to Celsius (`−3.1°C` to `31.8°C`). |
| 4 | `log_demand` | `log(1 + demand)` | Compresses heavy-tailed ride counts (`1` to `699`). |
| 5 | `log_supply` | `log(1 + supply)` | Compresses heavy-tailed driver counts (`5` to `737`). |
| 6 | `is_weekend` | `1 if day_of_week >= 5 else 0` | Captures weekday/weekend behavioral shifts (`0 = Mon..Sun = 6`). |

**Domain Floor Clipping (`≥ 1.0`):** Because surge pricing cannot legally drop below base fare (`1.00×`), deployed predictions are clipped via $\hat{y} = \max(1.0, f(\mathbf{x}))$. In evaluation tables (`model_scores.csv`), we report **both raw and clipped** metrics for Linear Regression so the exact impact of clipping is transparent.

---

## 5. Evaluation Metrics

We evaluate every model across **12 complementary metrics** computed in `src/metrics.py`:

| Metric | Formula | Interpretation |
|---|---|---|
| **MSE** | $\frac{1}{n}\sum (y_i - \hat{y}_i)^2$ | Mean squared error (primary loss minimized by OLS & CART). |
| **RMSE** | $\sqrt{\text{MSE}}$ | Error in original multiplier units (e.g., `0.0238` ≈ `2.4%` multiplier error). |
| **MAE** | $\frac{1}{n}\sum |y_i - \hat{y}_i|$ | Average absolute error in multiplier units, robust to outliers. |
| **MedAE** | $\text{median}(|y_i - \hat{y}_i|)$ | Typical (50th percentile) prediction error. |
| **Max Error** | $\max_i |y_i - \hat{y}_i|$ | Worst-case single-row error on the test set. |
| **R² Score** | $1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$ | Fraction of variance explained (can be negative in narrow regimes). |
| **Adjusted R²** | $1 - (1 - R^2)\frac{n-1}{n-d-1}$ | Complexity-adjusted coefficient of determination. |
| **Explained Variance (EVS)** | $1 - \frac{\text{Var}(y - \hat{y})}{\text{Var}(y)}$ | Measures residual variance unexplained by the model. |
| **MAPE (%)** | $\frac{100}{n}\sum \left|\frac{y_i - \hat{y}_i}{y_i}\right|$ | Mean absolute percentage error (`y_i ≥ 1.0`, so never divides by zero). |
| **Acc@5% (%)** | $\frac{100}{n}\sum \mathbb{I}\left(\frac{|y_i - \hat{y}_i|}{y_i} \le 0.05\right)$ | Business metric: % of zone-hour forecasts within ±5% of actual surge. |
| **Surge Detection (%)** | $100 \cdot \text{Accuracy}\big((y_i \ge 1.05),\; (\hat{y}_i \ge 1.05)\big)$ | Operational metric: binary classification accuracy of triggering surge (`≥ 1.05×`) vs normal fare (`< 1.05×`). |
| **Mean Bias** | $\frac{1}{n}\sum (\hat{y}_i - y_i)$ | Systematic over- (`+`) or under- (`−`) prediction drift. |

**Paired Win Rate:** On the `14,081` holdout test rows, we also compute the exact head-to-head percentage of rows where $|y_i - \hat{y}_i^{(A)}| < |y_i - \hat{y}_i^{(B)}|$:
- **Decision Tree beats SVR on `58.38%`** of test rows (SVR wins `41.62%`).
- **Decision Tree beats Linear Regression on `68.66%`** of test rows.
- **SVR beats Linear Regression on `68.01%`** of test rows.

---

## 6. Comprehensive Error Analysis & Model Verification

### 6.1 Subgroup & Regime Breakdown (`docs/results/regime_errors.csv`)
We evaluate RMSE across **Weather** (`Clear` vs `Rain`) and **4 Demand/Supply Ratio Regimes**:

| Dimension | Regime | Test Rows | Linear Reg (clipped) RMSE | **Decision Tree RMSE** | SVR (RBF) RMSE | Best Model |
|---|---|---:|---:|---:|---:|---|
| **Weather** | Clear (`rain = 0`) | 8,678 | 0.0395 | **0.0224** | 0.0234 | **Decision Tree** |
| **Weather** | Rain (`rain = 1`) | 5,403 | 0.0600 | **0.0259** | 0.0261 | **Decision Tree** |
| **Ratio** | Surplus (`≤ 0.85`) | 6,487 | 0.0400 (`R² = −2.02`) | **0.0182** | 0.0196 | **Decision Tree** |
| **Ratio** | Kink (`0.85–1.05`) | 3,030 | 0.0464 | **0.0242** | 0.0248 | **Decision Tree** |
| **Ratio** | Moderate (`1.05–1.40`) | 3,103 | 0.0582 | **0.0296** | 0.0298 | **Decision Tree** |
| **Ratio** | High Surge (`> 1.40`) | 1,461 | 0.0620 | **0.0301** | 0.0302 | **Decision Tree** |

> **Why is `R²` lower (`0.37`) inside the `Surplus (≤ 0.85)` slice?** Because inside that narrow slice, the true surge multiplier barely varies around `1.00–1.03` (tiny target variance $\text{Var}(y)$!), so even a tiny absolute error `RMSE = 0.0182` divides by a very small denominator. **RMSE (`0.0182`)** is the proper metric inside low-variance slices — and Decision Tree wins it cleanly!

### 6.2 Day-by-Day Temporal Stability (`docs/results/daily_errors.csv`)
Across all 6 full holdout days (`Jan 26` through `Jan 31`), Decision Tree maintains remarkably flat daily RMSE between **`0.0232` and `0.0245`** with zero drift or weekend degradation (`Sat Jan 28: 0.0234`, `Sun Jan 29: 0.0232`), beating SVR on **every single day**.

---

## 7. What Was Fixed and Upgraded vs. the Original Codebase & Report

During our full audit of the uploaded files (`app.py`, `app.js`, `index.html`, `style.css`, `linear_regression.py`, `decision_tree.py`, `svr.py`, and `Surge_Pricing_ML_Report (1).pdf`), we identified and resolved several real engineering issues:

1. **Three separate incompatible training scripts → Unified `src/` package + standalone scripts:**
   - Previously, `linear_regression.py` ran on an 8,000-row random split without saving a model, `decision_tree.py` ran on a random `train_test_split` (temporal leakage!) without regularizing depth, and `svr.py` trained only SVR with hardcoded paths.
   - Now, **all three standalone scripts** (`scripts/linear_regression.py`, `scripts/decision_tree.py`, `scripts/svr.py`) use the exact same clean data loader, chronological 80/20 split, physical floor clipping (`≥ 1.0`), full evaluation metrics, and save all three models into `models/`.
2. **Fixed severe Decision Tree overfitting:** Unconstrained depth overfit noisy surge labels (`val R² = 0.9640`); tuning `max_depth=8, min_samples_leaf=20` lifted holdout test R² to **`0.9739`** (making Decision Tree the #1 model!).
3. **Upgraded Web GUI from 1 model (SVR only) → Live 3-Model Studio (`app/flask_app.py`):**
   - Replaced hardcoded SVR-only inference with simultaneous live predictions from **Decision Tree, SVR, and Linear Regression** (updating in <2 ms via fast DT/LR even without waiting 7s for SVR!).
   - Fixed Windows OpenBLAS thread crashes (`OPENBLAS_NUM_THREADS=1`), added input validation & extrapolation safety warnings, added 3 quick scenario presets, preserved the coffee/cream light & dark themes and syntax-highlighted `< /> View model code` modal across all 3 algorithms, and kept a 100% English interface.
4. **Recreated and expanded all 15 figures of `Surge_Pricing_ML_Report (1).pdf`:**
   - Every figure from the 23-page report (EDA, chronological split, LR/DT/SVR theory, tuning heatmaps, parity plots, residuals, feature importance, temporal stability, Flask architecture) has been rebuilt as high-DPI, colorblind-friendly color charts in `docs/images/`, PLUS new per-model bar charts (`fig_bar_*.png`), Decision Tree tuning (`fig09b`), learned surge curves (`fig16`), and accuracy-vs-efficiency trade-off (`fig17`).
