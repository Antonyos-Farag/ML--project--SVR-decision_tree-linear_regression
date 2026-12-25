# Model Card: Urban Ride-Hailing Surge Pricing Models

Following industry best practices for transparent ML reporting (Mitchell et al., *Model Cards for Model Reporting*, 2019), this card documents the intended use, quantitative performance, failure modes, and ethical considerations of the three trained surge-pricing models in this repository.

---

## 1. Model Details

| Model Artifact | Algorithm & Hyperparameters | Training Rows | Model Size | Primary Role |
|---|---|---:|---:|---|
| `models/decision_tree_surge_model.joblib` | CART `DecisionTreeRegressor(max_depth=8, min_samples_leaf=20, random_state=42)` + clip `≥ 1.0` | 57,418 | 35.3 KB | **Recommended primary production model** |
| `models/svr_demand_surge_model.joblib` | `StandardScaler` + `SVR(kernel="rbf", C=1.0, epsilon=0.02, gamma="scale")` + clip `≥ 1.0` | 57,418 | 1,420.3 KB | **Secondary smooth-curve model** |
| `models/linear_regression_model.pkl` | OLS `LinearRegression()` + clip `≥ 1.0` | 57,418 | 1.1 KB | **Transparent interpretable baseline** |

- **Framework:** Python 3.10+, `scikit-learn`, `pandas`, `numpy`, `Flask` / `Streamlit`.
- **Owner:** `Antonyos-Farag/ML--project---SVM-SVR`.
- **License:** MIT License.

---

## 2. Intended Use & Out-of-Scope Use

### 2.1 Intended Use
- **Educational & research benchmark** comparing parametric (Linear Regression), tree-based (Decision Tree), and kernel-based (RBF-SVR) regression on realistic urban mobility data.
- **Interactive surge estimation dashboard** (Flask & Streamlit GUIs) allowing analysts to explore how demand, supply, weather, and day of week jointly affect surge multipliers.
- **Offline pricing decision-support** estimating expected surge multipliers within validated operating bounds.

### 2.2 Out-of-Scope Use (Do NOT Use For)
- **Unattended high-stakes live fare charging without human/business guardrails:** Predictions should always be combined with regulatory surge caps, minimum driver supply checks, and fairness audits.
- **Extreme out-of-distribution events:** City-wide emergencies, severe flooding, multi-day transit shutdowns, or `demand / supply > 1.86` (models are trained on January 2023 data capped around `1.76×`).
- **Different cities or currencies without retraining:** Models are calibrated to the `pricing_dataset.csv` distribution and must be retrained before deploying to another city or ride-hailing network.

---

## 3. Training & Evaluation Data

- **Source dataset:** `data/pricing_dataset.csv` (`71,499` clean hourly zone observations from `2023-01-01 00:00` to `2023-02-01 00:00` across `257` zones; `35` legacy rows prior to 2023 removed).
- **Split strategy:** Strictly chronological 80/20 split at `2023-01-25 20:00:00`:
  - **Train:** `57,418` rows (`Jan 01 00:00` → `Jan 25 19:00`)
  - **Holdout Test:** `14,081` rows (`Jan 25 20:00` → `Feb 01 00:00`)
- **Features (6):** `demand_supply_ratio`, `rain`, `temp_c`, `log_demand`, `log_supply`, `is_weekend`.
- **Target:** `surge_multiplier_noisy` (range `1.00` – `1.76`, mean `1.1102`).

---

## 4. Quantitative Performance (Holdout Test Set, `n = 14,081`)

| Model | Test R² | RMSE | MAE | MedAE | Max Error | MAPE (%) | Acc@5% (%) | Surge Det. (%) | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mean Baseline | −0.0000 | 0.1474 | 0.1187 | 0.1089 | 0.6182 | 10.23% | 14.44% | 43.19% | −0.0009 |
| Linear Reg (raw) | 0.8615 | 0.0548 | 0.0465 | 0.0429 | 0.1906 | 4.24% | 62.66% | 78.89% | −0.0008 |
| Linear Reg (clipped) | 0.8919 | 0.0484 | 0.0376 | 0.0319 | 0.1882 | 3.36% | 72.79% | 78.89% | −0.0098 |
| **Decision Tree** | **0.9739** | **0.0238** | **0.0183** | **0.0122** | 0.1282 | **1.62%** | 97.18% | 95.43% | **−0.00002** |
| **SVR (RBF)** | 0.9724 | 0.0245 | 0.0196 | 0.0187 | **0.1114** | 1.76% | **97.49%** | **95.45%** | −0.0026 |

### Subgroup & Regime Reliability
- **Weather fairness:** Decision Tree maintains nearly identical low error in Clear (`RMSE = 0.0224`) and Rainy (`RMSE = 0.0259`) conditions, avoiding the steep rainy-weather degradation seen in Linear Regression (`RMSE = 0.0600`).
- **Demand/supply regimes:** Decision Tree outperforms both SVR and Linear Regression in all 4 regimes (`≤0.85`, `0.85–1.05`, `1.05–1.40`, `>1.40`).
- **Temporal consistency:** Decision Tree ranks #1 in all 4 expanding-window chronological CV folds (`R² = 0.9732 ± 0.0010`).

---

## 5. Known Limitations, Failure Modes & Mitigations

| Failure Mode | Affected Models | Observed Behavior | Built-In Mitigation |
|---|---|---|---|
| **Out-of-distribution linear blow-up** | Linear Regression | At `demand=45, supply=6` (`ratio=7.50`), predicts `×6.13`! | Flask GUI triggers an explicit orange **Extrapolation Warning** whenever `ratio` is outside `[0.20, 1.86]`, `supply < 5`, or `temp_c` outside `[−5, 35]`. |
| **Low-demand log artifact** | Linear Regression | At `demand=2, supply=20` (`ratio=0.10`), predicts `×1.38` despite huge driver surplus! | Extrapolation warning triggers (`ratio < 0.20`); Decision Tree predicts accurate `×1.01`. |
| **Boundary smoothing / mean reversion** | SVR (RBF) | Very high ratios (`>1.86`) decay toward the global bias (`~1.34×`). | Extrapolation warning triggers; production systems should enforce explicit domain caps. |
| **Ceiling cap during unprecedented shocks** | Decision Tree | Cannot predict above historical maximum leaf mean (`~1.67×`) even if true surge exceeded `1.76×`. | Documented explicitly; retrain with seasonal/emergency data or combine with rule-based overrides. |
| **Weekend/temperature non-importance** | All 3 models | `temp_c` and `is_weekend` contribute `<0.1%` importance in DT/SVR for this January dataset. | Reported transparently in feature importance charts rather than hiding unused features. |

---

## 6. Ethical & Societal Considerations

Dynamic ride-hailing pricing directly affects rider affordability and driver earnings. When deploying surge pricing models in production:
1. **Transparency:** Inform users clearly when surge pricing is active and cap maximum multipliers during public emergencies or severe weather events.
2. **Geographic Equity:** Audit error distributions across low-income vs. high-income zones to avoid systematically over-predicting surge in underserved neighborhoods.
3. **Privacy:** All features in this repository are **zone-aggregate hourly counts** (demand count, supply count, weather) — **zero personally identifiable information (PII)** is used or stored.
