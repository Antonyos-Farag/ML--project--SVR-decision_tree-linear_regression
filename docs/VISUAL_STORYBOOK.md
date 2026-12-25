# Visual Storybook: Figures & Live GUI Screenshots

Every chart in this repository was generated directly from `data/pricing_dataset.csv` and our trained models in `models/` via `scripts/generate_plots.py`. The first 15 figures correspond 1-to-1 with the figures of `Surge_Pricing_ML_Report (1).pdf` (upgraded to clean, high-DPI color visualizations), and Figures 16–17 plus the three per-algorithm bar charts extend the comparative analysis. All four GUI screenshots were captured live from the running Flask Web Application (`app/flask_app.py`).

---

## 1. Live Web GUI Screenshots (Captured from Running Flask App)

### Light Mode — Rainy Rush Hour & Live 3-Model Comparison
![GUI Light Mode](screenshots/gui_light_mode.png)

### Dark Mode — Weekend Peak & SVR Prediction
![GUI Dark Mode](screenshots/gui_dark_mode.png)

### Built-in Model Source Code Viewer (`< /> View model code`)
![GUI View Model Code](screenshots/gui_view_code.png)

### Real-Time Extrapolation Safety Warning (Demonstrating Linear Regression Blow-Up)
![GUI Extrapolation Warning](screenshots/gui_extrapolation_warning.png)

---

## 2. Problem Framing & System Architecture (PDF Figures 1–2)

### Figure 1 — Dynamic Surge Pricing Concept
![Figure 1 — Surge Pricing Concept](images/fig01_surge_concept.png)

### Figure 2 — End-to-End ML & Web Application Architecture
![Figure 2 — System Architecture](images/fig02_system_architecture.png)

---

## 3. Exploratory Data Analysis & Data Split (PDF Figures 3–5 + Heatmap)

### Figure 3 — EDA 4-Panel Overview (Target Distribution, Demand/Supply, Rain & Day-of-Week Effects)
![Figure 3 — EDA Overview](images/fig03_eda_overview.png)

### Figure 4 — Demand & Supply Impact on Surge Multiplier (Kinked Relationship)
![Figure 4 — Demand and Supply vs Surge](images/fig04_demand_supply_vs_surge.png)

### Figure 5 — Leak-Free Chronological 80/20 Train/Test Split
![Figure 5 — Chronological Split](images/fig05_chronological_split.png)

### Figure 5b — Feature Correlation Heatmap
![Figure 5b — Correlation Heatmap](images/fig05b_correlation_heatmap.png)

---

## 4. Algorithm Theory & Tuning Visuals (PDF Figures 6–9b + Per-Model Bar Charts)

### Figure 6 — Linear Regression Theory & Learned Feature Weights
![Figure 6 — Linear Regression Theory and Weights](images/fig06_linear_regression_theory_and_weights.png)

### Linear Regression — Dedicated Performance & Coefficient Bar Chart
![Bar Chart — Linear Regression](images/fig_bar_linear_regression.png)

### Figure 7 — Decision Tree CART Structure & Top Learned Splits
![Figure 7 — Decision Tree Theory and Splits](images/fig07_decision_tree_theory_and_splits.png)

### Decision Tree — Dedicated Performance & Feature Importance Bar Chart
![Bar Chart — Decision Tree](images/fig_bar_decision_tree.png)

### Figure 8 — Support Vector Regression (SVR) $\epsilon$-Tube Intuition
![Figure 8 — SVR Epsilon Tube](images/fig08_svr_epsilon_tube.png)

### Figure 9 — SVR Hyperparameter Grid Search Heatmap (`C × ε`)
![Figure 9 — SVR Tuning Heatmap](images/fig09_svr_tuning_heatmap.png)

### Figure 9b — Decision Tree Regularization Grid Search Heatmap (`max_depth × min_samples_leaf`)
![Figure 9b — Decision Tree Tuning](images/fig09b_decision_tree_tuning.png)

### SVR — Dedicated Performance & Diagnostics Bar Chart
![Bar Chart — SVR](images/fig_bar_svr.png)

---

## 5. Comprehensive Model Evaluation & Winner Verdict (PDF Figures 10–14 & New Figures 16–17)

### Figure 10 — Head-to-Head Model Comparison Bar Charts (R², RMSE, MAE, Acc@5%, Surge Detection)
![Figure 10 — Model Comparison Bars](images/fig10_model_comparison_bars.png)

### Figure 11 — Predicted vs. Actual Surge Multiplier Parity Plots (All 3 Models)
![Figure 11 — Predicted vs Actual](images/fig11_predicted_vs_actual.png)

### Figure 12 — Residual Error Distributions (All 3 Models)
![Figure 12 — Residual Distributions](images/fig12_residual_distributions.png)

### Figure 13 — Feature Importance & Influence Comparison Across Models
![Figure 13 — Feature Importance Comparison](images/fig13_feature_importance_comparison.png)

### Figure 14 — Daily Temporal Stability (Holdout Week) & Surge Detection Accuracy
![Figure 14 — Temporal Stability and Surge Detection](images/fig14_temporal_stability_and_surge_detection.png)

### Figure 16 — Learned Surge Curves Across Demand/Supply Ratio (Clear vs. Rain)
![Figure 16 — Learned Surge Curves](images/fig16_learned_surge_curves.png)

### Figure 17 — Accuracy vs. Computational Efficiency Trade-Off
![Figure 17 — Accuracy vs Efficiency Trade-Off](images/fig17_accuracy_vs_efficiency_tradeoff.png)

---

## 6. Web Application Architecture (PDF Figure 15)

### Figure 15 — Flask 3-Model Live Inference Architecture
![Figure 15 — Flask Architecture](images/fig15_flask_architecture.png)
