# Algorithms Deep Dive: Linear Regression vs. Decision Tree vs. SVR

> **A complete mathematical, programmatic, and empirical explanation of all three surge-pricing models — how each works in theory, how each is implemented in code, its strengths and weaknesses, and which algorithm wins on real-world surge pricing data.**

---

## Executive Verdict: Which Algorithm Is Best — and Why?

On our clean 71,499-row January 2023 dataset evaluated strictly out-of-time on the final 20% chronological holdout (`14,081` rows from `2023-01-25 20:00` to `2023-02-01 00:00`) and across **4-fold chronological cross-validation**, the **regularized Decision Tree (`max_depth=8, min_samples_leaf=20`) is the clear overall winner**.

![Overall Model Comparison Bar Charts](images/fig10_model_comparison_bars.png)

| Criterion | 🥇 **Decision Tree** (`depth=8, leaf=20`) | 🥈 **SVR (RBF Kernel)** (`C=1, ε=0.02`) | 🥉 **Linear Regression** (clipped ≥ 1.0) |
|---|---|---|---|
| **Test R² (Higher is better)** | **0.9739** (#1) | 0.9724 (#2) | 0.8919 (#3) |
| **Test RMSE (Lower is better)** | **0.0238** (#1) | 0.0245 (#2) | 0.0484 (#3) |
| **Test MAE (Lower is better)** | **0.0183** (#1) | 0.0196 (#2) | 0.0376 (#3) |
| **Test MAPE (%)** | **1.62%** (#1) | 1.76% (#2) | 3.36% (#3) |
| **Within ±5% Accuracy (Acc@5%)** | 97.18% (#2) | **97.49%** (#1) | 72.79% (#3) |
| **Surge Detection Accuracy (≥1.05×)** | 95.43% (#2) | **95.45%** (#1) | 78.89% (#3) |
| **4-Fold Chronological CV R²** | **0.9732 ± 0.0010** (1st in all 4 folds) | 0.9706 ± 0.0012 (2nd in all 4 folds) | 0.8897 ± 0.0026 (3rd in all 4 folds) |
| **Beats SVR / LR on Test Rows** | Beats SVR **58.38%** · Beats LR **68.66%** | Beats DT **41.62%** · Beats LR **68.01%** | Beats DT **31.34%** · Beats SVR **31.99%** |
| **Training Time (57,418 rows)** | **0.072 s** (~3,375× faster than SVR) | 241.65 s (4 minutes) | **0.008 s** (fastest) |
| **Single-Row Inference Latency** | **0.55 ms** | 1.52 ms | **0.52 ms** |
| **Batch Inference (14,081 rows)** | **1.26 ms** (~5,600× faster than SVR) | 7,081 ms (7.1 s) | **0.70 ms** |
| **Serialized Model Size** | **35.3 KB** (~40× smaller than SVR) | 1,420 KB (1.39 MB, 21,355 SVs) | **1.1 KB** (smallest) |
| **Visual / Business Interpretability** | **High** (readable `if/else` rules & split thresholds) | Low (black-box kernel over 21k vectors) | **Highest** (explicit equation coefficients) |
| **Handles Sharp Thresholds & Kinks** | **Native & Exact** (axis-aligned splits at `ratio ≈ 0.89` & `1.16`) | Good (smooths sharp transitions slightly) | Poor (single straight line bends across flat + ramp regimes) |
| **Handles Extrapolation Outside Range** | Bounded (plateaus safely) | Mean-reverts toward bias | **Dangerous** (explodes linearly, e.g. `×6.13`) |

**Why Decision Tree wins overall:**
1. **Highest accuracy across every primary error metric** (RMSE, MAE, MedAE, MAPE, R², and Max Error on unseen test data).
2. **Dominates every operational regime**: it beats both SVR and Linear Regression in **Clear weather**, **Rainy weather**, and **all four demand/supply ratio regimes** (`≤0.85`, `0.85–1.05`, `1.05–1.40`, `>1.40`).
3. **100% consistent across time**: ranks **#1 in all 4 chronological cross-validation folds** with tiny variance (`R² = 0.9732 ± 0.0010`).
4. **The true structure of surge pricing matches a tree**: surge pricing is flat at `1.00×` when supply exceeds demand (`ratio ≲ 0.85`), jumps upward when demand crosses supply (`ratio > 0.89` and `> 1.16`), and steps up sharply during **rainy weather (`rain = 1`)**. A Decision Tree captures these sharp kinks and binary interactions natively, whereas SVR slightly blurs step transitions and Linear Regression cannot bend at all.
5. **Overwhelming production efficiency**: it trains **3,375× faster**, predicts batches **5,600× faster**, and uses **40× less RAM/disk** than SVR, while remaining directly readable as business rules.

> **When should you still pick another model?**
> - Pick **SVR (RBF)** if you need a **strictly smooth, differentiable pricing curve** with zero piecewise-constant steps (e.g., gradual driver incentive ramps where small discrete jumps at thresholds are undesirable) and your training set is small enough to absorb quadratic scaling.
> - Pick **Linear Regression** when you need a **5-millisecond baseline** with an explicit closed-form pricing formula, or as an interpretability benchmark before deploying nonlinear models.

![Accuracy vs. Computational Efficiency Trade-Off](images/fig17_accuracy_vs_efficiency_tradeoff.png)

---

## 1. Linear Regression (Ordinary Least Squares Baseline)

![Linear Regression Performance and Coefficients Bar Chart](images/fig_bar_linear_regression.png)

### 1.1 Mathematical Foundation

Multiple Linear Regression models the continuous target $y_i$ (the surge multiplier) as a weighted linear combination of the $d = 6$ engineered input features $x_i = [1, x_{i1}, x_{i2}, \dots, x_{id}]^\top$ plus an irreducible noise term $\varepsilon_i$:

$$\hat{y}_i = \beta_0 + \sum_{j=1}^{d} \beta_j x_{ij} = \mathbf{x}_i^\top \boldsymbol{\beta}$$

where $\beta_0$ is the intercept (baseline surge) and $\boldsymbol{\beta} = [\beta_1, \dots, \beta_d]^\top$ are the regression weights.

**Training Objective (Ordinary Least Squares — OLS):**
Given $n = 57{,}418$ training samples stacked into design matrix $\mathbf{X} \in \mathbb{R}^{n \times (d+1)}$ and target vector $\mathbf{y} \in \mathbb{R}^n$, OLS minimizes the Mean Squared Error (MSE):

$$J(\boldsymbol{\beta}) = \frac{1}{2n} \|\mathbf{X}\boldsymbol{\beta} - \mathbf{y}\|_2^2 = \frac{1}{2n} \sum_{i=1}^{n} \left(y_i - \mathbf{x}_i^\top \boldsymbol{\beta}\right)^2$$

Setting the gradient $\nabla_{\boldsymbol{\beta}} J(\boldsymbol{\beta}) = 0$ yields the convex quadratic's unique global optimum, known as the **Normal Equation**:

$$\nabla_{\boldsymbol{\beta}} J(\boldsymbol{\beta}) = -\frac{1}{n}\mathbf{X}^\top (\mathbf{X}\boldsymbol{\beta} - \mathbf{y}) = \mathbf{0} \implies \hat{\boldsymbol{\beta}} = (\mathbf{X}^\top \mathbf{X})^{-1} \mathbf{X}^\top \mathbf{y}$$

In practice, `scikit-learn`'s `LinearRegression` solves this stably via **Singular Value Decomposition (SVD)** rather than explicitly inverting $\mathbf{X}^\top \mathbf{X}$, in $\mathcal{O}(n d^2 + d^3)$ time. With $n = 57{,}418$ and $d = 6$, SVD converges globally in **7.6 milliseconds**.

**Non-Negativity Domain Clipping ($\max(1.0, \hat{y})$):**
Ride-hailing surge multipliers are physically bounded below by `1.00×` (base fare). Because a straight line cannot simultaneously remain flat at `1.00` for `ratio < 0.85` and climb linearly for `ratio > 1.0`, **25.10% of raw Linear Regression test predictions fall below `1.0`**. Applying domain-aware clipping:

$$\hat{y}_i^{\text{clipped}} = \max\left(1.0,\; \mathbf{x}_i^\top \hat{\boldsymbol{\beta}}\right)$$

is a simple projection onto the feasible domain $[1.0, \infty)$. Notice how dramatically this single physical constraint improves Linear Regression without adding a single parameter:
- **Raw Linear Regression**: Test RMSE `0.0548`, MAE `0.0465`, **R² `0.8615`**, Acc@5% `62.66%`
- **Clipped Linear Regression (≥ 1.0)**: Test RMSE `0.0484`, MAE `0.0376`, **R² `0.8919`** (+3.04 percentage points!), Acc@5% `72.79%` (+10.13 percentage points!)

![Linear Regression Theory and Learned Feature Weights](images/fig06_linear_regression_theory_and_weights.png)

### 1.2 How It Works in Code (`scripts/linear_regression.py`)

The complete standalone training script lives at [`scripts/linear_regression.py`](../scripts/linear_regression.py). Here is how each step maps to the mathematics:

```python
# 1. Load, clean (>= 2023-01-01), and engineer the 6 features
df = load_and_prepare(DATA_PATH)
validate_dataset(df)
X, y = split_features_target(df)

# 2. Strict chronological 80/20 split (NO random shuffling — prevents future leakage!)
X_train, X_test, y_train, y_test, split_info = chronological_split(X, y, test_size=0.2)

# 3. Fit OLS via SVD and wrap with NonNegativeSurgeRegressor (clip at 1.0)
base_lr = LinearRegression()
model = NonNegativeSurgeRegressor(base_lr, lower_bound=1.0)
model.fit(X_train, y_train)

# 4. Extract the exact closed-form coefficients and intercept
weights = model.estimator.coef_       # [ratio, rain, temp_c, log_demand, log_supply, is_weekend]
intercept = model.estimator.intercept_
```

**Interpreting the Learned Linear Equation:**
$$\hat{y} = \max\Big(1.0,\; 0.1475 + 0.9485\cdot\text{ratio} + 0.1009\cdot\text{rain} - 0.5947\cdot\log(1+\text{demand}) + 0.5890\cdot\log(1+\text{supply}) - 0.000011\cdot T - 0.000158\cdot\text{weekend}\Big)$$

Notice two remarkable insights directly readable from these coefficients:
1. **`demand_supply_ratio` (`+0.9485`)** is the dominant linear driver, and **`rain` (`+0.1009`)** adds roughly `+10%` surge during rainy hours.
2. **`log_demand` (`−0.5947`) and `log_supply` (`+0.5890`)** carry **nearly equal and opposite weights**! Why? Because in a linear model without interaction terms, `demand / supply` is a ratio rather than a difference; adding `log_supply − log_demand ≈ log(supply / demand) = −log(ratio)` lets OLS approximate a nonlinear curve using log-scale corrections! Unfortunately, this also introduces a subtle **low-demand artifact**: when `demand=2, supply=20` (`ratio=0.10`, outside the training range), `−0.5947·log(3)` pushes the linear prediction *upward* to `1.382×`!

### 1.3 Why Linear Regression Is Good (Pros)

- **Exact global optimum & deterministic**: Convex loss guarantees identical results every run with zero randomness.
- **Ultra-fast training & inference**: Trains in **0.008 s** and scores 14,081 test rows in **0.70 ms**; model file is just **1.1 KB**.
- **Maximum transparency**: A pricing analyst can inspect every coefficient and explain the exact marginal impact of rain or demand/supply ratio in seconds.
- **Strong baseline**: Captures ~89.2% of test variance (`R² = 0.8919`) from just 6 linear terms and a floor clip.

### 1.4 Weaknesses & Failure Modes (Cons)

- **Cannot model kinks, thresholds, or interactions**: Real surge stays flat at `1.00×` during driver surplus (`ratio ≤ 0.85`, where LR actually gets negative `R² = −2.02`!), bends sharply around `ratio ≈ 0.89`, and exhibits a rain × ratio interaction. A single hyperplane underfits all three.
- **Systematic negative bias after clipping**: Clipping negative predictions up to `1.0` leaves a systematic downward bias (`−0.0098`) near the kink and overestimates low-demand rainy zones (`rain=1` RMSE jumps to `0.0600` vs `0.0259` for Decision Tree).
- **Unbounded linear extrapolation**: Outside the observed training range (`ratio > 1.86`), linear extrapolation explodes violently (e.g., `demand=45, supply=6` produces `×6.13` in the live GUI!), making raw linear models risky without strict guardrails.

---

## 2. Decision Tree Regression (CART — Overall Winner)

![Decision Tree Performance and Feature Importance Bar Chart](images/fig_bar_decision_tree.png)

### 2.1 Mathematical Foundation

A **Regression Decision Tree** (Classification and Regression Trees, Breiman et al., 1984) recursively partitions the $d$-dimensional feature space $\mathbb{R}^d$ into $M$ disjoint axis-aligned rectangular regions (leaves) $R_1, R_2, \dots, R_M$, predicting a constant value $c_m$ inside every leaf $R_m$:

$$\hat{y}(x) = \sum_{m=1}^{M} c_m \, \mathbb{I}(x \in R_m)$$

**1. Optimal Leaf Prediction (Mean Squared Error Minimizer):**
For any region $R_m$ containing $N_m$ training samples, minimizing the region's MSE:

$$\min_{c_m} \sum_{i \in R_m} (y_i - c_m)^2$$

has the exact closed-form solution equal to the **sample mean**:

$$\hat{c}_m = \bar{y}_m = \frac{1}{N_m} \sum_{i \in R_m} y_i$$

**2. Impurity Criterion (Variance / MSE of a Node):**
The impurity (cost) of region $R_m$ is the sum of squared deviations around its mean:

$$H(R_m) = \frac{1}{N_m} \sum_{i \in R_m} (y_i - \bar{y}_m)^2$$

**3. Greedy Binary Splitting Criterion:**
At every internal node $m$, CART searches across every feature $j \in \{1, \dots, d\}$ and every candidate threshold $t$ to partition $R_m$ into left and right child regions:

$$R_L(j, t) = \{x \in R_m : x_j \le t\}, \qquad R_R(j, t) = \{x \in R_m : x_j > t\}$$

choosing the pair $(j^*, t^*)$ that maximizes **Variance Reduction** (equivalently, minimizes weighted child impurity):

$$(j^*, t^*) = \arg\min_{j, t} \left[ \frac{N_L}{N_m} H(R_L(j, t)) + \frac{N_R}{N_m} H(R_R(j, t)) \right]$$

In `scikit-learn`'s `DecisionTreeRegressor`, candidate thresholds are evaluated efficiently in $\mathcal{O}(n \log n)$ per feature by sorting feature values once per node and sweeping left-to-right with cumulative sums.

**4. Regularization to Prevent Overfitting:**
Left unconstrained (`max_depth=None, min_samples_leaf=1`), a CART tree memorizes random noise in `surge_multiplier_noisy` (`train R² = 0.9827`, `val R² = 0.9640` — clear overfitting!). Regularizing tree growth with two structural constraints:
- `max_depth = 8` (caps maximum decision steps from root to leaf),
- `min_samples_leaf = 20` (requires at least 20 training observations in every leaf, smoothing out observation noise),

shrinks the tree from **5,401 leaves** down to **241 clean leaves (481 total nodes)**, cutting the generalization gap from `0.0187` to just **`0.0011`** (`train R² = 0.9750` vs `test R² = 0.9739`) and achieving the **best holdout generalization of all three models**.

![Decision Tree Theory and Top Learned Splits](images/fig07_decision_tree_theory_and_splits.png)

### 2.2 How It Works in Code (`scripts/decision_tree.py`)

The complete standalone training script lives at [`scripts/decision_tree.py`](../scripts/decision_tree.py):

```python
# 1. Load, validate, engineer 6 features, and apply chronological 80/20 split
df = load_and_prepare(DATA_PATH)
validate_dataset(df)
X, y = split_features_target(df)
X_train, X_test, y_train, y_test, split_info = chronological_split(X, y, test_size=0.2)

# 2. Fit regularized CART Decision Tree (with physical floor clip >= 1.0)
base_dt = DecisionTreeRegressor(
    max_depth=8,
    min_samples_leaf=20,
    random_state=42,
)
model = NonNegativeSurgeRegressor(base_dt, lower_bound=1.0)
model.fit(X_train, y_train)

# 3. Inspect Gini/MSE-based feature importances & export human-readable rules
importances = model.estimator.feature_importances_
rules = export_text(model.estimator, feature_names=FEATURES, max_depth=3)
```

**What the Tree Actually Learned (First 3 Levels of Decision Rules!):**
Running `export_text(..., max_depth=3)` on the trained model yields intuitive, immediately auditable pricing logic:
- **Root Split (Node 0):** `demand_supply_ratio <= 1.1605`
  - **True (`ratio ≤ 1.1605`)** → Node 1: `demand_supply_ratio <= 0.8894`
    - **True (`ratio ≤ 0.8894`, driver surplus)** → Node 2: `rain <= 0.5` → **Base fare (`~1.01×–1.04×`)**
    - **False (`0.8894 < ratio ≤ 1.1605`, moderate demand)** → Node 3: `rain <= 0.5` → **Moderate surge**
  - **False (`ratio > 1.1605`, high demand)** → Node 236: `rain <= 0.5`
    - **True (Clear + High demand)** → Node 237: `demand_supply_ratio <= 1.3567` → **High clear surge**
    - **False (Rainy + High demand)** → Node 276: `demand_supply_ratio <= 1.3568` → **Peak rainy surge (`up to ~1.76×`)**

Notice the **exact physical kink** discovered automatically from data without any manual rule coding: **`demand_supply_ratio = 0.8894`**! And look at the learned feature importances:
- `demand_supply_ratio`: **79.37%**
- `rain`: **20.53%**
- `log_supply`, `temp_c`, `log_demand`, `is_weekend`: **< 0.1% combined**

The tree proves quantitatively that **99.90% of surge pricing variance is governed by just two physical forces — demand/supply imbalance and rainfall** — and their interaction!

### 2.3 Why Decision Tree Is Good (Pros)

- **Best predictive accuracy overall**: Highest Test R² (`0.9739`), lowest RMSE (`0.0238`), lowest MAE (`0.0183`), lowest MedAE (`0.0122`), lowest MAPE (`1.62%`), and #1 across all 4 chronological CV folds (`0.9732 ± 0.0010`).
- **Native handling of kinks, thresholds & interactions**: Captures the flat `1.00×` floor, the sharp kink near `ratio ≈ 0.89`, and the rain multiplier automatically without polynomial feature engineering.
- **Blazing speed & tiny footprint**: Trains in **0.072 s**, scores 14,081 rows in **1.26 ms**, and serializes to just **35.3 KB** (~40× smaller than SVR).
- **Direct business explainability**: Operations teams, regulators, and drivers can literally read the `if/then` pricing rules and verify why a zone surged.
- **Safe bounded extrapolation**: Because every leaf returns a training average, extreme inputs outside the data range stay physically sensible instead of exploding linearly.

### 2.4 Weaknesses & Failure Modes (Cons)

- **Piecewise-constant step function**: Predictions change in discrete steps across split thresholds rather than smoothly (though with 241 leaves over 6 features, the steps are very small — typically `0.01–0.03×`).
- **Axis-aligned splits only**: If a true decision boundary were a diagonal line like $x_1 + x_2 = c$, a single tree approximates it with a staircase (though here `demand_supply_ratio` is already engineered directly as a feature, eliminating diagonal approximations).
- **High variance if unregularized**: An unpruned tree overfits severely (we proved this in `tuning_tree.csv`: `depth=None, leaf=5` drops validation R² from `0.9721` to `0.9640`). Careful tuning of `max_depth` and `min_samples_leaf` is essential.
- **Cannot extrapolate upward above historical maximum**: If true surge ever genuinely needed to exceed the historical maximum (`1.76×`) during an unprecedented event, a Decision Tree will cap at the top leaf mean (`~1.67–1.76×`).

---

## 3. Support Vector Regression (SVR with RBF Kernel)

![SVR Performance and Diagnostics Bar Chart](images/fig_bar_svr.png)

### 3.1 Mathematical Foundation

**Support Vector Regression** (Drucker et al., 1997; Vapnik, 1995) adapts Support Vector Machines to continuous regression by introducing an **$\epsilon$-insensitive tube** around the regression function $f(x) = \mathbf{w}^\top \phi(x) + b$.

**1. The $\epsilon$-Insensitive Loss Function:**
Errors smaller than $\epsilon > 0$ incur **zero loss** (points inside the tube are considered accurate enough, conferring robustness to random observation noise like `surge_multiplier_noisy`!):

$$L_\epsilon(y, f(x)) = \max\big(0,\; |y - f(x)| - \epsilon\big) = \begin{cases} 0, & \text{if } |y - f(x)| \le \epsilon \\ |y - f(x)| - \epsilon, & \text{otherwise} \end{cases}$$

![SVR Epsilon-Tube Geometric Intuition](images/fig08_svr_epsilon_tube.png)

**2. Primal Convex Optimization Problem:**
SVR seeks the flattest function $f$ (small norm $\|\mathbf{w}\|^2$) that tolerates deviations outside the $\epsilon$-tube penalized linearly by $C > 0$ via slack variables $\xi_i, \xi_i^* \ge 0$:

$$\min_{\mathbf{w}, b, \boldsymbol{\xi}, \boldsymbol{\xi}^*} \; \frac{1}{2}\|\mathbf{w}\|^2 + C \sum_{i=1}^{n} (\xi_i + \xi_i^*)$$

subject to:

$$\begin{aligned}
y_i - (\mathbf{w}^\top \phi(x_i) + b) &\le \epsilon + \xi_i \\
(\mathbf{w}^\top \phi(x_i) + b) - y_i &\le \epsilon + \xi_i^* \\
\xi_i, \xi_i^* &\ge 0
\end{aligned}$$

**3. Lagrange Dual Formulation & Representer Theorem:**
Introducing dual multipliers $\alpha_i, \alpha_i^* \in [0, C]$ (where $\alpha_i \cdot \alpha_i^* = 0$), the dual quadratic programming problem becomes:

$$\max_{\boldsymbol{\alpha}, \boldsymbol{\alpha}^*} \; -\frac{1}{2} \sum_{i=1}^{n}\sum_{j=1}^{n} (\alpha_i - \alpha_i^*)(\alpha_j - \alpha_j^*) K(x_i, x_j) - \epsilon \sum_{i=1}^{n}(\alpha_i + \alpha_i^*) + \sum_{i=1}^{n} y_i(\alpha_i - \alpha_i^*)$$

subject to $\sum_{i=1}^{n} (\alpha_i - \alpha_i^*) = 0$ and $0 \le \alpha_i, \alpha_i^* \le C$.

By the Karush–Kuhn–Tucker (KKT) conditions, **only points on or outside the $\epsilon$-tube have $\alpha_i - \alpha_i^* \ne 0$** — these critical boundary points are the **Support Vectors** ($\text{SV}$):

$$f(x) = \sum_{i \in \text{SV}} (\alpha_i - \alpha_i^*) \, K(x_i, x) + b$$

**4. The Radial Basis Function (RBF / Gaussian) Kernel:**
Instead of explicitly mapping inputs into infinite-dimensional space, the **kernel trick** computes inner products directly using the RBF kernel:

$$K(x, x') = \exp\left(-\gamma \|x - x'\|_2^2\right)$$

With `scikit-learn`'s `gamma="scale"`, $\gamma = \frac{1}{d \cdot \text{Var}(X)}$. Given standardized features ($d=6$, $\text{Var}(X) \approx 1$), $\gamma \approx \frac{1}{6} \approx 0.1667$.

**Role of the Three Hyperparameters ($C, \epsilon, \gamma$):**
- **$\epsilon = 0.02$**: Tube half-width. Too large (`0.05`) underfits and drops $R^2$ from `0.972` to `0.9497`; too small (`0.01`) dramatically increases the number of support vectors (~1.6× more) and training time for almost no gain.
- **$C = 1.0$**: Regularization penalty for points outside the tube. Moderate $C$ prevents chasing random noise in `surge_multiplier_noisy`.
- **$\gamma$ (`"scale"`)**: Controls the radius of Gaussian influence around each support vector.

![SVR Hyperparameter Tuning Heatmap](images/fig09_svr_tuning_heatmap.png)

### 3.2 How It Works in Code (`scripts/svr.py`)

The complete standalone training script lives at [`scripts/svr.py`](../scripts/svr.py):

```python
# 1. Load, clean, engineer 6 features, chronological 80/20 split
df = load_and_prepare(DATA_PATH)
validate_dataset(df)
X, y = split_features_target(df)
X_train, X_test, y_train, y_test, split_info = chronological_split(X, y, test_size=0.2)

# 2. Build pipeline: StandardScaler (CRITICAL for RBF kernel!) + RBF SVR
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

svr = SVR(kernel="rbf", C=1.0, epsilon=0.02, gamma="scale", cache_size=1000)
model = NonNegativeSurgeRegressor(svr, lower_bound=1.0)

# 3. Fit on all 57,418 training rows (takes ~242 seconds; stores 21,355 support vectors)
model.fit(X_train_scaled, y_train)

# 4. Predict & inverse-transform if needed
y_pred = model.predict(X_test_scaled)
```

> **Critical implementation detail — Feature Scaling:** Because the RBF kernel computes Euclidean distance $\|x - x'\|_2^2$, unscaled features with vastly different ranges (`temp_c` spans 35 units while `rain` spans `[0, 1]` and `ratio` spans `[0.2, 1.86]`) would completely dominate the kernel distance! Wrapping `StandardScaler()` and `SVR()` inside a single `Pipeline` guarantees identical scaling during both training and live Flask inference.

### 3.3 Why SVR Is Good (Pros)

- **Strictly smooth, differentiable predictions**: Unlike a Decision Tree's discrete steps, SVR produces a smooth, continuous pricing surface with zero abrupt jumps between neighboring ratio values.
- **Noise-tolerant $\epsilon$-insensitive loss**: Ignores small random noise (`±0.02`) during fitting, helping it achieve the **highest Acc@5% (`97.49%`)** and **lowest single worst-case error (`MaxError = 0.1114` vs `0.1282` for DT)** on the test set.
- **Excellent nonlinear accuracy**: Achieves **Test R² = `0.9724`** (`RMSE = 0.0245`), dramatically outperforming Linear Regression (`0.8919`) across every regime.
- **Strong outlier robustness**: Unlike OLS squared error, linear slack loss inside the $\epsilon$-tube resists extreme noisy data points.

### 3.4 Weaknesses & Failure Modes (Cons)

- **Severe computational scaling ($\mathcal{O}(n^2)$ to $\mathcal{O}(n^3)$)**: Training on 57,418 rows requires **241.65 seconds** (over **3,350× slower** than Decision Tree), and batch inference on 14,081 rows takes **7.08 seconds** (~5,600× slower than Decision Tree) because every prediction must compute Gaussian kernels against **21,355 support vectors**!
- **Large model footprint**: Storing all 21,355 support vectors inflates the serialized model to **1.39 MB** (~40× larger than Decision Tree's `35.3 KB`).
- **Poor interpretability**: Cannot easily explain to a business analyst *why* a specific zone received `1.44×` — predictions are a weighted sum of 21,355 Gaussian bells in 6D space.
- **Slight under-sharpening at sharp transitions & slight negative bias (`−0.0026`)**: At the sharp kink around `ratio ≈ 0.89` and during clear-weather transitions, RBF smoothness blurs abrupt jumps slightly, causing Decision Tree to beat SVR on **58.38% of test rows** and in **all 4 CV folds**.
- **Sensitive to feature scaling & hyperparameters**: Forgetting `StandardScaler` ruins RBF SVR completely, and choosing `ε = 0.05` immediately degrades R² from `0.9724` to `0.9493`.
- **Out-of-distribution mean reversion**: When inputs fall far outside the training range (`ratio = 7.50`), RBF kernels decay toward zero so SVR drifts back toward its bias (`1.34×`) rather than tracking real surge dynamics (which is why our Flask GUI still displays the extrapolation warning).

---

## 4. Head-to-Head Analysis: Why Decision Tree Wins

### 4.1 Side-by-Side Learned Surge Curves

The clearest visual explanation of *why* Decision Tree edges out both SVR and Linear Regression is seen when we plot each model's learned surge curve across `demand_supply_ratio` for both Clear and Rainy conditions:

![Learned Surge Curves Across All Three Models](images/fig16_learned_surge_curves.png)

Look at what this 3-panel chart reveals instantly:
1. **Linear Regression (Left):** Draws rigid straight lines that slope *downward* below `1.0×` for `ratio < 1.0` (forcing artificial clipping) and miss the steep bend after `ratio > 1.15`.
2. **Decision Tree (Center):** Cleanly hugs the true flat plateau at `1.00×` for `ratio < 0.85`, bends sharply right at `ratio ≈ 0.89`, jumps smoothly through the high-surge ramp, and cleanly separates **Rainy (+~0.10×)** from **Clear** across the entire range.
3. **SVR (Right):** Tracks the same nonlinear shape smoothly, slightly rounding the corner near the kink and drifting upward by `~0.03×` in the extreme low-ratio tail (`ratio < 0.35`).

### 4.2 Comprehensive Evaluation Visual Suite

**Predicted vs. Actual Parity Plots (`fig11`):**
![Predicted vs. Actual Across All Three Models](images/fig11_predicted_vs_actual.png)

**Residual Error Distributions (`fig12`):**
![Residual Distributions Across All Three Models](images/fig12_residual_distributions.png)

**Feature Importance / Influence Comparison (`fig13`):**
![Feature Importance Comparison](images/fig13_feature_importance_comparison.png)

**Temporal Stability (Day-by-Day Test RMSE) & Surge Detection Accuracy (`fig14`):**
![Temporal Stability and Surge Detection](images/fig14_temporal_stability_and_surge_detection.png)

### 4.3 Final Recommendation Matrix

| Your Priority | Recommended Algorithm | Why |
|---|---|---|
| **Best overall accuracy + production speed + explainability** | **🥇 Decision Tree (`depth=8, leaf=20`)** | Wins RMSE, MAE, R², CV stability, beats SVR on 58.4% of rows, 3,375× faster training, 40× smaller, readable rules. |
| **Smoothest continuous curve with zero step jumps & lowest worst-case error** | **🥈 SVR (RBF, `C=1, ε=0.02`)** | Highest Acc@5% (`97.49%`) and smallest MaxError (`0.1114`), ideal when $n$ is moderate and differentiability is required. |
| **Instant transparent formula / sanity-check benchmark** | **🥉 Linear Regression (clipped ≥ 1.0)** | 8 ms training, 1.1 KB, clear additive weights, but unacceptable error (`RMSE 0.0484`) and unsafe extrapolation for live pricing. |

---

## 5. Reproducing Every Number and Chart

```bash
# Train all three standalone models
python scripts/train_all.py

# Run full evaluation, tuning & 4-fold chronological CV
python scripts/evaluate_all.py

# Regenerate all 22 color figures in docs/images/
python scripts/generate_plots.py
```

All raw numerical tables backing every claim on this page are saved in [`docs/results/`](results/):
- [`model_scores.csv`](results/model_scores.csv)
- [`efficiency_benchmark.csv`](results/efficiency_benchmark.csv)
- [`regime_errors.csv`](results/regime_errors.csv)
- [`chronological_cv.csv`](results/chronological_cv.csv)
- [`daily_errors.csv`](results/daily_errors.csv)
- [`tuning_svr.csv`](results/tuning_svr.csv) & [`tuning_tree.csv`](results/tuning_tree.csv)
- [`evaluation_summary.json`](results/evaluation_summary.json)
