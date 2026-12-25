# Dataset Schema & Data Dictionary

This document describes the raw dataset (`data/pricing_dataset.csv`), the cleaning rules applied prior to modeling, and the six engineered input features shared across all three machine learning models and the web GUI.

---

## 1. Raw Dataset Overview (`data/pricing_dataset.csv`)

| Property | Value |
|---|---|
| **File path** | `data/pricing_dataset.csv` |
| **Raw rows** | `71,534` |
| **Clean rows (`>= 2023-01-01`)** | `71,499` (`35` legacy rows removed) |
| **Raw columns** | `12` (`11` predictors/metadata + `1` regression target) |
| **Missing values** | `0` across all columns |
| **Geographic coverage** | `257` unique `zone_id` values |
| **Temporal window (clean)** | `2023-01-01 00:00:00` → `2023-02-01 00:00:00` (`745` unique hours) |

### 1.1 Cleaning Rule: Removing Legacy Timestamp Rows
An audit of the raw `hour` column revealed `35` stray rows dated `2008-12-31` or late `2022` (e.g., `2008-12-31 23:00:00`, `2022-10-24 17:00:00`). Filtering strictly to `timestamp >= "2023-01-01"` ensures a continuous, uniform hourly panel covering January 2023.

---

## 2. Raw Column Dictionary

| Column Name | Data Type | Unit / Domain | Observed Range (Clean) | Role | Description |
|---|---|---|---|---|---|
| `hour` | `string` → `datetime64` | Hourly timestamp | `2023-01-01 00:00` – `2023-02-01 00:00` | Time index | Observation hour (ISO-like format). Parsed into `timestamp`. |
| `zone_id` | `string` / `int` | Categorical ID (`257` zones) | `0` – `256` (257 unique) | Spatial metadata | Urban ride-hailing zone identifier. |
| `demand` | `int64` | Ride requests / hour / zone | `1` – `699` (mean `42.89`, median `6`) | Raw predictor | Number of passenger ride requests in the zone during that hour. |
| `supply` | `int64` | Active drivers / hour / zone | `5` – `737` (mean `39.98`, median `5`) | Raw predictor | Number of available drivers in the zone during that hour. Strictly `> 0`. |
| `temp` | `float64` | Kelvin (`K`) | `270.02` – `304.95 K` | Raw predictor | Ambient air temperature in Kelvin. Converted to `temp_c = temp - 273.15`. |
| `rain` | `int64` | Binary `{0, 1}` | `0`: 43,551 (60.9%) · `1`: 27,948 (39.1%) | Raw predictor | Binary rain indicator (`1` = rainy, `0` = clear/dry). |
| `weather_main` | `string` | Weather label | Weather condition text | Dropped | Redundant with `rain` in modeling pipeline. |
| `demand_supply_ratio` | `float64` | Ratio (`demand / supply`) | `0.2000` – `1.8571` (mean `0.7879`) | Predictor | Pre-computed demand-to-supply ratio (verified exact `demand / supply`). |
| `is_rainy` | `int64` | Binary `{0, 1}` | Matches `rain` | Dropped | Duplicate indicator removed during cleaning. |
| `hour_of_day` | `int64` | Hour (`0` – `23`) | `0` – `23` | Metadata | Hour of the day. |
| `day_of_week` | `int64` | Day (`0` = Mon, `6` = Sun) | `0` – `6` | Raw predictor | Day of the week used to construct `is_weekend`. |
| `surge_multiplier_noisy` | `float64` | Fare multiplier (`×`) | `1.0000` – `1.7598` (mean `1.1102`) | **Target (`y`)** | Observed dynamic surge price multiplier (includes natural observation noise; floored at `1.0`). |

---

## 3. Descriptive Statistics (Clean Dataset, `n = 71,499`)

| Variable | Mean | Std | Min | 25% | 50% (Median) | 75% | Max | Corr. with Target (`r`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `demand` | 42.8919 | 72.9984 | 1 | 1 | 6 | 55 | 699 | +0.3040 |
| `supply` | 39.9801 | 66.3910 | 5 | 5 | 5 | 47 | 737 | +0.1918 |
| `demand_supply_ratio` | 0.7879 | 0.4689 | 0.2000 | 0.2000 | 0.8824 | 1.1538 | 1.8571 | **+0.7716** |
| `temp_c` (°C) | 13.7418 | 10.1842 | −3.1306 | 4.9032 | 13.4109 | 23.0920 | 31.8032 | −0.0083 |
| `rain` (`{0,1}`) | 0.3909 | 0.4880 | 0 | 0 | 0 | 1 | 1 | **+0.3339** |
| `surge_multiplier_noisy` | 1.1102 | 0.1483 | 1.0000 | 1.0000 | 1.0315 | 1.1861 | 1.7598 | **1.0000** |

### 3.1 Target Distribution Breakdown
- **Skewness / Kurtosis:** `+1.458` (right-skewed) / `+1.326`.
- **Exact Base Fare (`1.0000×`):** `28.54%` of all rows (`33.48%` when clear, `20.84%` when rainy, `47.50%` when `ratio ≤ 0.85`).
- **By Weather:**
  - Clear (`rain = 0`, `n = 43,551`): mean `1.0705`, std `0.1075`, median `1.0190`, max `1.5817`.
  - Rainy (`rain = 1`, `n = 27,948`): mean `1.1720`, std `0.1789`, median `1.1274`, max `1.7598`.
- **By Day Type:**
  - Weekday (`is_weekend = 0`, `n = 50,886`): mean `1.1081`, std `0.1474`.
  - Weekend (`is_weekend = 1`, `n = 20,613`): mean `1.1152`, std `0.1505`.

---

## 4. Engineered Modeling Features (`FEATURES`)

Implemented in `src/data.py` (`engineer_features()` and `build_feature_row()`):

| Feature | Type | Formula | Notes |
|---|---|---|---|
| `demand_supply_ratio` | `float64` | `demand / supply` | Primary nonlinear driver (`79.4%` importance in DT). |
| `rain` | `int64` (`0` or `1`) | Raw `rain` | Secondary driver (`20.5%` importance in DT). |
| `temp_c` | `float64` | `temp - 273.15` | Celsius temperature (`−3.13` to `31.80`). |
| `log_demand` | `float64` | `log(1 + demand)` | Log-compressed demand; corr `+0.5133` with target. |
| `log_supply` | `float64` | `log(1 + supply)` | Log-compressed supply; corr `+0.3723` with target. |
| `is_weekend` | `int64` (`0` or `1`) | `1 if day_of_week >= 5 else 0` | Saturday (`5`) and Sunday (`6`) = `1`. |

---

## 5. Valid Operational Bounds (Extrapolation Guardrails)

Defined in `src/config.py` (`TRAINING_BOUNDS`) and enforced by the Flask Web GUI (`app/flask_app.py`):

| Feature / Derived Input | Observed Valid Range in Training Data |
|---|---|
| `demand_supply_ratio` | `0.20` – `1.86` |
| `supply` | `≥ 5` active drivers |
| `demand` | `1` – `699` ride requests |
| `temp_c` | `−3.1°C` – `31.8°C` (warning outside `−5°C` – `35°C`) |
| `rain` | `0` or `1` |

Whenever live GUI inputs fall outside these bounds, the API returns an explicit **extrapolation warning** advising caution.
