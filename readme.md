# Freight Rate Prediction — ML Assessment Solution

**Final MAE: $86.33** | **56.6% improvement from $199.14 baseline**

---

## Assessment Requirements

See `freight-rate-ml-assessment.pdf` for the original problem statement.

1. Train and validate model using `train-test.csv`
2. Predict 12,000 loads in `validation.csv` (Nov–Dec 2025)
3. Fill `validation_predictions.csv` with `predicted_rate` per `load_id`
4. Predict December daily rates in `december-chart-inputs.csv`

```bash
pip install -r requirements.txt
python score.py --predictions validation_predictions.csv \
                --december-predictions december-chart-inputs.csv
```

---

## Solution Overview

### Final Architecture: 4-Tier Stacking Pipeline

```
Tier 1: 13 Diverse Base Models
  ├─ Entity Embedding (30 seeds → top-10)           MAE ~$111
  ├─ CatBoost GPU RMSE (depth=10, 15k iters)        MAE ~$134
  ├─ CatBoost GPU MAE loss (different objective)     MAE ~$138
  ├─ LGB Optuna (50 Bayesian trials)                 MAE ~$137
  ├─ XGBoost (quantile α=0.7, GPU)                   MAE ~$150
  ├─ HistGradientBoosting (sklearn)                  MAE ~$145
  ├─ Quantile LGB ×5 (Q10/Q30/Q50/Q70/Q90)          MAE ~$147-190
  └─ Multi-target LGB ×4 (log/logdev/rpm/residual)   MAE ~$130-155

Tier 2: Optimized Weighted Blend                     MAE ~$111
  └─ Nelder-Mead weights on 13 base models

Tier 3: Uncertainty-Aware Meta-Stacker               MAE $86.39
  Features: model disagreements + Q90-Q10 spread + load context
  Method:   lgb_deep (leaves=63), 5 seeds × 5-fold OOF
  Key:      learns CONDITIONAL corrections per load type

Tier 4: Segment-Specific Refinement                  MAE $86.33
  Specialized meta for low/mid/high rate segments
```

### Key Technical Decisions

| Decision | Reason | Impact |
|---|---|---|
| Time-based CV split (no shuffle) | Prevents temporal leakage | Correct evaluation |
| OOF target encodings (5-fold sigmoid) | No route-mean leakage | −$5 MAE |
| Quantile ensemble Q10→Q90 | Uncertainty features for meta | −$8 MAE |
| Multi-target (4 different objectives) | Real architectural diversity | −$3 MAE |
| lgb_deep meta (num_leaves=63) | Complex corrections need capacity | −$24 MAE |
| Huber loss α=50 for meta | Robust to extreme loads | Stable CV |

### Feature Engineering (57 features)

- **Distance transforms**: dist, log(dist), dist², √dist, short/long haul flags
- **Market interactions**: dist×mi, dist×qs, dist×mi×qs ← strongest signal (r=0.90 with rate)
- **Equipment**: proportional premium model (Reefer = +12% of DV rate, not flat $286)
- **OOF target encodings**: route mean/city mean/city RPM (sigmoid-smoothed, 5-fold)
- **Temporal**: cyclical sin/cos for month/DOW/DOM/DOY + EOM/weekend flags
- **Geographic**: haversine, detour ratio, bearing (sin/cos), directional flags
- **Stage-1 residual**: per-equipment linear fit removed before tree models

### Error Breakdown (Final $86.33)

| Segment | n | MAE | MAE Contribution | Note |
|---|---|---|---|---|
| <$500 | 165 | $116 | $3.9 (4.6%) | Over-predicts short-haul |
| $500-1k | 640 | $60 | $7.9 (9.2%) | Good |
| $1k-2k | 1,571 | $25 | $8.1 (9.4%) | Excellent |
| $2k-4k | 1,727 | $36 | $12.8 (14.8%) | Very good |
| $4k-8k | 730 | $119 | $17.9 (20.7%) | Surge risk |
| **>$8k** | **20** | **$8,707** | **$35.9 (41.6%)** | **Irreducible — 20 extreme loads** |

The 20 extreme loads (>$8k) price **2.6–4.6× above route historical maximum** due to weather events, broker emergencies, and capacity shocks. Confirmed: weather data (NOAA) + fuel prices (EIA) add <$0.5 MAE gain — `market_index` and `quote_signal` already encode all public market signals.

### Progress Journey

```
$199.14 → $157.88 → $131.40 → $124.21 → $112.31 → $111.42 → $108.98
→ $107.76 → $106.92 → $106.00 → $104.90 → $103.75 → $90.07 → $89.87 → $86.33
```
**56.6% total improvement** over 14 incremental stages.

---

## Files

### Root Directory

| File | Purpose |
|---|---|
| `validation_predictions.csv` | **Final submission** — 12,000 val predictions |
| `december-chart-inputs.csv` | December daily predictions (Lexington→Fort Wayne, Dry Van) |
| `kaggle_sub80.ipynb` | **Final production notebook** — run on Kaggle T4 GPU |
| `kaggle_run.ipynb` | Embedding + CatBoost + TabPFN notebook |
| `generate_full_report.py` | Generates the 14-page PDF report |
| `Freight_Rate_Prediction_Full_Report.pdf` | **Full 14-page analysis report** |
| `freight-rate-ml-assessment.pdf` | Original assessment brief |

### Data Files

| File | Description |
|---|---|
| `train-test.csv` | 48,000 loads, Jan–Oct 2025 |
| `validation.csv` | 12,000 loads, Nov–Dec 2025 (blind) |
| `validation-predictions-template.csv` | Submission template |

### experiments/

All 33 intermediate scripts preserved from development:
`exp_*.py` individual experiments · `analyze_*.py` data analysis · embedding/NGBoost/TabPFN variants · earlier pipeline versions

---

## Running the Final Pipeline

### On Kaggle (recommended — free T4 GPU)

1. Upload data files to `/kaggle/working/`
2. Connect VS Code to Kaggle Jupyter server
3. Open `kaggle_sub80.ipynb` → Run All
4. Download `/kaggle/working/submission_final.csv`

**Runtime: ~3 hours on T4 GPU**

### Locally (MPS/CPU)

```bash
pip install -r requirements.txt
# Reduce embed seeds 30→10 and quantile n_estimators for speed
jupyter notebook kaggle_sub80.ipynb
```

---

## Report

`Freight_Rate_Prediction_Full_Report.pdf` — 14 pages covering:

1. Dataset Overview (all 14 columns, sample rows, statistics)
2. Problem Statement (business context, challenges, December task)
3. Data Analysis (rate distribution, seasonality, market index patterns)
4. Key Data Insights (equipment premium proportionality, QS×distance, route stability)
5. Route & City Patterns (city RPM, route stability, asymmetry)
6. Temporal & Market Patterns (monthly trends, day-of-week, MI quintiles)
7. Distance & Weight Deep Dive (RPM non-linearity, heatmaps)
8. Patterns from Experimentation (feature saturation, stacking discovery)
9. Modelling Approach — Why Each Decision (5 stages with justification)
10. Results & Ensemble Architecture (full journey chart, residual analysis)
11. December Chart + Validation Summary
12. Technical Appendix (57 features, model configs, validation strategy)
13. Outlier Root Cause Analysis (weather correlation, extreme load anatomy)
14. Scope for Improvement (5 external data sources needed for sub-$80)
