# =============================================================================
# FREIGHT RATE PREDICTION — FULL ML PIPELINE
# Spotter Assessment | Jan–Oct 2025 train, Nov–Dec 2025 test
# =============================================================================

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

from sklearn.linear_model import LinearRegression, Ridge, Lasso, HuberRegressor
from sklearn.ensemble import (
    RandomForestRegressor, ExtraTreesRegressor,
    GradientBoostingRegressor, VotingRegressor, StackingRegressor,
    BaggingRegressor
)
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score
import xgboost as xgb
import lightgbm as lgb

Path("outputs").mkdir(exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# 1. DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 70)
print("1. LOADING DATA")
print("=" * 70)

df       = pd.read_csv("train-test.csv")
val      = pd.read_csv("validation.csv")
dec_in   = pd.read_csv("december-chart-inputs.csv")
tmpl     = pd.read_csv("validation-predictions-template.csv")

for d in [df, val, dec_in]:
    d["date"] = pd.to_datetime(d["date"])

print(f"Train rows : {len(df):,}   ({df['date'].min().date()} → {df['date'].max().date()})")
print(f"Val rows   : {len(val):,}  ({val['date'].min().date()} → {val['date'].max().date()})")
print(f"Dec rows   : {len(dec_in)}")


# ─────────────────────────────────────────────────────────────────────────────
# 2. DATA CLEANING
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("2. DATA CLEANING")
print("=" * 70)

def clean(df_in: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
    df_c = df_in.copy()

    # Fix negative weights (sign error) — keep NaN as NaN for now
    df_c["weight"] = df_c["weight"].abs()

    # Fill missing weight: median per equipment type
    for eq in df_c["equipment"].unique():
        mask = (df_c["equipment"] == eq) & df_c["weight"].isna()
        med  = df_c.loc[df_c["equipment"] == eq, "weight"].median()
        df_c.loc[mask, "weight"] = med

    # Fill missing market_index: daily mean from available rows in same dataset,
    # falling back to monthly mean
    if "market_index" in df_c.columns:
        daily_mean   = df_c.groupby("date")["market_index"].transform("mean")
        monthly_mean = df_c.groupby(df_c["date"].dt.month)["market_index"].transform("mean")
        df_c["market_index"] = df_c["market_index"].fillna(daily_mean).fillna(monthly_mean)

    return df_c

df  = clean(df,  is_train=True)
val = clean(val, is_train=False)

print(f"After cleaning — train NaN: {df[['weight','market_index']].isna().sum().to_dict()}")
print(f"After cleaning — val NaN  : {val[['weight','market_index']].isna().sum().to_dict()}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("3. FEATURE ENGINEERING")
print("=" * 70)

# --- City/route encoders fit on TRAIN only ---
all_cities  = pd.concat([df["pickup"], df["delivery"]]).unique()
city_le     = LabelEncoder().fit(all_cities)

def route_freq_map(df_train):
    freq = (df_train["pickup"] + "→" + df_train["delivery"]).value_counts()
    return freq.to_dict()

route_freq = route_freq_map(df)

# Target-encode route: mean posted_rate per route (train only, avoid leakage)
route_mean = df.groupby(df["pickup"] + "→" + df["delivery"])["posted_rate"].mean().to_dict()
global_rate_mean = df["posted_rate"].mean()

def add_features(df_in: pd.DataFrame,
                 city_le,
                 route_freq: dict,
                 route_mean: dict,
                 global_rate_mean: float,
                 dec_market_index: pd.Series = None) -> pd.DataFrame:
    d = df_in.copy()

    # ── Temporal ──
    d["month"]     = d["date"].dt.month
    d["dow"]       = d["date"].dt.dayofweek          # 0=Mon
    d["dom"]       = d["date"].dt.day
    d["week"]      = d["date"].dt.isocalendar().week.astype(int)
    d["is_weekend"]= (d["dow"] >= 5).astype(int)
    d["month_sin"] = np.sin(2 * np.pi * d["month"] / 12)
    d["month_cos"] = np.cos(2 * np.pi * d["month"] / 12)
    d["dow_sin"]   = np.sin(2 * np.pi * d["dow"] / 7)
    d["dow_cos"]   = np.cos(2 * np.pi * d["dow"] / 7)

    # ── Distance transforms ──
    d["log_dist"]  = np.log1p(d["distance"])
    d["dist_sq"]   = d["distance"] ** 2

    # ── Equipment dummies ──
    d["eq_Reefer"]  = (d["equipment"] == "Reefer").astype(int)
    d["eq_Flatbed"] = (d["equipment"] == "Flatbed").astype(int)

    # ── Market-signal interactions ──
    if "market_index" in d.columns and dec_market_index is None:
        mi = d["market_index"]
    elif dec_market_index is not None:
        mi = dec_market_index
    else:
        mi = pd.Series(np.ones(len(d)), index=d.index)

    qs = d["quote_signal"] if "quote_signal" in d.columns else pd.Series(np.full(len(d), 2.06), index=d.index)

    d["dist_x_mkt"]     = d["distance"] * mi
    d["dist_x_sig"]     = d["distance"] * qs
    d["dist_x_mkt_sig"] = d["distance"] * mi * qs
    d["market_index"]   = mi
    d["quote_signal"]   = qs

    # ── Geographic ──
    d["pickup_enc"]   = city_le.transform(d["pickup"].where(d["pickup"].isin(city_le.classes_), city_le.classes_[0]))
    d["delivery_enc"] = city_le.transform(d["delivery"].where(d["delivery"].isin(city_le.classes_), city_le.classes_[0]))

    # ── Route features ──
    d["route_key"]  = d["pickup"] + "→" + d["delivery"]
    d["route_freq"] = d["route_key"].map(route_freq).fillna(0)
    d["route_mean"] = d["route_key"].map(route_mean).fillna(global_rate_mean)

    return d


df  = add_features(df,  city_le, route_freq, route_mean, global_rate_mean)
val = add_features(val, city_le, route_freq, route_mean, global_rate_mean)

FEATURE_COLS = [
    "distance", "log_dist", "dist_sq",
    "weight",
    "market_index", "quote_signal",
    "dist_x_mkt", "dist_x_sig", "dist_x_mkt_sig",
    "eq_Reefer", "eq_Flatbed",
    "month", "dow", "dom", "week", "is_weekend",
    "month_sin", "month_cos", "dow_sin", "dow_cos",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "pickup_enc", "delivery_enc",
    "route_freq", "route_mean",
]

print(f"Feature count: {len(FEATURE_COLS)}")
print(f"Features     : {FEATURE_COLS}")


# ─────────────────────────────────────────────────────────────────────────────
# 4. TRAIN / VALIDATION SPLIT  (time-based — simulate real deployment)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("4. TIME-BASED TRAIN / VAL SPLIT")
print("=" * 70)

# Train on Jan–Sep, hold-out Oct (same temporal gap as Nov–Dec test set)
cutoff      = pd.Timestamp("2025-10-01")
train_mask  = df["date"] < cutoff
val_mask    = df["date"] >= cutoff

X_train = df.loc[train_mask, FEATURE_COLS].values
y_train = df.loc[train_mask, "posted_rate"].values
X_val   = df.loc[val_mask,   FEATURE_COLS].values
y_val   = df.loc[val_mask,   "posted_rate"].values

print(f"Train split : {train_mask.sum():,} rows  (Jan–Sep 2025)")
print(f"Val split   : {val_mask.sum():,} rows  (Oct 2025 hold-out)")


# ─────────────────────────────────────────────────────────────────────────────
# 5. EVALUATION HELPER
# ─────────────────────────────────────────────────────────────────────────────
def evaluate(name, model, X_tr, y_tr, X_vl, y_vl):
    model.fit(X_tr, y_tr)
    p = model.predict(X_vl)
    mae  = mean_absolute_error(y_vl, p)
    rmse = np.sqrt(mean_squared_error(y_vl, p))
    r2   = r2_score(y_vl, p)
    mape = np.mean(np.abs((y_vl - p) / y_vl)) * 100
    print(f"  {name:<35}  MAE={mae:>8.2f}  RMSE={rmse:>9.2f}  R²={r2:.4f}  MAPE={mape:.2f}%")
    return {"name": name, "model": model, "MAE": mae, "RMSE": rmse, "R2": r2, "MAPE": mape,
            "preds": p}

results = []


# ─────────────────────────────────────────────────────────────────────────────
# 6. BASELINE MODELS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("5. BASELINE LINEAR MODELS")
print("=" * 70)

results.append(evaluate("Linear Regression",
    LinearRegression(), X_train, y_train, X_val, y_val))

results.append(evaluate("Ridge (α=10)",
    Ridge(alpha=10), X_train, y_train, X_val, y_val))

results.append(evaluate("Huber Regressor",
    HuberRegressor(epsilon=1.35, max_iter=300), X_train, y_train, X_val, y_val))


# ─────────────────────────────────────────────────────────────────────────────
# 7. BAGGING MODELS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("6. BAGGING MODELS")
print("=" * 70)

rf = RandomForestRegressor(
    n_estimators=300, max_depth=None, min_samples_leaf=2,
    max_features=0.6, n_jobs=-1, random_state=42
)
results.append(evaluate("Random Forest (300 trees)", rf, X_train, y_train, X_val, y_val))

et = ExtraTreesRegressor(
    n_estimators=300, max_depth=None, min_samples_leaf=2,
    max_features=0.6, n_jobs=-1, random_state=42
)
results.append(evaluate("Extra Trees (300 trees)", et, X_train, y_train, X_val, y_val))

bag_ridge = BaggingRegressor(
    estimator=Ridge(alpha=10), n_estimators=50,
    max_samples=0.8, max_features=0.8, n_jobs=-1, random_state=42
)
results.append(evaluate("Bagging Ridge (50 bags)", bag_ridge, X_train, y_train, X_val, y_val))


# ─────────────────────────────────────────────────────────────────────────────
# 8. BOOSTING MODELS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("7. BOOSTING MODELS")
print("=" * 70)

gbm = GradientBoostingRegressor(
    n_estimators=500, learning_rate=0.05, max_depth=6,
    min_samples_leaf=10, subsample=0.8, random_state=42
)
results.append(evaluate("Sklearn GBM (500 trees)", gbm, X_train, y_train, X_val, y_val))

xgb_model = xgb.XGBRegressor(
    n_estimators=1000, learning_rate=0.05, max_depth=7,
    min_child_weight=5, subsample=0.8, colsample_bytree=0.7,
    reg_alpha=0.1, reg_lambda=1.0,
    tree_method="hist", n_jobs=-1, random_state=42,
    early_stopping_rounds=50, eval_metric="mae"
)
xgb_model.fit(X_train, y_train,
              eval_set=[(X_val, y_val)], verbose=False)
p_xgb  = xgb_model.predict(X_val)
mae_x  = mean_absolute_error(y_val, p_xgb)
rmse_x = np.sqrt(mean_squared_error(y_val, p_xgb))
r2_x   = r2_score(y_val, p_xgb)
mape_x = np.mean(np.abs((y_val - p_xgb) / y_val)) * 100
print(f"  {'XGBoost (early stopping)':<35}  MAE={mae_x:>8.2f}  RMSE={rmse_x:>9.2f}  R²={r2_x:.4f}  MAPE={mape_x:.2f}%")
results.append({"name": "XGBoost (early stopping)", "model": xgb_model,
                "MAE": mae_x, "RMSE": rmse_x, "R2": r2_x, "MAPE": mape_x, "preds": p_xgb})

lgb_model = lgb.LGBMRegressor(
    n_estimators=1000, learning_rate=0.05, num_leaves=127,
    min_child_samples=10, subsample=0.8, colsample_bytree=0.7,
    reg_alpha=0.1, reg_lambda=1.0,
    n_jobs=-1, random_state=42, verbose=-1
)
lgb_model.fit(X_train, y_train,
              eval_set=[(X_val, y_val)],
              callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)])
p_lgb  = lgb_model.predict(X_val)
mae_l  = mean_absolute_error(y_val, p_lgb)
rmse_l = np.sqrt(mean_squared_error(y_val, p_lgb))
r2_l   = r2_score(y_val, p_lgb)
mape_l = np.mean(np.abs((y_val - p_lgb) / y_val)) * 100
print(f"  {'LightGBM (early stopping)':<35}  MAE={mae_l:>8.2f}  RMSE={rmse_l:>9.2f}  R²={r2_l:.4f}  MAPE={mape_l:.2f}%")
results.append({"name": "LightGBM (early stopping)", "model": lgb_model,
                "MAE": mae_l, "RMSE": rmse_l, "R2": r2_l, "MAPE": mape_l, "preds": p_lgb})


# ─────────────────────────────────────────────────────────────────────────────
# 9. ENSEMBLE: VOTING (average of top boosting + bagging models)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("8. ENSEMBLE MODELS")
print("=" * 70)

# Simple weighted average of XGBoost + LightGBM + RF predictions
# Weights inversely proportional to MAE
w_xgb = 1 / mae_x
w_lgb = 1 / mae_l
w_rf  = 1 / results[3]["MAE"]   # RF is index 3
w_sum = w_xgb + w_lgb + w_rf

p_ensemble_avg = (w_xgb * p_xgb + w_lgb * p_lgb + w_rf * results[3]["preds"]) / w_sum
mae_ens  = mean_absolute_error(y_val, p_ensemble_avg)
rmse_ens = np.sqrt(mean_squared_error(y_val, p_ensemble_avg))
r2_ens   = r2_score(y_val, p_ensemble_avg)
mape_ens = np.mean(np.abs((y_val - p_ensemble_avg) / y_val)) * 100
print(f"  {'Weighted Avg (XGB+LGB+RF)':<35}  MAE={mae_ens:>8.2f}  RMSE={rmse_ens:>9.2f}  R²={r2_ens:.4f}  MAPE={mape_ens:.2f}%")
results.append({"name": "Weighted Avg (XGB+LGB+RF)", "model": None,
                "MAE": mae_ens, "RMSE": rmse_ens, "R2": r2_ens, "MAPE": mape_ens,
                "preds": p_ensemble_avg})

# ── Stacking: LightGBM + XGBoost → Ridge meta-learner ──
# Build level-0 out-of-fold predictions on TRAINING data
from sklearn.model_selection import KFold

kf = KFold(n_splits=5, shuffle=False)   # no shuffle — time-ordered

oof_xgb = np.zeros(len(X_train))
oof_lgb = np.zeros(len(X_train))

print("\n  Stacking: building OOF predictions (5-fold, time-ordered)...")
for fold, (tr_idx, oof_idx) in enumerate(kf.split(X_train)):
    _x   = xgb.XGBRegressor(
        n_estimators=500, learning_rate=0.05, max_depth=7,
        min_child_weight=5, subsample=0.8, colsample_bytree=0.7,
        tree_method="hist", n_jobs=-1, random_state=42, verbosity=0
    )
    _x.fit(X_train[tr_idx], y_train[tr_idx])
    oof_xgb[oof_idx] = _x.predict(X_train[oof_idx])

    _l = lgb.LGBMRegressor(
        n_estimators=500, learning_rate=0.05, num_leaves=127,
        min_child_samples=10, subsample=0.8, colsample_bytree=0.7,
        n_jobs=-1, random_state=42, verbose=-1
    )
    _l.fit(X_train[tr_idx], y_train[tr_idx])
    oof_lgb[oof_idx] = _l.predict(X_train[oof_idx])

# Meta-learner: Ridge on OOF predictions
meta_X_train = np.column_stack([oof_xgb, oof_lgb])
meta_X_val   = np.column_stack([p_xgb,   p_lgb])
meta_ridge   = Ridge(alpha=1.0)
meta_ridge.fit(meta_X_train, y_train)
p_stack = meta_ridge.predict(meta_X_val)

mae_stk  = mean_absolute_error(y_val, p_stack)
rmse_stk = np.sqrt(mean_squared_error(y_val, p_stack))
r2_stk   = r2_score(y_val, p_stack)
mape_stk = np.mean(np.abs((y_val - p_stack) / y_val)) * 100
print(f"  {'Stacking (XGB+LGB → Ridge)':<35}  MAE={mae_stk:>8.2f}  RMSE={rmse_stk:>9.2f}  R²={r2_stk:.4f}  MAPE={mape_stk:.2f}%")
results.append({"name": "Stacking (XGB+LGB→Ridge)", "model": (meta_ridge, xgb_model, lgb_model),
                "MAE": mae_stk, "RMSE": rmse_stk, "R2": r2_stk, "MAPE": mape_stk,
                "preds": p_stack})


# ─────────────────────────────────────────────────────────────────────────────
# 10. COMPARISON TABLE
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("9. FULL MODEL COMPARISON TABLE")
print("=" * 70)

score_df = pd.DataFrame([{k: v for k, v in r.items() if k != "model" and k != "preds"}
                          for r in results])
score_df = score_df.sort_values("MAE")
print(score_df.to_string(index=False))

best_result = results[score_df.index[0]]
best_name   = best_result["name"]
print(f"\nBest model: {best_name}  MAE=${best_result['MAE']:.2f}")


# ─────────────────────────────────────────────────────────────────────────────
# 11. FEATURE IMPORTANCE (XGBoost & LightGBM)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("10. FEATURE IMPORTANCE")
print("=" * 70)

imp_xgb = pd.Series(xgb_model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
imp_lgb = pd.Series(lgb_model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)

print("\nTop 15 — XGBoost:")
print(imp_xgb.head(15).to_string())
print("\nTop 15 — LightGBM:")
print(imp_lgb.head(15).to_string())


# ─────────────────────────────────────────────────────────────────────────────
# 12. RETRAIN BEST MODELS ON FULL TRAINING DATA (Jan–Oct)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("11. RETRAIN ON FULL DATA (Jan–Oct 2025) FOR FINAL PREDICTIONS")
print("=" * 70)

X_full = df[FEATURE_COLS].values
y_full = df["posted_rate"].values

xgb_final = xgb.XGBRegressor(
    n_estimators=xgb_model.best_iteration + 50,
    learning_rate=0.05, max_depth=7,
    min_child_weight=5, subsample=0.8, colsample_bytree=0.7,
    reg_alpha=0.1, reg_lambda=1.0,
    tree_method="hist", n_jobs=-1, random_state=42
)
xgb_final.fit(X_full, y_full, verbose=False)

lgb_final = lgb.LGBMRegressor(
    n_estimators=lgb_model.best_iteration_ + 50,
    learning_rate=0.05, num_leaves=127,
    min_child_samples=10, subsample=0.8, colsample_bytree=0.7,
    reg_alpha=0.1, reg_lambda=1.0,
    n_jobs=-1, random_state=42, verbose=-1
)
lgb_final.fit(X_full, y_full)

print(f"XGBoost retrained  — n_estimators={xgb_model.best_iteration + 50}")
print(f"LightGBM retrained — n_estimators={lgb_model.best_iteration_ + 50}")


# ─────────────────────────────────────────────────────────────────────────────
# 13. PREDICT ON VALIDATION.CSV (Nov–Dec 2025)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("12. PREDICT ON validation.csv")
print("=" * 70)

X_test = val[FEATURE_COLS].values

p_test_xgb = xgb_final.predict(X_test)
p_test_lgb = lgb_final.predict(X_test)

w_xgb_f = 1 / mae_x
w_lgb_f = 1 / mae_l
w_total  = w_xgb_f + w_lgb_f
p_test   = (w_xgb_f * p_test_xgb + w_lgb_f * p_test_lgb) / w_total

print(f"Validation predictions — mean=${p_test.mean():.2f}  std=${p_test.std():.2f}")
print(f"Range: ${p_test.min():.2f} – ${p_test.max():.2f}")

out = tmpl.copy()
out["predicted_rate"] = np.round(p_test, 2)
out.to_csv("validation_predictions.csv", index=False)
print(f"Saved: validation_predictions.csv  ({len(out)} rows)")


# ─────────────────────────────────────────────────────────────────────────────
# 14. DECEMBER CHART PREDICTIONS
#     december-chart-inputs.csv has NO market_index or quote_signal.
#     Strategy: extrapolate market_index via seasonal sine fit;
#               quote_signal via same route's historical mean.
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("13. DECEMBER CHART PREDICTIONS (Lexington → Fort Wayne, Dry Van)")
print("=" * 70)

# Fit seasonal sine to monthly market_index means
monthly_mi = df.groupby(df["date"].dt.month)["market_index"].mean()
months_obs  = monthly_mi.index.values          # 1–10
mi_obs      = monthly_mi.values

from scipy.optimize import curve_fit

def seasonal_model(month, amp, phase, offset):
    return amp * np.sin(2 * np.pi * (month - phase) / 12) + offset

p0 = [0.2, 5.0, 1.0]
try:
    popt, _ = curve_fit(seasonal_model, months_obs, mi_obs, p0=p0, maxfev=5000)
    print(f"Seasonal model fit: amp={popt[0]:.4f}, phase={popt[1]:.4f}, offset={popt[2]:.4f}")
except Exception:
    popt = [0.2, 5.0, 1.0]

dec_months = np.array([12] * len(dec_in))  # all December
mi_dec     = seasonal_model(dec_months, *popt)
mi_dec     = np.clip(mi_dec, 0.80, 1.15)

# Historical quote_signal for Lexington→Fort Wayne Dry Van
hist_lex_fw = df[(df["pickup"] == "Lexington") & (df["delivery"] == "Fort Wayne") &
                 (df["equipment"] == "Dry Van")]
qs_mean_route = hist_lex_fw["quote_signal"].mean() if len(hist_lex_fw) > 0 else df["quote_signal"].mean()

# Add daily variation to quote_signal using DOW pattern
qs_dow = df.groupby(df["date"].dt.dayofweek)["quote_signal"].mean()
dec_dow = dec_in["date"].dt.dayofweek
qs_dec  = dec_dow.map(qs_dow).fillna(qs_mean_route).values

print(f"Extrapolated Dec market_index range : {mi_dec.min():.4f} – {mi_dec.max():.4f}")
print(f"Route quote_signal (historical mean): {qs_mean_route:.4f}")

dec_features = dec_in.copy()
dec_features["market_index"] = mi_dec
dec_features["quote_signal"] = qs_dec
# december-chart-inputs.csv has no lat/lon — add from training data lookup
city_coords = df.groupby("pickup")[["pickup_lat","pickup_lon"]].first().to_dict("index")
city_coords_del = df.groupby("delivery")[["delivery_lat","delivery_lon"]].first().to_dict("index")

dec_features["pickup_lat"]   = city_coords.get("Lexington", {}).get("pickup_lat", 36.99)
dec_features["pickup_lon"]   = city_coords.get("Lexington", {}).get("pickup_lon", -84.99)
dec_features["delivery_lat"] = city_coords_del.get("Fort Wayne", {}).get("delivery_lat", 41.31)
dec_features["delivery_lon"] = city_coords_del.get("Fort Wayne", {}).get("delivery_lon", -85.36)

dec_features = add_features(
    dec_features, city_le, route_freq, route_mean, global_rate_mean,
    dec_market_index=pd.Series(mi_dec, index=dec_features.index)
)

X_dec = dec_features[FEATURE_COLS].values
p_dec_xgb = xgb_final.predict(X_dec)
p_dec_lgb = lgb_final.predict(X_dec)
p_dec     = (w_xgb_f * p_dec_xgb + w_lgb_f * p_dec_lgb) / w_total

dec_in["predicted_rate"] = np.round(p_dec, 2)
dec_in.to_csv("december-chart-inputs.csv", index=False)
print(f"\nDecember daily predictions (Lex→FW, Dry Van, 360 mi):")
for _, row in dec_in.iterrows():
    print(f"  {row['date'].strftime('%Y-%m-%d')}  ${row['predicted_rate']:.2f}")


# ─────────────────────────────────────────────────────────────────────────────
# 15. VISUALISATIONS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("14. GENERATING CHARTS → outputs/")
print("=" * 70)

# ── Chart 1: Model Comparison Bar Chart ──
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle("Model Comparison — Hold-out Oct 2025", fontsize=14, fontweight="bold")

labels = [r["name"] for r in results]
maes   = [r["MAE"]  for r in results]
rmses  = [r["RMSE"] for r in results]
r2s    = [r["R2"]   for r in results]
colors = ["#2196F3" if "XGB" in l or "LGB" in l or "Stacking" in l or "Avg" in l
          else "#FF9800" if "Forest" in l or "Extra" in l or "Bagging" in l
          else "#9E9E9E" for l in labels]

axes[0].barh(labels, maes,  color=colors); axes[0].set_xlabel("MAE ($)");  axes[0].set_title("MAE (lower=better)")
axes[1].barh(labels, rmses, color=colors); axes[1].set_xlabel("RMSE ($)"); axes[1].set_title("RMSE (lower=better)")
axes[2].barh(labels, r2s,   color=colors); axes[2].set_xlabel("R²");       axes[2].set_title("R² (higher=better)")
for ax in axes:
    ax.invert_yaxis()
plt.tight_layout()
plt.savefig("outputs/model_comparison.png", dpi=150)
plt.close()
print("  Saved: outputs/model_comparison.png")

# ── Chart 2: Predicted vs Actual (best model on Oct hold-out) ──
best_preds = best_result["preds"]
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle(f"Predicted vs Actual — {best_name}", fontsize=13)
lims = (0, y_val.max() * 1.05)
axes[0].scatter(y_val, best_preds, alpha=0.2, s=5, color="#1565C0")
axes[0].plot(lims, lims, "r--", linewidth=1.5)
axes[0].set_xlim(lims); axes[0].set_ylim(lims)
axes[0].set_xlabel("Actual Rate ($)"); axes[0].set_ylabel("Predicted Rate ($)")
axes[0].set_title("Predicted vs Actual")
residuals = best_preds - y_val
axes[1].hist(residuals, bins=80, color="#1565C0", edgecolor="white", linewidth=0.3)
axes[1].axvline(0, color="red", linewidth=1.5, linestyle="--")
axes[1].set_xlabel("Residual ($)"); axes[1].set_ylabel("Count")
axes[1].set_title(f"Residual Distribution  (MAE=${best_result['MAE']:.0f})")
plt.tight_layout()
plt.savefig("outputs/predicted_vs_actual.png", dpi=150)
plt.close()
print("  Saved: outputs/predicted_vs_actual.png")

# ── Chart 3: Feature Importance (XGBoost top 20) ──
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle("Feature Importance", fontsize=13)
imp_xgb.head(20).sort_values().plot.barh(ax=axes[0], color="#1565C0")
axes[0].set_title("XGBoost — Top 20"); axes[0].set_xlabel("Importance")
imp_lgb.head(20).sort_values().plot.barh(ax=axes[1], color="#2E7D32")
axes[1].set_title("LightGBM — Top 20"); axes[1].set_xlabel("Importance")
plt.tight_layout()
plt.savefig("outputs/feature_importance.png", dpi=150)
plt.close()
print("  Saved: outputs/feature_importance.png")

# ── Chart 4: December Predictions Time Series ──
fig, ax = plt.subplots(figsize=(14, 5))
dates  = dec_in["date"]
rates  = dec_in["predicted_rate"]
hist_r = hist_lex_fw.sort_values("date")[["date","posted_rate"]]

ax.plot(dates, rates, "o-", color="#1565C0", linewidth=2, markersize=5, label="December 2025 predicted")
ax.fill_between(dates, rates * 0.95, rates * 1.05, alpha=0.15, color="#1565C0", label="±5% band")
ax.scatter(hist_r["date"], hist_r["posted_rate"], color="#E53935", s=30, zorder=5, alpha=0.7,
           label="Historical actuals (Jan–Oct 2025)")
ax.set_xlabel("Date"); ax.set_ylabel("Rate ($)")
ax.set_title("Lexington → Fort Wayne  |  Dry Van  |  360 miles  |  Dec 2025")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/december_predictions.png", dpi=150)
plt.close()
print("  Saved: outputs/december_predictions.png")

# ── Chart 5: Market Index Seasonal Curve ──
fig, ax = plt.subplots(figsize=(12, 4))
month_range = np.linspace(1, 13, 200)
mi_fitted   = seasonal_model(month_range, *popt)
ax.plot(months_obs, mi_obs, "o", color="#E53935", markersize=8, label="Observed monthly mean")
ax.plot(month_range, mi_fitted, "-", color="#1565C0", linewidth=2, label="Fitted seasonal curve")
ax.axvline(12, color="green", linestyle="--", linewidth=1.5, label="Dec 2025 (extrapolated)")
ax.scatter([12], [seasonal_model(np.array([12]), *popt)[0]], color="green", s=100, zorder=5)
ax.set_xticks(range(1, 14))
ax.set_xticklabels(["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec",""])
ax.set_ylabel("Market Index"); ax.set_title("Market Index — Seasonal Pattern & December Extrapolation")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/market_index_seasonal.png", dpi=150)
plt.close()
print("  Saved: outputs/market_index_seasonal.png")

# ── Chart 6: Residuals by feature (XGBoost) ──
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Residual Analysis by Feature — XGBoost", fontsize=13)
resid_xgb = results[5]["preds"] - y_val   # XGBoost is index 5

val_oct = df.loc[val_mask].copy()
axes[0,0].scatter(val_oct["distance"], resid_xgb, alpha=0.1, s=4, color="#1565C0")
axes[0,0].axhline(0, color="red", linewidth=1); axes[0,0].set_xlabel("Distance (mi)"); axes[0,0].set_ylabel("Residual ($)")
axes[0,0].set_title("Residual vs Distance")

axes[0,1].scatter(val_oct["market_index"], resid_xgb, alpha=0.1, s=4, color="#2E7D32")
axes[0,1].axhline(0, color="red", linewidth=1); axes[0,1].set_xlabel("Market Index"); axes[0,1].set_ylabel("Residual ($)")
axes[0,1].set_title("Residual vs Market Index")

for eq in ["Dry Van", "Reefer", "Flatbed"]:
    mask_eq = val_oct["equipment"] == eq
    axes[1,0].hist(resid_xgb[mask_eq], bins=50, alpha=0.55, label=eq)
axes[1,0].axvline(0, color="red", linewidth=1.5); axes[1,0].set_xlabel("Residual ($)")
axes[1,0].set_title("Residual by Equipment"); axes[1,0].legend()

axes[1,1].scatter(val_oct["quote_signal"], resid_xgb, alpha=0.1, s=4, color="#9C27B0")
axes[1,1].axhline(0, color="red", linewidth=1); axes[1,1].set_xlabel("Quote Signal"); axes[1,1].set_ylabel("Residual ($)")
axes[1,1].set_title("Residual vs Quote Signal")

plt.tight_layout()
plt.savefig("outputs/residual_analysis.png", dpi=150)
plt.close()
print("  Saved: outputs/residual_analysis.png")

# ─────────────────────────────────────────────────────────────────────────────
# 16. FINAL SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("15. FINAL SUMMARY")
print("=" * 70)
print(f"\n{'Model':<40} {'MAE':>8} {'RMSE':>9} {'R²':>7} {'MAPE':>8}")
print("-" * 75)
for _, row in score_df.iterrows():
    marker = " ← BEST" if row["name"] == best_name else ""
    print(f"{row['name']:<40} ${row['MAE']:>7.2f} ${row['RMSE']:>8.2f} {row['R2']:>7.4f} {row['MAPE']:>7.2f}%{marker}")

print(f"\nOutputs written:")
print(f"  validation_predictions.csv  ({len(out)} rows)")
print(f"  december-chart-inputs.csv   (31 rows, predicted_rate filled)")
print(f"  outputs/model_comparison.png")
print(f"  outputs/predicted_vs_actual.png")
print(f"  outputs/feature_importance.png")
print(f"  outputs/december_predictions.png")
print(f"  outputs/market_index_seasonal.png")
print(f"  outputs/residual_analysis.png")
print("\nDone.")
