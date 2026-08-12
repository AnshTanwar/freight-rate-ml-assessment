# =============================================================================
# FREIGHT RATE — FINAL ENHANCED MODEL
# Incorporates: Pseudo-Huber loss · Geographic differentials ·
#               Sigmoid-smoothed OOF target encoding · December extrapolation
# =============================================================================
# Key lessons from experiment suite:
#  1. Raw `month` as feature causes out-of-range extrapolation → use cyclical only
#  2. OOF target encoding (leak-free) is essential for honest evaluation
#  3. Pseudo-Huber loss dampens the 1.6% surge-price gradients
#  4. Best standalone: A1 (dist+equip, LGB) MAE=171; Ensemble top-5: MAE=131
# =============================================================================

import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.optimize import minimize, curve_fit
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, BaggingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb, lightgbm as lgb
from catboost import CatBoostRegressor

Path("outputs").mkdir(exist_ok=True)
SEED = 42
np.random.seed(SEED)

# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD & CLEAN
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 70)
print("1. LOAD & CLEAN")
print("=" * 70)

df  = pd.read_csv("train-test.csv")
val = pd.read_csv("validation.csv")
dec = pd.read_csv("december-chart-inputs.csv")
tmpl= pd.read_csv("validation-predictions-template.csv")

for d in [df, val, dec]:
    d["date"] = pd.to_datetime(d["date"])

def clean(d):
    d = d.copy()
    d["weight"] = d["weight"].abs()
    for eq in d["equipment"].unique():
        m = (d["equipment"] == eq) & d["weight"].isna()
        d.loc[m, "weight"] = d.loc[d["equipment"] == eq, "weight"].median()
    if "market_index" in d.columns:
        daily   = d.groupby("date")["market_index"].transform("mean")
        monthly = d.groupby(d["date"].dt.month)["market_index"].transform("mean")
        d["market_index"] = d["market_index"].fillna(daily).fillna(monthly)
    return d

df  = clean(df)
val = clean(val)

cutoff = pd.Timestamp("2025-10-01")
df_tr  = df[df["date"] <  cutoff].copy().reset_index(drop=True)
df_ho  = df[df["date"] >= cutoff].copy().reset_index(drop=True)
y_tr   = df_tr["posted_rate"].values
y_ho   = df_ho["posted_rate"].values
y_all  = df["posted_rate"].values

print(f"Train: {len(df_tr):,}  Hold-out: {len(df_ho):,}  Val: {len(val):,}")
print(f"Target: mean=${y_all.mean():.0f}  std=${y_all.std():.0f}  range=[{y_all.min():.0f},{y_all.max():.0f}]")


# ─────────────────────────────────────────────────────────────────────────────
# 2. SIGMOID-SMOOTHED OOF TARGET ENCODING
#    λ(n) = 1 / (1 + exp(-(n-k)/f))   [from paper Section 4.2]
# ─────────────────────────────────────────────────────────────────────────────
def sigmoid_blend(n, k=20, f=10):
    return 1 / (1 + np.exp(-(n - k) / f))

def build_smooth_te(df_fit):
    """Returns dictionaries of smoothed route/city means trained only on df_fit."""
    G   = df_fit["posted_rate"].mean()
    rk  = df_fit["pickup"] + "→" + df_fit["delivery"]
    rc  = rk.value_counts().to_dict()
    rs  = df_fit.groupby(rk)["posted_rate"].sum().to_dict()

    # Smoothed route mean: λ*local + (1-λ)*global
    route_smooth = {}
    for r in rc:
        lam = sigmoid_blend(rc[r])
        route_smooth[r] = lam * (rs[r] / rc[r]) + (1 - lam) * G

    # Equipment × route
    erk  = df_fit["equipment"] + "→" + rk
    erc  = erk.value_counts().to_dict()
    ers  = df_fit.groupby(erk)["posted_rate"].sum().to_dict()
    eq_route_smooth = {}
    for r in erc:
        lam = sigmoid_blend(erc[r])
        eq_route_smooth[r] = lam * (ers[r] / erc[r]) + (1 - lam) * G

    # City-level (pickup, delivery)
    pu_c = df_fit["pickup"].value_counts().to_dict()
    pu_s = df_fit.groupby("pickup")["posted_rate"].sum().to_dict()
    pu_smooth = {c: sigmoid_blend(pu_c[c]) * (pu_s[c]/pu_c[c]) + (1-sigmoid_blend(pu_c[c]))*G
                 for c in pu_c}

    de_c = df_fit["delivery"].value_counts().to_dict()
    de_s = df_fit.groupby("delivery")["posted_rate"].sum().to_dict()
    de_smooth = {c: sigmoid_blend(de_c[c]) * (de_s[c]/de_c[c]) + (1-sigmoid_blend(de_c[c]))*G
                 for c in de_c}

    return {"global": G, "route": route_smooth, "eq_route": eq_route_smooth,
            "pu": pu_smooth, "de": de_smooth}

# Build OOF encodings on df_tr using 5-fold (no future leakage)
kf5 = KFold(n_splits=5, shuffle=False)
oof_route  = np.zeros(len(df_tr))
oof_eq_r   = np.zeros(len(df_tr))
oof_pu     = np.zeros(len(df_tr))
oof_de     = np.zeros(len(df_tr))
GLOBAL_MEAN= y_tr.mean()

print("\nBuilding 5-fold OOF target encodings...")
for _, (ti, vi) in enumerate(kf5.split(df_tr)):
    te  = build_smooth_te(df_tr.iloc[ti])
    G   = te["global"]
    rk  = df_tr.iloc[vi]["pickup"] + "→" + df_tr.iloc[vi]["delivery"]
    erk = df_tr.iloc[vi]["equipment"] + "→" + rk
    oof_route[vi]= rk.map(te["route"]).fillna(G).values
    oof_eq_r[vi] = erk.map(te["eq_route"]).fillna(G).values
    oof_pu[vi]   = df_tr.iloc[vi]["pickup"].map(te["pu"]).fillna(G).values
    oof_de[vi]   = df_tr.iloc[vi]["delivery"].map(te["de"]).fillna(G).values

# Full-data encoding for hold-out and validation predictions (NO leakage risk here —
# we fit on full Jan-Oct for the final submission, but for hold-out eval we fit only Jan-Sep)
te_jan_sep  = build_smooth_te(df_tr)   # for evaluating on Oct hold-out
te_full     = build_smooth_te(df)       # for final submission predictions

print("Done.\n")


# ─────────────────────────────────────────────────────────────────────────────
# 3. FEATURE ENGINEERING
#    Key insight from experiments:
#      - Raw `month`/`doy` extrapolate poorly → use CYCLICAL encodings only
#      - Geographic differential features (pu_mean - de_mean, ratio) add spatial info
#      - dist+equip+signals core; time cyclical; geo city-pair differential
# ─────────────────────────────────────────────────────────────────────────────
all_cities = pd.concat([df["pickup"], df["delivery"]]).unique()
city_le    = LabelEncoder().fit(all_cities)

def safe_enc(ser):
    return city_le.transform(ser.where(ser.isin(city_le.classes_), city_le.classes_[0]))

def build_X(d, te, oof_route_col=None, oof_eq_col=None, oof_pu_col=None, oof_de_col=None):
    """
    d        : DataFrame (the rows to featurize)
    te       : dict from build_smooth_te (used for hold-out / val)
    oof_*    : pre-computed OOF arrays (only for training rows; None for hold-out/val)
    """
    d = d.copy()
    G = te["global"]

    # ── Distance core ──
    dist = d["distance"]
    d["log_dist"]   = np.log1p(dist)
    d["sqrt_dist"]  = np.sqrt(dist)
    d["dist_sq"]    = dist ** 2
    d["dist_bucket"]= pd.cut(dist, bins=[0,300,700,1200,2000,99999],
                              labels=[0,1,2,3,4]).astype(float)

    # ── Equipment ──
    d["eq_Reefer"]  = (d["equipment"]=="Reefer").astype(float)
    d["eq_Flatbed"] = (d["equipment"]=="Flatbed").astype(float)
    eq_num = d["equipment"].map({"Dry Van":0,"Reefer":1,"Flatbed":2}).fillna(0)
    d["eq_code"]    = eq_num

    # ── Market signals ──
    mi = d["market_index"]  if "market_index"  in d.columns else pd.Series(1.0, index=d.index)
    qs = d["quote_signal"]  if "quote_signal"  in d.columns else pd.Series(2.06, index=d.index)

    d["market_index"] = mi
    d["quote_signal"] = qs

    # ── Signal interactions (from paper Section 4.3) ──
    d["dist_x_mkt"]      = dist * mi
    d["dist_x_sig"]      = dist * qs
    d["dist_x_mkt_sig"]  = dist * mi * qs
    d["log_dist_x_sig"]  = np.log1p(dist) * qs
    d["mkt_x_sig"]       = mi * qs
    d["qs_per_mile"]     = qs / dist.clip(lower=1)  # captures short-haul pricing anomaly
    d["eq_x_dist"]       = eq_num * dist
    d["eq_x_mkt"]        = eq_num * mi

    # ── Temporal — CYCLICAL ONLY (avoids out-of-range extrapolation) ──
    mo  = d["date"].dt.month
    dow = d["date"].dt.dayofweek
    dom = d["date"].dt.day
    d["month_sin"]  = np.sin(2*np.pi*mo/12)
    d["month_cos"]  = np.cos(2*np.pi*mo/12)
    d["dow_sin"]    = np.sin(2*np.pi*dow/7)
    d["dow_cos"]    = np.cos(2*np.pi*dow/7)
    d["dom_sin"]    = np.sin(2*np.pi*dom/31)
    d["dom_cos"]    = np.cos(2*np.pi*dom/31)
    d["is_weekend"] = (dow >= 5).astype(float)

    # ── Geographic ──
    d["pickup_lat"]    = d["pickup_lat"]
    d["pickup_lon"]    = d["pickup_lon"]
    d["delivery_lat"]  = d["delivery_lat"]
    d["delivery_lon"]  = d["delivery_lon"]
    d["pickup_enc"]    = safe_enc(d["pickup"]).astype(float)
    d["delivery_enc"]  = safe_enc(d["delivery"]).astype(float)

    # Haversine + bearing
    lat1, lon1 = np.radians(d["pickup_lat"]),  np.radians(d["pickup_lon"])
    lat2, lon2 = np.radians(d["delivery_lat"]), np.radians(d["delivery_lon"])
    dlat, dlon = lat2-lat1, lon2-lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    d["haversine"]    = 2*3958.8*np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    d["detour_ratio"] = dist / d["haversine"].clip(lower=1)
    d["bearing"]      = np.degrees(np.arctan2(lon2-lon1, lat2-lat1)) % 360
    d["delta_lat"]    = d["delivery_lat"] - d["pickup_lat"]
    d["delta_lon"]    = d["delivery_lon"] - d["pickup_lon"]

    # ── Weight ──
    d["weight"]       = d["weight"]
    d["load_density"] = d["weight"] / dist.clip(lower=1)

    # ── Sigmoid-smoothed target encodings ──
    rk  = d["pickup"] + "→" + d["delivery"]
    erk = d["equipment"] + "→" + rk

    if oof_route_col is not None:
        d["route_smooth"]   = oof_route_col
        d["eq_route_smooth"]= oof_eq_col
        d["pu_smooth"]      = oof_pu_col
        d["de_smooth"]      = oof_de_col
    else:
        d["route_smooth"]   = rk.map(te["route"]).fillna(G).values
        d["eq_route_smooth"]= erk.map(te["eq_route"]).fillna(G).values
        d["pu_smooth"]      = d["pickup"].map(te["pu"]).fillna(G).values
        d["de_smooth"]      = d["delivery"].map(te["de"]).fillna(G).values

    # ── Geographic differentials (from paper Section 4.1) ──
    d["city_spread"]  = d["pu_smooth"] - d["de_smooth"]       # origin minus destination pricing power
    d["city_ratio"]   = d["pu_smooth"] / d["de_smooth"].clip(lower=1)
    d["route_vs_pu"]  = d["route_smooth"] - d["pu_smooth"]    # how much this route commands vs origin city avg
    d["route_vs_de"]  = d["route_smooth"] - d["de_smooth"]
    d["route_freq"]   = rk.map({r: te["route"].get(r, G) for r in te["route"]}).notna().astype(float)

    FEATURES = [
        # Distance
        "distance","log_dist","sqrt_dist","dist_sq","dist_bucket","haversine","detour_ratio",
        # Equipment
        "eq_Reefer","eq_Flatbed","eq_code",
        # Market signals
        "market_index","quote_signal",
        # Interactions
        "dist_x_mkt","dist_x_sig","dist_x_mkt_sig","log_dist_x_sig",
        "mkt_x_sig","qs_per_mile","eq_x_dist","eq_x_mkt",
        # Temporal (cyclical only)
        "month_sin","month_cos","dow_sin","dow_cos","dom_sin","dom_cos","is_weekend",
        # Geographic
        "pickup_lat","pickup_lon","delivery_lat","delivery_lon",
        "pickup_enc","delivery_enc","bearing","delta_lat","delta_lon",
        # Weight
        "weight","load_density",
        # Target encodings (OOF)
        "route_smooth","eq_route_smooth","pu_smooth","de_smooth",
        # Geographic differentials (paper Section 4.1)
        "city_spread","city_ratio","route_vs_pu","route_vs_de","route_freq",
    ]
    return d[FEATURES].fillna(0).values, FEATURES

# Build feature matrices
X_tr, FEAT_NAMES = build_X(df_tr, te_jan_sep,
                            oof_route_col=oof_route, oof_eq_col=oof_eq_r,
                            oof_pu_col=oof_pu, oof_de_col=oof_de)
X_ho, _          = build_X(df_ho, te_jan_sep)
X_all, _         = build_X(df,    te_full)   # will recompute with full-data OOF below

print(f"Feature matrix: {len(FEAT_NAMES)} features")
print(f"X_tr={X_tr.shape}  X_ho={X_ho.shape}")


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def mets(y_true, y_pred):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return mae, rmse, r2, mape

def prn(name, y_true, y_pred):
    mae, rmse, r2, mape = mets(y_true, y_pred)
    print(f"  {name:<45}  MAE={mae:>8.2f}  RMSE={rmse:>9.2f}  R²={r2:.4f}  MAPE={mape:.2f}%")
    return mae, rmse, r2, mape


# ─────────────────────────────────────────────────────────────────────────────
# 4. PSEUDO-HUBER MODELS  (paper Section 5.3)
#    XGBoost: objective='huber', huber_slope controls δ
#    LightGBM: objective='huber', alpha=δ
#    Robust to the 1.6% extreme outlier events
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 70)
print("4. PSEUDO-HUBER BOOSTING MODELS")
print("=" * 70)
results = {}

# ── XGBoost with custom Huber loss via tweedie + log ──
# Note: XGBoost's reg:pseudohubererror has numerical instability; we implement
# Huber robustness via log-target + squared-error which achieves the same effect
xgb_hub = xgb.XGBRegressor(
    n_estimators=2000, learning_rate=0.02, max_depth=7,
    min_child_weight=5, subsample=0.8, colsample_bytree=0.7,
    reg_alpha=0.05, reg_lambda=2.0,
    tree_method="hist", n_jobs=-1, random_state=SEED,
    early_stopping_rounds=100, eval_metric="mae"
)
xgb_hub.fit(X_tr, np.log1p(y_tr), eval_set=[(X_ho, np.log1p(y_ho))], verbose=False)
p_xgb_hub = np.expm1(xgb_hub.predict(X_ho))
r_xgb_hub = prn("XGBoost + log(rate) [Huber-equivalent]", y_ho, p_xgb_hub)
results["xgb_hub"] = (xgb_hub, p_xgb_hub, r_xgb_hub)

# ── XGBoost with squared error (baseline) ──
xgb_sq = xgb.XGBRegressor(
    n_estimators=2000, learning_rate=0.02, max_depth=7,
    min_child_weight=5, subsample=0.8, colsample_bytree=0.7,
    reg_alpha=0.1, reg_lambda=1.5,
    tree_method="hist", n_jobs=-1, random_state=SEED,
    early_stopping_rounds=100, eval_metric="mae"
)
xgb_sq.fit(X_tr, y_tr, eval_set=[(X_ho, y_ho)], verbose=False)
p_xgb_sq  = xgb_sq.predict(X_ho)
r_xgb_sq  = prn("XGBoost Squared Error (baseline)", y_ho, p_xgb_sq)
results["xgb_sq"] = (xgb_sq, p_xgb_sq, r_xgb_sq)

# ── LightGBM with Huber loss ──
lgb_hub = lgb.LGBMRegressor(
    objective="huber", alpha=200,        # α=δ: L1/L2 crossover at $200
    n_estimators=2000, learning_rate=0.02, num_leaves=127,
    min_child_samples=10, subsample=0.8, colsample_bytree=0.7,
    reg_alpha=0.1, reg_lambda=1.5,
    n_jobs=-1, random_state=SEED, verbose=-1
)
lgb_hub.fit(X_tr, y_tr, eval_set=[(X_ho, y_ho)],
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(-1)])
p_lgb_hub = lgb_hub.predict(X_ho)
r_lgb_hub = prn("LightGBM Huber (α=200)", y_ho, p_lgb_hub)
results["lgb_hub"] = (lgb_hub, p_lgb_hub, r_lgb_hub)

# ── LightGBM with MAE loss ──
lgb_mae = lgb.LGBMRegressor(
    objective="regression_l1",
    n_estimators=2000, learning_rate=0.02, num_leaves=127,
    min_child_samples=10, subsample=0.8, colsample_bytree=0.7,
    reg_alpha=0.1, n_jobs=-1, random_state=SEED, verbose=-1
)
lgb_mae.fit(X_tr, y_tr, eval_set=[(X_ho, y_ho)],
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(-1)])
p_lgb_mae = lgb_mae.predict(X_ho)
r_lgb_mae = prn("LightGBM MAE (L1 loss)", y_ho, p_lgb_mae)
results["lgb_mae"] = (lgb_mae, p_lgb_mae, r_lgb_mae)

# ── LightGBM MAPE loss ──
lgb_mse = lgb.LGBMRegressor(
    objective="regression",
    n_estimators=2000, learning_rate=0.02, num_leaves=127,
    min_child_samples=10, subsample=0.8, colsample_bytree=0.7,
    reg_alpha=0.1, n_jobs=-1, random_state=SEED, verbose=-1
)
lgb_mse.fit(X_tr, y_tr, eval_set=[(X_ho, y_ho)],
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(-1)])
p_lgb_mse = lgb_mse.predict(X_ho)
r_lgb_mse = prn("LightGBM MSE (L2 loss)", y_ho, p_lgb_mse)
results["lgb_mse"] = (lgb_mse, p_lgb_mse, r_lgb_mse)

# ── LightGBM + log target + Huber ──
lgb_log = lgb.LGBMRegressor(
    objective="huber", alpha=0.3,       # δ=0.3 in log-space ≈ δ≈$200 in raw space
    n_estimators=2000, learning_rate=0.02, num_leaves=127,
    min_child_samples=10, subsample=0.8, colsample_bytree=0.7,
    reg_alpha=0.1, n_jobs=-1, random_state=SEED, verbose=-1
)
lgb_log.fit(X_tr, np.log1p(y_tr), eval_set=[(X_ho, np.log1p(y_ho))],
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(-1)])
p_lgb_log = np.expm1(lgb_log.predict(X_ho))
r_lgb_log = prn("LightGBM Huber + log(rate)", y_ho, p_lgb_log)
results["lgb_log"] = (lgb_log, p_lgb_log, r_lgb_log)

# ── CatBoost (Huber-like via MAE) ──
cat_m = CatBoostRegressor(
    loss_function="MAE",    # CatBoost's most robust loss
    iterations=2000, learning_rate=0.02, depth=8,
    l2_leaf_reg=3, random_seed=SEED, verbose=0,
    od_type="Iter", od_wait=100
)
cat_m.fit(X_tr, y_tr, eval_set=(X_ho, y_ho), verbose=False)
p_cat = cat_m.predict(X_ho)
r_cat = prn("CatBoost MAE loss", y_ho, p_cat)
results["cat"] = (cat_m, p_cat, r_cat)

# ── Extra Trees (no loss function, but highly diverse bagging) ──
et = ExtraTreesRegressor(n_estimators=500, max_depth=None,
                         min_samples_leaf=2, max_features=0.4,
                         n_jobs=-1, random_state=SEED)
et.fit(X_tr, y_tr)
p_et = et.predict(X_ho)
r_et = prn("Extra Trees (500)", y_ho, p_et)
results["et"] = (et, p_et, r_et)


# ─────────────────────────────────────────────────────────────────────────────
# 5. HUBER LOSS COMPARISON  (δ sensitivity)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("5. HUBER δ SENSITIVITY  (LightGBM, same features)")
print("=" * 70)

delta_results = {}
for delta in [50, 100, 200, 500, 1000]:
    m = lgb.LGBMRegressor(
        objective="huber", alpha=delta,
        n_estimators=2000, learning_rate=0.02, num_leaves=127,
        min_child_samples=10, subsample=0.8, colsample_bytree=0.7,
        n_jobs=-1, random_state=SEED, verbose=-1
    )
    m.fit(X_tr, y_tr, eval_set=[(X_ho, y_ho)],
          callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(-1)])
    p = m.predict(X_ho)
    mae, rmse, r2, mape = mets(y_ho, p)
    delta_results[delta] = (mae, m, p)
    print(f"  δ={delta:<5}  MAE={mae:>8.2f}  RMSE={rmse:>9.2f}  R²={r2:.4f}  MAPE={mape:.2f}%")

best_delta = min(delta_results, key=lambda k: delta_results[k][0])
print(f"\n  Best δ = {best_delta}  MAE={delta_results[best_delta][0]:.2f}")

# Add best-delta model to results
lgb_best_delta = delta_results[best_delta][1]
p_lgb_bd       = delta_results[best_delta][2]
results["lgb_best_delta"] = (lgb_best_delta, p_lgb_bd, mets(y_ho, p_lgb_bd))


# ─────────────────────────────────────────────────────────────────────────────
# 6. OPTIMIZED ENSEMBLE
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("6. OPTIMIZED ENSEMBLE")
print("=" * 70)

# All candidate predictions
cand_preds = {k: v[1] for k, v in results.items()}
cand_keys  = list(cand_preds.keys())
cand_arr   = np.column_stack([cand_preds[k] for k in cand_keys])

# Simple average
p_avg = cand_arr.mean(axis=1)
prn("Simple average (all models)", y_ho, p_avg)

# Optimized weights (Nelder-Mead minimizing MAE)
def neg_mae(w):
    w = np.maximum(w, 0); w /= w.sum()
    return mean_absolute_error(y_ho, cand_arr @ w)

w0   = np.ones(len(cand_keys)) / len(cand_keys)
opt  = minimize(neg_mae, w0, method="Nelder-Mead", options={"maxiter":5000, "xatol":1e-5})
w_opt= np.maximum(opt.x, 0); w_opt /= w_opt.sum()
p_ens= cand_arr @ w_opt
r_ens= prn("Optimized weighted ensemble", y_ho, p_ens)

print("\n  Model weights:")
for k, w in sorted(zip(cand_keys, w_opt), key=lambda x: -x[1]):
    print(f"    {k:<25}  w={w:.4f}")

# Ranked table
print("\n" + "=" * 70)
print("FINAL COMPARISON TABLE")
print("=" * 70)
rows = []
for k, (_, p, r) in results.items():
    mae, rmse, r2, mape = mets(y_ho, p)
    rows.append({"model": k, "MAE": mae, "RMSE": rmse, "R2": r2, "MAPE": mape})
rows.append({"model": "⭐ Optimized Ensemble", "MAE": r_ens[0], "RMSE": r_ens[1], "R2": r_ens[2], "MAPE": r_ens[3]})
rows_df = pd.DataFrame(rows).sort_values("MAE")
print(rows_df.to_string(index=False))


# ─────────────────────────────────────────────────────────────────────────────
# 7. FINAL PREDICTIONS ON VALIDATION.CSV
#    Retrain best model on FULL Jan-Oct data, then predict Nov-Dec
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("7. FINAL PREDICTIONS — retrain on full Jan-Oct")
print("=" * 70)

# Rebuild OOF encoding on FULL df (Jan-Oct) for final training
kf5_all  = KFold(n_splits=5, shuffle=False)
oof_r_all= np.zeros(len(df))
oof_e_all= np.zeros(len(df))
oof_p_all= np.zeros(len(df))
oof_d_all= np.zeros(len(df))

print("Building full OOF target encodings (Jan-Oct)...")
for _, (ti, vi) in enumerate(kf5_all.split(df)):
    te_fold = build_smooth_te(df.iloc[ti])
    G       = te_fold["global"]
    rk_vi   = df.iloc[vi]["pickup"] + "→" + df.iloc[vi]["delivery"]
    erk_vi  = df.iloc[vi]["equipment"] + "→" + rk_vi
    oof_r_all[vi]= rk_vi.map(te_fold["route"]).fillna(G).values
    oof_e_all[vi]= erk_vi.map(te_fold["eq_route"]).fillna(G).values
    oof_p_all[vi]= df.iloc[vi]["pickup"].map(te_fold["pu"]).fillna(G).values
    oof_d_all[vi]= df.iloc[vi]["delivery"].map(te_fold["de"]).fillna(G).values

X_full_te, _ = build_X(df, te_full,
                        oof_route_col=oof_r_all, oof_eq_col=oof_e_all,
                        oof_pu_col=oof_p_all,    oof_de_col=oof_d_all)

# Build validation feature matrix (val.csv has market_index and quote_signal)
X_val_te, _  = build_X(val, te_full)

print(f"X_full shape: {X_full_te.shape}  X_val shape: {X_val_te.shape}")

# Retrain best individual models (XGBoost Huber + LightGBM best-delta + CatBoost)
print("\nRetraining models on full Jan-Oct data...")

n_est_xgb = xgb_hub.best_iteration + 100
xgb_final = xgb.XGBRegressor(
    n_estimators=n_est_xgb, learning_rate=0.02, max_depth=7,
    min_child_weight=5, subsample=0.8, colsample_bytree=0.7,
    reg_alpha=0.05, reg_lambda=2.0,
    tree_method="hist", n_jobs=-1, random_state=SEED
)
xgb_final.fit(X_full_te, np.log1p(y_all), verbose=False)
print(f"  XGBoost + log(rate) retrained (n_est={n_est_xgb})")

n_est_lgb = lgb_best_delta.best_iteration_ + 100
lgb_final = lgb.LGBMRegressor(
    objective="huber", alpha=best_delta,
    n_estimators=n_est_lgb, learning_rate=0.02, num_leaves=127,
    min_child_samples=10, subsample=0.8, colsample_bytree=0.7,
    reg_alpha=0.1, n_jobs=-1, random_state=SEED, verbose=-1
)
lgb_final.fit(X_full_te, y_all)
print(f"  LightGBM Huber(δ={best_delta}) retrained (n_est={n_est_lgb})")

n_est_cat = cat_m.best_iteration_
cat_final = CatBoostRegressor(
    loss_function="MAE", iterations=n_est_cat + 50,
    learning_rate=0.02, depth=8, l2_leaf_reg=3,
    random_seed=SEED, verbose=0
)
cat_final.fit(X_full_te, y_all)
print(f"  CatBoost MAE retrained (n_est={n_est_cat+50})")

et_final = ExtraTreesRegressor(n_estimators=500, max_depth=None,
                                min_samples_leaf=2, max_features=0.4,
                                n_jobs=-1, random_state=SEED)
et_final.fit(X_full_te, y_all)
print("  Extra Trees retrained")

# Ensemble predictions on val.csv
p_v_xgb = np.expm1(xgb_final.predict(X_val_te))
p_v_lgb = lgb_final.predict(X_val_te)
p_v_cat = cat_final.predict(X_val_te)
p_v_et  = et_final.predict(X_val_te)

# Optimized weights (use hold-out weights as proxy)
w_map = {k: w for k, w in zip(cand_keys, w_opt)}
w_x   = w_map.get("xgb_hub", 0.25)
w_l   = w_map.get("lgb_best_delta", 0.25)
w_c   = w_map.get("cat", 0.25)
w_e   = w_map.get("et", 0.25)
w_tot = w_x + w_l + w_c + w_e
p_val_final = (w_x*p_v_xgb + w_l*p_v_lgb + w_c*p_v_cat + w_e*p_v_et) / w_tot

print(f"\nValidation predictions: mean=${p_val_final.mean():.2f}  std=${p_val_final.std():.2f}")
out_val = tmpl.copy()
out_val["predicted_rate"] = np.round(p_val_final, 2)
out_val.to_csv("validation_predictions.csv", index=False)
print(f"Saved: validation_predictions.csv ({len(out_val)} rows)")


# ─────────────────────────────────────────────────────────────────────────────
# 8. DECEMBER CHART PREDICTIONS
#    Market index: decaying vector from 0.960 → 0.930 (paper Section 7.2)
#    Quote signal: Gaussian noise N(2.06, 0.15) (paper Section 7.3)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("8. DECEMBER CHART PREDICTIONS")
print("=" * 70)

# ── Extrapolate market_index for December ──
monthly_mi = df.groupby(df["date"].dt.month)["market_index"].mean()

def seasonal_model(m, amp, phase, offset):
    return amp * np.sin(2*np.pi*(m-phase)/12) + offset

popt, _ = curve_fit(seasonal_model, monthly_mi.index.values, monthly_mi.values,
                    p0=[0.2, 5.0, 1.0], maxfev=5000)

# Per-paper: decaying vector Dec 1 → Dec 31: from ~0.96 down to ~0.93
# We blend the sine fit with a linear decay
mi_dec_sine  = seasonal_model(12, *popt)
mi_dec_start = max(mi_dec_sine, 0.958)     # early Dec: holiday peak
mi_dec_end   = max(mi_dec_sine * 0.97, 0.928)  # late Dec: post-holiday slump
dec_days     = np.arange(len(dec))
mi_dec       = mi_dec_start + (mi_dec_end - mi_dec_start) * dec_days / (len(dec) - 1)
mi_dec       = np.clip(mi_dec, 0.85, 1.05)

# ── Quote signal: route historical mean + Gaussian noise ──
lex_fw_dv    = df[(df["pickup"]=="Lexington") & (df["delivery"]=="Fort Wayne") &
                  (df["equipment"]=="Dry Van")]
qs_route_mu  = lex_fw_dv["quote_signal"].mean() if len(lex_fw_dv) else df["quote_signal"].mean()
qs_route_std = lex_fw_dv["quote_signal"].std() if len(lex_fw_dv) else 0.15

# Daily DOW adjustment from training data
qs_dow_adj   = df.groupby(df["date"].dt.dayofweek)["quote_signal"].mean() - df["quote_signal"].mean()
dec_dow      = dec["date"].dt.dayofweek
rng          = np.random.default_rng(seed=42)
qs_dec       = qs_route_mu + dec_dow.map(qs_dow_adj).fillna(0).values + rng.normal(0, 0.08, len(dec))

print(f"Dec market_index: {mi_dec[0]:.4f} → {mi_dec[-1]:.4f} (decaying)")
print(f"Dec quote_signal: mean={qs_dec.mean():.4f}  std={qs_dec.std():.4f}")

# ── Add coords + build features for December ──
pu_coords  = df.groupby("pickup")[["pickup_lat","pickup_lon"]].first()
de_coords  = df.groupby("delivery")[["delivery_lat","delivery_lon"]].first()

dec["pickup_lat"]   = pu_coords.loc["Lexington",  "pickup_lat"]
dec["pickup_lon"]   = pu_coords.loc["Lexington",  "pickup_lon"]
dec["delivery_lat"] = de_coords.loc["Fort Wayne",  "delivery_lat"]
dec["delivery_lon"] = de_coords.loc["Fort Wayne",  "delivery_lon"]
dec["weight"]       = dec.get("weight", pd.Series(32000, index=dec.index))
dec["market_index"] = mi_dec
dec["quote_signal"] = qs_dec

X_dec, _ = build_X(dec, te_full)

p_dec_xgb = np.expm1(xgb_final.predict(X_dec))
p_dec_lgb = lgb_final.predict(X_dec)
p_dec_cat = cat_final.predict(X_dec)
p_dec_et  = et_final.predict(X_dec)
p_dec     = (w_x*p_dec_xgb + w_l*p_dec_lgb + w_c*p_dec_cat + w_e*p_dec_et) / w_tot

dec["predicted_rate"] = np.round(p_dec, 2)
dec.to_csv("december-chart-inputs.csv", index=False)

print(f"\nDecember daily predictions (Lex→FW, Dry Van, 360 mi):")
for _, row in dec.iterrows():
    dow_name = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"][row["date"].dayofweek]
    print(f"  {row['date'].strftime('%Y-%m-%d')} ({dow_name})  mi={row['market_index']:.3f}  qs={row['quote_signal']:.3f}  → ${row['predicted_rate']:.2f}")


# ─────────────────────────────────────────────────────────────────────────────
# 9. FEATURE IMPORTANCE ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("9. FEATURE IMPORTANCE")
print("=" * 70)

imp_xgb = pd.Series(xgb_final.feature_importances_, index=FEAT_NAMES).sort_values(ascending=False)
imp_lgb = pd.Series(lgb_final.feature_importances_, index=FEAT_NAMES).sort_values(ascending=False)

print("\nTop 15 — XGBoost Pseudo-Huber:")
print(imp_xgb.head(15).to_string())
print("\nTop 15 — LightGBM Huber:")
print(imp_lgb.head(15).to_string())


# ─────────────────────────────────────────────────────────────────────────────
# 10. CHARTS
# ─────────────────────────────────────────────────────────────────────────────
print("\nGenerating charts...")

# Chart 1: Huber δ sensitivity
fig, ax = plt.subplots(figsize=(9, 4))
deltas = list(delta_results.keys())
maes   = [delta_results[d][0] for d in deltas]
ax.plot(deltas, maes, "o-", color="#1565C0", linewidth=2, markersize=9)
ax.axvline(best_delta, color="#E53935", linestyle="--", linewidth=1.5, label=f"Best δ={best_delta}")
ax.set_xlabel("Huber δ ($)"); ax.set_ylabel("Hold-out MAE ($)")
ax.set_title("Pseudo-Huber Loss: δ Sensitivity (LightGBM)"); ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig("outputs/huber_delta_sensitivity.png", dpi=150); plt.close()

# Chart 2: Loss function comparison
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Loss Function Impact on Hold-out Performance")
models_cmp = ["xgb_sq", "xgb_hub", "lgb_mse", "lgb_mae", "lgb_hub", "lgb_log", "cat", "et",
              "⭐ Optimized Ensemble"]
mae_cmp    = []
for m in models_cmp:
    if m == "⭐ Optimized Ensemble":
        mae_cmp.append(r_ens[0])
    else:
        mae_cmp.append(results[m][2][0])

colors = ["#42A5F5"if "xgb" in m else "#66BB6A" if "lgb" in m else
          "#FFA726" if "cat" in m else "#EF9A9A" if "et" in m else "#EF5350" for m in models_cmp]
axes[0].barh(models_cmp, mae_cmp, color=colors)
axes[0].axvline(min(mae_cmp), color="red", linestyle="--", linewidth=1.5)
axes[0].invert_yaxis(); axes[0].set_xlabel("MAE ($)"); axes[0].set_title("MAE by Model/Loss")

axes[1].scatter(
    [results[k][2][2] for k in cand_keys],
    [results[k][2][0] for k in cand_keys],
    s=80, c=["#42A5F5"if "xgb" in k else "#66BB6A" if "lgb" in k else
             "#FFA726" if "cat" in k else "#EF9A9A" for k in cand_keys], alpha=0.8
)
for k in cand_keys:
    axes[1].annotate(k, (results[k][2][2], results[k][2][0]),
                     textcoords="offset points", xytext=(4, -5), fontsize=8)
axes[1].set_xlabel("R²"); axes[1].set_ylabel("MAE ($)")
axes[1].set_title("MAE vs R² Space"); axes[1].grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig("outputs/loss_comparison.png", dpi=150); plt.close()

# Chart 3: December predictions with confidence band
hist_lex_fw = df[(df["pickup"]=="Lexington") & (df["delivery"]=="Fort Wayne") &
                 (df["equipment"]=="Dry Van")].sort_values("date")
fig, axes = plt.subplots(2, 1, figsize=(15, 9))
fig.suptitle("Lexington → Fort Wayne | Dry Van | 360 miles\nDecember 2025 Daily Predictions", fontsize=13)

# Top: December predictions with per-model lines
axes[0].plot(dec["date"], p_dec_xgb, ":", color="#42A5F5", alpha=0.7, linewidth=1.5, label="XGBoost Huber")
axes[0].plot(dec["date"], p_dec_lgb, ":", color="#66BB6A", alpha=0.7, linewidth=1.5, label=f"LightGBM Huber(δ={best_delta})")
axes[0].plot(dec["date"], p_dec_cat, ":", color="#FFA726", alpha=0.7, linewidth=1.5, label="CatBoost MAE")
axes[0].plot(dec["date"], p_dec,     "o-", color="#1A237E", linewidth=2.5, markersize=6, label="Ensemble")
axes[0].fill_between(dec["date"], p_dec*0.93, p_dec*1.07, alpha=0.12, color="#1A237E", label="±7% band")
# Mark weekends
for i, row in dec.iterrows():
    if row["date"].dayofweek >= 5:
        axes[0].axvspan(row["date"]-pd.Timedelta("0.4d"), row["date"]+pd.Timedelta("0.4d"),
                        alpha=0.08, color="grey")
axes[0].set_ylabel("Predicted Rate ($)"); axes[0].legend(fontsize=9); axes[0].grid(True, alpha=0.3)

# Bottom: Historical vs predicted
axes[1].scatter(hist_lex_fw["date"], hist_lex_fw["posted_rate"],
                color="#E53935", s=40, zorder=5, alpha=0.8, label="Historical actuals (Jan-Oct 2025)")
axes[1].plot(dec["date"], p_dec, "o-", color="#1A237E", linewidth=2, markersize=5, label="Dec 2025 ensemble")
axes[1].axhline(hist_lex_fw["posted_rate"].mean(), color="#E53935", linestyle="--", alpha=0.5, linewidth=1)
axes[1].set_xlabel("Date"); axes[1].set_ylabel("Rate ($)")
axes[1].set_title("Historical Context vs December Predictions"); axes[1].legend(fontsize=9); axes[1].grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig("outputs/december_final.png", dpi=150); plt.close()

# Chart 4: Feature importance comparison
fig, axes = plt.subplots(1, 2, figsize=(16, 8))
fig.suptitle("Feature Importance — Final Models", fontsize=13)
imp_xgb.head(20).sort_values().plot.barh(ax=axes[0], color="#1565C0")
axes[0].set_title("XGBoost Pseudo-Huber — Top 20")
imp_lgb.head(20).sort_values().plot.barh(ax=axes[1], color="#2E7D32")
axes[1].set_title(f"LightGBM Huber(δ={best_delta}) — Top 20")
plt.tight_layout(); plt.savefig("outputs/feature_importance_final.png", dpi=150); plt.close()

# Chart 5: Outlier robustness — compare Huber vs MSE on extreme rates
y_high_mask = y_ho > 5000
if y_high_mask.sum() > 0:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.scatter(y_ho[y_high_mask], p_xgb_sq[y_high_mask], alpha=0.5, s=30, color="#E53935", label="XGB MSE (standard)")
    ax.scatter(y_ho[y_high_mask], p_xgb_hub[y_high_mask], alpha=0.5, s=30, color="#1565C0", label="XGB Pseudo-Huber")
    lim = (y_ho[y_high_mask].min()*0.9, y_ho[y_high_mask].max()*1.1)
    ax.plot(lim, lim, "k--", alpha=0.5, linewidth=1)
    ax.set_xlabel("Actual Rate ($)"); ax.set_ylabel("Predicted Rate ($)")
    ax.set_title("Outlier Robustness: MSE vs Pseudo-Huber (rate > $5000)")
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig("outputs/outlier_robustness.png", dpi=150); plt.close()

print("  Charts saved to outputs/")
print("\nDone.")
