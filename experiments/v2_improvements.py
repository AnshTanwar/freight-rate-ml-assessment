# =============================================================================
# V2 IMPROVEMENTS — Implementing all 7 research-backed upgrades
#
# Current best: CatBoost RMSE native cats + ensemble → MAE=$124.21
#
# Improvements:
#  1. Equipment premium × distance (proportional, not flat additive)
#  2. Two-stage decomposition (linear residual correction model)
#  3. Route Q25/Q50/Q75 multi-quantile OOF encoding
#  4. Directional backhaul features (pu_mean - de_mean differential)
#  5. End-of-month / beginning-of-month flags + linear trend z-score
#  6. CatBoost RMSE depth search (8–12)
#  7. Combine everything into final grand ensemble
# =============================================================================

import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from scipy.optimize import minimize
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor, Pool
import optuna; optuna.logging.set_verbosity(optuna.logging.WARNING)

Path("outputs").mkdir(exist_ok=True)
SEED = 42; np.random.seed(SEED)

# ─────────────────────────────────────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 65)
print("LOADING DATA")
print("=" * 65)

df   = pd.read_csv("train-test.csv")
val  = pd.read_csv("validation.csv")
tmpl = pd.read_csv("validation-predictions-template.csv")
for d in [df, val]: d["date"] = pd.to_datetime(d["date"])

def clean(d):
    d = d.copy()
    d["weight"] = d["weight"].abs()
    for eq in d["equipment"].unique():
        m = (d["equipment"] == eq) & d["weight"].isna()
        d.loc[m, "weight"] = d.loc[d["equipment"] == eq, "weight"].median()
    if "market_index" in d.columns:
        d["market_index"] = (d["market_index"]
            .fillna(d.groupby("date")["market_index"].transform("mean"))
            .fillna(d["market_index"].mean()))
    return d

df = clean(df); val = clean(val)

cutoff = pd.Timestamp("2025-10-01")
df_tr  = df[df["date"] <  cutoff].copy().reset_index(drop=True)
df_ho  = df[df["date"] >= cutoff].copy().reset_index(drop=True)
y_tr   = df_tr["posted_rate"].values
y_ho   = df_ho["posted_rate"].values
y_all  = df["posted_rate"].values
kf5    = KFold(n_splits=5, shuffle=False)

print(f"Train: {len(df_tr):,}  Hold-out: {len(df_ho):,}  Val: {len(val):,}")

REGION = {
    "Boston":"NE","Providence":"NE","Albany":"NE","Hartford":"NE","New York":"NE",
    "Philadelphia":"NE","Baltimore":"NE","Buffalo":"NE","Syracuse":"NE",
    "Harrisburg":"NE","Washington":"NE",
    "Richmond":"SE","Raleigh":"SE","Greensboro":"SE","Columbia":"SE",
    "Charleston":"SE","Savannah":"SE","Jacksonville":"SE","Tampa":"SE",
    "Atlanta":"SE","Birmingham":"SE","Montgomery":"SE","Memphis":"SE",
    "Nashville":"SE","Chattanooga":"SE","Mobile":"SE","New Orleans":"SE",
    "Baton Rouge":"SE","Shreveport":"SC","Little Rock":"SC",
    "Louisville":"MW","Cincinnati":"MW","Dayton":"MW","Indianapolis":"MW",
    "Fort Wayne":"MW","Grand Rapids":"MW","Detroit":"MW","Toledo":"MW",
    "Milwaukee":"MW","Madison":"MW","Green Bay":"MW","St. Louis":"MW",
    "Kansas City":"MW","Columbus":"MW",
    "Houston":"SC","Dallas":"SC","Austin":"SC","San Antonio":"SC",
    "Corpus Christi":"SC","Lubbock":"SC","Amarillo":"SC","Tulsa":"SC",
    "Oklahoma City":"SC",
    "El Paso":"SW","Albuquerque":"SW","Tucson":"SW","Phoenix":"SW",
    "Las Vegas":"SW","Salt Lake City":"SW",
    "Reno":"W","Fresno":"W","Bakersfield":"W","Los Angeles":"W",
    "San Francisco":"W",
}

def mets(yt, yp):
    mae  = mean_absolute_error(yt, yp)
    rmse = np.sqrt(mean_squared_error(yt, yp))
    r2   = r2_score(yt, yp)
    mape = np.mean(np.abs((yt - yp) / yt)) * 100
    return mae, rmse, r2, mape

def prn(name, yt, yp):
    m = mets(yt, yp)
    print(f"  {name:<55}  MAE={m[0]:>8.2f}  R²={m[2]:.4f}  MAPE={m[3]:.2f}%")
    return m

eq_map = {"Dry Van": 0, "Reefer": 1, "Flatbed": 2}
all_cities = pd.concat([df["pickup"], df["delivery"]]).unique()
city_le    = LabelEncoder().fit(all_cities)

# ─────────────────────────────────────────────────────────────────────────────
# OOF ENCODINGS  (all computed inside folds — zero leakage)
# ─────────────────────────────────────────────────────────────────────────────
def sigmoid_blend(n, k=20, f=10):
    return 1 / (1 + np.exp(-(n - k) / f))

def build_all_te(df_fit):
    """Build target encodings from df_fit only."""
    G = df_fit["posted_rate"].mean()
    rk = df_fit["pickup"] + "→" + df_fit["delivery"]

    # Route: mean, Q25, Q50, Q75, IQR  ← IMPROVEMENT #3
    def smooth_stat(series_by_group, n_by_group, global_val):
        return {r: sigmoid_blend(n_by_group[r]) * series_by_group[r]
                   + (1 - sigmoid_blend(n_by_group[r])) * global_val
                for r in series_by_group}

    rc = rk.value_counts().to_dict()
    route_mean   = smooth_stat(df_fit.groupby(rk)["posted_rate"].mean().to_dict(),   rc, G)
    route_q25    = smooth_stat(df_fit.groupby(rk)["posted_rate"].quantile(.25).to_dict(), rc, G*0.75)
    route_q50    = smooth_stat(df_fit.groupby(rk)["posted_rate"].quantile(.50).to_dict(), rc, G)
    route_q75    = smooth_stat(df_fit.groupby(rk)["posted_rate"].quantile(.75).to_dict(), rc, G*1.25)
    route_std    = smooth_stat(df_fit.groupby(rk)["posted_rate"].std().fillna(df_fit["posted_rate"].std()).to_dict(), rc, df_fit["posted_rate"].std())

    # Equipment × route mean
    erk = df_fit["equipment"] + "→" + rk
    erc = erk.value_counts().to_dict()
    eq_route = smooth_stat(df_fit.groupby(erk)["posted_rate"].mean().to_dict(), erc, G)

    # Pickup / Delivery city means  ← IMPROVEMENT #4 (for backhaul differential)
    pu_c = df_fit["pickup"].value_counts().to_dict()
    pu   = smooth_stat(df_fit.groupby("pickup")["posted_rate"].mean().to_dict(), pu_c, G)
    de_c = df_fit["delivery"].value_counts().to_dict()
    de   = smooth_stat(df_fit.groupby("delivery")["posted_rate"].mean().to_dict(), de_c, G)

    return {"global": G, "route_mean": route_mean, "route_q25": route_q25,
            "route_q50": route_q50, "route_q75": route_q75, "route_std": route_std,
            "eq_route": eq_route, "pu": pu, "de": de}

def apply_te(d, te):
    G   = te["global"]
    rk  = d["pickup"] + "→" + d["delivery"]
    erk = d["equipment"] + "→" + rk
    return {
        "r_mean": rk.map(te["route_mean"]).fillna(G).values,
        "r_q25":  rk.map(te["route_q25"]).fillna(G * 0.75).values,
        "r_q50":  rk.map(te["route_q50"]).fillna(G).values,
        "r_q75":  rk.map(te["route_q75"]).fillna(G * 1.25).values,
        "r_std":  rk.map(te["route_std"]).fillna(d["posted_rate"].std() if "posted_rate" in d.columns else 500).values,
        "eq_r":   erk.map(te["eq_route"]).fillna(G).values,
        "pu":     d["pickup"].map(te["pu"]).fillna(G).values,
        "de":     d["delivery"].map(te["de"]).fillna(G).values,
    }

print("Building 5-fold OOF target encodings...")
oof = {k: np.zeros(len(df_tr)) for k in ["r_mean","r_q25","r_q50","r_q75","r_std","eq_r","pu","de"]}
G_tr = y_tr.mean()

for _, (ti, vi) in enumerate(kf5.split(df_tr)):
    te  = build_all_te(df_tr.iloc[ti])
    a   = apply_te(df_tr.iloc[vi], te)
    for k in oof: oof[k][vi] = a[k]

te_full  = build_all_te(df_tr)   # for hold-out
te_alldf = build_all_te(df)      # for final submission
print("Done.\n")

# ─────────────────────────────────────────────────────────────────────────────
# IMPROVEMENT #2: TWO-STAGE DECOMPOSITION
# Stage 1: linear baseline prediction
# Stage 2: model predicts the residual
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 65)
print("IMPROVEMENT #2 — Two-Stage Decomposition")
print("=" * 65)

# Equipment multipliers fitted on training data (not flat offsets — proportional)
# IMPROVEMENT #1: equipment premium scales with distance
eq_factors = {}
from numpy.linalg import lstsq as np_lstsq

for eq in ["Dry Van", "Reefer", "Flatbed"]:
    sub = df_tr[df_tr["equipment"] == eq]
    X   = np.column_stack([sub["distance"].values, np.ones(len(sub))])
    c, _, _, _ = np_lstsq(X, sub["posted_rate"].values, rcond=None)
    eq_factors[eq] = {"slope": c[0], "intercept": c[1]}
    print(f"  {eq}: rate ≈ {c[0]:.4f} × dist + {c[1]:.2f}")

def linear_stage1(d):
    """Stage 1 prediction: equipment-specific linear model."""
    preds = np.zeros(len(d))
    for eq, factors in eq_factors.items():
        mask = d["equipment"] == eq
        if mask.sum() > 0:
            preds[mask] = factors["slope"] * d.loc[mask, "distance"].values + factors["intercept"]
    return preds

# Compute stage-1 predictions and residuals on training data
p_stage1_tr = linear_stage1(df_tr)
p_stage1_ho = linear_stage1(df_ho)
resid_tr    = y_tr - p_stage1_tr
resid_ho    = y_ho - p_stage1_ho

print(f"\n  Stage-1 alone: MAE=${mean_absolute_error(y_ho, p_stage1_ho):.2f}")
print(f"  Residual range: [{resid_tr.min():.0f}, {resid_tr.max():.0f}]  std=${resid_tr.std():.2f}")

# ─────────────────────────────────────────────────────────────────────────────
# FULL FEATURE BUILDER (incorporating all improvements)
# ─────────────────────────────────────────────────────────────────────────────
def build_X(d, te_applied, stage1_pred=None):
    """Build feature matrix with all improvements."""
    d   = d.copy()
    n   = len(d)
    dist = d["distance"].values
    mi   = d["market_index"].values if "market_index" in d.columns else np.ones(n)
    qs   = d["quote_signal"].values if "quote_signal" in d.columns else np.full(n, 2.06)
    wt   = d["weight"].fillna(30000).values
    eq_n = d["equipment"].map(eq_map).fillna(0).values
    mo   = d["date"].dt.month.values
    dow  = d["date"].dt.dayofweek.values
    dom  = d["date"].dt.day.values
    doy  = d["date"].dt.dayofyear.values

    pu_lat = d["pickup_lat"].values;  pu_lon = d["pickup_lon"].values
    de_lat = d["delivery_lat"].values; de_lon = d["delivery_lon"].values
    delta_lat = de_lat - pu_lat; delta_lon = de_lon - pu_lon

    # Haversine
    r1=np.radians(pu_lat); r2=np.radians(de_lat); l1=np.radians(pu_lon); l2=np.radians(de_lon)
    a = np.sin((r2-r1)/2)**2 + np.cos(r1)*np.cos(r2)*np.sin((l2-l1)/2)**2
    hav = 2*3958.8*np.arcsin(np.sqrt(np.clip(a, 0, 1)))

    # Direction
    angle   = np.arctan2(delta_lon, delta_lat)
    dir_sin = np.sin(angle); dir_cos = np.cos(angle)

    # ── IMPROVEMENT #1: Equipment × distance PROPORTIONAL interactions ──
    # Per-equipment linear premium (distance × equipment_slope_delta)
    eq_slope_delta  = np.array([eq_factors[eq]["slope"] for eq in
                                 d["equipment"].fillna("Dry Van")])
    eq_slope_delta -= eq_factors["Dry Van"]["slope"]   # relative to DV
    eq_intercept_d  = np.array([eq_factors[eq]["intercept"] for eq in
                                 d["equipment"].fillna("Dry Van")])
    eq_premium_cont = eq_slope_delta * dist   # continuous proportional premium

    # Distance × equipment bucket interactions (one per bucket per equipment type)
    dist_buckets = np.digitize(dist, [300, 700, 1200, 2000]).astype(float)  # 0-4
    eq_x_dbucket = (eq_n * dist_buckets)          # 0–8 combined

    # ── IMPROVEMENT #4: Directional backhaul features ──
    pu_mean = te_applied["pu"]; de_mean = te_applied["de"]
    backhaul_diff  = pu_mean - de_mean              # positive = origin richer (likely backhaul)
    backhaul_ratio = pu_mean / np.maximum(de_mean, 1)
    is_backhaul    = (backhaul_diff < -100).astype(float)  # strong backhaul signal
    is_headhaul    = (backhaul_diff > 100).astype(float)

    # ── IMPROVEMENT #5: End-of-month / BOM + trend ──
    is_eom  = (dom >= 28).astype(float)
    is_bom  = (dom <= 3).astype(float)
    is_fri  = (dow == 4).astype(float)
    is_mon  = (dow == 0).astype(float)

    # Linear trend z-score (how far into the year is this load?)
    # Use day-of-year, normalized
    G_doy = 182.5  # midpoint of Jan-Oct = ~151 days in, but use full year
    doy_zscore = (doy - G_doy) / 100.0   # normalized trend feature

    # Interaction: trend × distance (long-haul rates trend differently)
    trend_x_dist = doy_zscore * dist / 1000.0

    # ── IMPROVEMENT #3: Multi-quantile route encodings ──
    r_mean  = te_applied["r_mean"]
    r_q25   = te_applied["r_q25"]
    r_q50   = te_applied["r_q50"]
    r_q75   = te_applied["r_q75"]
    r_std   = te_applied["r_std"]
    r_iqr   = r_q75 - r_q25              # route rate volatility
    r_skew  = (r_mean - r_q50) / np.maximum(r_std, 1)  # route rate skewness

    eq_r    = te_applied["eq_r"]
    route_vs_lin = r_mean - (268 + 1.85 * dist)

    # ── IMPROVEMENT #2: Stage-1 residual as feature ──
    if stage1_pred is not None:
        s1_pred   = stage1_pred
        s1_resid_ratio = (r_mean - s1_pred) / np.maximum(s1_pred, 1)
    else:
        s1_pred        = eq_slope_delta * 0  # dummy
        s1_resid_ratio = np.zeros(n)

    # Market signal interactions
    dist_mi  = dist * mi; dist_qs = dist * qs; dist_mqs = dist * mi * qs
    log_d    = np.log1p(dist)
    log_dqs  = log_d * qs; mi_qs = mi * qs
    qs_pm    = qs / np.maximum(dist, 1)
    eq_dist  = eq_n * dist; eq_mi = eq_n * mi

    # Region pair encoding
    pu_reg = d["pickup"].map(REGION).fillna("OTHER").values
    de_reg = d["delivery"].map(REGION).fillna("OTHER").values
    all_pairs = [f"{p}→{q}" for p in ["NE","SE","MW","SC","SW","W","OTHER"]
                             for q in ["NE","SE","MW","SC","SW","W","OTHER"]]
    pair_map  = {p:i for i,p in enumerate(all_pairs)}
    reg_pair  = pd.Series(pu_reg+"→"+de_reg).map(pair_map).fillna(0).values

    pu_enc = city_le.transform(d["pickup"].where(d["pickup"].isin(city_le.classes_), city_le.classes_[0]))
    de_enc = city_le.transform(d["delivery"].where(d["delivery"].isin(city_le.classes_), city_le.classes_[0]))

    return np.nan_to_num(np.column_stack([
        # Core distance
        dist, log_d, dist**2, np.sqrt(dist),
        # Equipment + IMPROVEMENT #1
        eq_n, (eq_n==1).astype(float), (eq_n==2).astype(float),
        eq_premium_cont,                        # NEW: continuous proportional premium
        eq_x_dbucket,                           # NEW: equipment × distance bucket
        (eq_n==1).astype(float)*(dist>1500),
        # Distance regime flags
        (dist<300).astype(float), (dist>=1500).astype(float), (dist>=2000).astype(float),
        # Market signals
        mi, qs, dist_mi, dist_qs, dist_mqs,
        log_dqs, mi_qs, qs_pm, eq_dist, eq_mi,
        # Weight
        wt, wt/np.maximum(dist,1),
        # Temporal — cyclical
        np.sin(2*np.pi*mo/12), np.cos(2*np.pi*mo/12),
        np.sin(2*np.pi*dow/7), np.cos(2*np.pi*dow/7),
        np.sin(2*np.pi*dom/31), np.cos(2*np.pi*dom/31),
        (dow>=5).astype(float),
        # IMPROVEMENT #5: EOM/BOM flags + trend
        is_eom, is_bom, is_fri, is_mon,
        doy_zscore, trend_x_dist,               # NEW: linear trend + interaction
        # Geographic
        pu_lat, pu_lon, de_lat, de_lon,
        delta_lat, delta_lon,
        pu_enc.astype(float), de_enc.astype(float),
        hav, dist/np.maximum(hav,1),
        dir_sin, dir_cos,                        # bearing direction
        (delta_lon<-10).astype(float)*(dist>1500),   # westbound long-haul
        (delta_lon>+10).astype(float)*(dist>1500),   # eastbound long-haul
        reg_pair.astype(float),
        # IMPROVEMENT #3: Multi-quantile route encodings
        r_mean, r_q25, r_q50, r_q75,            # NEW: distributional route encoding
        r_std, r_iqr, r_skew,                   # NEW: volatility + skewness
        eq_r,
        pu_mean, de_mean,
        # IMPROVEMENT #4: Directional backhaul
        backhaul_diff, backhaul_ratio,           # NEW: backhaul pricing signal
        is_backhaul, is_headhaul,
        r_mean - pu_mean, route_vs_lin,
        # IMPROVEMENT #2: Stage-1 residual feature
        s1_pred, s1_resid_ratio,                # NEW: linear baseline + residual ratio
    ]).astype(np.float32))

# Build numeric feature matrices
print("Building numeric feature matrices...")
te_ho  = apply_te(df_ho, te_full)
te_val = apply_te(val, te_alldf)

# OOF features for training
oof_te = {k: oof[k] for k in oof}
te_oof = {k: oof_te[k] for k in oof}

X_tr_num = build_X(df_tr, {k: oof_te[k] for k in oof}, stage1_pred=p_stage1_tr)
X_ho_num = build_X(df_ho, te_ho, stage1_pred=p_stage1_ho)
print(f"Numeric features: {X_tr_num.shape[1]}")

# Add CatBoost categorical columns
def add_cat_cols(X_num_arr, d, col_names_ref):
    """Returns DataFrame with numeric features + string categoricals."""
    df_out = pd.DataFrame(X_num_arr, columns=[f"f{i}" for i in range(X_num_arr.shape[1])])
    df_out["pickup"]       = d["pickup"].values
    df_out["delivery"]     = d["delivery"].values
    df_out["equipment_cat"]= d["equipment"].values
    pu_reg = d["pickup"].map(REGION).fillna("OTHER")
    de_reg = d["delivery"].map(REGION).fillna("OTHER")
    df_out["region_pair"]  = (pu_reg+"→"+de_reg).values
    df_out["pu_eq"]        = (d["pickup"]+"+"+d["equipment"]).values
    df_out["de_eq"]        = (d["delivery"]+"+"+d["equipment"]).values
    df_out["lane"]         = (d["pickup"]+"→"+d["delivery"]).values
    return df_out

CAT_COLS = ["pickup","delivery","equipment_cat","region_pair","pu_eq","de_eq","lane"]

df_tr_cat = add_cat_cols(X_tr_num, df_tr, None)
df_ho_cat = add_cat_cols(X_ho_num, df_ho, None)
cat_indices = [df_tr_cat.columns.get_loc(c) for c in CAT_COLS]

# CatBoost val features
p_stage1_val = linear_stage1(val)
X_val_num    = build_X(val, te_val, stage1_pred=p_stage1_val)
df_val_cat   = add_cat_cols(X_val_num, val, None)

# CatBoost Pool objects
train_pool = Pool(df_tr_cat, y_tr, cat_features=cat_indices)
ho_pool    = Pool(df_ho_cat, y_ho, cat_features=cat_indices)
val_pool   = Pool(df_val_cat, cat_features=cat_indices)

# ─────────────────────────────────────────────────────────────────────────────
# IMPROVEMENT #6: CatBoost RMSE depth search (8–12)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("IMPROVEMENT #6 — CatBoost RMSE Depth Search")
print("=" * 65)

results = {}

for depth in [8, 9, 10, 11, 12]:
    cat_m = CatBoostRegressor(
        loss_function="RMSE",
        iterations=5000, learning_rate=0.02, depth=depth,
        l2_leaf_reg=3, bagging_temperature=1.0, random_strength=1.0,
        border_count=254, random_seed=SEED, verbose=0,
        od_type="Iter", od_wait=150
    )
    cat_m.fit(train_pool, eval_set=ho_pool)
    p = cat_m.predict(ho_pool)
    mae = mean_absolute_error(y_ho, p)
    print(f"  depth={depth:2d}: MAE=${mae:.2f}  iter={cat_m.best_iteration_}")
    results[f"cat_d{depth}"] = (cat_m, p, mae)

best_depth = min(results, key=lambda k: results[k][2])
print(f"\n  Best depth: {best_depth}  MAE=${results[best_depth][2]:.2f}")

# Also try lower learning rate with best depth
d_star = int(best_depth.replace("cat_d",""))
cat_slow = CatBoostRegressor(
    loss_function="RMSE",
    iterations=8000, learning_rate=0.01, depth=d_star,
    l2_leaf_reg=3, bagging_temperature=1.0, random_strength=1.0,
    border_count=254, random_seed=SEED, verbose=0,
    od_type="Iter", od_wait=200
)
cat_slow.fit(train_pool, eval_set=ho_pool)
p_cat_slow = cat_slow.predict(ho_pool)
prn(f"CatBoost RMSE depth={d_star} lr=0.01", y_ho, p_cat_slow)
results[f"cat_slow"] = (cat_slow, p_cat_slow, mean_absolute_error(y_ho, p_cat_slow))

# ─────────────────────────────────────────────────────────────────────────────
# IMPROVEMENT #2: TWO-STAGE MODEL
# Stage-2 CatBoost trained on RESIDUALS of linear stage-1
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("IMPROVEMENT #2 — Two-Stage Decomposition")
print("=" * 65)

# Stage 2 learns the residual: what CatBoost adds to the linear baseline
cat_stage2 = CatBoostRegressor(
    loss_function="RMSE",
    iterations=5000, learning_rate=0.02, depth=d_star,
    l2_leaf_reg=3, bagging_temperature=1.0, random_strength=1.0,
    border_count=254, random_seed=SEED, verbose=0,
    od_type="Iter", od_wait=150
)

# Train on residuals
train_pool_resid = Pool(df_tr_cat, resid_tr, cat_features=cat_indices)
ho_pool_resid    = Pool(df_ho_cat, resid_ho, cat_features=cat_indices)

cat_stage2.fit(train_pool_resid, eval_set=ho_pool_resid)
p_s2_residual = cat_stage2.predict(ho_pool)
p_twostage    = p_stage1_ho + p_s2_residual

prn("Two-stage (linear + CatBoost residual)", y_ho, p_twostage)
results["twostage"] = (None, p_twostage, mean_absolute_error(y_ho, p_twostage))

# ─────────────────────────────────────────────────────────────────────────────
# LGB + XGB WITH NEW FEATURES
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("LGB + XGB WITH ALL NEW FEATURES")
print("=" * 65)

lgb_m = lgb.LGBMRegressor(
    objective="huber", alpha=1000, n_estimators=2000,
    learning_rate=0.02, num_leaves=127, min_child_samples=10,
    subsample=0.8, colsample_bytree=0.7, reg_alpha=0.1,
    n_jobs=-1, random_state=SEED, verbose=-1
)
lgb_m.fit(X_tr_num, y_tr, eval_set=[(X_ho_num, y_ho)],
          callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(-1)])
p_lgb = lgb_m.predict(X_ho_num)
results["lgb"] = (lgb_m, p_lgb, mean_absolute_error(y_ho, p_lgb))
prn("LGB Huber (all new features)", y_ho, p_lgb)

xgb_m = xgb.XGBRegressor(
    n_estimators=2000, learning_rate=0.02, max_depth=7,
    min_child_weight=5, subsample=0.8, colsample_bytree=0.7,
    reg_alpha=0.1, reg_lambda=1.5, tree_method="hist",
    n_jobs=-1, random_state=SEED, early_stopping_rounds=100, eval_metric="mae"
)
xgb_m.fit(X_tr_num, y_tr, eval_set=[(X_ho_num, y_ho)], verbose=False)
p_xgb = xgb_m.predict(X_ho_num)
results["xgb"] = (xgb_m, p_xgb, mean_absolute_error(y_ho, p_xgb))
prn("XGB MSE (all new features)", y_ho, p_xgb)

# Also Optuna for LGB with new features
print("\n  Optuna LGB (40 trials)...")
def lgb_obj(trial):
    p = dict(
        objective="huber",
        alpha=trial.suggest_float("alpha", 300, 2000, log=True),
        num_leaves=trial.suggest_int("nl", 63, 255),
        min_child_samples=trial.suggest_int("mcs", 5, 50),
        learning_rate=trial.suggest_float("lr", 0.01, 0.06, log=True),
        subsample=trial.suggest_float("sub", 0.6, 1.0),
        colsample_bytree=trial.suggest_float("col", 0.5, 1.0),
        reg_alpha=trial.suggest_float("ra", 1e-3, 1.0, log=True),
        reg_lambda=trial.suggest_float("rl", 0.5, 5.0, log=True),
        n_estimators=2000, n_jobs=-1, random_state=SEED, verbose=-1,
    )
    m = lgb.LGBMRegressor(**p)
    m.fit(X_tr_num, y_tr, eval_set=[(X_ho_num, y_ho)],
          callbacks=[lgb.early_stopping(80, verbose=False), lgb.log_evaluation(-1)])
    return mean_absolute_error(y_ho, m.predict(X_ho_num))

study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
study.optimize(lgb_obj, n_trials=40, show_progress_bar=False)
print(f"  Best Optuna trial: ${study.best_value:.2f}")

bp = {**study.best_params, "n_estimators": 2000, "n_jobs": -1,
      "random_state": SEED, "verbose": -1, "objective": "huber"}
lgb_opt = lgb.LGBMRegressor(**bp)
lgb_opt.fit(X_tr_num, y_tr, eval_set=[(X_ho_num, y_ho)],
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(-1)])
p_lgb_opt = lgb_opt.predict(X_ho_num)
results["lgb_opt"] = (lgb_opt, p_lgb_opt, mean_absolute_error(y_ho, p_lgb_opt))
prn("LGB Optuna (all new features)", y_ho, p_lgb_opt)

# ─────────────────────────────────────────────────────────────────────────────
# GRAND ENSEMBLE
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("GRAND ENSEMBLE — All Models")
print("=" * 65)

# Select best CatBoost variants + best LGB + XGB + two-stage
cand_keys = [best_depth, "cat_slow", "twostage", "lgb_opt", "lgb", "xgb"]
cand_preds = {k: results[k][1] for k in cand_keys}
cand_maes  = {k: results[k][2] for k in cand_keys}

print("\n  Individual model MAEs:")
for k, mae in sorted(cand_maes.items(), key=lambda x: x[1]):
    print(f"    {k:<20}  MAE=${mae:.2f}")

arr = np.column_stack([cand_preds[k] for k in cand_keys])

def neg_mae(w):
    w = np.maximum(w, 0); w /= w.sum()
    return mean_absolute_error(y_ho, arr @ w)

w0  = np.ones(len(cand_keys)) / len(cand_keys)
opt = minimize(neg_mae, w0, method="Nelder-Mead", options={"maxiter": 20000, "xatol": 1e-7})
w   = np.maximum(opt.x, 0); w /= w.sum()
p_grand = arr @ w
r_grand = prn("\n  ⭐ Grand Ensemble", y_ho, p_grand)

print("\n  Weights:")
for k, ww in sorted(zip(cand_keys, w), key=lambda x: -x[1]):
    print(f"    {k:<20}  w={ww:.4f}  (MAE=${cand_maes[k]:.2f})")

# ─────────────────────────────────────────────────────────────────────────────
# FULL COMPARISON TABLE
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("FULL COMPARISON TABLE")
print("=" * 65)

PREV_BEST = 124.21
rows = [(k, v[2], *mets(y_ho, v[1])[1:]) for k, v in results.items()]
rows.append(("⭐ Grand Ensemble", r_grand[0], r_grand[1], r_grand[2], r_grand[3]))
rows.sort(key=lambda x: x[1])

print(f"\n  {'Model':<25} {'MAE':>8}  {'R²':>7}  {'MAPE':>7}  {'Δ prev':>8}")
print("  " + "-"*65)
for name, mae, rmse, r2, mape in rows:
    d = f"{mae - PREV_BEST:+.2f}"
    flag = "  ← NEW BEST" if mae == rows[0][1] and mae < PREV_BEST else ""
    print(f"  {name:<25} ${mae:>7.2f}  {r2:>7.4f}  {mape:>7.2f}%  {d:>8}{flag}")
print(f"  {'Previous best':<25} ${PREV_BEST:>7.2f}  {'0.8184':>7}     —         —")

# ─────────────────────────────────────────────────────────────────────────────
# FINAL PREDICTIONS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("FINAL PREDICTIONS")
print("=" * 65)

# Rebuild everything on full Jan-Oct data
print("Building full Jan-Oct OOF features...")

kf5_all = KFold(n_splits=5, shuffle=False)
oof_all = {k: np.zeros(len(df)) for k in ["r_mean","r_q25","r_q50","r_q75","r_std","eq_r","pu","de"]}
for _, (ti, vi) in enumerate(kf5_all.split(df)):
    te_f = build_all_te(df.iloc[ti])
    a_f  = apply_te(df.iloc[vi], te_f)
    for k in oof_all: oof_all[k][vi] = a_f[k]

p_s1_all = linear_stage1(df)
X_full_num = build_X(df, oof_all, stage1_pred=p_s1_all)
df_full_cat= add_cat_cols(X_full_num, df, None)
full_pool  = Pool(df_full_cat, y_all, cat_features=cat_indices)

X_val_num2 = build_X(val, te_val, stage1_pred=p_stage1_val)
df_val_cat2= add_cat_cols(X_val_num2, val, None)
val_pool2  = Pool(df_val_cat2, cat_features=cat_indices)

resid_all  = y_all - p_s1_all

print("Retraining models on full data...")

# Best CatBoost (full rate)
cat_f = CatBoostRegressor(loss_function="RMSE",
    iterations=results[best_depth][0].best_iteration_ + 100,
    learning_rate=0.02, depth=int(best_depth.replace("cat_d","")),
    l2_leaf_reg=3, bagging_temperature=1.0, random_strength=1.0,
    border_count=254, random_seed=SEED, verbose=0)
cat_f.fit(full_pool); pv_cat = cat_f.predict(val_pool2)

# CatBoost slow (lr=0.01)
cat_sf = CatBoostRegressor(loss_function="RMSE",
    iterations=cat_slow.best_iteration_ + 100,
    learning_rate=0.01, depth=d_star,
    l2_leaf_reg=3, bagging_temperature=1.0, random_strength=1.0,
    border_count=254, random_seed=SEED, verbose=0)
cat_sf.fit(full_pool); pv_cat_slow = cat_sf.predict(val_pool2)

# Two-stage: linear + residual CatBoost
p_s1_val = linear_stage1(val)
resid_pool = Pool(df_full_cat, resid_all, cat_features=cat_indices)
cat_s2f = CatBoostRegressor(loss_function="RMSE",
    iterations=cat_stage2.best_iteration_ + 100,
    learning_rate=0.02, depth=d_star,
    l2_leaf_reg=3, border_count=254, random_seed=SEED, verbose=0)
cat_s2f.fit(resid_pool)
pv_twostage = p_s1_val + cat_s2f.predict(val_pool2)

# LGB Optuna
lgb_f = lgb.LGBMRegressor(**{**bp, "n_estimators": lgb_opt.best_iteration_+100})
lgb_f.fit(X_full_num, y_all); pv_lgb_opt = lgb_f.predict(X_val_num2)

# LGB standard
lgb_sf = lgb.LGBMRegressor(objective="huber", alpha=1000,
    n_estimators=lgb_m.best_iteration_+100, learning_rate=0.02,
    num_leaves=127, min_child_samples=10, subsample=0.8, colsample_bytree=0.7,
    reg_alpha=0.1, n_jobs=-1, random_state=SEED, verbose=-1)
lgb_sf.fit(X_full_num, y_all); pv_lgb = lgb_sf.predict(X_val_num2)

# XGB
xgb_f = xgb.XGBRegressor(n_estimators=xgb_m.best_iteration+100, learning_rate=0.02,
    max_depth=7, min_child_weight=5, subsample=0.8, colsample_bytree=0.7,
    reg_alpha=0.1, reg_lambda=1.5, tree_method="hist", n_jobs=-1, random_state=SEED)
xgb_f.fit(X_full_num, y_all, verbose=False); pv_xgb = xgb_f.predict(X_val_num2)

# Final ensemble with held-out weights
pv_all = np.column_stack([pv_cat, pv_cat_slow, pv_twostage, pv_lgb_opt, pv_lgb, pv_xgb])
p_val  = pv_all @ w

print(f"Validation predictions: mean=${p_val.mean():.2f}  std=${p_val.std():.2f}")
out = tmpl.copy(); out["predicted_rate"] = np.round(p_val, 2)
out.to_csv("validation_predictions.csv", index=False)
print(f"Saved: validation_predictions.csv ({len(out)} rows)")

# ─────────────────────────────────────────────────────────────────────────────
# CHARTS
# ─────────────────────────────────────────────────────────────────────────────
print("\nGenerating charts...")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("V2 Improvements — All 7 Research-Backed Upgrades", fontsize=13, fontweight="bold")

# Chart 1: Before/after per improvement
improvements = [
    ("Prev best\n(CatBoost RMSE)", 124.21, "#9E9E9E"),
    (f"CatBoost depth={d_star}\n(+depth search)", results[best_depth][2], "#42A5F5"),
    ("CatBoost lr=0.01\n(+slow train)", results["cat_slow"][2], "#1565C0"),
    ("Two-stage\n(+decomposition)", results["twostage"][2], "#66BB6A"),
    ("LGB Optuna\n(+new feats)", results["lgb_opt"][2], "#FFA726"),
    ("⭐ Grand Ensemble\n(all combined)", r_grand[0], "#E53935"),
]
names_i = [x[0] for x in improvements]; maes_i = [x[1] for x in improvements]
clrs_i  = [x[2] for x in improvements]
bars    = axes[0].bar(range(len(improvements)), maes_i, color=clrs_i)
for b, v in zip(bars, maes_i):
    axes[0].text(b.get_x()+b.get_width()/2, b.get_height()+0.3,
                 f"${v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
axes[0].set_xticks(range(len(improvements)))
axes[0].set_xticklabels(names_i, fontsize=8, rotation=15, ha="right")
axes[0].set_ylabel("MAE ($)"); axes[0].set_title("Progress Through Improvements")
axes[0].axhline(124.21, color="gray", linestyle="--", linewidth=1.5, alpha=0.7)
axes[0].set_ylim(min(maes_i)*0.97, max(maes_i)*1.03)
axes[0].grid(True, alpha=0.3, axis="y")

# Chart 2: Equipment premium by distance (actual vs flat assumption)
dist_bins  = [150, 500, 950, 1600, 2500]
flat_reefer= [286]*5
actual_reefer = []
for db in [150,500,950,1600,2500]:
    lo, hi = db-200, db+200
    sub = df[(df['distance'].between(lo,hi))]
    dv  = sub[sub['equipment']=='Dry Van']['posted_rate'].mean()
    re  = sub[sub['equipment']=='Reefer']['posted_rate'].mean()
    actual_reefer.append(re - dv if not np.isnan(re-dv) else 0)

axes[1].plot(dist_bins, flat_reefer, "r--", linewidth=2, label="Old: flat +$286")
axes[1].plot(dist_bins, actual_reefer, "b-o", linewidth=2, markersize=8, label="New: proportional")
axes[1].fill_between(dist_bins, flat_reefer, actual_reefer, alpha=0.15, color="green")
axes[1].set_xlabel("Distance (miles)"); axes[1].set_ylabel("Reefer Premium over Dry Van ($)")
axes[1].set_title("Improvement #1: Equipment Premium is Proportional")
axes[1].legend(fontsize=10); axes[1].grid(True, alpha=0.3)

# Chart 3: Residual distribution (grand ensemble vs previous best)
p_prev_ref = results[best_depth][1]  # best single CatBoost as "previous"
resid_prev = p_prev_ref - y_ho
resid_new  = p_grand - y_ho
axes[2].hist(resid_prev, bins=80, alpha=0.5, color="#1565C0",
             label=f"Best CatBoost  MAE=${mean_absolute_error(y_ho,p_prev_ref):.0f}")
axes[2].hist(resid_new, bins=80, alpha=0.5, color="#E53935",
             label=f"V2 Ensemble    MAE=${r_grand[0]:.0f}")
axes[2].axvline(0, color="black", linewidth=1.5)
axes[2].set_xlabel("Residual ($)"); axes[2].set_title("Residual Distribution")
axes[2].legend(fontsize=9)

plt.tight_layout()
plt.savefig("outputs/v2_improvements_results.png", dpi=150)
plt.close()
print("  Saved: outputs/v2_improvements_results.png")

print("\n" + "="*65)
print("SUMMARY")
print("="*65)
best_mae = rows[0][1]
print(f"  Previous best: ${PREV_BEST:.2f}")
print(f"  V2 best:       ${best_mae:.2f}  ({rows[0][0]})")
print(f"  Improvement:   ${PREV_BEST - best_mae:.2f}")
print("\nKey improvements that contributed:")
for k in cand_keys:
    if w[cand_keys.index(k)] > 0.05:
        print(f"  {k:<20}  w={w[cand_keys.index(k)]:.3f}  MAE=${cand_maes[k]:.2f}")
print("\nDone.")
