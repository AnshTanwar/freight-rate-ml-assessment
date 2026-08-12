# =============================================================================
# CATBOOST WITH NATIVE CATEGORICAL FEATURES
#
# Key insight: CatBoost's ordered target encoding is mathematically leak-free
# by construction — it processes each row using only the rows BEFORE it
# (in random order), acting as an online Bayesian estimator.
#
# This means we can pass raw "pickup", "delivery", "equipment" strings and
# CatBoost automatically learns city-pair interactions with zero manual OOF.
#
# We test 4 configurations:
#   A) Pure CatBoost — only raw features + string cats (no manual TE at all)
#   B) CatBoost + directional features (Week-1 corridor engineering)
#   C) CatBoost Optuna-tuned
#   D) Grand ensemble: best CatBoost + best LGB + best XGB from previous work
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
# 1. DATA
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 65)
print("LOADING & CLEANING DATA")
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

print(f"Train: {len(df_tr):,}  Hold-out: {len(df_ho):,}  Val: {len(val):,}")

# Region map for corridor features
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


# ─────────────────────────────────────────────────────────────────────────────
# 2. FEATURE BUILDERS
# ─────────────────────────────────────────────────────────────────────────────

def build_numeric_features(d):
    """Pure numeric features — no city encoding."""
    dist = d["distance"].values
    mi   = d["market_index"].values if "market_index" in d.columns else np.ones(len(d))
    qs   = d["quote_signal"].values if "quote_signal" in d.columns else np.full(len(d), 2.06)
    wt   = d["weight"].fillna(30000).values
    eq_map = {"Dry Van": 0, "Reefer": 1, "Flatbed": 2}
    eq_n = d["equipment"].map(eq_map).fillna(0).values
    mo   = d["date"].dt.month.values
    dow  = d["date"].dt.dayofweek.values
    dom  = d["date"].dt.day.values

    pu_lat = d["pickup_lat"].values;   pu_lon = d["pickup_lon"].values
    de_lat = d["delivery_lat"].values; de_lon = d["delivery_lon"].values
    delta_lat = de_lat - pu_lat
    delta_lon = de_lon - pu_lon

    # Haversine
    r1 = np.radians(pu_lat); r2 = np.radians(de_lat)
    l1 = np.radians(pu_lon); l2 = np.radians(de_lon)
    a  = np.sin((r2-r1)/2)**2 + np.cos(r1)*np.cos(r2)*np.sin((l2-l1)/2)**2
    hav = 2*3958.8*np.arcsin(np.sqrt(np.clip(a, 0, 1)))

    # Directional corridor features (Week-1)
    angle    = np.arctan2(delta_lon, delta_lat)
    dir_sin  = np.sin(angle)
    dir_cos  = np.cos(angle)
    is_wb_long = ((delta_lon < -10) & (dist > 1500)).astype(float)
    is_eb_long = ((delta_lon > +10) & (dist > 1500)).astype(float)
    is_xcontry = (dist > 2000).astype(float)

    # Region pair as integer
    pu_reg = d["pickup"].map(REGION).fillna("OTHER")
    de_reg = d["delivery"].map(REGION).fillna("OTHER")
    all_pairs = [f"{p}→{q}" for p in ["NE","SE","MW","SC","SW","W","OTHER"]
                             for q in ["NE","SE","MW","SC","SW","W","OTHER"]]
    pair_map  = {p: i for i, p in enumerate(all_pairs)}
    reg_pair  = (pu_reg + "→" + de_reg).map(pair_map).fillna(0).values

    return pd.DataFrame({
        # Distance
        "distance":   dist,
        "log_dist":   np.log1p(dist),
        "dist_sq":    dist**2,
        "sqrt_dist":  np.sqrt(dist),
        # Equipment numeric
        "eq_num":     eq_n,
        "eq_R":       (eq_n==1).astype(float),
        "eq_F":       (eq_n==2).astype(float),
        "reefer_long":(eq_n==1).astype(float)*(dist>1500).astype(float),
        # Distance regimes
        "dist_lt300": (dist<300).astype(float),
        "dist_ge1500":(dist>=1500).astype(float),
        # Market signals
        "market_index": mi,
        "quote_signal": qs,
        "dist_mi":    dist*mi,
        "dist_qs":    dist*qs,
        "dist_mqs":   dist*mi*qs,
        "log_qs":     np.log1p(dist)*qs,
        "mi_qs":      mi*qs,
        "qs_pm":      qs/np.maximum(dist, 1),
        "eq_dist":    eq_n*dist,
        "eq_mi":      eq_n*mi,
        # Weight
        "weight":     wt,
        "density":    wt/np.maximum(dist, 1),
        # Temporal (cyclical)
        "mo_sin":     np.sin(2*np.pi*mo/12),
        "mo_cos":     np.cos(2*np.pi*mo/12),
        "dow_sin":    np.sin(2*np.pi*dow/7),
        "dow_cos":    np.cos(2*np.pi*dow/7),
        "dom_sin":    np.sin(2*np.pi*dom/31),
        "dom_cos":    np.cos(2*np.pi*dom/31),
        "is_we":      (dow>=5).astype(float),
        # Geographic
        "pu_lat":     pu_lat,
        "pu_lon":     pu_lon,
        "de_lat":     de_lat,
        "de_lon":     de_lon,
        "delta_lat":  delta_lat,
        "delta_lon":  delta_lon,
        "haversine":  hav,
        "detour":     dist/np.maximum(hav, 1),
        # Directional
        "dir_sin":    dir_sin,
        "dir_cos":    dir_cos,
        "is_wb_long": is_wb_long,
        "is_eb_long": is_eb_long,
        "is_xcontry": is_xcontry,
        "reg_pair":   reg_pair,
    })

def add_cat_cols(df_num, d):
    """Add raw string categorical columns for CatBoost."""
    df_out = df_num.copy()
    df_out["pickup"]   = d["pickup"].values
    df_out["delivery"] = d["delivery"].values
    # equipment already encoded numerically, also add as string for cats
    df_out["equipment_cat"] = d["equipment"].values
    # Region pair as string (richer than integer)
    pu_reg = d["pickup"].map(REGION).fillna("OTHER")
    de_reg = d["delivery"].map(REGION).fillna("OTHER")
    df_out["region_pair"] = (pu_reg + "→" + de_reg).values
    # Pickup + equipment (lane × equipment type)
    df_out["pu_eq"] = (d["pickup"] + "+" + d["equipment"]).values
    df_out["de_eq"] = (d["delivery"] + "+" + d["equipment"]).values
    # Full lane (pickup → delivery) as a string category
    df_out["lane"] = (d["pickup"] + "→" + d["delivery"]).values
    return df_out

# ─────────────────────────────────────────────────────────────────────────────
# 3. BUILD FEATURE MATRICES
# ─────────────────────────────────────────────────────────────────────────────
print("\nBuilding feature matrices...")

# Numeric only (for LGB/XGB reference)
X_tr_num = build_numeric_features(df_tr)
X_ho_num = build_numeric_features(df_ho)
X_val_num= build_numeric_features(val)

# With string categoricals (for CatBoost)
X_tr_cat = add_cat_cols(X_tr_num, df_tr)
X_ho_cat = add_cat_cols(X_ho_num, df_ho)
X_val_cat= add_cat_cols(X_val_num, val)

CAT_COLS = ["pickup", "delivery", "equipment_cat", "region_pair", "pu_eq", "de_eq", "lane"]
cat_indices = [X_tr_cat.columns.get_loc(c) for c in CAT_COLS]

print(f"Numeric features: {X_tr_num.shape[1]}")
print(f"Total features (with cats): {X_tr_cat.shape[1]}")
print(f"Categorical columns: {CAT_COLS}")

# CatBoost Pool objects (efficient for repeated use)
train_pool = Pool(X_tr_cat, y_tr, cat_features=cat_indices)
ho_pool    = Pool(X_ho_cat, y_ho, cat_features=cat_indices)
val_pool   = Pool(X_val_cat,      cat_features=cat_indices)


# ─────────────────────────────────────────────────────────────────────────────
# 4. CONFIGURATION A — Pure CatBoost with Native Cats (no manual encoding)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("A. PURE CATBOOST — Native Ordered Target Encoding")
print("=" * 65)

results = {}

# A1: MAE loss
cat_mae = CatBoostRegressor(
    loss_function="MAE",
    iterations=5000, learning_rate=0.02, depth=8,
    l2_leaf_reg=3, bagging_temperature=1.0,
    random_strength=1.0, border_count=254,
    random_seed=SEED, verbose=0,
    od_type="Iter", od_wait=150
)
cat_mae.fit(train_pool, eval_set=ho_pool)
p_cat_mae = cat_mae.predict(ho_pool)
results["cat_mae"] = prn("CatBoost MAE (native cats)", y_ho, p_cat_mae)

# A2: RMSE loss
cat_rmse = CatBoostRegressor(
    loss_function="RMSE",
    iterations=5000, learning_rate=0.02, depth=8,
    l2_leaf_reg=3, bagging_temperature=1.0,
    random_strength=1.0, border_count=254,
    random_seed=SEED, verbose=0,
    od_type="Iter", od_wait=150
)
cat_rmse.fit(train_pool, eval_set=ho_pool)
p_cat_rmse = cat_rmse.predict(ho_pool)
results["cat_rmse"] = prn("CatBoost RMSE (native cats)", y_ho, p_cat_rmse)

# A3: Huber loss (CatBoost native Huber)
cat_hub = CatBoostRegressor(
    loss_function="Huber:delta=200",
    iterations=5000, learning_rate=0.02, depth=8,
    l2_leaf_reg=3, bagging_temperature=1.0,
    random_strength=1.0, border_count=254,
    random_seed=SEED, verbose=0,
    od_type="Iter", od_wait=150
)
cat_hub.fit(train_pool, eval_set=ho_pool)
p_cat_hub = cat_hub.predict(ho_pool)
results["cat_hub"] = prn("CatBoost Huber δ=200 (native cats)", y_ho, p_cat_hub)

# A4: Lossguide growth policy (leaf-wise like LGB)
cat_lg = CatBoostRegressor(
    loss_function="MAE",
    grow_policy="Lossguide",
    max_leaves=127,
    iterations=5000, learning_rate=0.02,
    l2_leaf_reg=3, border_count=254,
    random_seed=SEED, verbose=0,
    od_type="Iter", od_wait=150
)
cat_lg.fit(train_pool, eval_set=ho_pool)
p_cat_lg = cat_lg.predict(ho_pool)
results["cat_lg"] = prn("CatBoost Lossguide (leaf-wise) MAE", y_ho, p_cat_lg)


# ─────────────────────────────────────────────────────────────────────────────
# 5. CONFIGURATION B — CatBoost + LGB Comparison (same numeric features)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("B. CATBOOST vs LGB — same numeric features for fair comparison")
print("=" * 65)

# LGB on pure numeric (no OOF TE — same playing field as CatBoost pure)
lgb_num = lgb.LGBMRegressor(
    objective="huber", alpha=1000, n_estimators=5000,
    learning_rate=0.02, num_leaves=127, min_child_samples=10,
    subsample=0.8, colsample_bytree=0.7, reg_alpha=0.1,
    n_jobs=-1, random_state=SEED, verbose=-1
)
lgb_num.fit(
    X_tr_num.values, y_tr,
    eval_set=[(X_ho_num.values, y_ho)],
    callbacks=[lgb.early_stopping(150, verbose=False), lgb.log_evaluation(-1)]
)
p_lgb_num = lgb_num.predict(X_ho_num.values)
results["lgb_num"] = prn("LGB Huber (numeric only, no OOF TE)", y_ho, p_lgb_num)

best_cat_mae = min(
    results["cat_mae"][0], results["cat_rmse"][0],
    results["cat_hub"][0], results["cat_lg"][0]
)
print(f"\n  Best CatBoost (native cats): ${best_cat_mae:.2f}")
print(f"  LGB (pure numeric, no cats): ${results['lgb_num'][0]:.2f}")
print(f"  → CatBoost advantage: ${results['lgb_num'][0] - best_cat_mae:.2f}")


# ─────────────────────────────────────────────────────────────────────────────
# 6. OPTUNA — Tune best CatBoost config
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("C. OPTUNA — CatBoost Hyperparameter Search (50 trials)")
print("=" * 65)

def cat_objective(trial):
    loss  = trial.suggest_categorical("loss", ["MAE", "Huber:delta=100", "Huber:delta=200", "Huber:delta=500"])
    grow  = trial.suggest_categorical("grow", ["SymmetricTree", "Lossguide"])
    depth = trial.suggest_int("depth", 6, 10) if grow == "SymmetricTree" else None
    leaves= trial.suggest_int("leaves", 63, 255) if grow == "Lossguide" else None

    params = {
        "loss_function":    loss,
        "grow_policy":      grow,
        "iterations":       5000,
        "learning_rate":    trial.suggest_float("lr", 0.01, 0.05, log=True),
        "l2_leaf_reg":      trial.suggest_float("l2", 1.0, 10.0, log=True),
        "bagging_temperature": trial.suggest_float("bag_temp", 0.0, 2.0),
        "random_strength":  trial.suggest_float("rand_str", 0.0, 2.0),
        "border_count":     trial.suggest_categorical("bc", [128, 254]),
        "random_seed":      SEED, "verbose": 0,
        "od_type":          "Iter", "od_wait": 100,
    }
    if depth  is not None: params["depth"]     = depth
    if leaves is not None: params["max_leaves"] = leaves

    m = CatBoostRegressor(**params)
    m.fit(train_pool, eval_set=ho_pool)
    return mean_absolute_error(y_ho, m.predict(ho_pool))

study_cat = optuna.create_study(direction="minimize",
                                 sampler=optuna.samplers.TPESampler(seed=SEED))
study_cat.optimize(cat_objective, n_trials=50, show_progress_bar=False)

best_cp = study_cat.best_params.copy()
print(f"  Best Optuna trial: ${study_cat.best_value:.2f}")
print(f"  Best params: {best_cp}")

# Build final params dict
opt_params = {
    "loss_function":    best_cp["loss"],
    "grow_policy":      best_cp["grow"],
    "iterations":       5000,
    "learning_rate":    best_cp["lr"],
    "l2_leaf_reg":      best_cp["l2"],
    "bagging_temperature": best_cp["bag_temp"],
    "random_strength":  best_cp["rand_str"],
    "border_count":     best_cp["bc"],
    "random_seed":      SEED, "verbose": 0,
    "od_type":          "Iter", "od_wait": 150,
}
if "depth"  in best_cp: opt_params["depth"]     = best_cp["depth"]
if "leaves" in best_cp: opt_params["max_leaves"] = best_cp["leaves"]

cat_opt = CatBoostRegressor(**opt_params)
cat_opt.fit(train_pool, eval_set=ho_pool)
p_cat_opt = cat_opt.predict(ho_pool)
results["cat_opt"] = prn("CatBoost Optuna-tuned (native cats)", y_ho, p_cat_opt)


# ─────────────────────────────────────────────────────────────────────────────
# 7. REFERENCE LGB + XGB (from grand_final.py best params)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("D. REFERENCE BOOSTING MODELS (for ensemble)")
print("=" * 65)

# Also build LGB/XGB WITH the OOF TE features for reference
kf5 = KFold(n_splits=5, shuffle=False)

def sigmoid_blend(n, k=20, f=10):
    return 1 / (1 + np.exp(-(n - k) / f))

def build_oof_te(df_tr_inner):
    G = df_tr_inner["posted_rate"].mean()
    rk = df_tr_inner["pickup"] + "→" + df_tr_inner["delivery"]
    rc = rk.value_counts().to_dict()
    rs = df_tr_inner.groupby(rk)["posted_rate"].sum().to_dict()
    route = {r: sigmoid_blend(rc[r])*(rs[r]/rc[r])+(1-sigmoid_blend(rc[r]))*G for r in rc}
    pu_c  = df_tr_inner["pickup"].value_counts().to_dict()
    pu_s  = df_tr_inner.groupby("pickup")["posted_rate"].sum().to_dict()
    pu    = {c: sigmoid_blend(pu_c[c])*(pu_s[c]/pu_c[c])+(1-sigmoid_blend(pu_c[c]))*G for c in pu_c}
    de_c  = df_tr_inner["delivery"].value_counts().to_dict()
    de_s  = df_tr_inner.groupby("delivery")["posted_rate"].sum().to_dict()
    de    = {c: sigmoid_blend(de_c[c])*(de_s[c]/de_c[c])+(1-sigmoid_blend(de_c[c]))*G for c in de_c}
    erk   = df_tr_inner["equipment"] + "→" + rk
    erc   = erk.value_counts().to_dict()
    ers   = df_tr_inner.groupby(erk)["posted_rate"].sum().to_dict()
    eq_r  = {r: sigmoid_blend(erc[r])*(ers[r]/erc[r])+(1-sigmoid_blend(erc[r]))*G for r in erc}
    return {"global":G, "route":route, "pu":pu, "de":de, "eq_route":eq_r}

def apply_oof_te(d, te):
    G   = te["global"]
    rk  = d["pickup"] + "→" + d["delivery"]
    erk = d["equipment"] + "→" + rk
    return {
        "r_sm": rk.map(te["route"]).fillna(G).values,
        "p_sm": d["pickup"].map(te["pu"]).fillna(G).values,
        "d_sm": d["delivery"].map(te["de"]).fillna(G).values,
        "e_sm": erk.map(te["eq_route"]).fillna(G).values,
    }

def enrich_with_te(X_num, te_applied):
    X = X_num.values.copy()
    r = te_applied["r_sm"]
    p = te_applied["p_sm"]
    dd= te_applied["d_sm"]
    e = te_applied["e_sm"]
    dist = X_num["distance"].values
    return np.column_stack([X, r, p, dd, e,
                            p-dd, p/np.maximum(dd,1),
                            r-p, r-(268+1.85*dist)])

# OOF TE for training rows
oof_r = np.zeros(len(df_tr)); oof_p = np.zeros(len(df_tr))
oof_d = np.zeros(len(df_tr)); oof_e = np.zeros(len(df_tr))
G_tr  = y_tr.mean()

for _, (ti, vi) in enumerate(kf5.split(df_tr)):
    te = build_oof_te(df_tr.iloc[ti])
    a  = apply_oof_te(df_tr.iloc[vi], te)
    oof_r[vi]=a["r_sm"]; oof_p[vi]=a["p_sm"]
    oof_d[vi]=a["d_sm"]; oof_e[vi]=a["e_sm"]

te_full = build_oof_te(df_tr)
ho_te   = apply_oof_te(df_ho, te_full)

# Build enriched matrices
X_tr_enriched = enrich_with_te(X_tr_num,
    {"r_sm":oof_r,"p_sm":oof_p,"d_sm":oof_d,"e_sm":oof_e})
X_ho_enriched = enrich_with_te(X_ho_num, ho_te)

print(f"Enriched feature count: {X_tr_enriched.shape[1]}")

lgb_ref = lgb.LGBMRegressor(
    objective="huber", alpha=1000, n_estimators=2000,
    learning_rate=0.02, num_leaves=127, min_child_samples=10,
    subsample=0.8, colsample_bytree=0.7, reg_alpha=0.1,
    n_jobs=-1, random_state=SEED, verbose=-1
)
lgb_ref.fit(X_tr_enriched, y_tr, eval_set=[(X_ho_enriched, y_ho)],
            callbacks=[lgb.early_stopping(100,verbose=False),lgb.log_evaluation(-1)])
p_lgb_ref = lgb_ref.predict(X_ho_enriched)
results["lgb_ref"] = prn("LGB Huber (with OOF TE)", y_ho, p_lgb_ref)

xgb_ref = xgb.XGBRegressor(
    n_estimators=2000, learning_rate=0.02, max_depth=7,
    min_child_weight=5, subsample=0.8, colsample_bytree=0.7,
    reg_alpha=0.1, reg_lambda=1.5, tree_method="hist",
    n_jobs=-1, random_state=SEED, early_stopping_rounds=100, eval_metric="mae"
)
xgb_ref.fit(X_tr_enriched, y_tr, eval_set=[(X_ho_enriched, y_ho)], verbose=False)
p_xgb_ref = xgb_ref.predict(X_ho_enriched)
results["xgb_ref"] = prn("XGB MSE (with OOF TE)", y_ho, p_xgb_ref)


# ─────────────────────────────────────────────────────────────────────────────
# 8. GRAND ENSEMBLE — CatBoost + LGB + XGB
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("E. GRAND ENSEMBLE — CatBoost (native) + LGB (OOF TE) + XGB (OOF TE)")
print("=" * 65)

# Collect all candidate hold-out predictions
cand = {
    "cat_opt":  p_cat_opt,
    "cat_mae":  p_cat_mae,
    "cat_lg":   p_cat_lg,
    "lgb_ref":  p_lgb_ref,
    "xgb_ref":  p_xgb_ref,
}
cand_arr = np.column_stack(list(cand.values()))
cand_keys= list(cand.keys())

def neg_mae(w):
    w = np.maximum(w, 0); w /= w.sum()
    return mean_absolute_error(y_ho, cand_arr @ w)

w0  = np.ones(len(cand_keys)) / len(cand_keys)
opt = minimize(neg_mae, w0, method="Nelder-Mead", options={"maxiter":20000, "xatol":1e-7})
w   = np.maximum(opt.x, 0); w /= w.sum()
p_grand = cand_arr @ w
r_grand = prn("Grand Ensemble (CatBoost+LGB+XGB)", y_ho, p_grand)

print("\n  Ensemble weights:")
for k, ww in sorted(zip(cand_keys, w), key=lambda x: -x[1]):
    print(f"    {k:<20}  w={ww:.4f}  (indiv MAE=${mets(y_ho, cand[k])[0]:.2f})")


# ─────────────────────────────────────────────────────────────────────────────
# 9. FULL COMPARISON TABLE
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("F. FULL COMPARISON")
print("=" * 65)

PREV_BEST = 129.64
all_rows = [(name, *mets(y_ho, cand[name])) for name in cand]
all_rows.append(("grand_ensemble", *r_grand))
all_rows.sort(key=lambda x: x[1])

print(f"\n  {'Model':<35} {'MAE':>8}  {'R²':>7}  {'MAPE':>7}  {'Δ prev':>8}")
print("  " + "-" * 70)
for name, mae, rmse, r2, mape in all_rows:
    delta = f"{mae - PREV_BEST:+.2f}"
    flag  = "  ← NEW BEST" if mae == all_rows[0][1] and mae < PREV_BEST else ""
    print(f"  {name:<35} ${mae:>7.2f}  {r2:>7.4f}  {mape:>7.2f}%  {delta:>8}{flag}")
print(f"  {'Previous best':<35} ${PREV_BEST:>7.2f}  {'0.8167':>7}     —         —")


# ─────────────────────────────────────────────────────────────────────────────
# 10. FINAL PREDICTIONS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("G. FINAL PREDICTIONS ON VALIDATION.CSV")
print("=" * 65)

# Retrain on full Jan-Oct
te_all = build_oof_te(df)

# OOF TE on full Jan-Oct
kf5_all  = KFold(n_splits=5, shuffle=False)
oof_r_all= np.zeros(len(df)); oof_p_all= np.zeros(len(df))
oof_d_all= np.zeros(len(df)); oof_e_all= np.zeros(len(df))
for _, (ti, vi) in enumerate(kf5_all.split(df)):
    te_f = build_oof_te(df.iloc[ti])
    a_f  = apply_oof_te(df.iloc[vi], te_f)
    oof_r_all[vi]=a_f["r_sm"]; oof_p_all[vi]=a_f["p_sm"]
    oof_d_all[vi]=a_f["d_sm"]; oof_e_all[vi]=a_f["e_sm"]

X_full_num  = build_numeric_features(df)
X_full_cat  = add_cat_cols(X_full_num, df)
X_full_enr  = enrich_with_te(X_full_num, {"r_sm":oof_r_all,"p_sm":oof_p_all,
                                            "d_sm":oof_d_all,"e_sm":oof_e_all})
X_val_enr   = enrich_with_te(X_val_num, apply_oof_te(val, te_all))

full_pool   = Pool(X_full_cat, y_all, cat_features=cat_indices)

print("Retraining on full Jan-Oct data...")

cat_f = CatBoostRegressor(**{**opt_params, "iterations": cat_opt.best_iteration_+100})
cat_f.fit(full_pool)
pv_cat = cat_f.predict(val_pool)

lgb_f = lgb.LGBMRegressor(
    objective="huber", alpha=1000,
    n_estimators=lgb_ref.best_iteration_+100,
    learning_rate=0.02, num_leaves=127, min_child_samples=10,
    subsample=0.8, colsample_bytree=0.7, reg_alpha=0.1,
    n_jobs=-1, random_state=SEED, verbose=-1
)
lgb_f.fit(X_full_enr, y_all)
pv_lgb = lgb_f.predict(X_val_enr)

xgb_f = xgb.XGBRegressor(
    n_estimators=xgb_ref.best_iteration+100,
    learning_rate=0.02, max_depth=7, min_child_weight=5,
    subsample=0.8, colsample_bytree=0.7,
    reg_alpha=0.1, reg_lambda=1.5, tree_method="hist",
    n_jobs=-1, random_state=SEED
)
xgb_f.fit(X_full_enr, y_all, verbose=False)
pv_xgb = xgb_f.predict(X_val_enr)

# Also retrain other cat variants that got weight
cat_mae_f = CatBoostRegressor(loss_function="MAE", iterations=cat_mae.best_iteration_+100,
    learning_rate=0.02, depth=8, l2_leaf_reg=3, random_seed=SEED, verbose=0)
cat_mae_f.fit(full_pool)
pv_cat_mae = cat_mae_f.predict(val_pool)

cat_lg_f = CatBoostRegressor(loss_function="MAE", grow_policy="Lossguide",
    max_leaves=127, iterations=cat_lg.best_iteration_+100,
    learning_rate=0.02, l2_leaf_reg=3, random_seed=SEED, verbose=0)
cat_lg_f.fit(full_pool)
pv_cat_lg = cat_lg_f.predict(val_pool)

# Apply ensemble weights
val_preds = np.column_stack([pv_cat, pv_cat_mae, pv_cat_lg, pv_lgb, pv_xgb])
p_val = val_preds @ w

print(f"Predictions: mean=${p_val.mean():.2f}  std=${p_val.std():.2f}")
out = tmpl.copy()
out["predicted_rate"] = np.round(p_val, 2)
out.to_csv("validation_predictions.csv", index=False)
print(f"Saved: validation_predictions.csv ({len(out)} rows)")


# ─────────────────────────────────────────────────────────────────────────────
# 11. FEATURE IMPORTANCE — CatBoost categorical feature values
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("H. CATBOOST FEATURE IMPORTANCE")
print("=" * 65)

imp = pd.Series(cat_opt.feature_importances_,
                index=X_tr_cat.columns).sort_values(ascending=False)
print("\nTop 20 features (CatBoost Optuna):")
print(imp.head(20).to_string())


# ─────────────────────────────────────────────────────────────────────────────
# 12. CHARTS
# ─────────────────────────────────────────────────────────────────────────────
print("\nGenerating charts...")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("CatBoost Native Categorical — Results", fontsize=13, fontweight="bold")

# Left: model comparison
model_names = ["cat_mae","cat_hub","cat_lg","cat_opt","lgb_ref","xgb_ref","Grand Ens"]
model_maes  = [mets(y_ho, cand.get(n, p_grand))[0] if n!="Grand Ens"
               else r_grand[0] for n in model_names]
model_clrs  = ["#66BB6A","#66BB6A","#66BB6A","#2E7D32","#1565C0","#0D47A1","#E53935"]
bars = axes[0].bar(model_names, model_maes, color=model_clrs)
axes[0].axhline(PREV_BEST, color="gray", linestyle="--", linewidth=1.5, label=f"Prev best ${PREV_BEST}")
for b, v in zip(bars, model_maes):
    axes[0].text(b.get_x()+b.get_width()/2, b.get_height()+0.5,
                 f"${v:.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
axes[0].set_ylabel("MAE ($)"); axes[0].set_title("MAE Comparison")
axes[0].legend(fontsize=9); axes[0].grid(True, alpha=0.3, axis="y")
axes[0].tick_params(axis="x", rotation=25); axes[0].set_ylim(0, max(model_maes)*1.12)

# Middle: top feature importances
imp.head(20).sort_values().plot.barh(
    ax=axes[1],
    color=["#2E7D32" if c in CAT_COLS else "#1565C0"
           for c in imp.head(20).sort_values().index]
)
axes[1].set_title("CatBoost Feature Importance (green = categorical)")

# Right: Predicted vs Actual (CatBoost opt)
axes[2].scatter(y_ho, p_cat_opt, alpha=0.12, s=4, color="#2E7D32", label="CatBoost Optuna")
axes[2].scatter(y_ho, p_lgb_ref, alpha=0.12, s=4, color="#1565C0", label="LGB ref")
lim = (0, y_ho.max()*1.02)
axes[2].plot(lim, lim, "r--", linewidth=1.5, alpha=0.7)
axes[2].set_xlim(lim); axes[2].set_ylim(lim)
axes[2].set_xlabel("Actual Rate ($)"); axes[2].set_ylabel("Predicted Rate ($)")
axes[2].set_title("Predicted vs Actual"); axes[2].legend(fontsize=9)
corr = np.corrcoef(p_cat_opt, p_lgb_ref)[0,1]
axes[2].text(0.05, 0.9, f"CatBoost vs LGB\nprediction r={corr:.3f}",
             transform=axes[2].transAxes, fontsize=9)

plt.tight_layout()
plt.savefig("outputs/catboost_native_results.png", dpi=150)
plt.close()
print("  Saved: outputs/catboost_native_results.png")

print("\n" + "=" * 65)
print("FINAL SUMMARY")
print("=" * 65)
best_mae = all_rows[0][1]
print(f"\n  Previous best:      ${PREV_BEST:.2f}")
print(f"  CatBoost best:      ${min(results[k][0] for k in ['cat_mae','cat_hub','cat_lg','cat_opt']):.2f}")
print(f"  Grand ensemble:     ${r_grand[0]:.2f}")
print(f"  Improvement:        ${PREV_BEST - r_grand[0]:.2f}")
print(f"\n  CatBoost best iteration: {cat_opt.best_iteration_}")
print(f"  LGB best iteration:       {lgb_ref.best_iteration_}")
print(f"  XGB best iteration:       {xgb_ref.best_iteration}")
print("\nDone.")
