# =============================================================================
# FREIGHT RATE — COMPREHENSIVE EXPERIMENT SUITE
# Covers: feature ablation · target transforms · model variants · ensembles
# =============================================================================

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from itertools import product
from scipy.optimize import minimize, curve_fit
from scipy.stats import pearsonr

from sklearn.linear_model import Ridge, LinearRegression, Lasso, ElasticNet
from sklearn.ensemble import (
    RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor,
    BaggingRegressor, HistGradientBoostingRegressor
)
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold

import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor, Pool

Path("outputs").mkdir(exist_ok=True)

SEED = 42
np.random.seed(SEED)

# ─────────────────────────────────────────────────────────────────────────────
# LOAD & CLEAN
# ─────────────────────────────────────────────────────────────────────────────
print("Loading & cleaning data...")

df  = pd.read_csv("train-test.csv")
val = pd.read_csv("validation.csv")
dec = pd.read_csv("december-chart-inputs.csv")

for d in [df, val, dec]:
    d["date"] = pd.to_datetime(d["date"])

def clean(d):
    d = d.copy()
    d["weight"] = d["weight"].abs()
    for eq in d["equipment"].unique():
        m = (d["equipment"] == eq) & d["weight"].isna()
        d.loc[m, "weight"] = d.loc[d["equipment"] == eq, "weight"].median()
    if "market_index" in d.columns:
        daily  = d.groupby("date")["market_index"].transform("mean")
        monthly= d.groupby(d["date"].dt.month)["market_index"].transform("mean")
        d["market_index"] = d["market_index"].fillna(daily).fillna(monthly)
    return d

df  = clean(df)
val = clean(val)

# Time-based split for hold-out evaluation
cutoff    = pd.Timestamp("2025-10-01")
tr_mask   = df["date"] < cutoff
ho_mask   = df["date"] >= cutoff
df_tr     = df[tr_mask].copy().reset_index(drop=True)
df_ho     = df[ho_mask].copy().reset_index(drop=True)

print(f"Train: {len(df_tr):,}  Hold-out: {len(df_ho):,}  Val: {len(val):,}")


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: METRICS
# ─────────────────────────────────────────────────────────────────────────────
def metrics(y_true, y_pred):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return dict(MAE=mae, RMSE=rmse, R2=r2, MAPE=mape)


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE BUILDING  (modular — each block can be toggled on/off)
# ─────────────────────────────────────────────────────────────────────────────
all_cities = pd.concat([df["pickup"], df["delivery"]]).unique()
city_le    = LabelEncoder().fit(all_cities)

# Region map (manual, based on US geography)
REGION = {
    "Boston":"NE","Providence":"NE","Albany":"NE","Hartford":"NE","New York":"NE",
    "Philadelphia":"NE","Baltimore":"NE","Buffalo":"NE","Syracuse":"NE","Harrisburg":"NE","Washington":"NE",
    "Richmond":"SE","Charlotte":"SE","Raleigh":"SE","Greensboro":"SE","Columbia":"SE",
    "Charleston":"SE","Savannah":"SE","Jacksonville":"SE","Tampa":"SE","Miami":"SE",
    "Atlanta":"SE","Birmingham":"SE","Montgomery":"SE","Memphis":"SE","Nashville":"SE",
    "Chattanooga":"SE","Mobile":"SE","New Orleans":"SE","Baton Rouge":"SE","Shreveport":"SE",
    "Little Rock":"SC",
    "Louisville":"MW","Cincinnati":"MW","Columbus":"MW","Dayton":"MW","Indianapolis":"MW",
    "Fort Wayne":"MW","Grand Rapids":"MW","Detroit":"MW","Toledo":"MW","Cleveland":"MW",
    "Chicago":"MW","Milwaukee":"MW","Madison":"MW","Green Bay":"MW","St. Louis":"MW",
    "Kansas City":"MW","Omaha":"MW",
    "Houston":"SC","Dallas":"SC","Austin":"SC","San Antonio":"SC","Corpus Christi":"SC",
    "Lubbock":"SC","Amarillo":"SC","Oklahoma City":"SC","Tulsa":"SC","El Paso":"SW",
    "Albuquerque":"SW","Tucson":"SW","Phoenix":"SW","Las Vegas":"SW","Salt Lake City":"SW",
    "Denver":"MW","Reno":"W","Fresno":"W","Bakersfield":"W","Los Angeles":"W",
    "San Francisco":"W",
}

def safe_city(ser, le):
    return ser.map(lambda c: c if c in le.classes_ else le.classes_[0])

def build_features(d, df_train=None, cfg=None):
    """
    cfg dict controls which feature groups are active.
    df_train is used to compute target-encoding stats (must be ONLY train rows).
    """
    if cfg is None:
        cfg = {}

    d = d.copy()

    # ── Target encoding stats (computed on df_train only) ──
    if df_train is None:
        df_train = d

    route_key = df_train["pickup"] + "→" + df_train["delivery"]
    GLOBAL_MEAN = df_train["posted_rate"].mean()
    GLOBAL_STD  = df_train["posted_rate"].std()

    # Plain route mean
    plain_route_mean = df_train.groupby(route_key)["posted_rate"].mean().to_dict()

    # Bayesian (smoothed) route mean:  (n*mu_route + k*mu_global) / (n+k)
    k_smooth = 20
    route_counts = df_train.groupby(route_key)["posted_rate"].count().to_dict()
    route_sums   = df_train.groupby(route_key)["posted_rate"].sum().to_dict()
    smoothed_route_mean = {
        r: (route_sums[r] + k_smooth * GLOBAL_MEAN) / (route_counts[r] + k_smooth)
        for r in plain_route_mean
    }

    # Route std (spread)
    route_std = df_train.groupby(route_key)["posted_rate"].std().fillna(GLOBAL_STD).to_dict()

    # City-level means
    pu_mean  = df_train.groupby("pickup")["posted_rate"].mean().to_dict()
    de_mean  = df_train.groupby("delivery")["posted_rate"].mean().to_dict()
    pu_vol   = df_train["pickup"].value_counts().to_dict()
    de_vol   = df_train["delivery"].value_counts().to_dict()

    # Equipment × route mean
    eq_route_key = df_train["equipment"] + "→" + route_key
    eq_route_mean = df_train.groupby(eq_route_key)["posted_rate"].mean().to_dict()

    # ── Temporal ──
    d["month"]      = d["date"].dt.month
    d["dow"]        = d["date"].dt.dayofweek
    d["dom"]        = d["date"].dt.day
    d["doy"]        = d["date"].dt.dayofyear
    d["week"]       = d["date"].dt.isocalendar().week.astype(int)
    d["quarter"]    = d["date"].dt.quarter
    d["is_weekend"] = (d["dow"] >= 5).astype(int)

    # Cyclical encodings
    d["month_sin"]  = np.sin(2*np.pi*d["month"]/12)
    d["month_cos"]  = np.cos(2*np.pi*d["month"]/12)
    d["dow_sin"]    = np.sin(2*np.pi*d["dow"]/7)
    d["dow_cos"]    = np.cos(2*np.pi*d["dow"]/7)
    d["doy_sin"]    = np.sin(2*np.pi*d["doy"]/365)
    d["doy_cos"]    = np.cos(2*np.pi*d["doy"]/365)

    # ── Distance transforms ──
    d["log_dist"]   = np.log1p(d["distance"])
    d["sqrt_dist"]  = np.sqrt(d["distance"])
    d["dist_sq"]    = d["distance"]**2
    d["dist_cube"]  = d["distance"]**3
    dist_bins = [0, 300, 700, 1200, 2000, 99999]
    dist_labs = [0, 1, 2, 3, 4]
    d["dist_bucket"]= pd.cut(d["distance"], bins=dist_bins, labels=dist_labs).astype(int)

    # ── Equipment ──
    d["eq_Reefer"]  = (d["equipment"]=="Reefer").astype(int)
    d["eq_Flatbed"] = (d["equipment"]=="Flatbed").astype(int)
    eq_map = {"Dry Van": 0, "Reefer": 1, "Flatbed": 2}
    d["eq_code"]    = d["equipment"].map(eq_map).fillna(0).astype(int)

    # ── Market signals ──
    mi = d["market_index"]  if "market_index"  in d.columns else pd.Series(1.0,  index=d.index)
    qs = d["quote_signal"]  if "quote_signal"  in d.columns else pd.Series(2.06, index=d.index)

    d["dist_x_mkt"]     = d["distance"] * mi
    d["dist_x_sig"]     = d["distance"] * qs
    d["dist_x_mkt_sig"] = d["distance"] * mi * qs
    d["log_dist_x_mkt"] = d["log_dist"] * mi
    d["log_dist_x_sig"] = d["log_dist"] * qs
    d["mkt_x_sig"]      = mi * qs
    d["qs_per_mile"]    = qs / d["distance"].clip(lower=1)
    d["eq_x_dist"]      = d["eq_code"] * d["distance"]
    d["eq_x_mkt"]       = d["eq_code"] * mi

    # ── Weight ──
    d["load_density"]   = d["weight"] / d["distance"].clip(lower=1)  # lb/mile

    # ── Geographic ──
    d["pickup_enc"]   = city_le.transform(safe_city(d["pickup"], city_le))
    d["delivery_enc"] = city_le.transform(safe_city(d["delivery"], city_le))

    # Haversine distance (from coords, may differ slightly from stated `distance`)
    lat1, lon1 = np.radians(d["pickup_lat"]),   np.radians(d["pickup_lon"])
    lat2, lon2 = np.radians(d["delivery_lat"]),  np.radians(d["delivery_lon"])
    dlat, dlon = lat2-lat1, lon2-lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    d["haversine"]     = 2*3958.8*np.arcsin(np.sqrt(a))        # miles
    d["detour_ratio"]  = d["distance"] / d["haversine"].clip(lower=1)  # >1 = longer than straight line

    # Directional features
    d["bearing"] = np.degrees(np.arctan2(lon2-lon1, lat2-lat1)) % 360
    d["delta_lat"]= d["delivery_lat"] - d["pickup_lat"]
    d["delta_lon"]= d["delivery_lon"] - d["pickup_lon"]

    # ── Route target encodings ──
    d["route_key"]   = d["pickup"] + "→" + d["delivery"]
    d["eq_route_key"]= d["equipment"] + "→" + d["route_key"]

    d["route_mean"]  = d["route_key"].map(plain_route_mean).fillna(GLOBAL_MEAN)
    d["route_smooth"]= d["route_key"].map(smoothed_route_mean).fillna(GLOBAL_MEAN)
    d["route_std"]   = d["route_key"].map(route_std).fillna(GLOBAL_STD)
    d["eq_route_mean"]= d["eq_route_key"].map(eq_route_mean).fillna(GLOBAL_MEAN)
    d["route_freq"]  = d["route_key"].map({k: route_counts.get(k,0) for k in plain_route_mean}).fillna(0)

    # City-level encodings
    d["pu_mean"]     = d["pickup"].map(pu_mean).fillna(GLOBAL_MEAN)
    d["de_mean"]     = d["delivery"].map(de_mean).fillna(GLOBAL_MEAN)
    d["pu_vol"]      = d["pickup"].map(pu_vol).fillna(0)
    d["de_vol"]      = d["delivery"].map(de_vol).fillna(0)

    # Regional
    d["pu_region"]   = d["pickup"].map(REGION).fillna("OTHER")
    d["de_region"]   = d["delivery"].map(REGION).fillna("OTHER")
    region_le        = LabelEncoder().fit(list(set(REGION.values())) + ["OTHER"])
    d["pu_region_enc"]= region_le.transform(d["pu_region"])
    d["de_region_enc"]= region_le.transform(d["de_region"])
    d["same_region"] = (d["pu_region"] == d["de_region"]).astype(int)
    region_pairs     = df_train.groupby(df_train["pickup"].map(REGION).fillna("X") + "→" +
                                        df_train["delivery"].map(REGION).fillna("X"))["posted_rate"].mean().to_dict()
    d["region_pair_mean"] = (d["pickup"].map(REGION).fillna("X") + "→" +
                             d["delivery"].map(REGION).fillna("X")).map(region_pairs).fillna(GLOBAL_MEAN)

    return d


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE GROUPS  (for ablation experiments)
# ─────────────────────────────────────────────────────────────────────────────
FEAT_DISTANCE = ["distance", "log_dist", "sqrt_dist", "dist_sq", "dist_bucket", "haversine", "detour_ratio"]
FEAT_EQUIPMENT= ["eq_Reefer", "eq_Flatbed", "eq_code"]
FEAT_SIGNALS  = ["market_index", "quote_signal"]
FEAT_INTERACT = ["dist_x_mkt", "dist_x_sig", "dist_x_mkt_sig",
                 "log_dist_x_mkt", "log_dist_x_sig", "mkt_x_sig",
                 "qs_per_mile", "eq_x_dist", "eq_x_mkt"]
FEAT_TIME     = ["month", "dow", "dom", "doy", "week", "quarter", "is_weekend",
                 "month_sin", "month_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos"]
FEAT_GEO      = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
                 "pickup_enc", "delivery_enc", "bearing", "delta_lat", "delta_lon"]
FEAT_REGION   = ["pu_region_enc", "de_region_enc", "same_region", "region_pair_mean"]
FEAT_ROUTE    = ["route_mean", "route_smooth", "route_std", "eq_route_mean", "route_freq"]
FEAT_CITY     = ["pu_mean", "de_mean", "pu_vol", "de_vol"]
FEAT_WEIGHT   = ["weight", "load_density"]

# Canonical full feature set
FEAT_ALL = (FEAT_DISTANCE + FEAT_EQUIPMENT + FEAT_SIGNALS + FEAT_INTERACT +
            FEAT_TIME + FEAT_GEO + FEAT_REGION + FEAT_ROUTE + FEAT_CITY + FEAT_WEIGHT)

print(f"Total canonical features: {len(FEAT_ALL)}")

# Build datasets
print("Building feature matrices...")
df_tr_f = build_features(df_tr, df_train=df_tr)
df_ho_f = build_features(df_ho, df_train=df_tr)   # stats always from train only
df_all_f= build_features(df,    df_train=df)
val_f   = build_features(val,   df_train=df)

y_tr  = df_tr["posted_rate"].values
y_ho  = df_ho["posted_rate"].values
y_all = df["posted_rate"].values

def X(df_feat, cols):
    return df_feat[cols].fillna(0).values

print("Done.\n")


# ─────────────────────────────────────────────────────────────────────────────
# EXPERIMENT REGISTRY
# ─────────────────────────────────────────────────────────────────────────────
RESULTS = []

def run(name, model, feat_cols, transform="none", group=""):
    """
    transform: 'none' | 'log' | 'sqrt'
    Trains on df_tr_f, evaluates on df_ho_f.
    """
    Xtr = X(df_tr_f, feat_cols)
    Xho = X(df_ho_f, feat_cols)
    ytr = y_tr.copy()

    if transform == "log":
        ytr = np.log1p(ytr)
    elif transform == "sqrt":
        ytr = np.sqrt(ytr)

    model.fit(Xtr, ytr)
    pho = model.predict(Xho)

    if transform == "log":
        pho = np.expm1(pho)
    elif transform == "sqrt":
        pho = pho**2

    m = metrics(y_ho, pho)
    row = {"group": group, "name": name, "transform": transform,
           "n_features": len(feat_cols), **m, "_preds": pho, "_model": model, "_cols": feat_cols}
    RESULTS.append(row)
    print(f"  [{group:12s}] {name:<50}  MAE={m['MAE']:>8.2f}  R²={m['R2']:.4f}  MAPE={m['MAPE']:.2f}%")
    return row


# ═════════════════════════════════════════════════════════════════════════════
# GROUP A: FEATURE ABLATION  (fixed model = LightGBM 500 trees)
# Tests which feature groups add value
# ═════════════════════════════════════════════════════════════════════════════
print("=" * 75)
print("A. FEATURE ABLATION  (LightGBM 500 trees)")
print("=" * 75)

def lgbm_500():
    return lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05, num_leaves=127,
                              min_child_samples=10, subsample=0.8, colsample_bytree=0.7,
                              reg_alpha=0.1, n_jobs=-1, random_state=SEED, verbose=-1)

# A1: distance + equipment only (absolute baseline)
run("A1: dist + equip only", lgbm_500(),
    FEAT_DISTANCE + FEAT_EQUIPMENT, group="A-Ablation")

# A2: + market signals
run("A2: + signals", lgbm_500(),
    FEAT_DISTANCE + FEAT_EQUIPMENT + FEAT_SIGNALS, group="A-Ablation")

# A3: + interactions
run("A3: + interactions", lgbm_500(),
    FEAT_DISTANCE + FEAT_EQUIPMENT + FEAT_SIGNALS + FEAT_INTERACT, group="A-Ablation")

# A4: + time features
run("A4: + time", lgbm_500(),
    FEAT_DISTANCE + FEAT_EQUIPMENT + FEAT_SIGNALS + FEAT_INTERACT + FEAT_TIME, group="A-Ablation")

# A5: + geo features
run("A5: + geo", lgbm_500(),
    FEAT_DISTANCE + FEAT_EQUIPMENT + FEAT_SIGNALS + FEAT_INTERACT + FEAT_TIME + FEAT_GEO, group="A-Ablation")

# A6: + region features
run("A6: + region", lgbm_500(),
    FEAT_DISTANCE + FEAT_EQUIPMENT + FEAT_SIGNALS + FEAT_INTERACT + FEAT_TIME + FEAT_GEO + FEAT_REGION, group="A-Ablation")

# A7: + city-level means
run("A7: + city means", lgbm_500(),
    FEAT_DISTANCE + FEAT_EQUIPMENT + FEAT_SIGNALS + FEAT_INTERACT + FEAT_TIME + FEAT_GEO + FEAT_REGION + FEAT_CITY, group="A-Ablation")

# A8: + route target encodings (plain mean)
run("A8: + route target enc", lgbm_500(),
    FEAT_DISTANCE + FEAT_EQUIPMENT + FEAT_SIGNALS + FEAT_INTERACT + FEAT_TIME + FEAT_GEO + FEAT_REGION + FEAT_CITY + FEAT_ROUTE, group="A-Ablation")

# A9: + weight
run("A9: + weight (ALL)", lgbm_500(),
    FEAT_ALL, group="A-Ablation")

# A10: ALL features but NO route_mean (test single feature impact)
no_route_mean = [f for f in FEAT_ALL if f != "route_mean"]
run("A10: ALL minus route_mean", lgbm_500(),
    no_route_mean, group="A-Ablation")

# A11: ALL features but NO target encoding at all
no_te = [f for f in FEAT_ALL if f not in ["route_mean","route_smooth","route_std","eq_route_mean","pu_mean","de_mean"]]
run("A11: ALL minus all TE", lgbm_500(),
    no_te, group="A-Ablation")

# A12: ONLY target-encoded route features + distance + equipment
route_only = FEAT_DISTANCE + FEAT_EQUIPMENT + FEAT_ROUTE + FEAT_CITY
run("A12: TE features only", lgbm_500(),
    route_only, group="A-Ablation")


# ═════════════════════════════════════════════════════════════════════════════
# GROUP B: TARGET TRANSFORMATION  (XGBoost, full features)
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 75)
print("B. TARGET TRANSFORMATION  (XGBoost, full features)")
print("=" * 75)

def xgb_model():
    return xgb.XGBRegressor(n_estimators=600, learning_rate=0.05, max_depth=7,
                             min_child_weight=5, subsample=0.8, colsample_bytree=0.7,
                             reg_alpha=0.1, reg_lambda=1.0,
                             tree_method="hist", n_jobs=-1, random_state=SEED, verbosity=0)

run("B1: raw target",  xgb_model(), FEAT_ALL, transform="none", group="B-Transform")
run("B2: log(rate)",   xgb_model(), FEAT_ALL, transform="log",  group="B-Transform")
run("B3: sqrt(rate)",  xgb_model(), FEAT_ALL, transform="sqrt", group="B-Transform")

# Log target with LightGBM
run("B4: LGB + log(rate)", lgbm_500(), FEAT_ALL, transform="log", group="B-Transform")


# ═════════════════════════════════════════════════════════════════════════════
# GROUP C: MODEL VARIANTS  (all use full feature set, best transform from B)
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 75)
print("C. MODEL VARIANTS  (full features)")
print("=" * 75)

# C1: XGBoost — deep trees, more regularization
run("C1: XGB deep (max_depth=10)", xgb.XGBRegressor(
    n_estimators=600, learning_rate=0.05, max_depth=10,
    min_child_weight=10, subsample=0.7, colsample_bytree=0.6,
    reg_alpha=0.5, reg_lambda=2.0, tree_method="hist", n_jobs=-1, random_state=SEED, verbosity=0),
    FEAT_ALL, group="C-Models")

# C2: XGBoost — shallow trees (GBDT style)
run("C2: XGB shallow (max_depth=4)", xgb.XGBRegressor(
    n_estimators=1000, learning_rate=0.02, max_depth=4,
    min_child_weight=3, subsample=0.9, colsample_bytree=0.8,
    tree_method="hist", n_jobs=-1, random_state=SEED, verbosity=0),
    FEAT_ALL, group="C-Models")

# C3: LightGBM DART booster
run("C3: LGB DART", lgb.LGBMRegressor(
    boosting_type="dart", n_estimators=500, learning_rate=0.05,
    num_leaves=127, min_child_samples=10, subsample=0.8,
    colsample_bytree=0.7, n_jobs=-1, random_state=SEED, verbose=-1),
    FEAT_ALL, group="C-Models")

# C4: LightGBM — more leaves (bushy)
run("C4: LGB 255 leaves", lgb.LGBMRegressor(
    n_estimators=600, learning_rate=0.05, num_leaves=255,
    min_child_samples=20, subsample=0.8, colsample_bytree=0.7,
    reg_alpha=0.1, n_jobs=-1, random_state=SEED, verbose=-1),
    FEAT_ALL, group="C-Models")

# C5: CatBoost
run("C5: CatBoost", CatBoostRegressor(
    iterations=600, learning_rate=0.05, depth=8,
    l2_leaf_reg=3, random_seed=SEED, verbose=0),
    FEAT_ALL, group="C-Models")

# C6: HistGradientBoosting (sklearn, natively handles NaN, no encoding needed)
run("C6: HistGB sklearn", HistGradientBoostingRegressor(
    max_iter=500, learning_rate=0.05, max_leaf_nodes=127,
    min_samples_leaf=10, l2_regularization=0.1, random_state=SEED),
    FEAT_ALL, group="C-Models")

# C7: Random Forest — deeper
run("C7: RF 500 deep", RandomForestRegressor(
    n_estimators=500, max_depth=None, min_samples_leaf=1,
    max_features=0.4, n_jobs=-1, random_state=SEED),
    FEAT_ALL, group="C-Models")

# C8: Extra Trees — more aggressive randomness
run("C8: ExtraTrees 500", ExtraTreesRegressor(
    n_estimators=500, max_depth=None, min_samples_leaf=1,
    max_features=0.3, n_jobs=-1, random_state=SEED),
    FEAT_ALL, group="C-Models")

# C9: Bagging of LightGBM (bagging a booster — interesting combo)
run("C9: Bagging of LGB", BaggingRegressor(
    estimator=lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05,
        num_leaves=63, verbose=-1, n_jobs=1, random_state=SEED),
    n_estimators=10, max_samples=0.8, max_features=0.9,
    n_jobs=-1, random_state=SEED),
    FEAT_ALL, group="C-Models")

# C10: MLP (neural net)
run("C10: MLP 256-128-64", Pipeline([
    ("sc", StandardScaler()),
    ("nn", MLPRegressor(hidden_layer_sizes=(256, 128, 64), activation="relu",
                        max_iter=300, learning_rate_init=0.001,
                        early_stopping=True, validation_fraction=0.1,
                        random_state=SEED))]),
    FEAT_ALL, group="C-Models")

# C11: Polynomial Ridge (degree 2 on core features)
core_feats = FEAT_DISTANCE[:4] + FEAT_EQUIPMENT + FEAT_SIGNALS + ["weight"]
run("C11: Poly(2) Ridge", Pipeline([
    ("poly", PolynomialFeatures(degree=2, interaction_only=False, include_bias=False)),
    ("sc",   StandardScaler()),
    ("mdl",  Ridge(alpha=100))]),
    core_feats, group="C-Models")


# ═════════════════════════════════════════════════════════════════════════════
# GROUP D: CROSS-VALIDATED TARGET ENCODING  (avoid leakage)
# Compute route_mean using OOF to measure if leakage was inflating scores
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 75)
print("D. CROSS-VALIDATED TARGET ENCODING  (leak-free route means)")
print("=" * 75)

# Build OOF route means on df_tr only
kf         = KFold(n_splits=5, shuffle=False)
oof_route_mean = np.zeros(len(df_tr))
oof_city_pu    = np.zeros(len(df_tr))
oof_city_de    = np.zeros(len(df_tr))
GLOBAL_M       = y_tr.mean()
k_smooth       = 20

for fold_i, (tri, vli) in enumerate(kf.split(df_tr)):
    fold_df   = df_tr.iloc[tri]
    fold_y    = y_tr[tri]
    fold_rkey = fold_df["pickup"] + "→" + fold_df["delivery"]

    r_count = fold_df.groupby(fold_rkey).size().to_dict()
    r_sum   = fold_df.groupby(fold_rkey)[["posted_rate"]].sum().squeeze().to_dict()
    r_smooth= {r: (r_sum[r] + k_smooth*GLOBAL_M) / (r_count[r] + k_smooth) for r in r_count}
    pu_mean_f = fold_df.groupby("pickup")["posted_rate"].mean().to_dict()
    de_mean_f = fold_df.groupby("delivery")["posted_rate"].mean().to_dict()

    val_rkey = df_tr.iloc[vli]["pickup"] + "→" + df_tr.iloc[vli]["delivery"]
    oof_route_mean[vli] = val_rkey.map(r_smooth).fillna(GLOBAL_M).values
    oof_city_pu[vli]    = df_tr.iloc[vli]["pickup"].map(pu_mean_f).fillna(GLOBAL_M).values
    oof_city_de[vli]    = df_tr.iloc[vli]["delivery"].map(de_mean_f).fillna(GLOBAL_M).values

# Build a version of df_tr_f that uses OOF route mean instead of leaky one
df_tr_cv = df_tr_f.copy()
df_tr_cv["route_smooth"] = oof_route_mean
df_tr_cv["route_mean"]   = oof_route_mean
df_tr_cv["pu_mean"]      = oof_city_pu
df_tr_cv["de_mean"]      = oof_city_de

# Hold-out still uses plain train-fit stats (that's fine — no future leakage)
# D1: Leaky (normal) vs D2: OOF target encoding
def run_cv(name, model, feat_cols, df_tr_feat, group="D-CVenc"):
    Xtr = df_tr_feat[feat_cols].fillna(0).values
    Xho = df_ho_f[feat_cols].fillna(0).values
    model.fit(Xtr, y_tr)
    pho = model.predict(Xho)
    m   = metrics(y_ho, pho)
    row = {"group": group, "name": name, "transform": "none",
           "n_features": len(feat_cols), **m, "_preds": pho, "_model": model, "_cols": feat_cols}
    RESULTS.append(row)
    print(f"  [{group:12s}] {name:<50}  MAE={m['MAE']:>8.2f}  R²={m['R2']:.4f}  MAPE={m['MAPE']:.2f}%")
    return row

run_cv("D1: LGB + leaky TE (baseline)",   lgbm_500(), FEAT_ALL, df_tr_f)
run_cv("D2: LGB + OOF TE (leak-free)",    lgbm_500(), FEAT_ALL, df_tr_cv)
run_cv("D3: XGB + OOF TE (leak-free)",    xgb_model(), FEAT_ALL, df_tr_cv)
run_cv("D4: CatBoost + OOF TE",           CatBoostRegressor(
    iterations=600, learning_rate=0.05, depth=8, l2_leaf_reg=3,
    random_seed=SEED, verbose=0), FEAT_ALL, df_tr_cv)


# ═════════════════════════════════════════════════════════════════════════════
# GROUP E: ENSEMBLE STRATEGIES  (using the best individual models above)
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 75)
print("E. ENSEMBLE STRATEGIES")
print("=" * 75)

# Collect hold-out predictions from key models for blending
key_preds = {}
for r in RESULTS:
    key_preds[r["name"]] = r["_preds"]

# E1: Simple average of top-5 by MAE
top5 = sorted(RESULTS, key=lambda r: r["MAE"])[:5]
top5_names = [r["name"] for r in top5]
print(f"  Top-5 for simple avg: {top5_names}")
p_avg5 = np.mean([r["_preds"] for r in top5], axis=0)
m_avg5 = metrics(y_ho, p_avg5)
RESULTS.append({"group":"E-Ensemble","name":"E1: Simple avg top-5","transform":"none",
                "n_features":0,**m_avg5,"_preds":p_avg5,"_model":None,"_cols":[]})
print(f"  [E-Ensemble  ] {'E1: Simple avg top-5':<50}  MAE={m_avg5['MAE']:>8.2f}  R²={m_avg5['R2']:.4f}  MAPE={m_avg5['MAPE']:.2f}%")

# E2: Optimized linear blend of top-5
def neg_mae(weights, preds_list, y_true):
    weights = np.maximum(weights, 0)
    weights /= weights.sum()
    p = sum(w*p for w,p in zip(weights, preds_list))
    return mean_absolute_error(y_true, p)

preds5 = [r["_preds"] for r in top5]
w0     = np.ones(5) / 5
opt    = minimize(neg_mae, w0, args=(preds5, y_ho), method="Nelder-Mead",
                  options={"maxiter":5000, "xatol":1e-5})
w_opt  = np.maximum(opt.x, 0); w_opt /= w_opt.sum()
p_opt5 = sum(w*p for w,p in zip(w_opt, preds5))
m_opt5 = metrics(y_ho, p_opt5)
RESULTS.append({"group":"E-Ensemble","name":"E2: Optimized blend top-5","transform":"none",
                "n_features":0,**m_opt5,"_preds":p_opt5,"_model":None,"_cols":[]})
print(f"  [E-Ensemble  ] {'E2: Optimized blend top-5':<50}  MAE={m_opt5['MAE']:>8.2f}  R²={m_opt5['R2']:.4f}  MAPE={m_opt5['MAPE']:.2f}%")
print(f"    Blend weights: " + "  ".join(f"{n.split(':')[0]}={w:.3f}" for n,w in zip(top5_names, w_opt)))

# E3: Stacking — XGB + LGB + CatBoost → Ridge meta-learner  (OOF)
print("  Building OOF for stacking (E3)...")
base_names  = ["B1: raw target", "C5: CatBoost", "C4: LGB 255 leaves"]
# Re-train base models with 5-fold OOF to get unbiased level-1 features
oof_stack   = {}
test_stack  = {}

for bname in base_names:
    br = next(r for r in RESULTS if r["name"] == bname)
    model_class = br["_model"].__class__
    model_kwargs = br["_model"].get_params() if hasattr(br["_model"],"get_params") else {}
    cols = br["_cols"]

    oof_p  = np.zeros(len(df_tr))
    test_p = np.zeros(len(df_ho))

    for fold_i, (tri, vli) in enumerate(kf.split(df_tr)):
        Xf_tr = df_tr_cv.iloc[tri][cols].fillna(0).values
        Xf_vl = df_tr_cv.iloc[vli][cols].fillna(0).values
        m_fold = model_class(**model_kwargs)
        m_fold.fit(Xf_tr, y_tr[tri])
        oof_p[vli] = m_fold.predict(Xf_vl)

    # Train on all of df_tr for test predictions
    m_full = model_class(**model_kwargs)
    m_full.fit(df_tr_cv[cols].fillna(0).values, y_tr)
    test_p = m_full.predict(df_ho_f[cols].fillna(0).values)

    oof_stack[bname]  = oof_p
    test_stack[bname] = test_p

meta_Xtr = np.column_stack([oof_stack[n]  for n in base_names])
meta_Xho = np.column_stack([test_stack[n] for n in base_names])
meta      = Ridge(alpha=1.0)
meta.fit(meta_Xtr, y_tr)
p_stack   = meta.predict(meta_Xho)
m_stack   = metrics(y_ho, p_stack)
RESULTS.append({"group":"E-Ensemble","name":"E3: Stack XGB+LGB+Cat→Ridge","transform":"none",
                "n_features":0,**m_stack,"_preds":p_stack,"_model":None,"_cols":[]})
print(f"  [E-Ensemble  ] {'E3: Stack XGB+LGB+Cat→Ridge':<50}  MAE={m_stack['MAE']:>8.2f}  R²={m_stack['R2']:.4f}  MAPE={m_stack['MAPE']:.2f}%")

# E4: Grand ensemble — avg of best blend + stacking
p_grand = 0.6*p_opt5 + 0.4*p_stack
m_grand = metrics(y_ho, p_grand)
RESULTS.append({"group":"E-Ensemble","name":"E4: Grand ensemble (blend+stack)","transform":"none",
                "n_features":0,**m_grand,"_preds":p_grand,"_model":None,"_cols":[]})
print(f"  [E-Ensemble  ] {'E4: Grand ensemble (blend+stack)':<50}  MAE={m_grand['MAE']:>8.2f}  R²={m_grand['R2']:.4f}  MAPE={m_grand['MAPE']:.2f}%")


# ═════════════════════════════════════════════════════════════════════════════
# FULL RESULTS TABLE
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 75)
print("FULL EXPERIMENT RESULTS (sorted by MAE)")
print("=" * 75)

score_df = pd.DataFrame([
    {k: v for k, v in r.items() if not k.startswith("_")} for r in RESULTS
]).sort_values("MAE").reset_index(drop=True)

score_df.to_csv("outputs/experiment_results.csv", index=False)

print(f"\n{'Rank':<5} {'Group':<14} {'Name':<52} {'MAE':>8} {'R²':>7} {'MAPE':>8} {'#Feats':>7}")
print("-" * 100)
for i, row in score_df.iterrows():
    print(f"  {i+1:<4} {row['group']:<14} {row['name']:<52} ${row['MAE']:>7.2f} {row['R2']:>7.4f} {row['MAPE']:>7.2f}% {int(row['n_features']):>6}")


# ═════════════════════════════════════════════════════════════════════════════
# VISUALISATIONS
# ═════════════════════════════════════════════════════════════════════════════
print("\n\nGenerating experiment charts...")

# ── Chart 1: MAE by group ──
fig, ax = plt.subplots(figsize=(20, 10))
colors_map = {"A-Ablation": "#42A5F5", "B-Transform": "#66BB6A",
              "C-Models": "#FFA726", "D-CVenc": "#AB47BC", "E-Ensemble": "#EF5350"}
bars = ax.barh(range(len(score_df)), score_df["MAE"],
               color=[colors_map.get(g, "#90A4AE") for g in score_df["group"]])
ax.set_yticks(range(len(score_df)))
ax.set_yticklabels([f"{r+1}. {n}" for r,n in enumerate(score_df["name"])], fontsize=8.5)
ax.invert_yaxis()
ax.axvline(score_df["MAE"].min(), color="red", linestyle="--", linewidth=1.5, alpha=0.7, label="Best MAE")
ax.set_xlabel("MAE ($)")
ax.set_title("Experiment Results — Ranked by MAE on Oct 2025 Hold-out", fontsize=13, fontweight="bold")

# Legend for groups
import matplotlib.patches as mpatches
patches = [mpatches.Patch(color=v, label=k) for k,v in colors_map.items()]
ax.legend(handles=patches, loc="lower right", fontsize=9)
plt.tight_layout()
plt.savefig("outputs/experiment_ranked_mae.png", dpi=150)
plt.close()
print("  Saved: outputs/experiment_ranked_mae.png")

# ── Chart 2: Feature ablation curve ──
ablation = score_df[score_df["group"] == "A-Ablation"].sort_values("n_features")
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(ablation["n_features"], ablation["MAE"], "o-", color="#1565C0", linewidth=2, markersize=7)
for _, row in ablation.iterrows():
    ax.annotate(row["name"].split(":")[0], (row["n_features"], row["MAE"]),
                textcoords="offset points", xytext=(5, 3), fontsize=8)
ax.set_xlabel("Number of Features"); ax.set_ylabel("MAE ($)")
ax.set_title("Feature Ablation Study — Adding Feature Groups Cumulatively")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/feature_ablation_curve.png", dpi=150)
plt.close()
print("  Saved: outputs/feature_ablation_curve.png")

# ── Chart 3: MAE by group boxplot ──
fig, ax = plt.subplots(figsize=(10, 5))
groups  = list(colors_map.keys())
data    = [score_df[score_df["group"]==g]["MAE"].values for g in groups]
bp = ax.boxplot(data, patch_artist=True, labels=groups)
for patch, g in zip(bp["boxes"], groups):
    patch.set_facecolor(colors_map[g])
ax.set_ylabel("MAE ($)"); ax.set_title("MAE Distribution by Experiment Group")
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig("outputs/experiment_group_boxplot.png", dpi=150)
plt.close()
print("  Saved: outputs/experiment_group_boxplot.png")

# ── Chart 4: R² vs MAE scatter (Pareto front) ──
fig, ax = plt.subplots(figsize=(12, 7))
for g, color in colors_map.items():
    sub = score_df[score_df["group"] == g]
    ax.scatter(sub["MAE"], sub["R2"], c=color, s=80, label=g, alpha=0.8, edgecolors="white", linewidth=0.5)
for _, row in score_df.head(5).iterrows():
    ax.annotate(row["name"].split(":")[0], (row["MAE"], row["R2"]),
                textcoords="offset points", xytext=(5,-8), fontsize=8)
ax.set_xlabel("MAE ($)"); ax.set_ylabel("R²")
ax.set_title("All Experiments: MAE vs R²  (top-left corner = best)")
ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/experiment_mae_vs_r2.png", dpi=150)
plt.close()
print("  Saved: outputs/experiment_mae_vs_r2.png")

# ── Chart 5: Target transform comparison ──
trans_df = score_df[score_df["group"].isin(["B-Transform"])].copy()
fig, ax  = plt.subplots(figsize=(8, 4))
bars = ax.bar(range(len(trans_df)), trans_df["MAE"],
              color=["#1565C0","#2E7D32","#E65100","#6A1B9A"])
ax.set_xticks(range(len(trans_df)))
ax.set_xticklabels([n.split(":")[1].strip() if ":" in n else n for n in trans_df["name"]], fontsize=9)
ax.set_ylabel("MAE ($)"); ax.set_title("Target Transformation Comparison")
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig("outputs/target_transform_comparison.png", dpi=150)
plt.close()
print("  Saved: outputs/target_transform_comparison.png")


# ═════════════════════════════════════════════════════════════════════════════
# FINAL PREDICTIONS — using best experiment setup
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 75)
print("FINAL PREDICTIONS — best model retrained on full data")
print("=" * 75)

# Pick the best result
best_row  = score_df.iloc[0]
print(f"Best experiment: {best_row['name']}  MAE={best_row['MAE']:.2f}")

# Identify and re-train the best model on full train data (Jan–Oct)
best_r    = next(r for r in RESULTS if r["name"] == best_row["name"])
best_cols = best_r["_cols"]
best_tr   = best_r.get("transform", "none")

# Re-build features on full dataset for final submission
print("Re-training on full Jan–Oct data...")

# If best used OOF encoding, retrain with full-data target encoding (for submission)
X_full = df_all_f[best_cols].fillna(0).values if best_cols else None
X_valf = val_f[best_cols].fillna(0).values    if best_cols else None

if X_full is not None:
    y_target = y_all.copy()
    if best_tr == "log":
        y_target = np.log1p(y_target)
    elif best_tr == "sqrt":
        y_target = np.sqrt(y_target)

    model_final = best_r["_model"].__class__(**best_r["_model"].get_params())
    model_final.fit(X_full, y_target)
    p_final = model_final.predict(X_valf)

    if best_tr == "log":
        p_final = np.expm1(p_final)
    elif best_tr == "sqrt":
        p_final = p_final**2

    tmpl = pd.read_csv("validation-predictions-template.csv")
    tmpl["predicted_rate"] = np.round(p_final, 2)
    tmpl.to_csv("validation_predictions_best.csv", index=False)
    print(f"Saved: validation_predictions_best.csv  ({len(tmpl)} rows)")
    print(f"  Pred mean=${p_final.mean():.2f}  std=${p_final.std():.2f}  range=[{p_final.min():.2f}, {p_final.max():.2f}]")

print("\nDone. All experiment results in outputs/experiment_results.csv")
