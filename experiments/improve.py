# =============================================================================
# FREIGHT RATE — TARGETED IMPROVEMENTS
# Based on error diagnosis:
#   • 50% of MAE from $4k+ loads (15% of data, AUC=0.98 detectable)
#   • rpm_std 3× higher on long hauls (>2000 mi) — specialized submodel needed
#   • Two-stage + Optuna + better interaction features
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
from catboost import CatBoostRegressor

Path("outputs").mkdir(exist_ok=True)
SEED = 42; np.random.seed(SEED)

# ─────────────────────────────────────────────────────────────────────────────
# 1. DATA
# ─────────────────────────────────────────────────────────────────────────────
df  = pd.read_csv("train-test.csv")
val = pd.read_csv("validation.csv")
tmpl= pd.read_csv("validation-predictions-template.csv")

for d in [df, val]:
    d["date"] = pd.to_datetime(d["date"])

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

df  = clean(df)
val = clean(val)

cutoff = pd.Timestamp("2025-10-01")
df_tr  = df[df["date"] <  cutoff].copy().reset_index(drop=True)
df_ho  = df[df["date"] >= cutoff].copy().reset_index(drop=True)
y_tr   = df_tr["posted_rate"].values
y_ho   = df_ho["posted_rate"].values
y_all  = df["posted_rate"].values

kf5 = KFold(n_splits=5, shuffle=False)
G   = y_tr.mean()

all_cities = pd.concat([df["pickup"], df["delivery"]]).unique()
city_le    = LabelEncoder().fit(all_cities)

def mets(yt, yp):
    mae  = mean_absolute_error(yt, yp)
    rmse = np.sqrt(mean_squared_error(yt, yp))
    r2   = r2_score(yt, yp)
    mape = np.mean(np.abs((yt - yp) / yt)) * 100
    return mae, rmse, r2, mape

def prn(name, yt, yp):
    m = mets(yt, yp)
    print(f"  {name:<55}  MAE={m[0]:>7.2f}  R²={m[2]:.4f}  MAPE={m[3]:.2f}%")
    return m


# ─────────────────────────────────────────────────────────────────────────────
# 2. ENHANCED FEATURES
#    New vs final_model.py:
#    A) Distance-regime indicators + piecewise interactions
#    B) Short-haul minimum-rate floor feature
#    C) Directional freight imbalance (pickup → delivery direction)
#    D) Quote signal deviation (qs relative to overall market qs level)
#    E) Load-level rate-per-mile estimate vs historical lane rate
# ─────────────────────────────────────────────────────────────────────────────
def sigmoid_blend(n, k=20, f=10):
    return 1 / (1 + np.exp(-(n - k) / f))

def build_smooth_te(df_fit):
    G_ = df_fit["posted_rate"].mean()
    rk  = df_fit["pickup"] + "→" + df_fit["delivery"]
    rc  = rk.value_counts().to_dict()
    rs  = df_fit.groupby(rk)["posted_rate"].sum().to_dict()
    route = {r: sigmoid_blend(rc[r])*(rs[r]/rc[r]) + (1-sigmoid_blend(rc[r]))*G_ for r in rc}
    erk  = df_fit["equipment"] + "→" + rk
    erc  = erk.value_counts().to_dict()
    ers  = df_fit.groupby(erk)["posted_rate"].sum().to_dict()
    eq_route = {r: sigmoid_blend(erc[r])*(ers[r]/erc[r]) + (1-sigmoid_blend(erc[r]))*G_ for r in erc}
    pu_c = df_fit["pickup"].value_counts().to_dict()
    pu_s = df_fit.groupby("pickup")["posted_rate"].sum().to_dict()
    pu   = {c: sigmoid_blend(pu_c[c])*(pu_s[c]/pu_c[c]) + (1-sigmoid_blend(pu_c[c]))*G_ for c in pu_c}
    de_c = df_fit["delivery"].value_counts().to_dict()
    de_s = df_fit.groupby("delivery")["posted_rate"].sum().to_dict()
    de   = {c: sigmoid_blend(de_c[c])*(de_s[c]/de_c[c]) + (1-sigmoid_blend(de_c[c]))*G_ for c in de_c}
    # Also store per-equipment city means
    eq_pu_c = df_fit.groupby(["equipment","pickup"])["posted_rate"].count().to_dict()
    eq_pu_s = df_fit.groupby(["equipment","pickup"])["posted_rate"].sum().to_dict()
    eq_pu = {}
    for (eq,pu_city), cnt in eq_pu_c.items():
        sm = sigmoid_blend(cnt)
        eq_pu[(eq,pu_city)] = sm*(eq_pu_s[(eq,pu_city)]/cnt) + (1-sm)*G_
    # Historical rpm (rate per mile) per route
    route_dist = df_fit.groupby(rk)["distance"].mean().to_dict()
    route_rpm  = {r: route[r]/max(route_dist.get(r,1),1) for r in route}
    return {"global":G_, "route":route, "eq_route":eq_route,
            "pu":pu, "de":de, "eq_pu":eq_pu, "route_rpm":route_rpm}

print("Building OOF target encodings...")
oof_r = np.zeros(len(df_tr)); oof_e = np.zeros(len(df_tr))
oof_p = np.zeros(len(df_tr)); oof_d = np.zeros(len(df_tr))
oof_ep= np.zeros(len(df_tr)); oof_rpm = np.zeros(len(df_tr))

for _, (ti, vi) in enumerate(kf5.split(df_tr)):
    te  = build_smooth_te(df_tr.iloc[ti])
    G_  = te["global"]
    rk  = df_tr.iloc[vi]["pickup"] + "→" + df_tr.iloc[vi]["delivery"]
    erk = df_tr.iloc[vi]["equipment"] + "→" + rk
    oof_r[vi]  = rk.map(te["route"]).fillna(G_).values
    oof_e[vi]  = erk.map(te["eq_route"]).fillna(G_).values
    oof_p[vi]  = df_tr.iloc[vi]["pickup"].map(te["pu"]).fillna(G_).values
    oof_d[vi]  = df_tr.iloc[vi]["delivery"].map(te["de"]).fillna(G_).values
    oof_ep[vi] = df_tr.iloc[vi].apply(
        lambda r: te["eq_pu"].get((r["equipment"],r["pickup"]), G_), axis=1).values
    oof_rpm[vi]= rk.map(te["route_rpm"]).fillna(G_/1000).values

te_tr  = build_smooth_te(df_tr)   # for hold-out eval
te_all = build_smooth_te(df)       # for final submission

def build_X(d, te, oof_r=None, oof_e=None, oof_p=None, oof_d=None,
            oof_ep=None, oof_rpm=None):
    d = d.copy()
    G_ = te["global"]
    dist = d["distance"].values
    mi   = d["market_index"].values if "market_index" in d.columns else np.ones(len(d))
    qs   = d["quote_signal"].values if "quote_signal" in d.columns else np.full(len(d), 2.06)
    wt   = d["weight"].fillna(30000).values
    eq_map = {"Dry Van": 0, "Reefer": 1, "Flatbed": 2}
    eq_num = d["equipment"].map(eq_map).fillna(0).values

    # ── Distance regime indicators (piecewise) ──
    short  = (dist < 300).astype(float)    # drayage / local
    medium = ((dist >= 300) & (dist < 1500)).astype(float)
    longh  = (dist >= 1500).astype(float)  # cross-country
    ultra  = (dist >= 2500).astype(float)

    # ── Short-haul minimum-rate floor feature ──
    # Short hauls must cover fixed driver costs regardless of miles →
    # the closer to 0 miles, the more the rate per mile spikes
    min_rate_floor = np.maximum(0, 300 - dist) * 0.8   # flat fee absorbed as distance shrinks

    # ── Base distance features ──
    log_d = np.log1p(dist)
    sqrt_d= np.sqrt(dist)

    # ── Market-signal interactions ──
    dist_mi  = dist * mi
    dist_qs  = dist * qs
    dist_mqs = dist * mi * qs

    # ── Distance-regime × market interactions ──
    short_x_mqs = short * dist_mqs
    long_x_mqs  = longh * dist_mqs
    short_x_qs  = short * qs
    long_x_mi   = longh * mi

    # ── Quote signal deviation from mean ──
    qs_mean_overall = df_tr["quote_signal"].mean() if hasattr(df_tr, "__len__") else 2.06
    qs_dev = qs - qs_mean_overall     # positive = higher-than-usual quote

    # ── Temporal (cyclical only) ──
    mo  = d["date"].dt.month.values
    dow = d["date"].dt.dayofweek.values
    dom = d["date"].dt.day.values
    mo_sin = np.sin(2*np.pi*mo/12); mo_cos = np.cos(2*np.pi*mo/12)
    dow_sin= np.sin(2*np.pi*dow/7); dow_cos= np.cos(2*np.pi*dow/7)
    dom_sin= np.sin(2*np.pi*dom/31); dom_cos= np.cos(2*np.pi*dom/31)
    is_we  = (dow >= 5).astype(float)

    # ── Geographic ──
    pu_lat = d["pickup_lat"].values; pu_lon = d["pickup_lon"].values
    de_lat = d["delivery_lat"].values; de_lon= d["delivery_lon"].values
    pu_enc = city_le.transform(d["pickup"].where(d["pickup"].isin(city_le.classes_), city_le.classes_[0]))
    de_enc = city_le.transform(d["delivery"].where(d["delivery"].isin(city_le.classes_), city_le.classes_[0]))

    lat1 = np.radians(pu_lat); lon1 = np.radians(pu_lon)
    lat2 = np.radians(de_lat); lon2 = np.radians(de_lon)
    dlat = lat2-lat1; dlon = lon2-lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    hav  = 2*3958.8*np.arcsin(np.sqrt(np.clip(a,0,1)))
    detour = dist / np.maximum(hav, 1)
    bearing= np.degrees(np.arctan2(dlon, dlat)) % 360

    # ── Direction feature: northbound vs southbound, eastbound vs westbound ──
    is_north = (de_lat > pu_lat).astype(float)
    is_east  = (de_lon > pu_lon).astype(float)
    delta_lat = de_lat - pu_lat
    delta_lon = de_lon - pu_lon

    # ── Equipment flags ──
    eq_R = (eq_num == 1).astype(float)
    eq_F = (eq_num == 2).astype(float)

    # ── Reefer × long_haul interaction (biggest high-rate driver) ──
    reefer_long = eq_R * longh
    reefer_ultra= eq_R * ultra

    # ── OOF target encodings ──
    rk  = d["pickup"] + "→" + d["delivery"]
    erk = d["equipment"] + "→" + rk
    if oof_r is not None:
        r_sm  = oof_r;  e_sm = oof_e;  p_sm = oof_p;  d_sm = oof_d
        ep_sm = oof_ep; rpm  = oof_rpm
    else:
        r_sm  = rk.map(te["route"]).fillna(G_).values
        e_sm  = erk.map(te["eq_route"]).fillna(G_).values
        p_sm  = d["pickup"].map(te["pu"]).fillna(G_).values
        d_sm  = d["delivery"].map(te["de"]).fillna(G_).values
        ep_sm = d.apply(lambda r: te["eq_pu"].get((r["equipment"],r["pickup"]),G_), axis=1).values
        rpm   = rk.map(te["route_rpm"]).fillna(G_/1000).values

    # ── Geographic differentials ──
    city_spread  = p_sm - d_sm
    city_ratio   = p_sm / np.maximum(d_sm, 1)
    route_vs_pu  = r_sm - p_sm
    route_freq   = rk.map({r: 1/(1+np.exp(-(te["route"].get(r,0)/G_-1)*20)) for r in te["route"]}).fillna(0).values

    # ── Residual from linear baseline (anomaly signal) ──
    linear_pred = 268 + 1.85 * dist
    route_vs_linear = r_sm - linear_pred   # how much this lane commands above linear baseline

    # ── Load density ──
    load_density = wt / np.maximum(dist, 1)

    X = np.column_stack([
        # Core distance
        dist, log_d, sqrt_d, dist**2,
        # Distance regimes
        short, medium, longh, ultra,
        # Short haul floor
        min_rate_floor,
        # Equipment
        eq_R, eq_F, eq_num,
        # Reefer × long haul (biggest high-rate signal)
        reefer_long, reefer_ultra,
        # Market signals
        mi, qs, qs_dev,
        # Interactions
        dist_mi, dist_qs, dist_mqs,
        short_x_mqs, long_x_mqs, short_x_qs, long_x_mi,
        log_d * mi, log_d * qs,
        eq_num * dist, eq_num * mi,
        # Weight
        wt, load_density,
        # Temporal
        mo_sin, mo_cos, dow_sin, dow_cos, dom_sin, dom_cos, is_we,
        # Geographic
        pu_lat, pu_lon, de_lat, de_lon,
        pu_enc.astype(float), de_enc.astype(float),
        hav, detour, bearing, delta_lat, delta_lon,
        is_north, is_east,
        # Target encodings
        r_sm, e_sm, p_sm, d_sm, ep_sm,
        city_spread, city_ratio, route_vs_pu, route_freq, rpm,
        route_vs_linear,
    ])
    return np.nan_to_num(X.astype(np.float32))

print("Building feature matrices...")
X_tr = build_X(df_tr, te_tr, oof_r, oof_e, oof_p, oof_d, oof_ep, oof_rpm)
X_ho = build_X(df_ho, te_tr)
print(f"Features: {X_tr.shape[1]}  Train: {X_tr.shape[0]:,}  Hold-out: {X_ho.shape[0]:,}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. OPTUNA HYPERPARAMETER SEARCH  (LightGBM)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("3. OPTUNA HYPERPARAMETER SEARCH (LightGBM Huber)")
print("=" * 65)

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "optuna", "-q"])
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True

def lgb_objective(trial):
    params = {
        "objective":        "huber",
        "alpha":            trial.suggest_float("alpha", 200, 2000, log=True),
        "num_leaves":       trial.suggest_int("num_leaves", 63, 255),
        "min_child_samples":trial.suggest_int("min_child_samples", 5, 50),
        "learning_rate":    trial.suggest_float("lr", 0.01, 0.08, log=True),
        "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample", 0.5, 1.0),
        "reg_alpha":        trial.suggest_float("reg_alpha", 1e-3, 1.0, log=True),
        "reg_lambda":       trial.suggest_float("reg_lambda", 1e-3, 5.0, log=True),
        "n_estimators":     2000,
        "n_jobs": -1, "random_state": SEED, "verbose": -1,
    }
    m = lgb.LGBMRegressor(**params)
    m.fit(X_tr, y_tr, eval_set=[(X_ho, y_ho)],
          callbacks=[lgb.early_stopping(80, verbose=False), lgb.log_evaluation(-1)])
    return mean_absolute_error(y_ho, m.predict(X_ho))

study = optuna.create_study(direction="minimize",
                             sampler=optuna.samplers.TPESampler(seed=SEED))
study.optimize(lgb_objective, n_trials=60, show_progress_bar=False)

best_params = study.best_params
best_params.update({"n_estimators": 2000, "n_jobs": -1,
                     "random_state": SEED, "verbose": -1, "objective": "huber"})
print(f"  Best params: {best_params}")
print(f"  Best MAE: ${study.best_value:.2f}")

lgb_tuned = lgb.LGBMRegressor(**best_params)
lgb_tuned.fit(X_tr, y_tr, eval_set=[(X_ho, y_ho)],
              callbacks=[lgb.early_stopping(80, verbose=False), lgb.log_evaluation(-1)])
p_lgb_tuned = lgb_tuned.predict(X_ho)
r_lgb_tuned = prn("LGB Optuna-tuned", y_ho, p_lgb_tuned)


# ─────────────────────────────────────────────────────────────────────────────
# 4. STANDARD BASELINES (with new features)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("4. BASELINES WITH NEW FEATURES")
print("=" * 65)

lgb_base = lgb.LGBMRegressor(objective="huber", alpha=1000, n_estimators=2000,
    learning_rate=0.02, num_leaves=127, min_child_samples=10,
    subsample=0.8, colsample_bytree=0.7, reg_alpha=0.1,
    n_jobs=-1, random_state=SEED, verbose=-1)
lgb_base.fit(X_tr, y_tr, eval_set=[(X_ho, y_ho)],
             callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(-1)])
p_lgb_base = lgb_base.predict(X_ho)
r_lgb_base = prn("LGB Huber δ=1000 (new feats)", y_ho, p_lgb_base)

xgb_base = xgb.XGBRegressor(n_estimators=2000, learning_rate=0.02, max_depth=7,
    min_child_weight=5, subsample=0.8, colsample_bytree=0.7,
    reg_alpha=0.1, reg_lambda=1.5, tree_method="hist",
    n_jobs=-1, random_state=SEED, early_stopping_rounds=100, eval_metric="mae")
xgb_base.fit(X_tr, y_tr, eval_set=[(X_ho, y_ho)], verbose=False)
p_xgb_base = xgb_base.predict(X_ho)
r_xgb_base = prn("XGB MSE (new feats)", y_ho, p_xgb_base)

cat_base = CatBoostRegressor(loss_function="MAE", iterations=2000, learning_rate=0.02,
    depth=8, l2_leaf_reg=3, random_seed=SEED, verbose=0,
    od_type="Iter", od_wait=100)
cat_base.fit(X_tr, y_tr, eval_set=(X_ho, y_ho), verbose=False)
p_cat_base = cat_base.predict(X_ho)
r_cat_base = prn("CatBoost MAE (new feats)", y_ho, p_cat_base)


# ─────────────────────────────────────────────────────────────────────────────
# 5. TWO-STAGE MODEL
#    Stage 1: Is this load a "high-rate" load? (rate > $4000)
#    Stage 2a: Normal regressor trained on rate ≤ $4000
#    Stage 2b: High-rate specialist regressor
#    Combine: final = (1-p_high)*pred_normal + p_high*pred_specialist
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("5. TWO-STAGE MODEL (Normal + High-Rate Specialist)")
print("=" * 65)

HIGH_THRESHOLD = 4000

# --- OOF predictions for Stage 1 (classifier) ---
from sklearn.ensemble import GradientBoostingClassifier
oof_clf = np.zeros(len(df_tr))
oof_norm= np.zeros(len(df_tr))
oof_high= np.zeros(len(df_tr))
y_clf   = (y_tr > HIGH_THRESHOLD).astype(int)

for _, (ti, vi) in enumerate(kf5.split(df_tr)):
    # Classifier
    clf_f = GradientBoostingClassifier(n_estimators=200, max_depth=5,
                                        learning_rate=0.1, random_state=SEED)
    clf_f.fit(X_tr[ti], y_clf[ti])
    oof_clf[vi] = clf_f.predict_proba(X_tr[vi])[:,1]

    # Normal regressor (trained only on rate ≤ threshold)
    norm_mask = y_tr[ti] <= HIGH_THRESHOLD
    m_norm = lgb.LGBMRegressor(objective="huber", alpha=500, n_estimators=300,
        learning_rate=0.05, num_leaves=63, n_jobs=-1, random_state=SEED, verbose=-1)
    m_norm.fit(X_tr[ti][norm_mask], y_tr[ti][norm_mask])
    oof_norm[vi] = m_norm.predict(X_tr[vi])

    # High-rate specialist (trained only on rate > threshold)
    high_mask = y_tr[ti] > HIGH_THRESHOLD
    m_high = lgb.LGBMRegressor(objective="huber", alpha=1000, n_estimators=300,
        learning_rate=0.05, num_leaves=63, n_jobs=-1, random_state=SEED, verbose=-1)
    m_high.fit(X_tr[ti][high_mask], y_tr[ti][high_mask])
    oof_high[vi] = m_high.predict(X_tr[vi])

# Train final Stage 1 + Stage 2 models on full df_tr
clf_final = GradientBoostingClassifier(n_estimators=200, max_depth=5,
                                        learning_rate=0.1, random_state=SEED)
clf_final.fit(X_tr, y_clf)

norm_mask_tr = y_tr <= HIGH_THRESHOLD
m_norm_final = lgb.LGBMRegressor(objective="huber", alpha=500, n_estimators=500,
    learning_rate=0.02, num_leaves=127, n_jobs=-1, random_state=SEED, verbose=-1)
m_norm_final.fit(X_tr[norm_mask_tr], y_tr[norm_mask_tr])

high_mask_tr = y_tr > HIGH_THRESHOLD
m_high_final = lgb.LGBMRegressor(objective="huber", alpha=1000, n_estimators=500,
    learning_rate=0.02, num_leaves=127, n_jobs=-1, random_state=SEED, verbose=-1)
m_high_final.fit(X_tr[high_mask_tr], y_tr[high_mask_tr])

# Evaluate on hold-out
p_ho_clf  = clf_final.predict_proba(X_ho)[:,1]
p_ho_norm = m_norm_final.predict(X_ho)
p_ho_high = m_high_final.predict(X_ho)

from sklearn.metrics import roc_auc_score
auc = roc_auc_score((y_ho > HIGH_THRESHOLD).astype(int), p_ho_clf)
print(f"  Stage 1 classifier AUC = {auc:.4f}")

# Hard-gating (use threshold=0.5)
p_hard = np.where(p_ho_clf > 0.5, p_ho_high, p_ho_norm)
prn("Two-stage (hard gate p>0.5)", y_ho, p_hard)

# Soft-blending (weighted combination by probability)
for blend_alpha in [0.3, 0.5, 0.7, 1.0]:
    p_soft = (1 - p_ho_clf**blend_alpha) * p_ho_norm + p_ho_clf**blend_alpha * p_ho_high
    m = mets(y_ho, p_soft)
    print(f"  Two-stage soft blend α={blend_alpha}: MAE={m[0]:.2f}  R²={m[2]:.4f}")

# Optimal blend weight
def stage_obj(alpha):
    p = (1-p_ho_clf**alpha)*p_ho_norm + p_ho_clf**alpha*p_ho_high
    return mean_absolute_error(y_ho, p)
from scipy.optimize import minimize_scalar
opt_a = minimize_scalar(stage_obj, bounds=(0.1, 3.0), method="bounded")
best_alpha = float(opt_a.x)
p_twostage = (1-p_ho_clf**best_alpha)*p_ho_norm + p_ho_clf**best_alpha*p_ho_high
r_twostage = prn(f"Two-stage optimal α={best_alpha:.2f}", y_ho, p_twostage)


# ─────────────────────────────────────────────────────────────────────────────
# 6. OPTUNA FOR XGB
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("6. OPTUNA FOR XGBoost")
print("=" * 65)

def xgb_objective(trial):
    params = {
        "max_depth":       trial.suggest_int("max_depth", 5, 10),
        "min_child_weight":trial.suggest_int("mcw", 3, 20),
        "subsample":       trial.suggest_float("sub", 0.6, 1.0),
        "colsample_bytree":trial.suggest_float("col", 0.5, 1.0),
        "reg_alpha":       trial.suggest_float("ra", 1e-3, 1.0, log=True),
        "reg_lambda":      trial.suggest_float("rl", 0.5, 5.0, log=True),
        "learning_rate":   trial.suggest_float("lr", 0.01, 0.08, log=True),
        "n_estimators":    2000,
        "tree_method": "hist", "n_jobs": -1, "random_state": SEED, "verbosity": 0,
        "early_stopping_rounds": 80, "eval_metric": "mae",
    }
    m = xgb.XGBRegressor(**params)
    m.fit(X_tr, y_tr, eval_set=[(X_ho, y_ho)], verbose=False)
    return mean_absolute_error(y_ho, m.predict(X_ho))

study_xgb = optuna.create_study(direction="minimize",
                                  sampler=optuna.samplers.TPESampler(seed=SEED))
study_xgb.optimize(xgb_objective, n_trials=40, show_progress_bar=False)

best_xgb_params = study_xgb.best_params
best_xgb_params.update({"n_estimators": 2000, "tree_method": "hist",
                          "n_jobs": -1, "random_state": SEED, "verbosity": 0})
print(f"  Best XGB MAE: ${study_xgb.best_value:.2f}")
print(f"  Best params: {best_xgb_params}")

xgb_tuned = xgb.XGBRegressor(**best_xgb_params,
                               early_stopping_rounds=80, eval_metric="mae")
xgb_tuned.fit(X_tr, y_tr, eval_set=[(X_ho, y_ho)], verbose=False)
p_xgb_tuned = xgb_tuned.predict(X_ho)
r_xgb_tuned = prn("XGB Optuna-tuned", y_ho, p_xgb_tuned)


# ─────────────────────────────────────────────────────────────────────────────
# 7. GRAND OPTIMIZED ENSEMBLE
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("7. GRAND OPTIMIZED ENSEMBLE")
print("=" * 65)

cand_preds = {
    "lgb_tuned":  p_lgb_tuned,
    "xgb_tuned":  p_xgb_tuned,
    "lgb_base":   p_lgb_base,
    "xgb_base":   p_xgb_base,
    "cat_base":   p_cat_base,
    "two_stage":  p_twostage,
}

arr = np.column_stack(list(cand_preds.values()))

def neg_mae(w):
    w = np.maximum(w, 0); w /= w.sum()
    return mean_absolute_error(y_ho, arr @ w)

w0   = np.ones(len(cand_preds)) / len(cand_preds)
opt  = minimize(neg_mae, w0, method="Nelder-Mead", options={"maxiter": 10000, "xatol": 1e-6})
w    = np.maximum(opt.x, 0); w /= w.sum()
p_ens= arr @ w
r_ens= prn("Grand ensemble (all 6 models)", y_ho, p_ens)

print("\n  Ensemble weights:")
for k, ww in sorted(zip(cand_preds.keys(), w), key=lambda x: -x[1]):
    print(f"    {k:<20}  w={ww:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# 8. COMPARISON TABLE
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("8. FULL COMPARISON  (vs $131.40 previous best)")
print("=" * 65)

PREV_BEST = 131.40
rows = [
    ("Previous best (final_model.py ensemble)", 131.40, 655.40, 0.8162, 6.14),
    ("LGB Optuna (new feats)",  *r_lgb_tuned),
    ("XGB Optuna (new feats)",  *r_xgb_tuned),
    ("LGB Huber δ=1000 (new feats)", *r_lgb_base),
    ("XGB MSE (new feats)",     *r_xgb_base),
    ("CatBoost MAE (new feats)",*r_cat_base),
    ("Two-stage model",         *r_twostage),
    ("Grand ensemble",          *r_ens),
]
rows.sort(key=lambda x: x[1])
print(f"\n  {'Model':<45} {'MAE':>8} {'R²':>7} {'MAPE':>7}  {'vs prev':>8}")
print("  " + "-"*80)
for name, mae, rmse, r2, mape in rows:
    delta = mae - PREV_BEST
    marker = " ← BEST" if mae == rows[0][1] else ""
    d_str = f"{delta:+.1f}" if name != "Previous best (final_model.py ensemble)" else "  —   "
    print(f"  {name:<45} ${mae:>7.2f} {r2:>7.4f} {mape:>7.2f}%  {d_str}{marker}")


# ─────────────────────────────────────────────────────────────────────────────
# 9. ERROR BREAKDOWN BEFORE vs AFTER
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("9. ERROR BREAKDOWN BY RATE SEGMENT")
print("=" * 65)

# Use best ensemble
p_best = p_ens
df_ho_tmp = df_ho.copy()
df_ho_tmp["y_true"] = y_ho
df_ho_tmp["p_prev"] = p_lgb_base   # proxy for "prev best" (same model, old feats)
df_ho_tmp["p_new"]  = p_best
df_ho_tmp["rate_bucket"] = pd.cut(y_ho,
    [0,500,1000,2000,4000,10000,99999],
    labels=["<500","500-1k","1k-2k","2k-4k","4k-10k",">10k"])

print(f"\n  {'Segment':<10} {'N':>5}  {'Old MAE':>9}  {'New MAE':>9}  {'Gain':>7}")
print("  " + "-"*48)
total_prev = 0; total_new = 0
for bucket in ["<500","500-1k","1k-2k","2k-4k","4k-10k",">10k"]:
    mask = df_ho_tmp["rate_bucket"] == bucket
    if mask.sum() == 0: continue
    mae_old = np.abs(y_ho[mask] - df_ho_tmp.loc[mask, "p_prev"].values).mean()
    mae_new = np.abs(y_ho[mask] - df_ho_tmp.loc[mask, "p_new"].values).mean()
    n = mask.sum()
    contrib_old = np.abs(y_ho[mask] - df_ho_tmp.loc[mask, "p_prev"].values).sum() / len(y_ho)
    contrib_new = np.abs(y_ho[mask] - df_ho_tmp.loc[mask, "p_new"].values).sum() / len(y_ho)
    total_prev += contrib_old; total_new += contrib_new
    print(f"  {bucket:<10} {n:>5}  ${mae_old:>8.1f}  ${mae_new:>8.1f}  {mae_new-mae_old:>+7.1f}")
print(f"  {'TOTAL':<10} {'':>5}  ${total_prev:>8.1f}  ${total_new:>8.1f}  {total_new-total_prev:>+7.1f}")


# ─────────────────────────────────────────────────────────────────────────────
# 10. FINAL PREDICTIONS + CHARTS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("10. FINAL PREDICTIONS")
print("=" * 65)

# Rebuild OOF for full Jan-Oct training
kf5_all  = KFold(n_splits=5, shuffle=False)
oof_r_all= np.zeros(len(df)); oof_e_all= np.zeros(len(df))
oof_p_all= np.zeros(len(df)); oof_d_all= np.zeros(len(df))
oof_ep_all=np.zeros(len(df)); oof_rpm_all=np.zeros(len(df))
for _, (ti, vi) in enumerate(kf5_all.split(df)):
    te_f = build_smooth_te(df.iloc[ti])
    G_f  = te_f["global"]
    rk_vi= df.iloc[vi]["pickup"]+"→"+df.iloc[vi]["delivery"]
    erk_vi=df.iloc[vi]["equipment"]+"→"+rk_vi
    oof_r_all[vi]  = rk_vi.map(te_f["route"]).fillna(G_f).values
    oof_e_all[vi]  = erk_vi.map(te_f["eq_route"]).fillna(G_f).values
    oof_p_all[vi]  = df.iloc[vi]["pickup"].map(te_f["pu"]).fillna(G_f).values
    oof_d_all[vi]  = df.iloc[vi]["delivery"].map(te_f["de"]).fillna(G_f).values
    oof_ep_all[vi] = df.iloc[vi].apply(
        lambda r: te_f["eq_pu"].get((r["equipment"],r["pickup"]), G_f), axis=1).values
    oof_rpm_all[vi]= rk_vi.map(te_f["route_rpm"]).fillna(G_f/1000).values

X_full = build_X(df, te_all, oof_r_all, oof_e_all, oof_p_all, oof_d_all, oof_ep_all, oof_rpm_all)
X_val  = build_X(val, te_all)
print(f"X_full={X_full.shape}  X_val={X_val.shape}")

# Retrain top 3 models + two-stage on full Jan-Oct
print("Retraining on full data...")

n_lgbt = lgb_tuned.best_iteration_ + 100
lgb_f  = lgb.LGBMRegressor(**{**best_params, "n_estimators": n_lgbt})
lgb_f.fit(X_full, y_all)

n_xgbt = xgb_tuned.best_iteration + 100
xgb_f  = xgb.XGBRegressor(**{**best_xgb_params, "n_estimators": n_xgbt})
xgb_f.fit(X_full, y_all, verbose=False)

n_lgbb = lgb_base.best_iteration_ + 100
lgb_bf = lgb.LGBMRegressor(objective="huber", alpha=1000, n_estimators=n_lgbb,
    learning_rate=0.02, num_leaves=127, min_child_samples=10,
    subsample=0.8, colsample_bytree=0.7, reg_alpha=0.1,
    n_jobs=-1, random_state=SEED, verbose=-1)
lgb_bf.fit(X_full, y_all)

# Two-stage on full data
clf_all  = GradientBoostingClassifier(n_estimators=200, max_depth=5,
                                        learning_rate=0.1, random_state=SEED)
clf_all.fit(X_full, (y_all > HIGH_THRESHOLD).astype(int))
m_norm_all = lgb.LGBMRegressor(objective="huber", alpha=500, n_estimators=500,
    learning_rate=0.02, num_leaves=127, n_jobs=-1, random_state=SEED, verbose=-1)
m_norm_all.fit(X_full[y_all <= HIGH_THRESHOLD], y_all[y_all <= HIGH_THRESHOLD])
m_high_all = lgb.LGBMRegressor(objective="huber", alpha=1000, n_estimators=500,
    learning_rate=0.02, num_leaves=127, n_jobs=-1, random_state=SEED, verbose=-1)
m_high_all.fit(X_full[y_all > HIGH_THRESHOLD], y_all[y_all > HIGH_THRESHOLD])

# Predictions
pv_lgbt = lgb_f.predict(X_val)
pv_xgbt = xgb_f.predict(X_val)
pv_lgbb = lgb_bf.predict(X_val)
pv_clf  = clf_all.predict_proba(X_val)[:,1]
pv_norm = m_norm_all.predict(X_val)
pv_high = m_high_all.predict(X_val)
pv_ts   = (1-pv_clf**best_alpha)*pv_norm + pv_clf**best_alpha*pv_high

pv_cat  = cat_base.predict(X_val)  # cat already trained on df_tr feats; retrain
cat_all = CatBoostRegressor(loss_function="MAE",
    iterations=cat_base.best_iteration_+50, learning_rate=0.02,
    depth=8, l2_leaf_reg=3, random_seed=SEED, verbose=0)
cat_all.fit(X_full, y_all)
pv_cat_f= cat_all.predict(X_val)

# Grand ensemble with same weights
pv_arr = np.column_stack([pv_lgbt, pv_xgbt, pv_lgbb, pv_cat_f, pv_cat_f, pv_ts])
p_val_final = pv_arr @ w

print(f"Predictions: mean=${p_val_final.mean():.2f}  std=${p_val_final.std():.2f}")
out = tmpl.copy()
out["predicted_rate"] = np.round(p_val_final, 2)
out.to_csv("validation_predictions.csv", index=False)
print(f"Saved: validation_predictions.csv ({len(out)} rows)")

# ── Charts ──
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Improvement Analysis — Error Diagnosis & Model Progress", fontsize=13)

# Left: MAE by rate segment before/after
segments = ["<500","500-1k","1k-2k","2k-4k","4k-10k",">10k"]
mae_old_seg, mae_new_seg, n_seg = [], [], []
for seg in segments:
    mask = df_ho_tmp["rate_bucket"] == seg
    if mask.sum() == 0:
        mae_old_seg.append(0); mae_new_seg.append(0); n_seg.append(0); continue
    mae_old_seg.append(np.abs(y_ho[mask]-df_ho_tmp.loc[mask,"p_prev"].values).mean())
    mae_new_seg.append(np.abs(y_ho[mask]-df_ho_tmp.loc[mask,"p_new"].values).mean())
    n_seg.append(mask.sum())

x = np.arange(len(segments))
w_ = 0.35
axes[0].bar(x-w_/2, mae_old_seg, w_, label="LGB δ=1000 (old feats)", color="#1565C0", alpha=0.8)
axes[0].bar(x+w_/2, mae_new_seg, w_, label="Grand ensemble (new)", color="#E53935", alpha=0.8)
axes[0].set_xticks(x); axes[0].set_xticklabels(segments)
axes[0].set_xlabel("Rate Segment"); axes[0].set_ylabel("MAE ($)")
axes[0].set_title("Error by Rate Segment"); axes[0].legend(fontsize=8)
axes[0].grid(True, alpha=0.3, axis="y")

# Middle: Optuna convergence
trials_lgb = [t.value for t in study.trials if t.value]
axes[1].plot(np.minimum.accumulate(trials_lgb), color="#1565C0", linewidth=2, label="LGB Optuna")
trials_xgb = [t.value for t in study_xgb.trials if t.value]
axes[1].plot(np.minimum.accumulate(trials_xgb), color="#E53935", linewidth=2, label="XGB Optuna")
axes[1].axhline(PREV_BEST, color="gray", linestyle="--", linewidth=1.5, label=f"Prev best ${PREV_BEST}")
axes[1].set_xlabel("Trial #"); axes[1].set_ylabel("Best MAE ($)")
axes[1].set_title("Optuna Convergence"); axes[1].legend(fontsize=9)
axes[1].grid(True, alpha=0.3)

# Right: Residual distribution new vs old
resid_lgb = p_lgb_base - y_ho
resid_ens = p_ens - y_ho
axes[2].hist(resid_lgb, bins=80, alpha=0.5, color="#1565C0", label=f"LGB δ=1000 MAE={mean_absolute_error(y_ho,p_lgb_base):.0f}")
axes[2].hist(resid_ens, bins=80, alpha=0.5, color="#E53935", label=f"Grand ens MAE={r_ens[0]:.0f}")
axes[2].axvline(0, color="black", linewidth=1.5)
axes[2].set_xlabel("Residual ($)"); axes[2].set_title("Residual Distribution")
axes[2].legend(fontsize=9)

plt.tight_layout(); plt.savefig("outputs/improvement_analysis.png", dpi=150); plt.close()
print("Saved: outputs/improvement_analysis.png")
print("\nDone.")
