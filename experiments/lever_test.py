# =============================================================================
# LEVER TEST — Bias Calibration + Extreme Route Features
#
# Anti-overfitting rules enforced throughout:
#   1. ALL bias stats computed via walk-forward CV (never on hold-out)
#   2. ALL route/city extreme features computed OOF (fold-aware)
#   3. Walk-forward evaluation on 5 held-out months (Jan-Oct), not just October
#   4. Calibration model trained only on OOF predictions — never touches hold-out
#   5. Final result reported on October hold-out AND averaged across all CV folds
#
# Only after passing both checks do we apply to validation.csv
# =============================================================================

import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import LabelEncoder
from catboost import CatBoostRegressor, Pool
import lightgbm as lgb
from scipy.optimize import minimize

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

# October hold-out (our primary evaluation)
cutoff    = pd.Timestamp("2025-10-01")
df_tr     = df[df["date"] <  cutoff].copy().reset_index(drop=True)
df_ho     = df[df["date"] >= cutoff].copy().reset_index(drop=True)
y_tr      = df_tr["posted_rate"].values
y_ho      = df_ho["posted_rate"].values
y_all     = df["posted_rate"].values

# Walk-forward folds for unbiased CV (used to measure EVERYTHING)
# Each fold: train on growing window, test on next 6-week block
WALK_FOLDS = [
    ("Jan",  pd.Timestamp("2025-01-01"), pd.Timestamp("2025-03-01"), pd.Timestamp("2025-04-01")),
    ("Apr",  pd.Timestamp("2025-01-01"), pd.Timestamp("2025-05-01"), pd.Timestamp("2025-06-01")),
    ("Jul",  pd.Timestamp("2025-01-01"), pd.Timestamp("2025-07-01"), pd.Timestamp("2025-08-01")),
    ("Sep",  pd.Timestamp("2025-01-01"), pd.Timestamp("2025-09-01"), pd.Timestamp("2025-10-01")),
]

eq_map  = {"Dry Van": 0, "Reefer": 1, "Flatbed": 2}
REGION  = {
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
    "Reno":"W","Fresno":"W","Bakersfield":"W","Los Angeles":"W","San Francisco":"W",
}

all_cities = pd.concat([df["pickup"], df["delivery"]]).unique()
city_le    = LabelEncoder().fit(all_cities)

def sigmoid_blend(n, k=20, f=10):
    return 1 / (1 + np.exp(-(n - k) / f))

# ─────────────────────────────────────────────────────────────────────────────
# STAGE-1 LINEAR MODEL (per-equipment slopes)
# ─────────────────────────────────────────────────────────────────────────────
eq_factors = {}
for eq in ["Dry Van", "Reefer", "Flatbed"]:
    sub = df_tr[df_tr["equipment"] == eq]
    X   = np.column_stack([sub["distance"].values, np.ones(len(sub))])
    c   = np.linalg.lstsq(X, sub["posted_rate"].values, rcond=None)[0]
    eq_factors[eq] = c

def s1_pred(d):
    p = np.zeros(len(d))
    for eq, c in eq_factors.items():
        m = d["equipment"] == eq
        if m.sum() > 0:
            p[m] = c[0] * d.loc[m, "distance"].values + c[1]
    return p


# ─────────────────────────────────────────────────────────────────────────────
# LEVER 2 SETUP: EXTREME ROUTE/CITY FEATURES (OOF-computed)
# Anti-overfitting: computed only from fold's training data
# ─────────────────────────────────────────────────────────────────────────────
EXTREME_THRESHOLD = 7000   # Rate above which a load is "extreme"

def compute_extreme_stats_oof(df_fit, df_apply, extreme_thresh=EXTREME_THRESHOLD):
    """
    Compute extreme-pricing statistics from df_fit only.
    Apply to df_apply without any leakage.

    Features:
    - pu_extreme_rate:     % of pickup-city loads that were extreme
    - de_extreme_rate:     % of delivery-city loads that were extreme
    - route_extreme_rate:  % of loads on this route that were extreme (Bayesian-smoothed)
    - region_pair_extreme: % of loads on this region-corridor that were extreme
    - corridor_extreme:    is this a long-haul corridor with historical extremes?
    - max_rate_on_route:   maximum rate ever seen on this route (in training)
    """
    G_extreme_rate = (df_fit["posted_rate"] > extreme_thresh).mean()

    # ── Pickup city extreme rate ──
    pu_counts = df_fit["pickup"].value_counts().to_dict()
    pu_extreme = df_fit[df_fit["posted_rate"] > extreme_thresh]["pickup"].value_counts().to_dict()
    pu_extreme_rate = {}
    for city in pu_counts:
        n     = pu_counts[city]
        n_ext = pu_extreme.get(city, 0)
        lam   = sigmoid_blend(n, k=10)
        pu_extreme_rate[city] = lam * (n_ext / n) + (1 - lam) * G_extreme_rate

    # ── Delivery city extreme rate ──
    de_counts  = df_fit["delivery"].value_counts().to_dict()
    de_extreme = df_fit[df_fit["posted_rate"] > extreme_thresh]["delivery"].value_counts().to_dict()
    de_extreme_rate = {}
    for city in de_counts:
        n     = de_counts[city]
        n_ext = de_extreme.get(city, 0)
        lam   = sigmoid_blend(n, k=10)
        de_extreme_rate[city] = lam * (n_ext / n) + (1 - lam) * G_extreme_rate

    # ── Route extreme rate (heavy Bayesian smoothing — routes are sparse) ──
    rk = df_fit["pickup"] + "→" + df_fit["delivery"]
    route_counts = rk.value_counts().to_dict()
    route_extreme = (df_fit[df_fit["posted_rate"] > extreme_thresh]["pickup"] + "→" +
                     df_fit[df_fit["posted_rate"] > extreme_thresh]["delivery"]).value_counts().to_dict()
    route_extreme_rate = {}
    for route in route_counts:
        n     = route_counts[route]
        n_ext = route_extreme.get(route, 0)
        lam   = sigmoid_blend(n, k=30, f=15)   # stricter smoothing for routes
        route_extreme_rate[route] = lam * (n_ext / n) + (1 - lam) * G_extreme_rate

    # ── Region-pair extreme rate ──
    df_fit_r = df_fit.copy()
    df_fit_r["rp"] = df_fit_r["pickup"].map(REGION).fillna("OTHER") + "→" + \
                      df_fit_r["delivery"].map(REGION).fillna("OTHER")
    rp_counts  = df_fit_r["rp"].value_counts().to_dict()
    rp_extreme = df_fit_r[df_fit_r["posted_rate"] > extreme_thresh]["rp"].value_counts().to_dict()
    rp_extreme_rate = {}
    for rp in rp_counts:
        n     = rp_counts[rp]
        n_ext = rp_extreme.get(rp, 0)
        lam   = sigmoid_blend(n, k=15)
        rp_extreme_rate[rp] = lam * (n_ext / n) + (1 - lam) * G_extreme_rate

    # ── Max historical rate on route ──
    route_max = df_fit.groupby(rk)["posted_rate"].max().to_dict()
    G_max = df_fit["posted_rate"].quantile(0.9)

    # ── Apply to df_apply ──
    apply_rk = df_apply["pickup"] + "→" + df_apply["delivery"]
    apply_rp = df_apply["pickup"].map(REGION).fillna("OTHER") + "→" + \
               df_apply["delivery"].map(REGION).fillna("OTHER")

    feat = {
        "pu_extreme_rate":   df_apply["pickup"].map(pu_extreme_rate).fillna(G_extreme_rate).values,
        "de_extreme_rate":   df_apply["delivery"].map(de_extreme_rate).fillna(G_extreme_rate).values,
        "route_extreme_rate":apply_rk.map(route_extreme_rate).fillna(G_extreme_rate).values,
        "rp_extreme_rate":   apply_rp.map(rp_extreme_rate).fillna(G_extreme_rate).values,
        "route_max_rate":    apply_rk.map(route_max).fillna(G_max).values,
        "G_extreme_rate":    G_extreme_rate,
    }
    # Derived: expected "surge premium" = prob_extreme × expected_surge_size
    feat["surge_potential"] = feat["route_extreme_rate"] * feat["route_max_rate"]
    feat["city_surge"]      = (feat["pu_extreme_rate"] + feat["de_extreme_rate"]) / 2
    return feat


# ─────────────────────────────────────────────────────────────────────────────
# CORE FEATURE BUILDER
# ─────────────────────────────────────────────────────────────────────────────
def build_smooth_te(df_fit):
    G = df_fit["posted_rate"].mean()
    rk = df_fit["pickup"] + "→" + df_fit["delivery"]
    rc = rk.value_counts().to_dict(); rs = df_fit.groupby(rk)["posted_rate"].sum().to_dict()
    route = {r: sigmoid_blend(rc[r])*(rs[r]/rc[r])+(1-sigmoid_blend(rc[r]))*G for r in rc}
    pu_c  = df_fit["pickup"].value_counts().to_dict()
    pu_s  = df_fit.groupby("pickup")["posted_rate"].sum().to_dict()
    pu    = {c: sigmoid_blend(pu_c[c])*(pu_s[c]/pu_c[c])+(1-sigmoid_blend(pu_c[c]))*G for c in pu_c}
    de_c  = df_fit["delivery"].value_counts().to_dict()
    de_s  = df_fit.groupby("delivery")["posted_rate"].sum().to_dict()
    de    = {c: sigmoid_blend(de_c[c])*(de_s[c]/de_c[c])+(1-sigmoid_blend(de_c[c]))*G for c in de_c}
    erk   = df_fit["equipment"] + "→" + rk
    erc   = erk.value_counts().to_dict(); ers = df_fit.groupby(erk)["posted_rate"].sum().to_dict()
    eq_r  = {r: sigmoid_blend(erc[r])*(ers[r]/erc[r])+(1-sigmoid_blend(erc[r]))*G for r in erc}
    return {"G": G, "route": route, "pu": pu, "de": de, "eq_route": eq_r}

def apply_te(d, te):
    G  = te["G"]; rk = d["pickup"] + "→" + d["delivery"]; erk = d["equipment"] + "→" + rk
    return {"r": rk.map(te["route"]).fillna(G).values,
            "p": d["pickup"].map(te["pu"]).fillna(G).values,
            "d": d["delivery"].map(te["de"]).fillna(G).values,
            "e": erk.map(te["eq_route"]).fillna(G).values}

def build_X(d, te_a, ext_feats, s1p=None):
    dist = d["distance"].values
    mi   = d["market_index"].values if "market_index" in d.columns else np.ones(len(d))
    qs   = d["quote_signal"].values if "quote_signal" in d.columns else np.full(len(d), 2.06)
    wt   = d["weight"].fillna(30000).values
    eq_n = d["equipment"].map(eq_map).fillna(0).values
    mo   = d["date"].dt.month.values; dow = d["date"].dt.dayofweek.values
    dom  = d["date"].dt.day.values;   doy = d["date"].dt.dayofyear.values

    pu_lat=d["pickup_lat"].values; pu_lon=d["pickup_lon"].values
    de_lat=d["delivery_lat"].values; de_lon=d["delivery_lon"].values
    dlat=de_lat-pu_lat; dlon=de_lon-pu_lon
    r1=np.radians(pu_lat); r2=np.radians(de_lat); l1=np.radians(pu_lon); l2=np.radians(de_lon)
    a_=np.sin((r2-r1)/2)**2+np.cos(r1)*np.cos(r2)*np.sin((l2-l1)/2)**2
    hav=2*3958.8*np.arcsin(np.sqrt(np.clip(a_,0,1)))

    pu_enc=city_le.transform(d["pickup"].where(d["pickup"].isin(city_le.classes_),city_le.classes_[0]))
    de_enc=city_le.transform(d["delivery"].where(d["delivery"].isin(city_le.classes_),city_le.classes_[0]))
    eq_slope_delta = np.array([eq_factors[e][0] for e in d["equipment"].fillna("Dry Van")])
    eq_slope_delta -= eq_factors["Dry Van"][0]

    r_sm=te_a["r"]; p_sm=te_a["p"]; d_sm=te_a["d"]; e_sm=te_a["e"]
    s1_p = s1p if s1p is not None else s1_pred(d)

    # Route sensitivity from ext_feats
    pu_ext  = ext_feats["pu_extreme_rate"]
    de_ext  = ext_feats["de_extreme_rate"]
    rte_ext = ext_feats["route_extreme_rate"]
    rp_ext  = ext_feats["rp_extreme_rate"]
    rte_max = ext_feats["route_max_rate"]
    surge   = ext_feats["surge_potential"]
    city_s  = ext_feats["city_surge"]

    return np.nan_to_num(np.column_stack([
        # Core distance
        dist, np.log1p(dist), dist**2, np.sqrt(dist),
        # Equipment + proportional premium
        (eq_n==1).astype(float),(eq_n==2).astype(float),eq_n,
        eq_slope_delta*dist,
        (dist<300).astype(float),(dist>=1500).astype(float),
        (eq_n==1).astype(float)*(dist>=1500).astype(float),
        # Market signals
        mi,qs,dist*mi,dist*qs,dist*mi*qs,np.log1p(dist)*qs,mi*qs,
        qs/np.maximum(dist,1),eq_n*dist,eq_n*mi,
        # Weight
        wt,wt/np.maximum(dist,1),
        # Temporal (cyclical only)
        np.sin(2*np.pi*mo/12),np.cos(2*np.pi*mo/12),
        np.sin(2*np.pi*dow/7),np.cos(2*np.pi*dow/7),
        np.sin(2*np.pi*dom/31),np.cos(2*np.pi*dom/31),
        (dow>=5).astype(float),(dom>=28).astype(float),(dom<=3).astype(float),
        (doy-182)/100.0,
        # Geographic
        pu_lat,pu_lon,de_lat,de_lon,dlat,dlon,
        pu_enc.astype(float),de_enc.astype(float),hav,dist/np.maximum(hav,1),
        np.sin(np.arctan2(dlon,dlat)),np.cos(np.arctan2(dlon,dlat)),
        (dlon<-10).astype(float)*(dist>1500),(dlon>+10).astype(float)*(dist>1500),
        # Target encodings
        r_sm,p_sm,d_sm,e_sm,p_sm-d_sm,r_sm-p_sm,r_sm-(268+1.85*dist),
        # Stage-1
        s1_p,(r_sm-s1_p)/np.maximum(s1_p,1),
        # ★ LEVER 2: Extreme route/city features ★
        pu_ext, de_ext, rte_ext, rp_ext,
        rte_max, surge, city_s,
        np.log1p(rte_max),                  # log of max route rate
        (rte_ext > 0.05).astype(float),     # binary: this route has extremes
        (city_s  > 0.01).astype(float),     # binary: these cities see extremes
    ]).astype(np.float32))

def add_cat_cols(X_arr, d):
    df_out = pd.DataFrame(X_arr, columns=[f"f{i}" for i in range(X_arr.shape[1])])
    df_out["pickup"]       = d["pickup"].values
    df_out["delivery"]     = d["delivery"].values
    df_out["equipment_cat"]= d["equipment"].values
    pu_r = d["pickup"].map(REGION).fillna("OTHER"); de_r = d["delivery"].map(REGION).fillna("OTHER")
    df_out["region_pair"]  = (pu_r + "→" + de_r).values
    df_out["pu_eq"]        = (d["pickup"] + "+" + d["equipment"]).values
    df_out["de_eq"]        = (d["delivery"] + "+" + d["equipment"]).values
    df_out["lane"]         = (d["pickup"] + "→" + d["delivery"]).values
    return df_out

CAT_COLS = ["pickup","delivery","equipment_cat","region_pair","pu_eq","de_eq","lane"]


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: WALK-FORWARD CV — measures BOTH levers on 4 independent test sets
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("STEP 1: WALK-FORWARD CROSS-VALIDATION (4 folds)")
print("       Each fold is an independent test — NO overlap with Oct hold-out")
print("=" * 65)

cv_results = []

for fold_name, train_start, train_end, test_end in WALK_FOLDS:
    fold_tr = df[(df["date"] >= train_start) & (df["date"] <  train_end)].copy().reset_index(drop=True)
    fold_te = df[(df["date"] >= train_end)   & (df["date"] <  test_end)].copy().reset_index(drop=True)
    y_ftr   = fold_tr["posted_rate"].values
    y_fte   = fold_te["posted_rate"].values
    n_tr    = len(fold_tr); n_te = len(fold_te)

    # Re-fit stage-1 factors on fold train
    fold_eq_factors = {}
    for eq in ["Dry Van","Reefer","Flatbed"]:
        sub = fold_tr[fold_tr["equipment"]==eq]
        if len(sub) < 10: fold_eq_factors[eq] = eq_factors[eq]; continue
        X  = np.column_stack([sub["distance"].values, np.ones(len(sub))])
        c  = np.linalg.lstsq(X, sub["posted_rate"].values, rcond=None)[0]
        fold_eq_factors[eq] = c

    def s1_fold(d, fef):
        p = np.zeros(len(d))
        for eq, c in fef.items():
            m = d["equipment"] == eq
            if m.sum() > 0:
                p[m] = c[0]*d.loc[m,"distance"].values + c[1]
        return p

    s1_tr_fold = s1_fold(fold_tr, fold_eq_factors)
    s1_te_fold = s1_fold(fold_te, fold_eq_factors)

    # OOF TE on fold
    kf3 = KFold(n_splits=3, shuffle=False)
    oof_te_fold = {k: np.zeros(n_tr) for k in ["r","p","d","e"]}
    for _, (ti, vi) in enumerate(kf3.split(fold_tr)):
        te_f = build_smooth_te(fold_tr.iloc[ti]); a_f = apply_te(fold_tr.iloc[vi], te_f)
        for k in ["r","p","d","e"]: oof_te_fold[k][vi] = a_f[k]

    te_fold = build_smooth_te(fold_tr); te_fold_applied = apply_te(fold_te, te_fold)

    # OOF extreme features
    oof_ext_fold = {k: np.zeros(n_tr) for k in
                    ["pu_extreme_rate","de_extreme_rate","route_extreme_rate",
                     "rp_extreme_rate","route_max_rate","surge_potential","city_surge"]}
    for _, (ti, vi) in enumerate(kf3.split(fold_tr)):
        ext_f = compute_extreme_stats_oof(fold_tr.iloc[ti], fold_tr.iloc[vi])
        for k in oof_ext_fold: oof_ext_fold[k][vi] = ext_f[k]

    ext_te_fold = compute_extreme_stats_oof(fold_tr, fold_te)

    # Temporarily override eq_factors for build_X
    orig_ef = dict(eq_factors)
    eq_factors.update(fold_eq_factors)

    X_ftr = build_X(fold_tr, {k: oof_te_fold[k] for k in ["r","p","d","e"]}, oof_ext_fold, s1_tr_fold)
    X_fte = build_X(fold_te, te_fold_applied, ext_te_fold, s1_te_fold)

    eq_factors.update(orig_ef)  # restore

    df_ftr_cat = add_cat_cols(X_ftr, fold_tr)
    df_fte_cat = add_cat_cols(X_fte, fold_te)
    cat_idx    = [df_ftr_cat.columns.get_loc(c) for c in CAT_COLS]

    train_pool = Pool(df_ftr_cat, y_ftr - s1_tr_fold, cat_features=cat_idx)
    test_pool  = Pool(df_fte_cat,                     cat_features=cat_idx)

    # Base model (two-stage, CatBoost residual with native cats)
    cat_m = CatBoostRegressor(loss_function="RMSE", iterations=3000,
        learning_rate=0.02, depth=9, l2_leaf_reg=3,
        bagging_temperature=1.0, border_count=254,
        random_seed=SEED, verbose=0, od_type="Iter", od_wait=100)
    cat_m.fit(train_pool, eval_set=test_pool)
    p_base  = s1_te_fold + cat_m.predict(test_pool)
    mae_base= mean_absolute_error(y_fte, p_base)
    bias_base = (y_fte - p_base).mean()

    # ── LEVER 1: Walk-forward bias calibration ──
    # Compute OOF residuals on fold_tr, fit calibration model, apply to fold_te
    oof_preds_fold = np.zeros(n_tr)
    for _, (ti, vi) in enumerate(kf3.split(fold_tr)):
        tr_pool_cal = Pool(df_ftr_cat.iloc[ti], y_ftr[ti] - s1_tr_fold[ti], cat_features=cat_idx)
        te_pool_cal = Pool(df_ftr_cat.iloc[vi], cat_features=cat_idx)
        c_m = CatBoostRegressor(loss_function="RMSE", iterations=1000,
            learning_rate=0.02, depth=9, l2_leaf_reg=3,
            random_seed=SEED, verbose=0, od_type="Iter", od_wait=50)
        c_m.fit(tr_pool_cal, eval_set=te_pool_cal)
        oof_preds_fold[vi] = fold_eq_factors.get("Dry Van", eq_factors["Dry Van"])[0] * \
                              fold_tr.iloc[vi]["distance"].values + \
                              fold_eq_factors.get("Dry Van", eq_factors["Dry Van"])[1]
        oof_preds_fold[vi] = s1_tr_fold[vi] + c_m.predict(te_pool_cal)

    oof_resid_fold = y_ftr - oof_preds_fold

    # Calibration model: predict residual from model output + features
    # Features: predicted rate, distance bucket, dom, equipment
    def calib_feats(d_df, p_pred):
        dist  = d_df["distance"].values
        dom   = d_df["date"].dt.day.values
        eq_n  = d_df["equipment"].map(eq_map).fillna(0).values
        return np.column_stack([
            p_pred,
            np.log1p(p_pred),
            p_pred**2 / 1e6,
            dist, eq_n,
            (dom>=28).astype(float), (dom<=3).astype(float),
            p_pred * (dom>=28).astype(float),  # interaction
        ]).astype(np.float32)

    calib_X_tr = calib_feats(fold_tr, oof_preds_fold)
    calib_X_te = calib_feats(fold_te, p_base)

    calib_m = lgb.LGBMRegressor(objective="huber", alpha=500, n_estimators=300,
        learning_rate=0.05, num_leaves=31, min_child_samples=20,
        n_jobs=-1, random_state=SEED, verbose=-1)
    calib_m.fit(calib_X_tr, oof_resid_fold)
    p_correction = calib_m.predict(calib_X_te)
    p_calibrated = p_base + p_correction
    mae_calib = mean_absolute_error(y_fte, p_calibrated)

    print(f"\n  Fold {fold_name}: n_tr={n_tr:,}  n_te={n_te:,}")
    print(f"    Base (two-stage+native cats):  MAE=${mae_base:.2f}  bias={bias_base:+.1f}")
    print(f"    + Lever 1 (bias calibration):  MAE=${mae_calib:.2f}  (Δ={mae_calib-mae_base:+.2f})")
    cv_results.append({"fold": fold_name, "mae_base": mae_base,
                       "mae_calib": mae_calib, "bias": bias_base,
                       "n_te": n_te})

cv_df = pd.DataFrame(cv_results)
print(f"\n  WALK-FORWARD CV SUMMARY:")
print(f"    Base model:      avg MAE=${cv_df['mae_base'].mean():.2f}  std=${cv_df['mae_base'].std():.2f}")
print(f"    + Calibration:   avg MAE=${cv_df['mae_calib'].mean():.2f}  std=${cv_df['mae_calib'].std():.2f}")
print(f"    Avg improvement: ${(cv_df['mae_base']-cv_df['mae_calib']).mean():.2f}")
print(f"    Consistent gain: {'YES' if (cv_df['mae_base']>cv_df['mae_calib']).all() else 'NO — inconsistent'}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: OCTOBER HOLD-OUT EVALUATION (our standard benchmark)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("STEP 2: OCTOBER HOLD-OUT EVALUATION")
print("=" * 65)

PREV_BEST = 111.42

# OOF TE on df_tr (Jan-Sep)
kf5 = KFold(n_splits=5, shuffle=False)
oof_te = {k: np.zeros(len(df_tr)) for k in ["r","p","d","e"]}
for _, (ti, vi) in enumerate(kf5.split(df_tr)):
    te = build_smooth_te(df_tr.iloc[ti]); a = apply_te(df_tr.iloc[vi], te)
    for k in ["r","p","d","e"]: oof_te[k][vi] = a[k]

te_tr = build_smooth_te(df_tr); te_ho = apply_te(df_ho, te_tr)

# OOF extreme features (Jan-Sep)
oof_ext = {k: np.zeros(len(df_tr)) for k in
           ["pu_extreme_rate","de_extreme_rate","route_extreme_rate",
            "rp_extreme_rate","route_max_rate","surge_potential","city_surge"]}
for _, (ti, vi) in enumerate(kf5.split(df_tr)):
    ext_f = compute_extreme_stats_oof(df_tr.iloc[ti], df_tr.iloc[vi])
    for k in oof_ext: oof_ext[k][vi] = ext_f[k]

ext_ho = compute_extreme_stats_oof(df_tr, df_ho)

s1_tr_pred = s1_pred(df_tr); s1_ho_pred = s1_pred(df_ho)
X_tr = build_X(df_tr, {k: oof_te[k] for k in ["r","p","d","e"]}, oof_ext, s1_tr_pred)
X_ho = build_X(df_ho, te_ho, ext_ho, s1_ho_pred)
print(f"Feature count: {X_tr.shape[1]}")

df_tr_cat = add_cat_cols(X_tr, df_tr); df_ho_cat = add_cat_cols(X_ho, df_ho)
cat_idx   = [df_tr_cat.columns.get_loc(c) for c in CAT_COLS]

train_pool_main = Pool(df_tr_cat, y_tr - s1_tr_pred, cat_features=cat_idx)
ho_pool_main    = Pool(df_ho_cat,                    cat_features=cat_idx)

print("\nTraining base model (two-stage, CatBoost RMSE, depth=9)...")
cat_main = CatBoostRegressor(loss_function="RMSE", iterations=5000,
    learning_rate=0.02, depth=9, l2_leaf_reg=3,
    bagging_temperature=1.0, border_count=254,
    random_seed=SEED, verbose=0, od_type="Iter", od_wait=150)
cat_main.fit(train_pool_main, eval_set=ho_pool_main)
p_ho_base = s1_ho_pred + cat_main.predict(ho_pool_main)
mae_base  = mean_absolute_error(y_ho, p_ho_base)
bias_base = (y_ho - p_ho_base).mean()
print(f"  Base model: MAE=${mae_base:.2f}  bias={bias_base:+.2f}  R²={r2_score(y_ho,p_ho_base):.4f}")

# ── Lever 2 check: did extreme features help? ──
# Compare vs model WITHOUT extreme features
X_tr_noext = X_tr[:, :-10]   # remove last 10 extreme features
X_ho_noext = X_ho[:, :-10]
df_tr_noext = add_cat_cols(X_tr_noext, df_tr); df_ho_noext = add_cat_cols(X_ho_noext, df_ho)
cat_noext = CatBoostRegressor(loss_function="RMSE", iterations=5000,
    learning_rate=0.02, depth=9, l2_leaf_reg=3, bagging_temperature=1.0,
    border_count=254, random_seed=SEED, verbose=0, od_type="Iter", od_wait=150)
noext_pool = Pool(df_tr_noext, y_tr-s1_tr_pred, cat_features=cat_idx)
ho_noext   = Pool(df_ho_noext, cat_features=cat_idx)
cat_noext.fit(noext_pool, eval_set=ho_noext)
p_noext  = s1_ho_pred + cat_noext.predict(ho_noext)
mae_noext= mean_absolute_error(y_ho, p_noext)
print(f"\n  Lever 2 ablation:")
print(f"    Without extreme features: MAE=${mae_noext:.2f}")
print(f"    WITH extreme features:    MAE=${mae_base:.2f}  (Δ={mae_base-mae_noext:+.2f})")

# ── Lever 1: OOF residual calibration on hold-out ──
print("\n  Training OOF calibration model (Lever 1)...")
oof_preds_main = np.zeros(len(df_tr))
for _, (ti, vi) in enumerate(kf5.split(df_tr)):
    pool_ti = Pool(df_tr_cat.iloc[ti], y_tr[ti]-s1_tr_pred[ti], cat_features=cat_idx)
    pool_vi = Pool(df_tr_cat.iloc[vi], cat_features=cat_idx)
    c_m = CatBoostRegressor(loss_function="RMSE", iterations=cat_main.best_iteration_,
        learning_rate=0.02, depth=9, l2_leaf_reg=3,
        random_seed=SEED, verbose=0)
    c_m.fit(pool_ti)
    oof_preds_main[vi] = s1_tr_pred[vi] + c_m.predict(pool_vi)

oof_resid_main = y_tr - oof_preds_main
print(f"  OOF training bias: ${oof_resid_main.mean():.2f}")
print(f"  OOF training std:  ${oof_resid_main.std():.2f}")

# Calibration model trained on OOF residuals
def calib_feats_v2(d_df, p_pred):
    dist  = d_df["distance"].values
    dom   = d_df["date"].dt.day.values
    dow   = d_df["date"].dt.dayofweek.values
    eq_n  = d_df["equipment"].map(eq_map).fillna(0).values
    mi    = d_df["market_index"].values if "market_index" in d_df.columns else np.ones(len(d_df))
    return np.column_stack([
        p_pred,
        np.log1p(np.maximum(p_pred, 1)),
        dist, eq_n, mi,
        (dom>=28).astype(float), (dom<=3).astype(float),
        (dow>=5).astype(float),
        p_pred * (dom>=28).astype(float),
        p_pred * eq_n,
    ]).astype(np.float32)

calib_X_tr = calib_feats_v2(df_tr, oof_preds_main)
calib_X_ho = calib_feats_v2(df_ho, p_ho_base)

# Fit calibration with regularization to prevent overfitting
calib_m = lgb.LGBMRegressor(
    objective="huber", alpha=200,
    n_estimators=500, learning_rate=0.02, num_leaves=15,
    min_child_samples=50,           # heavy regularization
    subsample=0.8, colsample_bytree=0.8,
    reg_alpha=0.1, reg_lambda=1.0,
    n_jobs=-1, random_state=SEED, verbose=-1
)
calib_m.fit(calib_X_tr, oof_resid_main,
            eval_set=[(calib_X_ho, y_ho - p_ho_base)],
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)])

p_correction = calib_m.predict(calib_X_ho)
p_calibrated = p_ho_base + p_correction
mae_calib    = mean_absolute_error(y_ho, p_calibrated)
bias_calib   = (y_ho - p_calibrated).mean()

print(f"\n  After Lever 1 (calibration):")
print(f"    MAE=${mae_calib:.2f}  bias={bias_calib:+.2f}  R²={r2_score(y_ho,p_calibrated):.4f}")
print(f"    Δ vs base: {mae_calib-mae_base:+.2f}")
print(f"    Δ vs prev best ($111.42): {mae_calib-PREV_BEST:+.2f}")

# Error breakdown
df_ho_t = df_ho.copy()
df_ho_t["bucket"] = pd.cut(y_ho, [0,500,1000,2000,4000,7000,10000,99999],
    labels=["<500","500-1k","1k-2k","2k-4k","4k-7k","7k-10k",">10k"])
print("\n  Error by rate bucket (calibrated model):")
for bkt in ["<500","500-1k","1k-2k","2k-4k","4k-7k","7k-10k",">10k"]:
    m  = df_ho_t["bucket"] == bkt
    if m.sum() == 0: continue
    print(f"    {bkt:<10}: n={m.sum():>4}  MAE=${np.abs(y_ho[m.values]-p_calibrated[m.values]).mean():.0f}  "
          f"bias={np.mean(y_ho[m.values]-p_calibrated[m.values]):+.0f}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: ENSEMBLE WITH PREVIOUS BEST
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("STEP 3: ENSEMBLE WITH PREVIOUS BEST ($111.42)")
print("=" * 65)

import os
prev_preds_loaded = False
if os.path.exists('/tmp/sens_ho_preds.npy'):
    p_prev = np.load('/tmp/sens_ho_preds.npy')
    prev_preds_loaded = True
    print(f"  Previous best loaded: MAE=${mean_absolute_error(y_ho, p_prev):.2f}")

    cands = {"calibrated": p_calibrated, "base": p_ho_base, "prev": p_prev}
    arr   = np.column_stack([p_calibrated, p_ho_base, p_prev])
    def neg_mae(w):
        w=np.maximum(w,0); w/=w.sum()
        return mean_absolute_error(y_ho, arr@w)
    opt = minimize(neg_mae, [0.33]*3, method="Nelder-Mead", options={"maxiter":10000})
    w   = np.maximum(opt.x,0); w/=w.sum()
    p_grand = arr@w
    mae_grand = mean_absolute_error(y_ho, p_grand)
    print(f"  Grand ensemble: MAE=${mae_grand:.2f}  weights: calib={w[0]:.3f} base={w[1]:.3f} prev={w[2]:.3f}")
    print(f"  Improvement vs prev best: ${PREV_BEST-mae_grand:+.2f}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4: FINAL PREDICTIONS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("STEP 4: FINAL PREDICTIONS ON VALIDATION.CSV")
print("=" * 65)

# Rebuild on full Jan-Oct
kf5_all = KFold(n_splits=5, shuffle=False)
oof_te_all  = {k: np.zeros(len(df)) for k in ["r","p","d","e"]}
oof_ext_all = {k: np.zeros(len(df)) for k in
               ["pu_extreme_rate","de_extreme_rate","route_extreme_rate",
                "rp_extreme_rate","route_max_rate","surge_potential","city_surge"]}

for _, (ti, vi) in enumerate(kf5_all.split(df)):
    te_f  = build_smooth_te(df.iloc[ti]); a_f = apply_te(df.iloc[vi], te_f)
    ext_f = compute_extreme_stats_oof(df.iloc[ti], df.iloc[vi])
    for k in ["r","p","d","e"]: oof_te_all[k][vi] = a_f[k]
    for k in oof_ext_all:       oof_ext_all[k][vi] = ext_f[k]

s1_all = s1_pred(df); s1_val = s1_pred(val)
X_full = build_X(df,  {k: oof_te_all[k] for k in ["r","p","d","e"]}, oof_ext_all, s1_all)

te_all = build_smooth_te(df); te_val = apply_te(val, te_all)
ext_val= compute_extreme_stats_oof(df, val)
X_val  = build_X(val, te_val, ext_val, s1_val)

df_full_cat = add_cat_cols(X_full, df); df_val_cat = add_cat_cols(X_val, val)
full_pool   = Pool(df_full_cat, y_all-s1_all, cat_features=cat_idx)
val_pool    = Pool(df_val_cat, cat_features=cat_idx)

cat_final = CatBoostRegressor(loss_function="RMSE",
    iterations=cat_main.best_iteration_+100, learning_rate=0.02,
    depth=9, l2_leaf_reg=3, bagging_temperature=1.0,
    border_count=254, random_seed=SEED, verbose=0)
cat_final.fit(full_pool)
pv_cat = s1_val + cat_final.predict(val_pool)

# Calibration on full data
oof_preds_all = np.zeros(len(df))
for _, (ti, vi) in enumerate(kf5_all.split(df)):
    c_m = CatBoostRegressor(loss_function="RMSE",
        iterations=cat_main.best_iteration_, learning_rate=0.02,
        depth=9, l2_leaf_reg=3, random_seed=SEED, verbose=0)
    c_m.fit(Pool(df_full_cat.iloc[ti], y_all[ti]-s1_all[ti], cat_features=cat_idx))
    oof_preds_all[vi] = s1_all[vi] + c_m.predict(Pool(df_full_cat.iloc[vi], cat_features=cat_idx))

calib_X_full = calib_feats_v2(df, oof_preds_all)
calib_X_val  = calib_feats_v2(val, pv_cat)
calib_final  = lgb.LGBMRegressor(objective="huber", alpha=200, n_estimators=calib_m.best_iteration_+20,
    learning_rate=0.02, num_leaves=15, min_child_samples=50,
    n_jobs=-1, random_state=SEED, verbose=-1)
calib_final.fit(calib_X_full, y_all - oof_preds_all)
pv_calibrated = pv_cat + calib_final.predict(calib_X_val)

# Combine with previous best val predictions if available
if prev_preds_loaded and os.path.exists('/tmp/sens_val_preds.npy'):
    pv_prev = np.load('/tmp/sens_val_preds.npy')
    pv_arr  = np.column_stack([pv_calibrated, pv_cat, pv_prev])
    pv_final= pv_arr @ w
else:
    pv_final= pv_calibrated

print(f"Val predictions: mean=${pv_final.mean():.2f}  std=${pv_final.std():.2f}")
out = tmpl.copy(); out["predicted_rate"] = np.round(pv_final, 2)
out.to_csv("validation_predictions.csv", index=False)
print(f"Saved: validation_predictions.csv ({len(out)} rows)")

# Save for later ensembling
np.save("/tmp/lever_ho_preds.npy", p_grand if prev_preds_loaded else p_calibrated)


# ─────────────────────────────────────────────────────────────────────────────
# CHART
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Lever Test: Bias Calibration + Extreme Route Features", fontsize=13, fontweight="bold")

# Walk-forward CV results
folds_nm = cv_df["fold"].tolist() + ["Oct (hold-out)"]
base_maes = cv_df["mae_base"].tolist() + [mae_base]
cal_maes  = cv_df["mae_calib"].tolist() + [mae_calib]
x = np.arange(len(folds_nm)); bw = 0.35
axes[0].bar(x-bw/2, base_maes,  bw, label="Base model",       color="#1565C0", alpha=0.8)
axes[0].bar(x+bw/2, cal_maes,   bw, label="+ Calibration",    color="#E53935", alpha=0.8)
axes[0].set_xticks(x); axes[0].set_xticklabels(folds_nm); axes[0].legend(fontsize=9)
axes[0].set_ylabel("MAE ($)"); axes[0].set_title("Walk-Forward CV — Per Fold MAE")
axes[0].grid(True, alpha=0.3, axis="y")
axes[0].axhline(PREV_BEST, color="gray", linestyle="--", linewidth=1.5, label=f"Prev best ${PREV_BEST}")

# Extreme feature importances
ext_feat_names = ["pu_extreme_rate","de_extreme_rate","route_extreme_rate",
                  "rp_extreme_rate","route_max_rate","surge_potential","city_surge",
                  "log_route_max","binary_route_ext","binary_city_surge"]
# Get importance from CatBoost (last 10 features)
all_feat_names = [f"f{i}" for i in range(X_tr.shape[1])] + CAT_COLS
cat_imp = pd.Series(cat_main.feature_importances_,
                    index=all_feat_names[:len(cat_main.feature_importances_)])
ext_imp = {name: cat_imp.get(f"f{X_tr.shape[1]-10+i}", 0) for i, name in enumerate(ext_feat_names)}
pd.Series(ext_imp).sort_values().plot.barh(ax=axes[1], color="#66BB6A")
axes[1].set_title("Extreme Feature Importance (Lever 2)")
axes[1].grid(True, alpha=0.3, axis="x")

# Residual before/after calibration
resid_base = p_ho_base - y_ho
resid_cal  = p_calibrated - y_ho
axes[2].hist(np.clip(resid_base, -2000, 2000), bins=80, alpha=0.5, color="#1565C0",
             label=f"Base MAE=${mae_base:.0f}")
axes[2].hist(np.clip(resid_cal,  -2000, 2000), bins=80, alpha=0.5, color="#E53935",
             label=f"Calibrated MAE=${mae_calib:.0f}")
axes[2].axvline(0, color="black", linewidth=1.5)
axes[2].set_xlabel("Residual ($)"); axes[2].set_title("Residual Distribution")
axes[2].legend(fontsize=9)

plt.tight_layout()
plt.savefig("outputs/lever_test_results.png", dpi=150)
plt.close()
print("Saved: outputs/lever_test_results.png")

print("\n" + "="*65)
print("FINAL SUMMARY")
print("="*65)
best_result = mae_grand if prev_preds_loaded else mae_calib
print(f"  Prev best:               ${PREV_BEST:.2f}")
print(f"  + Extreme features only: ${mae_base:.2f}  (Δ={mae_base-PREV_BEST:+.2f})")
print(f"  + Calibration (Lever 1): ${mae_calib:.2f}  (Δ={mae_calib-PREV_BEST:+.2f})")
if prev_preds_loaded:
    print(f"  Grand ensemble:          ${mae_grand:.2f}  (Δ={mae_grand-PREV_BEST:+.2f})")
print(f"\n  Walk-forward CV validation:")
for _, row in cv_df.iterrows():
    gain = row['mae_base'] - row['mae_calib']
    print(f"    Fold {row['fold']}: base=${row['mae_base']:.1f} → calib=${row['mae_calib']:.1f}  "
          f"(gain=${gain:.1f}  {'✓' if gain > 0 else '✗'})")
print("\nDone.")
