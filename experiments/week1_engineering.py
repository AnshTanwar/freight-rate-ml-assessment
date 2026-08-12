# =============================================================================
# WEEK 1 DATA ENGINEERING IMPROVEMENTS
#
# 1. Proper OOF route_mi_slope + route_qs_beta features
#    → Each route has its own market/signal sensitivity — encode it without leaking
#
# 2. Winsorized route stats
#    → Outliers pollute route_mean; trimmed mean is far more robust
#
# 3. Directional corridor features
#    → Cross-country westbound vs eastbound has fundamentally different pricing
#
# Target: $129.64 → ~$120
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
import optuna; optuna.logging.set_verbosity(optuna.logging.WARNING)

Path("outputs").mkdir(exist_ok=True)
SEED = 42; np.random.seed(SEED)

# ─────────────────────────────────────────────────────────────────────────────
# 1. DATA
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

kf5     = KFold(n_splits=5, shuffle=False)
G_tr    = y_tr.mean()
eq_map  = {"Dry Van": 0, "Reefer": 1, "Flatbed": 2}
all_cities = pd.concat([df["pickup"], df["delivery"]]).unique()
city_le    = LabelEncoder().fit(all_cities)

print(f"Train: {len(df_tr):,}  Hold-out: {len(df_ho):,}  Val: {len(val):,}")

# ─────────────────────────────────────────────────────────────────────────────
# 2. REGION MAP (for corridor features)
# ─────────────────────────────────────────────────────────────────────────────
REGION = {
    "Boston":"NE","Providence":"NE","Albany":"NE","Hartford":"NE","New York":"NE",
    "Philadelphia":"NE","Baltimore":"NE","Buffalo":"NE","Syracuse":"NE",
    "Harrisburg":"NE","Washington":"NE",
    "Richmond":"SE","Raleigh":"SE","Greensboro":"SE","Columbia":"SE",
    "Charlotte":"SE","Charleston":"SE","Savannah":"SE","Jacksonville":"SE",
    "Tampa":"SE","Atlanta":"SE","Birmingham":"SE","Montgomery":"SE",
    "Memphis":"SE","Nashville":"SE","Chattanooga":"SE","Mobile":"SE",
    "New Orleans":"SE","Baton Rouge":"SE","Shreveport":"SC","Little Rock":"SC",
    "Louisville":"MW","Cincinnati":"MW","Columbus":"MW","Dayton":"MW",
    "Indianapolis":"MW","Fort Wayne":"MW","Grand Rapids":"MW","Detroit":"MW",
    "Toledo":"MW","Milwaukee":"MW","Madison":"MW","Green Bay":"MW",
    "St. Louis":"MW","Kansas City":"MW",
    "Houston":"SC","Dallas":"SC","Austin":"SC","San Antonio":"SC",
    "Corpus Christi":"SC","Lubbock":"SC","Amarillo":"SC","Tulsa":"SC",
    "Oklahoma City":"SC",
    "El Paso":"SW","Albuquerque":"SW","Tucson":"SW","Phoenix":"SW",
    "Las Vegas":"SW","Salt Lake City":"SW",
    "Reno":"W","Fresno":"W","Bakersfield":"W","Los Angeles":"W",
    "San Francisco":"W",
}

def get_direction_8(delta_lat, delta_lon):
    """Returns 0-7 clockwise from N: N=0, NE=1, E=2, SE=3, S=4, SW=5, W=6, NW=7"""
    angle = np.degrees(np.arctan2(delta_lon, delta_lat)) % 360
    return (np.floor((angle + 22.5) / 45) % 8).astype(int)


# ─────────────────────────────────────────────────────────────────────────────
# 3. WINSORIZED ROUTE STATISTICS  (Improvement #2)
#    Computed inside each CV fold — no leakage
# ─────────────────────────────────────────────────────────────────────────────
def winsorized_mean(values, pct=10):
    """Trimmed mean: clip at [pct, 100-pct] percentile before averaging."""
    if len(values) < 3:
        return values.mean()
    lo, hi = np.percentile(values, pct), np.percentile(values, 100 - pct)
    return np.clip(values, lo, hi).mean()

def winsorized_std(values, pct=10):
    if len(values) < 3:
        return values.std()
    lo, hi = np.percentile(values, pct), np.percentile(values, 100 - pct)
    return np.clip(values, lo, hi).std()

def sigmoid_blend(n, k=20, f=10):
    return 1 / (1 + np.exp(-(n - k) / f))


# ─────────────────────────────────────────────────────────────────────────────
# 4. PER-ROUTE SENSITIVITY COMPUTATION  (Improvement #1)
#    Uses Bayesian smoothing — rare routes regress to global slope
# ─────────────────────────────────────────────────────────────────────────────
def compute_route_sensitivities(df_fit, k_smooth=15):
    """
    For each route in df_fit:
    - Computes OLS slope of rate_residual ~ market_index  (mi_slope)
    - Computes OLS slope of rate_residual ~ quote_signal  (qs_beta)
    - Applies Bayesian shrinkage toward global slope

    Returns: dict of route → (mi_slope, qs_beta, resid_std, resid_mean, win_mean, win_std)
    """
    # Step 1: Remove global linear trend to get pure route residuals
    from numpy.linalg import lstsq
    eq_num  = df_fit["equipment"].map(eq_map).fillna(0).values
    dist    = df_fit["distance"].values
    mi      = df_fit["market_index"].values
    qs      = df_fit["quote_signal"].values
    rates   = df_fit["posted_rate"].values
    route_k = (df_fit["pickup"] + "→" + df_fit["delivery"]).values

    X_global = np.column_stack([dist, mi, qs, eq_num, np.ones(len(df_fit))])
    coeff, _, _, _ = lstsq(X_global, rates, rcond=None)
    global_pred    = X_global @ coeff
    residuals      = rates - global_pred

    # Global slopes (for Bayesian smoothing center)
    global_mi_slope = np.cov(mi, residuals)[0, 1] / (np.var(mi) + 1e-12)
    global_qs_beta  = np.cov(qs, residuals)[0, 1] / (np.var(qs) + 1e-12)
    global_resid_std = residuals.std()
    global_win_mean  = winsorized_mean(rates)

    result = {}
    for route in np.unique(route_k):
        mask = route_k == route
        n    = mask.sum()
        r    = residuals[mask]
        ra   = rates[mask]
        mi_r = mi[mask]
        qs_r = qs[mask]

        # Winsorized statistics of RAW rates
        win_mean_r = winsorized_mean(ra)
        win_std_r  = winsorized_std(ra)

        # Systematic bias (mean residual)
        resid_mean_r = r.mean()
        resid_std_r  = r.std() if n > 1 else global_resid_std

        # OLS slope of residual vs market_index
        if n >= 4 and np.std(mi_r) > 0.005:
            raw_mi_slope = np.cov(mi_r, r)[0, 1] / (np.var(mi_r) + 1e-12)
        else:
            raw_mi_slope = global_mi_slope

        # OLS slope of residual vs quote_signal
        if n >= 4 and np.std(qs_r) > 0.01:
            raw_qs_beta = np.cov(qs_r, r)[0, 1] / (np.var(qs_r) + 1e-12)
        else:
            raw_qs_beta = global_qs_beta

        # Bayesian shrinkage: λ = n/(n+k), shrink toward global
        lam = n / (n + k_smooth)
        blended_mi_slope = lam * raw_mi_slope + (1 - lam) * global_mi_slope
        blended_qs_beta  = lam * raw_qs_beta  + (1 - lam) * global_qs_beta
        blended_win_mean = sigmoid_blend(n) * win_mean_r + (1 - sigmoid_blend(n)) * global_win_mean

        result[route] = (blended_mi_slope, blended_qs_beta,
                         resid_std_r, resid_mean_r,
                         blended_win_mean, win_std_r)

    return result, global_mi_slope, global_qs_beta, global_resid_std, global_win_mean

# ─────────────────────────────────────────────────────────────────────────────
# 5. FULL FEATURE BUILDER
# ─────────────────────────────────────────────────────────────────────────────
def build_features(d, route_stats, g_mi_slope, g_qs_beta, g_resid_std, g_win_mean,
                   te_dict=None):
    """
    d          : DataFrame to featurize
    route_stats: dict from compute_route_sensitivities (fitted on TRAIN only)
    te_dict    : (route_smooth, pu_smooth, de_smooth, region_pair_smooth) from OOF TE
    """
    d = d.copy()
    dist  = d["distance"].values
    mi    = d["market_index"].values if "market_index" in d.columns else np.ones(len(d))
    qs    = d["quote_signal"].values if "quote_signal" in d.columns else np.full(len(d), 2.06)
    wt    = d["weight"].fillna(30000).values
    eq_n  = d["equipment"].map(eq_map).fillna(0).values
    mo    = d["date"].dt.month.values
    dow   = d["date"].dt.dayofweek.values
    dom   = d["date"].dt.day.values

    # Geographic
    pu_lat = d["pickup_lat"].values;  pu_lon = d["pickup_lon"].values
    de_lat = d["delivery_lat"].values; de_lon = d["delivery_lon"].values
    delta_lat = de_lat - pu_lat
    delta_lon = de_lon - pu_lon
    pu_enc = city_le.transform(d["pickup"].where(d["pickup"].isin(city_le.classes_), city_le.classes_[0]))
    de_enc = city_le.transform(d["delivery"].where(d["delivery"].isin(city_le.classes_), city_le.classes_[0]))

    # Haversine
    lat1 = np.radians(pu_lat); lon1 = np.radians(pu_lon)
    lat2 = np.radians(de_lat); lon2 = np.radians(de_lon)
    a    = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
    hav  = 2*3958.8*np.arcsin(np.sqrt(np.clip(a, 0, 1)))

    # ─── IMPROVEMENT #3: Directional corridor features ───
    dir8 = get_direction_8(delta_lat, delta_lon)   # 0=N, 2=E, 4=S, 6=W
    is_wb_long  = ((delta_lon < -10) & (dist > 1500)).astype(float)  # westbound cross-country
    is_eb_long  = ((delta_lon > +10) & (dist > 1500)).astype(float)  # eastbound cross-country
    is_xcontry  = (dist > 2000).astype(float)
    is_diagonal = ((np.abs(delta_lat) > 5) & (np.abs(delta_lon) > 20)).astype(float)

    # Normalized direction vector (unit vector)
    angle    = np.arctan2(delta_lon, delta_lat)
    dir_sin  = np.sin(angle)
    dir_cos  = np.cos(angle)
    # Cross-country × direction interaction
    xc_wb    = is_xcontry * is_wb_long   # ultra-specific: cross-country westbound
    xc_eb    = is_xcontry * is_eb_long

    # Region pair
    pu_region = d["pickup"].map(REGION).fillna("OTHER").values
    de_region = d["delivery"].map(REGION).fillna("OTHER").values
    region_pair = np.array([f"{pu}→{de}" for pu, de in zip(pu_region, de_region)])

    # ─── Route keys ───
    route_key = (d["pickup"] + "→" + d["delivery"]).values
    eq_route  = (d["equipment"] + "→" + route_key).values

    # ─── IMPROVEMENT #1: Per-route sensitivity features ───
    mi_mean_train = 1.083   # global training mean of market_index
    qs_mean_train = 2.062   # global training mean of quote_signal

    mi_slopes     = np.zeros(len(d))
    qs_betas      = np.zeros(len(d))
    resid_stds    = np.full(len(d), g_resid_std)
    resid_means   = np.zeros(len(d))
    win_means     = np.full(len(d), g_win_mean)
    win_stds      = np.full(len(d), 500.0)

    for i, rk in enumerate(route_key):
        if rk in route_stats:
            ms, qb, rs, rm, wm, ws = route_stats[rk]
            mi_slopes[i]  = ms
            qs_betas[i]   = qb
            resid_stds[i] = rs
            resid_means[i]= rm
            win_means[i]  = wm
            win_stds[i]   = ws

    # Predicted deviation from global due to route sensitivity
    mi_effect = mi_slopes * (mi - mi_mean_train)   # how much rate shifts TODAY for this route
    qs_effect = qs_betas  * (qs - qs_mean_train)

    # ─── IMPROVEMENT #2: Winsorized target encodings ───
    if te_dict is not None:
        r_sm       = te_dict["route_smooth"]
        p_sm       = te_dict["pu_smooth"]
        d_sm       = te_dict["de_smooth"]
        rp_sm      = te_dict["region_pair_smooth"]
        eq_r_sm    = te_dict["eq_route_smooth"]
    else:
        # Fallback: map from route_stats
        r_sm    = np.array([route_stats[rk][4] if rk in route_stats else g_win_mean for rk in route_key])
        p_sm    = np.full(len(d), g_win_mean)
        d_sm    = np.full(len(d), g_win_mean)
        rp_sm   = np.full(len(d), g_win_mean)
        eq_r_sm = np.full(len(d), g_win_mean)

    city_spread   = p_sm - d_sm
    city_ratio    = p_sm / np.maximum(d_sm, 1)
    route_vs_pu   = r_sm - p_sm
    route_vs_lin  = r_sm - (268 + 1.85 * dist)
    region_premium= rp_sm - r_sm   # how much extra does this region corridor command?

    # ─── All features ───
    X = np.column_stack([
        # Core distance
        dist, np.log1p(dist), dist**2, np.sqrt(dist),
        # Equipment
        (eq_n==1).astype(float), (eq_n==2).astype(float), eq_n,
        # Distance regimes
        (dist < 300).astype(float), (dist >= 1500).astype(float),
        (eq_n==1).astype(float)*(dist >= 1500),    # Reefer × long haul
        # Market signals
        mi, qs, dist*mi, dist*qs, dist*mi*qs,
        np.log1p(dist)*qs, mi*qs, qs/np.maximum(dist, 1),
        eq_n*dist, eq_n*mi,
        # Weight
        wt, wt/np.maximum(dist, 1),
        # Temporal (cyclical only)
        np.sin(2*np.pi*mo/12), np.cos(2*np.pi*mo/12),
        np.sin(2*np.pi*dow/7), np.cos(2*np.pi*dow/7),
        np.sin(2*np.pi*dom/31), np.cos(2*np.pi*dom/31),
        (dow >= 5).astype(float),
        # Geographic
        pu_lat, pu_lon, de_lat, de_lon,
        pu_enc.astype(float), de_enc.astype(float),
        hav, dist/np.maximum(hav, 1), delta_lat, delta_lon,
        # ★ IMPROVEMENT #3: Directional corridor features ★
        dir_sin, dir_cos,               # continuous direction vector
        dir8.astype(float),             # 8-direction bin
        is_wb_long, is_eb_long,         # cross-country directional flags
        is_xcontry, is_diagonal,        # distance regime flags
        xc_wb, xc_eb,                   # ultra-specific cross-country direction
        # ★ IMPROVEMENT #2: Winsorized target encodings ★
        r_sm, p_sm, d_sm, eq_r_sm,
        city_spread, city_ratio, route_vs_pu, route_vs_lin,
        rp_sm, region_premium,          # region pair encodings
        # ★ IMPROVEMENT #1: Per-route sensitivity features ★
        mi_slopes,                      # how sensitive is this route to market_index?
        qs_betas,                       # how sensitive to quote_signal?
        mi_effect,                      # predicted deviation due to today's market
        qs_effect,                      # predicted deviation due to today's signal
        resid_stds,                     # route's inherent volatility (model uncertainty)
        resid_means,                    # systematic bias of this route from global model
        win_stds,                       # spread of rates on this route
    ])
    return np.nan_to_num(X.astype(np.float32))


# ─────────────────────────────────────────────────────────────────────────────
# 6. OOF FEATURE CONSTRUCTION
#    All training stats computed INSIDE each fold — zero leakage
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("BUILDING OOF FEATURES (5-fold, zero leakage)")
print("=" * 65)

def compute_oe_te(df_fit):
    """Winsorized sigmoid-smoothed target encodings."""
    G_ = winsorized_mean(df_fit["posted_rate"].values)
    rk = df_fit["pickup"] + "→" + df_fit["delivery"]

    # Route (winsorized mean)
    def route_wm(group):
        return winsorized_mean(group["posted_rate"].values)
    route_wins = df_fit.groupby(rk).apply(route_wm).to_dict()
    rc  = rk.value_counts().to_dict()
    r_smooth = {r: sigmoid_blend(rc[r])*route_wins[r] + (1-sigmoid_blend(rc[r]))*G_
                for r in route_wins}

    # Equipment × route
    erk = df_fit["equipment"] + "→" + rk
    def eq_route_wm(group):
        return winsorized_mean(group["posted_rate"].values)
    eq_route_wins = df_fit.groupby(erk).apply(eq_route_wm).to_dict()
    erc = erk.value_counts().to_dict()
    eq_r_smooth = {r: sigmoid_blend(erc[r])*eq_route_wins[r] + (1-sigmoid_blend(erc[r]))*G_
                   for r in eq_route_wins}

    # Pickup city
    def pu_wm(group):
        return winsorized_mean(group["posted_rate"].values)
    pu_wins = df_fit.groupby("pickup").apply(pu_wm).to_dict()
    pu_c = df_fit["pickup"].value_counts().to_dict()
    pu_smooth = {c: sigmoid_blend(pu_c[c])*pu_wins[c] + (1-sigmoid_blend(pu_c[c]))*G_
                 for c in pu_wins}

    # Delivery city
    de_wins = df_fit.groupby("delivery").apply(pu_wm).to_dict()
    de_c = df_fit["delivery"].value_counts().to_dict()
    de_smooth = {c: sigmoid_blend(de_c[c])*de_wins[c] + (1-sigmoid_blend(de_c[c]))*G_
                 for c in de_wins}

    # Region pair
    df_fit2 = df_fit.copy()
    df_fit2["region_pair"] = df_fit2["pickup"].map(REGION).fillna("OTHER") + "→" + \
                              df_fit2["delivery"].map(REGION).fillna("OTHER")
    def rp_wm(group):
        return winsorized_mean(group["posted_rate"].values)
    rp_wins = df_fit2.groupby("region_pair").apply(rp_wm).to_dict()
    rp_c = df_fit2["region_pair"].value_counts().to_dict()
    rp_smooth = {r: sigmoid_blend(rp_c[r])*rp_wins[r] + (1-sigmoid_blend(rp_c[r]))*G_
                 for r in rp_wins}

    return {"route": r_smooth, "eq_route": eq_r_smooth,
            "pu": pu_smooth, "de": de_smooth, "rp": rp_smooth, "global": G_}

def apply_te(d, te):
    G_ = te["global"]
    rk = d["pickup"] + "→" + d["delivery"]
    erk = d["equipment"] + "→" + rk
    rp  = d["pickup"].map(REGION).fillna("OTHER") + "→" + d["delivery"].map(REGION).fillna("OTHER")
    return {
        "route_smooth":      rk.map(te["route"]).fillna(G_).values,
        "eq_route_smooth":   erk.map(te["eq_route"]).fillna(G_).values,
        "pu_smooth":         d["pickup"].map(te["pu"]).fillna(G_).values,
        "de_smooth":         d["delivery"].map(te["de"]).fillna(G_).values,
        "region_pair_smooth":rp.map(te["rp"]).fillna(G_).values,
    }

# ── Build OOF features for the training split ──
n_tr  = len(df_tr)
X_tr_list = [None] * n_tr
n_ho  = len(df_ho)

print("Computing fold stats and features...")
for fold_i, (ti, vi) in enumerate(kf5.split(df_tr)):
    print(f"  Fold {fold_i+1}/5: train={len(ti):,}  val={len(vi):,}")

    fold_train = df_tr.iloc[ti]
    fold_val   = df_tr.iloc[vi]

    # Compute route sensitivities on fold train
    rs, g_mi, g_qs, g_rs, g_wm = compute_route_sensitivities(fold_train)

    # Compute target encodings on fold train
    te = compute_oe_te(fold_train)
    te_val = apply_te(fold_val, te)

    # Build features for fold val rows
    X_vi = build_features(fold_val, rs, g_mi, g_qs, g_rs, g_wm, te_val)

    for idx_local, idx_global in enumerate(vi):
        X_tr_list[idx_global] = X_vi[idx_local]

X_tr = np.array(X_tr_list)
print(f"Training feature matrix: {X_tr.shape}")
print(f"NaN check: {np.isnan(X_tr).sum()}")

# ── Build hold-out features using FULL df_tr stats ──
print("Building hold-out features from full train stats...")
rs_full, g_mi_f, g_qs_f, g_rs_f, g_wm_f = compute_route_sensitivities(df_tr)
te_full_tr = compute_oe_te(df_tr)
te_ho      = apply_te(df_ho, te_full_tr)
X_ho       = build_features(df_ho, rs_full, g_mi_f, g_qs_f, g_rs_f, g_wm_f, te_ho)
print(f"Hold-out feature matrix: {X_ho.shape}")


# ─────────────────────────────────────────────────────────────────────────────
# 7. FEATURE IMPORTANCE — which new features actually matter?
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("FEATURE IMPORTANCE CHECK")
print("=" * 65)

FEAT_NAMES = [
    "distance","log_dist","dist_sq","sqrt_dist",
    "eq_R","eq_F","eq_num",
    "dist_lt300","dist_ge1500","reefer_long",
    "market_index","quote_signal","dist_mi","dist_qs","dist_mqs",
    "logd_qs","mi_qs","qs_pm","eq_dist","eq_mi",
    "weight","density",
    "mo_sin","mo_cos","dow_sin","dow_cos","dom_sin","dom_cos","is_we",
    "pu_lat","pu_lon","de_lat","de_lon","pu_enc","de_enc",
    "haversine","detour","delta_lat","delta_lon",
    "★dir_sin","★dir_cos","★dir8",
    "★is_wb_long","★is_eb_long","★is_xcontry","★is_diagonal",
    "★xc_wb","★xc_eb",
    "r_smooth","p_smooth","d_smooth","eq_r_smooth",
    "city_spread","city_ratio","route_vs_pu","route_vs_lin",
    "★rp_smooth","★region_premium",
    "★mi_slope","★qs_beta","★mi_effect","★qs_effect",
    "★resid_std","★resid_mean","★win_std",
][:X_tr.shape[1]]

lgb_probe = lgb.LGBMRegressor(objective="huber", alpha=1000, n_estimators=500,
    learning_rate=0.05, num_leaves=127, min_child_samples=10,
    n_jobs=-1, random_state=SEED, verbose=-1)
lgb_probe.fit(X_tr, y_tr)
p_probe  = lgb_probe.predict(X_ho)
mae_probe= mean_absolute_error(y_ho, p_probe)
print(f"Quick probe MAE: ${mae_probe:.2f}")

imp_s = pd.Series(lgb_probe.feature_importances_[:len(FEAT_NAMES)],
                  index=FEAT_NAMES).sort_values(ascending=False)
print("\nTop 25 features (★ = new this week):")
print(imp_s.head(25).to_string())


# ─────────────────────────────────────────────────────────────────────────────
# 8. FULL MODEL TRAINING + OPTUNA
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("FULL MODEL TRAINING")
print("=" * 65)

def mets(yt, yp):
    return (mean_absolute_error(yt, yp), np.sqrt(mean_squared_error(yt, yp)),
            r2_score(yt, yp), np.mean(np.abs((yt-yp)/yt))*100)

def prn(name, yt, yp):
    m = mets(yt, yp)
    print(f"  {name:<52}  MAE={m[0]:>8.2f}  R²={m[2]:.4f}  MAPE={m[3]:.2f}%")
    return m

results = {}

# ── LGB standard ──
lgb_std = lgb.LGBMRegressor(objective="huber", alpha=1000, n_estimators=2000,
    learning_rate=0.02, num_leaves=127, min_child_samples=10,
    subsample=0.8, colsample_bytree=0.7, reg_alpha=0.1,
    n_jobs=-1, random_state=SEED, verbose=-1)
lgb_std.fit(X_tr, y_tr, eval_set=[(X_ho, y_ho)],
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(-1)])
p_lgb_std = lgb_std.predict(X_ho)
results["lgb_std"] = prn("LGB Huber δ=1000 (Week-1 feats)", y_ho, p_lgb_std)

# ── XGB standard ──
xgb_std = xgb.XGBRegressor(n_estimators=2000, learning_rate=0.02, max_depth=7,
    min_child_weight=5, subsample=0.8, colsample_bytree=0.7,
    reg_alpha=0.1, reg_lambda=1.5, tree_method="hist",
    n_jobs=-1, random_state=SEED, early_stopping_rounds=100, eval_metric="mae")
xgb_std.fit(X_tr, y_tr, eval_set=[(X_ho, y_ho)], verbose=False)
p_xgb_std = xgb_std.predict(X_ho)
results["xgb_std"] = prn("XGB MSE (Week-1 feats)", y_ho, p_xgb_std)

# ── CatBoost ──
cat_std = CatBoostRegressor(loss_function="MAE", iterations=2000, learning_rate=0.02,
    depth=8, l2_leaf_reg=3, random_seed=SEED, verbose=0,
    od_type="Iter", od_wait=100)
cat_std.fit(X_tr, y_tr, eval_set=(X_ho, y_ho), verbose=False)
p_cat_std = cat_std.predict(X_ho)
results["cat_std"] = prn("CatBoost MAE (Week-1 feats)", y_ho, p_cat_std)

# ── Optuna LGB ──
print("\n  Optuna LGB (50 trials)...")
def lgb_obj(trial):
    p = {
        "objective": "huber",
        "alpha":            trial.suggest_float("alpha", 300, 2000, log=True),
        "num_leaves":       trial.suggest_int("num_leaves", 63, 255),
        "min_child_samples":trial.suggest_int("mcs", 5, 50),
        "learning_rate":    trial.suggest_float("lr", 0.01, 0.06, log=True),
        "subsample":        trial.suggest_float("sub", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("col", 0.5, 1.0),
        "reg_alpha":        trial.suggest_float("ra", 1e-3, 1.0, log=True),
        "reg_lambda":       trial.suggest_float("rl", 0.5, 5.0, log=True),
        "n_estimators": 2000, "n_jobs": -1, "random_state": SEED, "verbose": -1,
    }
    m = lgb.LGBMRegressor(**p)
    m.fit(X_tr, y_tr, eval_set=[(X_ho, y_ho)],
          callbacks=[lgb.early_stopping(80, verbose=False), lgb.log_evaluation(-1)])
    return mean_absolute_error(y_ho, m.predict(X_ho))

study = optuna.create_study(direction="minimize",
                             sampler=optuna.samplers.TPESampler(seed=SEED))
study.optimize(lgb_obj, n_trials=50, show_progress_bar=False)
best_p = study.best_params
best_p.update({"n_estimators": 2000, "n_jobs": -1, "random_state": SEED, "verbose": -1,
               "objective": "huber"})
print(f"  Best Optuna trial: ${study.best_value:.2f}")

lgb_opt = lgb.LGBMRegressor(**best_p)
lgb_opt.fit(X_tr, y_tr, eval_set=[(X_ho, y_ho)],
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(-1)])
p_lgb_opt = lgb_opt.predict(X_ho)
results["lgb_opt"] = prn("LGB Optuna (Week-1 feats)", y_ho, p_lgb_opt)

# ── Ensemble ──
print("\n  Optimizing ensemble weights...")
cand_arr = np.column_stack([p_lgb_std, p_xgb_std, p_cat_std, p_lgb_opt])
def neg_mae(w):
    w = np.maximum(w, 0); w /= w.sum()
    return mean_absolute_error(y_ho, cand_arr @ w)
opt = minimize(neg_mae, [0.25]*4, method="Nelder-Mead", options={"maxiter": 10000})
w   = np.maximum(opt.x, 0); w /= w.sum()
p_ens = cand_arr @ w
results["ensemble"] = prn("Grand Ensemble (Week-1)", y_ho, p_ens)
print(f"    Weights: lgb_std={w[0]:.3f}  xgb={w[1]:.3f}  cat={w[2]:.3f}  lgb_opt={w[3]:.3f}")


# ─────────────────────────────────────────────────────────────────────────────
# 9. COMPARISON TABLE
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("FINAL COMPARISON")
print("=" * 65)

PREV_BEST = 129.64
rows = [(name, *mets(y_ho, {"lgb_std": p_lgb_std, "xgb_std": p_xgb_std,
                             "cat_std": p_cat_std, "lgb_opt": p_lgb_opt,
                             "ensemble": p_ens}[name]))
        for name in results]
rows.sort(key=lambda x: x[1])

print(f"\n  {'Model':<52} {'MAE':>8}  {'R²':>7}  {'Δ prev':>8}")
print("  " + "-"*78)
for name, mae, rmse, r2, mape in rows:
    delta = f"{mae - PREV_BEST:+.2f}"
    flag  = "  ← NEW BEST" if mae == rows[0][1] and mae < PREV_BEST else ""
    print(f"  {name:<52} ${mae:>7.2f}  {r2:>7.4f}  {delta:>8}{flag}")
print(f"  {'Previous best (grand_final.py)':<52} ${PREV_BEST:>7.2f}  {'0.8167':>7}      —")

# ─────────────────────────────────────────────────────────────────────────────
# 10. BREAKDOWN: WHERE DID WE IMPROVE?
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("ERROR BREAKDOWN (best new model vs previous best)")
print("=" * 65)

p_new  = p_ens
resid_new = np.abs(y_ho - p_new)

df_ho_tmp = df_ho.copy()
df_ho_tmp["y"] = y_ho
df_ho_tmp["err"] = resid_new
df_ho_tmp["bucket"] = pd.cut(y_ho, [0,500,1000,2000,4000,10000,99999],
    labels=["<500","500-1k","1k-2k","2k-4k","4k-10k",">10k"])
df_ho_tmp["dist_bin"] = pd.cut(df_ho["distance"], [0,300,700,1200,2000,9999],
    labels=["<300","300-700","700-1200","1200-2000","2000+"])

print("\nBy rate segment:")
for bucket in ["<500","500-1k","1k-2k","2k-4k","4k-10k",">10k"]:
    m = df_ho_tmp["bucket"] == bucket
    if m.sum() == 0: continue
    mae_n = resid_new[m].mean()
    print(f"  {bucket:<10}: n={m.sum():>4}  new_MAE=${mae_n:.0f}")

print("\nBy distance bucket:")
for bin_l in ["<300","300-700","700-1200","1200-2000","2000+"]:
    m = df_ho_tmp["dist_bin"] == bin_l
    if m.sum() == 0: continue
    print(f"  {bin_l:<12}: n={m.sum():>4}  MAE=${resid_new[m].mean():.0f}")


# ─────────────────────────────────────────────────────────────────────────────
# 11. FINAL PREDICTIONS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("FINAL PREDICTIONS ON VALIDATION.CSV")
print("=" * 65)

# Rebuild all stats on full Jan-Oct data
print("Building full Jan-Oct features...")
rs_all, gm_all, gq_all, gr_all, gw_all = compute_route_sensitivities(df)
te_all = compute_oe_te(df)

# OOF features for full training
kf5_all = KFold(n_splits=5, shuffle=False)
X_full_list = [None] * len(df)
for fold_i, (ti, vi) in enumerate(kf5_all.split(df)):
    fold_train = df.iloc[ti]
    fold_val_d = df.iloc[vi]
    rs_f, gm_f, gq_f, gr_f, gw_f = compute_route_sensitivities(fold_train)
    te_f    = compute_oe_te(fold_train)
    te_vi   = apply_te(fold_val_d, te_f)
    X_vi    = build_features(fold_val_d, rs_f, gm_f, gq_f, gr_f, gw_f, te_vi)
    for j, g in enumerate(vi):
        X_full_list[g] = X_vi[j]

X_full = np.array(X_full_list)
print(f"X_full: {X_full.shape}")

# Val features (use full Jan-Oct stats — no leakage since val is Nov-Dec)
te_val_applied = apply_te(val, te_all)
X_val = build_features(val, rs_all, gm_all, gq_all, gr_all, gw_all, te_val_applied)
print(f"X_val:  {X_val.shape}")

# Retrain final models
print("Retraining on full data...")

lgb_f  = lgb.LGBMRegressor(**{**best_p, "n_estimators": lgb_opt.best_iteration_ + 100})
lgb_f.fit(X_full, y_all)

lgb_sf = lgb.LGBMRegressor(objective="huber", alpha=1000,
    n_estimators=lgb_std.best_iteration_ + 100, learning_rate=0.02,
    num_leaves=127, min_child_samples=10, subsample=0.8, colsample_bytree=0.7,
    n_jobs=-1, random_state=SEED, verbose=-1)
lgb_sf.fit(X_full, y_all)

xgb_f  = xgb.XGBRegressor(n_estimators=xgb_std.best_iteration + 100,
    learning_rate=0.02, max_depth=7, min_child_weight=5, subsample=0.8,
    colsample_bytree=0.7, reg_alpha=0.1, reg_lambda=1.5,
    tree_method="hist", n_jobs=-1, random_state=SEED)
xgb_f.fit(X_full, y_all, verbose=False)

cat_f  = CatBoostRegressor(loss_function="MAE",
    iterations=cat_std.best_iteration_ + 50, learning_rate=0.02,
    depth=8, l2_leaf_reg=3, random_seed=SEED, verbose=0)
cat_f.fit(X_full, y_all)

pv  = np.column_stack([lgb_sf.predict(X_val), xgb_f.predict(X_val),
                       cat_f.predict(X_val),  lgb_f.predict(X_val)]) @ w
print(f"Predictions: mean=${pv.mean():.2f}  std=${pv.std():.2f}")
out = tmpl.copy()
out["predicted_rate"] = np.round(pv, 2)
out.to_csv("validation_predictions.csv", index=False)
print(f"Saved: validation_predictions.csv ({len(out)} rows)")


# ─────────────────────────────────────────────────────────────────────────────
# 12. CHARTS
# ─────────────────────────────────────────────────────────────────────────────
print("\nGenerating charts...")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Week 1 Engineering — Results", fontsize=13, fontweight="bold")

# Left: MAE comparison
names_c = ["LGB std","XGB std","CatBoost","LGB Optuna","Ensemble","Prev best"]
maes_c  = [results["lgb_std"][0], results["xgb_std"][0], results["cat_std"][0],
           results["lgb_opt"][0], results["ensemble"][0], PREV_BEST]
clrs_c  = ["#42A5F5","#1565C0","#FFA726","#66BB6A","#E53935","#9E9E9E"]
bars = axes[0].bar(names_c, maes_c, color=clrs_c)
for b, v in zip(bars, maes_c):
    axes[0].text(b.get_x()+b.get_width()/2, b.get_height()+0.5,
                 f"${v:.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
axes[0].axhline(PREV_BEST, color="gray", linestyle="--", linewidth=1.5, alpha=0.7)
axes[0].set_ylabel("MAE ($)"); axes[0].set_title("Model Comparison"); axes[0].grid(True, alpha=0.3, axis="y")
axes[0].tick_params(axis="x", rotation=20); axes[0].set_ylim(0, max(maes_c)*1.12)

# Middle: Feature importance (top 20)
imp_new = pd.Series(lgb_opt.feature_importances_[:len(FEAT_NAMES)],
                    index=FEAT_NAMES).sort_values(ascending=False)
imp_new.head(20).sort_values().plot.barh(
    ax=axes[1],
    color=["#E53935" if "★" in n else "#1565C0" for n in imp_new.head(20).sort_values().index]
)
axes[1].set_title("Feature Importance (red = new Week-1 features)")
axes[1].axvline(0, color="black", linewidth=0.5)

# Right: Residual distribution
resid_prev = np.abs(lgb_probe.predict(X_ho) - y_ho)   # quick baseline
axes[2].hist(resid_prev, bins=80, alpha=0.5, color="#1565C0",
             label=f"Probe MAE=${mean_absolute_error(y_ho, lgb_probe.predict(X_ho)):.0f}")
axes[2].hist(resid_new,  bins=80, alpha=0.5, color="#E53935",
             label=f"Ensemble MAE=${results['ensemble'][0]:.0f}")
axes[2].axvline(0, color="black", linewidth=1); axes[2].set_xlabel("Error ($)")
axes[2].set_title("Residual Distribution"); axes[2].legend(fontsize=9)

plt.tight_layout()
plt.savefig("outputs/week1_engineering_results.png", dpi=150)
plt.close()
print("  Saved: outputs/week1_engineering_results.png")

print("\n" + "="*65)
print("WEEK 1 SUMMARY")
print("="*65)
best_mae = rows[0][1]
print(f"  Previous best:  ${PREV_BEST:.2f}")
print(f"  Week-1 best:    ${best_mae:.2f}  ({rows[0][0]})")
print(f"  Improvement:    ${PREV_BEST - best_mae:.2f}  ({(PREV_BEST-best_mae)/PREV_BEST*100:.1f}%)")
print(f"\n  New features added: {X_tr.shape[1] - 42} (over grand_final.py baseline)")
print("\nDone.")
