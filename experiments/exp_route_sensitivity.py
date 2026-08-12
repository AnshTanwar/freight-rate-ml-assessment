# =============================================================================
# EXPERIMENT A: Per-Route Market Sensitivity (OOF, Bayesian-smoothed)
#
# Key insight: Each route responds differently to market_index.
# Cincinnati→Phoenix: r=+0.68 (rates rise strongly with market)
# Baton Rouge→OKC:    r=−0.32 (counter-cyclical)
#
# We compute for each route:
#   mi_slope = OLS slope of (rate_residual ~ market_index)
#   qs_beta  = OLS slope of (rate_residual ~ quote_signal)
# Both Bayesian-smoothed and computed OOF to avoid leakage.
# =============================================================================

import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from scipy.optimize import minimize
import lightgbm as lgb
from catboost import CatBoostRegressor, Pool

Path("outputs").mkdir(exist_ok=True)
SEED = 42; np.random.seed(SEED)
TABPFN_TOKEN = "tabpfn_sk_bnf2GwUEDcO5PnEm9Za1y9y0lYryUlx_8VP2tehACok"

# ── Data ──
df  = pd.read_csv("train-test.csv")
val = pd.read_csv("validation.csv")
tmpl= pd.read_csv("validation-predictions-template.csv")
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

eq_map = {"Dry Van": 0, "Reefer": 1, "Flatbed": 2}

# ── Stage-1 linear baseline ──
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
        p[m] = c[0] * d.loc[m, "distance"].values + c[1]
    return p

df_tr["s1"]    = s1_pred(df_tr)
df_tr["resid"] = y_tr - df_tr["s1"].values

# ── Compute per-route sensitivity with proper OOF ──
def sigmoid_blend(n, k=15, f=8):
    return 1 / (1 + np.exp(-(n - k) / f))

def compute_sensitivity_features(df_fit, df_apply):
    """
    Compute Bayesian-smoothed per-route sensitivity features.
    df_fit: data to compute stats from (train fold)
    df_apply: data to apply features to (val fold)
    """
    # Stage-1 residuals on fit data
    s1 = s1_pred(df_fit)
    resid_fit = df_fit["posted_rate"].values - s1

    route_key = (df_fit["pickup"] + "→" + df_fit["delivery"]).values
    mi_fit    = df_fit["market_index"].values
    qs_fit    = df_fit["quote_signal"].values

    # Global slopes (shrinkage center)
    mi_var = np.var(mi_fit) + 1e-9
    qs_var = np.var(qs_fit) + 1e-9
    G_mi_slope = np.cov(mi_fit, resid_fit)[0, 1] / mi_var
    G_qs_beta  = np.cov(qs_fit, resid_fit)[0, 1] / qs_var
    G_mean     = resid_fit.mean()
    G_std      = resid_fit.std()

    # Per-route computation
    route_stats = {}
    unique_routes = np.unique(route_key)
    for route in unique_routes:
        mask = route_key == route
        n    = mask.sum()
        r_mi = mi_fit[mask]; r_qs = qs_fit[mask]; r_res = resid_fit[mask]

        # OLS slopes
        if n >= 5 and np.std(r_mi) > 0.005:
            raw_mi = np.cov(r_mi, r_res)[0, 1] / (np.var(r_mi) + 1e-9)
        else:
            raw_mi = G_mi_slope

        if n >= 5 and np.std(r_qs) > 0.01:
            raw_qs = np.cov(r_qs, r_res)[0, 1] / (np.var(r_qs) + 1e-9)
        else:
            raw_qs = G_qs_beta

        # Bayesian shrinkage toward global
        lam = sigmoid_blend(n)
        route_stats[route] = {
            "mi_slope":   lam * raw_mi  + (1 - lam) * G_mi_slope,
            "qs_beta":    lam * raw_qs  + (1 - lam) * G_qs_beta,
            "resid_mean": lam * r_res.mean() + (1 - lam) * G_mean,
            "resid_std":  lam * r_res.std()  + (1 - lam) * G_std if n > 1 else G_std,
            "n": n,
        }

    # Apply to df_apply
    apply_rk = (df_apply["pickup"] + "→" + df_apply["delivery"]).values
    apply_mi = df_apply["market_index"].values if "market_index" in df_apply.columns else np.ones(len(df_apply))
    apply_qs = df_apply["quote_signal"].values if "quote_signal" in df_apply.columns else np.full(len(df_apply), 2.06)

    mi_mean_train = mi_fit.mean()
    qs_mean_train = qs_fit.mean()

    mi_slopes    = np.array([route_stats.get(r, {"mi_slope": G_mi_slope})["mi_slope"] for r in apply_rk])
    qs_betas     = np.array([route_stats.get(r, {"qs_beta":  G_qs_beta })["qs_beta"]  for r in apply_rk])
    resid_means  = np.array([route_stats.get(r, {"resid_mean": G_mean  })["resid_mean"] for r in apply_rk])
    resid_stds   = np.array([route_stats.get(r, {"resid_std": G_std   })["resid_std"]  for r in apply_rk])
    route_counts = np.array([route_stats.get(r, {"n": 0})["n"] for r in apply_rk])

    # Key derived features:
    mi_effect = mi_slopes * (apply_mi - mi_mean_train)   # expected rate deviation TODAY
    qs_effect = qs_betas  * (apply_qs - qs_mean_train)

    return {
        "mi_slope":    mi_slopes,
        "qs_beta":     qs_betas,
        "mi_effect":   mi_effect,        # ← THE KEY NEW FEATURE
        "qs_effect":   qs_effect,        # ← THE KEY NEW FEATURE
        "resid_mean":  resid_means,      # systematic route bias
        "resid_std":   resid_stds,       # route volatility
        "route_count": route_counts,
    }

# ── Build OOF sensitivity features on training data ──
print("Computing 5-fold OOF route sensitivity features...")
kf5 = KFold(n_splits=5, shuffle=False)
oof_sens = {k: np.zeros(len(df_tr)) for k in
            ["mi_slope","qs_beta","mi_effect","qs_effect","resid_mean","resid_std","route_count"]}

for _, (ti, vi) in enumerate(kf5.split(df_tr)):
    sens = compute_sensitivity_features(df_tr.iloc[ti], df_tr.iloc[vi])
    for k in oof_sens: oof_sens[k][vi] = sens[k]

# Hold-out: use full df_tr to compute
sens_ho  = compute_sensitivity_features(df_tr, df_ho)
sens_val = compute_sensitivity_features(df, val)

print(f"mi_slope range: {oof_sens['mi_slope'].min():.2f} – {oof_sens['mi_slope'].max():.2f}")
print(f"mi_effect range: {oof_sens['mi_effect'].min():.2f} – {oof_sens['mi_effect'].max():.2f}")

# ── Verify feature quality: corr with residual ──
from scipy.stats import pearsonr
for k in ["mi_effect","qs_effect","resid_mean","resid_std"]:
    r, _ = pearsonr(oof_sens[k], df_tr["resid"].values)
    print(f"corr({k}, resid): {r:.4f}")

# ── Feature builder ──
from sklearn.preprocessing import LabelEncoder
all_cities = pd.concat([df["pickup"], df["delivery"]]).unique()
city_le    = LabelEncoder().fit(all_cities)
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
    "Reno":"W","Fresno":"W","Bakersfield":"W","Los Angeles":"W","San Francisco":"W",
}

def sigmoid_smooth_te(df_fit, df_apply, k=20, f=10):
    G    = df_fit["posted_rate"].mean()
    rk   = df_fit["pickup"] + "→" + df_fit["delivery"]
    rc   = rk.value_counts().to_dict()
    rs   = df_fit.groupby(rk)["posted_rate"].sum().to_dict()
    rm   = {r: sigmoid_blend(rc[r], k, f) * (rs[r]/rc[r]) + (1-sigmoid_blend(rc[r], k, f)) * G for r in rc}
    pu_c = df_fit["pickup"].value_counts().to_dict()
    pu_s = df_fit.groupby("pickup")["posted_rate"].sum().to_dict()
    pu   = {c: sigmoid_blend(pu_c[c], k, f) * (pu_s[c]/pu_c[c]) + (1-sigmoid_blend(pu_c[c], k, f)) * G for c in pu_c}
    de_c = df_fit["delivery"].value_counts().to_dict()
    de_s = df_fit.groupby("delivery")["posted_rate"].sum().to_dict()
    de   = {c: sigmoid_blend(de_c[c], k, f) * (de_s[c]/de_c[c]) + (1-sigmoid_blend(de_c[c], k, f)) * G for c in de_c}
    rk_a = df_apply["pickup"] + "→" + df_apply["delivery"]
    erk_a= df_apply["equipment"] + "→" + rk_a
    erk_c= (df_fit["equipment"]+"→"+rk).value_counts().to_dict()
    erk_s= df_fit.groupby(df_fit["equipment"]+"→"+rk)["posted_rate"].sum().to_dict()
    eq_r = {r: sigmoid_blend(erk_c[r], k, f)*(erk_s[r]/erk_c[r])+(1-sigmoid_blend(erk_c[r], k, f))*G for r in erk_c}
    return {
        "r_sm": rk_a.map(rm).fillna(G).values,
        "p_sm": df_apply["pickup"].map(pu).fillna(G).values,
        "d_sm": df_apply["delivery"].map(de).fillna(G).values,
        "e_sm": erk_a.map(eq_r).fillna(G).values,
        "G": G,
    }

# OOF TE
oof_te = {k: np.zeros(len(df_tr)) for k in ["r_sm","p_sm","d_sm","e_sm"]}
G_tr   = y_tr.mean()
for _, (ti, vi) in enumerate(kf5.split(df_tr)):
    te = sigmoid_smooth_te(df_tr.iloc[ti], df_tr.iloc[vi])
    for k in ["r_sm","p_sm","d_sm","e_sm"]: oof_te[k][vi] = te[k]

te_ho  = sigmoid_smooth_te(df_tr, df_ho)
te_all = sigmoid_smooth_te(df, val)

def build_X(d, te_dict, sens_dict, s1_predictions=None):
    dist = d["distance"].values
    mi   = d["market_index"].values if "market_index" in d.columns else np.ones(len(d))
    qs   = d["quote_signal"].values if "quote_signal" in d.columns else np.full(len(d), 2.06)
    wt   = d["weight"].fillna(30000).values
    eq_n = d["equipment"].map(eq_map).fillna(0).values
    mo   = d["date"].dt.month.values; dow = d["date"].dt.dayofweek.values
    dom  = d["date"].dt.day.values;   doy = d["date"].dt.dayofyear.values

    pu_lat=d["pickup_lat"].values; pu_lon=d["pickup_lon"].values
    de_lat=d["delivery_lat"].values; de_lon=d["delivery_lon"].values
    delta_lat=de_lat-pu_lat; delta_lon=de_lon-pu_lon

    r1=np.radians(pu_lat); r2=np.radians(de_lat)
    l1=np.radians(pu_lon); l2=np.radians(de_lon)
    a=np.sin((r2-r1)/2)**2+np.cos(r1)*np.cos(r2)*np.sin((l2-l1)/2)**2
    hav=2*3958.8*np.arcsin(np.sqrt(np.clip(a,0,1)))
    angle=np.arctan2(delta_lon,delta_lat)

    r_sm=te_dict["r_sm"]; p_sm=te_dict["p_sm"]; d_sm=te_dict["d_sm"]; e_sm=te_dict["e_sm"]

    all_pairs=[f"{p}→{q}" for p in ["NE","SE","MW","SC","SW","W","OTHER"]
                           for q in ["NE","SE","MW","SC","SW","W","OTHER"]]
    pair_map={p:i for i,p in enumerate(all_pairs)}
    reg_pair=(d["pickup"].map(REGION).fillna("OTHER")+"→"+d["delivery"].map(REGION).fillna("OTHER")).map(pair_map).fillna(0).values

    pu_enc=city_le.transform(d["pickup"].where(d["pickup"].isin(city_le.classes_), city_le.classes_[0]))
    de_enc=city_le.transform(d["delivery"].where(d["delivery"].isin(city_le.classes_), city_le.classes_[0]))

    # Stage-1 features
    if s1_predictions is not None:
        s1p = s1_predictions
    else:
        s1p = s1_pred(d)

    eq_slope_delta = np.array([eq_factors[e][0] for e in d["equipment"].fillna("Dry Van")])
    eq_slope_delta -= eq_factors["Dry Van"][0]
    eq_premium_cont = eq_slope_delta * dist

    return np.nan_to_num(np.column_stack([
        dist, np.log1p(dist), dist**2,
        (eq_n==1).astype(float), (eq_n==2).astype(float), eq_n,
        eq_premium_cont,
        (dist<300).astype(float), (dist>=1500).astype(float),
        (eq_n==1).astype(float)*(dist>=1500).astype(float),
        mi, qs, dist*mi, dist*qs, dist*mi*qs,
        np.log1p(dist)*qs, mi*qs, qs/np.maximum(dist,1),
        eq_n*dist, eq_n*mi,
        wt, wt/np.maximum(dist,1),
        np.sin(2*np.pi*mo/12), np.cos(2*np.pi*mo/12),
        np.sin(2*np.pi*dow/7), np.cos(2*np.pi*dow/7),
        np.sin(2*np.pi*dom/31), np.cos(2*np.pi*dom/31),
        (dow>=5).astype(float),
        (dom>=28).astype(float), (dom<=3).astype(float),
        (doy-182)/100.0,
        pu_lat, pu_lon, de_lat, de_lon, delta_lat, delta_lon,
        pu_enc.astype(float), de_enc.astype(float),
        hav, dist/np.maximum(hav,1),
        np.sin(angle), np.cos(angle),
        (delta_lon<-10).astype(float)*(dist>1500).astype(float),
        (delta_lon>+10).astype(float)*(dist>1500).astype(float),
        reg_pair.astype(float),
        r_sm, p_sm, d_sm, e_sm,
        p_sm-d_sm, p_sm/np.maximum(d_sm,1), r_sm-p_sm,
        r_sm-(268+1.85*dist),
        # Stage-1
        s1p, (r_sm-s1p)/np.maximum(s1p,1),
        # ★ NEW: Per-route sensitivity features ★
        sens_dict["mi_slope"],
        sens_dict["qs_beta"],
        sens_dict["mi_effect"],     # route_mi_slope × (today_mi − mean_mi)
        sens_dict["qs_effect"],     # route_qs_beta  × (today_qs − mean_qs)
        sens_dict["resid_mean"],    # systematic route bias
        sens_dict["resid_std"],     # route volatility
        sens_dict["route_count"],
    ]).astype(np.float32))

print("\nBuilding feature matrices...")
s1_tr = s1_pred(df_tr); s1_ho = s1_pred(df_ho); s1_val = s1_pred(val)
X_tr = build_X(df_tr, {k: oof_te[k] for k in ["r_sm","p_sm","d_sm","e_sm"]}, oof_sens, s1_tr)
X_ho = build_X(df_ho, te_ho, sens_ho, s1_ho)
print(f"Feature count: {X_tr.shape[1]}")

# ── Models ──
print("\n=== MODELS WITH ROUTE SENSITIVITY FEATURES ===")

def mets(yt, yp):
    return (mean_absolute_error(yt,yp), np.sqrt(np.mean((yt-yp)**2)),
            r2_score(yt,yp), np.mean(np.abs((yt-yp)/yt))*100)

def prn(name, yt, yp):
    m=mets(yt,yp)
    print(f"  {name:<52}  MAE={m[0]:>7.2f}  R²={m[2]:.4f}  MAPE={m[3]:.2f}%")
    return m

results = {}
PREV_BEST = 112.31

# Two-stage: residual CatBoost with sensitivity features
resid_tr = y_tr - s1_tr
resid_ho = y_ho - s1_ho

def add_cats(X_arr, d):
    df_out = pd.DataFrame(X_arr, columns=[f"f{i}" for i in range(X_arr.shape[1])])
    df_out["pickup"]=d["pickup"].values; df_out["delivery"]=d["delivery"].values
    df_out["equipment_cat"]=d["equipment"].values
    pu_r=d["pickup"].map(REGION).fillna("OTHER"); de_r=d["delivery"].map(REGION).fillna("OTHER")
    df_out["region_pair"]=(pu_r+"→"+de_r).values
    df_out["pu_eq"]=(d["pickup"]+"+"+d["equipment"]).values
    df_out["de_eq"]=(d["delivery"]+"+"+d["equipment"]).values
    df_out["lane"]=(d["pickup"]+"→"+d["delivery"]).values
    return df_out

CAT_COLS=["pickup","delivery","equipment_cat","region_pair","pu_eq","de_eq","lane"]

df_tr_cat = add_cats(X_tr, df_tr); df_ho_cat = add_cats(X_ho, df_ho)
cat_idx   = [df_tr_cat.columns.get_loc(c) for c in CAT_COLS]

train_resid_pool = Pool(df_tr_cat, resid_tr, cat_features=cat_idx)
ho_resid_pool    = Pool(df_ho_cat, resid_ho, cat_features=cat_idx)

cat_resid = CatBoostRegressor(loss_function="RMSE", iterations=5000,
    learning_rate=0.02, depth=9, l2_leaf_reg=3, bagging_temperature=1.0,
    border_count=254, random_seed=SEED, verbose=0, od_type="Iter", od_wait=150)
cat_resid.fit(train_resid_pool, eval_set=ho_resid_pool)
p_ts = s1_ho + cat_resid.predict(ho_resid_pool)
results["two_stage_sens"] = prn("Two-stage + route sensitivity", y_ho, p_ts)

# LGB on same features
lgb_m = lgb.LGBMRegressor(objective="huber", alpha=1000, n_estimators=2000,
    learning_rate=0.02, num_leaves=127, min_child_samples=10,
    subsample=0.8, colsample_bytree=0.7, reg_alpha=0.1,
    n_jobs=-1, random_state=SEED, verbose=-1)
lgb_m.fit(X_tr, y_tr, eval_set=[(X_ho, y_ho)],
    callbacks=[lgb.early_stopping(100,verbose=False),lgb.log_evaluation(-1)])
p_lgb = lgb_m.predict(X_ho)
results["lgb_sens"] = prn("LGB + route sensitivity", y_ho, p_lgb)

# Also measure pure sensitivity feature contribution
# LGB without sensitivity features (baseline)
n_sens = 7   # number of sensitivity features at end
X_tr_no_sens = X_tr[:, :-n_sens]; X_ho_no_sens = X_ho[:, :-n_sens]
lgb_no = lgb.LGBMRegressor(objective="huber", alpha=1000, n_estimators=2000,
    learning_rate=0.02, num_leaves=127, min_child_samples=10,
    n_jobs=-1, random_state=SEED, verbose=-1)
lgb_no.fit(X_tr_no_sens, y_tr, eval_set=[(X_ho_no_sens, y_ho)],
    callbacks=[lgb.early_stopping(100,verbose=False),lgb.log_evaluation(-1)])
p_lgb_no = lgb_no.predict(X_ho_no_sens)
results["lgb_no_sens"] = prn("LGB without sensitivity (ablation)", y_ho, p_lgb_no)

# Sensitivity feature gain
print(f"\n  Route sensitivity gain: ${mean_absolute_error(y_ho,p_lgb_no)-mean_absolute_error(y_ho,p_lgb):.2f} MAE")

# Ensemble
cand_arr = np.column_stack([p_ts, p_lgb])
def neg_mae(w):
    w=np.maximum(w,0); w/=w.sum()
    return mean_absolute_error(y_ho, cand_arr@w)
opt = minimize(neg_mae, [0.5,0.5], method="Nelder-Mead", options={"maxiter":5000})
w   = np.maximum(opt.x,0); w/=w.sum()
p_ens = cand_arr @ w
results["ensemble"] = prn(f"Ensemble (twostage w={w[0]:.3f}, lgb w={w[1]:.3f})", y_ho, p_ens)

print(f"\n  Previous best: ${PREV_BEST:.2f}")
print(f"  Best new:      ${min(v[0] for v in results.values()):.2f}")
print(f"  Improvement:   ${PREV_BEST - min(v[0] for v in results.values()):.2f}")

# Save predictions
print("\nRebuilding on full data + saving...")
kf5_all=KFold(n_splits=5,shuffle=False)
oof_te_all={k:np.zeros(len(df)) for k in ["r_sm","p_sm","d_sm","e_sm"]}
oof_sens_all={k:np.zeros(len(df)) for k in oof_sens}
for _,(ti,vi) in enumerate(kf5_all.split(df)):
    te_f=sigmoid_smooth_te(df.iloc[ti],df.iloc[vi])
    s_f =compute_sensitivity_features(df.iloc[ti],df.iloc[vi])
    for k in ["r_sm","p_sm","d_sm","e_sm"]: oof_te_all[k][vi]=te_f[k]
    for k in oof_sens: oof_sens_all[k][vi]=s_f[k]

X_full=build_X(df,{k:oof_te_all[k] for k in ["r_sm","p_sm","d_sm","e_sm"]},oof_sens_all,s1_pred(df))
X_val =build_X(val,te_all,sens_val,s1_val)
df_full_cat=add_cats(X_full,df); df_val_cat=add_cats(X_val,val)
full_pool=Pool(df_full_cat,y_all-s1_pred(df),cat_features=cat_idx)
val_pool =Pool(df_val_cat,cat_features=cat_idx)
cat_f=CatBoostRegressor(loss_function="RMSE",iterations=cat_resid.best_iteration_+100,
    learning_rate=0.02,depth=9,l2_leaf_reg=3,bagging_temperature=1.0,
    border_count=254,random_seed=SEED,verbose=0)
cat_f.fit(full_pool)
pv_ts=s1_val+cat_f.predict(val_pool)
lgb_f=lgb.LGBMRegressor(objective="huber",alpha=1000,n_estimators=lgb_m.best_iteration_+100,
    learning_rate=0.02,num_leaves=127,min_child_samples=10,subsample=0.8,
    colsample_bytree=0.7,reg_alpha=0.1,n_jobs=-1,random_state=SEED,verbose=-1)
lgb_f.fit(X_full,y_all)
pv_lgb=lgb_f.predict(X_val)
pv_final=np.column_stack([pv_ts,pv_lgb])@w
np.save("/tmp/sens_ho_preds.npy", p_ens)
np.save("/tmp/sens_val_preds.npy", pv_final)
import json
with open("/tmp/sens_results.json","w") as f:
    json.dump({k: v[0] for k,v in results.items()}, f)
print(f"Saved predictions. Best ensemble MAE=${results['ensemble'][0]:.2f}")
print("Done — exp_route_sensitivity.py")
