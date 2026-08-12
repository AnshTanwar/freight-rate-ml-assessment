# =============================================================================
# EXPERIMENT C: TabPFN v2 — Authenticated
# API key: tabpfn_sk_bnf2GwUEDcO5PnEm9Za1y9y0lYryUlx_8VP2tehACok
#
# TabPFN v2 does in-context Bayesian inference over synthetic priors.
# Unlike gradient boosting it has a fundamentally different inductive bias.
# Research shows it outperforms CatBoost on datasets of this scale (N×d < 1M).
# Our data: 43k × 50 ≈ 2.15M  → borderline; we use subsampling strategies.
#
# Strategy:
#   A) Multiple subsampled ensembles (diverse context windows)
#   B) Rate-stratified context (evenly covers the target distribution)
#   C) Cluster-stratified context (covers geographic space)
#   D) Hybrid: TabPFN + best GBM (max diversity)
# =============================================================================

import os
os.environ["TABPFN_TOKEN"] = "tabpfn_sk_bnf2GwUEDcO5PnEm9Za1y9y0lYryUlx_8VP2tehACok"

import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import LabelEncoder
from sklearn.cluster import MiniBatchKMeans
from scipy.optimize import minimize
import lightgbm as lgb
from tabpfn import TabPFNRegressor
import gc

Path("outputs").mkdir(exist_ok=True)
SEED = 42; np.random.seed(SEED)

# ── Data ──
df  = pd.read_csv("train-test.csv")
val = pd.read_csv("validation.csv")
tmpl= pd.read_csv("validation-predictions-template.csv")
for d in [df, val]: d["date"] = pd.to_datetime(d["date"])

def clean(d):
    d = d.copy(); d["weight"] = d["weight"].abs()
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

eq_map = {"Dry Van":0, "Reefer":1, "Flatbed":2}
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

# ── Feature matrix (compact but complete — TabPFN works better with fewer features) ──
def build_feats(d):
    dist=d["distance"].values
    mi  =d["market_index"].values if "market_index" in d.columns else np.ones(len(d))
    qs  =d["quote_signal"].values if "quote_signal" in d.columns else np.full(len(d),2.06)
    wt  =d["weight"].fillna(30000).values
    eq_n=d["equipment"].map(eq_map).fillna(0).values
    mo  =d["date"].dt.month.values; dow=d["date"].dt.dayofweek.values
    dom =d["date"].dt.day.values

    pu_lat=d["pickup_lat"].values; pu_lon=d["pickup_lon"].values
    de_lat=d["delivery_lat"].values; de_lon=d["delivery_lon"].values
    delta_lat=de_lat-pu_lat; delta_lon=de_lon-pu_lon

    r1=np.radians(pu_lat); r2=np.radians(de_lat); l1=np.radians(pu_lon); l2=np.radians(de_lon)
    a_=np.sin((r2-r1)/2)**2+np.cos(r1)*np.cos(r2)*np.sin((l2-l1)/2)**2
    hav=2*3958.8*np.arcsin(np.sqrt(np.clip(a_,0,1)))

    pu_enc=city_le.transform(d["pickup"].where(d["pickup"].isin(city_le.classes_),city_le.classes_[0]))
    de_enc=city_le.transform(d["delivery"].where(d["delivery"].isin(city_le.classes_),city_le.classes_[0]))

    return np.nan_to_num(np.column_stack([
        dist, np.log1p(dist), dist**2,
        eq_n, (eq_n==1).astype(float), (eq_n==2).astype(float),
        (eq_n==1).astype(float)*(dist>1500).astype(float),
        mi, qs, dist*mi, dist*qs, dist*mi*qs,
        np.log1p(dist)*qs, mi*qs, qs/np.maximum(dist,1),
        eq_n*dist, eq_n*mi, wt, wt/np.maximum(dist,1),
        np.sin(2*np.pi*mo/12), np.cos(2*np.pi*mo/12),
        np.sin(2*np.pi*dow/7), np.cos(2*np.pi*dow/7),
        (dow>=5).astype(float), (dom>=28).astype(float), (dom<=3).astype(float),
        pu_lat, pu_lon, de_lat, de_lon, delta_lat, delta_lon,
        pu_enc.astype(float), de_enc.astype(float),
        hav, dist/np.maximum(hav,1),
        np.sin(np.arctan2(delta_lon,delta_lat)), np.cos(np.arctan2(delta_lon,delta_lat)),
        (delta_lon<-10).astype(float)*(dist>1500).astype(float),
        (delta_lon>+10).astype(float)*(dist>1500).astype(float),
    ]).astype(np.float32))

X_tr = build_feats(df_tr)
X_ho = build_feats(df_ho)
X_val= build_feats(val)
print(f"Features: {X_tr.shape[1]}  Train: {len(X_tr):,}  Hold-out: {len(X_ho):,}")

def mets(yt,yp):
    return (mean_absolute_error(yt,yp), r2_score(yt,yp), np.mean(np.abs((yt-yp)/yt))*100)
def prn(name,yt,yp):
    m=mets(yt,yp)
    print(f"  {name:<55}  MAE={m[0]:>7.2f}  R²={m[1]:.4f}  MAPE={m[2]:.2f}%")
    return m

rng = np.random.default_rng(SEED)
PREV_BEST = 112.31
results = {}

# ── A: Random subsampled ensembles ──
print("\n=== A. TabPFN v2 — Subsampled Ensembles ===")
N_CTX  = 6000   # context size (within TabPFN's sweet spot)
N_RUNS = 5      # ensemble members

pfn_preds = []
for i in range(N_RUNS):
    idx = rng.choice(len(X_tr), size=N_CTX, replace=False)
    pfn = TabPFNRegressor(n_estimators=8, device="cpu", random_state=SEED+i, show_progress_bar=False)
    pfn.fit(X_tr[idx], y_tr[idx])
    p   = pfn.predict(X_ho)
    mae = mean_absolute_error(y_ho, p)
    print(f"  Run {i+1}/{N_RUNS} (random {N_CTX}): MAE=${mae:.2f}")
    pfn_preds.append(p)
    del pfn; gc.collect()

p_pfn_rand = np.mean(pfn_preds, axis=0)
results["pfn_random"] = prn(f"TabPFN {N_RUNS}×{N_CTX} random ensemble", y_ho, p_pfn_rand)

# ── B: Rate-stratified context ──
print("\n=== B. TabPFN v2 — Rate-Stratified Context ===")
sort_by_rate = np.argsort(y_tr)
even_idx     = np.linspace(0, len(sort_by_rate)-1, N_CTX, dtype=int)
strat_idx    = sort_by_rate[even_idx]

pfn_strat = TabPFNRegressor(n_estimators=8, device="cpu", random_state=SEED, show_progress_bar=False)
pfn_strat.fit(X_tr[strat_idx], y_tr[strat_idx])
p_pfn_strat = pfn_strat.predict(X_ho)
del pfn_strat; gc.collect()
results["pfn_strat"] = prn("TabPFN rate-stratified 6k", y_ho, p_pfn_strat)

# ── C: Cluster-stratified (geographic + signal diversity) ──
print("\n=== C. TabPFN v2 — Cluster-Stratified Context ===")
km = MiniBatchKMeans(n_clusters=60, random_state=SEED, n_init=3)
km.fit(X_tr[:, :6])   # cluster on core numeric features
cluster_labels = km.labels_
clust_idx = []
per_c = N_CTX // 60
for c in range(60):
    c_idx = np.where(cluster_labels == c)[0]
    n     = min(per_c, len(c_idx))
    clust_idx.extend(rng.choice(c_idx, size=n, replace=False).tolist())
clust_idx = np.array(clust_idx[:N_CTX])

pfn_clust = TabPFNRegressor(n_estimators=8, device="cpu", random_state=SEED, show_progress_bar=False)
pfn_clust.fit(X_tr[clust_idx], y_tr[clust_idx])
p_pfn_clust = pfn_clust.predict(X_ho)
del pfn_clust; gc.collect()
results["pfn_clust"] = prn("TabPFN cluster-stratified 6k", y_ho, p_pfn_clust)

# ── D: Prediction correlation with best GBM ──
print("\n=== D. LGB Reference + Diversity Analysis ===")
lgb_ref = lgb.LGBMRegressor(objective="huber", alpha=1000, n_estimators=2000,
    learning_rate=0.02, num_leaves=127, min_child_samples=10,
    subsample=0.8, colsample_bytree=0.7, n_jobs=-1, random_state=SEED, verbose=-1)
lgb_ref.fit(X_tr, y_tr, eval_set=[(X_ho, y_ho)],
    callbacks=[lgb.early_stopping(100,verbose=False),lgb.log_evaluation(-1)])
p_lgb = lgb_ref.predict(X_ho)
results["lgb"] = prn("LGB reference (same features)", y_ho, p_lgb)

from scipy.stats import pearsonr
for name, p in [("pfn_random",p_pfn_rand),("pfn_strat",p_pfn_strat),("pfn_clust",p_pfn_clust)]:
    r,_ = pearsonr(p_lgb, p)
    print(f"  corr(LGB, {name}): {r:.4f}  → diversity score: {1-r:.4f}")

# ── E: Grand ensemble ──
print("\n=== E. Grand Ensemble ===")
cands = {
    "pfn_random": p_pfn_rand,
    "pfn_strat":  p_pfn_strat,
    "pfn_clust":  p_pfn_clust,
    "lgb":        p_lgb,
}
arr = np.column_stack(list(cands.values()))
def neg_mae(w):
    w=np.maximum(w,0); w/=w.sum()
    return mean_absolute_error(y_ho, arr@w)
opt = minimize(neg_mae, np.ones(4)/4, method="Nelder-Mead", options={"maxiter":10000})
w   = np.maximum(opt.x,0); w/=w.sum()
p_ens = arr @ w
results["ensemble"] = prn("TabPFN + LGB ensemble", y_ho, p_ens)
print(f"\n  Weights:", {k: f"{ww:.3f}" for k,ww in zip(cands.keys(),w)})

# Full summary
print(f"\n  Previous best: ${PREV_BEST:.2f}")
print(f"  TabPFN best individual: ${min(results[k][0] for k in ['pfn_random','pfn_strat','pfn_clust']):.2f}")
print(f"  TabPFN+LGB ensemble:   ${results['ensemble'][0]:.2f}")

# Save
kf5_all=KFold(n_splits=5,shuffle=False)
oof_all={k:np.zeros(len(df)) for k in ["r","p","d"]}

def sigmoid_blend(n,k=20,f=10): return 1/(1+np.exp(-(n-k)/f))
def build_te2(df_fit):
    G=df_fit["posted_rate"].mean(); rk=df_fit["pickup"]+"→"+df_fit["delivery"]
    rc=rk.value_counts().to_dict(); rs=df_fit.groupby(rk)["posted_rate"].sum().to_dict()
    rm={r:sigmoid_blend(rc[r])*(rs[r]/rc[r])+(1-sigmoid_blend(rc[r]))*G for r in rc}
    pu_c=df_fit["pickup"].value_counts().to_dict(); pu_s=df_fit.groupby("pickup")["posted_rate"].sum().to_dict()
    pu={c:sigmoid_blend(pu_c[c])*(pu_s[c]/pu_c[c])+(1-sigmoid_blend(pu_c[c]))*G for c in pu_c}
    de_c=df_fit["delivery"].value_counts().to_dict(); de_s=df_fit.groupby("delivery")["posted_rate"].sum().to_dict()
    de={c:sigmoid_blend(de_c[c])*(de_s[c]/de_c[c])+(1-sigmoid_blend(de_c[c]))*G for c in de_c}
    return {"G":G,"rm":rm,"pu":pu,"de":de}

# Build final predictions on val
# Retrain ensemble members on full data
pv_pfns = []
for i in range(N_RUNS):
    idx = rng.choice(len(X_val), size=min(N_CTX, len(X_tr)), replace=False)
    idx_tr = rng.choice(len(df), size=N_CTX, replace=False)
    X_full = build_feats(df)
    pfn_f = TabPFNRegressor(n_estimators=8, device="cpu", random_state=SEED+i, show_progress_bar=False)
    pfn_f.fit(X_full[idx_tr], y_all[idx_tr])
    pv_pfns.append(pfn_f.predict(X_val))
    del pfn_f; gc.collect()

pv_pfn = np.mean(pv_pfns, axis=0)

X_full_all = build_feats(df)
lgb_f = lgb.LGBMRegressor(objective="huber", alpha=1000,
    n_estimators=lgb_ref.best_iteration_+100, learning_rate=0.02,
    num_leaves=127, min_child_samples=10, subsample=0.8, colsample_bytree=0.7,
    n_jobs=-1, random_state=SEED, verbose=-1)
lgb_f.fit(X_full_all, y_all)
pv_lgb = lgb_f.predict(X_val)

# Apply ensemble weights (pfn_random, pfn_strat, pfn_clust, lgb → but here pfn is one ens)
# Use simplified: 3/4 from pfn_random weight + 1/4 lgb weight blended
w_pfn = w[0] + w[1] + w[2]; w_lgb = w[3]
pv_final = (w_pfn * pv_pfn + w_lgb * pv_lgb) / (w_pfn + w_lgb)

np.save("/tmp/pfn_ho_preds.npy", p_ens)
np.save("/tmp/pfn_val_preds.npy", pv_final)
import json
with open("/tmp/pfn_results.json","w") as f:
    json.dump({k: v[0] for k,v in results.items()}, f)
print("Saved. Done — exp_tabpfn.py")
