# =============================================================================
# EXPERIMENT B: NGBoost Probabilistic Regression
#
# Key insight: The $4k-$10k segment has 2.5× higher rpm variance.
# NGBoost learns the full conditional distribution P(rate | features),
# not just the mean. For heavy-tailed segments, the predicted mean from
# a distributional model is better calibrated than from MSE/Huber.
#
# Strategy:
#   1. NGBoost on full data (Normal distribution)
#   2. NGBoost on full data (LogNormal — better for right-skewed rates)
#   3. Segment-specific: Normal LGB for <$4k, NGBoost LogNormal for >$4k
#   4. Ensemble all three with optimized weights
# =============================================================================

import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import LabelEncoder
from scipy.optimize import minimize
import lightgbm as lgb
from ngboost import NGBRegressor
from ngboost.distns import Normal, LogNormal
from ngboost.scores import MLE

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

eq_map = {"Dry Van": 0, "Reefer": 1, "Flatbed": 2}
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

def sigmoid_blend(n, k=20, f=10):
    return 1 / (1 + np.exp(-(n - k) / f))

# Stage-1 equipment-specific linear
eq_factors = {}
for eq in ["Dry Van","Reefer","Flatbed"]:
    sub = df_tr[df_tr["equipment"] == eq]
    X   = np.column_stack([sub["distance"].values, np.ones(len(sub))])
    c   = np.linalg.lstsq(X, sub["posted_rate"].values, rcond=None)[0]
    eq_factors[eq] = c

def s1_pred(d):
    p = np.zeros(len(d))
    for eq, c in eq_factors.items():
        m = d["equipment"] == eq
        p[m] = c[0]*d.loc[m,"distance"].values + c[1]
    return p

# OOF target encodings
def build_te(df_fit):
    G=df_fit["posted_rate"].mean()
    rk=df_fit["pickup"]+"→"+df_fit["delivery"]
    rc=rk.value_counts().to_dict(); rs=df_fit.groupby(rk)["posted_rate"].sum().to_dict()
    rm={r:sigmoid_blend(rc[r])*(rs[r]/rc[r])+(1-sigmoid_blend(rc[r]))*G for r in rc}
    pu_c=df_fit["pickup"].value_counts().to_dict(); pu_s=df_fit.groupby("pickup")["posted_rate"].sum().to_dict()
    pu={c:sigmoid_blend(pu_c[c])*(pu_s[c]/pu_c[c])+(1-sigmoid_blend(pu_c[c]))*G for c in pu_c}
    de_c=df_fit["delivery"].value_counts().to_dict(); de_s=df_fit.groupby("delivery")["posted_rate"].sum().to_dict()
    de={c:sigmoid_blend(de_c[c])*(de_s[c]/de_c[c])+(1-sigmoid_blend(de_c[c]))*G for c in de_c}
    return {"G":G,"rm":rm,"pu":pu,"de":de}

def apply_te(d, te):
    G=te["G"]; rk=d["pickup"]+"→"+d["delivery"]
    return {"r":rk.map(te["rm"]).fillna(G).values,
            "p":d["pickup"].map(te["pu"]).fillna(G).values,
            "d":d["delivery"].map(te["de"]).fillna(G).values}

kf5=KFold(n_splits=5,shuffle=False)
oof_r=np.zeros(len(df_tr)); oof_p=np.zeros(len(df_tr)); oof_d=np.zeros(len(df_tr))
G_tr=y_tr.mean()
for _,(ti,vi) in enumerate(kf5.split(df_tr)):
    te=build_te(df_tr.iloc[ti]); a=apply_te(df_tr.iloc[vi],te)
    oof_r[vi]=a["r"]; oof_p[vi]=a["p"]; oof_d[vi]=a["d"]
te_ho_dict=build_te(df_tr); te_ho=apply_te(df_ho,te_ho_dict)
te_all_dict=build_te(df);   te_val=apply_te(val,te_all_dict)

def feats(d, te_a, s1=None):
    dist=d["distance"].values; mi=d["market_index"].values if "market_index" in d.columns else np.ones(len(d))
    qs=d["quote_signal"].values if "quote_signal" in d.columns else np.full(len(d),2.06)
    wt=d["weight"].fillna(30000).values; eq_n=d["equipment"].map(eq_map).fillna(0).values
    mo=d["date"].dt.month.values; dow=d["date"].dt.dayofweek.values
    dom=d["date"].dt.day.values;  doy=d["date"].dt.dayofyear.values
    pu_lat=d["pickup_lat"].values; pu_lon=d["pickup_lon"].values
    de_lat=d["delivery_lat"].values; de_lon=d["delivery_lon"].values
    delta_lat=de_lat-pu_lat; delta_lon=de_lon-pu_lon
    r1=np.radians(pu_lat); r2=np.radians(de_lat); l1=np.radians(pu_lon); l2=np.radians(de_lon)
    a_=np.sin((r2-r1)/2)**2+np.cos(r1)*np.cos(r2)*np.sin((l2-l1)/2)**2
    hav=2*3958.8*np.arcsin(np.sqrt(np.clip(a_,0,1)))
    pu_enc=city_le.transform(d["pickup"].where(d["pickup"].isin(city_le.classes_),city_le.classes_[0]))
    de_enc=city_le.transform(d["delivery"].where(d["delivery"].isin(city_le.classes_),city_le.classes_[0]))
    all_pairs=[f"{p}→{q}" for p in ["NE","SE","MW","SC","SW","W","OTHER"] for q in ["NE","SE","MW","SC","SW","W","OTHER"]]
    pair_map={p:i for i,p in enumerate(all_pairs)}
    reg_pair=(d["pickup"].map(REGION).fillna("OTHER")+"→"+d["delivery"].map(REGION).fillna("OTHER")).map(pair_map).fillna(0).values
    eq_slope_delta=np.array([eq_factors[e][0] for e in d["equipment"].fillna("Dry Van")])-eq_factors["Dry Van"][0]
    s1p=s1 if s1 is not None else s1_pred(d)
    r_sm=te_a["r"]; p_sm=te_a["p"]; d_sm=te_a["d"]
    return np.nan_to_num(np.column_stack([
        dist,np.log1p(dist),dist**2,
        (eq_n==1).astype(float),(eq_n==2).astype(float),eq_n,
        eq_slope_delta*dist,
        (dist<300).astype(float),(dist>=1500).astype(float),
        (eq_n==1).astype(float)*(dist>=1500).astype(float),
        mi,qs,dist*mi,dist*qs,dist*mi*qs,
        np.log1p(dist)*qs,mi*qs,qs/np.maximum(dist,1),
        eq_n*dist,eq_n*mi,wt,wt/np.maximum(dist,1),
        np.sin(2*np.pi*mo/12),np.cos(2*np.pi*mo/12),
        np.sin(2*np.pi*dow/7),np.cos(2*np.pi*dow/7),
        np.sin(2*np.pi*dom/31),np.cos(2*np.pi*dom/31),
        (dow>=5).astype(float),(dom>=28).astype(float),(dom<=3).astype(float),
        (doy-182)/100.0,
        pu_lat,pu_lon,de_lat,de_lon,delta_lat,delta_lon,
        pu_enc.astype(float),de_enc.astype(float),
        hav,dist/np.maximum(hav,1),
        np.sin(np.arctan2(delta_lon,delta_lat)),np.cos(np.arctan2(delta_lon,delta_lat)),
        reg_pair.astype(float),
        r_sm,p_sm,d_sm,p_sm-d_sm,r_sm-p_sm,r_sm-(268+1.85*dist),
        s1p,(r_sm-s1p)/np.maximum(s1p,1),
    ]).astype(np.float32))

s1_tr_pred = s1_pred(df_tr); s1_ho_pred = s1_pred(df_ho); s1_val_pred = s1_pred(val)
X_tr = feats(df_tr, {"r":oof_r,"p":oof_p,"d":oof_d}, s1_tr_pred)
X_ho = feats(df_ho, te_ho, s1_ho_pred)
X_val= feats(val,   te_val, s1_val_pred)
print(f"Features: {X_tr.shape[1]}  Train: {len(X_tr):,}  Hold-out: {len(X_ho):,}")

def mets(yt,yp):
    return (mean_absolute_error(yt,yp), r2_score(yt,yp), np.mean(np.abs((yt-yp)/yt))*100)
def prn(name,yt,yp):
    m=mets(yt,yp)
    print(f"  {name:<55}  MAE={m[0]:>7.2f}  R²={m[1]:.4f}  MAPE={m[2]:.2f}%")
    return m

results = {}
PREV_BEST = 112.31

print("\n=== NGBOOST EXPERIMENTS ===")

# A: NGBoost Normal distribution (full data)
print("\nA. NGBoost Normal (full data, 500 trees)...")
ngb_normal = NGBRegressor(
    Dist=Normal, Score=MLE,
    n_estimators=500, learning_rate=0.05,
    random_state=SEED, verbose=False, verbose_eval=100
)
ngb_normal.fit(X_tr, y_tr, X_val=X_ho, Y_val=y_ho, early_stopping_rounds=50)
p_ngb_n = ngb_normal.predict(X_ho)
results["ngb_normal"] = prn("NGBoost Normal", y_ho, p_ngb_n)

# B: NGBoost LogNormal (better for right-skewed)
print("\nB. NGBoost LogNormal (full data, 500 trees)...")
ngb_lognorm = NGBRegressor(
    Dist=LogNormal, Score=MLE,
    n_estimators=500, learning_rate=0.05,
    random_state=SEED, verbose=False, verbose_eval=100
)
ngb_lognorm.fit(X_tr, y_tr, X_val=X_ho, Y_val=y_ho, early_stopping_rounds=50)
p_ngb_ln = ngb_lognorm.predict(X_ho)
results["ngb_lognorm"] = prn("NGBoost LogNormal", y_ho, p_ngb_ln)

# C: Segment-specific model
# For rate > $4k, the rate-per-mile has 2.5× more variance → NGBoost LogNormal
# For rate ≤ $4k, standard LGB is well calibrated
print("\nC. Segment-specific: LGB for normal, NGBoost for high-rate...")

# Train LGB on ALL (for rate routing)
lgb_router = lgb.LGBMRegressor(objective="huber", alpha=1000, n_estimators=2000,
    learning_rate=0.02, num_leaves=127, min_child_samples=10,
    subsample=0.8, colsample_bytree=0.7, n_jobs=-1, random_state=SEED, verbose=-1)
lgb_router.fit(X_tr, y_tr, eval_set=[(X_ho, y_ho)],
    callbacks=[lgb.early_stopping(100,verbose=False),lgb.log_evaluation(-1)])
p_lgb = lgb_router.predict(X_ho)
prn("LGB (reference)", y_ho, p_lgb)

# Train NGBoost on RESIDUALS of Stage-1 (more stable target)
resid_tr = y_tr - s1_tr_pred; resid_ho = y_ho - s1_ho_pred
high_mask_tr = y_tr > 4000; high_mask_ho = y_ho > 4000

# NGBoost on residuals of high-rate loads only
if high_mask_tr.sum() > 200:
    ngb_high = NGBRegressor(
        Dist=Normal, Score=MLE,
        n_estimators=300, learning_rate=0.05,
        random_state=SEED, verbose=False
    )
    ngb_high.fit(X_tr[high_mask_tr], resid_tr[high_mask_tr])
    p_high_resid = ngb_high.predict(X_ho[high_mask_ho])
    p_segment = p_lgb.copy()
    p_segment[high_mask_ho] = s1_ho_pred[high_mask_ho] + p_high_resid
    results["segment_ngb"] = prn("Segment: LGB normal + NGBoost high-rate", y_ho, p_segment)
else:
    p_segment = p_lgb.copy()

# D: Grand ensemble of NGBoost variants + LGB
print("\nD. Grand ensemble...")
cands = {
    "ngb_normal": p_ngb_n,
    "ngb_lognorm": p_ngb_ln,
    "lgb": p_lgb,
    "segment": p_segment,
}
arr = np.column_stack(list(cands.values()))
def neg_mae(w):
    w=np.maximum(w,0); w/=w.sum()
    return mean_absolute_error(y_ho, arr@w)
opt = minimize(neg_mae, [0.25]*4, method="Nelder-Mead", options={"maxiter":10000})
w   = np.maximum(opt.x,0); w/=w.sum()
p_ens = arr @ w
results["ensemble"] = prn("NGBoost ensemble", y_ho, p_ens)
print(f"  Weights:", {k: f"{ww:.3f}" for k,ww in zip(cands.keys(),w)})

print(f"\n  Previous best: ${PREV_BEST:.2f}")
print(f"  Best new:      ${min(v[0] for v in results.items() if v[0]!='lgb'):.2f}")

# Save predictions
kf5_all=KFold(n_splits=5,shuffle=False)
oof_r_all=np.zeros(len(df)); oof_p_all=np.zeros(len(df)); oof_d_all=np.zeros(len(df))
for _,(ti,vi) in enumerate(kf5_all.split(df)):
    te_f=build_te(df.iloc[ti]); a_f=apply_te(df.iloc[vi],te_f)
    oof_r_all[vi]=a_f["r"]; oof_p_all[vi]=a_f["p"]; oof_d_all[vi]=a_f["d"]

X_full=feats(df,{"r":oof_r_all,"p":oof_p_all,"d":oof_d_all},s1_pred(df))
resid_all=y_all-s1_pred(df)

# Retrain NGBoost on full data
ngb_n_f = NGBRegressor(Dist=Normal, Score=MLE,
    n_estimators=ngb_normal.best_val_loss_itr+20, learning_rate=0.05,
    random_state=SEED, verbose=False)
ngb_n_f.fit(X_full, y_all)

ngb_ln_f = NGBRegressor(Dist=LogNormal, Score=MLE,
    n_estimators=ngb_lognorm.best_val_loss_itr+20, learning_rate=0.05,
    random_state=SEED, verbose=False)
ngb_ln_f.fit(X_full, y_all)

lgb_f = lgb.LGBMRegressor(objective="huber", alpha=1000,
    n_estimators=lgb_router.best_iteration_+100, learning_rate=0.02,
    num_leaves=127, min_child_samples=10, subsample=0.8, colsample_bytree=0.7,
    n_jobs=-1, random_state=SEED, verbose=-1)
lgb_f.fit(X_full, y_all)

pv_ngb_n  = ngb_n_f.predict(X_val)
pv_ngb_ln = ngb_ln_f.predict(X_val)
pv_lgb    = lgb_f.predict(X_val)

if high_mask_tr.sum() > 200:
    ngb_h_f = NGBRegressor(Dist=Normal, Score=MLE, n_estimators=300,
        learning_rate=0.05, random_state=SEED, verbose=False)
    ngb_h_f.fit(X_full[y_all>4000], resid_all[y_all>4000])
    pv_segment = pv_lgb.copy()
    # Use model-predicted high-rate as proxy router
    high_val_mask = pv_lgb > 4000
    if high_val_mask.sum() > 0:
        pv_segment[high_val_mask] = s1_val_pred[high_val_mask] + ngb_h_f.predict(X_val[high_val_mask])
else:
    pv_segment = pv_lgb.copy()

pv_all = np.column_stack([pv_ngb_n, pv_ngb_ln, pv_lgb, pv_segment]) @ w
np.save("/tmp/ngb_ho_preds.npy", p_ens)
np.save("/tmp/ngb_val_preds.npy", pv_all)
import json
with open("/tmp/ngb_results.json","w") as f:
    json.dump({k: v[0] for k,v in results.items()}, f)
print("Saved. Done — exp_ngboost.py")
