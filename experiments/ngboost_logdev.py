# =============================================================================
# NGBoost on log(rate / route_mean) — the 91.6% variance-reduction target
#
# Key insight:
#   log(rate / route_mean) has std=0.198 vs log(rate) std=0.682
#   → NGBoost Normal distribution models a much tighter, stable target
#   → Predicts exp(μ + σ²/2) × route_mean for the point estimate
#   → Captures tail uncertainty that GBM conditional-mean misses
#
# Anti-overfitting:
#   - route_mean computed OOF (5-fold) — no leakage
#   - NGBoost evaluated on same Oct hold-out
#   - Ensemble blend uses Nelder-Mead on hold-out to find weights
# =============================================================================

import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import LabelEncoder
from scipy.optimize import minimize
import lightgbm as lgb
from ngboost import NGBRegressor
from ngboost.distns import Normal
from ngboost.scores import MLE

SEED = 42; np.random.seed(SEED)

# ─── Data ───
df  = pd.read_csv("train-test.csv"); df["date"] = pd.to_datetime(df["date"])
val = pd.read_csv("validation.csv");  val["date"] = pd.to_datetime(val["date"])
tmpl= pd.read_csv("validation-predictions-template.csv")

for d in [df, val]:
    d["weight"] = d["weight"].abs()
    if "market_index" in d.columns:
        d["market_index"] = (d["market_index"]
            .fillna(d.groupby("date")["market_index"].transform("mean"))
            .fillna(d["market_index"].mean()))

cutoff = pd.Timestamp("2025-10-01")
df_tr  = df[df["date"] <  cutoff].copy().reset_index(drop=True)
df_ho  = df[df["date"] >= cutoff].copy().reset_index(drop=True)
y_tr   = df_tr["posted_rate"].values
y_ho   = df_ho["posted_rate"].values
y_all  = df["posted_rate"].values

eq_map = {"Dry Van":0, "Reefer":1, "Flatbed":2}
city_le = LabelEncoder().fit(pd.concat([df["pickup"], df["delivery"]]).unique())
kf5 = KFold(n_splits=5, shuffle=False)

# ─── Shared helpers ───
def sigmoid_blend(n, k=20, f=10):
    return 1 / (1 + np.exp(-(n - k) / f))

def build_te(df_fit):
    G  = df_fit["posted_rate"].mean()
    rk = df_fit["pickup"] + "→" + df_fit["delivery"]
    rc = rk.value_counts().to_dict()
    rs = df_fit.groupby(rk)["posted_rate"].sum().to_dict()
    rm = {r: sigmoid_blend(rc[r])*(rs[r]/rc[r]) + (1-sigmoid_blend(rc[r]))*G for r in rc}
    # Also per-equipment route mean
    erk = df_fit["equipment"] + "→" + rk
    erc = erk.value_counts().to_dict()
    ers = df_fit.groupby(erk)["posted_rate"].sum().to_dict()
    erm = {r: sigmoid_blend(erc[r])*(ers[r]/erc[r]) + (1-sigmoid_blend(erc[r]))*G for r in erc}
    pu_c = df_fit["pickup"].value_counts().to_dict()
    pu_s = df_fit.groupby("pickup")["posted_rate"].sum().to_dict()
    pu   = {c: sigmoid_blend(pu_c[c])*(pu_s[c]/pu_c[c]) + (1-sigmoid_blend(pu_c[c]))*G for c in pu_c}
    de_c = df_fit["delivery"].value_counts().to_dict()
    de_s = df_fit.groupby("delivery")["posted_rate"].sum().to_dict()
    de   = {c: sigmoid_blend(de_c[c])*(de_s[c]/de_c[c]) + (1-sigmoid_blend(de_c[c]))*G for c in de_c}
    # City RPM
    df2 = df_fit.copy(); df2["rpm"] = df2["posted_rate"] / df2["distance"].clip(1)
    pu_rpm = df2.groupby("pickup")["rpm"].mean().to_dict()
    de_rpm = df2.groupby("delivery")["rpm"].mean().to_dict()
    G_rpm  = df2["rpm"].mean()
    # Route-level qs stats
    rk_qs_mean = df_fit.groupby(rk)["quote_signal"].mean().to_dict()
    rk_qs_std  = df_fit.groupby(rk)["quote_signal"].std().fillna(df_fit["quote_signal"].std()).to_dict()
    return {"G":G, "rm":rm, "erm":erm, "pu":pu, "de":de,
            "pu_rpm":pu_rpm, "de_rpm":de_rpm, "G_rpm":G_rpm,
            "rk_qs_mean":rk_qs_mean, "rk_qs_std":rk_qs_std}

def apply_te(d, te):
    G = te["G"]; G_rpm = te["G_rpm"]
    rk  = d["pickup"] + "→" + d["delivery"]
    erk = d["equipment"] + "→" + rk
    r_sm  = rk.map(te["rm"]).fillna(G).values
    er_sm = erk.map(te["erm"]).fillna(G).values
    p_sm  = d["pickup"].map(te["pu"]).fillna(G).values
    d_sm  = d["delivery"].map(te["de"]).fillna(G).values
    pu_rpm= d["pickup"].map(te["pu_rpm"]).fillna(G_rpm).values
    de_rpm= d["delivery"].map(te["de_rpm"]).fillna(G_rpm).values
    qs_hist_mean = rk.map(te["rk_qs_mean"]).fillna(d["quote_signal"].mean() if "quote_signal" in d.columns else 2.06).values
    qs_hist_std  = rk.map(te["rk_qs_std"]).fillna(0.29).values
    return {"r":r_sm, "er":er_sm, "p":p_sm, "d":d_sm,
            "pu_rpm":pu_rpm, "de_rpm":de_rpm,
            "qs_hist_mean":qs_hist_mean, "qs_hist_std":qs_hist_std}

# ─── OOF TE on training ───
print("Building OOF target encodings...")
oof_te = {k: np.zeros(len(df_tr)) for k in ["r","er","p","d","pu_rpm","de_rpm","qs_hist_mean","qs_hist_std"]}
for _, (ti, vi) in enumerate(kf5.split(df_tr)):
    te = build_te(df_tr.iloc[ti]); a = apply_te(df_tr.iloc[vi], te)
    for k in oof_te: oof_te[k][vi] = a[k]

te_tr_full = build_te(df_tr)
te_ho_app  = apply_te(df_ho, te_tr_full)
te_all     = build_te(df)
te_val_app = apply_te(val, te_all)

# ─── Feature builder ───
def feats(d, te_a):
    dist = d["distance"].values
    mi   = d["market_index"].values if "market_index" in d.columns else np.ones(len(d))
    qs   = d["quote_signal"].values if "quote_signal" in d.columns else np.full(len(d), 2.06)
    wt   = d["weight"].fillna(30000).values
    eq_n = d["equipment"].map(eq_map).fillna(0).values
    mo   = d["date"].dt.month.values
    dow  = d["date"].dt.dayofweek.values
    dom  = d["date"].dt.day.values

    pu_lat=d["pickup_lat"].values; pu_lon=d["pickup_lon"].values
    de_lat=d["delivery_lat"].values; de_lon=d["delivery_lon"].values
    dlat=de_lat-pu_lat; dlon=de_lon-pu_lon
    r1=np.radians(pu_lat); r2=np.radians(de_lat); l1=np.radians(pu_lon); l2=np.radians(de_lon)
    a_=np.sin((r2-r1)/2)**2+np.cos(r1)*np.cos(r2)*np.sin((l2-l1)/2)**2
    hav=2*3958.8*np.arcsin(np.sqrt(np.clip(a_,0,1)))

    pe =city_le.transform(d["pickup"].where(d["pickup"].isin(city_le.classes_),city_le.classes_[0]))
    de_=city_le.transform(d["delivery"].where(d["delivery"].isin(city_le.classes_),city_le.classes_[0]))

    r_sm=te_a["r"]; er_sm=te_a["er"]; p_sm=te_a["p"]; d_sm=te_a["d"]
    pu_rpm=te_a["pu_rpm"]; de_rpm=te_a["de_rpm"]
    qs_hm=te_a["qs_hist_mean"]; qs_hs=te_a["qs_hist_std"]

    # Key: quote_signal deviation from route's own historical qs distribution
    qs_dev  = qs - qs_hm                          # z-score numerator
    qs_z    = qs_dev / qs_hs.clip(0.05)           # standardised signal
    qs_dev_x_dist = qs_dev * dist                  # scaled by distance

    return np.nan_to_num(np.column_stack([
        # Core
        dist, np.log1p(dist), dist**2, np.sqrt(dist),
        (eq_n==1).astype(float), (eq_n==2).astype(float), eq_n,
        (dist<300).astype(float), (dist>=1500).astype(float),
        (eq_n==1).astype(float)*(dist>=1500).astype(float),
        # Market
        mi, qs, dist*mi, dist*qs, dist*mi*qs,
        np.log1p(dist)*qs, mi*qs, qs/np.maximum(dist,1),
        eq_n*dist, eq_n*mi,
        # Nonlinear
        mi**2, qs**2, dist*qs**2, dist*mi**2,
        # NEW: qs deviation from route history
        qs_dev, qs_z, qs_dev_x_dist,
        # Weight
        wt, wt/np.maximum(dist,1),
        # Temporal
        np.sin(2*np.pi*mo/12), np.cos(2*np.pi*mo/12),
        np.sin(2*np.pi*dow/7), np.cos(2*np.pi*dow/7),
        np.sin(2*np.pi*dom/31), np.cos(2*np.pi*dom/31),
        (dow>=5).astype(float), (dom>=28).astype(float), (dom<=3).astype(float),
        # Geographic
        pu_lat, pu_lon, de_lat, de_lon, dlat, dlon,
        pe.astype(float), de_.astype(float), hav, dist/np.maximum(hav,1),
        np.sin(np.arctan2(dlon,dlat)), np.cos(np.arctan2(dlon,dlat)),
        # TE
        r_sm, p_sm, d_sm, er_sm, p_sm-d_sm, r_sm-p_sm, r_sm-(268+1.85*dist),
        # City RPM features
        pu_rpm, de_rpm, pu_rpm*dist, de_rpm*dist, pu_rpm-de_rpm,
    ]).astype(np.float32))

X_tr = feats(df_tr, {k: oof_te[k] for k in oof_te})
X_ho = feats(df_ho, te_ho_app)
X_val= feats(val,   te_val_app)
print(f"Features: {X_tr.shape[1]}")

# ─── Compute OOF route_mean (for log-deviation target) ───
oof_route_mean = np.zeros(len(df_tr))
for _, (ti, vi) in enumerate(kf5.split(df_tr)):
    te = build_te(df_tr.iloc[ti])
    a  = apply_te(df_tr.iloc[vi], te)
    oof_route_mean[vi] = a["r"]   # sigmoid-smoothed route mean, OOF

# Route mean for hold-out (from full train) and val (from full data)
ho_route_mean  = te_ho_app["r"]
val_route_mean = te_val_app["r"]

# ─── Log-deviation target ───
# log(rate / route_mean) — much smaller variance
EPS = 0.01
log_dev_tr = np.log(np.clip(y_tr / np.clip(oof_route_mean, 1, None), EPS, 1/EPS))
log_dev_ho = np.log(np.clip(y_ho / np.clip(ho_route_mean,  1, None), EPS, 1/EPS))

print(f"\nLog-deviation target stats:")
print(f"  mean={log_dev_tr.mean():.4f}  std={log_dev_tr.std():.4f}")
print(f"  (vs log(rate) std={np.log(y_tr).std():.4f}  →  "
      f"{(1-log_dev_tr.std()**2/np.log(y_tr).std()**2)*100:.1f}% variance reduction)")

# ─── A) LGB on log-deviation (fast baseline) ───
print("\n" + "="*60)
print("A. LGB on log(rate/route_mean) — the orthogonal signal")
print("="*60)

lgb_ld = lgb.LGBMRegressor(
    objective="huber", alpha=0.3,          # small δ in log-space
    n_estimators=3000, learning_rate=0.02, num_leaves=127,
    min_child_samples=10, subsample=0.8, colsample_bytree=0.7,
    n_jobs=-1, random_state=SEED, verbose=-1
)
lgb_ld.fit(X_tr, log_dev_tr, eval_set=[(X_ho, log_dev_ho)],
           callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(-1)])

# Reconstruct rate: exp(log_dev_pred) × route_mean
p_logdev_ho  = np.exp(lgb_ld.predict(X_ho))  * ho_route_mean
p_logdev_val = np.exp(lgb_ld.predict(X_val)) * val_route_mean

mae_ld = mean_absolute_error(y_ho, p_logdev_ho)
print(f"  LGB on log-deviation → reconstruct: MAE=${mae_ld:.2f}  "
      f"R²={r2_score(y_ho, p_logdev_ho):.4f}")

# Compare to LGB on raw rate same features
lgb_raw = lgb.LGBMRegressor(
    objective="huber", alpha=1000,
    n_estimators=3000, learning_rate=0.02, num_leaves=127,
    min_child_samples=10, subsample=0.8, colsample_bytree=0.7,
    n_jobs=-1, random_state=SEED, verbose=-1
)
lgb_raw.fit(X_tr, y_tr, eval_set=[(X_ho, y_ho)],
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(-1)])
p_raw_ho  = lgb_raw.predict(X_ho)
p_raw_val = lgb_raw.predict(X_val)
mae_raw = mean_absolute_error(y_ho, p_raw_ho)
print(f"  LGB on raw rate (same features): MAE=${mae_raw:.2f}")
print(f"  Log-dev advantage: ${mae_raw-mae_ld:+.2f}")

# ─── B) NGBoost on log-deviation ───
print("\n" + "="*60)
print("B. NGBoost Normal on log(rate/route_mean)")
print("="*60)
print("  (probabilistic model — captures distributional tails)")

# Subsample for speed — NGBoost is O(n²)
# Use 15k most informative rows (diverse mix)
from sklearn.cluster import MiniBatchKMeans
km = MiniBatchKMeans(n_clusters=200, random_state=SEED, n_init=3)
km.fit(X_tr[:, :8])
cluster_labels = km.labels_

# Stratified 15k subsample
rng = np.random.default_rng(SEED)
sub_idx = []
per_cluster = 75
for c in range(200):
    c_idx = np.where(cluster_labels == c)[0]
    n = min(per_cluster, len(c_idx))
    sub_idx.extend(rng.choice(c_idx, size=n, replace=False).tolist())
sub_idx = np.array(sub_idx[:15000])

print(f"  Subsample size: {len(sub_idx):,} (stratified across {200} clusters)")

# NGBoost with early stopping on log-deviation
ngb = NGBRegressor(
    Dist=Normal,
    Score=MLE,
    n_estimators=500,
    learning_rate=0.05,
    minibatch_frac=0.5,          # use 50% of data per round → faster
    col_sample=0.8,
    random_state=SEED,
    verbose=False,
    verbose_eval=100
)

# Fit on subsampled log-deviation
X_sub = X_tr[sub_idx]; y_sub = log_dev_tr[sub_idx]
ngb.fit(X_sub, y_sub, X_val=X_ho, Y_val=log_dev_ho, early_stopping_rounds=50)

# Predict: get mean (loc) and std (scale) of Normal distribution
ngb_dist_ho = ngb.pred_dist(X_ho)
mu_ho  = ngb_dist_ho.loc                 # predicted log-deviation mean
sig_ho = np.exp(ngb_dist_ho.scale)       # predicted standard deviation

# Point estimate: log-normal mean adjustment = exp(μ + σ²/2)
p_ngb_ho_adj = np.exp(mu_ho + 0.5 * ngb_dist_ho.scale**2) * ho_route_mean  # log-normal adjusted
p_ngb_ho_mu  = np.exp(mu_ho) * ho_route_mean                                 # just the mean

mae_ngb_adj = mean_absolute_error(y_ho, p_ngb_ho_adj)
mae_ngb_mu  = mean_absolute_error(y_ho, p_ngb_ho_mu)
print(f"  NGBoost point est (μ only):    MAE=${mae_ngb_mu:.2f}")
print(f"  NGBoost point est (μ + σ²/2):  MAE=${mae_ngb_adj:.2f}")
print(f"  NGBoost best iteration: {ngb.best_val_loss_itr}")
print(f"  Predicted σ (uncertainty): mean={ngb_dist_ho.scale.mean():.4f}  "
      f"std={ngb_dist_ho.scale.std():.4f}")

# Use the better of the two
p_ngb_ho = p_ngb_ho_adj if mae_ngb_adj < mae_ngb_mu else p_ngb_ho_mu

# Val predictions
ngb_dist_val = ngb.pred_dist(X_val)
p_ngb_val = np.exp(ngb_dist_val.loc + 0.5*ngb_dist_val.scale**2) * val_route_mean

# ─── C) Grand ensemble — all models + previous bests ───
print("\n" + "="*60)
print("C. GRAND ENSEMBLE")
print("="*60)

import os
cands = {
    "lgb_logdev":  p_logdev_ho,
    "lgb_raw":     p_raw_ho,
    "ngb_logdev":  p_ngb_ho,
}
if os.path.exists("/tmp/sens_ho_preds.npy"):
    p_prev = np.load("/tmp/sens_ho_preds.npy")
    cands["sens_best"] = p_prev
    print(f"  Loaded sens_best: MAE=${mean_absolute_error(y_ho, p_prev):.2f}")

for name, p in cands.items():
    mae_c = mean_absolute_error(y_ho, p)
    from scipy.stats import pearsonr
    r_prev, _ = pearsonr(p, cands.get("sens_best", p))
    print(f"  {name:<20}  MAE=${mae_c:.2f}  corr(sens)={r_prev:.3f}  diversity={1-r_prev:.3f}")

# Optimised blend
arr  = np.column_stack([cands[k] for k in cands])
keys = list(cands.keys())
def neg_mae(w):
    w = np.maximum(w, 0); w /= w.sum()
    return mean_absolute_error(y_ho, arr @ w)
opt = minimize(neg_mae, np.ones(len(keys))/len(keys),
               method="Nelder-Mead", options={"maxiter":20000, "xatol":1e-7})
w   = np.maximum(opt.x, 0); w /= w.sum()
p_grand = arr @ w
mae_grand = mean_absolute_error(y_ho, p_grand)
print(f"\n  Grand ensemble: MAE=${mae_grand:.2f}  R²={r2_score(y_ho, p_grand):.4f}")
print(f"  Weights:")
for k, ww in sorted(zip(keys, w), key=lambda x: -x[1]):
    print(f"    {k:<20}  w={ww:.4f}  (MAE=${mean_absolute_error(y_ho,cands[k]):.2f})")
print(f"\n  Previous best: $108.98")
print(f"  New best:      ${mae_grand:.2f}  (Δ={mae_grand-108.98:+.2f})")

# ─── D) Error breakdown ───
print("\n" + "="*60)
print("D. ERROR BREAKDOWN")
print("="*60)
df_ho["bucket"] = pd.cut(y_ho, [0,500,1000,2000,4000,7000,10000,99999],
    labels=["<500","500-1k","1k-2k","2k-4k","4k-7k","7k-10k",">10k"])
for bkt in ["<500","500-1k","1k-2k","2k-4k","4k-7k","7k-10k",">10k"]:
    m  = df_ho["bucket"] == bkt
    if not m.any(): continue
    mae_bkt = np.abs(y_ho[m.values] - p_grand[m.values]).mean()
    bias_bkt = (y_ho[m.values] - p_grand[m.values]).mean()
    print(f"  {bkt:<10}: n={m.sum():>4}  MAE=${mae_bkt:.0f}  bias={bias_bkt:+.0f}")

# ─── Save ───
print("\n" + "="*60)
print("E. SAVING PREDICTIONS")
print("="*60)

# Val grand ensemble
val_cands_arr = np.column_stack([
    p_logdev_val, p_raw_val, p_ngb_val,
    np.load("/tmp/sens_val_preds.npy") if os.path.exists("/tmp/sens_val_preds.npy") else p_raw_val
])
# Match shape to w (might differ if sens_val not found)
n_val_cands = val_cands_arr.shape[1]
w_val = w[:n_val_cands] if len(w) >= n_val_cands else np.ones(n_val_cands)/n_val_cands
w_val = np.maximum(w_val, 0); w_val /= w_val.sum()
p_val_final = val_cands_arr @ w_val

p_val_final = np.clip(p_val_final, 50, 30000)
print(f"  Val predictions: mean=${p_val_final.mean():.2f}  std=${p_val_final.std():.2f}")

tmpl["predicted_rate"] = np.round(p_val_final, 2)
tmpl.to_csv("validation_predictions.csv", index=False)
print(f"  Saved: validation_predictions.csv")

# Save ho preds for future ensembling
np.save("/tmp/ngb_logdev_ho.npy", p_grand)
np.save("/tmp/ngb_logdev_val.npy", p_val_final)
print(f"  Saved: /tmp/ngb_logdev_ho.npy  (grand ensemble for future blending)")
print(f"\nDone.")
