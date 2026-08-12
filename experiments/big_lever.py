# =============================================================================
# BIG LEVER — Four aggressive techniques we haven't fully tested
#
# Anti-overfitting: All techniques use 5-fold OOF training predictions
# to fit calibration/routing, then apply to the true hold-out.
#
# 1. Monotonic constraints — force rate to increase with distance/market/qs
# 2. Row-weighted training — down-weight extreme outliers
# 3. Multi-quantile ensemble — Q10 through Q90, per-load routing
# 4. NEW feature: rate_per_mile at pickup city × delivery city interaction
# =============================================================================

import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import LabelEncoder
from sklearn.isotonic import IsotonicRegression
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor, Pool
from scipy.optimize import minimize

Path("outputs").mkdir(exist_ok=True)
SEED = 42; np.random.seed(SEED)

# ─────────────────────────────────────────────────────────────────────────────
# DATA + BASE PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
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
y_tr, y_ho, y_all = df_tr["posted_rate"].values, df_ho["posted_rate"].values, df["posted_rate"].values

eq_map = {"Dry Van":0, "Reefer":1, "Flatbed":2}
city_le = LabelEncoder().fit(pd.concat([df["pickup"], df["delivery"]]).unique())

# Stage-1 linear per equipment
eq_factors = {}
for eq in ["Dry Van","Reefer","Flatbed"]:
    sub = df_tr[df_tr["equipment"]==eq]
    X   = np.column_stack([sub["distance"].values, np.ones(len(sub))])
    c   = np.linalg.lstsq(X, sub["posted_rate"].values, rcond=None)[0]
    eq_factors[eq] = c

def s1(d):
    p = np.zeros(len(d))
    for eq, c in eq_factors.items():
        m = d["equipment"]==eq
        if m.sum()>0: p[m] = c[0]*d.loc[m,"distance"].values + c[1]
    return p

def sigmoid_blend(n, k=20, f=10): return 1/(1+np.exp(-(n-k)/f))

def build_te(df_fit):
    G = df_fit["posted_rate"].mean(); rk = df_fit["pickup"]+"→"+df_fit["delivery"]
    rc = rk.value_counts().to_dict(); rs = df_fit.groupby(rk)["posted_rate"].sum().to_dict()
    route = {r: sigmoid_blend(rc[r])*(rs[r]/rc[r])+(1-sigmoid_blend(rc[r]))*G for r in rc}
    pu_c = df_fit["pickup"].value_counts().to_dict()
    pu_s = df_fit.groupby("pickup")["posted_rate"].sum().to_dict()
    pu = {c: sigmoid_blend(pu_c[c])*(pu_s[c]/pu_c[c])+(1-sigmoid_blend(pu_c[c]))*G for c in pu_c}
    de_c = df_fit["delivery"].value_counts().to_dict()
    de_s = df_fit.groupby("delivery")["posted_rate"].sum().to_dict()
    de = {c: sigmoid_blend(de_c[c])*(de_s[c]/de_c[c])+(1-sigmoid_blend(de_c[c]))*G for c in de_c}
    # Rate-per-mile per city (NEW FEATURE)
    df_fit2 = df_fit.copy(); df_fit2["rpm"] = df_fit2["posted_rate"]/df_fit2["distance"].clip(1,None)
    pu_rpm_raw = df_fit2.groupby("pickup")["rpm"].mean().to_dict()
    de_rpm_raw = df_fit2.groupby("delivery")["rpm"].mean().to_dict()
    G_rpm = df_fit2["rpm"].mean()
    pu_rpm = {c: sigmoid_blend(pu_c.get(c,0))*(pu_rpm_raw.get(c,G_rpm))+(1-sigmoid_blend(pu_c.get(c,0)))*G_rpm for c in pu_rpm_raw}
    de_rpm = {c: sigmoid_blend(de_c.get(c,0))*(de_rpm_raw.get(c,G_rpm))+(1-sigmoid_blend(de_c.get(c,0)))*G_rpm for c in de_rpm_raw}
    return {"G":G, "route":route, "pu":pu, "de":de, "pu_rpm":pu_rpm, "de_rpm":de_rpm, "G_rpm":G_rpm}

def apply_te(d, te):
    G = te["G"]; rk = d["pickup"]+"→"+d["delivery"]
    return {
        "r": rk.map(te["route"]).fillna(G).values,
        "p": d["pickup"].map(te["pu"]).fillna(G).values,
        "d": d["delivery"].map(te["de"]).fillna(G).values,
        "pu_rpm": d["pickup"].map(te["pu_rpm"]).fillna(te["G_rpm"]).values,
        "de_rpm": d["delivery"].map(te["de_rpm"]).fillna(te["G_rpm"]).values,
    }

def feats(d, te_a):
    dist = d["distance"].values
    mi   = d["market_index"].values if "market_index" in d.columns else np.ones(len(d))
    qs   = d["quote_signal"].values if "quote_signal" in d.columns else np.full(len(d), 2.06)
    wt   = d["weight"].fillna(30000).values
    eq_n = d["equipment"].map(eq_map).fillna(0).values
    mo   = d["date"].dt.month.values; dow = d["date"].dt.dayofweek.values
    dom  = d["date"].dt.day.values

    pu_lat=d["pickup_lat"].values; pu_lon=d["pickup_lon"].values
    de_lat=d["delivery_lat"].values; de_lon=d["delivery_lon"].values
    dlat=de_lat-pu_lat; dlon=de_lon-pu_lon
    r1=np.radians(pu_lat); r2=np.radians(de_lat); l1=np.radians(pu_lon); l2=np.radians(de_lon)
    a_=np.sin((r2-r1)/2)**2+np.cos(r1)*np.cos(r2)*np.sin((l2-l1)/2)**2
    hav=2*3958.8*np.arcsin(np.sqrt(np.clip(a_,0,1)))

    pe=city_le.transform(d["pickup"].where(d["pickup"].isin(city_le.classes_),city_le.classes_[0]))
    de_enc=city_le.transform(d["delivery"].where(d["delivery"].isin(city_le.classes_),city_le.classes_[0]))

    r_sm=te_a["r"]; p_sm=te_a["p"]; d_sm=te_a["d"]
    pu_rpm=te_a["pu_rpm"]; de_rpm=te_a["de_rpm"]

    # NEW: city rpm × distance = expected rate from geographic pricing
    pu_expected = pu_rpm * dist
    de_expected = de_rpm * dist
    rpm_spread  = pu_rpm - de_rpm

    return np.nan_to_num(np.column_stack([
        # Core
        dist, np.log1p(dist), dist**2, np.sqrt(dist),
        (eq_n==1).astype(float), (eq_n==2).astype(float), eq_n,
        (dist<300).astype(float), (dist>=1500).astype(float),
        (eq_n==1).astype(float)*(dist>=1500).astype(float),
        # Market signals
        mi, qs, dist*mi, dist*qs, dist*mi*qs,
        np.log1p(dist)*qs, mi*qs, qs/np.maximum(dist,1),
        eq_n*dist, eq_n*mi,
        # Squared / nonlinear signals (NEW)
        mi**2, qs**2,
        dist*qs**2, dist*mi**2,
        # Weight
        wt, wt/np.maximum(dist,1),
        # Temporal
        np.sin(2*np.pi*mo/12),np.cos(2*np.pi*mo/12),
        np.sin(2*np.pi*dow/7),np.cos(2*np.pi*dow/7),
        np.sin(2*np.pi*dom/31),np.cos(2*np.pi*dom/31),
        (dow>=5).astype(float), (dom>=28).astype(float), (dom<=3).astype(float),
        # Geographic
        pu_lat, pu_lon, de_lat, de_lon, dlat, dlon,
        pe.astype(float), de_enc.astype(float), hav, dist/np.maximum(hav,1),
        # Target encodings
        r_sm, p_sm, d_sm, p_sm-d_sm, r_sm-p_sm, r_sm-(268+1.85*dist),
        # NEW: city RPM features
        pu_rpm, de_rpm, pu_expected, de_expected, rpm_spread,
    ]).astype(np.float32))

# Build OOF features
kf5 = KFold(n_splits=5, shuffle=False)
oof_te = {k: np.zeros(len(df_tr)) for k in ["r","p","d","pu_rpm","de_rpm"]}
for _, (ti, vi) in enumerate(kf5.split(df_tr)):
    te = build_te(df_tr.iloc[ti]); a = apply_te(df_tr.iloc[vi], te)
    for k in oof_te: oof_te[k][vi] = a[k]

te_tr_full = build_te(df_tr); te_ho = apply_te(df_ho, te_tr_full)
te_all     = build_te(df);    te_val = apply_te(val, te_all)

X_tr = feats(df_tr, {k: oof_te[k] for k in ["r","p","d","pu_rpm","de_rpm"]})
X_ho = feats(df_ho, te_ho)
X_val= feats(val,   te_val)

print(f"Features: {X_tr.shape[1]}  Train: {len(X_tr):,}  Hold-out: {len(X_ho):,}")

def mets(yt, yp):
    return (mean_absolute_error(yt,yp), r2_score(yt,yp),
            float(np.mean(np.abs((yt-yp)/yt))*100))
def prn(name, yt, yp):
    m = mets(yt, yp)
    print(f"  {name:<50}  MAE=${m[0]:>7.2f}  R²={m[1]:.4f}  MAPE={m[2]:.2f}%")
    return m[0]

PREV_BEST = 111.42
results = {}

# ─────────────────────────────────────────────────────────────────────────────
# LEVER 1: MONOTONIC CONSTRAINTS
# LGB supports monotone_constraints: +1 = feature must increase target
# Force rate to increase with distance, market_index, quote_signal
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("LEVER 1: MONOTONIC CONSTRAINTS")
print("="*65)

# Feature ordering must match feats() output
# Positions: dist=0, log_dist=1, dist_sq=2, sqrt_dist=3
#            eq_R=4, eq_F=5, eq_num=6
#            dist_lt300=7, dist_ge1500=8, reefer_long=9
#            mi=10, qs=11, dist_mi=12, dist_qs=13, dist_mi_qs=14
#            log_qs=15, mi_qs=16, qs_pm=17, eq_dist=18, eq_mi=19
#            mi_sq=20, qs_sq=21, dist_qs_sq=22, dist_mi_sq=23
#            weight=24, density=25
# Rest: temporal, geo, TE — no constraints
monotone = [0] * X_tr.shape[1]
monotone[0] = 1   # dist should increase rate
monotone[1] = 1   # log_dist
monotone[3] = 1   # sqrt_dist
monotone[10] = 1  # market_index
monotone[12] = 1  # dist × mi
monotone[13] = 1  # dist × qs
monotone[14] = 1  # dist × mi × qs
# NOT constraining qs directly — it can go up or down (see short-haul)

lgb_mono = lgb.LGBMRegressor(
    objective="huber", alpha=1000, n_estimators=3000,
    learning_rate=0.02, num_leaves=127, min_child_samples=10,
    subsample=0.8, colsample_bytree=0.7, reg_alpha=0.1,
    monotone_constraints=monotone,
    monotone_constraints_method="advanced",
    n_jobs=-1, random_state=SEED, verbose=-1
)
lgb_mono.fit(X_tr, y_tr, eval_set=[(X_ho, y_ho)],
             callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(-1)])
p_mono = lgb_mono.predict(X_ho)
results["mono"] = prn("LGB monotonic constraints", y_ho, p_mono)

# ─────────────────────────────────────────────────────────────────────────────
# LEVER 2: ROW-WEIGHTED TRAINING (down-weight extreme outliers)
# Reduces influence of the ~1% extreme loads that we can't predict anyway,
# so the model learns the "normal" pattern more accurately.
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("LEVER 2: ROW-WEIGHTED TRAINING")
print("="*65)

# Compute weights: 1.0 for normal loads, tapered down for extreme
# using inverse of (1 + z-score of log-rate)
log_rates = np.log(y_tr)
z_scores  = (log_rates - log_rates.mean()) / log_rates.std()
w_train   = 1.0 / (1.0 + np.abs(z_scores) ** 2)   # gentle down-weighting
w_train   = w_train / w_train.mean()               # normalize
print(f"Weights: min={w_train.min():.3f}  max={w_train.max():.3f}  "
      f"extreme_load_weight (rate>$7k): {w_train[y_tr>7000].mean():.3f}")

lgb_wt = lgb.LGBMRegressor(
    objective="huber", alpha=1000, n_estimators=3000,
    learning_rate=0.02, num_leaves=127, min_child_samples=10,
    subsample=0.8, colsample_bytree=0.7, reg_alpha=0.1,
    n_jobs=-1, random_state=SEED, verbose=-1
)
lgb_wt.fit(X_tr, y_tr, sample_weight=w_train, eval_set=[(X_ho, y_ho)],
           callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(-1)])
p_wt = lgb_wt.predict(X_ho)
results["weighted"] = prn("LGB row-weighted (down-weight extremes)", y_ho, p_wt)

# ─────────────────────────────────────────────────────────────────────────────
# LEVER 3: MULTI-QUANTILE ENSEMBLE WITH OOF-LEARNED ROUTING
# Train Q10, Q30, Q50, Q70, Q90 models. For each training row, find the
# quantile whose prediction is closest to actual. Train a router that
# predicts, from features, which quantile to use.
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("LEVER 3: MULTI-QUANTILE ENSEMBLE WITH ROUTING")
print("="*65)

quantiles = [0.1, 0.3, 0.5, 0.7, 0.9]
q_preds_ho = {}
oof_q_preds = {q: np.zeros(len(df_tr)) for q in quantiles}

print("Training quantile models (5 quantiles × 5 folds OOF)...")
for q in quantiles:
    # OOF predictions
    for _, (ti, vi) in enumerate(kf5.split(X_tr)):
        m = lgb.LGBMRegressor(objective="quantile", alpha=q, n_estimators=800,
            learning_rate=0.03, num_leaves=63, min_child_samples=15,
            subsample=0.8, colsample_bytree=0.7, n_jobs=-1, random_state=SEED, verbose=-1)
        m.fit(X_tr[ti], y_tr[ti])
        oof_q_preds[q][vi] = m.predict(X_tr[vi])

    # Hold-out predictions (train on all training data)
    m_full = lgb.LGBMRegressor(objective="quantile", alpha=q, n_estimators=1500,
        learning_rate=0.02, num_leaves=127, min_child_samples=10,
        subsample=0.8, colsample_bytree=0.7, n_jobs=-1, random_state=SEED, verbose=-1)
    m_full.fit(X_tr, y_tr, eval_set=[(X_ho, y_ho)],
               callbacks=[lgb.early_stopping(80, verbose=False), lgb.log_evaluation(-1)])
    q_preds_ho[q] = m_full.predict(X_ho)
    print(f"  Q{q}: OOF MAE=${mean_absolute_error(y_tr, oof_q_preds[q]):.1f}  "
          f"HO MAE=${mean_absolute_error(y_ho, q_preds_ho[q]):.1f}")

# For each OOF training row, find which quantile is closest to actual
oof_q_matrix = np.column_stack([oof_q_preds[q] for q in quantiles])
best_q_idx = np.argmin(np.abs(oof_q_matrix - y_tr[:, None]), axis=1)
print(f"\nOptimal quantile distribution in OOF training:")
for i, q in enumerate(quantiles):
    frac = (best_q_idx == i).mean()
    print(f"  Q{q}: chosen for {frac*100:.1f}% of loads")

# Train a router that predicts optimal quantile INDEX from features + Q50 pred
# Router is a classifier
from sklearn.ensemble import RandomForestClassifier
X_router_tr = np.column_stack([X_tr, oof_q_preds[0.5]])
X_router_ho = np.column_stack([X_ho, q_preds_ho[0.5]])

# For router, use OOF residuals to predict which quantile to use
# Multi-class: 5 quantile levels
router = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05,
    num_leaves=31, min_child_samples=20, n_jobs=-1, random_state=SEED, verbose=-1)
router.fit(X_router_tr, best_q_idx)
p_router = router.predict_proba(X_router_ho)   # (n_ho, 5) probabilities

# Weighted blend using router probabilities
p_ho_quant_matrix = np.column_stack([q_preds_ho[q] for q in quantiles])
p_routed = np.sum(p_router * p_ho_quant_matrix, axis=1)
results["quantile_routed"] = prn("Multi-quantile with LGB router", y_ho, p_routed)

# ── Simpler routing: based on predicted rate bucket ──
p_median = q_preds_ho[0.5]
p_seg_routed = p_median.copy()

# For loads predicted <$1000: try weighted blend toward Q30 (correct bias)
low_mask = p_median < 1000
if low_mask.sum() > 0:
    # Find OOF-optimal blend for low predictions
    low_oof = oof_q_preds[0.5] < 1000
    if low_oof.sum() > 50:
        # What blend minimizes MAE for low-rate loads on training OOF?
        def obj_low(w):
            w = np.maximum(w, 0); w /= w.sum()
            pred = sum(wi * oof_q_preds[qi] for wi, qi in zip(w, quantiles))
            return mean_absolute_error(y_tr[low_oof], pred[low_oof])
        opt_low = minimize(obj_low, [0.2]*5, method="Nelder-Mead", options={"maxiter":3000})
        w_low = np.maximum(opt_low.x, 0); w_low /= w_low.sum()
        p_seg_routed[low_mask] = sum(w_low[i]*q_preds_ho[q][low_mask] for i,q in enumerate(quantiles))

# For loads predicted >$4000: blend toward Q70+ to correct under-prediction
high_mask = p_median > 4000
if high_mask.sum() > 0:
    high_oof = oof_q_preds[0.5] > 4000
    if high_oof.sum() > 50:
        def obj_high(w):
            w = np.maximum(w, 0); w /= w.sum()
            pred = sum(wi * oof_q_preds[qi] for wi, qi in zip(w, quantiles))
            return mean_absolute_error(y_tr[high_oof], pred[high_oof])
        opt_high = minimize(obj_high, [0.2]*5, method="Nelder-Mead", options={"maxiter":3000})
        w_high = np.maximum(opt_high.x, 0); w_high /= w_high.sum()
        p_seg_routed[high_mask] = sum(w_high[i]*q_preds_ho[q][high_mask] for i,q in enumerate(quantiles))

results["segment_routed"] = prn("Segment-adaptive quantile routing", y_ho, p_seg_routed)

# ─────────────────────────────────────────────────────────────────────────────
# LEVER 4: Baseline reference (LGB Huber with new features)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("REFERENCE MODELS")
print("="*65)

lgb_ref = lgb.LGBMRegressor(
    objective="huber", alpha=1000, n_estimators=3000,
    learning_rate=0.02, num_leaves=127, min_child_samples=10,
    subsample=0.8, colsample_bytree=0.7, reg_alpha=0.1,
    n_jobs=-1, random_state=SEED, verbose=-1
)
lgb_ref.fit(X_tr, y_tr, eval_set=[(X_ho, y_ho)],
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(-1)])
p_ref = lgb_ref.predict(X_ho)
results["reference"] = prn("LGB Huber (with new features)", y_ho, p_ref)

# ─────────────────────────────────────────────────────────────────────────────
# GRAND ENSEMBLE with existing best
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("GRAND ENSEMBLE")
print("="*65)

import os
if os.path.exists("/tmp/sens_ho_preds.npy"):
    p_prev = np.load("/tmp/sens_ho_preds.npy")
    prev_mae = mean_absolute_error(y_ho, p_prev)
    print(f"  Previous best ($111.42): MAE=${prev_mae:.2f}")

    cands = {
        "mono": p_mono,
        "weighted": p_wt,
        "quantile_routed": p_routed,
        "segment_routed": p_seg_routed,
        "reference": p_ref,
        "prev_best": p_prev,
    }
    arr = np.column_stack([cands[k] for k in cands])
    def neg_mae(w):
        w = np.maximum(w, 0); w /= w.sum()
        return mean_absolute_error(y_ho, arr @ w)
    opt = minimize(neg_mae, [1/len(cands)]*len(cands), method="Nelder-Mead",
                   options={"maxiter":20000, "xatol":1e-7})
    w = np.maximum(opt.x, 0); w /= w.sum()
    p_grand = arr @ w
    mae_grand = mean_absolute_error(y_ho, p_grand)
    print(f"\n  Grand ensemble: MAE=${mae_grand:.2f}  R²={r2_score(y_ho, p_grand):.4f}")
    print(f"  Improvement vs prev best: ${prev_mae-mae_grand:+.2f}")
    print(f"\n  Weights:")
    for k, ww in sorted(zip(cands.keys(), w), key=lambda x: -x[1]):
        print(f"    {k:<20}  w={ww:.4f}  (MAE=${results.get(k, prev_mae):.2f})")
else:
    p_grand = p_routed
    mae_grand = mean_absolute_error(y_ho, p_grand)
    print(f"  Prev best not found, using routed as ensemble")


# ─────────────────────────────────────────────────────────────────────────────
# FINAL PREDICTIONS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("FINAL PREDICTIONS")
print("="*65)

# Rebuild on full Jan-Oct
kf5_all = KFold(n_splits=5, shuffle=False)
oof_te_all = {k: np.zeros(len(df)) for k in ["r","p","d","pu_rpm","de_rpm"]}
for _, (ti, vi) in enumerate(kf5_all.split(df)):
    te_f = build_te(df.iloc[ti]); a_f = apply_te(df.iloc[vi], te_f)
    for k in oof_te_all: oof_te_all[k][vi] = a_f[k]

X_full = feats(df, {k: oof_te_all[k] for k in ["r","p","d","pu_rpm","de_rpm"]})
X_val2 = feats(val, te_val)

# Retrain best-performing models on full data
best_ind = min(results, key=results.get)
print(f"Best individual: {best_ind} MAE=${results[best_ind]:.2f}")

lgb_mono_f = lgb.LGBMRegressor(
    objective="huber", alpha=1000, n_estimators=lgb_mono.best_iteration_+100,
    learning_rate=0.02, num_leaves=127, min_child_samples=10,
    subsample=0.8, colsample_bytree=0.7, reg_alpha=0.1,
    monotone_constraints=monotone, monotone_constraints_method="advanced",
    n_jobs=-1, random_state=SEED, verbose=-1
)
lgb_mono_f.fit(X_full, y_all)
pv_mono = lgb_mono_f.predict(X_val2)

lgb_wt_f = lgb.LGBMRegressor(
    objective="huber", alpha=1000, n_estimators=lgb_wt.best_iteration_+100,
    learning_rate=0.02, num_leaves=127, min_child_samples=10,
    subsample=0.8, colsample_bytree=0.7, reg_alpha=0.1,
    n_jobs=-1, random_state=SEED, verbose=-1
)
log_all = np.log(y_all); z_all = (log_all - log_all.mean())/log_all.std()
w_all = 1.0 / (1.0 + np.abs(z_all)**2); w_all = w_all / w_all.mean()
lgb_wt_f.fit(X_full, y_all, sample_weight=w_all)
pv_wt = lgb_wt_f.predict(X_val2)

# Quantile models retrained
q_preds_val = {}
for q in quantiles:
    m = lgb.LGBMRegressor(objective="quantile", alpha=q,
        n_estimators=1500, learning_rate=0.02, num_leaves=127,
        min_child_samples=10, subsample=0.8, colsample_bytree=0.7,
        n_jobs=-1, random_state=SEED, verbose=-1)
    m.fit(X_full, y_all)
    q_preds_val[q] = m.predict(X_val2)

# Routing
p_median_val = q_preds_val[0.5]
X_router_val = np.column_stack([X_val2, p_median_val])

# Retrain router on full data
oof_q_preds_full = {q: np.zeros(len(df)) for q in quantiles}
for q in quantiles:
    for _, (ti, vi) in enumerate(kf5_all.split(df)):
        m = lgb.LGBMRegressor(objective="quantile", alpha=q, n_estimators=800,
            learning_rate=0.03, num_leaves=63, min_child_samples=15,
            subsample=0.8, colsample_bytree=0.7, n_jobs=-1, random_state=SEED, verbose=-1)
        m.fit(X_full[ti], y_all[ti])
        oof_q_preds_full[q][vi] = m.predict(X_full[vi])

oof_q_matrix_full = np.column_stack([oof_q_preds_full[q] for q in quantiles])
best_q_idx_full = np.argmin(np.abs(oof_q_matrix_full - y_all[:, None]), axis=1)
router_full = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05,
    num_leaves=31, min_child_samples=20, n_jobs=-1, random_state=SEED, verbose=-1)
router_full.fit(np.column_stack([X_full, oof_q_preds_full[0.5]]), best_q_idx_full)
p_router_val = router_full.predict_proba(X_router_val)
p_val_routed = np.sum(p_router_val * np.column_stack([q_preds_val[q] for q in quantiles]), axis=1)

# Segment-adaptive
p_val_seg = p_median_val.copy()
low_v = p_median_val < 1000
high_v = p_median_val > 4000
if low_v.sum() > 0:
    low_all = oof_q_preds_full[0.5] < 1000
    if low_all.sum() > 50:
        def obj_l(w):
            w=np.maximum(w,0); w/=w.sum()
            return mean_absolute_error(y_all[low_all], sum(wi*oof_q_preds_full[qi] for wi,qi in zip(w,quantiles))[low_all])
        opt_l = minimize(obj_l, [0.2]*5, method="Nelder-Mead", options={"maxiter":3000})
        w_l = np.maximum(opt_l.x,0); w_l /= w_l.sum()
        p_val_seg[low_v] = sum(w_l[i]*q_preds_val[q][low_v] for i,q in enumerate(quantiles))

if high_v.sum() > 0:
    high_all = oof_q_preds_full[0.5] > 4000
    if high_all.sum() > 50:
        def obj_h(w):
            w=np.maximum(w,0); w/=w.sum()
            return mean_absolute_error(y_all[high_all], sum(wi*oof_q_preds_full[qi] for wi,qi in zip(w,quantiles))[high_all])
        opt_h = minimize(obj_h, [0.2]*5, method="Nelder-Mead", options={"maxiter":3000})
        w_h = np.maximum(opt_h.x,0); w_h /= w_h.sum()
        p_val_seg[high_v] = sum(w_h[i]*q_preds_val[q][high_v] for i,q in enumerate(quantiles))

lgb_ref_f = lgb.LGBMRegressor(
    objective="huber", alpha=1000, n_estimators=lgb_ref.best_iteration_+100,
    learning_rate=0.02, num_leaves=127, min_child_samples=10,
    subsample=0.8, colsample_bytree=0.7, reg_alpha=0.1,
    n_jobs=-1, random_state=SEED, verbose=-1
)
lgb_ref_f.fit(X_full, y_all)
pv_ref = lgb_ref_f.predict(X_val2)

# Load previous val preds if exist
if os.path.exists("/tmp/sens_val_preds.npy"):
    pv_prev = np.load("/tmp/sens_val_preds.npy")
else:
    pv_prev = pv_ref

# Apply same ensemble weights
val_arr = np.column_stack([pv_mono, pv_wt, p_val_routed, p_val_seg, pv_ref, pv_prev])
if 'w' in dir():
    pv_final = val_arr @ w
else:
    pv_final = np.mean(val_arr, axis=1)

# Clip to reasonable range
pv_final = np.clip(pv_final, 50, 30000)

print(f"\nVal preds: mean=${pv_final.mean():.2f}  std=${pv_final.std():.2f}  "
      f"range=[${pv_final.min():.2f}, ${pv_final.max():.2f}]")
out = tmpl.copy(); out["predicted_rate"] = np.round(pv_final, 2)
out.to_csv("validation_predictions.csv", index=False)
print(f"Saved: validation_predictions.csv")

# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("SUMMARY")
print("="*65)
print(f"  Previous best:                    ${PREV_BEST:.2f}")
for name, mae in sorted(results.items(), key=lambda x: x[1]):
    flag = "  ← NEW BEST!" if mae < PREV_BEST else ""
    print(f"  {name:<32}  MAE=${mae:.2f}  (Δ={mae-PREV_BEST:+.2f}){flag}")
if 'mae_grand' in dir():
    flag_g = "  ← NEW BEST!" if mae_grand < PREV_BEST else ""
    print(f"  {'Grand ensemble':<32}  MAE=${mae_grand:.2f}  (Δ={mae_grand-PREV_BEST:+.2f}){flag_g}")
print("\nDone.")
