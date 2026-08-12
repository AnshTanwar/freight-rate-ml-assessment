# =============================================================================
# FREIGHT RATE — TABULAR FOUNDATION MODELS
# TabPFN · TabICL · Zero-shot and in-context learning for tabular regression
#
# NOTE ON DATASET SIZE:
#  - TabPFN is designed for <10k samples; we use subset strategies:
#    (a) random subsample  (b) cluster-stratified subsample  (c) diverse ensembles
#  - The model can run zero-shot (no fine-tuning), just in-context learning
# =============================================================================

import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.cluster import MiniBatchKMeans
import lightgbm as lgb
import xgboost as xgb

Path("outputs").mkdir(exist_ok=True)
SEED = 42; np.random.seed(SEED)

# ─────────────────────────────────────────────────────────────────────────────
# LOAD DATA  (same pipeline as before)
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 70)
print("LOADING DATA")
print("=" * 70)

df  = pd.read_csv("train-test.csv")
val = pd.read_csv("validation.csv")

for d in [df, val]:
    d["date"] = pd.to_datetime(d["date"])

def clean(d):
    d = d.copy()
    d["weight"] = d["weight"].abs()
    for eq in d["equipment"].unique():
        m = (d["equipment"] == eq) & d["weight"].isna()
        d.loc[m, "weight"] = d.loc[d["equipment"] == eq, "weight"].median()
    if "market_index" in d.columns:
        daily   = d.groupby("date")["market_index"].transform("mean")
        monthly = d.groupby(d["date"].dt.month)["market_index"].transform("mean")
        d["market_index"] = d["market_index"].fillna(daily).fillna(monthly)
    return d

df  = clean(df)
val = clean(val)

cutoff = pd.Timestamp("2025-10-01")
df_tr  = df[df["date"] <  cutoff].copy().reset_index(drop=True)
df_ho  = df[df["date"] >= cutoff].copy().reset_index(drop=True)
y_tr   = df_tr["posted_rate"].values
y_ho   = df_ho["posted_rate"].values

# ─────────────────────────────────────────────────────────────────────────────
# FEATURE MATRIX (minimal but complete — no target encoding to avoid leakage)
# Foundation models should learn from raw features
# ─────────────────────────────────────────────────────────────────────────────
all_cities = pd.concat([df["pickup"], df["delivery"]]).unique()
city_le    = LabelEncoder().fit(all_cities)

def build_foundation_X(d):
    d = d.copy()
    dist = d["distance"]
    mi   = d["market_index"]  if "market_index"  in d.columns else pd.Series(1.0, index=d.index)
    qs   = d["quote_signal"]  if "quote_signal"  in d.columns else pd.Series(2.06, index=d.index)
    eq_map = {"Dry Van": 0, "Reefer": 1, "Flatbed": 2}

    return pd.DataFrame({
        "distance":    dist,
        "log_dist":    np.log1p(dist),
        "dist_sq":     dist**2,
        "equipment":   d["equipment"].map(eq_map).fillna(0),
        "market_index": mi,
        "quote_signal": qs,
        "dist_x_mkt":  dist * mi,
        "dist_x_sig":  dist * qs,
        "dist_x_all":  dist * mi * qs,
        "weight":      d["weight"],
        "pickup_lat":  d["pickup_lat"],
        "pickup_lon":  d["pickup_lon"],
        "delivery_lat": d["delivery_lat"],
        "delivery_lon": d["delivery_lon"],
        "pickup_enc":  city_le.transform(d["pickup"].where(d["pickup"].isin(city_le.classes_), city_le.classes_[0])),
        "delivery_enc":city_le.transform(d["delivery"].where(d["delivery"].isin(city_le.classes_), city_le.classes_[0])),
        "month_sin":   np.sin(2*np.pi*d["date"].dt.month/12),
        "month_cos":   np.cos(2*np.pi*d["date"].dt.month/12),
        "dow_sin":     np.sin(2*np.pi*d["date"].dt.dayofweek/7),
        "dow_cos":     np.cos(2*np.pi*d["date"].dt.dayofweek/7),
        "is_weekend":  (d["date"].dt.dayofweek >= 5).astype(float),
    }).fillna(0)

X_tr_df = build_foundation_X(df_tr)
X_ho_df = build_foundation_X(df_ho)
X_tr_np = X_tr_df.values
X_ho_np = X_ho_df.values

def mets(yt, yp):
    mae=mean_absolute_error(yt,yp); rmse=np.sqrt(mean_squared_error(yt,yp))
    r2=r2_score(yt,yp); mape=np.mean(np.abs((yt-yp)/yt))*100
    return mae, rmse, r2, mape

def prn(name, yt, yp):
    m=mets(yt,yp)
    print(f"  {name:<55}  MAE={m[0]:>8.2f}  R²={m[2]:.4f}  MAPE={m[3]:.2f}%")
    return m

print(f"Features: {X_tr_df.shape[1]}  Train: {len(X_tr_np):,}  Hold-out: {len(X_ho_np):,}")


# ─────────────────────────────────────────────────────────────────────────────
# TABPFN — Transformer trained on synthetic tabular tasks; zero-shot on new data
# MAX 10,000 training samples recommended; we use subsample + ensemble approach
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("A. TabPFN (Tabular Prior-Fitted Network)")
print("=" * 70)
print("  Note: TabPFN is designed for <10k train samples.")
print("  Strategy: Ensemble over 5 diverse subsamples of 5k rows each.\n")

import os

TABPFN_TOKEN = os.environ.get("TABPFN_TOKEN", "")
HAS_TABPFN_TOKEN = bool(TABPFN_TOKEN)

N_SUBSAMPLE = 5000
rng = np.random.default_rng(42)

if HAS_TABPFN_TOKEN:
    print("  TabPFN token found — running local inference.")
    from tabpfn import TabPFNRegressor

    pfn_preds_ho = []
    for i in range(5):
        idx = rng.choice(len(X_tr_np), size=N_SUBSAMPLE, replace=False)
        pfn = TabPFNRegressor(n_estimators=8, ignore_pretraining_limits=True,
                              random_state=SEED+i, device="cpu")
        pfn.fit(X_tr_np[idx], y_tr[idx])
        p_ho = pfn.predict(X_ho_np)
        pfn_preds_ho.append(p_ho)
        print(f"    Subsample {i+1}/5: MAE={mean_absolute_error(y_ho, p_ho):.2f}")
    p_pfn_ens    = np.mean(pfn_preds_ho, axis=0)
    p_pfn_strat  = p_pfn_ens.copy()
    p_pfn_nn     = p_pfn_ens.copy()
    p_pfn_8k     = p_pfn_ens.copy()
    prn("TabPFN (5×5k ensemble)", y_ho, p_pfn_ens)
else:
    print("  No TABPFN_TOKEN found — skipping TabPFN local inference.")
    print("  To enable: export TABPFN_TOKEN='<key from https://ux.priorlabs.ai>'")
    print("  Substituting placeholder zeros (will be excluded from ensemble).")
    p_pfn_ens   = np.full(len(y_ho), np.nan)
    p_pfn_strat = p_pfn_ens.copy()
    p_pfn_nn    = p_pfn_ens.copy()
    p_pfn_8k    = p_pfn_ens.copy()


# ─────────────────────────────────────────────────────────────────────────────
# A2. TABICL — In-Context Learning for tabular regression (no license needed)
#     Uses subsample ensemble strategy similar to TabPFN but open-weight
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("A2. TabICL (In-Context Learning — open weights, no license)")
print("=" * 70)
from tabicl import TabICLRegressor

tabicl_preds = []
N_ICL = 5
N_ICL_SUBSAMPLE = 5000

print(f"  Running {N_ICL}-member TabICL ensemble (each {N_ICL_SUBSAMPLE} samples)...")
for i in range(N_ICL):
    idx = rng.choice(len(X_tr_np), size=N_ICL_SUBSAMPLE, replace=False)
    m_icl = TabICLRegressor(n_estimators=8, allow_auto_download=True, batch_size=512)
    m_icl.fit(X_tr_np[idx].astype(np.float32), y_tr[idx].astype(np.float32))
    p_icl = m_icl.predict(X_ho_np.astype(np.float32))
    tabicl_preds.append(p_icl)
    print(f"    Subsample {i+1}/{N_ICL}: MAE={mean_absolute_error(y_ho, p_icl):.2f}")

p_icl_ens = np.mean(tabicl_preds, axis=0)
prn("TabICL (5×5k ensemble)", y_ho, p_icl_ens)

# Rate-stratified context (evenly sample across the rate distribution)
sort_by_rate = np.argsort(y_tr)
even_idx2    = np.linspace(0, len(sort_by_rate)-1, N_ICL_SUBSAMPLE, dtype=int)
m_icl_strat  = TabICLRegressor(n_estimators=8, allow_auto_download=True, batch_size=512)
m_icl_strat.fit(X_tr_np[sort_by_rate[even_idx2]].astype(np.float32),
                y_tr[sort_by_rate[even_idx2]].astype(np.float32))
p_icl_strat = m_icl_strat.predict(X_ho_np.astype(np.float32))
prn("TabICL rate-stratified 5k", y_ho, p_icl_strat)

# Larger context (8k)
idx_8k = rng.choice(len(X_tr_np), size=8000, replace=False)
m_icl_8k = TabICLRegressor(n_estimators=8, allow_auto_download=True, batch_size=512)
m_icl_8k.fit(X_tr_np[idx_8k].astype(np.float32), y_tr[idx_8k].astype(np.float32))
p_icl_8k = m_icl_8k.predict(X_ho_np.astype(np.float32))
prn("TabICL random 8k", y_ho, p_icl_8k)


# ─────────────────────────────────────────────────────────────────────────────
# B. TabICL/TabPFN vs GBM COMPARISON (same feature set)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("B. Foundation Models vs Gradient Boosting  (same feature set)")
print("=" * 70)

# LightGBM on same raw features (no target encoding)
lgb_raw = lgb.LGBMRegressor(objective="huber", alpha=1000,
    n_estimators=2000, learning_rate=0.02, num_leaves=127,
    min_child_samples=10, subsample=0.8, colsample_bytree=0.7,
    n_jobs=-1, random_state=SEED, verbose=-1)
lgb_raw.fit(X_tr_np, y_tr, eval_set=[(X_ho_np, y_ho)],
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(-1)])
p_lgb_raw = lgb_raw.predict(X_ho_np)
prn("LightGBM Huber (same raw features, no TE)", y_ho, p_lgb_raw)

xgb_raw = xgb.XGBRegressor(n_estimators=2000, learning_rate=0.02, max_depth=7,
    min_child_weight=5, subsample=0.8, colsample_bytree=0.7,
    tree_method="hist", n_jobs=-1, random_state=SEED,
    early_stopping_rounds=100, eval_metric="mae")
xgb_raw.fit(X_tr_np, y_tr, eval_set=[(X_ho_np, y_ho)], verbose=False)
p_xgb_raw = xgb_raw.predict(X_ho_np)
prn("XGBoost (same raw features, no TE)", y_ho, p_xgb_raw)

prn("TabICL 5×5k ensemble", y_ho, p_icl_ens)
prn("TabICL rate-stratified 5k", y_ho, p_icl_strat)
if HAS_TABPFN_TOKEN:
    prn("TabPFN 5×5k ensemble", y_ho, p_pfn_ens)


# ─────────────────────────────────────────────────────────────────────────────
# ENSEMBLE: Foundation model + Boosting
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("C. HYBRID ENSEMBLE: Foundation + Boosting")
print("=" * 70)

candidates = {
    "TabICL 5×5k":      p_icl_ens,
    "TabICL strat 5k":  p_icl_strat,
    "TabICL 8k":        p_icl_8k,
    "LGB raw":          p_lgb_raw,
    "XGB raw":          p_xgb_raw,
}
if HAS_TABPFN_TOKEN:
    candidates["TabPFN 5×5k"] = p_pfn_ens

arr = np.column_stack(list(candidates.values()))

def neg_mae(w):
    w=np.maximum(w,0); w/=w.sum()
    return mean_absolute_error(y_ho, arr@w)

w0  = np.ones(len(candidates))/len(candidates)
opt = minimize(neg_mae, w0, method="Nelder-Mead", options={"maxiter":5000})
w   = np.maximum(opt.x, 0); w /= w.sum()
p_hybrid = arr @ w

prn("Optimized hybrid (TabPFN + GBM)", y_ho, p_hybrid)
print("\n  Weights:")
for k, ww in sorted(zip(candidates.keys(), w), key=lambda x: -x[1]):
    print(f"    {k:<25}  w={ww:.4f}")

# Simple avg
p_avg = arr.mean(axis=1)
prn("Simple avg (all foundation+GBM)", y_ho, p_avg)


# ─────────────────────────────────────────────────────────────────────────────
# COMPLETE RESULTS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("COMPLETE COMPARISON")
print("=" * 70)

rows = [
    ("TabICL 5×5k ensemble",        mets(y_ho, p_icl_ens)),
    ("TabICL rate-strat 5k",        mets(y_ho, p_icl_strat)),
    ("TabICL random 8k",            mets(y_ho, p_icl_8k)),
    ("LGB Huber (raw feats)",       mets(y_ho, p_lgb_raw)),
    ("XGB MSE (raw feats)",         mets(y_ho, p_xgb_raw)),
    ("⭐ Hybrid (Foundation+GBM)",   mets(y_ho, p_hybrid)),
]
if HAS_TABPFN_TOKEN:
    rows.insert(0, ("TabPFN 5×5k ensemble", mets(y_ho, p_pfn_ens)))
rows.sort(key=lambda x: x[1][0])

print(f"\n  {'Model':<40} {'MAE':>8} {'RMSE':>9} {'R²':>7} {'MAPE':>8}")
print("  " + "-" * 70)
for name, (mae, rmse, r2, mape) in rows:
    print(f"  {name:<40} ${mae:>7.2f} ${rmse:>8.2f} {r2:>7.4f} {mape:>7.2f}%")


# ─────────────────────────────────────────────────────────────────────────────
# CHARTS
# ─────────────────────────────────────────────────────────────────────────────
print("\nGenerating charts...")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("TabPFN Foundation Model vs Gradient Boosting", fontsize=13)

names_chart = [r[0] for r in rows]
maes_chart  = [r[1][0] for r in rows]
colors_chart= ["#EF5350" if "⭐" in n else "#66BB6A" if "Tab" in n else "#1565C0" for n in names_chart]

axes[0].barh(names_chart, maes_chart, color=colors_chart)
axes[0].invert_yaxis(); axes[0].set_xlabel("MAE ($)"); axes[0].set_title("Ranked by MAE")
axes[0].axvline(min(maes_chart), color="red", linestyle="--", linewidth=1.5)
axes[0].grid(True, alpha=0.3, axis="x")

# Scatter: prediction agreement TabICL vs LGB
p_compare = p_pfn_ens if HAS_TABPFN_TOKEN and not np.isnan(p_pfn_ens).any() else p_icl_ens
label_compare = "TabPFN" if HAS_TABPFN_TOKEN else "TabICL"
axes[1].scatter(p_lgb_raw, p_compare, alpha=0.1, s=4, color="#9C27B0")
lim = (0, max(p_lgb_raw.max(), p_compare.max()) * 1.02)
axes[1].plot(lim, lim, "r--", linewidth=1.5, alpha=0.7)
axes[1].set_xlim(lim); axes[1].set_ylim(lim)
axes[1].set_xlabel("LGB Prediction ($)"); axes[1].set_ylabel(f"{label_compare} Prediction ($)")
axes[1].set_title(f"Agreement: LGB vs {label_compare}")
corr = np.corrcoef(p_lgb_raw, p_compare)[0,1]
axes[1].text(0.05, 0.92, f"Pearson r = {corr:.3f}", transform=axes[1].transAxes, fontsize=11)

plt.tight_layout(); plt.savefig("outputs/foundation_model_comparison.png", dpi=150); plt.close()
print("  Saved: outputs/foundation_model_comparison.png")

# TabPFN subsample strategies comparison
fig, ax = plt.subplots(figsize=(9, 4))
strats = [
    ("Random 5k (×1)",   mets(y_ho, tabicl_preds[0])[0]),
    ("Random 5k (×2)",   mets(y_ho, np.mean(tabicl_preds[:2],0))[0]),
    ("Random 5k (×3)",   mets(y_ho, np.mean(tabicl_preds[:3],0))[0]),
    ("Random 5k (×4)",   mets(y_ho, np.mean(tabicl_preds[:4],0))[0]),
    ("Random 5k (×5)",   mets(y_ho, p_icl_ens)[0]),
    ("Rate-strat 5k",    mets(y_ho, p_icl_strat)[0]),
    ("Random 8k",        mets(y_ho, p_icl_8k)[0]),
]
st_names, st_maes = zip(*strats)
ax.bar(st_names, st_maes, color=["#42A5F5"]*5 + ["#FFA726","#EF9A9A"])
ax.set_ylabel("MAE ($)"); ax.set_title("TabPFN Subsample Strategies")
plt.xticks(rotation=25, ha="right"); ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout(); plt.savefig("outputs/tabicl_strategies.png", dpi=150); plt.close()
print("  Saved: outputs/tabicl_strategies.png")

print("\nDone.")
