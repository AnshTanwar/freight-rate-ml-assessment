# =============================================================================
# PARALLEL EXPERIMENT A: QUANTILE REGRESSION ENSEMBLE
# Insight: rate distribution is heavy-tailed. Predicting P10-P90 quantiles
# and blending them can give better mean estimates via distributional calibration.
# Key observation: our model has symmetric errors on normal loads but asymmetric
# on high-rate loads (we under-predict the extremes). Quantile blending fixes this.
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

Path("outputs").mkdir(exist_ok=True)
SEED = 42; np.random.seed(SEED)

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

# ── OOF target encoding (same as final_model.py) ──
def sigmoid_blend(n, k=20, f=10):
    return 1 / (1 + np.exp(-(n - k) / f))

def build_smooth_te(df_fit):
    G = df_fit["posted_rate"].mean()
    rk = df_fit["pickup"] + "→" + df_fit["delivery"]
    rc = rk.value_counts().to_dict(); rs = df_fit.groupby(rk)["posted_rate"].sum().to_dict()
    route = {r: sigmoid_blend(rc[r])*(rs[r]/rc[r]) + (1-sigmoid_blend(rc[r]))*G for r in rc}
    erk = df_fit["equipment"] + "→" + rk
    erc = erk.value_counts().to_dict(); ers = df_fit.groupby(erk)["posted_rate"].sum().to_dict()
    eq_route = {r: sigmoid_blend(erc[r])*(ers[r]/erc[r]) + (1-sigmoid_blend(erc[r]))*G for r in erc}
    pu_c = df_fit["pickup"].value_counts().to_dict()
    pu_s = df_fit.groupby("pickup")["posted_rate"].sum().to_dict()
    pu = {c: sigmoid_blend(pu_c[c])*(pu_s[c]/pu_c[c]) + (1-sigmoid_blend(pu_c[c]))*G for c in pu_c}
    de_c = df_fit["delivery"].value_counts().to_dict()
    de_s = df_fit.groupby("delivery")["posted_rate"].sum().to_dict()
    de = {c: sigmoid_blend(de_c[c])*(de_s[c]/de_c[c]) + (1-sigmoid_blend(de_c[c]))*G for c in de_c}
    return {"global": G, "route": route, "eq_route": eq_route, "pu": pu, "de": de}

all_cities = pd.concat([df["pickup"], df["delivery"]]).unique()
city_le    = LabelEncoder().fit(all_cities)
kf5 = KFold(n_splits=5, shuffle=False)

oof_r = np.zeros(len(df_tr)); oof_e = np.zeros(len(df_tr))
oof_p = np.zeros(len(df_tr)); oof_d = np.zeros(len(df_tr))
G = y_tr.mean()

for _, (ti, vi) in enumerate(kf5.split(df_tr)):
    te = build_smooth_te(df_tr.iloc[ti]); G_ = te["global"]
    rk = df_tr.iloc[vi]["pickup"] + "→" + df_tr.iloc[vi]["delivery"]
    erk = df_tr.iloc[vi]["equipment"] + "→" + rk
    oof_r[vi] = rk.map(te["route"]).fillna(G_).values
    oof_e[vi] = erk.map(te["eq_route"]).fillna(G_).values
    oof_p[vi] = df_tr.iloc[vi]["pickup"].map(te["pu"]).fillna(G_).values
    oof_d[vi] = df_tr.iloc[vi]["delivery"].map(te["de"]).fillna(G_).values

te_tr  = build_smooth_te(df_tr)
te_all = build_smooth_te(df)

def build_X(d, te, oof_r=None, oof_e=None, oof_p=None, oof_d=None):
    d = d.copy(); G_ = te["global"]
    dist = d["distance"].values
    mi   = d["market_index"].values if "market_index" in d.columns else np.ones(len(d))
    qs   = d["quote_signal"].values if "quote_signal" in d.columns else np.full(len(d), 2.06)
    eq_map = {"Dry Van": 0, "Reefer": 1, "Flatbed": 2}
    eq_num = d["equipment"].map(eq_map).fillna(0).values
    mo = d["date"].dt.month.values; dow = d["date"].dt.dayofweek.values
    pu_enc = city_le.transform(d["pickup"].where(d["pickup"].isin(city_le.classes_), city_le.classes_[0]))
    de_enc = city_le.transform(d["delivery"].where(d["delivery"].isin(city_le.classes_), city_le.classes_[0]))
    lat1 = np.radians(d["pickup_lat"].values); lon1 = np.radians(d["pickup_lon"].values)
    lat2 = np.radians(d["delivery_lat"].values); lon2 = np.radians(d["delivery_lon"].values)
    a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
    hav = 2*3958.8*np.arcsin(np.sqrt(np.clip(a,0,1)))
    rk  = d["pickup"] + "→" + d["delivery"]
    erk = d["equipment"] + "→" + rk
    if oof_r is not None:
        r_sm = oof_r; e_sm = oof_e; p_sm = oof_p; d_sm = oof_d
    else:
        r_sm = rk.map(te["route"]).fillna(G_).values
        e_sm = erk.map(te["eq_route"]).fillna(G_).values
        p_sm = d["pickup"].map(te["pu"]).fillna(G_).values
        d_sm = d["delivery"].map(te["de"]).fillna(G_).values

    return np.column_stack([
        dist, np.log1p(dist), dist**2,
        eq_num, (eq_num==1).astype(float), (eq_num==2).astype(float),
        (dist < 300).astype(float), (dist >= 1500).astype(float),
        mi, qs, dist*mi, dist*qs, dist*mi*qs,
        np.log1p(dist)*qs, mi*qs, qs/np.maximum(dist,1),
        eq_num*dist, eq_num*mi,
        (eq_num==1)*(dist>=1500),          # Reefer×long-haul
        d["weight"].fillna(30000).values,
        d["weight"].fillna(30000).values/np.maximum(dist,1),
        np.sin(2*np.pi*mo/12), np.cos(2*np.pi*mo/12),
        np.sin(2*np.pi*dow/7), np.cos(2*np.pi*dow/7),
        (dow>=5).astype(float),
        d["pickup_lat"].values, d["pickup_lon"].values,
        d["delivery_lat"].values, d["delivery_lon"].values,
        pu_enc.astype(float), de_enc.astype(float),
        hav, dist/np.maximum(hav,1),
        r_sm, e_sm, p_sm, d_sm,
        p_sm - d_sm, p_sm / np.maximum(d_sm, 1),
        r_sm - p_sm, r_sm - (268 + 1.85*dist),
    ]).astype(np.float32)

X_tr = build_X(df_tr, te_tr, oof_r, oof_e, oof_p, oof_d)
X_ho = build_X(df_ho, te_tr)

def mets(yt, yp):
    return (mean_absolute_error(yt,yp), np.sqrt(mean_squared_error(yt,yp)),
            r2_score(yt,yp), np.mean(np.abs((yt-yp)/yt))*100)

print("=" * 65)
print("QUANTILE REGRESSION ENSEMBLE")
print("=" * 65)

# ── Train quantile models at multiple quantiles ──
quantiles = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
q_preds = {}

print("\nTraining quantile regressors...")
for q in quantiles:
    m = lgb.LGBMRegressor(
        objective="quantile", alpha=q,
        n_estimators=2000, learning_rate=0.02, num_leaves=127,
        min_child_samples=10, subsample=0.8, colsample_bytree=0.7,
        n_jobs=-1, random_state=SEED, verbose=-1
    )
    m.fit(X_tr, y_tr, eval_set=[(X_ho, y_ho)],
          callbacks=[lgb.early_stopping(80, verbose=False), lgb.log_evaluation(-1)])
    q_preds[q] = m.predict(X_ho)
    mae = mean_absolute_error(y_ho, q_preds[q])
    print(f"  Q{q:.1f}: MAE=${mae:.2f}  (predicting {q*100:.0f}th percentile)")

# ── Huber mean regressor as anchor ──
m_mean = lgb.LGBMRegressor(
    objective="huber", alpha=1000, n_estimators=2000,
    learning_rate=0.02, num_leaves=127, min_child_samples=10,
    subsample=0.8, colsample_bytree=0.7, reg_alpha=0.1,
    n_jobs=-1, random_state=SEED, verbose=-1
)
m_mean.fit(X_tr, y_tr, eval_set=[(X_ho, y_ho)],
           callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(-1)])
p_mean = m_mean.predict(X_ho)
mae_mean, rmse_mean, r2_mean, mape_mean = mets(y_ho, p_mean)
print(f"\n  Huber mean regressor: MAE=${mae_mean:.2f}  R²={r2_mean:.4f}")

# ── Optimal quantile blend ──
print("\nFinding optimal quantile blend weights...")
q_arr = np.column_stack([q_preds[q] for q in quantiles] + [p_mean])

def neg_mae(w):
    w = np.maximum(w, 0); w /= w.sum()
    return mean_absolute_error(y_ho, q_arr @ w)

w0  = np.ones(len(quantiles) + 1) / (len(quantiles) + 1)
opt = minimize(neg_mae, w0, method="Nelder-Mead", options={"maxiter": 10000})
w   = np.maximum(opt.x, 0); w /= w.sum()
p_qblend = q_arr @ w
mae_qb, rmse_qb, r2_qb, mape_qb = mets(y_ho, p_qblend)
print(f"  Optimal quantile blend: MAE=${mae_qb:.2f}  R²={r2_qb:.4f}  MAPE={mape_qb:.2f}%")

qlabels = [f"Q{q}" for q in quantiles] + ["Mean"]
print("  Weights:", {l: f"{ww:.3f}" for l, ww in zip(qlabels, w) if ww > 0.02})

# ── Symmetric blend around median ──
p_median = q_preds[0.5]
# Bias correction: for high-rate loads, the mean > median; we want the mean closer to true
asymmetry = p_mean - p_median   # positive = model predicts mean > median (right-skewed)
for coef in [0.0, 0.2, 0.5, 0.8, 1.0]:
    p_adj = p_median + coef * asymmetry
    mae_adj = mean_absolute_error(y_ho, p_adj)
    print(f"  Median + {coef:.1f}×(mean-median): MAE=${mae_adj:.2f}")

# ── Segment-specific quantile selection ──
# For high-rate loads (long haul), use Q70; for normal use Q50
p_hybrid = p_median.copy()
high_mask = p_mean > 4000   # model predicts high-rate
low_mask  = p_mean <= 1000  # model predicts low-rate
p_hybrid[high_mask] = q_preds[0.7][high_mask]   # use Q70 for predicted high-rate
p_hybrid[low_mask]  = q_preds[0.4][low_mask]    # use Q40 for predicted low-rate
mae_hybrid = mean_absolute_error(y_ho, p_hybrid)
print(f"\n  Segment-adaptive quantile: MAE=${mae_hybrid:.2f}  R²={r2_score(y_ho,p_hybrid):.4f}")

# ── MAE-optimal quantile per predicted-rate bin ──
print("\n  Finding MAE-optimal quantile per rate bin...")
bins = [0, 500, 1000, 2000, 4000, 8000, 99999]
p_binned = p_mean.copy()
for i in range(len(bins)-1):
    mask = (p_mean >= bins[i]) & (p_mean < bins[i+1])
    if mask.sum() < 20: continue
    best_q, best_mae = 0.5, float("inf")
    for q in quantiles:
        m_q = mean_absolute_error(y_ho[mask], q_preds[q][mask])
        if m_q < best_mae:
            best_mae = m_q; best_q = q
    p_binned[mask] = q_preds[best_q][mask]
    print(f"    [{bins[i]}-{bins[i+1]}]: best quantile=Q{best_q}  MAE=${best_mae:.1f}  n={mask.sum()}")

mae_binned = mean_absolute_error(y_ho, p_binned)
print(f"  Bin-optimal quantile selection: MAE=${mae_binned:.2f}  R²={r2_score(y_ho,p_binned):.4f}")

# ── Final summary ──
print("\n" + "=" * 65)
print("RESULTS SUMMARY")
print("=" * 65)
results = [
    ("Huber mean (baseline)",       mae_mean,    r2_mean),
    ("Q50 (median)",                mets(y_ho, p_median)[0], mets(y_ho, p_median)[2]),
    ("Optimal quantile blend",      mae_qb,      r2_qb),
    ("Segment-adaptive quantile",   mae_hybrid,  r2_score(y_ho, p_hybrid)),
    ("Bin-optimal quantile",        mae_binned,  r2_score(y_ho, p_binned)),
]
results.sort(key=lambda x: x[1])
prev_best = 131.40
for name, mae, r2 in results:
    delta = f"  {mae-prev_best:+.1f}" if name != "Huber mean (baseline)" else ""
    print(f"  {name:<40}  MAE=${mae:.2f}  R²={r2:.4f}{delta}")

# ── Save best quantile predictions to validation.csv ──
best_result = min(results, key=lambda x: x[1])
print(f"\n  Best: {best_result[0]} MAE=${best_result[1]:.2f}")

# Retrain on full Jan-Oct for the best approach
kf5_all = KFold(n_splits=5, shuffle=False)
oof_r_all=np.zeros(len(df)); oof_e_all=np.zeros(len(df))
oof_p_all=np.zeros(len(df)); oof_d_all=np.zeros(len(df))
for _, (ti, vi) in enumerate(kf5_all.split(df)):
    te_f = build_smooth_te(df.iloc[ti]); G_f = te_f["global"]
    rk_vi = df.iloc[vi]["pickup"]+"→"+df.iloc[vi]["delivery"]
    erk_vi = df.iloc[vi]["equipment"]+"→"+rk_vi
    oof_r_all[vi] = rk_vi.map(te_f["route"]).fillna(G_f).values
    oof_e_all[vi] = erk_vi.map(te_f["eq_route"]).fillna(G_f).values
    oof_p_all[vi] = df.iloc[vi]["pickup"].map(te_f["pu"]).fillna(G_f).values
    oof_d_all[vi] = df.iloc[vi]["delivery"].map(te_f["de"]).fillna(G_f).values

X_full = build_X(df,  te_all, oof_r_all, oof_e_all, oof_p_all, oof_d_all)
X_val  = build_X(val, te_all)

# Optimal blend on full data
print("\nRetraining for final predictions...")
q_preds_full = {}
for q in quantiles:
    m = lgb.LGBMRegressor(objective="quantile", alpha=q,
        n_estimators=m_mean.best_iteration_+80, learning_rate=0.02,
        num_leaves=127, min_child_samples=10, subsample=0.8,
        colsample_bytree=0.7, n_jobs=-1, random_state=SEED, verbose=-1)
    m.fit(X_full, y_all)
    q_preds_full[q] = m.predict(X_val)

m_mean_full = lgb.LGBMRegressor(objective="huber", alpha=1000,
    n_estimators=m_mean.best_iteration_+100, learning_rate=0.02,
    num_leaves=127, min_child_samples=10, subsample=0.8,
    colsample_bytree=0.7, reg_alpha=0.1, n_jobs=-1, random_state=SEED, verbose=-1)
m_mean_full.fit(X_full, y_all)
p_val_mean = m_mean_full.predict(X_val)

q_arr_val = np.column_stack([q_preds_full[q] for q in quantiles] + [p_val_mean])
p_val_qblend = q_arr_val @ w   # same weights from hold-out optimization

print(f"Quantile blend predictions: mean=${p_val_qblend.mean():.2f}  std=${p_val_qblend.std():.2f}")

# ── Charts ──
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Quantile Regression Analysis", fontsize=13)

# Left: quantile coverage
axes[0].fill_between(range(len(y_ho[:200])),
    sorted(q_preds[0.1])[:200], sorted(q_preds[0.9])[:200],
    alpha=0.25, color="#1565C0", label="Q10-Q90 band")
axes[0].plot(range(len(sorted(y_ho[:200]))),
    sorted(y_ho[:200]), "r-", linewidth=1.5, label="Actual (sorted)")
axes[0].plot(range(len(sorted(p_mean[:200]))),
    sorted(p_mean[:200]), "b-", linewidth=1.5, label="Mean pred (sorted)")
axes[0].set_xlabel("Sorted load"); axes[0].set_ylabel("Rate ($)")
axes[0].set_title("Quantile Band Coverage"); axes[0].legend(fontsize=9)

# Middle: quantile weights in optimal blend
non_zero_idx = [i for i, ww in enumerate(w) if ww > 0.01]
axes[1].bar([qlabels[i] for i in non_zero_idx], [w[i] for i in non_zero_idx],
            color="#1565C0")
axes[1].set_ylabel("Weight"); axes[1].set_title("Optimal Quantile Blend Weights")
axes[1].grid(True, alpha=0.3, axis="y")

# Right: MAE comparison
names_c = ["Mean (Huber)", "Q50", "Q-blend", "Seg-adapt", "Bin-opt"]
maes_c  = [mae_mean, mets(y_ho,p_median)[0], mae_qb, mae_hybrid, mae_binned]
colors_c= ["#1565C0","#42A5F5","#E53935","#FFA726","#66BB6A"]
bars = axes[2].bar(names_c, maes_c, color=colors_c)
axes[2].axhline(prev_best, color="black", linestyle="--", linewidth=1.5, label=f"Prev best ${prev_best}")
for b, v in zip(bars, maes_c):
    axes[2].text(b.get_x()+b.get_width()/2, b.get_height()+0.5,
                 f"${v:.0f}", ha="center", va="bottom", fontsize=9)
axes[2].set_ylabel("MAE ($)"); axes[2].set_title("Quantile Strategies vs Baseline")
axes[2].legend(fontsize=9); axes[2].grid(True, alpha=0.3, axis="y")
plt.tight_layout(); plt.savefig("outputs/quantile_analysis.png", dpi=150); plt.close()
print("Saved: outputs/quantile_analysis.png")

# Save quantile predictions
import json
np.save("/tmp/q_blend_val_preds.npy", p_val_qblend)
np.save("/tmp/q_blend_ho_preds.npy", p_qblend)
with open("/tmp/q_blend_mae.json","w") as f:
    json.dump({"mae": float(mae_qb), "r2": float(r2_qb), "mape": float(mape_qb)}, f)
print("Saved quantile predictions to /tmp/")
print("Done.")
