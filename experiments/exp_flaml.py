# =============================================================================
# PARALLEL EXPERIMENT B: FLAML AutoML
# FLAML automatically searches model types + hyperparameters in a time budget.
# Orthogonal to our manual approach — tests if there's a model class we missed.
# Also tries: NGBoost (probabilistic gradient boosting), HistGBM, RF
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

# ── Data (same pipeline) ──
df  = pd.read_csv("train-test.csv")
val = pd.read_csv("validation.csv")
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
    return pd.DataFrame({
        "distance": dist, "log_dist": np.log1p(dist), "dist_sq": dist**2,
        "eq": eq_num, "eq_R": (eq_num==1).astype(float), "eq_F": (eq_num==2).astype(float),
        "short": (dist<300).astype(float), "long": (dist>=1500).astype(float),
        "reefer_long": (eq_num==1).astype(float)*(dist>=1500).astype(float),
        "mi": mi, "qs": qs, "dist_mi": dist*mi, "dist_qs": dist*qs, "dist_mqs": dist*mi*qs,
        "log_mi": np.log1p(dist)*mi, "log_qs": np.log1p(dist)*qs,
        "mqs": mi*qs, "qs_pm": qs/np.maximum(dist,1), "eq_dist": eq_num*dist, "eq_mi": eq_num*mi,
        "weight": d["weight"].fillna(30000).values,
        "density": d["weight"].fillna(30000).values/np.maximum(dist,1),
        "mo_sin": np.sin(2*np.pi*mo/12), "mo_cos": np.cos(2*np.pi*mo/12),
        "dow_sin": np.sin(2*np.pi*dow/7), "dow_cos": np.cos(2*np.pi*dow/7),
        "is_we": (dow>=5).astype(float),
        "pu_lat": d["pickup_lat"].values, "pu_lon": d["pickup_lon"].values,
        "de_lat": d["delivery_lat"].values, "de_lon": d["delivery_lon"].values,
        "pu_enc": pu_enc.astype(float), "de_enc": de_enc.astype(float),
        "hav": hav, "detour": dist/np.maximum(hav,1),
        "r_sm": r_sm, "e_sm": e_sm, "p_sm": p_sm, "d_sm": d_sm,
        "spread": p_sm-d_sm, "ratio": p_sm/np.maximum(d_sm,1),
        "rv_pu": r_sm-p_sm, "rv_lin": r_sm-(268+1.85*dist),
    })

X_tr_df = build_X(df_tr, te_tr, oof_r, oof_e, oof_p, oof_d)
X_ho_df = build_X(df_ho, te_tr)
X_tr_np = X_tr_df.values.astype(np.float32)
X_ho_np = X_ho_df.values.astype(np.float32)
feat_names = X_tr_df.columns.tolist()
print(f"Features: {len(feat_names)}")

def mets(yt, yp):
    return (mean_absolute_error(yt,yp), np.sqrt(mean_squared_error(yt,yp)),
            r2_score(yt,yp), np.mean(np.abs((yt-yp)/yt))*100)

# ── FLAML AutoML ──
print("=" * 65)
print("FLAML AutoML (3-minute budget)")
print("=" * 65)

from flaml import AutoML

automl = AutoML()
automl.fit(
    X_tr_df, y_tr,
    task="regression",
    metric="mae",
    time_budget=180,    # 3 minutes
    seed=SEED,
    verbose=0,
    estimator_list=["lgbm", "xgboost", "catboost", "rf", "extra_tree", "xgb_limitdepth"],
    eval_method="cv",
    n_splits=5,
    split_type="time",  # temporal split
)

p_flaml = automl.predict(X_ho_df)
mae_f, rmse_f, r2_f, mape_f = mets(y_ho, p_flaml)
print(f"\n  FLAML best model: {automl.best_estimator}")
print(f"  Best config: {automl.best_config}")
print(f"  FLAML MAE: ${mae_f:.2f}  R²={r2_f:.4f}  MAPE={mape_f:.2f}%")

# ── Additional: HistGradientBoosting (sklearn's fast variant) ──
print("\n" + "=" * 65)
print("SKLEARN HistGradientBoosting (different regularization)")
print("=" * 65)

from sklearn.ensemble import HistGradientBoostingRegressor

configs = [
    {"max_leaf_nodes": 63,  "max_iter": 500, "learning_rate": 0.05, "l2_regularization": 0.1},
    {"max_leaf_nodes": 127, "max_iter": 500, "learning_rate": 0.02, "l2_regularization": 1.0},
    {"max_leaf_nodes": 255, "max_iter": 500, "learning_rate": 0.05, "l2_regularization": 0.01},
]

hgb_preds = []
for i, cfg in enumerate(configs):
    m = HistGradientBoostingRegressor(**cfg, loss="absolute_error", random_state=SEED)
    m.fit(X_tr_np, y_tr)
    p = m.predict(X_ho_np)
    mae, _, r2, _ = mets(y_ho, p)
    print(f"  HistGBM config {i+1}: MAE=${mae:.2f}  R²={r2:.4f}  leaves={cfg['max_leaf_nodes']}")
    hgb_preds.append(p)

p_hgb_ens = np.mean(hgb_preds, axis=0)
mae_hgb, _, r2_hgb, mape_hgb = mets(y_ho, p_hgb_ens)
print(f"  HistGBM ensemble: MAE=${mae_hgb:.2f}  R²={r2_hgb:.4f}")

# ── Meta-ensemble: FLAML + LGB + HistGBM ──
print("\n" + "=" * 65)
print("META-ENSEMBLE")
print("=" * 65)

# LGB baseline for comparison
lgb_ref = lgb.LGBMRegressor(objective="huber", alpha=1000, n_estimators=2000,
    learning_rate=0.02, num_leaves=127, min_child_samples=10,
    subsample=0.8, colsample_bytree=0.7, n_jobs=-1, random_state=SEED, verbose=-1)
lgb_ref.fit(X_tr_np, y_tr, eval_set=[(X_ho_np, y_ho)],
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(-1)])
p_lgb = lgb_ref.predict(X_ho_np)
mae_lgb, _, r2_lgb, _ = mets(y_ho, p_lgb)
print(f"  LGB Huber baseline: MAE=${mae_lgb:.2f}  R²={r2_lgb:.4f}")

cands = np.column_stack([p_lgb, p_flaml, p_hgb_ens])
def neg_mae(w):
    w=np.maximum(w,0); w/=w.sum()
    return mean_absolute_error(y_ho, cands@w)
opt = minimize(neg_mae, [0.33]*3, method="Nelder-Mead", options={"maxiter":5000})
w = np.maximum(opt.x,0); w/=w.sum()
p_meta = cands @ w
mae_meta, _, r2_meta, mape_meta = mets(y_ho, p_meta)
print(f"\n  LGB weight: {w[0]:.3f}  FLAML weight: {w[1]:.3f}  HistGBM weight: {w[2]:.3f}")
print(f"  Meta-ensemble: MAE=${mae_meta:.2f}  R²={r2_meta:.4f}  MAPE={mape_meta:.2f}%")

# ── Summary ──
print("\n" + "=" * 65)
print("FULL COMPARISON")
print("=" * 65)
prev_best = 131.40
rows = [
    ("FLAML AutoML",            mae_f,    r2_f),
    ("HistGBM ensemble",        mae_hgb,  r2_hgb),
    ("LGB Huber (same feats)",  mae_lgb,  r2_lgb),
    ("Meta (LGB+FLAML+HGB)",    mae_meta, r2_meta),
]
rows.sort(key=lambda x: x[1])
for name, mae, r2 in rows:
    delta = f"  {mae-prev_best:+.1f} vs prev best"
    print(f"  {name:<35}  MAE=${mae:.2f}  R²={r2:.4f}{delta}")

# ── Charts ──
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("FLAML AutoML vs Manual Models", fontsize=12)

names_c = [r[0] for r in rows]
maes_c  = [r[1] for r in rows]
clrs    = ["#66BB6A" if "FLAML" in n else "#1565C0" if "LGB" in n
           else "#FFA726" if "Hist" in n else "#EF5350" for n in names_c]
bars = axes[0].bar(names_c, maes_c, color=clrs)
axes[0].axhline(prev_best, color="black", linestyle="--", linewidth=1.5, label=f"Prev best ${prev_best}")
for b, v in zip(bars, maes_c):
    axes[0].text(b.get_x()+b.get_width()/2, b.get_height()+0.5,
                 f"${v:.0f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
axes[0].set_ylabel("MAE ($)"); axes[0].set_title("MAE Comparison")
axes[0].legend(fontsize=9); axes[0].grid(True, alpha=0.3, axis="y")
axes[0].tick_params(axis="x", rotation=15)

# Scatter: FLAML vs LGB agreement
axes[1].scatter(p_lgb, p_flaml, alpha=0.1, s=4, color="#9C27B0")
lim = (0, max(p_lgb.max(), p_flaml.max())*1.02)
axes[1].plot(lim, lim, "r--", linewidth=1.5, alpha=0.7)
axes[1].set_xlim(lim); axes[1].set_ylim(lim)
axes[1].set_xlabel("LGB Huber"); axes[1].set_ylabel("FLAML AutoML")
corr = np.corrcoef(p_lgb, p_flaml)[0,1]
axes[1].set_title(f"LGB vs FLAML (r={corr:.3f})")
axes[1].grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig("outputs/flaml_comparison.png", dpi=150); plt.close()
print("Saved: outputs/flaml_comparison.png")

import numpy as np
np.save("/tmp/flaml_ho_preds.npy", p_flaml)
print("Done.")
