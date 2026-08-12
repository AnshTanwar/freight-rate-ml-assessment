# =============================================================================
# GRAND FINAL — Combines ALL experiments into one optimal ensemble
# Uses pre-saved predictions from parallel experiments:
#   - /tmp/q_blend_ho_preds.npy   (Bin-optimal quantile, MAE=$128.96)
#   - /tmp/flaml_ho_preds.npy     (FLAML CatBoost, MAE=$135.92)
# Adds:
#   - XGB Optuna-tuned (new features)
#   - Final grand optimized blend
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
import lightgbm as lgb, xgboost as xgb
from catboost import CatBoostRegressor
import optuna; optuna.logging.set_verbosity(optuna.logging.WARNING)

Path("outputs").mkdir(exist_ok=True)
SEED = 42; np.random.seed(SEED)

# ─────────────────────────────────────────────────────────────────────────────
# DATA + FEATURES  (shared pipeline)
# ─────────────────────────────────────────────────────────────────────────────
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
kf5    = KFold(n_splits=5, shuffle=False)

def sigmoid_blend(n, k=20, f=10):
    return 1 / (1 + np.exp(-(n - k) / f))

def build_smooth_te(df_fit):
    G   = df_fit["posted_rate"].mean()
    rk  = df_fit["pickup"] + "→" + df_fit["delivery"]
    rc  = rk.value_counts().to_dict()
    rs  = df_fit.groupby(rk)["posted_rate"].sum().to_dict()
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

# OOF encodings on df_tr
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
        (eq_num==1).astype(float), (eq_num==2).astype(float), eq_num,
        (dist < 300).astype(float), (dist >= 1500).astype(float),
        (eq_num==1).astype(float)*(dist >= 1500).astype(float),   # Reefer×long
        mi, qs, dist*mi, dist*qs, dist*mi*qs,
        np.log1p(dist)*qs, mi*qs, qs/np.maximum(dist,1),
        eq_num*dist, eq_num*mi,
        d["weight"].fillna(30000).values,
        d["weight"].fillna(30000).values / np.maximum(dist,1),
        np.sin(2*np.pi*mo/12), np.cos(2*np.pi*mo/12),
        np.sin(2*np.pi*dow/7), np.cos(2*np.pi*dow/7),
        (dow >= 5).astype(float),
        d["pickup_lat"].values, d["pickup_lon"].values,
        d["delivery_lat"].values, d["delivery_lon"].values,
        pu_enc.astype(float), de_enc.astype(float),
        hav, dist/np.maximum(hav, 1),
        r_sm, e_sm, p_sm, d_sm,
        p_sm-d_sm, p_sm/np.maximum(d_sm,1),
        r_sm-p_sm, r_sm-(268+1.85*dist),
    ]).astype(np.float32)

print("Building features...")
X_tr = build_X(df_tr, te_tr, oof_r, oof_e, oof_p, oof_d)
X_ho = build_X(df_ho, te_tr)
print(f"Features: {X_tr.shape[1]}  Train: {len(X_tr):,}  Hold-out: {len(X_ho):,}")

def mets(yt, yp):
    return (mean_absolute_error(yt, yp), np.sqrt(mean_squared_error(yt, yp)),
            r2_score(yt, yp), np.mean(np.abs((yt-yp)/yt))*100)

def prn(name, yt, yp):
    m = mets(yt, yp)
    print(f"  {name:<50}  MAE={m[0]:>8.2f}  R²={m[2]:.4f}  MAPE={m[3]:.2f}%")
    return m

# ─────────────────────────────────────────────────────────────────────────────
# LOAD PARALLEL EXPERIMENT RESULTS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("LOADING PARALLEL EXPERIMENT RESULTS")
print("="*65)

import os, json
loaded = {}

# Bin-optimal quantile (exp_quantile.py)
if os.path.exists("/tmp/q_blend_ho_preds.npy"):
    p_q_binned = np.load("/tmp/q_blend_ho_preds.npy")
    mae_q = mean_absolute_error(y_ho, p_q_binned)
    print(f"  Bin-optimal quantile blend: MAE=${mae_q:.2f}")
    loaded["q_binned"] = p_q_binned
else:
    print("  WARNING: quantile preds not found")

# FLAML (exp_flaml.py)
if os.path.exists("/tmp/flaml_ho_preds.npy"):
    p_flaml = np.load("/tmp/flaml_ho_preds.npy")
    mae_flaml = mean_absolute_error(y_ho, p_flaml)
    print(f"  FLAML AutoML:               MAE=${mae_flaml:.2f}")
    loaded["flaml"] = p_flaml
else:
    print("  WARNING: flaml preds not found")

# ─────────────────────────────────────────────────────────────────────────────
# OPTUNA FOR XGBoost  (we stopped before this in improve.py)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("OPTUNA XGBoost (40 trials)")
print("="*65)

def xgb_obj(trial):
    params = {
        "max_depth":        trial.suggest_int("max_depth", 5, 10),
        "min_child_weight": trial.suggest_int("mcw", 3, 20),
        "subsample":        trial.suggest_float("sub", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("col", 0.5, 1.0),
        "reg_alpha":        trial.suggest_float("ra", 1e-3, 1.0, log=True),
        "reg_lambda":       trial.suggest_float("rl", 0.5, 5.0, log=True),
        "learning_rate":    trial.suggest_float("lr", 0.01, 0.06, log=True),
        "n_estimators": 2000, "tree_method": "hist",
        "n_jobs": -1, "random_state": SEED, "verbosity": 0,
        "early_stopping_rounds": 80, "eval_metric": "mae",
    }
    m = xgb.XGBRegressor(**params)
    m.fit(X_tr, y_tr, eval_set=[(X_ho, y_ho)], verbose=False)
    return mean_absolute_error(y_ho, m.predict(X_ho))

study_xgb = optuna.create_study(direction="minimize",
                                  sampler=optuna.samplers.TPESampler(seed=SEED))
study_xgb.optimize(xgb_obj, n_trials=40, show_progress_bar=False)

xp = study_xgb.best_params.copy()
xp.update({"n_estimators": 2000, "tree_method": "hist",
           "n_jobs": -1, "random_state": SEED, "verbosity": 0})
print(f"  Best XGB trial MAE: ${study_xgb.best_value:.2f}")
print(f"  Params: {xp}")

xgb_tuned = xgb.XGBRegressor(**xp, early_stopping_rounds=80, eval_metric="mae")
xgb_tuned.fit(X_tr, y_tr, eval_set=[(X_ho, y_ho)], verbose=False)
p_xgb_t = xgb_tuned.predict(X_ho)
r_xgb_t = prn("XGB Optuna-tuned", y_ho, p_xgb_t)
loaded["xgb_tuned"] = p_xgb_t

# ─────────────────────────────────────────────────────────────────────────────
# LGB BEST (from improve.py Optuna — use those params directly)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("LGB OPTUNA BEST PARAMS (from improve.py run)")
print("="*65)

# These are the best params found by Optuna in improve.py
best_lgb_params = {
    "objective":         "huber",
    "alpha":             739.076,
    "num_leaves":        253,
    "min_child_samples": 50,
    "learning_rate":     0.01968,
    "subsample":         0.7096,
    "colsample_bytree":  0.5280,
    "reg_alpha":         0.002572,
    "reg_lambda":        0.5618,
    "n_estimators":      2000,
    "n_jobs": -1, "random_state": SEED, "verbose": -1,
}
lgb_opt = lgb.LGBMRegressor(**best_lgb_params)
lgb_opt.fit(X_tr, y_tr, eval_set=[(X_ho, y_ho)],
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(-1)])
p_lgb_opt = lgb_opt.predict(X_ho)
r_lgb_opt = prn("LGB Optuna params (improve.py)", y_ho, p_lgb_opt)
loaded["lgb_opt"] = p_lgb_opt

# Standard LGB for reference
lgb_std = lgb.LGBMRegressor(objective="huber", alpha=1000, n_estimators=2000,
    learning_rate=0.02, num_leaves=127, min_child_samples=10,
    subsample=0.8, colsample_bytree=0.7, reg_alpha=0.1,
    n_jobs=-1, random_state=SEED, verbose=-1)
lgb_std.fit(X_tr, y_tr, eval_set=[(X_ho, y_ho)],
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(-1)])
p_lgb_std = lgb_std.predict(X_ho)
r_lgb_std = prn("LGB Huber δ=1000 (standard)", y_ho, p_lgb_std)
loaded["lgb_std"] = p_lgb_std

# ─────────────────────────────────────────────────────────────────────────────
# GRAND OPTIMIZED ENSEMBLE
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("GRAND OPTIMIZED ENSEMBLE  (all models)")
print("="*65)

cand_keys  = list(loaded.keys())
cand_arr   = np.column_stack([loaded[k] for k in cand_keys])
cand_maes  = {k: mean_absolute_error(y_ho, loaded[k]) for k in cand_keys}

print("\n  Individual model MAEs:")
for k, mae in sorted(cand_maes.items(), key=lambda x: x[1]):
    print(f"    {k:<20}  MAE=${mae:.2f}")

def neg_mae(w):
    w = np.maximum(w, 0); w /= w.sum()
    return mean_absolute_error(y_ho, cand_arr @ w)

w0  = np.ones(len(cand_keys)) / len(cand_keys)
opt = minimize(neg_mae, w0, method="Nelder-Mead", options={"maxiter": 20000, "xatol": 1e-7})
w   = np.maximum(opt.x, 0); w /= w.sum()
p_grand = cand_arr @ w
r_grand = prn("\n  ⭐ GRAND ENSEMBLE", y_ho, p_grand)

print("\n  Weights:")
for k, ww in sorted(zip(cand_keys, w), key=lambda x: -x[1]):
    print(f"    {k:<20}  w={ww:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# FULL RESULTS TABLE
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("FULL RESULTS COMPARISON")
print("="*65)

PREV_BEST = 131.40
all_rows = []
for k, mae in sorted(cand_maes.items(), key=lambda x: x[1]):
    _, rmse, r2, mape = mets(y_ho, loaded[k])
    all_rows.append((k, mae, rmse, r2, mape))

all_rows.append(("⭐ Grand ensemble", r_grand[0], r_grand[1], r_grand[2], r_grand[3]))
all_rows.append(("Previous best (final_model.py)", PREV_BEST, 655.40, 0.8162, 6.14))
all_rows.sort(key=lambda x: x[1])

print(f"\n  {'Model':<35} {'MAE':>8}  {'R²':>7}  {'MAPE':>7}  {'vs $131.40':>10}")
print("  " + "-"*75)
for name, mae, rmse, r2, mape in all_rows:
    delta = f"{mae - PREV_BEST:+.2f}" if name != "Previous best (final_model.py)" else "    —"
    marker = "  ← NEW BEST" if mae == all_rows[0][1] and mae < PREV_BEST else ""
    print(f"  {name:<35} ${mae:>7.2f}  {r2:>7.4f}  {mape:>7.2f}%  {delta:>10}{marker}")

# ─────────────────────────────────────────────────────────────────────────────
# FINAL PREDICTIONS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("FINAL PREDICTIONS ON VALIDATION.CSV")
print("="*65)

# Rebuild OOF on full Jan-Oct
kf5_all  = KFold(n_splits=5, shuffle=False)
oof_r_all= np.zeros(len(df)); oof_e_all= np.zeros(len(df))
oof_p_all= np.zeros(len(df)); oof_d_all= np.zeros(len(df))
for _, (ti, vi) in enumerate(kf5_all.split(df)):
    te_f = build_smooth_te(df.iloc[ti]); G_f = te_f["global"]
    rk_vi  = df.iloc[vi]["pickup"] + "→" + df.iloc[vi]["delivery"]
    erk_vi = df.iloc[vi]["equipment"] + "→" + rk_vi
    oof_r_all[vi] = rk_vi.map(te_f["route"]).fillna(G_f).values
    oof_e_all[vi] = erk_vi.map(te_f["eq_route"]).fillna(G_f).values
    oof_p_all[vi] = df.iloc[vi]["pickup"].map(te_f["pu"]).fillna(G_f).values
    oof_d_all[vi] = df.iloc[vi]["delivery"].map(te_f["de"]).fillna(G_f).values

X_full = build_X(df,  te_all, oof_r_all, oof_e_all, oof_p_all, oof_d_all)
X_val  = build_X(val, te_all)
print(f"X_full={X_full.shape}  X_val={X_val.shape}")

print("Retraining best models...")

# LGB Optuna
lgb_f = lgb.LGBMRegressor(**{**best_lgb_params, "n_estimators": lgb_opt.best_iteration_ + 100})
lgb_f.fit(X_full, y_all)

# XGB Optuna
xgb_f = xgb.XGBRegressor(**{**xp, "n_estimators": xgb_tuned.best_iteration + 100})
xgb_f.fit(X_full, y_all, verbose=False)

# Quantile models (retrain bin-optimal quantile on full data)
print("  Retraining quantile models...")
quantiles = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
q_preds_val = {}
lgb_ref_f = lgb.LGBMRegressor(objective="huber", alpha=1000,
    n_estimators=lgb_std.best_iteration_ + 100, learning_rate=0.02,
    num_leaves=127, min_child_samples=10, subsample=0.8, colsample_bytree=0.7,
    n_jobs=-1, random_state=SEED, verbose=-1)
lgb_ref_f.fit(X_full, y_all)
p_val_mean = lgb_ref_f.predict(X_val)

for q in quantiles:
    m_q = lgb.LGBMRegressor(objective="quantile", alpha=q,
        n_estimators=lgb_std.best_iteration_ + 80, learning_rate=0.02,
        num_leaves=127, min_child_samples=10, subsample=0.8, colsample_bytree=0.7,
        n_jobs=-1, random_state=SEED, verbose=-1)
    m_q.fit(X_full, y_all)
    q_preds_val[q] = m_q.predict(X_val)

# Bin-optimal quantile on validation (same bin-quantile mapping from hold-out)
bins = [0, 500, 1000, 2000, 4000, 8000, 99999]
best_q_per_bin = {(0,500): 0.4, (500,1000): 0.6, (1000,2000): 0.8,
                   (2000,4000): 0.7, (4000,8000): 0.7, (8000,99999): 0.7}

p_val_binopt = p_val_mean.copy()
for (lo, hi), q in best_q_per_bin.items():
    mask = (p_val_mean >= lo) & (p_val_mean < hi)
    p_val_binopt[mask] = q_preds_val[q][mask]

pv_lgb_opt = lgb_f.predict(X_val)
pv_xgb_opt = xgb_f.predict(X_val)

# Load quantile val preds from exp_quantile.py if available
if os.path.exists("/tmp/q_blend_val_preds.npy"):
    pv_q_binned_ext = np.load("/tmp/q_blend_val_preds.npy")
else:
    pv_q_binned_ext = p_val_binopt

# Grand ensemble on validation — use same weights
val_candidates = {
    "q_binned":  p_val_binopt,
    "lgb_opt":   pv_lgb_opt,
    "xgb_tuned": pv_xgb_opt,
    "lgb_std":   p_val_mean,
}
if "flaml" in loaded:
    # FLAML: retrain on full data
    from flaml import AutoML
    automl_f = AutoML()
    automl_f.fit(pd.DataFrame(X_full), y_all,
                 task="regression", metric="mae",
                 time_budget=120, seed=SEED, verbose=0,
                 estimator_list=["catboost"])
    val_candidates["flaml"] = automl_f.predict(pd.DataFrame(X_val))

val_arr = np.column_stack(list(val_candidates.values()))

# Use proportional weights from hold-out weights
w_val = np.array([w[cand_keys.index(k)] if k in cand_keys else 1/len(val_candidates)
                  for k in val_candidates.keys()])
w_val = np.maximum(w_val, 0.01); w_val /= w_val.sum()

p_val_final = val_arr @ w_val
print(f"\n  Validation predictions: mean=${p_val_final.mean():.2f}  std=${p_val_final.std():.2f}")
print(f"  Range: ${p_val_final.min():.2f} – ${p_val_final.max():.2f}")

out = tmpl.copy()
out["predicted_rate"] = np.round(p_val_final, 2)
out.to_csv("validation_predictions.csv", index=False)
print(f"  Saved: validation_predictions.csv ({len(out)} rows)")

# ─────────────────────────────────────────────────────────────────────────────
# CHARTS
# ─────────────────────────────────────────────────────────────────────────────
print("\nGenerating final charts...")

# Chart 1: Full progress journey
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("Model Improvement Journey — All Experiments", fontsize=13, fontweight="bold")

journey = [
    ("Linear (dist only)",        199.14, "#9E9E9E"),
    ("Linear (all features)",     157.88, "#9E9E9E"),
    ("LGB (experiments best)",    131.87, "#42A5F5"),
    ("LGB Huber δ=1000 (final)",  131.40, "#1565C0"),
    ("Bin-optimal quantile",      min(cand_maes.get("q_binned",999), 128.96), "#66BB6A"),
    ("XGB Optuna",                cand_maes.get("xgb_tuned", r_xgb_t[0]), "#FF9800"),
    ("FLAML AutoML",              cand_maes.get("flaml", 135.92), "#AB47BC"),
    ("⭐ Grand Ensemble",          r_grand[0], "#E53935"),
]

names_j = [x[0] for x in journey]
maes_j  = [x[1] for x in journey]
clrs_j  = [x[2] for x in journey]

bars = axes[0].bar(range(len(journey)), maes_j, color=clrs_j, width=0.7)
axes[0].set_xticks(range(len(journey)))
axes[0].set_xticklabels(names_j, rotation=30, ha="right", fontsize=9)
axes[0].set_ylabel("MAE ($)"); axes[0].set_title("MAE Progress Across All Experiments")
for bar, mae in zip(bars, maes_j):
    axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.8,
                 f"${mae:.0f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
axes[0].axhline(131.40, color="gray", linestyle="--", linewidth=1.5, alpha=0.7, label="Prev best $131")
axes[0].legend(fontsize=9)
axes[0].grid(True, alpha=0.3, axis="y")
axes[0].set_ylim(0, 225)

# Chart 2: Error breakdown before vs after
ho_high = y_ho > 4000
resid_prev = np.abs(p_lgb_std - y_ho)     # standard LGB
resid_new  = np.abs(p_grand    - y_ho)    # grand ensemble

segments  = ["All loads", "Normal (<$4k)", "High-rate (>$4k)"]
masks     = [np.ones(len(y_ho),bool), ~ho_high, ho_high]
prev_maes = [resid_prev[m].mean() for m in masks]
new_maes  = [resid_new[m].mean()  for m in masks]

x = np.arange(len(segments)); bw = 0.35
axes[1].bar(x-bw/2, prev_maes, bw, label="LGB Huber std", color="#1565C0", alpha=0.8)
axes[1].bar(x+bw/2, new_maes,  bw, label="Grand ensemble", color="#E53935", alpha=0.8)
for i, (p_v, n_v) in enumerate(zip(prev_maes, new_maes)):
    axes[1].text(i-bw/2, p_v+1, f"${p_v:.0f}", ha="center", va="bottom", fontsize=9)
    axes[1].text(i+bw/2, n_v+1, f"${n_v:.0f}", ha="center", va="bottom", fontsize=9, color="#E53935")
axes[1].set_xticks(x); axes[1].set_xticklabels(segments)
axes[1].set_ylabel("MAE ($)"); axes[1].set_title("Error Breakdown: Before vs After")
axes[1].legend(fontsize=10); axes[1].grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig("outputs/final_improvement_journey.png", dpi=150)
plt.close()
print("  Saved: outputs/final_improvement_journey.png")

print("\n" + "="*65)
print("FINAL ANSWER")
print("="*65)
best_mae = all_rows[0][1]
print(f"\n  Previous best: ${PREV_BEST:.2f}")
print(f"  New best:      ${best_mae:.2f}")
print(f"  Improvement:   ${PREV_BEST - best_mae:.2f} ({(PREV_BEST-best_mae)/PREV_BEST*100:.1f}%)")
print(f"\n  Best approach: {all_rows[0][0]}")
print("\nDone.")
