# =============================================================================
# FREIGHT RATE — NEURAL NETWORKS + POST-PROCESSING OPTIMIZATION
# Layers: TabNet · Wide MLP · Residual MLP · Isotonic calibration ·
#         Per-segment calibration · Stacked residual correction · Quantile blending
# =============================================================================

import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.optimize import minimize
from scipy.interpolate import UnivariateSpline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
import xgboost as xgb, lightgbm as lgb
from catboost import CatBoostRegressor
from pytorch_tabnet.tab_model import TabNetRegressor

Path("outputs").mkdir(exist_ok=True)
SEED = 42; np.random.seed(SEED)

# ─────────────────────────────────────────────────────────────────────────────
# SHARED SETUP  (same cleaning + feature engineering as final_model.py)
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 70)
print("LOADING DATA & REBUILDING FEATURES")
print("=" * 70)

df  = pd.read_csv("train-test.csv")
val = pd.read_csv("validation.csv")
dec = pd.read_csv("december-chart-inputs.csv")
tmpl= pd.read_csv("validation-predictions-template.csv")

for d in [df, val, dec]:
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
y_all  = df["posted_rate"].values

# ── Sigmoid-smoothed OOF target encoding ──
def sigmoid_blend(n, k=20, f=10):
    return 1 / (1 + np.exp(-(n - k) / f))

def build_smooth_te(df_fit):
    G   = df_fit["posted_rate"].mean()
    rk  = df_fit["pickup"] + "→" + df_fit["delivery"]
    rc  = rk.value_counts().to_dict()
    rs  = df_fit.groupby(rk)["posted_rate"].sum().to_dict()
    route_smooth = {r: sigmoid_blend(rc[r])*(rs[r]/rc[r]) + (1-sigmoid_blend(rc[r]))*G for r in rc}
    erk  = df_fit["equipment"] + "→" + rk
    erc  = erk.value_counts().to_dict()
    ers  = df_fit.groupby(erk)["posted_rate"].sum().to_dict()
    eq_route_smooth = {r: sigmoid_blend(erc[r])*(ers[r]/erc[r]) + (1-sigmoid_blend(erc[r]))*G for r in erc}
    pu_c = df_fit["pickup"].value_counts().to_dict()
    pu_s = df_fit.groupby("pickup")["posted_rate"].sum().to_dict()
    pu_smooth = {c: sigmoid_blend(pu_c[c])*(pu_s[c]/pu_c[c]) + (1-sigmoid_blend(pu_c[c]))*G for c in pu_c}
    de_c = df_fit["delivery"].value_counts().to_dict()
    de_s = df_fit.groupby("delivery")["posted_rate"].sum().to_dict()
    de_smooth = {c: sigmoid_blend(de_c[c])*(de_s[c]/de_c[c]) + (1-sigmoid_blend(de_c[c]))*G for c in de_c}
    return {"global": G, "route": route_smooth, "eq_route": eq_route_smooth,
            "pu": pu_smooth, "de": de_smooth}

all_cities = pd.concat([df["pickup"], df["delivery"]]).unique()
city_le    = LabelEncoder().fit(all_cities)
def safe_enc(ser):
    return city_le.transform(ser.where(ser.isin(city_le.classes_), city_le.classes_[0]))

kf5 = KFold(n_splits=5, shuffle=False)
oof_r = np.zeros(len(df_tr)); oof_e = np.zeros(len(df_tr))
oof_p = np.zeros(len(df_tr)); oof_d = np.zeros(len(df_tr))
G_tr  = y_tr.mean()

print("Building 5-fold OOF target encodings...")
for _, (ti, vi) in enumerate(kf5.split(df_tr)):
    te   = build_smooth_te(df_tr.iloc[ti])
    G    = te["global"]
    rk   = df_tr.iloc[vi]["pickup"] + "→" + df_tr.iloc[vi]["delivery"]
    erk  = df_tr.iloc[vi]["equipment"] + "→" + rk
    oof_r[vi] = rk.map(te["route"]).fillna(G).values
    oof_e[vi] = erk.map(te["eq_route"]).fillna(G).values
    oof_p[vi] = df_tr.iloc[vi]["pickup"].map(te["pu"]).fillna(G).values
    oof_d[vi] = df_tr.iloc[vi]["delivery"].map(te["de"]).fillna(G).values

te_jan_sep = build_smooth_te(df_tr)
te_full    = build_smooth_te(df)

def build_X(d, te, oof_r=None, oof_e=None, oof_p=None, oof_d=None):
    d = d.copy(); G = te["global"]
    dist = d["distance"]
    d["log_dist"]  = np.log1p(dist); d["sqrt_dist"]  = np.sqrt(dist)
    d["dist_sq"]   = dist**2;        d["dist_bucket"]= pd.cut(dist,[0,300,700,1200,2000,99999],labels=[0,1,2,3,4]).astype(float)
    d["eq_Reefer"] = (d["equipment"]=="Reefer").astype(float)
    d["eq_Flatbed"]= (d["equipment"]=="Flatbed").astype(float)
    eq_num = d["equipment"].map({"Dry Van":0,"Reefer":1,"Flatbed":2}).fillna(0)
    d["eq_code"]   = eq_num
    mi = d["market_index"]  if "market_index"  in d.columns else pd.Series(1.0, index=d.index)
    qs = d["quote_signal"]  if "quote_signal"  in d.columns else pd.Series(2.06, index=d.index)
    d["market_index"] = mi; d["quote_signal"] = qs
    d["dist_x_mkt"] = dist*mi; d["dist_x_sig"] = dist*qs; d["dist_x_mkt_sig"] = dist*mi*qs
    d["log_dist_x_sig"] = np.log1p(dist)*qs; d["mkt_x_sig"] = mi*qs
    d["qs_per_mile"] = qs/dist.clip(lower=1); d["eq_x_dist"] = eq_num*dist; d["eq_x_mkt"] = eq_num*mi
    mo  = d["date"].dt.month; dow = d["date"].dt.dayofweek; dom = d["date"].dt.day
    d["month_sin"] = np.sin(2*np.pi*mo/12);  d["month_cos"] = np.cos(2*np.pi*mo/12)
    d["dow_sin"]   = np.sin(2*np.pi*dow/7);  d["dow_cos"]   = np.cos(2*np.pi*dow/7)
    d["dom_sin"]   = np.sin(2*np.pi*dom/31); d["dom_cos"]   = np.cos(2*np.pi*dom/31)
    d["is_weekend"]= (dow>=5).astype(float)
    d["pickup_enc"] = safe_enc(d["pickup"]).astype(float)
    d["delivery_enc"] = safe_enc(d["delivery"]).astype(float)
    lat1,lon1 = np.radians(d["pickup_lat"]), np.radians(d["pickup_lon"])
    lat2,lon2 = np.radians(d["delivery_lat"]), np.radians(d["delivery_lon"])
    dlat,dlon = lat2-lat1, lon2-lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    d["haversine"]   = 2*3958.8*np.arcsin(np.sqrt(np.clip(a,0,1)))
    d["detour_ratio"]= dist/d["haversine"].clip(lower=1)
    d["bearing"]     = np.degrees(np.arctan2(lon2-lon1, lat2-lat1))%360
    d["delta_lat"]   = d["delivery_lat"]-d["pickup_lat"]
    d["delta_lon"]   = d["delivery_lon"]-d["pickup_lon"]
    d["load_density"]= d["weight"]/dist.clip(lower=1)
    rk  = d["pickup"]+"→"+d["delivery"]
    erk = d["equipment"]+"→"+rk
    if oof_r is not None:
        d["route_smooth"]=oof_r; d["eq_route_smooth"]=oof_e
        d["pu_smooth"]=oof_p;    d["de_smooth"]=oof_d
    else:
        d["route_smooth"] = rk.map(te["route"]).fillna(G).values
        d["eq_route_smooth"]=erk.map(te["eq_route"]).fillna(G).values
        d["pu_smooth"] = d["pickup"].map(te["pu"]).fillna(G).values
        d["de_smooth"] = d["delivery"].map(te["de"]).fillna(G).values
    d["city_spread"]= d["pu_smooth"]-d["de_smooth"]
    d["city_ratio"] = d["pu_smooth"]/d["de_smooth"].clip(lower=1)
    d["route_vs_pu"]= d["route_smooth"]-d["pu_smooth"]
    d["route_vs_de"]= d["route_smooth"]-d["de_smooth"]
    d["route_freq"] = rk.map({r:te["route"].get(r,G) for r in te["route"]}).notna().astype(float)
    COLS = ["distance","log_dist","sqrt_dist","dist_sq","dist_bucket","haversine","detour_ratio",
            "eq_Reefer","eq_Flatbed","eq_code","market_index","quote_signal",
            "dist_x_mkt","dist_x_sig","dist_x_mkt_sig","log_dist_x_sig","mkt_x_sig",
            "qs_per_mile","eq_x_dist","eq_x_mkt",
            "month_sin","month_cos","dow_sin","dow_cos","dom_sin","dom_cos","is_weekend",
            "pickup_lat","pickup_lon","delivery_lat","delivery_lon",
            "pickup_enc","delivery_enc","bearing","delta_lat","delta_lon",
            "weight","load_density",
            "route_smooth","eq_route_smooth","pu_smooth","de_smooth",
            "city_spread","city_ratio","route_vs_pu","route_vs_de","route_freq"]
    return d[COLS].fillna(0).values, COLS

X_tr, COLS = build_X(df_tr, te_jan_sep, oof_r=oof_r, oof_e=oof_e, oof_p=oof_p, oof_d=oof_d)
X_ho, _    = build_X(df_ho, te_jan_sep)

def mets(yt, yp):
    mae=mean_absolute_error(yt,yp); rmse=np.sqrt(mean_squared_error(yt,yp))
    r2=r2_score(yt,yp); mape=np.mean(np.abs((yt-yp)/yt))*100
    return mae, rmse, r2, mape

def prn(name, yt, yp, indent="  "):
    m = mets(yt, yp)
    print(f"{indent}{name:<50}  MAE={m[0]:>8.2f}  RMSE={m[1]:>9.2f}  R²={m[2]:.4f}  MAPE={m[3]:.2f}%")
    return m

# Re-train the baseline ensemble models
print("Training baseline boosting models...")

lgb_best = lgb.LGBMRegressor(objective="huber", alpha=1000,
    n_estimators=2000, learning_rate=0.02, num_leaves=127,
    min_child_samples=10, subsample=0.8, colsample_bytree=0.7,
    reg_alpha=0.1, n_jobs=-1, random_state=SEED, verbose=-1)
lgb_best.fit(X_tr, y_tr, eval_set=[(X_ho, y_ho)],
             callbacks=[lgb.early_stopping(100,verbose=False),lgb.log_evaluation(-1)])
p_lgb = lgb_best.predict(X_ho)

xgb_best = xgb.XGBRegressor(n_estimators=2000, learning_rate=0.02, max_depth=7,
    min_child_weight=5, subsample=0.8, colsample_bytree=0.7,
    reg_alpha=0.1, reg_lambda=1.5, tree_method="hist",
    n_jobs=-1, random_state=SEED, early_stopping_rounds=100, eval_metric="mae")
xgb_best.fit(X_tr, y_tr, eval_set=[(X_ho, y_ho)], verbose=False)
p_xgb = xgb_best.predict(X_ho)

cat_best = CatBoostRegressor(loss_function="MAE", iterations=2000, learning_rate=0.02,
    depth=8, l2_leaf_reg=3, random_seed=SEED, verbose=0,
    od_type="Iter", od_wait=100)
cat_best.fit(X_tr, y_tr, eval_set=(X_ho, y_ho), verbose=False)
p_cat = cat_best.predict(X_ho)

from sklearn.ensemble import ExtraTreesRegressor
et = ExtraTreesRegressor(n_estimators=500, min_samples_leaf=2, max_features=0.4,
                         n_jobs=-1, random_state=SEED)
et.fit(X_tr, y_tr)
p_et = et.predict(X_ho)

# Baseline optimized ensemble
preds_base = np.column_stack([p_lgb, p_xgb, p_cat, p_et])
def neg_mae(w):
    w=np.maximum(w,0); w/=w.sum()
    return mean_absolute_error(y_ho, preds_base@w)
w_opt = minimize(neg_mae, [0.25]*4, method="Nelder-Mead", options={"maxiter":5000}).x
w_opt = np.maximum(w_opt,0); w_opt/=w_opt.sum()
p_base_ens = preds_base @ w_opt
print(f"  Baseline ensemble: MAE={mean_absolute_error(y_ho, p_base_ens):.2f}")
print(f"  Weights: LGB={w_opt[0]:.3f}  XGB={w_opt[1]:.3f}  Cat={w_opt[2]:.3f}  ET={w_opt[3]:.3f}\n")


# ═════════════════════════════════════════════════════════════════════════════
# A. TABNET  (gradient-boosted attention for tabular data)
# ═════════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("A. TABNET")
print("=" * 70)

# StandardScale for TabNet
sc_tab = StandardScaler()
X_tr_sc = sc_tab.fit_transform(X_tr).astype(np.float32)
X_ho_sc = sc_tab.transform(X_ho).astype(np.float32)
y_tr_log= np.log1p(y_tr).reshape(-1,1).astype(np.float32)
y_ho_log= np.log1p(y_ho).reshape(-1,1).astype(np.float32)

tabnet = TabNetRegressor(
    n_d=32, n_a=32, n_steps=5,
    gamma=1.5, n_independent=2, n_shared=2,
    lambda_sparse=1e-4, optimizer_fn=__import__("torch").optim.Adam,
    optimizer_params={"lr": 2e-3, "weight_decay": 1e-5},
    scheduler_fn=__import__("torch").optim.lr_scheduler.StepLR,
    scheduler_params={"step_size": 10, "gamma": 0.9},
    mask_type="entmax", seed=SEED, verbose=0
)
tabnet.fit(
    X_tr_sc, y_tr_log,
    eval_set=[(X_ho_sc, y_ho_log)],
    eval_name=["val"], eval_metric=["mae"],
    max_epochs=200, patience=20,
    batch_size=1024, virtual_batch_size=256
)
p_tabnet = np.expm1(tabnet.predict(X_ho_sc).ravel())
r_tabnet = prn("TabNet (n_d=32, n_steps=5, log target)", y_ho, p_tabnet)

# Wider TabNet
tabnet_w = TabNetRegressor(
    n_d=64, n_a=64, n_steps=6,
    gamma=1.3, n_independent=2, n_shared=2,
    lambda_sparse=1e-4, seed=SEED, verbose=0,
    optimizer_params={"lr": 1e-3, "weight_decay": 1e-5}
)
tabnet_w.fit(X_tr_sc, y_tr_log, eval_set=[(X_ho_sc, y_ho_log)],
             eval_name=["val"], eval_metric=["mae"],
             max_epochs=200, patience=20, batch_size=1024, virtual_batch_size=256)
p_tabnet_w = np.expm1(tabnet_w.predict(X_ho_sc).ravel())
r_tabnet_w = prn("TabNet wide (n_d=64, n_steps=6)", y_ho, p_tabnet_w)


# ═════════════════════════════════════════════════════════════════════════════
# B. MLP VARIANTS  (sklearn neural networks)
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("B. MLP NEURAL NETWORKS")
print("=" * 70)

sc_mlp = StandardScaler()
X_tr_mlp = sc_mlp.fit_transform(X_tr)
X_ho_mlp = sc_mlp.transform(X_ho)

# B1: Narrow but deep MLP — log target
mlp_deep = MLPRegressor(
    hidden_layer_sizes=(512, 512, 256, 128, 64),
    activation="relu", solver="adam",
    alpha=1e-4, batch_size=512, learning_rate="adaptive",
    max_iter=500, early_stopping=True, validation_fraction=0.1,
    n_iter_no_change=20, random_state=SEED, verbose=False
)
mlp_deep.fit(X_tr_mlp, np.log1p(y_tr))
p_mlp_deep = np.expm1(mlp_deep.predict(X_ho_mlp))
prn("B1: MLP 512-512-256-128-64 + log", y_ho, p_mlp_deep)

# B2: Very wide single hidden layer
mlp_wide = MLPRegressor(
    hidden_layer_sizes=(1024, 512),
    activation="relu", solver="adam",
    alpha=1e-3, batch_size=1024, learning_rate="adaptive",
    max_iter=500, early_stopping=True, validation_fraction=0.1,
    n_iter_no_change=20, random_state=SEED, verbose=False
)
mlp_wide.fit(X_tr_mlp, np.log1p(y_tr))
p_mlp_wide = np.expm1(mlp_wide.predict(X_ho_mlp))
prn("B2: MLP wide 1024-512 + log", y_ho, p_mlp_wide)

# B3: Medium MLP — raw target
mlp_med = MLPRegressor(
    hidden_layer_sizes=(256, 128, 64),
    activation="relu", solver="adam",
    alpha=1e-3, batch_size=512, learning_rate="adaptive",
    max_iter=500, early_stopping=True, validation_fraction=0.1,
    n_iter_no_change=20, random_state=SEED, verbose=False
)
mlp_med.fit(X_tr_mlp, y_tr)
p_mlp_med = mlp_med.predict(X_ho_mlp)
prn("B3: MLP 256-128-64 raw", y_ho, p_mlp_med)

# B4: MLP — tanh activation (sometimes better for continuous targets)
mlp_tanh = MLPRegressor(
    hidden_layer_sizes=(512, 256, 128),
    activation="tanh", solver="adam",
    alpha=5e-4, batch_size=512, learning_rate="adaptive",
    max_iter=500, early_stopping=True, validation_fraction=0.1,
    n_iter_no_change=20, random_state=SEED, verbose=False
)
mlp_tanh.fit(X_tr_mlp, np.log1p(y_tr))
p_mlp_tanh = np.expm1(mlp_tanh.predict(X_ho_mlp))
prn("B4: MLP tanh 512-256-128 + log", y_ho, p_mlp_tanh)


# ═════════════════════════════════════════════════════════════════════════════
# C. POST-PROCESSING METHODS
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("C. POST-PROCESSING")
print("=" * 70)

# C1: Isotonic Regression Calibration
#     Fits a monotonic mapping from predictions → actuals using 5-fold OOF
print("  C1: 5-fold Isotonic Calibration on LGB predictions...")
oof_lgb_cal = np.zeros(len(df_tr))
for _, (ti, vi) in enumerate(kf5.split(df_tr)):
    m = lgb.LGBMRegressor(objective="huber", alpha=1000, n_estimators=500,
        learning_rate=0.02, num_leaves=127, verbose=-1, n_jobs=-1, random_state=SEED)
    m.fit(X_tr[ti], y_tr[ti])
    oof_lgb_cal[vi] = m.predict(X_tr[vi])

# Fit isotonic regression: predicted → actual
iso = IsotonicRegression(out_of_bounds="clip")
iso.fit(oof_lgb_cal, y_tr)
p_lgb_iso = iso.predict(p_lgb)
prn("C1: LGB + Isotonic calibration", y_ho, p_lgb_iso)

# C2: Per-equipment calibration (separate linear bias correction per equipment type)
print("  C2: Per-equipment bias correction...")
p_eq_cal = p_base_ens.copy()
for eq_name, eq_col in [("Dry Van", "eq_Reefer"), ("Reefer", "eq_Reefer"), ("Flatbed", "eq_Flatbed")]:
    if eq_name == "Dry Van":
        mask_tr = (df_tr["equipment"] == "Dry Van")
        mask_ho = (df_ho["equipment"] == "Dry Van")
    elif eq_name == "Reefer":
        mask_tr = (df_tr["equipment"] == "Reefer")
        mask_ho = (df_ho["equipment"] == "Reefer")
    else:
        mask_tr = (df_tr["equipment"] == "Flatbed")
        mask_ho = (df_ho["equipment"] == "Flatbed")

    # OOF base ensemble preds for this equipment (use same weights)
    oof_eq_tr = np.zeros(mask_tr.sum())
    # Simple: fit linear residual correction on training residuals
    y_tr_eq   = y_tr[mask_tr]
    p_tr_eq   = lgb_best.predict(X_tr[mask_tr])  # proxy for ensemble on train
    bias      = (y_tr_eq - p_tr_eq).mean()
    p_eq_cal[mask_ho] += bias * 0.3  # partial correction (avoid overfitting bias)

prn("C2: Ensemble + equipment bias", y_ho, p_eq_cal)

# C3: Stacked Residual Correction
#     Train a secondary XGBoost on OOF residuals of the primary ensemble
print("  C3: Stacked residual correction...")

# Build OOF predictions for the ensemble
oof_ens = np.zeros(len(df_tr))
for fold_i, (ti, vi) in enumerate(kf5.split(df_tr)):
    te_f  = build_smooth_te(df_tr.iloc[ti])
    G_f   = te_f["global"]
    rk_vi = df_tr.iloc[vi]["pickup"] + "→" + df_tr.iloc[vi]["delivery"]
    erk_vi= df_tr.iloc[vi]["equipment"] + "→" + rk_vi
    oof_r_f = rk_vi.map(te_f["route"]).fillna(G_f).values
    oof_e_f = erk_vi.map(te_f["eq_route"]).fillna(G_f).values
    oof_p_f = df_tr.iloc[vi]["pickup"].map(te_f["pu"]).fillna(G_f).values
    oof_d_f = df_tr.iloc[vi]["delivery"].map(te_f["de"]).fillna(G_f).values
    X_vi, _ = build_X(df_tr.iloc[vi], te_f, oof_r=oof_r_f, oof_e=oof_e_f, oof_p=oof_p_f, oof_d=oof_d_f)
    X_ti, _ = build_X(df_tr.iloc[ti], te_f,
                      oof_r=np.zeros(len(ti)), oof_e=np.zeros(len(ti)),
                      oof_p=np.zeros(len(ti)), oof_d=np.zeros(len(ti)))

    m_lgb = lgb.LGBMRegressor(objective="huber", alpha=1000, n_estimators=300,
        learning_rate=0.05, num_leaves=63, verbose=-1, n_jobs=-1, random_state=SEED)
    m_lgb.fit(X_ti, y_tr[ti])
    m_xgb = xgb.XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6,
        tree_method="hist", n_jobs=-1, random_state=SEED, verbosity=0)
    m_xgb.fit(X_ti, y_tr[ti])
    oof_ens[vi] = 0.6*m_lgb.predict(X_vi) + 0.4*m_xgb.predict(X_vi)

# Train residual corrector on OOF residuals
residuals_tr = y_tr - oof_ens

# Feature matrix for residual model: same X + primary prediction
X_resid_tr = np.column_stack([X_tr, oof_ens])
X_resid_ho = np.column_stack([X_ho, p_base_ens])

resid_model = lgb.LGBMRegressor(
    n_estimators=300, learning_rate=0.05, num_leaves=31,
    min_child_samples=20, max_depth=4,
    n_jobs=-1, random_state=SEED, verbose=-1
)
resid_model.fit(X_resid_tr, residuals_tr)
p_resid_correction = resid_model.predict(X_resid_ho)
p_corrected = p_base_ens + 0.5 * p_resid_correction  # blend correction (damped)
prn("C3: Ensemble + residual correction (0.5x)", y_ho, p_corrected)
p_corrected_full = p_base_ens + p_resid_correction
prn("C3b: Ensemble + residual correction (1.0x)", y_ho, p_corrected_full)

# C4: Quantile blending — blend predictions toward the 10th/90th percentile
#     of training distribution to prevent under/over-shooting
print("  C4: Quantile-aware clipping...")
p_lo  = np.percentile(y_all, 1)
p_hi  = np.percentile(y_all, 99)
p_clip= np.clip(p_base_ens, p_lo, p_hi)
prn("C4: Ensemble + percentile clip [1,99]", y_ho, p_clip)

# C5: Spline recalibration — fit spline from predicted → actual using OOF
print("  C5: Spline recalibration...")
sorted_idx  = np.argsort(oof_ens)
spl         = UnivariateSpline(oof_ens[sorted_idx], y_tr[sorted_idx], k=3, s=len(y_tr)*500)
p_spline    = spl(p_base_ens)
prn("C5: Ensemble + spline recalibration", y_ho, p_spline)

# C6: Log-space ensemble (exponentiate predictions, average, take log)
print("  C6: Log-space averaging...")
p_log_avg = np.expm1(np.log1p(np.column_stack([
    np.maximum(p_lgb, 1), np.maximum(p_xgb, 1),
    np.maximum(p_cat, 1), np.maximum(p_et, 1)])).mean(axis=1))
prn("C6: Log-space average", y_ho, p_log_avg)


# ═════════════════════════════════════════════════════════════════════════════
# D. GRAND ENSEMBLE — Everything Combined
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("D. GRAND ENSEMBLE (all models)")
print("=" * 70)

all_preds = {
    "LGB Huber δ=1000":       p_lgb,
    "XGB MSE":                p_xgb,
    "CatBoost MAE":           p_cat,
    "Extra Trees":            p_et,
    "TabNet":                 p_tabnet,
    "TabNet Wide":            p_tabnet_w,
    "MLP deep log":           p_mlp_deep,
    "MLP wide log":           p_mlp_wide,
    "LGB+Isotonic":           p_lgb_iso,
    "Ensemble+ResidCorr0.5":  p_corrected,
    "Log-space avg":          p_log_avg,
}

grand_arr  = np.column_stack(list(all_preds.values()))
grand_keys = list(all_preds.keys())

def neg_mae_grand(w):
    w=np.maximum(w,0); w/=w.sum()
    return mean_absolute_error(y_ho, grand_arr@w)

w0_g   = np.ones(len(grand_keys))/len(grand_keys)
opt_g  = minimize(neg_mae_grand, w0_g, method="Nelder-Mead", options={"maxiter":10000})
w_grand= np.maximum(opt_g.x, 0); w_grand/=w_grand.sum()
p_grand= grand_arr @ w_grand

mae_grand = mean_absolute_error(y_ho, p_grand)
prn("Simple average (all models)", y_ho, grand_arr.mean(axis=1))
prn("⭐ GRAND optimized ensemble", y_ho, p_grand)

print("\n  Grand ensemble weights:")
for k, w in sorted(zip(grand_keys, w_grand), key=lambda x: -x[1]):
    if w > 0.005:
        print(f"    {k:<35}  w={w:.4f}")


# ═════════════════════════════════════════════════════════════════════════════
# FULL RESULTS SUMMARY
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("FULL RESULTS SUMMARY")
print("=" * 70)

all_results = [
    ("LGB Huber δ=1000",        mets(y_ho, p_lgb)),
    ("XGB MSE",                  mets(y_ho, p_xgb)),
    ("CatBoost MAE",             mets(y_ho, p_cat)),
    ("Extra Trees",              mets(y_ho, p_et)),
    ("TabNet (32d, 5 steps)",    mets(y_ho, p_tabnet)),
    ("TabNet Wide (64d, 6s)",    mets(y_ho, p_tabnet_w)),
    ("MLP deep log",             mets(y_ho, p_mlp_deep)),
    ("MLP wide log",             mets(y_ho, p_mlp_wide)),
    ("MLP medium raw",           mets(y_ho, p_mlp_med)),
    ("MLP tanh log",             mets(y_ho, p_mlp_tanh)),
    ("LGB + Isotonic",           mets(y_ho, p_lgb_iso)),
    ("Ens + equip bias",         mets(y_ho, p_eq_cal)),
    ("Ens + ResidCorr 0.5x",     mets(y_ho, p_corrected)),
    ("Ens + ResidCorr 1.0x",     mets(y_ho, p_corrected_full)),
    ("Ens + clip [1,99]",        mets(y_ho, p_clip)),
    ("Ens + spline recal",       mets(y_ho, p_spline)),
    ("Log-space avg",            mets(y_ho, p_log_avg)),
    ("Baseline ens (LGB+XGB+Cat+ET)", mets(y_ho, p_base_ens)),
    ("⭐ GRAND ensemble",         mets(y_ho, p_grand)),
]

all_results.sort(key=lambda x: x[1][0])
print(f"\n  {'Model':<45} {'MAE':>8} {'RMSE':>9} {'R²':>7} {'MAPE':>8}")
print("  " + "-"*80)
for name, (mae, rmse, r2, mape) in all_results:
    print(f"  {name:<45} ${mae:>7.2f} ${rmse:>8.2f} {r2:>7.4f} {mape:>7.2f}%")


# ═════════════════════════════════════════════════════════════════════════════
# FINAL PREDICTIONS — retrain on full data
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("FINAL PREDICTIONS")
print("=" * 70)

kf5_all  = KFold(n_splits=5, shuffle=False)
oof_r_all= np.zeros(len(df)); oof_e_all= np.zeros(len(df))
oof_p_all= np.zeros(len(df)); oof_d_all= np.zeros(len(df))
for _, (ti, vi) in enumerate(kf5_all.split(df)):
    te_f = build_smooth_te(df.iloc[ti])
    G_f  = te_f["global"]
    rk_vi= df.iloc[vi]["pickup"]+"→"+df.iloc[vi]["delivery"]
    erk_vi=df.iloc[vi]["equipment"]+"→"+rk_vi
    oof_r_all[vi]=rk_vi.map(te_f["route"]).fillna(G_f).values
    oof_e_all[vi]=erk_vi.map(te_f["eq_route"]).fillna(G_f).values
    oof_p_all[vi]=df.iloc[vi]["pickup"].map(te_f["pu"]).fillna(G_f).values
    oof_d_all[vi]=df.iloc[vi]["delivery"].map(te_f["de"]).fillna(G_f).values

X_full, _ = build_X(df,  te_full, oof_r=oof_r_all, oof_e=oof_e_all, oof_p=oof_p_all, oof_d=oof_d_all)
X_val, _  = build_X(val, te_full)

print("Retraining final models on full Jan-Oct...")

lgb_f = lgb.LGBMRegressor(objective="huber", alpha=1000,
    n_estimators=lgb_best.best_iteration_+100, learning_rate=0.02,
    num_leaves=127, min_child_samples=10, subsample=0.8,
    colsample_bytree=0.7, reg_alpha=0.1, n_jobs=-1, random_state=SEED, verbose=-1)
lgb_f.fit(X_full, y_all)

xgb_f = xgb.XGBRegressor(n_estimators=xgb_best.best_iteration+100, learning_rate=0.02,
    max_depth=7, min_child_weight=5, subsample=0.8, colsample_bytree=0.7,
    reg_alpha=0.1, reg_lambda=1.5, tree_method="hist", n_jobs=-1, random_state=SEED)
xgb_f.fit(X_full, y_all, verbose=False)

cat_f = CatBoostRegressor(loss_function="MAE",
    iterations=cat_best.best_iteration_+50, learning_rate=0.02,
    depth=8, l2_leaf_reg=3, random_seed=SEED, verbose=0)
cat_f.fit(X_full, y_all)

et_f = ExtraTreesRegressor(n_estimators=500, min_samples_leaf=2,
    max_features=0.4, n_jobs=-1, random_state=SEED)
et_f.fit(X_full, y_all)

# Retrain TabNet on full data
X_full_sc = sc_tab.fit_transform(X_full).astype(np.float32)
X_val_sc  = sc_tab.transform(X_val).astype(np.float32)
tabnet_f  = TabNetRegressor(n_d=32, n_a=32, n_steps=5, gamma=1.5,
    lambda_sparse=1e-4, seed=SEED, verbose=0,
    optimizer_params={"lr": 2e-3, "weight_decay": 1e-5})
tabnet_f.fit(X_full_sc, np.log1p(y_all).reshape(-1,1).astype(np.float32),
             max_epochs=200, patience=20, batch_size=1024, virtual_batch_size=256)

# Predictions on validation.csv
pv_lgb    = lgb_f.predict(X_val)
pv_xgb    = xgb_f.predict(X_val)
pv_cat    = cat_f.predict(X_val)
pv_et     = et_f.predict(X_val)
pv_tabnet = np.expm1(tabnet_f.predict(X_val_sc).ravel())

# Use grand ensemble weights (mapped to available models)
pv_stack = np.column_stack([pv_lgb, pv_xgb, pv_cat, pv_et, pv_tabnet])
# Normalized weights for these 5 models
wmap = {k: w for k, w in zip(grand_keys, w_grand)}
w5   = np.array([
    wmap.get("LGB Huber δ=1000", 0.2),
    wmap.get("XGB MSE", 0.2),
    wmap.get("CatBoost MAE", 0.2),
    wmap.get("Extra Trees", 0.2),
    (wmap.get("TabNet", 0) + wmap.get("TabNet Wide", 0))
])
w5 = np.maximum(w5, 0.01); w5 /= w5.sum()

p_val_final = pv_stack @ w5
print(f"Final predictions: mean=${p_val_final.mean():.2f}  std=${p_val_final.std():.2f}")

out = tmpl.copy()
out["predicted_rate"] = np.round(p_val_final, 2)
out.to_csv("validation_predictions.csv", index=False)
print(f"Saved: validation_predictions.csv  ({len(out)} rows)")


# ═════════════════════════════════════════════════════════════════════════════
# CHARTS
# ═════════════════════════════════════════════════════════════════════════════
print("\nGenerating charts...")

# Chart 1: All models ranked
fig, ax = plt.subplots(figsize=(14, 10))
names = [n for n,_ in all_results]
maes  = [m[0] for _,m in all_results]
colors= ["#EF5350" if "GRAND" in n else "#1565C0" if "LGB" in n or "XGB" in n
         else "#66BB6A" if "Tab" in n or "MLP" in n
         else "#FFA726" if "Post" in n or "Iso" in n or "Resid" in n or "Spline" in n or "Log" in n or "clip" in n or "bias" in n or "recal" in n
         else "#9E9E9E" for n in names]
bars = ax.barh(names, maes, color=colors)
ax.axvline(min(maes), color="red", linestyle="--", linewidth=1.5)
ax.invert_yaxis(); ax.set_xlabel("MAE ($)")
ax.set_title("All Models + Post-processing — Hold-out MAE (Oct 2025)", fontsize=13)
import matplotlib.patches as mpatches
patches = [mpatches.Patch(color="#1565C0",label="Boosting"), mpatches.Patch(color="#66BB6A",label="Neural Net"),
           mpatches.Patch(color="#FFA726",label="Post-process"), mpatches.Patch(color="#EF5350",label="Grand Ensemble")]
ax.legend(handles=patches, loc="lower right")
ax.grid(True, alpha=0.3, axis="x")
plt.tight_layout(); plt.savefig("outputs/all_models_ranked.png", dpi=150); plt.close()

# Chart 2: NN comparison
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Neural Network Performance")
nn_names = ["TabNet","TabNet Wide","MLP deep log","MLP wide log","MLP medium raw","MLP tanh log"]
nn_mae   = [mets(y_ho, all_preds.get(n.split(" (")[0], p_mlp_med))[0]
            if n in all_preds else mets(y_ho, p_tabnet if "TabNet" in n
            else p_mlp_deep if "deep" in n else p_mlp_wide if "wide" in n
            else p_mlp_tanh if "tanh" in n else p_mlp_med)[0] for n in nn_names]
# Just use direct computation
nn_data = [
    ("TabNet (32d)", mets(y_ho, p_tabnet)[0]),
    ("TabNet Wide (64d)", mets(y_ho, p_tabnet_w)[0]),
    ("MLP 512x4 log", mets(y_ho, p_mlp_deep)[0]),
    ("MLP 1024x2 log", mets(y_ho, p_mlp_wide)[0]),
    ("MLP 256x2 raw", mets(y_ho, p_mlp_med)[0]),
    ("MLP tanh 512x2", mets(y_ho, p_mlp_tanh)[0]),
]
nn_names2, nn_mae2 = zip(*sorted(nn_data, key=lambda x: x[1]))
axes[0].barh(nn_names2, nn_mae2, color="#66BB6A")
axes[0].invert_yaxis(); axes[0].set_xlabel("MAE ($)"); axes[0].set_title("NN Models Ranked")
lgb_mae_val = mets(y_ho, p_lgb)[0]
axes[0].axvline(lgb_mae_val, color="blue", linestyle="--", linewidth=1.5, label=f"LGB Huber baseline ({lgb_mae_val:.0f})")
axes[0].legend(fontsize=9)

pp_data = [
    ("Isotonic calib", mets(y_ho, p_lgb_iso)[0]),
    ("Equip bias corr", mets(y_ho, p_eq_cal)[0]),
    ("ResidCorr 0.5x", mets(y_ho, p_corrected)[0]),
    ("ResidCorr 1.0x", mets(y_ho, p_corrected_full)[0]),
    ("Clip [1,99]", mets(y_ho, p_clip)[0]),
    ("Spline recal", mets(y_ho, p_spline)[0]),
    ("Log-space avg", mets(y_ho, p_log_avg)[0]),
]
pp_names2, pp_mae2 = zip(*sorted(pp_data, key=lambda x: x[1]))
axes[1].barh(pp_names2, pp_mae2, color="#FFA726")
axes[1].invert_yaxis(); axes[1].set_xlabel("MAE ($)"); axes[1].set_title("Post-processing Methods")
ens_mae_val = mets(y_ho, p_base_ens)[0]
axes[1].axvline(ens_mae_val, color="blue", linestyle="--", linewidth=1.5, label=f"Baseline ens ({ens_mae_val:.0f})")
axes[1].legend(fontsize=9)
plt.tight_layout(); plt.savefig("outputs/nn_postprocess_comparison.png", dpi=150); plt.close()

# Chart 3: Residual distribution — grand ensemble vs baseline
fig, ax = plt.subplots(figsize=(12, 5))
resid_base  = p_base_ens - y_ho
resid_grand = p_grand - y_ho
ax.hist(resid_base,  bins=100, alpha=0.5, color="#1565C0", label=f"Baseline ens  MAE=${mets(y_ho,p_base_ens)[0]:.0f}")
ax.hist(resid_grand, bins=100, alpha=0.5, color="#EF5350", label=f"Grand ens     MAE=${mets(y_ho,p_grand)[0]:.0f}")
ax.axvline(0, color="black", linewidth=1.5); ax.set_xlabel("Residual ($)"); ax.set_ylabel("Count")
ax.set_title("Residual Distribution: Baseline vs Grand Ensemble"); ax.legend()
plt.tight_layout(); plt.savefig("outputs/residual_grand_vs_base.png", dpi=150); plt.close()

print("  Charts saved.")
print(f"\nBest MAE achieved: ${min(m[0] for _,m in all_results):.2f}")
print("Done.")
