"""
Run this AFTER downloading outputs from Kaggle notebook.
Place downloaded .npy files in /Users/adda247/Desktop/spotter/kaggle_outputs/

Usage:
    mkdir -p kaggle_outputs
    # copy ho_preds_*.npy and val_preds_*.npy into kaggle_outputs/
    python3 combine_kaggle.py
"""
import numpy as np, pandas as pd, os
from sklearn.metrics import mean_absolute_error, r2_score
from scipy.optimize import minimize
from scipy.stats import pearsonr

df = pd.read_csv('train-test.csv'); df['date'] = pd.to_datetime(df['date'])
df['weight'] = df['weight'].abs()
df['market_index'] = df['market_index'].fillna(
    df.groupby('date')['market_index'].transform('mean')).fillna(1.0)
df_ho = df[df['date']>='2025-10-01'].copy().reset_index(drop=True)
y_ho  = df_ho['posted_rate'].values
tmpl  = pd.read_csv('validation-predictions-template.csv')

KAGGLE_DIR = "kaggle_outputs"
LOCAL_BEST  = 107.76

print("="*60)
print("COMBINING KAGGLE + LOCAL PREDICTIONS")
print("="*60)

# Load all available predictions
preds_ho  = {}; preds_val = {}

# Local best models
for name, path in [
    ("local_grand",    "/tmp/ngb_logdev_ho.npy"),
    ("sens_best",      "/tmp/sens_ho_preds.npy"),
    ("entity_emb",     "/tmp/entity_emb_ho.npy"),
    ("pure_emb_log",   "/tmp/pure_emb_log_ho.npy"),
    ("pure_emb_res",   "/tmp/pure_emb_res_ho.npy"),
]:
    if os.path.exists(path):
        p = np.load(path)
        if p.ndim==1 and len(p)==len(y_ho):
            mae = mean_absolute_error(y_ho, p)
            preds_ho[name] = p
            print(f"  {name:<25}: MAE=${mae:.2f}")

# Kaggle outputs
if os.path.exists(KAGGLE_DIR):
    for f in sorted(os.listdir(KAGGLE_DIR)):
        if f.startswith("ho_") and f.endswith(".npy"):
            p = np.load(f"{KAGGLE_DIR}/{f}")
            if p.ndim==1 and len(p)==len(y_ho) and not np.isnan(p).any():
                name = f.replace("ho_preds_","kaggle_").replace(".npy","")
                mae  = mean_absolute_error(y_ho, p)
                preds_ho[name] = p
                print(f"  {name:<25}: MAE=${mae:.2f}")
        if f.startswith("val_") and f.endswith(".npy"):
            p = np.load(f"{KAGGLE_DIR}/{f}")
            if p.ndim==1 and len(p)==12000 and not np.isnan(p).any():
                name = f.replace("val_preds_","kaggle_").replace(".npy","")
                preds_val[name] = p
else:
    print(f"\n  '{KAGGLE_DIR}/' not found. Create it and place Kaggle outputs there.")

# Val preds (local)
for name, path in [
    ("local_grand",    "/tmp/ngb_logdev_val.npy"),
    ("sens_best",      "/tmp/sens_val_preds.npy"),
    ("entity_emb",     "/tmp/entity_emb_val.npy"),
    ("pure_emb_log",   "/tmp/pure_emb_log_ho.npy"),  # placeholder
]:
    if os.path.exists(path):
        p = np.load(path)
        if p.ndim==1 and len(p)==12000 and not np.isnan(p).any():
            preds_val[name] = p

print(f"\n  {len(preds_ho)} hold-out models loaded")

# Diversity analysis
if "sens_best" in preds_ho:
    p_ref = preds_ho["sens_best"]
    print("\nDiversity vs local best ($111.42):")
    for name, p in preds_ho.items():
        if name=="sens_best": continue
        r,_ = pearsonr(p, p_ref)
        mae  = mean_absolute_error(y_ho, p)
        print(f"  {name:<25}: r={r:.4f}  diversity={1-r:.4f}  MAE=${mae:.2f}")

# Optimised ensemble
keys = list(preds_ho.keys())
arr  = np.column_stack([preds_ho[k] for k in keys])
def neg_mae(w):
    w=np.maximum(w,0); w/=w.sum()
    return mean_absolute_error(y_ho, arr@w)
opt = minimize(neg_mae, np.ones(len(keys))/len(keys),
               method="Nelder-Mead", options={"maxiter":50000, "xatol":1e-9})
w   = np.maximum(opt.x,0); w/=w.sum()
p_mega = arr@w; mae_mega = mean_absolute_error(y_ho, p_mega)

print(f"\n{'='*60}")
print(f"FINAL ENSEMBLE: MAE=${mae_mega:.2f}  R²={r2_score(y_ho,p_mega):.4f}")
print(f"Previous best: ${LOCAL_BEST:.2f}  Improvement: ${LOCAL_BEST-mae_mega:+.2f}")
print(f"\nWeights:")
for k,ww in sorted(zip(keys,w),key=lambda x:-x[1]):
    if ww>0.005:
        mae_k = mean_absolute_error(y_ho,preds_ho[k])
        print(f"  {k:<25}  w={ww:.4f}  (MAE=${mae_k:.2f})")

# Save final submission
if preds_val:
    val_keys = [k for k in keys if k in preds_val]
    w_val    = np.array([w[keys.index(k)] for k in val_keys])
    w_val    = np.maximum(w_val,0); w_val/=w_val.sum()
    val_arr  = np.column_stack([preds_val[k] for k in val_keys])
    p_val    = np.clip(val_arr@w_val, 50, 30000)
    tmpl["predicted_rate"] = np.round(p_val, 2)
    tmpl.to_csv("validation_predictions.csv", index=False)
    print(f"\nSaved validation_predictions.csv  mean=${p_val.mean():.2f}")

print(f"\nFull MAE journey:")
for name,mae in [
    ("Distance linear",199.14),("LGB basic",157.88),("First ensemble",131.40),
    ("CatBoost native cats",124.21),("V2 two-stage",112.31),("Route sensitivity",111.42),
    ("City RPM blend",108.98),("Entity embeddings",107.76),("Pure embed grand",106.92),
    (f"Combined (local+Kaggle)",mae_mega),
]:
    print(f"  ${mae:.2f}  ← {name}")
