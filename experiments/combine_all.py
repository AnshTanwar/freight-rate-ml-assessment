# =============================================================================
# COMBINE ALL — Local + Kaggle predictions → final best ensemble
#
# Run this AFTER:
#  1. push2.py completes (TabPFN + CatBoost MAE + 50-seed embed)
#  2. Kaggle outputs downloaded to kaggle_outputs/ directory
#
# Kaggle outputs expected in kaggle_outputs/:
#   ho_cat.npy      — CatBoost GPU (depth=10, 15k iters) hold-out preds
#   val_cat.npy     — CatBoost GPU validation preds
#   ho_emb.npy      — Large embed (30 seeds fixed) hold-out preds
#   val_emb.npy     — Large embed validation preds
#   ho_ft.npy       — FT-Transformer hold-out preds
#   val_ft.npy      — FT-Transformer validation preds
# =============================================================================

import numpy as np, pandas as pd, os
from sklearn.metrics import mean_absolute_error, r2_score
from scipy.optimize import minimize
from scipy.stats import pearsonr

df = pd.read_csv("train-test.csv"); df["date"]=pd.to_datetime(df["date"])
df["weight"]=df["weight"].abs()
df["market_index"]=df["market_index"].fillna(df.groupby("date")["market_index"].transform("mean")).fillna(1.0)
df_ho = df[df["date"]>="2025-10-01"].copy().reset_index(drop=True)
y_ho  = df_ho["posted_rate"].values
tmpl  = pd.read_csv("validation-predictions-template.csv")

PREV_BEST = 104.90
KAGGLE_DIR = "kaggle_outputs"

print("="*65)
print("COMBINING ALL LOCAL + KAGGLE PREDICTIONS")
print("="*65)

# ─── Load all local predictions ───
local_ho  = {}; local_val = {}

local_files_ho = {
    "sens_best":     "/tmp/sens_ho_preds.npy",
    "log_embed":     "/tmp/pure_emb_log_ho.npy",
    "res_embed":     "/tmp/pure_emb_res_ho.npy",
    "embed_fixed20": "/tmp/embed_fixed_ho.npy",
    "cat_deep":      "/tmp/cat_deep_ho.npy",
    "grand_prev":    "/tmp/grand_final_ho.npy",
    "pfn_fixed":     "/tmp/pfn_fixed_ho.npy",
    "cat_mae":       "/tmp/cat_mae_ho.npy",
    "embed_50":      "/tmp/embed50_ho.npy",
}
local_files_val = {
    "sens_best":     "/tmp/sens_val_preds.npy",
    "embed_fixed20": "/tmp/embed_fixed_val.npy",
    "cat_deep":      "/tmp/cat_deep_val.npy",
    "grand_prev":    "/tmp/grand_final_val.npy",
    "pfn_fixed":     "/tmp/pfn_fixed_val.npy",
    "cat_mae":       "/tmp/cat_mae_val.npy",
    "embed_50":      "/tmp/embed50_val.npy",
}

print("\n--- Local predictions ---")
for name, path in local_files_ho.items():
    if os.path.exists(path):
        p = np.load(path)
        if p.ndim == 1 and len(p) == len(y_ho) and not np.isnan(p).any():
            mae = mean_absolute_error(y_ho, p)
            local_ho[name] = p
            print(f"  {name:<20}: MAE=${mae:.2f}")

for name, path in local_files_val.items():
    if os.path.exists(path):
        p = np.load(path)
        if p.ndim == 1 and len(p) == 12000 and not np.isnan(p).any():
            local_val[name] = p

# ─── Load Kaggle predictions ───
kaggle_ho  = {}; kaggle_val = {}

if os.path.exists(KAGGLE_DIR):
    print("\n--- Kaggle predictions ---")
    kaggle_map = {
        "ho_cat.npy":   "cat_gpu",
        "ho_emb.npy":   "embed_kaggle",
        "ho_ft.npy":    "ft_transformer",
        "ho_grand.npy": "kaggle_grand",
        "ho_pfn.npy":   "pfn_kaggle",
    }
    for fname, name in kaggle_map.items():
        fpath = os.path.join(KAGGLE_DIR, fname)
        if os.path.exists(fpath):
            p = np.load(fpath)
            if p.ndim == 1 and len(p) == len(y_ho) and not np.isnan(p).any():
                mae = mean_absolute_error(y_ho, p)
                kaggle_ho[name] = p
                print(f"  {name:<20}: MAE=${mae:.2f}")

    val_map = {"val_cat.npy":"cat_gpu","val_emb.npy":"embed_kaggle",
               "val_ft.npy":"ft_transformer","val_grand.npy":"kaggle_grand",
               "val_pfn.npy":"pfn_kaggle"}
    for fname, name in val_map.items():
        fpath = os.path.join(KAGGLE_DIR, fname)
        if os.path.exists(fpath):
            p = np.load(fpath)
            if p.ndim == 1 and len(p) == 12000 and not np.isnan(p).any():
                kaggle_val[name] = p
else:
    print(f"\n  No Kaggle outputs found in '{KAGGLE_DIR}/'")
    print(f"  Download from Kaggle and place .npy files there.")

# ─── Combine all ───
all_ho  = {**local_ho,  **kaggle_ho}
all_val = {**local_val, **kaggle_val}

# Keep only models with reasonable MAE (< 200)
all_ho  = {k: v for k, v in all_ho.items()
           if mean_absolute_error(y_ho, v) < 200}

print(f"\n--- Diversity analysis vs grand_prev ---")
p_ref = all_ho.get("grand_prev", list(all_ho.values())[0])
for name, p in sorted(all_ho.items(), key=lambda x: mean_absolute_error(y_ho, x[1])):
    mae = mean_absolute_error(y_ho, p)
    r, _ = pearsonr(p, p_ref)
    print(f"  {name:<20}: MAE=${mae:.2f}  div={1-r:.4f}")

# ─── Optimised grand ensemble ───
print("\n--- Grand Ensemble ---")
keys = list(all_ho.keys())
arr  = np.column_stack([all_ho[k] for k in keys])

def neg_mae(w):
    w = np.maximum(w, 0); w /= w.sum()
    return mean_absolute_error(y_ho, arr @ w)

opt = minimize(neg_mae, np.ones(len(keys)) / len(keys),
               method="Nelder-Mead", options={"maxiter": 100000, "xatol": 1e-9})
w   = np.maximum(opt.x, 0); w /= w.sum()
p_grand     = arr @ w
mae_grand   = mean_absolute_error(y_ho, p_grand)
r2_grand    = r2_score(y_ho, p_grand)
mape_grand  = float(np.mean(np.abs((y_ho - p_grand) / y_ho)) * 100)

print(f"\n  Grand ensemble: MAE=${mae_grand:.2f}  R²={r2_grand:.4f}  MAPE={mape_grand:.2f}%")
print(f"  Previous best:  ${PREV_BEST:.2f}")
print(f"  Improvement:    ${PREV_BEST - mae_grand:.2f}")

print("\n  Weights:")
for k, ww in sorted(zip(keys, w), key=lambda x: -x[1]):
    if ww > 0.005:
        print(f"    {k:<20}: w={ww:.4f}  MAE=${mean_absolute_error(y_ho, all_ho[k]):.2f}")

# ─── Error breakdown ───
print("\n  Error breakdown:")
df_ho2 = df_ho.copy()
df_ho2["bkt"] = pd.cut(y_ho, [0,500,1000,2000,4000,8000,99999],
                         labels=["<500","500-1k","1k-2k","2k-4k","4k-8k",">8k"])
for bkt in ["<500","500-1k","1k-2k","2k-4k","4k-8k",">8k"]:
    m = df_ho2["bkt"] == bkt
    if not m.any(): continue
    mae_b  = np.abs(y_ho[m.values] - p_grand[m.values]).mean()
    bias_b = np.mean(y_ho[m.values] - p_grand[m.values])
    print(f"    {bkt:<10}: n={m.sum():>4}  MAE=${mae_b:.0f}  bias={bias_b:+.0f}")

# ─── Save final predictions ───
val_keys = [k for k in keys if k in all_val]
if val_keys:
    w_val = np.array([w[keys.index(k)] for k in val_keys])
    w_val = np.maximum(w_val, 0.01); w_val /= w_val.sum()
    p_val = np.clip(np.column_stack([all_val[k] for k in val_keys]) @ w_val, 50, 30000)
    print(f"\n  Val predictions: mean=${p_val.mean():.2f}  std=${p_val.std():.2f}")
    tmpl["predicted_rate"] = np.round(p_val, 2)
    tmpl.to_csv("validation_predictions.csv", index=False)
    print(f"  Saved: validation_predictions.csv")
    np.save("/tmp/combined_grand_ho.npy",  p_grand)
    np.save("/tmp/combined_grand_val.npy", p_val)

print(f"\n{'='*65}")
print(f"FINAL: ${mae_grand:.2f}")
print(f"Journey: $199→$158→$131→$124→$112→$109→$108→$107→$106→$104.90→${mae_grand:.2f}")
print(f"Total improvement from baseline: {(199.14-mae_grand)/199.14*100:.1f}%")
