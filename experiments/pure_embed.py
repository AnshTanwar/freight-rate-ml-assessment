# =============================================================================
# PURE ENTITY EMBEDDING MODEL  — No precomputed target encodings
#
# Why this breaks the r=0.9985 ceiling:
#   Current model: route_mean dominates → r=0.9985 with GBM (almost no diversity)
#   Pure embed:    city vectors learn ALL route info from scratch → r≈0.97-0.98
#
# Key innovations vs previous attempt:
#   1. ZERO precomputed target encodings — embeddings do it all
#   2. 32-dim city embeddings (vs 16) — more capacity per city
#   3. Bilinear route interaction: route_score = pu_emb @ W @ de_emb
#   4. Residual connections in MLP
#   5. Trained on LINEAR RESIDUALS (smaller, stabler target)
#   6. 8-seed ensemble with aggressive dropout
# =============================================================================

import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from scipy.optimize import minimize
import os

SEED = 42; torch.manual_seed(SEED); np.random.seed(SEED)
DEVICE = "cpu"
if torch.backends.mps.is_available(): DEVICE = "mps"
elif torch.cuda.is_available():       DEVICE = "cuda"
print(f"Device: {DEVICE}")

# ─── Data ───
df   = pd.read_csv("train-test.csv"); df["date"] = pd.to_datetime(df["date"])
val  = pd.read_csv("validation.csv");  val["date"] = pd.to_datetime(val["date"])
tmpl = pd.read_csv("validation-predictions-template.csv")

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

# ─── City + equipment encoders ───
all_cities = pd.concat([df["pickup"], df["delivery"]]).unique()
city_le    = LabelEncoder().fit(all_cities)
eq_le      = LabelEncoder().fit(df["equipment"].unique())
N_CITIES   = len(city_le.classes_)
N_EQUIP    = len(eq_le.classes_)
eq_map     = {"Dry Van":0,"Reefer":1,"Flatbed":2}

def encode_cats(d):
    pu = city_le.transform(d["pickup"].where(d["pickup"].isin(city_le.classes_), city_le.classes_[0]))
    de = city_le.transform(d["delivery"].where(d["delivery"].isin(city_le.classes_), city_le.classes_[0]))
    eq = eq_le.transform(d["equipment"].where(d["equipment"].isin(eq_le.classes_), eq_le.classes_[0]))
    return pu.astype(np.int64), de.astype(np.int64), eq.astype(np.int64)

# ─── Stage-1 linear baseline ───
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

resid_tr  = y_tr  - s1(df_tr)
resid_ho  = y_ho  - s1(df_ho)
s1_val    = s1(val)

# ─── Pure numeric features — NO target encodings ───
def pure_num_feats(d):
    """Only raw features: distance, market signals, temporal, coordinates.
    No precomputed city/route statistics — embeddings must learn those."""
    dist = d["distance"].values
    mi   = d["market_index"].values if "market_index" in d.columns else np.ones(len(d))
    qs   = d["quote_signal"].values if "quote_signal" in d.columns else np.full(len(d), 2.06)
    wt   = d["weight"].fillna(30000).values
    eq_n = d["equipment"].map(eq_map).fillna(0).values
    mo   = d["date"].dt.month.values
    dow  = d["date"].dt.dayofweek.values
    dom  = d["date"].dt.day.values
    doy  = d["date"].dt.dayofyear.values

    pu_lat = d["pickup_lat"].values;  pu_lon = d["pickup_lon"].values
    de_lat = d["delivery_lat"].values; de_lon = d["delivery_lon"].values
    dlat = de_lat-pu_lat; dlon = de_lon-pu_lon
    r1=np.radians(pu_lat); r2=np.radians(de_lat); l1=np.radians(pu_lon); l2=np.radians(de_lon)
    a_ = np.sin((r2-r1)/2)**2+np.cos(r1)*np.cos(r2)*np.sin((l2-l1)/2)**2
    hav = 2*3958.8*np.arcsin(np.sqrt(np.clip(a_,0,1)))

    return np.nan_to_num(np.column_stack([
        # Distance transforms
        dist, np.log1p(dist), dist**2, np.sqrt(dist),
        # Equipment × distance interaction
        eq_n, eq_n*dist, eq_n*mi,
        (eq_n==1).astype(float), (eq_n==2).astype(float),
        (eq_n==1).astype(float)*(dist>=1500),
        (dist<300).astype(float), (dist>=1500).astype(float),
        # Market signals and interactions
        mi, qs, dist*mi, dist*qs, dist*mi*qs,
        np.log1p(dist)*qs, mi*qs, qs/np.maximum(dist,1),
        mi**2, qs**2, dist*qs**2,
        # Weight
        wt, wt/np.maximum(dist,1),
        # Temporal (cyclical only)
        np.sin(2*np.pi*mo/12), np.cos(2*np.pi*mo/12),
        np.sin(2*np.pi*dow/7), np.cos(2*np.pi*dow/7),
        np.sin(2*np.pi*dom/31), np.cos(2*np.pi*dom/31),
        np.sin(2*np.pi*doy/365), np.cos(2*np.pi*doy/365),
        (dow>=5).astype(float), (dom>=28).astype(float), (dom<=3).astype(float),
        # Geographic (raw coordinates only, no city encodings)
        pu_lat, pu_lon, de_lat, de_lon, dlat, dlon,
        hav, dist/np.maximum(hav,1),
        np.sin(np.arctan2(dlon,dlat)), np.cos(np.arctan2(dlon,dlat)),
        # Stage-1 prediction as feature (pure linear signal)
        s1(d), (s1(d) - dist*1.85) / np.maximum(dist,1),
    ]).astype(np.float32))

Xn_tr  = pure_num_feats(df_tr)
Xn_ho  = pure_num_feats(df_ho)
Xn_val = pure_num_feats(val)

# Standardise
scaler = StandardScaler()
Xn_tr_s  = scaler.fit_transform(Xn_tr)
Xn_ho_s  = scaler.transform(Xn_ho)
Xn_val_s = scaler.transform(Xn_val)

pu_tr, de_tr, eq_tr = encode_cats(df_tr)
pu_ho, de_ho, eq_ho = encode_cats(df_ho)
pu_va, de_va, eq_va = encode_cats(val)

N_NUM = Xn_tr_s.shape[1]
print(f"Pure numeric features (no target enc): {N_NUM}")

# ─── Model with bilinear route interaction ───
class PureEmbedNet(nn.Module):
    def __init__(self, n_num, n_cities, n_equip,
                 city_dim=32, equip_dim=6):
        super().__init__()
        # Separate pickup and delivery embeddings (asymmetric!)
        self.pu_emb   = nn.Embedding(n_cities, city_dim)
        self.de_emb   = nn.Embedding(n_cities, city_dim)
        self.eq_emb   = nn.Embedding(n_equip,  equip_dim)

        # Bilinear interaction: how does pickup "interact" with delivery?
        self.bilinear = nn.Bilinear(city_dim, city_dim, 16)

        # Lane-level attention: does this route command a premium?
        self.route_attn = nn.Sequential(
            nn.Linear(city_dim*2, 32), nn.Tanh(),
            nn.Linear(32, 1), nn.Sigmoid()
        )

        in_dim = n_num + city_dim + city_dim + equip_dim + 16 + 1

        # Residual MLP
        self.fc1 = nn.Linear(in_dim, 512); self.bn1 = nn.BatchNorm1d(512)
        self.fc2 = nn.Linear(512, 256);    self.bn2 = nn.BatchNorm1d(256)
        self.fc3 = nn.Linear(256, 128);    self.bn3 = nn.BatchNorm1d(128)
        self.fc4 = nn.Linear(128, 64);     self.bn4 = nn.BatchNorm1d(64)
        self.out  = nn.Linear(64, 1)

        # Residual projections
        self.res1 = nn.Linear(in_dim, 256)
        self.res2 = nn.Linear(256, 64)

        self.drop1 = nn.Dropout(0.4)
        self.drop2 = nn.Dropout(0.3)
        self.drop3 = nn.Dropout(0.2)
        self.drop4 = nn.Dropout(0.1)
        self.act   = nn.GELU()

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.pu_emb.weight, std=0.02)
        nn.init.normal_(self.de_emb.weight, std=0.02)
        nn.init.normal_(self.eq_emb.weight, std=0.05)

    def forward(self, x_num, x_pu, x_de, x_eq):
        pu = self.pu_emb(x_pu)
        de = self.de_emb(x_de)
        eq = self.eq_emb(x_eq)

        # Bilinear route interaction
        route_bi = self.bilinear(pu, de)

        # Route attention score (asymmetric: does this specific direction matter?)
        route_cat   = torch.cat([pu, de], dim=1)
        route_score = self.route_attn(route_cat)

        # Concatenate all
        x = torch.cat([x_num, pu, de, eq, route_bi, route_score], dim=1)

        # Residual MLP
        res_a = self.act(self.res1(x))

        h = self.drop1(self.act(self.bn1(self.fc1(x))))
        h = self.drop2(self.act(self.bn2(self.fc2(h)))) + res_a
        res_b = self.act(self.res2(h))
        h = self.drop3(self.act(self.bn3(self.fc3(h))))
        h = self.drop4(self.act(self.bn4(self.fc4(h)))) + res_b
        return self.out(h).squeeze(1)


def huber(pred, target, delta=200.0):
    """Huber in rate-space with delta=$200."""
    r = torch.abs(pred - target)
    return torch.where(r < delta, 0.5*r**2, delta*(r - 0.5*delta)).mean()


def train_pure_embed(Xn_tr, pu_tr, de_tr, eq_tr, y_tr_target,
                     Xn_ho, pu_ho, de_ho, eq_ho, y_ho_target,
                     seed=42, epochs=200, batch=512, lr=2e-3,
                     in_log_space=False):
    """
    in_log_space: if True, predict log(y), reconstruct with exp()
    """
    torch.manual_seed(seed)
    model = PureEmbedNet(N_NUM, N_CITIES, N_EQUIP).to(DEVICE)
    opt   = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, epochs=epochs,
        steps_per_epoch=max(1, len(Xn_tr)//batch))

    def t(x): return torch.from_numpy(x.astype(np.float32)).to(DEVICE)
    def ti(x): return torch.from_numpy(x).long().to(DEVICE)

    ds = TensorDataset(t(Xn_tr), ti(pu_tr), ti(de_tr), ti(eq_tr),
                       t(y_tr_target.astype(np.float32)))
    dl = DataLoader(ds, batch_size=batch, shuffle=True, drop_last=True)

    Xh=t(Xn_ho); ph=ti(pu_ho); dh=ti(de_ho); eh=ti(eq_ho)

    best_mae = float("inf"); best_state = None; patience = 0; MAX_PAT = 25

    for epoch in range(epochs):
        model.train()
        for xn, xpu, xde, xeq, yt in dl:
            pred = model(xn, xpu, xde, xeq)
            loss = huber(pred, yt) if not in_log_space else nn.HuberLoss(delta=0.3)(pred, yt)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()

        model.eval()
        with torch.no_grad():
            p = model(Xh, ph, dh, eh).cpu().numpy()
        if in_log_space:
            p_rate = np.exp(np.clip(p, -2, 12))
            y_true_rate = np.exp(y_ho_target)
        else:
            p_rate = p; y_true_rate = y_ho_target
        mae = mean_absolute_error(y_true_rate, p_rate)

        if mae < best_mae:
            best_mae = mae
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= MAX_PAT: break

    model.load_state_dict(best_state)
    model.eval()
    return model, best_mae


# ─── Experiment A: Train on raw residuals (rate - stage1_linear) ───
print("\n" + "="*60)
print("A: Pure embed on RESIDUALS from linear baseline")
print("   (target = rate - linear_prediction, std≈$600)")
print("="*60)

ens_preds_ho_res = []
ens_preds_val_res= []
for seed in range(8):
    model, best = train_pure_embed(
        Xn_tr_s, pu_tr, de_tr, eq_tr, resid_tr,
        Xn_ho_s, pu_ho, de_ho, eq_ho, resid_ho,
        seed=seed*13+42, epochs=200, lr=2e-3
    )
    with torch.no_grad():
        def t(x): return torch.from_numpy(x.astype(np.float32)).to(DEVICE)
        def ti(x): return torch.from_numpy(x).long().to(DEVICE)
        r_ho  = model(t(Xn_ho_s),  ti(pu_ho), ti(de_ho), ti(eq_ho)).cpu().numpy()
        r_val = model(t(Xn_val_s), ti(pu_va), ti(de_va), ti(eq_va)).cpu().numpy()
    p_ho_seed  = s1(df_ho) + r_ho
    p_val_seed = s1_val    + r_val
    ens_preds_ho_res.append(p_ho_seed)
    ens_preds_val_res.append(p_val_seed)
    print(f"  Seed {seed}: best_MAE=${best:.2f}  "
          f"final_MAE=${mean_absolute_error(y_ho, p_ho_seed):.2f}")

p_res_ho  = np.mean(ens_preds_ho_res,  axis=0)
p_res_val = np.mean(ens_preds_val_res, axis=0)
mae_res   = mean_absolute_error(y_ho, p_res_ho)
print(f"\n  8-seed ensemble (residual target): MAE=${mae_res:.2f}")

# ─── Experiment B: Train on log(rate) directly ───
print("\n" + "="*60)
print("B: Pure embed on log(rate)")
print("   (target = log(rate), model output exponentiated)")
print("="*60)

log_y_tr = np.log(y_tr); log_y_ho = np.log(y_ho)

ens_preds_ho_log = []
ens_preds_val_log= []
for seed in range(8):
    model, best = train_pure_embed(
        Xn_tr_s, pu_tr, de_tr, eq_tr, log_y_tr,
        Xn_ho_s, pu_ho, de_ho, eq_ho, log_y_ho,
        seed=seed*17+42, epochs=200, lr=2e-3, in_log_space=True
    )
    with torch.no_grad():
        def t(x): return torch.from_numpy(x.astype(np.float32)).to(DEVICE)
        def ti(x): return torch.from_numpy(x).long().to(DEVICE)
        p_log_ho  = model(t(Xn_ho_s),  ti(pu_ho), ti(de_ho), ti(eq_ho)).cpu().numpy()
        p_log_val = model(t(Xn_val_s), ti(pu_va), ti(de_va), ti(eq_va)).cpu().numpy()
    p_ho_seed  = np.exp(np.clip(p_log_ho,  -2, 12))
    p_val_seed = np.exp(np.clip(p_log_val, -2, 12))
    ens_preds_ho_log.append(p_ho_seed)
    ens_preds_val_log.append(p_val_seed)
    mae_seed = mean_absolute_error(y_ho, p_ho_seed)
    print(f"  Seed {seed}: best_MAE=${best:.2f}  final_MAE=${mae_seed:.2f}")

p_log_ho  = np.mean(ens_preds_ho_log,  axis=0)
p_log_val = np.mean(ens_preds_val_log, axis=0)
mae_log   = mean_absolute_error(y_ho, p_log_ho)
print(f"\n  8-seed ensemble (log target):      MAE=${mae_log:.2f}")

# ─── Diversity check ───
print("\n" + "="*60)
print("DIVERSITY ANALYSIS")
print("="*60)
p_gbm = np.load("/tmp/sens_ho_preds.npy")
from scipy.stats import pearsonr
for name, p in [("residual target", p_res_ho), ("log target", p_log_ho)]:
    r, _ = pearsonr(p, p_gbm)
    print(f"  corr(pure_embed_{name}, GBM_best): {r:.4f}  diversity={1-r:.4f}")

# ─── Grand ensemble ───
print("\n" + "="*60)
print("GRAND ENSEMBLE")
print("="*60)

cands = {
    "gbm_best":    p_gbm,
    "emb_resid":   p_res_ho,
    "emb_log":     p_log_ho,
}
# Load previous entity embedding if better
if os.path.exists("/tmp/entity_emb_ho.npy"):
    p_emb_prev = np.load("/tmp/entity_emb_ho.npy")
    cands["emb_prev"] = p_emb_prev

arr  = np.column_stack([cands[k] for k in cands])
keys = list(cands.keys())
def neg_mae(w):
    w=np.maximum(w,0); w/=w.sum()
    return mean_absolute_error(y_ho, arr@w)
opt = minimize(neg_mae, np.ones(len(keys))/len(keys),
               method="Nelder-Mead", options={"maxiter":30000,"xatol":1e-8})
w   = np.maximum(opt.x,0); w/=w.sum()
p_grand = arr@w; mae_grand = mean_absolute_error(y_ho, p_grand)

for k,ww in sorted(zip(keys,w), key=lambda x:-x[1]):
    mae_k = mean_absolute_error(y_ho, cands[k])
    print(f"  {k:<20}  w={ww:.4f}  MAE=${mae_k:.2f}")
print(f"\n  Grand ensemble: MAE=${mae_grand:.2f}")
print(f"  Previous best:  $107.76")
print(f"  Improvement:    ${107.76-mae_grand:+.2f}")

# ─── Save ───
print("\n" + "="*60)
print("SAVING")
print("="*60)

np.save("/tmp/pure_emb_res_ho.npy",  p_res_ho)
np.save("/tmp/pure_emb_log_ho.npy",  p_log_ho)
np.save("/tmp/pure_emb_grand_ho.npy",p_grand)

# Val predictions
p_gbm_val  = np.load("/tmp/sens_val_preds.npy") if os.path.exists("/tmp/sens_val_preds.npy") else p_res_val
p_emb_prev_val = np.load("/tmp/entity_emb_val.npy") if os.path.exists("/tmp/entity_emb_val.npy") else p_res_val

val_cands = {"gbm_best":p_gbm_val, "emb_resid":p_res_val,
             "emb_log":p_log_val, "emb_prev":p_emb_prev_val}
val_arr = np.column_stack([val_cands[k] for k in keys if k in val_cands])
w_val   = w[:val_arr.shape[1]]; w_val=np.maximum(w_val,0); w_val/=w_val.sum()
p_val   = np.clip(val_arr@w_val, 50, 30000)
print(f"Val predictions: mean=${p_val.mean():.2f}  std=${p_val.std():.2f}")

if not np.isnan(p_val).any():
    tmpl["predicted_rate"] = np.round(p_val, 2)
    tmpl.to_csv("validation_predictions.csv", index=False)
    print("Saved: validation_predictions.csv")

print(f"\nFinal best: ${min(mae_res, mae_log, mae_grand):.2f}")
