# =============================================================================
# ENTITY EMBEDDINGS — PyTorch MLP with learned city embeddings
#
# Why this is different from all GBM models (r < 0.99 expected):
#   GBM with target encoding: lookup table per city → no generalization
#   Entity embeddings: each city is a learned 16-d vector in "pricing space"
#     - Cities near in embedding = price similarly
#     - Model shares information ACROSS city pairs
#     - Inductive bias: geographic pricing structure is continuous
#
# Architecture:
#   pickup_city  (64) → Embedding(16)  ─┐
#   delivery_city(64) → Embedding(16)  ─┤
#   equipment    (3)  → Embedding(4)   ─┼─► concat ─► MLP(512→256→128→1)
#   numeric feats(N)  ─────────────────┘
#
# Anti-overfitting:
#   - Dropout 0.3/0.2/0.1 on each layer
#   - BatchNorm
#   - L2 weight_decay=1e-4
#   - Cosine LR schedule
#   - Early stopping on Oct hold-out MAE
#   - Ensemble of 5 independent seeds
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
DEVICE = "cpu"   # MPS/CUDA if available
if torch.backends.mps.is_available(): DEVICE = "mps"
elif torch.cuda.is_available():       DEVICE = "cuda"
print(f"Device: {DEVICE}")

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

# ─── Encoders ───
all_cities = pd.concat([df["pickup"], df["delivery"]]).unique()
city_le    = LabelEncoder().fit(all_cities)
eq_le      = LabelEncoder().fit(df["equipment"].unique())

N_CITIES = len(city_le.classes_)
N_EQUIP  = len(eq_le.classes_)
print(f"Cities: {N_CITIES}  Equipment types: {N_EQUIP}")

def encode_cats(d):
    pu = city_le.transform(d["pickup"].where(d["pickup"].isin(city_le.classes_), city_le.classes_[0]))
    de = city_le.transform(d["delivery"].where(d["delivery"].isin(city_le.classes_), city_le.classes_[0]))
    eq = eq_le.transform(d["equipment"].where(d["equipment"].isin(eq_le.classes_), eq_le.classes_[0]))
    return pu.astype(np.int64), de.astype(np.int64), eq.astype(np.int64)

# ─── OOF route target encoding (keeps GBM comparison fair) ───
def sigmoid_blend(n, k=20, f=10): return 1/(1+np.exp(-(n-k)/f))
def build_te(df_fit):
    G  = df_fit["posted_rate"].mean()
    rk = df_fit["pickup"]+"→"+df_fit["delivery"]
    rc = rk.value_counts().to_dict(); rs = df_fit.groupby(rk)["posted_rate"].sum().to_dict()
    rm = {r: sigmoid_blend(rc[r])*(rs[r]/rc[r])+(1-sigmoid_blend(rc[r]))*G for r in rc}
    pu_c=df_fit["pickup"].value_counts().to_dict(); pu_s=df_fit.groupby("pickup")["posted_rate"].sum().to_dict()
    pu={c:sigmoid_blend(pu_c[c])*(pu_s[c]/pu_c[c])+(1-sigmoid_blend(pu_c[c]))*G for c in pu_c}
    de_c=df_fit["delivery"].value_counts().to_dict(); de_s=df_fit.groupby("delivery")["posted_rate"].sum().to_dict()
    de={c:sigmoid_blend(de_c[c])*(de_s[c]/de_c[c])+(1-sigmoid_blend(de_c[c]))*G for c in de_c}
    df2=df_fit.copy(); df2["rpm"]=df2["posted_rate"]/df2["distance"].clip(1)
    pu_rpm=df2.groupby("pickup")["rpm"].mean().to_dict()
    de_rpm=df2.groupby("delivery")["rpm"].mean().to_dict(); G_rpm=df2["rpm"].mean()
    return {"G":G,"rm":rm,"pu":pu,"de":de,"pu_rpm":pu_rpm,"de_rpm":de_rpm,"G_rpm":G_rpm}

def apply_te(d, te):
    G=te["G"]; G_rpm=te["G_rpm"]; rk=d["pickup"]+"→"+d["delivery"]
    return {"r":rk.map(te["rm"]).fillna(G).values,
            "p":d["pickup"].map(te["pu"]).fillna(G).values,
            "d":d["delivery"].map(te["de"]).fillna(G).values,
            "pu_rpm":d["pickup"].map(te["pu_rpm"]).fillna(G_rpm).values,
            "de_rpm":d["delivery"].map(te["de_rpm"]).fillna(G_rpm).values}

kf5 = KFold(n_splits=5, shuffle=False)
oof_te = {k: np.zeros(len(df_tr)) for k in ["r","p","d","pu_rpm","de_rpm"]}
for _, (ti, vi) in enumerate(kf5.split(df_tr)):
    te = build_te(df_tr.iloc[ti]); a = apply_te(df_tr.iloc[vi], te)
    for k in oof_te: oof_te[k][vi] = a[k]
te_tr_full = build_te(df_tr)
te_ho_app  = apply_te(df_ho, te_tr_full)
te_all     = build_te(df)
te_val_app = apply_te(val, te_all)

# ─── Numeric feature builder (no city label encoding — using embeddings instead) ───
eq_map = {"Dry Van":0,"Reefer":1,"Flatbed":2}
def num_feats(d, te_a):
    dist=d["distance"].values; mi=d["market_index"].values if "market_index" in d.columns else np.ones(len(d))
    qs=d["quote_signal"].values if "quote_signal" in d.columns else np.full(len(d),2.06)
    wt=d["weight"].fillna(30000).values; eq_n=d["equipment"].map(eq_map).fillna(0).values
    mo=d["date"].dt.month.values; dow=d["date"].dt.dayofweek.values; dom=d["date"].dt.day.values
    pu_lat=d["pickup_lat"].values; pu_lon=d["pickup_lon"].values
    de_lat=d["delivery_lat"].values; de_lon=d["delivery_lon"].values
    dlat=de_lat-pu_lat; dlon=de_lon-pu_lon
    r1=np.radians(pu_lat); r2=np.radians(de_lat); l1=np.radians(pu_lon); l2=np.radians(de_lon)
    a_=np.sin((r2-r1)/2)**2+np.cos(r1)*np.cos(r2)*np.sin((l2-l1)/2)**2
    hav=2*3958.8*np.arcsin(np.sqrt(np.clip(a_,0,1)))
    r_sm=te_a["r"]; p_sm=te_a["p"]; d_sm=te_a["d"]
    pu_rpm=te_a["pu_rpm"]; de_rpm=te_a["de_rpm"]
    return np.nan_to_num(np.column_stack([
        dist,np.log1p(dist),dist**2,np.sqrt(dist),
        mi,qs,dist*mi,dist*qs,dist*mi*qs,np.log1p(dist)*qs,mi*qs,qs/np.maximum(dist,1),
        eq_n*dist,eq_n*mi,mi**2,qs**2,
        wt,wt/np.maximum(dist,1),
        np.sin(2*np.pi*mo/12),np.cos(2*np.pi*mo/12),
        np.sin(2*np.pi*dow/7),np.cos(2*np.pi*dow/7),
        np.sin(2*np.pi*dom/31),np.cos(2*np.pi*dom/31),
        (dow>=5).astype(float),(dom>=28).astype(float),(dom<=3).astype(float),
        pu_lat,pu_lon,de_lat,de_lon,dlat,dlon,hav,dist/np.maximum(hav,1),
        np.sin(np.arctan2(dlon,dlat)),np.cos(np.arctan2(dlon,dlat)),
        r_sm,p_sm,d_sm,p_sm-d_sm,r_sm-p_sm,r_sm-(268+1.85*dist),
        pu_rpm,de_rpm,pu_rpm*dist,de_rpm*dist,pu_rpm-de_rpm,
    ]).astype(np.float32))

Xn_tr  = num_feats(df_tr, {k: oof_te[k] for k in oof_te})
Xn_ho  = num_feats(df_ho, te_ho_app)
Xn_val = num_feats(val,   te_val_app)

pu_tr, de_tr, eq_tr = encode_cats(df_tr)
pu_ho, de_ho, eq_ho = encode_cats(df_ho)
pu_val,de_val,eq_val= encode_cats(val)

# Standardise numeric features
scaler = StandardScaler()
Xn_tr_s= scaler.fit_transform(Xn_tr)
Xn_ho_s= scaler.transform(Xn_ho)
Xn_val_s=scaler.transform(Xn_val)

N_NUM = Xn_tr_s.shape[1]
print(f"Numeric features: {N_NUM}")

# ─── PyTorch Model ───
class FreightNet(nn.Module):
    def __init__(self, n_num, n_cities, n_equip,
                 city_emb_dim=16, equip_emb_dim=4,
                 hidden=(512, 256, 128), dropout=(0.3, 0.2, 0.1)):
        super().__init__()
        self.city_emb  = nn.Embedding(n_cities, city_emb_dim)
        self.equip_emb = nn.Embedding(n_equip,  equip_emb_dim)

        # Initialise embeddings with small random values
        nn.init.normal_(self.city_emb.weight,  std=0.1)
        nn.init.normal_(self.equip_emb.weight, std=0.1)

        in_dim = n_num + 2*city_emb_dim + equip_emb_dim
        layers = []
        prev = in_dim
        for h, d in zip(hidden, dropout):
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(d)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x_num, x_pu, x_de, x_eq):
        pu_e = self.city_emb(x_pu)
        de_e = self.city_emb(x_de)
        eq_e = self.equip_emb(x_eq)
        x    = torch.cat([x_num, pu_e, de_e, eq_e], dim=1)
        return self.mlp(x).squeeze(1)


def huber_loss(pred, target, delta=0.4):
    """Huber loss in log-space (delta≈0.4 ≈ $100 at median rate)."""
    r = torch.abs(pred - target)
    return torch.where(r < delta,
                       0.5 * r**2,
                       delta * (r - 0.5*delta)).mean()


def train_one_model(Xn_tr, pu_tr, de_tr, eq_tr, log_y_tr,
                    Xn_ho, pu_ho, de_ho, eq_ho, log_y_ho,
                    seed=42, epochs=150, batch=512, lr=3e-3):
    torch.manual_seed(seed)
    model = FreightNet(N_NUM, N_CITIES, N_EQUIP).to(DEVICE)
    opt   = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    # Convert to tensors
    def to_t(x): return torch.from_numpy(x).to(DEVICE)
    def to_i(x): return torch.from_numpy(x).long().to(DEVICE)

    ds = TensorDataset(to_t(Xn_tr), to_i(pu_tr), to_i(de_tr), to_i(eq_tr),
                       to_t(log_y_tr))
    dl = DataLoader(ds, batch_size=batch, shuffle=True, pin_memory=False)

    Xn_ho_t = to_t(Xn_ho); pu_ho_t=to_i(pu_ho); de_ho_t=to_i(de_ho); eq_ho_t=to_i(eq_ho)
    log_y_ho_t = to_t(log_y_ho)

    best_mae = float("inf"); best_state = None; patience = 0; MAX_PAT = 20

    for epoch in range(epochs):
        model.train()
        for xn, xpu, xde, xeq, yt in dl:
            pred = model(xn, xpu, xde, xeq)
            loss = huber_loss(pred, yt)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()

        # Eval
        model.eval()
        with torch.no_grad():
            p_log = model(Xn_ho_t, pu_ho_t, de_ho_t, eq_ho_t).cpu().numpy()
        p_rate = np.exp(p_log)
        mae = mean_absolute_error(np.exp(log_y_ho), p_rate)

        if mae < best_mae:
            best_mae = mae; best_state = {k:v.clone() for k,v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= MAX_PAT:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, best_mae


# ─── Ensemble of 5 seeds ───
print("\n" + "="*60)
print("TRAINING 5-SEED ENTITY EMBEDDING ENSEMBLE")
print("="*60)

log_y_tr = np.log(y_tr).astype(np.float32)
log_y_ho = np.log(y_ho).astype(np.float32)

ensemble_preds_ho  = []
ensemble_preds_val = []

for seed in range(5):
    model, best_mae = train_one_model(
        Xn_tr_s.astype(np.float32), pu_tr, de_tr, eq_tr, log_y_tr,
        Xn_ho_s.astype(np.float32), pu_ho, de_ho, eq_ho, log_y_ho,
        seed=seed*7+42
    )
    # Hold-out
    with torch.no_grad():
        p_log_ho  = model(torch.from_numpy(Xn_ho_s.astype(np.float32)).to(DEVICE),
                          torch.from_numpy(pu_ho).long().to(DEVICE),
                          torch.from_numpy(de_ho).long().to(DEVICE),
                          torch.from_numpy(eq_ho).long().to(DEVICE)).cpu().numpy()
        p_log_val = model(torch.from_numpy(Xn_val_s.astype(np.float32)).to(DEVICE),
                          torch.from_numpy(pu_val).long().to(DEVICE),
                          torch.from_numpy(de_val).long().to(DEVICE),
                          torch.from_numpy(eq_val).long().to(DEVICE)).cpu().numpy()

    p_ho_seed  = np.exp(p_log_ho)
    p_val_seed = np.exp(p_log_val)
    ensemble_preds_ho.append(p_ho_seed)
    ensemble_preds_val.append(p_val_seed)
    mae_seed = mean_absolute_error(y_ho, p_ho_seed)
    print(f"  Seed {seed}: MAE=${mae_seed:.2f}  (best during training: ${best_mae:.2f})")

# Average ensemble
p_emb_ho  = np.mean(ensemble_preds_ho, axis=0)
p_emb_val = np.mean(ensemble_preds_val, axis=0)
mae_emb = mean_absolute_error(y_ho, p_emb_ho)
print(f"\n  5-seed ensemble: MAE=${mae_emb:.2f}  R²={r2_score(y_ho, p_emb_ho):.4f}")

# ─── Diversity check ───
print("\n" + "="*60)
print("DIVERSITY vs PREVIOUS BEST")
print("="*60)
p_prev = np.load("/tmp/sens_ho_preds.npy")
from scipy.stats import pearsonr
r_corr, _ = pearsonr(p_emb_ho, p_prev)
print(f"  corr(entity_emb, sens_best): {r_corr:.4f}  diversity={1-r_corr:.4f}")
print(f"  (GBM models had r=0.999, entity emb should be r<0.99)")

# ─── Grand ensemble ───
print("\n" + "="*60)
print("GRAND ENSEMBLE")
print("="*60)

cands = {"entity_emb": p_emb_ho, "sens_best": p_prev}
arr   = np.column_stack([cands[k] for k in cands])
def neg_mae(w):
    w=np.maximum(w,0); w/=w.sum()
    return mean_absolute_error(y_ho, arr@w)
opt = minimize(neg_mae, [0.5,0.5], method="Nelder-Mead", options={"maxiter":10000})
w   = np.maximum(opt.x,0); w/=w.sum()
p_grand  = arr @ w
mae_grand= mean_absolute_error(y_ho, p_grand)

print(f"  Entity embeddings alone: MAE=${mae_emb:.2f}")
print(f"  Previous best:           MAE=${mean_absolute_error(y_ho,p_prev):.2f}")
print(f"  Grand ensemble:          MAE=${mae_grand:.2f}")
print(f"  Weights: entity={w[0]:.3f}  prev_best={w[1]:.3f}")
print(f"\n  vs $108.98: Δ={mae_grand-108.98:+.2f}")

# ─── Save embeddings for visualisation (optional) ───
# emb_weights = model.city_emb.weight.detach().cpu().numpy()
# for i, city in enumerate(city_le.classes_):
#     print(f"  {city}: {emb_weights[i].round(3)}")

# ─── Final predictions ───
print("\n" + "="*60)
print("SAVING PREDICTIONS")
print("="*60)

p_prev_val = np.load("/tmp/sens_val_preds.npy") if os.path.exists("/tmp/sens_val_preds.npy") else p_emb_val
val_arr    = np.column_stack([p_emb_val, p_prev_val])
p_val_final= np.clip(val_arr @ w, 50, 30000)
print(f"  Val: mean=${p_val_final.mean():.2f}  std=${p_val_final.std():.2f}")

tmpl["predicted_rate"] = np.round(p_val_final, 2)
tmpl.to_csv("validation_predictions.csv", index=False)
print(f"  Saved: validation_predictions.csv")
np.save("/tmp/entity_emb_ho.npy",  p_emb_ho)
np.save("/tmp/entity_emb_val.npy", p_emb_val)
np.save("/tmp/entity_grand_ho.npy",p_grand)

print(f"\nDone. Best: ${min(mae_emb, mae_grand):.2f}")
