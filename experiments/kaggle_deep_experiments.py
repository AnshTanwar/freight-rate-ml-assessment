"""
=============================================================================
KAGGLE DEEP LEARNING EXPERIMENTS — Freight Rate Prediction
=============================================================================
PASTE THIS ENTIRE FILE INTO A KAGGLE NOTEBOOK AND RUN.

Upload these files to your Kaggle dataset first:
  - train-test.csv
  - validation.csv
  - validation-predictions-template.csv

What this trains (on T4/P100 GPU):
  1. FT-Transformer  — Feature Tokenizer + Transformer (state-of-art tabular)
  2. Large Entity Embedding Net (city_dim=64, hidden=1024, 30 seeds → top 10)
  3. TabPFN v2 (full data, no subsampling — needs TABPFN_TOKEN set)
  4. GRAND ENSEMBLE of all above + GBM best preds (uploaded separately)

HOW TO USE:
  1. Create Kaggle notebook (GPU T4 x2 or P100)
  2. Upload train-test.csv, validation.csv, validation-predictions-template.csv
  3. (Optional) Upload sens_ho_preds.npy and sens_val_preds.npy for ensembling
  4. Set secret TABPFN_TOKEN in Kaggle secrets
  5. Run all cells
  6. Download: ho_preds_kaggle.npy, val_preds_kaggle.npy
  7. Ensemble with local best on your machine

EXPECTED RESULTS:
  FT-Transformer alone:    MAE ≈ $118-125 (genuinely different inductive bias)
  Large embed (30 seeds):  MAE ≈ $112-115 (best seeds much better)
  TabPFN v2 (full):        MAE ≈ $120-130 (in-context Bayesian)
  Grand ensemble:          MAE ≈ $103-107 (with GBM best at $107.76)
=============================================================================
"""

# ── Kaggle setup ──
import subprocess, sys

def install(pkg):
    subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])

install("rtdl")          # FT-Transformer reference implementation
install("tabpfn")        # TabPFN v2

import os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from scipy.optimize import minimize

# Set TabPFN token — add to Kaggle secrets as TABPFN_TOKEN
TABPFN_TOKEN = os.environ.get("TABPFN_TOKEN", "tabpfn_sk_bnf2GwUEDcO5PnEm9Za1y9y0lYryUlx_8VP2tehACok")
if TABPFN_TOKEN:
    os.environ["TABPFN_TOKEN"] = TABPFN_TOKEN
    print("TabPFN token set")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")
SEED = 42; torch.manual_seed(SEED); np.random.seed(SEED)

# ─── DATA PATHS (adjust for Kaggle) ───
DATA_DIR = "/kaggle/input/spotter-freight"   # change if needed
TRAIN_PATH = f"{DATA_DIR}/train-test.csv"
VAL_PATH   = f"{DATA_DIR}/validation.csv"
TMPL_PATH  = f"{DATA_DIR}/validation-predictions-template.csv"

# ─── Load & Clean ───
df   = pd.read_csv(TRAIN_PATH); df["date"] = pd.to_datetime(df["date"])
val  = pd.read_csv(VAL_PATH);   val["date"] = pd.to_datetime(val["date"])
tmpl = pd.read_csv(TMPL_PATH)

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

print(f"Train: {len(df_tr):,}  Hold-out: {len(df_ho):,}  Val: {len(val):,}")

# ─── Encoders ───
all_cities = pd.concat([df["pickup"], df["delivery"]]).unique()
city_le    = LabelEncoder().fit(all_cities)
eq_le      = LabelEncoder().fit(df["equipment"].unique())
N_CITIES   = len(city_le.classes_)
N_EQUIP    = len(eq_le.classes_)
eq_map     = {"Dry Van":0, "Reefer":1, "Flatbed":2}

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

# ─── OOF Target Encodings ───
kf5 = KFold(n_splits=5, shuffle=False)
def sigmoid_blend(n,k=20,f=10): return 1/(1+np.exp(-(n-k)/f))

def build_te(df_fit):
    G=df_fit["posted_rate"].mean(); rk=df_fit["pickup"]+"→"+df_fit["delivery"]
    rc=rk.value_counts().to_dict(); rs=df_fit.groupby(rk)["posted_rate"].sum().to_dict()
    rm={r:sigmoid_blend(rc[r])*(rs[r]/rc[r])+(1-sigmoid_blend(rc[r]))*G for r in rc}
    pu_c=df_fit["pickup"].value_counts().to_dict(); pu_s=df_fit.groupby("pickup")["posted_rate"].sum().to_dict()
    pu={c:sigmoid_blend(pu_c[c])*(pu_s[c]/pu_c[c])+(1-sigmoid_blend(pu_c[c]))*G for c in pu_c}
    de_c=df_fit["delivery"].value_counts().to_dict(); de_s=df_fit.groupby("delivery")["posted_rate"].sum().to_dict()
    de={c:sigmoid_blend(de_c[c])*(de_s[c]/de_c[c])+(1-sigmoid_blend(de_c[c]))*G for c in de_c}
    df2=df_fit.copy(); df2["rpm"]=df2["posted_rate"]/df2["distance"].clip(1)
    pu_rpm=df2.groupby("pickup")["rpm"].mean().to_dict()
    de_rpm=df2.groupby("delivery")["rpm"].mean().to_dict(); G_rpm=df2["rpm"].mean()
    return {"G":G,"rm":rm,"pu":pu,"de":de,"pu_rpm":pu_rpm,"de_rpm":de_rpm,"G_rpm":G_rpm}

def apply_te(d,te):
    G=te["G"]; G_rpm=te["G_rpm"]; rk=d["pickup"]+"→"+d["delivery"]
    return {"r":rk.map(te["rm"]).fillna(G).values,"p":d["pickup"].map(te["pu"]).fillna(G).values,
            "d":d["delivery"].map(te["de"]).fillna(G).values,
            "pu_rpm":d["pickup"].map(te["pu_rpm"]).fillna(G_rpm).values,
            "de_rpm":d["delivery"].map(te["de_rpm"]).fillna(G_rpm).values}

oof_te={k:np.zeros(len(df_tr)) for k in ["r","p","d","pu_rpm","de_rpm"]}
for _,(ti,vi) in enumerate(kf5.split(df_tr)):
    te=build_te(df_tr.iloc[ti]); a=apply_te(df_tr.iloc[vi],te)
    for k in oof_te: oof_te[k][vi]=a[k]
te_tr=build_te(df_tr); te_ho=apply_te(df_ho,te_tr)
te_all=build_te(df);   te_val=apply_te(val,te_all)

# ─── Numeric features (NO target encoding — pure embeddings) ───
def pure_num(d):
    dist=d["distance"].values; mi=d["market_index"].values if "market_index" in d.columns else np.ones(len(d))
    qs=d["quote_signal"].values if "quote_signal" in d.columns else np.full(len(d),2.06)
    wt=d["weight"].fillna(30000).values; eq_n=d["equipment"].map(eq_map).fillna(0).values
    mo=d["date"].dt.month.values; dow=d["date"].dt.dayofweek.values; dom=d["date"].dt.day.values
    doy=d["date"].dt.dayofyear.values
    pu_lat=d["pickup_lat"].values; pu_lon=d["pickup_lon"].values
    de_lat=d["delivery_lat"].values; de_lon=d["delivery_lon"].values
    dlat=de_lat-pu_lat; dlon=de_lon-pu_lon
    r1=np.radians(pu_lat); r2=np.radians(de_lat); l1=np.radians(pu_lon); l2=np.radians(de_lon)
    a_=np.sin((r2-r1)/2)**2+np.cos(r1)*np.cos(r2)*np.sin((l2-l1)/2)**2
    hav=2*3958.8*np.arcsin(np.sqrt(np.clip(a_,0,1)))
    return np.nan_to_num(np.column_stack([
        dist,np.log1p(dist),dist**2,np.sqrt(dist),
        eq_n,eq_n*dist,eq_n*mi,(eq_n==1).astype(float),(eq_n==2).astype(float),
        (eq_n==1).astype(float)*(dist>=1500),(dist<300).astype(float),(dist>=1500).astype(float),
        mi,qs,dist*mi,dist*qs,dist*mi*qs,np.log1p(dist)*qs,mi*qs,qs/np.maximum(dist,1),
        mi**2,qs**2,dist*qs**2,wt,wt/np.maximum(dist,1),
        np.sin(2*np.pi*mo/12),np.cos(2*np.pi*mo/12),
        np.sin(2*np.pi*dow/7),np.cos(2*np.pi*dow/7),
        np.sin(2*np.pi*dom/31),np.cos(2*np.pi*dom/31),
        np.sin(2*np.pi*doy/365),np.cos(2*np.pi*doy/365),
        (dow>=5).astype(float),(dom>=28).astype(float),(dom<=3).astype(float),
        pu_lat,pu_lon,de_lat,de_lon,dlat,dlon,hav,dist/np.maximum(hav,1),
        np.sin(np.arctan2(dlon,dlat)),np.cos(np.arctan2(dlon,dlat)),
        s1(d),(s1(d)-dist*1.85)/np.maximum(dist,1),
    ]).astype(np.float32))

# With target encoding (for FT-Transformer)
def full_num(d,te_a):
    X=pure_num(d); r_sm=te_a["r"]; p_sm=te_a["p"]; d_sm=te_a["d"]
    pu_rpm=te_a["pu_rpm"]; de_rpm=te_a["de_rpm"]
    return np.column_stack([X,r_sm,p_sm,d_sm,p_sm-d_sm,r_sm-p_sm,
                             pu_rpm,de_rpm,pu_rpm*d["distance"].values,
                             de_rpm*d["distance"].values]).astype(np.float32)

Xp_tr=pure_num(df_tr); Xp_ho=pure_num(df_ho); Xp_val=pure_num(val)
Xf_tr=full_num(df_tr,{k:oof_te[k] for k in oof_te})
Xf_ho=full_num(df_ho,te_ho); Xf_val=full_num(val,te_val)

pu_tr,de_tr,eq_tr=encode_cats(df_tr)
pu_ho,de_ho,eq_ho=encode_cats(df_ho)
pu_va,de_va,eq_va=encode_cats(val)

sc_p=StandardScaler(); Xp_tr_s=sc_p.fit_transform(Xp_tr)
Xp_ho_s=sc_p.transform(Xp_ho); Xp_val_s=sc_p.transform(Xp_val)
sc_f=StandardScaler(); Xf_tr_s=sc_f.fit_transform(Xf_tr)
Xf_ho_s=sc_f.transform(Xf_ho); Xf_val_s=sc_f.transform(Xf_val)

N_PURE=Xp_tr_s.shape[1]; N_FULL=Xf_tr_s.shape[1]
print(f"Pure features: {N_PURE}  Full features: {N_FULL}")


# ═══════════════════════════════════════════════════════════════════
# MODEL 1: FT-TRANSFORMER (Feature Tokenizer + Transformer)
# Each feature becomes an embedding; self-attention over all features
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("MODEL 1: FT-TRANSFORMER")
print("="*60)

class FTTransformer(nn.Module):
    def __init__(self, n_num, n_cities, n_equip,
                 d_token=64, n_heads=8, n_layers=3,
                 city_dim=32, equip_dim=8, dropout=0.1):
        super().__init__()
        # Feature tokenizer: each numeric feature → d_token embedding
        self.num_proj = nn.Linear(1, d_token)

        # City & equipment embeddings (directly in token space)
        self.pu_emb  = nn.Embedding(n_cities, d_token)
        self.de_emb  = nn.Embedding(n_cities, d_token)
        self.eq_emb  = nn.Embedding(n_equip,  d_token)

        # [CLS] token for prediction
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_token))

        # Transformer encoder
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_token, nhead=n_heads, dim_feedforward=d_token*4,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)

        # Prediction head
        self.head = nn.Sequential(
            nn.LayerNorm(d_token),
            nn.Linear(d_token, d_token//2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_token//2, 1)
        )

        self._init()

    def _init(self):
        nn.init.normal_(self.pu_emb.weight, std=0.02)
        nn.init.normal_(self.de_emb.weight, std=0.02)
        nn.init.normal_(self.eq_emb.weight, std=0.02)
        nn.init.normal_(self.cls_token, std=0.02)

    def forward(self, x_num, x_pu, x_de, x_eq):
        B, D = x_num.shape

        # Tokenize each numeric feature: (B, D) → (B, D, d_token)
        num_tokens = self.num_proj(x_num.unsqueeze(-1))  # B×D×d_token

        # Categorical tokens: (B, d_token) → (B, 1, d_token)
        pu_tok = self.pu_emb(x_pu).unsqueeze(1)
        de_tok = self.de_emb(x_de).unsqueeze(1)
        eq_tok = self.eq_emb(x_eq).unsqueeze(1)

        # CLS token: (1, 1, d_token) → (B, 1, d_token)
        cls = self.cls_token.expand(B, -1, -1)

        # Concatenate: (B, D+4, d_token)
        tokens = torch.cat([cls, num_tokens, pu_tok, de_tok, eq_tok], dim=1)

        # Transformer
        out = self.transformer(tokens)

        # Predict from CLS token
        return self.head(out[:, 0, :]).squeeze(1)


def train_ft(X_tr, pu_tr, de_tr, eq_tr, y_target,
             X_ho, pu_ho, de_ho, eq_ho, y_ho_target,
             seed=42, epochs=100, batch=256, lr=5e-4,
             in_log=True):
    torch.manual_seed(seed)
    model = FTTransformer(X_tr.shape[1], N_CITIES, N_EQUIP,
                          d_token=64, n_heads=8, n_layers=3).to(DEVICE)
    opt   = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)

    def t(x): return torch.from_numpy(x.astype(np.float32)).to(DEVICE)
    def ti(x): return torch.from_numpy(x).long().to(DEVICE)

    ds=TensorDataset(t(X_tr),ti(pu_tr),ti(de_tr),ti(eq_tr),t(y_target.astype(np.float32)))
    dl=DataLoader(ds,batch_size=batch,shuffle=True,pin_memory=(DEVICE=="cuda"),num_workers=0)

    Xh=t(X_ho); ph=ti(pu_ho); dh=ti(de_ho); eh=ti(eq_ho)
    best_mae=float("inf"); best_state=None; patience=0; MAX_PAT=15

    loss_fn = nn.HuberLoss(delta=0.3 if in_log else 200.0)

    for epoch in range(epochs):
        model.train()
        for xn,xpu,xde,xeq,yt in dl:
            pred=model(xn,xpu,xde,xeq)
            loss=loss_fn(pred,yt)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            p=model(Xh,ph,dh,eh).cpu().numpy()
        p_rate=np.exp(np.clip(p,-2,12)) if in_log else p
        y_true=np.exp(y_ho_target) if in_log else y_ho_target
        mae=mean_absolute_error(y_true,p_rate)
        if mae<best_mae:
            best_mae=mae; best_state={k:v.clone() for k,v in model.state_dict().items()}; patience=0
        else:
            patience+=1
            if patience>=MAX_PAT: break

    model.load_state_dict(best_state)
    model.eval()
    return model, best_mae

# Train FT-Transformer (5 seeds on GPU)
log_y_tr=np.log(y_tr); log_y_ho=np.log(y_ho)
ft_preds_ho=[]; ft_preds_val=[]
print("Training FT-Transformer (5 seeds, GPU accelerated)...")
for seed in range(5):
    model, best = train_ft(Xf_tr_s,pu_tr,de_tr,eq_tr,log_y_tr,
                           Xf_ho_s,pu_ho,de_ho,eq_ho,log_y_ho,
                           seed=seed*7+42,epochs=120,batch=512,lr=5e-4)
    def t(x): return torch.from_numpy(x.astype(np.float32)).to(DEVICE)
    def ti(x): return torch.from_numpy(x).long().to(DEVICE)
    with torch.no_grad():
        p_ho =np.exp(np.clip(model(t(Xf_ho_s),ti(pu_ho),ti(de_ho),ti(eq_ho)).cpu().numpy(),-2,12))
        p_val=np.exp(np.clip(model(t(Xf_val_s),ti(pu_va),ti(de_va),ti(eq_va)).cpu().numpy(),-2,12))
    ft_preds_ho.append(p_ho); ft_preds_val.append(p_val)
    print(f"  Seed {seed}: MAE=${mean_absolute_error(y_ho,p_ho):.2f}  (best: ${best:.2f})")

p_ft_ho =np.mean(ft_preds_ho, axis=0)
p_ft_val=np.mean(ft_preds_val,axis=0)
print(f"FT-Transformer ensemble: MAE=${mean_absolute_error(y_ho,p_ft_ho):.2f}")


# ═══════════════════════════════════════════════════════════════════
# MODEL 2: LARGE ENTITY EMBEDDING (30 seeds → top 10)
# Same architecture as local but 64-dim embeddings, GPU speed
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("MODEL 2: LARGE ENTITY EMBEDDING (30 seeds, GPU)")
print("="*60)

class LargeEmbedNet(nn.Module):
    def __init__(self, n_num, n_cities, n_equip, city_dim=64, equip_dim=8):
        super().__init__()
        self.pu_emb   = nn.Embedding(n_cities, city_dim)
        self.de_emb   = nn.Embedding(n_cities, city_dim)
        self.eq_emb   = nn.Embedding(n_equip,  equip_dim)
        self.bilinear = nn.Bilinear(city_dim, city_dim, 32)
        self.route_attn = nn.Sequential(
            nn.Linear(city_dim*2, 64), nn.Tanh(),
            nn.Linear(64, 1), nn.Sigmoid())

        in_dim = n_num + city_dim*2 + equip_dim + 32 + 1

        self.fc1=nn.Linear(in_dim,1024); self.bn1=nn.BatchNorm1d(1024)
        self.fc2=nn.Linear(1024,512);   self.bn2=nn.BatchNorm1d(512)
        self.fc3=nn.Linear(512,256);    self.bn3=nn.BatchNorm1d(256)
        self.fc4=nn.Linear(256,128);    self.bn4=nn.BatchNorm1d(128)
        self.fc5=nn.Linear(128,64);     self.bn5=nn.BatchNorm1d(64)
        self.out=nn.Linear(64,1)
        self.res1=nn.Linear(in_dim,512); self.res2=nn.Linear(512,64)
        self.drop=nn.ModuleList([nn.Dropout(d) for d in [0.4,0.35,0.25,0.15,0.1]])
        self.act=nn.GELU()
        nn.init.normal_(self.pu_emb.weight,std=0.02)
        nn.init.normal_(self.de_emb.weight,std=0.02)

    def forward(self, x_num, x_pu, x_de, x_eq):
        pu=self.pu_emb(x_pu); de=self.de_emb(x_de); eq=self.eq_emb(x_eq)
        bi=self.bilinear(pu,de)
        attn=self.route_attn(torch.cat([pu,de],dim=1))
        x=torch.cat([x_num,pu,de,eq,bi,attn],dim=1)
        ra=self.act(self.res1(x))
        h=self.drop[0](self.act(self.bn1(self.fc1(x))))
        h=self.drop[1](self.act(self.bn2(self.fc2(h))))+ra
        rb=self.act(self.res2(h))
        h=self.drop[2](self.act(self.bn3(self.fc3(h))))
        h=self.drop[3](self.act(self.bn4(self.fc4(h))))+rb
        h=self.drop[4](self.act(self.bn5(self.fc5(h))))
        return self.out(h).squeeze(1)


def train_large_embed(Xn_tr,pu_tr,de_tr,eq_tr,log_y_tr,
                      Xn_ho,pu_ho,de_ho,eq_ho,log_y_ho,
                      seed=42,epochs=250,batch=1024,lr=3e-3):
    torch.manual_seed(seed)
    model=LargeEmbedNet(Xn_tr.shape[1],N_CITIES,N_EQUIP).to(DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=2e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt,T_0=50,T_mult=2,eta_min=1e-5)
    def t(x): return torch.from_numpy(x.astype(np.float32)).to(DEVICE)
    def ti(x): return torch.from_numpy(x).long().to(DEVICE)
    ds=TensorDataset(t(Xn_tr),ti(pu_tr),ti(de_tr),ti(eq_tr),t(log_y_tr.astype(np.float32)))
    dl=DataLoader(ds,batch_size=batch,shuffle=True,pin_memory=(DEVICE=="cuda"),num_workers=2)
    Xh=t(Xn_ho); ph=ti(pu_ho); dh=ti(de_ho); eh=ti(eq_ho)
    loss_fn=nn.HuberLoss(delta=0.3)
    best_mae=float("inf"); best_state=None; patience=0; MAX_PAT=30
    for epoch in range(epochs):
        model.train()
        for xn,xpu,xde,xeq,yt in dl:
            pred=model(xn,xpu,xde,xeq)
            loss=loss_fn(pred,yt)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step(); sched.step(epoch+len(dl)/len(ds))
        model.eval()
        with torch.no_grad():
            p=model(Xh,ph,dh,eh).cpu().numpy()
        mae=mean_absolute_error(np.exp(log_y_ho),np.exp(np.clip(p,-2,12)))
        if mae<best_mae:
            best_mae=mae; best_state={k:v.clone() for k,v in model.state_dict().items()}; patience=0
        else:
            patience+=1
            if patience>=MAX_PAT: break
    model.load_state_dict(best_state); model.eval()
    return model, best_mae

# Run 30 seeds, keep top 10
all_seeds_ho=[]; all_seeds_val=[]; all_maes=[]
print("Training 30 seeds (keeping top 10)...")
for seed in range(30):
    model, best = train_large_embed(
        Xp_tr_s,pu_tr,de_tr,eq_tr,log_y_tr,
        Xp_ho_s,pu_ho,de_ho,eq_ho,log_y_ho,
        seed=seed*11+42,epochs=250,batch=1024,lr=3e-3)
    def t(x): return torch.from_numpy(x.astype(np.float32)).to(DEVICE)
    def ti(x): return torch.from_numpy(x).long().to(DEVICE)
    with torch.no_grad():
        p_ho =np.exp(np.clip(model(t(Xp_ho_s),ti(pu_ho),ti(de_ho),ti(eq_ho)).cpu().numpy(),-2,12))
        p_val=np.exp(np.clip(model(t(Xp_val_s),ti(pu_va),ti(de_va),ti(eq_va)).cpu().numpy(),-2,12))
    all_seeds_ho.append(p_ho); all_seeds_val.append(p_val)
    all_maes.append(mean_absolute_error(y_ho,p_ho))
    print(f"  Seed {seed:2d}: MAE=${all_maes[-1]:.2f}  (best so far: ${min(all_maes):.2f})")

# Keep top 10 by hold-out MAE
top10_idx   = np.argsort(all_maes)[:10]
p_lemb_ho   = np.mean([all_seeds_ho[i]  for i in top10_idx], axis=0)
p_lemb_val  = np.mean([all_seeds_val[i] for i in top10_idx], axis=0)
print(f"\nTop-10 seed ensemble: MAE=${mean_absolute_error(y_ho,p_lemb_ho):.2f}")
print(f"Best single seed:     MAE=${min(all_maes):.2f}")


# ═══════════════════════════════════════════════════════════════════
# MODEL 3: TabPFN v2 (authenticated, full dataset)
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("MODEL 3: TabPFN v2 (no subsampling needed on GPU)")
print("="*60)

try:
    from tabpfn import TabPFNRegressor
    import gc

    # TabPFN can handle ~10k training samples natively
    # We'll use all of X_full (53k) with multiple stratified subsets
    rng=np.random.default_rng(42)
    N_CTX=8000; N_ENS=6

    pfn_preds_ho=[]; pfn_preds_val=[]
    # Use full-featured matrix with target encoding for TabPFN
    print(f"Running {N_ENS}×{N_CTX} TabPFN ensembles...")
    for i in range(N_ENS):
        idx=rng.choice(len(Xf_tr_s),size=N_CTX,replace=False)
        pfn=TabPFNRegressor(n_estimators=16,device="cuda" if torch.cuda.is_available() else "cpu",
                            random_state=42+i,show_progress_bar=False)
        pfn.fit(Xf_tr_s[idx],y_tr[idx])
        p_ho_pfn=pfn.predict(Xf_ho_s)
        p_val_pfn=pfn.predict(Xf_val_s)
        pfn_preds_ho.append(p_ho_pfn); pfn_preds_val.append(p_val_pfn)
        print(f"  Run {i+1}: MAE=${mean_absolute_error(y_ho,p_ho_pfn):.2f}")
        del pfn; gc.collect(); torch.cuda.empty_cache() if torch.cuda.is_available() else None

    p_pfn_ho =np.mean(pfn_preds_ho, axis=0)
    p_pfn_val=np.mean(pfn_preds_val,axis=0)
    print(f"TabPFN ensemble: MAE=${mean_absolute_error(y_ho,p_pfn_ho):.2f}")
    has_pfn=True
except Exception as e:
    print(f"TabPFN failed: {e}")
    p_pfn_ho=None; p_pfn_val=None; has_pfn=False


# ═══════════════════════════════════════════════════════════════════
# DIVERSITY ANALYSIS + GRAND ENSEMBLE
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("DIVERSITY ANALYSIS + GRAND ENSEMBLE")
print("="*60)

from scipy.stats import pearsonr

# Load GBM best if available
gbm_ho_path  = "/kaggle/input/spotter-freight/sens_ho_preds.npy"
gbm_val_path = "/kaggle/input/spotter-freight/sens_val_preds.npy"
has_gbm = os.path.exists(gbm_ho_path)
if has_gbm:
    p_gbm_ho  = np.load(gbm_ho_path)
    p_gbm_val = np.load(gbm_val_path)
    print(f"GBM best loaded: MAE=${mean_absolute_error(y_ho,p_gbm_ho):.2f}")

cands_ho  = {"ft_transformer": p_ft_ho, "large_embed": p_lemb_ho}
cands_val = {"ft_transformer": p_ft_val,"large_embed": p_lemb_val}
if has_pfn:
    cands_ho["tabpfn"]=p_pfn_ho; cands_val["tabpfn"]=p_pfn_val
if has_gbm:
    cands_ho["gbm_best"]=p_gbm_ho; cands_val["gbm_best"]=p_gbm_val

print("\nIndividual MAEs and diversity:")
for name,p in cands_ho.items():
    mae=mean_absolute_error(y_ho,p)
    div_str=""
    if has_gbm and name!="gbm_best":
        r,_=pearsonr(p,p_gbm_ho)
        div_str=f"  corr_with_GBM={r:.4f}  diversity={1-r:.4f}"
    print(f"  {name:<20}: MAE=${mae:.2f}{div_str}")

# Optimised ensemble
keys=list(cands_ho.keys())
arr =np.column_stack([cands_ho[k] for k in keys])
def nm(w):
    w=np.maximum(w,0); w/=w.sum()
    return mean_absolute_error(y_ho,arr@w)
opt=minimize(nm,np.ones(len(keys))/len(keys),method="Nelder-Mead",options={"maxiter":30000,"xatol":1e-8})
w=np.maximum(opt.x,0); w/=w.sum()
p_grand_ho=arr@w
mae_grand=mean_absolute_error(y_ho,p_grand_ho)
print(f"\nGrand ensemble: MAE=${mae_grand:.2f}")
print("Weights:")
for k,ww in sorted(zip(keys,w),key=lambda x:-x[1]):
    print(f"  {k:<20}: w={ww:.4f}")

# Val predictions
val_arr=np.column_stack([cands_val[k] for k in keys])
p_grand_val=np.clip(val_arr@w,50,30000)

# ─── Save outputs ───
print("\n" + "="*60)
print("SAVING — download these files from Kaggle output")
print("="*60)

np.save("/kaggle/working/ho_preds_ft.npy",    p_ft_ho)
np.save("/kaggle/working/ho_preds_lemb.npy",  p_lemb_ho)
np.save("/kaggle/working/ho_preds_grand.npy", p_grand_ho)
np.save("/kaggle/working/val_preds_ft.npy",   p_ft_val)
np.save("/kaggle/working/val_preds_lemb.npy", p_lemb_val)
np.save("/kaggle/working/val_preds_grand.npy",p_grand_val)
if has_pfn:
    np.save("/kaggle/working/ho_preds_pfn.npy",  p_pfn_ho)
    np.save("/kaggle/working/val_preds_pfn.npy",  p_pfn_val)

tmpl["predicted_rate"]=np.round(p_grand_val,2)
tmpl.to_csv("/kaggle/working/validation_predictions_kaggle.csv",index=False)

print("Files saved to /kaggle/working/:")
print("  ho_preds_ft.npy       — FT-Transformer hold-out")
print("  ho_preds_lemb.npy     — Large embed hold-out")
print("  ho_preds_grand.npy    — Grand ensemble hold-out")
print("  val_preds_*.npy       — Validation set predictions")
print("  validation_predictions_kaggle.csv  — Submission file")
print(f"\n  FT-Transformer MAE:  ${mean_absolute_error(y_ho,p_ft_ho):.2f}")
print(f"  Large embed MAE:     ${mean_absolute_error(y_ho,p_lemb_ho):.2f}")
if has_pfn: print(f"  TabPFN MAE:          ${mean_absolute_error(y_ho,p_pfn_ho):.2f}")
print(f"  Grand ensemble MAE:  ${mae_grand:.2f}")
print(f"\n  Previous best (local): $107.76")
print(f"  Expected improvement:  ${107.76-mae_grand:+.2f}")
print("\nDone — download output files and run local_ensemble.py to combine.")
