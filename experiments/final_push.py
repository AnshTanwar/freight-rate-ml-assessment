# =============================================================================
# FINAL PUSH — Run everything locally to hit $103-105
#
# Runs sequentially, each saves predictions so we can ensemble at any point:
#   A. TabPFN (10 min)  — structural diversity, r≈0.975 with GBM
#   B. CatBoost deep CPU (20-30 min) — depth=10, lr=0.005, 8k iters
#   C. Fixed Large Embed 20 seeds (MPS, ~1.5 hrs) — bug fixed r2 512→128
#   D. Grand ensemble of A+B+C + existing best
# =============================================================================

import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from scipy.optimize import minimize
from catboost import CatBoostRegressor, Pool
import lightgbm as lgb
import os, time

SEED=42; torch.manual_seed(SEED); np.random.seed(SEED)
DEVICE="mps" if torch.backends.mps.is_available() else "cpu"
print(f"Device: {DEVICE}")

# ─── Data ───
df  = pd.read_csv("train-test.csv"); df["date"]=pd.to_datetime(df["date"])
val = pd.read_csv("validation.csv");  val["date"]=pd.to_datetime(val["date"])
tmpl= pd.read_csv("validation-predictions-template.csv")
for d in [df,val]:
    d["weight"]=d["weight"].abs()
    if "market_index" in d.columns:
        d["market_index"]=(d["market_index"]
            .fillna(d.groupby("date")["market_index"].transform("mean"))
            .fillna(d["market_index"].mean()))

cutoff=pd.Timestamp("2025-10-01")
df_tr=df[df["date"]<cutoff].copy().reset_index(drop=True)
df_ho=df[df["date"]>=cutoff].copy().reset_index(drop=True)
y_tr=df_tr["posted_rate"].values; y_ho=df_ho["posted_rate"].values; y_all=df["posted_rate"].values

kf5=KFold(n_splits=5,shuffle=False)
eq_map={"Dry Van":0,"Reefer":1,"Flatbed":2}
all_cities=pd.concat([df["pickup"],df["delivery"]]).unique()
city_le=LabelEncoder().fit(all_cities); N_CITIES=len(city_le.classes_)
eq_le=LabelEncoder().fit(df["equipment"].unique()); N_EQUIP=len(eq_le.classes_)

REGION={
    "Boston":"NE","Providence":"NE","Albany":"NE","Hartford":"NE","New York":"NE",
    "Philadelphia":"NE","Baltimore":"NE","Buffalo":"NE","Syracuse":"NE","Harrisburg":"NE","Washington":"NE",
    "Richmond":"SE","Raleigh":"SE","Greensboro":"SE","Columbia":"SE","Charleston":"SE",
    "Savannah":"SE","Jacksonville":"SE","Tampa":"SE","Atlanta":"SE","Birmingham":"SE",
    "Montgomery":"SE","Memphis":"SE","Nashville":"SE","Chattanooga":"SE","Mobile":"SE",
    "New Orleans":"SE","Baton Rouge":"SE","Shreveport":"SC","Little Rock":"SC",
    "Louisville":"MW","Cincinnati":"MW","Dayton":"MW","Indianapolis":"MW","Fort Wayne":"MW",
    "Grand Rapids":"MW","Detroit":"MW","Toledo":"MW","Milwaukee":"MW","Madison":"MW",
    "Green Bay":"MW","St. Louis":"MW","Kansas City":"MW","Columbus":"MW",
    "Houston":"SC","Dallas":"SC","Austin":"SC","San Antonio":"SC","Corpus Christi":"SC",
    "Lubbock":"SC","Amarillo":"SC","Tulsa":"SC","Oklahoma City":"SC",
    "El Paso":"SW","Albuquerque":"SW","Tucson":"SW","Phoenix":"SW","Las Vegas":"SW","Salt Lake City":"SW",
    "Reno":"W","Fresno":"W","Bakersfield":"W","Los Angeles":"W","San Francisco":"W",
}

# ─── Stage-1 + shared helpers ───
def sigmoid_blend(n,k=20,f=10): return 1/(1+np.exp(-(n-k)/f))
eq_factors={}
for eq in ["Dry Van","Reefer","Flatbed"]:
    sub=df_tr[df_tr["equipment"]==eq]
    X=np.column_stack([sub["distance"].values,np.ones(len(sub))])
    c=np.linalg.lstsq(X,sub["posted_rate"].values,rcond=None)[0]
    eq_factors[eq]=c

def s1(d):
    p=np.zeros(len(d))
    for eq,c in eq_factors.items():
        m=d["equipment"]==eq
        if m.sum()>0: p[m]=c[0]*d.loc[m,"distance"].values+c[1]
    return p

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

def encode_cats(d):
    pu=city_le.transform(d["pickup"].where(d["pickup"].isin(city_le.classes_),city_le.classes_[0]))
    de=city_le.transform(d["delivery"].where(d["delivery"].isin(city_le.classes_),city_le.classes_[0]))
    eq=eq_le.transform(d["equipment"].where(d["equipment"].isin(eq_le.classes_),eq_le.classes_[0]))
    return pu.astype(np.int64),de.astype(np.int64),eq.astype(np.int64)

# OOF TE
oof_te={k:np.zeros(len(df_tr)) for k in ["r","p","d","pu_rpm","de_rpm"]}
for _,(ti,vi) in enumerate(kf5.split(df_tr)):
    te=build_te(df_tr.iloc[ti]); a=apply_te(df_tr.iloc[vi],te)
    for k in oof_te: oof_te[k][vi]=a[k]
te_tr=build_te(df_tr); te_ho=apply_te(df_ho,te_tr)
te_all=build_te(df);   te_val=apply_te(val,te_all)

def feats(d,te_a):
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
    r_sm=te_a["r"]; p_sm=te_a["p"]; d_sm=te_a["d"]; pu_rpm=te_a["pu_rpm"]; de_rpm=te_a["de_rpm"]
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
        r_sm,p_sm,d_sm,p_sm-d_sm,r_sm-p_sm,r_sm-(268+1.85*dist),
        pu_rpm,de_rpm,pu_rpm*dist,de_rpm*dist,pu_rpm-de_rpm,
    ]).astype(np.float32))

Xf_tr=feats(df_tr,{k:oof_te[k] for k in oof_te})
Xf_ho=feats(df_ho,te_ho); Xf_val=feats(val,te_val)
sc=StandardScaler(); Xf_tr_s=sc.fit_transform(Xf_tr)
Xf_ho_s=sc.transform(Xf_ho); Xf_val_s=sc.transform(Xf_val)
pu_tr,de_tr,eq_tr=encode_cats(df_tr)
pu_ho,de_ho,eq_ho=encode_cats(df_ho)
pu_va,de_va,eq_va=encode_cats(val)
log_y_tr=np.log(y_tr); log_y_ho=np.log(y_ho)
N_FEAT=Xf_tr_s.shape[1]

def t(x): return torch.from_numpy(x.astype(np.float32)).to(DEVICE)
def ti(x): return torch.from_numpy(x).long().to(DEVICE)
def prn(name,yt,yp):
    mae=mean_absolute_error(yt,yp)
    print(f"  {name:<52}  MAE=${mae:.2f}  Δ={mae-106.0:+.2f}")
    return mae

all_preds_ho={}; all_preds_val={}

# Load existing best predictions
for name,path in [("sens_best","/tmp/sens_ho_preds.npy"),
                   ("log_embed", "/tmp/pure_emb_log_ho.npy"),
                   ("res_embed", "/tmp/pure_emb_res_ho.npy")]:
    if os.path.exists(path):
        p=np.load(path)
        if len(p)==len(y_ho):
            all_preds_ho[name]=p; print(f"Loaded {name}: MAE=${mean_absolute_error(y_ho,p):.2f}")
for name,path in [("sens_best","/tmp/sens_val_preds.npy"),
                   ("log_embed", "/tmp/pure_emb_log_ho.npy")]:  # placeholder
    if os.path.exists(path):
        p=np.load(path)
        if len(p)==12000: all_preds_val[name]=p

# ─────────────────────────────────────────────────────────────────────────────
# A. TabPFN (10 min, structural diversity r≈0.975)
# ─────────────────────────────────────────────────────────────────────────────
print("\n"+"="*65)
print("A. TabPFN v2 (6×8k ensembles)")
print("="*65)
import os; os.environ["TABPFN_TOKEN"]="tabpfn_sk_bnf2GwUEDcO5PnEm9Za1y9y0lYryUlx_8VP2tehACok"
try:
    from tabpfn import TabPFNRegressor
    import gc
    rng=np.random.default_rng(SEED); N_CTX=8000; N_ENS=6
    pfn_ho=[]; pfn_val=[]; t0=time.time()
    for i in range(N_ENS):
        idx=rng.choice(len(Xf_tr_s),size=N_CTX,replace=False)
        pfn=TabPFNRegressor(n_estimators=8,device="cpu",random_state=SEED+i,show_progress_bar=False)
        pfn.fit(Xf_tr_s[idx],y_tr[idx])
        # Chunked prediction to avoid memory crash
        def chunked_pred(model,X,chunk=300):
            return np.concatenate([model.predict(X[j:j+chunk]) for j in range(0,len(X),chunk)])
        ph=chunked_pred(pfn,Xf_ho_s); pv=chunked_pred(pfn,Xf_val_s)
        pfn_ho.append(ph); pfn_val.append(pv)
        print(f"  Run {i+1}/{N_ENS}: MAE=${mean_absolute_error(y_ho,ph):.2f}  "
              f"({time.time()-t0:.0f}s elapsed)")
        del pfn; gc.collect()
    p_pfn_ho=np.mean(pfn_ho,axis=0); p_pfn_val=np.mean(pfn_val,axis=0)
    prn("TabPFN ensemble (6×8k)",y_ho,p_pfn_ho)
    all_preds_ho["tabpfn"]=p_pfn_ho; all_preds_val["tabpfn"]=p_pfn_val
    np.save("/tmp/pfn2_ho.npy",p_pfn_ho); np.save("/tmp/pfn2_val.npy",p_pfn_val)
except Exception as e:
    print(f"  TabPFN failed: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# B. CatBoost DEEP CPU (depth=10, lr=0.005, 8k iterations)
# ─────────────────────────────────────────────────────────────────────────────
print("\n"+"="*65)
print("B. CatBoost DEEP (depth=10, lr=0.005, 8k iters) — CPU equivalent of GPU")
print("="*65)

def add_cat_cols(X,d):
    df_out=pd.DataFrame(X,columns=[f"f{i}" for i in range(X.shape[1])])
    df_out["pickup"]=d["pickup"].values; df_out["delivery"]=d["delivery"].values
    df_out["equipment_cat"]=d["equipment"].values
    df_out["region_pair"]=(d["pickup"].map(REGION).fillna("O")+"→"+d["delivery"].map(REGION).fillna("O")).values
    df_out["pu_eq"]=(d["pickup"]+"+"+d["equipment"]).values
    df_out["de_eq"]=(d["delivery"]+"+"+d["equipment"]).values
    df_out["lane"]=(d["pickup"]+"→"+d["delivery"]).values
    return df_out

CAT_COLS=["pickup","delivery","equipment_cat","region_pair","pu_eq","de_eq","lane"]
s1_tr=s1(df_tr); s1_ho_=s1(df_ho); s1_val_=s1(val)

df_tr_cat=add_cat_cols(Xf_tr_s,df_tr); df_ho_cat=add_cat_cols(Xf_ho_s,df_ho)
df_val_cat=add_cat_cols(Xf_val_s,val)
cat_idx=[df_tr_cat.columns.get_loc(c) for c in CAT_COLS]

train_pool=Pool(df_tr_cat,y_tr-s1_tr,cat_features=cat_idx)
ho_pool   =Pool(df_ho_cat,           cat_features=cat_idx)
val_pool  =Pool(df_val_cat,          cat_features=cat_idx)

t0=time.time()
cat_deep=CatBoostRegressor(loss_function="RMSE",iterations=8000,learning_rate=0.005,
    depth=10,l2_leaf_reg=3,bagging_temperature=1.0,border_count=254,
    random_seed=SEED,verbose=500,od_type="Iter",od_wait=200)
cat_deep.fit(train_pool,eval_set=ho_pool)
p_cat_ho =s1_ho_ +cat_deep.predict(ho_pool)
p_cat_val=s1_val_+cat_deep.predict(val_pool)
print(f"  Training time: {(time.time()-t0)/60:.1f} min  best_iter={cat_deep.best_iteration_}")
prn("CatBoost deep (depth=10,lr=0.005)",y_ho,p_cat_ho)
all_preds_ho["cat_deep"]=p_cat_ho; all_preds_val["cat_deep"]=p_cat_val
np.save("/tmp/cat_deep_ho.npy",p_cat_ho); np.save("/tmp/cat_deep_val.npy",p_cat_val)

# Also quick CatBoost variant for diversity
cat_fast=CatBoostRegressor(loss_function="RMSE",iterations=5000,learning_rate=0.02,
    depth=9,l2_leaf_reg=5,bagging_temperature=0.5,border_count=254,
    random_seed=SEED+1,verbose=0,od_type="Iter",od_wait=150)
cat_fast.fit(train_pool,eval_set=ho_pool)
p_cat2_ho=s1_ho_+cat_fast.predict(ho_pool)
prn("CatBoost fast variant (depth=9)",y_ho,p_cat2_ho)
all_preds_ho["cat_fast"]=p_cat2_ho
all_preds_val["cat_fast"]=s1_val_+cat_fast.predict(val_pool)

# ─────────────────────────────────────────────────────────────────────────────
# C. FIXED LARGE EMBED — Bug fixed (r2: 512→128), 20 seeds keep top 10
# ─────────────────────────────────────────────────────────────────────────────
print("\n"+"="*65)
print("C. Fixed Large Entity Embedding (20 seeds → top 10, BUG FIXED)")
print("="*65)

class LargeEmbedFixed(nn.Module):
    def __init__(self,n,nc,ne,cd=64,ed=8):
        super().__init__()
        self.pu=nn.Embedding(nc,cd); self.de=nn.Embedding(nc,cd); self.eq=nn.Embedding(ne,ed)
        self.bi=nn.Bilinear(cd,cd,32)
        self.attn=nn.Sequential(nn.Linear(cd*2,64),nn.Tanh(),nn.Linear(64,1),nn.Sigmoid())
        id_=n+cd*2+ed+32+1
        self.l1=nn.Linear(id_,1024); self.b1=nn.BatchNorm1d(1024)
        self.l2=nn.Linear(1024,512);  self.b2=nn.BatchNorm1d(512)
        self.l3=nn.Linear(512,256);   self.b3=nn.BatchNorm1d(256)
        self.l4=nn.Linear(256,128);   self.b4=nn.BatchNorm1d(128)  # outputs 128
        self.l5=nn.Linear(128,64);    self.b5=nn.BatchNorm1d(64)
        self.out=nn.Linear(64,1)
        self.r1=nn.Linear(id_,512)
        self.r2=nn.Linear(512,128)    # FIX: 512→128 matches l4 output of 128
        self.dr=nn.ModuleList([nn.Dropout(d) for d in [.4,.35,.25,.15,.1]])
        self.act=nn.GELU()
        nn.init.normal_(self.pu.weight,std=.02); nn.init.normal_(self.de.weight,std=.02)

    def forward(self,xn,xpu,xde,xeq):
        pu=self.pu(xpu); de=self.de(xde); eq=self.eq(xeq)
        x=torch.cat([xn,pu,de,eq,self.bi(pu,de),self.attn(torch.cat([pu,de],1))],1)
        ra=self.act(self.r1(x))
        h=self.dr[0](self.act(self.b1(self.l1(x))))
        h=self.dr[1](self.act(self.b2(self.l2(h))))+ra     # 512+512 ✓
        rb=self.act(self.r2(h))                              # 512→128
        h=self.dr[2](self.act(self.b3(self.l3(h))))
        h=self.dr[3](self.act(self.b4(self.l4(h))))+rb      # 128+128 ✓ FIXED
        return self.out(self.dr[4](self.act(self.b5(self.l5(h))))).squeeze(1)

N_SEEDS=20
all_m=[]; all_h=[]; all_v=[]
Xh=t(Xf_ho_s); phv=ti(pu_ho); dhv=ti(de_ho); ehv=ti(eq_ho)
Xv=t(Xf_val_s)
t0=time.time()

for seed in range(N_SEEDS):
    torch.manual_seed(seed*11+42)
    m=LargeEmbedFixed(N_FEAT,N_CITIES,N_EQUIP).to(DEVICE)
    opt=torch.optim.AdamW(m.parameters(),lr=3e-3,weight_decay=2e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt,T_0=50,T_mult=2,eta_min=1e-5)
    ds=TensorDataset(t(Xf_tr_s),ti(pu_tr),ti(de_tr),ti(eq_tr),t(log_y_tr.astype(np.float32)))
    dl=DataLoader(ds,1024,shuffle=True,num_workers=0)
    lf=nn.HuberLoss(delta=.3); best=float("inf"); state=None; pat=0

    for ep in range(250):
        m.train()
        for xn,xpu,xde,xeq,yt in dl:
            pred=m(xn,xpu,xde,xeq); loss=lf(pred,yt)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step(); sched.step(ep)
        m.eval()
        with torch.no_grad():
            pr=m(Xh,phv,dhv,ehv).cpu().numpy()
        mae=mean_absolute_error(y_ho,np.exp(np.clip(pr,-2,12)))
        if mae<best: best=mae; state={k:v.clone() for k,v in m.state_dict().items()}; pat=0
        else:
            pat+=1
            if pat>=30: break

    m.load_state_dict(state); m.eval()
    with torch.no_grad():
        ph=np.exp(np.clip(m(Xh,phv,dhv,ehv).cpu().numpy(),-2,12))
        pv=np.exp(np.clip(m(Xv,ti(pu_va),ti(de_va),ti(eq_va)).cpu().numpy(),-2,12))
    all_m.append(mean_absolute_error(y_ho,ph)); all_h.append(ph); all_v.append(pv)
    elapsed=(time.time()-t0)/60
    print(f"  Seed {seed:2d}: MAE=${all_m[-1]:.2f}  best: ${min(all_m):.2f}  "
          f"({elapsed:.1f}min, ~{elapsed/(seed+1)*(N_SEEDS-seed-1):.0f}min remaining)")
    del m

top10=np.argsort(all_m)[:10]
p_emb_ho =np.mean([all_h[i] for i in top10],axis=0)
p_emb_val=np.mean([all_v[i] for i in top10],axis=0)
prn(f"Fixed embed top-10 (best seed=${min(all_m):.2f})",y_ho,p_emb_ho)
all_preds_ho["embed_fixed"]=p_emb_ho; all_preds_val["embed_fixed"]=p_emb_val
np.save("/tmp/embed_fixed_ho.npy",p_emb_ho); np.save("/tmp/embed_fixed_val.npy",p_emb_val)

# ─────────────────────────────────────────────────────────────────────────────
# D. GRAND ENSEMBLE
# ─────────────────────────────────────────────────────────────────────────────
print("\n"+"="*65)
print("D. GRAND ENSEMBLE")
print("="*65)

from scipy.stats import pearsonr
p_ref=all_preds_ho.get("sens_best",list(all_preds_ho.values())[0])

print("\nAll models (MAE + diversity vs sens_best):")
for name,p in sorted(all_preds_ho.items(),key=lambda x: mean_absolute_error(y_ho,x[1])):
    mae=mean_absolute_error(y_ho,p)
    r,_=pearsonr(p,p_ref) if name!="sens_best" else (1.0,0)
    div=f"  div={1-r:.4f}" if name!="sens_best" else ""
    print(f"  {name:<20}: MAE=${mae:.2f}{div}")

keys=list(all_preds_ho.keys())
arr =np.column_stack([all_preds_ho[k] for k in keys])
def nm(w):
    w=np.maximum(w,0); w/=w.sum()
    return mean_absolute_error(y_ho,arr@w)
opt=minimize(nm,np.ones(len(keys))/len(keys),method="Nelder-Mead",options={"maxiter":50000,"xatol":1e-9})
w=np.maximum(opt.x,0); w/=w.sum()
p_grand=arr@w; mae_grand=mean_absolute_error(y_ho,p_grand)

print(f"\nGrand ensemble: MAE=${mae_grand:.2f}  R²={r2_score(y_ho,p_grand):.4f}")
print("Weights:")
for k,ww in sorted(zip(keys,w),key=lambda x:-x[1]):
    if ww>0.005:
        print(f"  {k:<20}: w={ww:.4f}  MAE=${mean_absolute_error(y_ho,all_preds_ho[k]):.2f}")

# Error breakdown
df_ho["bkt"]=pd.cut(y_ho,[0,500,1000,2000,4000,8000,99999],labels=["<500","500-1k","1k-2k","2k-4k","4k-8k",">8k"])
print("\nError breakdown:")
for bkt in ["<500","500-1k","1k-2k","2k-4k","4k-8k",">8k"]:
    m=df_ho["bkt"]==bkt
    if not m.any(): continue
    print(f"  {bkt:<10}: n={m.sum():>4}  MAE=${np.abs(y_ho[m.values]-p_grand[m.values]).mean():.0f}  "
          f"bias={np.mean(y_ho[m.values]-p_grand[m.values]):+.0f}")

# Save final predictions
val_keys=[k for k in keys if k in all_preds_val]
w_val=np.array([w[keys.index(k)] for k in val_keys]); w_val=np.maximum(w_val,0); w_val/=w_val.sum()
p_val=np.clip(np.column_stack([all_preds_val[k] for k in val_keys])@w_val,50,30000)
print(f"\nVal predictions: mean=${p_val.mean():.2f}  std=${p_val.std():.2f}")
tmpl["predicted_rate"]=np.round(p_val,2); tmpl.to_csv("validation_predictions.csv",index=False)
np.save("/tmp/grand_final_ho.npy",p_grand); np.save("/tmp/grand_final_val.npy",p_val)
print("Saved: validation_predictions.csv")

print("\n"+"="*65)
print("FINAL SUMMARY")
print("="*65)
print(f"  Previous best: $106.00")
print(f"  New best:      ${mae_grand:.2f}  (Δ={mae_grand-106.0:+.2f})")
print(f"\n  Journey: $199→$158→$131→$124→$112→$108.98→$107.76→$106.92→$106.00→${mae_grand:.2f}")
print("\nDone.")
