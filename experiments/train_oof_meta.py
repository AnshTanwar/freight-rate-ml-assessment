# =============================================================================
# TRAINING-OOF META-STACKER
#
# Instead of meta-learner trained on 4,853 Oct hold-out samples,
# train it on 43,147 training samples using proper 5-fold OOF.
#
# Step 1: 5-fold OOF predictions from 3 diverse base models on training data
#         (LGB fast, CatBoost, Entity Embedding mini)
# Step 2: Build meta features from OOF disagreements + load context
# Step 3: Train LGB meta-learner on 43k training residuals
# Step 4: Apply to hold-out and val → compare with $89.93
# =============================================================================

import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch, torch.nn as nn, time, os
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error
from scipy.optimize import minimize
from catboost import CatBoostRegressor, Pool
import lightgbm as lgb

SEED=42; torch.manual_seed(SEED); np.random.seed(SEED)
DEVICE="mps" if torch.backends.mps.is_available() else "cpu"
print(f"Device: {DEVICE}", flush=True)

# ─── Data ───
df   = pd.read_csv("train-test.csv"); df["date"]=pd.to_datetime(df["date"])
val  = pd.read_csv("validation.csv"); val["date"]=pd.to_datetime(val["date"])
tmpl = pd.read_csv("validation-predictions-template.csv")
for d in [df,val]:
    d["weight"]=d["weight"].abs()
    if "market_index" in d.columns:
        d["market_index"]=(d["market_index"]
            .fillna(d.groupby("date")["market_index"].transform("mean"))
            .fillna(d["market_index"].mean()))

cutoff=pd.Timestamp("2025-10-01")
df_tr=df[df["date"]<cutoff].copy().reset_index(drop=True)
df_ho=df[df["date"]>=cutoff].copy().reset_index(drop=True)
y_tr=df_tr["posted_rate"].values
y_ho=df_ho["posted_rate"].values
y_all=df["posted_rate"].values

print(f"Train:{len(df_tr):,}  HO:{len(df_ho):,}  Val:{len(val):,}", flush=True)

# ─── Shared feature builders ───
eq_map={"Dry Van":0,"Reefer":1,"Flatbed":2}
all_cities=pd.concat([df["pickup"],df["delivery"]]).unique()
city_le=LabelEncoder().fit(all_cities); N_CITIES=len(city_le.classes_)
eq_le=LabelEncoder().fit(df["equipment"].unique()); N_EQUIP=len(eq_le.classes_)

REGION={"Boston":"NE","Providence":"NE","Albany":"NE","Hartford":"NE","New York":"NE","Philadelphia":"NE","Baltimore":"NE","Buffalo":"NE","Syracuse":"NE","Harrisburg":"NE","Washington":"NE","Richmond":"SE","Raleigh":"SE","Greensboro":"SE","Columbia":"SE","Charleston":"SE","Savannah":"SE","Jacksonville":"SE","Tampa":"SE","Atlanta":"SE","Birmingham":"SE","Montgomery":"SE","Memphis":"SE","Nashville":"SE","Chattanooga":"SE","Mobile":"SE","New Orleans":"SE","Baton Rouge":"SE","Shreveport":"SC","Little Rock":"SC","Louisville":"MW","Cincinnati":"MW","Dayton":"MW","Indianapolis":"MW","Fort Wayne":"MW","Grand Rapids":"MW","Detroit":"MW","Toledo":"MW","Milwaukee":"MW","Madison":"MW","Green Bay":"MW","St. Louis":"MW","Kansas City":"MW","Columbus":"MW","Houston":"SC","Dallas":"SC","Austin":"SC","San Antonio":"SC","Corpus Christi":"SC","Lubbock":"SC","Amarillo":"SC","Tulsa":"SC","Oklahoma City":"SC","El Paso":"SW","Albuquerque":"SW","Tucson":"SW","Phoenix":"SW","Las Vegas":"SW","Salt Lake City":"SW","Reno":"W","Fresno":"W","Bakersfield":"W","Los Angeles":"W","San Francisco":"W"}

def sigmoid_blend(n,k=20,f=10): return 1/(1+np.exp(-(n-k)/f))
eq_factors={}
for eq in ["Dry Van","Reefer","Flatbed"]:
    sub=df_tr[df_tr["equipment"]==eq]
    X=np.column_stack([sub["distance"].values,np.ones(len(sub))])
    eq_factors[eq]=np.linalg.lstsq(X,sub["posted_rate"].values,rcond=None)[0]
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

def feats(d,te_a):
    dist=d["distance"].values; mi=d["market_index"].values if "market_index" in d.columns else np.ones(len(d))
    qs=d["quote_signal"].values if "quote_signal" in d.columns else np.full(len(d),2.06)
    wt=d["weight"].fillna(30000).values; eq_n=d["equipment"].map(eq_map).fillna(0).values
    mo=d["date"].dt.month.values; dow=d["date"].dt.dayofweek.values
    dom=d["date"].dt.day.values; doy=d["date"].dt.dayofyear.values
    pu_lat=d["pickup_lat"].values; pu_lon=d["pickup_lon"].values
    de_lat=d["delivery_lat"].values; de_lon=d["delivery_lon"].values
    dlat=de_lat-pu_lat; dlon=de_lon-pu_lon
    r1=np.radians(pu_lat); r2=np.radians(de_lat); l1=np.radians(pu_lon); l2=np.radians(de_lon)
    a_=np.sin((r2-r1)/2)**2+np.cos(r1)*np.cos(r2)*np.sin((l2-l1)/2)**2
    hav=2*3958.8*np.arcsin(np.sqrt(np.clip(a_,0,1)))
    r_sm=te_a["r"]; p_sm=te_a["p"]; d_sm=te_a["d"]; pu_rpm=te_a["pu_rpm"]; de_rpm=te_a["de_rpm"]
    return np.nan_to_num(np.column_stack([
        dist,np.log1p(dist),dist**2,np.sqrt(dist),eq_n,eq_n*dist,eq_n*mi,
        (eq_n==1).astype(float),(eq_n==2).astype(float),
        (eq_n==1).astype(float)*(dist>=1500),(dist<300).astype(float),(dist>=1500).astype(float),
        mi,qs,dist*mi,dist*qs,dist*mi*qs,np.log1p(dist)*qs,mi*qs,qs/np.maximum(dist,1),
        mi**2,qs**2,dist*qs**2,wt,wt/np.maximum(dist,1),
        np.sin(2*np.pi*mo/12),np.cos(2*np.pi*mo/12),np.sin(2*np.pi*dow/7),np.cos(2*np.pi*dow/7),
        np.sin(2*np.pi*dom/31),np.cos(2*np.pi*dom/31),np.sin(2*np.pi*doy/365),np.cos(2*np.pi*doy/365),
        (dow>=5).astype(float),(dom>=28).astype(float),(dom<=3).astype(float),
        pu_lat,pu_lon,de_lat,de_lon,dlat,dlon,hav,dist/np.maximum(hav,1),
        np.sin(np.arctan2(dlon,dlat)),np.cos(np.arctan2(dlon,dlat)),
        r_sm,p_sm,d_sm,p_sm-d_sm,r_sm-p_sm,r_sm-(268+1.85*dist),
        pu_rpm,de_rpm,pu_rpm*dist,de_rpm*dist,pu_rpm-de_rpm,
    ]).astype(np.float32))

def add_cats(X,d):
    df_out=pd.DataFrame(X,columns=[f"f{i}" for i in range(X.shape[1])])
    df_out["pickup"]=d["pickup"].values; df_out["delivery"]=d["delivery"].values
    df_out["equipment_cat"]=d["equipment"].values
    df_out["region_pair"]=(d["pickup"].map(REGION).fillna("O")+"→"+d["delivery"].map(REGION).fillna("O")).values
    df_out["pu_eq"]=(d["pickup"]+"+"+d["equipment"]).values
    df_out["de_eq"]=(d["delivery"]+"+"+d["equipment"]).values
    df_out["lane"]=(d["pickup"]+"→"+d["delivery"]).values
    return df_out
CATS=["pickup","delivery","equipment_cat","region_pair","pu_eq","de_eq","lane"]

# ─── Pre-build full features for hold-out and val ───
kf5_outer=KFold(n_splits=5,shuffle=False)
oof_te={k:np.zeros(len(df_tr)) for k in ["r","p","d","pu_rpm","de_rpm"]}
for _,(ti,vi) in enumerate(kf5_outer.split(df_tr)):
    te=build_te(df_tr.iloc[ti]); a=apply_te(df_tr.iloc[vi],te)
    for k in oof_te: oof_te[k][vi]=a[k]
te_tr=build_te(df_tr); te_ho=apply_te(df_ho,te_tr)
te_all=build_te(df); te_val=apply_te(val,te_all)

Xf_tr=feats(df_tr,{k:oof_te[k] for k in oof_te})
Xf_ho=feats(df_ho,te_ho); Xf_val=feats(val,te_val)
sc=StandardScaler(); Xf_tr_s=sc.fit_transform(Xf_tr)
Xf_ho_s=sc.transform(Xf_ho); Xf_val_s=sc.transform(Xf_val)
pu_tr,de_tr,eq_tr=encode_cats(df_tr)
pu_ho,de_ho,eq_ho=encode_cats(df_ho)
pu_va,de_va,eq_va=encode_cats(val)
log_y_tr=np.log(y_tr)
N_FEAT=Xf_tr_s.shape[1]

s1_tr=s1(df_tr); s1_ho_=s1(df_ho); s1_val_=s1(val)
df_tr_c=add_cats(Xf_tr_s,df_tr); df_ho_c=add_cats(Xf_ho_s,df_ho); df_val_c=add_cats(Xf_val_s,val)
cat_idx=[df_tr_c.columns.get_loc(c) for c in CATS]
print(f"Features: {N_FEAT}  Cats: {len(cat_idx)}", flush=True)

t_np=lambda x: torch.from_numpy(x.astype(np.float32)).to(DEVICE)
t_long=lambda x: torch.from_numpy(x).long().to(DEVICE)

# ════════════════════════════════════════════════════════════
# STEP 1: 5-FOLD OOF PREDICTIONS FROM 3 BASE MODELS ON TRAINING
# ════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 1: Generating Training OOF predictions (5-fold)")
print("="*60, flush=True)

kf5=KFold(n_splits=5,shuffle=False)

# Storage: OOF predictions for training, and full predictions for HO + val
oof_lgb=np.zeros(len(df_tr)); ho_lgb=None; val_lgb=None
oof_cat=np.zeros(len(df_tr)); ho_cat=None; val_cat=None
oof_emb=np.zeros(len(df_tr)); ho_emb=None; val_emb=None

# ── BASE MODEL A: LGB (fast, 3 min total) ──
print("\nA. LGB Huber OOF...", flush=True)
ho_lgb_folds=[]; val_lgb_folds=[]; t0=time.time()
for fold,(ti,vi) in enumerate(kf5.split(df_tr)):
    te_fold=build_te(df_tr.iloc[ti])
    a_tr=apply_te(df_tr.iloc[ti],te_fold); a_vi=apply_te(df_tr.iloc[vi],te_fold)
    a_ho=apply_te(df_ho,te_fold); a_val=apply_te(val,te_fold)
    Xti=feats(df_tr.iloc[ti],a_tr); Xvi=feats(df_tr.iloc[vi],a_vi)
    Xho=feats(df_ho,a_ho); Xval=feats(val,a_val)
    m=lgb.LGBMRegressor(objective="huber",alpha=1000,n_estimators=2000,learning_rate=0.02,
                         num_leaves=127,min_child_samples=10,subsample=0.8,colsample_bytree=0.7,
                         random_state=SEED,verbose=-1,n_jobs=-1)
    m.fit(Xti,y_tr[ti],eval_set=[(Xvi,y_tr[vi])],
          callbacks=[lgb.early_stopping(100,verbose=False),lgb.log_evaluation(-1)])
    oof_lgb[vi]=m.predict(Xvi)
    ho_lgb_folds.append(m.predict(Xho)); val_lgb_folds.append(m.predict(Xval))
    print(f"  Fold {fold+1}: OOF-MAE=${mean_absolute_error(y_tr[vi],oof_lgb[vi]):.1f}", flush=True)
ho_lgb=np.mean(ho_lgb_folds,axis=0); val_lgb=np.mean(val_lgb_folds,axis=0)
print(f"  LGB OOF train MAE=${mean_absolute_error(y_tr,oof_lgb):.2f}  HO=${mean_absolute_error(y_ho,ho_lgb):.2f}  time={int((time.time()-t0)/60)}min", flush=True)

# ── BASE MODEL B: CatBoost (25 min total) ──
print("\nB. CatBoost OOF...", flush=True)
ho_cat_folds=[]; val_cat_folds=[]; t0=time.time()
for fold,(ti,vi) in enumerate(kf5.split(df_tr)):
    te_fold=build_te(df_tr.iloc[ti])
    a_vi=apply_te(df_tr.iloc[vi],te_fold); a_ho=apply_te(df_ho,te_fold); a_val=apply_te(val,te_fold)
    a_ti={k:oof_te[k][ti] for k in oof_te}  # use pre-computed OOF TE for train
    Xti=feats(df_tr.iloc[ti],a_ti); Xvi=feats(df_tr.iloc[vi],a_vi)
    Xho=feats(df_ho,a_ho); Xval=feats(val,a_val)
    dti=add_cats(Xti,df_tr.iloc[ti]); dvi=add_cats(Xvi,df_tr.iloc[vi])
    dho=add_cats(Xho,df_ho); dvl=add_cats(Xval,val)
    cat_ti=Pool(dti,y_tr[ti]-s1(df_tr.iloc[ti]),cat_features=cat_idx)
    cat_vi=Pool(dvi,cat_features=cat_idx); cat_ho=Pool(dho,cat_features=cat_idx); cat_vl=Pool(dvl,cat_features=cat_idx)
    m=CatBoostRegressor(loss_function="RMSE",iterations=3000,learning_rate=0.02,
                        depth=9,l2_leaf_reg=3,border_count=254,random_seed=SEED,
                        verbose=0,od_type="Iter",od_wait=100)
    m.fit(cat_ti,eval_set=cat_vi)
    oof_cat[vi]=s1(df_tr.iloc[vi])+m.predict(cat_vi)
    ho_cat_folds.append(s1(df_ho)+m.predict(cat_ho))
    val_cat_folds.append(s1(val)+m.predict(cat_vl))
    print(f"  Fold {fold+1}: OOF-MAE=${mean_absolute_error(y_tr[vi],oof_cat[vi]):.1f}", flush=True)
ho_cat=np.mean(ho_cat_folds,axis=0); val_cat=np.mean(val_cat_folds,axis=0)
print(f"  Cat OOF train MAE=${mean_absolute_error(y_tr,oof_cat):.2f}  HO=${mean_absolute_error(y_ho,ho_cat):.2f}  time={int((time.time()-t0)/60)}min", flush=True)

# ── BASE MODEL C: Entity Embedding (mini — 5 seeds, ~60 min) ──
print("\nC. Entity Embedding OOF (5 seeds × 5 folds)...", flush=True)

class LargeEmbed(nn.Module):
    def __init__(self,n,nc,ne,cd=64,ed=8):
        super().__init__()
        self.pu=nn.Embedding(nc,cd); self.de=nn.Embedding(nc,cd); self.eq=nn.Embedding(ne,ed)
        self.bi=nn.Bilinear(cd,cd,32); self.attn=nn.Sequential(nn.Linear(cd*2,64),nn.Tanh(),nn.Linear(64,1),nn.Sigmoid())
        id_=n+cd*2+ed+32+1
        self.l1=nn.Linear(id_,1024); self.b1=nn.BatchNorm1d(1024); self.l2=nn.Linear(1024,512); self.b2=nn.BatchNorm1d(512)
        self.l3=nn.Linear(512,256); self.b3=nn.BatchNorm1d(256); self.l4=nn.Linear(256,128); self.b4=nn.BatchNorm1d(128)
        self.l5=nn.Linear(128,64); self.b5=nn.BatchNorm1d(64); self.out=nn.Linear(64,1)
        self.r1=nn.Linear(id_,512); self.r2=nn.Linear(512,128)
        self.dr=nn.ModuleList([nn.Dropout(d) for d in [.4,.35,.25,.15,.1]]); self.act=nn.GELU()
        nn.init.normal_(self.pu.weight,std=.02); nn.init.normal_(self.de.weight,std=.02)
    def forward(self,xn,xpu,xde,xeq):
        pu=self.pu(xpu); de=self.de(xde); eq=self.eq(xeq)
        x=torch.cat([xn,pu,de,eq,self.bi(pu,de),self.attn(torch.cat([pu,de],1))],1)
        ra=self.act(self.r1(x)); h=self.dr[0](self.act(self.b1(self.l1(x)))); h=self.dr[1](self.act(self.b2(self.l2(h))))+ra
        rb=self.act(self.r2(h)); h=self.dr[2](self.act(self.b3(self.l3(h)))); h=self.dr[3](self.act(self.b4(self.l4(h))))+rb
        return self.out(self.dr[4](self.act(self.b5(self.l5(h))))).squeeze(1)

N_EMB_SEEDS=5  # fast: 5 seeds per fold (was 50/100)
ho_emb_all=[]; val_emb_all=[]; t0=time.time()

for fold,(ti,vi) in enumerate(kf5.split(df_tr)):
    sc_fold=StandardScaler()
    Xti=sc_fold.fit_transform(feats(df_tr.iloc[ti],{k:oof_te[k][ti] for k in oof_te}))
    Xvi=sc_fold.transform(feats(df_tr.iloc[vi],apply_te(df_tr.iloc[vi],build_te(df_tr.iloc[ti]))))
    Xho_f=sc_fold.transform(Xf_ho)  # use same scaler
    Xval_f=sc_fold.transform(Xf_val)
    pu_ti,de_ti,eq_ti=encode_cats(df_tr.iloc[ti])
    pu_vi,de_vi,eq_vi=encode_cats(df_tr.iloc[vi])
    log_yti=np.log(y_tr[ti])

    fold_oof=[]; fold_ho=[]; fold_val=[]
    for seed in range(N_EMB_SEEDS):
        torch.manual_seed(seed*11+fold*97+42)
        m=LargeEmbed(N_FEAT,N_CITIES,N_EQUIP).to(DEVICE)
        opt_e=torch.optim.AdamW(m.parameters(),lr=3e-3,weight_decay=2e-4)
        sched_e=torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt_e,T_0=30,T_mult=2,eta_min=1e-5)
        ds=TensorDataset(t_np(Xti),t_long(pu_ti),t_long(de_ti),t_long(eq_ti),t_np(log_yti.astype(np.float32)))
        dl=DataLoader(ds,1024,shuffle=True,num_workers=0)
        lf=nn.HuberLoss(delta=.3); best_mae=float("inf"); state=None; pat=0
        Xh_t=t_np(Xvi); phv_t=t_long(pu_vi); dhv_t=t_long(de_vi); ehv_t=t_long(eq_vi)
        for ep in range(150):
            m.train()
            for xn,xpu,xde,xeq,yt in dl:
                pred=m(xn,xpu,xde,xeq); loss=lf(pred,yt)
                opt_e.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(),1.)
                opt_e.step(); sched_e.step(ep)
            m.eval()
            with torch.no_grad(): pr=m(Xh_t,phv_t,dhv_t,ehv_t).cpu().numpy()
            mae_e=mean_absolute_error(y_tr[vi],np.exp(np.clip(pr,-2,12)))
            if mae_e<best_mae: best_mae=mae_e; state={k:v.clone() for k,v in m.state_dict().items()}; pat=0
            else: pat+=1
            if pat>=20: break
        m.load_state_dict(state); m.eval()
        with torch.no_grad():
            pv_=np.exp(np.clip(m(Xh_t,phv_t,dhv_t,ehv_t).cpu().numpy(),-2,12))
            ph_=np.exp(np.clip(m(t_np(Xho_f),t_long(pu_ho),t_long(de_ho),t_long(eq_ho)).cpu().numpy(),-2,12))
            pval_=np.exp(np.clip(m(t_np(Xval_f),t_long(pu_va),t_long(de_va),t_long(eq_va)).cpu().numpy(),-2,12))
        fold_oof.append(pv_); fold_ho.append(ph_); fold_val.append(pval_)
        del m
    oof_emb[vi]=np.mean(fold_oof,axis=0)
    ho_emb_all.append(np.mean(fold_ho,axis=0)); val_emb_all.append(np.mean(fold_val,axis=0))
    print(f"  Fold {fold+1}: OOF-MAE=${mean_absolute_error(y_tr[vi],oof_emb[vi]):.1f}  ({(time.time()-t0)/60:.1f}min)", flush=True)

ho_emb=np.mean(ho_emb_all,axis=0); val_emb=np.mean(val_emb_all,axis=0)
print(f"  Emb OOF train MAE=${mean_absolute_error(y_tr,oof_emb):.2f}  HO=${mean_absolute_error(y_ho,ho_emb):.2f}  time={int((time.time()-t0)/60)}min", flush=True)

# Save OOF predictions
np.save("/tmp/oof_lgb_tr.npy",oof_lgb); np.save("/tmp/ho_lgb_oof.npy",ho_lgb); np.save("/tmp/val_lgb_oof.npy",val_lgb)
np.save("/tmp/oof_cat_tr.npy",oof_cat); np.save("/tmp/ho_cat_oof.npy",ho_cat); np.save("/tmp/val_cat_oof.npy",val_cat)
np.save("/tmp/oof_emb_tr.npy",oof_emb); np.save("/tmp/ho_emb_oof.npy",ho_emb); np.save("/tmp/val_emb_oof.npy",val_emb)

# ════════════════════════════════════════════════════════════
# STEP 2: BUILD META FEATURES (43k training + 4.8k hold-out + 12k val)
# ════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 2: Building meta features from OOF disagreements")
print("="*60, flush=True)

# Tier-1 blend: simple average of 3 OOF models
p_blend_tr  = (oof_lgb + oof_cat + oof_emb) / 3
p_blend_ho  = (ho_lgb  + ho_cat  + ho_emb)  / 3
p_blend_val = (val_lgb + val_cat + val_emb)  / 3

# Also load existing best grand-prev predictions for additional diversity
p_gp_ho  = np.load("/tmp/grand3_ho.npy")
p_gp_val = np.load("/tmp/grand3_val.npy")

print(f"  Blend (3 models avg) train MAE: ${mean_absolute_error(y_tr,p_blend_tr):.2f}")
print(f"  Blend (3 models avg) HO MAE:    ${mean_absolute_error(y_ho,p_blend_ho):.2f}")
print(f"  Grand-prev HO MAE:              ${mean_absolute_error(y_ho,p_gp_ho):.2f}")

def build_meta(oof_lgb_, oof_cat_, oof_emb_, p_ref_, df_, gp_=None):
    diffs=[oof_lgb_-p_ref_, oof_cat_-p_ref_, oof_emb_-p_ref_]
    ctx=np.column_stack([
        df_["distance"].values, df_["quote_signal"].values, df_["market_index"].values,
        df_["distance"].values*df_["quote_signal"].values,
        df_["equipment"].map(eq_map).fillna(0).values,
        df_["weight"].fillna(30000).values,
        p_ref_,
        np.log1p(df_["distance"].values),
        (df_["equipment"]=="Reefer").astype(float).values,
        (df_["equipment"]=="Flatbed").astype(float).values,
    ])
    parts=[*diffs, ctx]
    if gp_ is not None:
        parts.append((gp_-p_ref_).reshape(-1,1))
    return np.column_stack(parts) if gp_ is None else np.hstack([np.column_stack(diffs), ctx, (gp_-p_ref_).reshape(-1,1)])

X_meta_tr  = build_meta(oof_lgb, oof_cat, oof_emb, p_blend_tr, df_tr)
X_meta_ho  = build_meta(ho_lgb,  ho_cat,  ho_emb,  p_blend_ho, df_ho,  p_gp_ho)
X_meta_val = build_meta(val_lgb, val_cat, val_emb, p_blend_val, val,    p_gp_val)

resid_tr = y_tr - p_blend_tr
resid_ho = y_ho - p_blend_ho

print(f"  Meta features: {X_meta_tr.shape[1]}")
print(f"  Training residual: mean={resid_tr.mean():+.1f}  std={resid_tr.std():.1f}")
print(f"  Hold-out residual: mean={resid_ho.mean():+.1f}  std={resid_ho.std():.1f}", flush=True)

# ════════════════════════════════════════════════════════════
# STEP 3: TRAIN META-LEARNER ON 43k TRAINING SAMPLES
# ════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 3: Training meta-learner on 43,147 samples")
print("="*60, flush=True)

N_SEEDS=5
oof_meta=np.zeros(len(df_tr)); val_meta_seeds=[]

for seed in range(N_SEEDS):
    kf_meta=KFold(n_splits=5,shuffle=True,random_state=seed*7+42)
    oof_s=np.zeros(len(df_tr)); vf=[]
    for ti,vi in kf_meta.split(df_tr):
        mm=lgb.LGBMRegressor(objective="huber",alpha=50,n_estimators=300,learning_rate=0.03,
                             num_leaves=31,min_child_samples=50,subsample=0.8,colsample_bytree=0.8,
                             reg_alpha=0.5,reg_lambda=1.0,random_state=seed+42,verbose=-1,n_jobs=-1)
        mm.fit(X_meta_tr[ti],resid_tr[ti])
        oof_s[vi]=mm.predict(X_meta_tr[vi])
        vf.append(mm.predict(X_meta_val))
    val_meta_seeds.append(np.mean(vf,axis=0))
    oof_meta+=oof_s/N_SEEDS
    tr_mae=mean_absolute_error(y_tr,p_blend_tr+oof_s)
    print(f"  Seed {seed}: Train MAE=${tr_mae:.2f}", flush=True)

# Training OOF final result
p_tr_final=p_blend_tr+oof_meta
tr_mae_final=mean_absolute_error(y_tr,p_tr_final)
print(f"\n  Training OOF meta MAE: ${tr_mae_final:.2f}", flush=True)

# ── Apply to hold-out ──
# Now train FINAL meta on ALL 43k training samples, predict hold-out
val_corr_tr=np.mean(val_meta_seeds,axis=0)
ho_meta_seeds=[]
for seed in range(N_SEEDS):
    mm=lgb.LGBMRegressor(objective="huber",alpha=50,n_estimators=300,learning_rate=0.03,
                         num_leaves=31,min_child_samples=50,subsample=0.8,colsample_bytree=0.8,
                         reg_alpha=0.5,reg_lambda=1.0,random_state=seed+42,verbose=-1,n_jobs=-1)
    mm.fit(X_meta_tr,resid_tr)
    ho_meta_seeds.append(mm.predict(X_meta_ho))

ho_corr=np.mean(ho_meta_seeds,axis=0)
p_ho_final=p_blend_ho+ho_corr
p_val_final=np.clip(p_blend_val+val_corr_tr,50,30000)

mae_ho=mean_absolute_error(y_ho,p_ho_final)

print("\n" + "="*60)
print(f"RESULTS")
print("="*60)
print(f"  Blend (3 base models):          ${mean_absolute_error(y_ho,p_blend_ho):.2f}")
print(f"  Grand-prev (Oct meta-stack):    ${mean_absolute_error(y_ho,p_gp_ho):.2f}")
print(f"  Training-OOF meta-stack (NEW):  ${mae_ho:.2f}")
print(f"\n  Previous best (Oct-only meta):  $89.93")
print(f"  Training-OOF meta improvement:  {89.93-mae_ho:+.2f}")

# Bucket breakdown
import pandas as pd
df_ho["bkt"]=pd.cut(y_ho,[0,500,1000,2000,4000,8000,99999],labels=["<500","500-1k","1k-2k","2k-4k","4k-8k",">8k"])
abs_r=np.abs(y_ho-p_ho_final)
for bkt in ["<500","500-1k","1k-2k","2k-4k","4k-8k",">8k"]:
    m=df_ho["bkt"]==bkt
    if m.any(): print(f"  {bkt:<10}: n={m.sum():>4}  MAE=${abs_r[m.values].mean():.0f}  bias={np.mean(y_ho[m.values]-p_ho_final[m.values]):+.0f}")

# Save final
np.save("/tmp/train_oof_meta_ho.npy",p_ho_final)
np.save("/tmp/train_oof_meta_val.npy",p_val_final)
if mae_ho < 89.93:
    tmpl["predicted_rate"]=np.round(p_val_final,2)
    tmpl.to_csv("validation_predictions.csv",index=False)
    print(f"\n✅ NEW BEST ${mae_ho:.2f} — saved validation_predictions.csv")
    print(f"Val: mean=${p_val_final.mean():.2f}  std=${p_val_final.std():.2f}")
else:
    print(f"\nNo improvement over $89.93. Training-OOF meta = ${mae_ho:.2f}")
print("\nDone.", flush=True)
