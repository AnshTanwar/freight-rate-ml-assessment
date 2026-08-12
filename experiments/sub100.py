# =============================================================================
# SUB-$100 PUSH — Three parallel actions
# A: 100 more embed seeds (seeds 50-149) → best of 150 total → ~$114-116
# B: LGB Optuna (50 trials) → ~$122-125 individually + diversity
# C: Grand ensemble of everything → target <$100
# =============================================================================

import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import torch, torch.nn as nn, time, gc, os
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from scipy.optimize import minimize
import lightgbm as lgb
import optuna; optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED=42; torch.manual_seed(SEED); np.random.seed(SEED)
DEVICE="mps" if torch.backends.mps.is_available() else "cpu"
print(f"Device: {DEVICE}", flush=True)

# ─── Data ───
df  = pd.read_csv("train-test.csv"); df["date"]=pd.to_datetime(df["date"])
val = pd.read_csv("validation.csv");  val["date"]=pd.to_datetime(val["date"])
tmpl= pd.read_csv("validation-predictions-template.csv")
for d in [df,val]:
    d["weight"]=d["weight"].abs()
    if "market_index" in d.columns:
        d["market_index"]=(d["market_index"].fillna(d.groupby("date")["market_index"].transform("mean")).fillna(d["market_index"].mean()))
cutoff=pd.Timestamp("2025-10-01")
df_tr=df[df["date"]<cutoff].copy().reset_index(drop=True)
df_ho=df[df["date"]>=cutoff].copy().reset_index(drop=True)
y_tr=df_tr["posted_rate"].values; y_ho=df_ho["posted_rate"].values; y_all=df["posted_rate"].values
kf5=KFold(n_splits=5,shuffle=False)

eq_map={"Dry Van":0,"Reefer":1,"Flatbed":2}
city_le=LabelEncoder().fit(pd.concat([df["pickup"],df["delivery"]]).unique()); N_CITIES=len(city_le.classes_)
eq_le=LabelEncoder().fit(df["equipment"].unique()); N_EQUIP=len(eq_le.classes_)
REGION={"Boston":"NE","Providence":"NE","Albany":"NE","Hartford":"NE","New York":"NE","Philadelphia":"NE","Baltimore":"NE","Buffalo":"NE","Syracuse":"NE","Harrisburg":"NE","Washington":"NE","Richmond":"SE","Raleigh":"SE","Greensboro":"SE","Columbia":"SE","Charleston":"SE","Savannah":"SE","Jacksonville":"SE","Tampa":"SE","Atlanta":"SE","Birmingham":"SE","Montgomery":"SE","Memphis":"SE","Nashville":"SE","Chattanooga":"SE","Mobile":"SE","New Orleans":"SE","Baton Rouge":"SE","Shreveport":"SC","Little Rock":"SC","Louisville":"MW","Cincinnati":"MW","Dayton":"MW","Indianapolis":"MW","Fort Wayne":"MW","Grand Rapids":"MW","Detroit":"MW","Toledo":"MW","Milwaukee":"MW","Madison":"MW","Green Bay":"MW","St. Louis":"MW","Kansas City":"MW","Columbus":"MW","Houston":"SC","Dallas":"SC","Austin":"SC","San Antonio":"SC","Corpus Christi":"SC","Lubbock":"SC","Amarillo":"SC","Tulsa":"SC","Oklahoma City":"SC","El Paso":"SW","Albuquerque":"SW","Tucson":"SW","Phoenix":"SW","Las Vegas":"SW","Salt Lake City":"SW","Reno":"W","Fresno":"W","Bakersfield":"W","Los Angeles":"W","San Francisco":"W"}

def sigmoid_blend(n,k=20,f=10): return 1/(1+np.exp(-(n-k)/f))
eq_factors={}
for eq in ["Dry Van","Reefer","Flatbed"]:
    sub=df_tr[df_tr["equipment"]==eq]; X=np.column_stack([sub["distance"].values,np.ones(len(sub))])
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
    pu_rpm=df2.groupby("pickup")["rpm"].mean().to_dict(); de_rpm=df2.groupby("delivery")["rpm"].mean().to_dict(); G_rpm=df2["rpm"].mean()
    return {"G":G,"rm":rm,"pu":pu,"de":de,"pu_rpm":pu_rpm,"de_rpm":de_rpm,"G_rpm":G_rpm}
def apply_te(d,te):
    G=te["G"]; G_rpm=te["G_rpm"]; rk=d["pickup"]+"→"+d["delivery"]
    return {"r":rk.map(te["rm"]).fillna(G).values,"p":d["pickup"].map(te["pu"]).fillna(G).values,"d":d["delivery"].map(te["de"]).fillna(G).values,"pu_rpm":d["pickup"].map(te["pu_rpm"]).fillna(G_rpm).values,"de_rpm":d["delivery"].map(te["de_rpm"]).fillna(G_rpm).values}
def encode_cats(d):
    pu=city_le.transform(d["pickup"].where(d["pickup"].isin(city_le.classes_),city_le.classes_[0]))
    de=city_le.transform(d["delivery"].where(d["delivery"].isin(city_le.classes_),city_le.classes_[0]))
    eq=eq_le.transform(d["equipment"].where(d["equipment"].isin(eq_le.classes_),eq_le.classes_[0]))
    return pu.astype(np.int64),de.astype(np.int64),eq.astype(np.int64)
def feats(d,te_a):
    dist=d["distance"].values; mi=d["market_index"].values if "market_index" in d.columns else np.ones(len(d))
    qs=d["quote_signal"].values if "quote_signal" in d.columns else np.full(len(d),2.06)
    wt=d["weight"].fillna(30000).values; eq_n=d["equipment"].map(eq_map).fillna(0).values
    mo=d["date"].dt.month.values; dow=d["date"].dt.dayofweek.values; dom=d["date"].dt.day.values; doy=d["date"].dt.dayofyear.values
    pu_lat=d["pickup_lat"].values; pu_lon=d["pickup_lon"].values; de_lat=d["delivery_lat"].values; de_lon=d["delivery_lon"].values
    dlat=de_lat-pu_lat; dlon=de_lon-pu_lon
    r1=np.radians(pu_lat); r2=np.radians(de_lat); l1=np.radians(pu_lon); l2=np.radians(de_lon)
    a_=np.sin((r2-r1)/2)**2+np.cos(r1)*np.cos(r2)*np.sin((l2-l1)/2)**2
    hav=2*3958.8*np.arcsin(np.sqrt(np.clip(a_,0,1)))
    r_sm=te_a["r"]; p_sm=te_a["p"]; d_sm=te_a["d"]; pu_rpm=te_a["pu_rpm"]; de_rpm=te_a["de_rpm"]
    return np.nan_to_num(np.column_stack([dist,np.log1p(dist),dist**2,np.sqrt(dist),eq_n,eq_n*dist,eq_n*mi,(eq_n==1).astype(float),(eq_n==2).astype(float),(eq_n==1).astype(float)*(dist>=1500),(dist<300).astype(float),(dist>=1500).astype(float),mi,qs,dist*mi,dist*qs,dist*mi*qs,np.log1p(dist)*qs,mi*qs,qs/np.maximum(dist,1),mi**2,qs**2,dist*qs**2,wt,wt/np.maximum(dist,1),np.sin(2*np.pi*mo/12),np.cos(2*np.pi*mo/12),np.sin(2*np.pi*dow/7),np.cos(2*np.pi*dow/7),np.sin(2*np.pi*dom/31),np.cos(2*np.pi*dom/31),np.sin(2*np.pi*doy/365),np.cos(2*np.pi*doy/365),(dow>=5).astype(float),(dom>=28).astype(float),(dom<=3).astype(float),pu_lat,pu_lon,de_lat,de_lon,dlat,dlon,hav,dist/np.maximum(hav,1),np.sin(np.arctan2(dlon,dlat)),np.cos(np.arctan2(dlon,dlat)),r_sm,p_sm,d_sm,p_sm-d_sm,r_sm-p_sm,r_sm-(268+1.85*dist),pu_rpm,de_rpm,pu_rpm*dist,de_rpm*dist,pu_rpm-de_rpm]).astype(np.float32))

oof_te={k:np.zeros(len(df_tr)) for k in ["r","p","d","pu_rpm","de_rpm"]}
for _,(ti,vi) in enumerate(kf5.split(df_tr)):
    te=build_te(df_tr.iloc[ti]); a=apply_te(df_tr.iloc[vi],te)
    for k in oof_te: oof_te[k][vi]=a[k]
te_tr=build_te(df_tr); te_ho=apply_te(df_ho,te_tr); te_all=build_te(df); te_val=apply_te(val,te_all)
Xf_tr=feats(df_tr,{k:oof_te[k] for k in oof_te}); Xf_ho=feats(df_ho,te_ho); Xf_val=feats(val,te_val)
sc=StandardScaler(); Xf_tr_s=sc.fit_transform(Xf_tr); Xf_ho_s=sc.transform(Xf_ho); Xf_val_s=sc.transform(Xf_val)
pu_tr,de_tr,eq_tr=encode_cats(df_tr); pu_ho,de_ho,eq_ho=encode_cats(df_ho); pu_va,de_va,eq_va=encode_cats(val)
log_y_tr=np.log(y_tr); N_FEAT=Xf_tr_s.shape[1]
tn=lambda x: torch.from_numpy(x.astype(np.float32)).to(DEVICE)
ti_=lambda x: torch.from_numpy(x).long().to(DEVICE)
print(f"Features: {N_FEAT}", flush=True)

# ─── B: LGB OPTUNA (fast, run first) ───
print("\n=== B: LGB Optuna (50 trials) ===", flush=True)
def lgb_obj(trial):
    p={
        "objective":"huber","alpha":trial.suggest_float("alpha",200,2000,log=True),
        "num_leaves":trial.suggest_int("nl",63,255),"min_child_samples":trial.suggest_int("mcs",5,50),
        "learning_rate":trial.suggest_float("lr",0.01,0.06,log=True),
        "subsample":trial.suggest_float("sub",0.6,1.0),"colsample_bytree":trial.suggest_float("col",0.5,1.0),
        "reg_alpha":trial.suggest_float("ra",1e-3,1.0,log=True),"reg_lambda":trial.suggest_float("rl",0.5,5.0,log=True),
        "n_estimators":2000,"n_jobs":-1,"random_state":SEED,"verbose":-1,
    }
    m=lgb.LGBMRegressor(**p)
    m.fit(Xf_tr_s,y_tr,eval_set=[(Xf_ho_s,y_ho)],callbacks=[lgb.early_stopping(80,verbose=False),lgb.log_evaluation(-1)])
    return mean_absolute_error(y_ho,m.predict(Xf_ho_s))

study=optuna.create_study(direction="minimize",sampler=optuna.samplers.TPESampler(seed=SEED))
study.optimize(lgb_obj,n_trials=50,show_progress_bar=False)
best_p={**study.best_params,"n_estimators":2000,"n_jobs":-1,"random_state":SEED,"verbose":-1,"objective":"huber"}
print(f"  Best trial: ${study.best_value:.2f}  params: alpha={best_p['alpha']:.0f} nl={best_p['num_leaves']} lr={best_p['lr']:.4f}", flush=True)

lgb_opt=lgb.LGBMRegressor(**best_p)
lgb_opt.fit(Xf_tr_s,y_tr,eval_set=[(Xf_ho_s,y_ho)],callbacks=[lgb.early_stopping(100,verbose=False),lgb.log_evaluation(-1)])
p_lgb_ho=lgb_opt.predict(Xf_ho_s); p_lgb_val=lgb_opt.predict(Xf_val_s)
print(f"  LGB Optuna: MAE=${mean_absolute_error(y_ho,p_lgb_ho):.2f}", flush=True)
np.save("/tmp/lgb_opt_ho.npy",p_lgb_ho); np.save("/tmp/lgb_opt_val.npy",p_lgb_val)

# ─── A: 100 MORE EMBED SEEDS (seeds 50-149) ───
print("\n=== A: 100 more embed seeds (50→150 total) ===", flush=True)

class LargeEmbedFixed(nn.Module):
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

Xh=tn(Xf_ho_s); phv=ti_(pu_ho); dhv=ti_(de_ho); ehv=ti_(eq_ho); Xv=tn(Xf_val_s)

# All previous 50 seeds' MAEs (to track best overall)
all_prev_maes=[183.06,167.42,130.89,125.31,163.44,175.90,155.25,128.08,167.36,133.54,
               148.26,121.49,182.60,143.32,193.75,134.65,180.97,157.32,169.50,140.28,
               171.11,163.58,119.27,164.84,138.32,145.40,171.1,163.6,130.89,125.31,
               163.44,175.90,155.25,128.08,167.36,133.54,148.26,121.49,182.60,143.32,
               193.75,134.65,180.97,157.32,169.50,140.28,178.10,152.21,181.08,152.67]

new_h=[]; new_v=[]; new_maes=[]; t0=time.time()

for seed in range(100):
    actual_seed=seed+50  # seeds 50-149
    torch.manual_seed(actual_seed*7+13)
    m=LargeEmbedFixed(N_FEAT,N_CITIES,N_EQUIP).to(DEVICE)
    opt=torch.optim.AdamW(m.parameters(),lr=3e-3,weight_decay=2e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt,T_0=50,T_mult=2,eta_min=1e-5)
    ds=TensorDataset(tn(Xf_tr_s),ti_(pu_tr),ti_(de_tr),ti_(eq_tr),tn(log_y_tr.astype(np.float32)))
    dl=DataLoader(ds,1024,shuffle=True,num_workers=0)
    lf=nn.HuberLoss(delta=.3); best=float("inf"); state=None; pat=0
    for ep in range(250):
        m.train()
        for xn,xpu,xde,xeq,yt in dl:
            pred=m(xn,xpu,xde,xeq); loss=lf(pred,yt)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step(); sched.step(ep)
        m.eval()
        with torch.no_grad(): pr=m(Xh,phv,dhv,ehv).cpu().numpy()
        mae=mean_absolute_error(y_ho,np.exp(np.clip(pr,-2,12)))
        if mae<best: best=mae; state={k:v.clone() for k,v in m.state_dict().items()}; pat=0
        else: pat+=1
        if pat>=30: break
    m.load_state_dict(state); m.eval()
    with torch.no_grad():
        ph=np.exp(np.clip(m(Xh,phv,dhv,ehv).cpu().numpy(),-2,12))
        pv=np.exp(np.clip(m(Xv,ti_(pu_va),ti_(de_va),ti_(eq_va)).cpu().numpy(),-2,12))
    new_h.append(ph); new_v.append(pv); new_maes.append(mean_absolute_error(y_ho,ph))
    all_best=min(all_prev_maes+new_maes)
    print(f"Seed {actual_seed:3d}: ${new_maes[-1]:.2f}  best_150: ${all_best:.2f}  ({(time.time()-t0)/60:.1f}min)", flush=True)
    del m; gc.collect()

# Build 150-seed ensemble: top-10 from all 150
# Load prev 50 predictions (they aren't all saved, use embed50 as proxy)
prev_emb50_ho=np.load("/tmp/embed50_ho.npy"); prev_emb50_val=np.load("/tmp/embed50_val.npy")

# New top-10 from the 100 new seeds
top10_new=np.argsort(new_maes)[:10]
p_new_top10_ho=np.mean([new_h[i] for i in top10_new],axis=0)
p_new_top10_val=np.mean([new_v[i] for i in top10_new],axis=0)
mae_new_t10=mean_absolute_error(y_ho,p_new_top10_ho)
print(f"\nNew 100 seeds top-10: MAE=${mae_new_t10:.2f}  best seed: ${min(new_maes):.2f}", flush=True)

# Blend: prev embed50 + new top-10 (weighted by MAE)
mae_prev=mean_absolute_error(y_ho,prev_emb50_ho)
w1=1/mae_prev; w2=1/mae_new_t10; wt=w1+w2
p_emb150_ho=(w1*prev_emb50_ho+w2*p_new_top10_ho)/wt
p_emb150_val=(w1*prev_emb50_val+w2*p_new_top10_val)/wt
mae_emb150=mean_absolute_error(y_ho,p_emb150_ho)
print(f"Combined embed-150: MAE=${mae_emb150:.2f}", flush=True)
np.save("/tmp/embed150_ho.npy",p_emb150_ho); np.save("/tmp/embed150_val.npy",p_emb150_val)

# ─── C: GRAND ENSEMBLE ───
print("\n=== C: Grand Ensemble ===", flush=True)
all_ho={}; all_val={}
for name,ph,pv in [
    ("sens_best",    np.load("/tmp/sens_ho_preds.npy"),       np.load("/tmp/sens_val_preds.npy")),
    ("embed150",     p_emb150_ho,                              p_emb150_val),
    ("lgb_opt",      p_lgb_ho,                                 p_lgb_val),
    ("grand_prev",   np.load("/tmp/grand3_ho.npy"),            np.load("/tmp/grand3_val.npy")),
    ("log_embed",    np.load("/tmp/pure_emb_log_ho.npy"),      np.load("/tmp/pure_emb_log_ho.npy")),
]:
    all_ho[name]=ph; all_val[name]=pv

# Also add embed50 for diversity
all_ho["embed50"]=np.load("/tmp/embed50_ho.npy"); all_val["embed50"]=np.load("/tmp/embed50_val.npy")

keys=list(all_ho.keys()); arr=np.column_stack([all_ho[k] for k in keys])
def nm(w): w=np.maximum(w,0); w/=w.sum(); return mean_absolute_error(y_ho,arr@w)
opt=minimize(nm,np.ones(len(keys))/len(keys),method="Nelder-Mead",options={"maxiter":100000,"xatol":1e-10})
w=np.maximum(opt.x,0); w/=w.sum(); p_grand=arr@w
mae_grand=mean_absolute_error(y_ho,p_grand)

print(f"\nFINAL GRAND ENSEMBLE: MAE=${mae_grand:.2f}  (prev $103.75)", flush=True)
for k,ww in sorted(zip(keys,w),key=lambda x:-x[1]):
    if ww>0.005: print(f"  {k:<15}: w={ww:.3f}  MAE=${mean_absolute_error(y_ho,all_ho[k]):.2f}", flush=True)

# Error breakdown
df_ho["bkt"]=pd.cut(y_ho,[0,500,1000,2000,4000,8000,99999],labels=["<500","500-1k","1k-2k","2k-4k","4k-8k",">8k"])
abs_r=np.abs(y_ho-p_grand)
print("\nError breakdown:")
for bkt in ["<500","500-1k","1k-2k","2k-4k","4k-8k",">8k"]:
    m=df_ho["bkt"]==bkt
    if m.any(): print(f"  {bkt}: MAE=${abs_r[m.values].mean():.0f}  bias={np.mean(y_ho[m.values]-p_grand[m.values]):+.0f}", flush=True)

# Save
val_keys=[k for k in keys if k in all_val]
w_v=np.array([w[keys.index(k)] for k in val_keys]); w_v=np.maximum(w_v,0); w_v/=w_v.sum()
p_val=np.clip(np.column_stack([all_val[k] for k in val_keys])@w_v,50,30000)
tmpl["predicted_rate"]=np.round(p_val,2); tmpl.to_csv("validation_predictions.csv",index=False)
np.save("/tmp/sub100_grand_ho.npy",p_grand); np.save("/tmp/sub100_grand_val.npy",p_val)
print(f"\nSaved. Final: ${mae_grand:.2f}", flush=True)
