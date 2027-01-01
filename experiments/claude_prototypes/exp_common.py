import numpy as np, pandas as pd
from pathlib import Path
PROJECT = Path(__file__).resolve().parents[2]
S=str(PROJECT/"data"/"derived")+"/"
RND=PROJECT/"data"/"bitbrains_rnd_gifteval"/"H"/"data-00000-of-00001.arrow"
TRAIN_END=pd.Timestamp("2013-09-01"); VALID_END=pd.Timestamp("2013-09-06"); STOP=pd.Timestamp("2013-08-29")
import os
DS=os.environ.get("DS","ds")
meta=pd.read_pickle(S+DS+"_meta.pkl"); W=np.load(S+DS+"_W.npy")
t=meta.time
is_fs=(meta.src=="fs").to_numpy(); is_rnd=~is_fs
val=(is_fs&(t>=TRAIN_END)&(t<VALID_END)).to_numpy()
stop=(is_fs&(t>=STOP)&(t<TRAIN_END)).to_numpy()
fit_fs=(is_fs&(t<STOP)).to_numpy()
trainmask=(is_rnd|(t<TRAIN_END)).to_numpy()
tm=meta[trainmask].groupby("vm").y.mean().clip(lower=0.01)
sc=meta.vm.map(tm).fillna(0.01).to_numpy().astype(np.float32)
# WPOW: 학습 손실 가중치 = sc**WPOW (0=없음, 1=원래 vCPU 단위와 같음)
WPOW=float(os.environ.get("WPOW","0"))
wt=(sc**WPOW).astype(np.float32)
# INTRA=1: 1시간 안 최댓값·흔들림 입력 추가 (build_intrahour.py가 만든 ds_intra.npy, Bitbrains 행만 값 있음)
INTRA=os.environ.get("INTRA","0")=="1"
IN=np.load(S+DS+"_intra.npy") if INTRA else None
def norm_w(rows): w=wt[rows]; return w/w.mean()
def score(P):
    y=meta.y.to_numpy()[val]; P=np.clip(P,0,None)
    l=(np.maximum(.1*(y-P[:,0]),-.9*(y-P[:,0]))+np.maximum(.5*(y-P[:,1]),-.5*(y-P[:,1]))+np.maximum(.9*(y-P[:,2]),-.1*(y-P[:,2])))/3
    a=np.abs(y-P[:,1]); c=(y>=P[:,0])&(y<=P[:,2])
    d=pd.DataFrame({"vm":meta.vm.to_numpy()[val],"ql":l,"mae":a,"cov":c}).groupby("vm").mean()
    return d.mean().round(4).to_dict(), d
