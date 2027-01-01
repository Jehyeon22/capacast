import sys, time; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from exp_common import *
import torch
from torch import nn
torch.set_num_threads(4)
kind=sys.argv[1]; data=sys.argv[2]; seeds=[int(s) for s in sys.argv[3].split(",")]; max_ep=int(sys.argv[4]) if len(sys.argv)>4 else 30
hour=np.eye(24,dtype=np.float32)[t.dt.hour.to_numpy()]; dow=np.eye(7,dtype=np.float32)[t.dt.day_of_week.to_numpy()]
cores=meta.cores.fillna(meta.cores.median()).to_numpy(); mem=meta.mem.fillna(meta[is_fs].mem.median()).to_numpy()
HAS_GAP=np.isnan(W).any()   # DS=dsl처럼 앞 기록이 짧은 줄이 있을 때만
extra=np.stack([np.log1p(cores),np.log1p(mem),np.log1p(np.nanmean(W,1))],1).astype(np.float32)
if HAS_GAP:
    hist=(~np.isnan(W)).mean(1,keepdims=True).astype(np.float32)   # 168시간 중 기록이 있는 비율
    extra=np.concatenate([extra,hist],1)
side=np.concatenate([hour,dow,extra],1)
Ws=(W/sc[:,None]).astype(np.float32)
if HAS_GAP:
    row_mean=np.nanmean(Ws,1,keepdims=True)
    Ws=np.where(np.isnan(Ws),row_mean,Ws).astype(np.float32)        # 빈 칸은 그 줄의 평균
if kind=="L2":
    comp=np.concatenate([Ws[:,-24:], Ws[:,[167-24*k for k in range(7)]], Ws.reshape(len(Ws),7,24).mean(2)],1)
    if INTRA:
        assert data=="fs", "INTRA는 Bitbrains만"
        comp=np.concatenate([comp, np.nan_to_num(IN/sc[:,None])],1)
    X=np.concatenate([comp,side],1).astype(np.float32)
Y=(meta.y.to_numpy()/sc).astype(np.float32)
fit=fit_fs|(is_rnd if data=="fs+rnd" else np.zeros_like(is_rnd))
class Head(nn.Module):
    def forward(s,o):
        lo=nn.functional.softplus(o[:,1]); hi=nn.functional.softplus(o[:,2]); return torch.stack([o[:,0]-lo,o[:,0],o[:,0]+hi],1)
class MLP(nn.Module):
    def __init__(s,n):
        super().__init__(); s.b=nn.Sequential(nn.Linear(n,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,3)); s.h=Head()
    def forward(s,x): return s.h(s.b(x))
class LSTMNet(nn.Module):
    def __init__(s,n_side):
        super().__init__(); s.lstm=nn.LSTM(1,32,batch_first=True); s.b=nn.Sequential(nn.Linear(32+n_side,32),nn.ReLU(),nn.Linear(32,3)); s.h=Head()
    def forward(s,seq,side):
        _,(hn,_)=s.lstm(seq.unsqueeze(-1)); return s.h(s.b(torch.cat([hn[-1],side],1)))
Q=torch.tensor([.1,.5,.9])
def lf(p,y,w=None):
    d=y[:,None]-p; l=torch.maximum(Q*d,(Q-1)*d).mean(1)
    return l.mean() if w is None else (l*w).sum()/w.sum()
WT=torch.from_numpy(wt)
def batches(idx, bs):
    for i in range(0,len(idx),bs):
        b=idx[i:i+bs]
        if kind=="L2": yield (torch.from_numpy(X[b]),), torch.from_numpy(Y[b]), WT[b]
        else: yield (torch.from_numpy(Ws[b][:,-168:]), torch.from_numpy(side[b])), torch.from_numpy(Y[b]), WT[b]
def predict(net, mask, bs=8192):
    idx=np.where(mask)[0]; out=[]
    with torch.no_grad():
        for xb,_,_ in batches(idx,bs): out.append(net(*xb).numpy())
    return np.concatenate(out)
res=[]; Ps=[]
for seed in seeds:
    torch.manual_seed(seed); np.random.seed(seed)
    net=MLP(X.shape[1]) if kind=="L2" else LSTMNet(side.shape[1])
    opt=torch.optim.Adam(net.parameters(),lr=3e-4 if kind=="L2" else 1e-3)
    bs=256 if kind=="L2" else 512
    fidx=np.where(fit)[0]; best=1e9; bad=0; t0=time.time()
    for ep in range(max_ep):
        net.train(); perm=np.random.permutation(fidx)
        for xb,yb,wb in batches(perm,bs):
            opt.zero_grad(); l=lf(net(*xb),yb,wb); l.backward(); opt.step()
        net.eval()
        sp=predict(net,stop); sl=lf(torch.from_numpy(sp),torch.from_numpy(Y[stop]),WT[stop]).item()
        print(f"  {kind} {data} seed{seed} ep{ep+1} stop {sl:.4f} {time.time()-t0:.0f}s",flush=True)
        if sl<best-1e-5: best=sl; st={k:v.clone() for k,v in net.state_dict().items()}; bad=0; be=ep+1
        else:
            bad+=1
            if bad>=3: break
    net.load_state_dict(st)
    P=predict(net,val)*sc[val][:,None]
    r,_=score(P); res.append(r["ql"]); Ps.append(P)
    print(kind,data,"WPOW",WPOW,"seed",seed,"epoch",be,"train sec",round(time.time()-t0),r,flush=True)
nparams=sum(p.numel() for p in net.parameters())
print("SUMMARY",kind,data,"WPOW",WPOW,"INTRA",INTRA,"ql mean",round(np.mean(res),4),"each",res,"params",nparams)
# 앙상블: 시드별 예측(p10/p50/p90)을 각각 평균
if len(Ps)>1:
    Pe=np.mean(Ps,0); Pe=np.sort(Pe,1)
    print("ENSEMBLE",kind,data,"DS",DS,"n_seeds",len(Ps),score(Pe)[0],flush=True)
