# fastStorage + Azure VM 2017(무작위 2,000대)로 학습 줄 만들기 -> data/derived/dsaz_*.{pkl,npy}
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import glob, numpy as np, pandas as pd, pyarrow.parquet as pq
from pathlib import Path
from numpy.lib.stride_tricks import sliding_window_view
from capacast.data import load_all_vms
PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT/"data"/"derived"
N_AZURE = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
def windows(vm_key, times, y, cores, mem):
    n=len(y)
    if n<192: return None
    x=pd.Series(y).ffill().to_numpy()
    W=sliding_window_view(x,168)[np.arange(191,n)-191]; idx=np.arange(191,n)
    return pd.DataFrame({"time":times[idx],"vm":vm_key,"y":y[idx],"cores":cores[idx-24],"mem":mem[idx-24]}), W
metas=[]; Ws=[]
for vm_id,h in load_all_vms().items():
    r=windows(f"fs_{vm_id}", h.index, h["vcpu_needed"].to_numpy(), h["cores"].ffill().to_numpy(), h["mem_alloc_gb"].ffill().to_numpy())
    if r: r[0]["src"]="fs"; metas.append(r[0]); Ws.append(r[1])
files=sorted(glob.glob(str(PROJECT/"data"/"azure_vm_2017"/"parts"/"*.parquet")))
ids=[]
for f in files:
    t=pq.read_table(f,columns=["item_id","start"]).to_pandas(); ids.append(t)
ids=pd.concat(ids)
full=ids[ids.start==pd.Timestamp("2016-11-15 16:00:00")].item_id
rng=np.random.default_rng(0); pick=set(rng.choice(full.to_numpy(), size=min(N_AZURE,len(full)), replace=False))
n_az=0
for f in files:
    for r in pq.read_table(f,columns=["item_id","start","target","feat_static_real"]).to_pylist():
        if r["item_id"] not in pick: continue
        pct=np.array(r["target"],dtype=float)
        cores,mem=r["feat_static_real"][0], r["feat_static_real"][1]
        s=pd.Series(pct/100*cores, index=pd.date_range(r["start"],periods=len(pct),freq="5min"))
        h=s.resample("1h").mean()
        out=windows(f"az_{r['item_id']}", h.index, h.to_numpy(), np.full(len(h),cores), np.full(len(h),mem))
        if out: out[0]["src"]="az"; metas.append(out[0]); Ws.append(out[1]); n_az+=1
meta=pd.concat(metas,ignore_index=True); W=np.concatenate(Ws).astype(np.float32)
ok=meta.y.notna().to_numpy() & ~np.isnan(W).any(1)
meta=meta[ok].reset_index(drop=True); W=W[ok]
print("azure VMs",n_az,"of full-length",len(full), meta.groupby("src").size().to_dict())
a=meta[meta.src=="az"]; f_=meta[meta.src=="fs"]
print("az time",a.time.min(),a.time.max(),"| y mean az",a.y.mean().round(3),"fs",f_.y.mean().round(3),"| cores az",a.cores.value_counts().sort_index().to_dict())
meta.to_pickle(OUT/"dsaz_meta.pkl"); np.save(OUT/"dsaz_W.npy",W)
