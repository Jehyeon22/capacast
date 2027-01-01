# 데이터셋을 한 번 만들어 npz로 저장 (torch/lightgbm 둘 다 import 안 함)
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import numpy as np, pandas as pd, pyarrow as pa
from numpy.lib.stride_tricks import sliding_window_view
from capacast.data import load_all_vms
from infer_cores import infer
from pathlib import Path
PROJECT = Path(__file__).resolve().parents[2]
S=str(PROJECT/"data"/"derived")+"/"
RND=PROJECT/"data"/"bitbrains_rnd_gifteval"/"H"/"data-00000-of-00001.arrow"
def windows(vm_key, times, y, cores, mem):
    n=len(y)
    if n<192: return None
    x=pd.Series(y).ffill().to_numpy()
    win=sliding_window_view(x,168); idx=np.arange(191,n)
    W=win[idx-191]
    meta=pd.DataFrame({"time":times[idx],"vm":vm_key,"y":y[idx],"cores":cores[idx-24],"mem":mem[idx-24]})
    return meta,W
metas=[];Ws=[]
for vm_id,h in load_all_vms().items():
    r=windows(f"fs_{vm_id}", h.index, h["vcpu_needed"].to_numpy(), h["cores"].ffill().to_numpy(), h["mem_alloc_gb"].ffill().to_numpy())
    if r: r[0]["src"]="fs"; metas.append(r[0]); Ws.append(r[1])
with pa.memory_map(str(RND)) as s: rnd=pa.ipc.open_stream(s).read_all().to_pylist()
n_ok=0
for r in rnd:
    tg=np.array(r["target"],dtype=float); mhz,pct=tg[0],tg[1]
    cores,k=infer(mhz,pct)
    if np.isnan(cores): cores,k=np.nan,2600.0
    y=mhz/k
    times=pd.date_range(r["start"],periods=len(y),freq="h")
    c=np.full(len(y),cores); m=np.full(len(y),np.nan)
    out=windows(r["item_id"], times, y, c, m)
    if out: out[0]["src"]="rnd"; metas.append(out[0]); Ws.append(out[1]); n_ok+=1
meta=pd.concat(metas,ignore_index=True); W=np.concatenate(Ws).astype(np.float32)
ok=meta.y.notna().to_numpy() & ~np.isnan(W).any(1)
meta=meta[ok].reset_index(drop=True); W=W[ok]
print("rnd VMs",n_ok, meta.groupby("src").size().to_dict(), "rnd time", meta[meta.src=="rnd"].time.min(), meta[meta.src=="rnd"].time.max())
print("rnd cores NaN share", meta[meta.src=="rnd"].cores.isna().mean().round(3), "rnd y mean", meta[meta.src=="rnd"].y.mean().round(3), "fs y mean", meta[meta.src=="fs"].y.mean().round(3))
meta.to_pickle(S+"ds_meta.pkl"); np.save(S+"ds_W.npy",W)
