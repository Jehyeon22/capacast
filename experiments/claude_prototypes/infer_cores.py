import numpy as np
K=np.array([2600.0,2926.0,2700.0,2400.0])
COMMON={1,2,4,6,8,12,16,24,32}
def infer(mhz,pct):
    ok=(pct>0.5)&np.isfinite(mhz)&np.isfinite(pct)
    if ok.sum()<3: return np.nan,np.nan
    prov=mhz[ok].sum()/(pct[ok]/100).sum()
    best=None
    for k in K:
        c=prov/k; rc=max(round(c),1); err=abs(c-rc)/rc
        score=err+(0 if rc in COMMON else 0.05)
        if best is None or score<best[0]: best=(score,rc,k)
    return best[1],best[2]
