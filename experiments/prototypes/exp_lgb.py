import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from exp_common import *
import lightgbm as lgb
f=pd.DataFrame({"lag_24":W[:,167],"lag_48":W[:,143],"lag_168":W[:,23],"mean_24":W[:,144:168].mean(1),"max_24":W[:,144:168].max(1)})
if INTRA:
    f["hmax_lag24"]=IN[:,23]; f["hmax_24"]=IN[:,:24].max(1); f["hstd_lag24"]=IN[:,47]; f["hstd_24"]=IN[:,24:].mean(1)
for c in list(f.columns): f[c]=f[c]/sc
f["zero_24"]=(W[:,144:168]<0.05).mean(1); f["hour"]=t.dt.hour.to_numpy(); f["dow"]=t.dt.day_of_week.to_numpy()
f["cores"]=meta.cores.to_numpy(); f["mem"]=meta.mem.to_numpy()
Y=meta.y.to_numpy()/sc
runs=[("L1 fs only",(is_fs&(t<TRAIN_END)).to_numpy()),("L1 fs+rnd",trainmask)]
if INTRA: runs=runs[:1]  # Rnd는 1시간 안 정보가 없음
for name,rows in runs:
    P=[]
    for q in [.1,.5,.9]:
        m=lgb.LGBMRegressor(objective="quantile",alpha=q,n_estimators=300,learning_rate=0.05,verbose=-1).fit(f[rows],Y[rows],sample_weight=norm_w(rows))
        P.append(m.predict(f[val])*sc[val])
    print(name,"WPOW",WPOW,"INTRA",INTRA,"rows",rows.sum(),score(np.stack(P,1))[0],flush=True)
