# fastStorage 5분 원본에서 1시간 안 최댓값·표준편차를 뽑아 ds_meta 행 순서에 맞춰 저장
# 출력: data/derived/ds_intra.npy  (행 수 x 48) = [최근 24시간의 1시간 최댓값 24개, 1시간 표준편차 24개]
# 마지막 칸은 예측 시점 24시간 전 (W[:,167]과 같은 시각). Rnd 행은 원본이 1시간 단위라 NaN
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from capacast.data import DATA_DIR
from exp_common import S, meta

def load_raw(vm_id):
    df = pd.read_csv(DATA_DIR / f"{vm_id}.csv", sep=";\t", engine="python")
    df.columns = df.columns.str.strip()
    df["time"] = pd.to_datetime(df["Timestamp [ms]"], unit="s")
    df = df.drop_duplicates(subset="time").sort_values("time").set_index("time")
    df = df[df["CPU cores"] > 0]
    v = df["CPU usage [MHZ]"] / (df["CPU capacity provisioned [MHZ]"] / df["CPU cores"])
    g = v.resample("1h")
    return pd.DataFrame({"mean": g.mean(), "max": g.max(), "std": g.std()})

out = np.full((len(meta), 48), np.nan, dtype=np.float32)
fs_rows = meta.index[meta.src == "fs"]
check = []
for vm_key, rows in meta.loc[fs_rows].groupby("vm").groups.items():
    h = load_raw(int(vm_key.split("_")[1]))
    h["std"] = h["std"].fillna(0)          # 한 시간에 기록이 1개뿐이면 흔들림 0
    h = h.ffill()                          # build_ds.py와 같게 빈 시간은 앞 값으로
    times = meta.loc[rows, "time"]
    for k in range(24):                    # k=23 이 24시간 전
        lag = pd.Timedelta(hours=24 + (23 - k))
        out[rows, k] = h["max"].reindex(times - lag).to_numpy()
        out[rows, 24 + k] = h["std"].reindex(times - lag).to_numpy()
    check.append(h["mean"].reindex(times - pd.Timedelta(hours=24)).to_numpy())

# 맞춤 확인: 1시간 평균의 24시간 전 값이 W[:,167]과 같아야 함
W = np.load(S + "ds_W.npy")
order = np.concatenate([meta.loc[r].index for r in meta.loc[fs_rows].groupby("vm").groups.values()])
diff = np.nanmax(np.abs(np.concatenate(check) - W[order, 167]))
print("rows", len(meta), "fs rows", len(fs_rows), "max diff vs W lag24", diff)
print("NaN share in fs rows", np.isnan(out[fs_rows]).mean().round(4))
np.save(S + "ds_intra.npy", out)
