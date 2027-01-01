# 앞 기록이 짧은 줄도 포함한 Bitbrains 데이터셋 (L2 학습 기간 늘리기 시험용)
# 기존 ds는 168시간 창이 꽉 찬 줄만 써서 학습이 08-20부터 시작.
# 여기서는 창 앞쪽이 비어 있으면 NaN으로 두고, 최근 MIN_HIST시간 기록만 있으면 줄로 씀.
# 출력: data/derived/dsl_meta.pkl, dsl_W.npy  (사용: DS=dsl)
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from capacast.data import load_all_vms
from pathlib import Path
PROJECT = Path(__file__).resolve().parents[2]
S = str(PROJECT / "data" / "derived") + "/"
MIN_HIST = int(sys.argv[1]) if len(sys.argv) > 1 else 48

metas = []; Ws = []
for vm_id, h in load_all_vms().items():
    y = h["vcpu_needed"].to_numpy()
    n = len(y)
    x = pd.Series(y).ffill().to_numpy()
    x = np.concatenate([np.full(167, np.nan), x])          # 앞에 빈 칸 167개
    win = sliding_window_view(x, 168)                     # win[j]는 원래 시각 j-167 ~ j
    idx = np.arange(24 + MIN_HIST - 1, n)                  # 예측 시각
    W = win[idx - 24]                                      # 마지막 칸 = 24시간 전
    cores = h["cores"].ffill().to_numpy(); mem = h["mem_alloc_gb"].ffill().to_numpy()
    m = pd.DataFrame({"time": h.index[idx], "vm": f"fs_{vm_id}", "y": y[idx],
                      "cores": cores[idx - 24], "mem": mem[idx - 24], "src": "fs"})
    metas.append(m); Ws.append(W.astype(np.float32))
meta = pd.concat(metas, ignore_index=True); W = np.concatenate(Ws)
ok = meta.y.notna().to_numpy() & ~np.isnan(W[:, -MIN_HIST:]).any(1)
meta = meta[ok].reset_index(drop=True); W = W[ok]
full = ~np.isnan(W).any(1)
print("rows", len(meta), "full-history rows", full.sum(), "time", meta.time.min(), meta.time.max())
meta.to_pickle(S + "dsl_meta.pkl"); np.save(S + "dsl_W.npy", W)
