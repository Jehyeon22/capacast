"""L1 LightGBM 모델: 입력 열 만들기, 학습, 다음 24시간 예측. (04 노트북과 같은 방법)"""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

MODEL_DIR = Path(__file__).parent / "models"
QUANTILES = {"p10": 0.1, "p50": 0.5, "p90": 0.9}
SIZE_COLS = ["lag_24", "lag_48", "lag_168", "mean_24", "max_24"]
FEATURES = [c + "_n" for c in SIZE_COLS] + ["hour", "dow", "cores", "mem_alloc_gb", "zero_24"]


def make_features(h):
    """1시간 간격 기록(vcpu_needed, cores, mem_alloc_gb)으로 입력 열을 만든다. 24시간 이전 정보만 쓴다."""
    y = h["vcpu_needed"]
    past = y.shift(24)

    f = pd.DataFrame({"y": y})
    f["lag_24"] = past
    f["lag_48"] = y.shift(48)
    f["lag_168"] = y.shift(168)
    f["mean_24"] = past.rolling(24, min_periods=1).mean()
    f["max_24"] = past.rolling(24, min_periods=1).max()

    # 어제 거의 꺼져 있던 시간의 비율
    is_zero = (past < 0.05).astype(float).where(past.notna())
    f["zero_24"] = is_zero.rolling(24, min_periods=1).mean()

    f["hour"] = h.index.hour
    f["dow"] = h.index.day_of_week
    f["cores"] = h["cores"].shift(24)
    f["mem_alloc_gb"] = h["mem_alloc_gb"].shift(24)
    return f


def server_scale(y):
    """서버마다 크기가 달라서 평균 사용량으로 나눌 때 쓰는 값."""
    mean = y.mean()
    return max(mean, 0.01) if pd.notna(mean) else 0.01


def train(servers, end):
    """end 이전 기록으로 p10, p50, p90 모델을 학습한다."""
    parts = []
    for h in servers.values():
        f = make_features(h)
        f = f[(f.index < pd.Timestamp(end)) & f["y"].notna() & f["lag_24"].notna()].copy()
        scale = server_scale(f["y"])
        for c in SIZE_COLS:
            f[c + "_n"] = f[c] / scale
        f["target"] = f["y"] / scale
        parts.append(f)
    data = pd.concat(parts)

    models = {}
    for name, q in QUANTILES.items():
        m = lgb.LGBMRegressor(objective="quantile", alpha=q, n_estimators=300, learning_rate=0.05, verbose=-1)
        models[name] = m.fit(data[FEATURES], data["target"]).booster_
    return models


def save_models(models, folder=MODEL_DIR):
    Path(folder).mkdir(parents=True, exist_ok=True)
    for name, m in models.items():
        m.save_model(str(Path(folder) / f"{name}.txt"))


def load_models(folder=MODEL_DIR):
    return {name: lgb.Booster(model_file=str(Path(folder) / f"{name}.txt")) for name in QUANTILES}


def predict_next_day(models, h):
    """마지막 기록 다음의 24시간을 예측한다. 음수는 0으로, p10 <= p50 <= p90 순서로 맞춘다."""
    future = pd.date_range(h.index[-1] + pd.Timedelta(hours=1), periods=24, freq="1h")
    f = make_features(h.reindex(h.index.append(future)))
    scale = server_scale(f.loc[f["lag_24"].notna(), "y"])  # 학습할 때와 같은 방법
    f = f.loc[future].copy()
    for c in SIZE_COLS:
        f[c + "_n"] = f[c] / scale
    pred = np.column_stack([m.predict(f[FEATURES]) * scale for m in models.values()])
    return pd.DataFrame(np.sort(pred.clip(min=0), axis=1), index=future, columns=list(models))
