"""서버 사용량 CSV를 읽고 알맞은 크기를 추천한다."""

import pandas as pd

from capacast.model import load_models, predict_next_day

SIZES = [1, 2, 4, 8, 16, 32]  # 고를 수 있는 vCPU 수
GB_PER_VCPU = 4               # vCPU 1개당 메모리 (EC2 M 계열 기준)
MIN_DAYS = 14                 # 필요한 최소 기록
MIN_FILLED = 0.8              # 그중 값이 있어야 하는 시간의 비율
FULL = 0.95                   # 코어를 이만큼 쓰면 꽉 찬 것으로 봄
REQUIRED = ["time", "server", "cpu_percent", "mem_gb", "cores"]


class InputError(ValueError):
    """사용자가 고칠 수 있는 입력 문제."""


def read_usage(path):
    """CSV를 읽어 {서버 이름: 1시간 평균 기록}으로 바꾼다."""
    try:
        df = pd.read_csv(path, encoding="utf-8-sig", dtype={"server": str})
    except FileNotFoundError:
        raise InputError(f"파일을 찾을 수 없습니다: {path}") from None
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as e:
        raise InputError(f"CSV로 읽을 수 없습니다: {e}") from None

    df.columns = df.columns.str.strip()
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise InputError(f"필요한 열이 없습니다: {', '.join(missing)}")
    if df.empty:
        raise InputError("CSV에 기록이 없습니다.")
    if df["server"].isna().any():
        raise InputError("server 열에 빈 칸이 있습니다.")
    if "mem_total_gb" not in df.columns:
        df["mem_total_gb"] = float("nan")

    try:
        df["time"] = pd.to_datetime(df["time"])
        for c in ["cpu_percent", "mem_gb", "cores", "mem_total_gb"]:
            df[c] = pd.to_numeric(df[c])
    except (ValueError, TypeError) as e:
        raise InputError(f"날짜나 숫자로 읽을 수 없는 값이 있습니다: {e}") from None
    if df["time"].isna().any():
        raise InputError("time 열에 빈 칸이 있습니다.")
    if df["time"].dt.tz is not None:
        df["time"] = df["time"].dt.tz_localize(None)
    if ((df["cpu_percent"] < 0) | (df["cpu_percent"] > 100)).any():
        raise InputError("cpu_percent는 서버 전체 기준 0~100이어야 합니다.")
    if (df["cores"] <= 0).any() or (df["mem_gb"] < 0).any():
        raise InputError("cores는 0보다 크고 mem_gb는 0 이상이어야 합니다.")

    df["vcpu_needed"] = df["cpu_percent"] / 100 * df["cores"]
    df = df.rename(columns={"mem_total_gb": "mem_alloc_gb"})
    cols = ["vcpu_needed", "mem_gb", "cores", "mem_alloc_gb"]
    return {name: g.set_index("time")[cols].resample("1h").mean() for name, g in df.groupby("server", sort=False)}


def pick_size(need_cpu, need_mem):
    """CPU와 메모리를 둘 다 담을 수 있는 가장 작은 크기. 없으면 None."""
    for size in SIZES:
        if size >= need_cpu and size * GB_PER_VCPU >= need_mem:
            return size
    return None


def recommend_one(h, models, margin=1.2):
    """서버 한 대의 추천 결과."""
    cores_now = h["cores"].dropna().iloc[-1]
    row = {"현재 vCPU": cores_now, "추천 vCPU": None}

    need_hours = MIN_DAYS * 24
    recent = h.iloc[-need_hours:]
    filled = recent[["vcpu_needed", "mem_gb"]].notna().all(axis=1).sum()
    if filled < need_hours * MIN_FILLED:
        return row | {"판단": "기록 부족", "이유": f"최근 {MIN_DAYS}일 중 {filled / 24:.1f}일치 기록만 있음"}

    past_cpu = h["vcpu_needed"].max()
    next_cpu = min(predict_next_day(models, h)["p90"].max(), cores_now)  # 서버 크기보다 많이 쓸 수는 없음
    max_mem = h["mem_gb"].max()
    need_cpu = max(past_cpu, next_cpu) * margin
    need_mem = max_mem * margin
    row |= {"과거 최대 CPU": past_cpu, "내일 예상 CPU(p90)": next_cpu, "과거 최대 메모리 GB": max_mem}

    size = pick_size(need_cpu, need_mem)
    if size is None:
        return row | {"판단": "확인 필요", "이유": f"{SIZES[-1]} vCPU로도 부족함 (CPU {need_cpu:.1f}코어, 메모리 {need_mem:.1f}GB 필요)"}

    # 메모리가 많은 서버는 지금 크기로 충분하면 그대로 둔다
    mem_now = h["mem_alloc_gb"].dropna()
    fits_now = cores_now >= need_cpu and not mem_now.empty and mem_now.iloc[-1] >= need_mem
    if size >= cores_now and fits_now:
        return row | {"추천 vCPU": cores_now, "판단": "유지", "이유": "지금 크기로 충분함"}

    full = past_cpu >= cores_now * FULL
    by_memory = size > (pick_size(need_cpu, 0) or 0)
    if by_memory:
        reason = f"메모리 {need_mem:.1f}GB가 필요함"
    elif full:
        reason = "CPU를 거의 다 쓴 시간이 있음. 실제 필요량은 더 클 수 있음"
    else:
        source = "내일 예상" if next_cpu > past_cpu else "과거 최대"
        reason = f"CPU {need_cpu:.1f}코어가 필요함 ({source} 기준)"
    decision = "축소" if size < cores_now else "확대" if size > cores_now else "유지"
    return row | {"추천 vCPU": size, "판단": decision, "이유": reason}


def recommend(servers, margin=1.2, models=None):
    models = models or load_models()
    rows = {}
    for name, h in servers.items():
        rows[name] = recommend_one(h, models, margin)
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("서버")
