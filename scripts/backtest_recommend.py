"""추천 규칙 검증: 14일 기록(08-12~08-25)만 보고 추천한 뒤, 다음 11일(08-26~09-05)의 실제 사용량과 비교한다."""

import pandas as pd

from capacast.data import VALID_END, load_all_vms
from capacast.model import train
from capacast.recommend import GB_PER_VCPU, pick_size, recommend

START = pd.Timestamp("2013-08-26")
END = pd.Timestamp(VALID_END)
MARGIN = 1.2

if __name__ == "__main__":
    vms = load_all_vms()
    past = {i: h[h.index < START] for i, h in vms.items()}
    r = recommend(past, MARGIN, models=train(vms, START))
    r = r[r["추천 vCPU"].notna()]

    hours = cpu_short = mem_short = cpu_servers = changed = 0
    for i, x in r.iterrows():
        real = vms[i][(vms[i].index >= START) & (vms[i].index < END)]
        hours += real["vcpu_needed"].notna().sum()
        short = (real["vcpu_needed"] > x["추천 vCPU"] + 1e-9).sum()
        cpu_short += short
        cpu_servers += short > 0
        if x["판단"] != "유지":
            mem_short += (real["mem_gb"] > x["추천 vCPU"] * GB_PER_VCPU).sum()
        # 예측을 빼고 과거 최댓값만 썼을 때와 크기가 다른가
        mem = x["과거 최대 메모리 GB"] * MARGIN
        both = max(x["과거 최대 CPU"], x["내일 예상 CPU(p90)"]) * MARGIN
        changed += pick_size(both, mem) != pick_size(x["과거 최대 CPU"] * MARGIN, mem)

    print(r["판단"].value_counts().to_dict())
    print(f"코어: {r['현재 vCPU'].sum():,.0f} -> {r['추천 vCPU'].sum():,.0f}")
    print(f"CPU가 모자란 시간: {cpu_short} / {hours:,} ({cpu_short / hours:.2%}), 서버 {cpu_servers}대")
    print(f"메모리가 모자란 시간: {mem_short}")
    print(f"예측 때문에 크기가 달라진 서버: {changed}대 / {len(r)}대")
