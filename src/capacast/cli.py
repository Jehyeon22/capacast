"""명령어: capacast recommend usage.csv"""

import argparse
import sys

import pandas as pd

from capacast.recommend import InputError, read_usage, recommend


def margin_value(text):
    value = float(text)
    if not 1 <= value <= 3:
        raise argparse.ArgumentTypeError("1에서 3 사이여야 합니다 (1.2 = 여유 20%)")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(prog="capacast", description="서버 사용량으로 알맞은 크기를 추천합니다.")
    sub = parser.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("recommend", help="사용량 CSV로 서버 크기 추천")
    rec.add_argument("csv", help="열: time, server, cpu_percent, mem_gb, cores, mem_total_gb(선택)")
    rec.add_argument("--margin", type=margin_value, default=1.2, help="여유 (기본 1.2 = 20%%)")
    rec.add_argument("--output", help="자세한 결과를 저장할 CSV 경로")
    args = parser.parse_args(argv)

    try:
        table = recommend(read_usage(args.csv), args.margin)
        if args.output:
            table.round(3).to_csv(args.output, encoding="utf-8-sig")
    except (InputError, OSError) as e:
        print(f"오류: {e}", file=sys.stderr)
        return 1

    show = table[["현재 vCPU", "추천 vCPU", "판단", "이유"]].copy()
    for c in ["현재 vCPU", "추천 vCPU"]:
        show[c] = [f"{v:g}" if pd.notna(v) else "-" for v in show[c]]
    with pd.option_context("display.unicode.east_asian_width", True, "display.max_colwidth", None, "display.width", None):
        print(show.reset_index().to_string(index=False))

    counts = table["판단"].value_counts()
    print("\n" + ", ".join(f"{k} {v}대" for k, v in counts.items()))
    print("참고용 추천입니다. 월말 작업이나 이벤트처럼 기록에 없는 일정은 직접 확인하세요.")
    return 0
