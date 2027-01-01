import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from capacast.cli import main
from capacast.model import load_models, make_features, predict_next_day
from capacast.recommend import InputError, pick_size, read_usage, recommend

EXAMPLE = Path(__file__).parents[1] / "examples" / "usage.csv"


def usage(days=14, cpu=10.0, mem=2.0, cores=4, total=16, freq="1h", name="a"):
    t = pd.date_range("2026-12-01", periods=int(days * pd.Timedelta("1D") / pd.Timedelta(freq)), freq=freq)
    return pd.DataFrame({"time": t, "server": name, "cpu_percent": cpu, "mem_gb": mem, "cores": cores, "mem_total_gb": total})


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = load_models()

    def read(self, df):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "u.csv"
            df.to_csv(path, index=False)
            return read_usage(path)

    def one(self, df):
        return recommend(self.read(df), models=self.models).iloc[0]


class TestRecommend(Base):
    def test_example(self):
        r = recommend(read_usage(EXAMPLE), models=self.models)
        self.assertEqual(list(r["판단"]), ["축소", "유지", "확대"])
        self.assertEqual(list(r["추천 vCPU"]), [4, 4, 4])

    def test_pick_size(self):
        self.assertEqual(pick_size(1.0, 4), 1)
        self.assertEqual(pick_size(1.01, 4), 2)
        self.assertEqual(pick_size(1, 4.1), 2)
        self.assertIsNone(pick_size(33, 1))

    def test_memory_blocks_shrink(self):
        r = self.one(usage(cpu=2.0, mem=25.0, cores=16, total=64))
        self.assertEqual((r["추천 vCPU"], r["판단"]), (8, "축소"))
        self.assertIn("메모리", r["이유"])

    def test_memory_heavy_server_is_kept(self):
        self.assertEqual(self.one(usage(cpu=5.0, mem=12.0, cores=2, total=16))["판단"], "유지")

    def test_old_peak_is_not_forgotten(self):
        df = usage(days=20, cpu=5.0, cores=8, total=32)
        df.loc[30, "cpu_percent"] = 80.0
        self.assertEqual(self.one(df)["추천 vCPU"], 8)

    def test_short_or_sparse_history(self):
        self.assertEqual(self.one(usage(days=5))["판단"], "기록 부족")
        self.assertEqual(self.one(usage(days=20).iloc[::3])["판단"], "기록 부족")

    def test_too_big(self):
        self.assertEqual(self.one(usage(cpu=90.0, cores=64, total=256))["판단"], "확인 필요")

    def test_forecast_never_above_server_size(self):
        r = recommend(read_usage(EXAMPLE), models=self.models)
        self.assertTrue((r["내일 예상 CPU(p90)"] <= r["현재 vCPU"]).all())

    def test_idle_server(self):
        self.assertEqual(self.one(usage(cpu=0.0, mem=0.5))["추천 vCPU"], 1)


class TestInput(Base):
    def test_five_minute_rows_become_hourly_mean(self):
        df = usage(freq="5min")
        df["cpu_percent"] = np.tile([0.0, 20.0], len(df) // 2)
        h = self.read(df)["a"]
        self.assertEqual(len(h), 14 * 24)
        self.assertAlmostEqual(h["vcpu_needed"].iloc[0], 0.4)

    def test_row_order_and_total_memory_optional(self):
        df = usage(cpu=30.0)
        a = self.one(df)
        b = self.one(df.sample(frac=1, random_state=0))
        self.assertEqual(a["추천 vCPU"], b["추천 vCPU"])
        self.assertEqual(self.one(df.drop(columns="mem_total_gb"))["추천 vCPU"], a["추천 vCPU"])

    def test_bad_input(self):
        good = usage()
        bad = [good.drop(columns="mem_gb"), good.iloc[:0], good.assign(cpu_percent=250), good.assign(cores=0),
               good.assign(time="어제"), good.assign(cpu_percent="많음")]
        for df in bad:
            with self.assertRaises(InputError):
                self.read(df)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(["recommend", str(EXAMPLE), "--output", f"{d}/r.csv"]), 0)
            self.assertEqual(len(pd.read_csv(f"{d}/r.csv")), 3)
        self.assertIn("web-1", out.getvalue())
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(main(["recommend", "없는파일.csv"]), 1)
        self.assertIn("찾을 수 없습니다", err.getvalue())


class TestModel(Base):
    def test_only_uses_data_older_than_24_hours(self):
        h = self.read(usage(days=20, cpu=30.0))["a"]
        changed = h.copy()
        changed.iloc[-1, 0] = 4.0
        a, b = make_features(h).iloc[-1].drop("y"), make_features(changed).iloc[-1].drop("y")
        pd.testing.assert_series_equal(a, b)

    def test_quantiles_ordered(self):
        for h in read_usage(EXAMPLE).values():
            p = predict_next_day(self.models, h)
            self.assertEqual(len(p), 24)
            self.assertTrue(((p["p10"] <= p["p50"]) & (p["p50"] <= p["p90"]) & (p["p10"] >= 0)).all())


if __name__ == "__main__":
    unittest.main()
