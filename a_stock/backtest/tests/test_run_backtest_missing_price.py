"""
run_backtest 缺价伪影回归测试（roadmap 第 1 步第 1 项）

问题：持仓标的当天缺价（NaN）时，估值循环直接跳过该持仓，相当于按 0 计价，
净值出现一跌一涨的假跳变（实测 2016-04-08/04-11 为 -34%/+52%）。
期望：缺价时沿用最后一个有效价估值。

运行：venv/bin/python a_stock/backtest/tests/test_run_backtest_missing_price.py
（未装 pytest，直接执行；函数命名兼容 pytest）
"""

import sys
import pathlib

import numpy as np
import pandas as pd

BACKTEST_DIR = pathlib.Path(__file__).parent.parent
sys.path.insert(0, str(BACKTEST_DIR.parent / "data"))
sys.path.insert(0, str(BACKTEST_DIR))
sys.path.insert(0, str(BACKTEST_DIR / "archive"))

import etf_rotation  # noqa: E402
import etf_rotation_v16_signal_combo_ablation as v16  # noqa: E402
import etf_rotation_v18_signal_ablation as v18  # noqa: E402
import etf_rotation_v21_fixed_calendar_days as v21  # noqa: E402
from fetch_data import load_close_matrix  # noqa: E402

ENGINES = {
    "etf_rotation": etf_rotation.run_backtest,
    "v16": v16.run_backtest,
    "v18": v18.run_backtest,
    "v21": lambda *a, **k: v21.run_backtest(*a, **k)[0],  # v21 返回 (nav, turnover)
}


def _synthetic():
    """A 在第 0 天被买入并一直持有，第 3 天缺价；价格全程不变，净值不应跳变。"""
    idx = pd.bdate_range("2020-01-01", periods=6)
    close = pd.DataFrame({"A": 10.0, "B": 10.0}, index=idx)
    close.loc[idx[3], "A"] = np.nan
    scores = pd.DataFrame({"A": 1.0, "B": -1.0}, index=idx)
    return close, scores, [idx[0]]


def test_synthetic_missing_price_no_jump():
    close, scores, rebal = _synthetic()
    for name, engine in ENGINES.items():
        nav = engine(close, scores, rebal, top_n=1)
        worst = nav.pct_change().dropna().abs().max()
        assert worst < 0.01, f"{name}: 持仓缺价当天净值跳变 {worst:.1%}（应为 0）"


def test_real_data_2016_04_artifact():
    """真实数据复现：431 静态池、v18 引擎，2016-04-08/04-11 不应出现 |r|>15%。"""
    codes = pd.read_parquet(BACKTEST_DIR.parent / "data" / "etf_all_candidates.parquet")["ts_code"].tolist()
    close_full = load_close_matrix(codes)
    close_full = close_full[(close_full.index >= "2015-06-01") & (close_full.index <= "2016-06-30")]
    close_full = close_full.dropna(axis=1, how="all")
    scores = v18.calc_risk_adj_momentum(close_full)
    close = close_full[close_full.index >= "2016-01-01"]
    scores = scores.reindex(close.index)
    rebal = v18.get_rebalance_dates(close.index)
    nav = v18.run_backtest(close, scores, rebal)
    rets = nav.pct_change().dropna()
    big = rets[rets.abs() > 0.15]
    assert big.empty, f"存在 |r|>15% 的单日收益：\n{big}"


if __name__ == "__main__":
    failed = 0
    for fn in [test_synthetic_missing_price_no_jump, test_real_data_2016_04_artifact]:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {fn.__name__}: {e}")
    sys.exit(1 if failed else 0)
