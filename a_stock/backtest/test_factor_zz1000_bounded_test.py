"""
factor_zz1000_bounded_test.py 的引擎与因子 PIT 逻辑自检。

用法：cd a_stock/backtest && ../../venv/bin/python test_factor_zz1000_bounded_test.py
"""

import numpy as np

import factor_zz1000_bounded_test as m


def test_simulate_cost_and_drift():
    # 两只股票，第 0 日建仓各半，第 1 日 A 涨 10%
    R = np.array([[0.0, 0.0], [0.10, 0.0], [0.0, 0.0]])
    no = np.zeros_like(R, dtype=bool)
    r, to = m.simulate(R, {0: np.array([0.5, 0.5])}, no, no)
    assert np.isclose(r[0], -m.BUY_COST)          # 建仓只扣买入成本
    assert np.isclose(r[1], 0.05) and r[2] == 0
    assert np.isclose(to[0], 1.0)


def test_simulate_blocked_trades():
    R = np.zeros((3, 3))
    buy_block = np.zeros_like(R, dtype=bool)
    sell_block = np.zeros_like(R, dtype=bool)
    # 第 0 日持有 A、B；第 1 日目标换成 C，但 A 跌停卖不出
    sell_block[1, 0] = True
    r, to = m.simulate(R, {0: np.array([0.5, 0.5, 0]), 1: np.array([0, 0, 1.0])}, buy_block, sell_block)
    # A 保留 0.5，B 卖出 0.5，C 买入 0.5
    assert np.isclose(to[1], 0.5)
    assert np.isclose(r[1], -(0.5 * m.BUY_COST + 0.5 * m.SELL_COST))

    # 目标 C 涨停买不进：卖出 A、B 后没有可买标的，全部空仓
    buy_block2 = np.zeros_like(R, dtype=bool)
    buy_block2[1, 2] = True
    r2, to2 = m.simulate(R, {0: np.array([0.5, 0.5, 0]), 1: np.array([0, 0, 1.0])},
                         buy_block2, np.zeros_like(R, dtype=bool))
    assert np.isclose(r2[1], -1.0 * m.SELL_COST)


def test_factors_strict_pit():
    # 构造 13 个季度的累计 EPS：每季单季 EPS = 1 + 0.1*噪声，最后一季跳升
    years = [2014] * 4 + [2015] * 4 + [2016] * 4 + [2017]
    quarters = [1, 2, 3, 4] * 3 + [1]
    noise = [0.0, 0.1, -0.1, 0.05, 0.02, -0.03, 0.08, -0.06, 0.01, 0.04, -0.02, 0.03]
    eps_q = np.array([1 + n for n in noise] + [2.0])
    ends = np.array([np.datetime64(f"{y}-{q * 3:02d}-28") for y, q in zip(years, quarters)])
    anns = ends + np.timedelta64(30, "D")
    m._fin_cache["TEST"] = {
        "ann": anns, "end": ends, "year": np.array(years), "quarter": np.array(quarters),
        "eps_q": eps_q, "npy": np.arange(13, dtype=float),
    }
    last_ann = anns[-1]
    # 公告日当天不可用（严格小于），次日可用
    before = m.compute_sue("TEST", last_ann)
    after = m.compute_sue("TEST", last_ann + np.timedelta64(1, "D"))
    assert after > before and after > 2
    s_before = m.compute_stability("TEST", last_ann)
    s_after = m.compute_stability("TEST", last_ann + np.timedelta64(1, "D"))
    assert np.isclose(s_before, -np.std(np.arange(4, 12), ddof=1))
    assert np.isclose(s_after, -np.std(np.arange(5, 13), ddof=1))
    # 财报断更超过 270 天 → 无值
    assert np.isnan(m.compute_sue("TEST", last_ann + np.timedelta64(400, "D")))


if __name__ == "__main__":
    test_simulate_cost_and_drift()
    test_simulate_blocked_trades()
    test_factors_strict_pit()
    print("全部通过")
