"""
多资产 ETF 底仓回测的单元测试（roadmap 第 3 步）

覆盖：ERC 求解的正确性、权重只用调仓日前一天及更早的数据、组合模拟的漂移与成本记账。

运行：venv/bin/python a_stock/backtest/tests/test_multi_asset_base.py
（未装 pytest，直接执行；函数命名兼容 pytest）
"""

import sys
import pathlib

import numpy as np
import pandas as pd

BACKTEST_DIR = pathlib.Path(__file__).parent.parent
sys.path.insert(0, str(BACKTEST_DIR))

import multi_asset_base_v1 as mab  # noqa: E402


def test_erc_equal_risk_contribution():
    """相关资产下，ERC 权重的风险贡献应全部相等，权重和为 1。"""
    vol = np.array([0.20, 0.03, 0.15, 0.22])
    corr = np.array([[1.0, -0.1, 0.1, 0.3],
                     [-0.1, 1.0, 0.1, -0.05],
                     [0.1, 0.1, 1.0, 0.05],
                     [0.3, -0.05, 0.05, 1.0]])
    cov = np.outer(vol, vol) * corr
    w = mab.erc_weights(cov)
    rc = w * (cov @ w)
    assert abs(w.sum() - 1) < 1e-9
    assert (w > 0).all()
    assert np.allclose(rc / rc.sum(), 0.25, atol=1e-4), f"风险贡献不相等：{rc / rc.sum()}"


def test_erc_diagonal_equals_inverse_vol():
    """资产互不相关时，ERC 退化为逆波动。"""
    vol = np.array([0.20, 0.03, 0.15, 0.22])
    w = mab.erc_weights(np.diag(vol ** 2))
    expect = (1 / vol) / (1 / vol).sum()
    assert np.allclose(w, expect, atol=1e-4), f"{w} != {expect}"


def test_target_weights_no_lookahead():
    """调仓日当天及之后的收益被篡改，不应改变该调仓日的目标权重。"""
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2020-01-01", periods=200)
    rets = pd.DataFrame(rng.normal(0, [0.012, 0.002, 0.008, 0.013], size=(200, 4)),
                        index=idx, columns=list("ABCD"))
    rebal = [idx[150]]
    tampered = rets.copy()
    tampered.loc[idx[150]:] = tampered.loc[idx[150]:] * 50
    for scheme in mab.SCHEMES:
        w0 = mab.target_weights(rets, rebal, scheme)
        w1 = mab.target_weights(tampered, rebal, scheme)
        assert np.allclose(w0.values, w1.values), f"{scheme}: 权重用到了调仓日当天或之后的数据"
        assert abs(w0.iloc[0].sum() - 1) < 1e-9


def test_simulate_drift_and_cost():
    """两资产等权，手算三天：建仓成本、持有期漂移、再平衡换手成本。"""
    idx = pd.bdate_range("2020-01-01", periods=3)
    rets = pd.DataFrame({"A": [0.05, 0.10, 0.00], "B": [0.05, 0.00, 0.00]}, index=idx)
    targets = pd.DataFrame({"A": [0.5, 0.5], "B": [0.5, 0.5]}, index=[idx[0], idx[2]])
    cost = 0.001
    r, turnover = mab.simulate(rets, targets, cost_per_side=cost)
    # 第 0 天：收盘建仓，当天不享受资产收益，只付建仓成本（换手 1.0）
    assert abs(r.iloc[0] - (-cost)) < 1e-12
    assert abs(turnover.iloc[0] - 1.0) < 1e-12
    # 第 1 天：组合收益 0.5*10% = 5%，无交易
    assert abs(r.iloc[1] - 0.05) < 1e-12
    # 第 2 天：漂移后权重 A=0.55/1.05, B=0.5/1.05，调回 0.5/0.5
    wa = 0.55 / 1.05
    exp_turn = abs(0.5 - wa) * 2
    assert abs(turnover.iloc[1] - exp_turn) < 1e-12
    assert abs(r.iloc[2] - (-exp_turn * cost)) < 1e-12


def test_simulate_zero_cost_matches_constant_mix():
    """每天都再平衡且零成本时，组合收益等于固定权重加权收益。"""
    rng = np.random.default_rng(2)
    idx = pd.bdate_range("2020-01-01", periods=50)
    rets = pd.DataFrame(rng.normal(0, 0.01, size=(50, 2)), index=idx, columns=["A", "B"])
    targets = pd.DataFrame({"A": 0.7, "B": 0.3}, index=idx)
    r, _ = mab.simulate(rets, targets, cost_per_side=0.0)
    expect = rets["A"] * 0.7 + rets["B"] * 0.3
    assert np.allclose(r.iloc[1:].values, expect.iloc[1:].values)


if __name__ == "__main__":
    failed = 0
    tests = [test_erc_equal_risk_contribution, test_erc_diagonal_equals_inverse_vol,
             test_target_weights_no_lookahead, test_simulate_drift_and_cost,
             test_simulate_zero_cost_matches_constant_mix]
    for fn in tests:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {fn.__name__}: {e}")
    sys.exit(1 if failed else 0)
