"""
PIT 候选池与 flow 信号的统一口径（roadmap 第 1 步，2026-11-30）

回测脚本（v38 / hedge_beta_test / 431flow_2026_ytd / v45）和线上脚本
（signal_today.py）都从这里取 PIT 名单和 flow boost，保证定义只有一处：

- PIT 候选池：v23 的滚动 126 日成交额规则，调仓当月使用上月末已确定的名单。
- flow boost：上一个已结束自然月的份额环比（上月末份额 / 上上月末份额 - 1），
  只在当期 PIT 名单内做横截面排名，boost = 1 - rank(pct=True)（净流出→更高）。
  当月未结束的份额变化不参与计算。
"""

import pandas as pd

from etf_rotation_v23_universe_bias_test import (
    TURNOVER_PATH, META_PATH, build_daily_qualified, build_pit_universe,
    mask_scores_by_pit_universe,
)

MIN_FLOW_CROSS_SECTION = 5  # 横截面有效标的少于该数时不产生 boost（与原 v38 逻辑一致）


def load_pit_universe() -> pd.Series:
    """读取本地全市场成交额缓存，返回 index=Period[M]、值为 set(ts_code) 的逐月达标名单"""
    turnover = pd.read_parquet(TURNOVER_PATH)
    meta = pd.read_parquet(META_PATH)
    turnover = turnover[turnover["ts_code"].isin(set(meta["ts_code"]))]
    return build_pit_universe(build_daily_qualified(turnover))


def pit_codes_asof(pit_universe: pd.Series, date) -> set:
    """date 所在月份可用的候选名单（上月末确定），与 mask_scores_by_pit_universe 口径一致"""
    return pit_universe.get(pd.Timestamp(date).to_period("M") - 1, set())


def flow_boost_asof(share_matrix: pd.DataFrame, date, codes) -> pd.Series:
    """
    date 当天可用的 flow boost。只用 date 所在月份之前已结束的自然月：
    flow = 上月末份额 / 上上月末份额 - 1，在 codes 内排名，boost = 1 - rank(pct)。
    数据不足时返回空 Series。
    """
    cur = pd.Timestamp(date).to_period("M")
    cols = [c for c in codes if c in share_matrix.columns]
    hist = share_matrix.loc[share_matrix.index.to_period("M") < cur, cols]
    if hist.empty:
        return pd.Series(dtype=float)
    month_last = hist.groupby(hist.index.to_period("M")).last()
    if (cur - 1) not in month_last.index or (cur - 2) not in month_last.index:
        return pd.Series(dtype=float)
    flow = (month_last.loc[cur - 1] / month_last.loc[cur - 2] - 1).dropna()
    if len(flow) < MIN_FLOW_CROSS_SECTION:
        return pd.Series(dtype=float)
    return 1 - flow.rank(pct=True)


def build_flow_boost(share_matrix: pd.DataFrame, rebal_dates: list, pit_universe: pd.Series) -> pd.DataFrame:
    """逐调仓日生成 boost 矩阵（index=调仓日，columns=ts_code），供 run_backtest 的连续打折使用"""
    rows = {}
    for d in rebal_dates:
        boost = flow_boost_asof(share_matrix, d, pit_codes_asof(pit_universe, d))
        if not boost.empty:
            rows[d] = boost
    out = pd.DataFrame(rows).T
    out.index = pd.to_datetime(out.index)
    return out


__all__ = [
    "load_pit_universe", "pit_codes_asof", "flow_boost_asof", "build_flow_boost",
    "mask_scores_by_pit_universe",
]
