"""
ETF 轮动月度信号
每月第一个交易日运行，输出本月持仓建议。
参数：Top3，动量窗口25日，风险调整动量（OLS斜率×R²÷波动率）；flow连续打折
自2026-11-30起默认关闭（USE_FLOW=False）

注：2026-07-08修复历史价格复权断层bug后重新验证，行业拥挤度软过滤在干净数据上
边际收益基本消失（+0.007夏普，统计不显著），已从信号中移除，简化为纯风险调整动量。

2026-07-27起：标的池从45只手工池（etf_universe.ETF_UNIVERSE，已因集中度风险在
模拟盘暴露问题而放弃）切换为431只机械化候选池（`etf_all_candidates.parquet`，
纯滚动126日成交额规则，point-in-time构建），并叠加flow信号（ETF份额月度变化率，
份额净流出→次月表现更好的反转逻辑）。叠加方式为"连续打折"：
day_scores *= (0.5 + boost)，boost为flow的1-rank(pct=True)，与etf_rotation_v38_
fundamental_signal_ablation.py验证的公式完全一致。历史背书：431池2016-2026
全样本回测夏普0.590 vs 纯动量基线0.526，已通过滚动2年窗口稳健性检验
（均值Δ+0.161，劣于基线占比20.7%）。当前为模拟盘监控（10%模拟计仓比例，
未真实下单），持续观察实际信号表现。

2026-11-30起（roadmap第1步）：①候选池改为逐月point-in-time名单（上月末滚动
126日成交额达标的ETF，运行时先增量补全市场成交额），不再用静态并集清单；
②flow只用已结束的自然月（上月末份额/上上月末份额-1），且只在当期PIT名单内
排名。两者定义统一在 etf_rotation_pit_flow.py，与回测共用。上面"历史背书"
的数字基于静态池+旧flow口径，已被审计订正，见 docs/research_etf_rotation.md。
③统一口径重跑（etf_rotation_v45_foundation_rerun.py）显示flow相对基线的夏普差
+0.056、95%区间[-0.203,+0.310]跨0，按roadmap预设规则线上退回纯基线，
USE_FLOW=False；flow计算代码保留，可复核。
"""

import sys
import pathlib
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "data"))
from fetch_data import load_close_matrix, run_update, init_pro
from fetch_fund_share import fetch_share_single
import fetch_market_turnover

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from etf_rotation_pit_flow import load_pit_universe, pit_codes_asof, flow_boost_asof

MOMENTUM_WINDOW    = 25
RISK_VOL_WINDOW    = 21    # 风险调整动量：除以近N日年化波动率
TOP_N              = 3
USE_FLOW           = False # flow增量不显著（见文首说明③），线上退回纯基线
FLOW_LOOKBACK_MONTHS = 14  # flow信号回看窗口，够算月度变化率即可，不用拉全历史
DATA_DIR = pathlib.Path(__file__).parent.parent / "data"
CANDIDATES_FILE = DATA_DIR / "etf_all_candidates.parquet"
BENCHMARK_FILE = DATA_DIR / "etf_benchmark.parquet"
SIGNAL_LOG = pathlib.Path(__file__).parent / "results" / "signal_log.csv"


def is_first_trading_day_of_month() -> bool:
    """
    判断今天是否为本月第一个交易日。cron固定每月1日触发，但1日可能是
    周末/节假日，需要查交易日历跳过非首个交易日的重复运行。
    """
    pro = init_pro()
    today = pd.Timestamp.today()
    start = today.replace(day=1).strftime("%Y%m%d")
    end = today.strftime("%Y%m%d")
    cal = pro.trade_cal(exchange="SSE", start_date=start, end_date=end, is_open="1")
    if cal.empty:
        return False
    first_open = cal["cal_date"].min()
    return first_open == today.strftime("%Y%m%d")


def load_candidate_codes() -> list:
    """431只机械化候选池标的清单"""
    return pd.read_parquet(CANDIDATES_FILE)["ts_code"].tolist()


def load_etf_names() -> dict:
    """431池ETF中文名称（复用fetch_etf_benchmark.py已拉取的全市场ETF基础信息）"""
    bench = pd.read_parquet(BENCHMARK_FILE)
    return dict(zip(bench["ts_code"], bench["name"]))


# ── 动量评分 ──────────────────────────────────────────────

def momentum_score(prices: pd.Series) -> float:
    y = np.log(prices.values)
    x = np.arange(len(y))
    slope, _ = np.polyfit(x, y, 1)
    y_hat = slope * x + _
    ss_res = np.sum((y - y_hat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return slope * 252 * r2


def get_scores_today(close: pd.DataFrame, window: int, vol_window: int) -> pd.Series:
    """
    计算最新交易日各标的风险调整动量得分。
    得分 = OLS斜率×R²÷近vol_window日年化波动率
    """
    scores = {}
    for code in close.columns:
        series = close[code].dropna()
        if len(series) < window + vol_window:
            continue
        raw = momentum_score(series.iloc[-window:])
        ret = series.iloc[-vol_window:].pct_change().dropna()
        vol = ret.std() * np.sqrt(252)
        scores[code] = raw / vol if vol > 1e-6 else raw
    return pd.Series(scores).sort_values(ascending=False)


# ── flow信号（ETF份额月度变化率）──────────────────────────

def get_flow_boost_today(codes: list, as_of: pd.Timestamp) -> pd.Series:
    """
    拉取ETF份额数据，计算 as_of 当天可用的flow连续打折boost。
    只用 as_of 所在月份之前已结束的自然月（上月末/上上月末份额环比），在 codes
    （当期PIT名单）内排名，boost = 1 - rank(pct=True)。计算口径与回测共用
    etf_rotation_pit_flow.flow_boost_asof。
    只拉近FLOW_LOOKBACK_MONTHS个月，够算月度变化率，不需要全历史。
    """
    pro = init_pro()
    as_of = pd.Timestamp(as_of)
    start = (as_of - pd.DateOffset(months=FLOW_LOOKBACK_MONTHS)).strftime("%Y%m%d")
    frames = [fetch_share_single(pro, code, start, as_of.strftime("%Y%m%d")) for code in codes]
    long = pd.concat(frames, ignore_index=True)
    if long.empty:
        return pd.Series(dtype=float)
    share_matrix = long.pivot(index="trade_date", columns="ts_code", values="fd_share").sort_index()
    return flow_boost_asof(share_matrix, as_of, codes)


# ── 读取上月持仓 ──────────────────────────────────────────

def load_last_holdings() -> list[str]:
    if not SIGNAL_LOG.exists():
        return []
    log = pd.read_csv(SIGNAL_LOG)
    if log.empty:
        return []
    last = log.iloc[-1]
    holdings = []
    for col in ["持仓1", "持仓2", "持仓3"]:
        if col in last and pd.notna(last[col]) and last[col] != "现金":
            holdings.append(last[col])
    return holdings


def save_signal(date: str, holdings: list[str], scores: pd.Series) -> None:
    SIGNAL_LOG.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "日期": date,
        "持仓1": holdings[0] if len(holdings) > 0 else "现金",
        "持仓2": holdings[1] if len(holdings) > 1 else "现金",
        "持仓3": holdings[2] if len(holdings) > 2 else "现金",
        "得分1": f"{scores.iloc[0]:.3f}" if len(scores) > 0 else "",
        "得分2": f"{scores.iloc[1]:.3f}" if len(scores) > 1 else "",
        "得分3": f"{scores.iloc[2]:.3f}" if len(scores) > 2 else "",
    }
    if SIGNAL_LOG.exists():
        log = pd.read_csv(SIGNAL_LOG)
        log = pd.concat([log, pd.DataFrame([row])], ignore_index=True)
    else:
        log = pd.DataFrame([row])
    log.to_csv(SIGNAL_LOG, index=False)


# ── 主流程 ────────────────────────────────────────────────

def main():
    if not is_first_trading_day_of_month():
        print(f"{pd.Timestamp.today().date()} 不是本月第一个交易日，跳过本次运行")
        return

    names = load_etf_names()

    # 0. 增量补全市场成交额，取当月可用的PIT候选名单（上月末达标）
    print("增量更新全市场成交额（PIT候选池依据）...")
    fetch_market_turnover.main()
    candidates = sorted(pit_codes_asof(load_pit_universe(), pd.Timestamp.today()))
    if not candidates:
        raise RuntimeError("当月PIT候选名单为空，请检查 market_turnover.parquet 是否已补到上月末")

    # 1. 更新数据到最新（当月PIT候选池）
    print(f"更新行情数据（候选池 {len(candidates)} 只）...")
    run_update(codes=candidates)

    # 2. 加载收盘价
    close = load_close_matrix(codes=candidates)
    today = close.index[-1]
    print(f"最新数据日期：{today.date()}\n")

    # 3. 计算动量得分
    scores = get_scores_today(close, MOMENTUM_WINDOW, RISK_VOL_WINDOW)

    # 3.5 叠加flow信号（连续打折，与v38验证公式一致；USE_FLOW=False时跳过）
    boost = pd.Series(dtype=float)
    if USE_FLOW:
        print("拉取flow信号（ETF份额月度变化率）...")
        # as_of 用运行日而非最新行情日：cron 在月初开盘前运行，最新行情日仍属上月
        boost = get_flow_boost_today(list(scores.index), pd.Timestamp.today())
    if not boost.empty:
        adj_scores = scores.copy()
        for code in adj_scores.index:
            b = boost.get(code)
            if pd.notna(b):
                adj_scores[code] *= (0.5 + b)
        scores = adj_scores.sort_values(ascending=False)
    elif USE_FLOW:
        print("flow信号拉取为空，本次仅用纯动量（不叠加boost）")
    pos_scores = scores[scores > 0]

    # 4. 生成信号
    target = list(pos_scores.nlargest(TOP_N).index)
    last_holdings = load_last_holdings()

    # 5. 输出结果
    print("=" * 60)
    print(f"ETF 轮动月度信号  {today.date()}")
    print("=" * 60)

    if not target:
        print("本月信号：全部空仓（无正动量标的）")
        print("操作：卖出所有持仓，持现金")
    else:
        print(f"本月目标持仓（等权，各约{100//len(target)}%）：")
        for i, code in enumerate(target, 1):
            name = names.get(code, code)
            score = scores.get(code, 0)
            marker = " ← 新增" if code not in last_holdings else ""
            print(f"  {i}. {code}  {name:<16}  得分={score:.3f}{marker}")

    # 6. 调仓操作
    to_sell = [c for c in last_holdings if c not in target]
    to_buy  = [c for c in target if c not in last_holdings]

    print()
    if not last_holdings:
        print("上月持仓：无记录（首次运行）")
    else:
        print(f"上月持仓：{', '.join(last_holdings)}")

    print()
    if to_sell:
        print("需要卖出：")
        for code in to_sell:
            print(f"  - {code}  {names.get(code, code)}")
    if to_buy:
        print("需要买入：")
        for code in to_buy:
            print(f"  + {code}  {names.get(code, code)}")
    if not to_sell and not to_buy and target:
        print("无需调仓（持仓未变化）")

    # 7. 完整得分排行（前10）
    print()
    print("── 综合得分排行（前10）" + "─" * 10)
    top10 = scores.sort_values(ascending=False).head(10)
    for code, score in top10.items():
        name = names.get(code, code)
        flag = "✓" if code in target else " "
        trend = "↑" if score > 0 else "↓"
        print(f"  {flag} {code}  {name:<16}  {trend} {score:+.3f}")

    # 8. 保存信号记录
    target_scores = pos_scores.nlargest(TOP_N) if target else pd.Series(dtype=float)
    save_signal(str(today.date()), target, target_scores)
    print(f"\n信号已记录：{SIGNAL_LOG}")


if __name__ == "__main__":
    main()
