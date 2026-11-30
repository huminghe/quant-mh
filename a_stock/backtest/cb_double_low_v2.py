"""
可转债标准双低重测：可执行版本（roadmap 第 2 步，2026-11-30）

背景：cb_lowprice_backtest.py 的旧结论建立在公式量纲错误上（多乘 100，实测的是纯低
溢价率），且未延迟建仓、退出转债被剔除、成本按估计换手。本脚本用日频引擎重做。

候选规格（跑之前写死，不扫参；n_trials 本轮 +4）：
  T10F  ：过滤池内双低值最小的 10 只等权   ← 预设可执行规格
  T20F  ：过滤池内双低值最小的 20 只等权   ← 预设可执行规格
  P20F  ：过滤池内双低值最小的 20% 等权    （对照：只差集中度）
  P20   ：未过滤池内双低值最小的 20% 等权  （对照：旧脚本口径的修正版）
  基准  ：未过滤池全部等权，月度再平衡，不计成本

统一口径：
  - 双低值 = close + conv_premium_pct（溢价率字段本身已是百分数）
  - 信号日 t = 每月最后一个交易日收盘；t+1 收盘成交（延迟一天）
  - 过滤（仅 *F 规格）：近 20 个交易日日均成交额 >= 1000 万元；剔除 t 日及之前已
    "公告实施强赎"的转债
  - 持有期内退出的转债不剔除，资金以现金留到下次调仓。主口径：一律按最后有效成交价
    计（强赎/到期的最后交易日是提前公告的，持有人在最后交易日卖出；违约退市同样按
    最后成交价）。roadmap 原文"强赎/到期按兑付价计"作为最坏情形敏感性保留：534 只
    强赎转债最后成交价均值 158.8、兑付价均值 100.6，按兑付价等于假设持有人不卖出、
    白白承受约 -37%，不是可执行策略的真实结果
  - 成本：每边 佣金万1 + 滑点万2 = 万3，按实际换手（漂移后权重到目标权重的绝对变化）
  - 夏普 rf=2%；IS/OOS 按日收益 80/20 切分；夏普差 95% 区间用 21 日循环块 bootstrap
  - 敏感性（不计入候选）：强赎/到期不卖出、拿兑付价（最坏情形）；成本翻倍/四倍

已知未建模：转债全价交易，付息日价格自然回落未补回（低估收益，年化约 0.3-1.5%）；
2022-08 起 ±20% 涨跌停未模拟；停牌日按前值成交。

用法：
  cd a_stock/backtest
  ../../venv/bin/python cb_double_low_v2.py
"""

import pathlib
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm

from etf_rotation_v45_foundation_rerun import (
    sharpe, perf, block_bootstrap_sharpe_diff, deflated_sharpe, alpha_vs_benchmark,
    BLOCK, N_BOOT, SEED,
)

warnings.filterwarnings("ignore")

DATA_DIR = pathlib.Path(__file__).parent.parent / "data"
RESULTS_DIR = pathlib.Path(__file__).parent / "results"
OUTPUT_DIR = RESULTS_DIR / "cb_double_low_v2"
ETF_RET_FILE = RESULTS_DIR / "v45_foundation_rerun_returns.csv"

START_DATE = "2018-01-01"
END_DATE = "2026-08-31"
IS_RATIO = 0.8
MIN_POOL = 30
COST_PER_SIDE = 0.0003          # 佣金万1 + 滑点万2，可转债无印花税
MIN_AMOUNT_WANYUAN = 1_000      # 20 日均成交额下限：1000 万元（tushare cb_daily 的 amount 单位为万元）
AMOUNT_WINDOW = 20
MIX_WEIGHTS = [0.3, 0.5]        # 与 ETF 轮动混合时的转债权重（预设，不扫）
# 累计试验数：旧 2（无过滤/信用过滤）+ 审计复算 3 个因子 + 本轮 4 = 9；
# 30 为把 Phase 7 权重扫描也算进来的保守口径
N_TRIALS_GRID = [9, 30]

SPECS = {
    "T10F": {"n": 10, "pct": None, "filt": True},
    "T20F": {"n": 20, "pct": None, "filt": True},
    "P20F": {"n": None, "pct": 0.2, "filt": True},
    "P20": {"n": None, "pct": 0.2, "filt": False},
    "基准": {"n": None, "pct": 1.0, "filt": False},
}


# ── 数据 ──────────────────────────────────────────────────

def load_panels(hold_to_payout: bool = False) -> dict:
    """返回价格面板（退出后按最后成交价延续；hold_to_payout=True 时强赎/到期按兑付价）、
    是否有成交、20 日均成交额、溢价率面板"""
    uni = pd.read_parquet(DATA_DIR / "cb_universe.parquet")
    cb_codes = set(uni.loc[uni["cb_type"] == "CB", "ts_code"])
    delist = uni.set_index("ts_code")["delist_date"]

    d = pd.read_parquet(DATA_DIR / "cb_daily_all.parquet")
    # 停牌日 close 被填成 0，只保留真实成交的行
    d = d[d["ts_code"].isin(cb_codes) & (d["vol"] > 0) & (d["close"] > 0)]
    d = d[d["trade_date"] <= END_DATE]
    raw = d.pivot(index="trade_date", columns="ts_code", values="close").sort_index()
    amount = d.pivot(index="trade_date", columns="ts_code", values="amount").reindex(raw.index)
    traded = raw.notna()
    amt20 = amount.fillna(0).rolling(AMOUNT_WINDOW).mean()

    call = pd.read_parquet(DATA_DIR / "cb_call.parquet")
    call = call[call["call_price"].notna()].sort_values("ann_date")
    redeem = call[call["is_call"] == "公告到期赎回"].groupby("ts_code")["call_price"].last()
    force = call[call["is_call"] == "公告实施强赎"].groupby("ts_code")["call_price"].last()
    force_ann = (call[call["is_call"] == "公告实施强赎"].groupby("ts_code")["ann_date"].last())

    px = raw.ffill()
    last_valid = raw.apply(pd.Series.last_valid_index)
    first_valid = raw.apply(pd.Series.first_valid_index)
    panel_end = raw.index[-1]
    exits = []
    for code in raw.columns:
        lv = last_valid[code]
        px.loc[px.index < first_valid[code], code] = np.nan
        dl = delist.get(code)
        if pd.isna(dl) or dl > panel_end + pd.Timedelta(days=30) or lv == panel_end:
            continue  # 仍存续
        last_px = raw.at[lv, code]
        if code in force.index:
            kind, payout = "强赎", (force[code] if hold_to_payout else last_px)
        elif code in redeem.index:
            kind, payout = "到期", (redeem[code] if hold_to_payout else last_px)
        else:
            kind, payout = "其他退市", last_px
        px.loc[px.index > lv, code] = payout
        exits.append({"ts_code": code, "kind": kind, "last_date": lv, "last_px": last_px, "payout": payout})

    ph = pd.read_parquet(DATA_DIR / "cb_premium_history.parquet")
    ph = ph.dropna(subset=["conv_premium_pct"])
    prem = ph.pivot(index="trade_date", columns="ts_code", values="conv_premium_pct")
    prem = prem.reindex(index=raw.index, columns=raw.columns)

    return {
        "px": px, "raw": raw, "traded": traded, "amt20": amt20, "prem": prem,
        "force_ann": force_ann, "exits": pd.DataFrame(exits).set_index("ts_code"),
    }


def signal_dates(index: pd.DatetimeIndex) -> list:
    sub = index[(index >= START_DATE) & (index <= END_DATE)]
    s = pd.Series(sub, index=sub)
    return list(s.groupby([sub.year, sub.month]).last())


# ── 选券与回测引擎 ────────────────────────────────────────

def select(p: dict, t: pd.Timestamp, spec: dict) -> pd.Index:
    score = (p["raw"].loc[t] + p["prem"].loc[t]).dropna()  # 要求 t 日有成交且有溢价率
    if spec["filt"]:
        liquid = p["amt20"].loc[t].reindex(score.index) >= MIN_AMOUNT_WANYUAN
        called = p["force_ann"].reindex(score.index) <= t
        score = score[liquid & ~called.fillna(False)]
    if len(score) < MIN_POOL:
        return pd.Index([])
    n = spec["n"] if spec["n"] else max(1, int(len(score) * spec["pct"]))
    return score.nsmallest(n).index


def run(p: dict, spec: dict, cost_per_side: float = COST_PER_SIDE) -> tuple:
    """t 日收盘出信号，t+1 收盘成交；持有期内买入持有（权重漂移），按实际换手扣成本。
    返回 (日净收益, 调仓记录)"""
    px, idx = p["px"], p["px"].index
    sig = signal_dates(idx)
    ret = pd.Series(0.0, index=idx)
    prev_w = pd.Series(dtype=float)  # 上一期在本次成交日的漂移后权重
    logs = []
    for k, t in enumerate(sig):
        pos = idx.get_loc(t)
        if pos + 1 >= len(idx):
            break
        e = idx[pos + 1]
        if k + 1 < len(sig) and idx.get_loc(sig[k + 1]) + 1 < len(idx):
            e_next = idx[idx.get_loc(sig[k + 1]) + 1]
        else:
            e_next = idx[-1]
        sel = select(p, t, spec)
        new_w = pd.Series(1.0 / len(sel), index=sel) if len(sel) else pd.Series(dtype=float)
        both = new_w.index.union(prev_w.index)
        turnover = (new_w.reindex(both, fill_value=0) - prev_w.reindex(both, fill_value=0)).abs().sum()
        ret.loc[e] -= turnover * cost_per_side
        logs.append({
            "signal_date": t, "exec_date": e, "n": len(sel), "turnover_one_side": turnover / 2,
            "n_untraded_at_exec": int((~p["traded"].loc[e, sel]).sum()) if len(sel) else 0,
            "avg_px": p["raw"].loc[t, sel].mean() if len(sel) else np.nan,
            "avg_prem": p["prem"].loc[t, sel].mean() if len(sel) else np.nan,
            "codes": ",".join(sel),
        })
        if not len(sel) or e_next == e:
            prev_w = pd.Series(dtype=float)
            continue
        seg = px.loc[e:e_next, sel]
        rel = seg / seg.iloc[0]
        nav = rel.mean(axis=1)
        ret.loc[nav.index[1:]] += nav.pct_change().iloc[1:].values
        prev_w = rel.iloc[-1] / rel.iloc[-1].sum()
    first_e = logs[0]["exec_date"]
    return ret.loc[first_e:], pd.DataFrame(logs).set_index("signal_date")


# ── 统计 ──────────────────────────────────────────────────

def excess_stats(r: pd.Series, bench: pd.Series) -> dict:
    """日超额 r-bench 的年化均值、Newey-West t 值、21 日块 bootstrap 95% 区间"""
    ex = (r - bench).dropna()
    m = sm.OLS(ex.values, np.ones(len(ex))).fit(cov_type="HAC", cov_kwds={"maxlags": BLOCK})
    rng = np.random.default_rng(SEED)
    x, n = ex.values, len(ex)
    n_blocks = int(np.ceil(n / BLOCK))
    offsets = np.arange(BLOCK)
    means = np.empty(N_BOOT)
    for i in range(N_BOOT):
        starts = rng.integers(0, n, size=n_blocks)
        means[i] = x[((starts[:, None] + offsets[None, :]) % n).ravel()[:n]].mean()
    return {
        "年化超额": ex.mean() * 252, "t(NW)": m.tvalues[0],
        "CI下": np.percentile(means, 2.5) * 252, "CI上": np.percentile(means, 97.5) * 252,
        "超额夏普(不减rf)": ex.mean() / ex.std() * np.sqrt(252),
    }


def yearly_table(rets: pd.DataFrame, bench: str) -> pd.DataFrame:
    yr = (1 + rets).groupby(rets.index.year).prod() - 1
    out = yr.copy()
    for c in rets.columns:
        if c != bench:
            out[f"{c}超额"] = yr[c] - yr[bench]
    return out


def fmt(d: dict) -> str:
    return "  ".join(
        f"{k}={v:+.2%}" if any(s in k for s in ("年化", "回撤", "胜率", "CI")) and "夏普" not in k
        else f"{k}={v:+.3f}" for k, v in d.items()
    )


# ── 主流程 ────────────────────────────────────────────────

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    p = load_panels()
    print(f"价格面板 {p['px'].shape}，{p['px'].index[0].date()} ~ {p['px'].index[-1].date()}")
    ex2 = load_panels(hold_to_payout=True)["exits"]
    ex2 = ex2[ex2["last_date"] >= START_DATE]
    print("退出转债（主口径按最后成交价；兑付价仅用于最坏情形敏感性）：")
    print(ex2.groupby("kind").agg(
        数量=("payout", "size"), 最后成交价均值=("last_px", "mean"), 兑付价均值=("payout", "mean")).round(2).to_string())

    rets, logs = {}, {}
    for name, spec in SPECS.items():
        cost = 0.0 if name == "基准" else COST_PER_SIDE
        rets[name], logs[name] = run(p, spec, cost)
        logs[name].to_csv(OUTPUT_DIR / f"rebalance_log_{name}.csv")
    rets = pd.DataFrame(rets).dropna()
    rets.to_csv(OUTPUT_DIR / "daily_returns.csv")
    strategies = [c for c in rets.columns if c != "基准"]
    split = rets.index[int(len(rets) * IS_RATIO)]
    print(f"\n回测区间 {rets.index[0].date()} ~ {rets.index[-1].date()}（{len(rets)} 日），"
          f"IS/OOS 切分点 {split.date()}")

    print("\n" + "=" * 78 + "\n持仓与换手\n" + "=" * 78)
    for name in rets.columns:
        lg = logs[name]
        print(f"  {name}: 平均持仓数={lg['n'].mean():.1f}  月均单边换手={lg['turnover_one_side'].iloc[1:].mean():.1%}  "
              f"平均价格={lg['avg_px'].mean():.1f}  平均溢价率={lg['avg_prem'].mean():.1f}%  "
              f"成交日无成交的入选次数={lg['n_untraded_at_exec'].sum()}  "
              f"单日最大涨/跌={rets[name].max():+.1%}/{rets[name].min():+.1%}")

    print("\n" + "=" * 78 + "\n全样本 / 样本内 / 样本外（净收益，rf=2%）\n" + "=" * 78)
    rows = {}
    for name in rets.columns:
        for label, r in [("全样本", rets[name]), ("IS", rets.loc[:split, name].iloc[:-1]), ("OOS", rets.loc[split:, name])]:
            rows[(name, label)] = perf(r)
            print(f"  {name:5s} {label:4s} {fmt(rows[(name, label)])}")
        s_is, s_oos = rows[(name, "IS")]["夏普(rf2%)"], rows[(name, "OOS")]["夏普(rf2%)"]
        if s_is > 0:
            print(f"        OOS/IS 夏普比 = {s_oos / s_is:.2f}{'  可能过拟合' if s_oos / s_is < 0.5 else ''}")
        else:
            print("        IS 夏普 <= 0，夏普比无意义")
    pd.DataFrame(rows).T.to_csv(OUTPUT_DIR / "perf_summary.csv")

    print("\n" + "=" * 78 + "\n相对基准（未过滤池等权）的超额\n" + "=" * 78)
    for name in strategies:
        for label, sl in [("全样本", slice(None)), ("IS", slice(None, split)), ("OOS", slice(split, None))]:
            print(f"  {name:5s} {label:4s} {fmt(excess_stats(rets.loc[sl, name], rets.loc[sl, '基准']))}")
        a = alpha_vs_benchmark(rets[name], rets["基准"])
        sd = block_bootstrap_sharpe_diff(rets[name], rets["基准"])
        print(f"        回归 alpha年化={a['alpha年化']:+.2%} t(NW)={a['alpha_t(NW)']:+.2f} beta={a['beta']:.2f}；"
              f"夏普差={sd['夏普差']:+.3f} [{sd['CI下']:+.3f}, {sd['CI上']:+.3f}] P(差<=0)={sd['P(差<=0)']:.3f}")

    print("\n" + "=" * 78 + "\n分年度收益与超额\n" + "=" * 78)
    yt = yearly_table(rets, "基准")
    yt.to_csv(OUTPUT_DIR / "yearly.csv")
    print((yt * 100).round(1).to_string())

    print("\n" + "=" * 78 + "\nTop10/Top20 与 Top20% 的差异（夏普差，21 日块 bootstrap）\n" + "=" * 78)
    for a, b in [("T10F", "P20F"), ("T20F", "P20F"), ("T10F", "T20F"), ("P20F", "P20")]:
        sd = block_bootstrap_sharpe_diff(rets[a], rets[b])
        es = excess_stats(rets[a], rets[b])
        print(f"  {a} - {b}: 夏普差={sd['夏普差']:+.3f} [{sd['CI下']:+.3f}, {sd['CI上']:+.3f}] P(差<=0)={sd['P(差<=0)']:.3f}；"
              f"年化收益差={es['年化超额']:+.2%} t={es['t(NW)']:+.2f}")

    print("\n" + "=" * 78 + "\nDSR（累计 n_trials 口径）\n" + "=" * 78)
    for name in strategies:
        for label, r in [("绝对收益", rets[name]), ("超额收益", rets[name] - rets["基准"])]:
            parts = []
            for n in N_TRIALS_GRID:
                sr0, pr = deflated_sharpe(r, n)
                parts.append(f"n={n}: SR0={sr0:.3f} DSR={pr:.3f}")
            print(f"  {name:5s} {label}（rf=0 夏普 {sharpe(r, 0.0):.3f}）  " + "  ".join(parts))

    print("\n" + "=" * 78 + "\n成本敏感性（每边成本翻倍/四倍，仅 T10F/T20F）\n" + "=" * 78)
    for name in ["T10F", "T20F"]:
        for mult in [2, 4]:
            r, _ = run(p, SPECS[name], COST_PER_SIDE * mult)
            r = r.reindex(rets.index)
            print(f"  {name} 每边万{COST_PER_SIDE * mult * 1e4:.0f}: {fmt(perf(r))}  "
                  f"年化超额={excess_stats(r, rets['基准'])['年化超额']:+.2%}")

    print("\n" + "=" * 78 + "\n敏感性（最坏情形）：强赎/到期不卖出、拿兑付价\n" + "=" * 78)
    p2 = load_panels(hold_to_payout=True)
    for name in SPECS:
        r, _ = run(p2, SPECS[name], 0.0 if name == "基准" else COST_PER_SIDE)
        print(f"  {name}: {fmt(perf(r.reindex(rets.index)))}")

    print("\n" + "=" * 78 + "\n与 ETF 轮动（v45 A 基线）混合\n" + "=" * 78)
    etf = pd.read_csv(ETF_RET_FILE, index_col=0, parse_dates=True)["A 基线"]
    both = pd.concat([etf.rename("ETF"), rets], axis=1, join="inner")
    print(f"  共同区间 {both.index[0].date()} ~ {both.index[-1].date()}（{len(both)} 日）；"
          f"纯 ETF 轮动: {fmt(perf(both['ETF']))}")
    for name in ["T10F", "T20F", "基准"]:
        print(f"  与 {name} 日收益相关系数 = {both['ETF'].corr(both[name]):.3f}")
        for w in MIX_WEIGHTS:
            mix = (1 - w) * both["ETF"] + w * both[name]
            sd = block_bootstrap_sharpe_diff(mix, both["ETF"])
            pm = perf(mix)
            print(f"    转债权重 {w:.0%}: 夏普={pm['夏普(rf2%)']:.3f} 年化={pm['年化']:+.2%} 回撤={pm['最大回撤']:.2%}  "
                  f"相对纯ETF夏普差={sd['夏普差']:+.3f} [{sd['CI下']:+.3f}, {sd['CI上']:+.3f}] P(差<=0)={sd['P(差<=0)']:.3f}")

    print("\n" + "=" * 78 + "\n入场环境：全市场估值分位（本地数据截至面板末日）\n" + "=" * 78)
    raw, prem = p["raw"], p["prem"]
    med_px, med_prem = raw.median(axis=1), prem.where(raw.notna()).median(axis=1)
    med_dl = (raw + prem).median(axis=1)
    hist = slice(START_DATE, None)
    for label, s in [("价格中位数", med_px), ("溢价率中位数%", med_prem), ("双低中位数", med_dl)]:
        s = s.loc[hist].dropna()
        print(f"  {label}: 末日 {s.index[-1].date()} = {s.iloc[-1]:.1f}，2018 年以来分位 {(s <= s.iloc[-1]).mean():.1%}")
    # 起点估值分三档，看其后 12 个月收益（描述性，窗口重叠，不作定结论依据）
    sig = [t for t in signal_dates(raw.index) if t in med_px.index]
    nav = (1 + rets).cumprod()
    rec = []
    for t in sig:
        t1 = t + pd.DateOffset(months=12)
        if t < nav.index[0] or t1 > nav.index[-1]:
            continue
        a, b = nav.loc[:t].iloc[-1], nav.loc[:t1].iloc[-1]
        rec.append({"t": t, "med_px": med_px.loc[t], **{c: b[c] / a[c] - 1 for c in ["T10F", "T20F", "基准"]}})
    rec = pd.DataFrame(rec).set_index("t")
    rec["估值档"] = pd.qcut(rec["med_px"], 3, labels=["低", "中", "高"])
    print("  按信号日全市场价格中位数分三档，其后 12 个月收益均值 / 最差值：")
    g = rec.groupby("估值档", observed=True)
    print(pd.concat([g[["med_px"]].agg(["min", "max"]).round(1), (g[["T10F", "T20F", "基准"]].agg(["mean", "min"]) * 100).round(1)],
                    axis=1).to_string())
    rec.to_csv(OUTPUT_DIR / "forward_12m_by_valuation.csv")
    print(f"\n输出目录：{OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
