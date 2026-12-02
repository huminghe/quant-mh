"""
因子线有界检验：中证1000 上的 SUE 与盈利稳定性（roadmap 第 4 步，2026-12-02）

只做这一次；主规格不过就关闭因子选股方向。以下规格在跑之前写死，跑完不改。

因子（都只用 ann_date < 信号日 的报告，严格小于）：
  sue       ：(最新单季 EPS − 去年同季单季 EPS) / 近 8 个单季同比差值的标准差。
              单季 EPS 由累计 EPS 年内差分还原；至少 12 个有效单季、6 个同比差值。
  stability ：近 8 个报告期 netprofit_yoy 的标准差取负（V2 定义，至少 4 期）。
  两者都要求最新报告期距信号日不超过 270 天（剔除财报断更的陈旧值）。

中性化：每期截面先 1%/99% 缩尾，再对 log(总市值) + 申万一级行业哑变量做 OLS 取残差。
  行业映射是当前快照（非 point-in-time）；缺行业的归入"未知"一类，不剔除。
  市值取信号日当天或之前最近一次月度估值快照。

股票池：中证1000 PIT 成分（信号日或之前最近的月末快照），剔除 ST、上市不足 183 天、
  信号日停牌（无价或零成交）。

组合（共 4 个试验 = 2 因子 × 2 规格，n_trials 计入因子线累计）：
  top20pct ：中性化后因子值前 20% 等权 —— 主判定
  top50    ：前 50 只等权 —— 百万资金可执行版本，一并报告，不单独定结论
基准：同一过滤后的中证1000 PIT 成分等权，走同一引擎、同样计成本。

交易：每月最后一个交易日收盘出信号，下一交易日收盘成交；涨停不买、跌停不卖、
  停牌不动；退市后按最后成交价清出；持仓缺价沿用前值。
成本（trading-standards）：买入 佣金万1+滑点万2+过户费万0.2；卖出另加印花税千1；按实际换手计。

样本：信号日 2017-05-31 起（SUE 需要 2014Q1 起 12 个单季，2017-04 年报季后才齐）。
IS/OOS：日收益按 80/20 切分。夏普 rf=2%。

通过标准（三条同时满足，针对主规格 top20pct）：
  1. 全样本日超额均值的 Newey-West（21 阶）t ≥ 2
  2. 年化超额的 21 日循环块 bootstrap 95% 区间不含 0
  3. 样本外年化超额 > 0

用法：
  cd a_stock/backtest && ../../venv/bin/python factor_zz1000_bounded_test.py
"""

import sys
import pathlib
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "data"))
from fetch_financials import load_financials  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from etf_rotation_v45_foundation_rerun import (  # noqa: E402
    perf, block_bootstrap_sharpe_diff, deflated_sharpe,
    IS_RATIO, BLOCK, N_BOOT, SEED,
)

DATA_DIR = pathlib.Path(__file__).parent.parent / "data"
STOCK_DIR = DATA_DIR / "stock_daily"
OUTPUT_DIR = pathlib.Path(__file__).parent / "results" / "factor_zz1000_bounded_test"

FIRST_SIGNAL = "2017-05-31"
MAX_REPORT_AGE_DAYS = 270
MIN_LISTED_DAYS = 183
MIN_STOCKS_CROSS = 100

SUE_MIN_QUARTERS = 12
SUE_WINDOW = 8
SUE_MIN_DIFFS = 6
STAB_WINDOW = 8
STAB_MIN = 4

BUY_COST = 0.0001 + 0.0002 + 0.00002
SELL_COST = BUY_COST + 0.001

FACTORS = ["sue", "stability"]
SPECS = {"top20pct": 0.2, "top50": 50}   # <1 为比例，否则为只数
MAIN_SPEC = "top20pct"
N_TRIALS_THIS_ROUND = len(FACTORS) * len(SPECS)


# ── 数据加载 ──────────────────────────────────────────────

def load_panels(codes: list[str]) -> dict:
    """读取 close/high/low/vol 宽表（后复权），末尾截断到过半标的有数据的最后一天"""
    cols = {"close": {}, "high": {}, "low": {}, "vol": {}}
    for code in codes:
        path = STOCK_DIR / f"{code}.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path, columns=["trade_date", "close", "high", "low", "vol"])
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df = df.drop_duplicates("trade_date").set_index("trade_date")
        for k in cols:
            cols[k][code] = df[k]
    panels = {k: pd.DataFrame(v).sort_index() for k, v in cols.items()}
    close = panels["close"]
    # 截断阈值按"当前仍在交易的标的数"算：历史成分里已退市的很多，按总列数会截过头
    recent = close.iloc[-60:].notna().any()
    last_ok = close.index[close[recent.index[recent]].notna().mean(axis=1) >= 0.5][-1]
    return {k: v.loc[:last_ok] for k, v in panels.items()}


def limit_pct(codes: pd.Index, dates: pd.DatetimeIndex) -> np.ndarray:
    """涨跌停幅度矩阵（T×N）：科创板 20%；创业板 2020-08-24 起 20%；其余 10%"""
    lim = np.full((len(dates), len(codes)), 0.10)
    star = np.array([c.startswith("688") for c in codes])
    gem = np.array([c.startswith(("300", "301")) for c in codes])
    lim[:, star] = 0.20
    lim[np.ix_(dates >= pd.Timestamp("2020-08-24"), gem)] = 0.20
    return lim


def build_st_matrix(namechange: pd.DataFrame, codes: pd.Index, dates: pd.DatetimeIndex) -> np.ndarray:
    """PIT 的 ST 状态矩阵（T×N）：日期落在名称含 ST 的区间内"""
    st = np.zeros((len(dates), len(codes)), dtype=bool)
    pos = {c: i for i, c in enumerate(codes)}
    nc = namechange[namechange["name"].str.contains("ST", na=False)]
    for row in nc.itertuples():
        j = pos.get(row.ts_code)
        if j is None:
            continue
        end = row.end_date if pd.notna(row.end_date) else dates[-1]
        st[(dates >= row.start_date) & (dates <= end), j] = True
    return st


# ── 因子计算（PIT）────────────────────────────────────────

_fin_cache: dict[str, dict | None] = {}


def get_fin_arrays(code: str) -> dict | None:
    """每只股票一次性整理成按报告期排序的数组，含年内差分还原的单季 EPS"""
    if code in _fin_cache:
        return _fin_cache[code]
    df = load_financials(code)
    if df.empty or "eps" not in df.columns:
        _fin_cache[code] = None
        return None
    df = (df.dropna(subset=["ann_date", "end_date"])
            .sort_values("end_date")
            .drop_duplicates("end_date", keep="last")
            .reset_index(drop=True))
    year = df["end_date"].dt.year.values
    quarter = df["end_date"].dt.quarter.values
    eps = df["eps"].astype(float).values
    ytd = {(y, q): e for y, q, e in zip(year, quarter, eps)}
    eps_q = np.array([
        e if q == 1 else e - ytd.get((y, q - 1), np.nan)
        for y, q, e in zip(year, quarter, eps)
    ])
    out = {
        "ann": df["ann_date"].values, "end": df["end_date"].values,
        "year": year, "quarter": quarter, "eps_q": eps_q,
        "npy": df["netprofit_yoy"].astype(float).values,
    }
    _fin_cache[code] = out
    return out


def _fresh(end, as_of: np.datetime64) -> bool:
    return (as_of - end) <= np.timedelta64(MAX_REPORT_AGE_DAYS, "D")


def compute_sue(code: str, as_of: np.datetime64) -> float:
    f = get_fin_arrays(code)
    if f is None:
        return np.nan
    idx = np.where((f["ann"] < as_of) & ~np.isnan(f["eps_q"]))[0]
    if len(idx) < SUE_MIN_QUARTERS or not _fresh(f["end"][idx[-1]], as_of):
        return np.nan
    known = {(f["year"][i], f["quarter"][i]): f["eps_q"][i] for i in idx}
    diffs = []
    for i in idx[-SUE_WINDOW:]:
        prior = known.get((f["year"][i] - 1, f["quarter"][i]))
        diffs.append(np.nan if prior is None else f["eps_q"][i] - prior)
    if np.isnan(diffs[-1]):
        return np.nan
    valid = [d for d in diffs if not np.isnan(d)]
    if len(valid) < SUE_MIN_DIFFS:
        return np.nan
    std = np.std(valid, ddof=1)
    return diffs[-1] / std if std > 1e-8 else np.nan


def compute_stability(code: str, as_of: np.datetime64) -> float:
    f = get_fin_arrays(code)
    if f is None:
        return np.nan
    idx = np.where((f["ann"] < as_of) & ~np.isnan(f["npy"]))[0]
    if len(idx) < STAB_MIN or not _fresh(f["end"][idx[-1]], as_of):
        return np.nan
    return -np.std(f["npy"][idx[-STAB_WINDOW:]], ddof=1)


FACTOR_FUNCS = {"sue": compute_sue, "stability": compute_stability}


def neutralize(factor: pd.Series, log_mv: pd.Series, industry: pd.Series) -> pd.Series:
    """缩尾后对 log(市值) + 行业哑变量回归取残差"""
    df = pd.concat([factor.rename("f"), log_mv.rename("mv")], axis=1).dropna()
    lo, hi = df["f"].quantile(0.01), df["f"].quantile(0.99)
    y = df["f"].clip(lo, hi).values
    dummies = pd.get_dummies(industry.reindex(df.index).fillna("未知")).values.astype(float)
    X = np.column_stack([df["mv"].values - df["mv"].mean(), dummies])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return pd.Series(y - X @ beta, index=df.index)


# ── 回测引擎 ──────────────────────────────────────────────

def simulate(R: np.ndarray, targets: dict, buy_block: np.ndarray, sell_block: np.ndarray) -> tuple:
    """
    日频持仓模拟。
    R：T×N 日收益（缺价已按沿用前值处理为 0）；targets：{成交日下标: 目标权重向量}。
    成交日收盘换仓：停牌/涨停买不进、停牌/跌停卖不出的标的保持原权重，
    其余目标标的平分剩余权重。成本在成交日从净值扣除。
    返回 (日收益数组, {成交日下标: 单边换手率})。首个成交日之前为空仓（收益 0）。
    """
    T, N = R.shape
    w = np.zeros(N)
    out = np.zeros(T)
    turnover = {}
    for d in range(T):
        port = float(w @ R[d])
        if port != 0.0 or w.any():
            w = w * (1 + R[d]) / (1 + port)
        if d in targets:
            tgt = targets[d] > 0
            held = w > 0
            frozen = (tgt & buy_block[d]) | (held & sell_block[d])
            free = tgt & ~frozen
            w_new = np.where(frozen, w, 0.0)
            if free.any():
                w_new[free] = (1 - w_new.sum()) / free.sum()
            delta = w_new - w
            buys, sells = delta[delta > 0].sum(), -delta[delta < 0].sum()
            port = (1 + port) * (1 - buys * BUY_COST - sells * SELL_COST) - 1
            turnover[d] = max(buys, sells)
            w = w_new
        out[d] = port
    return out, turnover


# ── 统计 ──────────────────────────────────────────────────

def nw_tstat(x: pd.Series) -> float:
    m = sm.OLS(x.values, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": BLOCK})
    return float(m.tvalues[0])


def block_bootstrap_mean(x: pd.Series) -> tuple:
    """年化均值的 21 日循环块 bootstrap 95% 区间"""
    rng = np.random.default_rng(SEED)
    v = x.values
    n = len(v)
    n_blocks = int(np.ceil(n / BLOCK))
    offsets = np.arange(BLOCK)
    means = np.empty(N_BOOT)
    for i in range(N_BOOT):
        starts = rng.integers(0, n, size=n_blocks)
        idx = ((starts[:, None] + offsets[None, :]) % n).ravel()[:n]
        means[i] = v[idx].mean()
    return np.percentile(means, 2.5) * 252, np.percentile(means, 97.5) * 252


def fmt_perf(r: pd.Series) -> str:
    p = perf(r)
    return (f"年化 {p['年化']:+.2%}  夏普 {p['夏普(rf2%)']:+.3f}  回撤 {p['最大回撤']:.1%}  "
            f"月胜率 {p['月胜率']:.1%}  月盈亏比 {p['月盈亏比']:.2f}")


# ── 主流程 ────────────────────────────────────────────────

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    members = pd.read_parquet(DATA_DIR / "zz1000_members.parquet")
    members["trade_date"] = pd.to_datetime(members["trade_date"])
    all_codes = sorted(members["con_code"].unique())
    member_by_date = {d: set(g["con_code"]) for d, g in members.groupby("trade_date")}
    snap_dates = np.array(sorted(member_by_date))

    print(f"加载日线面板（{len(all_codes)} 只历史成分）...")
    panels = load_panels(all_codes)
    close = panels["close"]
    codes, dates = close.columns, close.index
    missing = sorted(set(all_codes) - set(codes))
    print(f"面板 {close.shape}，{dates[0].date()} ~ {dates[-1].date()}；无日线文件 {len(missing)} 只")

    basic = pd.read_parquet(DATA_DIR / "stock_basic.parquet").set_index("ts_code")
    namechange = pd.read_parquet(DATA_DIR / "stock_namechange.parquet")
    industry = pd.read_parquet(DATA_DIR / "stock_sw_industry.parquet").set_index("ts_code")["sw_industry"]
    val = pd.read_parquet(DATA_DIR / "valuation_monthly.parquet")
    val["trade_date"] = pd.to_datetime(val["trade_date"])
    val_dates = np.array(sorted(val["trade_date"].unique()))
    val_by_date = {d: g.set_index("ts_code")["total_mv"] for d, g in val.groupby("trade_date")}

    # 数据完整性：日线提前断更但并未退市的标的
    last_valid = close.apply(lambda s: s.last_valid_index())
    delisted = basic["delist_date"].reindex(codes).notna()
    stale = last_valid[(last_valid < dates[-1] - pd.Timedelta(days=30)) & ~delisted.values]
    print(f"日线提前断更且未退市：{len(stale)} 只；缺行业映射：{(~pd.Index(codes).isin(industry.index)).sum()} 只")

    close_ff = close.ffill()
    ret = close_ff.pct_change()
    R = ret.fillna(0.0).values
    vol = panels["vol"].reindex_like(close)
    after_end = np.array([dates > lv for lv in last_valid]).T          # 该股日线已结束（退市）
    no_trade = (close.isna().values | (vol.fillna(0).values == 0)) & ~after_end
    is_st = build_st_matrix(namechange, codes, dates)
    lim = np.where(is_st, 0.05, limit_pct(codes, dates))
    at_high = close.values >= panels["high"].values * (1 - 1e-6)
    at_low = close.values <= panels["low"].values * (1 + 1e-6)
    limit_up = (ret.values >= lim - 0.005) & at_high
    limit_down = (ret.values <= -(lim - 0.005)) & at_low
    buy_block = no_trade | after_end | limit_up
    sell_block = no_trade | limit_down                                   # 退市后可按最后价清出

    # 信号日 = 每月最后一个交易日；成交日 = 下一交易日
    ds = pd.Series(dates, index=dates)
    month_last = ds.groupby(ds.index.to_period("M")).max()
    signal_dates = [d for d in month_last if d >= pd.Timestamp(FIRST_SIGNAL) and d < dates[-1]]
    date_pos = {d: i for i, d in enumerate(dates)}
    list_date = basic["list_date"].reindex(codes)

    targets = {f"{f}_{s}": {} for f in FACTORS for s in SPECS}
    targets["benchmark"] = {}
    ic_records, cover_records = [], []
    resid_store = {}

    print(f"信号日 {len(signal_dates)} 个：{signal_dates[0].date()} ~ {signal_dates[-1].date()}")
    for s in signal_dates:
        i = date_pos[s]
        snap = snap_dates[snap_dates <= np.datetime64(s)][-1]
        pool = pd.Index(sorted(member_by_date[pd.Timestamp(snap)])).intersection(codes)
        j = codes.get_indexer(pool)
        ok = (~no_trade[i, j] & ~after_end[i, j] & ~is_st[i, j]
              & ((s - list_date[pool]).dt.days.values >= MIN_LISTED_DAYS))
        eligible = pool[ok]
        if len(eligible) < MIN_STOCKS_CROSS:
            continue

        bench = np.zeros(len(codes))
        bench[codes.get_indexer(eligible)] = 1.0 / len(eligible)
        targets["benchmark"][i + 1] = bench

        mv = val_by_date[pd.Timestamp(val_dates[val_dates <= np.datetime64(s)][-1])]
        log_mv = np.log(mv.reindex(eligible).astype(float))
        as_of = np.datetime64(s)
        cover = {"date": s, "pool": len(pool), "eligible": len(eligible)}
        for fname in FACTORS:
            raw = pd.Series({c: FACTOR_FUNCS[fname](c, as_of) for c in eligible}).dropna()
            resid = neutralize(raw, log_mv, industry)
            cover[fname] = len(resid)
            if len(resid) < MIN_STOCKS_CROSS:
                continue
            resid_store[(fname, s)] = resid
            ranked = resid.sort_values(ascending=False)
            for spec, k in SPECS.items():
                n = int(round(k * len(ranked))) if k < 1 else int(k)
                wt = np.zeros(len(codes))
                wt[codes.get_indexer(ranked.index[:n])] = 1.0 / n
                targets[f"{fname}_{spec}"][i + 1] = wt
        cover_records.append(cover)

    # Rank IC：成交日收盘到下一个成交日收盘
    trade_idx = sorted(targets["benchmark"])
    for a, b in zip(trade_idx[:-1], trade_idx[1:]):
        s = dates[a - 1]
        fwd = close_ff.iloc[b] / close_ff.iloc[a] - 1
        for fname in FACTORS:
            resid = resid_store.get((fname, s))
            if resid is None:
                continue
            x = pd.concat([resid, fwd.reindex(resid.index)], axis=1).dropna()
            ic_records.append({"date": s, "factor": fname, "ic": spearmanr(x.iloc[:, 0], x.iloc[:, 1])[0]})

    cover_df = pd.DataFrame(cover_records).set_index("date")
    print("\n截面覆盖（均值）：", cover_df.mean().round(0).to_dict())

    # 回测
    start = trade_idx[0] + 1          # 首个成交日当天只扣建仓成本，从次日起统计
    rets, turns = {}, {}
    for name, tg in targets.items():
        r, to = simulate(R, tg, buy_block, sell_block)
        rets[name] = pd.Series(r[start:], index=dates[start:])
        turns[name] = np.mean(list(to.values())[1:])
    ret_df = pd.DataFrame(rets)
    ret_df.to_csv(OUTPUT_DIR / "daily_returns.csv")

    split = int(len(ret_df) * IS_RATIO)
    is_df, oos_df = ret_df.iloc[:split], ret_df.iloc[split:]
    print(f"\n回测区间 {ret_df.index[0].date()} ~ {ret_df.index[-1].date()}（{len(ret_df)} 日）；"
          f"样本外自 {oos_df.index[0].date()} 起")
    print(f"成本：买 {BUY_COST:.4%} / 卖 {SELL_COST:.4%}；本轮 n_trials = {N_TRIALS_THIS_ROUND}")

    print("\n== 绝对表现 ==")
    for name in ret_df.columns:
        print(f"[{name}] 月均单边换手 {turns[name]:.1%}")
        print(f"  全样本  {fmt_perf(ret_df[name])}")
        print(f"  样本内  {fmt_perf(is_df[name])}")
        print(f"  样本外  {fmt_perf(oos_df[name])}")
        s_is, s_oos = perf(is_df[name])["夏普(rf2%)"], perf(oos_df[name])["夏普(rf2%)"]
        flag = "  ← 可能过拟合" if s_is > 0 and s_oos < 0.5 * s_is else ""
        print(f"  样本外/样本内夏普比 {s_oos / s_is if s_is else np.nan:.2f}{flag}")

    print("\n== 相对基准的超额（基准：过滤后中证1000 PIT 成分等权）==")
    rows = []
    bench = ret_df["benchmark"]
    for name in ret_df.columns.drop("benchmark"):
        ex = ret_df[name] - bench
        lo, hi = block_bootstrap_mean(ex)
        t = nw_tstat(ex)
        ex_oos = ex.iloc[split:].mean() * 252
        sd = block_bootstrap_sharpe_diff(ret_df[name], bench)
        _, dsr_p = deflated_sharpe(ex, N_TRIALS_THIS_ROUND)
        passed = (t >= 2) and (lo > 0 or hi < 0) and (ex_oos > 0)
        rows.append({
            "组合": name, "年化超额": ex.mean() * 252, "NW_t": t, "CI下": lo, "CI上": hi,
            "样本内超额": ex.iloc[:split].mean() * 252, "样本外超额": ex_oos,
            "夏普差": sd["夏普差"], "夏普差CI下": sd["CI下"], "夏普差CI上": sd["CI上"],
            f"超额DSR_p(n={N_TRIALS_THIS_ROUND})": dsr_p, "三条全过": passed,
        })
        yearly = ex.groupby(ex.index.year).sum()
        print(f"[{name}] 分年度超额（日超额求和）：" + "  ".join(f"{y}:{v:+.1%}" for y, v in yearly.items()))
    summary = pd.DataFrame(rows).set_index("组合")
    summary.to_csv(OUTPUT_DIR / "excess_summary.csv")
    with pd.option_context("display.width", 250, "display.float_format", "{:+.4f}".format):
        print(summary.to_string())

    print("\n== 中性化后因子 Rank IC（成交日→下一成交日，仅供参考，不定结论）==")
    ic_df = pd.DataFrame(ic_records)
    ic_df.to_csv(OUTPUT_DIR / "ic_series.csv", index=False)
    for fname, g in ic_df.groupby("factor"):
        ic = g["ic"]
        print(f"  {fname}: IC均值 {ic.mean():+.4f}  ICIR {ic.mean() / ic.std():+.3f}  "
              f"t {ic.mean() / ic.std() * np.sqrt(len(ic)):+.2f}  IC>0 {(ic > 0).mean():.1%}  n={len(ic)}")

    print("\n== 判定（主规格 top20pct）==")
    for fname in FACTORS:
        ok = bool(summary.loc[f"{fname}_{MAIN_SPEC}", "三条全过"])
        print(f"  {fname}: {'通过' if ok else '未通过'}")
    print(f"\n输出目录：{OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
