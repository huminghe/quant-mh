"""
多资产 ETF 底仓（纯 beta）回测（roadmap 第 3 步，2026-12-02）

目的：给权益仓位一个不依赖 alpha 的底仓，轮动降为卫星仓。不是找 alpha。

候选规格（跑之前写死，共 3 个底仓方案 + 3 个 70/30 混合，不扫参）：
  资产（用户 2026-12-02 选定）：
    A 股宽基 510300.SH 华泰柏瑞沪深300ETF
    长债     511260.SH 十年国债ETF（2017-08-24 上市，决定回测起点）
    黄金     518880.SH 华安黄金ETF
    纳指     159941.SZ 广发纳斯达克100ETF(QDII)
  方案：
    等权     ：各 25%
    逆波动   ：权重 ∝ 1/σ，σ 为过去 120 个交易日的日收益标准差
    风险平价 ：ERC，协方差为过去 120 个交易日的样本协方差
  估计窗口 120 个交易日（约半年）是唯一的自由参数，预先固定，不比较其他取值。
  调仓：每月第一个交易日收盘价成交，目标权重只用到前一个交易日为止的数据。
  成本：每边佣金万 1 + 滑点万 2，按实际换手计（ETF 无印花税）。
  混合：底仓 70% + 轮动 30%（轮动为 v45 的"A 基线"日收益），每月第一个交易日调回
        70/30，子组合之间的调仓同样按每边万 3 计成本。

统一口径：夏普 rf=2%；IS/OOS 按日收益 80/20；夏普差报 21 日块 bootstrap 95% 区间。
统计函数从 etf_rotation_v45_foundation_rerun 导入，不重写。

运行：venv/bin/python a_stock/backtest/multi_asset_base_v1.py
"""

import sys
import pathlib
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "data"))
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from fetch_data import load_close_matrix  # noqa: E402
from etf_rotation import get_rebalance_dates  # noqa: E402
from etf_rotation_v45_foundation_rerun import (  # noqa: E402
    sharpe, perf, block_bootstrap_sharpe_diff, IS_RATIO, BLOCK, N_BOOT,
)

RESULTS_DIR = pathlib.Path(__file__).parent / "results" / "multi_asset_base_v1"
ROTATION_FILE = pathlib.Path(__file__).parent / "results" / "v45_foundation_rerun_returns.csv"
ROTATION_COL = "A 基线"

ASSETS = {
    "510300.SH": "沪深300",
    "511260.SH": "十年国债",
    "518880.SH": "黄金",
    "159941.SZ": "纳指",
}
SCHEMES = ["等权", "逆波动", "风险平价"]
EST_WINDOW = 120            # 波动率/协方差估计窗口（交易日），预先固定
COST_PER_SIDE = 0.0003      # 每边佣金万 1 + 滑点万 2
BASE_WEIGHT = 0.7           # 混合：底仓 70% + 轮动 30%
BOND_FWD_RETURN = 0.02      # 敏感性情形：十年国债前瞻年化收益假设（约等于 rf）
# 仅作描述的卫星仓占比表（不用于挑选，结论以预设的 30% 为准）
SATELLITE_GRID = [0.0, 0.1, 0.2, 0.3, 0.5, 1.0]


# ── 权重 ──────────────────────────────────────────────────

def erc_weights(cov: np.ndarray) -> np.ndarray:
    """
    等风险贡献权重。解凸问题 min 0.5·y'Σy − (1/n)·Σln(y_i)，一阶条件即 y_i·(Σy)_i = 1/n，
    归一化后得到 ERC 权重（Spinu 2013），解唯一。先按波动率把 Σ 标准化成相关矩阵再求解，
    避免债券与权益的方差量级差两个数量级带来的数值问题。
    """
    n = len(cov)
    vol = np.sqrt(np.diag(cov))
    corr = cov / np.outer(vol, vol)

    def obj(y):
        return 0.5 * y @ corr @ y - np.log(y).sum() / n

    def grad(y):
        return corr @ y - 1 / (n * y)

    res = minimize(obj, np.ones(n) / np.sqrt(n), jac=grad, method="L-BFGS-B",
                   bounds=[(1e-8, None)] * n, options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": 1000})
    w = res.x / vol
    return w / w.sum()


def target_weights(rets: pd.DataFrame, rebal_dates: list, scheme: str) -> pd.DataFrame:
    """各调仓日的目标权重。只用调仓日之前（不含当天）最近 EST_WINDOW 个交易日的收益。"""
    n = rets.shape[1]
    rows = {}
    for d in rebal_dates:
        hist = rets[rets.index < d].tail(EST_WINDOW)
        if scheme == "等权":
            w = np.ones(n) / n
        elif scheme == "逆波动":
            inv = 1 / hist.std().values
            w = inv / inv.sum()
        elif scheme == "风险平价":
            w = erc_weights(hist.cov().values)
        else:
            raise ValueError(scheme)
        rows[d] = w
    return pd.DataFrame(rows, index=rets.columns).T


# ── 组合模拟 ──────────────────────────────────────────────

def simulate(rets: pd.DataFrame, targets: pd.DataFrame, cost_per_side: float = COST_PER_SIDE) -> tuple:
    """
    按目标权重表逐日模拟：调仓日收盘成交，之间权重随价格漂移。
    成本 = 当次换手（Σ|目标权重 − 漂移后权重|，买卖两边合计）× 每边成本。
    返回（日收益序列，各调仓日换手序列），从第一个调仓日开始；
    第一个调仓日当天收盘建仓，不享受当天资产收益，只付建仓成本。
    """
    targets = targets.reindex(columns=rets.columns)
    first = targets.index[0]
    days = rets.index[rets.index >= first]
    w = np.zeros(rets.shape[1])
    out, turns = {}, {}
    for d in days:
        r = rets.loc[d].values
        rp = float(w @ r)
        if w.sum() > 0:
            w = w * (1 + r) / (1 + rp)
        if d in targets.index:
            tgt = targets.loc[d].values
            turn = float(np.abs(tgt - w).sum())
            rp = (1 + rp) * (1 - turn * cost_per_side) - 1
            w = tgt.copy()
            turns[d] = turn
        out[d] = rp
    return pd.Series(out), pd.Series(turns)


def mix(base: pd.Series, rotation: pd.Series, sat_weight: float, rebal_dates: list) -> pd.Series:
    """底仓与轮动按固定比例混合，月度调回目标比例，子组合间调仓计成本。"""
    df = pd.DataFrame({"底仓": base, "轮动": rotation}).dropna()
    dates = [d for d in rebal_dates if d in df.index]
    if dates[0] != df.index[0]:
        dates = [df.index[0]] + dates
    targets = pd.DataFrame({"底仓": 1 - sat_weight, "轮动": sat_weight}, index=dates)
    r, _ = simulate(df, targets)
    return r.iloc[1:]   # 去掉只含建仓成本的首日，与单独序列对齐比较


# ── 输出 ──────────────────────────────────────────────────

FMT = {"年化": "{:+.2%}", "夏普(rf2%)": "{:.3f}", "夏普(rf0)": "{:.3f}", "最大回撤": "{:.1%}",
       "月胜率": "{:.1%}", "月盈亏比": "{:.2f}"}


def print_perf(title: str, df: pd.DataFrame) -> None:
    table = pd.DataFrame({c: perf(df[c]) for c in df.columns}).T
    table["年化波动"] = df.std() * np.sqrt(252)
    fmt = {**FMT, "年化波动": "{:.2%}"}
    print(f"\n── {title}（{len(df)} 个交易日，{df.index[0].date()} ~ {df.index[-1].date()}）" + "─" * 10)
    print(table.apply(lambda col: col.map(fmt[col.name].format)).to_string())


def print_diff(a_name: str, b_name: str, df: pd.DataFrame) -> None:
    r = block_bootstrap_sharpe_diff(df[a_name], df[b_name])
    verdict = "跨 0，不显著" if r["CI下"] <= 0 <= r["CI上"] else "不跨 0"
    print(f"  {a_name} − {b_name}: Δ={r['夏普差']:+.3f}，SE={r['标准误']:.3f}，"
          f"95%CI=[{r['CI下']:+.3f}, {r['CI上']:+.3f}]，P(Δ≤0)={r['P(差<=0)']:.2f} → {verdict}")


def main():
    pd.set_option("display.width", 220)
    pd.set_option("display.unicode.east_asian_width", True)

    # 末尾按"四只都有数据"截断：各标的缓存更新日不同步，不能让缺价行进入回测
    close = load_close_matrix(list(ASSETS)).rename(columns=ASSETS)
    close = close[close.index >= close.apply(pd.Series.first_valid_index).max()]
    close = close[close.index <= close.apply(pd.Series.last_valid_index).min()]
    n_gap = int(close.isna().sum().sum())
    close = close.ffill()
    rets = close.pct_change().dropna()
    print(f"四类资产共同区间 {close.index[0].date()} ~ {close.index[-1].date()}，"
          f"{len(close)} 个交易日，区间内缺价 {n_gap} 处（沿用前值）")

    rebal_all = get_rebalance_dates(rets.index)
    rebal = [d for d in rebal_all if (rets.index < d).sum() >= EST_WINDOW]
    print(f"估计窗口 {EST_WINDOW} 日，首个调仓日 {rebal[0].date()}，共 {len(rebal)} 次调仓")

    base, weights, turnover = {}, {}, {}
    for s in SCHEMES:
        weights[s] = target_weights(rets, rebal, s)
        base[s], turnover[s] = simulate(rets, weights[s])
    base = pd.DataFrame(base).iloc[1:]          # 首日只含建仓成本
    asset_rets = rets.reindex(base.index)

    split = base.index[int(len(base) * IS_RATIO)]
    seg = {"全样本": slice(None), "IS(前80%)": base.index < split, "OOS(后20%)": base.index >= split}
    print(f"IS/OOS 切分点 {split.date()}")

    # ── 1. 底仓方案本身 ──
    for name, m in seg.items():
        print_perf(f"底仓方案 · {name}", base.loc[m])
    for s in SCHEMES:
        is_s, oos_s = sharpe(base.loc[seg["IS(前80%)"], s]), sharpe(base.loc[seg["OOS(后20%)"], s])
        ratio = oos_s / is_s if is_s != 0 else np.nan
        print(f"  {s} OOS/IS 夏普比 = {ratio:.2f}{'  ← 可能过拟合' if ratio < 0.5 else ''}")
    print_perf("单一资产（买入持有，无成本，供对照）", asset_rets)

    print("\n── 平均目标权重 / 年化双边换手 / 平均风险贡献 " + "─" * 10)
    years = len(base) / 252
    for s in SCHEMES:
        w = weights[s]
        rc = []
        for d in w.index:
            cov = rets[rets.index < d].tail(EST_WINDOW).cov().values
            x = w.loc[d].values * (cov @ w.loc[d].values)
            rc.append(x / x.sum())
        rc = pd.Series(np.mean(rc, axis=0), index=w.columns)
        print(f"  {s}: 权重 " + " ".join(f"{k}={v:.1%}" for k, v in w.mean().items())
              + f" | 年化换手 {turnover[s].iloc[1:].sum() / years:.1%}"
              + " | 风险贡献 " + " ".join(f"{k}={v:.0%}" for k, v in rc.items()))
    print("  权重区间（最小~最大）：")
    for s in SCHEMES[1:]:
        w = weights[s]
        print(f"    {s}: " + " ".join(f"{k}={w[k].min():.0%}~{w[k].max():.0%}" for k in w.columns))

    print("\n── 分年度收益 " + "─" * 30)
    yearly = pd.concat([base, asset_rets], axis=1).groupby(lambda d: d.year).apply(lambda x: (1 + x).prod() - 1)
    print(yearly.map("{:+.1%}".format).to_string())

    print(f"\n── 底仓方案之间的夏普差（{BLOCK} 日块 bootstrap，{N_BOOT} 次，全样本）" + "─" * 5)
    print_diff("逆波动", "等权", base)
    print_diff("风险平价", "等权", base)
    print_diff("风险平价", "逆波动", base)

    # 债券前瞻敏感性（不是新候选）：回测期是债券牛市，把十年国债日收益整体平移到年化 2%
    # （约等于 rf，超额为 0），权重仍用真实历史估计，看方案间的差距有多少来自债券牛市
    adj = rets.copy()
    adj["十年国债"] = adj["十年国债"] - asset_rets["十年国债"].mean() + BOND_FWD_RETURN / 252
    sens = pd.DataFrame({s: simulate(adj, weights[s])[0] for s in SCHEMES}).iloc[1:]
    print(f"\n── 敏感性：十年国债年化收益压到 {BOND_FWD_RETURN:.0%}（超额为 0），其余资产不变 " + "─" * 5)
    for s in SCHEMES:
        p = perf(sens[s])
        print(f"  {s}: 年化 {p['年化']:+.2%}，夏普 {p['夏普(rf2%)']:.3f}，最大回撤 {p['最大回撤']:.1%}")
    print_diff("逆波动", "等权", sens)
    print_diff("风险平价", "等权", sens)

    # ── 2. 与轮动混合 ──
    rot = pd.read_csv(ROTATION_FILE, index_col=0, parse_dates=True)[ROTATION_COL]
    common = base.index.intersection(rot.index)
    print(f"\n轮动序列（{ROTATION_COL}）与底仓的共同区间 {common[0].date()} ~ {common[-1].date()}，{len(common)} 日")
    cmp = base.loc[common].copy()
    cmp["轮动"] = rot.loc[common]
    print("  日收益相关系数（与轮动）：" + " ".join(f"{s}={cmp[s].corr(cmp['轮动']):.3f}" for s in SCHEMES)
          + " | 单一资产：" + " ".join(f"{k}={asset_rets.loc[common, k].corr(cmp['轮动']):.3f}" for k in asset_rets))

    sat = 1 - BASE_WEIGHT
    mixes = {f"{s}{BASE_WEIGHT:.0%}+轮动{sat:.0%}": mix(cmp[s], cmp["轮动"], sat, rebal_all) for s in SCHEMES}
    allr = pd.concat([cmp, pd.DataFrame(mixes)], axis=1).dropna()
    msplit = allr.index[int(len(allr) * IS_RATIO)]
    for name, m in {"全样本": slice(None), "IS(前80%)": allr.index < msplit, "OOS(后20%)": allr.index >= msplit}.items():
        print_perf(f"混合 · {name}", allr.loc[m])

    print(f"\n── 混合的夏普差 95% 区间（{BLOCK} 日块 bootstrap，{N_BOOT} 次，全样本）" + "─" * 5)
    for s, mname in zip(SCHEMES, mixes):
        print_diff(mname, "轮动", allr)
        print_diff(mname, s, allr)

    print("\n── 分年度收益（混合） " + "─" * 25)
    y2 = allr[["轮动"] + SCHEMES + list(mixes)].groupby(lambda d: d.year).apply(lambda x: (1 + x).prod() - 1)
    print(y2.map("{:+.1%}".format).to_string())

    print("\n── 卫星仓占比描述表（不用于挑选最优，预设结论以 30% 为准） " + "─" * 5)
    rows = []
    for s in SCHEMES:
        for sw in SATELLITE_GRID:
            r = mix(cmp[s], cmp["轮动"], sw, rebal_all).reindex(allr.index)
            p = perf(r)
            rows.append({"底仓": s, "轮动占比": f"{sw:.0%}", "年化": f"{p['年化']:+.2%}",
                         "波动": f"{r.std() * np.sqrt(252):.2%}", "夏普(rf2%)": f"{p['夏普(rf2%)']:.3f}",
                         "最大回撤": f"{p['最大回撤']:.1%}"})
    print(pd.DataFrame(rows).to_string(index=False))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    allr.to_csv(RESULTS_DIR / "daily_returns.csv")
    for s in SCHEMES:
        weights[s].to_csv(RESULTS_DIR / f"weights_{s}.csv")
    yearly.to_csv(RESULTS_DIR / "yearly.csv")
    print(f"\n结果已保存：{RESULTS_DIR}")


if __name__ == "__main__":
    main()
