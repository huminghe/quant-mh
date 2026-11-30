"""
ETF 轮动回测地基修复后的统一口径重跑（roadmap 第 1 步，2026-11-30）

回答："PIT 池上的基线、flow、行业 cap=1 到底有没有可证明的增量"。

候选规格（跑之前写死，共 3 个，n_trials 累计 +2：flow、cap=1 各 1 个）：
  A 基线      ：风险调整动量（25 日 OLS 斜率×R²÷21 日波动率），月初调仓，Top3 等权，
                无正动量持现金
  B 基线+flow ：A 的得分在调仓日乘 (0.5 + boost)，boost 定义见 etf_rotation_pit_flow.py
  C 基线+cap=1：A 加行业分散约束（同一申万主导行业最多 1 只，etf_rotation.run_backtest
                的 use_industry_cap 贪心机制，候选取 Top9）

统一口径：
  - 同一份本地数据、同一个引擎（etf_rotation.run_backtest，已修缺价按 0 计价的伪影）
  - 候选池逐月 point-in-time（上月末滚动 126 日成交额达标名单）
  - 成本：佣金万1 + 滑点每边万2
  - 夏普用无风险利率 2%（trading-standards），另列 rf=0 便于与历史数字对照
  - IS/OOS：全样本回测一次，日收益按 80/20 切分
  - 夏普差 95% 区间：21 日循环块 bootstrap，成对重采样

决策规则（roadmap 预先写死）：flow 和 cap=1 的夏普差区间若都跨 0，线上退回纯基线；
基线对 PIT 池等权基准的 alpha 若不显著，本线降级为"多资产动量 beta"。
"""

import sys
import pathlib
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as st

warnings.filterwarnings("ignore")

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "data"))
from fetch_data import load_close_matrix  # noqa: E402
from fetch_fund_share import load_share_matrix  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from etf_rotation import (  # noqa: E402
    calc_all_scores, get_rebalance_dates, run_backtest, MOMENTUM_WINDOW,
)
from etf_rotation_pit_flow import (  # noqa: E402
    load_pit_universe, mask_scores_by_pit_universe, build_flow_boost,
)

DATA_DIR = pathlib.Path(__file__).parent.parent / "data"
RESULTS_DIR = pathlib.Path(__file__).parent / "results"
CANDIDATES_FILE = DATA_DIR / "etf_all_candidates.parquet"
EXPOSURE_FILES = [DATA_DIR / "etf_sw_exposure_01yi.parquet", DATA_DIR / "etf_sw_exposure.parquet"]

START_DATE = "2016-01-01"
IS_RATIO = 0.8
RF = 0.02
BLOCK = 21
N_BOOT = 5000
SEED = 0
# 累计试验数口径：审计按 60 计 PIT 基线（见 research_etf_rotation.md 审计订正第 5 条），
# 本轮新增 2 个；148/300 为历史"按网格总次数"及更保守口径，同样 +2。
N_TRIALS_GRID = [62, 150, 302]


# ── 指标 ──────────────────────────────────────────────────

def sharpe(r: pd.Series, rf: float = RF) -> float:
    ex = r - rf / 252
    return ex.mean() / r.std() * np.sqrt(252) if r.std() > 0 else 0.0


def perf(r: pd.Series) -> dict:
    nav = (1 + r).cumprod()
    years = len(r) / 252
    monthly = (1 + r).resample("ME").prod() - 1
    wins, losses = monthly[monthly > 0], monthly[monthly < 0]
    return {
        "年化": nav.iloc[-1] ** (1 / years) - 1,
        "夏普(rf2%)": sharpe(r),
        "夏普(rf0)": sharpe(r, 0.0),
        "最大回撤": (nav / nav.cummax() - 1).min(),
        "月胜率": (monthly > 0).mean(),
        "月盈亏比": wins.mean() / abs(losses.mean()) if len(losses) and len(wins) else np.nan,
    }


def block_bootstrap_sharpe_diff(a: pd.Series, b: pd.Series) -> dict:
    """成对循环块 bootstrap：夏普(a) - 夏普(b) 的标准误与 95% 区间"""
    rng = np.random.default_rng(SEED)
    x, y = a.values, b.values
    n = len(x)
    n_blocks = int(np.ceil(n / BLOCK))
    offsets = np.arange(BLOCK)
    diffs = np.empty(N_BOOT)
    for i in range(N_BOOT):
        starts = rng.integers(0, n, size=n_blocks)
        idx = ((starts[:, None] + offsets[None, :]) % n).ravel()[:n]
        xs, ys = x[idx], y[idx]
        diffs[i] = ((xs.mean() - RF / 252) / xs.std() - (ys.mean() - RF / 252) / ys.std()) * np.sqrt(252)
    return {
        "夏普差": sharpe(a) - sharpe(b),
        "标准误": diffs.std(),
        "CI下": np.percentile(diffs, 2.5),
        "CI上": np.percentile(diffs, 97.5),
        "P(差<=0)": (diffs <= 0).mean(),
    }


def deflated_sharpe(r: pd.Series, n_trials: int) -> tuple:
    """DSR（Bailey & López de Prado 2014），试验间夏普方差用本序列夏普估计量的方差近似"""
    T = len(r)
    s = r.mean() / r.std()
    g3, g4 = st.skew(r), st.kurtosis(r, fisher=False)
    sd_sr = np.sqrt((1 - g3 * s + (g4 - 1) / 4 * s ** 2) / (T - 1))
    em = 0.5772156649
    sr0 = sd_sr * ((1 - em) * st.norm.ppf(1 - 1 / n_trials) + em * st.norm.ppf(1 - 1 / (n_trials * np.e)))
    return sr0 * np.sqrt(252), st.norm.cdf((s - sr0) / sd_sr)


def alpha_vs_benchmark(r: pd.Series, bench: pd.Series) -> dict:
    """对基准做 OLS，Newey-West（21 阶）标准误"""
    X = sm.add_constant(bench.values)
    m = sm.OLS(r.values, X).fit(cov_type="HAC", cov_kwds={"maxlags": BLOCK})
    return {"alpha年化": m.params[0] * 252, "alpha_t(NW)": m.tvalues[0], "beta": m.params[1]}


# ── 数据与配置 ────────────────────────────────────────────

def load_industry_map() -> dict:
    industry_map = {}
    for f in reversed(EXPOSURE_FILES):  # 后读的覆盖先读的：01yi 口径优先
        df = pd.read_parquet(f).dropna(subset=["dominant_industry"])
        industry_map.update(df.set_index("ts_code")["dominant_industry"].to_dict())
    return industry_map


def pit_equal_weight_returns(close: pd.DataFrame, pit_universe: pd.Series) -> pd.Series:
    """PIT 池等权基准：每日对当月可用名单（上月末确定）内有收益的标的取等权平均"""
    rets = close.ffill().pct_change()
    member = mask_scores_by_pit_universe(pd.DataFrame(1.0, index=close.index, columns=close.columns), pit_universe)
    return (rets * member).mean(axis=1).fillna(0.0)


def main():
    codes = pd.read_parquet(CANDIDATES_FILE)["ts_code"].tolist()
    close_full = load_close_matrix(codes)
    valid_codes = [c for c in close_full.columns if close_full[c].notna().sum() >= MOMENTUM_WINDOW + 20]
    close_full = close_full[valid_codes]
    print(f"标的 {len(valid_codes)} 只，价格区间 {close_full.index[0].date()} ~ {close_full.index[-1].date()}")

    print("计算动量得分...")
    scores_full = calc_all_scores(close_full, MOMENTUM_WINDOW, risk_adj=True)
    close = close_full[close_full.index >= START_DATE]
    scores = scores_full.reindex(close.index)

    pit_universe = load_pit_universe()
    scores_pit = mask_scores_by_pit_universe(scores, pit_universe)
    rebal_dates = get_rebalance_dates(close.index)

    boost = build_flow_boost(load_share_matrix(), rebal_dates, pit_universe)
    print(f"flow 覆盖调仓日 {boost.index.min().date()} ~ {boost.index.max().date()}，"
          f"共 {len(boost)}/{len(rebal_dates)} 个")
    scores_flow = scores_pit.copy()
    for d in boost.index:
        b = boost.loc[d].reindex(scores_flow.columns)
        scores_flow.loc[d] = scores_flow.loc[d] * (0.5 + b).fillna(1.0)

    industry_map = load_industry_map()
    print(f"行业映射覆盖 {sum(c in industry_map for c in valid_codes)}/{len(valid_codes)} 只（无标签标的不受 cap 限制）")

    navs = {
        "A 基线": run_backtest(close, scores_pit, rebal_dates),
        "B 基线+flow": run_backtest(close, scores_flow, rebal_dates),
        "C 基线+cap=1": run_backtest(close, scores_pit, rebal_dates, use_industry_cap=True,
                                    industry_map=industry_map, max_per_industry=1),
    }
    rets = pd.DataFrame({k: v.pct_change() for k, v in navs.items()}).dropna()
    rets["PIT池等权"] = pit_equal_weight_returns(close, pit_universe).reindex(rets.index)

    split = rets.index[int(len(rets) * IS_RATIO)]
    segments = {"全样本": rets, "IS(前80%)": rets[rets.index < split], "OOS(后20%)": rets[rets.index >= split]}
    print(f"\n回测区间 {rets.index[0].date()} ~ {rets.index[-1].date()}，IS/OOS 切分点 {split.date()}")

    pd.set_option("display.width", 200)
    fmt = {"年化": "{:+.2%}", "夏普(rf2%)": "{:.3f}", "夏普(rf0)": "{:.3f}", "最大回撤": "{:.1%}",
           "月胜率": "{:.1%}", "月盈亏比": "{:.2f}"}
    for seg, df in segments.items():
        table = pd.DataFrame({c: perf(df[c]) for c in df.columns}).T
        print(f"\n── {seg}（{len(df)} 个交易日）" + "─" * 30)
        print(table.apply(lambda col: col.map(fmt[col.name].format)).to_string())
    is_s, oos_s = segments["IS(前80%)"], segments["OOS(后20%)"]
    for c in navs:
        ratio = sharpe(oos_s[c]) / sharpe(is_s[c]) if sharpe(is_s[c]) != 0 else np.nan
        flag = "  ← 可能过拟合" if ratio < 0.5 else ""
        print(f"  {c} OOS/IS 夏普比 = {ratio:.2f}{flag}")

    print("\n── 伪影检查：|日收益|>15% 的天数 " + "─" * 20)
    for c in navs:
        print(f"  {c}: {(rets[c].abs() > 0.15).sum()} 天，最大单日 {rets[c].max():+.2%}，最小单日 {rets[c].min():+.2%}")

    print(f"\n── 夏普差 95% 区间（{BLOCK} 日块 bootstrap，{N_BOOT} 次，全样本）" + "─" * 10)
    pairs = [("B 基线+flow", "A 基线"), ("C 基线+cap=1", "A 基线"),
             ("A 基线", "PIT池等权"), ("B 基线+flow", "PIT池等权"), ("C 基线+cap=1", "PIT池等权")]
    for a, b in pairs:
        r = block_bootstrap_sharpe_diff(rets[a], rets[b])
        verdict = "跨 0，不显著" if r["CI下"] <= 0 <= r["CI上"] else "不跨 0"
        print(f"  {a} − {b}: Δ={r['夏普差']:+.3f}，SE={r['标准误']:.3f}，"
              f"95%CI=[{r['CI下']:+.3f}, {r['CI上']:+.3f}]，P(Δ≤0)={r['P(差<=0)']:.2f} → {verdict}")

    print("\n── 对 PIT 池等权基准的 alpha（OLS，Newey-West 21 阶）" + "─" * 10)
    for seg, df in segments.items():
        for c in navs:
            a = alpha_vs_benchmark(df[c], df["PIT池等权"])
            print(f"  [{seg}] {c}: alpha={a['alpha年化']:+.2%}/年，t={a['alpha_t(NW)']:+.2f}，beta={a['beta']:.2f}")

    print("\n── DSR（累计 n_trials 口径，p≥0.95 才算显著）" + "─" * 10)
    for c in navs:
        parts = []
        for n in N_TRIALS_GRID:
            sr0, p = deflated_sharpe(rets[c], n)
            parts.append(f"N={n}: SR0={sr0:.2f}, p={p:.3f}")
        print(f"  {c}（夏普rf0={sharpe(rets[c], 0.0):.3f}）  " + " ; ".join(parts))

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "v45_foundation_rerun_returns.csv"
    rets.to_csv(out)
    print(f"\n日收益序列已保存：{out}")


if __name__ == "__main__":
    main()
