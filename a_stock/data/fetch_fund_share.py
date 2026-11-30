"""
ETF 份额（fund_share）全历史拉取并落本地缓存

背景：此前各回测脚本每次运行都现拉 fund_share，且不分段——接口单次调用有
条数上限（2026-11 实测 3000 条，更早约 2000 条），长区间会静默截断到最近
的 N 条，导致 flow 信号实际只从 2018 年中起生效，且每次重跑起点后移、
结果不可复现。

本脚本按日期分段拉取（每段 4 年，约 970 个交易日，低于上限），固定
end_date，落盘为长表 fund_share.parquet（trade_date, ts_code, fd_share）。
回测脚本一律通过 load_share_matrix() 读缓存，不再联网。

用法：venv/bin/python a_stock/data/fetch_fund_share.py [end_date(YYYYMMDD)]
"""

import sys
import time
import pathlib

import pandas as pd

from fetch_data import init_pro

DATA_DIR = pathlib.Path(__file__).parent
OUT_PATH = DATA_DIR / "fund_share.parquet"
CANDIDATES_PATH = DATA_DIR / "etf_all_candidates.parquet"
START_DATE = "20150101"
SEGMENT_YEARS = 4
ROW_LIMIT_WARN = 2000  # 单段行数达到该值说明可能触发了截断，需要缩短分段


def fetch_share_single(pro, ts_code: str, start_date: str, end_date: str) -> pd.DataFrame:
    """分段拉取单只 ETF 的份额历史，返回 [trade_date, ts_code, fd_share]"""
    chunks = []
    cur = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)
    while cur <= end_ts:
        chunk_end = min(cur + pd.DateOffset(years=SEGMENT_YEARS) - pd.Timedelta(days=1), end_ts)
        for attempt in range(3):
            try:
                part = pro.fund_share(ts_code=ts_code, start_date=cur.strftime("%Y%m%d"),
                                      end_date=chunk_end.strftime("%Y%m%d"))
                break
            except Exception as e:
                print(f"  {ts_code} {cur.date()} 第{attempt + 1}次失败: {e}")
                time.sleep(3 * (attempt + 1))
        else:
            raise RuntimeError(f"{ts_code} {cur.date()}~{chunk_end.date()} 三次重试失败")
        if part is not None and not part.empty:
            if len(part) >= ROW_LIMIT_WARN:
                raise RuntimeError(f"{ts_code} 单段返回 {len(part)} 条，疑似截断，请缩短 SEGMENT_YEARS")
            chunks.append(part[["trade_date", "ts_code", "fd_share"]])
        cur = chunk_end + pd.Timedelta(days=1)
        time.sleep(0.15)
    if not chunks:
        return pd.DataFrame(columns=["trade_date", "ts_code", "fd_share"])
    df = pd.concat(chunks, ignore_index=True).drop_duplicates(["trade_date", "ts_code"])
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df["fd_share"] = df["fd_share"].astype(float)
    return df.sort_values("trade_date").reset_index(drop=True)


def load_share_matrix() -> pd.DataFrame:
    """读取本地份额缓存，返回 index=trade_date、columns=ts_code 的宽表"""
    if not OUT_PATH.exists():
        raise FileNotFoundError(f"{OUT_PATH} 不存在，请先运行 fetch_fund_share.py")
    df = pd.read_parquet(OUT_PATH)
    return df.pivot(index="trade_date", columns="ts_code", values="fd_share").sort_index()


def main():
    end_date = sys.argv[1] if len(sys.argv) > 1 else pd.Timestamp.today().strftime("%Y%m%d")
    codes = pd.read_parquet(CANDIDATES_PATH)["ts_code"].tolist()
    pro = init_pro()
    print(f"拉取 {len(codes)} 只 ETF 份额，区间 {START_DATE} ~ {end_date}")
    frames = []
    for i, code in enumerate(codes, 1):
        frames.append(fetch_share_single(pro, code, START_DATE, end_date))
        if i % 50 == 0:
            print(f"  进度 {i}/{len(codes)}")
    out = pd.concat(frames, ignore_index=True)
    out.to_parquet(OUT_PATH, index=False)
    print(f"完成，共 {len(out)} 行、{out['ts_code'].nunique()} 只，"
          f"{out['trade_date'].min().date()} ~ {out['trade_date'].max().date()}，已保存 {OUT_PATH}")


if __name__ == "__main__":
    main()
