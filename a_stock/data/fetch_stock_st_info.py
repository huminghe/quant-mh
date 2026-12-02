"""
个股上市日期 + 历史名称变更记录拉取（用于 PIT 安全的 ST / 次新股过滤）

用于 roadmap 第 4 步中证1000 因子有界检验（backtest/factor_zz1000_bounded_test.py）。

- stock_basic.parquet：全部状态（上市 L / 退市 D / 暂停 P）个股的 list_date、delist_date
- stock_namechange.parquet：指定指数历史成分股的名称变更区间（name/start_date/end_date），
  某日期落在 [start_date, end_date] 内且 name 含 "ST" 即视为当日 ST

用法：
  cd a_stock/data
  python fetch_stock_st_info.py                 # 默认中证1000 历史成分股
  python fetch_stock_st_info.py --index hs500
"""

import time
import argparse

import pandas as pd

from fetch_data import init_pro
from fetch_cb_stk_namechange import fetch_one, DELAY
from fetch_index_members import INDEX_REGISTRY, DATA_DIR, get_all_member_codes

BASIC_PATH = DATA_DIR / "stock_basic.parquet"
NAMECHANGE_PATH = DATA_DIR / "stock_namechange.parquet"


def fetch_stock_basic(pro) -> pd.DataFrame:
    frames = [
        pro.stock_basic(list_status=s, fields="ts_code,name,list_date,delist_date,list_status")
        for s in ["L", "D", "P"]
    ]
    df = pd.concat(frames, ignore_index=True)
    for c in ["list_date", "delist_date"]:
        df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


def main():
    parser = argparse.ArgumentParser(description="上市日期 + 名称变更记录下载")
    parser.add_argument("--index", choices=list(INDEX_REGISTRY), default="zz1000")
    args = parser.parse_args()

    pro = init_pro()

    basic = fetch_stock_basic(pro)
    basic.to_parquet(BASIC_PATH, index=False)
    print(f"stock_basic 已保存 {len(basic)} 条 -> {BASIC_PATH}")

    codes = get_all_member_codes(INDEX_REGISTRY[args.index]["members_file"])
    print(f"待拉取名称变更的个股数：{len(codes)}")
    chunks = []
    for i, code in enumerate(codes, 1):
        df = fetch_one(pro, code)
        if not df.empty:
            chunks.append(df)
        if i % 200 == 0:
            print(f"  进度 {i}/{len(codes)}")
        time.sleep(DELAY)

    merged = pd.concat(chunks, ignore_index=True).drop_duplicates()
    for c in ["start_date", "end_date", "ann_date"]:
        merged[c] = pd.to_datetime(merged[c], errors="coerce")
    merged.to_parquet(NAMECHANGE_PATH, index=False)
    print(f"名称变更已保存 {len(merged)} 条 -> {NAMECHANGE_PATH}")
    print(f"覆盖个股数：{merged['ts_code'].nunique()} / {len(codes)}")


if __name__ == "__main__":
    main()
