"""
数据获取 - westock-data CLI获取ETF周线 + 本地缓存
"""

import os
import subprocess
import pandas as pd

from config import DATA_DIR, WESTOCK_DATA_CMD, ALL_ETFS, ETF_POOL, BOND_ETF, MARKET_ETF


def parse_markdown_table(md_text: str) -> pd.DataFrame:
    """解析westock-data返回的Markdown表格"""
    lines = md_text.strip().split("\n")
    data_lines = [l for l in lines if l.strip() and not all(c in "|- " for c in l.strip())]
    if len(data_lines) < 2:
        return pd.DataFrame()
    header = [col.strip() for col in data_lines[0].split("|") if col.strip()]
    rows = []
    for line in data_lines[1:]:
        cols = [col.strip() for col in line.split("|") if col.strip()]
        if len(cols) == len(header):
            rows.append(cols)
    return pd.DataFrame(rows, columns=header)


def fetch_kline(symbol: str, period: str = "week", limit: int = 600) -> pd.DataFrame:
    """调用westock-data获取K线"""
    cmd = [WESTOCK_DATA_CMD, "kline", symbol, "--period", period, "--limit", str(limit)]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if result.returncode != 0:
            return pd.DataFrame()
        df = parse_markdown_table(result.stdout)
        if df.empty:
            return pd.DataFrame()
        df = df.rename(columns={"last": "close"})
        df["date"] = pd.to_datetime(df["date"])
        for col in ["open", "close", "high", "low"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        if "volume" in df.columns:
            df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
        if "amount" in df.columns:
            df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
        df = df.sort_values("date").reset_index(drop=True)
        keep = [c for c in ["date", "open", "close", "high", "low", "volume", "amount"] if c in df.columns]
        return df[keep]
    except Exception:
        return pd.DataFrame()


def get_weekly_data(symbol: str, force_refresh: bool = False) -> pd.DataFrame:
    """获取周线数据（优先缓存）"""
    cache_file = os.path.join(DATA_DIR, f"{symbol}_week.csv")
    if not force_refresh and os.path.exists(cache_file):
        return pd.read_csv(cache_file, parse_dates=["date"])
    df = fetch_kline(symbol, "week", 600)
    if not df.empty:
        df.to_csv(cache_file, index=False)
    elif os.path.exists(cache_file):
        return pd.read_csv(cache_file, parse_dates=["date"])
    return df


def fetch_all_data(force_refresh: bool = False) -> dict:
    """获取所有ETF周线数据"""
    all_data = {}
    symbols = list(ETF_POOL.keys()) + [BOND_ETF, MARKET_ETF]
    for symbol in symbols:
        df = get_weekly_data(symbol, force_refresh)
        if not df.empty:
            all_data[symbol] = df
    return all_data


def build_price_matrix(all_data: dict, start_date=None, end_date=None, ffill_limit: int = None) -> pd.DataFrame:
    """构建周频价格矩阵。

    V16说明：ffill_limit 回退为 None（无限制前向填充），与V15一致。
    原V16设为1导致大量数据变NaN，因子选股严重退化。
    ETF周线数据本身很少缺失（只有上市前无数据），ffill只在填补ETF池
    中晚上市品种在早期的空值，不会造成"停牌被当作不变"的问题。
    """
    price_dfs = [df.set_index("date")["close"].rename(sym) for sym, df in all_data.items()]
    if not price_dfs:
        return pd.DataFrame()
    prices = pd.concat(price_dfs, axis=1).sort_index()
    if start_date:
        prices = prices[prices.index >= pd.Timestamp(start_date)]
    if end_date:
        prices = prices[prices.index <= pd.Timestamp(end_date)]
    if ffill_limit is not None:
        prices = prices.ffill(limit=ffill_limit)
    else:
        prices = prices.ffill()
    return prices
