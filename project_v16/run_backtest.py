#!/usr/bin/env python3
"""
V16 回测入口
"""

import sys
import os
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from config import BACKTEST_START, BACKTEST_END, RESULTS_DIR, ETF_POOL, BOND_ETF, MARKET_ETF, ALL_ETFS, STRATEGY_PARAMS as P
from data_fetcher import fetch_all_data, build_price_matrix, get_weekly_data
from strategy import run_backtest, get_available
from performance import calculate_metrics, calc_turnover, plot_nav_curve, plot_annual_returns


def main():
    print("\n" + "=" * 70)
    print("  V16: 行业ETF多因子轮动 + Bugfix版")
    print("=" * 70)
    print(f"  池子: {len(ETF_POOL)} 个行业ETF + 国债")
    print(f"  回测: {BACKTEST_START} ~ {BACKTEST_END}")
    print("=" * 70)

    # 数据
    print("\n[1/4] 获取数据...")
    all_data = fetch_all_data(force_refresh=False)
    prices = build_price_matrix(all_data, BACKTEST_START, BACKTEST_END)
    market = prices[MARKET_ETF] if MARKET_ETF in prices.columns else None
    print(f"  矩阵: {prices.shape[0]} 周 x {prices.shape[1]} ETF")

    if market is None:
        print("  [ERROR] 无法获取沪深300数据")
        return

    # 动态池
    print(f"\n  动态池:")
    for y in ["2017-07", "2019-01", "2020-07", "2021-07", "2023-01"]:
        n = len(get_available(pd.Timestamp(y + "-01")))
        print(f"    {y}: {n}个")

    # 回测
    print("\n[2/4] 回测...")
    nav, trades, bear_w = run_backtest(prices, market)
    m = calculate_metrics(nav)
    t = calc_turnover(trades, m["years"])

    # 2019子区间
    nav_2019 = nav[nav.index >= "2019-01-01"]
    nav_2019 = nav_2019 / nav_2019.iloc[0]
    m_2019 = calculate_metrics(nav_2019)

    # 绩效
    print(f"\n[3/4] 绩效...")
    print(f"\n  {'═' * 54}")
    print(f"  {'指标':<12}{'2017-2026':>14}{'2019-2026':>14}")
    print(f"  {'─' * 54}")
    print(f"  {'年化收益':<12}{m['annual_return']:>13.2f}%{m_2019['annual_return']:>13.2f}%")
    print(f"  {'最大回撤':<12}{m['max_drawdown']:>13.2f}%{m_2019['max_drawdown']:>13.2f}%")
    print(f"  {'夏普比率':<12}{m['sharpe_ratio']:>14.3f}{m_2019['sharpe_ratio']:>14.3f}")
    print(f"  {'Calmar':<12}{m['calmar_ratio']:>14.3f}{m_2019['calmar_ratio']:>14.3f}")
    print(f"  {'年化波动':<12}{m['annual_volatility']:>13.2f}%{m_2019['annual_volatility']:>13.2f}%")
    print(f"  {'胜率':<12}{m['win_rate']:>13.1f}%{m_2019['win_rate']:>13.1f}%")
    print(f"  {'═' * 54}")
    print(f"  熊市: {bear_w}/{len(nav)}周 ({bear_w/len(nav)*100:.0f}%)")
    print(f"  交易: 年均{t.get('annual_trades',0):.0f}笔, 持有{t.get('avg_hold_weeks',0)}周")
    print(f"  卖出: {t.get('sell_reasons', {})}")
    print(f"  {'═' * 54}")

    # 年度（包含首个不完整年度）
    annual_ret = nav.groupby(nav.index.year).apply(lambda x: x.iloc[-1] / x.iloc[0] - 1) * 100
    print(f"\n  年度:")
    for y, r in annual_ret.items():
        print(f"    {int(y)}: {r:+6.1f}% ({len(get_available(pd.Timestamp(str(int(y)) + '-12-31')))}个ETF)")

    # Top选中
    trade_df = pd.DataFrame(trades)
    if not trade_df.empty:
        buys = trade_df[trade_df["action"] == "BUY"]["symbol"].value_counts()
        print(f"\n  Top 10选中:")
        for sym, cnt in buys.head(10).items():
            print(f"    {ALL_ETFS.get(sym, sym):12s}: {cnt}次")

    # 保存
    print("\n[4/4] 保存...")
    benchmarks = {}
    for sym, name in [("sh510300", "CSI300"), ("sh513100", "NASDAQ"), ("sh518880", "Gold")]:
        df = get_weekly_data(sym, False)
        if not df.empty:
            b = df.set_index("date")["close"]
            b = b[(b.index >= nav.index[0]) & (b.index <= nav.index[-1])]
            if len(b) > 10:
                benchmarks[name] = b / b.iloc[0]

    plot_nav_curve(nav, benchmarks, os.path.join(RESULTS_DIR, "nav_curve.png"), m)
    plot_annual_returns(nav, os.path.join(RESULTS_DIR, "annual_returns.png"))

    result = {
        "strategy": "V16: 行业ETF多因子轮动 + Bugfix版（修复窗口/成本/同周买回等问题）",
        "pool": {sym: name for sym, (name, _) in ETF_POOL.items()},
        "params": P,
        "metrics_full": m,
        "metrics_2019": m_2019,
        "turnover": t,
        "bear_pct": round(bear_w / len(nav) * 100, 1),
        "benchmarks": {n: calculate_metrics(b) for n, b in benchmarks.items()},
    }
    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    nav.to_frame("nav").to_csv(os.path.join(RESULTS_DIR, "nav.csv"))
    if trades:
        pd.DataFrame(trades).to_csv(os.path.join(RESULTS_DIR, "trades.csv"), index=False)

    print(f"  -> {RESULTS_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
