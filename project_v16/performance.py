"""
绩效评估 - 指标计算 + 图表
"""

import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def calculate_metrics(nav: pd.Series, risk_free: float = 0.025) -> dict:
    """计算绩效指标。"""
    nav = nav.dropna()
    if len(nav) < 2:
        return {
            "total_return": 0, "annual_return": 0, "annual_volatility": 0,
            "sharpe_ratio": 0, "max_drawdown": 0, "max_dd_start": None,
            "max_dd_end": None, "calmar_ratio": 0, "win_rate": 0,
            "total_weeks": 0, "years": 0,
        }
    returns = nav.pct_change().dropna()
    total_ret = nav.iloc[-1] / nav.iloc[0] - 1
    years = max((nav.index[-1] - nav.index[0]).days / 365.25, 1 / 52)
    annual_ret = (1 + total_ret) ** (1 / years) - 1
    annual_vol = returns.std() * np.sqrt(52) if len(returns) > 1 else 0
    sharpe = (annual_ret - risk_free) / annual_vol if annual_vol > 0 else 0
    cummax = nav.cummax()
    dd = (nav - cummax) / cummax
    max_dd = dd.min()
    calmar = annual_ret / abs(max_dd) if max_dd != 0 else 0
    win_rate = (returns > 0).sum() / len(returns) if len(returns) else 0
    return {
        "total_return": round(total_ret * 100, 2),
        "annual_return": round(annual_ret * 100, 2),
        "annual_volatility": round(annual_vol * 100, 2),
        "sharpe_ratio": round(sharpe, 3),
        "max_drawdown": round(max_dd * 100, 2),
        "max_dd_start": nav[:dd.idxmin()].idxmax().strftime("%Y-%m-%d"),
        "max_dd_end": dd.idxmin().strftime("%Y-%m-%d"),
        "calmar_ratio": round(calmar, 3),
        "win_rate": round(win_rate * 100, 2),
        "total_weeks": len(returns),
        "years": round(years, 2),
    }


def calc_turnover(trades: list, years: float) -> dict:
    """换手率。

    V16 中 COST 记录的 weight 字段就是单边换手率；优先使用它统计真实换手。
    """
    df = pd.DataFrame(trades)
    if df.empty or years <= 0:
        return {}
    sells = df[df["action"] == "SELL"]
    costs = df[df["action"] == "COST"]
    if len(costs) > 0:
        total_turnover = costs["weight"].sum()
    else:
        total_turnover = sells["weight"].sum()
    real_trades = df[df["action"].isin(["BUY", "SELL", "REBALANCE"])]
    return {
        "total_trades": len(real_trades),
        "annual_trades": round(len(real_trades) / years, 1),
        "annual_turnover_pct": round(total_turnover / years * 100, 0),
        "total_turnover_pct": round(total_turnover * 100, 1),
        "avg_hold_weeks": round(sells["hold_weeks"].mean(), 1) if len(sells) > 0 else 0,
        "sell_reasons": sells["reason"].value_counts().to_dict() if len(sells) > 0 else {},
    }


def plot_nav_curve(nav, benchmarks, save_path, metrics=None):
    """净值曲线+回撤"""
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), gridspec_kw={'height_ratios': [3, 1]})
    ax1 = axes[0]
    label = 'V16 Strategy'
    if metrics:
        label += f' (Annual: {metrics["annual_return"]:.1f}%, MaxDD: {metrics["max_drawdown"]:.1f}%, Sharpe: {metrics["sharpe_ratio"]:.2f})'
    ax1.plot(nav.index, nav.values, 'b-', linewidth=1.8, label=label)
    colors = ['gray', 'orange', 'goldenrod', 'green']
    for i, (name, bench) in enumerate(benchmarks.items()):
        bm = calculate_metrics(bench)
        ax1.plot(bench.index, bench.values, color=colors[i % len(colors)],
                 linewidth=1, alpha=0.7,
                 label=f'{name} (Annual: {bm["annual_return"]:.1f}%, MaxDD: {bm["max_drawdown"]:.1f}%)')
    ax1.set_title('V16: Industry ETF Multi-Factor Rotation + Market State Switch', fontsize=13)
    ax1.set_ylabel('NAV')
    ax1.legend(loc='upper left', fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax1.xaxis.set_major_locator(mdates.YearLocator())

    ax2 = axes[1]
    cummax = nav.cummax()
    drawdown = (nav - cummax) / cummax * 100
    ax2.fill_between(drawdown.index, drawdown.values, 0, color='red', alpha=0.3)
    ax2.plot(drawdown.index, drawdown.values, 'r-', linewidth=0.8)
    ax2.set_ylabel('Drawdown (%)')
    ax2.grid(True, alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_annual_returns(nav, save_path):
    """年度收益柱状图（包含首个不完整年度）。"""
    annual_ret = nav.groupby(nav.index.year).apply(lambda x: x.iloc[-1] / x.iloc[0] - 1) * 100
    fig, ax = plt.subplots(figsize=(10, 5))
    years = [int(d) for d in annual_ret.index]
    colors = ['green' if r > 0 else 'red' for r in annual_ret.values]
    ax.bar(years, annual_ret.values, color=colors, alpha=0.7)
    ax.axhline(y=0, color='black', linewidth=0.5)
    ax.set_title('Annual Returns (%)', fontsize=12)
    ax.set_ylabel('Return (%)')
    ax.grid(True, alpha=0.3, axis='y')
    for year, ret in zip(years, annual_ret.values):
        ax.text(year, ret + (1 if ret > 0 else -1), f'{ret:.0f}%',
                ha='center', va='bottom' if ret > 0 else 'top', fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
