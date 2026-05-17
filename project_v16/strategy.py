"""
V16策略核心 - 极简行业轮动

逻辑：
1. 每周从22个行业ETF中用4因子选Top 2
2. 不在Top 2的卖，新进Top 2的买
3. 沪深300 < 40周均线时仓位降至70%
4. 扣除交易成本（万8/单边）

无追踪止损，无MA4独立退出；退出只由Top2轮动或无有效信号决定。
factor_lookback=20是rr切片上限，实际因子窗口受entry_ma_period约束约为10周。
"""

import numpy as np
import pandas as pd

from config import STRATEGY_PARAMS as P, ETF_POOL, BOND_ETF, MIN_LISTING_WEEKS


# ==============================================================================
# 动态入池
# ==============================================================================

def get_available(dt):
    """返回dt时已上市满 MIN_LISTING_WEEKS 的ETF。

    注意：这里仍基于 config.py 中的上市月份，存在最多约1个月误差；
    V16只修主要执行/回测bug，不重构ETF池。
    """
    avail = []
    for sym, (name, listing) in ETF_POOL.items():
        ld = pd.Timestamp(listing + "-01")
        if dt >= ld + pd.DateOffset(weeks=MIN_LISTING_WEEKS):
            avail.append(sym)
    return avail


# ==============================================================================
# 多因子选股（4因子等权）
# ==============================================================================

def compute_scores(prices: pd.DataFrame, idx: int, available: list) -> dict:
    """
    4因子等权选股（沿用V15窗口逻辑）。
    注意：factor_lookback=20只是收益率切片上限，实际窗口受 entry_ma_period 约束。
    """
    lookback = P["factor_lookback"]
    ma_period = P["entry_ma_period"]
    mom_weeks = P["entry_mom_weeks"]
    if idx < max(lookback, ma_period, mom_weeks):
        return {}

    scores = {}
    for sym in available:
        if sym == BOND_ETF or sym not in prices.columns:
            continue
        ps = prices[sym].iloc[max(0, idx - ma_period):idx + 1]
        if ps.notna().sum() < ma_period:
            continue
        cp = ps.iloc[-1]
        if np.isnan(cp) or cp <= 0:
            continue

        # 入场: 动量>0
        pm = prices[sym].iloc[max(0, idx - mom_weeks):idx + 1].dropna()
        if len(pm) < mom_weeks:
            continue
        if cp / pm.iloc[0] - 1 <= 0:
            continue

        # 入场: 价格>MA
        ma_val = ps.dropna().iloc[-ma_period:].mean()
        if cp <= ma_val:
            continue

        # 因子计算
        ret = ps.dropna().pct_change().dropna()
        if len(ret) < 6:
            continue
        rr = ret.iloc[-lookback:] if len(ret) >= lookback else ret
        mr, sr = rr.mean(), rr.std()
        if sr <= 0 or np.isnan(sr):
            continue

        stab = mr / sr
        vol = sr * np.sqrt(52)
        lv = 1 / vol if vol > 0 else 0
        ts = (cp - ma_val) / ma_val

        pdd = ps.dropna().iloc[-lookback:]
        if len(pdd) < 3:
            continue
        dd = (pdd - pdd.cummax()) / pdd.cummax()
        max_dd = dd.min()
        ld = 1 / abs(max_dd) if max_dd < -0.001 else 20

        scores[sym] = {
            "stab": stab, "lv": lv, "ts": ts, "ld": ld,
            "vol": vol if vol > 0 else 0.25,
        }

    if not scores:
        return {}

    # 截面 z-score
    syms = list(scores.keys())
    for fn in ["stab", "lv", "ts", "ld"]:
        vals = np.array([scores[s][fn] for s in syms], dtype=float)
        mean_v, std_v = vals.mean(), vals.std()
        if std_v > 0:
            for j, s in enumerate(syms):
                scores[s][fn] = (vals[j] - mean_v) / std_v
        else:
            for s in syms:
                scores[s][fn] = 0.0

    for s in syms:
        scores[s]["total"] = (
            scores[s]["stab"] * 0.25
            + scores[s]["lv"] * 0.25
            + scores[s]["ts"] * 0.25
            + scores[s]["ld"] * 0.25
        )
    return scores


# ==============================================================================
# 回测辅助
# ==============================================================================

def _risk_parity_weights(symbols, scores, max_pos):
    if not symbols:
        return {}
    inv_vols = {}
    for s in symbols:
        vol = scores[s]["vol"] if s in scores else 0.25
        inv_vols[s] = 1 / max(vol, 0.05)
    total_inv = sum(inv_vols.values())
    if total_inv <= 0:
        return {}
    return {s: inv_vols[s] / total_inv * max_pos for s in symbols}


def _with_bond(weights):
    """补全隐含国债权重，使总和=1"""
    w = dict(weights)
    bond_w = max(0.0, 1.0 - sum(w.values()))
    if bond_w > 1e-8:
        w[BOND_ETF] = bond_w
    return w


def _turnover(old_weights, new_weights):
    """单边换手率（需要传入含国债的完整权重）"""
    keys = set(old_weights) | set(new_weights)
    return sum(abs(new_weights.get(k, 0.0) - old_weights.get(k, 0.0)) for k in keys) / 2


def _holdings_weights(holdings):
    return {s: info["w"] for s, info in holdings.items()}


# ==============================================================================
# 回测引擎
# ==============================================================================

def run_backtest(prices: pd.DataFrame, market: pd.Series):
    """
    V16回测。

    口径：close-to-close（同周执行）。
    逻辑：每周选Top2 → 不在Top2且过min_hold的卖 → 新的买 → 扣成本。
    无追踪止损、无MA4独立退出；剩余仓位默认持有国债/现金。
    """
    market_ma = market.rolling(P["market_ma_period"]).mean()
    n = len(prices)
    nav = 1.0
    nav_recs = []
    trades = []
    holdings = {}  # {sym: {"w", "ep", "hp", "hw"}}
    bear_weeks = 0
    cost_rate = P.get("commission_rate", 0.0) + P.get("slippage_rate", 0.0)

    for i in range(1, n):
        dt = prices.index[i]
        available = get_available(dt)

        # === 1. 计算本周持仓收益（用上周已有持仓 + 本周价格变化）===
        weekly_ret = 0.0
        for sym, info in list(holdings.items()):
            if sym not in prices.columns:
                continue
            p_now = prices[sym].iloc[i]
            p_prev = prices[sym].iloc[i - 1]
            if not np.isnan(p_now) and not np.isnan(p_prev) and p_prev > 0:
                weekly_ret += info["w"] * (p_now / p_prev - 1)
                if p_now > info["hp"]:
                    info["hp"] = p_now

        bond_weight = 1.0 - sum(h["w"] for h in holdings.values())
        if bond_weight > 0.01 and BOND_ETF in prices.columns:
            p_now = prices[BOND_ETF].iloc[i]
            p_prev = prices[BOND_ETF].iloc[i - 1]
            if not np.isnan(p_now) and not np.isnan(p_prev) and p_prev > 0:
                weekly_ret += bond_weight * (p_now / p_prev - 1)

        nav *= (1 + weekly_ret)

        # === 2. 增加持仓周数 ===
        for sym in holdings:
            holdings[sym]["hw"] += 1

        # === 3. 市场状态 ===
        mi = market.index.get_indexer([dt], method="ffill")[0]
        bear = False
        if mi >= P["market_ma_period"]:
            market_price = market.iloc[mi]
            market_avg = market_ma.iloc[mi]
            if not np.isnan(market_avg) and market_price < market_avg:
                bear = True
                bear_weeks += 1
        max_pos = P["bear_position"] if bear else P["max_position"]

        # === 4. 选股 ===
        scores = compute_scores(prices, i, available)
        old_weights = _holdings_weights(holdings)
        target_weights = {}

        if scores:
            ranked = sorted(scores.items(), key=lambda x: x[1]["total"], reverse=True)
            target_symbols = [s for s, _ in ranked[:P["hold_n"]]]

            # 不在Top2且过保护期的卖出
            for sym in list(holdings.keys()):
                if sym not in target_symbols and holdings[sym]["hw"] >= P["min_hold_weeks"]:
                    info = holdings.pop(sym)
                    trades.append({
                        "date": dt.strftime("%Y-%m-%d"),
                        "symbol": sym,
                        "action": "SELL",
                        "reason": "rotation",
                        "weight": round(info["w"], 4),
                        "pnl_pct": round((prices[sym].iloc[i] / info["ep"] - 1) * 100, 2),
                        "hold_weeks": info["hw"],
                    })

            final_symbols = list(dict.fromkeys(target_symbols + list(holdings.keys())))
            target_weights = _risk_parity_weights(final_symbols, scores, max_pos)
        else:
            # 无信号：过保护期的退出
            for sym in list(holdings.keys()):
                if holdings[sym]["hw"] >= P["min_hold_weeks"]:
                    info = holdings.pop(sym)
                    trades.append({
                        "date": dt.strftime("%Y-%m-%d"),
                        "symbol": sym,
                        "action": "SELL",
                        "reason": "no_signal",
                        "weight": round(info["w"], 4),
                        "pnl_pct": round((prices[sym].iloc[i] / info["ep"] - 1) * 100, 2),
                        "hold_weeks": info["hw"],
                    })
            target_weights = _holdings_weights(holdings)

        # 保留未过保护期的旧持仓权重
        for sym in holdings:
            if sym not in target_weights:
                target_weights[sym] = holdings[sym]["w"]
        total_target = sum(target_weights.values())
        if total_target > max_pos and total_target > 0:
            target_weights = {s: w / total_target * max_pos for s, w in target_weights.items()}

        # === 5. 扣交易成本（补全国债权重后计算真实换手）===
        new_weights = target_weights
        turnover = _turnover(_with_bond(old_weights), _with_bond(new_weights))
        cost_nav = turnover * cost_rate
        if cost_nav > 0:
            nav *= (1 - cost_nav)
            trades.append({
                "date": dt.strftime("%Y-%m-%d"),
                "symbol": "PORTFOLIO",
                "action": "COST",
                "reason": "turnover",
                "weight": round(turnover, 6),
                "pnl_pct": round(cost_nav * 100, 4),
                "hold_weeks": 0,
            })

        # === 6. 更新持仓 ===
        for sym in list(holdings.keys()):
            if sym not in new_weights or new_weights[sym] <= 1e-8:
                holdings.pop(sym, None)

        for sym, weight in new_weights.items():
            if sym not in prices.columns or weight <= 1e-8:
                continue
            p = prices[sym].iloc[i]
            if np.isnan(p) or p <= 0:
                continue
            if sym in holdings:
                holdings[sym]["w"] = weight
            else:
                holdings[sym] = {"w": weight, "ep": p, "hp": p, "hw": 0}
                trades.append({
                    "date": dt.strftime("%Y-%m-%d"),
                    "symbol": sym,
                    "action": "BUY",
                    "reason": "factor_top",
                    "weight": round(weight, 4),
                    "pnl_pct": 0,
                    "hold_weeks": 0,
                })

        nav_recs.append({"date": dt, "nav": nav})

    nav_s = pd.DataFrame(nav_recs).set_index("date")["nav"]
    return nav_s, trades, bear_weeks
