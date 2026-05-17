#!/usr/bin/env python3
"""
V16 实盘信号生成器

逻辑（与回测完全一致）：
- 每周选Top2行业ETF
- 不在Top2的卖，新进的买
- 熊市(300<MA40)仓位降至70%
- signal阶段不修改真实holdings，confirm后才更新
"""

import sys
import os
import json
import argparse
from datetime import date
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import ETF_POOL, BOND_ETF, BOND_NAME, MARKET_ETF, ALL_ETFS, STRATEGY_PARAMS as P, STATE_FILE, DEFAULT_CAPITAL
from data_fetcher import fetch_all_data, build_price_matrix
from strategy import compute_scores, get_available


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"capital": DEFAULT_CAPITAL, "last_update": None, "holdings": {}, "history": []}


def save_state(state):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def fmt_money(n):
    return f"¥{n:,.0f}"


def fmt_shares(amount, price):
    if price <= 0:
        return "N/A"
    shares = int(amount / price / 100) * 100
    return f"{shares:,}股/{shares//100}手"


def _risk_parity_weights(symbols, scores, max_pos):
    inv = {}
    for s in symbols:
        vol = scores[s]["vol"] if s in scores else 0.25
        inv[s] = 1 / max(vol, 0.05)
    total = sum(inv.values())
    if total <= 0:
        return {}
    return {s: inv[s] / total * max_pos for s in symbols}


def _is_bear(prices, idx):
    if MARKET_ETF not in prices.columns or idx < P["market_ma_period"]:
        return False
    market = prices[MARKET_ETF]
    ma = market.rolling(P["market_ma_period"]).mean().iloc[idx]
    return (not np.isnan(ma)) and market.iloc[idx] < ma


def cmd_signal(capital=None):
    state = load_state()
    if capital:
        state["capital"] = capital
    cap = state["capital"]

    today_str = date.today().strftime("%Y年%m月%d日")
    wd = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"][date.today().weekday()]

    print(f"\n{'═'*60}")
    print(f"  V16 行业轮动信号 - {today_str}（{wd}）")
    print(f"{'═'*60}")
    print(f"  总资金: {fmt_money(cap)}")
    print("\n  获取数据...")

    all_data = fetch_all_data(force_refresh=True)
    prices = build_price_matrix(all_data)
    if prices.empty:
        print("  [ERROR] 无法获取数据")
        return

    idx = len(prices) - 1
    dt = prices.index[-1]
    print(f"  数据截至: {dt.strftime('%Y-%m-%d')}")
    print("  注：signal阶段不修改真实持仓；执行后请运行 --confirm。\n")

    holdings = json.loads(json.dumps(state.get("holdings", {})))

    # 更新high_price
    high_updates = {}
    for sym, info in holdings.items():
        if sym in prices.columns:
            p = prices[sym].iloc[idx]
            if not np.isnan(p):
                hp = info.get("high_price", p)
                if p > hp:
                    high_updates[sym] = float(p)

    # 市场状态
    bear = _is_bear(prices, idx)
    max_pos = P["bear_position"] if bear else P["max_position"]
    if bear:
        print(f"  ⚠️ 熊市状态（{MARKET_ETF}<{P['market_ma_period']}周均线），仓位上限 {max_pos:.0%}\n")

    # 选股（与回测逻辑一致：直接选Top2，不做退出判断后禁买回）
    available = get_available(dt)
    scores = compute_scores(prices, idx, available)

    target_weights = {}
    ranked = []
    if scores:
        ranked = sorted(scores.items(), key=lambda x: x[1]["total"], reverse=True)
        tgt = [s for s, _ in ranked[:P["hold_n"]]]
        target_weights = _risk_parity_weights(tgt, scores, max_pos)
    else:
        print("  🏦 无有效进攻信号，目标转入国债/现金")

    if not target_weights:
        target_weights = {BOND_ETF: 1.0}
    else:
        bond_w = 1.0 - sum(target_weights.values())
        if bond_w > 0.01:
            target_weights[BOND_ETF] = bond_w

    # 判断是否需要调仓（补全隐含国债权重再比较）
    current_weights = {s: info.get("weight", 0) for s, info in holdings.items()}
    current_bond_w = max(0.0, 1.0 - sum(current_weights.values()))
    if current_bond_w > 0.01:
        current_weights[BOND_ETF] = current_bond_w
    keys = set(current_weights) | set(target_weights)
    need_rebalance = any(abs(current_weights.get(k, 0) - target_weights.get(k, 0)) > 0.03 for k in keys)

    # 输出目标持仓
    print("  📊 目标持仓:")
    for sym, w in sorted(target_weights.items(), key=lambda x: -x[1]):
        name = ALL_ETFS.get(sym, sym)
        p = prices[sym].iloc[-1] if sym in prices.columns else 0
        amount = cap * w
        shares = fmt_shares(amount, p) if sym != BOND_ETF else ""
        print(f"    - {name} ({sym[-6:]}): {w:.1%}, {fmt_money(amount)} {shares}")
    print()

    if ranked:
        print("  📈 本周排名:")
        for i, (sym, info) in enumerate(ranked[:5], 1):
            name = ALL_ETFS.get(sym, sym)
            held = " ◀" if sym in current_weights else ""
            print(f"    {i}. {name} ({info['total']:.2f}){held}")
        print()

    if need_rebalance:
        # 按权重差额输出调仓提示
        print("  📋 调仓明细:")
        for sym in sorted(keys, key=lambda s: target_weights.get(s, 0) - current_weights.get(s, 0)):
            cur_w = current_weights.get(sym, 0.0)
            tgt_w = target_weights.get(sym, 0.0)
            diff = tgt_w - cur_w
            if abs(diff) <= 0.03:
                continue
            name = ALL_ETFS.get(sym, sym)
            amount = cap * abs(diff)
            if diff < 0:
                if tgt_w < 0.01:
                    action = "📤 清仓"
                else:
                    action = "📤 减仓"
                detail = f"{cur_w:.0%} → {tgt_w:.0%}"
            else:
                if cur_w < 0.01:
                    action = "📥 买入"
                else:
                    action = "📥 加仓"
                detail = f"{cur_w:.0%} → {tgt_w:.0%}"
            if sym == BOND_ETF:
                print(f"    {action} {name}: {detail}, 约{fmt_money(amount)}")
            else:
                p = prices[sym].iloc[-1] if sym in prices.columns else 0
                print(f"    {action} {name} ({sym[-6:]}): {detail}, 约{fmt_money(amount)} ({fmt_shares(amount, p)})")
        print()
        print("  ⚡ 本周需要调仓。")
    else:
        print("  ✅ 目标与当前一致，本周无需操作。")

    # 保存pending
    state["pending_signal"] = {
        "date": date.today().strftime("%Y-%m-%d"),
        "data_date": dt.strftime("%Y-%m-%d"),
        "target_weights": target_weights,
        "high_updates": high_updates,
    }
    state["capital"] = cap
    save_state(state)
    print(f"\n  💡 执行交易后运行: python trade_signal.py --confirm")
    print(f"{'═'*60}")


def cmd_check():
    """盘中快速检查：当前持仓是否还在Top2"""
    state = load_state()
    holdings = state.get("holdings", {})
    if not holdings:
        print("  空仓，无需检查")
        return
    print(f"\n{'═'*60}")
    print("  🔍 持仓检查")
    print(f"{'═'*60}\n")
    all_data = fetch_all_data(force_refresh=True)
    prices = build_price_matrix(all_data)
    if prices.empty:
        print("  [ERROR]")
        return
    idx = len(prices) - 1
    dt = prices.index[-1]
    available = get_available(dt)
    scores = compute_scores(prices, idx, available)

    if scores:
        ranked = sorted(scores.items(), key=lambda x: x[1]["total"], reverse=True)
        top2 = [s for s, _ in ranked[:P["hold_n"]]]
        print(f"  当前Top 2: {', '.join(ALL_ETFS.get(s, s) for s in top2)}")
        print()
        for sym, info in holdings.items():
            name = ALL_ETFS.get(sym, sym)
            p = prices[sym].iloc[-1] if sym in prices.columns else 0
            entry_p = info.get("entry_price", p)
            pnl = (p / entry_p - 1) * 100 if entry_p > 0 else 0
            in_top2 = "✅ 在Top2" if sym in top2 else "⚠️ 已跌出Top2"
            print(f"  {name}: 当前¥{p:.3f}, 盈亏{pnl:+.1f}%, {in_top2}")
    else:
        print("  无有效信号（所有ETF动量为负），建议周五确认是否转国债")

    print(f"\n{'═'*60}")


def cmd_status():
    state = load_state()
    print(f"\n{'═'*60}")
    print(f"  资金: {fmt_money(state.get('capital', DEFAULT_CAPITAL))}, 更新: {state.get('last_update', '从未')}")
    holdings = state.get("holdings", {})
    if not holdings:
        print("  空仓")
    else:
        for sym, info in holdings.items():
            name = ALL_ETFS.get(sym, sym)
            print(f"  {name}: {info.get('weight',0):.1%}, 入场¥{info.get('entry_price',0):.3f}, 高点¥{info.get('high_price',0):.3f}, 持有{info.get('hold_weeks',0)}周")
    if state.get("pending_signal"):
        print("  有待确认信号：请执行 --confirm 或重新生成 signal")
    print(f"{'═'*60}")


def cmd_confirm():
    state = load_state()
    pending = state.get("pending_signal")
    if not pending:
        print("  没有待确认的操作")
        return

    all_data = fetch_all_data(force_refresh=False)
    prices = build_price_matrix(all_data)
    tw = pending.get("target_weights", {})
    old_holdings = state.get("holdings", {})
    high_updates = pending.get("high_updates", {})
    new_holdings = {}

    for sym, w in tw.items():
        if sym == BOND_ETF:
            continue
        old = old_holdings.get(sym, {})
        p = float(prices[sym].iloc[-1]) if (not prices.empty and sym in prices.columns) else float(old.get("entry_price", 0))
        high_price = max(float(old.get("high_price", p)), float(high_updates.get(sym, p)), p)
        new_holdings[sym] = {
            "name": ALL_ETFS.get(sym, sym),
            "weight": w,
            "entry_price": old.get("entry_price", p),
            "entry_date": old.get("entry_date", date.today().strftime("%Y-%m-%d")),
            "high_price": high_price,
            "hold_weeks": old.get("hold_weeks", 0) + 1 if old else 0,
        }

    state["holdings"] = new_holdings
    state["last_update"] = date.today().strftime("%Y-%m-%d")
    state["history"] = state.get("history", [])[-49:] + [{"date": pending["date"], "holdings": tw}]
    state.pop("pending_signal", None)
    save_state(state)

    print(f"\n  ✅ 已确认并更新状态。")
    if new_holdings:
        for sym, info in new_holdings.items():
            print(f"    - {info['name']}: {info['weight']:.1%}")
    else:
        print(f"    - 当前无风险持仓，默认持有 {BOND_NAME}/现金")


def main():
    parser = argparse.ArgumentParser(description="V16 行业轮动信号")
    parser.add_argument("--capital", type=float)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    if args.check:
        cmd_check()
    elif args.status:
        cmd_status()
    elif args.confirm:
        cmd_confirm()
    else:
        cmd_signal(args.capital)


if __name__ == "__main__":
    main()
