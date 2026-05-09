# -*- coding: utf-8 -*-
"""
IM股指期货日内策略（空头执行版）

说明：
- 与多头版保持同一套风控与时间约束
- 区别仅在执行方向：该文件以“开空/平空”为主
- 仍遵守：1手、不加仓、一开一平、14:54强制开仓、14:55强平、单日最多5次开仓
"""

import numpy as np
import pandas as pd


def initialize(context):
    g.underlying = "IM"
    g.signal_symbol = "000852.XSHG"
    g.unit = 1
    g.max_open_times_per_day = 5
    g.rsi_period = 6
    g.long_open_th = 78
    g.long_close_th = 25
    g.short_open_th = 25
    g.short_close_th = 78
    g.pindex = 0
    g.futures_account_ready = False

    g.current_contract = None
    g.current_day = None
    g.open_count_today = 0
    g.opened_today = False
    g.no_open_today = False
    g.trade_mode = "normal_short"  # normal_short / reverse_short / extreme_weak
    g.yesterday_up_count = None
    g.last_signal_minute = None

    set_option("avoid_future_data", True)
    set_option("use_real_price", True)

    try:
        set_subportfolios(
            [SubPortfolioConfig(cash=context.portfolio.starting_cash, type="index_futures")]
        )
        g.futures_account_ready = True
    except Exception as e:
        log.warn("期货子账户初始化失败，请确认回测类型为股指期货: %s" % str(e))

    set_order_cost(
        OrderCost(
            open_commission=0.000023,
            close_commission=0.000023,
            close_today_commission=0.000023
        ),
        type="index_futures"
    )

    run_daily(before_open, time="before_open", reference_security="000300.XSHG")
    run_daily(on_bar, time="every_bar", reference_security="000300.XSHG")

    log.info("IM空头策略初始化完成。")


def before_open(context):
    reset_daily_flags(context)
    g.current_contract = choose_main_contract(context)
    g.yesterday_up_count = get_yesterday_up_count(context)
    g.trade_mode = decide_trade_mode(g.yesterday_up_count)
    log.info(
        "[盘前] contract=%s, 昨日全A上涨家数=%s, mode=%s"
        % (str(g.current_contract), str(g.yesterday_up_count), g.trade_mode)
    )


def on_bar(context):
    dt = context.current_dt
    reset_daily_flags(context)

    if g.current_contract is None:
        g.current_contract = choose_main_contract(context)
    if g.current_contract is None:
        return

    # 14:55 强制平仓，且当日禁开
    if dt.hour == 14 and dt.minute == 55:
        force_close_all(context, g.current_contract)
        g.no_open_today = True
        return

    # 14:54 当日未开过仓则强开一笔（空头版为开空）
    if dt.hour == 14 and dt.minute == 54:
        if (not g.opened_today) and (not g.no_open_today):
            open_short_if_allowed(context, g.current_contract, reason="14:54强制开仓")
        return

    if g.no_open_today:
        return

    # 极弱日：按用户要求不开空，仅保留14:54强制开仓逻辑
    if g.trade_mode == "extreme_weak":
        return

    if g.last_signal_minute == (dt.hour, dt.minute):
        return
    g.last_signal_minute = (dt.hour, dt.minute)

    rsi = get_latest_rsi(context, dt)
    if rsi is None:
        return

    short_qty = get_short_qty(context, g.current_contract)

    if g.trade_mode == "normal_short":
        # 做空逻辑：RSI<25开空；平空逻辑：RSI>78平空
        if short_qty == 0 and rsi < g.short_open_th:
            open_short_if_allowed(context, g.current_contract, reason="正常做空开仓")
        elif short_qty > 0 and rsi > g.short_close_th:
            close_short(context, g.current_contract, reason="正常做空平仓")
    else:
        # 反向逻辑：按做多/平多阈值驱动空头开平
        if short_qty == 0 and rsi > g.long_open_th:
            open_short_if_allowed(context, g.current_contract, reason="反向逻辑开仓")
        elif short_qty > 0 and rsi < g.long_close_th:
            close_short(context, g.current_contract, reason="反向逻辑平仓")


def reset_daily_flags(context):
    day_key = context.current_dt.strftime("%Y-%m-%d")
    if g.current_day != day_key:
        g.current_day = day_key
        g.open_count_today = 0
        g.opened_today = False
        g.no_open_today = False
        g.last_signal_minute = None


def choose_main_contract(context):
    contracts = get_future_contracts(g.underlying)
    if not contracts:
        return None
    candidate = contracts[0]
    try:
        info = get_security_info(candidate)
        if info is not None and context.current_dt.date() >= info.end_date:
            contracts = get_future_contracts(g.underlying)
            candidate = contracts[0] if contracts else None
    except Exception:
        pass
    return candidate


def decide_trade_mode(up_count):
    if up_count is None:
        return "normal_short"
    if up_count < 1200:
        return "extreme_weak"
    if up_count > 3800:
        return "reverse_short"
    return "normal_short"


def get_latest_rsi(context, now_dt):
    try:
        df = get_price(
            g.signal_symbol,
            end_date=now_dt,
            count=200,
            frequency="1m",
            fields=["close"],
            skip_paused=True,
            fq=None
        )
    except Exception as e:
        log.warn("拉取1分钟指数数据失败: %s" % str(e))
        return None

    if df is None or len(df) < (g.rsi_period + 2):
        return None

    close = pd.to_numeric(df["close"], errors="coerce").dropna()
    if len(close) < (g.rsi_period + 2):
        return None

    return calc_rsi(close, g.rsi_period)


def calc_rsi(close_series, period):
    delta = close_series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / (avg_loss + 1e-12)
    rsi = 100 - 100 / (1 + rs)
    if len(rsi.dropna()) == 0:
        return None
    return float(rsi.dropna().iloc[-1])


def get_yesterday_up_count(context):
    try:
        trade_days = get_all_trade_days()
        today = context.current_dt.date()
        idx = np.where(trade_days == np.datetime64(today))[0]
        if len(idx) == 0 or idx[0] < 1:
            return None
        yday = pd.Timestamp(trade_days[idx[0] - 1]).date()
    except Exception:
        return None

    stocks = list(get_all_securities(types=["stock"], date=yday).index)
    if not stocks:
        return None

    up_count = 0
    batch_size = 800
    for i in range(0, len(stocks), batch_size):
        batch = stocks[i:i + batch_size]
        try:
            px = get_price(
                batch,
                end_date=yday,
                count=2,
                frequency="daily",
                fields=["close"],
                skip_paused=False,
                fq=None,
                panel=False
            )
        except Exception:
            continue

        if px is None or len(px) == 0:
            continue

        try:
            tmp = px[["time", "code", "close"]].dropna()
            pvt = tmp.pivot(index="time", columns="code", values="close").sort_index()
            if len(pvt) < 2:
                continue
            prev_close = pvt.iloc[-2]
            today_close = pvt.iloc[-1]
            up_count += int((today_close > prev_close).sum())
        except Exception:
            continue
    return up_count


def open_short_if_allowed(context, contract, reason=""):
    if g.no_open_today:
        return
    if g.open_count_today >= g.max_open_times_per_day:
        return
    if get_short_qty(context, contract) > 0:
        return
    if (context.current_dt.hour > 14) or (context.current_dt.hour == 14 and context.current_dt.minute >= 55):
        return

    od = place_order(contract, g.unit, side="short")
    if od is not None:
        g.open_count_today += 1
        g.opened_today = True
        log.info("[%s] 开空1手: %s, 当日开仓次数=%d" % (context.current_dt, reason, g.open_count_today))


def close_short(context, contract, reason=""):
    qty = get_short_qty(context, contract)
    if qty <= 0:
        return
    place_order(contract, -qty, side="short")
    log.info("[%s] 平空%d手: %s" % (context.current_dt, qty, reason))


def force_close_all(context, contract):
    qty = get_short_qty(context, contract)
    if qty > 0:
        place_order(contract, -qty, side="short")
        log.info("[%s] 14:55强制平仓%d手" % (context.current_dt, qty))


def get_short_qty(context, contract):
    try:
        spf = context.subportfolios[g.pindex]
        if contract in spf.short_positions:
            return int(spf.short_positions[contract].total_amount)
    except Exception:
        pass
    return 0


def place_order(contract, amount, side="short"):
    if amount == 0 or (not g.futures_account_ready):
        return None
    try:
        return order(contract, amount, side=side, pindex=g.pindex)
    except Exception as e:
        log.error("下单失败 contract=%s amount=%s side=%s err=%s" % (contract, amount, side, str(e)))
        return None
