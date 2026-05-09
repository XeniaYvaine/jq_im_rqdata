# -*- coding: utf-8 -*-
"""
IM股指期货日内策略（多头执行版）

实现要点：
1) 信号计算标的：中证1000指数 000852.XSHG，1分钟频率，RSI(6)
2) 开平仓均为1手，不加仓，严格一开一平
3) 盘前检查当前合约是否到交割日，到期则切换到当月合约
4) 14:54 若当日未开仓，强制开仓一次
5) 14:55 若有持仓必须平仓，不隔夜，且当天不再开仓
6) 单日开仓次数上限5次
7) 盘前统计“昨日全A上涨家数”并切换逻辑：
   - >3800：使用反向逻辑（按做空/平空阈值来驱动多头开平）
   - <3800：使用正常做多逻辑
   - <1200：当日09:30直接开多并持有到14:55强平；不做空，不走常规RSI平仓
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
    g.trade_mode = "normal_long"  # normal_long / reverse_long / extreme_weak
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

    log.info("IM多头策略初始化完成。")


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

    # 14:54 当日未开过仓则强开一笔
    if dt.hour == 14 and dt.minute == 54:
        if (not g.opened_today) and (not g.no_open_today):
            open_long_if_allowed(context, g.current_contract, reason="14:54强制开仓")
        return

    # 14:55 后不再开仓
    if g.no_open_today:
        return

    # 极弱日：09:30直接开多并持有，忽略常规RSI平仓
    if g.trade_mode == "extreme_weak":
        if dt.hour == 9 and dt.minute == 30:
            if get_long_qty(context, g.current_contract) == 0:
                open_long_if_allowed(context, g.current_contract, reason="<1200开盘直接开多")
        return

    # 仅在交易分钟执行一次
    if g.last_signal_minute == (dt.hour, dt.minute):
        return
    g.last_signal_minute = (dt.hour, dt.minute)

    rsi = get_latest_rsi(context, dt)
    if rsi is None:
        return

    long_qty = get_long_qty(context, g.current_contract)

    if g.trade_mode == "normal_long":
        # 做多逻辑：RSI>78开多；平多逻辑：RSI<25平多
        if long_qty == 0 and rsi > g.long_open_th:
            open_long_if_allowed(context, g.current_contract, reason="正常做多开仓")
        elif long_qty > 0 and rsi < g.long_close_th:
            close_long(context, g.current_contract, reason="正常做多平仓")
    else:
        # 反向逻辑（上涨家数>3800）：按做空/平空阈值驱动多头开平
        # 做空逻辑: RSI<25开仓；平空逻辑: RSI>78平仓
        if long_qty == 0 and rsi < g.short_open_th:
            open_long_if_allowed(context, g.current_contract, reason="反向逻辑开仓")
        elif long_qty > 0 and rsi > g.short_close_th:
            close_long(context, g.current_contract, reason="反向逻辑平仓")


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
    candidate = contracts[0]  # 当月合约
    try:
        info = get_security_info(candidate)
        if info is not None and context.current_dt.date() >= info.end_date:
            # 到交割日或已到期，继续使用当月列表第一项（平台会滚动）
            contracts = get_future_contracts(g.underlying)
            candidate = contracts[0] if contracts else None
    except Exception:
        pass
    return candidate


def decide_trade_mode(up_count):
    if up_count is None:
        return "normal_long"
    if up_count < 1200:
        return "extreme_weak"
    if up_count > 3800:
        return "reverse_long"
    return "normal_long"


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
            # panel=False: 常见列为 time/code/close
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


def open_long_if_allowed(context, contract, reason=""):
    if g.no_open_today:
        return
    if g.open_count_today >= g.max_open_times_per_day:
        return
    if get_long_qty(context, contract) > 0:
        return
    if (context.current_dt.hour > 14) or (context.current_dt.hour == 14 and context.current_dt.minute >= 55):
        return

    od = place_order(contract, g.unit, side="long")
    if od is not None:
        g.open_count_today += 1
        g.opened_today = True
        log.info("[%s] 开多1手: %s, 当日开仓次数=%d" % (context.current_dt, reason, g.open_count_today))


def close_long(context, contract, reason=""):
    qty = get_long_qty(context, contract)
    if qty <= 0:
        return
    place_order(contract, -qty, side="long")
    log.info("[%s] 平多%d手: %s" % (context.current_dt, qty, reason))


def force_close_all(context, contract):
    qty = get_long_qty(context, contract)
    if qty > 0:
        place_order(contract, -qty, side="long")
        log.info("[%s] 14:55强制平仓%d手" % (context.current_dt, qty))


def get_long_qty(context, contract):
    try:
        spf = context.subportfolios[g.pindex]
        if contract in spf.long_positions:
            return int(spf.long_positions[contract].total_amount)
    except Exception:
        pass
    return 0


def place_order(contract, amount, side="long"):
    if amount == 0 or (not g.futures_account_ready):
        return None
    try:
        return order(contract, amount, side=side, pindex=g.pindex)
    except Exception as e:
        log.error("下单失败 contract=%s amount=%s side=%s err=%s" % (contract, amount, side, str(e)))
        return None
