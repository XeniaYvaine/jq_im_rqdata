# 趋势多空策略：同一日内可先做多（早盘拉升）后平多再做空（午后下跌），应对“早涨午跌”等走势以尽量提高收益
# 约束：同时最多持有多或空一方 1 手，14:55 强平，日内开仓次数上限 4（含兜底），兜底开仓保证每日至少 1 次
from jqdata import *
import pandas as pd


def initialize(context):
    set_parameters(context)
    set_benchmark('000300.XSHG')
    set_option('use_real_price', True)
    set_option("avoid_future_data", True)

    set_subportfolios([SubPortfolioConfig(cash=context.portfolio.starting_cash, type='index_futures')])
    set_order_cost(OrderCost(open_commission=0.000023, close_commission=0.000023, close_today_commission=0.000023),
                   type='index_futures')
    set_option('futures_margin_rate', 0.15)

    set_slippage(StepRelatedSlippage(2))
    run_daily(before_market_open, time='09:00', reference_security='IF8888.CCFX')
    run_daily(market_open, time='every_bar', reference_security='IF8888.CCFX')
    run_daily(after_market_close, time='15:30', reference_security='IF8888.CCFX')


def set_parameters(context):
    g.variety = 'IM'
    g.unit = '1m'
    g.breadth_lookback_days = 7
    g.breadth_price_chunk_size = 800
    g.breadth_ma5_threshold_long = 2000   # 上涨家数 MA5 连续两日 < 此值 → 隔日 09:30 强制开多
    g.breadth_ma5_threshold_short = 3200  # 上涨家数 MA5 连续两日 > 此值 → 隔日 09:30 强制开空

    g.tp_drawdown_atr_mult = 4.0
    g.tp_drawdown_pct = 0.006
    g.tp_min_runup_atr = 1.8

    g.hard_stop_atr_mult_short = 2.0
    g.trail_stop_atr_mult_short = 3.0
    g.be_trigger_atr = 1.2
    g.max_chase_atr = 1.6

    g.daily_open_max = 4
    # 震荡出场：多头持仓时若进入窄幅震荡（近 N 根振幅 < 系数*ATR）且已过 11:00，可先止盈离场，便于午后接空
    g.consolidation_bars = 15
    g.consolidation_atr_ratio = 0.6
    g.consolidation_after_time = '1100'


def before_market_open(context):
    if (not hasattr(g, 'daily_open_count_date')) or (g.daily_open_count_date != context.current_dt.date()):
        g.daily_open_count_date = context.current_dt.date()
        g.daily_open_count = 0
        g.daily_open_max = getattr(g, 'daily_open_max', 4)
        g.force_hold_long_today = False
        g.force_hold_short_today = False
        g.force_hold_date = None

    g.breadth_force_long_today = False
    g.breadth_force_short_today = False
    try:
        end_trade_day = _get_last_completed_trade_day(context.current_dt.date())
        if end_trade_day is not None:
            up_ma5_prev, up_ma5_prev_prev = _calc_breadth_ma5_last_two_days(end_trade_day)
            if (up_ma5_prev is not None) and (up_ma5_prev_prev is not None):
                if (up_ma5_prev < g.breadth_ma5_threshold_long) and (up_ma5_prev_prev < g.breadth_ma5_threshold_long):
                    g.breadth_force_long_today = True
                if (up_ma5_prev > g.breadth_ma5_threshold_short) and (up_ma5_prev_prev > g.breadth_ma5_threshold_short):
                    g.breadth_force_short_today = True
    except Exception:
        pass

    g.IF_current_month = get_future_contracts(g.variety)[0]
    g.IF_next_month = get_future_contracts(g.variety)[1]


def market_open(context):

    if not hasattr(g, 'daily_open_count'):
        g.daily_open_count = 0
        g.daily_open_count_date = context.current_dt.date()
        g.daily_open_max = getattr(g, 'daily_open_max', 4)
    elif g.daily_open_count_date != context.current_dt.date():
        g.daily_open_count_date = context.current_dt.date()
        g.daily_open_count = 0
        g.daily_open_max = getattr(g, 'daily_open_max', 4)

    IF_current_month = g.IF_current_month
    for k in ('entry_price', 'stop_price', 'highest_high_since_entry', 'lowest_low_since_entry', 'break_even_armed'):
        if not hasattr(g, k):
            setattr(g, k, None)

    end_data = get_CCFX_end_date(IF_current_month)
    current_time_str = context.current_dt.strftime("%H%M")
    if (context.current_dt.date() == end_data) and current_time_str == '0930':
        IF_current_month = g.IF_next_month

    long_position = None
    short_position = None
    for sec, pos in context.portfolio.long_positions.items():
        if sec == IF_current_month:
            long_position = pos
            break
    for sec, pos in context.portfolio.short_positions.items():
        if sec == IF_current_month:
            short_position = pos
            break

    bars = get_bars(IF_current_month, count=60, unit=g.unit, fields=['high', 'low', 'close'])
    closes = list(bars['close'])
    highs = list(bars['high'])
    lows = list(bars['low'])

    if len(closes) < 20:
        return

    last_close = closes[-1]
    short_ma = sum(closes[-5:]) / 5.0
    mid_ma = sum(closes[-20:]) / 20.0 if len(closes) >= 20 else sum(closes) / float(len(closes))
    long_ma = sum(closes[-60:]) / 60.0 if len(closes) >= 60 else sum(closes) / float(len(closes))

    trs = []
    for i in range(1, len(closes)):
        tr = max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1]))
        trs.append(tr)
    atr = sum(trs[-30:]) / float(len(trs[-30:])) if len(trs) >= 30 else sum(trs) / float(len(trs))

    strong_uptrend = (short_ma > mid_ma * 1.001) and (mid_ma > long_ma * 1.001)
    strong_downtrend = (short_ma < mid_ma) and (mid_ma < long_ma)

    # ---------- 09:30 择时强制开仓（多空互斥，先判断多再判断空）----------
    if current_time_str == '0930' and (long_position is None or long_position.total_amount == 0) and (short_position is None or short_position.total_amount == 0):
        if getattr(g, 'breadth_force_long_today', False) and g.daily_open_count < g.daily_open_max:
            order(IF_current_month, 1, side='long')
            g.daily_open_count += 1
            g.force_hold_long_today = True
            g.force_hold_date = context.current_dt.date()
        elif getattr(g, 'breadth_force_short_today', False) and g.daily_open_count < g.daily_open_max:
            order(IF_current_month, 1, side='short')
            g.daily_open_count += 1
            g.force_hold_short_today = True
            g.force_hold_date = context.current_dt.date()
        g.breadth_force_long_today = False
        g.breadth_force_short_today = False

    # ---------- 14:54 兜底开仓（硬性）：当日尚未开过仓则开 1 手，方向随当前趋势 ----------
    if current_time_str == '1454':
        has_any = (long_position is not None and long_position.total_amount > 0) or (short_position is not None and short_position.total_amount > 0)
        if g.daily_open_count == 0:
            if has_any:
                g.daily_open_count = 1
            else:
                if g.daily_open_count < g.daily_open_max:
                    if strong_downtrend:
                        order(IF_current_month, 1, side='short')
                    else:
                        order(IF_current_month, 1, side='long')
                    g.daily_open_count += 1

    # ---------- 14:55 强平 ----------
    if current_time_str == '1455':
        if long_position is not None and long_position.total_amount > 0:
            order_target(IF_current_month, 0, side='long')
        if short_position is not None and short_position.total_amount > 0:
            order_target(IF_current_month, 0, side='short')
        g.entry_price = g.stop_price = g.highest_high_since_entry = g.lowest_low_since_entry = g.break_even_armed = None
        return

    # ---------- 持多：止盈/止损/趋势反转/震荡离场 ----------
    if long_position is not None and long_position.total_amount > 0:
        if getattr(g, 'force_hold_long_today', False) and getattr(g, 'force_hold_date', None) == context.current_dt.date():
            return

        if g.entry_price is None:
            g.entry_price = long_position.avg_cost
            g.stop_price = g.entry_price - 2.0 * atr
            g.highest_high_since_entry = highs[-1]

        if g.highest_high_since_entry is None:
            g.highest_high_since_entry = highs[-1]
        else:
            g.highest_high_since_entry = max(g.highest_high_since_entry, highs[-1])

        runup = g.highest_high_since_entry - g.entry_price
        drawdown = g.highest_high_since_entry - last_close
        dd_threshold = max(g.tp_drawdown_atr_mult * atr, g.highest_high_since_entry * g.tp_drawdown_pct)
        take_profit = (runup >= g.tp_min_runup_atr * atr) and (drawdown >= dd_threshold)
        trend_reversal = (mid_ma < long_ma) and (last_close < long_ma)

        consolidation_exit = False
        if current_time_str >= getattr(g, 'consolidation_after_time', '1100') and len(highs) >= g.consolidation_bars:
            recent_range = max(highs[-g.consolidation_bars:]) - min(lows[-g.consolidation_bars:])
            if recent_range <= g.consolidation_atr_ratio * atr and runup >= 0.5 * atr:
                consolidation_exit = True

        if (last_close <= g.stop_price) or take_profit or trend_reversal or consolidation_exit:
            order_target(IF_current_month, 0, side='long')
            g.entry_price = g.stop_price = g.highest_high_since_entry = None
        return

    # ---------- 持空：止盈/止损/趋势反转 ----------
    if short_position is not None and short_position.total_amount > 0:
        if getattr(g, 'force_hold_short_today', False) and getattr(g, 'force_hold_date', None) == context.current_dt.date():
            return

        if g.entry_price is None:
            g.entry_price = short_position.avg_cost
            g.stop_price = g.entry_price + g.hard_stop_atr_mult_short * atr
            g.lowest_low_since_entry = lows[-1]
            g.break_even_armed = False

        if g.lowest_low_since_entry is None:
            g.lowest_low_since_entry = lows[-1]
        else:
            g.lowest_low_since_entry = min(g.lowest_low_since_entry, lows[-1])

        rundown = g.entry_price - last_close
        if (not g.break_even_armed) and (rundown >= g.be_trigger_atr * atr):
            g.break_even_armed = True
        if g.break_even_armed:
            g.stop_price = min(g.stop_price, g.entry_price)

        trail_stop = g.lowest_low_since_entry + g.trail_stop_atr_mult_short * atr
        g.stop_price = min(g.stop_price, trail_stop)

        trend_reversal = (mid_ma > long_ma) and (last_close > long_ma)

        if (last_close >= g.stop_price) or trend_reversal:
            order_target(IF_current_month, 0, side='short')
            g.entry_price = g.stop_price = g.lowest_low_since_entry = g.break_even_armed = None
        return

    # ---------- 无持仓：可开多或开空（互斥）----------
    if not ('0935' <= current_time_str <= '1430'):
        return

    # 开多：强趋势 + 突破前 20 根高点
    if len(highs) >= 21:
        prev_20_high = max(highs[-21:-1])
        if strong_uptrend and (highs[-1] > prev_20_high) and (last_close > prev_20_high):
            if g.daily_open_count < g.daily_open_max:
                order(IF_current_month, 1, side='long')
                g.daily_open_count += 1
                return

    # 开空：强下跌趋势 + 跌破前 12 根低点或 3 连阴，且不追空
    lookback = 12
    if len(lows) >= lookback + 1:
        prev_low = min(lows[-(lookback + 1):-1])
        breakdown = (lows[-1] < prev_low) and (last_close < prev_low)
        momentum3 = (len(closes) >= 4) and (closes[-1] < closes[-2] < closes[-3]) and (last_close < mid_ma)
        not_chasing = (mid_ma - last_close) <= (g.max_chase_atr * atr)
        if strong_downtrend and not_chasing and (breakdown or momentum3):
            if g.daily_open_count < g.daily_open_max:
                order(IF_current_month, 1, side='short')
                g.daily_open_count += 1


def after_market_close(context):
    log.info('函数运行时间(after_market_close):' + str(context.current_dt.time()))
    for _trade in get_trades().values():
        log.info('成交记录：' + str(_trade))
    log.info('一天结束 ##############################################################')


def get_CCFX_end_date(future_code):
    return get_security_info(future_code).end_date


def _chunked(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


def _get_last_completed_trade_day(today_date):
    tds = list(get_trade_days(end_date=today_date, count=2))
    if not tds:
        return None
    if tds[-1] == today_date:
        return tds[-2] if len(tds) >= 2 else None
    return tds[-1]


def _get_all_a_stocks(as_of_date):
    return list(get_all_securities(types=['stock'], date=as_of_date).index)


def _fetch_daily_closes(securities, end_date, count, chunk_size):
    frames = []
    for chunk in _chunked(securities, chunk_size):
        df = get_price(chunk, count=count, end_date=end_date, frequency='daily', fields=['close'],
                       skip_paused=True, panel=False)
        if df is not None and len(df) > 0:
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else None


def _calc_breadth_ma5_last_two_days(end_trade_day):
    trade_days = list(get_trade_days(end_date=end_trade_day, count=g.breadth_lookback_days))
    if len(trade_days) < g.breadth_lookback_days:
        return None, None
    stocks = _get_all_a_stocks(end_trade_day)
    if not stocks:
        return None, None
    prices = _fetch_daily_closes(stocks, end_date=end_trade_day, count=g.breadth_lookback_days,
                                 chunk_size=g.breadth_price_chunk_size)
    if prices is None or len(prices) == 0:
        return None, None
    prices = prices.dropna(subset=['close']).sort_values(['code', 'time'])
    prices['prev_close'] = prices.groupby('code')['close'].shift(1)
    prices['up'] = prices['close'] > prices['prev_close']
    upcount_by_day = prices.groupby('time')['up'].sum()
    up_counts = [int(upcount_by_day.get(d, 0)) for d in trade_days[1:]]
    if len(up_counts) < 6:
        return None, None
    ma5_prev_prev = sum(up_counts[0:5]) / 5.0
    ma5_prev = sum(up_counts[1:6]) / 5.0
    return ma5_prev, ma5_prev_prev
