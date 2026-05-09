# 趋势做空策略：与 trend_long_strategy 对应的做空版本，顺势做空 + 日内高点回撤止盈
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
    # 择时（做空）：全A上涨家数 MA5 连续两日 > 3200 时，隔天 09:30 直接开空，持有到 14:55
    g.breadth_ma5_threshold_short = 3200
    g.breadth_lookback_days = 7
    g.breadth_price_chunk_size = 800

    # 做空持仓管理：更高盈亏比/更少亏损单
    g.hard_stop_atr_mult_short = 2.0       # 初始硬止损
    g.trail_stop_atr_mult_short = 3.0      # 低点上移后的跟踪止损（让利润奔跑）
    g.be_trigger_atr = 1.2                 # 浮盈达到该ATR后，止损抬到保本（减少回吐成亏）

    # 开仓过滤：避免追空（跌太多后容易反弹）
    g.max_chase_atr = 1.6                  # mid_ma - close 超过该ATR则不追空

    # 降低交易次数
    g.daily_short_max = 1


def before_market_open(context):
    if (not hasattr(g, 'daily_short_count_date')) or (g.daily_short_count_date != context.current_dt.date()):
        g.daily_short_count_date = context.current_dt.date()
        g.daily_short_count = 0
        g.daily_short_max = getattr(g, 'daily_short_max', 1)
        g.force_hold_today = False
        g.force_hold_date = None

    g.breadth_force_short_today = False
    try:
        end_trade_day = _get_last_completed_trade_day(context.current_dt.date())
        if end_trade_day is not None:
            up_ma5_prev, up_ma5_prev_prev = _calc_breadth_ma5_last_two_days(end_trade_day)
            if (up_ma5_prev is not None) and (up_ma5_prev_prev is not None):
                if (up_ma5_prev > g.breadth_ma5_threshold_short) and (up_ma5_prev_prev > g.breadth_ma5_threshold_short):
                    g.breadth_force_short_today = True
    except Exception:
        g.breadth_force_short_today = False

    g.IF_current_month = get_future_contracts(g.variety)[0]
    g.IF_next_month = get_future_contracts(g.variety)[1]


def market_open(context):

    if not hasattr(g, 'daily_short_count'):
        g.daily_short_count = 0
        g.daily_short_count_date = context.current_dt.date()
        g.daily_short_max = getattr(g, 'daily_short_max', 1)
    elif g.daily_short_count_date != context.current_dt.date():
        g.daily_short_count_date = context.current_dt.date()
        g.daily_short_count = 0
        g.daily_short_max = getattr(g, 'daily_short_max', 1)

    IF_current_month = g.IF_current_month
    if not hasattr(g, 'entry_price'):
        g.entry_price = None
        g.stop_price = None
        g.lowest_low_since_entry = None
        g.break_even_armed = False

    end_data = get_CCFX_end_date(IF_current_month)
    current_time_str = context.current_dt.strftime("%H%M")
    if (context.current_dt.date() == end_data) and current_time_str == '0930':
        IF_current_month = g.IF_next_month

    short_position = None
    for sec, pos in context.portfolio.short_positions.items():
        if sec == IF_current_month:
            short_position = pos
            break

    if current_time_str == '0930' and getattr(g, 'breadth_force_short_today', False):
        if (short_position is None or short_position.total_amount == 0) and (g.daily_short_count < g.daily_short_max):
            order(IF_current_month, 1, side='short')
            g.daily_short_count += 1
            g.force_hold_today = True
            g.force_hold_date = context.current_dt.date()
        g.breadth_force_short_today = False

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
        tr = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1])
        )
        trs.append(tr)
    atr = sum(trs[-30:]) / float(len(trs[-30:])) if len(trs) >= 30 else sum(trs) / float(len(trs))

    # 下跌趋势：短 < 中 < 长（放宽为直接比较，不再乘 0.999，避免几乎无信号）
    strong_downtrend = (short_ma < mid_ma) and (mid_ma < long_ma)

    # 14:54 兜底开仓（硬性条件）：当日尚未开过仓则必须开空 1 次，保证日内最低开仓次数为 1
    if current_time_str == '1454':
        has_pos = (short_position is not None and short_position.total_amount > 0)
        if g.daily_short_count == 0:
            if has_pos:
                g.daily_short_count = 1
            else:
                if g.daily_short_count < g.daily_short_max:
                    order(IF_current_month, 1, side='short')
                    g.daily_short_count += 1

    if current_time_str == '1455':
        if short_position is not None and short_position.total_amount > 0:
            order_target(IF_current_month, 0, side='short')
            g.entry_price = None
            g.stop_price = None
            g.lowest_low_since_entry = None
            g.break_even_armed = False
        return

    if short_position is not None and short_position.total_amount > 0:
        if getattr(g, 'force_hold_today', False) and getattr(g, 'force_hold_date', None) == context.current_dt.date():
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

        # 盈利保护：浮盈达到阈值后，止损抬到保本（减少回吐成亏的次数）
        rundown = g.entry_price - last_close
        if (not g.break_even_armed) and (rundown >= g.be_trigger_atr * atr):
            g.break_even_armed = True
        if g.break_even_armed:
            g.stop_price = min(g.stop_price, g.entry_price)

        # 跟踪止损：从“入场以来最低点”向上回撤达到 N*ATR 则平仓（让盈利单尽量跑）
        trail_stop = g.lowest_low_since_entry + g.trail_stop_atr_mult_short * atr
        # 只允许止损下移（对空头：价格下行时，trail_stop 会下移），不允许上移导致更紧
        g.stop_price = min(g.stop_price, trail_stop)

        trend_reversal = (mid_ma > long_ma) and (last_close > long_ma)

        if (last_close >= g.stop_price) or trend_reversal:
            order_target(IF_current_month, 0, side='short')
            g.entry_price = None
            g.stop_price = None
            g.lowest_low_since_entry = None
            g.break_even_armed = False
        return

    if short_position is None or short_position.total_amount == 0:
        # 放宽：用 12 根 K 线最低价做跌破参考（比 20 根更易触发），并增加 3 连阴动量开仓
        lookback = 12
        if len(lows) < lookback + 1:
            return
        prev_low = min(lows[-(lookback + 1):-1])
        if not ('0935' <= current_time_str <= '1430'):
            return
        # 条件1：向下突破近期低点（当前 bar 最低与收盘均跌破前 lookback 根最低）
        breakdown = (lows[-1] < prev_low) and (last_close < prev_low)
        # 条件2：3 连阴且收盘在中线下方（下跌动量）
        momentum3 = (len(closes) >= 4) and (closes[-1] < closes[-2] < closes[-3]) and (last_close < mid_ma)
        # 防追空：跌离中线太远不追
        not_chasing = (mid_ma - last_close) <= (g.max_chase_atr * atr)
        if strong_downtrend and not_chasing and (breakdown or momentum3):
            if g.daily_short_count < g.daily_short_max:
                order(IF_current_month, 1, side='short')
                g.daily_short_count += 1


def after_market_close(context):
    log.info(str('函数运行时间(after_market_close):' + str(context.current_dt.time())))
    trades = get_trades()
    for _trade in trades.values():
        log.info('成交记录：' + str(_trade))
    log.info('一天结束')
    log.info('##############################################################')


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
    df = get_all_securities(types=['stock'], date=as_of_date)
    return list(df.index)


def _fetch_daily_closes(securities, end_date, count, chunk_size):
    frames = []
    for chunk in _chunked(securities, chunk_size):
        df = get_price(chunk, count=count, end_date=end_date, frequency='daily', fields=['close'],
                       skip_paused=True, panel=False)
        if df is not None and len(df) > 0:
            frames.append(df)
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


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

    prices = prices.dropna(subset=['close'])
    prices = prices.sort_values(['code', 'time'])
    prices['prev_close'] = prices.groupby('code')['close'].shift(1)
    prices['up'] = prices['close'] > prices['prev_close']

    upcount_by_day = prices.groupby('time')['up'].sum()

    up_counts = []
    for day in trade_days[1:]:
        up_counts.append(int(upcount_by_day.get(day, 0)))

    if len(up_counts) < 6:
        return None, None

    ma5_prev_prev = sum(up_counts[0:5]) / 5.0
    ma5_prev = sum(up_counts[1:6]) / 5.0
    return ma5_prev, ma5_prev_prev
