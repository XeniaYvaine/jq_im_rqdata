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
    # 择时：全A上涨家数 MA5 连续两日 < 阈值，则隔天开盘强制开仓，持有到 14:55
    g.breadth_ma5_threshold = 2000
    g.breadth_lookback_days = 7           # 取 7 个交易日 close，可得到 6 个“上涨家数”
    g.breadth_price_chunk_size = 800      # 分批取价，避免一次请求过多标的

    # 持仓退出：根据“入场以来最高价的回撤幅度”止盈（更适合单边趋势让利润奔跑）
    # 回撤阈值 = max(ATR倍数, 百分比倍数)；同时要求先有一定幅度的浮盈后才启用该止盈
    g.tp_drawdown_atr_mult = 4.0
    g.tp_drawdown_pct = 0.006
    g.tp_min_runup_atr = 1.8
    # True=空仓可开仓，False=已持有多仓（开平仓状态由本变量维护，不用 long_positions 做分支判断）
    g.flag = True


def before_market_open(context):
    # 每日开仓次数计数重置
    if (not hasattr(g, 'daily_open_count_date')) or (g.daily_open_count_date != context.current_dt.date()):
        g.daily_open_count_date = context.current_dt.date()
        g.daily_open_count = 0
        # 控制日内最多开仓次数（从 5 次下调到 3 次，降低交易频率）
        g.daily_open_max = 3
        # 每日强制持有标记重置
        g.force_hold_today = False
        g.force_hold_date = None

    # 计算“隔天开盘强制开仓”信号：最近两天 breadth MA5 均低于阈值
    g.breadth_force_open_today = False
    try:
        end_trade_day = _get_last_completed_trade_day(context.current_dt.date())
        if end_trade_day is not None:
            ma5_prev, ma5_prev_prev = _calc_breadth_ma5_last_two_days(end_trade_day)
            if (ma5_prev is not None) and (ma5_prev_prev is not None):
                if (ma5_prev < g.breadth_ma5_threshold) and (ma5_prev_prev < g.breadth_ma5_threshold):
                    g.breadth_force_open_today = True
    except Exception:
        # 择时失败时不影响主策略
        g.breadth_force_open_today = False

    g.IF_current_month = get_future_contracts(g.variety)[0]
    g.IF_next_month = get_future_contracts(g.variety)[1]
    # 与真实持仓对齐 g.flag：该品种下任一张多仓都算持仓（不能只看 g.IF_current_month，否则交割日开在次月会误判空仓）
    g.flag = not _any_variety_long(context, g.variety)


def market_open(context):

    if not hasattr(g, 'flag'):
        g.flag = True

    # 确保日内开仓计数器存在且按日期重置
    if not hasattr(g, 'daily_open_count'):
        g.daily_open_count = 0
        g.daily_open_count_date = context.current_dt.date()
        g.daily_open_max = 3
    elif g.daily_open_count_date != context.current_dt.date():
        g.daily_open_count_date = context.current_dt.date()
        g.daily_open_count = 0
        g.daily_open_max = 3

    IF_current_month = g.IF_current_month
    if not hasattr(g, 'entry_price'):
        g.entry_price = None
        g.stop_price = None
        g.take_profit = None
        # 用于趋势行情中“让利润奔跑”的跟踪止损
        g.highest_high_since_entry = None

    end_data = get_CCFX_end_date(IF_current_month)
    current_time_str = context.current_dt.strftime("%H%M")
    if (context.current_dt.date() == end_data) and current_time_str == '0930':
        # 交割日 09:30 用次月合约交易，必须写回 g，否则后续 bar 仍用旧主力，会在另一合约上再开一手
        IF_current_month = g.IF_next_month
        g.IF_current_month = IF_current_month
        contracts = get_future_contracts(g.variety)
        try:
            idx = contracts.index(g.IF_current_month)
            g.IF_next_month = contracts[idx + 1] if idx + 1 < len(contracts) else g.IF_current_month
        except ValueError:
            g.IF_next_month = contracts[1] if len(contracts) > 1 else contracts[0]

    # 若满足“连续两天 breadth MA5 < 阈值”，则隔天 09:30 开盘强制开仓，并持有到 14:55
    if current_time_str == '0930' and getattr(g, 'breadth_force_open_today', False):
        if g.flag and (g.daily_open_count < g.daily_open_max) and (not _any_variety_long(context, g.variety)):
            order(IF_current_month, 1, side='long')
            g.daily_open_count += 1
            g.flag = False
            g.IF_current_month = IF_current_month
            g.force_hold_today = True
            g.force_hold_date = context.current_dt.date()
        # 只触发一次，避免同一分钟重复下单
        g.breadth_force_open_today = False

    # K线标的：空仓用 IF_current_month；持仓必须用实际持仓合约（与交割日换月、g 对齐一致）
    IF_for_bars = IF_current_month
    trade_sec = IF_current_month
    if not g.flag:
        trade_sec, _pos = _resolve_variety_long(context, IF_current_month, g.variety)
        if _pos is None or _pos.total_amount == 0:
            g.flag = True
            g.entry_price = None
            g.stop_price = None
            g.take_profit = None
            g.highest_high_since_entry = None
            trade_sec = IF_current_month
        else:
            IF_for_bars = trade_sec

    bars = get_bars(IF_for_bars, count=60, unit=g.unit, fields=['high', 'low', 'close'])
    closes = list(bars['close'])
    highs = list(bars['high'])
    lows = list(bars['low'])

    if len(closes) < 20:
        return

    last_close = closes[-1]
    # 多级均线，用于更严格的趋势过滤（参考交易信号文件多数为顺势日内波段）
    short_ma = sum(closes[-5:]) / 5.0                    # 近 5 根，代表短期动量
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
    # 波动率用更长窗口，降低噪声
    atr = sum(trs[-30:]) / float(len(trs[-30:])) if len(trs) >= 30 else sum(trs) / float(len(trs))

    # 趋势强度判断：要求短 > 中 > 长，且层层抬升一定幅度
    strong_trend = (
        (short_ma > mid_ma * 1.001) and
        (mid_ma > long_ma * 1.001)
    )

    # 14:54 兜底开仓：若当日尚未开过仓，则必须保证至少开仓 1 次（回测要求）
    if current_time_str == '1454':
        if g.daily_open_count == 0:
            if not g.flag:
                # 若已有持仓但计数仍为 0，修正为 1，避免误判“当日未开仓”
                g.daily_open_count = 1
            else:
                # 无论趋势强弱，兜底开一笔，保证每个交易日最低开仓次数为 1
                if (g.daily_open_count < g.daily_open_max) and (not _any_variety_long(context, g.variety)):
                    order(IF_current_month, 1, side='long')
                    g.daily_open_count += 1
                    g.flag = False
                    g.IF_current_month = IF_current_month
        # 不 return，允许 14:55 强平等后续逻辑继续执行

    # 日内最多持仓管理与强平（平掉该品种下所有多仓，避免双合约只平一手）
    if current_time_str == '1455':
        if not g.flag or _any_variety_long(context, g.variety):
            for sec, pos in list(context.portfolio.long_positions.items()):
                if pos.total_amount > 0 and str(sec).startswith(g.variety):
                    order_target(sec, 0, side='long')
            g.flag = True
            g.entry_price = None
            g.stop_price = None
            g.take_profit = None
            g.highest_high_since_entry = None
        return

    if not g.flag:
        # trade_sec / IF_for_bars 已在前面解析；此处再次确认持仓
        long_position = _resolve_variety_long(context, IF_current_month, g.variety)[1]
        if long_position is None or long_position.total_amount == 0:
            g.flag = True
            g.entry_price = None
            g.stop_price = None
            g.take_profit = None
            g.highest_high_since_entry = None
            return
        # 若为 breadth 择时强制开仓，则日内持有到 14:55，不做中途止盈止损/趋势反转退出
        if getattr(g, 'force_hold_today', False) and getattr(g, 'force_hold_date', None) == context.current_dt.date():
            return

        if g.entry_price is None:
            g.entry_price = long_position.avg_cost
            # 初始止损偏宽一些，避免强趋势里被第一波回撤洗出
            g.stop_price = g.entry_price - 2.0 * atr
            # 不使用固定止盈（由“日内高点回撤幅度”止盈）
            g.take_profit = None
            g.highest_high_since_entry = highs[-1]

        # 更新“入场以来最高价”，并据此抬升止损（Chandelier Exit）
        if g.highest_high_since_entry is None:
            g.highest_high_since_entry = highs[-1]
        else:
            g.highest_high_since_entry = max(g.highest_high_since_entry, highs[-1])

        # 止盈：当出现“从入场以来最高价回撤”且回撤幅度达到阈值时，获利了结（趋势行情更不易过早下车）
        runup = g.highest_high_since_entry - g.entry_price
        drawdown = g.highest_high_since_entry - last_close
        dd_threshold = max(g.tp_drawdown_atr_mult * atr, g.highest_high_since_entry * g.tp_drawdown_pct)
        take_profit_by_drawdown = (runup >= g.tp_min_runup_atr * atr) and (drawdown >= dd_threshold)

        # 趋势反转退出：只有中线走弱且收盘跌破长线时才退出
        trend_reversal = (mid_ma < long_ma) and (last_close < long_ma)

        if (last_close <= g.stop_price) or take_profit_by_drawdown or trend_reversal:
            order_target(trade_sec, 0, side='long')
            g.flag = True
            g.entry_price = None
            g.stop_price = None
            g.take_profit = None
            g.highest_high_since_entry = None
        return

    if g.flag:
        if _any_variety_long(context, g.variety):
            g.flag = False
            return
        # 注意：原来写成 max(highs[-20:]) 会包含“当前bar的high”，而 close 永远不可能 > 自己bar的high
        # 这会导致几乎永远没有开仓信号。应使用“前20根bar”的最高价做突破参考（不含当前bar）。
        if len(highs) < 21:
            return
        prev_20_high = max(highs[-21:-1])
        # 只在 09:35~14:30 之间寻找日内波段机会
        if not ('0935' <= current_time_str <= '1430'):
            return
        # 趋势要求更严格：强趋势且向上突破最近 20 根的高点
        if strong_trend and (highs[-1] > prev_20_high) and (last_close > prev_20_high):
            if g.daily_open_count < g.daily_open_max:
                order(IF_current_month, 1, side='long')
                g.daily_open_count += 1
                g.flag = False
                g.IF_current_month = IF_current_month


def after_market_close(context):
    log.info(str('函数运行时间(after_market_close):' + str(context.current_dt.time())))
    trades = get_trades()
    for _trade in trades.values():
        log.info('成交记录：' + str(_trade))
    log.info('一天结束')
    log.info('##############################################################')


def get_CCFX_end_date(future_code):
    return get_security_info(future_code).end_date


def _any_variety_long(context, variety):
    """该品种（如 IM）是否已有任一合约的多仓。"""
    for sec, pos in context.portfolio.long_positions.items():
        if pos.total_amount > 0 and str(sec).startswith(variety):
            return True
    return False


def _resolve_variety_long(context, primary, variety):
    """优先匹配 primary；否则取该品种任意一张多仓。返回 (合约代码, position) 或 (None, None)。"""
    for sec, pos in context.portfolio.long_positions.items():
        if sec == primary and pos.total_amount > 0:
            return sec, pos
    for sec, pos in context.portfolio.long_positions.items():
        if pos.total_amount > 0 and str(sec).startswith(variety):
            return sec, pos
    return None, None


def _chunked(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


def _get_last_completed_trade_day(today_date):
    """返回最近一个已完成的交易日（通常为昨日；若 today 不是交易日则为最近交易日）。"""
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
    """
    计算“上涨家数”的 5 日均线在最近两天（已完成交易日）上的值。
    返回 (ma5_prev_day, ma5_prev_prev_day)，若数据不足则返回 (None, None)。
    """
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

    # 生成最近 6 天（不含首日）的“上涨家数”序列，按交易日对齐
    up_counts = []
    for day in trade_days[1:]:
        up_counts.append(int(upcount_by_day.get(day, 0)))

    if len(up_counts) < 6:
        return None, None

    # 5 日均线：
    # - 倒数第二个交易日（trade_days[-2]）对应 up_counts[0:5]
    # - 倒数第一个交易日（trade_days[-1]）对应 up_counts[1:6]
    ma5_prev_prev = sum(up_counts[0:5]) / 5.0
    ma5_prev = sum(up_counts[1:6]) / 5.0
    return ma5_prev, ma5_prev_prev

