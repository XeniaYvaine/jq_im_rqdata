# -*- coding: utf-8 -*-
# 火车轨策略：信号用中证1000，下单 IM 主力。开仓=MA10勾头向上，平仓=MA10下穿MA20。g.side 控制多/空。
# 做空时可开启 K 线过滤；可设点数止损，持仓浮亏超限即平仓，控制单笔亏损（如 9 月 25 日开空 4715→30 日 5612 约 900 点）。
# 支持周期运行控制：1m / 5m / 30m / 1d 灵活切换
from jqdata import *
import numpy as np
import pandas as pd

## 初始化函数，设定基准等等
def initialize(context):
    set_parameters(context)
    set_benchmark(g.index_code)
    set_option('use_real_price', True)
    set_option("avoid_future_data", True)
    # log.set_level('order', 'error')

    ### 期货相关设定 ###
    set_subportfolios([SubPortfolioConfig(cash=context.portfolio.starting_cash, type='index_futures')])
    set_order_cost(OrderCost(open_commission=0.000023, close_commission=0.000023, close_today_commission=0.000023), type='index_futures')
    set_option('futures_margin_rate', 0.15)
    set_slippage(StepRelatedSlippage(2))
    run_daily(before_market_open, time='09:00', reference_security='IM8888.CCFX')
    run_daily(market_open, time='every_bar', reference_security='IM8888.CCFX')

# 参数集中管理函数
def set_parameters(context):
    g.variety = 'IM'
    g.index_code = '000852.XSHG'
    g.ma_short = 10
    g.ma_long = 20
    g.slope_period = 3
    g.slope_thresh = 0
    g.target_lots = 1
    g.flag = True
    # 开仓方向：'long' 多 | 'short' 空
    g.side = 'long'
    # 做空 K 线过滤（仅当 g.side=='short' 时生效）：强势反弹时不开空。5m 下易触发导致开仓少，可试 False 或调大 slope_max/置 0 连续阳
    g.short_filter = True
    g.short_filter_slope_max = 5.0       # MA10 斜率超过此值视为强势反弹，不开空（5m 可调大如 15 或 999 放宽）
    g.short_filter_consecutive_up = 3    # 连续 N 根 K 线收阳则不开空，0 表示不启用
    # 点数止损：持仓浮亏超过该点数则平仓，0 表示不启用。做多=开仓价-现价，做空=现价-开仓价。IM 每点 200 元
    g.stop_loss_points = 200             # 如 200 点约 4 万/手，可酌情 150~300
    # 周期运行控制：'1m' | '5m' | '30m' | '1d'
    g.unit = '1d'
    # 分钟周期放宽：为 True 时在 1m/5m/30m 下用「斜率拐头向上」替代「斜率由≤0 转为>0」，开仓次数会增多
    g.slope_relax_intraday = True

def _should_run_at_this_bar(context):
    """根据 g.unit 判断当前 bar 是否执行交易逻辑（1m 每 bar，5m/30m 整点，1d 每日一次）"""
    unit = getattr(g, 'unit', '1d')
    t = context.current_dt
    minute, hour = t.minute, t.hour
    if unit == '1m':
        return True
    if unit == '5m':
        return minute % 5 == 0 and t.second == 0
    if unit == '30m':
        return minute in (0, 30) and t.second == 0
    if unit == '1d':
        return hour == 9 and minute == 30
    return True

## 开盘前运行函数
def before_market_open(context):
    g.IF_current_month = get_future_contracts(g.variety)[0]
    g.IF_next_month = get_future_contracts(g.variety)[1]

## 开盘时运行函数
def market_open(context):
    IF_current_month = g.IF_current_month
    IF_next_month = g.IF_next_month
    end_data = get_CCFX_end_date(IF_current_month)
    if (context.current_dt.date() == end_data) and context.current_dt.strftime("%H%M") == '0930':
        if not g.flag:
            order_target(IF_current_month, 0, side=g.side)
            order(IF_next_month, g.target_lots, side=g.side)
        IF_current_month = IF_next_month
        g.IF_current_month = IF_next_month

    im = g.IF_current_month
    side = g.side
    # 点数止损：有持仓时每 bar 检查，超限则先平仓
    stop_pts = getattr(g, 'stop_loss_points', 0)
    if stop_pts > 0 and not g.flag:
        pos = context.portfolio.short_positions.get(im) if side == 'short' else context.portfolio.long_positions.get(im)
        if pos is not None and pos.total_amount > 0:
            entry = pos.avg_cost
            try:
                bars = get_price(im, count=1, end_date=context.current_dt, frequency='1m', fields=['close'], panel=False)
                if bars is not None and len(bars) > 0:
                    current = float(bars['close'].iloc[-1])
                    if side == 'short' and (current - entry) >= stop_pts:
                        order_target(im, 0, side=side)
                        g.flag = True
                        log.info('做空止损 开仓价=%.1f 现价=%.1f 亏损点数=%.0f' % (entry, current, current - entry))
                    elif side == 'long' and (entry - current) >= stop_pts:
                        order_target(im, 0, side=side)
                        g.flag = True
                        log.info('做多止损 开仓价=%.1f 现价=%.1f 亏损点数=%.0f' % (entry, current, entry - current))
            except Exception:
                pass

    if not _should_run_at_this_bar(context):
        return

    # frequency 与 g.unit 一致；分钟周期多取一些 K 线，避免样本过少
    end_dt = context.previous_date if g.unit == '1d' else context.current_dt
    need_bars = g.ma_long + g.slope_period + 5
    if g.unit != '1d':
        need_bars = max(need_bars, 60)
    df = get_price(
        g.index_code,
        count=need_bars,
        end_date=end_dt,
        frequency=g.unit,
        fields=['close'],
        skip_paused=False,
        fq='pre',
        panel=False,
    )

    slope_relax = getattr(g, 'slope_relax_intraday', False) and g.unit != '1d'
    if df is not None and len(df) >= g.ma_long + g.slope_period:
        signal, ma_s, ma_l, slope_s = _railway_signal_df(
            df,
            ma_short=g.ma_short,
            ma_long=g.ma_long,
            slope_period=g.slope_period,
            slope_thresh=g.slope_thresh,
            slope_relax=slope_relax,
        )
        side = g.side
        # 多：勾头(signal=1)开多，死叉(signal=-1)平多；空：死叉(-1)开空，勾头(1)平空
        open_signal = 1 if side == 'long' else -1
        close_signal = -1 if side == 'long' else 1
        # 做空时：若开启过滤且处于强势反弹（均线过陡或连续收阳），则本 bar 不开空
        block_short = False
        if g.flag and signal == open_signal and side == 'short' and getattr(g, 'short_filter', False):
            if slope_s > getattr(g, 'short_filter_slope_max', 999):
                block_short = True
            n_up = getattr(g, 'short_filter_consecutive_up', 0)
            if n_up > 0 and _consecutive_up_bars(df['close'], n_up):
                block_short = True
        if g.flag and signal == open_signal and not block_short:
            g.flag = False
            order(im, g.target_lots, side=side)
            log.info('火车轨开%s 1 手 ma_short=%.2f ma_long=%.2f' % ('多' if side == 'long' else '空', ma_s, ma_l))
        elif not g.flag and signal == close_signal:
            g.flag = True
            order_target(im, 0, side=side)
            log.info('火车轨平%s ma_short=%.2f ma_long=%.2f' % ('多' if side == 'long' else '空', ma_s, ma_l))

def _consecutive_up_bars(close_series, n):
    """最近 n 根 K 线是否连续收阳（收盘价逐根上涨）"""
    if n <= 0 or close_series is None or len(close_series) < n:
        return False
    c = close_series.values
    for i in range(len(c) - n, len(c) - 1):
        if c[i + 1] <= c[i]:
            return False
    return True

def _calc_ma_slope(series, period):
    """均线斜率（用最近 period 根 K 线的线性回归斜率近似）"""
    def _slope(x):
        if len(x) < period:
            return np.nan
        idx = np.arange(period)
        slope = np.polyfit(idx, x.values[-period:], 1)[0]
        return slope
    return series.rolling(period).apply(_slope, raw=False)

def _railway_signal_df(d, ma_short=10, ma_long=20, slope_period=3, slope_thresh=0.0, slope_relax=False):
    """DataFrame 方式计算火车轨信号，返回 (signal, ma_short_last, ma_long_last, slope_short_last)。
    slope_relax=True 时：勾头条件改为「斜率拐头向上」(slope_short > slope_short_prev)，开仓更易触发。"""
    if d is None or len(d) < ma_long + slope_period:
        return 0, np.nan, np.nan, np.nan
    d = d[['close']].copy()
    d["ma_short"] = d["close"].rolling(ma_short).mean()
    d["ma_long"] = d["close"].rolling(ma_long).mean()
    d["slope_short"] = _calc_ma_slope(d["ma_short"], slope_period)
    d["slope_short_prev"] = d["slope_short"].shift(1)
    d["ma_short_prev"] = d["ma_short"].shift(1)
    d["ma_long_prev"] = d["ma_long"].shift(1)
    if slope_relax:
        buy_cond = (
            (d["ma_short"] > d["ma_long"]) &
            (d["slope_short"] > d["slope_short_prev"]) &
            (d["ma_short"] > d["ma_long"].shift(1))
        )
    else:
        buy_cond = (
            (d["ma_short"] > d["ma_long"]) &
            (d["slope_short_prev"] <= slope_thresh) &
            (d["slope_short"] > slope_thresh) &
            (d["ma_short"] > d["ma_long"].shift(1))
        )
    sell_cond = (d["ma_short"] < d["ma_long"]) & (d["ma_short_prev"] >= d["ma_long_prev"])
    d["signal"] = 0
    d.loc[buy_cond, "signal"] = 1
    d.loc[sell_cond, "signal"] = -1
    last = d.iloc[-1]
    signal = int(last["signal"])
    ma_s = last["ma_short"]
    ma_l = last["ma_long"]
    slope_s = last["slope_short"]
    return signal, ma_s, ma_l, slope_s

########################## 获取期货合约信息，请保留 #################################
def get_CCFX_end_date(future_code):
    return get_security_info(future_code).end_date
