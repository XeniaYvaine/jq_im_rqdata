# ATR突破做空策略：仅做空，不做多
from jqdata import *
from jqlib.technical_analysis import *
import pandas as pd
from scipy.stats import percentileofscore
from MyTT import *
import logging
import warnings
warnings.filterwarnings("ignore")


def initialize(context):
    set_option("avoid_future_data", True)
    set_parameters(context)
    set_benchmark('000300.XSHG')
    set_option('use_real_price', True)
    log.set_level('order', 'error')
    log.info('初始函数开始运行且全局只运行一次')

    ### 期货相关设定 ###
    set_subportfolios([SubPortfolioConfig(cash=context.portfolio.starting_cash, type='index_futures')])
    set_order_cost(OrderCost(open_commission=0.000023, close_commission=0.000023, close_today_commission=0.000023), type='index_futures')
    set_option('futures_margin_rate', 0.15)
    set_slippage(StepRelatedSlippage(2))

    g.benchmark = '000852.XSHG'
    g.type_ = 'IM'
    g.minutes = '1m'
    g.IF_current_month = get_future_contracts(g.type_)[0]

    run_daily(market_change, time='09:30', reference_security='IF8888.CCFX')
    run_daily(market_open, time='09:28', reference_security='IF8888.CCFX')
    run_daily(market_run, time='every_bar', reference_security='IF8888.CCFX')


def set_parameters(context):
    g.N = 3   # 日线ATR参数
    g.k = 0.5 # 上下轨比例
    g.sloss = 0.25  # 止损
    g.sprofit = 0.5  # 止盈
    g.earn_price_short = 0  # 记录空收益最低价


def market_change(context):
    log.info('函数运行时间(market_change)：'+str(context.current_dt.time()))
    code = get_future_contracts(g.type_)[0]
    de_day = get_CCFX_end_date(code)
    if context.current_dt.date() == de_day:
        g.IF_next_month = get_future_contracts(g.type_)[1]
        need_change = move_month(context, pindex=0)


def market_open(context):
    g.upper_line, g.lower_line, g.atr = ATR_CHANGE(context, g.N, g.k)
    g.today_open_count = 0  # 当日开仓次数，每日开盘重置


def market_run(context):
    if '0930' < context.current_dt.strftime('%H%M') < '1455':
        short_closeable_amount = len(list(context.portfolio.short_positions.values()))

        close_list = get_price(g.benchmark, end_date=context.current_dt, count=2, frequency='1m', fields=['close'], skip_paused=False, fq='pre', panel=False, fill_paused=True)['close']
        pre_close = close_list.iloc[0]
        last_price = close_list.iloc[1]

        # 14:54 若当日开仓次数为0则强制开仓一次，保证每天保底一次开仓
        if context.current_dt.strftime('%H%M') == '1454' and getattr(g, 'today_open_count', 0) == 0 and short_closeable_amount == 0:
            order_target(g.IF_current_month, 1, side='short')
            log.info('14:54保底开空仓')
            g.earn_price_short = last_price
            g.today_open_count += 1

        # 当前收盘价突破下轨，则开空（仅做空策略：无多仓，不反手）
        elif last_price < g.lower_line and pre_close >= g.lower_line:
            if short_closeable_amount == 0:
                order_target(g.IF_current_month, 1, side='short')
                log.info('开空仓')
                g.earn_price_short = last_price
                g.today_open_count = getattr(g, 'today_open_count', 0) + 1

        # 空：止损或止盈
        if short_closeable_amount != 0:
            short_positions = context.portfolio.short_positions[g.IF_current_month]
            avg_cost = short_positions.avg_cost
            last_price = short_positions.price

            # 记录动态最低价
            if last_price < g.earn_price_short:
                g.earn_price_short = last_price

            # 止损
            if last_price - avg_cost >= g.sloss * g.atr:
                order_target(g.IF_current_month, 0, side='short')
                log.info('止损平空仓')
                g.earn_price_short = 0

            # 动态止盈
            if (last_price < avg_cost) and (g.earn_price_short - last_price <= -g.sprofit * g.atr):
                order_target(g.IF_current_month, 0, side='short')
                log.info('动态止盈平空仓')
                g.earn_price_short = 0

    # 14:55 收盘前平空仓
    if context.current_dt.strftime('%H%M') >= '1455':
        short_closeable_amount = len(list(context.portfolio.short_positions.values()))
        if short_closeable_amount != 0:
            order_target(g.IF_current_month, 0, side='short')
            log.info('平空仓')
            g.earn_price_short = 0


def ATR_CHANGE(context, N, k):
    datas = get_price(g.benchmark, end_date=context.previous_date, count=60, frequency='1d', fields=['high', 'low', 'close'], skip_paused=False, fq='pre', panel=False, fill_paused=True)
    HIGH = datas['high']
    LOW = datas['low']
    CLOSE = datas['close']
    MTR = MAX(MAX((HIGH-LOW), ABS(REF(CLOSE, 1)-HIGH)), ABS(REF(CLOSE, 1)-LOW))
    ATR = SMA(MTR, N)
    ATR = pd.Series(ATR, index=CLOSE.index)
    y_close = CLOSE.iloc[-1]
    upper_line = y_close + k * ATR.iloc[-1]
    lower_line = y_close - k * ATR.iloc[-1]
    return upper_line, lower_line, ATR.iloc[-1]


def after_market_close(context):
    log.info(str('盘后函数运行时间(after_market_close):'+str(context.current_dt.time())))
    trades = get_trades()
    for _trade in trades.values():
        log.info('成交记录：'+str(_trade))
    log.info('一天结束')
    log.info('##############################################################')


def get_CCFX_end_date(future_code):
    return get_security_info(future_code).end_date


def move_month(context, pindex=0):
    long_p = context.subportfolios[pindex].long_positions
    short_p = context.subportfolios[pindex].short_positions
    need_change = {'long': {}, 'short': {}}
    for future in long_p:
        today_dominant = g.IF_next_month
        log.error('%s遇到结算日,提前切换主力' % future)
        if future != today_dominant:
            try:
                order_ = order_target(future, 0, side='long', pindex=pindex)
                order_target(today_dominant, order_.amount, side='long', pindex=pindex)
                print("多方切换到下月主力合约：{}".format(today_dominant))
            except:
                log.error('标的 %s 切换 %s 失败' % (future, today_dominant))
            need_change['long'][future] = today_dominant
    for future in short_p:
        today_dominant = g.IF_next_month
        log.error('%s遇到结算日,提前切换主力' % future)
        if future != today_dominant:
            try:
                order_ = order_target(future, 0, side='short', pindex=pindex)
                order(today_dominant, order_.amount, side='short', pindex=pindex)
                print("空方切换到下月主力合约：{}".format(today_dominant))
            except:
                log.error('标的 %s 切换 %s 失败' % (future, today_dominant))
            need_change['short'][future] = today_dominant
    g.IF_current_month = g.IF_next_month
    return need_change
