# 导入函数库
from jqdata import *
from jqlib.technical_analysis import *
from datetime import *
import time
from decimal import Decimal
from MyTT import *

## 初始化函数，设定基准等等
def initialize(context):
    #参数
    get_canshu(context)
    # 设定上证指数作为基准
    set_benchmark('000300.XSHG')
    # 开启动态复权模式(真实价格)
    set_option('use_real_price', True)

    log.info('初始函数开始运行且全局只运行一次')
    ### 期货相关设定 ###
    # 设定账户为金融账户
    set_subportfolios([SubPortfolioConfig(cash=context.portfolio.starting_cash, type='index_futures')])
    # 期货类每笔交易时的手续费是：买入时万分之0.23,卖出时万分之0.23,平今仓为万分之23
    set_order_cost(OrderCost(open_commission=0.000023, close_commission=0.000023,close_today_commission=0.000023), type='index_futures')
    # 设定保证金比例
    set_option('futures_margin_rate', 0.15)

    # 设置期货交易的滑点
    set_slippage(StepRelatedSlippage(2))
      # 开盘运行
    run_daily( before_market_open, time='09:30', reference_security=g.reference)
      # 盘中每分钟运行一次
    run_daily(market_open, time='every_bar', reference_security=g.reference)

def get_canshu(context):
    g.unit='1m'                     #数据运行周期
    g.flag = True                   #开平仓标记
    g.reference = "000852.XSHG"     #分析参考标的
    g.long_short = 'long'
    g.counts = 0
    # 盈亏比优化参数（仅开平仓逻辑）
    g.atr_period = 20              # ATR周期
    g.stop_atr_mult = 1.5          # 止损 = 1.5*ATR（替代固定30点）
    g.take_profit_atr_mult = 3.0    # 止盈 = 3*ATR（盈亏比约2:1）
    g.breakeven_atr_mult = 1.0      # 浮盈达到1*ATR后止损上移至保本


## 开盘前运行函数
def before_market_open(context):
    g.IM_current_month = get_future_contracts('IM')[0]
    # 获取下月沪深300指数期货合约
    g.IM_next_month = get_future_contracts('IM')[1]
    g.counts = 0
    # 获取当月合约交割日期
    end_data = get_CCFX_end_date(g.IM_current_month)
    #如果当日是交割日，并且没有平仓，那么先平仓，后开次月仓
    if context.current_dt.date() == end_data:
        if not g.flag:
            log.info("--交割日先平仓后重新开仓--" )
            log.info(g.IM_current_month)
            # 平仓当月合约
            order_target(g.IM_current_month, 0, side=g.long_short)
            # 开仓下月合约
            order(g.IM_next_month, 1, side=g.long_short)

        g.IM_current_month = g.IM_next_month

## 开盘时运行函数
def market_open(context):
    #当前运行时间
    current_time = context.current_dt
    IM_current_month = g.IM_current_month
    #下月合约
    IM_next_month = g.IM_next_month
    # 分析- 沪深300指数
    reference = g.reference

    df = get_price(g.reference,count=240,end_date=current_time, frequency=g.unit, fields=['close','high','low','open'], skip_paused=False, fq='pre')
    close = df.close.values
    rsi = RSI(close,6)
    high = df.high.values
    low = df.low.values
    open_ = df.open.values
    ma60 = MA(close,60)
    exp1,exp2 = EXPMA(close)
    dif,dea,macd = MACD(close)

    # 计算ATR（用于止损/止盈，提升盈亏比）
    atr = _calc_atr(high, low, close, g.atr_period)
    if atr is None or atr <= 0:
        atr = 30.0  # 回退默认

    if current_time.strftime("%H%M") < '1455':
        # ---------- 09:31 开仓（逻辑不变） ----------
        if current_time.strftime("%H%M") == '0931':
            if g.flag and g.counts <=1 and macd[-1] > 0 and open_[-1] - close[-2] < 30 and (exp1[-1] > exp2[-1] or CROSS(exp1,exp2)[-1]):
                current_data  = get_current_data()
                high_limit = current_data[IM_current_month].high_limit
                last_price  = current_data[IM_current_month].last_price
                low_limit = current_data[IM_current_month].low_limit
                if last_price != high_limit and last_price != low_limit:
                    orders = order(IM_current_month, 1, side=g.long_short)
                    g.counts += 1
                    g.flag = False
                    # 记录入场价与入场时ATR，用于后续止损/止盈
                    g.entry_price = last_price
                    g.entry_atr = atr

        # ---------- 持仓时的平仓逻辑（优化盈亏比） ----------
        if not g.flag:
            pos = context.portfolio.long_positions.get(IM_current_month)
            if pos is not None and pos.total_amount > 0:
                price = pos.price
                avg_cost = pos.avg_cost
                # 入场后首次用 avg_cost 和 入场ATR 确定止损/止盈
                entry_p = getattr(g, 'entry_price', avg_cost)
                entry_atr_val = getattr(g, 'entry_atr', atr)
                stop_dist = g.stop_atr_mult * entry_atr_val
                profit_dist = g.take_profit_atr_mult * entry_atr_val
                stop_price = entry_p - stop_dist
                take_profit_price = entry_p + profit_dist

                # 保本：浮盈达到 breakeven_atr_mult*ATR 后，止损上移至保本
                if (price - entry_p) >= g.breakeven_atr_mult * entry_atr_val:
                    stop_price = max(stop_price, entry_p)

                # 1) 止损（ATR 替代固定 30 点）
                if price <= stop_price:
                    current_data = get_current_data()
                    high_limit = current_data[IM_current_month].high_limit
                    last_price = current_data[IM_current_month].last_price
                    low_limit = current_data[IM_current_month].low_limit
                    if last_price != high_limit and last_price != low_limit:
                        orders = order_target(IM_current_month, 0, side=g.long_short)
                        g.flag = True
                        log.info("ATR止损平仓 price=%.2f stop=%.2f" % (price, stop_price))
                    # 下面不再执行
                # 2) 止盈（固定盈亏比）
                elif price >= take_profit_price:
                    current_data = get_current_data()
                    high_limit = current_data[IM_current_month].high_limit
                    last_price = current_data[IM_current_month].last_price
                    low_limit = current_data[IM_current_month].low_limit
                    if last_price != high_limit and last_price != low_limit:
                        orders = order_target(IM_current_month, 0, side=g.long_short)
                        g.flag = True
                        log.info("止盈平仓 price=%.2f target=%.2f" % (price, take_profit_price))
                # 3) 原逻辑：14 点后 EXPMA 死叉平仓
                elif context.current_dt.hour >= 14 and CROSS(exp2,exp1)[-1]:
                    current_data  = get_current_data()
                    high_limit = current_data[IM_current_month].high_limit
                    last_price  = current_data[IM_current_month].last_price
                    low_limit = current_data[IM_current_month].low_limit
                    if last_price != high_limit and last_price != low_limit:
                        orders = order_target(IM_current_month, 0, side=g.long_short)
                        g.flag = True

    # ---------- 14:55 当日未开过仓则强制开一单（逻辑不变） ----------
    if current_time.strftime("%H%M") == '1455' and g.counts == 0 and g.flag:
        current_data  = get_current_data()
        high_limit = current_data[IM_current_month].high_limit
        last_price  = current_data[IM_current_month].last_price
        low_limit = current_data[IM_current_month].low_limit
        if last_price != high_limit and last_price != low_limit:
            orders = order(IM_current_month, 1, side=g.long_short)
            g.flag = False
            g.entry_price = last_price
            g.entry_atr = atr
            print('今日开仓次数不足1需下单')

    # ---------- 14:55 及以后 日内平仓（逻辑不变） ----------
    if current_time.strftime("%H%M") >= '1455':
        if not g.flag:
            current_data  = get_current_data()
            high_limit = current_data[IM_current_month].high_limit
            last_price  = current_data[IM_current_month].last_price
            low_limit = current_data[IM_current_month].low_limit
            if last_price != high_limit and last_price != low_limit:
                orders = order_target(IM_current_month, 0, side=g.long_short)
                g.flag = True
                log.info("===1455日内平仓===")


def _calc_atr(high, low, close, period):
    """用 high/low/close 计算 ATR，返回最新一根的 ATR 值。"""
    n = len(close)
    if n < period + 1:
        return None
    tr_list = []
    for i in range(1, n):
        tr = max(
            high[i] - low[i],
            abs(high[i] - close[i-1]),
            abs(low[i] - close[i-1])
        )
        tr_list.append(tr)
    if len(tr_list) < period:
        return None
    # 简单移动平均
    atr = sum(tr_list[-period:]) / float(period)
    return atr


########################## 获取期货合约信息，请保留 #################################
# 获取金融期货合约到期日
def get_CCFX_end_date(future_code):
    # 获取金融期货合约到期日
    return get_security_info(future_code).end_date
