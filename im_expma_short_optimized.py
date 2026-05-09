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
    g.zft1 = False
    g.long_short = 'short'
    g.counts = 0
    g.jiaochatf = True
    g.non = 0
    g.success = True
    g.close_s = 0
    g.invincible = True
    # 盈亏比优化：记录入场价、保本/跟踪
    g.entry_price = None
    g.breakeven = False
    g.profit_lock_points = 25       # 浮盈超过该点数后启用保本/跟踪
    g.take_profit_points = 50       # 固定止盈点数
    g.cross_confirm = 2.0           # 金叉确认：exp1 需高于 exp2 该值才平仓（过滤假金叉）

## 开盘前运行函数
def before_market_open(context):
    g.IM_current_month = get_future_contracts('IM')[0]
    # 获取下月沪深300指数期货合约
    g.IM_next_month = get_future_contracts('IM')[1]
    g.counts = 0
    g.invincible = True
    g.non = 0
    g.success = True
    g.breakeven = False
    g.entry_price = None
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

    df = get_price(g.reference,count=240,end_date=current_time, frequency=g.unit, fields=['close','high','low'], skip_paused=False, fq='pre')
    close = df.close.values
    rsi = RSI(close,6)
    high = df.high.values
    low = df.low.values
    locomotive = MA(high,15)
    train = MA(low,15)
    PDI, MDI, ADX, ADXR = DMI(close,high,low)
    ma60 = MA(close,60)
    exp1,exp2 = EXPMA(close)

    # ----- 持仓时更新入场价与保本/止盈逻辑（仅开平仓逻辑优化） -----
    pos = context.portfolio.short_positions.get(IM_current_month)
    if pos is not None and pos.total_amount > 0:
        if g.entry_price is None:
            g.entry_price = pos.avg_cost
        # 空头浮盈 = 入场价 - 当前价
        profit_points = g.entry_price - close[-1]
        if profit_points >= getattr(g, 'profit_lock_points', 25):
            g.breakeven = True
        # 固定止盈：浮盈达到目标直接平，提高盈亏比
        if profit_points >= getattr(g, 'take_profit_points', 50):
            order_target(IM_current_month, 0, side=g.long_short)
            g.flag = True
            g.jiaochatf = True
            g.entry_price = None
            g.breakeven = False
            return
        # 保本/跟踪：曾浮盈超过 profit_lock_points 后，若价格回到入场价之上则平
        if g.breakeven and close[-1] >= g.entry_price:
            order_target(IM_current_month, 0, side=g.long_short)
            g.flag = True
            g.jiaochatf = True
            g.entry_price = None
            g.breakeven = False
            return

    # ----- 0931 开盘开仓：增加趋势过滤，提高胜率 -----
    if current_time.strftime("%H%M") == '0931':
        # 原条件 + 趋势过滤：价格在 ma60 下方或 RSI 偏强（反弹后空），避免逆势
        trend_ok = close[-1] < ma60[-1] or (rsi[-1] > 52 and rsi[-1] < 75)
        if g.flag and 2 < exp2[-1] - exp1[-1] < 10 and exp1[-2] < exp2[-2] and close[-3] - close[-1] < 30 and trend_ok:
            orders = order(IM_current_month, 1, side=g.long_short)
            g.counts += 1
            g.flag = False
            g.jiaochatf = False

    # ----- 金叉平仓：确认金叉有效或浮盈足够再平，避免过早平仓降低盈亏比 -----
    cross_up = CROSS(exp1, exp2)[-1]
    cross_confirmed = cross_up and (exp1[-1] - exp2[-1]) > getattr(g, 'cross_confirm', 2.0)
    if not g.jiaochatf:
        if cross_confirmed:
            orders = order_target(IM_current_month, 0, side=g.long_short)
            g.flag = True
            g.jiaochatf = True
            g.entry_price = None
            g.breakeven = False
        # 未确认金叉但浮盈已较大时也允许金叉平（锁定利润）
        elif cross_up and g.entry_price is not None and (g.entry_price - close[-1]) >= 30:
            orders = order_target(IM_current_month, 0, side=g.long_short)
            g.flag = True
            g.jiaochatf = True
            g.entry_price = None
            g.breakeven = False

    # ----- 盘中 14:54 前开平仓 -----
    if current_time.strftime("%H%M") < '1454':
        # 开仓1：死叉或扩散过大时开空，增加趋势过滤、减少追空（阈值 20->25）
        open1_trend_ok = close[-1] < ma60[-1] or rsi[-1] < 58
        if g.counts < 4 and g.flag and open1_trend_ok and (
            (exp1[-2] > exp2[-2] and exp1[-1] < exp2[-1]) or (exp1[-1] - exp2[-1] > 25)
        ):
            orders = order(IM_current_month, 1, side=g.long_short)
            g.counts += 1
            g.flag = False
            g.non = 0
            g.success = True
            print('开仓1')
        elif not g.flag and exp1[-8] - exp1[-3] > 1.5 and exp1[-1] - exp1[-3] > 1 and exp2[-3] - exp1[-3] > 8 and g.invincible:
            orders = order_target(IM_current_month, 0, side=g.long_short)
            g.flag = True
            g.jiaochatf = True
            g.success = False
            g.close_s = close[-1]
            g.entry_price = None
            g.breakeven = False
            print('平仓1')
        if not g.success:
            g.non += 1
        # 开仓2：再开条件略收紧，减少无效再开
        if g.non > 30 and COUNT(close > g.close_s,30)[-1] < 25 and abs(close[-1] - g.close_s) < 12 and g.counts < 4:
            orders = order(IM_current_month, 1, side=g.long_short)
            g.counts += 1
            g.flag = False
            g.non = 0
            g.success = True
            g.invincible = False
            print('开仓2')

    # ----- 14:55 当日未开仓则补开一单 -----
    if current_time.strftime("%H%M") == '1455' and g.counts == 0 and g.flag:
        current_data  = get_current_data()
        high_limit = current_data[IM_current_month].high_limit
        last_price  = current_data[IM_current_month].last_price
        low_limit = current_data[IM_current_month].low_limit
        if last_price != high_limit and last_price != low_limit:
            orders = order(IM_current_month, 1, side=g.long_short)
            g.flag = False
            print('今日开仓次数不足1需下单')

    # ----- 14:55 起日内平仓 -----
    if current_time.strftime("%H%M") >= '1455':
        if not g.flag:
            current_data  = get_current_data()
            high_limit = current_data[IM_current_month].high_limit
            last_price  = current_data[IM_current_month].last_price
            low_limit = current_data[IM_current_month].low_limit
            if last_price != high_limit and last_price != low_limit:
                orders = order_target(IM_current_month, 0, side=g.long_short)
                g.flag = True
                g.jiaochatf = True
                g.entry_price = None
                g.breakeven = False
                log.info("===1455日内平仓===")

########################## 获取期货合约信息，请保留 #################################
def get_CCFX_end_date(future_code):
    return get_security_info(future_code).end_date
