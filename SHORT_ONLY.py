import math
import datetime

def initialize(context):
    # ===== 基础设置 =====
    set_benchmark('000852.XSHG')
    set_option('use_real_price', True)
    set_option('avoid_future_data', True)
    set_option('futures_margin_rate', 0.15)

    # 期货账户设定
    set_subportfolios([SubPortfolioConfig(cash=context.portfolio.starting_cash, type='index_futures')])

    # 期货手续费与滑点
    set_order_cost(
        OrderCost(
            open_commission=0.000023,
            close_commission=0.000023,
            close_today_commission=0.000023
        ),
        type='index_futures'
    )
    set_slippage(StepRelatedSlippage(2))

    # ===== 固定参数 =====
    g.strategy_name = 'SHORT_ONLY'
    g.index_symbol = '000852.XSHG'     # 中证1000指数
    g.future_underlying = 'IM'         # 中证1000股指期货（中金所）
    g.contract_multiplier = 200        # IM 合约乘数
    g.open_lots = 1                    # 每次开仓手数
    g.stop_loss_amount = 8000          # 亏损阈值（元）

    # 信号参数（已挖掘）
    g.rsi_period = 6
    g.rsi_low = 35.72
    g.rsi_high = 86.07
    g.w_rsi = 1.9902
    g.mom_window = 13
    g.w_mom = -0.0683
    g.ma_window = 40
    g.w_ma = 0.7460
    g.bias = 0.3628
    g.pred_threshold = 0.5058
    g.score_sign = -1

    # ===== 日内状态 =====
    g.today_pred_up = None
    g.today_prob_up = None
    g.today_score = None
    g.current_contract = None
    g.today_open_count = 0
    g.main_logic_open_done = False
    g.after_1455_no_normal_trade = False
    g.today_main_should_trade = False   # SHORT_ONLY: pred_up=0 才是主逻辑交易日
    # 仅主逻辑(09:30)开仓启用止损；虚拟对向触发后的真实开仓不启用止损
    g.stop_loss_enabled_for_real_position = True
    # 对向虚拟仓位（用于“多策略止损逻辑镜像”）
    g.virtual_oppo_active = False
    g.virtual_oppo_side = None
    g.virtual_oppo_entry_price = None
    g.virtual_oppo_triggered = False

    # ===== 调度 =====
    run_daily(open_at_0930, time='09:30')
    # 每分钟风控检查
    run_daily(risk_check_every_bar, time='every_bar')
    run_daily(force_close_1455, time='14:55')


def before_trading_start(context):
    # 每天盘前重置状态
    g.today_open_count = 0
    g.main_logic_open_done = False
    g.after_1455_no_normal_trade = False
    g.virtual_oppo_active = False
    g.virtual_oppo_side = None
    g.virtual_oppo_entry_price = None
    g.virtual_oppo_triggered = False
    g.stop_loss_enabled_for_real_position = True

    # 1) 盘前先做合约检查与移仓换月
    switch_contract_if_needed(context)

    # 2) 盘前仅计算一次信号
    pred_up, prob_up, score = calc_daily_direction_signal(context)
    g.today_pred_up = pred_up
    g.today_prob_up = prob_up
    g.today_score = score
    g.today_main_should_trade = (pred_up == 0)  # SHORT_ONLY 仅 pred_up=0 时按主逻辑开仓

    log.info('[%s][盘前信号] pred_up=%s, prob_up=%.6f, score=%.6f, contract=%s'
             % (g.strategy_name, str(g.today_pred_up), g.today_prob_up, g.today_score, str(g.current_contract)))


def handle_data(context, data):
    """
    run_minutely 等价入口（分钟级回调）。
    本策略核心动作由 run_daily 精确定时调度执行，这里保留为空以满足“run_minutely(或等价调度)”要求。
    """
    pass


# =========================
# 信号计算
# =========================
def calc_daily_direction_signal(context):
    need_bars = max(g.ma_window + 5, g.mom_window + 5, g.rsi_period + 30)
    end_date = context.previous_date  # 仅使用上一交易日及以前数据，严禁未来函数

    df = get_price(
        g.index_symbol,
        end_date=end_date,
        frequency='daily',
        fields=['close'],
        count=need_bars
    )

    if df is None or len(df) < max(g.ma_window, g.mom_window + 1, g.rsi_period + 1):
        log.warn('[%s][信号] 历史数据不足，默认 pred_up=0' % g.strategy_name)
        return 0, 0.5, 0.0

    close = df['close'].dropna()
    if len(close) < max(g.ma_window, g.mom_window + 1, g.rsi_period + 1):
        log.warn('[%s][信号] close 含空值后长度不足，默认 pred_up=0' % g.strategy_name)
        return 0, 0.5, 0.0

    rsi_val = calc_rsi(close, g.rsi_period)
    if rsi_val is None:
        log.warn('[%s][信号] RSI 计算失败，默认 pred_up=0' % g.strategy_name)
        return 0, 0.5, 0.0

    # 1) rsi_signal
    if rsi_val > g.rsi_high:
        rsi_signal = -1
    elif rsi_val < g.rsi_low:
        rsi_signal = 1
    else:
        rsi_signal = 0

    # 2) mom = close.pct_change(13)
    mom = close.iloc[-1] / close.iloc[-1 - g.mom_window] - 1.0

    # 3) ma_gap = close / MA(40) - 1
    ma40 = close.iloc[-g.ma_window:].mean()
    if ma40 == 0 or math.isnan(ma40):
        ma_gap = 0.0
    else:
        ma_gap = close.iloc[-1] / ma40 - 1.0

    # 4) score_raw
    score_raw = g.bias + g.w_rsi * rsi_signal + g.w_mom * mom + g.w_ma * ma_gap

    # 5) score = -score_raw（score_sign=-1）
    score = g.score_sign * score_raw

    # 6) prob_up = sigmoid(score)
    prob_up = sigmoid(score)

    # 7) pred_up
    pred_up = 1 if prob_up >= g.pred_threshold else 0
    return pred_up, prob_up, score


def calc_rsi(close_series, period):
    if close_series is None or len(close_series) <= period:
        return None
    diff = close_series.diff().dropna()
    if len(diff) < period:
        return None

    gain = diff.where(diff > 0, 0.0)
    loss = (-diff.where(diff < 0, 0.0))

    avg_gain = gain.iloc[-period:].mean()
    avg_loss = loss.iloc[-period:].mean()

    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - 100.0 / (1.0 + rs)


def sigmoid(x):
    x_clip = max(min(x, 50), -50)
    return 1.0 / (1.0 + math.exp(-x_clip))


# =========================
# 合约切换
# =========================
def switch_contract_if_needed(context):
    old_contract = g.current_contract
    new_contract = pick_current_month_tradeable_contract(context)

    if new_contract is None:
        log.error('[%s][合约] 未找到可交易 IM 合约' % g.strategy_name)
        g.current_contract = None
        return

    # 如合约变化，先平旧合约，再切新合约
    if old_contract is not None and old_contract != new_contract:
        log.info('[%s][移仓] %s -> %s' % (g.strategy_name, old_contract, new_contract))
        close_all_positions_on_contract(context, old_contract)

    g.current_contract = new_contract
    if old_contract != new_contract:
        log.info('[%s][合约] 当前交易合约切换为 %s' % (g.strategy_name, g.current_contract))


def pick_current_month_tradeable_contract(context):
    try:
        contracts = get_future_contracts(g.future_underlying)
    except Exception as e:
        log.error('[%s][合约] get_future_contracts 异常: %s' % (g.strategy_name, str(e)))
        return None

    if not contracts:
        return None

    today = context.current_dt.date()
    for c in contracts:
        if not is_contract_tradeable(c, today):
            continue
        # 近月优先（contracts 通常按近到远）
        return c
    return None


def is_contract_tradeable(contract, today_date):
    try:
        info = get_security_info(contract)
        if info is None:
            return False
        # 到交割日或不可交易，切换下一个
        if info.end_date is not None and info.end_date <= today_date:
            return False
    except Exception as e:
        log.warn('[%s][合约] 合约状态检查异常 %s: %s' % (g.strategy_name, contract, str(e)))
        return False
    return True


# =========================
# 下单与持仓
# =========================
def open_short(context, lots, reason=''):
    if not can_normal_trade_now(context):
        log.info('[%s][开空阻断] 14:55 后常规交易禁止, reason=%s' % (g.strategy_name, reason))
        return False
    if g.current_contract is None:
        log.error('[%s][开空失败] 无可交易合约, reason=%s' % (g.strategy_name, reason))
        return False

    if not is_contract_tradeable(g.current_contract, context.current_dt.date()):
        log.error('[%s][开空失败] 合约不可交易 %s, reason=%s' % (g.strategy_name, g.current_contract, reason))
        return False

    try:
        current_short = get_short_lots(context, g.current_contract)
        target_short = current_short + lots
        od = order_target(g.current_contract, target_short, side='short')
        if od is None:
            log.error('[%s][开空失败] 订单返回 None, contract=%s, reason=%s'
                      % (g.strategy_name, g.current_contract, reason))
            return False
        g.today_open_count += 1
        log.info('[%s][开空] contract=%s, +%d手, reason=%s' % (g.strategy_name, g.current_contract, lots, reason))
        return True
    except Exception as e:
        log.error('[%s][开空异常] %s, reason=%s' % (g.strategy_name, str(e), reason))
        return False


def close_short(context, contract, reason=''):
    try:
        lots = get_short_lots(context, contract)
        if lots <= 0:
            return True
        od = order_target(contract, 0, side='short')
        if od is None:
            log.error('[%s][平空失败] 订单返回 None, contract=%s, reason=%s'
                      % (g.strategy_name, contract, reason))
            return False
        log.info('[%s][平空] contract=%s, lots=%d, reason=%s' % (g.strategy_name, contract, lots, reason))
        return True
    except Exception as e:
        log.error('[%s][平空异常] %s, contract=%s, reason=%s' % (g.strategy_name, str(e), contract, reason))
        return False


def close_all_positions_on_contract(context, contract):
    ok1 = close_short(context, contract, reason='close_all/switch')
    # SHORT_ONLY 不开多，但仍兜底处理潜在历史多仓
    ok2 = close_long(context, contract, reason='close_all/switch')
    return ok1 and ok2


def close_long(context, contract, reason=''):
    try:
        lots = get_long_lots(context, contract)
        if lots <= 0:
            return True
        od = order_target(contract, 0, side='long')
        if od is None:
            log.error('[%s][平多失败] 订单返回 None, contract=%s, reason=%s'
                      % (g.strategy_name, contract, reason))
            return False
        log.info('[%s][平多] contract=%s, lots=%d, reason=%s' % (g.strategy_name, contract, lots, reason))
        return True
    except Exception as e:
        log.error('[%s][平多异常] %s, contract=%s, reason=%s' % (g.strategy_name, str(e), contract, reason))
        return False


def get_long_lots(context, contract):
    pos = get_long_position(context, contract)
    if pos is None:
        return 0
    return int(pos.total_amount)


def get_short_lots(context, contract):
    pos = get_short_position(context, contract)
    if pos is None:
        return 0
    return int(pos.total_amount)


def get_long_position(context, contract):
    positions = context.portfolio.long_positions
    if contract not in positions:
        return None
    return positions[contract]


def get_short_position(context, contract):
    positions = context.portfolio.short_positions
    if contract not in positions:
        return None
    return positions[contract]


def get_last_price(contract):
    try:
        d = get_current_data([contract])
        last_price = d[contract].last_price
        if last_price is not None:
            return float(last_price)
    except Exception:
        pass

    # 兜底：用一分钟收盘价
    try:
        df = get_price(contract, count=1, frequency='1m', fields=['close'])
        if df is not None and len(df) > 0:
            return float(df['close'].iloc[-1])
    except Exception:
        pass
    return None


# =========================
# 时序函数
# =========================
def open_at_0930(context):
    # 14:55 后常规交易禁令尚未生效，这里仅做安全判断
    if not can_normal_trade_now(context):
        return

    # SHORT_ONLY 主逻辑：pred_up=0 才在09:30开空
    if g.today_pred_up == 0:
        if not g.main_logic_open_done:
            ok = open_short(context, g.open_lots, reason='09:30_pred_up_0_main_logic')
            if ok:
                g.main_logic_open_done = True
                g.stop_loss_enabled_for_real_position = True
    else:
        log.info('[%s][09:30] pred_up=1，SHORT_ONLY 当天不按主逻辑开仓' % g.strategy_name)
        # 在非主方向日，记录一笔“虚拟多单”，用于模拟 LONG_ONLY 的止损触发后再开空
        px = get_last_price(g.current_contract) if g.current_contract is not None else None
        if px is not None:
            g.virtual_oppo_active = True
            g.virtual_oppo_side = 'long'
            g.virtual_oppo_entry_price = px
            g.virtual_oppo_triggered = False
            log.info('[%s][虚拟仓位建立] side=long, entry=%.4f, lots=%d'
                     % (g.strategy_name, px, g.open_lots))
        else:
            log.warn('[%s][虚拟仓位建立失败] 09:30 无法获取价格，跳过虚拟多单记录' % g.strategy_name)


def risk_check_every_bar(context):
    # 14:55 后禁止常规风控动作（14:55 强平函数接管）
    if g.after_1455_no_normal_trade:
        return
    if g.current_contract is None:
        return

    last_price = get_last_price(g.current_contract)
    if last_price is None:
        log.warn('[%s][风控] 取不到最新价, contract=%s' % (g.strategy_name, g.current_contract))
        return

    short_pos = get_short_position(context, g.current_contract)
    long_pos = get_long_position(context, g.current_contract)

    # SHORT_ONLY 正常只会有空仓，多仓检查保留兜底
    if short_pos is not None and short_pos.total_amount > 0 and g.stop_loss_enabled_for_real_position:
        loss_points = max(0.0, last_price - float(short_pos.avg_cost))
        loss_amount = loss_points * g.contract_multiplier * float(short_pos.total_amount)
        if loss_amount > g.stop_loss_amount:
            log.warn('[%s][止损触发] 空仓亏损=%.2f > %.2f, contract=%s'
                     % (g.strategy_name, loss_amount, g.stop_loss_amount, g.current_contract))
            close_short(context, g.current_contract, reason='risk_stop_short')

            # 冲突优先级说明（按需求强制写清楚）：
            # 1) 风控（亏损 > 8000 必须平仓）
            # 2) 单向约束（LONG_ONLY 不得开空，SHORT_ONLY 不得开多）
            # 3) 反手建议（若与单向冲突，则只平仓，不在本策略反手开仓）
            # 4) 14:55 强平和禁交易规则（保底开仓一次为唯一例外）
            # SHORT_ONLY 中“亏损后反手开多”与单向约束冲突，因此只平仓，不开反手多单。
            log.info('[%s][止损后处理] SHORT_ONLY 单向约束生效：仅平仓，不反手开多' % g.strategy_name)

    if long_pos is not None and long_pos.total_amount > 0:
        # 异常兜底：若历史遗留多仓，也按风控逻辑处理
        loss_points = max(0.0, float(long_pos.avg_cost) - last_price)
        loss_amount = loss_points * g.contract_multiplier * float(long_pos.total_amount)
        if loss_amount > g.stop_loss_amount:
            log.warn('[%s][止损触发] 多仓亏损=%.2f > %.2f, contract=%s'
                     % (g.strategy_name, loss_amount, g.stop_loss_amount, g.current_contract))
            close_long(context, g.current_contract, reason='risk_stop_long_legacy')

    # 非主方向日：按虚拟多单计算亏损；当“虚拟多单亏损超阈值”时，触发真实开空
    if g.virtual_oppo_active and (not g.virtual_oppo_triggered) and g.virtual_oppo_side == 'long':
        if g.virtual_oppo_entry_price is not None:
            virtual_loss_points = max(0.0, float(g.virtual_oppo_entry_price) - last_price)
            virtual_loss_amount = virtual_loss_points * g.contract_multiplier * float(g.open_lots)
            if virtual_loss_amount > g.stop_loss_amount:
                log.warn('[%s][虚拟多单止损触发] loss=%.2f > %.2f, entry=%.4f, last=%.4f'
                         % (g.strategy_name, virtual_loss_amount, g.stop_loss_amount,
                            float(g.virtual_oppo_entry_price), last_price))
                ok = open_short(context, g.open_lots, reason='virtual_long_stop_then_open_short')
                if ok:
                    g.virtual_oppo_triggered = True
                    g.virtual_oppo_active = False
                    g.stop_loss_enabled_for_real_position = False


def force_close_1455(context):
    # 14:55 起禁止常规交易，仅允许“保底开仓一次”的原子例外 + 强平
    g.after_1455_no_normal_trade = True

    if g.current_contract is None:
        log.warn('[%s][14:55] 无可交易合约，跳过' % g.strategy_name)
        return

    # 保底开仓一次（SHORT_ONLY 对向场景）：
    # 今日预测为多(pred_up=1) 时，SHORT_ONLY 需在14:55开一笔空单，然后立即平掉
    need_guarantee_open = (g.today_pred_up == 1 and g.today_open_count == 0)
    if need_guarantee_open:
        log.info('[%s][14:55保底] pred_up=1 且今日未开仓，执行“开空1手->立即平仓”' % g.strategy_name)
        open_ok = open_short_1455_exception(context, g.open_lots, reason='14:55_guarantee_open_once')
        if open_ok:
            close_short(context, g.current_contract, reason='14:55_guarantee_immediate_close')

    # 14:55 强平所有仓位
    close_all_positions_on_contract(context, g.current_contract)
    log.info('[%s][14:55强平] 已执行当日强制平仓, contract=%s' % (g.strategy_name, g.current_contract))


def open_short_1455_exception(context, lots, reason=''):
    # 唯一例外：14:55 保底开仓一次，不受“14:55后禁交易”约束
    if g.current_contract is None:
        return False
    if not is_contract_tradeable(g.current_contract, context.current_dt.date()):
        return False
    try:
        current_short = get_short_lots(context, g.current_contract)
        target_short = current_short + lots
        od = order_target(g.current_contract, target_short, side='short')
        if od is None:
            log.error('[%s][14:55保底开空失败] 订单返回None, reason=%s' % (g.strategy_name, reason))
            return False
        g.today_open_count += 1
        log.info('[%s][14:55保底开空] contract=%s, +%d手, reason=%s'
                 % (g.strategy_name, g.current_contract, lots, reason))
        return True
    except Exception as e:
        log.error('[%s][14:55保底开空异常] %s, reason=%s' % (g.strategy_name, str(e), reason))
        return False


def can_normal_trade_now(context):
    # 14:55~15:00 不允许常规开平仓
    if g.after_1455_no_normal_trade:
        return False
    now_t = context.current_dt.time()
    if now_t >= datetime.time(14, 55):
        return False
    return True
