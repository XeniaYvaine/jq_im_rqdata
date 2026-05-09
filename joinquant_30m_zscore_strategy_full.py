# -*- coding: utf-8 -*-
"""
JoinQuant: 每30分钟预测涨跌策略（1分钟数据）

规则摘要
1) 使用1分钟K线计算特征与因子
2) 构建 F1~F5，等权得到 score
3) z = score / rolling_std(score, 20).shift(1)
4) 阈值 0.35:
   - z >= 0.35 -> 目标方向 +1（开/持多）
   - z <= -0.35 -> 目标方向 -1（开/持空）
   - 其他 -> 目标方向 0（平仓）
5) 固定1手，不加仓，多空互斥，支持先平后反手
6) 手续费双边万0.23
"""

import numpy as np
import pandas as pd


def initialize(context):
    # ====== 参数 ======
    g.underlying = "IM"                 # 交易品种前缀：IM/IC/IF/IH...
    g.signal_symbol = "000852.XSHG"     # 信号改为中证1000指数（1分钟）
    g.unit = 1                          # 固定1手
    g.enter_z = 0.35                    # 入场阈值
    g.vol_win = 20                      # score滚动波动窗口
    g.lookback = 1200                   # 1分钟回看长度
    g.min_feat_rows = 260               # 特征最小有效行数
    g.debug_signal = True               # 打印信号链路诊断日志
    g.pindex = 0                        # 期货子账户索引
    g.futures_account_ready = False

    # ====== 状态 ======
    g.last_signal_time = None
    g.current_contract = None
    g.last_score = np.nan
    g.last_z = np.nan
    g.last_target = 0

    # ====== 绩效统计 ======
    g.nav_series = []   # [(dt, nav), ...]
    g.ret_series = []   # 调仓时点收益
    g.max_nav = None
    g.max_dd = 0.0

    set_option("avoid_future_data", True)
    set_option("use_real_price", True)

    # 强制初始化为期货子账户；否则会出现 StockOrder 无法交易 IM 合约
    try:
        set_subportfolios(
            [
                SubPortfolioConfig(
                    cash=context.portfolio.starting_cash,
                    type="index_futures"
                )
            ]
        )
        g.futures_account_ready = True
    except Exception as e:
        # 若平台限制不能动态设置，继续运行并在下单时给出明确提示
        log.warn("期货子账户初始化失败，请确认回测类型为股指期货: %s" % str(e))

    # 手续费：双边万0.23
    set_order_cost(
        OrderCost(
            open_commission=0.000023,
            close_commission=0.000023,
            close_today_commission=0.000023
        ),
        type="index_futures"
    )

    run_daily(on_minute_bar, time="every_bar", reference_security="000300.XSHG")
    run_daily(after_market_close, time="after_close", reference_security="000300.XSHG")

    log.info("策略初始化完成：30分钟信号，1分钟数据，阈值=%.2f" % g.enter_z)


def on_minute_bar(context):
    dt = context.current_dt

    # 每30分钟执行一次：xx:00/xx:30
    if dt.minute % 30 != 0:
        return

    # 防重复触发
    if g.last_signal_time == dt:
        return
    g.last_signal_time = dt

    trade_contract = get_trade_contract(context)
    if trade_contract is None:
        log.warn("[%s] 无可交易主力合约，跳过" % dt)
        return
    g.current_contract = trade_contract

    z_now, score_now = calc_latest_zscore(dt, g.lookback, g.vol_win)
    if z_now is None or np.isnan(z_now):
        log.warn("[%s] z分数不可用，跳过" % dt)
        return

    if z_now >= g.enter_z:
        target = 1
    elif z_now <= -g.enter_z:
        target = -1
    else:
        target = 0

    exec_position_state_machine(context, trade_contract, target, g.unit)

    g.last_z = float(z_now)
    g.last_score = float(score_now)
    g.last_target = int(target)

    update_perf(context)
    log.info(
        "[%s] trade=%s signal=%s score=%.6f z=%.6f target=%s"
        % (dt, trade_contract, g.signal_symbol, score_now, z_now, direction_text(target))
    )


def after_market_close(context):
    if len(g.nav_series) < 2:
        log.info("今日样本不足，暂无绩效统计。")
        return

    nav0 = g.nav_series[0][1]
    nav1 = g.nav_series[-1][1]
    total_ret = nav1 / nav0 - 1.0 if nav0 != 0 else np.nan

    mean_ret = np.mean(g.ret_series) if g.ret_series else 0.0
    std_ret = np.std(g.ret_series) if g.ret_series else 0.0
    sharpe_like = (mean_ret / (std_ret + 1e-12)) * np.sqrt(252 * 8)  # 每日约8个30分钟点

    log.info(
        "绩效统计 | NAV=%.4f 累计收益=%.2f%% 最大回撤=%.2f%% 近似Sharpe=%.3f 样本点=%d"
        % (nav1, total_ret * 100.0, g.max_dd * 100.0, sharpe_like, len(g.ret_series))
    )


def get_trade_contract(context):
    """交易使用当日主力合约。"""
    try:
        return get_dominant_future(g.underlying)
    except Exception as e:
        log.warn("获取主力合约失败: %s" % str(e))
        return None


def get_signal_bars(end_dt, count):
    """信号数据自动探测可用代码：中证1000指数优先，其次期货候选。"""
    # 先用指数数据做信号，若环境不支持该频率再回退到期货候选
    alt_cont = "%s9999.CCFX" % g.underlying
    alt_cont2 = "%s8888.CCFX" % g.underlying
    symbols = [g.signal_symbol, alt_cont, alt_cont2]
    dom = get_trade_contract(None)
    if dom is not None:
        symbols.append(dom)
    # 去重保序
    symbols = list(dict.fromkeys([s for s in symbols if s]))

    df = None
    used_symbol = None
    tried_info = []
    for sym in symbols:
        try:
            tmp = get_price(
                sym,
                count=count,
                end_date=end_dt,
                frequency="1m",
                fields=["open", "high", "low", "close", "volume"],
                skip_paused=True,
                fq=None
            )
        except Exception as e:
            if g.debug_signal:
                log.warn("信号数据拉取失败 symbol=%s err=%s" % (sym, str(e)))
            tried_info.append("%s:ERR" % sym)
            continue

        if tmp is None or len(tmp) == 0:
            tried_info.append("%s:0(raw)" % sym)
            continue
        candidate = tmp.copy()

        if not isinstance(candidate.index, pd.DatetimeIndex):
            if "datetime" in candidate.columns:
                candidate.index = pd.to_datetime(candidate["datetime"])
            else:
                try:
                    candidate.index = pd.to_datetime(candidate.index)
                except Exception:
                    tried_info.append("%s:BAD_INDEX" % sym)
                    continue

        # 强制转换为数值，剔除关键行情字段缺失的行
        for c in ["open", "high", "low", "close", "volume"]:
            if c in candidate.columns:
                candidate[c] = pd.to_numeric(candidate[c], errors="coerce")
        candidate = candidate.replace([np.inf, -np.inf], np.nan)
        candidate = candidate.dropna(subset=["open", "high", "low", "close", "volume"])

        tried_info.append("%s:%d(clean)" % (sym, len(candidate)))
        if len(candidate) > 0:
            df = candidate
            used_symbol = sym
            break

    if df is None or len(df) == 0:
        if g.debug_signal:
            log.warn("信号数据不可用，候选探测结果: %s" % ", ".join(tried_info))
        return None

    if g.debug_signal:
        log.info("信号数据就绪 symbol=%s rows=%d | 尝试: %s" % (used_symbol, len(df), ", ".join(tried_info)))

    return df.copy()


def calc_features(df):
    out = df.copy()

    # 2) 基础特征
    out["RET5"] = out["close"].pct_change(5)
    out["MA5"] = out["close"].rolling(5).mean()
    out["MA20"] = out["close"].rolling(20).mean()
    out["MA60"] = out["close"].rolling(60).mean()
    out["MA5_SLOPE"] = (out["MA5"] - out["MA5"].shift(5)) / 5.0
    out["STD20"] = out["close"].rolling(20).std()
    out["BOLL_POS"] = (out["close"] - out["MA20"]) / (2.0 * out["STD20"] + 1e-12)
    out["BOLL_WIDTH"] = (2.0 * out["STD20"]) / (out["MA20"] + 1e-12)
    out["CLOSE_MA60_DEV"] = (out["close"] - out["MA60"]) / (out["close"].rolling(60).std() + 1e-8)
    out["MTM"] = out["close"] - out["close"].shift(6)

    delta = out["close"].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain14 = gain.rolling(14).mean()
    avg_loss14 = loss.rolling(14).mean()
    out["RSI14"] = 100.0 - 100.0 / (1.0 + avg_gain14 / (avg_loss14 + 1e-8))

    high_low = out["high"] - out["low"]
    high_close = (out["high"] - out["close"].shift(1)).abs()
    low_close = (out["low"] - out["close"].shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    out["ATR"] = tr.rolling(14).mean()
    out["ATRR"] = out["ATR"] / (out["close"] + 1e-12)

    # 3) 状态特征
    vol_mu = out["ATRR"].rolling(120).mean()
    vol_std = out["ATRR"].rolling(120).std()
    out["VOL_REGIME_Z"] = (out["ATRR"] - vol_mu) / (vol_std + 1e-8)

    trend_mu = out["MA5_SLOPE"].rolling(120).mean()
    trend_std = out["MA5_SLOPE"].rolling(120).std()
    out["TREND_REGIME_Z"] = (out["MA5_SLOPE"] - trend_mu) / (trend_std + 1e-8)

    out["SESSION_PM"] = np.where(out.index.hour >= 13, 1.0, -1.0)

    # 4) 交互特征
    out["BOLL_X_SESSION"] = out["BOLL_WIDTH"] * out["SESSION_PM"]
    out["MTM_X_TREND"] = out["MTM"] * out["TREND_REGIME_Z"]

    # 6) 清洗：只按后续真正参与F1~F5/score的字段清洗，避免整表dropna过严
    out = out.replace([np.inf, -np.inf], np.nan)
    needed_cols = [
        "VOL_REGIME_Z", "RET5", "BOLL_X_SESSION", "MA5_SLOPE", "STD20",
        "CLOSE_MA60_DEV", "MTM_X_TREND", "RSI14", "SESSION_PM", "BOLL_POS",
    ]
    out = out.dropna(subset=needed_cols)
    return out


def zscore_series(x):
    return (x - x.mean()) / (x.std() + 1e-8)


def build_factors(df_feat):
    z = {}
    cols = [
        "VOL_REGIME_Z", "RET5", "BOLL_X_SESSION", "MA5_SLOPE", "STD20",
        "CLOSE_MA60_DEV", "MTM_X_TREND", "RSI14", "SESSION_PM", "BOLL_POS",
    ]
    for c in cols:
        z[c] = zscore_series(df_feat[c])

    fac = pd.DataFrame(index=df_feat.index)
    fac["F1"] = (
        +1.0 * z["VOL_REGIME_Z"] + 1.0 * z["RET5"] + 1.0 * z["BOLL_X_SESSION"]
        - 0.5 * z["MA5_SLOPE"] + 0.5 * z["STD20"]
    )
    fac["F2"] = (
        +1.0 * z["VOL_REGIME_Z"] + 0.5 * z["RET5"] + 0.5 * z["CLOSE_MA60_DEV"]
        - 1.0 * z["MTM_X_TREND"]
    )
    fac["F3"] = (
        +1.0 * z["VOL_REGIME_Z"] + 1.0 * z["RET5"] + 1.0 * z["RSI14"]
        - 0.5 * z["MA5_SLOPE"] - 1.0 * z["STD20"]
    )
    fac["F4"] = (
        +1.0 * z["VOL_REGIME_Z"] + 1.0 * z["RET5"] + 0.5 * z["SESSION_PM"]
        - 0.5 * z["MA5_SLOPE"] + 0.5 * z["BOLL_POS"]
    )
    fac["F5"] = (
        +1.0 * z["VOL_REGIME_Z"] + 0.5 * z["RET5"] + 0.5 * z["BOLL_X_SESSION"]
        + 0.5 * z["CLOSE_MA60_DEV"]
    )
    fac["score"] = fac[["F1", "F2", "F3", "F4", "F5"]].mean(axis=1)
    return fac


def calc_latest_zscore(now_dt, lookback, vol_win):
    raw = get_signal_bars(now_dt, lookback)
    if raw is None:
        if g.debug_signal:
            log.warn("z计算失败: raw is None")
        return None, None

    if len(raw) < 400:
        if g.debug_signal:
            log.warn("z计算失败: 原始1m样本不足 len(raw)=%d" % len(raw))
        return None, None

    feat = calc_features(raw)
    if feat is None or len(feat) < g.min_feat_rows:
        if g.debug_signal:
            n = 0 if feat is None else len(feat)
            log.warn("z计算失败: 特征样本不足 len(feat)=%d 阈值=%d" % (n, g.min_feat_rows))
        return None, None

    fac = build_factors(feat).replace([np.inf, -np.inf], np.nan).dropna()
    if len(fac) < (vol_win + 5):
        if g.debug_signal:
            log.warn("z计算失败: 因子样本不足 len(fac)=%d 需要>%d" % (len(fac), vol_win + 5))
        return None, None

    vol = fac["score"].rolling(vol_win).std().shift(1)
    z_score = fac["score"] / vol.clip(lower=1e-8)
    z_score = z_score.replace([np.inf, -np.inf], np.nan).dropna()
    if len(z_score) == 0:
        if g.debug_signal:
            log.warn("z计算失败: z_score全为空")
        return None, None

    z_now = float(z_score.iloc[-1])
    score_now = float(fac["score"].iloc[-1])

    if g.debug_signal:
        log.info(
            "z计算成功: raw=%d feat=%d fac=%d score=%.6f z=%.6f"
            % (len(raw), len(feat), len(fac), score_now, z_now)
        )

    return z_now, score_now


def exec_position_state_machine(context, security, target, unit):
    """
    target:
      +1 -> 持多1手
       0 -> 空仓
      -1 -> 持空1手
    固定1手，不加仓，多空互斥，支持先平后反手。
    """
    long_qty, short_qty = get_pos_qty(context, security)

    # 目标多
    if target == 1:
        if short_qty > 0:
            place_futures_order(context, security, -short_qty, side="short")
            log.info("平空 %s 手=%d" % (security, short_qty))
        long_after, _ = get_pos_qty(context, security)
        if long_after < unit:
            open_qty = unit - long_after
            place_futures_order(context, security, open_qty, side="long")
            log.info("开多 %s 手=%d" % (security, open_qty))
        return

    # 目标空
    if target == -1:
        if long_qty > 0:
            place_futures_order(context, security, -long_qty, side="long")
            log.info("平多 %s 手=%d" % (security, long_qty))
        _, short_after = get_pos_qty(context, security)
        if short_after < unit:
            open_qty = unit - short_after
            place_futures_order(context, security, open_qty, side="short")
            log.info("开空 %s 手=%d" % (security, open_qty))
        return

    # 目标平仓
    if target == 0:
        if long_qty > 0:
            place_futures_order(context, security, -long_qty, side="long")
            log.info("平多 %s 手=%d" % (security, long_qty))
        if short_qty > 0:
            place_futures_order(context, security, -short_qty, side="short")
            log.info("平空 %s 手=%d" % (security, short_qty))


def get_pos_qty(context, security):
    long_qty = 0
    short_qty = 0

    # 优先读期货子账户仓位
    try:
        spf = context.subportfolios[g.pindex]
        lp = spf.long_positions
        if security in lp:
            long_qty = int(lp[security].total_amount)
        sp = spf.short_positions
        if security in sp:
            short_qty = int(sp[security].total_amount)
        return long_qty, short_qty
    except Exception:
        pass

    # 兼容旧结构
    try:
        lp = context.portfolio.long_positions
        if security in lp:
            long_qty = int(lp[security].total_amount)
    except Exception:
        pass
    try:
        sp = context.portfolio.short_positions
        if security in sp:
            short_qty = int(sp[security].total_amount)
    except Exception:
        pass
    return long_qty, short_qty


def place_futures_order(context, security, amount, side):
    """统一期货下单入口，优先走期货子账户，失败给出可读错误。"""
    if amount == 0:
        return None

    if not g.futures_account_ready:
        log.warn("未检测到可用期货子账户，跳过下单。请将回测类型切到股指期货。")
        return None

    try:
        return order(security, amount, side=side, pindex=g.pindex)
    except Exception as e:
        log.error("期货下单失败 security=%s amount=%s side=%s err=%s" % (security, amount, side, str(e)))
        return None


def update_perf(context):
    dt = context.current_dt
    nav = float(context.portfolio.total_value)

    if g.max_nav is None:
        g.max_nav = nav
    else:
        g.max_nav = max(g.max_nav, nav)

    dd = 0.0 if g.max_nav <= 0 else (g.max_nav - nav) / g.max_nav
    g.max_dd = max(g.max_dd, dd)

    if g.nav_series:
        prev_nav = g.nav_series[-1][1]
        ret = 0.0 if prev_nav == 0 else nav / prev_nav - 1.0
        g.ret_series.append(ret)

    g.nav_series.append((dt, nav))


def direction_text(d):
    if d > 0:
        return "LONG"
    if d < 0:
        return "SHORT"
    return "FLAT"
