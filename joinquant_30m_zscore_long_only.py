# -*- coding: utf-8 -*-
"""
JoinQuant 30m ZScore 策略（做多版）
新增规则：
1) 14:54 若当天未开过仓，则强制开仓一次（多1手）
2) 14:55 强制平仓，并且当天不再开仓
"""

import numpy as np
import pandas as pd


def initialize(context):
    g.underlying = "IM"
    g.signal_symbol = "000852.XSHG"
    g.unit = 1
    g.enter_z = 0.35
    g.vol_win = 20
    g.lookback = 1200
    g.min_feat_rows = 260
    g.debug_signal = True
    g.pindex = 0
    g.futures_account_ready = False

    g.last_signal_time = None
    g.current_contract = None
    g.last_score = np.nan
    g.last_z = np.nan
    g.last_target = 0

    g.day_key = None
    g.opened_today = False
    g.no_open_today = False

    g.nav_series = []
    g.ret_series = []
    g.max_nav = None
    g.max_dd = 0.0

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

    run_daily(on_minute_bar, time="every_bar", reference_security="000300.XSHG")
    run_daily(after_market_close, time="after_close", reference_security="000300.XSHG")
    log.info("做多版初始化完成")


def on_minute_bar(context):
    dt = context.current_dt
    reset_daily_flags(dt)

    trade_contract = get_trade_contract()
    if trade_contract is None:
        return
    g.current_contract = trade_contract

    # 14:55 强制平仓并禁开新仓
    if dt.hour == 14 and dt.minute == 55:
        close_all_positions(context, trade_contract)
        g.no_open_today = True
        log.info("[%s] 14:55强制平仓，今日禁开新仓" % dt)
        return

    # 14:54 若当天未开仓，直接开一次多仓
    if dt.hour == 14 and dt.minute == 54 and (not g.opened_today) and (not g.no_open_today):
        open_long_to_unit(context, trade_contract, g.unit)
        g.opened_today = True
        log.info("[%s] 14:54补开仓一次（做多）" % dt)
        return

    # 仅30分钟点做常规信号
    if dt.minute % 30 != 0:
        return
    log.info("[%s] 30分钟调仓时点到达 minute=%02d" % (dt, dt.minute))
    if g.last_signal_time == dt:
        return
    g.last_signal_time = dt

    z_now, score_now = calc_latest_zscore(dt, g.lookback, g.vol_win)
    if z_now is None or np.isnan(z_now):
        log.warn("[%s] z分数不可用，跳过" % dt)
        return

    # 做多版：只做多与平仓
    target = 1 if z_now >= g.enter_z else 0
    exec_long_only_state_machine(context, trade_contract, target, g.unit)

    g.last_z = float(z_now)
    g.last_score = float(score_now)
    g.last_target = int(target)
    update_perf(context)
    log.info("[%s] LONG_ONLY trade=%s score=%.6f z=%.6f target=%s"
             % (dt, trade_contract, score_now, z_now, direction_text(target)))


def reset_daily_flags(dt):
    day = dt.strftime("%Y-%m-%d")
    if g.day_key != day:
        g.day_key = day
        g.opened_today = False
        g.no_open_today = False


def exec_long_only_state_machine(context, security, target, unit):
    long_qty, short_qty = get_pos_qty(context, security)
    if short_qty > 0:
        place_futures_order(security, -short_qty, side="short")
        log.info("平空 %s 手=%d" % (security, short_qty))

    if target == 1 and (not g.no_open_today):
        if long_qty < unit:
            open_qty = unit - long_qty
            place_futures_order(security, open_qty, side="long")
            if open_qty > 0:
                g.opened_today = True
            log.info("开多 %s 手=%d" % (security, open_qty))
    else:
        if long_qty > 0:
            place_futures_order(security, -long_qty, side="long")
            log.info("平多 %s 手=%d" % (security, long_qty))


def open_long_to_unit(context, security, unit):
    if g.no_open_today:
        return
    long_qty, short_qty = get_pos_qty(context, security)
    if short_qty > 0:
        place_futures_order(security, -short_qty, side="short")
    if long_qty < unit:
        place_futures_order(security, unit - long_qty, side="long")


def close_all_positions(context, security):
    long_qty, short_qty = get_pos_qty(context, security)
    if long_qty > 0:
        place_futures_order(security, -long_qty, side="long")
    if short_qty > 0:
        place_futures_order(security, -short_qty, side="short")


def after_market_close(context):
    if len(g.nav_series) < 2:
        log.info("今日样本不足，暂无绩效统计。")
        return
    nav0 = g.nav_series[0][1]
    nav1 = g.nav_series[-1][1]
    total_ret = nav1 / nav0 - 1.0 if nav0 != 0 else np.nan
    mean_ret = np.mean(g.ret_series) if g.ret_series else 0.0
    std_ret = np.std(g.ret_series) if g.ret_series else 0.0
    sharpe_like = (mean_ret / (std_ret + 1e-12)) * np.sqrt(252 * 8)
    log.info("绩效统计 | NAV=%.4f 累计收益=%.2f%% 最大回撤=%.2f%% 近似Sharpe=%.3f 样本点=%d"
             % (nav1, total_ret * 100.0, g.max_dd * 100.0, sharpe_like, len(g.ret_series)))


def get_trade_contract():
    try:
        return get_dominant_future(g.underlying)
    except Exception:
        return None


def get_signal_bars(end_dt, count):
    candidates = [g.signal_symbol, "%s9999.CCFX" % g.underlying, "%s8888.CCFX" % g.underlying, get_trade_contract()]
    candidates = list(dict.fromkeys([s for s in candidates if s]))

    for sym in candidates:
        try:
            df = get_price(
                sym, count=count, end_date=end_dt, frequency="1m",
                fields=["open", "high", "low", "close", "volume"], skip_paused=True, fq=None
            )
        except Exception:
            continue
        if df is None or len(df) == 0:
            continue
        if not isinstance(df.index, pd.DatetimeIndex):
            if "datetime" in df.columns:
                df.index = pd.to_datetime(df["datetime"])
            else:
                try:
                    df.index = pd.to_datetime(df.index)
                except Exception:
                    continue
        for c in ["open", "high", "low", "close", "volume"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["open", "high", "low", "close", "volume"])
        if len(df) > 0:
            if g.debug_signal:
                log.info("信号数据就绪 symbol=%s rows=%d" % (sym, len(df)))
            return df.copy()
    return None


def calc_features(df):
    out = df.copy()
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

    vol_mu = out["ATRR"].rolling(120).mean()
    vol_std = out["ATRR"].rolling(120).std()
    out["VOL_REGIME_Z"] = (out["ATRR"] - vol_mu) / (vol_std + 1e-8)
    trend_mu = out["MA5_SLOPE"].rolling(120).mean()
    trend_std = out["MA5_SLOPE"].rolling(120).std()
    out["TREND_REGIME_Z"] = (out["MA5_SLOPE"] - trend_mu) / (trend_std + 1e-8)
    out["SESSION_PM"] = np.where(out.index.hour >= 13, 1.0, -1.0)
    out["BOLL_X_SESSION"] = out["BOLL_WIDTH"] * out["SESSION_PM"]
    out["MTM_X_TREND"] = out["MTM"] * out["TREND_REGIME_Z"]

    need = ["VOL_REGIME_Z", "RET5", "BOLL_X_SESSION", "MA5_SLOPE", "STD20",
            "CLOSE_MA60_DEV", "MTM_X_TREND", "RSI14", "SESSION_PM", "BOLL_POS"]
    out = out.replace([np.inf, -np.inf], np.nan).dropna(subset=need)
    return out


def zscore_series(x):
    return (x - x.mean()) / (x.std() + 1e-8)


def build_factors(df_feat):
    z = {}
    cols = ["VOL_REGIME_Z", "RET5", "BOLL_X_SESSION", "MA5_SLOPE", "STD20",
            "CLOSE_MA60_DEV", "MTM_X_TREND", "RSI14", "SESSION_PM", "BOLL_POS"]
    for c in cols:
        z[c] = zscore_series(df_feat[c])
    fac = pd.DataFrame(index=df_feat.index)
    fac["F1"] = +1.0*z["VOL_REGIME_Z"] + 1.0*z["RET5"] + 1.0*z["BOLL_X_SESSION"] - 0.5*z["MA5_SLOPE"] + 0.5*z["STD20"]
    fac["F2"] = +1.0*z["VOL_REGIME_Z"] + 0.5*z["RET5"] + 0.5*z["CLOSE_MA60_DEV"] - 1.0*z["MTM_X_TREND"]
    fac["F3"] = +1.0*z["VOL_REGIME_Z"] + 1.0*z["RET5"] + 1.0*z["RSI14"] - 0.5*z["MA5_SLOPE"] - 1.0*z["STD20"]
    fac["F4"] = +1.0*z["VOL_REGIME_Z"] + 1.0*z["RET5"] + 0.5*z["SESSION_PM"] - 0.5*z["MA5_SLOPE"] + 0.5*z["BOLL_POS"]
    fac["F5"] = +1.0*z["VOL_REGIME_Z"] + 0.5*z["RET5"] + 0.5*z["BOLL_X_SESSION"] + 0.5*z["CLOSE_MA60_DEV"]
    fac["score"] = fac[["F1", "F2", "F3", "F4", "F5"]].mean(axis=1)
    return fac


def calc_latest_zscore(now_dt, lookback, vol_win):
    raw = get_signal_bars(now_dt, lookback)
    if raw is None or len(raw) < 400:
        return None, None
    feat = calc_features(raw)
    if feat is None or len(feat) < g.min_feat_rows:
        return None, None
    fac = build_factors(feat).replace([np.inf, -np.inf], np.nan).dropna()
    if len(fac) < (vol_win + 5):
        return None, None
    vol = fac["score"].rolling(vol_win).std().shift(1)
    z_score = (fac["score"] / vol.clip(lower=1e-8)).replace([np.inf, -np.inf], np.nan).dropna()
    if len(z_score) == 0:
        return None, None
    return float(z_score.iloc[-1]), float(fac["score"].iloc[-1])


def get_pos_qty(context, security):
    long_qty = 0
    short_qty = 0
    try:
        spf = context.subportfolios[g.pindex]
        if security in spf.long_positions:
            long_qty = int(spf.long_positions[security].total_amount)
        if security in spf.short_positions:
            short_qty = int(spf.short_positions[security].total_amount)
        return long_qty, short_qty
    except Exception:
        return 0, 0


def place_futures_order(security, amount, side):
    if amount == 0 or (not g.futures_account_ready):
        return None
    try:
        return order(security, amount, side=side, pindex=g.pindex)
    except Exception as e:
        log.error("期货下单失败 security=%s amount=%s side=%s err=%s" % (security, amount, side, str(e)))
        return None


def update_perf(context):
    nav = float(context.portfolio.total_value)
    if g.max_nav is None:
        g.max_nav = nav
    else:
        g.max_nav = max(g.max_nav, nav)
    dd = 0.0 if g.max_nav <= 0 else (g.max_nav - nav) / g.max_nav
    g.max_dd = max(g.max_dd, dd)
    if g.nav_series:
        prev_nav = g.nav_series[-1][1]
        g.ret_series.append(0.0 if prev_nav == 0 else nav / prev_nav - 1.0)
    g.nav_series.append((context.current_dt, nav))


def direction_text(d):
    return "LONG" if d > 0 else "FLAT"
