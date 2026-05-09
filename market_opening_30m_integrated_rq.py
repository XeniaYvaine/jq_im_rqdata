from collections import OrderedDict
from decimal import Decimal, ROUND_HALF_UP

import numpy as np
import pandas as pd


START_TIME = "09:31"
END_TIME = "10:00"
LOOKBACK_START_TIME = "14:45"
TECH_LOOKBACK_START_TIME = "13:00"
DISPLAY_TIMES = {"09:35", "09:40", "09:45", "09:50", "09:55", "10:00"}
CHUNK_SIZE = 400
INDEX_CODE = "000001.XSHG"
WINDOW_LEN = 120


def RD(N, D=3):
    return np.round(N, D)


def REF(S, N=1):
    return pd.Series(S).shift(N).values


def ABS(S):
    return np.abs(S)


def MAX(S1, S2):
    return np.maximum(S1, S2)


def MA(S, N):
    return pd.Series(S).rolling(N).mean().values


def EMA(S, N):
    return pd.Series(S).ewm(span=N, adjust=False).mean().values


def SMA(S, N, M=1):
    return pd.Series(S).ewm(alpha=M / N, adjust=False).mean().values


def HHV(S, N):
    return pd.Series(S).rolling(N).max().values


def LLV(S, N):
    return pd.Series(S).rolling(N).min().values


def AVEDEV(S, N):
    return pd.Series(S).rolling(N).apply(lambda x: (np.abs(x - x.mean())).mean()).values


def MACD(CLOSE, SHORT=12, LONG=26, M=9):
    DIF = EMA(CLOSE, SHORT) - EMA(CLOSE, LONG)
    DEA = EMA(DIF, M)
    MACD_VAL = (DIF - DEA) * 2
    return RD(DIF), RD(DEA), RD(MACD_VAL)


def KDJ(CLOSE, HIGH, LOW, N=9, M1=3, M2=3):
    RSV = (CLOSE - LLV(LOW, N)) / (HHV(HIGH, N) - LLV(LOW, N)) * 100
    K = EMA(RSV, (M1 * 2 - 1))
    D = EMA(K, (M2 * 2 - 1))
    J = K * 3 - D * 2
    return K, D, J


def RSI(CLOSE, N=24):
    DIF = CLOSE - REF(CLOSE, 1)
    return RD(SMA(MAX(DIF, 0), N) / SMA(ABS(DIF), N) * 100)


def WR(CLOSE, HIGH, LOW, N=10, N1=6):
    WR_VAL = (HHV(HIGH, N) - CLOSE) / (HHV(HIGH, N) - LLV(LOW, N)) * 100
    WR1 = (HHV(HIGH, N1) - CLOSE) / (HHV(HIGH, N1) - LLV(LOW, N1)) * 100
    return RD(WR_VAL), RD(WR1)


def CCI(CLOSE, HIGH, LOW, N=14):
    TP = (HIGH + LOW + CLOSE) / 3
    return (TP - MA(TP, N)) / (0.015 * AVEDEV(TP, N))


def get_trade_date(target_date=None):
    if target_date is None:
        return get_latest_trading_date(market="cn")
    target_date = pd.Timestamp(target_date).date()
    trading_dates = get_trading_dates(target_date, target_date, market="cn")
    if not trading_dates:
        raise ValueError("指定日期不是A股交易日: {}".format(target_date))
    return trading_dates[0]


def chunked(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i : i + size]


def get_all_a_stocks(trade_date):
    df = all_instruments(type="CS", date=trade_date, market="cn")
    if df is None or df.empty or "order_book_id" not in df.columns:
        raise ValueError("未获取到全A股票列表")
    stocks = df["order_book_id"].dropna().astype(str).tolist()
    return sorted(list(OrderedDict.fromkeys(stocks)))


def reshape_minute_df(raw_df):
    if raw_df is None or len(raw_df) == 0:
        return pd.DataFrame()
    if isinstance(raw_df.index, pd.MultiIndex):
        names = list(raw_df.index.names)
        if names != ["order_book_id", "datetime"]:
            raw_df.index = raw_df.index.set_names(["order_book_id", "datetime"])
        return raw_df
    raise ValueError("分钟行情结果不是 MultiIndex")


def reshape_daily_df(raw_df):
    if raw_df is None or len(raw_df) == 0:
        return pd.DataFrame()
    if isinstance(raw_df.index, pd.MultiIndex):
        names = list(raw_df.index.names)
        if names != ["order_book_id", "date"]:
            raw_df.index = raw_df.index.set_names(["order_book_id", "date"])
        return raw_df
    raise ValueError("日线行情结果不是 MultiIndex")


def fetch_previous_close_series(stocks, trade_date):
    prev_day = get_previous_trading_date(trade_date, n=1, market="cn")
    prev_close_map = {}
    for group in chunked(stocks, CHUNK_SIZE):
        df = get_price(
            group,
            start_date=prev_day,
            end_date=prev_day,
            frequency="1d",
            fields=["close"],
            adjust_type="pre",
            skip_suspended=False,
            expect_df=True,
            market="cn",
        )
        df = reshape_daily_df(df)
        if df.empty:
            continue
        prev_close_map.update(df["close"].groupby(level=0).last().to_dict())
    return pd.Series(prev_close_map, dtype="float64")


def fetch_st_flags(stocks):
    st_map = {}
    for group in chunked(stocks, CHUNK_SIZE):
        ins_group = instruments(group, market="cn")
        if not isinstance(ins_group, (list, tuple)):
            ins_group = [ins_group]
        for ins in ins_group:
            if ins is None:
                continue
            sid = getattr(ins, "order_book_id", None)
            special_type = getattr(ins, "special_type", None)
            st_map[sid] = special_type in ("ST", "StarST")
    return pd.Series(st_map, dtype="bool")


def fetch_suspended_flags(stocks, trade_date):
    def _to_bool_last(value):
        if value is None:
            return False
        if isinstance(value, bool):
            return value
        if isinstance(value, pd.DataFrame):
            if value.empty:
                return False
            return bool(value.iloc[-1, -1])
        if isinstance(value, pd.Series):
            if value.empty:
                return False
            return bool(value.iloc[-1])
        if isinstance(value, (list, tuple)):
            if len(value) == 0:
                return False
            return _to_bool_last(value[-1])
        return bool(value)

    suspended_map = {}
    date_str = str(trade_date)
    for code in stocks:
        flag = is_suspended(code, start_date=date_str, end_date=date_str)
        suspended_map[code] = _to_bool_last(flag)
    return pd.Series(suspended_map, dtype="bool")


def fetch_opening_close_wide(stocks, trade_date):
    start_dt = pd.Timestamp("{} {}".format(trade_date, START_TIME))
    end_dt = pd.Timestamp("{} {}".format(trade_date, END_TIME))
    frames = []
    for group in chunked(stocks, CHUNK_SIZE):
        df = get_price(
            group,
            start_date=start_dt,
            end_date=end_dt,
            frequency="1m",
            fields=["close"],
            adjust_type="pre",
            skip_suspended=False,
            expect_df=True,
            market="cn",
        )
        df = reshape_minute_df(df)
        if df.empty:
            continue
        frames.append(df["close"].unstack(0))
    close_wide = pd.concat(frames, axis=1) if frames else pd.DataFrame()
    close_wide = close_wide.sort_index().sort_index(axis=1)
    if not close_wide.empty:
        close_wide = close_wide[(close_wide.index >= start_dt) & (close_wide.index <= end_dt)]
    return close_wide


def fetch_index_minute_data(trade_date, order_book_id=INDEX_CODE):
    prev_trade_date = get_previous_trading_date(trade_date, n=1, market="cn")
    history_start_dt = pd.Timestamp("{} {}".format(prev_trade_date, LOOKBACK_START_TIME))
    display_start_dt = pd.Timestamp("{} {}".format(trade_date, START_TIME))
    display_end_dt = pd.Timestamp("{} {}".format(trade_date, END_TIME))
    df = get_price(
        order_book_id,
        start_date=history_start_dt,
        end_date=display_end_dt,
        frequency="1m",
        fields=["open", "high", "low", "close"],
        skip_suspended=False,
        expect_df=True,
        market="cn",
    )
    df = reshape_minute_df(df)
    if df.empty:
        return pd.DataFrame(), display_start_dt, display_end_dt
    single = df.loc[order_book_id].copy().sort_index()
    single = single[(single.index >= history_start_dt) & (single.index <= display_end_dt)]
    return single, display_start_dt, display_end_dt


def fetch_technical_index_data(trade_date, order_book_id=INDEX_CODE):
    prev_day = get_previous_trading_date(trade_date, n=1, market="cn")
    history_start_dt = pd.Timestamp("{} {}".format(prev_day, TECH_LOOKBACK_START_TIME))
    display_start_dt = pd.Timestamp("{} {}".format(trade_date, START_TIME))
    display_end_dt = pd.Timestamp("{} {}".format(trade_date, END_TIME))
    df = get_price(
        order_book_id,
        start_date=history_start_dt,
        end_date=display_end_dt,
        frequency="1m",
        fields=["high", "low", "close"],
        skip_suspended=False,
        expect_df=True,
        market="cn",
    )
    df = reshape_minute_df(df)
    if df.empty:
        return pd.DataFrame(), display_start_dt, display_end_dt
    index_df = df.loc[order_book_id].copy().sort_index()
    index_df = index_df[(index_df.index >= history_start_dt) & (index_df.index <= display_end_dt)]
    return index_df, display_start_dt, display_end_dt


def fetch_minute_close_turnover(stocks, trade_date):
    prev_day = get_previous_trading_date(trade_date, n=1, market="cn")
    history_start_dt = pd.Timestamp("{} {}".format(prev_day, LOOKBACK_START_TIME))
    display_start_dt = pd.Timestamp("{} {}".format(trade_date, START_TIME))
    display_end_dt = pd.Timestamp("{} {}".format(trade_date, END_TIME))
    close_frames = []
    turnover_frames = []
    for group in chunked(stocks, CHUNK_SIZE):
        df = get_price(
            group,
            start_date=history_start_dt,
            end_date=display_end_dt,
            frequency="1m",
            fields=["close", "total_turnover"],
            adjust_type="pre",
            skip_suspended=False,
            expect_df=True,
            market="cn",
        )
        df = reshape_minute_df(df)
        if df.empty:
            continue
        close_frames.append(df["close"].unstack(0))
        turnover_frames.append(df["total_turnover"].unstack(0))
    close_wide = pd.concat(close_frames, axis=1) if close_frames else pd.DataFrame()
    turnover_wide = pd.concat(turnover_frames, axis=1) if turnover_frames else pd.DataFrame()
    if not close_wide.empty:
        close_wide = close_wide.sort_index().sort_index(axis=1)
        close_wide = close_wide[(close_wide.index >= history_start_dt) & (close_wide.index <= display_end_dt)]
    if not turnover_wide.empty:
        turnover_wide = turnover_wide.sort_index().sort_index(axis=1)
        turnover_wide = turnover_wide[(turnover_wide.index >= history_start_dt) & (turnover_wide.index <= display_end_dt)]
    return close_wide, turnover_wide, display_start_dt, display_end_dt


def _format_ratio(val):
    if val is None or pd.isna(val):
        return "--"
    return "{:.2f}".format(val)


def _calc_limit_prices(prev_close, code):
    up_factor, down_factor = (1.20, 0.80) if (code.startswith("30") or code.startswith("68")) else (1.10, 0.90)
    prev_dec = Decimal(str(float(prev_close)))
    limit_up = float((prev_dec * Decimal(str(up_factor))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    limit_down = float((prev_dec * Decimal(str(down_factor))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    return limit_up, limit_down


def _safe_ratio(a, b):
    return "" if b == 0 else round(float(a) / float(b), 4)


def _safe_mean(series):
    return "" if series.empty else round(float(series.mean()), 4)


def _format_amount_yi(val):
    amount = float(val) / 1e8
    return "{}亿元".format(round(amount, 0) if amount >= 100 else round(amount, 2))


def run_breadth_snapshot(target_date=None):
    trade_date = get_trade_date(target_date)
    stocks = get_all_a_stocks(trade_date)
    prev_close = fetch_previous_close_series(stocks, trade_date)
    close_wide = fetch_opening_close_wide(stocks, trade_date)
    rows = []
    last_display_up_count = None
    for ts in close_wide.index:
        row_close = close_wide.loc[ts]
        aligned_prev = prev_close.reindex(row_close.index)
        valid = row_close.notna() & aligned_prev.notna()
        close_valid = row_close[valid]
        prev_valid = aligned_prev[valid]
        up_count = int((close_valid > prev_valid).sum())
        down_count = int((close_valid < prev_valid).sum())
        flat_count = int((close_valid == prev_valid).sum())
        ratio = None if down_count == 0 else float(up_count) / float(down_count)
        momentum_5m = None
        direction = None
        time_str = pd.Timestamp(ts).strftime("%H:%M")
        if time_str == "09:31":
            last_display_up_count = up_count
        elif time_str in DISPLAY_TIMES:
            if last_display_up_count is not None:
                momentum_5m = up_count - last_display_up_count
                direction = "多" if momentum_5m > 0 else ("空" if momentum_5m < 0 else "中性")
            last_display_up_count = up_count
        rows.append(
            {
                "时间": time_str,
                "样本数": int(len(close_valid)),
                "上涨家数": up_count,
                "下跌家数": down_count,
                "平盘家数": flat_count,
                "涨跌比": _format_ratio(ratio),
                "净上涨家数": up_count - down_count,
                "5分钟宽度动量": "" if momentum_5m is None else int(momentum_5m),
                "宽度方向": "" if direction is None else direction,
            }
        )
    print("\n交易日: {} | 股票数: {}".format(trade_date, len(stocks)))
    print("\n==== 第一部分：开盘30分钟市场宽度（09:31-10:00） ====")
    return pd.DataFrame(rows)


def run_index_momentum_snapshot(target_date=None, order_book_id=INDEX_CODE):
    trade_date = get_trade_date(target_date)
    index_df, display_start_dt, display_end_dt = fetch_index_minute_data(trade_date, order_book_id)
    display_df = index_df[(index_df.index >= display_start_dt) & (index_df.index <= display_end_dt)].copy()
    if display_df.empty:
        return pd.DataFrame()
    open_price = float(display_df["open"].iloc[0])
    roll_high = display_df["high"].cummax()
    roll_low = display_df["low"].cummin()
    rows = []
    for ts, row in display_df.iterrows():
        loc = index_df.index.get_loc(ts)
        close_price = float(row["close"])
        m5 = close_price / float(index_df["close"].iloc[loc - 5]) - 1.0 if loc >= 5 else None
        m15 = close_price / float(index_df["close"].iloc[loc - 15]) - 1.0 if loc >= 15 else None
        acc = (m5 - m15) if (m5 is not None and m15 is not None) else None
        price_range = float(roll_high.loc[ts] - roll_low.loc[ts])
        pos = None if price_range == 0 else (close_price - open_price) / price_range
        rows.append(
            {
                "时间": pd.Timestamp(ts).strftime("%H:%M"),
                "指数代码": order_book_id,
                "开盘价": round(open_price, 4),
                "最高价": round(float(roll_high.loc[ts]), 4),
                "最低价": round(float(roll_low.loc[ts]), 4),
                "收盘价": round(close_price, 4),
                "5分钟动量": "" if m5 is None else round(float(m5), 4),
                "15分钟动量": "" if m15 is None else round(float(m15), 4),
                "动量加速度": "" if acc is None else round(float(acc), 4),
                "相对开盘位置": "" if pos is None else round(float(pos), 4),
            }
        )
    print("\n交易日: {} | 指数: {}".format(trade_date, order_book_id))
    print("\n==== 第二部分：开盘30分钟指数动量（09:31-10:00） ====")
    return pd.DataFrame(rows)


def run_sentiment_snapshot(target_date=None):
    trade_date = get_trade_date(target_date)
    stocks = get_all_a_stocks(trade_date)
    prev_close = fetch_previous_close_series(stocks, trade_date)
    st_flags = fetch_st_flags(stocks)
    suspended_flags = fetch_suspended_flags(stocks, trade_date)
    close_wide = fetch_opening_close_wide(stocks, trade_date)
    rows = []
    for ts in close_wide.index:
        close_series = close_wide.loc[ts]
        aligned_prev = prev_close.reindex(close_series.index)
        aligned_st = st_flags.reindex(close_series.index).fillna(False)
        aligned_suspended = suspended_flags.reindex(close_series.index).fillna(False)
        valid = close_series.notna() & aligned_prev.notna() & (~aligned_suspended)
        c = close_series[valid]
        p = aligned_prev[valid]
        s = aligned_st[valid]
        if c.empty:
            continue
        ret = c / p - 1.0
        ret_non_st = ret[~s]
        up5 = int((ret_non_st > 0.05).sum())
        down5 = int((ret_non_st < -0.05).sum())
        limit_up = 0
        limit_down = 0
        for code in ret_non_st.index:
            lim_up, lim_down = _calc_limit_prices(p.loc[code], code)
            price = float(c.loc[code])
            if price >= lim_up:
                limit_up += 1
            if price <= lim_down:
                limit_down += 1
        st_ret = ret[s]
        st_up = int((st_ret > 0).sum())
        st_down = int((st_ret < 0).sum())
        kcb_ret = ret[ret.index.str.startswith("68")]
        main_ret = ret[
            ~ret.index.str.startswith("30")
            & ~ret.index.str.startswith("68")
            & ~ret.index.str.startswith("9")
        ]
        rows.append(
            {
                "时间": pd.Timestamp(ts).strftime("%H:%M"),
                "涨幅>5%个数": up5,
                "跌幅>5%个数": down5,
                "涨停家数": limit_up,
                "跌停家数": limit_down,
                "涨停/跌停比": _safe_ratio(limit_up, limit_down),
                "ST股涨跌比": _safe_ratio(st_up, st_down),
                "科创板平均涨幅": _safe_mean(kcb_ret),
                "主板平均涨幅": _safe_mean(main_ret),
            }
        )
    print("\n交易日: {} | 股票数: {}".format(trade_date, len(stocks)))
    print("\n==== 第三部分：开盘30分钟情绪指标（09:31-10:00） ====")
    return pd.DataFrame(rows)


def calc_rsi_signal(rsi_window):
    valid = pd.Series(rsi_window).dropna()
    if len(valid) == 0:
        return ""
    latest = float(valid.iloc[-1])
    if latest < 30:
        return "超卖"
    if latest > 80:
        return "超买"
    if 30 <= latest < 60:
        return "震荡"
    return "趋势"


def calc_kdj_signal(k_arr, d_arr):
    if len(k_arr) < 2 or len(d_arr) < 2:
        return ""
    k0, k1 = k_arr[-2], k_arr[-1]
    d0, d1 = d_arr[-2], d_arr[-1]
    if pd.isna(k0) or pd.isna(k1) or pd.isna(d0) or pd.isna(d1):
        return ""
    golden = (k0 <= d0) and (k1 > d1)
    dead = (k0 >= d0) and (k1 < d1)
    if golden:
        return "KD金叉"
    if dead:
        return "KD死叉"
    return "无"


def calc_macd_bar_trend(macd_hist):
    s = pd.Series(macd_hist).dropna()
    if len(s) < 3:
        return ""
    a, b, c = float(s.iloc[-3]), float(s.iloc[-2]), float(s.iloc[-1])
    if c > b > a:
        return "连续放大"
    if c < b < a:
        return "连续缩小"
    return "震荡"


def calc_wr_signal(wr_value):
    if wr_value == "" or pd.isna(wr_value):
        return ""
    v = float(wr_value)
    if v <= 20:
        return "超买"
    if v >= 80:
        return "超卖"
    return "中性"


def calc_cci_signal(cci_value):
    if cci_value == "" or pd.isna(cci_value):
        return ""
    v = float(cci_value)
    if v >= 100:
        return "强势"
    if v <= -100:
        return "弱势"
    return "震荡"


def run_technical_enhanced_snapshot(target_date=None, order_book_id=INDEX_CODE):
    trade_date = get_trade_date(target_date)
    index_df, display_start_dt, display_end_dt = fetch_technical_index_data(trade_date, order_book_id)
    display_df = index_df[(index_df.index >= display_start_dt) & (index_df.index <= display_end_dt)].copy()
    if display_df.empty:
        return pd.DataFrame()
    records = []
    for ts in display_df.index:
        window = index_df.loc[:ts].tail(WINDOW_LEN)
        if len(window) < WINDOW_LEN:
            continue
        close = window["close"].values
        high = window["high"].values
        low = window["low"].values
        rsi_arr = RSI(close, N=6)
        k_arr, d_arr, j_arr = KDJ(close, high, low, N=9, M1=3, M2=3)
        _dif, _dea, macd_hist = MACD(close, SHORT=12, LONG=26, M=9)
        wr_arr, _ = WR(close, high, low, N=10, N1=6)
        cci_arr = CCI(close, high, low, N=14)
        rsi_last = "" if pd.isna(rsi_arr[-1]) else round(float(rsi_arr[-1]), 2)
        j_last = "" if pd.isna(j_arr[-1]) else round(float(j_arr[-1]), 2)
        wr_last = "" if pd.isna(wr_arr[-1]) else round(float(wr_arr[-1]), 2)
        cci_last = "" if pd.isna(cci_arr[-1]) else round(float(cci_arr[-1]), 2)
        records.append(
            {
                "时间": pd.Timestamp(ts).strftime("%H:%M"),
                "指数代码": INDEX_CODE,
                "RSI": rsi_last,
                "RSI相对位置": calc_rsi_signal(rsi_arr),
                "KDJ的J值": j_last,
                "KDJ信号": calc_kdj_signal(k_arr, d_arr),
                "MACD柱变化": calc_macd_bar_trend(macd_hist),
                "威廉指标WR": wr_last,
                "威廉信号": calc_wr_signal(wr_last),
                "CCI": cci_last,
                "CCI趋势": calc_cci_signal(cci_last),
            }
        )
    print("\n交易日: {} | 指数: {}".format(trade_date, order_book_id))
    print("\n==== 第四部分：技术指标增强（09:31-10:00） ====")
    return pd.DataFrame(records)


def run_capital_flow_snapshot(target_date=None):
    trade_date = get_trade_date(target_date)
    stocks = get_all_a_stocks(trade_date)
    prev_close = fetch_previous_close_series(stocks, trade_date)
    suspended_flags = fetch_suspended_flags(stocks, trade_date)
    close_wide, turnover_wide, display_start_dt, display_end_dt = fetch_minute_close_turnover(stocks, trade_date)
    rows = []
    minute_total_list = []
    display_minute_total_list = []
    common_index = close_wide.index.intersection(turnover_wide.index)
    for ts in common_index:
        close_series = close_wide.loc[ts]
        turnover_series = turnover_wide.loc[ts]
        aligned_prev = prev_close.reindex(close_series.index)
        aligned_suspended = suspended_flags.reindex(close_series.index).fillna(False)
        valid = (
            close_series.notna()
            & turnover_series.notna()
            & aligned_prev.notna()
            & (~aligned_suspended)
        )
        c = close_series[valid]
        t = turnover_series[valid]
        p = aligned_prev[valid]
        total_turnover = float(t.sum()) if len(t) > 0 else 0.0
        minute_total_list.append(total_turnover)
        avg_5m_turnover = ""
        turnover_amplification = ""
        if len(minute_total_list) >= 5:
            avg_5m_turnover = float(sum(minute_total_list[-5:]) / 5.0)
        if len(minute_total_list) >= 6:
            prev_5m_avg = float(sum(minute_total_list[-6:-1]) / 5.0)
            turnover_amplification = _safe_ratio(total_turnover, prev_5m_avg)
        if display_start_dt <= ts <= display_end_dt:
            display_minute_total_list.append(total_turnover)
        cumulative_turnover = float(sum(display_minute_total_list))
        if not (display_start_dt <= ts <= display_end_dt):
            continue
        up_mask = c > p
        down_mask = c < p
        up_turnover = float(t[up_mask].sum()) if up_mask.any() else 0.0
        down_turnover = float(t[down_mask].sum()) if down_mask.any() else 0.0
        rows.append(
            {
                "时间": pd.Timestamp(ts).strftime("%H:%M"),
                "每分钟总成交额": _format_amount_yi(total_turnover),
                "累计成交额": _format_amount_yi(cumulative_turnover),
                "5分钟平均成交额": "" if avg_5m_turnover == "" else _format_amount_yi(avg_5m_turnover),
                "成交额放大率": turnover_amplification,
                "上涨成交额": _format_amount_yi(up_turnover),
                "下跌成交额": _format_amount_yi(down_turnover),
            }
        )
    print("\n交易日: {} | 股票数: {}".format(trade_date, len(stocks)))
    print("\n==== 第五部分：开盘30分钟资金流向代理（09:31-10:00） ====")
    return pd.DataFrame(rows).reset_index(drop=True)


def run_all_opening_snapshots(target_date=None, index_code=INDEX_CODE):
    breadth_df = run_breadth_snapshot(target_date=target_date)
    index_df = run_index_momentum_snapshot(target_date=target_date, order_book_id=index_code)
    sentiment_df = run_sentiment_snapshot(target_date=target_date)
    technical_df = run_technical_enhanced_snapshot(target_date=target_date, order_book_id=index_code)
    capital_flow_df = run_capital_flow_snapshot(target_date=target_date)
    index_df = index_df[
        [
            "时间",
            "5分钟动量",
            "15分钟动量",
            "动量加速度",
            "相对开盘位置",
        ]
    ]
    technical_df = technical_df[
        [
            "时间",
            "RSI相对位置",
            "KDJ信号",
            "MACD柱变化",
            "威廉信号",
            "CCI趋势",
        ]
    ]
    merged_df = breadth_df.merge(index_df, on="时间", how="left")
    merged_df = merged_df.merge(sentiment_df, on="时间", how="left")
    merged_df = merged_df.merge(technical_df, on="时间", how="left")
    merged_df = merged_df.merge(capital_flow_df, on="时间", how="left")
    return {
        "第一部分_市场宽度": breadth_df,
        "第二部分_指数动量": index_df,
        "第三部分_情绪指标": sentiment_df,
        "第四部分_技术增强": technical_df,
        "第五部分_资金流向": capital_flow_df,
        "总表": merged_df,
    }


all_results = run_all_opening_snapshots("2026-04-29")
breadth_df = all_results["第一部分_市场宽度"]
index_momentum_df = all_results["第二部分_指数动量"]
sentiment_df = all_results["第三部分_情绪指标"]
technical_enhanced_df = all_results["第四部分_技术增强"]
capital_flow_df = all_results["第五部分_资金流向"]
merged_df = all_results["总表"]
