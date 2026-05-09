import pandas as pd


"""
市场第一个30F动态监控 - 第五部分（资金流向代理）

监控区间：
    09:31 ~ 10:00

指标：
    1) 每分钟总成交额
    2) 累计成交额
    3) 5分钟平均成交额
    4) 成交额放大率
    5) 上涨成交额
    6) 下跌成交额

口径：
    - 全A股
    - 1分钟数据
    - 过滤全天停牌股票
    - 上涨/下跌判断基于 当前分钟close 相对 昨日收盘价
"""


START_TIME = "09:31"
END_TIME = "10:00"
LOOKBACK_START_TIME = "14:45"
CHUNK_SIZE = 400


def get_trade_date(target_date=None):
    if target_date is None:
        return get_latest_trading_date(market="cn")
    target_date = pd.Timestamp(target_date).date()
    trading_dates = get_trading_dates(target_date, target_date, market="cn")
    if not trading_dates:
        raise ValueError("指定日期不是A股交易日: {}".format(target_date))
    return trading_dates[0]


def get_all_a_stocks(trade_date):
    df = all_instruments(type="CS", date=trade_date, market="cn")
    if df is None or df.empty or "order_book_id" not in df.columns:
        raise ValueError("未获取到全A股票列表")
    return sorted(df["order_book_id"].dropna().astype(str).unique().tolist())


def chunked(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i : i + size]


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


def fetch_prev_close_series(stocks, trade_date):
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


def _round_amt(val):
    return round(float(val), 2)


def _format_amount_yi(val):
    amount = float(val) / 1e8
    return "{}亿元".format(round(amount, 0) if amount >= 100 else round(amount, 2))


def _safe_ratio(numerator, denominator):
    if denominator in ("", None) or pd.isna(denominator) or float(denominator) == 0:
        return ""
    return round(float(numerator) / float(denominator), 4)


def build_capital_flow_table(close_wide, turnover_wide, prev_close, suspended_flags, display_start_dt, display_end_dt):
    if close_wide.empty or turnover_wide.empty:
        return pd.DataFrame()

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

    result_df = pd.DataFrame(rows)
    if result_df.empty:
        return result_df
    return result_df.reset_index(drop=True)


def run_capital_flow_snapshot(target_date=None):
    trade_date = get_trade_date(target_date)
    stocks = get_all_a_stocks(trade_date)
    prev_close = fetch_prev_close_series(stocks, trade_date)
    suspended_flags = fetch_suspended_flags(stocks, trade_date)
    close_wide, turnover_wide, display_start_dt, display_end_dt = fetch_minute_close_turnover(stocks, trade_date)
    result_df = build_capital_flow_table(
        close_wide,
        turnover_wide,
        prev_close,
        suspended_flags,
        display_start_dt,
        display_end_dt,
    )

    print("\n交易日: {} | 股票数: {}".format(trade_date, len(stocks)))
    print("\n==== 第五部分：开盘30分钟资金流向代理（09:31-10:00） ====")
    return result_df


run_capital_flow_snapshot("2026-04-29")
