import pandas as pd
from decimal import Decimal, ROUND_HALF_UP


"""
市场第一个30F动态监控 - 第三部分（情绪与涨跌停）

监控区间：
    09:31 ~ 10:00

指标：
    1) 涨幅>5%个数
    2) 跌幅>5%个数
    3) 涨停家数
    4) 跌停家数
    5) 涨停/跌停比
    6) ST股涨跌比
    7) 科创板平均涨幅
    8) 主板平均涨幅

关键口径：
    - 涨停/跌停按“当前价 vs 昨收”计算
    - 涨跌停价采用四舍五入保留2位小数
    - 主板默认10%涨跌停，科创板(68开头)/创业板(30开头)默认20%
    - ST股不纳入涨跌停统计
    - ST判定按 instruments(...).special_type in {"ST", "StarST"}
"""


START_TIME = "09:31"
END_TIME = "10:00"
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


def fetch_minute_close_wide(stocks, trade_date):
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
        # 兼容 bool / Series / DataFrame / list 等返回
        suspended_map[code] = _to_bool_last(flag)
    return pd.Series(suspended_map, dtype="bool")


def calc_limit_prices(prev_close, code):
    if code.startswith("30") or code.startswith("68"):
        up_factor, down_factor = 1.20, 0.80
    else:
        up_factor, down_factor = 1.10, 0.90
    prev_close_dec = Decimal(str(float(prev_close)))
    limit_up = float((prev_close_dec * Decimal(str(up_factor))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    limit_down = float((prev_close_dec * Decimal(str(down_factor))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    return limit_up, limit_down


def safe_ratio(numerator, denominator):
    if denominator == 0:
        return ""
    return round(float(numerator) / float(denominator), 4)


def safe_mean(series):
    if series.empty:
        return ""
    return round(float(series.mean()), 4)


def build_sentiment_table(close_wide, prev_close_series, st_flags, suspended_flags):
    if close_wide.empty:
        return pd.DataFrame()

    records = []
    for ts in close_wide.index:
        close_series = close_wide.loc[ts]
        aligned_prev = prev_close_series.reindex(close_series.index)
        aligned_st = st_flags.reindex(close_series.index).fillna(False)
        aligned_suspended = suspended_flags.reindex(close_series.index).fillna(False)

        valid_mask = close_series.notna() & aligned_prev.notna() & (~aligned_suspended)
        close_valid = close_series[valid_mask]
        prev_valid = aligned_prev[valid_mask]
        st_valid = aligned_st[valid_mask]

        if close_valid.empty:
            continue

        ret = close_valid / prev_valid - 1.0
        non_st_mask = ~st_valid
        ret_non_st = ret[non_st_mask]

        up_gt_5 = int((ret_non_st > 0.05).sum())
        down_lt_5 = int((ret_non_st < -0.05).sum())

        limit_up_count = 0
        limit_down_count = 0
        for code in ret_non_st.index:
            c = float(close_valid.loc[code])
            p = float(prev_valid.loc[code])
            limit_up, limit_down = calc_limit_prices(p, code)
            if c >= limit_up:
                limit_up_count += 1
            if c <= limit_down:
                limit_down_count += 1

        st_ret = ret[st_valid]
        st_up = int((st_ret > 0).sum())
        st_down = int((st_ret < 0).sum())

        kechuang_ret = ret[ret.index.str.startswith("68")]
        # 主板：剔除 30(创业板) / 68(科创板) / 9(北交所)
        mainboard_mask = (
            ~ret.index.str.startswith("30")
            & ~ret.index.str.startswith("68")
            & ~ret.index.str.startswith("9")
        )
        mainboard_ret = ret[mainboard_mask]

        records.append(
            {
                "时间": pd.Timestamp(ts).strftime("%H:%M"),
                "涨幅>5%个数": up_gt_5,
                "跌幅>5%个数": down_lt_5,
                "涨停家数": limit_up_count,
                "跌停家数": limit_down_count,
                "涨停/跌停比": safe_ratio(limit_up_count, limit_down_count),
                "ST股涨跌比": safe_ratio(st_up, st_down),
                "科创板平均涨幅": safe_mean(kechuang_ret),
                "主板平均涨幅": safe_mean(mainboard_ret),
            }
        )

    return pd.DataFrame(records)


def run_sentiment_snapshot(target_date=None):
    trade_date = get_trade_date(target_date)
    stocks = get_all_a_stocks(trade_date)
    prev_close = fetch_prev_close_series(stocks, trade_date)
    st_flags = fetch_st_flags(stocks)
    suspended_flags = fetch_suspended_flags(stocks, trade_date)
    close_wide = fetch_minute_close_wide(stocks, trade_date)
    result_df = build_sentiment_table(close_wide, prev_close, st_flags, suspended_flags)

    print("\n交易日: {} | 股票数: {}".format(trade_date, len(stocks)))
    print("\n==== 开盘30分钟情绪指标（09:31-10:00） ====")
    return result_df


run_sentiment_snapshot("2026-04-28")
