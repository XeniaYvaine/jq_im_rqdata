"""
市场第一个 30F 动态监控 - 第二部分：指数动量（大盘方向）

监控区间：
    09:31 ~ 10:00

指标说明：
    1) 5分钟动量 = close_t / close_t-5 - 1
    2) 15分钟动量 = close_t / close_t-15 - 1
    3) 动量加速度 = 5分钟动量 - 15分钟动量
    4) 相对开盘位置 = (close - open_0931) / (high_0931_到_t - low_0931_到_t)

默认说明：
    - 使用 1 分钟指数数据
    - 默认指数代码可在 INDEX_CODE 中修改
    - 盘后验收版，只展示指定交易日 09:31-10:00 的数据
    - 动量窗口使用跨日分钟bar滚动，历史从上一交易日 14:45 开始取数

使用方式：
    1) 在米筐研究环境中运行
    2) 直接执行 `run_index_momentum_snapshot("2026-04-28")`
"""


START_TIME = "09:31"
END_TIME = "10:00"
LOOKBACK_START_TIME = "14:45"
INDEX_CODE = "000001.XSHG"


def get_trade_date(target_date=None):
    if target_date is None:
        return get_latest_trading_date(market="cn")

    target_date = pd.Timestamp(target_date).date()

    trading_dates = get_trading_dates(target_date, target_date, market="cn")
    if not trading_dates:
        raise ValueError("指定日期不是A股交易日: {}".format(target_date))
    return trading_dates[0]


def reshape_minute_price(raw_df):
    if raw_df is None or len(raw_df) == 0:
        return pd.DataFrame()

    if isinstance(raw_df.index, pd.MultiIndex):
        idx_names = list(raw_df.index.names)
        if idx_names != ["order_book_id", "datetime"]:
            raw_df.index = raw_df.index.set_names(["order_book_id", "datetime"])
        return raw_df

    raise ValueError("分钟行情结果不是 MultiIndex，请检查米筐返回格式。")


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
    df = reshape_minute_price(df)
    if df.empty:
        return pd.DataFrame()

    single = df.loc[order_book_id].copy()
    single = single.sort_index()
    single = single[(single.index >= history_start_dt) & (single.index <= display_end_dt)]
    return single, display_start_dt, display_end_dt


def calc_relative_open_position(close_price, open_price, rolling_high, rolling_low):
    price_range = rolling_high - rolling_low
    if pd.isna(price_range) or price_range == 0:
        return None
    return (close_price - open_price) / price_range


def build_index_momentum_table(index_df, display_start_dt, display_end_dt, order_book_id=INDEX_CODE):
    if index_df.empty:
        return pd.DataFrame()

    display_df = index_df[(index_df.index >= display_start_dt) & (index_df.index <= display_end_dt)].copy()
    if display_df.empty:
        return pd.DataFrame()

    open_price = float(display_df["open"].iloc[0])
    session_rolling_high = display_df["high"].cummax()
    session_rolling_low = display_df["low"].cummin()

    records = []
    for ts, row in display_df.iterrows():
        close_price = float(row["close"])
        loc = index_df.index.get_loc(ts)

        momentum_5m = None
        if loc >= 5:
            close_5m_ago = float(index_df["close"].iloc[loc - 5])
            momentum_5m = close_price / close_5m_ago - 1.0

        momentum_15m = None
        if loc >= 15:
            close_15m_ago = float(index_df["close"].iloc[loc - 15])
            momentum_15m = close_price / close_15m_ago - 1.0

        acceleration = None
        if momentum_5m is not None and momentum_15m is not None:
            acceleration = momentum_5m - momentum_15m

        relative_open_position = calc_relative_open_position(
            close_price=close_price,
            open_price=open_price,
            rolling_high=float(session_rolling_high.loc[ts]),
            rolling_low=float(session_rolling_low.loc[ts]),
        )

        records.append(
            {
                "时间": pd.Timestamp(ts).strftime("%H:%M"),
                "指数代码": order_book_id,
                "开盘价": open_price,
                "最高价": float(session_rolling_high.loc[ts]),
                "最低价": float(session_rolling_low.loc[ts]),
                "收盘价": close_price,
                "5分钟动量": momentum_5m,
                "15分钟动量": momentum_15m,
                "动量加速度": acceleration,
                "相对开盘位置": relative_open_position,
            }
        )

    return pd.DataFrame(records)


def format_pct(val, digits=4):
    if val is None or pd.isna(val):
        return ""
    return round(float(val), digits)


def format_price(val, digits=4):
    if val is None or pd.isna(val):
        return ""
    return round(float(val), digits)


def get_display_table(df):
    if df.empty:
        return df

    display_df = df.copy()
    price_cols = ["开盘价", "最高价", "最低价", "收盘价"]
    pct_cols = ["5分钟动量", "15分钟动量", "动量加速度", "相对开盘位置"]

    for col in price_cols:
        display_df[col] = display_df[col].apply(format_price)

    for col in pct_cols:
        display_df[col] = display_df[col].apply(format_pct)

    cols = [
        "时间",
        "指数代码",
        "开盘价",
        "最高价",
        "最低价",
        "收盘价",
        "5分钟动量",
        "15分钟动量",
        "动量加速度",
        "相对开盘位置",
    ]
    return display_df[cols]


def run_index_momentum_snapshot(target_date=None, order_book_id=INDEX_CODE):
    """
    盘后回放/验数版本：
        一次性拉取上一交易日 14:45 到指定交易日 10:00 的指数1分钟数据，
        用跨日滚动窗口计算动量，并只展示指定交易日 09:31 ~ 10:00 的结果。
    """
    trade_date = get_trade_date(target_date)
    index_df, display_start_dt, display_end_dt = fetch_index_minute_data(
        trade_date, order_book_id=order_book_id
    )
    result_df = build_index_momentum_table(
        index_df,
        display_start_dt=display_start_dt,
        display_end_dt=display_end_dt,
        order_book_id=order_book_id,
    )
    result_df = get_display_table(result_df)

    print("\n交易日: {} | 指数: {}".format(trade_date, order_book_id))
    print("\n==== 开盘30分钟指数动量（09:31-10:00） ====")
    return result_df


run_index_momentum_snapshot("2026-04-28")
