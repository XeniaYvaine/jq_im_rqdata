from collections import OrderedDict
from datetime import datetime

import pandas as pd


"""
市场第一个 30F 动态监控 - 第一部分：市场宽度指标（米筐研究环境）

监控区间：
    09:31 ~ 10:00

基础指标：
    1) 上涨家数
    2) 下跌家数
    3) 平盘家数
    4) 涨跌比 = 上涨家数 / 下跌家数
    5) 净上涨家数 = 上涨家数 - 下跌家数
    6) 5分钟宽度动量 = 当前上涨家数 - 上一个5分钟展示点的上涨家数
       - 09:35 对比 09:31
       - 09:40 对比 09:35
       - 09:45 对比 09:40
       - ...
    7) 宽度动量方向：
       - > 0: 多
       - < 0: 空
       - = 0: 中性

默认口径：
    - 全A股: all_instruments(type='CS', market='cn')
    - 上涨/下跌/平盘：当前1分钟 close 相对上一交易日日线 close
    - 每分钟更新一次，但 5 分钟宽度动量只在每 5 分钟展示一次

使用方式：
    1) 在米筐研究环境中运行
    2) 直接执行 `result_df = run_historical_snapshot("2026-04-28")`

可选：
    - run_historical_snapshot('2026-04-28') 用于盘后回放
"""


START_TIME = "09:31"
END_TIME = "10:00"
DISPLAY_TIMES = {"09:35", "09:40", "09:45", "09:50", "09:55", "10:00"}
CHUNK_SIZE = 400
SAVE_CSV = False
CSV_PATH = "market_breadth_opening_30m.csv"


def get_trade_date(target_date=None):
    if target_date is None:
        return get_latest_trading_date(market="cn")

    if isinstance(target_date, str):
        target_date = pd.Timestamp(target_date).date()
    elif isinstance(target_date, datetime):
        target_date = target_date.date()

    trading_dates = get_trading_dates(target_date, target_date, market="cn")
    if not trading_dates:
        raise ValueError("指定日期不是A股交易日: {}".format(target_date))
    return trading_dates[0]


def get_all_a_stocks(trade_date):
    df = all_instruments(type="CS", date=trade_date, market="cn")
    if df is None or df.empty:
        raise ValueError("未获取到全A股票列表")

    if "order_book_id" not in df.columns:
        raise ValueError("all_instruments 返回结果缺少 order_book_id 列")

    stocks = df["order_book_id"].dropna().astype(str).tolist()
    return sorted(list(OrderedDict.fromkeys(stocks)))


def chunked(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i : i + size]


def reshape_minute_close(raw_df):
    """
    将米筐 get_price 的分钟数据统一转换为：
        index = datetime
        columns = order_book_id
        values = close
    """
    if raw_df is None or len(raw_df) == 0:
        return pd.DataFrame()

    if isinstance(raw_df.index, pd.MultiIndex):
        idx_names = list(raw_df.index.names)
        if idx_names != ["order_book_id", "datetime"]:
            raw_df.index = raw_df.index.set_names(["order_book_id", "datetime"])
        return raw_df

    raise ValueError("分钟行情结果不是 MultiIndex，请检查 rqdatac 返回格式。")


def reshape_daily_close(raw_df):
    if raw_df is None or len(raw_df) == 0:
        return pd.DataFrame()

    if isinstance(raw_df.index, pd.MultiIndex):
        idx_names = list(raw_df.index.names)
        if idx_names != ["order_book_id", "date"]:
            raw_df.index = raw_df.index.set_names(["order_book_id", "date"])
        return raw_df

    raise ValueError("日线行情结果不是 MultiIndex，请检查 rqdatac 返回格式。")


def fetch_previous_close_series(stocks, trade_date):
    prev_trade_date = get_previous_trading_date(trade_date, n=1, market="cn")
    prev_close_map = {}

    for chunk in chunked(stocks, CHUNK_SIZE):
        df = get_price(
            chunk,
            start_date=prev_trade_date,
            end_date=prev_trade_date,
            frequency="1d",
            fields=["close"],
            adjust_type="pre",
            skip_suspended=False,
            expect_df=True,
            market="cn",
        )
        df = reshape_daily_close(df)
        if df.empty:
            continue

        prev_close_part = df["close"].groupby(level=0).last()
        prev_close_map.update(prev_close_part.to_dict())

    return pd.Series(prev_close_map, dtype="float64").sort_index()


def fetch_opening_minute_data(stocks, trade_date):
    """
    拉取 09:31 ~ 10:00 的 1 分钟行情。

    返回：
        close_wide: 行=分钟, 列=股票
    """
    start_dt = pd.Timestamp("{} {}".format(trade_date, START_TIME))
    end_dt = pd.Timestamp("{} {}".format(trade_date, END_TIME))

    close_frames = []

    for chunk in chunked(stocks, CHUNK_SIZE):
        df = get_price(
            chunk,
            start_date=start_dt,
            end_date=end_dt,
            frequency="1m",
            fields=["close"],
            adjust_type="pre",
            skip_suspended=False,
            expect_df=True,
            market="cn",
        )
        df = reshape_minute_close(df)
        if df.empty:
            continue

        close_part = df["close"].unstack(0)
        close_frames.append(close_part)

    close_wide = pd.concat(close_frames, axis=1) if close_frames else pd.DataFrame()
    close_wide = close_wide.sort_index(axis=0).sort_index(axis=1)
    if not close_wide.empty:
        close_wide = close_wide[
            (close_wide.index >= start_dt) & (close_wide.index <= end_dt)
        ]
    return close_wide


def calc_breadth_snapshot(close_series, prev_close_series):
    aligned_prev_close = prev_close_series.reindex(close_series.index)
    valid_mask = close_series.notna() & aligned_prev_close.notna()

    valid_close = close_series[valid_mask]
    valid_prev_close = aligned_prev_close[valid_mask]
    if len(valid_close) == 0:
        return {
            "sample_size": 0,
            "up_count": 0,
            "down_count": 0,
            "flat_count": 0,
            "up_down_ratio": None,
            "net_up_count": 0,
        }

    up_count = int((valid_close > valid_prev_close).sum())
    down_count = int((valid_close < valid_prev_close).sum())
    flat_count = int((valid_close == valid_prev_close).sum())
    up_down_ratio = None if down_count == 0 else float(up_count) / float(down_count)

    return {
        "sample_size": int(len(valid_close)),
        "up_count": up_count,
        "down_count": down_count,
        "flat_count": flat_count,
        "up_down_ratio": up_down_ratio,
        "net_up_count": up_count - down_count,
    }


def is_display_time(ts):
    hhmm = pd.Timestamp(ts).strftime("%H:%M")
    return hhmm in DISPLAY_TIMES


def build_breadth_table(close_wide, prev_close_series):
    if close_wide.empty:
        return pd.DataFrame()

    records = []
    last_display_up_count = None

    for ts in close_wide.index:
        snapshot = calc_breadth_snapshot(close_wide.loc[ts], prev_close_series)
        row = {
            "时间": pd.Timestamp(ts).strftime("%H:%M"),
            "样本数": snapshot["sample_size"],
            "上涨家数": snapshot["up_count"],
            "下跌家数": snapshot["down_count"],
            "平盘家数": snapshot["flat_count"],
            "涨跌比": snapshot["up_down_ratio"],
            "净上涨家数": snapshot["net_up_count"],
            "5分钟宽度动量": None,
            "宽度方向": None,
            "是否展示时点": is_display_time(ts),
        }

        if row["时间"] == "09:31":
            last_display_up_count = snapshot["up_count"]
        elif row["是否展示时点"]:
            if last_display_up_count is not None:
                momentum = snapshot["up_count"] - last_display_up_count
                row["5分钟宽度动量"] = int(momentum)
                if momentum > 0:
                    row["宽度方向"] = "多"
                elif momentum < 0:
                    row["宽度方向"] = "空"
                else:
                    row["宽度方向"] = "中性"
            last_display_up_count = snapshot["up_count"]

        records.append(row)

    return pd.DataFrame(records)


def format_ratio(val):
    if val is None or pd.isna(val):
        return "--"
    return "{:.2f}".format(val)


def format_result_table(df):
    if df.empty:
        return df

    display_df = df.copy()
    display_df["涨跌比"] = display_df["涨跌比"].apply(format_ratio)
    display_df["5分钟宽度动量"] = display_df["5分钟宽度动量"].apply(
        lambda x: "" if pd.isna(x) else int(x)
    )
    display_df["宽度方向"] = display_df["宽度方向"].fillna("")
    return display_df


def print_result_table(df):
    if df.empty:
        print("无宽度结果数据")
        return

    display_df = format_result_table(df)
    cols = [
        "时间",
        "样本数",
        "上涨家数",
        "下跌家数",
        "平盘家数",
        "涨跌比",
        "净上涨家数",
        "5分钟宽度动量",
        "宽度方向",
    ]
    return display_df[cols]


def get_display_table(df):
    if df.empty:
        return df

    display_df = format_result_table(df)
    cols = [
        "时间",
        "样本数",
        "上涨家数",
        "下跌家数",
        "平盘家数",
        "涨跌比",
        "净上涨家数",
        "5分钟宽度动量",
        "宽度方向",
    ]
    return display_df[cols]


def save_result(df, path=CSV_PATH):
    if not SAVE_CSV or df.empty:
        return
    out_df = format_result_table(df)
    out_df.to_csv(path, index=False, encoding="utf-8-sig")
    print("\n结果已保存到: {}".format(path))


def run_historical_snapshot(target_date=None):
    """
    盘后回放/验数版本：
        一次性拉取 09:31 ~ 10:00 全部分钟数据并计算第一部分宽度指标。
    """
    trade_date = get_trade_date(target_date)
    stocks = get_all_a_stocks(trade_date)
    prev_close_series = fetch_previous_close_series(stocks, trade_date)
    close_wide = fetch_opening_minute_data(stocks, trade_date)
    result_df = build_breadth_table(close_wide, prev_close_series)
    result_df = get_display_table(result_df)

    print("\n交易日: {} | 股票数: {}".format(trade_date, len(stocks)))
    print("\n==== 开盘30分钟市场宽度（09:31-10:00） ====")
    return result_df


run_historical_snapshot("2026-04-28")


