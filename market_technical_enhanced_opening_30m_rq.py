import pandas as pd
import numpy as np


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


"""
市场第一个30F动态监控 - 第四部分（技术指标增强版）

监控对象：
    上证指数 000001.XSHG

监控区间：
    09:31 ~ 10:00

指标：
    1) RSI相对位置（近20个RSI值百分位，0最低，100最高）
    2) KDJ多空转换（K值与D值金叉/死叉）
    3) MACD柱状图变化（连续放大/连续缩小）
    4) 威廉指标（WR，超买超卖）
    5) CCI顺势指标（趋势强度）

关键要求：
    每个时点的指标计算输入长度固定为最近120条分钟数据。
"""


INDEX_CODE = "000001.XSHG"
START_TIME = "09:31"
END_TIME = "10:00"
LOOKBACK_START_TIME = "13:00"  # 上一交易日下午，确保当日09:31前有足够分钟bar
WINDOW_LEN = 120


def get_trade_date(target_date=None):
    if target_date is None:
        return get_latest_trading_date(market="cn")
    target_date = pd.Timestamp(target_date).date()
    trading_dates = get_trading_dates(target_date, target_date, market="cn")
    if not trading_dates:
        raise ValueError("指定日期不是A股交易日: {}".format(target_date))
    return trading_dates[0]


def reshape_minute_df(raw_df):
    if raw_df is None or len(raw_df) == 0:
        return pd.DataFrame()
    if isinstance(raw_df.index, pd.MultiIndex):
        names = list(raw_df.index.names)
        if names != ["order_book_id", "datetime"]:
            raw_df.index = raw_df.index.set_names(["order_book_id", "datetime"])
        return raw_df
    raise ValueError("分钟行情结果不是 MultiIndex")


def fetch_index_minute_data(trade_date, order_book_id=INDEX_CODE):
    prev_day = get_previous_trading_date(trade_date, n=1, market="cn")
    history_start_dt = pd.Timestamp("{} {}".format(prev_day, LOOKBACK_START_TIME))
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


def calc_rsi_percentile(rsi_window):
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


def build_technical_table(index_df, display_start_dt, display_end_dt):
    if index_df.empty:
        return pd.DataFrame()

    display_df = index_df[(index_df.index >= display_start_dt) & (index_df.index <= display_end_dt)].copy()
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
                "RSI相对位置": calc_rsi_percentile(rsi_arr),
                "KDJ的J值": j_last,
                "KDJ信号": calc_kdj_signal(k_arr, d_arr),
                "MACD柱变化": calc_macd_bar_trend(macd_hist),
                "威廉指标WR": wr_last,
                "威廉信号": calc_wr_signal(wr_last),
                "CCI": cci_last,
                "CCI趋势": calc_cci_signal(cci_last),
            }
        )

    return pd.DataFrame(records)


def run_technical_enhanced_snapshot(target_date=None, order_book_id=INDEX_CODE):
    trade_date = get_trade_date(target_date)
    index_df, display_start_dt, display_end_dt = fetch_index_minute_data(
        trade_date, order_book_id=order_book_id
    )
    result_df = build_technical_table(index_df, display_start_dt, display_end_dt)
    print("\n交易日: {} | 指数: {}".format(trade_date, order_book_id))
    print("\n==== 第四部分：技术指标增强（09:31-10:00） ====")
    return result_df


run_technical_enhanced_snapshot("2026-04-29")
