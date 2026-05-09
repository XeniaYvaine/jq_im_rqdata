---
name: rqdata-generic-api
description: Explain Ricequant RQData or rqdatac function usage, return types, common parameters, and index behavior. Use when working with Ricequant, RQData, rqdatac, 米筐, 米筐量化, 行情函数, 合约函数, 交易日函数, or when adapting JoinQuant strategy code to Ricequant APIs. Emphasize that get_price and get_vwap commonly return MultiIndex results.
---

# RQData Generic API

## When To Use

Use this skill when the task involves `Ricequant` / `RQData` / `rqdatac` function usage, especially:

- explaining how a 米筐平台函数 works
- summarizing parameters or return values
- converting 聚宽 / JoinQuant code to `rqdatac`
- diagnosing index or field errors after `get_price(...)`
- explaining instrument metadata or trading-calendar helpers

Prioritize these functions:

- `all_instruments`
- `instruments`
- `get_price`
- `get_trading_dates`
- `get_previous_trading_date`
- `get_next_trading_date`
- `get_latest_trading_date`
- `get_future_latest_trading_date`
- `get_trading_periods`
- `get_yield_curve`
- `get_vwap`

## Most Important Rule

For `get_price(...)` and often `get_vwap(...)`, assume the result uses `pandas.MultiIndex` unless proven otherwise.

Common index layouts:

- daily / weekly bars: `['order_book_id', 'date']`
- minute / tick data: `['order_book_id', 'datetime']`

Do not assume a flat date index. Even when only one instrument is requested, examples are often still shown with `order_book_id` as the first index level.

Use these checks first:

```python
type(df)
df.index.names
df.columns
```

Use these reshaping patterns:

```python
# 取单个标的
single = df.loc['000001.XSHE']

# 取单个标的的 close
close_single = df.loc['000001.XSHE', 'close']

# 转成宽表: 行是时间, 列是标的
close_wide = df['close'].unstack(0)
```

## Default Answer Structure

When explaining a Ricequant function, use this order:

1. Function purpose
2. Key parameters worth remembering
3. Return type
4. Index structure
5. Common fields or attributes
6. One or two practical caveats

If the user asks about "索引" or "返回结果怎么取值", explicitly name the index levels and say whether the result is `MultiIndex`.

## Function Notes

### `all_instruments(type=None, date=None, market='cn')`

Purpose:

- fetch instrument lists for a market or asset type

Return:

- `pandas.DataFrame`

Common columns:

- `order_book_id`
- `symbol`
- `abbrev_symbol`
- `type`
- `exchange`
- `listed_date`
- `de_listed_date`

Usage notes:

- suitable for building stock pools, futures universes, ETF lists
- `type='CS'` usually means stocks
- `type='Future'` usually means futures

### `instruments(order_book_ids, market='cn')`

Purpose:

- fetch detailed metadata for one or more instruments

Return:

- one `Instrument` object
- or a list of `Instrument` objects

Usage notes:

- usually not a `DataFrame`
- access fields with attributes such as `ins.symbol`, `ins.exchange`, `ins.listed_date`
- when summarizing this function, mention object attributes rather than DataFrame columns

### `get_price(order_book_ids, start_date=None, end_date=None, frequency='1d', fields=None, adjust_type='pre', skip_suspended=False, expect_df=True, time_slice=None, market='cn')`

Purpose:

- core market data API for weekly, daily, minute, and tick data

Return:

- typically `pandas.DataFrame`

Common frequencies:

- `1w`
- `1d`
- `1m`
- `5m`
- `15m`
- `60m`
- `tick`

Common bar fields:

- `open`
- `close`
- `high`
- `low`
- `volume`
- `total_turnover`
- `limit_up`
- `limit_down`
- `num_trades`
- `prev_close`

Common futures or options fields:

- `open_interest`
- `settlement`
- `prev_settlement`
- `trading_date`
- `dominant_id`

Common tick fields:

- `last`
- `a1` to `a5`
- `a1_v` to `a5_v`
- `b1` to `b5`
- `b1_v` to `b5_v`
- `change_rate`

Critical caveats:

- warn that the result commonly uses `MultiIndex`
- `adjust_type` mainly applies to stocks and ETFs daily or minute data
- tick data is not adjusted
- weekly data `1w` is synthesized from daily data
- for large minute or tick pulls, prefer fewer instruments per request
- `time_slice` filters after retrieval, so cost may still be high

### `get_trading_dates(start_date, end_date, market='cn')`

Purpose:

- return the trading calendar between two dates

Return:

- `list[datetime.date]`

### `get_previous_trading_date(date, n=1, market='cn')`

### `get_next_trading_date(date, n=1, market='cn')`

### `get_latest_trading_date(market='cn')`

### `get_future_latest_trading_date(market='cn')`

Purpose:

- trading-day helper functions for equities or futures calendars

Return:

- `datetime.date`

Usage notes:

- `get_future_latest_trading_date(...)` follows futures trading-day rules and can differ from equity calendar logic because of night-session handling

### `get_trading_periods(...)`

Purpose:

- return continuous auction trading periods for an instrument

Usage notes:

- prefer this over deprecated `get_trading_hours(...)`

### `get_yield_curve(start_date=None, end_date=None, tenor=None, market='cn')`

Purpose:

- fetch China government bond yield curve data

Return:

- `pandas.DataFrame`

Index:

- single-level date index

Columns:

- tenor buckets such as `0S`, `1M`, `3M`, `1Y`, `10Y`

### `get_vwap(order_book_ids, start_date=None, end_date=None, frequency='1d')`

Purpose:

- fetch VWAP for daily or minute frequency

Return:

- typically `pandas.Series`

Index:

- commonly `MultiIndex`
- daily: `['order_book_id', 'date']`
- minute: `['order_book_id', 'datetime']`

## Instrument Code Conventions

Common code formats:

- Shenzhen stock: `000001.XSHE`
- Shanghai stock: `600000.XSHG`
- index: `000300.XSHG`
- futures: `IF88`, `AG2209`
- options: numeric codes such as `10000615`

Do not omit exchange suffixes for A-share equities, ETFs, and indexes.

## Minimal Examples

```python
from rqdatac import all_instruments, instruments, get_price

stocks = all_instruments(type='CS')
info = instruments('000001.XSHE')

df = get_price(
    '000001.XSHE',
    start_date='20240101',
    end_date='20240131',
    frequency='1d',
)

print(type(df))
print(df.index.names)
```

```python
df = get_price(
    ['000001.XSHE', '000002.XSHE'],
    start_date='20240101',
    end_date='20240131',
    frequency='1d',
    fields='close',
)

close_wide = df['close'].unstack(0)
```
