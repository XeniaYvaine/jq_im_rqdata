# JoinQuant 数据获取函数使用方法

本文整理聚宽（JoinQuant）在策略中最常用的数据获取函数，重点说明“何时用、怎么用、返回什么、常见坑”。

> 适用场景：回测 / 模拟 / 研究环境。不同环境下部分函数可用性略有差异，请以官方 API 文档最新说明为准。

---

## 1. `get_price`：通用历史行情获取（多标的、多字段）

### 作用
- 获取一个或多个标的在某段时间内的行情数据。
- 适合做批量拉取和离线分析。

### 常见签名
```python
get_price(
    security,
    start_date=None,
    end_date=None,
    frequency='daily',
    fields=None,
    skip_paused=False,
    fq='pre',
    count=None
)
```

### 关键参数
- `security`：单个标的（如 `000001.XSHE`）或标的列表。
- `start_date` / `end_date`：开始、结束时间。
- `frequency`：`daily` / `1m` 等。
- `fields`：如 `['open','close','high','low','volume','money']`。
- `fq`：复权方式，常见 `pre`（前复权）、`post`（后复权）、`None`（不复权）。

### 示例
```python
df = get_price(
    ['000001.XSHE', '600519.XSHG'],
    start_date='2025-01-01',
    end_date='2025-03-31',
    frequency='daily',
    fields=['open', 'close', 'volume'],
    fq='pre'
)
```

### 注意事项
- 回测中避免拿“未来时间”数据（`end_date` 不应超当前回测时点）。
- 多标的时返回结构会更复杂，建议先打印 `type(df)` 和 `df.head()` 看结构。

---

## 2. `history`：多标的、单字段的窗口数据

### 作用
- 取“最近 N 个周期”的历史数据。
- 常用于因子/信号计算中的滑动窗口。

### 常见签名
```python
history(
    count,
    unit='1d',
    field='close',
    security_list=None,
    df=True,
    skip_paused=False,
    fq='pre'
)
```

### 示例
```python
close_df = history(
    count=20,
    unit='1d',
    field='close',
    security_list=['000001.XSHE', '600519.XSHG'],
    df=True
)
```

### 返回
- `df=True`：`DataFrame`（行是时间，列是标的）。
- `df=False`：字典或数组结构（更轻量，速度通常更快）。

### 适用建议
- 你只要“多标的+单字段”时，`history` 往往比 `get_price` 更直接。

---

## 3. `attribute_history`：单标的、多字段窗口数据

### 作用
- 获取单只标的最近 N 个周期多个字段。
- 常用于单标的择时、K 线形态、波动率计算。

### 常见签名
```python
attribute_history(
    security,
    count,
    unit='1d',
    fields=('close',),
    skip_paused=True,
    df=True,
    fq='pre'
)
```

### 示例
```python
h = attribute_history(
    '600519.XSHG',
    count=30,
    unit='1d',
    fields=['open', 'high', 'low', 'close', 'volume'],
    df=True
)
```

### 适用建议
- 单标的且要多个字段：优先考虑 `attribute_history`。

---

## 4. `get_bars`：高性能 K 线获取（尤其在策略循环里）

### 作用
- 获取指定标的的 K 线条目，通常在性能上更友好。
- 高频场景或循环调用里常见。

### 示例
```python
bars = get_bars(
    '000001.XSHE',
    count=50,
    unit='1d',
    fields=['date', 'open', 'high', 'low', 'close', 'volume'],
    include_now=False,
    df=True
)
```

### 适用建议
- 若你在 `handle_data` 或定时函数中反复拉数据，优先测试 `get_bars` 性能。

---

## 5. `get_current_data`：当前截面的实时/准实时信息

### 作用
- 获取当前时点的标的信息（如是否停牌、涨跌停状态、名称等）。

### 示例
```python
current = get_current_data()
is_paused = current['000001.XSHE'].paused
name = current['000001.XSHE'].name
```

### 常见用途
- 下单前过滤停牌股、ST、涨跌停不可成交标的。

---

## 6. `get_fundamentals`：财务与估值数据查询

### 作用
- 通过 `query(...)` 获取财务报表、估值、指标等结构化数据。

### 常见签名
```python
get_fundamentals(query_object, date=None, statDate=None)
```

### 示例（按交易日查询估值）
```python
q = query(
    valuation.code,
    valuation.market_cap,
    valuation.pe_ratio,
    indicator.roe
).filter(
    valuation.code.in_(['000001.XSHE', '600519.XSHG'])
)

fund_df = get_fundamentals(q, date='2025-12-31')
```

### 注意事项
- `date` 和 `statDate` 通常二选一使用。
- 财报数据有披露时滞，做回测时要注意“可得性时点”避免未来函数。

---

## 7. 成分股/行业/概念数据函数（选股常用）

### 常见函数
- `get_index_stocks(index_code, date=None)`：指数成分股。
- `get_industry_stocks(industry_code, date=None)`：行业成分股。
- `get_concept_stocks(concept_code, date=None)`：概念成分股。

### 示例
```python
hs300 = get_index_stocks('000300.XSHG', date='2025-12-31')
```

### 用途
- 构建股票池、行业中性约束、主题策略初筛。

---

## 8. 典型策略数据流（推荐模板）

1. 用 `get_index_stocks` 取初始股票池。  
2. 用 `get_current_data` 过滤停牌/ST/异常状态。  
3. 用 `history` / `attribute_history` 计算技术因子。  
4. 用 `get_fundamentals` 叠加基本面约束。  
5. 形成目标持仓并下单。  

---

## 9. 常见坑与排查建议

- **未来函数问题**：检查时间参数是否超过当前回测时点。  
- **复权不一致**：统一 `fq`，否则训练与实盘信号可能错位。  
- **字段缺失/NaN**：停牌、上市不满窗口期、财报未披露都会导致缺值。  
- **性能瓶颈**：循环内少量高频请求优先试 `get_bars(df=False)`。  
- **标的后缀错误**：深市 `.XSHE`，沪市 `.XSHG`。  

---

## 10. 最小可运行示例（组合使用）

```python
def before_trading_start(context):
    # 1) 股票池：沪深300
    stocks = get_index_stocks('000300.XSHG')

    # 2) 过滤停牌
    cur = get_current_data()
    stocks = [s for s in stocks if not cur[s].paused]

    # 3) 取最近20日收盘价，算简单动量
    close_df = history(20, unit='1d', field='close', security_list=stocks, df=True)
    mom = close_df.iloc[-1] / close_df.iloc[0] - 1

    # 4) 取前20名动量股
    context.target = list(mom.sort_values(ascending=False).head(20).index)
```

---

## 参考链接

- JoinQuant API 文档入口：<https://www.joinquant.com/api?f=home&m=footer>  
- 数据获取函数（页面锚点）：<https://www.joinquant.com/help/api/help#api:%E6%95%B0%E6%8D%AE%E8%8E%B7%E5%8F%96%E5%87%BD%E6%95%B0>  
- API 帮助页（同站可替代入口）：<https://www.joinquant.com/help/api/help?name=api>  

