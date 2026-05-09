# 股指期货策略编写指南（AI可执行版）

> 基于文件：`im_rsi_macd_optimized.py`  
> 目标：让任意代码生成 AI 读完本文后，能直接产出可回测、可迭代的 JoinQuant 股指期货策略代码。

---

## 1. 策略目标与交易框架

本策略是 **IM（中证1000股指期货）日内多头策略**，核心框架如下：

- **交易标的**：IM 当月主力合约（临近交割自动换月）
- **分析参考**：`000852.XSHG`（中证1000指数）
- **周期**：`1m`
- **方向**：默认仅做多（`side='long'`）
- **日内规则**：14:55 后强制平仓，不留隔夜
- **风控**：ATR 止损 + ATR 止盈 + 浮盈保本上移

---

## 2. AI 生成代码时必须实现的模块

AI 生成完整策略时，必须包含以下函数与职责：

1. `initialize(context)`  
   - 设置基准、真实价格、期货子账户、手续费、保证金、滑点
   - 注册 `before_market_open` 与 `market_open` 定时函数

2. `get_canshu(context)`  
   - 定义全局参数（周期、参考标的、ATR 参数、状态位）

3. `before_market_open(context)`  
   - 获取 IM 当月与次月合约
   - 判断交割日，必要时执行“先平旧仓、再开新仓”

4. `market_open(context)`  
   - 拉取 1 分钟行情（至少 close/high/low/open）
   - 计算技术指标（RSI、EXPMA、MACD、ATR）
   - 执行入场、止损、止盈、死叉平仓、14:55 强制开平/平仓逻辑

5. `_calc_atr(high, low, close, period)`  
   - ATR 计算函数，返回最新 ATR

6. `get_CCFX_end_date(future_code)`  
   - 返回合约到期日，用于换月

---

## 3. 参数规范（建议直接照搬）

```python
g.unit = '1m'
g.flag = True                  # True: 空仓可开仓；False: 持仓中
g.reference = "000852.XSHG"
g.long_short = 'long'
g.counts = 0                   # 当日开仓次数

g.atr_period = 20
g.stop_atr_mult = 1.5          # 止损距离 = 1.5 * ATR
g.take_profit_atr_mult = 3.0   # 止盈距离 = 3.0 * ATR
g.breakeven_atr_mult = 1.0     # 浮盈>=1ATR，止损抬到保本
```

---

## 4. 交易规则（可直接翻译成代码）

### 4.1 入场规则（09:31）

仅当满足以下条件时开多 1 手：

- 当前为空仓：`g.flag == True`
- 当日开仓次数不超过 1 次：`g.counts <= 1`
- `MACD[-1] > 0`
- 跳空约束：`open[-1] - close[-2] < 30`
- 均线条件：`exp1[-1] > exp2[-1]` 或 `CROSS(exp1, exp2)[-1] == True`
- 当前价不在涨跌停（`last_price != high_limit and last_price != low_limit`）

开仓成功后：

- `g.flag = False`
- `g.counts += 1`
- 记录 `g.entry_price`、`g.entry_atr`

### 4.2 持仓平仓规则（优先级）

持仓时按如下顺序判定：

1. **ATR 止损**  
   - `stop_price = entry_price - stop_atr_mult * entry_atr`
   - 若浮盈已达到 `breakeven_atr_mult * entry_atr`，则 `stop_price = max(stop_price, entry_price)`（保本）
   - 当 `price <= stop_price` 时平仓

2. **ATR 止盈**  
   - `take_profit_price = entry_price + take_profit_atr_mult * entry_atr`
   - 当 `price >= take_profit_price` 时平仓

3. **14:00 后 EXPMA 死叉平仓**  
   - 条件：`context.current_dt.hour >= 14 and CROSS(exp2, exp1)[-1]`

均需检查非涨跌停后再下平仓单。

### 4.3 尾盘强制规则

- **14:55 若当日从未开仓且当前空仓**：强制开 1 手（用于保持策略交易一致性）
- **14:55 及以后**：若仍持仓，强制平仓（不隔夜）

### 4.4 交割日换月

- 在 `before_market_open` 中判断当日是否为当月合约到期日
- 若是且持仓中：先平当月，再开次月；然后将当前合约切换为次月

---

## 5. AI 生成代码模板（最小可运行骨架）

```python
from jqdata import *
from MyTT import *

def initialize(context):
    get_canshu(context)
    set_benchmark('000300.XSHG')
    set_option('use_real_price', True)
    set_subportfolios([SubPortfolioConfig(cash=context.portfolio.starting_cash, type='index_futures')])
    set_order_cost(OrderCost(open_commission=0.000023, close_commission=0.000023, close_today_commission=0.000023), type='index_futures')
    set_option('futures_margin_rate', 0.15)
    set_slippage(StepRelatedSlippage(2))
    run_daily(before_market_open, time='09:30', reference_security=g.reference)
    run_daily(market_open, time='every_bar', reference_security=g.reference)

def get_canshu(context):
    # 按文档参数区填写
    pass

def before_market_open(context):
    # 获取IM当月/次月 + 交割日换月
    pass

def market_open(context):
    # 1) 拉行情 2) 算指标 3) 入场 4) 风控平仓 5) 尾盘处理
    pass

def _calc_atr(high, low, close, period):
    # ATR实现
    pass

def get_CCFX_end_date(future_code):
    return get_security_info(future_code).end_date
```

---

## 6. 给 AI 的“硬性约束清单”（避免生成无效代码）

让 AI 写代码时，明确要求：

- 必须使用 JoinQuant API（`order`、`order_target`、`get_future_contracts`、`get_price` 等）
- 交易账户类型必须是 `index_futures`
- `run_daily(..., time='every_bar')` 必须保留
- 入场时点必须是 `09:31`
- 14:55 强制平仓规则必须保留
- 交割日换月逻辑必须保留
- 止损止盈必须基于 ATR，不得改成固定点差
- 开平仓前必须检查涨跌停状态

---

## 7. 常见错误与修复建议

1. **错误：忘记设置期货子账户**  
   - 现象：下单报账户类型错误  
   - 修复：`set_subportfolios(... type='index_futures')`

2. **错误：`get_price` 的 `end_date` 超前**  
   - 现象：未来函数或数据异常  
   - 修复：使用 `context.current_dt` 作为 `end_date`

3. **错误：持仓查询对象为空**  
   - 现象：平仓逻辑报 `NoneType`  
   - 修复：先判断 `pos is not None and pos.total_amount > 0`

4. **错误：ATR 样本不足**  
   - 现象：ATR 为 `None`  
   - 修复：设置默认 ATR 回退值（如 30.0）

5. **错误：交割日未换月导致无法交易**  
   - 修复：每日开盘前刷新当月/次月合约并判断到期日

---

## 8. 推荐优化方向（在不破坏主逻辑前提下）

- 将 `09:31` 固定入场改为“时间窗入场”（如 09:31~10:00，首次触发即开）
- `g.counts` 支持可配置的“日内最大开仓次数”
- 增加波动过滤：ATR 低于阈值不交易，减少震荡磨损
- 增加成交量过滤，避免低流动性时段开仓
- 增加交易日志结构化输出（JSON）用于参数回放

---

## 9. 直接可用的 AI 提示词（复制即用）

```text
请基于 JoinQuant 编写一个股指期货 IM 日内策略，严格按以下规则实现：
1) 初始化中必须设置 index_futures 子账户、手续费、保证金、滑点。
2) before_market_open 中必须获取 IM 当月和次月合约，并实现交割日换月（先平后开）。
3) market_open 每分钟运行，使用 1m 数据计算 EXPMA、MACD、ATR。
4) 09:31 满足条件时开多1手：MACD>0、跳空<30、exp1>exp2或金叉，且不在涨跌停。
5) 持仓后按顺序执行：ATR止损、ATR止盈、14点后EXPMA死叉平仓。
6) 14:55 若当天未开仓则强制开1手；14:55及以后若有持仓则强制平仓。
7) 使用 g.flag 控制持仓状态，g.counts 控制开仓次数，并记录 entry_price/entry_atr。
8) 输出完整可运行代码，不要省略函数：initialize/get_canshu/before_market_open/market_open/_calc_atr/get_CCFX_end_date。
```

---

## 10. 无源码场景使用说明（给外部 AI）

如果目标 AI 看不到你的本地文件，也可以仅凭本文直接生成策略。请在提示词中明确：

1. 本文就是唯一规范来源，不依赖任何外部源码。  
2. 必须完整实现 6 个函数：`initialize`、`get_canshu`、`before_market_open`、`market_open`、`_calc_atr`、`get_CCFX_end_date`。  
3. 必须包含：09:31 入场、ATR 止损止盈、14:55 强制平仓、交割日换月。  
4. 必须使用 JoinQuant 期货账户配置和下单 API。  

可直接附加这句约束：

> “不要引用或假设任何本地文件；请仅根据我给你的文档规则输出完整可运行代码。”

