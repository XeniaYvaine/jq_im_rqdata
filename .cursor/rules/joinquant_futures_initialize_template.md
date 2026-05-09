# JoinQuant Futures Initialize Template (Mandatory)

在本仓库中，凡是生成聚宽期货策略代码时，`initialize(context)` 必须包含以下基础配置，且不得省略或替换：

```python
def initialize(context):
    # ===== 基础设置 =====
    set_benchmark('000852.XSHG')
    set_option('use_real_price', True)
    set_option('avoid_future_data', True)

    set_subportfolios([SubPortfolioConfig(cash=context.portfolio.starting_cash, type='index_futures')])
    # 期货类每笔交易时的手续费是：买入时万分之0.23,卖出时万分之0.23,平今仓为万分之0.23
    set_order_cost(OrderCost(open_commission=0.000023, close_commission=0.000023,close_today_commission=0.000023), type='index_futures')
    # 设定保证金比例
    set_option('futures_margin_rate', 0.15)
    # 设置期货交易的滑点
    set_slippage(StepRelatedSlippage(2))
```

说明：
- 此模板为固定模板，后续 LONG_ONLY / SHORT_ONLY / 其他聚宽期货策略均需遵守。
- 若策略还需其他初始化项，应在该模板之后追加，不得删除上述配置。
