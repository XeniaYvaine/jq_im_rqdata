# 聚宽 IM 股指期货策略 × 米筐 RQData 本地研究

本仓库仅收录与「中证 1000 股指期货（IM）在聚宽上迭代」以及「用米筐 RQData 做开盘阶段市场特征与因子研究/对账」直接相关的脚本与文档。

## 内容说明

| 类型 | 说明 |
|------|------|
| 根目录 `*.py` | 聚宽可回测的 IM 相关策略（如 `SHORT_ONLY`、`trend_*`、`joinquant_30m_zscore_*`、`im_*`、`jq_im_*`、`atr_*`、`railway_track_joinquant` 等） |
| `MyTT.py` | 部分策略依赖的技术指标库 |
| `market_*_rq.py` / `*_plot_rq.py` | 基于 `rqdatac` 的开盘 30 分钟市场维度数据与作图，用于与聚宽侧逻辑对照 |
| `米筐_遗传算法_中证1000.py` | 本地用 RQData 拉取指数行情、遗传算法挖掘因子类参数（需自行配置 `rqdatac` 账号） |
| `股指期货策略编写指南_AI可执行版.md` | 给 AI/人工用的策略规格说明，便于生成可回测代码 |
| `JoinQuant_数据获取函数使用方法.md` | 聚宽数据接口备忘 |
| `.cursor/rules/`、`/.cursor/skills/rqdata-generic-api/` | Cursor 规则与 RQData API 说明（迁移聚宽 ↔ 米筐时重点看 MultiIndex） |

## 使用提示

- **聚宽**：将对应策略单文件（及 `MyTT.py` 若被 `import`）复制到研究环境；股指期货需选择期货回测并配置子账户。
- **米筐**：先 `pip install rqdatac`，按官方方式 `rqdatac.init(...)`；`get_price` 等返回值常为 MultiIndex，详见 `.cursor/skills/rqdata-generic-api/SKILL.md`。
- 本目录与上级 `cursorcel` 大仓库相互独立维护；推送 GitHub 时请在**本目录**内执行 `git init` / `git remote` / `git push`（若已初始化则直接推送即可）。
