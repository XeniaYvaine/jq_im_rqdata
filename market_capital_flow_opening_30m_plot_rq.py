import matplotlib.pyplot as plt
import pandas as pd


def plot_capital_flow_lines(result_df, figsize=(14, 10)):
    if result_df.empty:
        raise ValueError("result_df 为空，无法绘图")

    df = result_df.copy()
    x = range(len(df))
    labels = df["时间"].tolist()

    # 把“亿元”文本转回数值（亿元）
    def parse_yi(s):
        if isinstance(s, str) and s.endswith("亿元"):
            try:
                return float(s[:-2])
            except ValueError:
                return None
        try:
            return float(s)
        except Exception:
            return None

    df["每分钟总成交额_亿"] = df["每分钟总成交额"].apply(parse_yi)
    df["累计成交额_亿"] = df["累计成交额"].apply(parse_yi)
    df["5分钟平均成交额_亿"] = df["5分钟平均成交额"].apply(parse_yi)
    df["上涨成交额_亿"] = df["上涨成交额"].apply(parse_yi)
    df["下跌成交额_亿"] = df["下跌成交额"].apply(parse_yi)
    df["成交额放大率"] = pd.to_numeric(df["成交额放大率"], errors="coerce")

    fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)

    axes[0].plot(x, df["每分钟总成交额_亿"], label="每分钟总成交额", linewidth=2, color="#1f77b4")
    axes[0].plot(x, df["5分钟平均成交额_亿"], label="5分钟平均成交额", linewidth=2, color="#ff7f0e")
    axes[0].set_title("成交额与5分钟均值（亿元）")
    axes[0].set_ylabel("亿元")
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.3)

    axes[1].plot(x, df["累计成交额_亿"], label="累计成交额", linewidth=2, color="#2ca02c")
    axes[1].set_title("累计成交额（亿元）")
    axes[1].set_ylabel("亿元")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.3)

    axes[2].plot(x, df["上涨成交额_亿"], label="上涨成交额", linewidth=2, color="#d62728")
    axes[2].plot(x, df["下跌成交额_亿"], label="下跌成交额", linewidth=2, color="#9467bd")
    axes[2].set_title("上涨 / 下跌成交额（亿元）")
    axes[2].set_ylabel("亿元")
    axes[2].legend(loc="upper right")
    axes[2].grid(alpha=0.3)

    for ax in axes:
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, rotation=45)
        ax.set_xlabel("时间")

    plt.tight_layout()
    return fig, axes


# 获取第五部分资金流向数据，并绘制折线图
result_df = run_capital_flow_snapshot("2026-04-29")
fig, axes = plot_capital_flow_lines(result_df)

