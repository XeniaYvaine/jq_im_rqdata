import matplotlib.pyplot as plt
import pandas as pd


def plot_sentiment_lines(result_df, figsize=(14, 10)):
    if result_df.empty:
        raise ValueError("result_df 为空，无法绘图")

    df = result_df.copy()
    x = range(len(df))
    labels = df["时间"].tolist()

    numeric_cols = [
        "涨幅>5%个数",
        "跌幅>5%个数",
        "涨停家数",
        "跌停家数",
        "涨停/跌停比",
        "ST股涨跌比",
        "科创板平均涨幅",
        "主板平均涨幅",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)

    axes[0].plot(x, df["涨幅>5%个数"], label="涨幅>5%个数", linewidth=2, color="#d62728")
    axes[0].plot(x, df["跌幅>5%个数"], label="跌幅>5%个数", linewidth=2, color="#1f77b4")
    axes[0].set_title("强弱股数量（涨幅>5% / 跌幅>5%）")
    axes[0].set_ylabel("家数")
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.3)

    axes[1].plot(x, df["涨停家数"], label="涨停家数", linewidth=2, color="#ff7f0e")
    axes[1].plot(x, df["跌停家数"], label="跌停家数", linewidth=2, color="#2ca02c")
    axes[1].set_title("涨停 / 跌停家数")
    axes[1].set_ylabel("家数")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.3)

    axes[2].plot(x, df["科创板平均涨幅"], label="科创板平均涨幅", linewidth=2, color="#9467bd")
    axes[2].plot(x, df["主板平均涨幅"], label="主板平均涨幅", linewidth=2, color="#8c564b")
    axes[2].set_title("科创板 / 主板平均涨幅")
    axes[2].set_ylabel("涨幅")
    axes[2].legend(loc="upper right")
    axes[2].grid(alpha=0.3)

    for ax in axes:
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, rotation=45)
        ax.set_xlabel("时间")

    plt.tight_layout()
    return fig, axes


# 获取第三部分情绪指标数据，并绘制折线图
result_df = run_sentiment_snapshot("2026-04-29")
fig, axes = plot_sentiment_lines(result_df)

