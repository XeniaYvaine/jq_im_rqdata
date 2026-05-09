import matplotlib.pyplot as plt
import pandas as pd


def plot_breadth_lines(result_df, figsize=(14, 10)):
    if result_df.empty:
        raise ValueError("result_df 为空，无法绘图")

    df = result_df.copy()
    x = range(len(df))
    labels = df["时间"].tolist()

    df["涨跌比"] = pd.to_numeric(df["涨跌比"], errors="coerce")
    df["5分钟宽度动量"] = pd.to_numeric(df["5分钟宽度动量"], errors="coerce")

    fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)

    axes[0].plot(x, df["上涨家数"], label="上涨家数", linewidth=2, color="#d62728")
    axes[0].plot(x, df["下跌家数"], label="下跌家数", linewidth=2, color="#2ca02c")
    axes[0].plot(x, df["平盘家数"], label="平盘家数", linewidth=2, color="#7f7f7f")
    axes[0].set_title("开盘30分钟市场宽度家数变化")
    axes[0].set_ylabel("家数")
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.3)

    axes[1].plot(x, df["涨跌比"], label="涨跌比", linewidth=2, color="#1f77b4")
    axes[1].set_title("涨跌比")
    axes[1].set_ylabel("比值")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.3)

    momentum_df = df[df["5分钟宽度动量"].notna()].copy()
    momentum_x = [labels.index(t) for t in momentum_df["时间"]]
    axes[2].plot(x, [0] * len(df), linestyle="--", linewidth=1, color="#999999")
    axes[2].plot(
        momentum_x,
        momentum_df["5分钟宽度动量"],
        marker="o",
        linewidth=2,
        color="#9467bd",
        label="5分钟宽度动量",
    )
    axes[2].set_title("5分钟宽度动量")
    axes[2].set_ylabel("动量")
    axes[2].legend(loc="upper right")
    axes[2].grid(alpha=0.3)

    for ax in axes:
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, rotation=45)
        ax.set_xlabel("时间")

    plt.tight_layout()
    return fig, axes


# 这里直接使用你已经计算好的第一部分结果表 result_df
fig, axes = plot_breadth_lines(result_df)
