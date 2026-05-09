import matplotlib.pyplot as plt
import pandas as pd


def plot_index_momentum_lines(result_df, figsize=(14, 10)):
    if result_df.empty:
        raise ValueError("result_df 为空，无法绘图")

    df = result_df.copy()
    x = range(len(df))
    labels = df["时间"].tolist()

    numeric_cols = ["5分钟动量", "15分钟动量", "动量加速度", "相对开盘位置"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)

    axes[0].plot(x, df["5分钟动量"], label="5分钟动量", linewidth=2, color="#d62728")
    axes[0].plot(x, df["15分钟动量"], label="15分钟动量", linewidth=2, color="#1f77b4")
    axes[0].set_title("开盘30分钟指数动量")
    axes[0].set_ylabel("动量")
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.3)

    axes[1].plot(x, [0] * len(df), linestyle="--", linewidth=1, color="#999999")
    axes[1].plot(x, df["动量加速度"], label="动量加速度", linewidth=2, color="#ff7f0e")
    axes[1].set_title("动量加速度")
    axes[1].set_ylabel("加速度")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.3)

    axes[2].plot(x, [0] * len(df), linestyle="--", linewidth=1, color="#999999")
    axes[2].plot(x, df["相对开盘位置"], label="相对开盘位置", linewidth=2, color="#2ca02c")
    axes[2].set_title("相对开盘位置")
    axes[2].set_ylabel("位置")
    axes[2].legend(loc="upper right")
    axes[2].grid(alpha=0.3)

    for ax in axes:
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, rotation=45)
        ax.set_xlabel("时间")

    plt.tight_layout()
    return fig, axes


# 获取第二部分上证指数动量数据，并绘制折线图
result_df = run_index_momentum_snapshot("2026-04-29")
fig, axes = plot_index_momentum_lines(result_df)
