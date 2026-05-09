import matplotlib.pyplot as plt
import pandas as pd


def _encode_category_series(series):
    cat = pd.Categorical(series.fillna(""))
    return cat.codes, list(cat.categories)


def plot_technical_signals(result_df, figsize=(14, 12)):
    if result_df.empty:
        raise ValueError("result_df 为空，无法绘图")

    df = result_df.copy()
    x = range(len(df))
    labels = df["时间"].tolist()

    signal_cols = [
        "RSI相对位置",
        "KDJ信号",
        "MACD柱变化",
        "威廉信号",
        "CCI趋势",
    ]

    fig, axes = plt.subplots(len(signal_cols), 1, figsize=figsize, sharex=True)

    for ax, col in zip(axes, signal_cols):
        codes, categories = _encode_category_series(df[col])
        ax.plot(x, codes, marker="o", linewidth=2)
        ax.set_title(col)
        ax.set_yticks(range(len(categories)))
        ax.set_yticklabels(categories)
        ax.grid(alpha=0.3)

    axes[-1].set_xticks(list(x))
    axes[-1].set_xticklabels(labels, rotation=45)
    axes[-1].set_xlabel("时间")

    plt.tight_layout()
    return fig, axes


# 获取第四部分技术指标增强数据，并绘制信号可视化
result_df = run_technical_enhanced_snapshot("2026-04-29")
fig, axes = plot_technical_signals(result_df)

