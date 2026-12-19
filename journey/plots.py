"""Charts that more than one model notebook draws."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_metric_comparison(table: pd.DataFrame, metric_names: list, title: str) -> None:
    """One bar chart per metric, models side by side, each bar labelled with its value."""
    figure, axes = plt.subplots(1, len(metric_names), figsize=(4.5 * len(metric_names), 3.8))
    for axis, metric in zip(np.atleast_1d(axes), metric_names):
        sns.barplot(x=table.index, y=table[metric], ax=axis, hue=table.index, legend=False)
        axis.set_title(metric)
        axis.set_xlabel("")
        axis.tick_params(axis="x", rotation=30)
        for container in axis.containers:
            axis.bar_label(container, fmt="%.2f", fontsize=8)
    figure.suptitle(title)
    plt.tight_layout()
    plt.show()
