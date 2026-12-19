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


def plot_actual_vs_predicted(actual, predicted, title: str, axis) -> None:
    """Points on the dashed diagonal are perfect predictions; distance from it is the error."""
    axis.scatter(actual, predicted, alpha=0.4, s=14)
    limits = [np.min(actual), np.max(actual)]
    axis.plot(limits, limits, "--", color="#c0504d")
    axis.set_title(title)
    axis.set_xlabel("actual rent (€)")
    axis.set_ylabel("predicted rent (€)")


def plot_residuals(actual, predicted, title: str, axis) -> None:
    """Residual = actual - predicted. A good model leaves a shapeless cloud around 0."""
    axis.scatter(predicted, np.asarray(actual) - np.asarray(predicted), alpha=0.4, s=14, color="#8064a2")
    axis.axhline(0, linestyle="--", color="#c0504d")
    axis.set_title(f"{title}: residuals")
    axis.set_xlabel("predicted rent (€)")
    axis.set_ylabel("actual - predicted (€)")


def plot_regression_diagnostics(actual, predicted, title: str) -> None:
    figure, (left_axis, right_axis) = plt.subplots(1, 2, figsize=(11, 4))
    plot_actual_vs_predicted(actual, predicted, title, left_axis)
    plot_residuals(actual, predicted, title, right_axis)
    plt.tight_layout()
    plt.show()
