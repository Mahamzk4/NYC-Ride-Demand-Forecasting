"""Generate the four report PDFs from saved run artifacts."""

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MaxNLocator


COLORS = {"linear_regression": "#0072B2", "historical_average_4w": "#52746C",
          "lstm_epoch_100": "#D55E00", "seasonal_naive": "#7D8693", "observed": "#142432"}
LABELS = {"linear_regression": "Linear regression", "historical_average_4w": "Historical average (4 weeks)",
          "lstm_epoch_100": "LSTM (epoch 100)", "seasonal_naive": "Seasonal naive", "observed": "Observed"}
SHORT = {"linear_regression": "Regression", "historical_average_4w": "Historical",
         "lstm_epoch_100": "LSTM", "seasonal_naive": "Seasonal", "observed": "Observed"}


def save(fig, output_dir, name):
    with (output_dir / f"{name}.pdf").open("xb") as file:
        fig.savefig(file, format="pdf", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("history", "comparison", "predictions", "examples", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": "#243647", "text.color": "#142432",
                         "axes.edgecolor": "#9AA8B2", "xtick.color": "#334858", "ytick.color": "#334858",
                         "axes.titleweight": "bold", "pdf.fonttype": 42})
    history = pd.read_csv(args.history)
    assert history.epoch.tolist() == list(range(1, 101))
    fig, ax = plt.subplots(figsize=(7.3, 3.6), layout="constrained")
    ax.plot(history.epoch, history.train_mse, color="#52667B", lw=1.8, label="Training")
    ax.plot(history.epoch, history.validation_mse, color=COLORS["lstm_epoch_100"], lw=2, label="Validation")
    ax.axvline(75, color="#83949F", lw=1, ls="--")
    ax.text(74, 13600, "Continuation after epoch 75", ha="right", color="#445565", fontsize=9)
    ax.set(yscale="log", xlabel="Epoch", ylabel="MSE (rides^2, log scale)", xlim=(1, 100),
           title="LSTM training and validation loss")
    ax.set_yticks([1000, 2000, 5000, 10000, 20000])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    ax.grid(axis="y", alpha=.22)
    ax.legend(frameon=False)
    save(fig, args.output_dir, "lstm_learning_curve")

    comparison = pd.read_csv(args.comparison)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True, layout="constrained")
    positions = np.arange(len(comparison))
    for ax, metric in zip(axes, ("mae", "rmse")):
        values = comparison[metric]
        bars = ax.barh(positions, values, color=[COLORS[m] for m in comparison.model], height=.62)
        ax.bar_label(bars, fmt="%.2f", padding=4)
        ax.set(xlabel=f"{metric.upper()} (rides)", xlim=(0, values.max() * 1.22))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis="x", alpha=.19)
        ax.set_axisbelow(True)
    axes[0].set_yticks(positions, [LABELS[m] for m in comparison.model])
    axes[0].invert_yaxis()
    fig.suptitle("Held-out forecast error across 536,257 zone-hours", fontweight="bold")
    save(fig, args.output_dir, "test_model_comparison")

    with np.load(args.predictions, allow_pickle=False) as forecast:
        dates = pd.DatetimeIndex(forecast["timestamps"])
        mask = (dates >= "2025-10-06") & (dates < "2025-10-13")
        assert mask.sum() == 168
        fig, axes = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True, layout="constrained")
        for ax, zone in zip(axes, (138, 132)):
            index = np.flatnonzero(forecast["zone_ids"] == zone).item()
            for name in ("observed", "linear_regression", "lstm_epoch_100"):
                ax.plot(dates[mask], forecast[name][mask, index], color=COLORS[name],
                        lw=1.7 if name == "observed" else 1.2, label=LABELS[name])
            ax.set(ylabel="Rides / hour", title=f"Zone {zone}", ylim=(0, None))
            ax.grid(axis="y", alpha=.19)
        axes[0].set_ylim(0, axes[0].get_ylim()[1] * 1.16)
        axes[0].legend(frameon=False, ncol=3, loc="upper right")
        axes[1].xaxis.set_major_locator(mdates.DayLocator())
        axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        axes[1].set(xlabel="Target hour (NYC local)", xlim=(dates[mask][0], dates[mask][-1]))
        fig.suptitle("Observed and predicted demand, October 6-12, 2025", fontweight="bold")
        save(fig, args.output_dir, "representative_zone_forecasts")

    examples = pd.read_csv(args.examples, parse_dates=["target_local_hour"])
    columns = ("observed", "seasonal_naive", "historical_average_4w", "linear_regression", "lstm_epoch_100")
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    for ax, row in zip(axes.flat, examples.itertuples(index=False)):
        counts = [getattr(row, name) for name in columns]
        bars = ax.bar(np.arange(len(columns)), counts, color=[COLORS[m] for m in columns], width=.65)
        ax.bar_label(bars, fmt="%.0f", padding=2, fontsize=8)
        ax.set_xticks(np.arange(len(columns)), [SHORT[m] for m in columns])
        ax.set(ylabel="Rides", ylim=(0, max(counts) * 1.24), title=row.case)
        ax.text(.01, .95, f"Zone {row.zone_id} | {row.target_local_hour:%b %d, %H:%M}",
                transform=ax.transAxes, va="top", color="#445565", fontsize=9)
        ax.grid(axis="y", alpha=.16)
        ax.set_axisbelow(True)
    for ax in list(axes.flat)[len(examples):]:
        ax.set_visible(False)
    fig.suptitle("LSTM forecast examples on the held-out set", fontweight="bold")
    save(fig, args.output_dir, "forecast_examples")


if __name__ == "__main__":
    main()
