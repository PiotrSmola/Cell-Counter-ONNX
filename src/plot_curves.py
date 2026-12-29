# python src/plot_curves.py --runs frozen_lr1e-2 finetune_lr1e-3 --labels "zamrożony backbone" "fine-tuning" --out training_curves.png
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator, NullFormatter

COLORS = ["#257de0", "#f47230", "#00b894"]
GRAY = "#666666"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    baselines = pd.read_csv("experiments/baselines_val.csv", index_col="baseline")
    linear_mae = baselines.loc["linear_on_brightness", "mae"]

    fig, (ax_loss, ax_mae) = plt.subplots(1, 2, figsize=(11, 4))
    for name, label, color in zip(args.runs, args.labels, COLORS):
        history = pd.read_csv(f"experiments/history/{name}.csv")
        ax_loss.plot(history["epoch"], history["train_loss"], color=color, linewidth=2, label=label)
        ax_mae.plot(history["epoch"], history["val_mae"], color=color, linewidth=2, label=label)
    ax_mae.axhline(linear_mae, color=GRAY, linestyle="--", linewidth=1,
                   label=f"regresja na jasności ({linear_mae:.2f})")

    ax_loss.set_title("Strata na train")
    ax_mae.set_title("MAE na val [komórki]")
    for ax in (ax_loss, ax_mae):
        ax.set_xlabel("epoka")
        ax.set_yscale("log")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    ticks = [1, 2, 5, 10, 20]
    ax_mae.set_yticks(ticks, labels=ticks)
    ax_mae.yaxis.set_minor_formatter(NullFormatter())

    fig.tight_layout()
    fig.savefig(Path("reports/figures") / args.out, dpi=150)


if __name__ == "__main__":
    main()
