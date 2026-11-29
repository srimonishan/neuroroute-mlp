"""make_charts.py - Comparison charts and tables from run_optimizers.py output (Member 3).

Reads <results-dir>/manifest.json (so only runs from the latest experiment are
used), every run's metrics.csv, all_runs.csv and the summary CSVs, then writes:

    <results-dir>/figures/accuracy_vs_epochs.png   validation accuracy, mean ± std band
    <results-dir>/figures/loss_vs_epochs.png       training and validation loss panels
    <results-dir>/figures/epoch_time.png           mean training time per epoch
    <results-dir>/figures/route_cost.png           decoded tour cost vs NN and reference
    <results-dir>/tables/optimizer_comparison.{csv,md}
    <results-dir>/tables/route_comparison.{csv,md}

Usage (from the repository root):
    python experiments/make_charts.py
    python experiments/make_charts.py --results-dir results/quick
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")  # file output only; works headless on Windows/Linux/macOS
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation import DISPLAY_NAMES, format_table, mean_pm_std  # noqa: E402

# Fixed categorical order (validated colour-blind-safe adjacent palette), plus a
# second encoding (line style + marker) so identity never relies on colour alone.
STYLE = {
    "sgd": {"color": "#257de0", "linestyle": "-", "marker": "o"},
    "momentum": {"color": "#f47230", "linestyle": "--", "marker": "s"},
    "adagrad": {"color": "#00b894", "linestyle": "-.", "marker": "^"},
    "rmsprop": {"color": "#f2a600", "linestyle": ":", "marker": "D"},
    "adam": {"color": "#ee7fac", "linestyle": (0, (5, 1, 1, 1)), "marker": "v"},
}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
REFERENCE_INK = {"nn": "#666666", "ref": "#191919"}


def _apply_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlecolor": TEXT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "legend.frameon": False,
    })


def load_histories(results_dir: Path, runs: List[str]) -> pd.DataFrame:
    """Concatenate every run's metrics.csv with optimizer and seed columns."""
    frames = []
    for run in runs:
        path = results_dir / run / "metrics.csv"
        if not path.is_file():
            sys.exit(f"Missing {path}. Re-run experiments/run_optimizers.py.")
        name, seed = run.rsplit("_seed", 1)
        frames.append(pd.read_csv(path).assign(optimizer=name, seed=int(seed)))
    return pd.concat(frames, ignore_index=True)


def _epoch_band(history: pd.DataFrame, metric: str) -> Dict[str, pd.DataFrame]:
    """Per optimizer: epoch-wise mean and sample std (0 when only one seed)."""
    out = {}
    for name, group in history.groupby("optimizer", sort=False):
        stats = group.groupby("epoch")[metric].agg(["mean", "std"]).fillna(0.0)
        out[name] = stats
    return out


def _plot_curves(ax, history: pd.DataFrame, metric: str, optimizers: List[str], scale: float = 1.0) -> None:
    bands = _epoch_band(history, metric)
    n_epochs = int(history["epoch"].max())
    mark_every = max(1, n_epochs // 10)
    for name in optimizers:
        stats, style = bands[name], STYLE[name]
        epochs, mean, std = stats.index.to_numpy(), stats["mean"].to_numpy() * scale, stats["std"].to_numpy() * scale
        ax.fill_between(epochs, mean - std, mean + std, color=style["color"], alpha=0.15, linewidth=0)
        ax.plot(epochs, mean, label=DISPLAY_NAMES[name], color=style["color"], linestyle=style["linestyle"],
                marker=style["marker"], markersize=5, markevery=mark_every, linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_xlim(1, max(n_epochs, 2))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def _legend_right(ax) -> None:
    """Legend outside the plot area so it never hides a curve."""
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0)


def _subtitle(fig, manifest: dict) -> None:
    label = manifest.get("label", "baseline").upper()
    fig.text(0.5, -0.02,
             f"[{label}] Mean ± sample std across seeds {manifest['seeds']} | {manifest['epochs']} epochs, "
             f"batch size {manifest['batch_size']}, identical w0 and batch order per seed",
             ha="center", fontsize=8, color=TEXT_2)


def chart_accuracy(history, optimizers, manifest, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    _plot_curves(ax, history, "val_acc", optimizers, scale=100.0)
    ax.set_ylabel("Validation accuracy (%)")
    ax.set_title("Validation accuracy vs epochs - next-city classification (20 classes)")
    _legend_right(ax)
    _subtitle(fig, manifest)
    fig.savefig(out)
    plt.close(fig)


def chart_loss(history, optimizers, manifest, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, metric, title in zip(axes, ["train_loss", "val_loss"], ["Training loss", "Validation loss"]):
        _plot_curves(ax, history, metric, optimizers)
        ax.set_title(f"{title} vs epochs")
    axes[0].set_ylabel("Cross-entropy loss")
    _legend_right(axes[1])
    _subtitle(fig, manifest)
    fig.savefig(out)
    plt.close(fig)


def _label_tops(means, stds) -> np.ndarray:
    """Y position for value labels: top of the error bar (or bar when std is undefined)."""
    return means + np.nan_to_num(stds)


def _bars(ax, names: List[str], means, stds) -> None:
    x = np.arange(len(names))
    colors = [STYLE[n]["color"] for n in names]
    yerr = None if np.all(np.isnan(stds)) else np.nan_to_num(stds)
    ax.bar(x, means, width=0.6, color=colors, edgecolor="white", linewidth=2, yerr=yerr,
           error_kw={"ecolor": TEXT_2, "capsize": 4, "linewidth": 1})
    ax.set_xticks(x, [DISPLAY_NAMES[n] for n in names])
    ax.grid(axis="x", visible=False)


def chart_epoch_time(summary: pd.DataFrame, manifest, out: Path) -> None:
    names = summary["optimizer"].tolist()
    means = summary["mean_epoch_time_s_mean"].to_numpy() * 1000
    stds = summary["mean_epoch_time_s_std"].to_numpy() * 1000
    fig, ax = plt.subplots(figsize=(8, 4.5))
    _bars(ax, names, means, stds)
    for i, (m, top) in enumerate(zip(means, _label_tops(means, stds))):
        ax.annotate(f"{m:.0f} ms", xy=(i, top), xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_ylabel("Training time per epoch (ms)")
    ax.set_title("Training time per epoch (training loop only, excludes evaluation)")
    _subtitle(fig, manifest)
    fig.savefig(out)
    plt.close(fig)


def chart_route_cost(routing: pd.DataFrame, manifest, out: Path) -> None:
    names = routing["optimizer"].tolist()
    means = routing["mean_model_cost_mean"].to_numpy()
    stds = routing["mean_model_cost_std"].to_numpy()
    fig, ax = plt.subplots(figsize=(8, 4.8))
    _bars(ax, names, means, stds)
    nn_cost, ref_cost = routing["mean_nn_cost_mean"].iloc[0], routing["mean_ref_cost_mean"].iloc[0]
    for value, key, label in [(nn_cost, "nn", "Nearest Neighbour"), (ref_cost, "ref", "Reference (NN + 2-opt)")]:
        ax.axhline(value, color=REFERENCE_INK[key], linewidth=1.5, linestyle="--" if key == "nn" else "-",
                   label=f"{label}: {value:.1f}")
    for i, (m, top, gap) in enumerate(zip(means, _label_tops(means, stds), routing["mean_gap_vs_ref_pct_mean"])):
        ax.annotate(f"{m:.0f}\n({gap:+.0f}%)", xy=(i, top), xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_ylim(0, max(means.max(), nn_cost) * 1.22)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0, fontsize=8)
    ax.set_ylabel("Mean closed-tour cost (75 test instances)")
    ax.set_title("Decoded tour cost per optimizer (gap vs reference in brackets)")
    _subtitle(fig, manifest)
    fig.savefig(out)
    plt.close(fig)


def write_tables(summary: pd.DataFrame, routing: pd.DataFrame, tables_dir: Path) -> None:
    """Export formatted (mean ± std) comparison tables as CSV and markdown."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    opt_headers = ["Optimizer", "Learning rate", "Test accuracy (%)", "Best val accuracy (%)", "Best epoch",
                   "Final training loss", "Test loss", "Mean epoch time (s)"]
    opt_rows = [[
        DISPLAY_NAMES[s["optimizer"]], f"{s['lr']:g}",
        mean_pm_std(s["test_acc_mean"], s["test_acc_std"], scale=100),
        mean_pm_std(s["best_val_acc_mean"], s["best_val_acc_std"], scale=100),
        mean_pm_std(s["best_epoch_mean"], s["best_epoch_std"], digits=1),
        mean_pm_std(s["final_train_loss_mean"], s["final_train_loss_std"], digits=4),
        mean_pm_std(s["test_loss_mean"], s["test_loss_std"], digits=4),
        mean_pm_std(s["mean_epoch_time_s_mean"], s["mean_epoch_time_s_std"], digits=4),
    ] for _, s in summary.iterrows()]

    route_headers = ["Optimizer", "Valid tours (%)", "Mean model tour cost", "Nearest Neighbour cost",
                     "Reference cost", "Gap vs reference (%)"]
    route_rows = [[
        DISPLAY_NAMES[r["optimizer"]],
        mean_pm_std(r["valid_tour_rate_mean"], r["valid_tour_rate_std"], digits=1),
        mean_pm_std(r["mean_model_cost_mean"], r["mean_model_cost_std"]),
        f"{r['mean_nn_cost_mean']:.2f}",
        f"{r['mean_ref_cost_mean']:.2f}",
        mean_pm_std(r["mean_gap_vs_ref_pct_mean"], r["mean_gap_vs_ref_pct_std"]),
    ] for _, r in routing.iterrows()]

    for stem, headers, rows in [("optimizer_comparison", opt_headers, opt_rows),
                                ("route_comparison", route_headers, route_rows)]:
        pd.DataFrame(rows, columns=headers).to_csv(tables_dir / f"{stem}.csv", index=False)
        (tables_dir / f"{stem}.md").write_text(format_table(headers, rows, markdown=True) + "\n", encoding="utf-8")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Make comparison charts and tables from optimizer runs.")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results",
                        help="folder written by run_optimizers.py (default: results/)")
    args = parser.parse_args(argv)

    manifest_path = args.results_dir / "manifest.json"
    if not manifest_path.is_file():
        sys.exit(f"No manifest at {manifest_path}. Run python experiments/run_optimizers.py first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    history = load_histories(args.results_dir, manifest["runs"])
    summary = pd.read_csv(args.results_dir / "summary.csv")
    routing = pd.read_csv(args.results_dir / "routing_summary.csv")
    optimizers = summary["optimizer"].tolist()

    _apply_style()
    fig_dir = args.results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    chart_accuracy(history, optimizers, manifest, fig_dir / "accuracy_vs_epochs.png")
    chart_loss(history, optimizers, manifest, fig_dir / "loss_vs_epochs.png")
    chart_epoch_time(summary, manifest, fig_dir / "epoch_time.png")
    chart_route_cost(routing, manifest, fig_dir / "route_cost.png")
    write_tables(summary, routing, args.results_dir / "tables")

    for path in sorted(fig_dir.glob("*.png")) + sorted((args.results_dir / "tables").glob("*")):
        resolved = path.resolve()
        print("Saved", resolved.relative_to(ROOT).as_posix() if resolved.is_relative_to(ROOT) else resolved)


if __name__ == "__main__":
    main()
