"""run_optimizers.py - Controlled five-optimizer comparison (Member 3).

For every seed, one MLP is created with that seed and its initial weights w0 are
saved. Each optimizer run then restores w0, builds a brand-new optimizer (clean
state) and trains with the same epochs, batch size and seeded batch order. The
best-validation checkpoint is evaluated once on the test split and decoded into
tours on the held-out test instances. The order in which the five optimizers run
is shuffled per seed, so slow drift in machine speed does not always penalise
the same optimizer's epoch times.

Usage (from the repository root):
    python experiments/run_optimizers.py --quick
    python experiments/run_optimizers.py
    python experiments/run_optimizers.py --epochs 100 --seeds 1 2 3 --lr-adam 0.002
"""

import argparse
import csv
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation import DISPLAY_NAMES, aggregate_by_optimizer, format_table, mean_pm_std  # noqa: E402
from src.models import MLP  # noqa: E402
from src.optimizers import OPTIMIZERS, get_optimizer  # noqa: E402
from src.routing import evaluate_routing  # noqa: E402
from src.training import evaluate, train  # noqa: E402

DATA_PATH = ROOT / "data" / "processed" / "processed.npz"
RESULTS_DIR = ROOT / "results"
DEFAULT_LRS = {"sgd": 0.05, "momentum": 0.05, "adagrad": 0.05, "rmsprop": 0.001, "adam": 0.001}
MODEL_CONFIG = {"input_dim": 60, "hidden_dims": [128, 64], "output_dim": 20, "activation": "relu"}
METRIC_COLUMNS = ["epoch", "train_loss", "val_loss", "val_acc", "epoch_time_s"]
SUMMARY_METRICS = ["test_acc", "test_loss", "best_val_acc", "best_epoch", "final_train_loss", "mean_epoch_time_s"]
ROUTING_METRICS = ["valid_tour_rate", "mean_model_cost", "mean_nn_cost", "mean_ref_cost", "mean_gap_vs_ref_pct"]


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the controlled five-optimizer MLP comparison.")
    parser.add_argument("--epochs", type=int, default=50, help="epochs per run (default: 50)")
    parser.add_argument("--batch-size", type=int, default=64, help="mini-batch size (default: 64)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44],
                        help="seeds; each seed sets w0 and the batch order (default: 42 43 44)")
    parser.add_argument("--optimizers", nargs="+", choices=list(OPTIMIZERS), default=list(OPTIMIZERS),
                        help="subset of optimizers to run (default: all five)")
    for name, lr in DEFAULT_LRS.items():
        parser.add_argument(f"--lr-{name}", type=float, default=lr, help=f"{name} learning rate (default: {lr})")
    parser.add_argument("--quick", action="store_true",
                        help="smoke test: 3 epochs, first seed only, writes to results/quick/")
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="processed .npz dataset")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="results folder (default: results/, or results/quick/ with --quick)")
    parser.add_argument("--label", default="baseline",
                        help="experiment label stored in configs, manifest and charts (default: baseline)")
    args = parser.parse_args(argv)

    if args.quick:
        args.epochs = 3
        args.seeds = args.seeds[:1]
    if args.output_dir is None:
        args.output_dir = RESULTS_DIR / "quick" if args.quick else RESULTS_DIR
    if args.epochs <= 0 or args.batch_size <= 0:
        parser.error("--epochs and --batch-size must be positive.")
    return args


def optimizer_run_order(optimizers: List[str], seed: int) -> List[str]:
    """Seeded shuffle of the optimizer execution order (timing fairness only).

    Uses its own generator, so it never affects weights or batch order.
    """
    order = np.random.default_rng(seed).permutation(len(optimizers))
    return [optimizers[i] for i in order]


def display_path(path: Path) -> str:
    """Repo-relative POSIX path when inside the repo, otherwise the absolute path."""
    resolved = path.resolve()
    return resolved.relative_to(ROOT).as_posix() if resolved.is_relative_to(ROOT) else str(resolved)


def load_data(path: Path) -> Dict[str, np.ndarray]:
    """Load processed.npz, or exit with instructions if the pipeline has not been run."""
    if not path.is_file():
        sys.exit(
            f"Processed dataset not found at {path}.\n"
            "Run the data pipeline first:  python src/data/data_pipeline.py"
        )
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def write_metrics_csv(path: Path, history) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=METRIC_COLUMNS)
        writer.writeheader()
        for record in history:
            writer.writerow(record.as_dict())


def run_one(name: str, lr: float, seed: int, w0: Dict[str, np.ndarray], model: MLP,
            data: Dict[str, np.ndarray], args: argparse.Namespace) -> Dict[str, float]:
    """Train one (optimizer, seed) run from w0, save its artifacts and return its metrics."""
    model.set_weights(w0)
    optimizer = get_optimizer(name, model.parameters(), lr=lr)

    result = train(model, optimizer, data["X_train"], data["y_train"], data["X_val"], data["y_val"],
                   epochs=args.epochs, batch_size=args.batch_size, seed=seed)

    # Model now holds the best-validation checkpoint; the test split is used exactly once here.
    test_loss, test_acc = evaluate(model, data["X_test"], data["y_test"])
    routing = evaluate_routing(model, data["test_matrices"], ref_tours=data["test_tours"], start=0)

    run_dir = args.output_dir / f"{name}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "experiment": args.label,
        "optimizer": name,
        "hyperparameters": optimizer.hyperparameters(),
        "optimizer_state_floats": optimizer.state_size(),
        "seed": seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "model": {**MODEL_CONFIG, "init_seed": seed, "parameters": model.num_parameters()["total"]},
        "checkpoint_rule": "best validation accuracy (earliest epoch on ties)",
        "timing_rule": "time.perf_counter around shuffle + forward + backward + step; excludes evaluation",
        "dataset": display_path(args.data),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    write_metrics_csv(run_dir / "metrics.csv", result.history)
    model.save_weights(run_dir / "best_weights.npz")

    route_record = {k: routing[k] for k in ["num_instances", "valid_tours", *ROUTING_METRICS]}
    route_record.update({k: routing[k] for k in ["model_costs", "nn_costs", "ref_costs"]})
    (run_dir / "routing.json").write_text(json.dumps(route_record, indent=2), encoding="utf-8")

    return {
        "optimizer": name,
        "seed": seed,
        "lr": lr,
        "test_acc": test_acc,
        "test_loss": test_loss,
        "best_val_acc": result.best_val_acc,
        "best_epoch": result.best_epoch,
        "final_train_loss": result.history[-1].train_loss,
        "mean_epoch_time_s": float(np.mean([r.epoch_time_s for r in result.history])),
        **{k: routing[k] for k in ROUTING_METRICS},
    }


def print_summary(summary: pd.DataFrame, routing_summary: pd.DataFrame, args: argparse.Namespace,
                  num_test_instances: int, wall_time: float) -> None:
    lrs = {name: getattr(args, f"lr_{name}") for name in args.optimizers}
    headers = ["Optimizer", "LR", "Test acc (%)", "Best val acc (%)", "Best epoch",
               "Epoch time (s)", "Valid tours (%)", "Tour cost", "Gap vs ref (%)"]
    rows = []
    for (_, s), (_, r) in zip(summary.iterrows(), routing_summary.iterrows()):
        rows.append([
            DISPLAY_NAMES[s["optimizer"]],
            f"{lrs[s['optimizer']]:g}",
            mean_pm_std(s["test_acc_mean"], s["test_acc_std"], scale=100),
            mean_pm_std(s["best_val_acc_mean"], s["best_val_acc_std"], scale=100),
            mean_pm_std(s["best_epoch_mean"], s["best_epoch_std"], digits=1),
            mean_pm_std(s["mean_epoch_time_s_mean"], s["mean_epoch_time_s_std"], digits=4),
            mean_pm_std(r["valid_tour_rate_mean"], r["valid_tour_rate_std"], digits=1),
            mean_pm_std(r["mean_model_cost_mean"], r["mean_model_cost_std"]),
            mean_pm_std(r["mean_gap_vs_ref_pct_mean"], r["mean_gap_vs_ref_pct_std"]),
        ])
    first = routing_summary.iloc[0]
    print("\n" + "=" * 100)
    print(f"NeuroRoute - controlled optimizer comparison [{args.label}] (mean ± sample std across seeds)")
    print(f"Epochs={args.epochs}  batch size={args.batch_size}  seeds={args.seeds}  "
          f"Python {platform.python_version()}  NumPy {np.__version__}  {platform.system()}")
    print("=" * 100)
    print(format_table(headers, rows))
    print("-" * 100)
    print(f"Test instances: {num_test_instances} x 20 cities | "
          f"Nearest Neighbour mean cost: {first['mean_nn_cost_mean']:.2f} | "
          f"Reference (NN + 2-opt) mean cost: {first['mean_ref_cost_mean']:.2f}")
    print(f"Accuracy = test split, best-validation checkpoint. Total wall time: {wall_time:.1f} s")
    print(f"Results saved to: {display_path(args.output_dir)}")


def main(argv=None) -> None:
    args = parse_args(argv)
    data = load_data(args.data)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Train {data['X_train'].shape}, val {data['X_val'].shape}, test {data['X_test'].shape}; "
          f"epochs={args.epochs}, batch={args.batch_size}, seeds={args.seeds}")

    rows: List[Dict[str, float]] = []
    run_order: Dict[str, List[str]] = {}
    start = time.perf_counter()
    for seed in args.seeds:
        model = MLP(input_dim=MODEL_CONFIG["input_dim"], hidden_dims=MODEL_CONFIG["hidden_dims"],
                    output_dim=MODEL_CONFIG["output_dim"], activation=MODEL_CONFIG["activation"], seed=seed)
        w0 = model.get_weights()
        run_order[str(seed)] = optimizer_run_order(args.optimizers, seed)
        for name in run_order[str(seed)]:
            lr = getattr(args, f"lr_{name}")
            row = run_one(name, lr, seed, w0, model, data, args)
            rows.append(row)
            print(f"  seed {seed}  {DISPLAY_NAMES[name]:<15} lr={lr:<7g} "
                  f"best val acc {100 * row['best_val_acc']:6.2f}% @ epoch {row['best_epoch']:>3}  "
                  f"test acc {100 * row['test_acc']:6.2f}%  tour cost {row['mean_model_cost']:7.2f}")
    wall_time = time.perf_counter() - start

    runs = pd.DataFrame(rows)
    runs.to_csv(args.output_dir / "all_runs.csv", index=False)
    summary = aggregate_by_optimizer(runs, SUMMARY_METRICS)
    summary.insert(1, "lr", [getattr(args, f"lr_{n}") for n in summary["optimizer"]])
    summary.to_csv(args.output_dir / "summary.csv", index=False)
    routing_summary = aggregate_by_optimizer(runs, ROUTING_METRICS)
    routing_summary.to_csv(args.output_dir / "routing_summary.csv", index=False)

    manifest = {
        "label": args.label,
        "runs": [f"{r['optimizer']}_seed{r['seed']}" for r in rows],
        "optimizers": args.optimizers,
        "seeds": args.seeds,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rates": {n: getattr(args, f"lr_{n}") for n in args.optimizers},
        "run_order": run_order,
        "command": " ".join(["python", *sys.argv]),
        "wall_time_s": wall_time,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print_summary(summary, routing_summary, args, len(data["test_matrices"]), wall_time)


if __name__ == "__main__":
    main()
