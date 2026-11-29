"""tune_learning_rates.py - Equal-budget learning-rate tuning, then a tuned benchmark (Member 3).

Protocol:
1. Every optimizer gets the same budget: the same number of learning-rate tries,
   taken from the same relative grid around its baseline rate
   (default factors 0.03, 0.1, 0.3, 1, 3 x baseline; the baseline itself is included).
2. Each try trains from the same initial weights, with a fresh optimizer, the
   same epochs, batch size and batch order, using a separate tuning seed (default 0)
   that is not one of the final evaluation seeds.
3. The learning rate with the highest best-validation accuracy is selected
   (ties -> the smaller learning rate). Test data is never loaded into this step.
4. The selected rates are re-run from scratch with the final seeds via
   run_optimizers.py, labelled "tuned", into a separate folder (default results/tuned/).

Usage (from the repository root):
    python experiments/tune_learning_rates.py --quick
    python experiments/tune_learning_rates.py
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import run_optimizers  # noqa: E402
from src.evaluation import DISPLAY_NAMES, OPTIMIZER_ORDER, format_table, mean_pm_std  # noqa: E402
from src.models import MLP  # noqa: E402
from src.optimizers import get_optimizer  # noqa: E402
from src.training import train  # noqa: E402

GRID_FACTORS = [0.03, 0.1, 0.3, 1.0, 3.0]


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Equal-budget learning-rate tuning on validation data only.")
    parser.add_argument("--epochs", type=int, default=50, help="epochs per run (default: 50)")
    parser.add_argument("--batch-size", type=int, default=64, help="mini-batch size (default: 64)")
    parser.add_argument("--tuning-seed", type=int, default=0,
                        help="seed for w0 and batch order during tuning (default: 0, not a final seed)")
    parser.add_argument("--grid-factors", type=float, nargs="+", default=GRID_FACTORS,
                        help="multipliers of each optimizer's baseline lr (default: 0.03 0.1 0.3 1 3)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44],
                        help="final evaluation seeds for the tuned rates (default: 42 43 44)")
    parser.add_argument("--quick", action="store_true",
                        help="smoke test: 3 epochs, first final seed only, writes to results/quick/tuned/")
    parser.add_argument("--data", type=Path, default=run_optimizers.DATA_PATH, help="processed .npz dataset")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="tuned results folder (default: results/tuned/)")
    parser.add_argument("--baseline-dir", type=Path, default=None,
                        help="baseline results to compare against (default: results/ or results/quick/)")
    args = parser.parse_args(argv)

    if args.quick:
        args.epochs = 3
        args.seeds = args.seeds[:1]
    base = run_optimizers.RESULTS_DIR / "quick" if args.quick else run_optimizers.RESULTS_DIR
    args.output_dir = args.output_dir or base / "tuned"
    args.baseline_dir = args.baseline_dir or base
    if args.tuning_seed in args.seeds:
        parser.error("--tuning-seed must differ from the final --seeds to avoid selection leakage.")
    if len(set(args.grid_factors)) != len(args.grid_factors) or min(args.grid_factors) <= 0:
        parser.error("--grid-factors must be distinct positive numbers.")
    return args


def lr_grid(baseline_lr: float, factors: List[float]) -> List[float]:
    """Ascending learning-rate grid around a baseline rate (rounded to 6 significant digits)."""
    return sorted(float(f"{baseline_lr * f:.6g}") for f in factors)


def tune(args: argparse.Namespace, data: Dict[str, np.ndarray]) -> pd.DataFrame:
    """Train every (optimizer, lr) pair once with the tuning seed; validation metrics only."""
    model = MLP(seed=args.tuning_seed, **run_optimizers.MODEL_CONFIG)
    w0 = model.get_weights()
    order = run_optimizers.optimizer_run_order(OPTIMIZER_ORDER, args.tuning_seed)
    rows = []
    for name in order:
        for lr in lr_grid(run_optimizers.DEFAULT_LRS[name], args.grid_factors):
            model.set_weights(w0)
            optimizer = get_optimizer(name, model.parameters(), lr=lr)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):  # tolerate divergent tries
                result = train(model, optimizer, data["X_train"], data["y_train"], data["X_val"], data["y_val"],
                               epochs=args.epochs, batch_size=args.batch_size, seed=args.tuning_seed)
            losses = [r.train_loss for r in result.history]
            rows.append({
                "optimizer": name,
                "lr": lr,
                "lr_factor": lr / run_optimizers.DEFAULT_LRS[name],
                "best_val_acc": result.best_val_acc,
                "best_epoch": result.best_epoch,
                "final_train_loss": losses[-1],
                "final_val_loss": result.history[-1].val_loss,
                "diverged": not bool(np.all(np.isfinite(losses))),
            })
            print(f"  tune  {DISPLAY_NAMES[name]:<15} lr={lr:<8g} best val acc {100 * result.best_val_acc:6.2f}% "
                  f"@ epoch {result.best_epoch:>3}{'  (diverged)' if rows[-1]['diverged'] else ''}")
    df = pd.DataFrame(rows)
    df["optimizer"] = pd.Categorical(df["optimizer"], categories=OPTIMIZER_ORDER, ordered=True)
    return df.sort_values(["optimizer", "lr"]).reset_index(drop=True)


def select_learning_rates(tuning: pd.DataFrame) -> Dict[str, float]:
    """Highest best-validation accuracy per optimizer; idxmax keeps the first (smallest lr) on ties."""
    chosen = {}
    for name, group in tuning.groupby("optimizer", observed=True, sort=False):
        chosen[str(name)] = float(group.loc[group["best_val_acc"].idxmax(), "lr"])
    return chosen


def write_comparison(baseline_dir: Path, tuned_dir: Path) -> None:
    """Baseline vs tuned table (CSV + markdown) in <tuned_dir>/tables/, if baseline results exist."""
    paths = [d / name for d in (baseline_dir, tuned_dir) for name in ("summary.csv", "routing_summary.csv")]
    if not all(p.is_file() for p in paths):
        print(f"Baseline results not found in {baseline_dir}; skipping baseline-vs-tuned table.")
        return
    base = pd.read_csv(paths[0]).merge(pd.read_csv(paths[1]), on=["optimizer", "n_seeds"])
    tuned = pd.read_csv(paths[2]).merge(pd.read_csv(paths[3]), on=["optimizer", "n_seeds"])
    headers = ["Optimizer", "Baseline LR", "Tuned LR", "Baseline test acc (%)", "Tuned test acc (%)",
               "Baseline tour cost", "Tuned tour cost", "Baseline gap (%)", "Tuned gap (%)"]
    rows = []
    for (_, b), (_, t) in zip(base.iterrows(), tuned.iterrows()):
        rows.append([
            DISPLAY_NAMES[b["optimizer"]], f"{b['lr']:g}", f"{t['lr']:g}",
            mean_pm_std(b["test_acc_mean"], b["test_acc_std"], scale=100),
            mean_pm_std(t["test_acc_mean"], t["test_acc_std"], scale=100),
            mean_pm_std(b["mean_model_cost_mean"], b["mean_model_cost_std"]),
            mean_pm_std(t["mean_model_cost_mean"], t["mean_model_cost_std"]),
            mean_pm_std(b["mean_gap_vs_ref_pct_mean"], b["mean_gap_vs_ref_pct_std"]),
            mean_pm_std(t["mean_gap_vs_ref_pct_mean"], t["mean_gap_vs_ref_pct_std"]),
        ])
    tables = tuned_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=headers).to_csv(tables / "baseline_vs_tuned.csv", index=False)
    (tables / "baseline_vs_tuned.md").write_text(format_table(headers, rows, markdown=True) + "\n", encoding="utf-8")
    print("\nBaseline vs tuned (test split, mean ± std across seeds)")
    print(format_table(headers, rows))


def main(argv=None) -> None:
    args = parse_args(argv)
    data = run_optimizers.load_data(args.data)
    tuning_dir = args.output_dir / "tuning"
    tuning_dir.mkdir(parents=True, exist_ok=True)

    print(f"Tuning: {len(args.grid_factors)} learning rates x 5 optimizers, seed {args.tuning_seed}, "
          f"{args.epochs} epochs, batch {args.batch_size} (validation split only)")
    start = time.perf_counter()
    tuning = tune(args, data)
    tuning_time = time.perf_counter() - start
    chosen = select_learning_rates(tuning)

    tuning["selected"] = [chosen[str(o)] == lr for o, lr in zip(tuning["optimizer"], tuning["lr"])]
    tuning.to_csv(tuning_dir / "tuning_results.csv", index=False)
    (tuning_dir / "selected_lrs.json").write_text(json.dumps({
        "selection_rule": "highest best-validation accuracy; ties -> smaller lr; test split never used",
        "tuning_seed": args.tuning_seed,
        "grid_factors": args.grid_factors,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "tries_per_optimizer": len(args.grid_factors),
        "baseline_lrs": run_optimizers.DEFAULT_LRS,
        "selected_lrs": chosen,
        "tuning_wall_time_s": tuning_time,
    }, indent=2), encoding="utf-8")

    headers = ["Optimizer", *[f"x{f:g}" for f in args.grid_factors], "Selected LR"]
    rows = []
    for name in OPTIMIZER_ORDER:
        group = tuning[tuning["optimizer"] == name]
        cells = [f"{lr:g}: {100 * acc:.2f}%{' (div)' if div else ''}"
                 for lr, acc, div in zip(group["lr"], group["best_val_acc"], group["diverged"])]
        rows.append([DISPLAY_NAMES[name], *cells, f"{chosen[name]:g}"])
    tuning_table = format_table(headers, rows)
    (tuning_dir / "tuning_table.md").write_text(format_table(headers, rows, markdown=True) + "\n", encoding="utf-8")
    print(f"\nTuning results (best validation accuracy per lr; {tuning_time:.1f} s)\n{tuning_table}\n")

    run_args = ["--label", "tuned", "--output-dir", str(args.output_dir), "--data", str(args.data),
                "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
                "--seeds", *map(str, args.seeds)]
    for name, lr in chosen.items():
        run_args += [f"--lr-{name}", f"{lr:g}"]
    run_optimizers.main(run_args)
    write_comparison(args.baseline_dir, args.output_dir)


if __name__ == "__main__":
    main()
