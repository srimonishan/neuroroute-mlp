"""validate_exact.py - Optimality check on the held-out 20-city test instances (Member 3).

Every test instance is solved exactly with Held-Karp. The script then measures how
far each kind of tour is from the true optimum:
  * Nearest Neighbour,
  * the NN + 2-opt reference tours used as training labels,
  * the tours decoded by every trained best-validation checkpoint of a results folder.
It also times each stage per instance (feature building, NN, 2-opt, Held-Karp,
model decoding) to support the cost analysis of the non-training stages.

Usage (from the repository root):
    python experiments/validate_exact.py                          # tuned checkpoints, results/tuned/exact/
    python experiments/validate_exact.py --results-dir results    # baseline checkpoints, results/exact/
    python experiments/validate_exact.py --quick                  # first 5 instances -> results/quick/exact/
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
from src.data.data_pipeline import nearest_neighbour, tour_to_samples, two_opt  # noqa: E402
from src.evaluation import DISPLAY_NAMES, OPTIMIZER_ORDER, format_table, mean_pm_std  # noqa: E402
from src.models import MLP  # noqa: E402
from src.routing import decode_tour, tour_length  # noqa: E402
from src.routing.exact import held_karp  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare heuristic and model tours with exact optima.")
    parser.add_argument("--results-dir", type=Path, default=run_optimizers.RESULTS_DIR / "tuned",
                        help="results folder whose best_weights.npz checkpoints are evaluated (default: results/tuned/)")
    parser.add_argument("--data", type=Path, default=run_optimizers.DATA_PATH, help="processed .npz dataset")
    parser.add_argument("--quick", action="store_true", help="only the first 5 test instances")
    return parser.parse_args(argv)


def gap_pct(cost: float, optimum: float) -> float:
    return 100.0 * (cost - optimum) / optimum


def solve_instances(matrices: np.ndarray, ref_tours: np.ndarray) -> pd.DataFrame:
    """Exact optimum, NN and reference costs plus per-stage timings for each instance."""
    rows = []
    for idx, (D, ref) in enumerate(zip(matrices, ref_tours)):
        t0 = time.perf_counter()
        tour_to_samples(D, list(ref))
        t1 = time.perf_counter()
        nn = nearest_neighbour(D, start=0)
        t2 = time.perf_counter()
        two_opt(D, nn)
        t3 = time.perf_counter()
        opt_cost, opt_tour = held_karp(D, start=0)
        t4 = time.perf_counter()
        rows.append({
            "instance": idx,
            "optimal_cost": opt_cost,
            "nn_cost": tour_length(D, nn),
            "ref_cost": tour_length(D, list(ref)),
            "optimal_tour": " ".join(map(str, opt_tour)),
            "features_ms": 1000 * (t1 - t0),
            "nn_ms": 1000 * (t2 - t1),
            "two_opt_ms": 1000 * (t3 - t2),
            "held_karp_ms": 1000 * (t4 - t3),
        })
        print(f"  instance {idx:>2}: optimum {opt_cost:7.2f}  NN {rows[-1]['nn_cost']:7.2f}  "
              f"reference {rows[-1]['ref_cost']:7.2f}  ({rows[-1]['held_karp_ms']:.0f} ms)")
    return pd.DataFrame(rows)


def model_gaps(results_dir: Path, matrices: np.ndarray, optima: np.ndarray) -> pd.DataFrame:
    """Decode every instance with every saved checkpoint listed in the folder's manifest."""
    manifest_path = results_dir / "manifest.json"
    if not manifest_path.is_file():
        print(f"No manifest in {results_dir}; skipping model tours.")
        return pd.DataFrame()
    rows = []
    for run in json.loads(manifest_path.read_text(encoding="utf-8"))["runs"]:
        weights = results_dir / run / "best_weights.npz"
        if not weights.is_file():
            print(f"Missing {weights}; re-run the benchmark to regenerate checkpoints. Skipping.")
            continue
        model = MLP(**run_optimizers.MODEL_CONFIG)
        model.load_weights(weights)
        name, seed = run.rsplit("_seed", 1)
        for idx, (D, opt) in enumerate(zip(matrices, optima)):
            t = time.perf_counter()
            tour = decode_tour(model, D, start=0)
            ms = 1000 * (time.perf_counter() - t)
            cost = tour_length(D, tour)
            rows.append({"optimizer": name, "seed": int(seed), "instance": idx, "cost": cost,
                         "gap_vs_optimal_pct": gap_pct(cost, opt), "decode_ms": ms})
    return pd.DataFrame(rows)


def summarise(inst: pd.DataFrame, models: pd.DataFrame) -> pd.DataFrame:
    """One row per tour source: mean cost, mean gap vs optimum, share of optimal tours."""
    opt = inst["optimal_cost"].to_numpy()
    rows = []
    for label, col in [("Exact optimum (Held-Karp)", "optimal_cost"), ("Nearest Neighbour", "nn_cost"),
                       ("NN + 2-opt reference labels", "ref_cost")]:
        cost = inst[col].to_numpy()
        gaps = gap_pct(cost, opt)
        rows.append({"tours": label, "mean_cost": cost.mean(), "mean_cost_std": np.nan,
                     "gap_mean": gaps.mean(), "gap_std": np.nan,
                     "optimal_pct": 100.0 * np.mean(gaps < 1e-9)})
    if not models.empty:
        per_seed = models.groupby(["optimizer", "seed"]).agg(
            cost=("cost", "mean"), gap=("gap_vs_optimal_pct", "mean"),
            optimal=("gap_vs_optimal_pct", lambda g: 100.0 * np.mean(g < 1e-9))).reset_index()
        for name in [o for o in OPTIMIZER_ORDER if o in set(per_seed["optimizer"])]:
            g = per_seed[per_seed["optimizer"] == name]
            rows.append({"tours": f"MLP + {DISPLAY_NAMES[name]}", "mean_cost": g["cost"].mean(),
                         "mean_cost_std": g["cost"].std(ddof=1), "gap_mean": g["gap"].mean(),
                         "gap_std": g["gap"].std(ddof=1), "optimal_pct": g["optimal"].mean()})
    return pd.DataFrame(rows)


def main(argv=None) -> None:
    args = parse_args(argv)
    data = run_optimizers.load_data(args.data)
    matrices, ref_tours = data["test_matrices"], data["test_tours"]
    if args.quick:
        matrices, ref_tours = matrices[:5], ref_tours[:5]
    out_dir = run_optimizers.RESULTS_DIR / "quick" / "exact" if args.quick else args.results_dir / "exact"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Solving {len(matrices)} test instances of {matrices.shape[1]} cities exactly (Held-Karp)...")
    inst = solve_instances(matrices, ref_tours)
    models = model_gaps(args.results_dir, matrices, inst["optimal_cost"].to_numpy())
    summary = summarise(inst, models)

    inst.to_csv(out_dir / "optimality_per_instance.csv", index=False)
    if not models.empty:
        models.to_csv(out_dir / "model_tours_vs_optimal.csv", index=False)
    summary.to_csv(out_dir / "optimality_summary.csv", index=False)

    headers = ["Tours", "Mean tour cost", "Mean gap vs optimum (%)", "Optimal tours (%)"]
    rows = [[r["tours"], mean_pm_std(r["mean_cost"], r["mean_cost_std"]),
             mean_pm_std(r["gap_mean"], r["gap_std"]), f"{r['optimal_pct']:.1f}"] for _, r in summary.iterrows()]
    timing = {
        "instances": int(len(inst)),
        "cities": int(matrices.shape[1]),
        "mean_ms": {
            "feature_building": float(inst["features_ms"].mean()),
            "nearest_neighbour": float(inst["nn_ms"].mean()),
            "two_opt": float(inst["two_opt_ms"].mean()),
            "held_karp": float(inst["held_karp_ms"].mean()),
            **({"model_decoding": float(models["decode_ms"].mean())} if not models.empty else {}),
        },
    }
    (out_dir / "timing.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
    t_headers = ["Stage (per 20-city instance)", "Mean time (ms)"]
    t_rows = [[k.replace("_", " ").capitalize(), f"{v:.2f}"] for k, v in timing["mean_ms"].items()]
    (out_dir / "optimality_summary.md").write_text(
        format_table(headers, rows, markdown=True) + "\n\n" + format_table(t_headers, t_rows, markdown=True) + "\n",
        encoding="utf-8")

    label = json.loads((args.results_dir / "manifest.json").read_text())["label"] \
        if (args.results_dir / "manifest.json").is_file() else "n/a"
    print(f"\nOptimality on {len(inst)} held-out test instances ({label} checkpoints)")
    print(format_table(headers, rows))
    print()
    print(format_table(t_headers, t_rows))
    print(f"\nSaved to {run_optimizers.display_path(out_dir)}")


if __name__ == "__main__":
    main()
