"""reporting.py - Seed aggregation and dependency-free table formatting (Member 3).

``pandas.DataFrame.to_markdown`` needs the optional ``tabulate`` package, which is
not in requirements.txt, so markdown and console tables are formatted here.
"""

from typing import List, Sequence

import numpy as np
import pandas as pd

OPTIMIZER_ORDER = ["sgd", "momentum", "adagrad", "rmsprop", "adam"]
DISPLAY_NAMES = {
    "sgd": "SGD",
    "momentum": "SGD + Momentum",
    "adagrad": "AdaGrad",
    "rmsprop": "RMSprop",
    "adam": "Adam",
}


def aggregate_by_optimizer(df: pd.DataFrame, metrics: Sequence[str]) -> pd.DataFrame:
    """Mean and sample standard deviation (ddof=1) of each metric across seeds.

    Returns one row per optimizer with ``<metric>_mean`` / ``<metric>_std`` columns
    and ``n_seeds``. With a single seed the std is undefined and left as NaN.
    """
    grouped = df.groupby("optimizer", sort=False)
    out = pd.DataFrame({"n_seeds": grouped.size()})
    for metric in metrics:
        out[f"{metric}_mean"] = grouped[metric].mean()
        out[f"{metric}_std"] = grouped[metric].std(ddof=1)
    order = [o for o in OPTIMIZER_ORDER if o in out.index]
    order += [o for o in out.index if o not in order]
    return out.loc[order].reset_index()


def mean_pm_std(mean: float, std: float, digits: int = 2, scale: float = 1.0) -> str:
    """Format 'mean ± std', or just 'mean' when std is undefined (single seed)."""
    if np.isnan(std):
        return f"{mean * scale:.{digits}f}"
    return f"{mean * scale:.{digits}f} ± {std * scale:.{digits}f}"


def format_table(headers: Sequence[str], rows: Sequence[Sequence[str]], markdown: bool = False) -> str:
    """Render rows as an aligned console table or a GitHub-flavoured markdown table."""
    cells: List[List[str]] = [[str(h) for h in headers]] + [[str(c) for c in r] for r in rows]
    widths = [max(len(row[i]) for row in cells) for i in range(len(headers))]

    def line(row: Sequence[str]) -> str:
        padded = [c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(row, widths))]
        return ("| " + " | ".join(padded) + " |") if markdown else "  ".join(padded)

    if markdown:
        sep = "| " + " | ".join(
            ("-" * w) if i == 0 else ("-" * (w - 1) + ":") for i, w in enumerate(widths)
        ) + " |"
    else:
        sep = "  ".join("-" * w for w in widths)
    return "\n".join([line(cells[0]), sep] + [line(r) for r in cells[1:]])
