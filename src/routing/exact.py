"""exact.py - Exact TSP solver (Held-Karp dynamic programming) for small instances.

Used to validate the NN + 2-opt reference labels and the model's tours against
the true optimum. Time O(n^2 * 2^n), memory O(n * 2^n): about 2-5 s and ~100 MB
for n = 20 with the NumPy vectorisation below, so it is only meant for n <= 20.
"""

from itertools import permutations
from typing import List, Tuple

import numpy as np

MAX_EXACT_CITIES = 20


def held_karp(D: np.ndarray, start: int = 0) -> Tuple[float, List[int]]:
    """Return (optimal closed-tour cost, optimal tour starting at ``start``).

    dp[S, j] is the cheapest path that leaves ``start``, visits exactly the set S
    of other cities and ends at j (in S). Layers of equal |S| are processed with
    vectorised NumPy operations over all subsets at once.
    """
    D_arr = np.asarray(D, dtype=np.float64)
    n = D_arr.shape[0]
    if D_arr.ndim != 2 or D_arr.shape[1] != n:
        raise ValueError(f"Distance matrix must be square, got {D_arr.shape}.")
    if not 2 <= n <= MAX_EXACT_CITIES:
        raise ValueError(f"Held-Karp supports 2..{MAX_EXACT_CITIES} cities, got {n}.")
    if not 0 <= start < n:
        raise ValueError(f"start must be in [0, {n - 1}], got {start}.")

    others = [c for c in range(n) if c != start]
    m = len(others)
    if m == 1:
        tour = [start, others[0]]
        return float(D_arr[start, others[0]] + D_arr[others[0], start]), tour

    sub = D_arr[np.ix_(others, others)]          # sub[k, j] = cost others[k] -> others[j]
    full = 1 << m
    masks = np.arange(full, dtype=np.int64)
    popcount = np.zeros(full, dtype=np.int64)
    for bit in range(m):
        popcount += (masks >> bit) & 1

    dp = np.full((full, m), np.inf)
    parent = np.full((full, m), -1, dtype=np.int8)
    for j in range(m):
        dp[1 << j, j] = D_arr[start, others[j]]

    for size in range(2, m + 1):
        layer = masks[popcount == size]
        for j in range(m):
            sel = layer[((layer >> j) & 1) == 1]
            prev = sel ^ (1 << j)
            cand = dp[prev] + sub[:, j]          # (len(sel), m); inf where k is not in prev
            best_k = np.argmin(cand, axis=1)
            dp[sel, j] = cand[np.arange(len(sel)), best_k]
            parent[sel, j] = best_k

    closing = dp[full - 1] + D_arr[others, start]
    j = int(np.argmin(closing))
    cost = float(closing[j])

    path, mask = [], full - 1
    while j != -1:
        path.append(others[j])
        prev_j = int(parent[mask, j])
        mask ^= 1 << j
        j = prev_j
    return cost, [start] + path[::-1]


def brute_force(D: np.ndarray, start: int = 0) -> Tuple[float, List[int]]:
    """Exhaustive search over all tours; only for testing tiny instances (n <= 9)."""
    D_arr = np.asarray(D, dtype=np.float64)
    n = D_arr.shape[0]
    others = [c for c in range(n) if c != start]
    best_cost, best_tour = np.inf, []
    for perm in permutations(others):
        tour = [start, *perm]
        cost = sum(D_arr[tour[k], tour[(k + 1) % n]] for k in range(n))
        if cost < best_cost:
            best_cost, best_tour = cost, tour
    return float(best_cost), best_tour
