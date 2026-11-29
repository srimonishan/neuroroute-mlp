"""Unit tests for the exact Held-Karp TSP solver (Member 3)."""

import unittest

import numpy as np

from src.routing import tour_length, validate_tour
from src.routing.exact import brute_force, held_karp


def _matrix(n, seed, symmetric=True):
    rng = np.random.default_rng(seed)
    D = rng.uniform(1.0, 50.0, size=(n, n))
    if symmetric:
        D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    return D


class TestHeldKarp(unittest.TestCase):
    def test_matches_brute_force_on_symmetric_and_asymmetric_instances(self):
        for n in (2, 3, 4, 6, 8):
            for symmetric in (True, False):
                D = _matrix(n, seed=n, symmetric=symmetric)
                cost, tour = held_karp(D)
                expected, _ = brute_force(D)
                with self.subTest(n=n, symmetric=symmetric):
                    self.assertAlmostEqual(cost, expected, places=9)
                    self.assertAlmostEqual(tour_length(D, tour), cost, places=9)
                    self.assertTrue(validate_tour(D, tour)[0])

    def test_never_worse_than_a_heuristic_tour_and_respects_start(self):
        D = _matrix(10, seed=7)
        cost, tour = held_karp(D, start=3)
        self.assertEqual(tour[0], 3)
        self.assertLessEqual(cost, tour_length(D, list(range(10))) + 1e-9)

    def test_rejects_unsupported_sizes(self):
        for n in (1, 21):
            with self.assertRaises(ValueError):
                held_karp(np.zeros((n, n)))


if __name__ == "__main__":
    unittest.main()
