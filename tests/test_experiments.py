"""Unit tests for the experiment helpers: run order, lr grid and lr selection (Member 3)."""

import unittest

import pandas as pd

from experiments.run_optimizers import optimizer_run_order
from experiments.tune_learning_rates import lr_grid, select_learning_rates

NAMES = ["sgd", "momentum", "adagrad", "rmsprop", "adam"]


class TestRunOrder(unittest.TestCase):
    def test_order_is_a_seeded_permutation(self):
        self.assertEqual(sorted(optimizer_run_order(NAMES, 42)), sorted(NAMES))
        self.assertEqual(optimizer_run_order(NAMES, 42), optimizer_run_order(NAMES, 42))
        orders = {tuple(optimizer_run_order(NAMES, s)) for s in (42, 43, 44)}
        self.assertGreater(len(orders), 1)


class TestTuningHelpers(unittest.TestCase):
    def test_grid_has_equal_budget_and_contains_baseline(self):
        factors = [0.03, 0.1, 0.3, 1.0, 3.0]
        grid = lr_grid(0.05, factors)
        self.assertEqual(grid, [0.0015, 0.005, 0.015, 0.05, 0.15])
        self.assertEqual(lr_grid(0.001, factors), [3e-05, 0.0001, 0.0003, 0.001, 0.003])

    def test_selection_uses_best_validation_and_smaller_lr_on_ties(self):
        tuning = pd.DataFrame({
            "optimizer": ["sgd"] * 3 + ["adam"] * 3,
            "lr": [0.01, 0.05, 0.1, 0.0003, 0.001, 0.003],
            "best_val_acc": [0.60, 0.70, 0.70, 0.71, 0.69, 0.10],
        })
        self.assertEqual(select_learning_rates(tuning), {"sgd": 0.05, "adam": 0.0003})


if __name__ == "__main__":
    unittest.main()
