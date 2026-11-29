"""Unit tests for the data pipeline: audit, per-instance preprocessing, ties and limits."""

import os
import unittest

import numpy as np

from src.data.data_pipeline import (
    CSV_PATH,
    OUT_PATH,
    audit_matrix,
    build_dataset,
    build_split,
    load_distance_matrix,
    make_instances,
    nearest_neighbour,
    tour_length,
    tour_to_samples,
    two_opt,
)
from src.routing import decode_tour


def _random_symmetric(n, seed):
    rng = np.random.default_rng(seed)
    A = rng.uniform(1.0, 50.0, size=(n, n))
    D = 0.5 * (A + A.T)
    np.fill_diagonal(D, 0.0)
    return D


class TestAudit(unittest.TestCase):
    def test_supplied_dataset_passes_every_check(self):
        a = audit_matrix(load_distance_matrix(CSV_PATH))
        self.assertEqual(a["shape"], (100, 100))
        self.assertTrue(a["square"] and a["symmetric"] and a["zero_diagonal"])
        self.assertEqual((a["missing"], a["non_finite"], a["negative"], a["duplicates"]), (0, 0, 0, 0))
        self.assertEqual((a["min"], a["max"], a["mean"]), (0.63, 126.8, 53.6))

    def test_audit_detects_invalid_costs_and_duplicates(self):
        D = _random_symmetric(5, 0)
        D[0, 1] = np.nan
        D[1, 2] = np.inf
        D[2, 3] = -4.0
        D[4] = D[3]  # duplicate city row
        a = audit_matrix(D)
        self.assertEqual(a["missing"], 1)
        self.assertEqual(a["non_finite"], 2)  # NaN and inf
        self.assertEqual(a["negative"], 1)
        self.assertFalse(a["symmetric"])
        self.assertEqual(a["duplicates"], 1)


class TestPerInstancePreprocessing(unittest.TestCase):
    def setUp(self):
        self.D = load_distance_matrix(CSV_PATH)
        self.mats, self.tours, _ = make_instances(self.D, 6, 20, np.random.default_rng(0))

    def test_features_use_only_their_own_instance_scale(self):
        sub, tour = self.mats[0], self.tours[0]
        X, y = tour_to_samples(sub, tour)
        np.testing.assert_allclose(X[:, 40:] * sub.max(), sub[tour[:-1]])
        self.assertLessEqual(X[:, 40:].max(), 1.0)
        np.testing.assert_array_equal(y, tour[1:])

    def test_no_statistic_is_shared_between_instances(self):
        """An instance's samples are identical whether built alone or together with others."""
        X_alone, y_alone = build_split(self.mats[:1], self.tours[:1])
        X_all, y_all = build_split(self.mats, self.tours)
        np.testing.assert_array_equal(X_all[:19], X_alone)
        np.testing.assert_array_equal(y_all[:19], y_alone)

    @unittest.skipUnless(os.path.isfile(OUT_PATH), "run python src/data/data_pipeline.py first")
    def test_saved_scale_factors_match_each_instance(self):
        with np.load(OUT_PATH) as data:
            np.testing.assert_array_equal(data["test_scale"], data["test_matrices"].max(axis=(1, 2)))
            self.assertEqual(len(data["train_scale"]), 350)
            self.assertEqual(len(data["val_scale"]), 75)


class TestTiesAndCanonicalTours(unittest.TestCase):
    def test_nearest_neighbour_breaks_ties_by_lowest_index(self):
        D = np.ones((5, 5)) - np.eye(5)  # every edge ties
        self.assertEqual(nearest_neighbour(D, start=0), [0, 1, 2, 3, 4])

    def test_decoder_breaks_ties_by_lowest_unvisited_index(self):
        class FlatModel:
            input_dim, output_dim = 15, 5

            def forward(self, X):
                return np.zeros((X.shape[0], 5))

        self.assertEqual(decode_tour(FlatModel(), _random_symmetric(5, 1), start=0), [0, 1, 2, 3, 4])

    def test_reference_tours_are_canonical_and_two_opt_never_worsens(self):
        D = load_distance_matrix(CSV_PATH)
        mats, tours, _ = make_instances(D, 20, 20, np.random.default_rng(3))
        for sub, tour in zip(mats, tours):
            self.assertEqual(tour[0], 0)
            self.assertLess(tour[1], tour[-1])
            self.assertEqual(sorted(tour), list(range(20)))
            nn = nearest_neighbour(sub, start=0)
            self.assertLessEqual(tour_length(sub, two_opt(sub, nn)), tour_length(sub, nn) + 1e-9)


class TestCityCountLimits(unittest.TestCase):
    def test_dataset_rejects_unsupported_city_counts(self):
        D = load_distance_matrix(CSV_PATH)
        for bad in (2, 101):
            with self.assertRaises(ValueError):
                build_dataset(D, n_instances=2, n_cities=bad)

    def test_smallest_supported_instance_is_handled(self):
        mats, tours, _ = make_instances(_random_symmetric(10, 2), 3, 3, np.random.default_rng(1))
        for tour in tours:
            self.assertEqual(sorted(tour), [0, 1, 2])
            self.assertLess(tour[1], tour[-1])


if __name__ == "__main__":
    unittest.main()
