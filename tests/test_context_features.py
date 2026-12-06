"""Unit tests for src/context_features.py.  Run: python -m unittest tests.test_context_features"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from context_features import (  # noqa: E402
    context_matrix, leave_one_out_user, reviewer_features, shrink, train_mean, wine_display_features, wine_features,
)


class LeaveOneOutTest(unittest.TestCase):
    def test_target_is_excluded_from_its_own_feature(self):
        # A reviewer's other ratings are fixed; the snapshot totals include the current rating.
        others = np.array([3.0, 4.0, 4.5])
        features = []
        for target in (1.0, 3.0, 5.0):
            count, total = len(others) + 1, others.sum() + target
            features.append(reviewer_features([count], [total], [target], mu=4.0, k=5)["user_mean"][0])
        self.assertTrue(np.allclose(features, features[0]), "user_mean must not move with the target")
        n_other, loo = leave_one_out_user([4], [others.sum() + 5.0], [5.0])
        self.assertEqual(n_other[0], 3)
        self.assertAlmostEqual(loo[0], others.mean())

    def test_wine_target_is_excluded(self):
        others = np.array([3.5, 4.0, 4.2, 3.9])
        values = []
        for target in (1.0, 5.0):
            count = len(others) + 1
            average = (others.sum() + target) / count
            values.append(wine_features([count], [average], [target], mu=4.0)["wine_loo_mean"][0])
        self.assertAlmostEqual(values[0], others.mean())
        self.assertAlmostEqual(values[1], others.mean())

    def test_n_other_zero_falls_back_to_mu(self):
        r = reviewer_features([1, 0], [4.5, 0.0], [4.5, 3.0], mu=3.9, k=10)
        self.assertTrue(np.allclose(r["user_mean"], 3.9))
        self.assertTrue(np.allclose(r["n_other"], 0))
        self.assertTrue(np.allclose(r["user_log_n"], 0))
        self.assertTrue(np.all(r["is_new_reviewer"] == 1))
        n_other, loo = leave_one_out_user([1], [4.5], [4.5])
        self.assertTrue(np.isnan(loo[0]))

    def test_wine_count_le_one_or_hidden_average_falls_back_to_mu(self):
        w = wine_features([1, 50, 50], [4.2, 0.0, np.nan], [4.0, 4.0, 4.0], mu=3.9)
        self.assertTrue(np.allclose(w["wine_loo_mean"], 3.9))

    def test_shrinkage_formula(self):
        n_other, loo, mu, k = np.array([2.0, 10.0, 1000.0]), np.array([3.0, 3.0, 3.0]), 4.0, 5.0
        expected = (n_other * loo + k * mu) / (n_other + k)
        self.assertTrue(np.allclose(shrink(n_other, loo, mu, k), expected))
        self.assertAlmostEqual(shrink([2], [3.0], 4.0, 5)[0], (2 * 3 + 5 * 4) / 7)
        # More history -> closer to the reviewer's own mean; larger k -> closer to mu.
        self.assertLess(abs(shrink([1000], [3.0], 4.0, 5)[0] - 3.0), abs(shrink([2], [3.0], 4.0, 5)[0] - 3.0))
        self.assertLess(abs(shrink([10], [3.0], 4.0, 20)[0] - 4.0), abs(shrink([10], [3.0], 4.0, 2)[0] - 4.0))
        with self.assertRaises(ValueError):
            shrink([1], [3.0], 4.0, 0)

    def test_new_reviewer_flag(self):
        r = reviewer_features([1, 5, 6, 100], [4, 20, 24, 400], [4, 4, 4, 4], mu=4.0, k=5)
        self.assertEqual(r["is_new_reviewer"].tolist(), [1.0, 1.0, 0.0, 0.0])


class WineDisplayTest(unittest.TestCase):
    def test_constant_within_vintage_and_independent_of_target(self):
        # Three reviews of one vintage with different targets get identical features.
        w = wine_display_features([40, 40, 40], [4.1, 4.1, 4.1], mu=3.9)
        self.assertTrue(np.allclose(w["wine_display_mean"], 4.1))
        self.assertEqual(len(set(w["wine_log_n"])), 1)

    def test_hidden_average_falls_back_to_mu(self):
        w = wine_display_features([12, 30], [0.0, np.nan], mu=3.9)
        self.assertTrue(np.allclose(w["wine_display_mean"], 3.9))


class TrainOnlyMuTest(unittest.TestCase):
    def test_mu_uses_train_rows_only(self):
        ratings = np.array([4.0, 4.0, 2.0, 1.0, 5.0])
        split = np.array(["train", "train", "validation", "test", "test"])
        self.assertEqual(train_mean(ratings, split), 4.0)
        changed = ratings.copy()
        changed[split != "train"] = [5.0, 5.0, 5.0]
        self.assertEqual(train_mean(changed, split), 4.0)
        with self.assertRaises(ValueError):
            train_mean(ratings, np.array(["test"] * 5))

    def test_context_matrix_uses_given_mu_for_fallbacks(self):
        frame = {"rating": np.array([4.0, 3.0]), "user_ratings_count": np.array([1, 3]),
                 "user_ratings_sum": np.array([4.0, 10.0]), "vintage_ratings_count": np.array([1, 3]),
                 "vintage_ratings_average": np.array([4.0, 10 / 3])}
        x = context_matrix(frame, mu=3.7, k=2)
        self.assertEqual(x.shape, (2, 5))
        self.assertAlmostEqual(x[0, 0], 3.7)            # user fallback
        self.assertAlmostEqual(x[0, 3], 3.7)            # wine fallback
        self.assertAlmostEqual(x[1, 0], (2 * 3.5 + 2 * 3.7) / 4)
        self.assertAlmostEqual(x[1, 3], 3.5)


if __name__ == "__main__":
    unittest.main()
