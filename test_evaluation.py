"""Check evaluation.py against scikit-learn and basic bootstrap properties."""

import unittest

import numpy as np
from sklearn.metrics import (
    average_precision_score, cohen_kappa_score, confusion_matrix, f1_score,
    mean_absolute_error, precision_recall_fscore_support, r2_score,
)

from evaluation import (
    bootstrap_draws, bootstrap_headline, evaluate_prediction, headline,
    paired_difference, to_bands,
)


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.ratings = np.round(rng.uniform(1, 5, 600), 1)
        self.bands = to_bands(self.ratings)
        self.predicted_bands = np.where(rng.random(600) < 0.7, self.bands, rng.integers(0, 3, 600))
        self.predicted_ratings = np.clip(self.ratings + rng.normal(0, 0.5, 600), 1, 5)
        self.groups = np.repeat(np.arange(60), 10)

    def test_bands_use_fixed_cutoffs(self):
        self.assertEqual(to_bands([1.0, 2.9, 3.0, 3.9, 4.0, 5.0]).tolist(), [0, 0, 1, 1, 2, 2])

    def test_classification_matches_sklearn(self):
        score = self.ratings * -1
        metrics = evaluate_prediction("classification", self.ratings, self.predicted_bands, score)
        precision, recall, f1, _ = precision_recall_fscore_support(self.bands, self.predicted_bands, labels=[0, 1, 2], zero_division=0)
        self.assertAlmostEqual(metrics["macro_f1"], f1_score(self.bands, self.predicted_bands, average="macro"))
        self.assertAlmostEqual(metrics["per_class"]["low"]["precision"], precision[0])
        self.assertAlmostEqual(metrics["per_class"]["medium"]["recall"], recall[1])
        self.assertAlmostEqual(metrics["quadratic_kappa"], cohen_kappa_score(self.bands, self.predicted_bands, weights="quadratic"))
        self.assertEqual(metrics["confusion_matrix"], confusion_matrix(self.bands, self.predicted_bands).tolist())
        self.assertAlmostEqual(metrics["low_pr_auc"], average_precision_score(self.bands == 0, score))
        self.assertNotIn("accuracy", metrics)

    def test_regression_matches_sklearn(self):
        metrics = evaluate_prediction("regression", self.ratings, self.predicted_ratings)
        self.assertAlmostEqual(metrics["mae"], mean_absolute_error(self.ratings, self.predicted_ratings))
        self.assertAlmostEqual(metrics["r2"], r2_score(self.ratings, self.predicted_ratings))
        low = self.bands == 0
        self.assertAlmostEqual(metrics["mae_by_band"]["low"]["mae"], mean_absolute_error(self.ratings[low], self.predicted_ratings[low]))

    def test_bootstrap_resamples_whole_groups(self):
        draws = bootstrap_draws(self.groups, repetitions=20, seed=1)
        for index in draws:
            counts = np.bincount(self.groups[index], minlength=60)
            self.assertTrue(np.all(counts % 10 == 0))
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(draws, bootstrap_draws(self.groups, 20, 1))))

    def test_identical_models_are_within_noise(self):
        draws = bootstrap_draws(self.groups, repetitions=50)
        samples = bootstrap_headline("regression", self.ratings, self.predicted_ratings, None, draws)
        point = headline("regression", evaluate_prediction("regression", self.ratings, self.predicted_ratings))
        difference = paired_difference(samples, samples, point, point)
        self.assertTrue(all(v["verdict"] == "within noise" for v in difference.values()))

    def test_clearly_better_model_is_detected(self):
        draws = bootstrap_draws(self.groups, repetitions=200)
        good, bad = self.ratings + 0.01, np.full(600, 4.0)
        get = lambda p: (bootstrap_headline("regression", self.ratings, p, None, draws),
                         headline("regression", evaluate_prediction("regression", self.ratings, p)))
        (good_samples, good_point), (bad_samples, bad_point) = get(good), get(bad)
        self.assertEqual(paired_difference(good_samples, bad_samples, good_point, bad_point)["mae"]["verdict"], "better")


if __name__ == "__main__":
    unittest.main()
