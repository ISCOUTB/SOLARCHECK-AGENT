import unittest
from unittest.mock import patch

import numpy as np

from solarcheck_agent.training.comparison import compare_models


class _CapturingClassifier:
    def fit(self, features, labels):
        self.classes_ = np.unique(labels)
        self.training_features_ = features.copy()
        return self

    def predict(self, features):
        return np.full(len(features), "No-Anomaly")

    def predict_proba(self, features):
        return np.tile(np.array([[0.4, 0.6]]), (len(features), 1))


class ComparisonFieldDataTests(unittest.TestCase):
    def test_field_samples_are_added_to_training_not_validation_or_test(self):
        features = np.zeros((40, 960), dtype=np.float32)
        labels = np.array(["Cell"] * 20 + ["No-Anomaly"] * 20)
        field_features = np.full((2, 960), 99, dtype=np.float32)
        field_labels = np.array(["Cell", "No-Anomaly"])
        models = [_CapturingClassifier() for _ in range(3)]
        patchers = [
            patch("solarcheck_agent.training.comparison.build_baseline", return_value=models[0]),
            patch("solarcheck_agent.training.comparison.build_hog_svm", return_value=models[1]),
            patch("solarcheck_agent.training.comparison.build_cnn", return_value=models[2]),
        ]
        try:
            for patcher in patchers:
                patcher.start()
            _, report = compare_models(
                features,
                labels,
                additional_training_features=field_features,
                additional_training_labels=field_labels,
            )
        finally:
            for patcher in patchers:
                patcher.stop()

        self.assertEqual(report["split_sizes"]["field_training"], 2)
        for model in models:
            self.assertEqual(len(model.training_features_), 30)
            self.assertTrue(np.any(model.training_features_ == 99))


if __name__ == "__main__":
    unittest.main()
