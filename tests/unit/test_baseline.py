import unittest

import numpy as np

from solarcheck_agent.decision.policy import (
    anomaly_metrics_at_threshold,
    select_anomaly_threshold,
)
from solarcheck_agent.training.baseline import split_indices


class ThresholdSelectionTests(unittest.TestCase):
    def test_selects_highest_precision_while_meeting_recall_constraint(self):
        labels = np.array(["No-Anomaly", "Cell", "Cell", "No-Anomaly", "Cell", "No-Anomaly"])
        scores = np.array([0.2, 0.9, 0.7, 0.8, 0.6, 0.1])
        selected = select_anomaly_threshold(labels, scores, minimum_recall=0.9)
        metrics = anomaly_metrics_at_threshold(labels, scores, selected["threshold"])

        self.assertEqual(selected["threshold"], 0.6)
        self.assertEqual(metrics["recall"], 1.0)
        self.assertEqual(metrics["precision"], 0.75)
        self.assertEqual(metrics["false_positives"], 1)


class SplitIndicesTests(unittest.TestCase):
    def test_splits_are_disjoint_stratified_and_repeatable(self):
        labels = np.array(["Cell"] * 20 + ["No-Anomaly"] * 20)
        first = split_indices(labels, random_state=7)
        second = split_indices(labels, random_state=7)

        for first_split, second_split in zip(first, second):
            np.testing.assert_array_equal(first_split, second_split)

        self.assertEqual([len(part) for part in first], [28, 6, 6])
        for part in first:
            self.assertEqual(set(labels[part]), {"Cell", "No-Anomaly"})

        self.assertEqual(
            len(np.unique(np.concatenate(first))),
            len(labels),
        )

    def test_rejects_classes_too_small_for_stratified_splits(self):
        labels = np.array(["Cell"] * 4 + ["No-Anomaly"] * 10)
        with self.assertRaisesRegex(ValueError, "al menos 5 imágenes"):
            split_indices(labels)


if __name__ == "__main__":
    unittest.main()
