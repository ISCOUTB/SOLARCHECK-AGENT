import unittest

import numpy as np

from solarcheck_agent.decision.policy import decide_class_probabilities


class ImageDecisionTests(unittest.TestCase):
    def test_aggregated_anomaly_probability_selects_anomaly_class(self):
        decision = decide_class_probabilities(
            np.array([0.6, 0.1, 0.3]),
            ["Cell", "Diode", "No-Anomaly"],
            anomaly_threshold=0.65,
        )

        self.assertEqual(decision.predicted_class, "Cell")
        self.assertEqual(decision.confidence, 0.6)
        self.assertAlmostEqual(decision.anomaly_probability, 0.7)
        self.assertTrue(decision.anomaly_detected)
        self.assertTrue(decision.requires_review)

    def test_below_threshold_returns_healthy_class_without_review(self):
        decision = decide_class_probabilities(
            np.array([0.1, 0.1, 0.8]),
            ["Cell", "Diode", "No-Anomaly"],
            anomaly_threshold=0.65,
        )

        self.assertEqual(decision.predicted_class, "No-Anomaly")
        self.assertFalse(decision.anomaly_detected)
        self.assertFalse(decision.requires_review)

    def test_rejects_probabilities_that_do_not_sum_to_one(self):
        with self.assertRaisesRegex(ValueError, "sumar 1"):
            decide_class_probabilities(
                np.array([0.2, 0.2, 0.2]),
                ["Cell", "Diode", "No-Anomaly"],
                anomaly_threshold=0.5,
            )


if __name__ == "__main__":
    unittest.main()
