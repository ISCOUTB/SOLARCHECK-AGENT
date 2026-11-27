import unittest

import numpy as np

from solarcheck_agent.training.cnn import CNNClassifier


class CNNClassifierTests(unittest.TestCase):
    def test_fit_predict_and_probabilities_support_batch_inference(self):
        rng = np.random.default_rng(42)
        features = rng.random((12, 960), dtype=np.float32)
        labels = np.array(["Cell"] * 6 + ["No-Anomaly"] * 6)
        classifier = CNNClassifier(
            epochs=1,
            batch_size=4,
            random_state=7,
            augmentation=True,
            class_weight_power=0.5,
        )

        classifier.fit(features, labels)
        probabilities = classifier.predict_proba(features[:3])
        predictions = classifier.predict(features[:3])

        self.assertEqual(probabilities.shape, (3, 2))
        self.assertTrue(np.all(np.isfinite(probabilities)))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
        self.assertEqual(predictions.shape, (3,))

    def test_rejects_class_weight_power_outside_supported_range(self):
        classifier = CNNClassifier(epochs=1, class_weight_power=1.1)

        with self.assertRaisesRegex(ValueError, "class_weight_power"):
            classifier.fit(
                np.zeros((2, 960), dtype=np.float32),
                np.array(["Cell", "No-Anomaly"]),
            )

    def test_residual_architecture_supports_the_same_inference_interface(self):
        rng = np.random.default_rng(7)
        features = rng.random((8, 960), dtype=np.float32)
        labels = np.array(["Cell"] * 4 + ["No-Anomaly"] * 4)
        classifier = CNNClassifier(
            epochs=1,
            batch_size=4,
            architecture="residual",
        )

        classifier.fit(features, labels)
        probabilities = classifier.predict_proba(features[:2])

        self.assertEqual(probabilities.shape, (2, 2))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)

    def test_rejects_features_with_wrong_width(self):
        classifier = CNNClassifier(epochs=1)

        with self.assertRaisesRegex(ValueError, "960 píxeles"):
            classifier.fit(np.zeros((2, 100)), np.array(["Cell", "No-Anomaly"]))


if __name__ == "__main__":
    unittest.main()
