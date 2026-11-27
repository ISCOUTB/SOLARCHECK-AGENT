import unittest

import numpy as np

from solarcheck_agent.perception.hog import HOGTransformer, hog_descriptor


class HOGTests(unittest.TestCase):
    def test_descriptor_is_finite_and_fixed_length(self):
        image = np.zeros((40, 24), dtype=np.float32)
        image[:, 12:] = 1.0

        descriptor = hog_descriptor(image)

        self.assertEqual(descriptor.shape, (288,))
        self.assertTrue(np.all(np.isfinite(descriptor)))
        self.assertGreater(float(np.linalg.norm(descriptor)), 0.0)

    def test_transformer_preserves_sample_count(self):
        features = np.zeros((3, 960), dtype=np.float32)

        transformed = HOGTransformer().fit_transform(features)

        self.assertEqual(transformed.shape, (3, 288))
        self.assertTrue(np.all(np.isfinite(transformed)))

    def test_rejects_features_with_wrong_width(self):
        with self.assertRaisesRegex(ValueError, "960 píxeles"):
            HOGTransformer().fit_transform(np.zeros((2, 100), dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
