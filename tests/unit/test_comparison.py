import unittest

from solarcheck_agent.training.comparison import select_candidate_name


class ModelSelectionTests(unittest.TestCase):
    def test_selects_candidate_by_validation_macro_f1(self):
        candidates = {
            "pixel_logistic_regression": {
                "validation": {"macro_f1": 0.25},
                "binary_decision": {"validation": {"precision": 0.60}},
            },
            "hog_linear_svm": {
                "validation": {"macro_f1": 0.22},
                "binary_decision": {"validation": {"precision": 0.64}},
            },
            "small_cnn": {
                "validation": {"macro_f1": 0.31},
                "binary_decision": {"validation": {"precision": 0.55}},
            },
        }

        self.assertEqual(select_candidate_name(candidates), "small_cnn")

    def test_rejects_empty_candidate_list(self):
        with self.assertRaisesRegex(ValueError, "al menos un modelo"):
            select_candidate_name({})


if __name__ == "__main__":
    unittest.main()
