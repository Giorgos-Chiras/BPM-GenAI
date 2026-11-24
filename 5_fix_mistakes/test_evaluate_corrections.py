import math
import unittest

from evaluate_corrections import calculate_metrics, evaluate_corrections, prepare_experiment
from analysis_tools import get_evaluation_metrics


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = evaluate_corrections()

    def test_metric_formulas(self):
        metrics = calculate_metrics([3, -4])
        self.assertEqual(metrics["mae_minutes"], 3.5)
        self.assertEqual(metrics["mse_minutes_squared"], 12.5)
        self.assertEqual(metrics["rmse_minutes"], round(math.sqrt(12.5), 4))

    def test_experiment_size(self):
        self.assertEqual(self.report["evaluated_cases"], 30)
        self.assertEqual(self.report["originally_unaffected_cases"], 85)
        self.assertEqual(self.report["training_cases_per_approach"], 55)

    def test_equal_comparison(self):
        overall = [item for item in self.report["metrics"] if item["issue_type"] == "overall"]
        self.assertEqual({item["approach"] for item in overall}, {"statistical", "ml"})
        self.assertTrue(all(item["count"] == 30 for item in overall))

    def test_each_error_type(self):
        for method in ["statistical", "ml"]:
            for issue in ["missing", "truncated", "out_of_order"]:
                result = get_evaluation_metrics(method, issue)
                self.assertEqual(result["count"], 10)

    def test_error_metrics(self):
        for result in self.report["metrics"]:
            self.assertGreaterEqual(result["mae_minutes"], 0)
            self.assertGreaterEqual(result["mse_minutes_squared"], 0)
            self.assertAlmostEqual(result["rmse_minutes"] ** 2, result["mse_minutes_squared"], places=2)

    def test_metrics_lookup(self):
        result = get_evaluation_metrics("statistical")
        self.assertEqual(result["count"], 30)
        self.assertIn("mse_minutes_squared", result)
        self.assertIn("detection_precision", result)

    def test_unknown_approach(self):
        with self.assertRaises(ValueError):
            get_evaluation_metrics("unknown")

    def test_injected_errors(self):
        data, hidden, _ = prepare_experiment()
        self.assertEqual(len(hidden), 30)
        self.assertEqual(len({entry["case_id"] for entry in hidden}), 30)
        self.assertEqual(len(data), 425)
        self.assertEqual([entry["issue_type"] for entry in hidden].count("missing"), 10)
        self.assertEqual([entry["issue_type"] for entry in hidden].count("truncated"), 10)
        self.assertEqual([entry["issue_type"] for entry in hidden].count("out_of_order"), 10)


if __name__ == "__main__":
    unittest.main()
