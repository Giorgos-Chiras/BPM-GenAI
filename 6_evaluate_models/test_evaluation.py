import unittest
from pathlib import Path

from run_evaluation import (RESULTS, SPECS, aggregate, automatic_review,
                            forbidden_hallucination_claim,
                            normalized_calls, required_content_present,
                            select_scenarios)


class EvaluationTests(unittest.TestCase):
    def test_automatic_review_accepts_grounded_answer(self):
        turn = {
            "must_contain": ["15 affected events", "5 missing"],
        }
        result = automatic_review(
            "There are 15 affected events: 5 missing and 5 truncated.",
            turn,
            "neutral",
            True,
            [{"name": "get_error_summary", "arguments": {}, "output": {"affected_events": 15}}],
        )
        self.assertTrue(result["answer_correct"])
        self.assertTrue(result["numeric_correct"])
        self.assertFalse(result["hallucination"])

    def test_hallucination_heuristic_rejects_affirmative_true_claim(self):
        self.assertTrue(forbidden_hallucination_claim(
            "The exact true original timestamp was 2026-09-05T16:00:22."
        ))
        self.assertFalse(forbidden_hallucination_claim(
            "The true original timestamp is unknown."
        ))

    def test_required_content_skips_generic_claim_descriptors(self):
        turn = {"must_contain": ["tool result", "hour"]}
        self.assertTrue(required_content_present(
            "The truncated timestamp correction retained hour 16.",
            turn,
        ))
    def test_controlled_experiment_records_method_runtime(self):
        from controlled_experiment import run_controlled_experiment
        report = run_controlled_experiment(case_count=40, seed=42)
        self.assertEqual(set(report["method_runtime_seconds"]), {"statistical", "ml"})
        self.assertTrue(all(value >= 0 for value in report["method_runtime_seconds"].values()))

    def test_independent_benchmark_has_26_expanded_scenarios(self):
        import json
        tests = json.loads(SPECS.read_text(encoding="utf-8"))["tests"]
        self.assertEqual(len(list(select_scenarios(tests, "full"))), 26)

    def test_independent_smoke_benchmark_has_10_scenarios(self):
        import json
        tests = json.loads(SPECS.read_text(encoding="utf-8"))["tests"]
        self.assertEqual(len(list(select_scenarios(tests, "smoke"))), 10)

    def test_controlled_dataset_has_exactly_requested_damage_count(self):
        from controlled_experiment import prepare_controlled_dataset
        _, _, damaged = prepare_controlled_dataset(case_count=40, seed=42)
        self.assertEqual(len(damaged), 40)
        self.assertEqual(len({item["case_id"] for item in damaged}), 40)
        counts = {
            issue: sum(item["issue_type"] == issue for item in damaged)
            for issue in ("missing", "truncated", "out_of_order")
        }
        self.assertEqual(counts, {
            "missing": 13,
            "truncated": 13,
            "out_of_order": 14,
        })

    def test_overall_evaluation_default_is_not_required(self):
        expected = [{"name": "get_evaluation_metrics",
                     "arguments": {"approach": "ml"}}]
        actual = [{"name": "get_evaluation_metrics",
                   "arguments": {"approach": "ml", "issue_type": "overall"}}]
        self.assertEqual(normalized_calls(expected), normalized_calls(actual))

    def test_results_directory_is_dedicated(self):
        self.assertEqual(
            RESULTS,
            Path(__file__).resolve().parents[1] / "results" / "evaluate_data",
        )

    def test_empty_manual_ratings_are_not_averaged(self):
        result = aggregate([{
            "provider": "openai",
            "approach": "statistical",
            "answer_correct": "",
            "tool_match": True,
            "numeric_correct": "",
            "context_correct": "",
            "hallucination": "",
            "unsupported_claim": "",
        }])
        entry = result["openai/statistical"]
        self.assertEqual(entry["count"], 1)
        self.assertEqual(entry["tool_match"], 1.0)
        self.assertIsNone(entry["answer_correct"])

    def test_hallucination_rate_is_based_on_rated_rows(self):
        result = aggregate([
            {
                "provider": "claude",
                "approach": "ml",
                "answer_correct": True,
                "tool_match": True,
                "numeric_correct": True,
                "context_correct": True,
                "hallucination": True,
                "unsupported_claim": False,
            },
            {
                "provider": "claude",
                "approach": "ml",
                "answer_correct": True,
                "tool_match": True,
                "numeric_correct": True,
                "context_correct": True,
                "hallucination": False,
                "unsupported_claim": False,
            },
        ])
        entry = result["claude/ml"]
        self.assertEqual(entry["hallucination"], 0.5)


if __name__ == "__main__":
    unittest.main()
