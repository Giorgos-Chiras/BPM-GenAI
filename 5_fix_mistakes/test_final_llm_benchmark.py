import json
import unittest
from unittest.mock import patch

from llm_assistant import MODELS
from q5_tools import FUNCTIONS, TOOLS
from run_final_llm_benchmark import (SPECS, expected_calls, fill, normalized_calls,
                                     select_scenarios)


class FinalBenchmarkTests(unittest.TestCase):

    def test_selected_provider_configuration(self):
        self.assertEqual(set(MODELS), {"openai", "claude"})

    def test_tool_names_unique(self):
        names = [item["name"] for item in TOOLS]
        self.assertEqual(len(names), len(set(names)))

    def test_smoke_scenario_count(self):
        specs = json.loads(SPECS.read_text(encoding="utf-8"))
        self.assertEqual(len(list(select_scenarios(specs["tests"], "smoke"))), 10)

    def test_full_scenario_count(self):
        specs = json.loads(SPECS.read_text(encoding="utf-8"))
        self.assertEqual(len(list(select_scenarios(specs["tests"], "full"))), 23)

    def test_scenario_expected_calls(self):
        specs = json.loads(SPECS.read_text(encoding="utf-8"))
        test = next(item for item in specs["tests"] if item["id"] == "B02")
        calls = expected_calls(test["turns"][0], "ml")
        self.assertEqual(calls[0]["arguments"], {"approach": "ml"})
        self.assertEqual(calls[0]["name"], "run_correction")

    def test_missing_tool_call_does_not_match(self):
        expected = [{"name": "get_error_summary", "arguments": {}}]
        self.assertNotEqual(normalized_calls(expected), normalized_calls([]))

    def test_approach_label_substitution(self):
        self.assertEqual(fill("Run {approach_label}", "ml"),
                         "Run Random Forest Machine Learning")

    def test_b05_default_argument_matches(self):
        specs = json.loads(SPECS.read_text(encoding="utf-8"))
        test = next(item for item in specs["tests"] if item["id"] == "B05")

        for approach in ("statistical", "ml"):
            with self.subTest(approach=approach):
                expected = expected_calls(test["turns"][0], approach)
                actual = [{"name": "get_evaluation_metrics", "arguments": {
                    "approach": approach, "issue_type": "overall"}}]
                self.assertEqual(normalized_calls(expected), normalized_calls(actual))

    def test_nondefault_issue_type_does_not_match(self):
        expected = [{"name": "get_evaluation_metrics", "arguments": {"approach": "ml"}}]
        actual = [{"name": "get_evaluation_metrics", "arguments": {
            "approach": "ml", "issue_type": "missing"}}]
        self.assertNotEqual(normalized_calls(expected), normalized_calls(actual))

    def test_wrong_approach_does_not_match(self):
        expected = [{"name": "get_evaluation_metrics", "arguments": {"approach": "statistical"}}]
        actual = [{"name": "get_evaluation_metrics", "arguments": {
            "approach": "ml", "issue_type": "overall"}}]
        self.assertNotEqual(normalized_calls(expected), normalized_calls(actual))

    def test_extra_tool_call_does_not_match(self):
        expected = [{"name": "get_correction_explanation", "arguments": {
            "approach": "ml", "case_id": "Case_5"}}]
        actual = expected + [{"name": "get_case_details", "arguments": {
            "approach": "ml", "case_id": "Case_5"}}]
        self.assertNotEqual(normalized_calls(expected), normalized_calls(actual))

    def test_unknown_argument_does_not_match(self):
        expected = [{"name": "get_error_summary", "arguments": {}}]
        actual = [{"name": "get_error_summary", "arguments": {"issue_type": "overall"}}]
        self.assertNotEqual(normalized_calls(expected), normalized_calls(actual))

    def test_explicit_nondefault_argument_matches_itself(self):
        expected = [{"name": "get_evaluation_metrics", "arguments": {
            "approach": "ml", "issue_type": "truncated"}}]
        self.assertEqual(normalized_calls(expected), normalized_calls(expected))

    def test_explicit_none_is_not_an_accepted_default(self):
        expected = [{"name": "run_correction", "arguments": {"approach": "ml"}}]
        actual = [{"name": "run_correction", "arguments": {
            "approach": "ml", "case_id": None}}]
        self.assertNotEqual(normalized_calls(expected), normalized_calls(actual))

    def test_invalid_tool_arguments_do_not_crash_comparison(self):
        expected = [{"name": "run_correction", "arguments": {"approach": "statistical"}}]
        actual = [{"name": "run_correction", "arguments": None}]
        self.assertNotEqual(normalized_calls(expected), normalized_calls(actual))

    def test_normalization_does_not_change_original_arguments(self):
        calls = [{"name": "get_evaluation_metrics", "arguments": {
            "approach": "ml", "issue_type": "overall"}}]
        normalized_calls(calls)
        self.assertEqual(calls[0]["arguments"], {"approach": "ml", "issue_type": "overall"})

    def test_uses_registered_function_default(self):
        expected = [{"name": "get_evaluation_metrics", "arguments": {"approach": "ml"}}]
        actual = [{"name": "get_evaluation_metrics", "arguments": {
            "approach": "ml", "issue_type": "missing"}}]

        def metrics_with_new_default(approach, issue_type="missing"):
            return None

        with patch.dict(FUNCTIONS, {"get_evaluation_metrics": metrics_with_new_default}):
            self.assertEqual(normalized_calls(expected), normalized_calls(actual))


if __name__ == "__main__":
    unittest.main()
