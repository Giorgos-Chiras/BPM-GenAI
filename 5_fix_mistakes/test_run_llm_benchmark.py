import json
import unittest

from run_llm_benchmark import MODELS, TOOLS, calls_match, expand_cases, expected_calls, format_prompt


class LLMBenchmarkRunnerTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from run_llm_benchmark import TEST_FILE
        cls.tests = json.loads(TEST_FILE.read_text(encoding="utf-8"))["tests"]

    def test_provider_configuration(self):
        self.assertEqual(set(MODELS), {"deepseek", "claude", "mistral", "openai"})

    def test_tool_names_unique(self):
        self.assertEqual(len(TOOLS), len({tool["name"] for tool in TOOLS}))

    def test_smoke_case_count(self):
        self.assertEqual(len(expand_cases(self.tests, "smoke", None, 23)), 10)

    def test_full_case_count(self):
        self.assertEqual(len(expand_cases(self.tests, "full", None, 23)), 23)

    def test_expected_calls(self):
        test = next(item for item in self.tests if item["id"] == "B02")
        calls = expected_calls(test["turns"][0], "ml")
        self.assertEqual(calls[0]["arguments"], {"approach": "ml"})
        self.assertTrue(calls_match(calls, calls))

    def test_wrong_calls_fail(self):
        self.assertFalse(calls_match([{"function": "get_error_summary", "arguments": {}}], []))

    def test_prompt_format(self):
        self.assertEqual(format_prompt("Run {approach_label}", "ml"), "Run Random Forest Machine Learning")


if __name__ == "__main__":
    unittest.main()
