"""Check exact, read-only General Assistant computations against the source CSV."""

import hashlib
import tempfile
import unittest
from pathlib import Path

from general_analysis_tools import AnalysisInputError, execute_tool

CSV_PATH = Path(__file__).resolve().parents[1] / "data" / "insurance_claims_log.csv"


class GeneralAnalysisToolTests(unittest.TestCase):
    def test_user_event_counts(self):
        result = execute_tool("get_user_event_counts", "{}", CSV_PATH)
        self.assertEqual(result["total_events"], 500)
        self.assertEqual(result["most_events_user"], "User_D")
        self.assertEqual(result["most_events_count"], 112)
        self.assertEqual(
            {item["user"]: item["events"] for item in result["user_event_counts"]},
            {"User_A": 84, "User_B": 103, "User_C": 106, "User_D": 112, "User_E": 95},
        )

    def test_case_duration_ranking_fixes_known_error(self):
        result = execute_tool("get_case_duration_ranking", '{"limit": 4}', CSV_PATH)
        ranking = result["ranked_cases"]
        self.assertEqual([item["case_id"] for item in ranking],
                         ["Case_88", "Case_24", "Case_4", "Case_60"])
        self.assertEqual([item["elapsed_minutes"] for item in ranking],
                         [425, 410, 397, 389])
        self.assertEqual(result["cases_with_valid_endpoints"], 96)
        self.assertIn("Case_77", result["excluded_case_ids"])
        self.assertIn("original CSV row order", result["method"])
        self.assertIn("not necessarily active", result["limitations"])

    def test_activity_elapsed_averages_do_not_use_corrupted_gaps(self):
        result = execute_tool("get_activity_elapsed_averages", "{}", CSV_PATH)
        self.assertEqual(result["activity_with_longest_average"], "Evaluate Claim")
        self.assertEqual(result["activity_averages"][0]["mean_elapsed_minutes"], 80.05)
        self.assertEqual(result["activity_averages"][0]["valid_intervals"], 94)
        self.assertEqual(result["excluded_invalid_timestamp_intervals"], 16)
        self.assertEqual(result["excluded_negative_intervals"], 5)
        self.assertIn("not verified activity processing times", result["limitations"])

    def test_cost_aggregation_has_no_invented_currency(self):
        result = execute_tool("get_cost_statistics", "{}", CSV_PATH)
        self.assertEqual(result["case_count"], 100)
        self.assertEqual(result["average_total_cost_per_case"], "1413.90")
        self.assertEqual(result["highest_cost_cases"][0],
                         {"case_id": "Case_76", "total_cost": "1965"})
        self.assertIsNone(result["currency"])

    def test_rejects_unapproved_tools_and_parameters(self):
        for name, args in [
            ("eval_python", '{}'),
            ("get_user_event_counts", '{"path":"/tmp/secret"}'),
            ("get_cost_statistics", '{"limit":true}'),
            ("get_case_duration_ranking", '{"limit":21}'),
            ("get_case_duration_ranking", '[]'),
            ("get_cost_statistics", '{"limit":2.5}'),
            ("get_cost_statistics", '{oops}'),
        ]:
            with self.subTest(name=name, args=args):
                with self.assertRaises(AnalysisInputError):
                    execute_tool(name, args, CSV_PATH)

    def test_does_not_modify_source_csv(self):
        original = hashlib.sha256(CSV_PATH.read_bytes()).hexdigest()
        for name in (
            "get_user_event_counts", "get_case_duration_ranking",
            "get_activity_elapsed_averages", "get_cost_statistics",
        ):
            execute_tool(name, "{}", CSV_PATH)
        self.assertEqual(hashlib.sha256(CSV_PATH.read_bytes()).hexdigest(), original)

    def test_missing_and_negative_intervals_are_excluded(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.csv"
            path.write_text(
                "CaseID,Activity,Timestamp,User,Cost\n"
                "Case_1,Register Claim,2026-09-01T10:00:00,User_A,10\n"
                "Case_1,Verify Documents,2026-09-01T09:00:00,User_B,20\n"
                "Case_1,Close Claim,2026-09-01T13:00:00,User_A,30\n"
                "Case_2,Register Claim,,User_A,40\n"
                "Case_2,Close Claim,2026-09-01T14:00:00,User_B,50\n",
                encoding="utf-8",
            )
            ranking = execute_tool("get_case_duration_ranking", "{}", path)
            self.assertEqual([item["case_id"] for item in ranking["ranked_cases"]], ["Case_1"])
            self.assertEqual(ranking["excluded_case_ids"], ["Case_2"])
            timing = execute_tool("get_activity_elapsed_averages", "{}", path)
            self.assertEqual(timing["excluded_invalid_timestamp_intervals"], 1)
            self.assertEqual(timing["excluded_negative_intervals"], 1)
            self.assertEqual(timing["activity_averages"][0]["activity"], "Close Claim")
            self.assertEqual(timing["activity_averages"][0]["mean_elapsed_minutes"], 240)

    def test_non_numeric_cost_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.csv"
            path.write_text("CaseID,Activity,Timestamp,User,Cost\nCase_1,A,,X,NaN\n", encoding="utf-8")
            with self.assertRaises(AnalysisInputError):
                execute_tool("get_cost_statistics", "{}", path)


if __name__ == "__main__":
    unittest.main()
