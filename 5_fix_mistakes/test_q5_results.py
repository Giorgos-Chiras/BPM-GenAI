"""Regression tests for Q5 validations, comparisons, and safe export files."""

import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

from analysis_tools import load_results
from q5_app import app, q5_chat
from q5_results import (
    FILES, get_correction_comparison, get_correction_validation, prepare_result_file,
    result_file_info,
)
from q5_tools import execute_tool


class ResultTests(unittest.TestCase):
    def test_case_comparison_uses_actual_calculations(self):
        result = get_correction_comparison("Case_5")
        self.assertEqual(result["count"], 5)
        approve = next(x for x in result["rows"] if x["activity"] == "Approve Claim")
        self.assertEqual(approve["original_timestamp"], "2026-09-05T13:55:00")
        self.assertEqual(approve["statistical_timestamp"], "2026-09-05T16:07:30")
        self.assertEqual(approve["ml_timestamp"], "2026-09-05T16:00:22")
        self.assertEqual(approve["difference_seconds"], 428)
        self.assertEqual(get_correction_comparison()["count"], 15)
        with self.assertRaises(ValueError):
            get_correction_comparison("Case_999")

    def test_validation_both_methods(self):
        for method in ("statistical", "ml"):
            with self.subTest(method=method):
                result = get_correction_validation(method)
                self.assertTrue(result["passed"], result)
                self.assertEqual(result["details"]["events"], 500)
                self.assertEqual(result["details"]["cases"], 100)
                self.assertEqual(result["details"]["flagged_events"], 15)
                self.assertEqual(result["details"]["remaining_reversals"], 0)
        with self.assertRaises(ValueError):
            get_correction_validation("unknown")

    def test_validation_detects_altered_unaffected_time(self):
        original = load_results("statistical")
        damaged = original.copy()
        damaged.at[0, "Corrected_Timestamp"] = "2030-01-01T10:00:00"
        with patch("q5_results._method", return_value=damaged):
            result = get_correction_validation("statistical")
        self.assertFalse(result["passed"])
        self.assertFalse(result["checks"]["unaffected_timestamps_unchanged"])

    def test_validation_detects_reversal_and_truncated_hour(self):
        original = load_results("statistical")
        damaged = original.copy()
        i = damaged.index[damaged["Issue"] == "truncated"][0]
        damaged.at[i, "Corrected_Timestamp"] = "2000-01-01T00:00:00"
        with patch("q5_results._method", return_value=damaged):
            result = get_correction_validation("statistical")
        self.assertFalse(result["passed"])
        self.assertFalse(result["checks"]["truncated_hours_preserved"])

    def test_xes_roundtrip_preserves_original_log_and_replaces_missing_date(self):
        for method in ("statistical", "ml"):
            with self.subTest(method=method):
                file = prepare_result_file(method + "_xes")
                self.assertEqual(file["download_url"], "/api/q5/download/" + method + "_xes")
                root = ET.parse(result_file_info(method + "_xes")["path"]).getroot()
                traces = root.findall("trace")
                self.assertEqual(len(traces), 100)
                events = [e for t in traces for e in t.findall("event")]
                self.assertEqual(len(events), 500)
                data = load_results(method)
                for e, (_, row) in zip(events, data.iterrows()):
                    self.assertEqual(e.find("date[@key='time:timestamp']").get("value"), row["Corrected_Timestamp"])
                    self.assertEqual(e.find("string[@key='bpm:issue']").get("value"), row["Issue"])
                    self.assertEqual(e.find("string[@key='org:resource']").get("value"), row["User"])
                self.assertEqual(len([e for e in events if e.find("string[@key='bpm:issue']").get("value") == "missing"]), 5)

    def test_no_arbitrary_download_files(self):
        for bad in ("../.env", "../../secret", "other.csv", "", "statistical_csv/../../x"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                prepare_result_file(bad)
            self.assertIn("error", execute_tool("prepare_result_file", {"file_id": bad}))
        self.assertEqual(set(FILES), {"statistical_csv", "ml_csv", "statistical_xes", "ml_xes",
                                       "evaluation_summary_csv", "evaluation_details_csv", "evaluation_summary_json"})

    def test_q5_structured_chat_tables_and_downloads(self):
        base = {
            "reply": "Here are the checked results.", "provider": "openai", "model": "gpt-6-luna",
            "input_tokens": 10, "output_tokens": 10, "seconds": 0.1,
            "model_seconds": 0.1, "estimated_cost_usd": 0.00001,
            "tools": [
                {"name": "get_correction_comparison", "arguments": {"case_id": "Case_5"}, "error": None},
                {"name": "get_correction_validation", "arguments": {"approach": "ml"}, "error": None},
                {"name": "prepare_result_file", "arguments": {"file_id": "ml_xes"}, "error": None},
            ],
        }
        with patch("q5_app.ask", return_value=base), patch("q5_app.save_usage"):
            response = TestClient(app).post("/api/q5/chat", json={"provider": "openai", "messages": [{"role": "user", "content": "Compare validate and export"}]})
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(len(result["visualizations"]), 2)
        self.assertEqual(len(result["visualizations"][0]["rows"]), 5)
        self.assertEqual(result["attachments"][0]["file_id"], "ml_xes")

    def test_actual_download_and_reject_unknown(self):
        client = TestClient(app)
        response = client.get("/api/q5/download/statistical_xes")
        self.assertEqual(response.status_code, 200)
        self.assertIn('attachment;', response.headers["content-disposition"])
        self.assertIn(b"<log", response.content)
        response = client.get("/api/q5/download/evaluation_summary_json")
        self.assertEqual(response.status_code, 200)
        self.assertIn("application/json", response.headers["content-type"])
        self.assertEqual(client.get("/api/q5/download/not_valid").status_code, 404)
        self.assertEqual(client.get("/api/q5/download/../.env").status_code, 404)


if __name__ == "__main__":
    unittest.main()
