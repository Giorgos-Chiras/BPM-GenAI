import json
import unittest

from analysis_tools import (
    get_average_duration,
    get_case_details,
    get_correction_explanation,
    get_error_summary,
    get_method_info,
    get_original_case_details,
    run_correction,
)


class AnalysisToolsTests(unittest.TestCase):

    def test_error_summary(self):
        summary = get_error_summary()
        self.assertEqual(summary["total_events"], 500)
        self.assertEqual(summary["affected_events"], 15)
        self.assertEqual(summary["missing"], 5)
        self.assertEqual(summary["truncated"], 5)
        self.assertEqual(summary["out_of_order"], 5)

    def test_both_methods(self):
        for approach in ["statistical", "ml"]:
            result = run_correction(approach)
            self.assertEqual(result["corrected_events"], 15)
            self.assertEqual(len(result["corrections"]), 15)
            json.dumps(result)

    def test_specific_case(self):
        result = run_correction("statistical", "Case_5")
        self.assertEqual(result["corrected_events"], 1)
        self.assertEqual(result["corrections"][0]["activity"], "Approve Claim")
        self.assertEqual(result["corrections"][0]["original_timestamp"], "2026-09-05T13:55:00")

    def test_original_case_details_without_correction(self):
        case = get_original_case_details("Case_5")
        self.assertEqual(len(case["events"]), 5)
        approval = next(event for event in case["events"] if event["activity"] == "Approve Claim")
        self.assertEqual(approval["recorded_timestamp"], "2026-09-05T13:55:00")
        self.assertEqual(approval["user"], "User_E")
        self.assertIn("No correction method", case["note"])
        self.assertNotIn("approach", case)

    def test_original_case_details_preserves_missing_and_truncated_values(self):
        missing = get_original_case_details("Case_28")
        event = next(event for event in missing["events"] if event["activity"] == "Verify Documents")
        self.assertIsNone(event["recorded_timestamp"])
        truncated = get_original_case_details("Case_13")
        event = next(event for event in truncated["events"] if event["activity"] == "Evaluate Claim")
        self.assertEqual(event["recorded_timestamp"], "2026-09-13T16")

    def test_unknown_original_case(self):
        with self.assertRaises(ValueError):
            get_original_case_details("Case_999")

    def test_case_details(self):
        case = get_case_details("ml", "Case_5")
        self.assertEqual(len(case["events"]), 5)
        self.assertEqual(sum(event["issue"] != "" for event in case["events"]), 1)

    def test_average_duration(self):
        result = get_average_duration("statistical")
        self.assertEqual(result["sample_count"], 400)
        self.assertGreater(result["average_minutes"], 0)
        self.assertGreater(get_average_duration("ml", "Approve Claim")["sample_count"], 0)

    def test_method_info(self):
        self.assertEqual(get_method_info("ml")["method"], "Random Forest Regression")


    def test_statistical_explanation(self):
        result = get_correction_explanation("statistical", "Case_5")
        self.assertEqual(len(result["corrections"]), 1)
        correction = result["corrections"][0]
        self.assertEqual(correction["event"]["corrected_timestamp"], "2026-09-05T16:07:30")
        self.assertEqual(correction["calculation"]["method"], "interpolation")
        self.assertGreater(correction["calculation"]["minutes_before"], 0)
        self.assertGreater(correction["calculation"]["minutes_after"], 0)
        self.assertEqual(correction["calculation"]["corrected_timestamp"], correction["event"]["corrected_timestamp"])
        json.dumps(result)

    def test_interpolation_explains_duration_weights(self):
        for approach, source in [("statistical", "historical median"), ("ml", "Random Forest")]:
            correction = get_correction_explanation(approach, "Case_5")["corrections"][0]
            explanation = correction["explanation"]
            self.assertIn(source, explanation)
            self.assertIn("interpolation weights", explanation)
            self.assertIn("not the actual elapsed times", explanation)

    def test_ml_explanation(self):
        result = get_correction_explanation("ml", "Case_5")
        correction = result["corrections"][0]
        self.assertEqual(correction["calculation"]["method"], "interpolation")
        self.assertEqual(correction["calculation"]["corrected_timestamp"], correction["event"]["corrected_timestamp"])
        self.assertIn("Random Forest", correction["calculation"]["duration_source"])
        json.dumps(result)

    def test_explanation_boundary_cases(self):
        for approach in ["statistical", "ml"]:
            start = get_correction_explanation(approach, "Case_77")["corrections"][0]
            self.assertEqual(start["calculation"]["method"], "backward_extrapolation")
            middle = get_correction_explanation(approach, "Case_13")["corrections"][0]
            self.assertEqual(middle["event"]["corrected_timestamp"][:13], "2026-09-13T16")
            self.assertIsInstance(middle["calculation"]["truncated_hour_fallback"], bool)

    def test_unknown_case_explanation(self):
        with self.assertRaises(ValueError):
            get_correction_explanation("ml", "Case_999")

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            run_correction("invalid")
        with self.assertRaises(ValueError):
            get_case_details("ml", "Case_999")


if __name__ == "__main__":
    unittest.main()
