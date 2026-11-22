import unittest

import pandas as pd

from compare_ml_models import estimate_event


class ModelComparisonTests(unittest.TestCase):

    def setUp(self):
        self.case = pd.DataFrame({
            "Activity": ["Register Claim", "Verify Documents", "Evaluate Claim"],
            "Timestamp": ["2026-09-01T10:00:00", pd.NA, "2026-09-01T12:00:00"],
        })
        self.case["parsed"] = pd.to_datetime(self.case["Timestamp"], format="%Y-%m-%dT%H:%M:%S")
        self.durations = pd.Series({1: 30.0, 2: 90.0})

    def test_interpolation(self):
        result = estimate_event(self.case, 1, self.durations, {}, "missing")
        self.assertEqual(result, pd.Timestamp("2026-09-01T10:30:00"))

    def test_backward_extrapolation(self):
        self.case.at[0, "Timestamp"] = pd.NA
        self.case.at[1, "Timestamp"] = "2026-09-01T11:00:00"
        self.case["parsed"] = pd.to_datetime(self.case["Timestamp"], format="%Y-%m-%dT%H:%M:%S")
        result = estimate_event(self.case, 0, self.durations, {}, "missing")
        self.assertEqual(result, pd.Timestamp("2026-09-01T10:30:00"))

    def test_forward_extrapolation(self):
        self.case.at[1, "Timestamp"] = "2026-09-01T11:00:00"
        self.case.at[2, "Timestamp"] = pd.NA
        self.case["parsed"] = pd.to_datetime(self.case["Timestamp"], format="%Y-%m-%dT%H:%M:%S")
        result = estimate_event(self.case, 2, self.durations, {}, "missing")
        self.assertEqual(result, pd.Timestamp("2026-09-01T12:30:00"))

    def test_truncated_hour_fallback(self):
        self.case.at[1, "Timestamp"] = "2026-09-01T11"
        self.case["parsed"] = pd.to_datetime(self.case["Timestamp"], format="%Y-%m-%dT%H:%M:%S", errors="coerce")
        result = estimate_event(self.case, 1, self.durations, {"Verify Documents": 20}, "truncated")
        self.assertEqual(result, pd.Timestamp("2026-09-01T11:20:00"))


if __name__ == "__main__":
    unittest.main()
