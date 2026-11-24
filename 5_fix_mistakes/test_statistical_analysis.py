
import unittest
from pathlib import Path

import pandas as pd

from statistical_analysis import correct_timestamps


class StatisticalCorrectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        cls.original = pd.read_csv(root / "data/insurance_claims_log.csv", dtype={"Timestamp": "string"})
        cls.corrected = correct_timestamps()

    def test_all_events_preserved(self):
        self.assertEqual(len(self.original), len(self.corrected))
        self.assertEqual(self.original["CaseID"].tolist(), self.corrected["CaseID"].tolist())
        self.assertEqual(self.original["Activity"].tolist(), self.corrected["Activity"].tolist())

    def test_detected_issues(self):
        issues = self.corrected["Issue"].value_counts().to_dict()

        self.assertEqual(issues.get("missing"), 5)
        self.assertEqual(issues.get("truncated"), 5)
        self.assertEqual(issues.get("out_of_order"), 5)

    def test_correct_timestamps_unchanged(self):
        clean = self.corrected[self.corrected["Issue"] == ""]

        self.assertEqual(
            clean["Original_Timestamp"].tolist(),
            clean["Corrected_Timestamp"].tolist()
        )

    def test_chronological_order(self):
        timestamps = pd.to_datetime(self.corrected["Corrected_Timestamp"], errors="coerce")

        self.assertTrue(timestamps.notna().all())

        for _, indices in self.corrected.groupby("CaseID", sort=False).groups.items():
            self.assertTrue(timestamps.loc[indices].is_monotonic_increasing)

    def test_truncated_hours_preserved(self):
        truncated = self.corrected[self.corrected["Issue"] == "truncated"]

        for _, event in truncated.iterrows():
            self.assertTrue(
                event["Corrected_Timestamp"].startswith(event["Original_Timestamp"] + ":")
            )


if __name__ == "__main__":
    unittest.main()
