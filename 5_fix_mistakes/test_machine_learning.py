
import unittest
from pathlib import Path

import pandas as pd

from machine_learning import correct_timestamps_ml


class MachineLearningTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]

        cls.original = pd.read_csv(
            root / "data/insurance_claims_log.csv",
            dtype={"Timestamp": "string"}
        )

        cls.corrected = correct_timestamps_ml()

    def test_all_events_preserved(self):
        self.assertEqual(len(self.corrected), len(self.original))
        self.assertTrue(self.original["CaseID"].equals(self.corrected["CaseID"]))
        self.assertTrue(self.original["Activity"].equals(self.corrected["Activity"]))
        self.assertTrue(self.original["Timestamp"].equals(self.corrected["Timestamp"]))

    def test_detected_issues(self):
        counts = self.corrected["Issue"].value_counts()

        self.assertEqual(counts.get("missing", 0), 5)
        self.assertEqual(counts.get("truncated", 0), 5)
        self.assertEqual(counts.get("out_of_order", 0), 5)
        self.assertEqual((self.corrected["Issue"] != "").sum(), 15)

    def test_all_timestamps_valid(self):
        timestamps = pd.to_datetime(
            self.corrected["Corrected_Timestamp"],
            format="%Y-%m-%dT%H:%M:%S",
            errors="coerce"
        )

        self.assertTrue(timestamps.notna().all())

    def test_correct_timestamps_unchanged(self):
        clean = self.corrected[self.corrected["Issue"] == ""]

        self.assertTrue(
            (clean["Original_Timestamp"] == clean["Corrected_Timestamp"]).all()
        )

    def test_chronological_order(self):
        timestamps = pd.to_datetime(
            self.corrected["Corrected_Timestamp"],
            format="%Y-%m-%dT%H:%M:%S"
        )

        for _, group in self.corrected.groupby("CaseID"):
            case_times = timestamps.loc[group.index]
            self.assertTrue(case_times.is_monotonic_increasing)

    def test_truncated_hours_preserved(self):
        truncated = self.corrected[self.corrected["Issue"] == "truncated"]

        for _, row in truncated.iterrows():
            original_hour = row["Original_Timestamp"]
            corrected_time = row["Corrected_Timestamp"]

            self.assertTrue(corrected_time.startswith(original_hour + ":"))


if __name__ == "__main__":
    unittest.main()
