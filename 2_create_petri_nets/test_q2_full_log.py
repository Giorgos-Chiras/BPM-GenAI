"""Question 2 data checks. Run alongside existing Petri net tests."""

import unittest
from importlib import import_module

import pandas as pd

q2 = import_module("2_create_petri_nets.q2_full_log")


class FullLogTests(unittest.TestCase):
    def test_all_500_events_including_missing(self):
        log = q2.load_q2_log()
        self.assertEqual(len(log), 500)
        self.assertEqual(log["case:concept:name"].nunique(), 100)
        self.assertEqual(int(log["q2_missing_time"].sum()), 5)
        self.assertTrue(log["time:timestamp"].notna().all())
        self.assertEqual(log["csv_order"].tolist(), list(range(500)))

    def test_preserves_all_500_after_sort(self):
        log = q2.load_q2_log()
        sorted_log = q2.sort_by_known_timestamps(log)
        self.assertEqual(len(sorted_log), 500)
        self.assertCountEqual(log["csv_order"], sorted_log["csv_order"])
        self.assertEqual(int(sorted_log["q2_missing_time"].sum()), 5)

    def test_explicit_pm4py_traces_match_expected_order(self):
        original = q2.to_ordered_event_log(q2.load_q2_log())
        chronological = q2.to_ordered_event_log(q2.sort_by_known_timestamps(q2.load_q2_log()))
        self.assertEqual(len(original), 100)
        self.assertEqual(sum(len(trace) for trace in original), 500)
        self.assertEqual(sum(len(trace) for trace in chronological), 500)
        original_sequences = [tuple(event["concept:name"] for event in trace) for trace in original]
        sorted_sequences = [tuple(event["concept:name"] for event in trace) for trace in chronological]
        normal = ("Register Claim", "Verify Documents", "Evaluate Claim", "Approve Claim", "Close Claim")
        alternate = ("Register Claim", "Verify Documents", "Approve Claim", "Evaluate Claim", "Close Claim")
        self.assertEqual(original_sequences.count(normal), 93)
        self.assertEqual(original_sequences.count(alternate), 7)
        self.assertEqual(sorted_sequences.count(normal), 88)
        self.assertEqual(sorted_sequences.count(alternate), 12)
        self.assertEqual(sum(event["q2_missing_time"] for trace in original for event in trace), 5)

    def test_1970_not_sorted_as_real_date(self):
        log = pd.DataFrame({
            "case:concept:name": ["Case_1"] * 4,
            "time:timestamp": pd.to_datetime([
                "2026-09-01 10:00", "1970-01-01 00:00",
                "2026-09-01 14:00", "2026-09-01 12:00"
            ], utc=True),
            "csv_order": [0, 1, 2, 3],
            "q2_missing_time": [False, True, False, False],
        })
        ordered = q2.sort_by_known_timestamps(log)
        self.assertEqual(ordered["csv_order"].tolist(), [0, 1, 3, 2])
        self.assertEqual(ordered.iloc[1]["csv_order"], 1)


if __name__ == "__main__":
    unittest.main()
