import unittest
import pandas as pd
from helper.get_case_data import get_case_data, get_claim_logs
from evaluate_data import validate_case


class EvaluateDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Load the formatted dataset once for all tests
        cls.claim_logs = get_claim_logs()

    def test_load_claim_logs(self):
        # Verify row count and expected columns
        self.assertEqual(len(self.claim_logs), 500)
        expected_columns = {
            "case:concept:name",
            "concept:name",
            "time:timestamp",
            "User",
            "Cost",
        }
        self.assertTrue(expected_columns.issubset(set(self.claim_logs.columns)))

    def test_get_case_data_for_valid_id(self):
        # Check that Case_1 returns all 5 rows with exact expected values
        case = get_case_data(1, self.claim_logs).reset_index(drop=True)
        self.assertEqual(len(case), 5)

        expected_rows = [
            {
                "case:concept:name": "Case_1",
                "concept:name": "Register Claim",
                "time:timestamp": pd.Timestamp("2026-09-01T12:53:00"),
                "User": "User_E",
                "Cost": 264,
            },
            {
                "case:concept:name": "Case_1",
                "concept:name": "Verify Documents",
                "time:timestamp": pd.Timestamp("2026-09-01T13:51:00"),
                "User": "User_D",
                "Cost": 351,
            },
            {
                "case:concept:name": "Case_1",
                "concept:name": "Evaluate Claim",
                "time:timestamp": pd.Timestamp("2026-09-01T14:56:00"),
                "User": "User_A",
                "Cost": 438,
            },
            {
                "case:concept:name": "Case_1",
                "concept:name": "Approve Claim",
                "time:timestamp": pd.Timestamp("2026-09-01T15:46:00"),
                "User": "User_D",
                "Cost": 224,
            },
            {
                "case:concept:name": "Case_1",
                "concept:name": "Close Claim",
                "time:timestamp": pd.Timestamp("2026-09-01T16:51:00"),
                "User": "User_B",
                "Cost": 160,
            },
        ]

        for idx, expected in enumerate(expected_rows):
            row = case.iloc[idx]
            with self.subTest(row_index=idx, activity=expected["concept:name"]):
                self.assertEqual(row["case:concept:name"], expected["case:concept:name"])
                self.assertEqual(row["concept:name"], expected["concept:name"])
                self.assertEqual(
                    pd.Timestamp(row["time:timestamp"]).tz_localize(None),
                    expected["time:timestamp"],
                )
                self.assertEqual(row["User"], expected["User"])
                self.assertEqual(row["Cost"], expected["Cost"])

    def test_get_case_data_for_invalid_id(self):
        # Non-existent ID should return None
        case = get_case_data(101, self.claim_logs)
        self.assertIsNone(case)

    def test_validate_case_valid(self):
        # Valid case should pass all checks
        result = validate_case(self.claim_logs, 1)
        self.assertEqual(
            result,
            {
                "case_exists": True,
                "order_valid": True,
                "complete": True,
                "timestamps_in_order": True,
                "no_duplicate_timestamps": True,
            },
        )

    def test_validate_case_swapped_order(self):
        # Case_4 has swapped activities (Approve before Evaluate)
        result = validate_case(self.claim_logs, 4)
        self.assertEqual(
            result,
            {
                "case_exists": True,
                "order_valid": False,
                "complete": True,
                "timestamps_in_order": True,
                "no_duplicate_timestamps": True,
            },
        )

    def test_validate_case_backward_timestamp(self):
        # Case_81 has correct activity order but out-of-order timestamps
        result = validate_case(self.claim_logs, 81)
        self.assertEqual(
            result,
            {
                "case_exists": True,
                "order_valid": True,
                "complete": True,
                "timestamps_in_order": False,
                "no_duplicate_timestamps": True,
            },
        )

    def test_validate_case_missing_timestamp(self):
        # Case_28's missing timestamp is replaced with the Unix epoch.
        case = get_case_data(28, self.claim_logs).reset_index(drop=True)
        self.assertEqual(
            case.loc[1, "time:timestamp"].tz_localize(None),
            pd.Timestamp("1970-01-01T00:00:00"),
        )

        result = validate_case(self.claim_logs, 28)
        self.assertEqual(
            result,
            {
                "case_exists": True,
                "order_valid": True,
                "complete": False,
                "timestamps_in_order": False,
                "no_duplicate_timestamps": True,
            },
        )

    def test_validate_case_non_existent(self):
        # Non-existent ID should fail all checks
        result = validate_case(self.claim_logs, 999)
        self.assertEqual(
            result,
            {
                "case_exists": False,
                "order_valid": False,
                "complete": False,
                "timestamps_in_order": False,
                "no_duplicate_timestamps": False,
            },
        )


if __name__ == "__main__":
    unittest.main()