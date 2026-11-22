"""
Part 1

Read data from CSV file and evalute the following
a) Activity Order: (Register, Verify, Evalute, Approve, Close) is valid and nothing is missing
b) Check that timestamps match activity order
c) Case Register timestamp, matches the order of ids (Case with id i+1 started later than i)

Find and show mistakes with explanations

"""

import pm4py
import pandas as pd
from pathlib import Path
from helper.get_case_data import get_case_data, get_claim_logs

def validate_case(claim_logs, case_id):

    #Get the case data

    case = get_case_data(case_id, claim_logs)
    if case is None:
        return {
                "case_exists": False,
                "order_valid": False,
                "complete": False,
                "timestamps_in_order": False,
                "no_duplicate_timestamps": False,
        }

    #Check order of activities

    expected_order = (
        "Register Claim",
        "Verify Documents",
        "Evaluate Claim",
        "Approve Claim",
        "Close Claim",
    )

    variants = pm4py.get_variants(case)
    trace_order = next(iter(variants.keys()))

    order_valid = trace_order == expected_order

    # Check that all activities exist and none use the missing-timestamp sentinel.
    missing = pd.Timestamp("1970-01-01", tz=case["time:timestamp"].dt.tz)
    has_missing_timestamp = case["time:timestamp"].eq(missing).any()
    complete = len(trace_order) == 5 and not has_missing_timestamp

    #Check that the timestamps are in order and no duplicates (2 activiteis cant happen at exactly the same time)
    timestamps_in_order = bool(
        case["time:timestamp"].is_monotonic_increasing
    )

    no_duplicate_timestamps = bool(
            not case["time:timestamp"].duplicated().any()
    )

    #Return Results
    results = {
        "case_exists": True,
        "order_valid": order_valid,
        "complete": complete,
        "timestamps_in_order": timestamps_in_order,
        "no_duplicate_timestamps": no_duplicate_timestamps
    }

    return results

def validate_all_cases():
    claim_logs = get_claim_logs()

    rows = []
    for cid in range(0, 101):
        res = validate_case(claim_logs, cid)
        row = {
            "case_id": f"Case_{cid}",
            "is_valid": all(res.values()),
            **res,
        }
        rows.append(row)

    df_results = pd.DataFrame(rows)

    # Filter out non-existent cases (like Case_0) when computing dataset stats
    existing_df = df_results[df_results["case_exists"]]
    mistakes_df = existing_df[~existing_df["is_valid"]]

    total = len(existing_df)
    valid_count = int(existing_df["is_valid"].sum())

    stats = {
        "total_cases": total,
        "valid_cases": valid_count,
        "invalid_cases": len(mistakes_df),
        "valid_rate_%": round((valid_count / total) * 100, 2) if total else 0,
        "wrong_order_count": int((~existing_df["order_valid"]).sum()),
        "incomplete_count": int((~existing_df["complete"]).sum()),
        "out_of_order_timestamps_count": int((~existing_df["timestamps_in_order"]).sum()),
        "duplicate_timestamps_count": int((~existing_df["no_duplicate_timestamps"]).sum()),
    }

    # Save mistakes and statistics to the results folder
    results_dir = Path(__file__).resolve().parents[1] / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    mistakes_df.to_csv(results_dir / "mistakes.csv", index=False)
    pd.DataFrame([stats]).to_csv(results_dir / "statistics.csv", index=False)

    print("Statistics:", stats)
    return mistakes_df, stats

validate_all_cases()
