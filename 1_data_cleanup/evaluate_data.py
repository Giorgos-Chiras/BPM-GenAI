"""
Part 1

Read data from CSV file and evalute the following
a) Activity Order: (Register, Verify, Evalute, Approve, Close) is valid and nothing is missing
b) Check that timestamps match activity order
c) Case Register timestamp, matches the order of ids (Case with id i+1 started later than i)

Find and show mistakes with explanations

"""

import pm4py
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

    #Check that nothing is missing, all activities exist with their tiemstamp
    complete = len(trace_order) == 5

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

    validate_case(claim_logs,81)

validate_all_cases()

