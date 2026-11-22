from pathlib import Path

import pm4py
import pandas as pd


#Get entire claim logs
def get_claim_logs():
    data_path = Path(__file__).resolve().parents[1] / "data" / "insurance_claims_log.csv"
    claim_logs = pd.read_csv(data_path)
    claim_logs["Timestamp"] = claim_logs["Timestamp"].fillna("1970-01-01T00:00:00")

    # Save the exact CSV row order BEFORE pm4py touches it as it alters it
    claim_logs["csv_order"] = range(len(claim_logs))

    claim_logs = pm4py.format_dataframe(
        claim_logs,
        case_id="CaseID",
        activity_key="Activity",
        timestamp_key="Timestamp",
    )

    # Restore the exact CSV row order AFTER pm4py sorts it
    claim_logs = claim_logs.sort_values("csv_order").reset_index(drop=True)

    return claim_logs


def get_case_data(case_id, claim_logs = None ):

    #Check that case ID is a valid number

    if not (
        isinstance(case_id, int) 
        and not isinstance(case_id,bool) 
        and 1 <= case_id <= 100):
            print("Invalid case id")
            return None

    if claim_logs is None:
        try:
            claim_logs = get_claim_logs()
        except Exception as e:
            print(e)
            return None
    try:
        case = claim_logs[claim_logs["case:concept:name"] == "Case_" + str(case_id)]
    except Exception as e:
        print(e)
        return None
    
    return case