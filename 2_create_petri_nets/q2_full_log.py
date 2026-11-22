"""Load and order all event records for Question 2."""

from pathlib import Path

import pandas as pd

CASE = "case:concept:name"
TIME = "time:timestamp"


def load_q2_log():
    """Read the source CSV without dropping events that lack timestamps."""
    csv_file = Path(__file__).resolve().parents[1] / "data" / "insurance_claims_log.csv"
    log = pd.read_csv(csv_file, dtype={"Timestamp": "string"})
    text = log["Timestamp"].fillna("").str.strip()

    # An empty value or the project placeholder represents a missing timestamp.
    missing = text.eq("") | text.str.startswith("1970-01-01")
    text = text.mask(missing, "1970-01-01T00:00:00")
    dates = pd.to_datetime(text, format="ISO8601", errors="coerce", utc=True)
    if dates.isna().any():
        raise ValueError("Unrecognized timestamp in the CSV; refusing to drop an event")

    log["csv_order"] = range(len(log))
    log[CASE] = log["CaseID"]
    log["concept:name"] = log["Activity"]
    log[TIME] = dates
    log["q2_missing_time"] = missing.to_numpy()
    return log


def sort_by_known_timestamps(log):
    """Sort known times within a case, keeping unknown events in their CSV slots."""
    required = {CASE, TIME, "csv_order", "q2_missing_time"}
    if not required.issubset(log.columns):
        raise ValueError("Pass a log from load_q2_log()")

    order = []
    for _, case in log.groupby(CASE, sort=False):
        case = case.sort_values("csv_order", kind="stable")
        valid = case.loc[~case["q2_missing_time"]].sort_values(TIME, kind="stable")
        valid_indexes = iter(valid.index)
        for index, event in case.iterrows():
            order.append(index if event["q2_missing_time"] else next(valid_indexes))

    result = log.loc[order].reset_index(drop=True)
    if len(result) != len(log) or set(result["csv_order"]) != set(log["csv_order"]):
        raise ValueError("Chronological ordering changed the set of events")
    return result


def to_ordered_event_log(log):
    """Create PM4Py traces in the exact row order, without timestamp sorting."""
    from pm4py.objects.log.obj import Event, EventLog, Trace

    event_log = EventLog()
    for case_id, case in log.groupby(CASE, sort=False):
        trace = Trace(attributes={"concept:name": str(case_id)})
        for _, row in case.iterrows():
            trace.append(Event({
                "concept:name": row["concept:name"],
                "time:timestamp": row[TIME],
                "csv_order": int(row["csv_order"]),
                "q2_missing_time": bool(row["q2_missing_time"]),
            }))
        event_log.append(trace)
    return event_log
