"""Read-only Q5 comparisons and checks; allowlisted CSV/JSON/XES exports.

These functions consume the existing corrected DataFrames. They do not change the
statistical or machine-learning estimation algorithms.
"""

from pathlib import Path
import xml.etree.ElementTree as ET

import pandas as pd

from analysis_tools import load_results

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FILES = {
    "statistical_csv": ("timestamp_corrections_statistical.csv", "text/csv"),
    "ml_csv": ("timestamp_corrections_ml.csv", "text/csv"),
    "statistical_xes": ("timestamp_corrections_statistical.xes", "application/xml"),
    "ml_xes": ("timestamp_corrections_ml.xes", "application/xml"),
    "evaluation_summary_csv": ("timestamp_evaluation_summary.csv", "text/csv"),
    "evaluation_details_csv": ("timestamp_evaluation_details.csv", "text/csv"),
    "evaluation_summary_json": ("timestamp_evaluation_summary.json", "application/json"),
}


def _method(approach):
    if approach not in ("statistical", "ml"):
        raise ValueError("Approach must be 'statistical' or 'ml'.")
    return load_results(approach)


def _aligned():
    statistical = _method("statistical")
    ml = _method("ml")
    identity = ["CaseID", "Activity", "Timestamp", "User", "Cost", "Original_Timestamp", "Issue"]
    if len(statistical) != len(ml) or not statistical[identity].equals(ml[identity]):
        raise ValueError("Correction methods do not contain the same original events in the same order.")
    return statistical, ml


def get_correction_comparison(case_id=None):
    """Show all events in one case, or the flagged events across all cases."""
    statistical, ml = _aligned()
    if case_id is not None and case_id not in statistical["CaseID"].values:
        raise ValueError(f"Unknown case: {case_id}")
    rows = []
    for index, original in statistical.iterrows():
        if case_id is not None and original["CaseID"] != case_id:
            continue
        if case_id is None and original["Issue"] == "":
            continue
        ml_row = ml.loc[index]
        orig = original["Original_Timestamp"]
        one = pd.Timestamp(original["Corrected_Timestamp"])
        two = pd.Timestamp(ml_row["Corrected_Timestamp"])
        rows.append({
            "case_id": str(original["CaseID"]),
            "activity": str(original["Activity"]),
            "issue": str(original["Issue"]),
            "original_timestamp": None if pd.isna(orig) else str(orig),
            "statistical_timestamp": str(original["Corrected_Timestamp"]),
            "ml_timestamp": str(ml_row["Corrected_Timestamp"]),
            "difference_seconds": round(abs((two - one).total_seconds()), 2),
        })
    return {
        "case_id": case_id,
        "rows": rows,
        "count": len(rows),
        "note": "Both methods estimate unknown timestamps; their agreement is not proof of correctness. Non-problem events are omitted unless a case is requested.",
    }


def get_correction_validation(approach):
    """Check structural and temporal constraints without claiming ground truth."""
    corrected = _method(approach)
    original = pd.read_csv(ROOT / "data" / "insurance_claims_log.csv", dtype={"Timestamp": "string"})
    if len(corrected) != len(original):
        # Return a failed validation rather than silently assuming row alignment.
        return {"approach": approach, "passed": False,
                "checks": {"event_count_preserved": False},
                "details": {"expected_events": len(original), "actual_events": len(corrected)}}

    columns = ["CaseID", "Activity", "Timestamp", "User", "Cost"]
    originals_match = corrected[columns].reset_index(drop=True).equals(original[columns].reset_index(drop=True))
    changed_column = corrected["Original_Timestamp"].fillna("").astype(str)
    original_column = original["Timestamp"].fillna("").astype(str)
    original_timestamps_preserved = changed_column.reset_index(drop=True).equals(original_column.reset_index(drop=True))
    flags = corrected["Issue"].fillna("") != ""
    repaired = pd.to_datetime(corrected["Corrected_Timestamp"], format="%Y-%m-%dT%H:%M:%S", errors="coerce")
    valid_times = repaired.notna().all()
    unaffected_unchanged = (
        (corrected.loc[~flags, "Corrected_Timestamp"].astype(str)
         == original.loc[~flags, "Timestamp"].astype(str)).all()
    )
    truncated = corrected["Issue"] == "truncated"
    truncated_hours_preserved = all(
        str(corrected.at[i, "Corrected_Timestamp"]).startswith(str(corrected.at[i, "Original_Timestamp"]) + ":")
        for i in corrected.index[truncated]
    )
    reversals = 0
    if valid_times:
        for _, group in corrected.groupby("CaseID", sort=False):
            times = repaired.loc[group.index]
            reversals += int((times.diff().dropna() < pd.Timedelta(0)).sum())
    checks = {
        "event_count_preserved": len(corrected) == len(original),
        "original_data_preserved": bool(originals_match),
        "original_timestamp_column_preserved": bool(original_timestamps_preserved),
        "all_corrected_timestamps_parseable": bool(valid_times),
        "unaffected_timestamps_unchanged": bool(unaffected_unchanged),
        "truncated_hours_preserved": bool(truncated_hours_preserved),
        "no_chronological_reversals": bool(valid_times and reversals == 0),
    }
    return {
        "approach": approach,
        "passed": all(checks.values()),
        "checks": checks,
        "details": {
            "events": len(corrected),
            "cases": int(corrected["CaseID"].nunique()),
            "flagged_events": int(flags.sum()),
            "remaining_reversals": reversals if valid_times else None,
        },
        "note": "These checks test preservation and chronological consistency, not recovery of unknown true timestamps.",
    }


def _add_attribute(element, tag, key, value):
    ET.SubElement(element, tag, {"key": key, "value": str(value)})


def _export_xes(approach, path):
    """Preserve the original XES trace/event structure; replace event date values only."""
    corrected = _method(approach)
    validation = get_correction_validation(approach)
    if not validation["passed"]:
        raise ValueError("Refusing XES export: corrected data failed validation.")
    source = ROOT / "data" / "insurance_claims_log.xes"
    tree = ET.parse(source)
    traces = tree.getroot().findall("trace")
    events = [(trace, event) for trace in traces for event in trace.findall("event")]
    if len(events) != len(corrected):
        raise ValueError("Original XES and corrected CSV event counts differ.")
    for (trace, event), (row_index, row) in zip(events, corrected.iterrows()):
        # Never silently join by potentially nonunique activity names.
        # First ensure source XES and CSV agree in their original sequence.
        case = trace.find("string[@key='concept:name']")
        activity = event.find("string[@key='concept:name']")
        user = event.find("string[@key='org:resource']")
        cost = event.find("int[@key='cost']")
        date = event.find("date[@key='time:timestamp']")
        if (case is None or activity is None or user is None or cost is None
                or case.get("value") != str(row["CaseID"])
                or activity.get("value") != str(row["Activity"])
                or user.get("value") != str(row["User"])
                or int(cost.get("value")) != int(row["Cost"])):
            raise ValueError("Original XES and corrected CSV are not aligned; export aborted.")
        if date is None:
            # The original XES omits this element for missing timestamps.
            date = ET.SubElement(event, "date", {"key": "time:timestamp"})
        date.set("value", str(row["Corrected_Timestamp"]))
        original_timestamp = row["Original_Timestamp"]
        _add_attribute(event, "string", "bpm:originalTimestamp",
                       "" if pd.isna(original_timestamp) else original_timestamp)
        _add_attribute(event, "string", "bpm:issue", row["Issue"])
        _add_attribute(event, "string", "bpm:correctionMethod", approach)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    try:
        tree.write(tmp, encoding="utf-8", xml_declaration=True)
        # Check we can read the saved output before publishing it.
        check = ET.parse(tmp).getroot()
        if len(check.findall("trace")) != len(traces) or sum(len(t.findall("event")) for t in check.findall("trace")) != len(events):
            raise ValueError("XES round-trip failed.")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def result_file_info(file_id):
    """Resolve only known artifacts, creating requested corrections/XES on demand."""
    if file_id not in FILES:
        raise ValueError("Unknown download file id.")
    filename, content_type = FILES[file_id]
    path = RESULTS / filename
    if file_id.endswith("_xes"):
        _export_xes(file_id.removesuffix("_xes"), path)
    elif file_id.endswith("_csv") and file_id in ("statistical_csv", "ml_csv"):
        _method(file_id.removesuffix("_csv"))
    if not path.is_file():
        raise FileNotFoundError(f"{filename} has not been produced. Run its evaluation first.")
    return {"file_id": file_id, "filename": filename,
            "download_url": f"/api/q5/download/{file_id}",
            "content_type": content_type, "bytes": path.stat().st_size, "path": path}


def prepare_result_file(file_id):
    info = result_file_info(file_id)
    return {key: value for key, value in info.items() if key != "path"}
