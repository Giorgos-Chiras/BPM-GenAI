import json
from pathlib import Path
from functools import lru_cache

import pandas as pd

from statistical_analysis import correct_timestamps
from machine_learning import correct_timestamps_ml


@lru_cache(maxsize=2)
def load_results(approach):
    if approach == "statistical":
        return correct_timestamps()
    if approach == "ml":
        return correct_timestamps_ml()
    raise ValueError("Approach must be 'statistical' or 'ml'.")


def event_details(row):
    original = row["Original_Timestamp"]

    return {
        "case_id": str(row["CaseID"]),
        "activity": str(row["Activity"]),
        "original_timestamp": None if pd.isna(original) else str(original),
        "corrected_timestamp": str(row["Corrected_Timestamp"]),
        "issue": str(row["Issue"]),
    }


def get_original_case_details(case_id):
    path = Path(__file__).resolve().parents[1] / "data/insurance_claims_log.csv"
    data = pd.read_csv(path, dtype={"Timestamp": "string"})
    case = data[data["CaseID"] == case_id]

    if case.empty:
        raise ValueError(f"Unknown case: {case_id}")

    return {
        "case_id": case_id,
        "events": [
            {
                "activity": str(row["Activity"]),
                "recorded_timestamp": None if pd.isna(row["Timestamp"]) else str(row["Timestamp"]),
                "user": str(row["User"]),
                "cost": int(row["Cost"]),
            }
            for _, row in case.iterrows()
        ],
        "note": "These are recorded CSV values, not verified true event times. No correction method was applied.",
    }


def get_error_summary():
    data = load_results("statistical")
    issues = data.loc[data["Issue"] != "", "Issue"].value_counts()

    return {
        "total_events": len(data),
        "affected_events": int(issues.sum()),
        "missing": int(issues.get("missing", 0)),
        "truncated": int(issues.get("truncated", 0)),
        "out_of_order": int(issues.get("out_of_order", 0)),
        "invalid": int(issues.get("invalid", 0)),
    }


def run_correction(approach, case_id=None):
    data = load_results(approach)

    if case_id is not None:
        if case_id not in data["CaseID"].values:
            raise ValueError(f"Unknown case: {case_id}")
        data = data[data["CaseID"] == case_id]

    problems = data[data["Issue"] != ""]

    return {
        "approach": approach,
        "case_id": case_id,
        "corrected_events": len(problems),
        "corrections": [event_details(row) for _, row in problems.iterrows()],
        "note": "These timestamps are estimates, not verified original values.",
    }


def get_case_details(approach, case_id):
    data = load_results(approach)
    case = data[data["CaseID"] == case_id]

    if case.empty:
        raise ValueError(f"Unknown case: {case_id}")

    return {
        "approach": approach,
        "case_id": case_id,
        "events": [event_details(row) for _, row in case.iterrows()],
        "note": "Events appear in the original CSV order.",
    }


def get_correction_explanation(approach, case_id):
    data = load_results(approach)
    case = data[data["CaseID"] == case_id]

    if case.empty:
        raise ValueError(f"Unknown case: {case_id}")

    details = data.attrs["correction_details"]
    explanations = []

    for index, row in case.iterrows():
        if row["Issue"] == "":
            continue

        calculation = details[index]
        previous = calculation["previous_event"]
        following = calculation["next_event"]
        minutes_before = calculation["minutes_before"]
        minutes_after = calculation["minutes_after"]

        if calculation["method"] == "interpolation":
            ratio = minutes_before / (minutes_before + minutes_after)
            explanation = (
                f"Between {previous['timestamp']} and {following['timestamp']}, "
                f"the estimated duration sums are {minutes_before:.2f} and "
                f"{minutes_after:.2f} minutes ({calculation['duration_source']}). "
                f"These values are interpolation weights, placing the event at "
                f"{ratio:.4f} of the observed interval, not the actual elapsed "
                f"times to the corrected timestamp."
            )

        elif calculation["method"] == "forward_extrapolation":
            explanation = f"Add {minutes_before:.2f} estimated minutes to {previous['timestamp']}."

        else:
            explanation = f"Subtract {minutes_after:.2f} estimated minutes from {following['timestamp']}."

        if calculation["truncated_hour_fallback"]:
            explanation += (
                f" The estimate was outside the recorded hour, so the method "
                f"kept that hour and used minute {calculation['fallback_minute']} "
                f"from unaffected claims."
            )

        explanations.append({
            "event": event_details(row),
            "calculation": calculation,
            "explanation": explanation,
        })

    return {
        "approach": approach,
        "case_id": case_id,
        "corrections": explanations,
        "note": "Calculation details come from the executed Python algorithm; timestamps are estimates, not verified originals.",
    }


def get_average_duration(approach, activity=None):
    data = load_results(approach).copy()

    if activity is not None and activity not in data["Activity"].values:
        raise ValueError(f"Unknown activity: {activity}")

    times = pd.to_datetime(data["Corrected_Timestamp"], format="%Y-%m-%dT%H:%M:%S")
    data["duration_minutes"] = times.groupby(data["CaseID"]).diff().dt.total_seconds() / 60

    if activity is not None:
        data = data[data["Activity"] == activity]

    durations = data["duration_minutes"].dropna()

    return {
        "approach": approach,
        "activity": activity,
        "average_minutes": round(float(durations.mean()), 2) if len(durations) else None,
        "sample_count": len(durations),
        "meaning": "Average time since the previous event in the same case, using corrected timestamps.",
    }


def get_method_info(approach):
    if approach not in ["statistical", "ml"]:
        raise ValueError("Approach must be 'statistical' or 'ml'.")

    if approach == "statistical":
        return {
            "approach": approach,
            "method": "Historical median durations",
            "description": "Learn median time gaps between activity pairs from unaffected cases.",
            "correction": "Interpolate between reliable timestamps using median-duration proportions, or extrapolate from one reliable timestamp.",
            "limitation": "A median represents typical behavior, not the unknown true time of a specific event.",
        }

    return {
        "approach": approach,
        "method": "Random Forest Regression",
        "description": "Train a Random Forest on durations from unaffected cases using activity, user, cost, and position features.",
        "correction": "Interpolate or extrapolate using ML-predicted time gaps. Truncated timestamps have a statistical fallback.",
        "limitation": "Duration prediction accuracy does not prove timestamp correction accuracy.",
    }


def get_evaluation_metrics(approach, issue_type="overall"):
    if approach not in ["statistical", "ml"]:
        raise ValueError("Approach must be 'statistical' or 'ml'.")

    path = Path(__file__).resolve().parents[1] / "results/timestamp_evaluation_summary.json"

    if not path.exists():
        raise FileNotFoundError("Run evaluate_corrections.py first to calculate the metrics.")

    report = json.loads(path.read_text(encoding="utf-8"))

    for item in report["metrics"]:
        if item["approach"] == approach and item["issue_type"] == issue_type:
            return {
                "experiment": report["experiment"],
                "evaluated_cases": report["evaluated_cases"],
                "training_cases": report["training_cases_per_approach"],
                **item,
                "note": "Measured on deliberately damaged known timestamps, not the 15 original unknown timestamps or the LLMs.",
            }

    raise ValueError(f"Unknown issue type: {issue_type}")
