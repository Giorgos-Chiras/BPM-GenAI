import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
METHODS = {"statistical": "statistical_analysis.py", "ml": "machine_learning.py"}
ISSUE_TYPES = ["missing", "truncated", "out_of_order"]


def calculate_metrics(errors):
    count = len(errors)
    mae = sum(abs(error) for error in errors) / count
    mse = sum(error ** 2 for error in errors) / count

    return {
        "count": count,
        "mae_minutes": round(mae, 4),
        "mse_minutes_squared": round(mse, 4),
        "rmse_minutes": round(math.sqrt(mse), 4),
    }


def prepare_experiment():
    original = pd.read_csv(ROOT / "data/insurance_claims_log.csv", dtype={"Timestamp": "string"})
    clean_cases = []

    # Only events with known, chronologically consistent timestamps.
    for case_id, group in original.groupby("CaseID", sort=False):
        times = pd.to_datetime(group["Timestamp"], format="%Y-%m-%dT%H:%M:%S", errors="coerce")
        if times.notna().all() and times.is_monotonic_increasing:
            clean_cases.append(case_id)

    if len(clean_cases) < 31:
        raise ValueError("At least 31 unaffected cases are needed for evaluation.")

    data = original[original["CaseID"].isin(clean_cases)].copy().reset_index(drop=True)
    data["EventID"] = range(len(data))
    selected_cases = random.Random(42).sample(clean_cases, 30)
    hidden = []

    # Corrupt exactly one timestamp per selected case, leaving other cases for training.
    for number, case_id in enumerate(selected_cases):
        issue = ISSUE_TYPES[number % 3]
        indices = list(data.index[data["CaseID"] == case_id])

        if issue == "out_of_order":
            position = 2 + (number // 3) % 2
        else:
            position = [0, 2, len(indices) - 1][(number // 3) % 3]

        index = indices[position]
        original_time = str(data.at[index, "Timestamp"])

        if issue == "missing":
            data.at[index, "Timestamp"] = pd.NA
        elif issue == "truncated":
            data.at[index, "Timestamp"] = original_time[:13]
        else:
            previous_time = pd.Timestamp(data.at[indices[position - 1], "Timestamp"])
            data.at[index, "Timestamp"] = (previous_time - pd.Timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%S")

        hidden.append({
            "event_id": int(index),
            "case_id": case_id,
            "activity": str(data.at[index, "Activity"]),
            "issue_type": issue,
            "true_timestamp": original_time,
            "damaged_timestamp": None if pd.isna(data.at[index, "Timestamp"]) else str(data.at[index, "Timestamp"]),
        })

    return data, hidden, len(clean_cases)


def run_method(method, workspace):
    script = METHODS[method]
    result = subprocess.run([sys.executable, script], cwd=workspace / "5_fix_mistakes", capture_output=True, text=True)

    if result.returncode != 0:
        raise RuntimeError(f"{method} correction failed:\n{result.stderr}")

    filename = "timestamp_corrections_statistical.csv" if method == "statistical" else "timestamp_corrections_ml.csv"
    return pd.read_csv(workspace / "results" / filename, dtype={"Timestamp": "string"})


def evaluate_corrections():
    data, hidden, clean_case_count = prepare_experiment()
    expected_ids = {item["event_id"] for item in hidden}
    details = []
    summary = []

    # The temporary workspace prevents any modification of the real dataset or results.
    with tempfile.TemporaryDirectory() as directory:
        workspace = Path(directory)
        (workspace / "data").mkdir()
        (workspace / "5_fix_mistakes").mkdir()
        data.to_csv(workspace / "data/insurance_claims_log.csv", index=False)

        for filename in METHODS.values():
            shutil.copyfile(ROOT / "5_fix_mistakes" / filename, workspace / "5_fix_mistakes" / filename)

        for method in METHODS:
            corrected = run_method(method, workspace)
            corrected = corrected.set_index("EventID")
            flagged_ids = set(corrected.index[corrected["Issue"].fillna("") != ""])
            true_positive = len(flagged_ids & expected_ids)
            false_positive = len(flagged_ids - expected_ids)
            false_negative = len(expected_ids - flagged_ids)
            true_negative = len(data) - true_positive - false_positive - false_negative

            if true_positive != len(hidden) or false_positive != 0:
                raise ValueError(f"{method} did not detect exactly the injected errors.")

            errors_by_type = {issue: [] for issue in ISSUE_TYPES}

            for item in hidden:
                row = corrected.loc[item["event_id"]]
                actual = pd.Timestamp(item["true_timestamp"])
                predicted = pd.Timestamp(row["Corrected_Timestamp"])
                error = (predicted - actual).total_seconds() / 60
                errors_by_type[item["issue_type"]].append(error)
                details.append({
                    "approach": method,
                    **item,
                    "estimated_timestamp": predicted.isoformat(),
                    "error_minutes": round(error, 4),
                    "absolute_error_minutes": round(abs(error), 4),
                })

            all_errors = []
            for issue in ISSUE_TYPES:
                all_errors.extend(errors_by_type[issue])

            total = true_positive + false_positive + false_negative + true_negative
            precision = true_positive / (true_positive + false_positive)
            recall = true_positive / (true_positive + false_negative)

            summary.append({
                "approach": method,
                "issue_type": "overall",
                **calculate_metrics(all_errors),
                "detection_accuracy": round((true_positive + true_negative) / total, 4),
                "detection_precision": round(precision, 4),
                "detection_recall": round(recall, 4),
                "detection_f1": round(2 * precision * recall / (precision + recall), 4),
            })

            for issue in ISSUE_TYPES:
                summary.append({"approach": method, "issue_type": issue, **calculate_metrics(errors_by_type[issue])})

    output = ROOT / "results"
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(details).to_csv(output / "timestamp_evaluation_details.csv", index=False)
    pd.DataFrame(summary).to_csv(output / "timestamp_evaluation_summary.csv", index=False)

    report = {
        "experiment": "Controlled timestamp masking on originally unaffected insurance claims",
        "seed": 42,
        "originally_unaffected_cases": clean_case_count,
        "evaluated_cases": len(hidden),
        "evaluation_events": len(data),
        "training_cases_per_approach": clean_case_count - len(hidden),
        "notes": [
            "Both approaches use the same damaged dataset and the same 30 held-out cases.",
            "Each evaluated case has one injected error and is excluded from training by the correction scripts.",
            "Timestamp errors are measured against the original known timestamps, not against the 15 real damaged values.",
            "MSE is measured in squared minutes; these metrics do not evaluate the LLMs.",
        ],
        "metrics": summary,
    }

    (output / "timestamp_evaluation_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Evaluated cases: {len(hidden)} | Training cases: {clean_case_count - len(hidden)}")
    for entry in summary:
        if entry["issue_type"] == "overall":
            print(f"{entry['approach']}: MAE={entry['mae_minutes']:.2f} min, MSE={entry['mse_minutes_squared']:.2f} min^2, RMSE={entry['rmse_minutes']:.2f} min")
    print("Saved:", output / "timestamp_evaluation_summary.csv")
    print("Saved:", output / "timestamp_evaluation_details.csv")
    print("Saved:", output / "timestamp_evaluation_summary.json")

    return report


if __name__ == "__main__":
    evaluate_corrections()
