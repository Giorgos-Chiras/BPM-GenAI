import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
Q5 = ROOT / "5_fix_mistakes"
OUTPUT = ROOT / "results" / "evaluate_data"


ISSUES = ("missing", "truncated", "out_of_order")
METHODS = {
    "statistical": "statistical_analysis.py",
    "ml": "machine_learning.py",
}


def prepare_controlled_dataset(case_count=40, seed=42):
    source = pd.read_csv(ROOT / "data" / "insurance_claims_log.csv",
                         dtype={"Timestamp": "string"})
    original = source.copy()
    clean_cases = []

    for case_id, group in source.groupby("CaseID", sort=False):
        times = pd.to_datetime(group["Timestamp"], format="%Y-%m-%dT%H:%M:%S",
                               errors="coerce")
        if times.notna().all() and times.is_monotonic_increasing:
            clean_cases.append(case_id)

    if case_count > len(clean_cases):
        raise ValueError(
            f"Requested {case_count} damaged cases, but only "
            f"{len(clean_cases)} clean cases are available."
        )

    rng = random.Random(seed)
    selected = rng.sample(clean_cases, case_count)
    issue_cycle = (
        ["missing"] * (case_count // 3)
        + ["truncated"] * (case_count // 3)
        + ["out_of_order"] * (case_count - 2 * (case_count // 3))
    )
    rng.shuffle(issue_cycle)
    damaged = []

    data = source[source["CaseID"].isin(clean_cases)].copy().reset_index(drop=True)
    data["OriginalTimestamp"] = data["Timestamp"]
    data["EventID"] = range(len(data))

    for number, case_id in enumerate(selected):
        issue = issue_cycle[number]
        indices = list(data.index[data["CaseID"] == case_id])

        if issue == "out_of_order":
            position = rng.choice([2, 3])
            position = min(position, len(indices) - 2)
        else:
            position = rng.choice([0, len(indices) // 2, len(indices) - 1])

        index = indices[position]
        true_timestamp = str(data.at[index, "Timestamp"])

        if issue == "missing":
            damaged_timestamp = None
            data.at[index, "Timestamp"] = pd.NA
        elif issue == "truncated":
            damaged_timestamp = true_timestamp[:13]
            data.at[index, "Timestamp"] = damaged_timestamp
        else:
            previous = pd.Timestamp(data.at[indices[position - 1], "Timestamp"])
            damaged_timestamp = (previous - pd.Timedelta(minutes=5)).strftime(
                "%Y-%m-%dT%H:%M:%S"
            )
            data.at[index, "Timestamp"] = damaged_timestamp

        damaged.append({
            "event_id": int(index),
            "case_id": case_id,
            "activity": str(data.at[index, "Activity"]),
            "issue_type": issue,
            "true_timestamp": true_timestamp,
            "damaged_timestamp": damaged_timestamp,
        })

    return original, data, damaged


def run_method(method, workspace):
    script = METHODS[method]
    started = time.perf_counter()
    result = subprocess.run(
        [sys.executable, script],
        cwd=workspace / "5_fix_mistakes",
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"{method} implementation failed:\n{result.stderr}"
        )
    elapsed_seconds = time.perf_counter() - started

    filename = (
        "timestamp_corrections_statistical.csv"
        if method == "statistical"
        else "timestamp_corrections_ml.csv"
    )
    corrected = pd.read_csv(workspace / "results" / filename,
                            dtype={"Timestamp": "string"})
    return corrected, elapsed_seconds


def calculate_metrics(errors):
    mae = sum(abs(value) for value in errors) / len(errors)
    mse = sum(value * value for value in errors) / len(errors)
    return {
        "count": len(errors),
        "mae_minutes": round(mae, 4),
        "mse_minutes_squared": round(mse, 4),
        "rmse_minutes": round(math.sqrt(mse), 4),
    }


def run_controlled_experiment(case_count=40, seed=42):
    original, damaged_data, damaged = prepare_controlled_dataset(
        case_count=case_count,
        seed=seed,
    )
    expected_ids = {item["event_id"] for item in damaged}
    method_metrics = []
    method_details = []
    method_runtime = {}

    with tempfile.TemporaryDirectory() as directory:
        workspace = Path(directory)
        (workspace / "data").mkdir()
        (workspace / "5_fix_mistakes").mkdir()
        damaged_data[
            ["CaseID", "Activity", "Timestamp", "User", "Cost", "EventID"]
        ].to_csv(workspace / "data" / "insurance_claims_log.csv", index=False)

        for filename in METHODS.values():
            shutil.copyfile(Q5 / filename, workspace / "5_fix_mistakes" / filename)

        for method in METHODS:
            corrected, elapsed_seconds = run_method(method, workspace)
            method_runtime[method] = round(elapsed_seconds, 6)
            corrected["EventID"] = corrected["EventID"] if "EventID" in corrected else range(len(corrected))
            corrected = corrected.set_index("EventID")
            flagged = set(corrected.index[corrected["Issue"].fillna("") != ""])

            tp = len(flagged & expected_ids)
            fp = len(flagged - expected_ids)
            fn = len(expected_ids - flagged)
            tn = len(damaged_data) - tp - fp - fn
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

            all_errors = []
            for item in damaged:
                row = corrected.loc[item["event_id"]]
                true = pd.Timestamp(item["true_timestamp"])
                estimated = pd.Timestamp(row["Corrected_Timestamp"])
                error = (estimated - true).total_seconds() / 60
                all_errors.append(error)
                method_details.append({
                    "approach": method,
                    **item,
                    "estimated_timestamp": estimated.isoformat(),
                    "error_minutes": round(error, 4),
                    "absolute_error_minutes": round(abs(error), 4),
                })

            method_metrics.append({
                "approach": method,
                "issue_type": "overall",
                **calculate_metrics(all_errors),
                "detection_accuracy": round((tp + tn) / len(damaged_data), 4),
                "detection_precision": round(precision, 4),
                "detection_recall": round(recall, 4),
                "detection_f1": round(f1, 4),
            })

            for issue in ISSUES:
                issue_errors = [
                    (pd.Timestamp(row["estimated_timestamp"]) -
                     pd.Timestamp(row["true_timestamp"])).total_seconds() / 60
                    for row in method_details
                    if row["approach"] == method and row["issue_type"] == issue
                ]
                method_metrics.append({
                    "approach": method,
                    "issue_type": issue,
                    **calculate_metrics(issue_errors),
                })

    report = {
        "experiment": "Independent controlled timestamp reconstruction",
        "source": "Original insurance_claims_log.csv",
        "seed": seed,
        "damaged_case_count": case_count,
        "damaged_event_count": len(damaged),
        "damaged_cases": damaged,
        "methods": ["statistical", "ml"],
        "method_runtime_seconds": method_runtime,
        "metrics": method_metrics,
        "limitations": [
            "The source log is synthetic.",
            "Damaged timestamps were generated from known original timestamps.",
            "The 15 pre-existing damaged timestamps are not used as ground truth.",
        ],
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "controlled_experiment.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    pd.DataFrame(method_details).to_csv(
        OUTPUT / "controlled_experiment_details.csv", index=False
    )
    pd.DataFrame(method_metrics).to_csv(
        OUTPUT / "controlled_experiment_summary.csv", index=False
    )
    pd.DataFrame([
        {
            "approach": method,
            "execution_seconds": elapsed,
            "tokens": "N/A",
            "estimated_cost_usd": 0.0,
        }
        for method, elapsed in method_runtime.items()
    ]).to_csv(OUTPUT / "method_runtime.csv", index=False)
    return report


if __name__ == "__main__":
    print(json.dumps(run_controlled_experiment(), indent=2))
