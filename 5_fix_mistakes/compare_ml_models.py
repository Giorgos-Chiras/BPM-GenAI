from pathlib import Path
import math

import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import RepeatedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate_corrections import prepare_experiment


ROOT = Path(__file__).resolve().parents[1]
MODELS = ["Median by activity", "Ridge (activities)", "Ridge (all features)", "Random Forest", "Gradient Boosting"]


def estimate_event(case, position, durations, typical_minute, issue):
    indices = list(case.index)
    before = indices[position - 1] if position > 0 else None
    after = indices[position + 1] if position < len(indices) - 1 else None
    index = indices[position]

    if before is not None and after is not None:
        start = pd.Timestamp(case.at[before, "parsed"])
        end = pd.Timestamp(case.at[after, "parsed"])
        minutes_before = float(durations.at[index])
        minutes_after = float(durations.at[after])
        estimate = start + (end - start) * (minutes_before / (minutes_before + minutes_after))
    elif before is not None:
        start = pd.Timestamp(case.at[before, "parsed"])
        estimate = start + pd.Timedelta(minutes=float(durations.at[index]))
    else:
        end = pd.Timestamp(case.at[after, "parsed"])
        estimate = end - pd.Timedelta(minutes=float(durations.at[after]))

    if issue == "truncated":
        hour = pd.Timestamp(case.at[index, "Timestamp"] + ":00:00")
        if not hour <= estimate < hour + pd.Timedelta(hours=1):
            estimate = hour + pd.Timedelta(minutes=typical_minute[case.at[index, "Activity"]])

    return estimate.round("s")


def compare_models():
    experiment, hidden, _ = prepare_experiment()
    excluded = {item["case_id"] for item in hidden}
    data = experiment.loc[~experiment["CaseID"].isin(excluded)].copy()
    case_ids = list(data["CaseID"].unique())

    data["previous_activity"] = data.groupby("CaseID")["Activity"].shift()
    data["previous_user"] = data.groupby("CaseID")["User"].shift()
    data["previous_cost"] = data.groupby("CaseID")["Cost"].shift().fillna(0)
    data["position"] = data.groupby("CaseID").cumcount()

    activity_features = pd.get_dummies(data[["Activity", "previous_activity"]], dtype=int)
    all_features = pd.get_dummies(data[["Activity", "previous_activity", "User", "previous_user"]], dtype=int)
    all_features["Cost"] = data["Cost"]
    all_features["previous_cost"] = data["previous_cost"]
    all_features["position"] = data["position"]

    records = []
    folds = RepeatedKFold(n_splits=5, n_repeats=5, random_state=42)

    for fold_number, (train_positions, test_positions) in enumerate(folds.split(case_ids), start=1):
        train_cases = [case_ids[i] for i in train_positions]
        test_cases = [case_ids[i] for i in test_positions]
        train = data[data["CaseID"].isin(train_cases)].copy()
        test = data[data["CaseID"].isin(test_cases)].copy()

        train["parsed"] = pd.to_datetime(train["Timestamp"], format="%Y-%m-%dT%H:%M:%S")
        train["duration"] = train.groupby("CaseID")["parsed"].diff().dt.total_seconds() / 60
        examples = train[train["position"] > 0]

        typical_minute = train.groupby("Activity")["parsed"].apply(lambda times: int(times.dt.minute.median())).to_dict()
        pair_medians = examples.groupby(["previous_activity", "Activity"])["duration"].median().to_dict()
        global_median = float(examples["duration"].median())
        test_steps = test.index[test["position"] > 0]

        models = {
            "Ridge (activities)": (make_pipeline(StandardScaler(), Ridge(alpha=10)), activity_features),
            "Ridge (all features)": (make_pipeline(StandardScaler(), Ridge(alpha=10)), all_features),
            "Random Forest": (RandomForestRegressor(n_estimators=100, min_samples_leaf=3, random_state=42), all_features),
            "Gradient Boosting": (GradientBoostingRegressor(n_estimators=100, max_depth=2, learning_rate=0.05, random_state=42), all_features),
        }

        predictions = {}
        pair_predictions = []
        for index in test_steps:
            key = (test.at[index, "previous_activity"], test.at[index, "Activity"])
            pair_predictions.append(pair_medians.get(key, global_median))
        predictions["Median by activity"] = pd.Series(pair_predictions, index=test_steps).clip(lower=1)

        for name, (model, features) in models.items():
            model.fit(features.loc[examples.index], examples["duration"])
            values = model.predict(features.loc[test_steps])
            predictions[name] = pd.Series(values, index=test_steps).clip(lower=1)

        # Hide one known timestamp in each testing case after training.
        for number, case_id in enumerate(test_cases):
            case = test[test["CaseID"] == case_id].copy()
            indices = list(case.index)
            issue = ["missing", "truncated", "out_of_order"][number % 3]

            if issue == "out_of_order":
                position = 2 + (number // 3) % 2
            else:
                position = [0, 2, len(indices) - 1][(number // 3) % 3]

            index = indices[position]
            true_time = pd.Timestamp(case.at[index, "Timestamp"])

            if issue == "missing":
                case.at[index, "Timestamp"] = pd.NA
            elif issue == "truncated":
                case.at[index, "Timestamp"] = str(case.at[index, "Timestamp"])[:13]
            else:
                previous_time = pd.Timestamp(case.at[indices[position - 1], "Timestamp"])
                case.at[index, "Timestamp"] = (previous_time - pd.Timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%S")

            case["parsed"] = pd.to_datetime(case["Timestamp"], format="%Y-%m-%dT%H:%M:%S", errors="coerce")

            for name, durations in predictions.items():
                estimate = estimate_event(case, position, durations, typical_minute, issue)
                error = (estimate - true_time).total_seconds() / 60
                records.append({"fold": fold_number, "case_id": case_id, "issue": issue, "model": name, "error_minutes": error})

    details = pd.DataFrame(records)
    summary = []
    for name in MODELS:
        errors = details.loc[details["model"] == name, "error_minutes"]
        mae = errors.abs().mean()
        mse = (errors ** 2).mean()
        summary.append({"model": name, "cases": len(errors), "mae_minutes": round(mae, 3), "rmse_minutes": round(math.sqrt(mse), 3)})

    results = pd.DataFrame(summary).sort_values("mae_minutes").reset_index(drop=True)
    output = ROOT / "results"
    output.mkdir(parents=True, exist_ok=True)
    results.to_csv(output / "ml_model_comparison.csv", index=False)
    details.to_csv(output / "ml_model_comparison_details.csv", index=False)

    print("Model selection: repeated 5-fold cross-validation (5 repeats) on", len(case_ids), "cases")
    print("The separate 30-case evaluation set is not used to train or select models.")
    print(results.to_string(index=False))
    print("Saved:", output / "ml_model_comparison.csv")
    return results


if __name__ == "__main__":
    compare_models()
