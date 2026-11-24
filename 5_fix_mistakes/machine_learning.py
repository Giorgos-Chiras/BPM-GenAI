from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from statistical_analysis import correct_timestamps


def correct_timestamps_ml():
    root = Path(__file__).resolve().parents[1]

    # Reuse error detection, but not the statistical correction estimates.
    data = correct_timestamps().drop(columns=["Corrected_Timestamp"])
    data["parsed"] = pd.to_datetime(data["Original_Timestamp"], format="%Y-%m-%dT%H:%M:%S", errors="coerce")
    data["previous_activity"] = data.groupby("CaseID")["Activity"].shift()
    data["previous_user"] = data.groupby("CaseID")["User"].shift()
    data["previous_cost"] = data.groupby("CaseID")["Cost"].shift().fillna(0)
    data["position"] = data.groupby("CaseID").cumcount()
    data["duration_minutes"] = data.groupby("CaseID")["parsed"].diff().dt.total_seconds() / 60

    # Convert activity and user names to numbers for the model.
    features = pd.get_dummies(data[["Activity", "previous_activity", "User", "previous_user"]], dtype=int)
    features["Cost"] = data["Cost"]
    features["previous_cost"] = data["previous_cost"]
    features["position"] = data["position"]

    clean_cases = data.groupby("CaseID")["Issue"].transform(lambda issues: (issues == "").all())
    examples = data.loc[clean_cases & (data["position"] > 0)].copy()

    # Evaluate duration predictions on claims not seen during training.
    train_cases, test_cases = train_test_split(examples["CaseID"].unique(), test_size=0.2, random_state=42)
    train = examples[examples["CaseID"].isin(train_cases)]
    test = examples[examples["CaseID"].isin(test_cases)]

    model = RandomForestRegressor(n_estimators=120, max_depth=4, min_samples_leaf=5, max_features=1.0, random_state=42)
    model.fit(features.loc[train.index], train["duration_minutes"])
    predictions = model.predict(features.loc[test.index])

    ml_error = mean_absolute_error(test["duration_minutes"], predictions)
    median = train["duration_minutes"].median()
    baseline = [median] * len(test)
    baseline_error = mean_absolute_error(test["duration_minutes"], baseline)

    print("Held-out ML MAE (minutes):", round(ml_error, 2))
    print("Held-out median baseline MAE:", round(baseline_error, 2))

    # Retrain on all unaffected claims to estimate the problematic events.
    model.fit(features.loc[examples.index], examples["duration_minutes"])
    steps = data.index[data["position"] > 0]
    predicted_durations = pd.Series(model.predict(features.loc[steps]), index=steps)
    predicted_durations = predicted_durations.clip(lower=1)

    typical_minute = data.loc[clean_cases].groupby("Activity")["parsed"].apply(lambda times: int(times.dt.minute.median())).to_dict()
    data["Corrected_Timestamp"] = data["parsed"]
    explanations = {}

    for _, group in data.groupby("CaseID", sort=False):
        indices = list(group.index)

        for position, index in enumerate(indices):
            if data.at[index, "Issue"] == "":
                continue

            before = None
            after = None

            for i in range(position - 1, -1, -1):
                if data.at[indices[i], "Issue"] == "":
                    before = i
                    break

            for i in range(position + 1, len(indices)):
                if data.at[indices[i], "Issue"] == "":
                    after = i
                    break

            minutes_before = 0.0
            minutes_after = 0.0
            steps_before = []
            steps_after = []

            if before is not None:
                for i in range(before + 1, position + 1):
                    step_index = indices[i]
                    first_activity = str(data.at[indices[i - 1], "Activity"])
                    second_activity = str(data.at[step_index, "Activity"])
                    minutes = float(predicted_durations.at[step_index])
                    minutes_before += minutes
                    steps_before.append({"from": first_activity, "to": second_activity, "minutes": minutes})

            if after is not None:
                for i in range(position + 1, after + 1):
                    step_index = indices[i]
                    first_activity = str(data.at[indices[i - 1], "Activity"])
                    second_activity = str(data.at[step_index, "Activity"])
                    minutes = float(predicted_durations.at[step_index])
                    minutes_after += minutes
                    steps_after.append({"from": first_activity, "to": second_activity, "minutes": minutes})

            before_event = None
            after_event = None

            if before is not None:
                before_index = indices[before]
                before_time = pd.Timestamp(data.at[before_index, "parsed"])
                before_event = {"activity": str(data.at[before_index, "Activity"]), "timestamp": before_time.isoformat()}

            if after is not None:
                after_index = indices[after]
                after_time = pd.Timestamp(data.at[after_index, "parsed"])
                after_event = {"activity": str(data.at[after_index, "Activity"]), "timestamp": after_time.isoformat()}

            if before is not None and after is not None:
                method = "interpolation"
                estimate = before_time + (after_time - before_time) * (minutes_before / (minutes_before + minutes_after))

            elif before is not None:
                method = "forward_extrapolation"
                estimate = before_time + pd.Timedelta(minutes=minutes_before)

            elif after is not None:
                method = "backward_extrapolation"
                estimate = after_time - pd.Timedelta(minutes=minutes_after)

            else:
                raise ValueError(f"Cannot estimate timestamp for {data.at[index, 'CaseID']}")

            raw_estimate = estimate.isoformat()
            hour_fallback = False
            fallback_minute = None

            if data.at[index, "Issue"] == "truncated":
                hour_start = pd.Timestamp(data.at[index, "Original_Timestamp"] + ":00:00")

                if not hour_start <= estimate < hour_start + pd.Timedelta(hours=1):
                    fallback_minute = typical_minute[data.at[index, "Activity"]]
                    estimate = hour_start + pd.Timedelta(minutes=fallback_minute)
                    hour_fallback = True

            estimate = estimate.round("s")
            data.at[index, "Corrected_Timestamp"] = estimate

            explanations[index] = {
                "method": method,
                "previous_event": before_event,
                "next_event": after_event,
                "steps_before": steps_before,
                "steps_after": steps_after,
                "minutes_before": minutes_before,
                "minutes_after": minutes_after,
                "raw_estimate": raw_estimate,
                "truncated_hour_fallback": hour_fallback,
                "fallback_minute": fallback_minute,
                "corrected_timestamp": estimate.isoformat(),
                "duration_source": "Random Forest predicted minutes (minimum 1 minute)",
            }

    output = root / "results/timestamp_corrections_ml.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    data["Corrected_Timestamp"] = data["Corrected_Timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    data.drop(columns=["parsed", "previous_activity", "previous_user", "previous_cost", "position", "duration_minutes"]).to_csv(output, index=False)
    data.attrs["correction_details"] = explanations

    print("Events:", len(data))
    print("Corrected events:", (data["Issue"] != "").sum())
    print("Saved:", output)

    return data


if __name__ == "__main__":
    correct_timestamps_ml()
