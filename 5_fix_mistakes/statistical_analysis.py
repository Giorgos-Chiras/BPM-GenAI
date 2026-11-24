from pathlib import Path

import pandas as pd


def correct_timestamps():
    root = Path(__file__).resolve().parents[1]
    data = pd.read_csv(root / "data/insurance_claims_log.csv", dtype={"Timestamp": "string"})

    data["Original_Timestamp"] = data["Timestamp"]
    data["Issue"] = ""

    full = data["Timestamp"].fillna("").str.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}")
    hour_only = data["Timestamp"].fillna("").str.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}")
    data["parsed"] = pd.to_datetime(data["Timestamp"].where(full), format="%Y-%m-%dT%H:%M:%S", errors="coerce")

    data.loc[data["Timestamp"].isna(), "Issue"] = "missing"
    data.loc[hour_only, "Issue"] = "truncated"
    data.loc[~full & ~hour_only & data["Timestamp"].notna(), "Issue"] = "invalid"
    data.loc[full & data["parsed"].isna(), "Issue"] = "invalid"

    # Check timestamps in the original CSV event order.
    for _, group in data.groupby("CaseID", sort=False):
        previous = None
        for index in group.index:
            if data.at[index, "Issue"]:
                continue

            timestamp = pd.Timestamp(data.at[index, "parsed"])
            if previous is not None and timestamp < previous:
                data.at[index, "Issue"] = "out_of_order"
            else:
                previous = timestamp

    # Calculate median activity durations from unaffected cases.
    clean_cases = data.groupby("CaseID")["Issue"].transform(lambda issues: (issues == "").all())
    clean = data.loc[clean_cases].copy()
    clean["previous_activity"] = clean.groupby("CaseID")["Activity"].shift()
    clean["duration_minutes"] = clean.groupby("CaseID")["parsed"].diff().dt.total_seconds() / 60

    durations = clean.groupby(["previous_activity", "Activity"])["duration_minutes"].median().to_dict()
    default_duration = clean["duration_minutes"].median()
    typical_minute = clean.groupby("Activity")["parsed"].apply(lambda times: int(times.dt.minute.median())).to_dict()

    def duration(first_activity, second_activity):
        return durations.get((first_activity, second_activity), default_duration)

    data["Corrected_Timestamp"] = data["parsed"]
    explanations = {}

    for _, group in data.groupby("CaseID", sort=False):
        indices = list(group.index)

        for position, index in enumerate(indices):
            if not data.at[index, "Issue"]:
                continue

            # Locate reliable timestamps around the problematic event.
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
                for i in range(before, position):
                    first_activity = str(data.at[indices[i], "Activity"])
                    second_activity = str(data.at[indices[i + 1], "Activity"])
                    minutes = float(duration(first_activity, second_activity))
                    minutes_before += minutes
                    steps_before.append({"from": first_activity, "to": second_activity, "minutes": minutes, "global_fallback": (first_activity, second_activity) not in durations})

            if after is not None:
                for i in range(position, after):
                    first_activity = str(data.at[indices[i], "Activity"])
                    second_activity = str(data.at[indices[i + 1], "Activity"])
                    minutes = float(duration(first_activity, second_activity))
                    minutes_after += minutes
                    steps_after.append({"from": first_activity, "to": second_activity, "minutes": minutes, "global_fallback": (first_activity, second_activity) not in durations})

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
                hour_start = pd.Timestamp(data.at[index, "Timestamp"] + ":00:00")

                if not hour_start <= estimate < hour_start + pd.Timedelta(hours=1):
                    fallback_minute = typical_minute[data.at[index, "Activity"]]
                    estimate = hour_start + pd.Timedelta(minutes=fallback_minute)
                    hour_fallback = True

            estimate = estimate.round("s")
            data.at[index, "Corrected_Timestamp"] = estimate

            # Store the numbers used by the algorithm for the LLM explanation.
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
                "duration_source": "historical median minutes from unaffected claims",
            }

    output = root / "results/timestamp_corrections_statistical.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    data["Corrected_Timestamp"] = data["Corrected_Timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    data.drop(columns=["parsed"]).to_csv(output, index=False)
    data.attrs["correction_details"] = explanations

    print("Events:", len(data))
    print("Detected issues:")
    print(data.loc[data["Issue"] != "", "Issue"].value_counts().to_string())
    print("Saved:", output)

    return data


if __name__ == "__main__":
    correct_timestamps()
