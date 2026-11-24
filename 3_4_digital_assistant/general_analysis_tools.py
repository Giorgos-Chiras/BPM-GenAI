"""Bounded, read-only calculations over the original claims CSV.

These tools never repair timestamps or write to the dataset. They are deliberately
separate from the Q5 correction toolkit.
"""

import csv
import re
from collections import Counter, defaultdict
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

CSV_FIELDS = {"CaseID", "Activity", "Timestamp", "User", "Cost"}
TIMESTAMP_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\Z")

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_case_trace",
            "description": (
                "Retrieve a specific insurance-claim trace in original CSV activity order for "
                "Q4 narration and process enhancement. Includes timestamps, users, costs, "
                "observed inter-event gaps and cautious possible-delay comparisons. "
                "Never infer the cause of a delay."
            ),
            "parameters": {
                "type": "object",
                "properties": {"case_id": {"type": "string", "description": "Example: Case_5"}},
                "required": ["case_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_claims_by_user_and_cost",
            "description": (
                "Find claims that include at least one event assigned to the specified user, "
                "with total claim Cost strictly above min_total_cost. Returns all "
                "matching cases in this 100-case dataset. Currency is unspecified."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "user": {"type": "string", "description": "Example: User_A"},
                    "min_total_cost": {"type": "number", "minimum": 0},
                },
                "required": ["user"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_user_event_counts",
            "description": "Count events per employee/user in the original CSV; returns exact counts and the largest count.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_case_duration_ranking",
            "description": (
                "Rank original cases by elapsed time from their first recorded event row to "
                "their last recorded event row. Does not repair timestamps; excludes cases "
                "whose endpoints cannot be parsed. This is elapsed time, not working time."
            ),
            "parameters": {
                "type": "object",
                "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 20}},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_activity_elapsed_averages",
            "description": (
                "Calculate mean elapsed minutes leading into each activity from consecutive "
                "CSV event rows in each case. Excludes missing, malformed or negative "
                "intervals; results do not prove active work time or bottleneck causes."
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_cost_statistics",
            "description": (
                "Aggregate event-level Cost per case; return average total Cost per case, "
                "highest-Cost cases and dataset totals. Currency is not specified in the CSV."
            ),
            "parameters": {
                "type": "object",
                "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 20}},
                "additionalProperties": False,
            },
        },
    },
]


class AnalysisInputError(ValueError):
    """Invalid tool name/arguments or unusable dataset."""


def _load_rows(csv_path: Path) -> list[dict[str, str]]:
    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or not CSV_FIELDS.issubset(reader.fieldnames):
                raise AnalysisInputError("The claims CSV is missing required columns.")
            rows = list(reader)
    except (OSError, UnicodeError, csv.Error) as error:
        raise AnalysisInputError("The claims CSV could not be read.") from error
    if not rows:
        raise AnalysisInputError("The claims CSV has no event rows.")
    return rows


def _timestamp(value: str) -> datetime | None:
    if not value or not TIMESTAMP_PATTERN.fullmatch(value):
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%S")
    except ValueError:
        return None


def _case_number(case_id: str) -> tuple[int, str]:
    suffix = case_id.removeprefix("Case_")
    return (int(suffix), case_id) if suffix.isdecimal() else (10**10, case_id)


def _cases(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["CaseID"]].append(row)
    return dict(grouped)


def _limit(args: dict) -> int:
    limit = args.get("limit", 3)
    if type(limit) is not int or not 1 <= limit <= 20:
        raise AnalysisInputError("limit must be an integer between 1 and 20.")
    return limit


def _elapsed_label(total_seconds: int) -> str:
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    label = f"{hours} hours {minutes} minutes"
    if seconds:
        label += f" {seconds} seconds"
    return label


def get_user_event_counts(rows: list[dict[str, str]]) -> dict:
    counts = Counter(row["User"] for row in rows)
    ranking = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return {
        "total_events": len(rows),
        "distinct_users": len(ranking),
        "user_event_counts": [{"user": name, "events": count} for name, count in ranking],
        "most_events_user": ranking[0][0],
        "most_events_count": ranking[0][1],
    }


def get_case_duration_ranking(rows: list[dict[str, str]], limit: int = 3) -> dict:
    grouped = _cases(rows)
    ranking = []
    excluded = []
    for case_id, events in grouped.items():
        start = _timestamp(events[0]["Timestamp"])
        finish = _timestamp(events[-1]["Timestamp"])
        if start is None or finish is None or finish < start:
            excluded.append(case_id)
            continue
        seconds = int((finish - start).total_seconds())
        ranking.append({
            "case_id": case_id,
            "first_recorded_timestamp": events[0]["Timestamp"],
            "last_recorded_timestamp": events[-1]["Timestamp"],
            "elapsed_minutes": round(seconds / 60, 4),
            "elapsed_time": _elapsed_label(seconds),
            "_seconds": seconds,
        })
    ranking.sort(key=lambda record: (-record["_seconds"], _case_number(record["case_id"])))
    selected = []
    for entry in ranking[:limit]:
        selected.append({key: value for key, value in entry.items() if key != "_seconds"})
    return {
        "method": "Last event minus first event in original CSV row order; no timestamp correction",
        "ranked_cases": selected,
        "cases_total": len(grouped),
        "cases_with_valid_endpoints": len(ranking),
        "excluded_case_ids": sorted(excluded, key=_case_number),
        "limitations": "Elapsed spans are not necessarily active processing times; intermediate timestamps may also be anomalous.",
    }


def get_activity_elapsed_averages(rows: list[dict[str, str]]) -> dict:
    grouped = _cases(rows)
    durations: dict[str, list[int]] = defaultdict(list)
    excluded_invalid = 0
    excluded_negative = 0
    for events in grouped.values():
        for first, second in zip(events, events[1:]):
            start = _timestamp(first["Timestamp"])
            end = _timestamp(second["Timestamp"])
            if start is None or end is None:
                excluded_invalid += 1
                continue
            seconds = int((end - start).total_seconds())
            if seconds < 0:
                excluded_negative += 1
                continue
            durations[second["Activity"]].append(seconds)
    ranking = sorted(durations.items(), key=lambda item: (-sum(item[1]) / len(item[1]), item[0]))
    averages = [{
        "activity": name,
        "mean_elapsed_minutes": round((sum(samples) / len(samples)) / 60, 2),
        "valid_intervals": len(samples),
    } for name, samples in ranking]
    return {
        "method": "For each case in original CSV row order, average nonnegative time gaps into each destination activity",
        "activity_averages": averages,
        "activity_with_longest_average": ranking[0][0] if ranking else None,
        "excluded_invalid_timestamp_intervals": excluded_invalid,
        "excluded_negative_intervals": excluded_negative,
        "limitations": "These are observed inter-event gaps, not verified activity processing times or proven bottlenecks.",
    }


def get_cost_statistics(rows: list[dict[str, str]], limit: int = 3) -> dict:
    totals = defaultdict(Decimal)
    for row in rows:
        try:
            amount = Decimal(row["Cost"])
        except (InvalidOperation, TypeError, ValueError) as error:
            raise AnalysisInputError("The CSV contains an invalid Cost value.") from error
        if not amount.is_finite():
            raise AnalysisInputError("The CSV contains a non-finite Cost value.")
        totals[row["CaseID"]] += amount
    ranking = sorted(totals.items(), key=lambda item: (-item[1], _case_number(item[0])))
    overall = sum(totals.values(), Decimal(0))
    mean = overall / len(totals)
    return {
        "method": "Sum event-level Cost per CaseID, then average across distinct cases",
        "case_count": len(totals),
        "event_count": len(rows),
        "total_cost_all_cases": str(overall),
        "average_total_cost_per_case": f"{mean:.2f}",
        "highest_cost_cases": [
            {"case_id": case_id, "total_cost": str(amount)} for case_id, amount in ranking[:limit]
        ],
        "currency": None,
        "limitations": "The CSV does not identify a currency or define the accounting meaning of Cost.",
    }



def get_case_trace(rows: list[dict[str, str]], case_id: str) -> dict:
    if not re.fullmatch(r"Case_[0-9]{1,5}", case_id):
        raise AnalysisInputError("case_id must look like Case_5.")
    events = _cases(rows).get(case_id)
    if events is None:
        raise AnalysisInputError(f"Unknown case: {case_id}")

    trace = []
    total_cost = Decimal(0)
    unusual = []
    parsed_times = [_timestamp(event["Timestamp"]) for event in events]
    invalid_positions = {
        index for index, timestamp in enumerate(parsed_times)
        if timestamp is None or (
            index > 0 and parsed_times[index - 1] is not None
            and timestamp < parsed_times[index - 1]
        )
    }
    averages = {
        item["activity"]: item["mean_elapsed_minutes"]
        for item in get_activity_elapsed_averages(rows)["activity_averages"]
    }
    for position, event in enumerate(events, start=1):
        try:
            cost = Decimal(event["Cost"])
        except (InvalidOperation, TypeError, ValueError) as error:
            raise AnalysisInputError("The CSV contains an invalid Cost value.") from error
        if not cost.is_finite():
            raise AnalysisInputError("The CSV contains a non-finite Cost value.")
        total_cost += cost

        gap = None
        status = "first_event"
        if position > 1:
            previous = parsed_times[position - 2]
            current = parsed_times[position - 1]
            if previous is None or current is None:
                status = "unusable_timestamp"
            elif current < previous:
                status = "out_of_order"
            elif position - 2 in invalid_positions:
                status = "adjacent_to_invalid_record"
            else:
                status = "valid"
                gap = round((current - previous).total_seconds() / 60, 2)
                baseline = averages.get(event["Activity"])
                if baseline and gap >= 1.5 * baseline:
                    unusual.append({
                        "from_activity": events[position - 2]["Activity"],
                        "to_activity": event["Activity"],
                        "elapsed_minutes": gap,
                        "dataset_mean_minutes": baseline,
                        "note": "Longer than 1.5 times the valid recorded mean; possible delay, not a proven bottleneck.",
                    })
        trace.append({
            "position": position,
            "activity": event["Activity"],
            "user": event["User"],
            "recorded_timestamp": event["Timestamp"],
            "cost": str(cost),
            "minutes_since_previous": gap,
            "interval_status": status,
        })

    first, last = _timestamp(events[0]["Timestamp"]), _timestamp(events[-1]["Timestamp"])
    return {
        "case_id": case_id,
        "events": trace,
        "event_count": len(events),
        "total_recorded_cost": str(total_cost),
        "currency": None,
        "first_to_last_elapsed_minutes": (
            round((last - first).total_seconds() / 60, 2)
            if first and last and last >= first else None
        ),
        "possible_delays": unusual,
        "has_unusable_intervals": any(
            event["interval_status"] in (
                "unusable_timestamp", "out_of_order", "adjacent_to_invalid_record"
            ) for event in trace
        ),
        "limitations": (
            "Original CSV records only; intervals are elapsed time, not necessarily active work. "
            "Anomalies are not repaired here. Long gaps alone do not prove a bottleneck or its cause. "
            "Cost currency and business meaning are unspecified."
        ),
    }


def get_claims_by_user_and_cost(
    rows: list[dict[str, str]], user: str, min_total_cost: int | float = 0
) -> dict:
    if not re.fullmatch(r"User_[A-Za-z0-9]{1,20}", user):
        raise AnalysisInputError("user must look like User_A.")
    if (type(min_total_cost) not in (int, float) or
            not 0 <= min_total_cost <= 1_000_000_000):
        raise AnalysisInputError("min_total_cost must be a finite nonnegative number.")
    threshold = Decimal(str(min_total_cost))
    matches = []
    for case_id, events in _cases(rows).items():
        if not any(event["User"] == user for event in events):
            continue
        try:
            total = sum((Decimal(event["Cost"]) for event in events), Decimal(0))
        except (InvalidOperation, ValueError, TypeError) as error:
            raise AnalysisInputError("The CSV contains an invalid Cost value.") from error
        if not total.is_finite():
            raise AnalysisInputError("The CSV contains a non-finite Cost value.")
        if total > threshold:
            matches.append({"case_id": case_id, "total_case_cost": str(total)})
    matches.sort(key=lambda item: _case_number(item["case_id"]))
    return {
        "user": user,
        "min_total_cost_exclusive": str(threshold),
        "matching_case_count": len(matches),
        "cases": matches,
        "results_truncated": False,
        "currency": None,
        "criteria": "User appears in at least one event; total Cost summed across ALL events in the case.",
        "limitations": "The source does not specify a currency or prove who personally performed a task.",
    }


def make_visualization(name: str, result: dict, kind: str) -> dict | None:
    if "error" in result or kind not in ("chart", "table"):
        return None

    if kind == "chart":
        if name == "get_user_event_counts":
            points = [{"label": item["user"], "value": item["events"]}
                      for item in result["user_event_counts"]]
            title, unit = "Events by user", "events"
        elif name == "get_activity_elapsed_averages":
            points = [{"label": item["activity"], "value": item["mean_elapsed_minutes"]}
                      for item in result["activity_averages"]]
            title, unit = "Average interval before each activity", "minutes"
        elif name == "get_case_duration_ranking":
            points = [{"label": item["case_id"], "value": item["elapsed_minutes"]}
                      for item in result["ranked_cases"]]
            title, unit = "Case elapsed duration", "minutes"
        elif name == "get_cost_statistics":
            points = [{"label": item["case_id"], "value": float(item["total_cost"])}
                      for item in result["highest_cost_cases"]]
            title, unit = "Highest total case costs", "Cost (currency unspecified)"
        else:
            return None
        return {"kind": "bar", "title": title, "unit": unit, "points": points}

    if name == "get_case_trace":
        return {
            "kind": "table", "title": f"{result['case_id']} recorded trace",
            "headers": ["Activity", "User", "Recorded time", "Cost", "Gap (min)", "Status"],
            "rows": [[event["activity"], event["user"], event["recorded_timestamp"],
                      event["cost"], str(event["minutes_since_previous"])
                      if event["minutes_since_previous"] is not None else "—",
                      event["interval_status"]] for event in result["events"]],
        }
    if name == "get_claims_by_user_and_cost":
        return {
            "kind": "table", "title": f"Claims associated with {result['user']}",
            "headers": ["Case", "Total case Cost"],
            "rows": [[item["case_id"], item["total_case_cost"]] for item in result["cases"]],
        }
    if name == "get_user_event_counts":
        return {"kind": "table", "title": "Events by user", "headers": ["User", "Events"],
                "rows": [[item["user"], str(item["events"])]
                         for item in result["user_event_counts"]]}
    if name == "get_activity_elapsed_averages":
        return {"kind": "table", "title": "Elapsed time into activities",
                "headers": ["Activity", "Average minutes", "Valid intervals"],
                "rows": [[item["activity"], str(item["mean_elapsed_minutes"]),
                          str(item["valid_intervals"])] for item in result["activity_averages"]]}
    if name == "get_case_duration_ranking":
        return {"kind": "table", "title": "Case duration ranking",
                "headers": ["Case", "Elapsed minutes"],
                "rows": [[item["case_id"], str(item["elapsed_minutes"])]
                         for item in result["ranked_cases"]]}
    if name == "get_cost_statistics":
        return {"kind": "table", "title": "Highest total case costs",
                "headers": ["Case", "Total Cost"],
                "rows": [[item["case_id"], item["total_cost"]]
                         for item in result["highest_cost_cases"]]}
    return None

def execute_tool(name: str, arguments_json: str, csv_path: Path) -> dict:
    """Execute only a fixed allowlist of analyses; never accept user file paths."""
    import json

    functions = {
        "get_user_event_counts": (get_user_event_counts, set()),
        "get_case_trace": (get_case_trace, {"case_id"}),
        "get_claims_by_user_and_cost": (get_claims_by_user_and_cost, {"user", "min_total_cost"}),
        "get_case_duration_ranking": (get_case_duration_ranking, {"limit"}),
        "get_activity_elapsed_averages": (get_activity_elapsed_averages, set()),
        "get_cost_statistics": (get_cost_statistics, {"limit"}),
    }
    if name not in functions:
        raise AnalysisInputError("Unsupported analysis tool.")
    if len(arguments_json) > 2048:
        raise AnalysisInputError("Analysis tool arguments are too long.")
    try:
        arguments = json.loads(arguments_json)
    except (json.JSONDecodeError, TypeError) as error:
        raise AnalysisInputError("Analysis tool arguments must be a JSON object.") from error
    if not isinstance(arguments, dict):
        raise AnalysisInputError("Analysis tool arguments must be a JSON object.")
    function, allowed_args = functions[name]
    if set(arguments) - allowed_args:
        raise AnalysisInputError("Unexpected analysis tool argument.")
    if "limit" in arguments:
        arguments["limit"] = _limit(arguments)
    if name == "get_case_trace" and "case_id" not in arguments:
        raise AnalysisInputError("case_id is required.")
    if name == "get_claims_by_user_and_cost" and "user" not in arguments:
        raise AnalysisInputError("user is required.")
    return function(_load_rows(csv_path), **arguments)
