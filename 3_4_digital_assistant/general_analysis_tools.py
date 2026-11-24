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


def execute_tool(name: str, arguments_json: str, csv_path: Path) -> dict:
    """Execute only a fixed allowlist of analyses; never accept user file paths."""
    import json

    functions = {
        "get_user_event_counts": (get_user_event_counts, set()),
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
    return function(_load_rows(csv_path), **arguments)
