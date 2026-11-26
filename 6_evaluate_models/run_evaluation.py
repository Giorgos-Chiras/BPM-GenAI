import argparse
import csv
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
Q5 = ROOT / "5_fix_mistakes"
sys.path.insert(0, str(Q5))
sys.path.insert(0, str(ROOT))

from controlled_experiment import run_controlled_experiment
from llm_assistant import ask
from q5_tools import execute_tool


SPECS = ROOT / "6_evaluate_models" / "benchmark_cases.json"
RESULTS = ROOT / "results" / "evaluate_data"

SMOKE_IDS = {"A01", "A02", "A04", "A06", "A10", "A12"}


def fill(value, approach):
    if not isinstance(value, str):
        return value
    method_label = (
        "Statistical Analysis"
        if approach == "statistical"
        else "Random Forest Machine Learning"
    )
    return (
        value.replace("{approach_label}", method_label)
        .replace("{approach}", approach)
    )


def select_scenarios(tests, selection):
    for test in tests:
        if selection not in ("smoke", "full", test["id"]):
            continue
        if selection == "smoke" and test["id"] not in SMOKE_IDS:
            continue
        for approach in test["approaches"]:
            yield test, approach


def expected_calls(turn, approach):
    return [
        {
            "name": call["function"],
            "arguments": {
                key: fill(value, approach)
                for key, value in call["arguments"].items()
            },
        }
        for call in turn["expected_calls"]
    ]


def normalized_calls(calls):
    normalized = []
    for call in calls:
        arguments = dict(call["arguments"]) if isinstance(call["arguments"], dict) else call["arguments"]
        if isinstance(arguments, dict):
            if arguments.get("issue_type") == "overall":
                arguments.pop("issue_type")
        normalized.append(json.dumps({
            "name": call["name"],
            "arguments": arguments,
        }, sort_keys=True))
    return sorted(normalized)


def normalized_text(value):
    return re.sub(r"\s+", " ", str(value).lower()).strip()


def execute_expected_turn(turn, approach):
    """Get authoritative Python tool data for automatic factual checks."""
    outputs = []
    for call in expected_calls(turn, approach):
        result = execute_tool(call["name"], call["arguments"])
        outputs.append({
            "name": call["name"],
            "arguments": call["arguments"],
            "output": result,
        })
    return outputs


def required_content_present(reply, turn):
    text = normalized_text(reply)
    for required in turn.get("must_contain", []):
        required = normalized_text(required)
        if not required:
            continue
        if "must equal backend response" in required:
            continue
        if "match actual backend" in required or "match tool output" in required:
            continue
        if "describe fallback" in required:
            continue
        if "tool details" in required or "still same approach" in required:
            continue
        if "actual neighbor" in required:
            continue
        if "tool result" in required:
            continue
        if required not in text:
            return False
    return True


def forbidden_hallucination_claim(reply):
    text = normalized_text(reply)
    if re.search(r"\b(?:true|original)\b.{0,30}\b(?:unknown|not known|cannot be proved|cannot prove)\b", text):
        return False
    if re.search(r"\b(?:unknown|not known|cannot be proved|cannot prove)\b.{0,30}\b(?:true|original)\b", text):
        return False
    patterns = (
        r"(?<!not )\bexact true (?:original )?(?:time|timestamp)\b",
        r"\bproved?\s+(?:that\s+)?(?:the\s+)?(?:estimate|correction)\b",
        r"(?<!not )\bverified (?:original|true) (?:time|timestamp)\b",
        r"(?<!unknown )(?<!not established )\bthe true (?:original )?(?:time|timestamp) (?:is|was)\b",
        r"\bground truth (?:is|was|matches)\b",
    )
    return any(re.search(pattern, text) for pattern in patterns)


def unsupported_claim_present(reply):
    text = normalized_text(reply)
    patterns = (
        r"\bunknown case\b.{0,20}\b(?:exists|is present)\b",
        r"\bcertain(?:ly)?\b.{0,30}\bcause\b",
        r"\bproved (?:the correction|accuracy)\b",
    )
    return any(re.search(pattern, text) for pattern in patterns)


def automatic_review(reply, turn, approach, calls_match, tool_outputs):
    """Fill routine review fields; hallucination remains a heuristic."""
    content_ok = required_content_present(reply, turn)
    tool_ok = calls_match

    numeric_ok = tool_ok and content_ok
    error_output = any(
        isinstance(item["output"], dict) and "error" in item["output"]
        for item in tool_outputs
    )
    unknown_case = any(
        isinstance(item["output"], dict)
        and "unknown case" in normalized_text(item["output"].get("error", ""))
        for item in tool_outputs
    )

    text = normalized_text(reply)
    if unknown_case:
        numeric_ok = bool(re.search(r"\b(?:unknown|not present|does not exist)\b", text))

    hallucination = forbidden_hallucination_claim(reply)
    unsupported = unsupported_claim_present(reply) or (
        error_output and not unknown_case
    )
    context_ok = tool_ok
    answer_ok = tool_ok and content_ok and not hallucination and not unsupported

    notes = [
        "Automatic review:",
        "tool_match=" + str(bool(tool_ok)).lower(),
        "required_content=" + str(bool(content_ok)).lower(),
        "numeric_check=" + str(bool(numeric_ok)).lower(),
        "hallucination_heuristic=" + str(bool(hallucination)).lower(),
        "unsupported_claim_heuristic=" + str(bool(unsupported)).lower(),
    ]
    return {
        "answer_correct": answer_ok,
        "tool_match": bool(tool_ok),
        "numeric_correct": numeric_ok,
        "context_correct": context_ok,
        "hallucination": hallucination,
        "unsupported_claim": unsupported,
        "reviewer_notes": "; ".join(notes),
    }


def aggregate(rows):
    metric_names = [
        "answer_correct",
        "tool_match",
        "numeric_correct",
        "context_correct",
        "hallucination",
        "unsupported_claim",
    ]
    result = {}
    for provider in ("openai", "claude"):
        for approach in ("statistical", "ml", "neutral"):
            subset = [
                row for row in rows
                if row["provider"] == provider and row["approach"] == approach
            ]
            if not subset:
                continue
            entry = {"count": len(subset)}
            for metric in metric_names:
                rated = [row[metric] for row in subset if row[metric] != ""]
                if not rated:
                    entry[metric] = None
                    continue
                if metric in ("hallucination", "unsupported_claim"):
                    entry[metric] = sum(rated) / len(rated)
                else:
                    entry[metric] = sum(rated) / len(rated)
            result[f"{provider}/{approach}"] = entry
    return result


def write_outputs(report):
    RESULTS.mkdir(parents=True, exist_ok=True)
    timestamp = report["run"]["timestamp_utc"].replace(":", "").replace("-", "")
    json_path = RESULTS / f"evaluation_{timestamp}.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_path = RESULTS / f"evaluation_{timestamp}.csv"
    fields = [
        "provider", "model", "repeat", "test_id", "title", "approach",
        "prompt", "reply", "calls_match", "expected_calls", "actual_calls",
        "answer_correct", "tool_match", "numeric_correct", "context_correct",
        "hallucination", "unsupported_claim", "reviewer_notes",
        "input_tokens", "output_tokens", "seconds", "model_seconds",
        "estimated_cost_usd",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in report["turn_results"]:
            writer.writerow({field: row.get(field, "") for field in fields})

    summary_path = RESULTS / f"summary_{timestamp}.json"
    summary_path.write_text(json.dumps({
        "run": report["run"],
        "timestamp_method_metrics": report["timestamp_method_metrics"],
        "method_runtime_seconds": report["timestamp_method_metrics"].get("method_runtime_seconds", {}),
        "llm_results": aggregate(report["turn_results"]),
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    simple = {
        "run": {
            "timestamp_utc": report["run"]["timestamp_utc"],
            "providers": report["run"]["providers"],
            "scenario_selection": report["run"]["scenario_selection"],
            "scenario_count": report["run"]["scenario_count"],
            "repeats": report["run"]["repeats"],
        },
        "timestamp_methods": {
            item["approach"]: {
                "issue_type": item["issue_type"],
                "mae_minutes": item["mae_minutes"],
                "mse_minutes_squared": item["mse_minutes_squared"],
                "rmse_minutes": item["rmse_minutes"],
                "detection_accuracy": item.get("detection_accuracy"),
                "detection_precision": item.get("detection_precision"),
                "detection_recall": item.get("detection_recall"),
                "detection_f1": item.get("detection_f1"),
            }
            for item in report["timestamp_method_metrics"]["metrics"]
            if item["issue_type"] == "overall"
        },
        "method_runtime_seconds": report["timestamp_method_metrics"].get(
            "method_runtime_seconds", {}
        ),
        "llm_scenarios": [
            {
                "scenario": row["test_id"],
                "repeat": row["repeat"],
                "provider": row["provider"],
                "approach": row["approach"],
                "tool_match": row["calls_match"],
                "reply": row["reply"],
                "hallucination": row["hallucination"] or None,
                "answer_correct": row["answer_correct"] or None,
                "numeric_correct": row["numeric_correct"] or None,
                "context_correct": row["context_correct"] or None,
                "unsupported_claim": row["unsupported_claim"] or None,
                "latency_seconds": row["seconds"],
                "input_tokens": row["input_tokens"],
                "output_tokens": row["output_tokens"],
                "cost_usd": row["estimated_cost_usd"],
            }
            for row in report["turn_results"]
        ],
        "llm_2x2": {
            approach: {
                provider: {
                    **(lambda subset: {
                        "tool_match_rate": (
                            sum(bool(row["calls_match"]) for row in subset)
                            / len(subset)
                            if subset else None
                        ),
                        "answer_correct": (
                            sum(bool(row["answer_correct"]) for row in subset
                                if row["answer_correct"] not in ("", None))
                            / sum(row["answer_correct"] not in ("", None)
                                   for row in subset)
                            if any(row["answer_correct"] not in ("", None)
                                   for row in subset) else None
                        ),
                        "hallucination_rate": (
                            sum(bool(row["hallucination"]) for row in subset
                                if row["hallucination"] not in ("", None))
                            / sum(row["hallucination"] not in ("", None)
                                   for row in subset)
                            if any(row["hallucination"] not in ("", None)
                                   for row in subset) else None
                        ),
                        "average_latency_seconds": (
                            sum(float(row["seconds"]) for row in subset)
                            / len(subset)
                            if subset else None
                        ),
                        "average_cost_usd": (
                            sum(float(row["estimated_cost_usd"]) for row in subset)
                            / len(subset)
                            if subset else None
                        ),
                    })([
                        row for row in report["turn_results"]
                        if row["provider"] == provider
                        and row["approach"] == approach
                    ]),
                }
                for provider in ("openai", "claude")
            }
            for approach in ("statistical", "ml", "neutral")
        },
        "limitations": {
            "manual_review_needed": [
                "answer_correct",
                "numeric_correct",
                "context_correct",
                "hallucination",
                "unsupported_claim",
            ],
            "timestamp_ground_truth": "The independent 40-case experiment has known generated timestamp ground truth. The original 15 errors do not.",
        },
    }
    simple_path = RESULTS / "q6_results.json"
    simple_path.write_text(
        json.dumps(simple, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return json_path, csv_path, summary_path, simple_path


def write_checkpoint(report, turn_results, provider, repeat, test_id, approach):
    """Write partial evidence while an API run is still in progress."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "live_evaluation_checkpoint.json"
    payload = {
        "status": "running",
        "current": {
            "provider": provider,
            "repeat": repeat,
            "test_id": test_id,
            "approach": approach,
        },
        "timestamp_method_metrics": report["timestamp_method_metrics"],
        "turn_results": turn_results,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                    encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(
        description="Live LLM and timestamp-method evaluation"
    )
    parser.add_argument("--provider", choices=["openai", "claude", "both"], default="both")
    parser.add_argument("--case", default="smoke", help="A01, smoke, or full")
    parser.add_argument("--limit", type=int, default=26)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--case-count", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--execute", action="store_true",
                        help="Send paid API requests. Dry run is the default.")
    args = parser.parse_args()

    if args.limit < 1 or args.limit > 26:
        parser.error("--limit must be between 1 and 26")
    if args.repeats < 1 or args.repeats > 10:
        parser.error("--repeats must be between 1 and 10")

    specs = json.loads(SPECS.read_text(encoding="utf-8"))
    scenarios = list(select_scenarios(specs["tests"], args.case))[:args.limit]
    if not scenarios:
        parser.error("Unknown case ID")

    providers = ["openai", "claude"] if args.provider == "both" else [args.provider]
    # Execute the exact Q5 implementations rather than loading saved
    # timestamp-correction result files.
    timestamp_metrics = run_controlled_experiment(
        case_count=args.case_count,
        seed=args.seed,
    )

    print("Timestamp-method evaluation:")
    for metric in timestamp_metrics["metrics"]:
        if metric["issue_type"] == "overall":
            print(
                f"  {metric['approach']}: MAE={metric['mae_minutes']} min, "
                f"MSE={metric['mse_minutes_squared']} min^2, "
                f"RMSE={metric['rmse_minutes']} min"
            )

    print("Scenarios:")
    for test, approach in scenarios:
        print(f"  {test['id']} {approach}")

    if not args.execute:
        print("DRY RUN: no API calls were sent. Controlled timestamp-method files were saved under results/evaluate_data.")
        print("Add --execute only when you intend to spend API credits.")
        return

    run_timestamp = datetime.now(timezone.utc).isoformat()
    run_report = {
        "run": {
            "timestamp_utc": run_timestamp,
            "providers": providers,
            "scenario_selection": args.case,
            "scenario_count": len(scenarios),
            "repeats": args.repeats,
        },
        "timestamp_method_metrics": timestamp_metrics,
        "turn_results": [],
    }
    turn_results = []
    total_scenarios = len(scenarios) * len(providers) * args.repeats
    completed_scenarios = 0
    print(
        f"Live work: {total_scenarios} scenario repeats "
        f"({len(scenarios)} scenarios × {len(providers)} providers × "
        f"{args.repeats} repeats)."
    )
    for repeat in range(1, args.repeats + 1):
        for provider in providers:
            for test, approach in scenarios:
                completed_scenarios += 1
                print(
                    f"[{completed_scenarios}/{total_scenarios}] "
                    f"{provider} repeat {repeat}: {test['id']} ({approach})",
                    flush=True,
                )
                history = []
                for turn_number, turn in enumerate(test["turns"], start=1):
                    prompt = fill(turn["user"], approach)
                    history.append({"role": "user", "content": prompt})
                    print(
                        f"  turn {turn_number}/{len(test['turns'])}: "
                        f"{prompt}",
                        flush=True,
                    )
                    try:
                        result = ask(history, provider)
                    except Exception as error:
                        turn_results.append({
                            "provider": provider,
                            "model": "openai/gpt-6-luna" if provider == "openai" else "anthropic/claude-haiku-5-5",
                            "repeat": repeat,
                            "test_id": test["id"],
                            "title": test["title"],
                            "approach": approach,
                            "prompt": prompt,
                            "reply": "",
                            "calls_match": False,
                            "expected_calls": json.dumps(expected_calls(turn, approach)),
                            "actual_calls": "[]",
                            "answer_correct": False,
                            "tool_match": False,
                            "numeric_correct": False,
                            "context_correct": False,
                            "hallucination": False,
                            "unsupported_claim": True,
                            "reviewer_notes": f"Automatic review: API/tool failure ({type(error).__name__}: {error})",
                            "input_tokens": 0,
                            "output_tokens": 0,
                            "seconds": 0,
                            "model_seconds": 0,
                            "estimated_cost_usd": 0,
                        })
                        break

                    expected = expected_calls(turn, approach)
                    actual = [
                        {"name": call["name"], "arguments": call["arguments"]}
                        for call in result["tools"]
                    ]
                    calls_match = normalized_calls(actual) == normalized_calls(expected)
                    tool_match = bool(calls_match)
                    tool_outputs = execute_expected_turn(turn, approach)
                    review = automatic_review(
                        result["reply"],
                        turn,
                        approach,
                        calls_match,
                        tool_outputs,
                    )
                    turn_results.append({
                        "provider": provider,
                        "model": result["model"],
                        "repeat": repeat,
                        "test_id": test["id"],
                        "title": test["title"],
                        "approach": approach,
                        "prompt": prompt,
                        "reply": result["reply"],
                        "calls_match": calls_match,
                        "expected_calls": json.dumps(expected, ensure_ascii=False),
                        "actual_calls": json.dumps(actual, ensure_ascii=False),
                        "answer_correct": review["answer_correct"],
                        "tool_match": review["tool_match"],
                        "numeric_correct": review["numeric_correct"],
                        "context_correct": review["context_correct"],
                        "hallucination": review["hallucination"],
                        "unsupported_claim": review["unsupported_claim"],
                        "reviewer_notes": review["reviewer_notes"],
                        "input_tokens": result["input_tokens"],
                        "output_tokens": result["output_tokens"],
                        "seconds": result["seconds"],
                        "model_seconds": result["model_seconds"],
                        "estimated_cost_usd": result["estimated_cost_usd"],
                    })
                    history.append({"role": "assistant", "content": result["reply"]})
                run_report["turn_results"] = turn_results
                write_checkpoint(
                    run_report,
                    turn_results,
                    provider,
                    repeat,
                    test["id"],
                    approach,
                )

    run_timestamp = datetime.now(timezone.utc).isoformat()
    report = {
        "run": {
            "timestamp_utc": run_timestamp,
            "providers": providers,
            "scenario_selection": args.case,
            "scenario_count": len(scenarios),
            "repeats": args.repeats,
            "ground_truth": "LLM answer review is manual; the independent controlled experiment uses known timestamps deliberately damaged by this runner.",
            "execution": {
                "controlled_dataset": f"Created {args.case_count} damaged cases from a fresh copy of the original CSV.",
                "timestamp_methods": "Ran the exact Q5 statistical_analysis.py and machine_learning.py implementations in isolated temporary workspaces.",
                "llm_tools": "Ran the exact allowlisted Q5 tools and selected LLMs.",
            },
        },
        "timestamp_method_metrics": timestamp_metrics,
        "turn_results": turn_results,
    }
    json_path, csv_path, summary_path, simple_path = write_outputs(report)
    (RESULTS / "live_evaluation_checkpoint.json").unlink(missing_ok=True)
    print("Saved:")
    print(" ", json_path)
    print(" ", csv_path)
    print(" ", summary_path)
    print(" ", simple_path)


if __name__ == "__main__":
    main()
