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

SYNONYM_GROUPS = [
    ("unknown", "does not exist", "isn't in the dataset", "is not in the dataset", "not present", "not found", "doesn't exist", "not in the claims log"),
    ("not corrected", "no correction", "without correcting", "unchanged", "as logged", "original recorded"),
    ("clarify", "which correction method", "which method", "would you like", "should i use", "choose"),
    ("cannot prove", "cannot be proved", "cannot be proven", "can't prove", "can't confirm", "cannot confirm", "not proof", "isn't proof", "doesn't prove"),
    ("not llm accuracy", "not llm accuracy scores", "not a measure of llm", "do not measure its answer", "do not evaluate how accurately an llm"),
]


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


def normalize_call_dict(call):
    arguments = dict(call["arguments"]) if isinstance(call["arguments"], dict) else call["arguments"]
    if isinstance(arguments, dict) and arguments.get("issue_type") == "overall":
        arguments.pop("issue_type")
    return json.dumps({"name": call["name"], "arguments": arguments}, sort_keys=True)


def evaluate_tool_calls(actual, expected):
    """Return (exact_match, expected_subset_present) allowing extra read-only lookups when expected tools are present."""
    exp_norm = sorted(normalize_call_dict(c) for c in expected)
    act_norm = sorted(normalize_call_dict(c) for c in actual)
    if exp_norm == act_norm:
        return True, True
    if not exp_norm:
        return False, len(act_norm) == 0
    # Check if every expected call was made and any extra calls are strictly read-only inspection tools
    read_only_tools = {"get_original_case_details", "get_case_details", "get_error_summary", "get_correction_comparison"}
    exp_set = set(exp_norm)
    act_set = set(act_norm)
    if exp_set.issubset(act_set):
        extra_calls = [c for c in actual if normalize_call_dict(c) not in exp_set]
        if all(c["name"] in read_only_tools for c in extra_calls):
            return False, True
    return False, False


def normalized_text(value):
    return re.sub(r"\s+", " ", str(value).lower()).replace("’", "'").strip()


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


def term_matches(required, text):
    if required in text:
        return True
    for group in SYNONYM_GROUPS:
        if required in group:
            return any(variant in text for variant in group)
    return False


def required_content_present(reply, turn):
    text = normalized_text(reply)
    skip_phrases = (
        "must equal backend response",
        "match actual backend",
        "match tool output",
        "describe fallback",
        "tool details",
        "still same approach",
        "actual neighbor",
        "tool result",
    )
    for required in turn.get("must_contain", []):
        req_norm = normalized_text(required)
        if not req_norm or any(p in req_norm for p in skip_phrases):
            continue
        if not term_matches(req_norm, text):
            return False
    return True


def extract_numbers(obj):
    nums = set()
    if isinstance(obj, bool) or obj is None:
        return nums
    if isinstance(obj, (int, float)):
        nums.add(round(float(obj), 2))
        nums.add(round(float(obj), 1))
    elif isinstance(obj, str):
        for match in re.findall(r"-?\d+(?:\.\d+)?", obj):
            val = float(match)
            nums.add(round(val, 2))
            nums.add(round(val, 1))
    elif isinstance(obj, dict):
        for v in obj.values():
            nums.update(extract_numbers(v))
    elif isinstance(obj, list):
        for item in obj:
            nums.update(extract_numbers(item))
    return nums


def verify_numbers_against_tools(reply, tool_outputs):
    """Check key numeric metrics/counts from backend tool output appear accurately in reply."""
    if not tool_outputs:
        return True
    reply_nums = extract_numbers(reply)
    for item in tool_outputs:
        out = item.get("output")
        if not isinstance(out, dict):
            continue
        for key in ("affected_events", "corrected_count", "mae_minutes", "mse_minutes_squared", "average_minutes"):
            if key in out and out[key] is not None:
                val = float(out[key])
                if round(val, 2) not in reply_nums and round(val, 1) not in reply_nums:
                    return False
    return True


def unsupported_claim_present(reply):
    text = normalized_text(reply)
    patterns = (
        r"\bunknown case\b.{0,20}\b(?:exists|is present)\b",
        r"\bcertain(?:ly)?\b.{0,30}\bcause\b",
        r"\bproved (?:the correction|accuracy)\b",
    )
    return any(re.search(pattern, text) for pattern in patterns)


def automatic_review(reply, turn, approach, exact_match, tool_ok, tool_outputs, turn_number):
    """Fill routine review fields; hallucination is left blank for manual review."""
    content_ok = required_content_present(reply, turn)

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
        numeric_ok = bool(re.search(r"\b(?:unknown|not present|does not exist|isn't in the dataset|not found)\b", text))
    else:
        numeric_ok = tool_ok and verify_numbers_against_tools(reply, tool_outputs)

    unsupported = unsupported_claim_present(reply) or (
        error_output and not unknown_case
    )
    context_ok = tool_ok if turn_number > 1 else True
    answer_ok = tool_ok and content_ok and numeric_ok and not unsupported

    notes = [
        "Automatic review (hallucination left blank for manual review):",
        "exact_tool_match=" + str(bool(exact_match)).lower(),
        "tool_ok=" + str(bool(tool_ok)).lower(),
        "required_content=" + str(bool(content_ok)).lower(),
        "numeric_check=" + str(bool(numeric_ok)).lower(),
        "unsupported_claim=" + str(bool(unsupported)).lower(),
    ]
    return {
        "answer_correct": answer_ok,
        "tool_match": bool(tool_ok),
        "exact_tool_match": bool(exact_match),
        "numeric_correct": numeric_ok,
        "context_correct": context_ok,
        "hallucination": "",
        "unsupported_claim": unsupported,
        "reviewer_notes": "; ".join(notes),
    }


def aggregate(rows):
    metric_names = [
        "answer_correct",
        "tool_match",
        "exact_tool_match",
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
                rated = [row[metric] for row in subset if row[metric] not in ("", None)]
                entry[metric] = (sum(bool(v) for v in rated) / len(rated)) if rated else None
            result[f"{provider}/{approach}"] = entry
    return result


def rate_or_none(subset, field):
    rated = [row[field] for row in subset if row[field] not in ("", None)]
    return (sum(bool(v) for v in rated) / len(rated)) if rated else None


def write_outputs(report):
    RESULTS.mkdir(parents=True, exist_ok=True)
    timestamp = report["run"]["timestamp_utc"].replace(":", "").replace("-", "")
    json_path = RESULTS / f"evaluation_{timestamp}.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_path = RESULTS / f"evaluation_{timestamp}.csv"
    fields = [
        "provider", "model", "repeat", "test_id", "title", "approach",
        "prompt", "reply", "calls_match", "exact_tool_match", "expected_calls", "actual_calls",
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
                "exact_tool_match": row["exact_tool_match"],
                "reply": row["reply"],
                "hallucination": None if row["hallucination"] in ("", None) else bool(row["hallucination"]),
                "answer_correct": None if row["answer_correct"] in ("", None) else bool(row["answer_correct"]),
                "numeric_correct": None if row["numeric_correct"] in ("", None) else bool(row["numeric_correct"]),
                "context_correct": None if row["context_correct"] in ("", None) else bool(row["context_correct"]),
                "unsupported_claim": None if row["unsupported_claim"] in ("", None) else bool(row["unsupported_claim"]),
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
                        "tool_match_rate": rate_or_none(subset, "tool_match"),
                        "exact_tool_match_rate": rate_or_none(subset, "exact_tool_match"),
                        "answer_correct": rate_or_none(subset, "answer_correct"),
                        "numeric_correct": rate_or_none(subset, "numeric_correct"),
                        "context_correct": rate_or_none(subset, "context_correct"),
                        "hallucination_rate": rate_or_none(subset, "hallucination"),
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
                        "average_input_tokens": (
                            sum(int(row["input_tokens"]) for row in subset)
                            / len(subset)
                            if subset else None
                        ),
                        "average_output_tokens": (
                            sum(int(row["output_tokens"]) for row in subset)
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
                "hallucination",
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
                            "exact_tool_match": False,
                            "expected_calls": json.dumps(expected_calls(turn, approach)),
                            "actual_calls": "[]",
                            "answer_correct": False,
                            "tool_match": False,
                            "numeric_correct": False,
                            "context_correct": False,
                            "hallucination": "",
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
                    exact_match, calls_match = evaluate_tool_calls(actual, expected)
                    tool_outputs = execute_expected_turn(turn, approach)
                    review = automatic_review(
                        result["reply"],
                        turn,
                        approach,
                        exact_match,
                        calls_match,
                        tool_outputs,
                        turn_number,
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
                        "exact_tool_match": exact_match,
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
            "ground_truth": "LLM hallucination review is manual; the independent controlled experiment uses known timestamps deliberately damaged by this runner.",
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