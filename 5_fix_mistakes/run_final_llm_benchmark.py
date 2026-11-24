"""Compare the two selected LLMs with identical test scenarios.

Default is a free dry run. Add --execute to make API calls.
"""

import argparse
import json
from datetime import datetime
from inspect import signature
from pathlib import Path

from llm_assistant import ask
from q5_tools import FUNCTIONS

ROOT = Path(__file__).resolve().parents[1]
SPECS = Path(__file__).with_name("llm_benchmark_cases.json")
SMOKE_IDS = {"B01", "B02", "B04", "B05", "B08", "B12"}


def fill(value, approach):
    if isinstance(value, str):
        label = "Statistical Analysis" if approach == "statistical" else "Random Forest Machine Learning"
        return value.replace("{approach_label}", label).replace("{approach}", approach)
    return value


def select_scenarios(tests, selection):
    for test in tests:
        if selection not in ("smoke", "full", test["id"]):
            continue
        if selection == "smoke" and test["id"] not in SMOKE_IDS:
            continue
        for approach in test["approaches"]:
            yield test, approach


def expected_calls(turn, approach):
    return [{"name": item["function"],
             "arguments": {key: fill(value, approach) for key, value in item["arguments"].items()}}
            for item in turn["expected_calls"]]


def normalized_calls(calls):
    normalized = []
    for item in calls:
        name = item["name"]
        arguments = item["arguments"]

        if isinstance(arguments, dict):
            arguments = arguments.copy()
            function = FUNCTIONS.get(name)
            if function is not None:
                for key, parameter in signature(function).parameters.items():
                    if key in arguments and isinstance(parameter.default, str) and arguments[key] == parameter.default:
                        del arguments[key]

        normalized.append(json.dumps({"name": name, "arguments": arguments}, sort_keys=True))

    return sorted(normalized)


def main():
    parser = argparse.ArgumentParser(description="Two-model Question 5 benchmark (dry run by default)")
    parser.add_argument("--provider", choices=["openai", "claude"], required=True)
    parser.add_argument("--case", default="B01", help="B01, smoke, full")
    parser.add_argument("--limit", type=int, default=1, help="Number of scenarios; keep small for API budget")
    parser.add_argument("--execute", action="store_true", help="Actually call the paid APIs")
    args = parser.parse_args()
    if args.limit < 1 or args.limit > 23:
        parser.error("--limit must be between 1 and 23")

    specs = json.loads(SPECS.read_text(encoding="utf-8"))
    scenarios = list(select_scenarios(specs["tests"], args.case))[:args.limit]
    if not scenarios:
        parser.error("Unknown case ID")

    for test, approach in scenarios:
        print(test["id"], approach, ":", fill(test["turns"][0]["user"], approach))
    if not args.execute:
        print("DRY RUN: no API calls. Add --execute to send requests.")
        return

    reports = []
    for test, approach in scenarios:
        messages = []
        turns = []
        for turn in test["turns"]:
            prompt = fill(turn["user"], approach)
            messages.append({"role": "user", "content": prompt})
            try:
                result = ask(messages, args.provider)
            except Exception as error:
                turns.append({"prompt": prompt, "error": f"{type(error).__name__}: {error}"})
                break
            expected = expected_calls(turn, approach)
            matched = normalized_calls(result["tools"]) == normalized_calls(expected)
            turns.append({"prompt": prompt, "expected_calls": expected, "calls_match": matched, **result})
            messages.append({"role": "assistant", "content": result["reply"]})
            print(f"  {test['id']} {approach}: calls_match={matched}, tokens={result['input_tokens'] + result['output_tokens']}, est. cost=${result['estimated_cost_usd']:.5f}")
        reports.append({"test_id": test["id"], "approach": approach, "turns": turns})

    directory = ROOT / "results"
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / f"q5_benchmark_{args.provider}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps({"provider": args.provider, "results": reports,
                                "note": "Tool-call matching automatic; verify final-answer correctness and hallucinations manually."}, indent=2), encoding="utf-8")
    print("Saved:", path)


if __name__ == "__main__":
    main()
