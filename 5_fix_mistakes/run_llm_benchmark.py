"""Small, controlled LLM tool-calling benchmark for BPM-GenAI Question 5."""

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TEST_FILE = Path(__file__).with_name("llm_benchmark_cases.json")
MAX_ROUNDS = 4

MODELS = {
    "deepseek": ("DEEPSEEK_API_KEY", "deepseek-flash", "https://api.deepseek.com"),
    "claude": ("ANTHROPIC_API_KEY", "claude-haiku-5-5", None),
    "mistral": ("MISTRAL_API_KEY", "mistral-small-2603", "https://api.mistral.ai/openai/v1"),
    "openai": ("OPENAI_API_KEY", "gpt-6.2-astra", None),
}

SYSTEM_PROMPT = (
    "You are an insurance process-mining assistant. Use the provided Python tools for "
    "counts, timestamp corrections, calculation details, averages, and evaluation metrics. "
    "Do not invent numbers, event times, or evaluation scores. The 15 original faulty "
    "timestamps have unknown true values; they are estimates. Evaluation MAE/MSE/RMSE "
    "refer to a separate 30-case controlled corruption experiment. If a correction "
    "approach is not specified, ask which approach to use before executing it. "
    "Explain numerical conclusions from tool results and keep answers concise."
)


def tool_schema(name, description, properties=None, required=None):
    return {
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": properties or {},
            "required": required or [],
            "additionalProperties": False,
        },
    }


APPROACH = {"type": "string", "enum": ["statistical", "ml"]}
CASE = {"type": "string", "description": "Case ID, for example Case_5"}
ACTIVITY = {"type": "string", "description": "Activity label such as Approve Claim"}

TOOLS = [
    tool_schema("get_error_summary", "Count detected timestamp issues in the original dataset."),
    tool_schema("run_correction", "Run a correction method; optionally filter results to one case.", {"approach": APPROACH, "case_id": CASE}, ["approach"]),
    tool_schema("get_case_details", "Get all events and corrected timestamps for one case.", {"approach": APPROACH, "case_id": CASE}, ["approach", "case_id"]),
    tool_schema("get_correction_explanation", "Get the exact numerical calculation for a corrected case.", {"approach": APPROACH, "case_id": CASE}, ["approach", "case_id"]),
    tool_schema("get_average_duration", "Calculate average time since the previous event; optionally filter by current activity.", {"approach": APPROACH, "activity": ACTIVITY}, ["approach"]),
    tool_schema("get_method_info", "Explain the actual statistical or Random Forest algorithm used in this project.", {"approach": APPROACH}, ["approach"]),
    tool_schema("get_evaluation_metrics", "Retrieve measured timestamp-reconstruction MAE, MSE, RMSE, precision and recall from the controlled experiment.", {"approach": APPROACH, "issue_type": {"type": "string", "enum": ["overall", "missing", "truncated", "out_of_order"]}}, ["approach"]),
]


def run_tool(name, arguments):
    from analysis_tools import get_average_duration, get_case_details, get_correction_explanation
    from analysis_tools import get_error_summary, get_evaluation_metrics, get_method_info, run_correction

    functions = {
        "get_error_summary": get_error_summary,
        "run_correction": run_correction,
        "get_case_details": get_case_details,
        "get_correction_explanation": get_correction_explanation,
        "get_average_duration": get_average_duration,
        "get_method_info": get_method_info,
        "get_evaluation_metrics": get_evaluation_metrics,
    }
    if name not in functions:
        return {"error": f"Unknown function: {name}"}

    try:
        return functions[name](**arguments)
    except (ValueError, TypeError, FileNotFoundError) as error:
        return {"error": str(error)}


def load_key(provider):
    try:
        from dotenv import load_dotenv
    except ImportError:
        raise RuntimeError("Install the dependencies: py -m pip install openai anthropic python-dotenv")

    load_dotenv(ROOT / ".env")
    variable, model, base_url = MODELS[provider]
    key = os.getenv(variable)
    if not key:
        raise RuntimeError(f"Missing {variable}. Set it in the ignored .env file before using --execute.")
    return key, model, base_url


def start_client(provider, key, base_url):
    if provider == "claude":
        from anthropic import Anthropic
        return Anthropic(api_key=key, timeout=40.0, max_retries=0)

    from openai import OpenAI
    if base_url:
        return OpenAI(api_key=key, base_url=base_url, timeout=40.0, max_retries=0)
    return OpenAI(api_key=key, timeout=40.0, max_retries=0)


def openai_turn(client, provider, model, messages, trace, usage):
    openai_tools = [{"type": "function", "function": tool} for tool in TOOLS]

    for _ in range(MAX_ROUNDS):
        options = {"model": model, "messages": messages, "tools": openai_tools, "max_tokens": 800}
        if provider == "deepseek":
            options["extra_body"] = {"thinking": {"type": "disabled"}}

        response = client.chat.completions.create(**options)
        if response.usage:
            usage["input_tokens"] += response.usage.prompt_tokens or 0
            usage["output_tokens"] += response.usage.completion_tokens or 0

        message = response.choices[0].message
        calls = message.tool_calls or []
        messages.append(message.model_dump(exclude_none=True))

        if not calls:
            return message.content or ""

        for call in calls:
            name = call.function.name
            try:
                arguments = json.loads(call.function.arguments or "{}")
                if not isinstance(arguments, dict):
                    raise ValueError("Arguments must be a JSON object")
                result = run_tool(name, arguments)
            except (ValueError, TypeError) as error:
                arguments = {}
                result = {"error": f"Invalid tool arguments: {error}"}

            trace.append({"function": name, "arguments": arguments, "error": "error" in result})
            messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})

    raise RuntimeError("Exceeded four tool-calling rounds")


def claude_turn(client, model, messages, trace, usage):
    claude_tools = [{"name": tool["name"], "description": tool["description"], "input_schema": tool["parameters"]} for tool in TOOLS]

    for _ in range(MAX_ROUNDS):
        response = client.messages.create(model=model, max_tokens=800, system=SYSTEM_PROMPT, messages=messages, tools=claude_tools)
        usage["input_tokens"] += response.usage.input_tokens
        usage["output_tokens"] += response.usage.output_tokens
        messages.append({"role": "assistant", "content": [block.model_dump(exclude_none=True) for block in response.content]})

        calls = [block for block in response.content if block.type == "tool_use"]
        if not calls:
            return "\n".join(block.text for block in response.content if block.type == "text")

        results = []
        for call in calls:
            arguments = call.input if isinstance(call.input, dict) else {}
            result = run_tool(call.name, arguments)
            trace.append({"function": call.name, "arguments": arguments, "error": "error" in result})
            results.append({"type": "tool_result", "tool_use_id": call.id, "content": json.dumps(result), "is_error": "error" in result})
        messages.append({"role": "user", "content": results})

    raise RuntimeError("Exceeded four tool-calling rounds")


def expand_cases(tests, selection, approach, limit):
    chosen = []
    for test in tests:
        if selection not in ("smoke", "full", test["id"]):
            continue
        if selection == "smoke" and test["id"] not in ["B01", "B02", "B04", "B05", "B08", "B12"]:
            continue
        for method in test["approaches"]:
            if approach and method != approach:
                continue
            chosen.append((test, method))
    return chosen[:limit]


def format_prompt(prompt, approach):
    label = "Statistical Analysis" if approach == "statistical" else "Random Forest Machine Learning"
    return prompt.replace("{approach_label}", label).replace("{approach}", approach)


def expected_calls(turn, approach):
    expected = []
    for call in turn["expected_calls"]:
        arguments = {key: format_prompt(value, approach) if isinstance(value, str) else value for key, value in call["arguments"].items()}
        expected.append({"function": call["function"], "arguments": arguments})
    return expected


def calls_match(actual, expected):
    def normalized(items):
        return sorted(json.dumps({"function": item["function"], "arguments": item["arguments"]}, sort_keys=True) for item in items)
    return normalized(actual) == normalized(expected)


def run_scenario(client, provider, model, test, approach):
    messages = [] if provider == "claude" else [{"role": "system", "content": SYSTEM_PROMPT}]
    record = {"id": test["id"], "approach": approach, "turns": [], "input_tokens": 0, "output_tokens": 0}
    started = time.perf_counter()

    for turn in test["turns"]:
        prompt = format_prompt(turn["user"], approach)
        messages.append({"role": "user", "content": prompt})
        trace = []
        usage = {"input_tokens": 0, "output_tokens": 0}
        turn_started = time.perf_counter()
        try:
            if provider == "claude":
                answer = claude_turn(client, model, messages, trace, usage)
            else:
                answer = openai_turn(client, provider, model, messages, trace, usage)
            error = None
        except Exception as failure:
            answer = ""
            error = f"{type(failure).__name__}: {failure}"

        expected = expected_calls(turn, approach)
        record["turns"].append({
            "prompt": prompt,
            "response": answer,
            "actual_calls": trace,
            "expected_calls": expected,
            "tool_calls_match": calls_match(trace, expected),
            "seconds": round(time.perf_counter() - turn_started, 3),
            "error": error,
        })
        record["input_tokens"] += usage["input_tokens"]
        record["output_tokens"] += usage["output_tokens"]
        if error:
            break

    record["seconds"] = round(time.perf_counter() - started, 3)
    return record


def main():
    parser = argparse.ArgumentParser(description="Safe BPM-GenAI LLM tool-calling benchmark")
    parser.add_argument("--provider", choices=MODELS, required=True)
    parser.add_argument("--case", default="B01", help="Test ID (B01), smoke or full")
    parser.add_argument("--approach", choices=["statistical", "ml"])
    parser.add_argument("--limit", type=int, default=1, help="Maximum number of scenarios (default: 1)")
    parser.add_argument("--execute", action="store_true", help="Actually call the paid API (default: dry run)")
    parser.add_argument("--model", help="Override the provider's model ID")
    args = parser.parse_args()

    if args.limit < 1 or args.limit > 23:
        parser.error("--limit must be between 1 and 23")

    specification = json.loads(TEST_FILE.read_text(encoding="utf-8"))
    cases = expand_cases(specification["tests"], args.case, args.approach, args.limit)
    if not cases:
        parser.error("No scenarios match the chosen case and approach")

    print(f"Provider: {args.provider} | Selected scenarios: {len(cases)}")
    for test, approach in cases:
        print(f"  {test['id']} ({approach}): {format_prompt(test['turns'][0]['user'], approach)}")

    if not args.execute:
        print("DRY RUN ONLY: No API calls or charges. Add --execute to run these scenarios.")
        return

    key, default_model, base_url = load_key(args.provider)
    model = args.model or default_model
    client = start_client(args.provider, key, base_url)
    records = []

    for test, approach in cases:
        result = run_scenario(client, args.provider, model, test, approach)
        records.append(result)
        print(f"{test['id']} ({approach}): calls matched = {all(t['tool_calls_match'] for t in result['turns'])} | {result['seconds']} s")

    output = ROOT / "results"
    output.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    destination = output / f"llm_benchmark_{args.provider}_{timestamp}.json"
    report = {"provider": args.provider, "model": model, "results": records, "note": "Tool-call matching is automatic; numerical correctness, hallucinations, and cost require separate review."}
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved:", destination)
    print("Check model answers manually; matching tool calls alone does not establish answer quality.")


if __name__ == "__main__":
    main()
