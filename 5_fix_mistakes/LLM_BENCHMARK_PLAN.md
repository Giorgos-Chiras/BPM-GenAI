# Question 5 — LLM benchmark protocol

## Scope

Compare **GPT-6 Luna** and **Claude Haiku 5.5** on the same timestamp-correction tasks. Each model can use both **Statistical Analysis** and **Random Forest Regression** through the same allowlisted Python tools. The benchmark measures LLM tool selection, arguments, explanations, context handling, latency and estimated API cost. It must not attribute the underlying Python correction errors to the model that invoked the tool.

## Scenarios

`llm_benchmark_cases.json` contains 13 test groups (B01–B13), which expand into 23 method-specific scenarios: 10 groups are evaluated for both correction methods and three have a neutral scope. The smoke subset is B01, B02, B04, B05, B08 and B12 (10 expanded scenarios). B10 checks multi-turn context preservation.

All providers use the same case specifications, tool schemas, underlying data and expected tool calls. Compare model responses against actual returned tool data, not against guessed answers or the scenario text alone.

## Measurements

- Required versus actual tool calls, including correct arguments, unexpected calls and valid defaults.
- Correctness of numbers, event times, method identification, and acknowledgement of uncertain original timestamps.
- Multi-turn context and error handling.
- Model latency, end-to-end latency, input/output token counts and estimated USD cost.

`calls_match` in `run_final_llm_benchmark.py` is an **exact tool-call compliance check** after normalizing legitimate optional defaults. A response can be factually correct despite additional tool calls, or incorrectly explain correctly retrieved data. Score factual correctness separately, with manual review of hallucinations. Existing JSON records were collected before the default-normalization correction; preserve their raw values and describe any recomputation explicitly.

For the controlled timestamp reconstruction experiment, the 30 masked timestamps have known original times and allow MAE, MSE and RMSE measurement. The 15 original errors have **unknown** true times. Detection metrics and reconstruction metrics are properties of the Python approaches, not automatically evidence of either LLM's reasoning quality.

## Reproduce

From the repository root, run without spending API credits:

```powershell
py 5_fix_mistakes\run_final_llm_benchmark.py --provider openai --case smoke --limit 3
py 5_fix_mistakes\run_final_llm_benchmark.py --provider claude --case smoke --limit 3
```

Pass `--execute` deliberately to make paid API calls. The default case and limit select one scenario, not the full set. For all scenarios, use `--case full --limit 23` and a separate run for each provider.

Report the two correction approaches and the two model providers as different experimental dimensions. Document API conditions, model identifiers, price assumptions and run timestamps in the final report.
