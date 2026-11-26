# Model and timestamp-method evaluation

This folder contains the reproducible live evaluation of:

- GPT-6 Luna
- Claude Haiku 5.5
- the Statistical timestamp method
- the Random Forest timestamp method

The live benchmark executes the exact Python implementations used by the
timestamp-correction application and has its own independent scenario definitions
in `benchmark_cases.json`. It does not reuse the Question 5 benchmark runner or
Question 5 benchmark scenarios. It does not load old corrected CSV files, old
JSON summaries, or previously generated benchmark answers. LLM replies are also
never treated as ground truth.

## Regenerate and execute

The default is a dry run:

```powershell
py 6_evaluate_models\run_evaluation.py --provider both --case smoke --limit 10 --repeats 3
```

Only add `--execute` after configuring `.env` and accepting API costs:

```powershell
py 6_evaluate_models\run_evaluation.py --provider both --case full --limit 26 --repeats 3 --execute
```

The 26-scenario limit is the full independent benchmark. Each scenario is repeated three
times. A repeat includes the scenario's complete turn sequence.

After a live or dry run, the runner creates a compact report at
`results/evaluate_data/q6_results.json`. It contains only:

- Overall Statistical and Random Forest reconstruction metrics
- The 2×2 tool-match table
- One entry per scenario, repeat, provider, and approach
- Reply text
- Latency, tokens, and estimated cost
- Manual-review fields when present

## Reviewing responses

Open the generated `results/evaluate_data/evaluation_*.csv` file and fill:

- `answer_correct`
- `tool_match`
- `numeric_correct`
- `context_correct`
- `hallucination`
- `unsupported_claim`
- `reviewer_notes`

Use `true` or `false`. Empty values mean that a row has not been reviewed.

## Runtime and cost output

The controlled experiment writes `method_runtime.csv` with local Python
execution time for Statistical and Random Forest. These methods use no LLM
tokens and have no API cost.

The live evaluation CSV and compact JSON record LLM input/output tokens,
latency, and estimated API cost. Use those values for 2×2 provider comparison
tables. Keep Python method runtime separate from LLM runtime unless an
end-to-end total is explicitly measured.
Check every numerical answer against the `reply`, `expected_calls`,
`actual_calls`, and actual backend tool outputs in the JSON file.

Do not score an answer correct only because the LLM performed the right tool
call. Its prose must also be correct and must not invent a fact.

## Separate evidence

`timestamp_method_metrics` uses an independent 40-case experiment. The runner
starts with cases that have no pre-existing timestamp problems, damages 40 known
timestamps, runs the exact Q5 Statistical and Random Forest scripts in isolated
temporary directories, and compares the results against the original timestamps.
It is not evidence of LLM correctness.

The 15 original timestamp errors in the source log have unknown true values,
so they are not used as ground truth.
