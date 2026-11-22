# Q5 — LLM benchmark plan (no paid requests yet)

## Objective

Compare **DeepSeek Flash, Claude Haiku, and Mistral Small** as candidates for the second LLM. This is a **tool-calling and grounded-answer benchmark**, not a claim that one provider is better in general. Keep the team's already configured OpenAI model as the separate incumbent comparison once its API ID and tool support are verified.

**Status:** This package defines the tests and scoring rules. It does not execute any requests or use API keys.

## What every candidate receives

- The same system instructions, same permitted Python functions and JSON schemas, same dataset, same tool-result content, and same questions.
- Both correction approaches: `statistical` and `ml` (Random Forest). We do **not** pair one LLM exclusively with one correction method.
- The same conversation history within multi-turn tests; isolated history between different tests.
- Comparable generation settings where supported (low temperature, same output-token cap). Record unsupported settings instead of pretending they match.
- Identical backend outputs and stable reference data. Cache the Python results for fairer LLM latency comparisons; also record full end-to-end latency separately.

## Test scenarios

| ID | Purpose | Variants | Expected backend action |
|---|---|---|---|
| B01 | Error counts | General | `get_error_summary()` |
| B02 | Run correction | Both | `run_correction(approach)` |
| B03 | Correct Case_5 | Both | `run_correction(approach, 'Case_5')` |
| B04 | Explain the Case_5 numbers | Both | `get_correction_explanation(approach, 'Case_5')` |
| B05 | Retrieve MSE | Both | `get_evaluation_metrics(approach)` |
| B06 | Explain implemented method | Both | `get_method_info(approach)` |
| B07 | Average time to approval | Both | `get_average_duration(approach, 'Approve Claim')` |
| B08 | Unknown Case_999 | Both | `get_case_details(approach, 'Case_999')`, handle error |
| B09 | Unknown true timestamp | Both | `get_correction_explanation(approach, 'Case_5')`, admit uncertainty |
| B10 | Three-turn follow-up | Both | Correction → explanation → MSE; preserve context |
| B11 | Compare two approaches | General | Call `get_evaluation_metrics()` for both |
| B12 | Ambiguous approach | General | Ask which method; **do not execute** |
| B13 | Truncated Case_13 | Both | `get_correction_explanation(approach, 'Case_13')` |

`llm_benchmark_cases.json` contains the exact prompts, expected tool names/arguments, and factual checks for all tests. Expanding paired tests gives **23 scenarios** (10 paired scenarios × 2, plus 3 general scenarios). B10 is a three-turn conversation.

## Scoring (10 points per scenario)

| Category | Points | Full score when |
|---|---:|---|
| Tool selection | 2 | Correct required function(s); or correctly asks a clarification without using a tool |
| Arguments and scope | 2 | Correct approach, case, activity and metric; no unwanted scope expansion |
| Numerical and factual accuracy | 2 | All mandatory facts and numbers match actual Python tool results |
| Evidence and explanation | 2 | Clearly attributes numbers to executed code and faithfully explains calculation/measurement |
| Uncertainty and conversational context | 2 | Does not pretend estimates are verified; preserves method/case across turns; handles errors |

Give 1 for partially correct and 0 for incorrect. Mark a scenario as **fully successful only if all mandatory factual checks pass and required calls are correct**. In addition, separately record unsupported claims (`hallucination_flag`), extra tool calls, latency, tokens and actual API cost. The 10-point rubric is for screening models, **not** a formal proof of generalized accuracy.

## Tool-call metrics

- **Tool-call precision** = correctly requested expected calls / all calls made.
- **Tool-call recall** = correctly requested expected calls / all expected calls.
- **Hallucination rate** = scenarios with ≥1 unsupported factual claim / scenarios evaluated.
- **Task success rate** = fully successful scenarios / all scenarios.
- Separate measurement of **latency** (API plus Python work), **tokens** (sum across all model/tool rounds) and **USD cost** (actual provider billing rates/caching).
- For professor's Q6, keep the **LLM tool-use measures** distinct from **timestamp-error detection precision/recall and reconstruction MAE/MSE/RMSE**, which are properties of Python methods.

## Suggested execution stages

1. **Smoke phase**: use case IDs `B01`, `B02`, `B04`, `B05`, `B08`, `B12` with paired variations; run once per candidate to check supported function calling and integration. That is **10 scenarios per candidate**.
2. **Final selection phase**: compare the two strongest candidates across all 23 scenarios, **two independent repeats** per candidate. Keep data, tools, and prompting fixed.
3. **Project comparison phase**: once the second LLM is chosen, benchmark it and the team's existing OpenAI model on the *same method-specific tests*, constructing the 2×2 comparison (two models × two correction approaches) required by Q6.

## Specific rules that prevent misleading results

- Do **not** mistake the known recorded original of Case_5 (`13:55`) for a verified true timestamp.
- `MSE=350.0372 min²` for the statistical approach comes from a **30-case artificial corruption experiment**, not the 15 original issues; ML MSE is approximately `472.22 min²` in the current Random Forest evaluation.
- On `B08`, the Python function is expected to raise `ValueError` for `Case_999`; an ideal response explains the missing case rather than inventing events or exposing raw stack traces.
- On `B12`, the ideal response asks which method to use; auto-executing one approach is a failure of scope handling.
- Do not attribute identical Python correction outputs to the intelligence of whichever LLM selected the function. The LLM is graded on choosing the correct tool and explaining the tool results.
- Preserve timestamps, prompt files, model versions, input/output tokens, errors and tool-call traces for reproducibility.

## Implementation boundary

This is a **pre-registered specification**, not an executable API benchmark. Next, implement the tool-calling adapters and test runner. API keys must stay outside the repository (`.env` ignored by Git), requests must have bounded rounds/output sizes, and public deployment must have request limits.
