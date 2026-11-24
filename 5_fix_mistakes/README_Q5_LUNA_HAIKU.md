# Question 5 — Timestamp correction with two LLMs

Question 5 is integrated into the shared React interface. The two available models are GPT-6 Luna (OpenAI) and Claude Haiku 5.5 (Anthropic). Both access the same seven validated Python tools, which run either the statistical timestamp correction or Random Forest Regression. The language models select tools and explain the returned results; the timestamp estimates are calculated by Python, not by the LLM.

## Setup

From the repository root, install the Python dependencies in `requirements.txt`. The React application also requires Node.js and npm (see `3_4_digital_assistant/README.md`). Create a root `.env` file with:

```dotenv
API_KEY=your_openai_api_key
ANTHROPIC_API_KEY=your_anthropic_api_key
```

`OPENAI_API_KEY` is also supported and takes precedence over `API_KEY`. Keep `.env` local and untracked. Either model can be used independently if only its API key is configured.

## Run the unified interface

Start the API from the repository root:

```powershell
py -m uvicorn unified_app:app --app-dir 3_4_digital_assistant --host 127.0.0.1 --port 8000
```

In another terminal:

```powershell
cd 3_4_digital_assistant
npm install
npm run dev
```

Open the Vite URL (`http://localhost:5173/` by default). Choose **Timestamp corrections**, select the model, and ask a question. **General assistant** is the separate Questions 3–4 chat. The API routes are `POST /api/chat` for Questions 3–4 and `POST /api/q5/chat` for Question 5.

The older standalone Q5 FastAPI page (`q5_app.py` and `q5_frontend.html`) remains available for development, but the unified React interface is the project's main interface.

## Methods and limitations

- **Statistical:** uses historical median activity-to-activity durations to estimate missing, truncated and out-of-order timestamps.
- **Machine learning:** uses Random Forest Regression to estimate durations; the truncated-timestamp path uses the documented statistical fallback.
- The 500-event log contains **15 detected timestamp issues**: five missing, five truncated and five out-of-order. Their original correct times are unknown, so the 15 corrected timestamps are estimates rather than verified ground truth.
- A separate experiment intentionally masks 30 originally known timestamps and measures reconstruction error. In that experiment, statistical MAE/MSE/RMSE were approximately **15.59 min / 350.04 min² / 18.71 min**; Random Forest MAE/MSE/RMSE were approximately **17.94 min / 434.34 min² / 20.84 min**. These are method-level results, not LLM accuracy scores.
- In interpolation explanations, historical or predicted duration **weights** are not the actual elapsed times from neighboring events to the reconstructed timestamp.

## Tool-calling benchmark

The current benchmark is `run_final_llm_benchmark.py`. It uses `llm_benchmark_cases.json` with the same scenarios for both LLMs and both correction approaches. By default it is a **dry run** and makes no paid API requests:

```powershell
py 5_fix_mistakes\run_final_llm_benchmark.py --provider openai --case smoke --limit 3
py 5_fix_mistakes\run_final_llm_benchmark.py --provider claude --case smoke --limit 3
```

Add `--execute` only when you deliberately want to call a paid API. The runner records tool calls, estimated spend, tokens and latency. Its automatic `calls_match` check measures tool-call compliance; evaluate final-answer correctness and unsupported claims separately. Existing archived benchmark JSON files were generated before the optional-argument normalization fix and should not be silently overwritten or treated as new measurements.

Runtime usage is appended to `results/q5_llm_usage.csv`. Benchmark reports appear under `results/q5_benchmark_*.json`. Both are excluded from Git by `.gitignore` because they are generated records; retain the separate validated backup for Questions 6–7. No API requests are necessary to run the tests.

## Verification

From the repository root:

```powershell
py -m unittest discover -s 5_fix_mistakes -p "test_*.py" -v
py -m unittest discover -s 3_4_digital_assistant -p "test_*.py" -v
cd 3_4_digital_assistant
npm run build
npm run lint
```

The tests use mocked model calls. Real chat and paid benchmark requests are the only operations here that use API credits. Keep the development API local: the app is not configured for public authentication, user limits or billing controls.
