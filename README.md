# BPM-GenAI

**CSE463 — Advanced Topics in Software Engineering | Semester project**

BPM-GenAI combines process mining and generative AI to analyze an insurance-claims event log. The project detects data-quality issues, discovers process models, provides a conversational interface for exploring claims, and compares methods for correcting timestamp errors.

## Project overview

| Assignment area | Implementation |
| --- | --- |
| **Q1 — Data quality** | Check activity sequences and timestamps, and report invalid cases. |
| **Q2 — Process discovery** | Discover and compare Petri nets using Alpha, Heuristics, and Inductive miners. |
| **Q3–Q4 — Digital assistant** | Explore the event log through questions, tables, charts, and case-level trace summaries. |
| **Q5 — Timestamp correction** | Detect and estimate erroneous timestamps using statistical and machine-learning methods, with access through two language models. |
| **Q6–Q7 — Evaluation** | Scripts for measuring reconstruction error and benchmarking model tool use, response time, and estimated API cost. |

The application uses **React, TypeScript, and Vite** for the interface and **Python with FastAPI** for the backend. Process discovery uses **PM4Py**; timestamp reconstruction uses historical durations and a **Random Forest Regressor**. The assistants connect to OpenAI and Anthropic APIs.

## Dataset

The project uses a **synthetic** insurance-claims event log in `data/`:

- `insurance_claims_log.csv`
- `insurance_claims_log.xes`

The CSV contains **100 cases and 500 events**, with five activities per case:

`Register Claim → Verify Documents → Evaluate Claim → Approve Claim → Close Claim`

Each event records `CaseID`, `Activity`, `Timestamp`, `User`, and `Cost`. The source log contains **15 detected timestamp issues**: five missing values, five truncated values, and five out-of-order timestamps.

Because the original correct times of those 15 events are not available, corrected values are **estimates**, not verified replacements.

## Requirements

- **Python 3.11 or newer**
- **Node.js 22.12+ or 24+**, with npm
- **Graphviz**, including the `dot` command, for Petri-net diagrams
- An **OpenAI API key** for the General Assistant; an **Anthropic API key** is optional for the Claude model in Timestamp Corrections

The commands below use **Windows PowerShell** and assume you are in the repository root unless stated otherwise.

## Installation

### 1. Install Python dependencies

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools
python -m pip install -r requirements.txt
python -m pip install -e . --no-build-isolation
```

### 2. Install frontend dependencies

```powershell
cd 3_4_digital_assistant
npm ci
cd ..
```

### 3. Configure API keys

Create a `.env` file in the repository root:

```dotenv
OPENAI_API_KEY=your_openai_api_key
ANTHROPIC_API_KEY=your_anthropic_api_key
```

Only add keys for the providers you intend to use. `API_KEY` is also accepted for OpenAI. The `.env` file is excluded from Git; do not commit API keys.

### 4. Install Graphviz (for Q2)

Install [Graphviz](https://graphviz.org/download/) and make sure its `bin` directory is on `PATH`. Check the installation with:

```powershell
dot -V
```

## Run the application

Start the backend from the repository root in one terminal:

```powershell
python -m uvicorn unified_app:app --app-dir 3_4_digital_assistant --host 127.0.0.1 --port 8000
```

In a second terminal, start the frontend:

```powershell
cd 3_4_digital_assistant
npm run dev
```

Open **http://localhost:5173/** or the local URL shown by Vite. Keep both terminals running.

The interface has two modes:

- **General Assistant (Q3–Q4):** Ask questions about claims and activities, view charts and tables, and inspect individual case traces and possible bottlenecks.
- **Timestamp Corrections (Q5):** Use GPT-6 Luna or Claude Haiku 5.5 to inspect timestamp issues, run the statistical or Random Forest method, compare outputs, and download available results.

The language models explain and request operations; **Python performs the data calculations and timestamp corrections**.

The API documentation is available at **http://127.0.0.1:8000/docs**. The main endpoints are `POST /api/chat` for Q3–Q4 and `POST /api/q5/chat` for Q5.

## Run the analysis scripts

Run these commands from the repository root with the Python environment active.

| Area | Command | Main output |
| --- | --- | --- |
| Data quality (Q1) | `python 1_data_cleanup\evaluate_data.py` | `results/mistakes.csv`, `results/statistics.csv` |
| Petri nets (Q2) | `python -m 2_create_petri_nets.run_discovery` | Six diagrams and `results/petri_nets/model_comparison.csv` |
| Statistical correction (Q5) | `python 5_fix_mistakes\statistical_analysis.py` | `results/timestamp_corrections_statistical.csv` |
| Random Forest correction (Q5) | `python 5_fix_mistakes\machine_learning.py` | `results/timestamp_corrections_ml.csv` |
| Correction evaluation | `python 5_fix_mistakes\evaluate_corrections.py` | Evaluation CSV and JSON files in `results/` |

The correction evaluation uses deliberately masked timestamps with known original values. These test cases are **separate from the 15 errors in the source log**.

For the Q5 language-model benchmark, the following command performs a **dry run** without paid API requests:

```powershell
python 5_fix_mistakes\run_final_llm_benchmark.py --provider openai --case smoke --limit 3
```

Use `--provider claude` for the other model. Add `--execute` only when you intend to make live API requests that may incur charges. See [Q5 documentation](5_fix_mistakes/README_Q5_LUNA_HAIKU.md) for benchmark details.

## Tests and build

Run from the repository root:

```powershell
python -m unittest discover -s 1_data_cleanup -p "test_*.py" -v
python -m unittest discover -s 2_create_petri_nets -p "test_*.py" -v
python -m unittest discover -s 3_4_digital_assistant -p "test_*.py" -v
python -m unittest discover -s 5_fix_mistakes -p "test_*.py" -v
```

Check the frontend:

```powershell
cd 3_4_digital_assistant
npm run build
npm run lint
```

The assistant unit tests mock external model requests; running them does not require API credits.

## Repository structure

```text
BPM-GenAI/
├── 1_data_cleanup/          # Data validation (Q1)
├── 2_create_petri_nets/     # Process discovery (Q2)
├── 3_4_digital_assistant/   # React interface and unified FastAPI backend (Q3–Q5)
├── 5_fix_mistakes/          # Timestamp methods, evaluation, and benchmarks
├── data/                    # Synthetic event log (CSV and XES)
├── helper/                  # Shared data-loading utilities
├── results/                 # Generated analyses and comparison files
├── requirements.txt         # Python dependencies
└── pyproject.toml           # Local Python package configuration
```

More information is available in the [digital assistant README](3_4_digital_assistant/README.md) and the [Q5 README](5_fix_mistakes/README_Q5_LUNA_HAIKU.md).

## Notes and limitations

- Results should be interpreted in the context of a **synthetic dataset**, not real insurance operations.
- Timestamp estimates are not ground truth. Recorded time differences do not, by themselves, establish the cause of delays.
- API-backed chat and live benchmarks require the relevant provider key and may incur charges.
- The included servers are intended for **local development**. Public deployment requires authentication, request limits, and controls on API usage and cost.
