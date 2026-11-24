# BPM-GenAI
CSE463 - Advanced Topics in Software Engineering - Semester Project

# To download dependencies run

## Prerequisites

- **Python 3.11 or higher** (required for `pm4py>=2.7.23`)
---

## Setup & Installation

### 1. Create a Virtual Environment

**Windows (PowerShell):**
```powershell
py -3 -m venv .venv
python -m pip install --upgrade pip setuptools
python -m pip install -r requirements.txt
python -m pip install -e . --no-build-isolation
```

### 2. Install Dependencies


```bash
python -m pip install --upgrade pip setuptools
python -m pip install -r requirements.txt
```

### 3. Install the Local Project Package


```bash
python -m pip install -e . --no-build-isolation
```

---

## Running Scripts

Once setup is complete, you can run scripts from the project root.

**Windows (PowerShell):**
```powershell
python 1_data_cleanup\evaluate_data.py
```

## Running Petri Net Discovery (Question 2)

This module uses Alpha Miner, Heuristics Miner and Inductive Miner to discover and compare Petri Nets from the insurance claims event log.

### Prerequisites

Install Graphviz from https://graphviz.org/download/ and ensure it is added to PATH.

Verify the installation:
```powershell
dot -V
```

The required Python packages are included in `requirements.txt`.

### Execution

Run from the project root:
```powershell
python -m 2_create_petri_nets.run_discovery
```

### Results

The generated files are saved in `results/petri_nets/`:
- Six Petri Net diagrams (PNG).
- `model_comparison.csv` containing structural properties, soundness, fitness and precision.

The three miners are evaluated using two event orderings:
- Original CSV order.
- Chronological order based on timestamps.

The shared data loader excludes events with missing timestamps. This module does not detect or repair timestamp errors.

## Running the Digital Assistant

The React application is in `3_4_digital_assistant/`, alongside `digital_assistant.py`.
With Node.js 22.12+ or 24+ and npm installed, run from the project root:

```sh
cd 3_4_digital_assistant
npm install
npm run dev
```

In a second terminal, activate your Python virtual environment and start the API
from the project root. Set `API_KEY=your_openai_api_key` in the root `.env` file first:

```sh
python -m uvicorn unified_app:app --app-dir 3_4_digital_assistant --host 127.0.0.1 --port 8000
```

This starts the unified FastAPI app: `POST /api/chat` is the Questions 3–4 General
Assistant and `POST /api/q5/chat` is the Question 5 Timestamp Corrections assistant.
For Claude, also set `ANTHROPIC_API_KEY` in the ignored root `.env` file.
See <http://127.0.0.1:8000/docs> for the API routes and
[the Question 5 README](5_fix_mistakes/README_Q5_LUNA_HAIKU.md) for the methods and tests.

See [the digital assistant README](3_4_digital_assistant/README.md) for all available commands.

## Running Tests

Run the data-cleanup tests from the project root:

```powershell
python -m unittest discover -s 1_data_cleanup -p "test_*.py"
```

Run the Petri Net discovery tests from the project root:

```powershell
python -m unittest discover -s 2_create_petri_nets -p "test_*.py" -v
```
