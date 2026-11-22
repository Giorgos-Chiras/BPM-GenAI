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

## Running the Digital Assistant

The React application is in `3_4_digital_assistant/`, alongside `digital_assistant.py`.
With Node.js 22.12+ or 24+ and npm installed, run from the project root:

```sh
cd 3_4_digital_assistant
npm install
npm run dev
```

In a second terminal, activate your Python virtual environment and start the API
from the project root. Set `OPENAI_API_KEY=your_openai_api_key` in the root `.env` file first:

```sh
python -m uvicorn digital_assistant:app --app-dir 3_4_digital_assistant --reload
```

This loads the FastAPI app directly from
`3_4_digital_assistant/digital_assistant.py`. The chat calls `POST /api/chat`,
which sends the latest question and the claims CSV to OpenAI. Open <http://127.0.0.1:8000/docs>
to try the API directly.

See [the digital assistant README](3_4_digital_assistant/README.md) for all available commands.

## Running Tests

Run the data-cleanup tests from the project root:

```powershell
python -m unittest discover -s 1_data_cleanup -p "test_*.py"
```

