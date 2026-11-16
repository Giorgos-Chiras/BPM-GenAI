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

## Running Tests

Run the data-cleanup tests from the project root:

```powershell
python -m unittest discover -s 1_data_cleanup -p "test_*.py"
```

