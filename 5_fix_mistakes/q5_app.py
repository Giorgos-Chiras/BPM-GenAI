"""Optional standalone Q5 GUI and mountable FastAPI router.

Start from project root:
    py -m uvicorn q5_app:app --app-dir 5_fix_mistakes --host 127.0.0.1 --port 8001
"""

import csv
import logging
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Literal

from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from llm_assistant import MAX_HISTORY_MESSAGES, MAX_MESSAGE_CHARS, ask

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
LOG_LOCK = Lock()
router = APIRouter()
app = FastAPI(title="BPM-GenAI Q5")


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)


class ChatRequest(BaseModel):
    provider: Literal["openai", "claude"]
    messages: list[Message] = Field(min_length=1, max_length=MAX_HISTORY_MESSAGES)


def save_usage(result):
    """Save a small quantitative report for assignment question 7."""
    path = ROOT / "results" / "q5_llm_usage.csv"
    path.parent.mkdir(exist_ok=True, parents=True)
    row = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "provider": result["provider"],
        "model": result["model"],
        "input_tokens": result["input_tokens"],
        "output_tokens": result["output_tokens"],
        "seconds": result["seconds"],
        "model_seconds": result["model_seconds"],
        "estimated_cost_usd": result["estimated_cost_usd"],
        "tools_called": ";".join(item["name"] for item in result["tools"]),
        "tool_errors": sum(bool(item["error"]) for item in result["tools"]),
    }
    with LOG_LOCK:
        is_new = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=row.keys())
            if is_new:
                writer.writeheader()
            writer.writerow(row)


@router.get("/q5", include_in_schema=False)
def frontend():
    return FileResponse(Path(__file__).with_name("q5_frontend.html"))


@router.post("/api/q5/chat")
def q5_chat(request: ChatRequest):
    if request.messages[-1].role != "user":
        raise HTTPException(status_code=422, detail="The last message must be from the user.")
    try:
        result = ask([item.model_dump() for item in request.messages], request.provider)
    except (ValueError, RuntimeError) as error:
        status = 503 if "Missing " in str(error) else 422
        raise HTTPException(status_code=status, detail=str(error)) from None
    except Exception as error:
        logger.exception("LLM request failed: %s", type(error).__name__)
        raise HTTPException(status_code=502, detail="Model request failed. Check your API key, credits and model access.") from None

    try:
        save_usage(result)
    except OSError:
        logger.warning("Could not save the Q5 usage report")
    return result


# Include routes after declaring them; FastAPI copies router routes on inclusion.
app.include_router(router)
