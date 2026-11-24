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
from q5_results import (get_correction_comparison, get_correction_validation,
                        result_file_info)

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


def _structured_outputs(trace):
    """Render genuine Python results after successful Q5 tool calls."""
    visuals = []
    attachments = []
    seen_files = set()
    for call in trace:
        if call.get("error"):
            continue
        name = call.get("name")
        args = call.get("arguments") or {}
        if name == "get_correction_comparison":
            try:
                comparison = get_correction_comparison(args.get("case_id"))
                rows = [
                    [row["case_id"], row["activity"], row["issue"] or "—",
                     row["original_timestamp"] or "Missing", row["statistical_timestamp"],
                     row["ml_timestamp"], str(row["difference_seconds"])]
                    for row in comparison["rows"]
                ]
                visuals.append({"kind": "table", "title": "Timestamp comparison" + (" — " + args["case_id"] if args.get("case_id") else " — flagged events"),
                                "headers": ["Case", "Activity", "Issue", "Original", "Statistical", "Random Forest", "Difference (s)"],
                                "rows": rows})
            except (ValueError, KeyError):
                logger.warning("Unable to render comparison from completed tool call")
        elif name == "get_correction_validation":
            try:
                validation = get_correction_validation(args["approach"])
                visuals.append({"kind": "table", "title": "Correction validation — " + args["approach"],
                                "headers": ["Check", "Result"],
                                "rows": [[key.replace("_", " ").capitalize(), "PASS" if ok else "FAIL"]
                                         for key, ok in validation["checks"].items()]})
            except (ValueError, KeyError):
                logger.warning("Unable to render validation from completed tool call")
        elif name == "prepare_result_file":
            file_id = args.get("file_id")
            if file_id and file_id not in seen_files:
                try:
                    file_info = result_file_info(file_id)
                    attachments.append({key: value for key, value in file_info.items() if key != "path"})
                    seen_files.add(file_id)
                except (ValueError, FileNotFoundError):
                    logger.warning("Unavailable result file %s", file_id)
        elif name == "run_correction" and args.get("approach") in ("statistical", "ml") and not args.get("case_id"):
            file_id = args["approach"] + "_csv"
            if file_id not in seen_files:
                file_info = result_file_info(file_id)
                attachments.append({key: value for key, value in file_info.items() if key != "path"})
                seen_files.add(file_id)
    return visuals, attachments


@router.get("/api/q5/download/{file_id}")
def q5_download(file_id: str):
    """Serve only allowlisted, known synthetic-dataset outputs."""
    try:
        file_info = result_file_info(file_id)
    except ValueError:
        raise HTTPException(status_code=404, detail="Unknown result file.") from None
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Result not generated yet.") from None
    return FileResponse(file_info["path"], filename=file_info["filename"],
                        media_type=file_info["content_type"],
                        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})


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
    visuals, attachments = _structured_outputs(result.get("tools", []))
    result["visualizations"] = visuals
    result["attachments"] = attachments
    return result


# Include routes after declaring them; FastAPI copies router routes on inclusion.
app.include_router(router)
