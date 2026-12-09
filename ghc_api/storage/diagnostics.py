"""Diagnostic logs in the config directory: error.log and per-feature JSONL files."""

import json
import os
import time
from datetime import datetime
from typing import Dict, Optional

from ..settings import get_config_dir


def log_error_request(endpoint: str, request_body: dict, response_body: str, status_code: int, client_ip: str = None):
    """Log failed requests to error log file"""
    log_dir = get_config_dir()
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "error.log")

    log_entry = {
        "timestamp": int(time.time()),
        "client_ip": client_ip,
        "endpoint": endpoint,
        "status_code": status_code,
        "request": request_body,
        "response": response_body,
    }

    with open(log_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry) + "\n")


def log_upstream_error(
    operation: str,
    endpoint: str,
    status_code: Optional[int] = None,
    response_body: str = "",
    error: str = "",
    max_response_chars: int = 65536,
) -> bool:
    """Append a structured upstream failure to error.log without logging auth headers."""
    original_body = response_body or ""
    logged_body = original_body[:max_response_chars]
    entry = {
        "timestamp": int(time.time()),
        "event_type": "upstream_error",
        "operation": operation,
        "endpoint": endpoint,
        "status_code": status_code,
        "error": error,
        "response": logged_body,
        "response_length": len(original_body),
        "response_truncated": len(logged_body) < len(original_body),
    }
    try:
        log_dir = get_config_dir()
        os.makedirs(log_dir, exist_ok=True)
        with open(os.path.join(log_dir, "error.log"), "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        return True
    except Exception as exc:
        print(f"Failed to write upstream error log: {exc}")
        return False


# Log file for orphaned tool_result cleanup events
def diagnostic_log_path(filename: str) -> str:
    """Resolve a runtime JSON Lines log under the ghc-api config directory.

    Runtime output must not land in the package directory: that is read-only in
    most installs, it puts request ids and upstream endpoints from a real
    deployment one stray ``git add`` away from the repository, and it leaves the
    working tree dirty after every local run. Resolved on each call so that a
    ``GHC_API_CONFIG_DIR`` set after import is still honoured.
    """
    directory = get_config_dir()
    os.makedirs(directory, exist_ok=True)
    return os.path.join(directory, filename)


TOOL_RESULT_CLEANUP_LOG_NAME = "tool_result_cleanup.jl"


def log_tool_result_cleanup(log_entry: Dict) -> None:
    """
    Write a cleanup event to the JSON Lines log file.

    Log entry contains:
    - timestamp: when the cleanup occurred
    - original_request: the original request payload
    - error_response: the error response from backend
    - orphaned_ids: list of orphaned tool_use_ids found
    - modified_request: the cleaned request payload
    - final_status_code: status code after retry
    - final_response: response after retry (success or error)
    """
    try:
        log_entry["timestamp"] = datetime.now().isoformat()
        with open(diagnostic_log_path(TOOL_RESULT_CLEANUP_LOG_NAME), "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
    except Exception as e:
        print(f"[Tool Result Cleanup] Failed to write log: {e}")


# Log file for connection retry events
CONNECTION_RETRY_LOG_NAME = "connection_retry.jl"


def log_connection_retry(request_id: str, endpoint: str, attempt: int, max_retries: int, error: Exception) -> None:
    """
    Write a connection retry event to the JSON Lines log file.
    """
    try:
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "request_id": request_id,
            "endpoint": endpoint,
            "attempt": attempt + 1,
            "max_attempts": max_retries + 1,
            "error_type": type(error).__name__,
            "error_message": str(error),
        }
        with open(diagnostic_log_path(CONNECTION_RETRY_LOG_NAME), "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
    except Exception as e:
        print(f"[Connection Retry] Failed to write log: {e}")
