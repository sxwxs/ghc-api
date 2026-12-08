"""Recording of Web IQ searches to disk."""

from typing import Any, Dict

from ...lib.audit_log import append_daily_jsonl, daily_log_dir, format_jsonl_line  # noqa: F401

STATE_COMPLETED = "completed"
STATE_ERROR = "error"
STATE_CANCELLED = "cancelled"


def log_dir() -> str:
    """Directory holding the daily Web IQ search logs."""
    return daily_log_dir("webiq")


def record_search_to_file(entry: Dict[str, Any]) -> None:
    """Append one Web IQ REST or body-free MCP record to today's log file.

    Recording must never break a request that already succeeded, so disk
    failures are reported and swallowed.
    """
    try:
        from ...state import state
        if not getattr(state, "log_webiq_requests", True):
            return
        append_daily_jsonl("webiq", entry)
    except Exception as exc:
        print(f"[WebIQ Logging] Failed to append search record: {exc}")
