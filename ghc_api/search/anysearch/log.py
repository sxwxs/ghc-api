"""Daily AnySearch audit records. Callers must supply only sanitized responses."""

from ...lib.audit_log import append_daily_jsonl


def record_search_to_file(entry: dict) -> None:
    from ...state import state

    if not state.log_anysearch_requests:
        return
    try:
        append_daily_jsonl("anysearch", entry)
    except Exception:
        # Do not interpolate exceptions: even a logging failure must not expose
        # a response, key, or private filesystem path.
        print("[AnySearch] Failed to append audit record")
