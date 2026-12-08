"""Shared request-log / cache record helpers for LLM paths."""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

from ..cache import cache


def build_record(
    *,
    request_headers: Optional[Dict],
    client_ip: Optional[str],
    original_request_body: Any,
    request_body: Any,
    model: str,
    translated_model: str,
    endpoint: str,
    request_size: int,
    user_id: str = "anonymous",
    response_body: Any = None,
    status_code: Optional[int] = None,
    response_size: int = 0,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_creation_input_tokens: int = 0,
    cache_read_input_tokens: int = 0,
    duration: Optional[float] = None,
    start_time: Optional[float] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble the standard dict expected by ``cache.add_request`` / ``start_request``."""
    rec: Dict[str, Any] = {
        "request_headers": request_headers,
        "client_ip": client_ip,
        "original_request_body": original_request_body,
        "request_body": request_body,
        "model": model,
        "translated_model": translated_model if translated_model != model else None,
        "endpoint": endpoint,
        "request_size": request_size,
        "user_id": user_id,
    }
    if status_code is not None:
        rec["status_code"] = status_code
        rec["response_body"] = response_body
        rec["response_size"] = response_size
        rec["input_tokens"] = input_tokens
        rec["output_tokens"] = output_tokens
        if cache_creation_input_tokens:
            rec["cache_creation_input_tokens"] = cache_creation_input_tokens
        if cache_read_input_tokens:
            rec["cache_read_input_tokens"] = cache_read_input_tokens
        if duration is None and start_time is not None:
            duration = round(time.time() - start_time, 2)
        if duration is not None:
            rec["duration"] = duration
    elif start_time is not None:
        rec["started_at"] = start_time
    if extra:
        rec.update(extra)
    return rec


def record_request(request_id: str, **kwargs) -> Dict[str, Any]:
    """Build and store one completed request record in ``cache``."""
    rec = build_record(**kwargs)
    cache.add_request(request_id, rec)
    return rec
