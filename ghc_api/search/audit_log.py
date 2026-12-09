"""Shared daily JSONL audit log helper (used by search proxies)."""

import json
import os
from datetime import datetime
from typing import Any, Dict

from ..storage.file_logging import append_jsonl_line


def daily_log_dir(subdir: str) -> str:
    from ..settings import get_config_dir

    return os.path.join(get_config_dir(), subdir)


def format_jsonl_line(entry: Dict[str, Any]) -> str:
    return json.dumps(entry, ensure_ascii=False, default=str) + "\n"


def append_daily_jsonl(subdir: str, entry: Dict[str, Any]) -> None:
    """Append one JSONL record to ``<config_dir>/<subdir>/YYYY-MM-DD.jl``."""
    directory = daily_log_dir(subdir)
    os.makedirs(directory, exist_ok=True)
    daily_file = os.path.join(directory, f"{datetime.now():%Y-%m-%d}.jl")
    append_jsonl_line(daily_file, format_jsonl_line(entry))
