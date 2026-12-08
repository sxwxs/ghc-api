from datetime import datetime
import json
import os
import platform
import time
from typing import Any, Dict, List, Optional, Tuple


from .config import model_mappings
from .state import state


def get_client_ip(request) -> str:
    """Extract the client IP from a Flask request, honoring common proxy headers.

    X-Forwarded-For is preferred, but a second proxy layer can overwrite it with a
    loopback address (e.g. nginx using $remote_addr). When XFF is loopback, fall
    back to X-Real-IP, which carries the genuine client address in that setup.
    """
    forwarded_for = request.headers.get("X-Forwarded-For")
    if forwarded_for:
        client = forwarded_for.split(",")[0].strip()
        if client and not client.startswith("127."):
            return client
    real_ip = request.headers.get("X-Real-IP")
    if real_ip:
        return real_ip.strip()
    return request.remote_addr or "unknown"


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


def get_config_dir():
    """Get the config directory path based on an override or the OS default."""
    override = os.environ.get("GHC_API_CONFIG_DIR")
    if override:
        return os.path.abspath(os.path.expanduser(os.path.expandvars(override)))
    if platform.system() == "Windows":
        return os.path.expandvars("%APPDATA%/ghc-api")
    return os.path.expanduser("~/.ghc-api")


def print_model_mappings():
    """Print the loaded model mappings"""
    print("\n" + "=" * 60)
    print("Model Name Mappings")
    print("=" * 60)

    if model_mappings.exact_mappings:
        print("\nExact Mappings:")
        for source, target in model_mappings.exact_mappings.items():
            print(f"  {source} -> {target}")
    else:
        print("\nExact Mappings: (none)")

    if model_mappings.prefix_mappings:
        print("\nPrefix Mappings:")
        for prefix, target in model_mappings.prefix_mappings.items():
            print(f"  {prefix}* -> {target}")
    else:
        print("\nPrefix Mappings: (none)")

    print("=" * 60 + "\n")


def print_available_models():
    """Print all available models with their info"""
    if not state.models or not state.models.get("data"):
        print("No models available yet.")
        return

    print("\n" + "=" * 60)
    print("Available Models")
    print("=" * 60)

    models_data = state.models.get("data", [])
    for model in models_data:
        model_id = model.get("id", "unknown")
        # model_name = model.get("name", model_id)
        capabilities = model.get("capabilities", {})
        preview = model.get("preview", False)
        vendor = model.get("vendor", "unknown")
        supported_endpoints = model.get("supported_endpoints", [])

        # Extract model info
        max_input_tokens = capabilities.get("limits", {}).get("max_prompt_tokens", 0)
        if max_input_tokens >= 1000:
            max_input_tokens = f"{max_input_tokens // 1000}K"
        max_output_tokens = capabilities.get("limits", {}).get("max_output_tokens", 0)
        if max_output_tokens >= 1000:
            max_output_tokens = f"{max_output_tokens // 1000}K"
        max_context_window_tokens = capabilities.get("limits", {}).get("max_context_window_tokens", 0)
        if max_context_window_tokens >= 1000:
            max_context_window_tokens = f"{max_context_window_tokens // 1000}K"

        supports_vision = capabilities.get("supports", {}).get("vision", False)
        supports_tool_calls = capabilities.get("supports", {}).get("tool_calls", False)
        supports_anthropic_api = "/v1/messages" in supported_endpoints

        flags = []
        if supports_vision:
            flags.append("Vision")
        if supports_tool_calls:
            flags.append("Tool")
        if supports_anthropic_api:
            flags.append("Anthropic")
        if preview:
            flags.append("Preview")

        flags_str = ",".join(flags) if flags else ""
        print(f"{model_id:30}\tctx: {max_context_window_tokens} in: {max_input_tokens or 'N/A'}\t out: {max_output_tokens or 'N/A'}\t[{vendor}] ({flags_str})")
    print("\n" + "=" * 60 + "\n")


# ============================================================================
# Orphaned Tool Result Handling
# ============================================================================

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


# Re-exports moved into focused ghc_api.lib modules:
from .lib.encrypted_content import (  # noqa: E402, F401
    is_encrypted_content_error,
    is_encrypted_content_parse_error,
    remove_encrypted_content_items,
    responses_usage_counts,
)
from .lib.image_trim import (  # noqa: E402, F401
    trim_excess_anthropic_images,
    trim_excess_chat_images,
    trim_excess_responses_images,
)
from .lib.orphaned_tools import (  # noqa: E402, F401
    extract_orphaned_tool_use_ids,
    is_orphaned_tool_result_error,
    remove_orphaned_tool_results,
)
