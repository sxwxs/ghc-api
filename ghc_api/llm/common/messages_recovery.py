"""Recovery steps for Anthropic Messages requests that Copilot rejects.

- Web search fallback: run Anthropic's ``web_search`` tool through an external
  search service when Copilot does not support it.
- Orphaned ``tool_result`` cleanup: drop tool results whose ``tool_use`` is gone.
"""

import json
from typing import Any, Dict, List

import requests


def is_web_search_unsupported_error(status_code: int, response_text: str) -> bool:
    """Return True if the backend response indicates web_search is unsupported."""
    if status_code not in (400, 422):
        return False
    text_lower = response_text.lower()
    return "web search" in text_lower and ("unsupported" in text_lower or "not supported" in text_lower)


def has_web_search_tool(payload: Dict) -> bool:
    """Return True if the payload contains any web_search-type tool."""
    for tool in payload.get("tools") or []:
        tool_type = tool.get("type", "")
        if isinstance(tool_type, str) and tool_type.startswith("web_search"):
            return True
    return False


def extract_search_query(payload: Dict) -> str:
    """Extract a search query from the last user message."""
    for msg in reversed(payload.get("messages", [])):
        if msg.get("role") != "user":
            continue
        content = msg.get("content", "")
        if isinstance(content, str):
            return content[:200].strip()
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    parts.append(block.get("text", ""))
            text = " ".join(parts).strip()
            return text[:200]
    return ""


def call_search_proxy(query: str, endpoint: str, limit: int = 5) -> List[Dict[str, Any]]:
    """Call the external search proxy and return a list of result dicts."""
    if not query or not endpoint:
        return []
    endpoint = endpoint.rstrip("/")
    try:
        resp = requests.get(
            f"{endpoint}/search",
            params={"keyword": query, "limit": limit},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        return data.get("results", [])
    except Exception as e:
        print(f"[WebSearch] Search proxy call failed: {type(e).__name__}: {e}")
        return []


def format_search_results(query: str, results: List[Dict[str, Any]]) -> str:
    """Format search results as a readable text block."""
    if not results:
        return f'[Web Search Results]\nNo results found for "{query}".'

    lines = [
        "[Web Search Results]",
        f'Search results for "{query}":',
        "",
    ]
    for i, r in enumerate(results, 1):
        lines.append(f"{i}. {r.get('title', 'Untitled')}")
        if r.get("link"):
            lines.append(f"   URL: {r['link']}")
        if r.get("description"):
            lines.append(f"   {r['description']}")
        lines.append("")
    return "\n".join(lines)


def inject_search_results_into_payload(payload: Dict, search_results_text: str) -> Dict:
    """Return a new payload with search results injected into the system field."""
    system = payload.get("system")

    if system is None:
        new_system = [{"type": "text", "text": search_results_text}]
    elif isinstance(system, str):
        new_system = system + "\n\n" + search_results_text
    elif isinstance(system, list):
        new_system = list(system) + [{"type": "text", "text": search_results_text}]
    else:
        new_system = [{"type": "text", "text": search_results_text}]

    return {**payload, "system": new_system}


def remove_web_search_tools(payload: Dict) -> Dict:
    """Return a new payload with web_search tools removed."""
    tools = payload.get("tools")
    if not tools:
        return payload

    filtered = [t for t in tools if not (isinstance(t.get("type", ""), str) and t["type"].startswith("web_search"))]

    new_payload = dict(payload)
    if filtered:
        new_payload["tools"] = filtered
    else:
        new_payload.pop("tools", None)

    tool_choice = new_payload.get("tool_choice")
    choice_type = tool_choice.get("type", "") if isinstance(tool_choice, dict) else ""
    choice_name = tool_choice.get("name", "") if isinstance(tool_choice, dict) else ""
    if (not filtered or
            (isinstance(choice_type, str) and choice_type.startswith("web_search")) or
            choice_name == "web_search"):
        new_payload.pop("tool_choice", None)
    return new_payload


def apply_web_search_fallback(payload: Dict, endpoint: str) -> Dict:
    """Orchestrate the full web search fallback: search, inject results, remove tools."""
    from ...analytics.counters import counters
    counters.incr("mod.web_search_fallback")
    query = extract_search_query(payload)
    print(f"[WebSearch] Extracted search query: {query!r}")

    results = call_search_proxy(query, endpoint)
    print(f"[WebSearch] Got {len(results)} search results")

    formatted = format_search_results(query, results)
    payload = inject_search_results_into_payload(payload, formatted)
    payload = remove_web_search_tools(payload)
    return payload


def extract_orphaned_tool_use_ids(error_response: str) -> List[str]:
    """
    Extract orphaned tool_use_id(s) from an Anthropic error response.

    Error format example:
    {"error":{"message":"{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",
    \"message\":\"messages.0.content.0: unexpected `tool_use_id` found in `tool_result` blocks: toolu_xxx.
    Each `tool_result` block must have a corresponding `tool_use` block in the previous message.\"}}"}}
    """
    orphaned_ids = []

    # Look for the specific error pattern without regex
    # Pattern: "unexpected `tool_use_id` found in `tool_result` blocks: <id>"
    marker = "unexpected `tool_use_id` found in `tool_result` blocks: "
    start_idx = error_response.find(marker)
    if start_idx != -1:
        start_idx += len(marker)
        # Find the end of the ID (ends with period, space, quote, or backslash)
        end_idx = start_idx
        while end_idx < len(error_response):
            char = error_response[end_idx]
            if char in ". \"'\\\n":
                break
            end_idx += 1
        tool_id = error_response[start_idx:end_idx].strip()
        if tool_id:
            orphaned_ids.append(tool_id)

    # Fallback: find all toolu_ prefixed IDs in the error
    if not orphaned_ids:
        search_str = error_response
        prefix = "toolu_"
        while prefix in search_str:
            idx = search_str.find(prefix)
            # Extract the ID (alphanumeric, underscore, hyphen)
            end_idx = idx + len(prefix)
            while end_idx < len(search_str):
                char = search_str[end_idx]
                if char.isalnum() or char in "_-":
                    end_idx += 1
                else:
                    break
            tool_id = search_str[idx:end_idx]
            if tool_id and tool_id not in orphaned_ids:
                orphaned_ids.append(tool_id)
            search_str = search_str[end_idx:]

    return orphaned_ids


def remove_orphaned_tool_results(messages: List[Dict], orphaned_ids: List[str]) -> List[Dict]:
    """
    Remove tool_result blocks with orphaned tool_use_ids from messages.

    This modifies the messages to remove tool_result blocks that don't have
    a corresponding tool_use block in a previous assistant message.
    """
    if not orphaned_ids:
        return messages

    from ...analytics.counters import counters
    counters.incr("mod.orphaned_tool_cleanup")
    orphaned_set = set(orphaned_ids)
    cleaned_messages = []

    for msg in messages:
        if msg.get("role") != "user":
            cleaned_messages.append(msg)
            continue

        content = msg.get("content")
        if not isinstance(content, list):
            cleaned_messages.append(msg)
            continue

        # Filter out orphaned tool_result blocks
        cleaned_content = []
        removed_count = 0
        for block in content:
            if block.get("type") == "tool_result":
                tool_use_id = block.get("tool_use_id", "")
                if tool_use_id in orphaned_set:
                    print(f"[Tool Result Cleanup] Removing orphaned tool_result with id: {tool_use_id}")
                    removed_count += 1
                    continue
            cleaned_content.append(block)

        if removed_count > 0:
            if cleaned_content:
                # Keep the message with remaining content
                cleaned_msg = dict(msg)
                cleaned_msg["content"] = cleaned_content
                cleaned_messages.append(cleaned_msg)
            # If no content left, skip the message entirely
        else:
            cleaned_messages.append(msg)

    return cleaned_messages


def is_orphaned_tool_result_error(status_code: int, response_text: str) -> bool:
    """Check if the error is about orphaned tool_result blocks"""
    if status_code != 400:
        return False
    return "tool_use_id" in response_text and "tool_result" in response_text


def is_invalid_tool_call_format_error(status_code: int, response_text: str) -> bool:
    """Return True if the upstream returned HTTP 400 invalid_tool_call_format."""
    if status_code != 400 or not response_text:
        return False
    try:
        parsed = json.loads(response_text)
    except (ValueError, TypeError):
        return False
    if not isinstance(parsed, dict):
        return False
    error = parsed.get("error")
    if isinstance(error, dict) and error.get("code") == "invalid_tool_call_format":
        return True
    return parsed.get("code") == "invalid_tool_call_format"


def find_orphaned_tool_use_ids(messages: List[Dict]) -> List[str]:
    """Return orphaned tool_result tool_use_ids that have no earlier assistant tool_use."""
    if not isinstance(messages, list):
        return []

    seen_tool_use_ids = set()
    orphaned_ids: List[str] = []
    orphaned_set = set()

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        if role == "assistant":
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    tool_id = block.get("id")
                    if isinstance(tool_id, str) and tool_id:
                        seen_tool_use_ids.add(tool_id)
        elif role == "user":
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    tool_use_id = block.get("tool_use_id")
                    if (
                        isinstance(tool_use_id, str)
                        and tool_use_id
                        and tool_use_id not in seen_tool_use_ids
                        and tool_use_id not in orphaned_set
                    ):
                        orphaned_set.add(tool_use_id)
                        orphaned_ids.append(tool_use_id)

    return orphaned_ids
