"""OpenAI Responses request helpers shared by Responses-targeted paths."""

from typing import Dict


def is_gpt_model(model_id: str) -> bool:
    return isinstance(model_id, str) and model_id.lower().startswith("gpt-")


def filter_responses_web_search_tools(payload: Dict, model_id: str, request_id: str) -> None:
    """Remove unsupported Responses tools before forwarding to Copilot."""
    gpt = is_gpt_model(model_id)

    tools = payload.get("tools")
    if not isinstance(tools, list):
        return

    filtered_tools = []
    removed_counts: Dict[str, int] = {}
    for tool in tools:
        tool_type = tool.get("type") if isinstance(tool, dict) else None
        if tool_type == "image_generation" or (tool_type == "web_search" and not gpt):
            removed_counts[tool_type] = removed_counts.get(tool_type, 0) + 1
            continue
        filtered_tools.append(tool)

    if removed_counts:
        payload["tools"] = filtered_tools
        removed_tools = ", ".join(
            f"{count} '{tool_type}'" for tool_type, count in sorted(removed_counts.items())
        )
        print(f"Removed unsupported tool(s) {removed_tools} from payload for request {request_id}")


def normalize_responses_tool_descriptions(payload: Dict) -> int:
    """Replace blank descriptions in Responses API tool declarations.

    Codex can include incremental ``additional_tools`` input items whose
    namespace description is an empty string.  The Copilot Responses endpoint
    rejects an explicitly empty description, including in historical input
    items, so give only those blank fields a small, deterministic fallback.
    Descriptions that are absent or already contain text are left untouched.
    """
    normalized_count = 0

    def normalize_tools(tools) -> None:
        nonlocal normalized_count
        if not isinstance(tools, list):
            return

        for tool in tools:
            if not isinstance(tool, dict):
                continue

            description = tool.get("description")
            if isinstance(description, str) and not description.strip():
                name = tool.get("name")
                if not isinstance(name, str) or not name.strip():
                    name = "unnamed"
                if tool.get("type") == "namespace":
                    tool["description"] = f"Tools in the {name} namespace."
                else:
                    tool["description"] = f"Tool: {name}."
                normalized_count += 1

            normalize_tools(tool.get("tools"))

    normalize_tools(payload.get("tools"))
    input_items = payload.get("input")
    if isinstance(input_items, list):
        for item in input_items:
            if isinstance(item, dict):
                normalize_tools(item.get("tools"))

    return normalized_count
