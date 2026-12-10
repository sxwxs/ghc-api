"""Prompt image helpers: vision detection and opt-in oldest-image trimming
for models with a ``max_prompt_images`` limit."""

from typing import Any, Dict, List, Optional, Tuple


def anthropic_messages_have_vision(messages: Any, include_document: bool = False) -> bool:
    """True when Anthropic messages carry an image (or a document, if asked),
    including inside ``tool_result`` content."""
    if not isinstance(messages, list):
        return False
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            block_type = block.get("type")
            if block_type == "image" or (include_document and block_type == "document"):
                return True
            if block_type == "tool_result":
                nested = block.get("content")
                if isinstance(nested, list):
                    for part in nested:
                        if not isinstance(part, dict):
                            continue
                        part_type = part.get("type")
                        if part_type == "image" or (include_document and part_type == "document"):
                            return True
    return False


def _excess_image_placeholder(max_images: int) -> str:
    return (
        f"[Earlier image omitted by ghc-api to stay within the model's "
        f"{max_images}-image limit]"
    )


def trim_excess_chat_images(payload: Dict[str, Any], max_images: int) -> Tuple[Dict[str, Any], int]:
    """Replace the oldest excess ``image_url`` blocks in Chat Completions messages.

    Returns ``(updated_payload, trimmed_count)`` without mutating the input
    payload when trimming occurs.
    """
    if not isinstance(payload, dict) or not isinstance(max_images, int) or max_images <= 0:
        return payload, 0
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return payload, 0

    positions: List[Tuple[int, int]] = []
    for msg_idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part_idx, part in enumerate(content):
            if isinstance(part, dict) and part.get("type") == "image_url":
                positions.append((msg_idx, part_idx))

    excess = len(positions) - max_images
    if excess <= 0:
        return payload, 0

    to_drop = set(positions[:excess])
    placeholder = {"type": "text", "text": _excess_image_placeholder(max_images)}
    new_messages: List[Any] = []
    for msg_idx, msg in enumerate(messages):
        if not isinstance(msg, dict) or not isinstance(msg.get("content"), list):
            new_messages.append(msg)
            continue
        content = msg["content"]
        if not any((msg_idx, part_idx) in to_drop for part_idx in range(len(content))):
            new_messages.append(msg)
            continue
        new_content = [
            dict(placeholder) if (msg_idx, part_idx) in to_drop else part
            for part_idx, part in enumerate(content)
        ]
        new_messages.append({**msg, "content": new_content})

    return {**payload, "messages": new_messages}, excess


def trim_excess_responses_images(payload: Dict[str, Any], max_images: int) -> Tuple[Dict[str, Any], int]:
    """Replace the oldest excess ``input_image`` blocks in Responses ``input`` items.

    Handles ``input_image`` blocks nested inside message ``content`` lists,
    tool-output ``output`` lists, or appearing directly as top-level ``input``
    items. Returns ``(updated_payload, trimmed_count)`` without mutating input.
    """
    if not isinstance(payload, dict) or not isinstance(max_images, int) or max_images <= 0:
        return payload, 0
    items = payload.get("input")
    if not isinstance(items, list):
        return payload, 0

    positions: List[Tuple[int, Optional[str], Optional[int]]] = []
    for item_idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        if item.get("type") == "input_image":
            positions.append((item_idx, None, None))
            continue
        for field in ("content", "output"):
            blocks = item.get(field)
            if isinstance(blocks, list):
                for part_idx, part in enumerate(blocks):
                    if isinstance(part, dict) and part.get("type") == "input_image":
                        positions.append((item_idx, field, part_idx))

    excess = len(positions) - max_images
    if excess <= 0:
        return payload, 0

    to_drop = set(positions[:excess])
    placeholder_text = _excess_image_placeholder(max_images)
    new_items: List[Any] = []
    for item_idx, item in enumerate(items):
        if not isinstance(item, dict):
            new_items.append(item)
            continue
        if (item_idx, None, None) in to_drop:
            new_items.append({"type": "input_text", "text": placeholder_text})
            continue
        updated_item = None
        for field in ("content", "output"):
            blocks = item.get(field)
            if not isinstance(blocks, list):
                continue
            if not any((item_idx, field, part_idx) in to_drop for part_idx in range(len(blocks))):
                continue
            block_type = "input_text" if field == "content" else "output_text"
            new_blocks = [
                {"type": block_type, "text": placeholder_text}
                if (item_idx, field, part_idx) in to_drop
                else part
                for part_idx, part in enumerate(blocks)
            ]
            if updated_item is None:
                updated_item = dict(item)
            updated_item[field] = new_blocks
        new_items.append(updated_item if updated_item is not None else item)

    return {**payload, "input": new_items}, excess


def trim_excess_anthropic_images(payload: Dict[str, Any], max_images: int) -> Tuple[Dict[str, Any], int]:
    """Replace the oldest excess ``image`` blocks in Anthropic ``messages``.

    Handles top-level message ``content`` blocks as well as images nested inside
    ``tool_result`` ``content`` lists. Returns ``(updated_payload, trimmed_count)``
    without mutating the input payload.
    """
    if not isinstance(payload, dict) or not isinstance(max_images, int) or max_images <= 0:
        return payload, 0
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return payload, 0

    positions: List[Tuple[int, int, Optional[int]]] = []
    for msg_idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for block_idx, block in enumerate(content):
            if not isinstance(block, dict):
                continue
            block_type = block.get("type")
            if block_type == "image":
                positions.append((msg_idx, block_idx, None))
            elif block_type == "tool_result" and isinstance(block.get("content"), list):
                for sub_idx, sub in enumerate(block["content"]):
                    if isinstance(sub, dict) and sub.get("type") == "image":
                        positions.append((msg_idx, block_idx, sub_idx))

    excess = len(positions) - max_images
    if excess <= 0:
        return payload, 0

    to_drop = set(positions[:excess])
    placeholder = {"type": "text", "text": _excess_image_placeholder(max_images)}
    new_messages: List[Any] = []
    for msg_idx, msg in enumerate(messages):
        if not isinstance(msg, dict) or not isinstance(msg.get("content"), list):
            new_messages.append(msg)
            continue
        content = msg["content"]
        msg_changed = False
        new_content: List[Any] = []
        for block_idx, block in enumerate(content):
            if (msg_idx, block_idx, None) in to_drop:
                new_content.append(dict(placeholder))
                msg_changed = True
                continue
            if (
                isinstance(block, dict)
                and block.get("type") == "tool_result"
                and isinstance(block.get("content"), list)
            ):
                sub_blocks = block["content"]
                if any((msg_idx, block_idx, sub_idx) in to_drop for sub_idx in range(len(sub_blocks))):
                    new_sub = [
                        dict(placeholder) if (msg_idx, block_idx, sub_idx) in to_drop else sub
                        for sub_idx, sub in enumerate(sub_blocks)
                    ]
                    new_content.append({**block, "content": new_sub})
                    msg_changed = True
                    continue
            new_content.append(block)
        new_messages.append({**msg, "content": new_content} if msg_changed else msg)

    return {**payload, "messages": new_messages}, excess
