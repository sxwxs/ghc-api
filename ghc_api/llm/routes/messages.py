"""Anthropic-compatible API routes (entry point, common rewrites, and path selection).

Per-path implementations live in:
  - ``ghc_api.paths.messages_direct``         (native ``/v1/messages``)
  - ``ghc_api.paths.messages_via_responses``  (``/v1/messages`` -> ``/v1/responses``)
  - ``ghc_api.paths.messages_via_chat``       (``/v1/messages`` -> ``/chat/completions``)"""

import copy
import json
import time
import uuid
from typing import Dict, Optional

import requests
from flask import Blueprint, jsonify, request

from ...analytics.counters import counters
from ...auth.request_info import current_user_id, get_client_ip, redact_auth_headers
from ...copilot import upstream
from ...copilot.chat_conventions import is_chat_reasoning_for
from ...copilot.models import (
    advertises_anthropic_messages_api,
    count_tokens,
    get_model_max_prompt_images,
    is_non_chat_model,
    supported_reasoning_efforts,
    supports_direct_anthropic_api,
    supports_responses_api,
    translate_model_name,
)
from ...state import state
from ..common.image_trim import trim_excess_anthropic_images
from ..common.reasoning_carrier import strip_reasoning_carriers_from_messages_payload
from ..paths.messages_direct.handler import (
    filter_payload_for_copilot,
    get_anthropic_headers,
    handle_direct_anthropic_request,
)
from ..paths.messages_via_chat.bridge import (
    apply_system_prompt_filters,
    apply_tool_result_suffix_filter,
)
from ..paths.messages_via_chat.handler import _anthropic_messages_have_vision, handle_translated_request
from ..paths.messages_via_responses.handler import (
    _anthropic_json_error,
    handle_responses_anthropic_request,
)
from ..paths.messages_via_responses.request_bridge import StrictJSONError, parse_strict_json_bytes


messages_bp = Blueprint("messages", __name__)


def select_path(translated_model: str) -> str:
    """Pick the upstream path for ``/v1/messages``: direct, responses, or chat."""
    if supports_direct_anthropic_api(translated_model):
        return "direct"
    if (
        bool(getattr(state, "anthropic_responses_compat_enabled", False))
        and supports_responses_api(translated_model)
        and not advertises_anthropic_messages_api(translated_model)
    ):
        return "responses"
    return "chat"


@messages_bp.route("/v1/messages", methods=["POST"])
def anthropic_messages():
    """Handle Anthropic messages API"""
    start_time = time.time()
    request_id = str(uuid.uuid4())

    # Capture the exact wire body before Flask normalises JSON. Duplicate keys,
    # non-finite numbers, invalid UTF-8 and trailing data are ambiguous and are
    # rejected rather than silently changed by a permissive parser.
    original_request_raw = request.get_data(cache=True)
    try:
        anthropic_payload = parse_strict_json_bytes(original_request_raw)
    except StrictJSONError as exc:
        return _anthropic_json_error(str(exc), 400)
    if not isinstance(anthropic_payload, dict):
        return _anthropic_json_error("Anthropic request body must be a JSON object", 400)

    upstream.ensure_copilot_token()

    request_headers = redact_auth_headers(dict(request.headers))
    client_ip = get_client_ip(request)
    user_id = current_user_id()

    original_request_body = copy.deepcopy(anthropic_payload)
    original_model = anthropic_payload.get("model", "unknown")

    translated_model = translate_model_name(original_model)
    if translated_model != original_model:
        print(f"[Anthropic API] Model name translated: {original_model} -> {translated_model}")
        anthropic_payload = {**anthropic_payload, "model": translated_model}

    if is_non_chat_model(translated_model):
        return _anthropic_json_error(
            f"Model '{original_model}' is not a chat model. Use its advertised endpoints.", 400
        )

    if getattr(state, "auto_trim_excess_prompt_images", False):
        max_prompt_images = get_model_max_prompt_images(translated_model)
        if max_prompt_images is not None:
            anthropic_payload, trimmed_images = trim_excess_anthropic_images(
                anthropic_payload, max_prompt_images
            )
            if trimmed_images > 0:
                counters.incr("mod.excess_prompt_images_trimmed", trimmed_images)
                print(
                    f"[Anthropic API] Trimmed {trimmed_images} oldest image(s) for model "
                    f"{translated_model} (limit: {max_prompt_images}) on request {request_id}"
                )

    path = select_path(translated_model)

    if path == "direct":
        anthropic_payload, removed_carriers = strip_reasoning_carriers_from_messages_payload(
            anthropic_payload
        )
        if removed_carriers:
            counters.incr("mod.responses_reasoning_carrier_strip", removed_carriers)
            print(
                f"[Anthropic API] Removed {removed_carriers} synthetic Responses "
                f"reasoning carrier block(s) before native Anthropic forwarding"
            )
        anthropic_payload = apply_system_prompt_filters_to_payload(anthropic_payload)
        anthropic_payload = apply_tool_result_suffix_filter_to_payload(anthropic_payload)
        anthropic_payload = translate_thinking_enabled_to_adaptive(anthropic_payload, translated_model)
        anthropic_payload = apply_effort_policy(anthropic_payload, translated_model)
        print(f"[Anthropic API] Using direct Anthropic API path for model: {translated_model}")
        return handle_direct_anthropic_request(
            anthropic_payload, request_id, start_time, original_model, translated_model,
            original_request_body, request_headers, client_ip=client_ip, user_id=user_id,
        )

    if path == "responses":
        anthropic_payload = apply_system_prompt_filters_to_payload(anthropic_payload)
        anthropic_payload = apply_tool_result_suffix_filter_to_payload(anthropic_payload)
        print(f"[Anthropic API] Using Responses compatibility path for model: {translated_model}")
        return handle_responses_anthropic_request(
            anthropic_payload=anthropic_payload,
            request_id=request_id,
            start_time=start_time,
            original_model=original_model,
            translated_model=translated_model,
            original_request_body=original_request_body,
            original_request_raw=original_request_raw,
            request_headers=request_headers,
            client_ip=client_ip,
            user_id=user_id,
        )

    anthropic_payload, removed_carriers = strip_reasoning_carriers_from_messages_payload(
        anthropic_payload,
        keep=lambda signature: is_chat_reasoning_for(signature, translated_model),
    )
    if removed_carriers:
        counters.incr("mod.responses_reasoning_carrier_strip", removed_carriers)
        print(
            f"[Anthropic API] Removed {removed_carriers} synthetic Responses "
            f"reasoning carrier block(s) before OpenAI translation"
        )
    anthropic_payload = apply_system_prompt_filters_to_payload(anthropic_payload)
    anthropic_payload = apply_tool_result_suffix_filter_to_payload(anthropic_payload)
    anthropic_payload = translate_thinking_enabled_to_adaptive(anthropic_payload, translated_model)
    anthropic_payload = apply_effort_policy(anthropic_payload, translated_model)
    print(f"[Anthropic API] Using OpenAI translation path for model: {translated_model}")
    return handle_translated_request(
        anthropic_payload, request_id, start_time, original_model, translated_model,
        original_request_body, request_headers, client_ip=client_ip, user_id=user_id,
    )


def apply_effort_policy(payload: Dict, translated_model: str) -> Dict:
    """Keep output_config.effort only if Copilot reports the model supports
    that exact value; otherwise drop output_config. No value normalization."""
    output_config = payload.get("output_config")
    if not isinstance(output_config, dict):
        return payload
    eff = output_config.get("effort")
    if eff is None:
        return payload

    supported = supported_reasoning_efforts(translated_model)
    if eff in supported:
        return payload  # forward as-is

    print(f"[Effort] Model {translated_model} does not support effort={eff} "
          f"(supported: {sorted(supported) or 'none'}); dropping output_config")
    counters.incr("mod.effort_policy_filter")
    return {k: v for k, v in payload.items() if k != "output_config"}


def translate_thinking_enabled_to_adaptive(payload: Dict, translated_model: str) -> Dict:
    """Translate legacy thinking.type=enabled to the new adaptive protocol when
    the target model only accepts the new one.

    Newer Copilot-served Claude models (Opus 4.7+) reject thinking.type=enabled
    with a 400 ("Use thinking.type.adaptive and output_config.effort"). This shim
    auto-translates so old clients keep working without code changes.

    Trigger: thinking.type=="enabled" AND the model reports a non-empty
    reasoning_effort capability. Models without reasoning_effort are treated as
    old-protocol and pass through unchanged.

    Mapping (budget_tokens -> effort): <4096 low, <16384 medium, >=16384 high.
    xhigh/max are intentionally not auto-selected since not every effort-aware
    model supports them; apply_effort_policy gates the result either way.

    A client-supplied output_config.effort always wins over the mapped value.
    max_tokens is bumped to preserve response headroom that the original
    budget_tokens implied (mirrors adjust_max_tokens_for_thinking, since
    budget_tokens is dropped by this translation).
    """
    thinking = payload.get("thinking")
    if not isinstance(thinking, dict) or thinking.get("type") != "enabled":
        return payload

    if not supported_reasoning_efforts(translated_model):
        return payload

    budget_tokens = thinking.get("budget_tokens") or 0
    if budget_tokens and budget_tokens < 4096:
        mapped_effort = "low"
    elif budget_tokens < 16384:
        mapped_effort = "medium"
    else:
        mapped_effort = "high"

    new_payload = {**payload, "thinking": {"type": "adaptive"}}

    existing_oc = payload.get("output_config")
    if isinstance(existing_oc, dict) and existing_oc.get("effort") is not None:
        print(f"[ThinkingTranslate] {translated_model}: enabled(budget={budget_tokens}) "
              f"-> adaptive; preserving client effort={existing_oc.get('effort')}")
    else:
        merged_oc = dict(existing_oc) if isinstance(existing_oc, dict) else {}
        merged_oc["effort"] = mapped_effort
        new_payload["output_config"] = merged_oc
        print(f"[ThinkingTranslate] {translated_model}: enabled(budget={budget_tokens}) "
              f"-> adaptive + effort={mapped_effort}")

    max_tokens = new_payload.get("max_tokens", 0)
    if budget_tokens and max_tokens <= budget_tokens:
        response_buffer = min(16384, budget_tokens)
        new_max_tokens = budget_tokens + response_buffer
        print(f"[ThinkingTranslate] Adjusted max_tokens: {max_tokens} -> {new_max_tokens} "
              f"(preserving headroom from original budget_tokens={budget_tokens})")
        new_payload["max_tokens"] = new_max_tokens

    counters.incr("mod.thinking_protocol_translate")
    return new_payload


def apply_system_prompt_filters_to_payload(payload: Dict) -> Dict:
    """Apply system prompt filters to Anthropic payload.

    Handles both string and list formats of system prompt.
    - Removes strings specified in state.system_prompt_remove
    - Adds strings specified in state.system_prompt_add (if not already present)
    Returns a new payload with filtered system prompt.
    """
    system = payload.get("system")

    # If no system prompt exists but we have content to add, create one
    if not system:
        if state.system_prompt_add:
            # Create new system prompt with all add strings
            new_system = []
            for add_str in state.system_prompt_add:
                print(f"[Content Filter] Added new system prompt block: {add_str[:50]}{'...' if len(add_str) > 50 else ''}")
                new_system.append({"type": "text", "text": add_str})
                counters.incr("mod.system_prompt_add")
            if new_system:
                return {**payload, "system": new_system}
        return payload

    if isinstance(system, str):
        filtered_system = apply_system_prompt_filters(system)
        if filtered_system != system or state.system_prompt_add:
            for add_str in state.system_prompt_add:
                if add_str not in filtered_system:
                    filtered_system = filtered_system + "\n\n" + add_str
                    counters.incr("mod.system_prompt_add")
                    print(f"[Content Filter] Added to system prompt: {add_str[:50]}{'...' if len(add_str) > 50 else ''}")
            return {**payload, "system": filtered_system}
    elif isinstance(system, list):
        # Handle list format: filter each text block for removals
        new_system = []
        modified = False

        # Collect all text content for checking if add strings exist
        all_text_content = ""
        for block in system:
            if isinstance(block, dict) and block.get("type") == "text":
                all_text_content += block.get("text", "") + "\n"

        # Apply removal filters to each text block
        for block in system:
            if isinstance(block, dict) and block.get("type") == "text":
                original_text = block.get("text", "")
                if original_text.startswith("x-anthropic-billing-header:"):
                    print(f"[Content Filter] Removed billing header block from system prompt: {original_text[:50]}{'...' if len(original_text) > 50 else ''}")
                    modified = True
                    counters.incr("mod.billing_header_removal")
                    continue
                # Only apply removal filters, not additions (we'll handle additions separately)
                filtered_text = original_text
                for remove_str in state.system_prompt_remove:
                    if remove_str in filtered_text:
                        filtered_text = filtered_text.replace(remove_str, "")
                        counters.incr("mod.system_prompt_remove")
                        print(f"[Content Filter] Removed from system prompt: {remove_str[:50]}{'...' if len(remove_str) > 50 else ''}")

                if filtered_text != original_text:
                    modified = True
                    new_system.append({**block, "text": filtered_text})
                else:
                    new_system.append(block)
            else:
                print(f"[Content Filter] Non-text system block passed through without modification. type={block.get('type') if isinstance(block, dict) else type(block)}")
                new_system.append(block)

        # Check if each add string exists in the combined text content
        # If not, add a new text block for it
        for add_str in state.system_prompt_add:
            if add_str not in all_text_content:
                print(f"[Content Filter] Added new system prompt block: {add_str[:50]}{'...' if len(add_str) > 50 else ''}")
                new_system.append({"type": "text", "text": add_str})
                counters.incr("mod.system_prompt_add")
                modified = True

        if modified:
            return {**payload, "system": new_system}

    return payload


def apply_tool_result_suffix_filter_to_payload(payload: Dict) -> Dict:
    """Apply tool result suffix filters to Anthropic payload.

    Removes trailing suffixes from tool_result content in messages.
    Returns a new payload with filtered tool results.
    """
    messages = payload.get("messages", [])
    if not messages:
        return payload

    new_messages = []
    modified = False

    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            new_messages.append(msg)
            continue

        new_content = []
        msg_modified = False

        for block in content:
            if block.get("type") == "tool_result":
                tool_content = block.get("content", "")
                if isinstance(tool_content, str):
                    filtered_content = apply_tool_result_suffix_filter(tool_content)
                    if filtered_content != tool_content:
                        msg_modified = True
                        new_content.append({**block, "content": filtered_content})
                    else:
                        new_content.append(block)
                else:
                    new_content.append(block)
            else:
                new_content.append(block)

        if msg_modified:
            modified = True
            new_messages.append({**msg, "content": new_content})
        else:
            new_messages.append(msg)

    if modified:
        return {**payload, "messages": new_messages}

    return payload


# Seconds. A client waits on this before it can send its turn, so a slow
# Copilot answer is cut short and estimated locally instead.
COUNT_TOKENS_UPSTREAM_TIMEOUT = 15


def _count_tokens_via_copilot(payload: Dict, model_id: str) -> Optional[Dict]:
    """Ask Copilot's ``/v1/messages/count_tokens``; return its body, or None to estimate locally.

    Copilot serves this endpoint for every chat model, not only Claude, and it
    does not cost premium requests. For non-Claude models its number is a
    character-based estimate (about one token per 3.5 characters plus a fixed
    overhead), not a real tokenizer count.
    """
    body = filter_payload_for_copilot({**payload, "model": model_id})
    headers = get_anthropic_headers(_anthropic_messages_have_vision(body.get("messages", [])))
    headers["X-Initiator"] = "agent"
    try:
        response = upstream.post(
            f"{upstream.get_copilot_base_url()}/v1/messages/count_tokens",
            headers=headers, json=body, timeout=COUNT_TOKENS_UPSTREAM_TIMEOUT,
        )
    except requests.RequestException as exc:
        reason = f"request failed: {exc}"
    else:
        try:
            data = response.json() if response.status_code == 200 else None
        except ValueError:
            data = None
        input_tokens = data.get("input_tokens") if isinstance(data, dict) else None
        if isinstance(input_tokens, int) and not isinstance(input_tokens, bool):
            counters.incr("count_tokens.upstream")
            return data
        reason = f"HTTP {response.status_code}: {(response.text or '').strip()[:200]}"
    print(f"[count_tokens] Copilot could not count for {model_id} ({reason}); using local estimate")
    counters.incr("count_tokens.local_fallback")
    return None


@messages_bp.route("/v1/messages/count_tokens", methods=["POST"])
def anthropic_count_tokens():
    """Handle Anthropic token counting API.

    This endpoint counts tokens in the request payload for context window management.
    Copilot answers first; a local tiktoken estimate covers any Copilot failure.
    """
    try:
        upstream.ensure_copilot_token()
        payload = request.get_json()

        model_id = payload.get("model", "")

        # Translate model name (e.g., "claude-opus-4-6" -> "claude-opus-4.4")
        translated_model = translate_model_name(model_id)
        if translated_model != model_id:
            print(f"[count_tokens] Model name translated: {model_id} -> {translated_model}")
            model_id = translated_model

        # Find the model in cached models
        selected_model = None
        if state.models and state.models.get("data"):
            selected_model = next(
                (m for m in state.models["data"] if m.get("id") == model_id),
                None
            )

        if not selected_model:
            print(f"[count_tokens] Model {model_id} not found, returning default token count")
            return jsonify({"input_tokens": 1})

        upstream_count = _count_tokens_via_copilot(payload, model_id)
        if upstream_count is not None:
            return jsonify(upstream_count)

        # Count tokens from system prompt
        total_tokens = 0
        system = payload.get("system")
        if system:
            if isinstance(system, str):
                total_tokens += count_tokens(system, model_id)
            elif isinstance(system, list):
                for block in system:
                    if isinstance(block, dict) and block.get("type") == "text":
                        total_tokens += count_tokens(block.get("text", ""), model_id)

        # Count tokens from messages
        for msg in payload.get("messages", []):
            content = msg.get("content", "")
            if isinstance(content, str):
                total_tokens += count_tokens(content, model_id)
            elif isinstance(content, list):
                for block in content:
                    if block.get("type") == "text":
                        total_tokens += count_tokens(block.get("text", ""), model_id)
                    elif block.get("type") == "tool_result":
                        tool_content = block.get("content", "")
                        if isinstance(tool_content, str):
                            total_tokens += count_tokens(tool_content, model_id)
                    elif block.get("type") == "tool_use":
                        # Count tool input as JSON string
                        tool_input = block.get("input", {})
                        total_tokens += count_tokens(json.dumps(tool_input), model_id)

        # Count tokens from tools definitions
        tools = payload.get("tools", [])
        if tools:
            # Add base overhead for tool use capability (similar to copilot-api-js)
            if model_id.startswith("claude"):
                total_tokens += 346
            elif model_id.startswith("grok"):
                total_tokens += 480

            # Count tool definition tokens
            for tool in tools:
                total_tokens += count_tokens(tool.get("name", ""), model_id)
                total_tokens += count_tokens(tool.get("description", ""), model_id)
                input_schema = tool.get("input_schema", {})
                total_tokens += count_tokens(json.dumps(input_schema), model_id)

        # Apply buffer for non-Anthropic vendors (similar to copilot-api-js)
        vendor = selected_model.get("vendor", "")
        if vendor != "Anthropic":
            if model_id.startswith("grok"):
                total_tokens = int(total_tokens * 1.03)
            else:
                total_tokens = int(total_tokens * 1.05)
        return jsonify({"input_tokens": total_tokens})

    except Exception as e:
        print(f"[count_tokens] Error: {e}")
        return jsonify({"input_tokens": 1})
