"""Tests for Anthropic-to-OpenAI translation of tool_result blocks and tool schemas."""

from ghc_api.llm.paths.messages_via_chat.handler import _anthropic_messages_have_vision
from ghc_api.llm.paths.messages_via_chat.bridge import (
    normalize_tool_parameters_schema,
    translate_anthropic_to_openai,
    translate_tool_result_content,
)


def test_tool_result_image_base64_translated_to_image_url():
    payload = {
        "model": "gemini-4-neon",
        "max_tokens": 128,
        "messages": [
            {"role": "user", "content": "read image"},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "call_1",
                        "name": "Read",
                        "input": {"file_path": "a.png"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "call_1",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": "AAAA",
                                },
                            }
                        ],
                    }
                ],
            },
        ],
    }

    translated = translate_anthropic_to_openai(payload)
    tool_msgs = [m for m in translated["messages"] if m["role"] == "tool"]
    assert len(tool_msgs) == 1
    assert tool_msgs[0]["tool_call_id"] == "call_1"
    assert tool_msgs[0]["content"] == [
        {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,AAAA"},
        }
    ]
    assert _anthropic_messages_have_vision(payload["messages"]) is True


def test_tool_result_mixed_text_and_url_image():
    content = translate_tool_result_content(
        [
            {"type": "text", "text": "preview:"},
            {
                "type": "image",
                "source": {"type": "url", "url": "https://example.com/a.png"},
            },
        ]
    )
    assert content == [
        {"type": "text", "text": "preview:"},
        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
    ]


def test_tool_result_tool_reference_converted_to_text():
    content = translate_tool_result_content(
        [
            {"type": "tool_reference", "tool_name": "mcp__t3-code__t3_thread_read"},
        ]
    )
    assert content == "Loaded tool: mcp__t3-code__t3_thread_read"


def test_tool_result_text_blocks_joined_to_string():
    content = translate_tool_result_content(
        [
            {"type": "text", "text": "line 1"},
            {"type": "text", "text": "line 2"},
        ]
    )
    assert content == "line 1\n\nline 2"


def test_tool_parameters_schema_adds_empty_properties_for_object():
    raw = {
        "type": "object",
        "properties": {
            "nested": {"type": "object", "additionalProperties": False},
            "nullable_nested": {"type": ["object", "null"]},
        },
        "additionalProperties": False,
    }
    normalized = normalize_tool_parameters_schema(raw)
    assert normalized["properties"]["nested"] == {
        "type": "object",
        "additionalProperties": False,
        "properties": {},
    }
    assert normalized["properties"]["nullable_nested"] == {
        "type": ["object", "null"],
        "properties": {},
    }
    # Original nested dicts should not be mutated
    assert "properties" not in raw["properties"]["nested"]

    root_only = {"type": "object", "additionalProperties": False}
    assert normalize_tool_parameters_schema(root_only) == {
        "type": "object",
        "additionalProperties": False,
        "properties": {},
    }
    assert "properties" not in root_only


def test_tool_parameters_schema_moves_array_enum_into_items():
    raw = {
        "type": "object",
        "properties": {
            "priorities": {
                "type": ["array", "null"],
                "enum": [0, 1, 2, 3],
                "items": {"type": "integer"},
            },
            "already_on_items": {
                "type": "array",
                "enum": ["a", "b"],
                "items": {"type": "string", "enum": ["a", "b", "c"]},
            },
            "whole_array_enum": {
                "type": "array",
                "enum": [["a"], ["b"]],
                "items": {"type": "string"},
            },
        },
    }
    normalized = normalize_tool_parameters_schema(raw)
    assert normalized["properties"]["priorities"] == {
        "type": ["array", "null"],
        "items": {"type": "integer", "enum": [0, 1, 2, 3]},
    }
    assert normalized["properties"]["already_on_items"] == {
        "type": "array",
        "items": {"type": "string", "enum": ["a", "b", "c"]},
    }
    # Enum of whole arrays must not be copied into scalar items.enum
    assert normalized["properties"]["whole_array_enum"] == {
        "type": "array",
        "items": {"type": "string"},
    }
    # Original schema is untouched
    assert raw["properties"]["priorities"]["enum"] == [0, 1, 2, 3]
    assert "enum" not in raw["properties"]["priorities"]["items"]


def test_tool_parameters_schema_normalizes_object_union_without_properties():
    raw = {
        "type": "object",
        "properties": {
            "filters": {
                "type": ["array", "null"],
                "items": {
                    "type": ["object", "null"],
                    "required": ["kind"],
                    "anyOf": [
                        {
                            "properties": {
                                "kind": {"const": "alpha"},
                                "limit": {"type": ["integer", "null"]},
                            },
                            "required": ["limit"],
                        },
                        {
                            "properties": {
                                "kind": {"const": "beta"},
                            },
                        },
                    ],
                },
            },
            # Must stay untouched: node declares properties + anyOf constraint
            "at_least_one": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "title": {"type": "string"},
                },
                "anyOf": [
                    {"required": ["id"]},
                    {"required": ["title"]},
                ],
            },
            # Must stay untouched: non-object union
            "label": {
                "type": "string",
                "anyOf": [{"minLength": 1}, {"const": ""}],
            },
            # Property names that match JSON Schema keywords are not treated as schema nodes
            "type": {"type": "string"},
            "enum": {"type": "integer"},
        },
    }
    normalized = normalize_tool_parameters_schema(raw)

    filter_item = normalized["properties"]["filters"]["items"]
    assert "type" not in filter_item
    assert "required" not in filter_item
    assert filter_item["anyOf"] == [
        {
            "type": "object",
            "properties": {
                "kind": {"const": "alpha"},
                "limit": {"type": ["integer", "null"]},
            },
            "required": ["limit", "kind"],
        },
        {
            "type": "object",
            "properties": {
                "kind": {"const": "beta"},
            },
            "required": ["kind"],
        },
        {"type": "null"},
    ]
    assert normalized["properties"]["at_least_one"] == raw["properties"]["at_least_one"]
    assert normalized["properties"]["label"] == raw["properties"]["label"]
    assert normalized["properties"]["type"] == {"type": "string"}
    assert normalized["properties"]["enum"] == {"type": "integer"}
    # Original nested schema is untouched
    assert raw["properties"]["filters"]["items"]["type"] == ["object", "null"]
    assert raw["properties"]["filters"]["items"]["required"] == ["kind"]


def test_translate_tools_normalizes_schema_and_skips_tool_search_builtin():
    payload = {
        "model": "gemini-4-neon",
        "max_tokens": 64,
        "tools": [
            {"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"},
            {
                "name": "mcp__t3-code__t3_worktree_status",
                "description": "Status",
                "input_schema": {"type": "object", "additionalProperties": False},
            },
            {
                "name": "Read",
                "description": "Read file",
                "input_schema": {
                    "type": "object",
                    "properties": {"file_path": {"type": "string"}},
                },
            },
        ],
        "messages": [{"role": "user", "content": "hi"}],
    }

    translated = translate_anthropic_to_openai(payload)
    assert len(translated["tools"]) == 2
    assert translated["tools"][0]["function"]["name"] == "mcp__t3-code__t3_worktree_status"
    assert translated["tools"][0]["function"]["parameters"] == {
        "type": "object",
        "additionalProperties": False,
        "properties": {},
    }
    assert translated["tools"][1]["function"]["name"] == "Read"
    assert translated["tools"][1]["function"]["parameters"]["properties"] == {
        "file_path": {"type": "string"}
    }


def test_vision_detection_handles_nested_tool_result_and_documents():
    msgs_no_vision = [
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "1", "content": "plain text"}],
        }
    ]
    assert _anthropic_messages_have_vision(msgs_no_vision) is False

    msgs_doc = [
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "1",
                    "content": [{"type": "document", "source": {"type": "base64", "data": "AA"}}],
                }
            ],
        }
    ]
    assert _anthropic_messages_have_vision(msgs_doc, include_document=False) is False
    assert _anthropic_messages_have_vision(msgs_doc, include_document=True) is True


def test_mid_conversation_system_and_developer_messages_preserved_for_non_gemini():
    payload = {
        "model": "gpt-4.1",
        "max_tokens": 128,
        "system": "Top-level system prompt.",
        "messages": [
            {"role": "user", "content": "start"},
            {"role": "system", "content": "SessionStart hook output"},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "call_1", "name": "Read", "input": {"file_path": "a.py"}}
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "ok"}],
            },
            {"role": "system", "content": "[SYSTEM NOTIFICATION] Subagent finished"},
            {"role": "system", "content": [{"type": "text", "text": "Part A"}, {"type": "text", "text": "Part B"}]},
            {"role": "developer", "content": "Developer guidance"},
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "With image"},
                    {"type": "image", "source": {"type": "url", "url": "https://example.com/non-gemini.png"}},
                ],
            },
            {"role": "system", "content": ""},
            {"role": "system", "content": "   "},
            {"role": "system", "content": []},
            {"role": "system", "content": [{"type": "text", "text": ""}, {"type": "text", "text": "  "}]},
        ],
    }

    translated = translate_anthropic_to_openai(payload)
    assert translated["messages"] == [
        {"role": "system", "content": "Top-level system prompt."},
        {"role": "user", "content": "start"},
        {"role": "system", "content": "SessionStart hook output"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "Read", "arguments": '{"file_path": "a.py"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
        {"role": "system", "content": "[SYSTEM NOTIFICATION] Subagent finished"},
        {"role": "system", "content": "Part A\n\nPart B"},
        {"role": "system", "content": "Developer guidance"},
        {
            "role": "system",
            "content": [
                {"type": "text", "text": "With image"},
                {"type": "image_url", "image_url": {"url": "https://example.com/non-gemini.png"}},
            ],
        },
    ]


def test_mid_conversation_system_and_developer_messages_wrapped_as_user_for_gemini():
    payload = {
        "model": "gemini-4-neon",
        "max_tokens": 128,
        "system": "Top-level system prompt.",
        "messages": [
            {"role": "user", "content": "start"},
            {"role": "system", "content": "SessionStart hook output"},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "call_1", "name": "Read", "input": {"file_path": "a.py"}}
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "ok"}],
            },
            {"role": "system", "content": "[SYSTEM NOTIFICATION] Subagent finished"},
            {"role": "system", "content": [{"type": "text", "text": "Part A"}, {"type": "text", "text": "Part B"}]},
            {"role": "developer", "content": "Developer guidance"},
            {"role": "system", "content": "<system-reminder>\nAlready wrapped\n</system-reminder>"},
            {"role": "system", "content": "  <system-reminder>Leading space</system-reminder>"},
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "See image"},
                    {"type": "text", "text": "<system-reminder>\nKeep once\n</system-reminder>"},
                    {"type": "text", "text": "   "},
                    {"type": "image", "source": {"type": "url", "url": "https://example.com/gemini.png"}},
                ],
            },
            {"role": "system", "content": ""},
            {"role": "system", "content": "   "},
            {"role": "system", "content": []},
            {"role": "system", "content": [{"type": "text", "text": ""}, {"type": "text", "text": "  "}]},
        ],
    }

    translated = translate_anthropic_to_openai(payload)
    assert translated["messages"] == [
        {"role": "system", "content": "Top-level system prompt."},
        {"role": "user", "content": "start"},
        {"role": "user", "content": "<system-reminder>\nSessionStart hook output\n</system-reminder>"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "Read", "arguments": '{"file_path": "a.py"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
        {"role": "user", "content": "<system-reminder>\n[SYSTEM NOTIFICATION] Subagent finished\n</system-reminder>"},
        {"role": "user", "content": "<system-reminder>\nPart A\n\nPart B\n</system-reminder>"},
        {"role": "user", "content": "<system-reminder>\nDeveloper guidance\n</system-reminder>"},
        {"role": "user", "content": "<system-reminder>\nAlready wrapped\n</system-reminder>"},
        {"role": "user", "content": "  <system-reminder>Leading space</system-reminder>"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "<system-reminder>\nSee image\n</system-reminder>"},
                {"type": "text", "text": "<system-reminder>\nKeep once\n</system-reminder>"},
                {"type": "image_url", "image_url": {"url": "https://example.com/gemini.png"}},
            ],
        },
    ]


def test_mid_conversation_system_messages_apply_remove_filter(monkeypatch):
    from ghc_api.state import state

    monkeypatch.setattr(state, "system_prompt_remove", ["[REMOVE]"])
    base_messages = [
        {"role": "user", "content": "hi"},
        {"role": "system", "content": "keep [REMOVE] this"},
        {"role": "system", "content": "[REMOVE]"},
        {"role": "system", "content": "  [REMOVE]  "},
        {"role": "system", "content": "[REMOVE]<system-reminder>\nkept\n</system-reminder>"},
        {"role": "system", "content": [{"type": "text", "text": "block [REMOVE] text"}]},
        {
            "role": "system",
            "content": [
                {"type": "text", "text": "[REMOVE]"},
                {"type": "image", "source": {"type": "url", "url": "https://example.com/s.png"}},
            ],
        },
    ]

    gemini_translated = translate_anthropic_to_openai(
        {"model": "gemini-4-neon", "max_tokens": 64, "messages": base_messages}
    )
    assert gemini_translated["messages"] == [
        {"role": "user", "content": "hi"},
        {"role": "user", "content": "<system-reminder>\nkeep  this\n</system-reminder>"},
        {"role": "user", "content": "<system-reminder>\nkept\n</system-reminder>"},
        {"role": "user", "content": "<system-reminder>\nblock  text\n</system-reminder>"},
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "https://example.com/s.png"}}],
        },
    ]

    non_gemini_translated = translate_anthropic_to_openai(
        {"model": "gpt-4.1", "max_tokens": 64, "messages": base_messages}
    )
    assert non_gemini_translated["messages"] == [
        {"role": "user", "content": "hi"},
        {"role": "system", "content": "keep  this"},
        {"role": "system", "content": "<system-reminder>\nkept\n</system-reminder>"},
        {"role": "system", "content": "block  text"},
        {
            "role": "system",
            "content": [{"type": "image_url", "image_url": {"url": "https://example.com/s.png"}}],
        },
    ]


def test_mid_conversation_system_reminder_boundary_cases():
    boundary_messages = [
        {"role": "user", "content": "start"},
        # Single canonical block with outer whitespace is not double-wrapped
        {"role": "system", "content": "  <system-reminder>\nCanonical\n</system-reminder>  "},
        # Mixed [wrapped, bare] block list gets an outer wrapper so Bare B is not exposed
        {
            "role": "system",
            "content": [
                {"type": "text", "text": "<system-reminder>A</system-reminder>"},
                {"type": "text", "text": "Bare B"},
            ],
        },
        # Multi-block string with bare middle text gets an outer wrapper
        {
            "role": "system",
            "content": "<system-reminder>A</system-reminder>\nbare middle\n<system-reminder>B</system-reminder>",
        },
        # Prose containing a literal <system-reminder> tag is wrapped once without splitting
        {
            "role": "system",
            "content": "Literal tag <system-reminder>demo</system-reminder> inside prose.",
        },
    ]

    gemini = translate_anthropic_to_openai(
        {"model": "gemini-4-neon", "max_tokens": 64, "messages": boundary_messages}
    )
    assert gemini["messages"] == [
        {"role": "user", "content": "start"},
        {"role": "user", "content": "  <system-reminder>\nCanonical\n</system-reminder>  "},
        {
            "role": "user",
            "content": "<system-reminder>\n<system-reminder>A</system-reminder>\n\nBare B\n</system-reminder>",
        },
        {
            "role": "user",
            "content": (
                "<system-reminder>\n"
                "<system-reminder>A</system-reminder>\nbare middle\n<system-reminder>B</system-reminder>\n"
                "</system-reminder>"
            ),
        },
        {
            "role": "user",
            "content": "<system-reminder>\nLiteral tag <system-reminder>demo</system-reminder> inside prose.\n</system-reminder>",
        },
    ]

    non_gemini = translate_anthropic_to_openai(
        {"model": "gpt-4.1", "max_tokens": 64, "messages": boundary_messages}
    )
    assert non_gemini["messages"] == [
        {"role": "user", "content": "start"},
        {"role": "system", "content": "  <system-reminder>\nCanonical\n</system-reminder>  "},
        {"role": "system", "content": "<system-reminder>A</system-reminder>\n\nBare B"},
        {
            "role": "system",
            "content": "<system-reminder>A</system-reminder>\nbare middle\n<system-reminder>B</system-reminder>",
        },
        {
            "role": "system",
            "content": "Literal tag <system-reminder>demo</system-reminder> inside prose.",
        },
    ]

