import copy
import json
from pathlib import Path
from unittest import mock

import pytest

from support import request_cache_modules
from ghc_api.copilot import upstream as upstream_lib
from ghc_api.copilot.models import get_model_max_prompt_images
from ghc_api.app import create_app
from ghc_api.storage.cache import RequestCache
from ghc_api.analytics.counters import counters
from ghc_api.main import load_config
from ghc_api.llm.routes import messages as anthropic_route
from ghc_api.state import state
from ghc_api.llm.common.image_trim import (
    trim_excess_anthropic_images,
    trim_excess_chat_images,
    trim_excess_responses_images,
)


class _OkJsonResponse:
    status_code = 200
    ok = True

    def __init__(self, body):
        self._body = body
        self.text = json.dumps(body)
        self.content = self.text.encode("utf-8")
        self.headers = {"Content-Type": "application/json"}

    def json(self):
        return self._body

    def close(self):
        pass


def _chat_image(tag: str):
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{tag}"}}


def _responses_image(tag: str):
    return {"type": "input_image", "image_url": f"data:image/png;base64,{tag}"}


def _anthropic_image(tag: str):
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": tag},
    }


def test_trim_excess_chat_images_keeps_newest_and_does_not_mutate_original():
    payload = {
        "model": "gemini-4-neon",
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "m1"}, _chat_image("img1"), _chat_image("img2")]},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": [_chat_image("img3"), _chat_image("img4")]},
        ],
    }
    original = copy.deepcopy(payload)

    trimmed, count = trim_excess_chat_images(payload, max_images=2)

    assert count == 2
    assert payload == original
    first_content = trimmed["messages"][0]["content"]
    assert first_content[0] == {"type": "text", "text": "m1"}
    assert first_content[1]["type"] == "text"
    assert "2-image limit" in first_content[1]["text"]
    assert first_content[2]["type"] == "text"
    assert trimmed["messages"][2]["content"] == [_chat_image("img3"), _chat_image("img4")]


def test_trim_excess_chat_images_noop_at_or_below_limit():
    payload = {
        "model": "gemini-4-neon",
        "messages": [{"role": "user", "content": [_chat_image("img1"), _chat_image("img2")]}],
    }
    trimmed, count = trim_excess_chat_images(payload, max_images=2)
    assert count == 0
    assert trimmed is payload


def test_trim_excess_responses_images_covers_messages_tool_outputs_and_top_level():
    payload = {
        "model": "gpt-6-luna",
        "input": [
            _responses_image("top1"),
            {"role": "user", "content": [_responses_image("msg2"), {"type": "input_text", "text": "hi"}]},
            {"type": "function_call_output", "call_id": "c1", "output": [_responses_image("tool3"), _responses_image("tool4")]},
        ],
    }
    original = copy.deepcopy(payload)

    trimmed, count = trim_excess_responses_images(payload, max_images=2)

    assert count == 2
    assert payload == original
    assert trimmed["input"][0]["type"] == "input_text"
    assert trimmed["input"][1]["content"][0]["type"] == "input_text"
    assert trimmed["input"][1]["content"][1] == {"type": "input_text", "text": "hi"}
    assert trimmed["input"][2]["output"] == [_responses_image("tool3"), _responses_image("tool4")]

    # When a tool output image itself is trimmed, its placeholder uses output_text
    trimmed_one, count_one = trim_excess_responses_images(payload, max_images=1)
    assert count_one == 3
    assert trimmed_one["input"][2]["output"][0]["type"] == "output_text"
    assert trimmed_one["input"][2]["output"][1] == _responses_image("tool4")


def test_trim_excess_anthropic_images_handles_messages_and_tool_results():
    payload = {
        "model": "claude-sonnet-4.6",
        "messages": [
            {"role": "user", "content": [_anthropic_image("a1")]},
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "tu_1",
                        "content": [_anthropic_image("a2"), _anthropic_image("a3")],
                    }
                ],
            },
            {"role": "user", "content": [_anthropic_image("a4")]},
        ],
    }
    original = copy.deepcopy(payload)

    trimmed, count = trim_excess_anthropic_images(payload, max_images=2)

    assert count == 2
    assert payload == original
    assert trimmed["messages"][0]["content"][0]["type"] == "text"
    tool_content = trimmed["messages"][1]["content"][0]["content"]
    assert tool_content[0]["type"] == "text"
    assert tool_content[1] == _anthropic_image("a3")
    assert trimmed["messages"][2]["content"] == [_anthropic_image("a4")]


def test_get_model_max_prompt_images_reads_model_metadata(monkeypatch):
    monkeypatch.setattr(
        state,
        "models",
        {
            "data": [
                {
                    "id": "gemini-4-neon",
                    "capabilities": {"limits": {"vision": {"max_prompt_images": 10}}},
                },
                {
                    "id": "text-only",
                    "capabilities": {"limits": {}},
                },
                {
                    "id": "bad-limit",
                    "capabilities": {"limits": {"vision": {"max_prompt_images": True}}},
                },
            ]
        },
    )
    assert get_model_max_prompt_images("gemini-4-neon") == 10
    assert get_model_max_prompt_images("text-only") is None
    assert get_model_max_prompt_images("bad-limit") is None
    assert get_model_max_prompt_images("missing") is None


def test_chat_completions_route_respects_auto_trim_flag(monkeypatch):
    cache = RequestCache()
    for module in request_cache_modules():
        monkeypatch.setattr(module, "cache", cache)
    monkeypatch.setattr(upstream_lib, "ensure_copilot_token", lambda: None)
    monkeypatch.setattr(upstream_lib, "get_copilot_headers", lambda enable_vision=False: {"Authorization": "Bearer test"})
    monkeypatch.setattr(upstream_lib, "get_copilot_base_url", lambda: "https://copilot.invalid")
    monkeypatch.setattr(
        state,
        "models",
        {
            "data": [
                {
                    "id": "gemini-4-neon",
                    "supported_endpoints": ["/chat/completions"],
                    "capabilities": {"limits": {"vision": {"max_prompt_images": 2}}},
                }
            ]
        },
    )

    body = {
        "model": "gemini-4-neon",
        "stream": False,
        "messages": [
            {"role": "user", "content": [_chat_image("i1"), _chat_image("i2"), _chat_image("i3")]},
        ],
    }
    completion = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
    }
    client = create_app().test_client()

    # Disabled by default -> all 3 images forwarded untouched
    monkeypatch.setattr(state, "auto_trim_excess_prompt_images", False)
    with mock.patch.object(upstream_lib, "post", return_value=_OkJsonResponse(completion)) as post:
        resp = client.post("/v1/chat/completions", json=body)
    assert resp.status_code == 200
    forwarded_off = json.loads(post.call_args.kwargs["data"])
    assert sum(1 for p in forwarded_off["messages"][0]["content"] if p.get("type") == "image_url") == 3

    # Enabled -> trimmed to 2 newest images and counter incremented
    monkeypatch.setattr(state, "auto_trim_excess_prompt_images", True)
    before_count = counters.snapshot().get("mod.excess_prompt_images_trimmed", 0)
    with mock.patch.object(upstream_lib, "post", return_value=_OkJsonResponse(completion)) as post:
        resp = client.post("/v1/chat/completions", json=body)
    assert resp.status_code == 200
    forwarded_on = json.loads(post.call_args.kwargs["data"])
    content = forwarded_on["messages"][0]["content"]
    assert content[0]["type"] == "text"
    assert content[1:] == [_chat_image("i2"), _chat_image("i3")]
    assert counters.snapshot().get("mod.excess_prompt_images_trimmed", 0) == before_count + 1


def test_responses_route_trims_excess_images_when_enabled(monkeypatch):
    cache = RequestCache()
    for module in request_cache_modules():
        monkeypatch.setattr(module, "cache", cache)
    monkeypatch.setattr(upstream_lib, "ensure_copilot_token", lambda: None)
    monkeypatch.setattr(upstream_lib, "get_copilot_headers", lambda enable_vision=False: {"Authorization": "Bearer test"})
    monkeypatch.setattr(upstream_lib, "get_copilot_base_url", lambda: "https://copilot.invalid")
    monkeypatch.setattr(state, "auto_trim_excess_prompt_images", True)
    monkeypatch.setattr(
        state,
        "models",
        {
            "data": [
                {
                    "id": "gpt-6-luna",
                    "supported_endpoints": ["/responses"],
                    "capabilities": {"limits": {"vision": {"max_prompt_images": 1}}},
                }
            ]
        },
    )

    body = {
        "model": "gpt-6-luna",
        "stream": False,
        "input": [
            {"role": "user", "content": [_responses_image("r1"), _responses_image("r2")]},
        ],
    }
    ok_resp = {"id": "resp-1", "object": "response", "status": "completed", "output": [], "usage": {}}
    client = create_app().test_client()

    with mock.patch.object(upstream_lib, "post", return_value=_OkJsonResponse(ok_resp)) as post:
        resp = client.post("/v1/responses", json=body)
    assert resp.status_code == 200
    forwarded = post.call_args.kwargs["json"]
    assert forwarded["input"][0]["content"][0]["type"] == "input_text"
    assert forwarded["input"][0]["content"][1] == _responses_image("r2")


def test_anthropic_messages_route_trims_excess_images_when_enabled(monkeypatch):
    cache = RequestCache()
    for module in request_cache_modules():
        monkeypatch.setattr(module, "cache", cache)
    monkeypatch.setattr(upstream_lib, "ensure_copilot_token", lambda: None)
    monkeypatch.setattr(upstream_lib, "get_copilot_headers", lambda enable_vision=False: {"Authorization": "Bearer test"})
    monkeypatch.setattr(upstream_lib, "get_copilot_base_url", lambda: "https://copilot.invalid")
    monkeypatch.setattr(state, "auto_trim_excess_prompt_images", True)
    monkeypatch.setattr(
        state,
        "models",
        {
            "data": [
                {
                    "id": "claude-sonnet-4.6",
                    "supported_endpoints": ["/v1/messages"],
                    "capabilities": {"limits": {"vision": {"max_prompt_images": 1}}},
                }
            ]
        },
    )

    body = {
        "model": "claude-sonnet-4.6",
        "max_tokens": 16,
        "stream": False,
        "messages": [
            {"role": "user", "content": [_anthropic_image("c1"), _anthropic_image("c2")]},
        ],
    }
    ok_msg = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "ok"}],
        "usage": {"input_tokens": 5, "output_tokens": 1},
    }
    client = create_app().test_client()

    with mock.patch.object(upstream_lib, "post", return_value=_OkJsonResponse(ok_msg)) as post:
        resp = client.post("/v1/messages", json=body)
    assert resp.status_code == 200
    forwarded = post.call_args.kwargs["json"]
    assert forwarded["messages"][0]["content"][0]["type"] == "text"
    assert forwarded["messages"][0]["content"][1] == _anthropic_image("c2")


def test_config_template_and_runtime_api_support_auto_trim_flag(tmp_path, monkeypatch):
    from ghc_api.settings import render_default_config

    assert "auto_trim_excess_prompt_images: false" in render_default_config()

    cfg = tmp_path / "config.yaml"
    cfg.write_text("auto_trim_excess_prompt_images: true\n", encoding="utf-8")
    loaded = load_config(str(cfg))
    assert loaded["auto_trim_excess_prompt_images"] is True

    monkeypatch.setattr(state, "auto_trim_excess_prompt_images", False)
    client = create_app().test_client()

    get_resp = client.get("/api/runtime-config")
    assert get_resp.status_code == 200
    assert get_resp.get_json()["auto_trim_excess_prompt_images"] is False

    bad_resp = client.post("/api/runtime-config", json={"auto_trim_excess_prompt_images": "yes"})
    assert bad_resp.status_code == 400

    ok_resp = client.post("/api/runtime-config", json={"auto_trim_excess_prompt_images": True})
    assert ok_resp.status_code == 200
    assert state.auto_trim_excess_prompt_images is True

    off_resp = client.post("/api/runtime-config", json={"auto_trim_excess_prompt_images": False})
    assert off_resp.status_code == 200
    assert state.auto_trim_excess_prompt_images is False
