"""Regression: /v1/messages/count_tokens must count tool schemas and tool_use inputs."""

from unittest import mock

from ghc_api.app import create_app
from ghc_api.copilot import upstream as upstream_lib
from ghc_api.llm.routes import messages as messages_routes
from ghc_api.state import state


def test_count_tokens_with_tools_and_tool_use_succeeds(monkeypatch):
    monkeypatch.setattr(state, "enable_auth", False)
    monkeypatch.setattr(state, "models", {"data": [{"id": "claude-sonnet-4.6", "supported_endpoints": ["/v1/messages"]}]})
    # tiktoken downloads its encoding on first use; a clean CI runner has no cache and
    # tests are offline. Stub with the same len // 4 estimate count_tokens falls back to.
    monkeypatch.setattr(messages_routes, "count_tokens", lambda text, model="gpt-4": len(text) // 4)
    with mock.patch.object(upstream_lib, "ensure_copilot_token"):
        response = create_app().test_client().post("/v1/messages/count_tokens", json={
            "model": "claude-sonnet-4.6",
            "messages": [
                {"role": "user", "content": "list files"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "toolu_1", "name": "ls", "input": {"path": "."}},
                ]},
            ],
            "tools": [{"name": "ls", "description": "List files",
                       "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}],
        })
    assert response.status_code == 200, response.get_data(as_text=True)
    # Claude adds a fixed tool-use overhead of 346 tokens before counting the schemas.
    assert response.get_json()["input_tokens"] > 346
