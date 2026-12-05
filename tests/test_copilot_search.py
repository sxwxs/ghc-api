import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import requests

from ghc_api.app import PROTECTED_PATHS, create_app
from ghc_api.routes.copilot_search import MCP_PATH
from ghc_api.state import state


def upstream(status=200, body=b'data: {"jsonrpc":"2.0","id":1,"result":{}}\n\n', headers=None):
    response = Mock(status_code=status, headers=headers or {"content-type": "text/event-stream"})
    response.iter_content.return_value = iter([body])
    return response


class CopilotSearchMcpTest(unittest.TestCase):
    def setUp(self):
        self.saved = (state.github_token, state.account_type, state.copilot_api_base_url, state.enable_auth)
        state.github_token = "server-github-secret"
        state.account_type = "enterprise"
        state.copilot_api_base_url = ""
        state.enable_auth = False
        self.client = create_app().test_client()

    def tearDown(self):
        state.github_token, state.account_type, state.copilot_api_base_url, state.enable_auth = self.saved

    @patch("ghc_api.routes.copilot_search.requests.request")
    def test_mcp_transport_preserves_session_and_results_without_client_credentials(self, send):
        original = b'{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"web_search","arguments":{"query":"Node releases"}}}'
        body = b'data: {"jsonrpc":"2.0","id":7,"result":{"content":[{"type":"text","text":"source"}]}}\n\n'
        remote = upstream(body=body, headers={"content-type": "text/event-stream", "mcp-session-id": "session-1",
                                             "set-cookie": "remote-secret", "connection": "keep-alive"})
        send.return_value = remote
        response = self.client.post(MCP_PATH, data=original, headers={
            "Content-Type": "application/json", "Accept": "application/json, text/event-stream",
            "Authorization": "Bearer client-secret", "Mcp-Session-Id": "session-1",
            "Mcp-Protocol-Version": "2025-03-26", "X-MCP-Tools": "delete_file",
            "X-MCP-Toolsets": "all", "Cookie": "client-cookie",
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data, body)
        self.assertEqual(response.headers["Mcp-Session-Id"], "session-1")
        self.assertNotIn("Set-Cookie", response.headers)
        self.assertEqual(response.headers["X-Accel-Buffering"], "no")
        args, kwargs = send.call_args
        self.assertEqual(args, ("POST", "https://api.enterprise.githubcopilot.com/mcp/readonly"))
        self.assertEqual(kwargs["data"], original)
        headers = {name.lower(): value for name, value in kwargs["headers"].items()}
        self.assertEqual(headers["authorization"], "Bearer server-github-secret")
        self.assertEqual(headers["x-mcp-tools"], "web_search")
        self.assertEqual(headers["mcp-session-id"], "session-1")
        self.assertEqual(headers["mcp-protocol-version"], "2025-03-26")
        self.assertNotIn("x-mcp-toolsets", headers)
        self.assertNotIn("cookie", headers)
        self.assertFalse(kwargs["allow_redirects"])
        remote.close.assert_called_once()

    @patch("ghc_api.routes.copilot_search.requests.request")
    def test_notification_and_close_are_forwarded(self, send):
        for method, status in (("POST", 202), ("DELETE", 204)):
            send.return_value = upstream(status=status, body=b"", headers={"content-type": "application/json"})
            response = self.client.open(MCP_PATH, method=method, data=b'{}', headers={"Mcp-Session-Id": "s"})
            self.assertEqual(response.status_code, status)
            response.get_data()
            self.assertEqual(send.call_args.kwargs["headers"]["Mcp-Session-Id"], "s")

    @patch("ghc_api.routes.copilot_search.requests.request")
    def test_many_empty_session_closes_release_concurrency_slots(self, send):
        for _ in range(10):
            send.return_value = upstream(status=204, body=b"")
            response = self.client.delete(MCP_PATH)
            self.assertEqual(response.status_code, 204)
            send.return_value.close.assert_called_once()

    @patch("ghc_api.routes.copilot_search.requests.request")
    def test_rejects_upstream_login_and_redirects_without_leaking_bodies(self, send):
        for upstream_status, expected in ((401, 503), (403, 503), (302, 502)):
            send.return_value = upstream(status=upstream_status, body=b"server-github-secret")
            response = self.client.post(MCP_PATH, json={})
            self.assertEqual(response.status_code, expected)
            self.assertNotIn(b"server-github-secret", response.data)
            send.return_value.close.assert_called_once()

    @patch("ghc_api.routes.copilot_search.requests.request", side_effect=requests.Timeout("secret"))
    def test_connection_errors_do_not_leak_details(self, send):
        response = self.client.post(MCP_PATH, json={})
        self.assertEqual(response.status_code, 502)
        self.assertNotIn(b"secret", response.data)

    @patch("ghc_api.routes.copilot_search.requests.request")
    def test_never_sends_login_to_untrusted_or_redirected_host(self, send):
        for url in ("http://api.githubcopilot.com", "https://api.githubcopilot.com.attacker.test",
                    "https://api.githubcopilot.com@attacker.test", "https://api.githubcopilot.com/path"):
            state.copilot_api_base_url = url
            self.assertEqual(self.client.post(MCP_PATH, json={}).status_code, 503)
        send.assert_not_called()

    @patch("ghc_api.routes.copilot_search.requests.request")
    def test_gateway_auth_is_enforced_before_forwarding(self, send):
        self.assertIn(MCP_PATH, PROTECTED_PATHS)
        state.enable_auth = True
        denied = SimpleNamespace(user_id=None, error_code="unauthorized", error_message="no token", http_status=401)
        with patch("ghc_api.app.require_auth", return_value=denied):
            response = self.client.post(MCP_PATH, json={})
        self.assertEqual(response.status_code, 401)
        send.assert_not_called()

    @patch("ghc_api.routes.copilot_search.requests.request")
    def test_missing_login_and_oversized_input_fail_without_forwarding(self, send):
        state.github_token = ""
        self.assertEqual(self.client.post(MCP_PATH, json={}).status_code, 503)
        state.github_token = "server-github-secret"
        response = self.client.post(MCP_PATH, data=json.dumps({"q": "x" * (128 * 1024)}),
                                    content_type="application/json")
        self.assertEqual(response.status_code, 413)
        send.assert_not_called()


if __name__ == "__main__":
    unittest.main()
