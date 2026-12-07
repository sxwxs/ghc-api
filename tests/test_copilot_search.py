import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import requests
import yaml
from werkzeug.test import EnvironBuilder

from ghc_api.app import PROTECTED_PATHS, create_app
from ghc_api.generate_config import generate_config_file
from ghc_api.routes.copilot_search import MCP_PATH, apply_copilot_mcp_config
from ghc_api.state import state


def upstream(status=200, body=b'data: {"jsonrpc":"2.0","id":1,"result":{}}\n\n', headers=None):
    response = Mock(status_code=status, headers=headers or {"content-type": "text/event-stream"})
    response.iter_content.return_value = iter([body])
    return response


class CopilotSearchMcpTest(unittest.TestCase):
    def setUp(self):
        self.saved = (state.github_token, state.account_type, state.copilot_api_base_url, state.enable_auth,
                      state.copilot_mcp_allowed_hosts, state.copilot_mcp_allowed_origins)
        state.github_token = "server-github-secret"
        state.account_type = "enterprise"
        state.copilot_api_base_url = ""
        state.enable_auth = False
        state.copilot_mcp_allowed_hosts = ["localhost", "127.0.0.1", "[::1]"]
        state.copilot_mcp_allowed_origins = []
        self.client = create_app().test_client(use_cookies=False)

    def tearDown(self):
        (state.github_token, state.account_type, state.copilot_api_base_url, state.enable_auth,
         state.copilot_mcp_allowed_hosts, state.copilot_mcp_allowed_origins) = self.saved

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
    def test_many_head_requests_close_upstream_and_release_slots(self, send):
        for status in (200, 202, 204, 404) * 3:
            remote = send.return_value = upstream(status=status)
            response = self.client.head(MCP_PATH)
            self.assertEqual(response.status_code, status)
            self.assertEqual(response.data, b"")
            remote.iter_content.assert_not_called()
            remote.close.assert_called_once()
        send.return_value = upstream()
        response = self.client.post(MCP_PATH, json={})
        self.assertEqual(response.status_code, 200)
        response.get_data()
        send.return_value.close.assert_called_once()

    @patch("ghc_api.routes.copilot_search.requests.request")
    def test_disconnect_before_stream_iteration_releases_slots(self, send):
        app = create_app()
        for _ in range(10):
            remote = send.return_value = upstream()
            builder = EnvironBuilder(path=MCP_PATH, method="GET", headers={"Host": "localhost"})
            try:
                response = app.wsgi_app(builder.get_environ(), lambda status, headers, exc_info=None: None)
                response.close()
                response.close()
            finally:
                builder.close()
            remote.iter_content.assert_not_called()
            remote.close.assert_called_once()
        send.return_value = upstream()
        response = self.client.post(MCP_PATH, json={})
        self.assertEqual(response.status_code, 200)
        response.get_data()
        send.return_value.close.assert_called_once()

    @patch("ghc_api.routes.copilot_search.requests.request")
    def test_default_hosts_allow_native_clients_and_block_rebinding(self, send):
        for host in ("localhost", "LOCALHOST:8313", "127.0.0.1:8313", "[::1]:8313"):
            send.return_value = upstream()
            response = self.client.post(MCP_PATH, json={}, headers={"Host": host})
            self.assertEqual(response.status_code, 200, host)
            response.get_data()
        send.reset_mock()
        for host in ("evil.example:8313", "localhost.evil.example", "127.0.0.1.evil.example",
                     "user@localhost", "localhost:"):
            response = self.client.post(MCP_PATH, json={}, headers={"Host": host})
            self.assertEqual(response.status_code, 403, host)
        send.assert_not_called()

    @patch("ghc_api.routes.copilot_search.requests.request")
    def test_browser_origins_require_an_explicit_independent_allowlist(self, send):
        response = self.client.post(MCP_PATH, json={}, headers={"Origin": "http://localhost"})
        self.assertEqual(response.status_code, 403)
        state.copilot_mcp_allowed_origins = ["https://client.example:8443"]
        for origin in ("http://evil.example:8313", "http://localhost:8313", "null", "",
                       "https://client.example", "http://client.example:8443", "https://client.example:8443/",
                       "https://client.example:8443, https://evil.example"):
            response = self.client.post(MCP_PATH, json={}, headers={"Host": "localhost:8313", "Origin": origin})
            self.assertEqual(response.status_code, 403, origin)
        response = self.client.post(MCP_PATH, json={}, headers={"Host": "evil.example:8313",
                                                                "Origin": "https://client.example:8443"})
        self.assertEqual(response.status_code, 403)
        for site in ("cross-site", "same-site"):
            response = self.client.get(MCP_PATH, headers={"Host": "localhost:8313", "Sec-Fetch-Site": site})
            self.assertEqual(response.status_code, 403)
        send.assert_not_called()
        send.return_value = upstream()
        response = self.client.post(MCP_PATH, json={}, headers={"Host": "localhost:8313",
                                                                "Origin": "https://client.example:8443"})
        self.assertEqual(response.status_code, 200)
        response.get_data()

    @patch("ghc_api.routes.copilot_search.requests.request")
    def test_configured_remote_host_is_exact_and_port_can_be_pinned(self, send):
        apply_copilot_mcp_config({"copilot_mcp_allowed_hosts": ["gateway.example:443"]}, state)
        for host in ("gateway.example", "gateway.example:8443", "gateway.example.evil:443", "localhost:8313"):
            self.assertEqual(self.client.post(MCP_PATH, json={}, headers={"Host": host}).status_code, 403)
        send.assert_not_called()
        send.return_value = upstream()
        response = self.client.post(MCP_PATH, json={}, headers={"Host": "GATEWAY.EXAMPLE:443"})
        self.assertEqual(response.status_code, 200)
        response.get_data()

    @patch("ghc_api.routes.copilot_search.requests.request")
    def test_explicit_default_ports_are_preserved(self, send):
        for scheme, port in (("http", 80), ("https", 443)):
            state.copilot_mcp_allowed_hosts = [f"gateway.example:{port}"]
            send.return_value = upstream()
            response = self.client.post(MCP_PATH, json={}, base_url=f"{scheme}://gateway.example",
                                        headers={"Host": f"gateway.example:{port}"})
            self.assertEqual(response.status_code, 200)
            response.get_data()
            response = self.client.post(MCP_PATH, json={}, base_url=f"{scheme}://gateway.example",
                                        headers={"Host": "gateway.example"})
            self.assertEqual(response.status_code, 403)

    def test_config_allowlists_reject_invalid_entries_without_partial_updates(self):
        for key, entries in (
            ("copilot_mcp_allowed_hosts", "localhost"),
            ("copilot_mcp_allowed_hosts", ["*.example.com"]),
            ("copilot_mcp_allowed_hosts", ["localhost:65536"]),
            ("copilot_mcp_allowed_origins", ["*"]),
            ("copilot_mcp_allowed_origins", ["null"]),
            ("copilot_mcp_allowed_origins", ["http://example.com/"]),
            ("copilot_mcp_allowed_origins", ["http://example.com?"]),
        ):
            before = list(state.copilot_mcp_allowed_hosts)
            config = {"copilot_mcp_allowed_hosts": ["example.com"], key: entries}
            with self.assertRaises(ValueError, msg=key):
                apply_copilot_mcp_config(config, state)
            self.assertEqual(state.copilot_mcp_allowed_hosts, before)

    def test_generated_config_has_safe_copilot_mcp_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("ghc_api.generate_config.get_config_dir", return_value=directory):
                generate_config_file()
            config = yaml.safe_load((Path(directory) / "config.yaml").read_text(encoding="utf-8"))
        self.assertEqual(config["copilot_mcp_allowed_hosts"], ["localhost", "127.0.0.1", "[::1]"])
        self.assertEqual(config["copilot_mcp_allowed_origins"], [])
        apply_copilot_mcp_config(config, state)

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

    @patch("ghc_api.routes.copilot_search.requests.request")
    def test_unknown_length_upload_limit(self, send):
        with patch("ghc_api.app.COPILOT_MCP_MAX_BODY_BYTES", 32):
            for content_type in ("application/json", "application/octet-stream"):
                for _ in range(5):
                    response = self.client.post(MCP_PATH, data=b' ' * 33, content_type=content_type,
                        environ_overrides={"CONTENT_LENGTH": "", "wsgi.input_terminated": True})
                    self.assertEqual(response.status_code, 413)
            send.assert_not_called()
            send.return_value = upstream()
            response = self.client.post(MCP_PATH, data=b'{}', content_type="application/json",
                environ_overrides={"CONTENT_LENGTH": "", "wsgi.input_terminated": True})
            self.assertEqual(response.status_code, 200)
            response.get_data()


if __name__ == "__main__":
    unittest.main()
