"""Shared test fixtures.

The suite exercises code paths that write to the config directory (request
JSONL dumps, error.log, the Web IQ search log). Without an override those
writes land in the developer's real ~/.ghc-api, mixing fake test records into
production data. Every test therefore runs against a throwaway config dir.
Tests that need their own location still override GHC_API_CONFIG_DIR locally.

Tests also must never reach the network. Upstream calls are stubbed by
patching ``ghc_api.copilot.upstream``; a patch that silently stops applying (for
example after code moves to another module) would otherwise turn into a real
request to GitHub. ``block_network`` turns that into a test failure.
"""

import ipaddress
import os
import socket

import pytest


@pytest.fixture(autouse=True, scope="session")
def isolate_config_dir(tmp_path_factory):
    """Point GHC_API_CONFIG_DIR at a temporary directory for the whole session."""
    original = os.environ.get("GHC_API_CONFIG_DIR")
    os.environ["GHC_API_CONFIG_DIR"] = str(tmp_path_factory.mktemp("ghc-api-config"))
    try:
        yield
    finally:
        if original is None:
            os.environ.pop("GHC_API_CONFIG_DIR", None)
        else:
            os.environ["GHC_API_CONFIG_DIR"] = original


def _is_local(address) -> bool:
    if not isinstance(address, tuple):
        return True  # AF_UNIX path
    host = address[0]
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@pytest.fixture(autouse=True)
def block_network():
    """Fail any test that opens a connection to a non-loopback address."""
    attempts = []
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex

    def check(address):
        if _is_local(address):
            return
        attempts.append(address)
        raise ConnectionRefusedError(f"network access is blocked in tests: {address!r}")

    def connect(sock, address):
        check(address)
        return real_connect(sock, address)

    def connect_ex(sock, address):
        check(address)
        return real_connect_ex(sock, address)

    socket.socket.connect = connect
    socket.socket.connect_ex = connect_ex
    try:
        yield
    finally:
        socket.socket.connect = real_connect
        socket.socket.connect_ex = real_connect_ex
    if attempts:
        pytest.fail(
            "Test tried to open network connection(s) to "
            + ", ".join(repr(a) for a in attempts)
            + ". Stub the upstream call (see ghc_api.copilot.upstream)."
        )
