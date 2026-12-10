"""Helpers shared by tests (import as ``from support import ...``)."""

import json
import sys
from unittest import mock


def request_cache_modules():
    """Every loaded ghc_api module whose ``cache`` name is the global request cache."""
    from ghc_api.storage import cache as cache_module

    original = cache_module.cache
    return [
        module for name, module in list(sys.modules.items())
        if (name == "ghc_api" or name.startswith("ghc_api.")) and getattr(module, "cache", None) is original
    ]


class isolated_request_cache:
    """Give the code under test a fresh ``RequestCache``, wherever it is used.

    Works like ``mock.patch``: as a context manager or with ``start()``/``stop()``.
    """

    def __init__(self, cache=None):
        from ghc_api.storage.cache import RequestCache

        self.cache = cache or RequestCache()
        self._patches = []

    def start(self):
        self._patches = [mock.patch.object(m, "cache", self.cache) for m in request_cache_modules()]
        for patch in self._patches:
            patch.start()
        return self.cache

    def stop(self):
        for patch in reversed(self._patches):
            patch.stop()
        self._patches = []

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
        return False


def recent_records(limit, cache=None):
    """Full logged records (bodies and sidecars) of the newest requests in ``cache``
    (the global request cache by default)."""
    if cache is None:
        from ghc_api.storage.cache import cache
    return [cache.get_record(entry["id"]) for entry in cache.get_recent_requests(limit)]


class FakeResponse:
    """A ``requests.Response`` stand-in: JSON ``payload`` or raw ``content``, SSE ``lines``."""

    def __init__(self, status_code=200, payload=None, headers=None, lines=None, content=None):
        self.status_code = status_code
        self.ok = status_code < 400
        self.headers = headers or {"Content-Type": "application/json"}
        self._payload = payload
        self._lines = lines or []
        self.closed = False
        if content is not None:
            self.content = content
        elif payload is None:
            self.content = b""
        else:
            self.content = json.dumps(payload).encode("utf-8")
        self.text = self.content.decode("utf-8", errors="replace")

    def json(self):
        if self._payload is None:
            raise ValueError("not json")
        return self._payload

    def iter_lines(self):
        return iter(self._lines)

    def close(self):
        self.closed = True
