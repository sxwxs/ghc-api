"""Helpers shared by tests (import as ``from support import ...``)."""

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
