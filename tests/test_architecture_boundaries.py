"""Architectural boundary guards.

Pin down the invariants introduced by the module-boundary refactor so regressions
cannot creep back in silently:

1. Bridges under ``ghc_api/bridges/`` are pure translators/state machines and do
   not depend on Flask, ``requests``, or the request cache.
2. ``ghc_api/search/anysearch/`` has no cross-dependency on ``webiq``.
3. LLM routes (``routes/anthropic.py``, ``routes/openai.py``) and paths
   (``paths/*.py``) never call ``requests.post``/``requests.get`` directly; they
   go through ``ghc_api.lib.upstream``.
4. Every expected LLM path module and pure bridge module exists and exposes its
   ``PathHandler`` subclass.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

from ghc_api.lib.handler import PathHandler

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_ROOT = REPO_ROOT / "ghc_api"


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            found.add(node.module or "")
    return found


def test_bridges_are_pure():
    forbidden = {"flask", "requests", "cache", "ghc_api.cache", "sse", "ghc_api.sse"}
    bridge_files = sorted(
        p for p in (PKG_ROOT / "bridges").glob("*.py") if p.name != "__init__.py"
    )
    assert len(bridge_files) == 4
    for path in bridge_files:
        imports = _imported_modules(path)
        bad = {m for m in imports if m.split(".")[0] in forbidden or m in forbidden}
        assert not bad, f"{path.relative_to(REPO_ROOT)} imports forbidden modules: {sorted(bad)}"


def test_anysearch_does_not_depend_on_webiq():
    for path in sorted((PKG_ROOT / "search" / "anysearch").glob("*.py")):
        imports = _imported_modules(path)
        bad = [m for m in imports if "webiq" in m]
        assert not bad, f"{path.relative_to(REPO_ROOT)} must not import webiq: {bad}"


def test_llm_routes_and_paths_use_upstream_seam():
    targets = [
        PKG_ROOT / "routes" / "anthropic.py",
        PKG_ROOT / "routes" / "openai.py",
        *sorted(p for p in (PKG_ROOT / "paths").glob("*.py") if p.name != "__init__.py"),
    ]
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "requests"
                    and node.func.attr in {"post", "get", "put", "delete", "request"}
                ):
                    raise AssertionError(
                        f"{path.relative_to(REPO_ROOT)}:{node.lineno} calls requests.{node.func.attr}() "
                        "directly; use ghc_api.lib.upstream instead."
                    )


def test_all_seven_llm_paths_expose_path_handlers():
    expected = (
        "ghc_api.paths.messages_direct",
        "ghc_api.paths.messages_via_chat",
        "ghc_api.paths.messages_via_responses",
        "ghc_api.paths.chat_direct",
        "ghc_api.paths.chat_via_responses",
        "ghc_api.paths.responses_direct",
        "ghc_api.paths.responses_via_chat",
    )
    for mod_name in expected:
        mod = importlib.import_module(mod_name)
        assert isinstance(getattr(mod, "handler", None), PathHandler), (
            f"{mod_name} must expose a PathHandler instance named 'handler'"
        )


def test_all_relative_imports_resolve():
    """Every relative import in ghc_api (including lazy function-body imports) must resolve."""
    for path in sorted(PKG_ROOT.rglob("*.py")):
        rel = path.relative_to(REPO_ROOT).with_suffix("")
        pkg_parts = list(rel.parts)[:-1]
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not (isinstance(node, ast.ImportFrom) and node.level > 0):
                continue
            up = node.level - 1
            assert up <= len(pkg_parts), f"{path}:{node.lineno} relative level {node.level} out of bounds"
            base = pkg_parts[: len(pkg_parts) - up] if up > 0 else list(pkg_parts)
            target = ".".join(base + ([node.module] if node.module else []))
            mod = importlib.import_module(target)
            for alias in node.names:
                if alias.name == "*":
                    continue
                if not hasattr(mod, alias.name):
                    importlib.import_module(f"{target}.{alias.name}")


def test_remove_orphaned_tool_results_strips_blocks_and_counts():
    from ghc_api.counters import counters
    from ghc_api.lib.orphaned_tools import remove_orphaned_tool_results

    before = counters.snapshot().get("mod.orphaned_tool_cleanup", 0)
    messages = [
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "toolu_orphan", "content": "x"},
            {"type": "text", "text": "keep"},
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "toolu_orphan", "content": "only"},
        ]},
    ]
    cleaned = remove_orphaned_tool_results(messages, ["toolu_orphan"])
    assert cleaned == [{"role": "user", "content": [{"type": "text", "text": "keep"}]}]
    assert counters.snapshot().get("mod.orphaned_tool_cleanup", 0) == before + 1
