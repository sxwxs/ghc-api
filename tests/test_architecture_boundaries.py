"""Architectural boundary guards for the package layout.

1. Every package stays small: at most ``MAX_MODULES_PER_PACKAGE`` modules.
2. Bridges (``llm/paths/*/*bridge.py``) are pure translators: no Flask,
   ``requests``, request cache, or SSE transport.
3. ``search/anysearch`` does not depend on ``search/webiq``.
4. LLM routes and paths reach Copilot only through ``ghc_api.copilot.upstream``.
5. Every LLM path package exposes a ``PathHandler`` named ``handler``.
6. Every relative import in ``ghc_api`` resolves (including lazy imports).
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

from ghc_api.llm.common.handler import PathHandler

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_ROOT = REPO_ROOT / "ghc_api"
MAX_MODULES_PER_PACKAGE = 8
LLM_PATHS = (
    "chat_direct", "chat_via_responses",
    "responses_direct", "responses_via_chat",
    "messages_direct", "messages_via_chat", "messages_via_responses",
)


def _imported_modules(path: Path) -> set[str]:
    """Absolute names of every module imported by ``path``."""
    package = ".".join(path.relative_to(REPO_ROOT).with_suffix("").parts[:-1])
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")[: len(package.split(".")) - (node.level - 1)]
                module = ".".join(base + ([node.module] if node.module else []))
            else:
                module = node.module or ""
            found.add(module)
            found.update(f"{module}.{alias.name}" for alias in node.names)
    return found


def test_packages_stay_small():
    for package in sorted(p for p in PKG_ROOT.rglob("*") if p.is_dir() and (p / "__init__.py").exists()):
        modules = [p for p in package.glob("*.py") if p.name != "__init__.py"]
        assert len(modules) <= MAX_MODULES_PER_PACKAGE, (
            f"{package.relative_to(REPO_ROOT)} has {len(modules)} modules; split it into sub-packages"
        )


def test_bridges_are_pure():
    forbidden = ("flask", "requests", "ghc_api.storage.cache", "ghc_api.llm.common.sse")
    bridges = sorted(PKG_ROOT.glob("llm/paths/*/*bridge.py"))
    assert len(bridges) == 5
    for path in bridges:
        bad = {m for m in _imported_modules(path) if m.startswith(forbidden)}
        assert not bad, f"{path.relative_to(REPO_ROOT)} imports transport modules: {sorted(bad)}"


def test_anysearch_does_not_depend_on_webiq():
    for path in sorted((PKG_ROOT / "search" / "anysearch").glob("*.py")):
        bad = [m for m in _imported_modules(path) if "webiq" in m]
        assert not bad, f"{path.relative_to(REPO_ROOT)} must not import webiq: {bad}"


def test_llm_routes_and_paths_use_upstream_seam():
    # llm/common/messages_recovery.py may call the operator's external search
    # service directly; only Copilot traffic must go through the seam.
    paths = sorted((PKG_ROOT / "llm" / "routes").rglob("*.py")) + sorted((PKG_ROOT / "llm" / "paths").rglob("*.py"))
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "requests"
                and node.func.attr in {"post", "get", "put", "delete", "request"}
            ):
                raise AssertionError(
                    f"{path.relative_to(REPO_ROOT)}:{node.lineno} calls requests.{node.func.attr}() "
                    "directly; use ghc_api.copilot.upstream instead."
                )


def test_every_llm_path_exposes_a_path_handler():
    assert sorted(p.name for p in (PKG_ROOT / "llm" / "paths").iterdir() if (p / "__init__.py").exists()) \
        == sorted(LLM_PATHS)
    for name in LLM_PATHS:
        module = importlib.import_module(f"ghc_api.llm.paths.{name}.handler")
        assert isinstance(getattr(module, "handler", None), PathHandler), (
            f"ghc_api.llm.paths.{name}.handler must expose a PathHandler instance named 'handler'"
        )


def test_all_relative_imports_resolve():
    for path in sorted(PKG_ROOT.rglob("*.py")):
        rel = path.relative_to(REPO_ROOT).with_suffix("")
        pkg_parts = list(rel.parts)[:-1]
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not (isinstance(node, ast.ImportFrom) and node.level > 0):
                continue
            base = pkg_parts[: len(pkg_parts) - (node.level - 1)]
            target = ".".join(base + ([node.module] if node.module else []))
            module = importlib.import_module(target)
            for alias in node.names:
                if alias.name != "*" and not hasattr(module, alias.name):
                    importlib.import_module(f"{target}.{alias.name}")


def test_remove_orphaned_tool_results_strips_blocks_and_counts():
    from ghc_api.analytics.counters import counters
    from ghc_api.llm.common.messages_recovery import remove_orphaned_tool_results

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
