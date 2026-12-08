"""Tests for ghc_api.settings — single source of truth for config.yaml."""

from pathlib import Path

import pytest
import yaml

from ghc_api import settings
from ghc_api.app import create_app
from ghc_api.state import State, state

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_default_config_round_trips_cleanly():
    rendered = settings.render_default_config()
    parsed = yaml.safe_load(rendered)

    assert set(parsed.keys()) == set(settings.SETTINGS_BY_KEY.keys())
    fresh = State()
    loaded = settings.load_into_state(parsed, fresh)
    assert loaded.warnings == []
    assert loaded.host == "localhost"
    assert loaded.port == 8313
    assert loaded.debug is False


def test_docs_configuration_matches_settings():
    doc = (REPO_ROOT / "docs" / "configuration.md").read_text(encoding="utf-8")
    begin = doc.index(settings.DOCS_BEGIN)
    end = doc.index(settings.DOCS_END) + len(settings.DOCS_END)
    assert doc[begin:end] == settings.render_docs_section(), (
        "docs/configuration.md is out of date with ghc_api/settings.py; "
        "regenerate the block between DOCS_BEGIN and DOCS_END."
    )


def test_string_false_is_rejected_for_booleans():
    fresh = State()
    with pytest.raises(ValueError, match="enable_auth"):
        settings.load_into_state({"enable_auth": "false"}, fresh)
    assert fresh.enable_auth is False


def test_unknown_key_warns_without_failing():
    fresh = State()
    loaded = settings.load_into_state({"typo_key_xyz": 1}, fresh)
    assert any("typo_key_xyz" in w for w in loaded.warnings)


def test_validation_error_leaves_state_untouched():
    fresh = State()
    fresh.port_sentinel = "unchanged"
    with pytest.raises(ValueError):
        settings.load_into_state(
            {"enable_auth": True, "max_connection_retries": "not-an-int"},
            fresh,
        )
    assert fresh.enable_auth is False


def test_models_full_refresh_is_auth_protected(monkeypatch):
    monkeypatch.setattr(state, "enable_auth", True)
    client = create_app().test_client()
    for path in ("/v1/models/full/refresh", "/models/full/refresh"):
        resp = client.post(path)
        assert resp.status_code == 401
