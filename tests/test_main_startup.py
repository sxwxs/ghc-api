"""Startup regression tests for ghc_api.main.main()."""
import copy
import importlib
import sys
from unittest import mock

import pytest

from ghc_api.state import state

# ghc_api re-exports the main() function, so import the module explicitly.
main_module = importlib.import_module("ghc_api.main")


@pytest.fixture
def editor_calls(monkeypatch):
    """Record config-editor launches instead of opening a (blocking) Notepad."""
    calls = []
    monkeypatch.setattr(main_module, "open_config_in_editor", calls.append)
    return calls


@pytest.fixture
def startup_env(tmp_path, monkeypatch, editor_calls):
    """Run main() in isolation: no real app, no global state mutations leaking out."""
    monkeypatch.setenv("GHC_API_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["ghc-api"])

    fake_app = mock.MagicMock()
    monkeypatch.setattr(main_module, "create_app", lambda: fake_app)
    monkeypatch.setattr(main_module, "initialize_app", lambda: None)
    monkeypatch.setattr(main_module, "print_sync_diff_status", lambda: None)
    monkeypatch.setattr(main_module, "print_available_models", lambda: None)
    monkeypatch.setattr(main_module, "print_model_mappings", lambda: None)

    # Keep process-wide singletons out of these tests so they cannot leak into
    # (or depend on) unrelated tests.
    monkeypatch.setattr(main_module, "apply_upstream_config", lambda config: None)
    monkeypatch.setattr(main_module, "model_mappings", mock.MagicMock())
    monkeypatch.setattr(main_module, "chat_completions_model_support", mock.MagicMock())
    monkeypatch.setattr(main_module.request_log, "cleanup_enabled", False)

    state_snapshot = {
        key: copy.copy(value)
        for key, value in vars(state).items()
        if not key.endswith("lock")
    }
    try:
        yield tmp_path, fake_app
    finally:
        for key, value in state_snapshot.items():
            setattr(state, key, value)


def test_broken_config_aborts_startup(startup_env, capsys):
    """A config file that cannot be parsed must abort instead of running half-configured."""
    tmp_path, fake_app = startup_env
    (tmp_path / "config.yaml").write_text("address: [unclosed\n", encoding="utf-8")

    with pytest.raises(SystemExit) as excinfo:
        main_module.main()

    assert excinfo.value.code == 1
    fake_app.run.assert_not_called()
    assert "Error loading config file" in capsys.readouterr().err


def test_invalid_setting_value_aborts_startup(startup_env, capsys):
    """A well-formed YAML with an unusable value must not start with defaults silently."""
    tmp_path, fake_app = startup_env
    (tmp_path / "config.yaml").write_text(
        "address: 127.0.0.1\nport: 9999\nsession_flush_interval:\nenable_auth: true\n",
        encoding="utf-8",
    )

    with pytest.raises(SystemExit) as excinfo:
        main_module.main()

    assert excinfo.value.code == 1
    fake_app.run.assert_not_called()
    assert "refusing to start" in capsys.readouterr().err


def test_config_flag_generates_and_opens_config(startup_env, editor_calls, monkeypatch):
    tmp_path, fake_app = startup_env
    monkeypatch.setattr(sys, "argv", ["ghc-api", "-c"])

    main_module.main()

    assert (tmp_path / "config.yaml").exists()
    assert editor_calls == [str(tmp_path / "config.yaml")]
    fake_app.run.assert_not_called()


def test_first_run_generates_and_opens_config_before_starting(startup_env, editor_calls, monkeypatch):
    tmp_path, _ = startup_env
    # The generated default config has debug: false, i.e. a real waitress server.
    serve_app = mock.Mock()
    monkeypatch.setattr(main_module, "serve_app", serve_app)

    main_module.main()

    assert editor_calls == [str(tmp_path / "config.yaml")]
    serve_app.assert_called_once()


def test_generate_config_file_never_opens_an_editor(tmp_path, monkeypatch):
    """Only the CLI opens the editor; any other caller (tests included) must
    not block on Notepad."""
    from ghc_api import generate_config

    monkeypatch.setenv("GHC_API_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(generate_config.platform, "system", lambda: "Windows")
    shell = mock.Mock(return_value=0)
    monkeypatch.setattr(generate_config.os, "system", shell)

    assert generate_config.generate_config_file() == str(tmp_path / "config.yaml")
    shell.assert_not_called()


def test_valid_config_is_used(startup_env):
    tmp_path, fake_app = startup_env
    (tmp_path / "config.yaml").write_text(
        "address: 127.0.0.1\nport: 9999\ndebug: true\n", encoding="utf-8"
    )

    main_module.main()

    kwargs = fake_app.run.call_args.kwargs
    assert kwargs["host"] == "127.0.0.1"
    assert kwargs["port"] == 9999
    assert kwargs["debug"] is True


@pytest.mark.parametrize("configured, valid", [
    ("0", True), ("4194304", True), ("-1", False), ("true", False),
    ("1.5", False), ('"100"', False), ("null", False),
])
def test_chat_completions_body_limit_config(startup_env, configured, valid):
    tmp_path, fake_app = startup_env
    (tmp_path / "config.yaml").write_text(
        f"debug: true\nchat_completions_max_body_bytes: {configured}\n", encoding="utf-8")
    if valid:
        main_module.main()
        assert state.chat_completions_max_body_bytes == int(configured)
    else:
        with pytest.raises(SystemExit):
            main_module.main()
        fake_app.run.assert_not_called()


def test_canonical_webiq_config_covers_all_services(startup_env):
    tmp_path, _fake_app = startup_env
    (tmp_path / "config.yaml").write_text(
        "debug: true\n"
        "enable_webiq: true\n"
        "webiq_browse_timeout: 150\n"
        "webiq_classic_timeout: 75\n"
        "webiq_mcp_timeout: 180\n"
        "webiq_mcp_max_concurrent_streams: 6\n",
        encoding="utf-8",
    )

    main_module.main()

    assert state.enable_webiq_search is True
    assert state.webiq_browse_timeout == 150
    assert state.webiq_classic_timeout == 75
    assert state.webiq_mcp_timeout == 180
    assert state.webiq_mcp_max_concurrent_streams == 6


def test_enable_webiq_wins_over_conflicting_legacy_alias(startup_env, capsys):
    tmp_path, _fake_app = startup_env
    (tmp_path / "config.yaml").write_text(
        "debug: true\nenable_webiq: false\nenable_webiq_search: true\n",
        encoding="utf-8",
    )

    main_module.main()

    assert state.enable_webiq_search is False
    assert "enable_webiq takes precedence" in capsys.readouterr().out


@pytest.mark.parametrize("configured,expected", [
    ("0.25", 0.25),
    ("0", 0.0),
    # The clamp exists because these three are not benign once they reach
    # queue.Queue.get(timeout=...): a negative raises ValueError and inf raises
    # OverflowError (turning every streaming request into a 500), while nan
    # silently disables the timeout so the route blocks like it used to.
    ("-1", 0.0),
    (".nan", 0.0),
    (".inf", 5.0),
    ("42", 5.0),
])
def test_responses_pre_header_grace_is_clamped(startup_env, configured, expected):
    tmp_path, fake_app = startup_env
    (tmp_path / "config.yaml").write_text(
        "address: 127.0.0.1\nport: 9999\ndebug: true\n"
        f"responses_pre_header_grace: {configured}\n",
        encoding="utf-8",
    )

    main_module.main()

    assert state.responses_pre_header_grace == expected


def test_anysearch_config_loads_private_key_without_exposing_it(startup_env, capsys):
    tmp_path, _ = startup_env
    key_path = tmp_path / "anysearch.key"
    key_path.write_text("ANYSEARCH-STARTUP-SECRET\n", encoding="utf-8")
    (tmp_path / "config.yaml").write_text(
        "debug: true\nenable_anysearch: true\n"
        f"anysearch_api_key_file: {key_path}\n"
        "anysearch_base_url: http://127.0.0.1:9000/search-prefix\n"
        "anysearch_timeout: 60\nanysearch_extract_timeout: 120\nlog_anysearch_requests: false\n",
        encoding="utf-8",
    )
    main_module.main()
    assert state.enable_anysearch is True
    assert state.anysearch_api_key == "ANYSEARCH-STARTUP-SECRET"
    assert state.anysearch_timeout == 60
    assert state.anysearch_extract_timeout == 120
    assert state.log_anysearch_requests is False
    captured = capsys.readouterr()
    for path in ("/v1/search", "/v1/extract", "/v1/sub-domains"):
        assert f"AnySearch API: http://localhost:8313{path}" in captured.out
    assert "ANYSEARCH-STARTUP-SECRET" not in captured.out + captured.err


def test_invalid_anysearch_key_does_not_leak_during_startup(startup_env, capsys):
    tmp_path, fake_app = startup_env
    key_path = tmp_path / "anysearch.key"
    key_path.write_text("STARTUP-SECRET with spaces\n", encoding="utf-8")
    (tmp_path / "config.yaml").write_text(
        f"debug: true\nanysearch_api_key_file: {key_path}\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        main_module.main()
    fake_app.run.assert_not_called()
    captured = capsys.readouterr()
    assert "STARTUP-SECRET" not in captured.out + captured.err


@pytest.mark.parametrize("config_text, expected_days, expected_warning", [
    ("save_request_to_file: false\n", 7, "no longer turns request logging off"),
    ("save_request_to_file: true\n", 0, "keep request logs forever"),
    ("save_request_to_file: true\nrequest_log_retention_days: 2\n", 2, "is deprecated and ignored"),
    ("cache_max_request_size: 1048576\n", 7, "'cache_max_request_size' is ignored"),
])
def test_deprecated_request_log_settings_warn_and_still_start(
        startup_env, capsys, config_text, expected_days, expected_warning):
    tmp_path, fake_app = startup_env
    (tmp_path / "config.yaml").write_text(config_text, encoding="utf-8")

    main_module.main()

    fake_app.run.assert_called_once()
    assert state.request_log_retention_days == expected_days
    assert expected_warning in capsys.readouterr().out


def test_server_enables_request_log_cleanup_only_after_loading_config(startup_env):
    tmp_path, fake_app = startup_env
    (tmp_path / "config.yaml").write_text("request_log_retention_days: 0\n", encoding="utf-8")
    seen = []
    original = main_module.request_log.cleanup_if_new_day

    def record(*args, **kwargs):
        seen.append((main_module.request_log.cleanup_enabled, state.request_log_retention_days))
        return original(*args, **kwargs)

    with mock.patch.object(main_module.request_log, "cleanup_if_new_day", record):
        main_module.main()

    assert seen == [(True, 0)]


def test_invalid_request_log_retention_aborts_startup(startup_env, capsys):
    tmp_path, fake_app = startup_env
    (tmp_path / "config.yaml").write_text("request_log_retention_days: -3\n", encoding="utf-8")

    with pytest.raises(SystemExit):
        main_module.main()

    fake_app.run.assert_not_called()
    assert "request_log_retention_days" in capsys.readouterr().err
