"""Unit tests for the release detection helper (scripts/check_release.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest import mock

import pytest

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "check_release.py"
SPEC = importlib.util.spec_from_file_location("check_release", SCRIPT_PATH)
assert SPEC and SPEC.loader
check_release = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check_release)


def test_setup_version_matches_package_init():
    assert check_release.read_setup_version() == check_release.read_init_version()


def test_unchanged_version_skips_release():
    with (
        mock.patch.object(check_release, "read_init_version", return_value="1.0.40"),
        mock.patch.object(check_release, "read_setup_version", return_value="1.0.40"),
        mock.patch.object(check_release, "git_read_version", return_value="1.0.40"),
        mock.patch.object(check_release, "pypi_version_exists", return_value=True),
        mock.patch.object(check_release, "github_release_exists", return_value=False),
        mock.patch.object(check_release, "git_tag_exists", return_value=True),
    ):
        result = check_release.evaluate(
            before_sha="abc123",
            force=False,
            repo="sxwxs/ghc-api",
            github_token="tok",
        )

    assert result["should_release"] == "false"
    assert result["release_pypi"] == "false"
    assert result["release_github"] == "false"
    assert result["version"] == "1.0.40"
    assert result["tag"] == "v1.0.40"


def test_version_bump_triggers_both_pypi_and_github_release():
    with (
        mock.patch.object(check_release, "read_init_version", return_value="1.0.41"),
        mock.patch.object(check_release, "read_setup_version", return_value="1.0.41"),
        mock.patch.object(check_release, "git_read_version", return_value="1.0.40"),
        mock.patch.object(check_release, "pypi_version_exists", return_value=False),
        mock.patch.object(check_release, "github_release_exists", return_value=False),
        mock.patch.object(check_release, "git_tag_exists", return_value=False),
    ):
        result = check_release.evaluate(
            before_sha="abc123",
            force=False,
            repo="sxwxs/ghc-api",
            github_token="tok",
        )

    assert result["should_release"] == "true"
    assert result["release_pypi"] == "true"
    assert result["release_github"] == "true"
    assert result["prerelease"] == "false"
    assert result["tag"] == "v1.0.41"


def test_partial_publish_recovery_with_force():
    """If PyPI succeeded earlier but GitHub Release failed, force only publishes GitHub Release."""
    with (
        mock.patch.object(check_release, "read_init_version", return_value="1.0.41"),
        mock.patch.object(check_release, "read_setup_version", return_value="1.0.41"),
        mock.patch.object(check_release, "git_read_version", return_value="1.0.41"),
        mock.patch.object(check_release, "pypi_version_exists", return_value=True),
        mock.patch.object(check_release, "github_release_exists", return_value=False),
        mock.patch.object(check_release, "git_tag_exists", return_value=False),
    ):
        result = check_release.evaluate(
            before_sha="abc123",
            force=True,
            repo="sxwxs/ghc-api",
            github_token="tok",
        )

    assert result["should_release"] == "true"
    assert result["release_pypi"] == "false"
    assert result["release_github"] == "true"


def test_version_bump_skips_already_published_version():
    with (
        mock.patch.object(check_release, "read_init_version", return_value="1.0.40"),
        mock.patch.object(check_release, "read_setup_version", return_value="1.0.40"),
        mock.patch.object(check_release, "git_read_version", return_value="1.0.39"),
        mock.patch.object(check_release, "pypi_version_exists", return_value=True),
        mock.patch.object(check_release, "github_release_exists", return_value=True),
        mock.patch.object(check_release, "git_tag_exists", return_value=True),
    ):
        result = check_release.evaluate(
            before_sha="abc123",
            force=False,
            repo="sxwxs/ghc-api",
            github_token="tok",
        )

    assert result["should_release"] == "false"
    assert result["release_pypi"] == "false"
    assert result["release_github"] == "false"


def test_prerelease_version_flag():
    with (
        mock.patch.object(check_release, "read_init_version", return_value="1.1.0rc1"),
        mock.patch.object(check_release, "read_setup_version", return_value="1.1.0rc1"),
        mock.patch.object(check_release, "git_read_version", return_value="1.0.40"),
        mock.patch.object(check_release, "pypi_version_exists", return_value=False),
        mock.patch.object(check_release, "github_release_exists", return_value=False),
        mock.patch.object(check_release, "git_tag_exists", return_value=False),
    ):
        result = check_release.evaluate(
            before_sha="abc123",
            force=False,
            repo="sxwxs/ghc-api",
            github_token="tok",
        )

    assert result["should_release"] == "true"
    assert result["prerelease"] == "true"
    assert result["tag"] == "v1.1.0rc1"


def test_mismatched_setup_and_init_versions_fail():
    with (
        mock.patch.object(check_release, "read_init_version", return_value="1.0.41"),
        mock.patch.object(check_release, "read_setup_version", return_value="1.0.40"),
    ):
        with pytest.raises(ValueError, match="Version mismatch"):
            check_release.evaluate(
                before_sha="abc123",
                force=False,
                repo="sxwxs/ghc-api",
                github_token="tok",
                skip_remote_checks=True,
            )


def test_invalid_version_format_fails():
    with mock.patch.object(check_release, "read_init_version", return_value="not-a-version"):
        with pytest.raises(ValueError, match="Invalid package version"):
            check_release.evaluate(
                before_sha="abc123",
                force=False,
                repo="sxwxs/ghc-api",
                github_token="tok",
                skip_remote_checks=True,
            )
