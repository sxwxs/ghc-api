#!/usr/bin/env python3
"""Check whether the current package version should be released.

Outputs key=value pairs (written to GITHUB_OUTPUT when present, otherwise stdout):
  - version: parsed package version from ghc_api/__init__.py
  - tag: git tag name (v<version>)
  - should_release: "true" or "false"
  - release_pypi: "true" or "false"
  - release_github: "true" or "false"
  - reason: short human-readable summary
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INIT_PATH = ROOT / "ghc_api" / "__init__.py"
SETUP_PATH = ROOT / "setup.py"
PYPI_PROJECT = "ghc-api"

VERSION_RE = re.compile(r'^__version__\s*=\s*["\']([^"\']+)["\']', re.MULTILINE)
# PEP 440 canonical-ish check for common release / pre-release formats
PEP440_RE = re.compile(
    r"^\d+(?:\.\d+)*(?:(?:a|b|rc)\d+)?(?:\.post\d+)?(?:\.dev\d+)?$"
)


def parse_version_from_text(text: str, source: str) -> str:
    match = VERSION_RE.search(text)
    if not match:
        raise ValueError(f"Unable to find __version__ in {source}")
    return match.group(1).strip()


def read_init_version() -> str:
    return parse_version_from_text(INIT_PATH.read_text(encoding="utf-8"), str(INIT_PATH))


def read_setup_version() -> str:
    proc = subprocess.run(
        [sys.executable, str(SETUP_PATH), "--version"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"setup.py --version failed (exit {proc.returncode}): {detail}")
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        raise ValueError("setup.py --version produced no output")
    return lines[-1]


def git_read_version(ref: str) -> str | None:
    if not ref or set(ref) == {"0"}:
        return None
    proc = subprocess.run(
        ["git", "show", f"{ref}:ghc_api/__init__.py"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return None
    try:
        return parse_version_from_text(proc.stdout, f"{ref}:ghc_api/__init__.py")
    except ValueError:
        return None


def git_tag_exists(tag: str) -> bool:
    proc = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"refs/tags/{tag}"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    if proc.returncode == 0:
        return True
    remote = subprocess.run(
        ["git", "ls-remote", "--tags", "origin", f"refs/tags/{tag}"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    return remote.returncode == 0 and bool(remote.stdout.strip())


def pypi_version_exists(project: str, version: str) -> bool:
    url = f"https://pypi.org/pypi/{project}/{version}/json"
    req = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "User-Agent": "ghc-api-release-check"},
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                return bool(data.get("urls")) or data.get("info", {}).get("version") == version
            return False
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return False
        raise


def github_release_exists(repo: str, tag: str, token: str | None) -> bool:
    if not repo:
        return False
    url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "ghc-api-release-check",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status == 200
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return False
        raise


def is_prerelease(version: str) -> bool:
    return bool(re.search(r"(?:a|b|rc|dev)\d+", version))


def write_outputs(outputs: dict[str, str]) -> None:
    github_output = os.environ.get("GITHUB_OUTPUT")
    if github_output:
        with open(github_output, "a", encoding="utf-8") as fh:
            for key, value in outputs.items():
                fh.write(f"{key}={value}\n")
    for key, value in outputs.items():
        print(f"{key}={value}")


def evaluate(
    *,
    before_sha: str | None,
    force: bool,
    repo: str,
    github_token: str | None,
    skip_remote_checks: bool = False,
) -> dict[str, str]:
    init_version = read_init_version()
    if not PEP440_RE.match(init_version):
        raise ValueError(f"Invalid package version format: {init_version!r}")

    setup_version = read_setup_version()
    if setup_version != init_version:
        raise ValueError(
            f"Version mismatch: ghc_api/__init__.py has {init_version!r} "
            f"but setup.py reports {setup_version!r}"
        )

    tag = f"v{init_version}"
    prerelease = "true" if is_prerelease(init_version) else "false"
    prev_version = git_read_version(before_sha) if before_sha else None
    version_changed = prev_version is not None and prev_version != init_version

    if skip_remote_checks:
        on_pypi = False
        has_release = False
        has_tag = False
    else:
        on_pypi = pypi_version_exists(PYPI_PROJECT, init_version)
        has_release = github_release_exists(repo, tag, github_token)
        has_tag = git_tag_exists(tag)

    if force:
        release_pypi = not on_pypi
        release_github = not has_release
        should_release = release_pypi or release_github
        if should_release:
            reason = (
                f"Manual dispatch for {init_version} "
                f"(pypi={'pending' if release_pypi else 'exists'}, "
                f"github_release={'pending' if release_github else 'exists'})"
            )
        else:
            reason = f"{init_version} is already published on both PyPI and GitHub Releases"
    else:
        if prev_version is not None and not version_changed:
            release_pypi = False
            release_github = False
            should_release = False
            reason = f"Version unchanged ({init_version})"
        elif on_pypi and has_release:
            release_pypi = False
            release_github = False
            should_release = False
            reason = f"{init_version} is already published on PyPI and GitHub Releases"
        elif not version_changed and (has_tag or on_pypi):
            # Fallback when before_sha is unavailable (e.g. shallow clone / initial push):
            # only release if this version has never been tagged or uploaded to PyPI.
            release_pypi = False
            release_github = False
            should_release = False
            reason = f"{init_version} already exists (tag={has_tag}, pypi={on_pypi})"
        else:
            release_pypi = not on_pypi
            release_github = not has_release
            should_release = release_pypi or release_github
            if prev_version:
                reason = f"Version bumped {prev_version} -> {init_version}"
            else:
                reason = f"Unpublished version {init_version} detected"

    return {
        "version": init_version,
        "tag": tag,
        "prerelease": prerelease,
        "should_release": "true" if should_release else "false",
        "release_pypi": "true" if release_pypi else "false",
        "release_github": "true" if release_github else "false",
        "reason": reason,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check if ghc-api should be released.")
    parser.add_argument(
        "--before-sha",
        default=os.environ.get("GITHUB_EVENT_BEFORE", ""),
        help="Previous commit SHA on the pushed branch (from github.event.before).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Evaluate even if version did not change in the last commit (still skips already-published targets).",
    )
    parser.add_argument(
        "--repo",
        default=os.environ.get("GITHUB_REPOSITORY", ""),
        help="GitHub repository in owner/name form.",
    )
    parser.add_argument(
        "--skip-remote-checks",
        action="store_true",
        help="Skip PyPI/GitHub/git tag queries (for local dry-run).",
    )
    args = parser.parse_args(argv)

    outputs = evaluate(
        before_sha=args.before_sha or None,
        force=args.force,
        repo=args.repo,
        github_token=os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN"),
        skip_remote_checks=args.skip_remote_checks,
    )
    write_outputs(outputs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
