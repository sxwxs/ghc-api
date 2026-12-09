"""Global application state management"""

import os
import threading
from typing import Dict, Optional


# Environment variables
GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN", "")


class State:
    """Global application state.

    Configuration attributes are initialized from ``ghc_api.settings.SETTINGS``
    so defaults exist in one place. Runtime-only fields (tokens, model catalog,
    locks) live directly below.
    """

    def __init__(self):
        # Runtime-only fields (not in config.yaml)
        self.github_token: str = GITHUB_TOKEN
        self.github_token_source: str = "environment" if GITHUB_TOKEN else "unconfigured"
        self.copilot_token: Optional[str] = None
        self.models: Optional[Dict] = None
        self.token_expires_at: float = 0
        self.token_lock = threading.Lock()
        self.token_refresh_last_attempt_at: Optional[float] = None
        self.token_refresh_last_success_at: Optional[float] = None
        self.token_refresh_last_succeeded: Optional[bool] = None
        self.token_refresh_last_error: Optional[str] = None
        self.token_usage_reporter_started: bool = False

        # Configuration fields (defaults live in settings.py)
        from .settings import init_state_defaults

        init_state_defaults(self)

    @property
    def editor_plugin_version(self) -> str:
        """Get the editor plugin version string"""
        return f"copilot-chat/{self.copilot_version}"

    @property
    def user_agent(self) -> str:
        """Get the user agent string"""
        return f"GitHubCopilotChat/{self.copilot_version}"


# Global state instance
state = State()
