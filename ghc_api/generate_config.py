import os
import platform

from .settings import render_default_config
from .utils import get_config_dir


def generate_config_file():
    """Write the commented default config.yaml unless one exists; return its path.

    Only writes the file. Opening it for editing is the CLI's job
    (``open_config_in_editor``), so callers such as tests never launch an editor.
    """
    config_dir = get_config_dir()
    os.makedirs(config_dir, exist_ok=True)

    config_path = os.path.join(config_dir, "config.yaml")

    if os.path.exists(config_path):
        print(f"Configuration file already exists at: {config_path}")
    else:
        with open(config_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(render_default_config())

    print(f"Configuration file generated at: {config_path}")
    return config_path


def open_config_in_editor(config_path):
    """On Windows, open the config in Notepad and wait until it is closed, so
    edits made on first run are picked up by the startup that follows."""
    if platform.system() == "Windows":
        try:
            os.system(f"notepad {config_path}")
        except Exception:
            pass
