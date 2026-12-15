# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The Claude API key for Scandalous's agent features, read at startup from a private file outside the repo.

    ~/.config/scandalous/keys/anthropic     the key saved in the Settings window
    ~/.config/scandalous/anthropic_key      the older hand-made file: one line, the key; chmod 600

An ANTHROPIC_API_KEY already in the environment wins, then the key saved in Settings, then the older file. The key
is never logged, shown or written anywhere.
"""
import os

from scandalous import paths, settings

KEY_FILE = os.path.join(paths.config_dir(), "anthropic_key")


def load_api_key(path=None, env=None):
    """Put the key from the file into the environment if none is set. -> a note for the status line ("" when all is
    well): no key, an empty file, or a file other users can read."""
    env = os.environ if env is None else env
    if env.get("ANTHROPIC_API_KEY"):
        return ""
    if path is None and settings.use_saved_key("anthropic", env):
        return ""
    path = path or KEY_FILE
    try:
        with open(path) as f:
            key = f.read().strip()
        mode = os.stat(path).st_mode & 0o077
    except OSError:
        return f"No API key for the AI model: put it in {path} (chmod 600) to turn on the agent features"
    if not key:
        return f"{path} is empty: the agent features stay off"
    settings.put_in_env("anthropic", key, env)
    return f"{path} can be read by other users: run chmod 600 on it" if mode else ""
