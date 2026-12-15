# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The model provider's key, saved by the app's Settings window in the user's config folder.

    ~/.config/scandalous/keys/<provider>    one line, the key; chmod 600

One file per provider, so a second provider (a plugin) can keep its own key beside the first. An environment
variable already set wins: the file is not read and the Settings window says so. The key is never logged, shown
or written anywhere — at most its last four characters are reported, so the user can tell which key is set.
"""
import os

from scandalous import paths

CONFIG_DIR = paths.config_dir()
KEYS_DIR = os.path.join(CONFIG_DIR, "keys")


def key_path(name, config_dir=None):
    """Where a provider's key is saved: <config folder>/keys/<provider>."""
    return os.path.join(config_dir or CONFIG_DIR, "keys", name)


def save_key(name, key, config_dir=None):
    """Save a provider's key in a file only the user can read (mode 0600). -> the path.

    The key is written and the file chmod'ed in the same step, so it is never world-readable, and it is not
    echoed back or logged on the way."""
    path = key_path(name, config_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(key + "\n")
    os.chmod(path, 0o600)
    return path


def remove_key(name, config_dir=None):
    """Remove a provider's key file. -> True when there was one, False when there was none."""
    var = env_var(name)
    if os.environ.get(var) and os.environ.get(var) == _OURS.pop(var, None):
        del os.environ[var]                      # the app put it there from this file: it goes with the file
    try:
        os.remove(key_path(name, config_dir))
        return True
    except OSError:
        return False


_OURS = {}      # variable -> the key this app put in the environment from a saved file: not the user's own setting


def env_var(name):
    """The environment variable a provider's key is read from: ``anthropic`` -> ``ANTHROPIC_API_KEY``."""
    return name.upper() + "_API_KEY"


def set_by_user(name, env=None):
    """Whether the provider's variable was set outside the app (it wins), not put there by the app from a file."""
    env = os.environ if env is None else env
    var = env_var(name)
    return bool(env.get(var)) and env.get(var) != _OURS.get(var)


def put_in_env(name, key, env=None):
    """Put a key read from a file where the provider reads it, remembered as the app's own doing."""
    env = os.environ if env is None else env
    env[env_var(name)] = _OURS[env_var(name)] = key


def use_saved_key(name, env=None, config_dir=None):
    """Put the provider's saved key in the environment, which is where a provider reads it, so a key saved in
    Settings is the one requests are made with, at once. A variable the user set wins and is left alone.
    -> True when a key is in the environment afterwards."""
    env = os.environ if env is None else env
    if set_by_user(name, env):
        return True
    key, _note = read_key(name, env={}, config_dir=config_dir)
    if key:
        put_in_env(name, key, env)
    return bool(env.get(env_var(name)))


def read_key(name, env=None, config_dir=None):
    """The key a provider would use, without touching the environment. -> (key, note): the key ("" when none)
    and a note for the window ("from the environment" when the variable wins, "" when all is well, a reason
    when there is no key). The key itself is never put in the note. The environment variable for a provider is
    its name upper-cased with ``_API_KEY`` (``fake`` -> ``FAKE_API_KEY``, ``anthropic`` -> ``ANTHROPIC_API_KEY``)."""
    env = os.environ if env is None else env
    if set_by_user(name, env):
        return env[env_var(name)], "from the environment"
    path = key_path(name, config_dir)
    try:
        with open(path) as f:
            key = f.read().strip()
        mode = os.stat(path).st_mode & 0o077
    except OSError:
        return "", ""
    if not key:
        return "", "the key file is empty"
    if mode:
        return key, f"{path} can be read by other users: run chmod 600 on it"
    return key, ""


def describe_key(name, env=None, config_dir=None):
    """What the Settings window shows about a provider's key, without the key itself:
    (display, key_set) — "a key is set, …ends with 1234" or "no key", and whether a key is in force."""
    key, note = read_key(name, env=env, config_dir=config_dir)
    if not key:
        return "no key" + (f" ({note})" if note else ""), False
    tail = "…ends with " + key[-4:] if len(key) >= 4 else "…a key is set"
    if note == "from the environment":
        return "a key is set, " + tail + " (from the environment: it wins over the saved key)", True
    return "a key is set, " + tail, True
