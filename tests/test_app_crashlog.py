# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""crash.log and errors.log: what the app was doing when it went wrong."""
import faulthandler
import subprocess
import sys
import threading

import pytest

from app import crashlog


@pytest.fixture
def restore():
    hook, thread_hook = sys.excepthook, threading.excepthook
    yield
    sys.excepthook, threading.excepthook = hook, thread_hook
    faulthandler.disable()
    from PySide6 import QtCore
    QtCore.qInstallMessageHandler(None)


def test_errors_and_qt_warnings_are_kept_with_their_stack(tmp_path, restore):
    crash, errors = crashlog.install(str(tmp_path))
    assert "start, pid" in open(crash).read()
    try:
        raise ValueError("a slot went wrong")
    except ValueError:
        sys.excepthook(*sys.exc_info())
    t = threading.Thread(target=lambda: 1 / 0, name="worker")
    t.start(); t.join()
    from PySide6 import QtCore

    def painting():
        QtCore.qWarning("QBackingStore::endPaint() called with active painter")
    for _ in range(5):
        painting()
    text = open(errors).read()
    assert "ValueError: a slot went wrong" in text
    assert "error in thread worker" in text and "ZeroDivisionError" in text
    assert text.count("called with active painter\n") == crashlog.QT_REPEATS   # the first few, each with its stack
    assert "in painting" in text


def test_a_hard_crash_leaves_the_python_stack_in_crash_log(tmp_path):
    code = ("import sys; sys.path.insert(0, %r); from app import crashlog; crashlog.install(%r, qt=False)\n"
            "def deep():\n    import ctypes; ctypes.string_at(0)\n"
            "deep()\n") % (str(__import__('pathlib').Path(__file__).resolve().parents[1]), str(tmp_path))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=60)
    assert r.returncode != 0
    text = (tmp_path / "crash.log").read_text()
    assert "start, pid" in text and "Fatal Python error" in text and "in deep" in text


def test_a_long_log_is_cut_at_start(tmp_path, restore):
    (tmp_path / "errors.log").write_text("x" * (crashlog.KEEP + 10))
    crashlog.install(str(tmp_path), qt=False)
    assert (tmp_path / "errors.log").stat().st_size <= crashlog.KEEP // 2 + 1
