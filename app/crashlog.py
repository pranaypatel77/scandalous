# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""What the app was doing when it went wrong, kept in the data folder for the next look.

- crash.log: a hard crash (a segmentation fault in Qt or the graphics driver) kills the process before Python can
  say anything; faulthandler writes every thread's Python stack there as it dies. Each start adds one line, so a stack
  under the last start line is the crash of that run.
- errors.log: a Python error the window caught and printed (in a slot, a paint, a thread), with its traceback and time.
- Qt's own warnings ("QBackingStore::endPaint() called with active painter", ...) go to errors.log too, each with the
  Python stack of the window's thread when it was raised, the first few times each one comes up.
The terminal still gets everything it got before."""
import faulthandler
import os
import sys
import threading
import time
import traceback

KEEP = 1_000_000        # bytes: a log longer than this at start is cut to its last half
QT_REPEATS = 3          # each distinct Qt warning is written with its stack this many times per run

_files = []             # kept open for faulthandler, which writes to the file descriptor as the process dies


def _trim(path):
    try:
        if os.path.getsize(path) > KEEP:
            with open(path, "rb") as f:
                f.seek(-KEEP // 2, os.SEEK_END)
                tail = f.read()
            with open(path, "wb") as f:
                f.write(tail)
    except OSError:
        pass


def _stamp():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def install(folder, qt=True):
    """Start keeping crash.log and errors.log in `folder`. -> (crash path, errors path)."""
    os.makedirs(folder, exist_ok=True)
    crash, errors = os.path.join(folder, "crash.log"), os.path.join(folder, "errors.log")
    for p in (crash, errors):
        _trim(p)
    f = open(crash, "a", buffering=1)
    f.write("%s start, pid %d\n" % (_stamp(), os.getpid()))
    f.flush()
    faulthandler.enable(file=f, all_threads=True)
    _files.append(f)

    def write(text):
        try:
            with open(errors, "a") as e:
                e.write(text if text.endswith("\n") else text + "\n")
        except OSError:
            pass

    before = sys.excepthook

    def hook(kind, value, tb):
        write("%s error, pid %d\n%s" % (_stamp(), os.getpid(), "".join(traceback.format_exception(kind, value, tb))))
        before(kind, value, tb)
    sys.excepthook = hook

    before_thread = threading.excepthook

    def thread_hook(args):
        write("%s error in thread %s, pid %d\n%s" % (
            _stamp(), getattr(args.thread, "name", "?"), os.getpid(),
            "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback))))
        before_thread(args)
    threading.excepthook = thread_hook

    if qt:
        _qt_messages(write)
    return crash, errors


def _qt_messages(write):
    """Qt's warnings to errors.log with the Python stack that was running when each came up."""
    from PySide6 import QtCore
    seen = {}
    kinds = {QtCore.QtMsgType.QtDebugMsg: "debug", QtCore.QtMsgType.QtInfoMsg: "info",
             QtCore.QtMsgType.QtWarningMsg: "warning", QtCore.QtMsgType.QtCriticalMsg: "critical",
             QtCore.QtMsgType.QtFatalMsg: "fatal"}

    def handler(kind, context, message):
        sys.stderr.write(message + "\n")                                   # as Qt would have printed it
        if kind in (QtCore.QtMsgType.QtDebugMsg, QtCore.QtMsgType.QtInfoMsg):
            return
        seen[message] = seen.get(message, 0) + 1
        if seen[message] > QT_REPEATS:
            if seen[message] in (10, 100, 1000):
                write("%s Qt %s, %d times so far: %s" % (_stamp(), kinds.get(kind, "?"), seen[message], message))
            return
        stack = "".join(traceback.format_stack()[:-1])
        write("%s Qt %s: %s\n%s" % (_stamp(), kinds.get(kind, "?"), message, stack))
    QtCore.qInstallMessageHandler(handler)
