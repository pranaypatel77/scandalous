# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""numpy's requests for huge pages are off in Scandalous: on a machine whose memory is broken up they stall every
large array, and a memory guard then kills the app while meshing."""
import os
import subprocess
import sys

REPO = os.path.join(os.path.dirname(__file__), "..")
ASK = ("try:\n    from numpy._core import multiarray as m\nexcept ImportError:\n    from numpy.core import multiarray as m\n"
       "print(m._get_madvise_hugepage())")


def asked(code, **env):
    e = {k: v for k, v in os.environ.items() if k != "NUMPY_MADVISE_HUGEPAGE"}
    out = subprocess.run([sys.executable, "-c", code + "\n" + ASK], cwd=REPO, env=dict(e, **env), capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


def test_numpy_does_not_ask_for_huge_pages_whichever_is_loaded_first():
    assert asked("import numpy") == "True"                                      # numpy's own default on Linux
    assert asked("import scandalous\nimport numpy") == "False"
    assert asked("import numpy\nimport scandalous") == "False"


def test_the_users_own_setting_is_kept():
    assert asked("import scandalous\nimport numpy", NUMPY_MADVISE_HUGEPAGE="1") == "True"
    assert asked("import numpy\nimport scandalous", NUMPY_MADVISE_HUGEPAGE="1") == "True"


def test_the_app_sets_it_before_numpy_loads():
    src = open(os.path.join(REPO, "app", "scandalous.py")).read()
    assert src.index('os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")') < src.index("import numpy")
