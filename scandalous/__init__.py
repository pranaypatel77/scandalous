# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""3D scanning on Linux, from scan to CAD model.

The scanner itself is a driver plugin (plugins/drivers/einscan_hx/): the core imports
nothing from it, and the app asks the registry (scandalous.interfaces.driver.get_driver) for a driver. The scan pipeline's stages
(scandalous.pipeline) are extension points too (plugins/stages/): the app's workers run them through scandalous.pipeline,
and the data between them is documented there.
"""
import os
import sys

# numpy asks the kernel for huge pages for every large array. Where memory is too broken up to give them (a machine
# that also holds a large model in memory), each request stalls while the kernel tries: the work crawls, the stalls
# count as memory pressure, and a memory guard (systemd-oomd) kills the program, or the terminal it runs in, while
# gigabytes are free. So they are off unless the user sets NUMPY_MADVISE_HUGEPAGE themselves.
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
if "numpy" in sys.modules and os.environ["NUMPY_MADVISE_HUGEPAGE"] == "0":     # numpy was loaded first: tell it now
    try:
        try:
            from numpy._core import multiarray as _m
        except ImportError:
            from numpy.core import multiarray as _m
        _m._set_madvise_hugepage(False)
    except Exception:                                                          # a numpy without the switch
        pass
