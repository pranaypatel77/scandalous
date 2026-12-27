# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The operation-list modeller: the part written as CAD operations, its numbers fitted to the scan, then checked."""
import os

from scandalous.cad import describe as D
from scandalous.cad import operations as OP
from scandalous.interfaces.modeller import Modeller, Result

SUFFIX = "_operations.json"


class OperationsModeller(Modeller):
    """Fits the operation list saved beside the scan (BASE_operations.json) to the scan. No model call: the list is
    written by hand for now (docs/operation-lists.md)."""

    id, name, version = "operations", "By operation list", "0.1"
    revisable = False

    def model(self, scan, notes=(), previous=None, words=None, log=print, record=None):
        path = (scan.get("base") or "") + SUFFIX
        if not scan.get("base") or not os.path.exists(path):
            raise ValueError("this scan has no operation list yet. This modeller fits a list written by hand and saved "
                             "as %s (see docs/operation-lists.md)" % (os.path.basename(path) if scan.get("base") else "BASE" + SUFFIX))
        ops = OP.load(path)
        P, frame, _ = D.model_frame(scan)
        log("Fitting the operation list to the scan…")
        r = OP.model(ops, P, log=log)
        g = r["grade"]
        match = {k: float(g[k]) for k in ("within", "within2", "median", "far", "seen")}
        V, F = D.mesh(r["solid"])
        return Result(
            solid=r["solid"],
            report={"operations": r["list"], "check": r["check"], "grade": match, "skipped": r["skipped"],
                    "measured": r["summary"].splitlines(),         # every number by name, the check by operation
                    "panel": OP.panel(r, os.path.basename(path))},  # what the window shows beside the model
            match=match,
            questions=[],
            revisable=False,
            V=D.from_board(V, frame), F=F,
            points=P, frame=frame,
            scan_seen=D.from_board(g["S"], frame),
            summary=r["summary"],
        )
