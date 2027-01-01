# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The operation-list modeller: the part as CAD says it, a list of operations, fitted to the scan and checked both ways.

The AI model writes the list from pictures of the scan and the user's notes; the list is saved beside the scan as
BASE_operations.json. After that:
- Model fits the saved list again, with no AI call (so a list edited by hand is used as it is);
- Update model, or a note not yet answered, has the AI rewrite the list with what the user said.
Delete the file to have the list written afresh."""
import os
import time

import numpy as np

from scandalous.cad import describe as D
from scandalous.cad import operations as OP
from scandalous.cad.operations import author
from scandalous.interfaces.modeller import Modeller, Result

SUFFIX = "_operations.json"


class OperationsModeller(Modeller):
    """Writes (with the AI model), fits and checks an operation list (docs/operation-lists.md)."""

    id, name, version = "operations", "By operation list", "0.2"
    revisable = True

    def model(self, scan, notes=(), previous=None, words=None, log=print, record=None):
        path = scan["base"] + SUFFIX if scan.get("base") else None
        t0 = time.time()
        P, frame, _ = D.model_frame(scan)
        c, B = frame
        mesh = None                                                # the scan's mesh in the board frame, as P is
        if scan.get("V") is not None and scan.get("F") is not None and len(scan["V"]):
            mesh = ((np.asarray(scan["V"], float) - c) @ B, np.asarray(scan["F"]))
        notes = list(notes)
        earlier = (previous.get("report") or {}).get("operations") if previous else None
        saved = OP.load(path) if earlier is None and path and os.path.exists(path) else None
        have = earlier or saved
        kept = OP.kept_frame(have, P)                              # the frame the list was written in, when it has it
        R, o = kept if kept is not None else OP.part_frame(P)
        took = {"frame": round(time.time() - t0, 1)}
        to_part = lambda X: ((np.asarray(X, float) - c) @ B - o) @ R                    # the scan's frame -> the list's

        def said(which):
            return "\n".join(p for p in (words, author.note_lines(which, to_part)) if p) or None

        if have is None:
            r = author.write(P, said(notes), record=record, log=log, mesh=mesh, frame=(R, o))
        elif words or any(n.open() for n in notes):
            measured = "\n".join((previous.get("report") or {}).get("measured", [])) if previous else ""
            r = author.revise(have, P, said([n for n in notes if n.open()]), measured, record=record, log=log, mesh=mesh, frame=(R, o))
        else:
            log("Fitting the saved operation list to the scan…")
            r = dict(OP.model(saved, P, log=log, mesh=mesh, frame=(R, o)), answer={"questions": []})
        OP.keep_frame(r["list"], P, (R, o))
        if path and ("rounds" in r or kept is None):               # the AI wrote or rewrote it, or its frame is new:
            OP.dump(r["list"], path)                               # keep it beside the scan
        took["model"] = round(time.time() - t0 - took["frame"], 1)

        g = r["grade"]
        match = {k: float(g[k]) for k in ("within", "within2", "median", "far", "seen")}
        V, F = D.mesh(r["solid"])
        asked = [(q["ask"], tuple(float(v) for v in D.from_board(np.asarray(q["at"], float) @ R.T + o, frame))
                  if len(q["at"]) == 3 else None) for q in r["answer"]["questions"]]
        return Result(
            solid=r["solid"],
            report={"operations": r["list"], "check": r["check"], "grade": match, "skipped": r["skipped"],
                    "seconds": took,                               # how long the frame and the rest took
                    "measured": r["summary"].splitlines(),         # every number by name, the check by operation
                    "panel": OP.panel(r, os.path.basename(path) if path else "the saved list")},
            match=match,
            questions=asked,
            revisable=True,
            V=D.from_board(V, frame), F=F,
            points=P, frame=frame,
            scan_seen=D.from_board(g["S"], frame),
            summary=r["summary"],
            notes_used=author.answered(OP.normalise(r["list"]), notes, to_part),
        )
