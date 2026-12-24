# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""An operation list as a cadquery solid: the same operations, outlines and numbers the distance is taken from."""
import numpy as np

from scandalous.cad.operations import outlines as O
from scandalous.cad.operations.distance import copies, frame
from scandalous.cad.operations.oplist import PLANES, number

FAR = 2000.0            # mm: longer than any part, for an outline that trims from above


def of_operation(op, known):
    import cadquery as cq
    iu, iv, i_n = PLANES[op["plane"]]
    E = np.eye(3)
    lo, hi = number(op["from"], known), number(op["to"], known)
    if hi <= lo:
        raise ValueError("%s: it ends at or below where it starts" % op["name"])
    k, extra = O.shape(op["outline"], known)
    taper = number(op.get("taper", 0.0), known)
    back = op["plane"] == "xz"                                      # u x v points along -y: drawn from its far end
    if back and abs(taper) > 1e-6:
        raise ValueError("%s: a taper seen from the front (plane xz) cannot be built yet" % op["name"])
    out = None
    for su, sv in copies(op, known):
        o = E[i_n] * (hi if back else lo) + E[iu] * su + E[iv] * sv
        wp = cq.Workplane(cq.Plane(origin=tuple(o), xDir=tuple(E[iu]), normal=tuple(-E[i_n] if back else E[i_n])))
        wp = wp.placeSketch(O.sketch(k, extra))
        s = wp.extrude(hi - lo, taper=taper) if abs(taper) > 1e-6 else wp.extrude(hi - lo)
        out = s if out is None else out.union(s)
    if "within" in op:
        k2, e2 = O.shape(op["within"], known)
        out = out.intersect(cq.Workplane("XY").workplane(offset=-FAR / 2).placeSketch(O.sketch(k2, e2)).extrude(FAR))
    fr = frame(op, known)
    if fr is not None:
        turn, tilt = number(op["frame"][3], known), number(op["frame"][4], known)
        out = out.rotate((0, 0, 0), (1, 0, 0), tilt).rotate((0, 0, 0), (0, 0, 1), turn).translate(tuple(fr[0]))
    return out


def of_part(ops, known):
    """The part in its own frame -> (cadquery shape, [what could not be built]). An operation the kernel cannot
    build is left out and named, so one bad operation does not cost the model."""
    s, skipped = None, []
    for op in ops["operations"]:
        try:
            o = of_operation(op, known)
            s = o if s is None else (s.union(o) if op["do"] == "add" else s.cut(o))
        except Exception as why:
            if s is None:
                raise ValueError("the first operation (%s) could not be built: %s" % (op["name"], why)) from None
            skipped.append("%s could not be built (%s)" % (op["name"], str(why) or type(why).__name__))
    return s.val(), skipped
