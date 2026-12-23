# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""A rim: the wall that runs round the outline of the part's face, as a tray's or an open box's sides.

Taken as separate blocks, a tray's walls came out as square-cornered strips of different heights, standing past the
rounded corners of its floor, with gaps where one strip met the next. A rim is measured once from the whole scan: the
wall's outside is the body's outline (its rounded rectangle), its thickness is where the scan finds the wall's inside
face, its height is the wall's top along most of its length, and where the top dips along a side, a cut-out is made: a
U (a half round at its foot) when it is about half as deep as it is wide or deeper, else a square notch."""
import numpy as np

from scandalous.cad.describe.frame import sdf_rrect

STATION = 1.0           # mm: the wall's top is read station by station along each side
DIP = 1.5               # mm: a stretch of top this far below the wall's height is a cut-out
FEW = 8                 # points a station needs for its top to be read
WELD = 0.5              # mm: the rim runs this far down into the face it stands on


def measure(body, f, notes):
    """The rim standing on face f, from the scan. -> the item's measured fields."""
    Q = body.Q
    A, B, Z = Q @ f.a, Q @ f.b, Q @ f.n - f.half
    w, h, r = float(f.sa), float(f.sb), float(min(body.rc, 0.49 * min(f.sa, f.sb)))
    inside = -sdf_rrect([0.0, 0.0, 0.0, w, h, r], np.c_[A, B])                 # mm in from the outline
    near = (inside > -1.0) & (inside < 6.0) & (Z > 1.0)
    if near.sum() < 500:
        raise ValueError("too little of a wall was scanned along the outline to find a rim")
    side, along = _sides(A[near], B[near], w, h)
    tops = {}
    for s in range(4):
        m = side == s
        k = np.floor(along[m] / STATION).astype(int)
        z = Z[near][m]
        tops[s] = {int(i): float(np.percentile(z[k == i], 95)) for i in np.unique(k) if (k == i).sum() >= FEW}
    every = np.array([t for s in tops.values() for t in s.values()])
    if len(every) < 20:
        raise ValueError("the wall's top could not be read along the outline")
    H = float(np.percentile(every, 75))                                       # the top along most of the wall
    band = (Z > 0.3 * H) & (Z < 0.8 * H) & (inside > -1.0) & (inside < 4.5)  # the wall's two faces, under any step
    if band.sum() < 200:
        raise ValueError("the wall was not scanned well enough to read its thickness")
    hist, edges = np.histogram(inside[band], np.arange(-1.0, 4.6, 0.1))
    mid = edges[:-1] + 0.05
    outer = float(mid[np.argmax(np.where(mid < 1.5, hist, 0))])              # its outside face, at the outline
    inner_bins = np.where(mid > outer + 0.8, hist, 0)                         # its inside face, further in
    if inner_bins.max() < 0.05 * hist.max():
        raise ValueError("the inside of the wall was not scanned: its thickness cannot be read")
    t = float(mid[np.argmax(inner_bins)]) - outer
    cuts = []
    for s, row in tops.items():
        cuts += _cutouts(s, row, H, w, h, r)
    if cuts:
        notes.append("%d cut-out%s in the rim, where its top dips" % (len(cuts), "" if len(cuts) == 1 else "s"))
    face = band & ((np.abs(inside - outer) < 0.6) | (np.abs(inside - outer - t) < 0.6))
    miss = np.minimum(np.abs(inside[face] - outer), np.abs(inside[face] - outer - t))
    return {"c": [0.0, 0.0], "height": H, "miss": float(np.median(miss)) if len(miss) else 0.0,
            "rim": {"w": w - 2 * outer, "h": h - 2 * outer, "r": max(r - outer, 0.0), "thickness": t, "cutouts": cuts}}


def _sides(A, B, w, h):
    """Which side of the outline each point is by (0: +a, 1: -a, 2: +b, 3: -b) and how far along it, mm."""
    da, db = w / 2 - np.abs(A), h / 2 - np.abs(B)
    on_a = da < db                                                             # an end: by a = +-w/2, along b
    side = np.where(on_a, np.where(A > 0, 0, 1), np.where(B > 0, 2, 3))
    return side, np.where(on_a, B, A)


def _cutouts(s, row, H, w, h, r):
    """The dips in one side's top -> cut-outs: side, centre along it, width, depth (from the top), round or not."""
    if not row:
        return []
    keys = sorted(row)
    lim = (h if s < 2 else w) / 2 - r                                         # the straight part of the side
    low = [i for i in keys if row[i] < H - DIP and abs((i + 0.5) * STATION) < lim]
    runs, cur = [], []
    for i in low:
        if cur and i - cur[-1] > 2:                                           # a station or two unread: same cut-out
            runs.append(cur); cur = []
        cur.append(i)
    if cur:
        runs.append(cur)
    out = []
    for run in runs:
        if len(run) < 2:
            continue
        a0, a1 = run[0] * STATION, (run[-1] + 1) * STATION
        width, depth = a1 - a0, H - min(row[i] for i in run)
        out.append({"side": int(s), "at": (a0 + a1) / 2, "width": width, "depth": depth,
                    "round": depth >= 0.35 * width})
    return out


def solid(f, it):
    """The rim as a cadquery solid on face f: the outline less the outline moved in by the thickness, cut-outs
    taken out."""
    p, H = it["rim"], it["height"]
    w, h, r, t = p["w"], p["h"], p["r"], p["thickness"]

    rim = _box(f, w, h, r, -WELD, H).cut(_box(f, w - 2 * t, h - 2 * t, max(r - t, 0.0), -WELD - 1.0, H + 1.0))
    for c in p["cutouts"]:
        rim = rim.cut(_cutter(f, c, w, h, t, H))
    return rim


def _box(f, W, Hh, R, z0, z1):
    from scandalous.cad.describe.solid import _plane
    s = _plane(f, z1).rect(W, Hh).extrude(-(z1 - z0))
    if R > 0.15:
        import cadquery as cq
        s = s.edges(cq.selectors.ParallelDirSelector(cq.Vector(*f.n))).fillet(min(R, 0.49 * min(W, Hh)))
    return s


def _cutter(f, c, w, h, t, H):
    """What a cut-out takes out of the wall: a slot down from above its top, ending in a half round when round."""
    import cadquery as cq
    s, x, W, D = c["side"], c["at"], c["width"], c["depth"]
    across = (w if s < 2 else h) / 2 - t / 2                                  # the wall's middle, from the centre
    sign = 1.0 if s in (0, 2) else -1.0
    centre = (sign * across, x) if s < 2 else (x, sign * across)
    deep = t + 2.0                                                            # right through the wall
    size = (deep, W) if s < 2 else (W, deep)
    foot = H - D + (W / 2 if c["round"] else 0.0)                             # where the straight part ends
    from scandalous.cad.describe.solid import _plane
    cut = _plane(f, H + 1.0).center(*centre).rect(*size).extrude(-(H + 1.0 - foot))
    if c["round"]:
        axis = np.array(f.a if s < 2 else f.b, float)
        o = f.n * (f.half + foot) + f.a * centre[0] + f.b * centre[1] - axis * deep / 2
        cut = cut.union(cq.Workplane("XY").add(cq.Solid.makeCylinder(W / 2, deep, cq.Vector(*o), cq.Vector(*axis))))
    return cut
