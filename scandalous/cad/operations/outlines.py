# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Outlines: the flat shapes an operation pushes through. Each is measured (its signed distance in the plane) and
drawn (a cadquery sketch) from the same few values, so what is fitted is what is built.

    {"circle": [cu, cv, d]}                     {"rectangle": [cu, cv, w, h, corner radius]}
    {"u": [cu, bottom, width, top]}             a slot with a half round at its bottom, open towards `top`
    {"offset": [outline, d]}                    another outline moved out by d (in by -d)
    {"points": [[u, v], ...]}                   any closed outline
    {"traced": {"z": [lo, hi], ...}}            the scan's own outline, seen square to the operation's plane, of
                                                the points within those limits: for a shape no simple outline says.
                                                "into": d carries its lowest edge d further down, into what it stands on"""
import functools

import numpy as np

from scandalous.cad.operations.oplist import number

CELL = 0.4              # mm: the cell a traced outline is read on
TRACE = 0.25            # mm: a traced outline is straightened to within this
FEW = 0.05              # a cell with fewer points than this share of a well-filled cell's is not part of the outline
EDGE = 1.5              # mm: scan points this near the traced cells' edge are that edge's own, not a face inside it
FINER = 4               # the outline is drawn on a grid this many times finer than the cells it was read on
SAMPLE = 200_000        # points the edge's place is read from
MANY = 24               # corners: an outline of more points than this is measured from a map of it, not edge by edge
FINE = 0.1              # mm: the cell of that map (it is read between cells, so it is good to a few hundredths)
MARGIN = 5.0            # mm: how far round the outline the map reaches; further out the distance is only roughly right


def shape(outline, known):
    """An outline with its numbers worked out and offsets folded in -> (kind, values...), and what is left of an
    offset that cannot be folded in (an offset of points)."""
    (kind, a), = outline.items()
    if kind == "offset":
        k, extra = shape(a[0], known)
        d = number(a[1], known)
        if k[0] == "circle":
            return ("circle", k[1], k[2], k[3] + 2 * d), extra
        if k[0] == "rectangle":
            return ("rectangle", k[1], k[2], k[3] + 2 * d, k[4] + 2 * d, max(k[5] + d, 0.0)), extra
        if k[0] == "u":
            return ("u", k[1], k[2] - d, k[3] + 2 * d, k[4]), extra
        return k, extra + d
    if kind == "points":
        return ("points", tuple((number(q[0], known), number(q[1], known)) for q in a)), 0.0
    if kind == "traced":
        raise ValueError("a traced outline is read from the scan before it is used")
    return (kind,) + tuple(number(e, known) for e in a), 0.0


def _rectangle(u, v, cu, cv, w, h, r):
    r = min(max(r, 0.0), 0.5 * min(w, h))
    q = np.abs(np.c_[u - cu, v - cv]) - [w / 2 - r, h / 2 - r]
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - r


def _points(u, v, pts):
    pts = np.asarray(pts, float)
    q = np.c_[u, v]
    d = np.full(len(q), np.inf)
    inside = np.zeros(len(q), bool)
    for p0, p1 in zip(pts, np.roll(pts, -1, axis=0)):
        e, w = p1 - p0, q - p0
        t = np.clip((w @ e) / max(e @ e, 1e-12), 0, 1)
        d = np.minimum(d, np.linalg.norm(w - t[:, None] * e, axis=1))
        cross = (p0[1] <= q[:, 1]) != (p1[1] <= q[:, 1])
        with np.errstate(divide="ignore", invalid="ignore"):
            at = p0[0] + (q[:, 1] - p0[1]) * e[0] / e[1]
        inside ^= cross & (q[:, 0] < at)
    return np.where(inside, -d, d)


def _section(V, F, w, lo, size, cell):
    """Where a closed mesh is solid on the plane at height w -> cells (size) from corner lo. V: its corners as
    (u, v, w); F: its triangles."""
    import cv2
    d = V[:, 2] - w
    d[d == 0] = 1e-9
    up = d > 0
    T = F[up[F].any(1) & ~up[F].all(1)]
    if not len(T):
        return np.zeros(size, bool)
    a, b = T[:, [0, 1, 2]], T[:, [1, 2, 0]]                                    # each triangle's three edges
    cross = up[a] != up[b]
    t = d[a] / np.where(cross, d[a] - d[b], 1.0)
    at = V[a][:, :, :2] + (V[b] - V[a])[:, :, :2] * t[:, :, None]              # where each edge meets the plane
    two = np.argsort(~cross, axis=1, kind="stable")[:, :2]                     # the two edges that do
    seg = np.take_along_axis(at, two[:, :, None], axis=1)
    img = np.zeros((size[1] + 2, size[0] + 2), np.uint8)                        # a free rim, so outside is one piece
    cv2.polylines(img, list(np.round((seg - lo) / cell).astype(np.int32) + 1), False, 1)
    out = img.copy()
    cv2.floodFill(out, None, (0, 0), 2)
    return (out != 2)[1:-1, 1:-1].T


def section(V, F, levels, box, cell=FINE, tol=TRACE, into=0.0):
    """The outline of a closed mesh where it is cut square to its third axis -> a closed outline [[u, v], ...], or
    None when the mesh is not closed there. The scan's own points only give an outline where they go all the way
    round; a face that was not scanned, or one that runs into the rest of the part, leaves a shell with no inside.
    The mesh has an inside everywhere. V: corners as (u, v, w); levels: the heights w to cut at (what is solid at
    any of them is taken: the part as it is seen along the push, as the points' own outline is); box: ((u0, v0), (u1, v1)), the
    part of the cut that is this outline's."""
    import cv2
    from scipy import ndimage
    V = np.asarray(V, float)
    lo = V[:, :2].min(0) - 4 * cell                                            # the whole cut is drawn, so that what
    size = np.ceil((V[:, :2].max(0) + 4 * cell - lo) / cell).astype(int)       # is outside it is known
    votes = sum(_section(V, F, w, lo, size, cell).astype(np.int16) for w in levels)
    i0 = np.clip(np.floor((np.asarray(box[0]) - lo) / cell).astype(int), 0, size)
    i1 = np.clip(np.ceil((np.asarray(box[1]) - lo) / cell).astype(int), 0, size)
    m = (votes > 0)[i0[0]:i1[0], i0[1]:i1[1]]
    lo = lo + i0 * cell
    lab, n = ndimage.label(m)
    if n > 1:
        m = lab == 1 + int(np.argmax(ndimage.sum(m, lab, range(1, n + 1))))
    if m.sum() * cell * cell < 1.0:
        return None
    m = ndimage.binary_fill_holes(m)
    if into > 0:
        low = np.where(m.any(1), m.argmax(1), m.shape[1])
        feet = low <= low.min() + 2
        k = int(np.ceil(into / cell))
        m = np.pad(m, ((0, 0), (k, 0)))
        m[feet, low.min():k + low.min() + 1] = True
        lo = lo - [0, k * cell]
    m = np.pad(m, 1)
    cs, _ = cv2.findContours(m.T.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    p = cv2.approxPolyDP(max(cs, key=len), tol / cell, True).reshape(-1, 2).astype(float)
    if len(p) < 3:
        return None
    return ((p - 0.5) * cell + lo).round(3).tolist()


@functools.lru_cache(maxsize=16)
def _map(pts):
    """A long outline as a map of signed distance: -> (corner of the map, cell, the map). A traced outline has
    hundreds of corners and is asked about millions of points; edge by edge that is minutes."""
    import cv2
    from scipy import ndimage
    p = np.asarray(pts, float)
    lo, hi = p.min(0) - MARGIN, p.max(0) + MARGIN
    cell = max(FINE, float(np.sqrt(np.prod(hi - lo) / 8e6)))
    size = np.ceil((hi - lo) / cell).astype(int) + 1
    inside = np.zeros((size[1], size[0]), np.uint8)
    cv2.fillPoly(inside, [np.round((p - lo) / cell).astype(np.int32)], 1)
    inside = inside.T.astype(bool)
    d = np.where(inside, 0.5 - ndimage.distance_transform_edt(inside), ndimage.distance_transform_edt(~inside) - 0.5)
    return lo, cell, (d * cell).astype(np.float32)


def _mapped(u, v, pts):
    from scipy import ndimage
    lo, cell, d = _map(pts)
    q = (np.c_[u, v] - lo) / cell
    top = np.array(d.shape) - 1
    near = np.clip(q, 0, top)
    out = ndimage.map_coordinates(d, near.T, order=1, mode="nearest")
    return out + np.linalg.norm(q - near, axis=1) * cell                      # beyond the map: at least this far


def distance(k, extra, u, v):
    """Signed distance of points (u, v) from a worked-out outline: negative inside."""
    if k[0] == "circle":
        d = np.hypot(u - k[1], v - k[2]) - k[3] / 2
    elif k[0] == "rectangle":
        d = _rectangle(u, v, *k[1:])
    elif k[0] == "u":
        cu, bottom, width, top = k[1:]
        r = width / 2
        d = np.hypot(u - cu, v - (bottom + r)) - r
        if top > bottom + r:
            d = np.minimum(d, _rectangle(u, v, cu, (bottom + r + top) / 2, width, top - bottom - r, 0.0))
    else:
        d = _mapped(u, v, k[1]) if len(k[1]) > MANY else _points(u, v, k[1])
    return d - extra


def sketch(k, extra):
    """The same outline as a cadquery sketch."""
    import cadquery as cq
    if extra:
        raise ValueError("an offset of an outline of points is measured but cannot be built yet")
    if k[0] == "circle":
        return cq.Sketch().push([(k[1], k[2])]).circle(k[3] / 2)
    if k[0] == "rectangle":
        cu, cv, w, h, r = k[1:]
        s = cq.Sketch().push([(cu, cv)]).rect(w, h)
        r = min(r, 0.49 * min(w, h))
        return s.reset().vertices().fillet(r) if r > 0.05 else s
    if k[0] == "u":
        cu, bottom, width, top = k[1:]
        r = width / 2
        s = cq.Sketch().push([(cu, bottom + r)]).circle(r)
        if top > bottom + r:
            s = s.reset().push([(cu, (bottom + r + top) / 2)]).rect(width, top - bottom - r)
        return s.clean()
    return cq.Sketch().polygon([tuple(q) for q in k[1]] + [tuple(k[1][0])])


def _edge_level(d, bin_=0.1):
    """Where the surface is, as a level of the traced cells' distance field, from the scan points' own distances d
    (negative inside). Two cases look different: an edge seen end-on is a ridge of points (a wall's face, seen from
    above), and the surface is the ridge's middle; a face seen flat-on is a plain of points that stops, and the
    surface is where the plain falls to half its height."""
    n = np.histogram(d, np.arange(-2 * EDGE, EDGE + bin_ / 2, bin_))[0].astype(float)
    mid = np.arange(-2 * EDGE, EDGE, bin_)[:len(n)] + bin_ / 2
    band = np.abs(mid) < EDGE
    if n[band].sum() < 50:
        return 0.0
    plain = float(np.median(n[mid < -EDGE]))                                   # what a face seen flat-on leaves everywhere
    top = int(np.argmax(np.where(band, n, 0)))
    if n[top] > 3 * max(plain, 1.0):                                           # a ridge: its middle, the plain taken off
        near = np.abs(mid - mid[top]) < 0.45
        w = np.clip(n[near] - plain, 0, None)
        return float((w * mid[near]).sum() / w.sum())
    full = np.flatnonzero(band & (n >= 0.5 * plain))
    return float(mid[full[-1]] + bin_ / 2) if len(full) else 0.0


def trace(u, v, cell=CELL, tol=TRACE, into=0.0):
    """The outline of points seen square to (u, v) -> a closed outline [[u, v], ...]. Gaps between scan lines are
    closed, only the largest piece is kept, and the outline runs through the middle of the scan's scatter, not
    round it. into: where the outline reaches its lowest edge (it stands on
    something the limits left out) it is carried that far further down, so the two join; an arch above stays open."""
    import cv2
    from scipy import ndimage
    if len(u) < 50:
        raise ValueError("too little of the scan is there to trace an outline")
    lo = np.array([u.min(), v.min()]) - 4 * cell
    size = np.ceil((np.array([u.max(), v.max()]) + 4 * cell - lo) / cell).astype(int)
    count = np.zeros(size, np.int32)
    ij = np.floor((np.c_[u, v] - lo) / cell).astype(int)
    np.add.at(count, (ij[:, 0], ij[:, 1]), 1)
    few = FEW * np.percentile(count[count > 0], 90)                            # a cell with far fewer points than the
    m = ndimage.binary_closing(np.pad(count > few, 6), iterations=3)[6:-6, 6:-6]   # rest holds strays, not the part
    lab, n = ndimage.label(m)
    if n > 1:
        m = lab == 1 + int(np.argmax(ndimage.sum(m, lab, range(1, n + 1))))
    m = ndimage.binary_fill_holes(m)
    if into > 0:
        low = np.where(m.any(1), m.argmax(1), size[1])                         # each column's lowest filled cell
        feet = low <= low.min() + 2
        m = np.pad(m, ((0, 0), (int(np.ceil(into / cell)), 0)))
        m[feet, low.min():int(np.ceil(into / cell)) + low.min() + 1] = True
        lo = lo - [0, np.ceil(into / cell) * cell]
    # The filled cells reach to the outermost stray point, so their edge lies outside the surface by half the
    # scan's scatter (half a millimetre on a scan whose passes do not sit on one another). The outline is put where
    # the points are: at the level of the cells' distance field that the edge's points have in the middle.
    sd = np.where(m, 0.5 - ndimage.distance_transform_edt(m), ndimage.distance_transform_edt(~m) - 0.5) * cell
    step = max(len(u) // SAMPLE, 1)
    d = ndimage.map_coordinates(sd, ((np.c_[u, v][::step] - lo) / cell - 0.5).T, order=1, mode="nearest")
    shift = _edge_level(d)
    fine = cv2.resize(sd.T.astype(np.float32), None, fx=FINER, fy=FINER, interpolation=cv2.INTER_LINEAR)
    cs, _ = cv2.findContours((fine <= shift).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        raise ValueError("no outline could be traced")
    p = cv2.approxPolyDP(max(cs, key=len), tol * FINER / cell, True).reshape(-1, 2).astype(float)
    if len(p) < 3:
        raise ValueError("no outline could be traced")
    return ((p + 0.5) / FINER * cell + lo).round(3).tolist()
