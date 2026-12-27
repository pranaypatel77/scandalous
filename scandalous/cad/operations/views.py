# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""What the writer of an operation list is shown of a scan: pictures in the list's own frame with a millimetre grid,
so a size or a place can be read off them, and the levels at which the scan has flat faces.

    pictures(Q)             [(caption, BGR image)]: from above by height, see-through from the front and the side,
                            and thin slices across the part, level and upright
    pictures(Q, ops, known) the same slices with the part the list says drawn over the scan
    levels(Q)               {"x" | "y" | "z": [(where, share of the scan)]}: where the scan has faces square to an axis

Q is the scan's points in the list's frame (x and y along the part's sides from its middle, z up from its underside)."""
import cv2
import numpy as np

SIDE = 1100             # pixels along a picture's longer side
EDGE = 46               # pixels round the drawing for the grid's numbers
SLAB = 0.8              # mm: a slice's thickness
AXES = {"x": 0, "y": 1, "z": 2}
GRID, INK, PART = (70, 70, 70), (235, 235, 235), (255, 0, 255)


def levels(Q, bin_=0.2, least=0.012, most=10):
    """Where the scan has faces square to each axis: a face holds many points at one value of it."""
    out = {}
    for name, i in AXES.items():
        v = Q[:, i]
        lo = np.floor(v.min() / bin_) * bin_
        h = np.bincount(((v - lo) / bin_).astype(int)) / len(v)
        wide = np.convolve(h, np.ones(3), "same")                              # a face is rarely in one bin alone
        peaks = [k for k in range(len(h)) if wide[k] >= least and h[k] == h[max(k - 2, 0):k + 3].max()]
        peaks = sorted(sorted(peaks, key=lambda k: -wide[k])[:most])
        out[name] = [(round(float(np.average(v[np.abs(v - (lo + (k + 0.5) * bin_)) < 1.5 * bin_])), 2), round(float(wide[k]), 3))
                     for k in peaks]
    return out


class _Sheet:
    """One drawing: a plane of the part in mm, with a grid and numbers along its edges."""

    def __init__(self, lo, hi, names, title, side=SIDE):
        self.lo, self.hi = np.asarray(lo, float) - 2.0, np.asarray(hi, float) + 2.0
        span = self.hi - self.lo
        self.k = min(side / span.max(), 16.0)                                  # pixels a millimetre
        self.w, self.h = (np.ceil(span * self.k).astype(int) + 1).tolist()
        self.img = np.zeros((self.h + 2 * EDGE, self.w + 2 * EDGE, 3), np.uint8)
        step = next(s for s in (5, 10, 20, 50, 100) if span.max() / s <= 16)
        for axis in (0, 1):
            for t in np.arange(np.ceil(self.lo[axis] / step) * step, self.hi[axis] + 1e-6, step):
                a, b = (self.px(t, self.lo[1]), self.px(t, self.hi[1])) if axis == 0 else (self.px(self.lo[0], t), self.px(self.hi[0], t))
                cv2.line(self.img, a, b, (110, 110, 110) if t == 0 else GRID, 1)
                at = (a[0] - 12, self.h + EDGE + 16) if axis == 0 else (4, a[1] + 4)
                cv2.putText(self.img, "%g" % (t + 0.0), at, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 220, 255), 1, cv2.LINE_AA)
        cv2.putText(self.img, "%s   (%s across, %s up; mm, grid every %d)" % (title, names[0], names[1], step), (6, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    def px(self, u, v):
        return int(round((u - self.lo[0]) * self.k)) + EDGE, self.h - int(round((v - self.lo[1]) * self.k)) + EDGE

    def cells(self, u, v):
        c = np.round((u - self.lo[0]) * self.k).astype(int) + EDGE
        r = self.h - np.round((v - self.lo[1]) * self.k).astype(int) + EDGE
        ok = (c >= 0) & (c < self.img.shape[1]) & (r >= 0) & (r < self.img.shape[0])
        return r[ok], c[ok], ok

    def dots(self, u, v, colour=INK):
        r, c, _ = self.cells(u, v)
        self.img[r, c] = colour

    def density(self, u, v):
        r, c, _ = self.cells(u, v)
        n = np.zeros(self.img.shape[:2])
        np.add.at(n, (r, c), 1)
        g = np.clip(255 * (n / max(np.percentile(n[n > 0], 97), 1)) ** 0.5, 0, 255).astype(np.uint8)
        self.img = np.maximum(self.img, np.dstack([g, g, g]))

    def height(self, u, v, z):
        r, c, ok = self.cells(u, v)
        top = np.full(self.img.shape[:2], -np.inf)
        np.maximum.at(top, (r, c), z[ok])
        seen = np.isfinite(top)
        lo, hi = float(z.min()), float(z.max())
        g = np.zeros(top.shape, np.uint8)
        g[seen] = np.clip(255 * (top[seen] - lo) / max(hi - lo, 1e-6), 0, 255)
        col = cv2.applyColorMap(g, cv2.COLORMAP_VIRIDIS)
        self.img[seen] = col[seen]
        return lo, hi

    def outline(self, inside):
        """Draw the edge of a region given as a function of (u, v) arrays -> signed distance."""
        us = self.lo[0] + np.arange(self.w + 1) / self.k
        vs = self.lo[1] + np.arange(self.h + 1) / self.k
        U, V = np.meshgrid(us, vs)
        m = (inside(U.ravel(), V.ravel()) <= 0).reshape(U.shape)[::-1].astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(self.img[EDGE:EDGE + self.h + 1, EDGE:EDGE + self.w + 1], cs, -1, PART, 1)


def _slices(Q, axis, most=4):
    """Where to cut across an axis so the cuts show what differs along it: between its faces, and through the middle."""
    v = Q[:, AXES[axis]]
    lo, hi = float(v.min()), float(v.max())
    at = [lo + (hi - lo) * f for f in ((0.5,) if most == 1 else (0.2, 0.5, 0.8))]
    faces = [lo] + [w for w, _ in levels(Q)[axis]] + [hi]
    gaps = sorted(((b - a, (a + b) / 2) for a, b in zip(faces, faces[1:]) if b - a > 2.0), reverse=True)
    for _, mid in gaps:
        if all(abs(mid - t) > 0.06 * (hi - lo) for t in at):
            at.append(mid)
    return sorted(at[:most])


def pictures(Q, ops=None, known=None, most=4):
    """The pictures the list's writer is shown -> [(caption, BGR image)]. With a list (`ops`, `known`: its numbers'
    values) the part it says is drawn over each slice in magenta."""
    from scandalous.cad.operations import distance
    Q = np.asarray(Q, float)
    lo, hi = Q.min(0), Q.max(0)
    out = []
    if ops is None:
        s = _Sheet(lo[:2], hi[:2], ("x", "y"), "from above, coloured by height")
        zl, zh = s.height(Q[:, 0], Q[:, 1], Q[:, 2])
        out.append(("The scan from above. Colour is the height z of the highest point seen there: dark purple = %.1f mm, "
                    "green = %.1f mm, yellow = %.1f mm; black = nothing seen." % (zl, (zl + zh) / 2, zh), s.img))
        for a, b, title in ((0, 2, "see-through from the front"), (1, 2, "see-through from the side")):
            s = _Sheet(lo[[a, b]], hi[[a, b]], ("xyz"[a], "xyz"[b]), title)
            s.density(Q[:, a], Q[:, b])
            out.append(("The scan %s: every point, brighter where more lie behind one another." % title, s.img))
    for axis, (a, b) in (("z", (0, 1)), ("y", (0, 2)), ("x", (1, 2))):
        for t in _slices(Q, axis, most):
            near = np.abs(Q[:, AXES[axis]] - t) < SLAB / 2
            if near.sum() < 30:
                continue
            s = _Sheet(lo[[a, b]], hi[[a, b]], ("xyz"[a], "xyz"[b]), "slice at %s = %.1f" % (axis, t), side=760)
            s.dots(Q[near, a], Q[near, b])
            what = "A slice of the scan at %s = %.1f mm, %.1f mm thick (white: the scan's points)" % (axis, t, SLAB)
            if ops is not None:
                def d(u, v, a=a, b=b, t=t, axis=axis):
                    X = np.zeros((len(u), 3))
                    X[:, a], X[:, b], X[:, AXES[axis]] = u, v, t
                    return distance.of_part(ops, known, X)
                s.outline(d)
                what += "; magenta: the edge of your part there"
            out.append((what + ".", s.img))
    return out


def measured(Q):
    """The scan's sizes in words, for the writer of the list."""
    lo, hi = Q.min(0), Q.max(0)
    lines = ["The scan spans x %.1f to %.1f, y %.1f to %.1f, z %.1f to %.1f mm (%.1f x %.1f x %.1f)." % (
        lo[0], hi[0], lo[1], hi[1], lo[2], hi[2], *(hi - lo))]
    lines.append("Faces square to an axis (where many points share one value of it; the share of the scan there):")
    for axis, found in levels(Q).items():
        lines.append("  %s: %s" % (axis, ", ".join("%.1f (%.0f%%)" % (w, 100 * s) for w, s in found) or "none"))
    return "\n".join(lines)
