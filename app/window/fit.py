# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""One part of the main window (see app/window/main.py): the view keeps the whole scan in sight."""
import math
import time

import numpy as np
from PySide6 import QtGui


class Fit:
    """While a scan grows, the 3D view zooms out and re-centres so that all of it stays in sight. A part of the main
    window (app.window.main.Main): `self` is the window. It comes before the other parts, so its on_points,
    clear_cloud, reset_view and on_button run first and hand on to theirs.

    A sample of the scan's points is kept as the frames arrive (each point of the scan is as likely to be in it as
    any other), and the box round the scan is the box round that sample with its outermost points left out. So
    fitting never looks at the whole cloud, and a frame placed wrongly, or a few points off a far wall, do not move
    the view. On a marker board the points lying on the board are left out too: the view frames the part, not the
    board it stands on. The view zooms out as the scan grows past its edge, and once there is enough of the scan to
    judge by it comes in on a part that is small in the view. Once the user zooms or pans by hand (the wheel, a pan
    drag, the scanner's up and down buttons) the view is theirs until Reset view, which fits the whole scan again."""
    FIT_EVERY_S = 0.3       # how often the view is checked against the scan
    FIT_MARGIN = 1.15       # room round the scan
    FIT_EASE = 0.35         # how much of the way the view goes at each check, so it glides
    FIT_TRIM = 0.5          # percent of the scan's points left out at each end of each axis: strays do not move the view
    FIT_SAMPLE = 20_000     # points kept to stand for the scan
    FIT_NEAREST = 150.0     # mm: the view comes no closer than this by itself
    FIT_FLOOR = 4.0         # mm above the marker board: points lower than this are the board's, not the part's
    FIT_FLOOR_SHARE = 0.05  # with less of the scan than this above the board (a flat part), the board's points count
    FIT_SETTLED = 30_000    # points scanned before the view comes in: the first few lines do not say how big the part is
    FIT_ROOMY = 0.85        # the view comes in when the part would fit at less than this much of the distance
    FIT_EASE_IN = 0.15      # coming in is slower than going out

    _sample = None          # FIT_SAMPLE points of the scan, in the scanner's world frame (mm)
    _sampled = 0            # how many points of the scan the sample was drawn from
    _fit_hold = False       # the user has zoomed or panned: the view is left alone
    _last_fit = 0.0

    def grow_bounds(self, P):
        """Take one frame's points (Nx3, world frame) into the sample of the scan."""
        P = np.asarray(P, np.float32)
        if self._sample is None:
            self._sample, self._sampled = np.empty((self.FIT_SAMPLE, 3), np.float32), 0
            self._fit_rng = np.random.default_rng(0)
        room = max(self.FIT_SAMPLE - self._sampled, 0)
        head, rest = P[:room], P[room:]
        self._sample[self._sampled:self._sampled + len(head)] = head
        if len(rest):                                       # the sample is full: each new point takes a place with the
            nth = self._sampled + len(head) + np.arange(1, len(rest) + 1)       # chance that keeps the sample even
            rest = rest[self._fit_rng.random(len(rest)) < self.FIT_SAMPLE / nth]
            self._sample[self._fit_rng.integers(self.FIT_SAMPLE, size=len(rest))] = rest
        self._sampled += len(P)

    def scan_ball(self):
        """The ball round the part in the view's frame: (centre, radius), or None with too little scanned."""
        n = min(self._sampled, self.FIT_SAMPLE)
        if n < 20:
            return None
        G = np.asarray(self._to_gl(self._sample[:n].astype(np.float64)))
        if self.session is not None and self.board_xf is not None:      # the board is the floor: z is the height above it
            part = G[G[:, 2] > self.FIT_FLOOR]
            if len(part) >= max(20, self.FIT_FLOOR_SHARE * n):
                G = part
        lo, hi = np.percentile(G, (self.FIT_TRIM, 100.0 - self.FIT_TRIM), axis=0)
        return (lo + hi) / 2, float(np.linalg.norm(hi - lo) / 2)

    def fit_distance(self, radius):
        """How far the camera must be from the centre of a ball of this radius for all of it to be in the view."""
        w, h = max(self.view3d.width(), 1), max(self.view3d.height(), 1)
        half = math.radians(self.view3d.opts["fov"]) / 2          # across the view; up and down it is narrower
        half = min(half, math.atan(math.tan(half) * h / w))
        return radius / math.sin(half) * self.FIT_MARGIN

    def user_moved_view(self):
        if getattr(self.view3d, "user_zoomed", False):
            self.view3d.user_zoomed = False
            self._fit_hold = True
        return self._fit_hold

    def fit_view(self, now=None):
        """While scanning: zoom, and move the centre, a part of the way towards the part filling the view."""
        now = time.time() if now is None else now
        if self.user_moved_view() or self.source is None or now - self._last_fit < self.FIT_EVERY_S:
            return
        self._last_fit = now
        ball = self.scan_ball()
        if ball is None or not self.cloud_centered:        # the first centring is the cloud's own (reset_view)
            return
        centre, radius = ball
        need, d = max(self.fit_distance(radius), self.FIT_NEAREST), self.view3d.opts["distance"]
        if need > d * 1.02:                                 # past the edge: out
            ease = self.FIT_EASE
        elif need < d * self.FIT_ROOMY and self._sampled >= self.FIT_SETTLED:       # small in the view: in
            ease = self.FIT_EASE_IN
        else:                                               # in sight and filling the view: it stays as it is
            return
        c = self.view3d.opts["center"]
        c = np.array([c.x(), c.y(), c.z()])
        c = c + ease * (centre - c)
        self.view3d.opts["center"] = QtGui.QVector3D(*(float(v) for v in c))
        self.view3d.setCameraPosition(distance=d + ease * (need - d))

    # --- the window's own methods, with the fit added
    def on_points(self, P, info):
        if len(P) and "frame" in info:                      # a handheld scan: its points are in the world frame
            self.grow_bounds(P)
        super().on_points(P, info)
        self.fit_view()

    def clear_cloud(self):
        self._sample, self._sampled, self._fit_hold = None, 0, False
        super().clear_cloud()

    def reset_view(self, G=None):
        """Reset view: the starting angle, and the whole scan in sight whatever its size. The view follows the scan
        again. G: the cloud in the view's frame when the cloud centres itself (app.window.cloud.draw_cloud)."""
        super().reset_view(G)
        self._fit_hold = False
        self.view3d.user_zoomed = False
        ball = self.scan_ball()
        if ball is None or not self.cloud_chunks:
            return
        centre, radius = ball
        self.view3d.opts["center"] = QtGui.QVector3D(*(float(v) for v in centre))
        # Asked for by the user (no G), a small scan is brought close; the cloud's own first centring, on the first
        # few frames of a scan, keeps the starting distance and only goes further out.
        nearest = self.FIT_NEAREST if G is None else self.view3d.opts["distance"]
        self.view3d.setCameraPosition(distance=max(self.fit_distance(radius), nearest))

    def on_button(self, name):
        if name in ("up", "down"):                          # the scanner's zoom buttons: the user's zoom
            self._fit_hold = True
        super().on_button(name)
