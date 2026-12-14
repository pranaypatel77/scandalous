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
    the view: it frames the part. The view only ever zooms out by itself. Once the user zooms or pans by hand (the
    wheel, a pan drag, the scanner's up and down buttons) the view is theirs until Reset view, which fits the whole
    scan again."""
    FIT_EVERY_S = 0.3       # how often the view is checked against the scan
    FIT_MARGIN = 1.15       # room round the scan
    FIT_EASE = 0.35         # how much of the way the view goes at each check, so it glides
    FIT_TRIM = 0.5          # percent of the scan's points left out at each end of each axis: strays do not move the view
    FIT_SAMPLE = 20_000     # points kept to stand for the scan
    FIT_NEAREST = 150.0     # mm: Reset view comes no closer than this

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

    def scan_bounds(self):
        """The (low, high) corners of the box round the scan, strays left out, or None with too little scanned."""
        n = min(self._sampled, self.FIT_SAMPLE)
        if n < 20:
            return None
        return tuple(np.percentile(self._sample[:n].astype(np.float64), (self.FIT_TRIM, 100.0 - self.FIT_TRIM), axis=0))

    def scan_ball(self):
        """The ball round the scan in the view's frame: (centre, radius), or None with nothing scanned."""
        bounds = self.scan_bounds()
        if bounds is None:
            return None
        lo, hi = bounds
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        G = self._to_gl(corners)
        centre = (G.min(0) + G.max(0)) / 2
        return centre, float(np.linalg.norm(G.max(0) - G.min(0)) / 2)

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
        """While scanning: zoom out, and move the centre, a part of the way towards having the whole scan in sight."""
        now = time.time() if now is None else now
        if self.user_moved_view() or self.source is None or now - self._last_fit < self.FIT_EVERY_S:
            return
        self._last_fit = now
        ball = self.scan_ball()
        if ball is None or not self.cloud_centered:        # the first centring is the cloud's own (reset_view)
            return
        centre, radius = ball
        need, d = self.fit_distance(radius), self.view3d.opts["distance"]
        if need <= d * 1.02:                                # all in sight: the view stays as it is
            return
        c = self.view3d.opts["center"]
        c = np.array([c.x(), c.y(), c.z()])
        c = c + self.FIT_EASE * (centre - c)
        self.view3d.opts["center"] = QtGui.QVector3D(*(float(v) for v in c))
        self.view3d.setCameraPosition(distance=d + self.FIT_EASE * (need - d))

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
