# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The 3D view keeps the whole scan in sight: it zooms out as a large part grows past its edge."""
# ruff: noqa: F811  (the fixtures are test_app's, imported below)
import math

import numpy as np
from PySide6 import QtCore, QtGui

from test_app import _start_handheld, _tracked, hxmod, qapp, win  # noqa: F401  (fixtures)


def _sweep(win, x0, x1, frames=40, per=60, seed=0):
    """Frames of a handheld scan along a part lying from x0 to x1 (mm), 60 mm wide."""
    rng = np.random.default_rng(seed)
    for k in range(frames):
        x = x0 + (x1 - x0) * k / max(frames - 1, 1)
        P = (rng.random((per, 3)) * [20, 60, 10] + [x, -30, 0]).astype(np.float32)
        win.on_points(P, dict(_tracked(), frame=k * 30 + seed * 10_000, scanner=np.array([x, 0.0, 400.0])))


CLOCK = [5e9]        # a clock ahead of the real one, moved on by hand


def _begin(win):
    """A handheld scan under way, with its board found and its first frames drawn and centred."""
    import time
    _start_handheld(win)
    win.board_xf, win.last_board = (np.zeros(3), np.eye(3)), time.time() + 1e6
    win.unconfirmed_box.setChecked(True)
    _sweep(win, -40, 40)
    win.draw_cloud()
    assert win.cloud_centered == "board" and win.view3d.opts["distance"] == 450


def _settle(win, n=40):
    for _ in range(n):                                      # the view glides: each check goes part of the way
        CLOCK[0] += 1.0
        win.fit_view(now=CLOCK[0])


def _in_sight(win):
    centre, radius = win.scan_ball()
    c = win.view3d.opts["center"]
    off = float(np.linalg.norm(centre - [c.x(), c.y(), c.z()]))
    return win.view3d.opts["distance"] >= (off + radius) / math.sin(math.radians(win.view3d.opts["fov"]) / 2)


def test_the_view_zooms_out_as_the_scan_grows_past_its_edge_and_stays_for_a_small_one(win):
    _begin(win)                                             # a small part
    _settle(win)
    start = win.view3d.opts["distance"]
    assert start == 450 and _in_sight(win)                  # in sight already: the view is not touched
    _sweep(win, -40, 900, seed=1)                           # a part nearly a metre long
    _settle(win)
    assert win.view3d.opts["distance"] > 900 and _in_sight(win)
    far = win.view3d.opts["distance"]
    _sweep(win, 0, 50, seed=2)                              # back over a small area: it does not zoom in again
    _settle(win)
    assert win.view3d.opts["distance"] == far


def test_the_view_glides_and_a_stray_point_does_not_move_it(win):
    _begin(win)
    P = np.random.default_rng(3).random((60, 3)).astype(np.float32) * 20
    P[0] = [50_000, 0, 0]                                   # one stray point 50 m away
    win.on_points(P, dict(_tracked(), frame=99_000, scanner=np.zeros(3)))
    _settle(win)
    assert win.view3d.opts["distance"] == 450
    _sweep(win, -40, 900, seed=1)
    d0 = win.view3d.opts["distance"]
    CLOCK[0] += 1.0
    win.fit_view(now=CLOCK[0])
    d1 = win.view3d.opts["distance"]
    win.fit_view(now=CLOCK[0] + 0.01)                            # too soon after the last check
    assert d0 < d1 < win.fit_distance(win.scan_ball()[1]) and win.view3d.opts["distance"] == d1


def test_a_frame_placed_far_from_the_part_does_not_zoom_the_view_out(win):
    _begin(win)
    _sweep(win, -40, 40, frames=300, seed=1)                # a small part, swept many times
    _settle(win)
    _, radius = win.scan_ball()
    lost = (np.random.default_rng(4).random((40, 3)) * 20 + [600, 300, 250]).astype(np.float32)
    win.on_points(lost, dict(_tracked(), frame=77_000, scanner=np.zeros(3)))     # one frame placed wrongly
    _settle(win)
    assert win.view3d.opts["distance"] == 450 and win.scan_ball()[1] < radius * 1.05
    win.reset_view_btn.click()                              # and Reset view frames the part, not the lost frame
    assert win.view3d.opts["distance"] < 450


def test_the_sample_of_a_long_scan_stays_even_so_a_part_scanned_late_is_still_framed(win):
    _begin(win)
    _sweep(win, -40, 40, frames=500, seed=1)                # more points than the sample holds
    assert win._sampled > win.FIT_SAMPLE
    _sweep(win, -40, 900, frames=500, seed=2)               # then the rest of a long part
    _settle(win)
    assert win.view3d.opts["distance"] > 900 and _in_sight(win)


def test_the_board_a_part_stands_on_is_not_what_the_view_frames(win):
    _begin(win)
    rng = np.random.default_rng(5)
    for k in range(200):                                    # the scanner sweeps the board all round the part
        board = (rng.random((60, 3)) * [800, 800, 1.0] - [400, 400, 0.5]).astype(np.float32)
        win.on_points(board, dict(_tracked(), frame=50_000 + k * 30, scanner=np.array([0.0, 0.0, 400.0])))
    _settle(win)
    assert win.view3d.opts["distance"] == 450 and win.scan_ball()[1] < 80
    win.clear_cloud()
    _begin(win)
    for k in range(200):                                    # a flat part: nothing stands above the board
        flat = (rng.random((60, 3)) * [800, 800, 1.0] - [400, 400, 0.5]).astype(np.float32)
        win.on_points(flat, dict(_tracked(), frame=50_000 + k * 30, scanner=np.array([0.0, 0.0, 400.0])))
    _settle(win)
    assert win.view3d.opts["distance"] == 450 and win.scan_ball()[1] < 80       # the part first scanned still stands above


def test_the_view_comes_in_on_a_small_part_once_there_is_enough_of_it_to_judge(win):
    _begin(win)
    _sweep(win, -40, 40, frames=200, seed=1)                # too little scanned yet to say how big the part is
    _settle(win)
    assert win._sampled < win.FIT_SETTLED and win.view3d.opts["distance"] == 450
    _sweep(win, -40, 40, frames=400, seed=2)
    CLOCK[0] += 1.0
    win.fit_view(now=CLOCK[0])
    first = win.view3d.opts["distance"]
    assert win.fit_distance(win.scan_ball()[1]) < first < 450       # it glides in
    _settle(win, 80)
    near = win.view3d.opts["distance"]
    assert max(win.fit_distance(win.scan_ball()[1]), win.FIT_NEAREST) <= near < 450 * win.FIT_ROOMY + 1 and _in_sight(win)
    _sweep(win, -40, 40, frames=50, seed=3)                 # more of the same part: the view is still
    _settle(win)
    assert win.view3d.opts["distance"] == near


def test_after_the_user_zooms_or_pans_the_view_is_left_alone_until_reset_view(win, qapp):
    _begin(win)
    _settle(win)
    wheel = QtGui.QWheelEvent(QtCore.QPointF(50, 50), QtCore.QPointF(50, 50), QtCore.QPoint(0, 0), QtCore.QPoint(0, 120),
                              QtCore.Qt.MouseButton.NoButton, QtCore.Qt.KeyboardModifier.NoModifier,
                              QtCore.Qt.ScrollPhase.NoScrollPhase, False)
    win.view3d.wheelEvent(wheel)                            # the user zooms in
    mine = win.view3d.opts["distance"]
    assert mine < 450
    _sweep(win, -40, 900, seed=1)
    _settle(win)
    assert win.view3d.opts["distance"] == mine              # theirs
    win.reset_view_btn.click()
    assert _in_sight(win) and win.view3d.opts["distance"] > 900
    _sweep(win, -40, 1500, seed=2)                          # and the view follows the scan again
    _settle(win)
    assert _in_sight(win) and win.view3d.opts["distance"] > 1400

    win.on_button("down")                                   # the scanner's zoom button is the user's zoom too
    held = win.view3d.opts["distance"]
    _sweep(win, -40, 3000, seed=3)
    _settle(win)
    assert win.view3d.opts["distance"] == held


def test_a_new_scan_starts_with_no_box_and_reset_view_with_nothing_scanned_is_as_before(win):
    _start_handheld(win)
    _sweep(win, -40, 900)
    win.clear_cloud()
    assert win.scan_ball() is None and not win._fit_hold
    win.reset_view()
    assert win.view3d.opts["distance"] == 450


def test_reset_view_brings_a_small_scan_close(win):
    _begin(win)
    win.reset_view_btn.click()
    assert 150 <= win.view3d.opts["distance"] < 450 and _in_sight(win)
