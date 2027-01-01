# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""scandalous.cad.operations: a part as a list of operations, fitted to a scan and checked against it both ways."""
import copy
import json

import cadquery as cq
import numpy as np
import pytest

from scandalous.cad import operations as OP
from scandalous.cad import regress as R
from scandalous.files import scanfile as SF
from test_describe import cloud

BOARD = np.array([0.0, 0, 0, 0, 0, 1])
OUTLINE = {"rectangle": ["cx", "cy", "W", "H", "R"]}


def tray():
    """A tray as a designer would draw it: a floor 60 x 40 x 3, a wall 2 thick and 20 high with a lid step inside its
    top (0.8 wide, 2 deep), a U cable cut-out in the +x wall and one in the divider, four posts with screw holes."""
    def rr(w, h, r, z0, z1):
        return cq.Workplane("XY").workplane(offset=z0).rect(w, h).extrude(z1 - z0).edges("|Z").fillet(r)

    def u(x0, x1, bottom, top, width=10.0):
        r = width / 2
        slot = cq.Workplane("YZ").workplane(offset=x0).center(0, (bottom + r + top) / 2).rect(width, top - bottom - r).extrude(x1 - x0)
        return slot.union(cq.Workplane("YZ").workplane(offset=x0).center(0, bottom + r).circle(r).extrude(x1 - x0))
    s = rr(60, 40, 5, 0, 23).cut(rr(56, 36, 3, 3, 24)).cut(rr(57.6, 37.6, 3.8, 21, 24))
    s = s.union(cq.Workplane("XY").workplane(offset=3).rect(1.6, 36).extrude(10)).cut(u(-2, 2, 7, 14))
    s = s.cut(u(27, 31, 15, 24))
    for x in (-22, 22):
        for y in (-13, 13):
            s = s.union(cq.Workplane("XY").workplane(offset=3).center(x, y).circle(3).extrude(15))
            s = s.cut(cq.Workplane("XY").workplane(offset=10.5).center(x, y).circle(1.25).extrude(8))
    return s


TRUE = {"W": 60, "H": 40, "R": 5, "T": 3, "wall_t": 2, "wall_h": 20, "step_w": 0.8, "step_d": 2, "post_dx": 22,
        "post_dy": 13, "post_d": 6, "post_h": 15, "div_t": 1.6, "div_h": 10, "cable_w": 10, "div_cut_z": 4, "wall_cut_z": 12}


def tray_list(start=None, leave_out=()):
    """The tray as an operation list. start: its starting numbers (by default each a little off, as measured ones are)."""
    off = {"W": 0.5, "H": -0.4, "R": 0.6, "T": 0.2, "wall_t": 0.3, "wall_h": -0.5, "step_w": 0.3, "step_d": -0.4,
           "post_dx": 0.5, "post_dy": -0.4, "post_d": 0.5, "post_h": 0.4, "div_t": 0.3, "div_h": 0.4, "cable_w": -0.6,
           "div_cut_z": 0.5, "wall_cut_z": -0.5}
    n = {k: v + off[k] for k, v in TRUE.items()} if start is None else dict(start)
    numbers = dict({"cx": 0, "cy": 0, "div_x": 0, "hole_d": {"value": 2.5, "from": "user"}}, **n)
    for k in ("R", "step_w", "step_d"):
        numbers[k] = {"value": numbers[k], "least": 0}
    ops = [
        {"name": "floor", "do": "add", "plane": "xy", "outline": OUTLINE, "from": 0, "to": "T"},
        {"name": "wall outside", "do": "add", "plane": "xy", "outline": OUTLINE, "from": "T", "to": "T + wall_h"},
        {"name": "wall inside", "do": "cut", "plane": "xy", "outline": {"offset": [OUTLINE, "-wall_t"]},
         "from": "T", "to": "T + wall_h + 1"},
        {"name": "lid step", "do": "cut", "plane": "xy", "outline": {"offset": [OUTLINE, "-(wall_t - step_w)"]},
         "from": "T + wall_h - step_d", "to": "T + wall_h + 1"},
        {"name": "divider", "do": "add", "plane": "xy", "outline": {"rectangle": ["div_x", "cy", "div_t", "H - 2 * wall_t", 0]},
         "from": "T", "to": "T + div_h"},
        {"name": "divider cut-out", "do": "cut", "plane": "yz", "outline": {"u": [0, "T + div_cut_z", "cable_w", "T + div_h + 1"]},
         "from": "div_x - div_t", "to": "div_x + div_t"},
        {"name": "end wall cut-out", "do": "cut", "plane": "yz", "outline": {"u": [0, "T + wall_cut_z", "cable_w", "T + wall_h + 1"]},
         "from": "cx + W / 2 - wall_t - 2", "to": "cx + W / 2 + 1"},
        {"name": "posts", "do": "add", "plane": "xy", "outline": {"circle": [0, 0, "post_d"]},
         "mirror": ["cx", "cy", "post_dx", "post_dy"], "from": "T", "to": "T + post_h"},
        {"name": "holes", "do": "cut", "plane": "xy", "outline": {"circle": [0, 0, "hole_d"]},
         "mirror": ["cx", "cy", "post_dx", "post_dy"], "from": "T + post_h / 2", "to": "T + post_h + 1"}]
    return {"part": "tray", "numbers": numbers, "operations": [o for o in ops if o["name"] not in leave_out]}


@pytest.fixture(scope="module")
def scanned():
    P, _ = cloud(tray(), spacing=0.3)
    return P


def test_one_fitter_sets_every_number_of_a_tray_and_the_solid_matches_its_scan(scanned):
    r = OP.model(tray_list(), scanned)
    got = OP.values(r["list"])
    assert {k: round(abs(got[k] - v), 2) for k, v in TRUE.items() if abs(got[k] - v) > 0.12} == {}
    assert got["hole_d"] == 2.5                                                # the user's number is not the fitter's
    assert r["solid"].isValid() and r["skipped"] == []
    assert r["grade"]["within2"] > 0.97 and r["grade"]["far"] < 0.002
    assert r["check"]["unexplained"] == [] and r["check"]["unsupported"] == []
    said = r["summary"]
    assert "tray: 9 operations" in said and "you said" in said and "open to view with no scan on it: 0 patch" in said
    json.dumps(r["list"]), json.dumps(r["check"])                              # both are saved beside the scan


def test_the_card_beside_the_model_says_what_to_check_how_it_is_built_and_how_to_change_it(scanned):
    from app.workers.cad_model import cad_report
    ops = tray_list(dict(TRUE), leave_out=("posts", "holes"))
    ops["numbers"]["div_t"] = {"value": 1.6, "from": "assumed"}
    r = OP.model(ops, scanned)
    text = OP.panel(r, "tray_operations.json")
    head, check, built, change = (text.split(k)[i] for k, i in (("TO CHECK", 0), ("TO CHECK", 1), ("HOW IT IS BUILT", 1), ("TO CHANGE IT", 1)))
    assert head.startswith("Tray\n") and "of the scan is within 0.3 mm of this model" in head
    check = check.split("HOW IT IS BUILT")[0]
    assert "• div_t = 1.6 is assumed, not measured (used by: divider, divider cut-out)" in check
    assert check.count("mm outside the model next to") == 4 and "something there is not in the list" in check   # the posts
    import re
    assert re.search(r"1\. floor: rectangle (60\.0|59\.9) × (40\.0|39\.9), corners [45]\.\d, 3\.0 high\n", built)
    assert re.search(r"3\. wall inside, cut: rectangle 5[56]\.\d × 3[56]\.\d, corners [23]\.\d\n", built)   # a cut: no length
    assert re.search(r"6\. divider cut-out, cut: U (10\.0|9\.9) wide\n", built)
    assert "press Update model" in change and "delete tray_operations.json beside the scan" in change
    assert "fitted to the scan" not in text                                    # the numbers by name are in the file
    whole = OP.model(tray_list(dict(TRUE)), scanned)
    assert re.search(r"8\. posts: 4 × circle of diameter 6\.0, 15\.0 high\n", OP.panel(whole))
    assert "TO CHECK\nNothing: the scan is explained everywhere" in OP.panel(whole)
    # the window shows a modeller's own text for the card as it is, with no line about another modeller
    shown = cad_report({"revisable": False, "summary": "x", "match": {"within2": 0.9}, "report": {"panel": text}})
    assert shown == text and "By description" not in shown


def checked(scanned, ops):
    """A list as it stands (nothing fitted) against the scan: its check."""
    R_, o = OP.part_frame(scanned)
    Q = ((scanned - o) @ R_)[scanned[:, 2] > OP.ABOVE]
    ops = OP.normalise(ops)
    shape, _ = OP.solid.of_part(ops, OP.values(ops))
    return OP.check.run(ops, shape, Q)


def test_a_feature_the_list_leaves_out_is_reported_where_it_is(scanned):
    exact = dict(TRUE)
    c = checked(scanned, tray_list(exact, leave_out=("posts", "holes")))      # material the part has and the list lacks
    posts = [p for p in c["unexplained"] if p["side"] == "outside" and p["by"] > 1.0]
    assert len(posts) == 4 and sorted(round(abs(p["at"][0])) for p in posts) == [22, 22, 22, 22]
    c = checked(scanned, tray_list(exact, leave_out=("end wall cut-out",)))   # material the list has and the part lacks
    assert c["unexplained"] == [] or all(p["by"] < 1.2 for p in c["unexplained"])
    patch = c["unsupported"][0]
    assert patch["on"] in ("wall outside", "wall inside", "lid step") and patch["at"][0] > 26 and abs(patch["at"][1]) < 3
    assert patch["area"] > 20
    assert checked(scanned, tray_list(exact))["unsupported"] == []            # and nothing when the list is the part


def test_a_free_outline_is_traced_from_the_scan_and_pushed_through():
    pts = [(-30, -12), (30, -12), (30, 0), (8, 0), (8, 12), (-18, 16), (-30, 6)]
    part = cq.Workplane("XY").polyline(pts).close().extrude(9)
    P, _ = cloud(part, spacing=0.3)
    ops = {"part": "odd plate", "numbers": {"T": 8.4},
           "operations": [{"name": "plate", "do": "add", "plane": "xy", "outline": {"traced": {"z": [2, "T - 2"]}},
                           "from": 0, "to": "T"}]}
    r = OP.model(ops, P)
    assert abs(OP.values(r["list"])["T"] - 9.0) < 0.1
    assert "traced" in r["list"]["operations"][0]["outline"]                  # the list stays as written: small, and
    assert r["solid"].isValid() and r["grade"]["within2"] > 0.9               # traced again when it is fitted again
    assert abs(r["solid"].Volume() - part.val().Volume()) < 0.04 * part.val().Volume()


def test_a_traced_outline_is_solid_where_a_side_was_not_scanned_when_the_scan_has_its_mesh():
    """The scan's points only make an outline where they go all the way round. A block with a side the scanner did
    not reach is a shell by its points; by the scan's closed mesh it is the block."""
    from scandalous.cad import describe as D
    part = cq.Workplane("XY").polyline([(-12, -8), (12, -8), (12, 8), (-4, 8), (-12, 0)]).close().extrude(10)
    P, posed = cloud(part, spacing=0.25)
    c, s_ = np.cos(np.radians(20.0)), np.sin(np.radians(20.0))                 # the part's own x, y (cloud turns it 20)
    x, y = (P[:, 0] - 30) * c + (P[:, 1] + 12) * s_, -(P[:, 0] - 30) * s_ + (P[:, 1] + 12) * c
    seen = P[(y > -7.5) & (x < 11.5)]                                          # two of its sides not scanned
    ops = {"part": "block", "numbers": {"T": 9.5},
           "operations": [{"name": "block", "do": "add", "plane": "xy", "outline": {"traced": {"z": [3, "T - 3"]}},
                           "from": 0, "to": "T"}]}
    whole = part.val().Volume()
    r = OP.model(ops, seen, mesh=D.mesh(posed))
    assert abs(r["solid"].Volume() - whole) < 0.08 * whole                    # (it ends where the points seen end)
    try:                                                                       # by the points alone: a shell, or nothing
        shell = OP.model(ops, seen)["solid"].Volume()
    except ValueError:
        shell = 0.0
    assert shell < 0.6 * whole


def test_a_traced_outline_is_carried_into_what_it_stands_on_and_its_arch_stays_open():
    from scandalous.cad.operations import outlines as O
    rng = np.random.default_rng(0)
    u, v = rng.uniform(-30, 30, 60000), rng.uniform(1, 25, 60000)             # a wall seen from its side, from 1 mm up,
    keep = np.hypot(u, v) > 12                                                 # with an arch of radius 12 at its foot
    p = np.array(O.trace(u[keep], v[keep], into=2.0))
    assert p[:, 1].min() == pytest.approx(-1.0, abs=0.5)                       # its feet go 2 mm further down
    arch = p[np.abs(p[:, 0]) < 8]
    assert arch[:, 1].min() > 8 and len(arch)                                  # the arch is not closed underneath
    assert np.array(O.trace(u[keep], v[keep]))[:, 1].min() == pytest.approx(1.0, abs=0.5)


def test_a_traced_outline_runs_through_the_middle_of_the_scans_scatter_not_round_it():
    """A scan whose passes do not sit on one another shows a wall as a band, with strays beyond it. The outline is
    the wall, not the outermost point."""
    from scandalous.cad.operations import outlines as O
    rng = np.random.default_rng(1)
    t = rng.uniform(0, 1, 40000)
    side = rng.integers(0, 4, 40000)
    u = np.where(side == 0, -30 + 60 * t, np.where(side == 1, 30, np.where(side == 2, 30 - 60 * t, -30)))
    v = np.where(side == 0, -20, np.where(side == 1, -20 + 40 * t, np.where(side == 2, 20, 20 - 40 * t)))
    n = rng.normal(0, 0.35, (2, 40000))                                         # a band about a millimetre thick
    stray = rng.random(40000) < 0.02
    n[:, stray] *= 4                                                            # and a haze beyond it
    def off(p):                                                                 # how far outside the true wall the
        p = np.array(p)                                                         # outline runs, along its whole length
        q = np.concatenate([np.linspace(p[i], p[(i + 1) % len(p)], 50) for i in range(len(p))])
        return np.maximum(np.abs(q[:, 0]) - 30, np.abs(q[:, 1]) - 20)
    d = off(O.trace(u + n[0], v + n[1]))
    assert abs(np.median(d)) < 0.15                                             # round the scatter it was 0.9 mm out
    assert np.percentile(np.abs(d), 90) < 0.4
    assert abs(np.median(off(O.trace(u, v)))) < 0.15                            # and a clean scan is traced as before


def test_the_fit_works_an_operation_out_again_only_when_one_of_its_numbers_moved():
    import importlib
    from scandalous.cad.operations import distance
    fit = importlib.import_module("scandalous.cad.operations.fit")
    ops = OP.normalise({"part": "p", "numbers": {"W": 40.0, "T": 8.0, "d": 6.0, "hx": 5.0},
                        "operations": [{"name": "plate", "do": "add", "plane": "xy", "outline": {"rectangle": [0, 0, "W", 20, 0]}, "from": 0, "to": "T"},
                                       {"name": "hole", "do": "cut", "plane": "xy", "outline": {"circle": ["hx", 0, "d"]}, "from": -1, "to": "T + 1"}]})
    X = np.random.default_rng(0).uniform(-25, 25, (2000, 3))
    part, calls, real = fit._Distance(ops, X), [], distance.of_operation
    known = OP.values(ops)
    try:
        distance.of_operation = lambda op, k, X: calls.append(op["name"]) or real(op, k, X)
        assert np.array_equal(part(known), distance.of_part(ops, known, X)) and calls.count("plate") == 2
        calls.clear()
        nudged = dict(known, d=6.5)                                            # only the hole has d in it
        assert np.array_equal(part(nudged), distance.of_part(ops, nudged, X))
        assert calls.count("plate") == 1 and calls.count("hole") == 2          # (of_part's own, and the hole's once)
        calls.clear()
        part(known)                                                            # back where it stood: nothing is worked out
        assert calls == []
    finally:
        distance.of_operation = real


def test_a_lists_frame_is_kept_in_it_and_taken_back_for_the_same_points_only():
    P = np.random.default_rng(0).uniform(0, 30, (500, 3))
    R = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    ops = OP.keep_frame({"operations": []}, P, (R, np.array([1.0, 2, 3])))
    got = OP.kept_frame(json.loads(json.dumps(ops)), P)
    assert np.allclose(got[0], R) and np.allclose(got[1], [1, 2, 3])
    assert OP.kept_frame(ops, P[:-1]) is None and OP.kept_frame({"operations": []}, P) is None


def test_numbers_are_shared_and_related_and_nothing_else_is_run():
    known = {"post_h": 15.0, "T": 3.0}
    assert OP.number("T + post_h / 2", known) == 10.5 and OP.number(4, known) == 4.0
    assert OP.number("-max(T, 1) * tan(radians(45))", known) == pytest.approx(-3.0)
    for bad in ("__import__('os').system('true')", "T.real", "T ** 2", "open", "[T]", "T if T else 1", True, None):
        with pytest.raises(ValueError):
            OP.number(bad, known)
    with pytest.raises(ValueError, match="not one of the part's numbers"):
        OP.number("T + lid", known)
    with pytest.raises(ValueError, match="cannot be worked out"):
        OP.number("T / 0", known)


def test_a_list_that_is_wrong_is_refused_in_plain_words():
    good = tray_list()
    OP.normalise(good)
    for change, says in ((lambda o: o["operations"][0].update(do="carve"), "add or cut"),
                         (lambda o: o["operations"][0].update(outline={"star": [1]}), "an outline is one of"),
                         (lambda o: o["operations"][7].update(to="T + post_height"), "post_height"),
                         (lambda o: o["numbers"].update(W={"value": 60, "from": "guess"}), "is from one of"),
                         (lambda o: o["operations"][0].update(do="cut"), "the first operation adds"),
                         (lambda o: o["operations"][0]["outline"].update(rectangle=[0, 0, "W"]), "takes 5 values")):
        bad = copy.deepcopy(good)
        change(bad)
        with pytest.raises(ValueError, match=says):
            OP.normalise(bad)
    assert "hole_d" not in OP.free(OP.normalise(good)) and "W" in OP.free(OP.normalise(good))


def plate_scan(tmp_path, name="plate"):
    part = cq.Workplane("XY").rect(40, 24).extrude(9).edges("|Z").fillet(4)
    P, _ = cloud(part, spacing=0.3)
    ops = {"part": "plate", "numbers": {"W": 39.5, "H": 24.4, "R": 3.6, "T": 8.6},
           "operations": [{"name": "plate", "do": "add", "plane": "xy", "outline": {"rectangle": [0, 0, "W", "H", "R"]},
                           "from": 0, "to": "T"}]}
    base = str(tmp_path / name)
    with open(base + "_operations.json", "w") as f:
        json.dump(ops, f)
    return P, base


def test_the_modeller_fits_the_list_beside_the_scan_and_says_when_there_is_none(tmp_path):
    from scandalous.interfaces import modeller
    m = modeller.modes()["operations"]
    assert m.name == "By operation list" and m.revisable
    P, base = plate_scan(tmp_path)
    r = m.model({"points": P, "board": BOARD, "base": base}).as_dict()
    assert r["match"]["within2"] > 0.97 and r["solid"].isValid() and len(r["V"]) and r["questions"] == []
    assert abs(r["report"]["operations"]["numbers"]["W"]["value"] - 40.0) < 0.1
    json.dumps(r["report"])                                                    # the worker saves it as BASE_cad.json
    assert r["report"]["panel"].startswith("Plate\n") and "delete plate_operations.json beside the scan" in r["report"]["panel"]
    assert r["notes_used"] == [] and r["revisable"] is True
    assert any("fitted to the scan" in line for line in r["report"]["measured"])


def test_the_worker_tells_a_modeller_where_the_scans_files_are(tmp_path):
    from app.workers.cad_model import CadModelWorker
    seen = {}

    class Fake:
        id = "other"

        def model(self, scan, **k):
            seen.update(scan)
            raise ValueError("stop here")
    CadModelWorker({"points": 1}, str(tmp_path / "x"), modeller=Fake()).run()
    assert seen == {"points": 1, "base": str(tmp_path / "x")}


def test_a_scan_with_a_list_beside_it_is_replayed_by_it(tmp_path):
    P, base = plate_scan(tmp_path, "one")
    SF.save(base + ".scandalous", scan=dict(points=P.astype(np.float32), board=BOARD))
    SF.save(str(tmp_path / "bare.scandalous"), scan=dict(points=P.astype(np.float32), board=BOARD))
    paths = R.scans(str(tmp_path))
    row = R.replay_operations(paths["one"])
    assert row["within2"] > 0.97 and row["body"].startswith("plate: 1 operations; 0 place(s) unexplained")
    assert R.replay_operations(paths["bare"]) is None
    assert "plate: 1 operations" in R.table({"one": row})
    with open(base + "_operations.json", "w") as f:
        f.write('{"operations": []}')
    assert "at least one" in R.replay_operations(paths["one"])["error"]
