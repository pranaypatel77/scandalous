# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""scandalous.cad.operations.author and .views: the AI model writes the operation list. A stand-in answers for the
model here: no network, no key."""
import json

import cadquery as cq
import numpy as np
import pytest

from scandalous.cad import operations as OP
from scandalous.cad.operations import author, views
from scandalous.files import notes as N
from scandalous.interfaces import provider as MP
from test_describe import cloud

BOARD = np.array([0.0, 0, 0, 0, 0, 1])


def boxed():
    """An open box 50 x 30 x 14 with a wall 2 thick on a floor 3 thick, and a post 6 across standing 8 off the floor."""
    s = cq.Workplane("XY").rect(50, 30).extrude(14).edges("|Z").fillet(4)
    s = s.cut(cq.Workplane("XY").workplane(offset=3).rect(46, 26).extrude(12).edges("|Z").fillet(2))
    return s.union(cq.Workplane("XY").workplane(offset=3).center(10, 0).circle(3).extrude(8))


def op(name, do, outline, values, start, end, **more):
    return dict({"name": name, "do": do, "plane": "xy", "outline": outline, "values": values, "offset": "", "limits": [],
                 "into": "", "start": start, "end": end, "taper": "", "copies": "one", "places": [], "frame": [],
                 "notes": []}, **more)


def answer(post=True, **more):
    """What the model answers for the box, in the schema's form, with starts a little off."""
    rect = ["0", "0", "W", "H", "R"]
    ops = [op("body", "add", "rectangle", rect, "0", "top"),
           op("inside", "cut", "rectangle", rect, "T", "top + 1", offset="-wall_t")]
    if post:
        ops.append(op("post", "add", "circle", ["post_x", "0", "post_d"], "T", "T + post_h", notes=[7]))
    return dict({"seen": "An open box with one post.", "part": "open box",
                 "numbers": [{"name": k, "value": v, "source": "scan", "least": "0.3" if k == "wall_t" else ""}
                             for k, v in (("W", 49.4), ("H", 30.5), ("R", 4.5), ("top", 14.3), ("T", 3.3), ("wall_t", 2.4),
                                          ("post_x", 10.5), ("post_d", 6.5), ("post_h", 7.6))],
                 "operations": ops, "whole_part_notes": [], "left_out": ["the rounded rim"],
                 "questions": [{"ask": "Is the post threaded?", "at": [10, 0, 11]}]}, **more)


class Stand_in(MP.Provider):
    """Answers with what it was given, one after another, and keeps what it was sent."""
    name = "stand-in"
    settings = {"model": "none"}

    def __init__(self, *answers):
        self.answers, self.sent = list(answers), []

    def answer(self, content, schema=None, system=None, **k):
        self.sent.append(content)
        assert schema is author.SCHEMA and system is author.GUIDE
        a = self.answers.pop(0)
        return MP.Answer(text=a if isinstance(a, str) else json.dumps(a), usage={"input_tokens": 1, "output_tokens": 1},
                         request_id="r%d" % len(self.sent), stop_reason="end_turn")


def text_of(content):
    return "\n".join(b["text"] for b in content if b["type"] == "text")


@pytest.fixture(scope="module")
def scanned():
    P, _ = cloud(boxed(), spacing=0.3)
    return P


def test_the_models_list_is_fitted_to_the_scan_and_comes_back_with_what_it_said(scanned):
    p, record = Stand_in(answer()), []
    r = author.write(scanned, provider=p, record=record)
    got = OP.values(r["list"])
    assert {k: round(got[k], 1) for k in ("W", "H", "top", "T", "wall_t", "post_d", "post_h")} == \
        {"W": 50.0, "H": 30.0, "top": 14.0, "T": 3.0, "wall_t": 2.0, "post_d": 6.0, "post_h": 8.0}
    assert r["grade"]["within2"] > 0.97 and r["rounds"] == 1 and len(p.sent) == 1     # nothing for a second look
    assert r["list"]["seen"] == "An open box with one post." and r["list"]["written_by"] == "stand-in"
    assert r["answer"]["questions"][0]["ask"] == "Is the post threaded?"
    assert "Not in the model, because these operations cannot say it yet: the rounded rim." in OP.panel(r)
    sent = p.sent[0]
    assert sum(b["type"] == "image" for b in sent) >= 6 and "Faces square to an axis" in text_of(sent)
    assert record[0]["answer"] and record[0]["grade"]["within2"] > 0.97 and "open box: 3 operations" in record[0]["measured"]
    from scandalous.cad import describe_ai
    files = describe_ai.log_files(record, {})                                    # the run's log is written as before
    assert "call_01/sent.txt" in files and "call_01/answer.json" in files and "call_01/measured.txt" in files


def test_what_the_check_finds_goes_back_once_and_the_better_list_is_kept(scanned):
    p = Stand_in(answer(post=False), answer())                                  # first without the post, then with it
    r = author.write(scanned, provider=p)
    assert len(p.sent) == 2 and r["rounds"] == 2 and len(r["list"]["operations"]) == 3
    again = text_of(p.sent[1])
    assert "Your earlier list, with the numbers as fitted" in again and "open to view with no scan on it: 1 patch" in again
    assert sum("Your earlier list over the scan" in b.get("text", "") for b in p.sent[1]) >= 3    # drawn over the slices
    worse = Stand_in(answer(), answer(post=False))                              # and a second list that is worse is dropped
    assert len(author.write(scanned, provider=worse, rounds=1)["list"]["operations"]) == 3


def test_a_list_that_cannot_be_used_goes_back_once_with_the_reason(scanned):
    bad = answer()
    bad["operations"][2]["end"] = "T + post_height"                             # no such number
    p = Stand_in(bad, answer())
    r = author.write(scanned, provider=p, rounds=1)
    assert len(p.sent) == 2 and "post_height" in text_of(p.sent[1]) and "could not be used" in text_of(p.sent[1])
    assert r["grade"]["within2"] > 0.97
    with pytest.raises(ValueError, match="post_height"):                        # and only once
        author.write(scanned, provider=Stand_in(bad, bad), rounds=1)
    with pytest.raises(ValueError, match="cannot be used"):
        author.write(scanned, provider=Stand_in("not json", "not json"), rounds=1)

    class Blind(Stand_in):
        capabilities = {"pictures": False, "structured_output": True, "tools": False}
    with pytest.raises(RuntimeError, match="pictures"):
        author.write(scanned, provider=Blind())


def test_the_answers_form_becomes_a_list_as_the_fitter_reads_it():
    a = answer()
    a["operations"] += [op("holes", "cut", "circle", ["0", "0", "2.5"], "T", "top", copies="mirror", places=["0", "0", "20", "10"],
                           taper="1.5"),
                        op("pins", "add", "circle", ["0", "0", "2"], "T", "8", copies="at", places=["1", "2", "3", "4"]),
                        op("lump", "add", "traced", [], "T", "9", limits=[{"axis": "z", "lo": "T + 1", "hi": "8"}], into="2")]
    ops = author.to_list(a)
    assert ops["numbers"]["wall_t"] == {"value": 2.4, "from": "scan", "least": 0.3}
    by = {o["name"]: o for o in ops["operations"]}
    assert by["inside"]["outline"] == {"offset": [{"rectangle": [0.0, 0.0, "W", "H", "R"]}, "-wall_t"]}
    assert by["holes"]["mirror"] == [0.0, 0.0, 20.0, 10.0] and by["holes"]["taper"] == 1.5 and "taper" not in by["body"]
    assert by["pins"]["at"] == [[1.0, 2.0], [3.0, 4.0]]
    assert by["lump"]["outline"] == {"traced": {"z": ["T + 1", 8.0], "into": 2.0}} and by["post"]["notes"] == [7]
    OP.normalise(ops)
    a["operations"][-1]["limits"] = []
    with pytest.raises(ValueError, match="needs limits"):
        author.to_list(a)


def test_a_note_counts_as_answered_only_when_its_operation_is_where_the_note_is():
    ops = OP.normalise(dict(author.to_list(answer(whole_part_notes=[3])),
                            numbers={k: v for k, v in author.to_list(answer())["numbers"].items()}))
    same = lambda X: np.asarray(X, float)
    notes = [N.Note(7, "this is a post", at=(10.0, 0.0, 11.0)), N.Note(3, "it is a box"), N.Note(4, "never taken up"),
             N.Note(9, "", at=(10.0, 0.0, 11.0))]
    assert author.answered(ops, notes, same) == [7, 3]
    notes[0].at = (-20.0, 0.0, 3.0)                                             # the post is named, but is not there
    assert author.answered(ops, notes, same) == [3]
    said = author.note_lines([notes[0], notes[1], N.Note(5, "How deep?", at=(1.0, 2.0, 3.0), kind="question", answer="6 mm")], same)
    assert "Note 7, pinned at x -20, y 0, z 3: this is a post" in said and "Note 3, about the whole part: it is a box" in said
    assert 'Note 5, pinned at x 1, y 2, z 3. You asked "How deep?" The user answers: 6 mm' in said
    assert author.note_lines([N.Note(1, "")], same) is None


def test_the_pictures_carry_a_grid_and_the_faces_are_read_from_the_scan(scanned):
    R, o = OP.part_frame(scanned)
    Q = ((scanned - o) @ R)[scanned[:, 2] > OP.ABOVE]
    z = [w for w, _ in views.levels(Q)["z"]]
    assert any(abs(w - 3.0) < 0.2 for w in z) and any(abs(w - 14.0) < 0.2 for w in z) and any(abs(w - 11.0) < 0.2 for w in z)
    pics = views.pictures(Q)
    assert pics[0][0].startswith("The scan from above") and "grid" not in pics[0][0] and len(pics) >= 6
    assert all(img.ndim == 3 and img.shape[2] == 3 and max(img.shape) < 1500 for _, img in pics)
    assert sum("A slice of the scan at z" in c for c, _ in pics) >= 1 and sum("at x =" in c for c, _ in pics) >= 1
    ops = OP.normalise(author.to_list(answer()))
    over = views.pictures(Q, ops, OP.values(ops))
    assert all("magenta" in c for c, _ in over) and any((img == views.PART).all(2).any() for _, img in over)
    assert "The scan spans x -25" in views.measured(Q)


def test_the_modeller_has_the_list_written_once_then_fits_the_saved_one_and_rewrites_it_for_a_note(scanned, tmp_path, monkeypatch):
    from scandalous.interfaces import modeller
    m = modeller.modes()["operations"]
    p = Stand_in(answer(), answer(whole_part_notes=[2]))
    monkeypatch.setattr(MP, "default_provider", lambda *a, **k: p)
    scan = {"points": scanned, "board": BOARD, "base": str(tmp_path / "box")}
    from scandalous.cad import describe as D
    Pb, frame, _ = D.model_frame(scan)
    R, o = OP.part_frame(Pb)
    post = tuple(float(v) for v in D.from_board(np.array([10.0, 0.0, 11.0]) @ R.T + o, frame))   # the post's top, in the scan's frame
    frames, real = [], OP.part_frame                        # the part's frame is half a minute on a large scan:
    monkeypatch.setattr(OP, "part_frame", lambda P: frames.append(1) or real(P))    # worked out once for each model
    r = m.model(scan, notes=[N.Note(7, "a post", at=post)]).as_dict()
    assert len(frames) == 1
    assert len(p.sent) == 1 and "Note 7, pinned at x 10, y 0, z 11: a post" in text_of(p.sent[0]).replace("-0", "0")
    assert r["match"]["within2"] > 0.97 and r["revisable"] and r["notes_used"] == [7]
    assert r["questions"][0][0] == "Is the post threaded?" and len(r["questions"][0][1]) == 3
    saved = OP.load(str(tmp_path / "box_operations.json"))
    assert saved["written_by"] == "stand-in" and abs(saved["numbers"]["W"]["value"] - 50.0) < 0.1     # as fitted
    json.dumps(r["report"])
    again = m.model(scan, notes=[N.Note(7, "a post", at=post, used=True)]).as_dict()
    assert len(p.sent) == 1 and again["notes_used"] == [7] and again["match"]["within2"] > 0.97      # no call: the saved list
    assert len(frames) == 1 and "part_frame" in saved       # its frame was kept in the list: not worked out again
    assert set(again["report"]["seconds"]) == {"frame", "model"}
    new = m.model(scan, notes=[N.Note(7, "a post", at=post, used=True), N.Note(2, "make it a box")],
                  previous=again).as_dict()
    assert len(p.sent) == 2 and "Note 2, about the whole part: make it a box" in text_of(p.sent[1])
    assert len(frames) == 1
    assert "Note 7" not in text_of(p.sent[1]).split("The user's notes:")[1].split("Your earlier list")[0]   # already answered
    assert "The user has seen this model and says what to change" in text_of(p.sent[1])
    assert sorted(new["notes_used"]) == [2, 7] and OP.load(str(tmp_path / "box_operations.json"))["notes"] == [2]
