# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The scan file in the app (app/scandalous.py): a build writes one .scandalous, the card at the top left names it, and
Open puts a saved scan back on show with its scans, its notes and what the CAD model is made from.

No scanner, no network, no key."""
import importlib.util
import os
import unittest.mock as mock

import numpy as np
import pytest
from PySide6 import QtWidgets

import scandalous.geometry.auto_clean
import scandalous.geometry.merge
import scandalous.scanning.scan
from scandalous.files import notes as N
from scandalous.files import scanfile as SF

from app_parts import swap

_APP_PATH = os.path.join(os.path.dirname(__file__), "..", "app", "scandalous.py")


@pytest.fixture(scope="module")
def hxmod():
    spec = importlib.util.spec_from_file_location("hxscan_file", os.path.abspath(_APP_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture()
def win(qapp, hxmod, tmp_path, monkeypatch):
    from scandalous_plugins.drivers.einscan_hx import HxDriver
    monkeypatch.setattr("scandalous.interfaces.driver.get_driver", lambda settings=None: HxDriver())
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    w = hxmod.Main()
    w.scan_dir, w.record_dir = str(tmp_path / "scans"), str(tmp_path / "recordings")
    w.resize(1200, 800); w.show()
    QtWidgets.QApplication.processEvents()
    yield w
    w._closing = True
    w.close()


PLANE = np.array([0, 0, 100.0, 0, 0, 1.0])


def part(seed):
    rng = np.random.default_rng(seed)
    P = np.c_[rng.uniform(0, 40, (5000, 2)), rng.uniform(100, 108, 5000)].astype(np.float32)
    return {"points": P, "origins": P - (0, 0, 300), "frames": np.zeros(5000, np.int32), "board": PLANE,
            "markers": np.zeros((0, 3), np.float32)}


def built(hxmod, monkeypatch, path):
    """A series of two scans merged and meshed by the app's own worker, with the alignment and the mesher faked."""
    cloud = part(9)["points"]
    monkeypatch.setattr(scandalous.geometry.merge, "merge_scans", lambda parts, **kw: {
        "scan": {"points": cloud, "origins": cloud, "frames": np.zeros(5000, np.int32), "board": np.zeros(0),
                 "level": PLANE}, "fits": [[scandalous.geometry.merge.Alignment(np.eye(3), np.zeros(3), 0.2, 0.2, 0.0, 0.5, turned=0.9)]],
        "picks": [0]})
    V = np.array([[0, 0, 100.0], [40, 0, 100], [0, 40, 100], [40, 40, 108]])
    monkeypatch.setattr(scandalous.scanning.scan, "mesh_scan", lambda scan, **kw: (V, np.array([[0, 1, 2], [1, 3, 2]])))
    swap(monkeypatch, "gpu_for_job", lambda: "the CPU")
    w = hxmod.SeriesMergeWorker([part(1), part(2)], path, (0.5, 2.0), [], {})
    got = []
    w.done.connect(lambda *a: got.append(a))
    w.run()
    assert got[0][0] is not None, got[0][3]
    return w, got[0]


def test_a_build_writes_one_file_that_holds_all_of_it(hxmod, qapp, tmp_path, monkeypatch):
    w, (L, F, result, msg) = built(hxmod, monkeypatch, str(tmp_path / "m.stl"))
    assert w.scan_file == str(tmp_path / "m.scandalous")
    doc = SF.load(w.scan_file)
    assert len(doc["parts"]) == 2 and np.array_equal(doc["parts"][1]["points"], part(2)["points"])
    assert np.array_equal(doc["scan"]["points"], part(9)["points"])
    assert np.allclose(doc["mesh"][0], L) and np.array_equal(doc["mesh"][1], F)
    again = SF.placed(doc["scan"], doc["board"], doc["placement"])          # what the CAD model is made from
    assert np.allclose(again["points"], w.cad_scan["points"], atol=1e-3)
    assert np.allclose(again["board"], w.cad_scan["board"], atol=1e-6)


def test_a_single_scan_meshed_alone_writes_the_file_too(hxmod, qapp, tmp_path, monkeypatch):
    class Session:
        n_points, color_frames, poses = 5000, [], {}

        def cleaned(self, log=print):
            return part(3)
    V = np.array([[0, 0, 100.0], [40, 0, 100], [0, 40, 100], [40, 40, 108]])
    monkeypatch.setattr(scandalous.geometry.auto_clean, "auto_clean", lambda scan, log=print: (scan, {"summary": "Nothing to clean"}))
    monkeypatch.setattr(scandalous.scanning.scan, "mesh_scan", lambda scan, **kw: (V, np.array([[0, 1, 2], [1, 3, 2]])))
    swap(monkeypatch, "gpu_for_job", lambda: "the CPU")
    w = hxmod.MeshWorker(Session(), str(tmp_path / "one.stl"), (0.5, 2.0))
    got = []
    w.done.connect(lambda *a: got.append(a))
    w.run()
    assert got[0][0] is not None, got[0][3]
    doc = SF.load(str(tmp_path / "one.scandalous"))
    assert len(doc["parts"]) == 1 and len(doc["scan"]["points"]) == 5000
    assert np.allclose(np.ptp(doc["mesh"][0], 0), [40, 40, 8], atol=1e-4)      # as saved: lying flat
    assert SF.placed(doc["scan"], doc["board"], doc["placement"])["points"][:, 2].min() > -0.01


def test_the_file_card_is_top_left_with_three_icons_beside_the_name(win):
    c = win.file_card
    assert not c.isHidden() and (c.x(), c.y()) == (16, 16)
    icons = [c.open_btn, c.save_btn, win.options_btn]
    assert c.options_btn is win.options_btn and all(b.parent() is c for b in icons)
    assert all(b.text() == "" and not b.icon().isNull() and b.toolTip() for b in icons)        # icons, no words
    assert all(b.x() > c.name.x() + c.name.width() - 1 and b.width() <= 32 for b in icons)     # right of the name
    assert c.height() <= 72                                                 # one short strip, no row of buttons
    win.options_btn.setChecked(True)                                        # the gear opens the options below it
    assert win.options_panel.y() >= c.y() + c.height() and win.options_panel.x() == 16
    assert c.head.toolTip() == "THE NEXT SCAN IS SAVED AS" and c.name.text().endswith(".scandalous")
    assert c.where.text().startswith("in ") and c.where.text() != "in "      # the folder the next scan is saved in


def test_the_built_scan_is_the_file_on_show_and_its_notes_go_into_it(win, hxmod, tmp_path, monkeypatch):
    w, (L, F, result, msg) = built(hxmod, monkeypatch, str(tmp_path / "m.stl"))
    win.series_worker = w
    win.on_series_merged(L, F, result, msg)
    win.series_worker = None
    assert win.file_path == w.scan_file and win.file_card.head.toolTip() == "SCAN FILE"
    assert win.file_card.name.text() == "m.scandalous" and win.file_card.name.toolTip() == w.scan_file
    win.notes.append(N.Note(1, "all the edges are chamfered"))
    win.show_notes()
    assert [r["text"] for r in SF.load(w.scan_file)["notes"]] == ["all the edges are chamfered"]
    win.clear_cloud()                                   # the model goes; the file keeps its notes
    assert win.file_path is None and win.file_card.head.toolTip() == "THE NEXT SCAN IS SAVED AS"
    assert [r["text"] for r in SF.load(w.scan_file)["notes"]] == ["all the edges are chamfered"]


def test_open_puts_a_saved_scan_back_on_show(win, hxmod, tmp_path, monkeypatch):
    w, (L, F, result, msg) = built(hxmod, monkeypatch, str(tmp_path / "m.stl"))
    SF.update(w.scan_file, notes=N.rows([N.Note(1, "a hole, right through", at=(20.0, 20.0, 4.0)), N.Note(2, "steel")]),
              cad={"description": {"seen": "a wedge"}, "step": b"ISO"})
    with open(str(tmp_path / "m_notes.json"), "w") as f:
        f.write('[{"id": 7, "text": "a stale note beside the file"}]')
    assert win.mesh_item is None
    assert win.open_file(w.scan_file) is True
    assert win.mesh_item is not None and win.cloud.visible() is False
    assert win._shown is not None and np.allclose(win._to_gl(win._shown[0]), L)     # as saved, lying flat
    assert len(win.series) == 2 and win.session is None
    assert [n.text for n in win.notes] == ["a hole, right through", "steel"] and 1 in win.balloons
    assert np.allclose(win._cad_scan["points"], w.cad_scan["points"], atol=1e-3)
    assert not win.cad_model_btn.isHidden() and win.cad_model_btn.isEnabled()
    assert win.file_path == w.scan_file and win.file_card.name.text() == "m.scandalous"
    assert "Opened m" in win.agent.text() and "2 scan(s)" in win.agent.text() and "It has a CAD model" in win.agent.text()
    assert [r["text"] for r in SF.load(w.scan_file)["notes"]] == ["a hole, right through", "steel"]   # not overwritten


def old_file(scan_file):
    """The same scan as an older version wrote it: NAME.hxscan, with 'hxscan' as the manifest's format."""
    import json
    import zipfile
    old = SF.stem(scan_file) + SF.OLD_EXT
    with zipfile.ZipFile(scan_file) as src, zipfile.ZipFile(old, "w") as dst:
        for item in src.infolist():
            data = src.read(item.filename)
            if item.filename == "manifest.json":
                data = json.dumps(dict(json.loads(data), format=SF.OLD_FORMAT)).encode()
            dst.writestr(item, data)
    os.remove(scan_file)
    return old


def test_a_hxscan_file_from_an_older_version_opens_in_the_app_and_stays_the_file(win, hxmod, tmp_path, monkeypatch):
    """The app, not only scandalous.files.scanfile, opens the old extension: it is the scan file on show, notes go into it, and
    the names made from it (the CAD model's) do not carry the old extension."""
    w, _ = built(hxmod, monkeypatch, str(tmp_path / "m.stl"))
    old = old_file(w.scan_file)
    assert SF.load(old)["manifest"]["format"] == "hxscan"
    assert win.open_file(old) is True
    assert win.file_path == old and win.file_card.name.text() == "m.hxscan"
    assert win.file_card.head.toolTip() == "SCAN FILE" and win.mesh_item is not None and len(win.series) == 2
    assert win._cad_base == str(tmp_path / "m")
    win.notes.append(N.Note(1, "kept in the old file"))
    win.show_notes()
    assert [r["text"] for r in SF.load(old)["notes"]] == ["kept in the old file"]


def test_the_open_dialog_lists_both_extensions_and_a_loose_file_finds_an_old_scan_file(win, hxmod, tmp_path, monkeypatch):
    w, _ = built(hxmod, monkeypatch, str(tmp_path / "m.stl"))
    old = old_file(w.scan_file)
    asked = []
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName",
                        staticmethod(lambda parent, title, start, filt: (asked.append(filt), ("", ""))[1]))
    assert win.open_file() is False
    assert "*.scandalous" in asked[0] and "*.hxscan" in asked[0] and "*_scan.npz" in asked[0]
    assert win.open_file(str(tmp_path / "m_scan.npz")) is True
    assert win.file_path == old


def test_save_as_from_an_old_file_offers_and_writes_the_new_extension(win, hxmod, tmp_path, monkeypatch):
    w, _ = built(hxmod, monkeypatch, str(tmp_path / "m.stl"))
    old = old_file(w.scan_file)
    assert win.open_file(old) is True
    asked = []
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        staticmethod(lambda parent, title, start, filt: (asked.append(start), (start, filt))[1]))
    win.save_file_as()
    assert asked == [str(tmp_path / "m.scandalous")]
    assert win.file_path == str(tmp_path / "m.scandalous") and os.path.exists(old)
    assert len(SF.load(win.file_path)["parts"]) == 2


def test_open_asks_for_the_file_and_says_so_when_it_cannot_be_read(win, hxmod, tmp_path, monkeypatch):
    bad = tmp_path / "bad.scandalous"; bad.write_bytes(b"nothing")
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", lambda *a, **k: (str(bad), ""))
    assert win.open_file() is False
    assert "not a scan file" in win.agent.text() and win.file_path is None and win.mesh_item is None
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", lambda *a, **k: ("", ""))
    assert win.open_file() is False


def test_nothing_is_opened_while_scanning(win, hxmod, tmp_path, monkeypatch):
    w, _ = built(hxmod, monkeypatch, str(tmp_path / "m.stl"))
    win.source = mock.Mock()
    try:
        assert win.open_file(w.scan_file) is False and win.mesh_item is None
    finally:
        win.source = None


def test_save_as_before_a_scan_chooses_where_the_next_one_goes(win, hxmod, tmp_path, monkeypatch):
    chosen = str(tmp_path / "jobs" / "bracket")
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (chosen, ""))
    win.save_file_as()
    assert win.file_next == chosen + ".scandalous" and win.next_base() == chosen
    assert win.file_card.name.text() == "bracket.scandalous" and win.file_card.head.toolTip() == "THE NEXT SCAN IS SAVED AS"
    win.built_file(chosen + ".scandalous")              # built: later scans get dated names in the same folder
    assert win.file_next is None and os.path.dirname(win.next_base()) == str(tmp_path / "jobs")


def test_save_as_with_a_scan_on_show_makes_a_copy_that_becomes_the_file(win, hxmod, tmp_path, monkeypatch):
    w, _ = built(hxmod, monkeypatch, str(tmp_path / "m.stl"))
    win.open_file(w.scan_file)
    copy = str(tmp_path / "copy.scandalous")
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (copy, ""))
    win.save_file_as()
    assert win.file_path == copy and win.file_card.name.text() == "copy.scandalous"
    win.notes.append(N.Note(1, "only in the copy"))
    win.show_notes()
    assert [r["text"] for r in SF.load(copy)["notes"]] == ["only in the copy"]
    assert not SF.load(w.scan_file)["notes"]
    assert len(SF.load(copy)["parts"]) == 2


def test_a_scan_saved_by_an_older_version_opens_and_can_be_made_one_file(win, hxmod, tmp_path, monkeypatch):
    from scandalous.geometry.mesh import write_ply_mesh
    base = str(tmp_path / "hx_old")
    np.savez_compressed(base + "_part01_scan.npz", **part(1)); np.savez_compressed(base + "_part02_scan.npz", **part(2))
    np.savez_compressed(base + "_scan.npz", **part(9))
    V = np.array([[0, 0, 0.0], [40, 0, 0], [0, 40, 0], [40, 40, 8]])
    write_ply_mesh(base + "_mesh.ply", V, np.array([[0, 1, 2], [1, 3, 2]]))
    with open(base + "_notes.json", "w") as f:
        f.write('[{"id": 1, "text": "there is a hole here"}]')
    assert win.open_file(base + "_scan.npz") is True
    assert win.mesh_item is not None and len(win.series) == 2 and [n.text for n in win.notes] == ["there is a hole here"]
    assert win.file_path is None and "NOT IN ONE FILE YET" in win.file_card.head.toolTip()
    # the model's place over the scan was not kept then: it is found, so the CAD model can be made from it
    assert win._cad_scan is not None and len(win._cad_scan["board"]) == 6 and not win.cad_model_btn.isHidden()
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (base + ".scandalous", ""))
    win.save_file_as()
    doc = SF.load(base + ".scandalous")
    assert win.file_path == base + ".scandalous" and len(doc["parts"]) == 2 and np.allclose(doc["mesh"][0], V)
    assert [r["text"] for r in doc["notes"]] == ["there is a hole here"]


def test_a_file_with_scans_and_no_model_puts_them_in_the_series(win, hxmod, tmp_path):
    path = SF.save(str(tmp_path / "raw.scandalous"), parts=[part(1), part(2)])
    assert win.open_file(path) is True
    assert win.mesh_item is None and len(win.series) == 2 and win.file_path == path
    assert "no model" in win.agent.text()


def test_opening_a_loose_file_of_a_scan_that_has_its_one_file_opens_that_file(win, hxmod, tmp_path, monkeypatch):
    """The open dialog lists NAME.scandalous and NAME_scan.npz side by side: either one is the scan file, so notes
    and the CAD model made after it go into the file."""
    w, _ = built(hxmod, monkeypatch, str(tmp_path / "m.stl"))
    assert os.path.exists(str(tmp_path / "m_scan.npz"))
    assert win.open_file(str(tmp_path / "m_scan.npz")) is True
    assert win.file_path == w.scan_file and win.file_card.head.toolTip() == "SCAN FILE"


def test_an_opened_scan_has_its_scans_and_its_mesh_down_the_left_and_a_click_goes_between_them(win, hxmod, tmp_path, monkeypatch):
    w, (L, F, result, msg) = built(hxmod, monkeypatch, str(tmp_path / "m.stl"))
    assert win.open_file(w.scan_file) is True
    assert len(win.lap_views) == 2 and list(win.results) == ["mesh"] and not win.lap_pips.isHidden()
    lay = win.lap_pips.layout()
    order = [lay.itemAt(i).widget() for i in range(lay.count())]
    assert order == [win.lap_views[0]["btn"], win.lap_views[1]["btn"], win.results["mesh"]["btn"]]     # scans, then mesh
    assert win.results["mesh"]["btn"].isChecked() and win.lap_pips.height() >= 3 * 92
    assert np.ptp(win.lap_views[0]["G"][:, 2]) < 9 and len(win.lap_views[0]["G"]) > 4900              # lying on its board
    win.lap_views[0]["btn"].click()                             # scan 1 alone
    assert win.cloud.visible() and not win.mesh_item.visible() and not win.results["mesh"]["btn"].isChecked()
    win.results["mesh"]["btn"].click()                          # and the mesh again
    assert win.mesh_item.visible() and not win.cloud.visible() and win.results["mesh"]["btn"].isChecked()
    assert not win.lap_views[0]["btn"].isChecked() and np.allclose(win._shown[0], L)


def test_the_cad_model_gets_its_own_thumbnail_and_the_view_goes_between_mesh_and_model(win, hxmod, tmp_path, monkeypatch):
    w, (L, F, result, msg) = built(hxmod, monkeypatch, str(tmp_path / "m.stl"))
    win.open_file(w.scan_file)
    cube = np.array([[0, 0, 0], [30, 0, 0], [0, 30, 0], [0, 0, 30.0]])
    for name in ("take_answers", "keep_cad_in_file"):
        monkeypatch.setattr(win, name, lambda r: None)
    monkeypatch.setattr(win, "show_notes", lambda: None)        # the notes' card reads a whole result: not this test's
    win.on_cad_model({"V": cube, "F": np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])}, "CAD model saved")
    assert list(win.results) == ["mesh", "model"] and win.results["model"]["btn"].isChecked()
    assert not win.results["mesh"]["btn"].isChecked() and win._shown[0][:, 2].max() > 29               # the model is on show
    lay = win.lap_pips.layout()
    assert lay.itemAt(lay.count() - 1).widget() is win.results["model"]["btn"]                          # last in the stack
    win.results["mesh"]["btn"].click()
    assert np.allclose(win._shown[0], L) and win.results["mesh"]["btn"].isChecked()
    win.results["model"]["btn"].click()
    assert win._shown[0][:, 2].max() > 29 and win.results["model"]["btn"].isChecked()
    win.offer_cad_model(win._cad_scan, win._cad_base)           # a new mesh: the model made from the old one goes
    assert list(win.results) == ["mesh"]


def test_a_scan_saved_with_a_cad_model_shows_it_as_a_thumbnail_when_opened(win, hxmod, tmp_path, monkeypatch):
    import cadquery as cq
    w, _ = built(hxmod, monkeypatch, str(tmp_path / "m.stl"))
    cq.exporters.export(cq.Workplane("XY").box(30, 20, 8).translate((0, 0, 4)), str(tmp_path / "s.step"))
    SF.update(w.scan_file, cad={"description": {"seen": "a block"}, "step": open(str(tmp_path / "s.step"), "rb").read()})
    win.open_file(w.scan_file)
    assert list(win.results) == ["mesh", "model"] and win.results["mesh"]["btn"].isChecked()            # the mesh is on show
    V = win.results["model"]["V"]
    assert np.allclose(np.sort(np.ptp(V, 0)), [8, 20, 30], atol=0.01) and win._cad_result is None


def test_the_cameras_pictures_are_there_only_while_scanning(win, hxmod, monkeypatch):
    win.update_bar()
    assert win.source is None and win.pips.isHidden()
    monkeypatch.setattr(win, "lapping", lambda: False)
    win.source = type("S", (), {"replay": None, "session": None})()             # a scan under way
    win.update_bar()
    assert not win.pips.isHidden()
    win.source = None
    win.update_bar()
    assert win.pips.isHidden()


# --- the cross on a thumbnail deletes what it shows
def _answer(yes):
    return mock.patch.object(QtWidgets.QMessageBox, "question",
                             return_value=QtWidgets.QMessageBox.Yes if yes else QtWidgets.QMessageBox.No)


def test_remove_takes_members_out_of_a_scan_file_and_leaves_the_rest(tmp_path):
    path = SF.save(str(tmp_path / ("a" + SF.EXT)), parts=[part(1)], scan=part(1),
                   mesh=(np.zeros((3, 3)), np.array([[0, 1, 2]]), None), notes=[],
                   cad={"description": {"body": "block"}, "step": b"STEP"})
    SF.update(path, cad={"description": {"body": "slab"}, "step": b"STEP2"})        # a name written twice
    SF.remove(path, ("cad/",))
    doc = SF.load(path)
    assert doc["cad"]["description"] is None and doc["cad"].get("step") is None
    assert doc["mesh"] is not None and len(doc["parts"]) == 1 and doc["notes"] == []
    SF.remove(path, ("mesh/",))
    assert SF.load(path)["mesh"] is None and len(SF.load(path)["parts"]) == 1


def test_the_cross_on_the_models_thumbnail_deletes_the_cad_model_from_the_window_and_the_file(win, hxmod, tmp_path, monkeypatch):
    w, (L, F, result, msg) = built(hxmod, monkeypatch, str(tmp_path / "m.stl"))
    SF.update(w.scan_file, cad={"description": {"body": "block"}, "step": b"STEP"})
    assert win.open_file(w.scan_file) is True
    win.keep_result("model", L, F)
    win._cad_result = {"description": {"body": "block"}}
    win.cad_card.setVisible(True)
    with _answer(False):
        win.results["model"]["del_btn"].click()
    assert "model" in win.results and SF.load(w.scan_file)["cad"]["description"] is not None      # No: nothing changes
    with _answer(True):
        win.results["model"]["del_btn"].click()
    assert list(win.results) == ["mesh"] and win._cad_result is None and win.cad_card.isHidden()
    assert win.results["mesh"]["btn"].isChecked() and win._cad_scan is not None                     # the mesh is on show
    doc = SF.load(w.scan_file)
    assert doc["cad"]["description"] is None and doc["mesh"] is not None
    assert "CAD model is deleted" in win.agent.text()


def test_the_cross_on_the_meshs_thumbnail_deletes_the_mesh_and_its_cad_model_and_keeps_the_scans(win, hxmod, tmp_path, monkeypatch):
    w, (L, F, result, msg) = built(hxmod, monkeypatch, str(tmp_path / "m.stl"))
    SF.update(w.scan_file, cad={"description": {"body": "block"}, "step": b"STEP"})
    assert win.open_file(w.scan_file) is True
    win.keep_result("model", L, F)
    with _answer(True) as asked:
        win.results["mesh"]["del_btn"].click()
    assert "and the CAD model" in asked.call_args[0][2]
    assert win.results == {} and win.mesh_item is None and win._shown is None and win._cad_scan is None
    assert len(win.lap_views) == 2 and len(win.series) == 2 and win._lap_shown == 0             # scan 1 is on show
    doc = SF.load(w.scan_file)
    assert doc["mesh"] is None and doc["cad"]["description"] is None and len(doc["parts"]) == 2
    assert win.open_file(w.scan_file) is True and win.results == {}                             # and it stays deleted


def test_the_cross_on_a_scans_thumbnail_after_stop_builds_the_mesh_again_from_the_others(win, hxmod, tmp_path, monkeypatch):
    w, (L, F, result, msg) = built(hxmod, monkeypatch, str(tmp_path / "m.stl"))
    assert win.open_file(w.scan_file) is True
    second = win.series[1]
    runs = []
    monkeypatch.setattr(win, "run_merge", lambda sessions=(): runs.append(list(win.series)))
    with _answer(False):
        win.lap_views[0]["del_btn"].click()
    assert len(win.series) == 2 and runs == []
    with _answer(True):
        win.lap_views[0]["del_btn"].click()
    assert len(win.lap_views) == 1 and win.series == [second] and runs == [[second]]
    assert win.results == {} and win.series_path == str(tmp_path / "m.stl")                     # built into the same file
    assert "Scan 1." in win.lap_views[0]["btn"].toolTip()                                       # the one left is scan 1 now
    assert "Building the mesh again" in win.agent.text()
    win.lap_views[0]["btn"].click()                                                             # and its click still finds it
    assert win._lap_shown == 0


def test_the_cross_on_the_only_scan_clears_what_is_on_show_and_leaves_the_files(win, hxmod, tmp_path, monkeypatch):
    w, (L, F, result, msg) = built(hxmod, monkeypatch, str(tmp_path / "m.stl"))
    assert win.open_file(w.scan_file) is True
    monkeypatch.setattr(win, "run_merge", lambda sessions=(): None)
    with _answer(True) as asked:
        win.lap_views[1]["del_btn"].click()
        win.lap_views[0]["del_btn"].click()
    assert "only one" in asked.call_args[0][2]
    assert win.lap_views == [] and win.series == [] and win.results == {} and win.file_path is None
    assert os.path.exists(w.scan_file)


def test_nothing_is_deleted_while_something_is_being_built(win, hxmod, tmp_path, monkeypatch):
    w, (L, F, result, msg) = built(hxmod, monkeypatch, str(tmp_path / "m.stl"))
    assert win.open_file(w.scan_file) is True
    monkeypatch.setattr(win, "building", lambda: True)
    with _answer(True) as asked:
        win.lap_views[0]["del_btn"].click()
        win.results["mesh"]["del_btn"].click()
    assert not asked.called and len(win.lap_views) == 2 and "mesh" in win.results
    assert "being built" in win.agent.text()


def test_with_scans_and_no_mesh_the_button_in_stops_place_is_mesh_and_builds_it(win, hxmod, tmp_path, monkeypatch):
    w, (L, F, result, msg) = built(hxmod, monkeypatch, str(tmp_path / "m.stl"))
    assert win.open_file(w.scan_file) is True
    win.update_bar()
    assert win.stop_btn.isHidden()                                  # a mesh on show: nothing to build
    with _answer(True):
        win.results["mesh"]["del_btn"].click()
    assert not win.stop_btn.isHidden() and win.stop_btn.text() == "MESH" and "press MESH" in win.agent.text()
    runs = []
    monkeypatch.setattr(win, "run_merge", lambda sessions=(): runs.append(list(win.series)))
    win.stop_btn.click()
    assert runs == [win.series] and win.series_path == str(tmp_path / "m.stl")        # built into the same file
    win.keep_result("mesh", L, F)                                   # the build's mesh arrives
    win.update_bar()
    assert win.stop_btn.isHidden()
    win._job = object()                                             # and while a job runs there is no MESH
    win.drop_result("mesh"); win.update_bar()
    assert win.stop_btn.isHidden()
    win._job = None


def test_a_scan_that_can_be_placed_more_than_one_way_is_turned_from_its_thumbnail(win, hxmod, tmp_path, monkeypatch):
    from scandalous.geometry.merge import Alignment
    w, (L, F, result, msg) = built(hxmod, monkeypatch, str(tmp_path / "m.stl"))
    assert win.open_file(w.scan_file) is True
    turns = [v["turn_btn"] for v in win.lap_views]
    assert len(turns) == 2 and all(t.isHidden() for t in turns)        # the scans have not been put together here yet
    half = np.diag([-1.0, -1.0, 1.0])
    two = [Alignment(np.eye(3), np.zeros(3), 0.56, 0.64, 0.03, 0.6), Alignment(half, np.zeros(3), 0.53, 0.60, 0.03, 0.6)]
    win.series_fits, win.series_picks = [two], [0]                      # as after a merge: scan 2 fits two ways round
    win.update_series()
    assert turns[0].isHidden() and not turns[1].isHidden()              # the first scan stays where it is
    assert "way 1 of 2" in turns[1].toolTip()
    runs = []
    monkeypatch.setattr(win, "run_merge", lambda sessions=(): runs.append(list(win.series_picks)))
    turns[1].click()
    assert runs == [[1]] and win.series_path == str(tmp_path / "m.stl") and "way 2 of 2" in win.agent.text()
    win.update_series()
    assert "way 2 of 2" in turns[1].toolTip()
    turns[1].click()                                                    # and round again to the first
    assert runs == [[1], [0]]
    one = [Alignment(np.eye(3), np.zeros(3), 0.81, 0.86, 0.03, 0.6), Alignment(half, np.zeros(3), 0.2, 0.3, 0.03, 0.6)]
    win.series_fits, win.series_picks = [one], [0]                      # no other placement on offer: no arrow
    win.update_series()
    assert turns[1].isHidden()
    monkeypatch.setattr(win, "building", lambda: True)                  # nothing is turned while something is built
    win.series_fits = [two]
    win.turn_lap(1)
    assert runs == [[1], [0]] and "being built" in win.agent.text()


def test_how_the_result_lies_is_chosen_on_a_scans_thumbnail(win, hxmod, tmp_path, monkeypatch):
    w, (L, F, result, msg) = built(hxmod, monkeypatch, str(tmp_path / "m.stl"))
    assert win.open_file(w.scan_file) is True
    lays = [v["lay_btn"] for v in win.lap_views]
    win.update_series()
    assert not any(b.isHidden() for b in lays) and [b.isChecked() for b in lays] == [True, False]   # as the first scan lay
    made = []

    class Worker:                                               # stands in for the merge: remembers what it was asked
        def __init__(self, parts, path, resolution, picks, cache, pairs=None, sessions=(), level=0):
            made.append(level)
            self.log = self.done = self.progress = self.finished = mock.Mock()

        def start(self):
            pass

        def isRunning(self):
            return False

    import app.window.series as series_part
    monkeypatch.setattr(series_part, "SeriesMergeWorker", Worker)
    lays[1].click()
    assert made == [1] and win.series_level == 1 and "as the part lay in scan 2" in win.agent.text()
    win.update_series()
    assert [b.isChecked() for b in lays] == [False, True] and "lies as the part lay in this scan" in lays[1].toolTip()
    lays[1].click()                                             # the one in use: nothing is built, and it stays lit
    assert made == [1] and lays[1].isChecked()
    monkeypatch.setattr(win, "building", lambda: True)
    lays[0].click()                                             # nothing changes while something is being built
    assert made == [1] and win.series_level == 1 and not lays[0].isChecked() and "being built" in win.agent.text()


def test_the_merge_lays_the_result_as_the_chosen_scan_lay(monkeypatch):
    from scandalous.geometry import merge as M
    from scandalous.geometry.merge import Alignment
    rng = np.random.default_rng(3)
    def scan(board):
        P = rng.uniform(-20, 20, (4000, 3)) + [0, 0, 60]
        return {"points": P.astype(np.float32), "origins": (P + [0, 0, 300]).astype(np.float32),
                "frames": np.zeros(len(P), np.int32), "board": np.asarray(board, float), "markers": np.zeros((0, 3), np.float32)}
    scans = [scan([0, 0, 0, 0, 0, 1.0]), scan([0, 0, 0, 0, 1.0, 0])]
    quarter = np.array([[0, -1.0, 0], [1.0, 0, 0], [0, 0, 1.0]])                # scan 2 is placed a quarter turn about z
    monkeypatch.setattr(M, "_align", lambda *a: [Alignment(quarter, np.array([5.0, 0, 0]), 0.9, 0.95, 0.0, 0.1)])
    monkeypatch.setattr(M, "turned_over", lambda *a: [])
    monkeypatch.setattr(M, "_by_detail", lambda fits, *a: fits)
    monkeypatch.setattr(M, "_polish", lambda placed, markers=None: placed)
    monkeypatch.setattr(M, "object_mask", lambda s, *a, **k: np.ones(len(s["points"]), bool))
    first = M.merge_scans(scans)
    assert first["lies"] == 0 and np.allclose(first["scan"]["level"], [0, 0, 0, 0, 0, 1])
    second = M.merge_scans(scans, level=1)
    assert second["lies"] == 1 and np.allclose(second["scan"]["level"], [5, 0, 0, -1, 0, 0])     # its board, as placed
    assert M.merge_scans(scans, level=7)["lies"] == 0                                           # no such scan: as the first lay
