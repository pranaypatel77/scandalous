# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""One part of the main window (see app/window/main.py)."""
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from scandalous.scanning.live_shade import UNLIT

from app.view_helpers import lap_thumb


class Thumbs:
    """The thumbnails down the left: one for each scan, then the mesh and the CAD model, and what a click on one puts
    on show. A part of the main window (app.window.main.Main): `self` is the window."""

    # --- one thumbnail for each finished scan
    def keep_lap(self):
        """The scan on show is finished: keep its cloud as drawn and add its thumbnail to the stack on the left."""
        P = self.shown_points()
        if not len(P):
            return
        G, col = self._to_gl(P), self.cloud_colors()
        if len(col) != len(G):                                                  # a draw in between: plain colours
            col = np.tile(UNLIT, (len(G), 1))
        G, col = G.astype(np.float32), col.astype(np.float32)
        self.add_lap(G, col, self.dots())

    def thumb_button(self, image, tip):
        btn = QtWidgets.QPushButton(self.lap_pips); btn.setCheckable(True); btn.setFlat(True)
        btn.setIcon(QtGui.QIcon(QtGui.QPixmap.fromImage(image)))
        btn.setIconSize(QtCore.QSize(112, 84)); btn.setFixedSize(120, 92)
        btn.setStyleSheet("QPushButton{padding:0;border:2px solid #55555e;border-radius:8px;background:#202024}"
                          "QPushButton:hover{border-color:#8a8a96}QPushButton:checked{border-color:#3d8be8}")
        btn.setToolTip(tip)
        return btn

    def delete_button(self, thumb, what):
        """The cross in the corner of a thumbnail: it deletes what the thumbnail shows, after asking."""
        x = QtWidgets.QToolButton(thumb); x.setText("\u00d7"); x.setFixedSize(20, 20)
        x.move(thumb.width() - 26, 6)
        x.setCursor(QtCore.Qt.PointingHandCursor)
        x.setToolTip(f"Delete {what}")
        x.setStyleSheet("QToolButton{border:none;border-radius:10px;background:rgba(20,20,24,200);color:#d8d8e0;"
                        "font-weight:bold}QToolButton:hover{background:#c0392b;color:#ffffff}")
        return x

    def turn_button(self, thumb):
        """The arrow in the corner of a scan's thumbnail, shown when the scan can be placed more than one way: it
        places the scan the next way and builds the mesh again."""
        b = QtWidgets.QToolButton(thumb); b.setText("\u27f3"); b.setFixedSize(22, 22)
        b.move(6, thumb.height() - 28)
        b.setCursor(QtCore.Qt.PointingHandCursor)
        b.setStyleSheet("QToolButton{border:none;border-radius:11px;background:rgba(20,20,24,200);color:#d8d8e0;"
                        "font-weight:bold}QToolButton:hover{background:#2a6aa8;color:#ffffff}")
        b.hide()
        return b

    def lay_button(self, thumb):
        """The mark in the lower right corner of a scan's thumbnail, shown when there are several scans: the result
        lies as the part lay in the scan whose mark is lit; a click on another lays it that way and builds the mesh
        again."""
        b = QtWidgets.QToolButton(thumb); b.setText("\u2913"); b.setFixedSize(22, 22); b.setCheckable(True)
        b.move(thumb.width() - 28, thumb.height() - 28)
        b.setCursor(QtCore.Qt.PointingHandCursor)
        b.setStyleSheet("QToolButton{border:none;border-radius:11px;background:rgba(20,20,24,200);color:#d8d8e0;"
                        "font-weight:bold}QToolButton:hover{background:#2a6aa8;color:#ffffff}"
                        "QToolButton:checked{background:#2a7a2a;color:#ffffff}")
        b.hide()
        return b

    def lay_lap(self, i):
        """The mark on a scan's thumbnail: the result is laid as the part lay in that scan, and built again. The
        CAD model reads the part from above, so the scan in which its open side was up is the one to choose."""
        self.update_turn_buttons()                      # the click toggled the mark: put it back to what is so
        if i == self.series_level or len(self.series) != len(self.lap_views) or len(self.series) < 2:
            return
        if self.building():
            self.say("Something is being built: wait for it to finish, or cancel it, and then choose how it lies."); return
        from scandalous.files import scanfile as SF
        self.series_level = i
        self.series_path = (self.series_path or (SF.stem(self.file_path) + ".stl" if self.file_path
                                                 else self.next_base() + ".stl"))
        self.banner("Building the model\u2026", "#555")
        self.say(f"The result will lie as the part lay in scan {i + 1}: building the mesh again.")
        self.run_merge()
        self.update_bar()

    def lap_ways(self):
        """For each scan on show, (the way it is placed, how many ways are on offer): (0, 1) when there is no other,
        as for the first scan, while scanning, and before the scans have been put together in this session."""
        fits, n = self.series_fits, len(self.lap_views)
        if not fits or self.source is not None or len(self.series) != n or len(fits) != n - 1:
            return [(0, 1)] * n
        from scandalous import pipeline as PL
        picks = (list(self.series_picks) + [0] * n)[:n - 1]
        return [(0, 1)] + [(p % w, w) for p, w in zip(picks, PL.ways(fits))]

    def update_turn_buttons(self):
        for i, (v, (pick, ways)) in enumerate(zip(self.lap_views, self.lap_ways())):
            v["turn_btn"].setVisible(ways > 1)
            v["turn_btn"].setToolTip(f"Scan {i + 1} is placed way {pick + 1} of {ways}. Click to place it the next way "
                                     "and build the mesh again.")
        several = self.source is None and len(self.lap_views) >= 2 and len(self.series) == len(self.lap_views)
        for i, v in enumerate(self.lap_views):
            v["lay_btn"].setVisible(several)
            v["lay_btn"].setChecked(several and i == self.series_level)
            v["lay_btn"].setToolTip("The result lies as the part lay in this scan." if i == self.series_level else
                                    "Lay the result as the part lay in this scan, and build the mesh again.")

    def turn_lap(self, i):
        """The arrow on a scan's thumbnail: the scan is placed the next way on offer and the mesh is built again."""
        if self.building():
            self.say("Something is being built: wait for it to finish, or cancel it, and then turn the scan."); return
        pick, ways = self.lap_ways()[i]
        if ways < 2:
            return
        from scandalous.files import scanfile as SF
        picks = (list(self.series_picks) + [0] * len(self.series))[:len(self.series) - 1]
        picks[i - 1] = (pick + 1) % ways
        self.series_picks = picks
        self.series_path = (self.series_path or (SF.stem(self.file_path) + ".stl" if self.file_path
                                                 else self.next_base() + ".stl"))
        self.banner("Building the model\u2026", "#555")
        self.say(f"Scan {i + 1} is placed way {picks[i - 1] + 1} of {ways}: building the mesh again.")
        self.run_merge()
        self.update_bar()

    def miss_switch(self, thumb):
        """The switch in the corner of the model's thumbnail: on, the model is drawn in the colours of its miss
        against the scan; off, plain."""
        sw = QtWidgets.QToolButton(thumb); sw.setCheckable(True); sw.setFixedSize(22, 22)
        sw.move(thumb.width() - 28, thumb.height() - 28)
        sw.setCursor(QtCore.Qt.PointingHandCursor)
        sw.setToolTip("Colour the model by how far it is from the scan (red and blue). Off: the model alone.")
        sw.setStyleSheet("QToolButton{border:2px solid #d8d8e0;border-radius:11px;background:#6c6c76}"
                         "QToolButton:hover{border-color:#ffffff}"
                         "QToolButton:checked{background:qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #e0483c,"
                         "stop:0.49 #e0483c,stop:0.51 #3c6ee0,stop:1 #3c6ee0)}")
        sw.toggled.connect(self.set_miss_shown)
        return sw

    def set_miss_shown(self, on):
        """Whether the CAD model is drawn in its miss colours. The model on show is drawn again; the choice stays
        for later models."""
        if on == self.miss_shown:
            return
        self.miss_shown = bool(on)
        if self._result_shown == "model" and self._lap_shown is None and self.source is None and "model" in self.results:
            r = self.results["model"]
            self.show_mesh(self._to_gl(r["V"]), r["F"], self.result_colours("model"))
            self.mark_result("model")
            self.show_notes()

    def result_colours(self, kind):
        """The vertex colours a result is drawn in: the model's are left out while its miss colours are off."""
        return None if kind == "model" and not self.miss_shown else self.results[kind]["colors"]

    def stack_thumbs(self):
        """The thumbnails down the left, in order: each scan, then the mesh made of them, then the CAD model."""
        lay = self.lap_pips.layout()
        btns = [v["btn"] for v in self.lap_views] + [self.results[k]["btn"] for k in ("mesh", "model") if k in self.results]
        for b in btns:
            lay.removeWidget(b)
        for b in btns:
            lay.addWidget(b)
        n = len(btns)                                   # sized here: the layout only works it out at the next event,
        self.lap_pips.setFixedSize(120, max(92 * n + 6 * (n - 1), 1))     # and until then the pictures lay on top of each other
        lay.activate()
        self.lap_pips.setVisible(n > 0)
        self.place()

    LAP_TIP = "Scan {}. After STOP, click to see this scan alone; click again for the result."

    def lap_index(self, btn):
        return next(i for i, v in enumerate(self.lap_views) if v["btn"] is btn)

    def drop_lap_view(self, i):
        """Scan i's thumbnail goes, and the ones after it move up a number."""
        v = self.lap_views.pop(i)
        v["btn"].hide(); v["btn"].setParent(None); v["btn"].deleteLater()
        if self._lap_shown is not None:
            self._lap_shown = None
        for k, w in enumerate(self.lap_views):
            w["btn"].setIcon(QtGui.QIcon(QtGui.QPixmap.fromImage(lap_thumb(w["G"], w["col"], number=k + 1))))
            w["btn"].setToolTip(self.LAP_TIP.format(k + 1))
            w["btn"].setChecked(False)
        self.stack_thumbs()

    def add_lap(self, G, col, dots):
        """One scan's cloud (GL coordinates) gets its thumbnail in the stack on the left."""
        i = len(self.lap_views)
        btn = self.thumb_button(lap_thumb(G, col, number=i + 1), self.LAP_TIP.format(i + 1))
        btn.clicked.connect(lambda _=False, b=btn: self.show_lap(self.lap_index(b)))        # by its place now: scans can go
        x = self.delete_button(btn, "this scan")
        x.clicked.connect(lambda _=False, b=btn: self.delete_lap(self.lap_index(b)))
        t = self.turn_button(btn)
        t.clicked.connect(lambda _=False, b=btn: self.turn_lap(self.lap_index(b)))
        lay = self.lay_button(btn)
        lay.clicked.connect(lambda _=False, b=btn: self.lay_lap(self.lap_index(b)))
        self.lap_views.append({"G": G, "col": col, "btn": btn, "dots": dots, "del_btn": x, "turn_btn": t, "lay_btn": lay})
        self.stack_thumbs()

    def clear_laps(self):
        for v in self.lap_views + list(self.results.values()):
            v["btn"].hide(); v["btn"].setParent(None); v["btn"].deleteLater()
        self.lap_views, self._lap_shown, self.results, self._result_shown = [], None, {}, None
        self.series_level = 0
        self.lap_pips.setVisible(False)

    RESULTS = {"mesh": ("Mesh", (191, 199, 209), "The mesh made of the scans. Click to look at it."),
               "model": ("Model", (236, 190, 120), "The CAD model. Click to look at it.")}

    def keep_result(self, kind, V, F, colors=None):
        """The mesh ("mesh") or the CAD model ("model") just put on show gets a thumbnail under the scans', so the
        view can go back and forth between the scans, the mesh and the model. `V` as for `_shown` (not GL)."""
        label, tint, tip = self.RESULTS[kind]
        V, F = np.asarray(V, float), np.asarray(F)
        G = np.asarray(self._to_gl(V), float)
        i = np.linspace(0, len(G) - 1, min(len(G), 200_000)).astype(int) if len(G) else np.zeros(0, int)
        if colors is not None:
            col = np.asarray(colors, float)[i, :3] / 255.0
        else:                                           # plain: lighter towards the top, so the shape reads
            z = G[i, 2] if len(i) else np.zeros(0)
            col = np.outer(0.55 + 0.45 * (z - z.min()) / max(float(np.ptp(z)), 1e-6) if len(z) else z, np.array(tint) / 255.0)
        image = lap_thumb(G[i], col, number=label)
        if kind in self.results:
            self.results[kind]["btn"].setIcon(QtGui.QIcon(QtGui.QPixmap.fromImage(image)))
            self.results[kind].update(V=V, F=F, colors=colors)
        else:
            btn = self.thumb_button(image, tip)
            btn.clicked.connect(lambda _=False, k=kind: self.show_result(k))
            x = self.delete_button(btn, "the mesh" if kind == "mesh" else "the CAD model")
            x.clicked.connect(lambda _=False, k=kind: self.delete_result(k))
            self.results[kind] = {"V": V, "F": F, "colors": colors, "btn": btn, "del_btn": x}
        if kind == "model":                             # its miss colours can be switched off, to see it clean
            if "miss_btn" not in self.results[kind]:
                self.results[kind]["miss_btn"] = self.miss_switch(self.results[kind]["btn"])
            sw = self.results[kind]["miss_btn"]
            sw.setChecked(self.miss_shown)
            sw.setVisible(colors is not None)
        self.stack_thumbs()
        self.mark_result(kind)

    def drop_result(self, kind):
        r = self.results.pop(kind, None)
        if r is not None:
            r["btn"].hide(); r["btn"].setParent(None); r["btn"].deleteLater()
            if self._result_shown == kind:
                self._result_shown = None
            self.stack_thumbs()

    def mark_result(self, kind):
        self._result_shown = kind
        for k, r in self.results.items():
            r["btn"].setChecked(k == kind and self._lap_shown is None)

    def show_result(self, kind):
        """A click on the mesh's or the model's thumbnail puts it on show."""
        r = self.results[kind]
        if self.source is not None:
            r["btn"].setChecked(False); return
        self.close_note()
        self.show_mesh(self._to_gl(r["V"]), r["F"], self.result_colours(kind))
        self._shown = (r["V"], r["F"])
        self.mark_result(kind)
        self.show_notes()
        self.brush(False)

    def show_lap(self, i):
        """A click on a scan's thumbnail: after STOP it shows that scan's cloud alone; a click on the one on show goes
        back to the result. While scanning the view stays on the scan under way."""
        if self.source is not None:
            self.lap_views[i]["btn"].setChecked(False)
            self.say("The scans can be looked at one by one after STOP."); return
        back = i == self._lap_shown
        self._lap_shown = None if back else i
        for k, v in enumerate(self.lap_views):
            v["btn"].setChecked(k == self._lap_shown)
        self.mark_result(self._result_shown)
        if self.mesh_item is not None:
            self.mesh_item.setVisible(back)
        if back:
            self.cloud_visible(self.mesh_item is None)
            self.draw_cloud()
            G = None if self._shown is None else self._to_gl(self._shown[0])
        else:
            G = self.lap_views[i]["G"]
            self.cloud_visible(False)                       # the live cloud's settled blocks stay out of the way
            self.cloud.setData(pos=G, color=self.lap_views[i]["col"], **self.lap_views[i]["dots"])
            self.cloud.setVisible(True)
        if G is not None and len(G):
            self.view3d.opts["center"] = QtGui.QVector3D(*(float(v) for v in np.median(G, 0)))
            self.view3d.update()
        self.brush(False)

    # --- the cross on a thumbnail: deleting a scan, the mesh or the CAD model
    BUILDING = "Something is being built: wait for it to finish, or cancel it, and then delete."

    def building(self):
        return (self.series_busy() or self.job_running(getattr(self, "mesher", None))
                or self.job_running(self._cad_model_worker))

    def ask_delete(self, text):
        return QtWidgets.QMessageBox.question(self, "Delete", text) == QtWidgets.QMessageBox.Yes

    def drop_from_file(self, prefixes):
        """What was deleted goes out of the scan file on show too, so opening the file does not bring it back."""
        if not self.file_path:
            return
        from scandalous.files import scanfile as SF
        from app.workers.job import off_window_thread
        try:
            off_window_thread(lambda: SF.remove(self.file_path, prefixes))     # the file is written again: seconds
        except OSError as exc:
            self.statusBar().showMessage(f"Could not take it out of the scan file: {exc}", 8000)

    def forget_cad_model(self, in_file=True):
        self.drop_result("model")
        self._cad_result = None
        for w in (self.cad_text, self.cad_box, self.cad_update_btn, self.cad_card):
            w.setVisible(False)
        if in_file:
            self.drop_from_file(("cad/",))

    def forget_mesh(self, in_file=True):
        """The mesh goes, and the CAD model with it: the model was made to match that mesh's scan."""
        self.forget_cad_model(in_file=False)
        self.drop_result("mesh")
        if self.mesh_item is not None:
            self.view3d.removeItem(self.mesh_item); self.mesh_item = None
        self._shown = self._last_mesh = None
        self._cad_scan = self._cad_base = None
        self.cad_model_btn.setVisible(False)
        self.close_note(); self.brush(False)
        if in_file:
            self.drop_from_file(("mesh/", "cad/"))

    def delete_result(self, kind):
        """The cross on the mesh's or the CAD model's thumbnail."""
        if kind not in self.results:
            return
        if self.building():
            self.say(self.BUILDING); return
        if kind == "model":
            if not self.ask_delete("Delete the CAD model? The scans and the mesh stay."):
                return
            self.forget_cad_model()
            if "mesh" in self.results:
                self.show_result("mesh")
            self.say("The CAD model is deleted. Press Model to make one again.")
        else:
            also = " and the CAD model made from it" if "model" in self.results else ""
            if not self.ask_delete(f"Delete the mesh{also}? The scans stay."):
                return
            self.forget_mesh()
            self.cloud_visible(True)
            self.draw_cloud()
            if self.lap_views and self.source is None:
                self.show_lap(0)
            self.say(f"The mesh{also} is deleted. The scans are kept: press MESH to build it again.")
        self.update_bar()
        self.update_reset()

    def delete_lap(self, i):
        """The cross on a scan's thumbnail. Between scans of one press of SCAN the scan is simply not part of the
        result. After STOP the mesh is built again from the scans that are left; the only scan takes everything on
        show with it."""
        if self.building():
            self.say(self.BUILDING); return
        n = len(self.lap_views)
        if self.source is not None:                         # scanning: the thumbnails are the scans kept so far
            if i >= len(self.laps) or not self.ask_delete(f"Delete scan {i + 1}? It will not be part of the result."):
                return
            self.laps.pop(i)
            self.drop_lap_view(i)
            self.say(f"Scan {i + 1} is deleted. {len(self.laps)} scan(s) are kept, and the one under way is scan "
                     f"{len(self.laps) + 1}.")
        elif n > 1 and len(self.series) == n:
            if not self.ask_delete(f"Delete scan {i + 1}? The mesh is built again from the other {n - 1} scan(s), which "
                                   "takes a minute or so. A CAD model made from the old mesh is deleted too."):
                return
            from scandalous.files import scanfile as SF
            self.series_path = (self.series_path or (SF.stem(self.file_path) + ".stl" if self.file_path
                                                     else self.next_base() + ".stl"))        # before the file is forgotten
            self.series.pop(i)
            self.series_level = 0
            self.drop_lap_view(i)
            self.series_picks, self.series_cache, self.series_fits, self._series_pair_spec = [], {}, None, None
            self.forget_mesh(in_file=False)                 # the build writes the file again
            self.banner("Building the model\u2026", "#555")
            self.say(f"Scan {i + 1} is deleted. Building the mesh again from the other {n - 1} scan(s).")
            self.run_merge()
        elif n == 1:
            if not self.ask_delete("Delete this scan? It is the only one, so everything on show is cleared. Files "
                                   "already saved stay."):
                return
            self.clear_all()
        else:
            self.say("These scans cannot be told apart from their thumbnails any more: press RESET to clear them all.")
        self.update_reset()
