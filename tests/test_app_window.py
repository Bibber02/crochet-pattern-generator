"""Milestone 7: the app window, run headless (skipped where PySide6 is not installed)."""
import os
import time

import pytest

from crochetgen.app import jobs

QtWidgets = pytest.importorskip("PySide6.QtWidgets", reason="the app needs PySide6 (pip install .[app])")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def win(qapp, tmp_path):
    from PySide6.QtCore import QSettings

    from crochetgen.app.window import MainWindow

    store = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    w = MainWindow(store)
    yield w
    w.close()


def _wait(qapp, cond, timeout=300):
    end = time.time() + timeout
    while not cond() and time.time() < end:
        qapp.processEvents()
        time.sleep(0.02)
    assert cond(), "the job did not finish in time"


def test_missing_file_is_asked_for(win):
    win.kind_flat.setChecked(True)
    job, problem = win.gather()
    assert job is None and "picture" in problem
    win.kind_3d.setChecked(True)
    win.src_model.setChecked(True)
    job, problem = win.gather()
    assert job is None and "3D model" in problem


def test_gather_3d_settings(win):
    win.kind_3d.setChecked(True)
    win.src_model.setChecked(True)
    win.model.setText("/x/bear.ply")
    win.own_swatch.setChecked(True)
    win.st.setValue(22)
    win.rw.setValue(24)
    (fn, s), problem = win.gather()
    assert problem is None and fn is jobs.run_3d
    assert s.model == "/x/bear.ply" and s.gauge == (22, 24) and s.colors is None
    assert not s.short_rows
    assert s.stuffing is None
    win.stuffing.setCurrentIndex(win.stuffing.findData("regular"))
    assert win.gather()[0][1].stuffing == "regular"
    win.short_rows.setChecked(True)
    assert win.gather()[0][1].short_rows


def test_stitch_size_setting(win):
    win.kind_3d.setChecked(True)
    win.src_model.setChecked(True)
    win.model.setText("/x/bear.ply")
    (_, s), problem = win.gather()
    assert problem is None and s.stitch_size == "medium"  # what most people want, without choosing
    win.stitch_size.setCurrentIndex(1)
    assert win.gather()[0][1].stitch_size == list(jobs.STITCH_SIZES.values())[1] != "medium"
    win.hook.setCurrentIndex(3)  # an own hook decides how big the stitches are
    assert not win.stitch_size.isEnabled()
    win.hook.setCurrentIndex(0)
    assert win.stitch_size.isEnabled()


def test_finished_toy_tab(win, qapp, tmp_path):
    """The finished toy is shown next to the model, and can be pulled apart."""
    trimesh = pytest.importorskip("trimesh")
    import numpy as np

    from crochetgen.finish3d import Finished, Placed

    def ball(r, at):
        m = trimesh.creation.icosphere(subdivisions=2, radius=r)
        return np.asarray(m.vertices, float) + at, np.asarray(m.faces)

    V, F = ball(2.0, [0, 0, 0])
    W, K = ball(1.0, [0, 0, 2.6])
    grey = lambda X: np.full((len(X), 3), 150.0)
    toy = Finished((np.vstack([V, W]), np.vstack([F, K + len(V)])),
                   [Placed(0, "A", "body", V, F, grey(V)),
                    Placed(1, "B", "head", W, K, grey(W), apart=np.array([0, 0, 2.0]))], 5.6, 0.05, 0.1)
    assert win.tabs.indexOf(win.finished_panel) < 0
    win.show_outcome(jobs.Outcome(tmp_path, "Rnd 1", "report", [], None, finished=toy))
    assert win.tabs.currentWidget() is win.finished_panel
    panel = win.finished_panel
    assert "0.5 mm" in panel.info.text() and panel.by_piece.isChecked()  # no colours: the pieces get their own
    before = panel.view.panels[1].V.copy()
    panel.apart.setValue(100)
    moved = panel.view.panels[1].V - before
    assert moved[:, 2].max() == pytest.approx(2.0) and np.abs(moved[:, 2]).min() == pytest.approx(0)
    panel.grab()  # draws without errors
    win.show_outcome(jobs.Outcome(tmp_path, "Rnd 1", "report", [], None))  # the next pattern is flat
    assert win.tabs.indexOf(win.finished_panel) < 0


def test_gather_2d_picture_style_and_smooth_edges(win):
    win.kind_flat.setChecked(True)
    win.picture.setText("/x/card.png")
    win.technique.setCurrentIndex(0)  # graphgan
    assert jobs.STYLES[win.style2d.currentText()] == "auto"  # unless told, the program looks itself
    win.style2d.setCurrentText("Photo or painting")
    win.smooth2d.setChecked(True)
    (fn, s), problem = win.gather()
    assert problem is None and fn is jobs.run_2d
    assert s.style == "photo" and s.smooth_edges
    win.technique.setCurrentIndex(1)  # C2C: smooth edges do not apply
    assert not win.smooth2d.isEnabled()
    (fn, s), _ = win.gather()
    assert not s.smooth_edges


def test_gather_yarn_and_hook(win):
    win.picture.setText("/x/cat.png")
    win.yarn_weight.setCurrentText("DK / 8 ply (3)")
    win.fibre.setCurrentText("Cotton")
    win.hook.setCurrentText("3.5 mm")
    win.ball_g.setValue(50)
    win.ball_m.setValue(125)
    (fn, s), problem = win.gather()
    assert problem is None and fn is jobs.run_2d
    y = s.yarn
    assert (y.weight, y.fibre, y.strands, y.hook_mm, y.ball_g, y.ball_m) == ("dk", "cotton", None, 3.5, 50, 125)
    assert s.gauge is None and s.my_colors is None


def test_my_colours(win, qapp, tmp_path):
    win.picture.setText("/x/cat.png")
    win.use_mine.setChecked(True)
    job, problem = win.gather()
    assert job is None and "Add your yarn colours" in problem
    win.add_color("Cream", "#f5ecd7")
    win.add_color("Navy", "#1f2a55")
    (fn, s), problem = win.gather()
    assert s.my_colors == [("Cream", "#f5ecd7"), ("Navy", "#1f2a55")]
    win._remember()
    from PySide6.QtCore import QSettings

    from crochetgen.app.window import MainWindow

    again = MainWindow(win.settings_store)
    assert again.my_colors() == s.my_colors and again.use_mine.isChecked()
    again.close()


def test_make_runs_in_background_and_saves(win, qapp, tmp_path, monkeypatch):
    real = jobs.run_3d
    monkeypatch.setattr(jobs, "run_3d", lambda s, log=None, watch=None: real(s, tmp_path / "job", log, jobs=1,
                                                                             watch=watch))
    win.kind_3d.setChecked(True)
    win.src_shape.setChecked(True)
    win.effort.setCurrentIndex(0)  # fast
    win.height3d.setValue(6)
    win.make()
    assert not win.make_btn.isEnabled()  # the window returned at once; the work is on a thread
    assert win.tabs.tabText(0) == "Watch it work"  # the live view, while it works
    _wait(qapp, lambda: win.make_btn.isEnabled())
    assert win.outcome is not None
    assert win.tabs.indexOf(win.live_panel) < 0 and win.tabs.tabText(0) == "Pattern"
    assert win.pattern_view.toPlainText().strip()
    assert win.pdf_btn.isEnabled() and win.save_btn.isEnabled()
    dest = win.save(str(tmp_path / "saved"))
    assert (dest / "pattern.pdf").exists()
    again = win.save(str(tmp_path / "saved"))
    assert again != dest and again.exists()  # never overwrites an earlier save


def test_failure_shows_a_message(win, qapp, monkeypatch):
    shown = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a: shown.append(a[2]))

    def boom(s, log=None, watch=None):
        raise ValueError("this model has holes")

    monkeypatch.setattr(jobs, "run_3d", boom)
    win.kind_3d.setChecked(True)
    win.src_shape.setChecked(True)
    win.make()
    _wait(qapp, lambda: win.make_btn.isEnabled(), 30)
    assert shown == ["this model has holes"]


def test_settings_are_remembered(qapp, tmp_path):
    from PySide6.QtCore import QSettings

    from crochetgen.app.window import MainWindow

    store = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    a = MainWindow(store)
    a.terms.setCurrentIndex(1)
    a.width2d.setValue(80)
    a._remember()
    b = MainWindow(store)
    assert b.terms.currentIndex() == 1 and b.width2d.value() == 80


def test_large_repair_shows_a_message(win, qapp, monkeypatch, tmp_path):
    from crochetgen.repair3d import GUESS_ALERT

    shown = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a: shown.append(a[2]))
    note = f"large parts of the model were missing and were guessed (about 30% of the surface), so {GUESS_ALERT}"

    def fake(s, log=None, watch=None):
        return jobs.Outcome(tmp_path, "Rnd 1: 6 sc in a magic ring", "report", warnings=["a small note", note])

    monkeypatch.setattr(jobs, "run_3d", fake)
    win.kind_3d.setChecked(True)
    win.src_shape.setChecked(True)
    win.make()
    _wait(qapp, lambda: win.make_btn.isEnabled(), 30)
    assert len(shown) == 1 and shown[0].startswith("Large parts") and "small note" not in shown[0]
    assert "guessed" in win.status.text()


def test_stop_keeps_the_closest_so_far(win, qapp, tmp_path, monkeypatch):
    """The live tab shows the closest shape so far; Stop ends the search early and still gives
    a full pattern, marked as stopped early."""
    real = jobs.run_3d
    monkeypatch.setattr(jobs, "run_3d", lambda s, log=None, watch=None: real(s, tmp_path / "job", log, jobs=1,
                                                                             watch=watch))
    win.kind_3d.setChecked(True)
    win.src_shape.setChecked(True)
    win.effort.setCurrentIndex(1)
    win.height3d.setValue(8)
    win.make()
    _wait(qapp, lambda: win.live_panel.view.shape is not None or win.make_btn.isEnabled(), 120)
    assert win.live_panel.view.shape is not None  # a shape was shown while it worked
    win.live_panel.grab()  # draws without errors
    win.live_panel.stop_btn.click()
    assert not win.live_panel.stop_btn.isEnabled()
    _wait(qapp, lambda: win.make_btn.isEnabled(), 120)
    assert win.outcome.stopped_early
    assert win.report_view.toPlainText().startswith("Stopped early")
    assert win.pattern_view.toPlainText().strip()
    assert "Stopped early" in win.status.text()


def test_model_is_checked_before_the_pattern(win, qapp, tmp_path, monkeypatch):
    """A model file is first rebuilt for crochet and shown in its pieces; the pattern is made
    once the person approves, and the live view then shows which piece is being made."""
    from tests.test_prepare import _animal

    real = jobs.run_3d
    snaps = []
    monkeypatch.setattr(jobs, "run_3d", lambda s, log=None, watch=None, prepared=None: real(
        s, tmp_path / "job", log, jobs=1, watch=watch, prepared=prepared))
    win.kind_3d.setChecked(True)
    win.src_model.setChecked(True)
    win.model.setText(_animal(tmp_path / "animal.stl"))
    win.effort.setCurrentIndex(0)
    win.height3d.setValue(10)
    win.prepare3d.setCurrentIndex(0)  # smooth tiny details
    win.make()
    _wait(qapp, lambda: win.tabs.indexOf(win.check_panel) >= 0, 120)
    assert win.tabs.tabText(0) == "Check the model" and win.make_btn.isEnabled()
    assert "5 pieces" in win.check_panel.info.text() or "6 pieces" in win.check_panel.info.text()
    assert "4 legs" in win.check_panel.info.text()
    win.check_panel.grab()
    orig = win.live_panel.show_snapshot
    monkeypatch.setattr(win.live_panel, "show_snapshot", lambda s: (snaps.append(s), orig(s)))
    win.check_panel.ok_btn.click()
    assert win.tabs.indexOf(win.check_panel) < 0 and win.tabs.tabText(0) == "Watch it work"
    _wait(qapp, lambda: win.make_btn.isEnabled(), 600)
    assert win.outcome is not None and "piece" in win.outcome.report.lower()
    assert any(s.parts and s.current for s in snaps)  # it showed the pieces, and which one it made
    assert any(s.piece.startswith("Piece ") for s in snaps)


def test_going_back_from_the_check(win, qapp, tmp_path):
    from tests.test_prepare import _animal

    win.kind_3d.setChecked(True)
    win.src_model.setChecked(True)
    win.model.setText(_animal(tmp_path / "animal.stl"))
    win.make()
    _wait(qapp, lambda: win.tabs.indexOf(win.check_panel) >= 0, 120)
    win.check_panel.back_btn.click()
    assert win.tabs.indexOf(win.check_panel) < 0 and win.outcome is None
    assert "again" in win.status.text()


def test_paint_tab_updates_the_pattern(qapp, tmp_path):
    from pathlib import Path

    EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
    from PySide6.QtCore import QPointF, QSettings, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtCore import QEvent

    from crochetgen.app.paintview import MARGIN_L, MARGIN_T
    from crochetgen.app.window import MainWindow

    win = MainWindow(QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
    win.picture.setText(str(EXAMPLES / "scene.png"))
    out = jobs.run_2d(jobs.Settings2D(picture=str(EXAMPLES / "scene.png"), width_cm=20, colors=4), tmp_path / "o")
    win.show_outcome(out)
    i = win.tabs.indexOf(win.paint_panel)
    assert i == 1 and win.tabs.tabText(i) == "Paint the chart"
    panel = win.paint_panel
    k = panel.add_color((200, 30, 30), "Cherry red")
    assert panel.canvas.color == k
    canvas = panel.canvas
    canvas.set_cell(10)

    def mouse(kind, r, c, button=Qt.MouseButton.LeftButton):
        pos = QPointF(MARGIN_L + (c + 0.5) * canvas.cell, MARGIN_T + (r + 0.5) * canvas.cell * canvas.aspect)
        ev = QMouseEvent(kind, pos, pos, button, button if kind != QEvent.Type.MouseButtonRelease else Qt.MouseButton.NoButton,
                         Qt.KeyboardModifier.NoModifier)
        {QEvent.Type.MouseButtonPress: canvas.mousePressEvent, QEvent.Type.MouseMove: canvas.mouseMoveEvent,
         QEvent.Type.MouseButtonRelease: canvas.mouseReleaseEvent}[kind](ev)

    mouse(QEvent.Type.MouseButtonPress, 2, 1)
    mouse(QEvent.Type.MouseMove, 2, 8)  # a drag: every square between is painted
    mouse(QEvent.Type.MouseButtonRelease, 2, 8)
    assert (panel.painter.grid[2, 1:9] == k).all()
    assert "Cherry red" in win.pattern_view.toPlainText()
    assert win._paint_stale
    mouse(QEvent.Type.MouseButtonPress, 10, 10, Qt.MouseButton.RightButton)  # pick a colour
    assert panel.canvas.color == int(panel.painter.grid[10, 10])
    canvas.grab()  # draws without errors
    panel.undo()
    assert "Cherry red" not in win.pattern_view.toPlainText().split("Row 1")[1]
    panel.redo()
    win.tabs.setCurrentWidget(win.scroll)  # the pictures are made again when looked at
    assert not win._paint_stale
    dest = win.save(str(tmp_path / "saved"))
    assert "Cherry red" in (dest / "pattern.txt").read_text(encoding="utf-8")
    win.close()


def test_welcome_page_until_there_is_a_result(win, tmp_path):
    assert win.results_stack.currentWidget() is win.empty_state and not win.results_head.isVisible()
    win.show_outcome(jobs.Outcome(tmp_path, "Rnd 1", "report", [], None))
    assert win.results_stack.currentWidget() is win.tabs
    assert win.results_title.text().startswith("Your pattern")


def test_folded_steps_say_what_is_chosen(win):
    assert not win.yarn_section.is_open() and "Recommended" in win.yarn_section.summary.text()
    win.hook.setCurrentText("3.5 mm")
    assert "3.5 mm hook" in win.yarn_section.summary.text()
    win.use_mine.setChecked(True)
    win.add_color("Cream", "#f5ecd7")
    assert "1 colour" in win.colors_section.summary.text()
    win.hand.setCurrentIndex(1)
    assert "left-handed" in win.terms_section.summary.text()
    win.yarn_section.header.click()
    assert win.yarn_section.is_open()


def test_only_the_rows_that_apply_are_shown(win):
    win.show()
    win.kind_3d.setChecked(True)
    assert win.piece_section.title.text() == "Your model"
    win.src_shape.setChecked(True)
    assert win.shape.isVisible() and not win.model_row.isVisible() and not win.prepare3d.isVisible()
    win.src_model.setChecked(True)
    assert win.model_row.isVisible() and not win.shape.isVisible()
    win.kind_flat.setChecked(True)
    win.technique.setCurrentIndex(1)  # C2C: no smooth edges
    assert not win.smooth2d.isVisible()
    win.technique.setCurrentIndex(0)
    assert win.smooth2d.isVisible()


@pytest.mark.parametrize("dark", [False, True])
def test_light_and_dark_look(win, qapp, dark):
    from crochetgen.app import theme

    t = theme.apply(qapp, dark=dark)
    assert t.dark is dark and qapp.styleSheet()
    win.grab()  # draws without errors
    theme.apply(qapp, dark=False)


def test_painting_keeps_the_chart_in_place_and_overlays_the_picture(qapp, tmp_path):
    """Clicking a square must not scroll the chart or move the focus away."""
    from pathlib import Path

    from PySide6.QtCore import QPoint, QSettings, Qt
    from PySide6.QtTest import QTest

    from crochetgen.app.window import MainWindow

    scene = Path(__file__).resolve().parents[1] / "examples" / "scene.png"
    store = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    win = MainWindow(store)
    win.resize(1200, 800)
    win.show()
    win.picture.setText(str(scene))
    win.show_outcome(jobs.run_2d(jobs.Settings2D(picture=str(scene), width_cm=40, colors=4), tmp_path / "o"))
    win.tabs.setCurrentWidget(win.paint_panel)
    panel = win.paint_panel
    qapp.processEvents()
    panel.canvas.set_cell(30)
    qapp.processEvents()
    QTest.mouseClick(panel.yarn_buttons[1], Qt.MouseButton.LeftButton)
    bar = panel.scroll.verticalScrollBar()
    bar.setValue(bar.maximum() // 2)
    buttons = list(panel.yarn_buttons)
    for x in (200, 260, 320):
        start = bar.value()
        QTest.mouseClick(panel.canvas, Qt.MouseButton.LeftButton,
                         pos=panel.canvas.mapFrom(panel.scroll.viewport(), QPoint(x, 200)))
        qapp.processEvents()
        assert bar.value() == start
    assert panel.painter.changed() > 0
    assert panel.yarn_buttons == buttons  # changed in place, not made again
    assert qapp.focusWidget() is not panel.scroll

    assert panel.show_picture.isEnabled() and not panel.picture_strength.isEnabled()
    panel.show_picture.setChecked(True)
    panel.picture_strength.setValue(70)
    assert panel.canvas.show_picture and panel.canvas.picture_opacity == 0.7
    panel.canvas.grab()
    again = MainWindow(store)  # remembered
    assert again.paint_panel.show_picture.isChecked() and again.paint_panel.picture_strength.value() == 70
    again.close()
    win.close()
