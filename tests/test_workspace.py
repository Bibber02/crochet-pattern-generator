"""Desktop workspace regressions. Use independent settings, never the installed app's store."""

import os
from pathlib import Path

import numpy as np
import pytest

from crochetgen.app import jobs

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def window(app, tmp_path):
    from PySide6.QtCore import QSettings, QThreadPool

    from crochetgen.app.window import MainWindow

    win = MainWindow(QSettings(str(tmp_path / "workspace.ini"), QSettings.Format.IniFormat))
    win.resize(920, 610)
    win.show()
    app.processEvents()
    yield win
    QThreadPool.globalInstance().waitForDone()
    app.processEvents()
    win.close()


def test_sample_and_resizable_preview(window, app):
    from PySide6.QtCore import QPointF, QThreadPool

    assert not window.make_btn.isEnabled()
    window.source.start.example.click()
    assert QThreadPool.globalInstance().waitForDone(10000)
    app.processEvents()
    view = window.source.gallery.view
    assert not view.pix.isNull() and view.isVisible()
    assert window.make_btn.isEnabled()
    assert Path(window.gather()[0][1].picture).exists()
    zoom = view.zoom
    window.resize(1250, 840)
    app.processEvents()
    assert view.zoom > zoom
    view.scale_by(2, QPointF(20, 10))
    assert view.offset == QPointF(-20, -10)
    zoom = view.zoom
    window.toggle_panel.click()
    app.processEvents()
    assert not window.inspector.isVisible() and view.zoom == zoom
    view.fit()
    assert view.offset.isNull() and view.fitting


def test_technique_and_source_hide_irrelevant_fields(window):
    window.picture.setText("test.png")
    window.smooth2d.setChecked(True)
    window.use_mine.setChecked(True)
    window.technique.setCurrentIndex(window.technique.findData("filet"))
    assert not window.palette_section.isVisible()
    assert not window.smooth2d.isVisible() and not window.colors2d.isVisible()
    (_, s), _ = window.gather()
    assert s.technique == "filet" and not s.smooth_edges and s.my_colors is None
    window.kind_3d.click()
    window.src_shape.click()
    assert not window.short_rows.isVisible() and not window.prepare3d.isVisible()
    assert window.gather()[0][1].my_colors is None
    window.kind_flat.click()
    window.technique.setCurrentIndex(0)
    assert window.smooth2d.isChecked() and window.smooth2d.isEnabled()
    assert "Add your yarn colours" in window.gather()[1]


def test_shape_dimensions_reach_preview_and_job(window):
    window.kind_3d.click()
    window.source.start.example.click()
    window.width3d.setValue(6)
    window.height3d.setValue(9)
    for i in range(window.shape.count()):
        window.shape.setCurrentIndex(i)
        (_, settings), _ = window.gather()
        assert settings.height_cm == 9
        assert settings.width_cm == (None if settings.shape == "sphere" else 6)
        assert window.width3d.isVisible() == (settings.shape != "sphere")
        vertices, faces = window.source.model.shape
        assert np.ptp(vertices[:, 2]) == pytest.approx(9)
        assert np.ptp(vertices[:, 0]) == pytest.approx(settings.width_cm or 9, rel=0.04)
        a, b, c = vertices[faces].transpose(1, 0, 2)
        assert np.linalg.norm(np.cross(b - a, c - a), axis=1).min() > 1e-8
    window.source.model.grab()


def test_drop_switches_mode_and_ignores_late_preview(window, tmp_path, app):
    from PySide6.QtCore import QMimeData, QPointF, Qt, QThreadPool, QUrl
    from PySide6.QtGui import QDropEvent

    window.source.start.example.click()
    model = tmp_path / "test.OBJ"
    model.write_text("v 0 0 0\nv 1 0 0\nv 0 0 1\nf 1 2 3\n")
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(model))])
    drop = QDropEvent(QPointF(), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton,
                      Qt.KeyboardModifier.NoModifier)
    window.dropEvent(drop)
    assert drop.isAccepted()
    assert window.kind_3d.isChecked() and window.src_model.isChecked()
    assert Path(window.gather()[0][1].model) == model
    assert QThreadPool.globalInstance().waitForDone(30000)
    app.processEvents()
    assert window.source.currentWidget() is window.source.model
    assert window.source.model.shape is not None


def test_saved_result_keeps_its_name_and_reader_wraps(window, tmp_path):
    window.picture.setText("earlier.png")
    window.kind_3d.click()
    window.src_shape.click()
    window.shape.setCurrentIndex(window.shape.findData("egg"))
    folder = tmp_path / "files"
    folder.mkdir()
    (folder / "pattern.txt").write_text("Rnd 1")
    window.show_outcome(jobs.Outcome(folder, "Rnd 1\nRnd 2", "Report"))
    window.pattern.find.setText("Rnd 2")
    for _ in range(2):
        window.pattern.find.returnPressed.emit()
        assert window.pattern_view.textCursor().selectedText() == "Rnd 2"
    window.kind_flat.click()
    assert window.notice.isVisible()
    assert window.save(str(tmp_path)).name == "Egg pattern"
    window.kind_3d.click()
    assert not window.notice.isVisible()
    window.width3d.stepUp()
    assert window.notice.isVisible()


def test_gallery_changes_pictures_without_reusing_zoom(window, tmp_path):
    from crochetgen.app.preview import sample

    first, second = tmp_path / "preview.png", tmp_path / "profile.png"
    sample().save(str(first))
    sample().scaled(100, 80).save(str(second))
    window.show_outcome(jobs.Outcome(tmp_path, "Round", "Report", [first, second]))
    gallery = window.gallery
    assert gallery.isVisible() and gallery.picker.isVisible()
    gallery.view.scale_by(2)
    gallery.picker.setCurrentIndex(1)
    assert gallery.view.fitting and gallery.view.pix.width() == 100
    window.show_outcome(jobs.Outcome(tmp_path, "Row", "Report"))
    assert not gallery.isVisible() and window.pattern.isVisible()


def _make_chart(win, app, tmp_path):
    win.picture.setText(str(Path(__file__).resolve().parents[1] / "examples" / "scene.png"))
    win.width2d.setValue(25)
    win.colors2d.setValue(5)
    job, settings = win.gather()[0]
    win.show_outcome(job(settings, tmp_path / "chart"))
    app.processEvents()
    panel = win.paint_panel
    assert win.tabs.currentWidget() is panel and panel.isVisible()
    return panel


def _stitch(canvas, r, c):
    from PySide6.QtCore import QPoint

    from crochetgen.app.paintview import MARGIN_L, MARGIN_T

    return QPoint(round(MARGIN_L + (c + .5) * canvas.cell),
                  round(MARGIN_T + (r + .5) * canvas.cell * canvas.aspect))


def test_return_to_painted_chart_after_making_toy(window, app, tmp_path, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    panel = _make_chart(window, app, tmp_path)
    before = (window.outcome.folder / "chart.png").read_bytes()
    canvas = panel.canvas
    canvas.set_cell(25)
    red = panel.add_color((215, 27, 32), "Cherry red")
    left = Qt.MouseButton.LeftButton
    QTest.mousePress(canvas, left, pos=_stitch(canvas, 2, 1))
    QTest.mouseMove(canvas, _stitch(canvas, 2, 8))
    QTest.mouseRelease(canvas, left, pos=_stitch(canvas, 2, 8))
    assert (panel.painter.grid[2, 1:9] == red).all()
    assert "Cherry red" in window.pattern_view.toPlainText()
    assert "Cherry red" in window.report_view.toPlainText()
    QTest.mouseClick(canvas, Qt.MouseButton.RightButton, pos=_stitch(canvas, 0, 0))
    assert canvas.color == panel.painter.grid[0, 0]
    panel.show_picture.click()
    bar = panel.scroll.verticalScrollBar()
    bar.setValue(bar.maximum() // 2)
    pos = bar.value()
    chart = window.outcome

    toy = tmp_path / "toy"
    toy.mkdir()
    (toy / "pattern.txt").write_text("Rnd 1")
    monkeypatch.setattr(jobs, "run_3d", lambda s, **kw: jobs.Outcome(toy, "Rnd 1", "Toy"))
    window.kind_3d.click()
    window.src_shape.click()
    window.make_btn.click()
    assert window.thread.wait(10000)
    app.processEvents()
    assert window.pattern_view.toPlainText() == "Rnd 1"
    assert (window.save(str(tmp_path)) / "pattern.txt").read_text() == "Rnd 1"
    assert window._paint_stale

    window.kind_flat.click()
    app.processEvents()
    assert window.tabs.currentWidget() is panel and panel.isEnabled()
    assert window.outcome is chart and panel.canvas.show_picture
    assert canvas.cell == 25 and bar.value() == pos
    panel.undo_btn.click()
    assert panel.painter.changed() == 0
    panel.redo_btn.click()
    assert panel.painter.changed() == 8
    assert bar.value() == pos
    dest = window.save(str(tmp_path))
    assert dest.name == "scene pattern"
    assert (dest / "chart.png").read_bytes() != before
    assert "Cherry red" in (dest / "pattern.txt").read_text(encoding="utf-8")
    assert not window._paint_stale
    panel.undo_btn.click()
    window.tabs.setCurrentWidget(window.gallery)
    assert not window._paint_stale
    assert "Cherry red" not in (window.outcome.folder / "pattern.txt").read_text(encoding="utf-8")
    window.kind_3d.click()
    assert window.outcome.folder == toy and window.tabs.currentWidget() is window.pattern


def test_overlay_on_painted_cell_and_settings(window, app, tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from crochetgen.app.window import MainWindow

    panel = _make_chart(window, app, tmp_path)
    canvas = panel.canvas
    canvas.set_cell(24)
    panel.add_color((240, 10, 20), "Red")
    coord = _stitch(canvas, 1, 1)
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=coord)
    assert not panel.picture_strength.isEnabled()

    def pixel():
        return canvas.grab().toImage().pixelColor(coord).getRgb()[:3]

    painted = pixel()
    assert painted == (240, 10, 20)
    QTest.keyClick(canvas, Qt.Key.Key_O)
    assert panel.picture_strength.isEnabled()
    panel.picture_strength.setValue(100)
    original = pixel()
    assert original == canvas.picture.pixelColor(0, 0).getRgb()[:3] != painted
    panel.picture_strength.setValue(70)
    assert np.allclose(pixel(), np.array(painted) * .3 + np.array(original) * .7, atol=2)
    assert panel.painter.changed() == 1
    window.picture.setText("a-different-picture.png")
    window.tabs.setCurrentWidget(panel)
    panel.picture_strength.setValue(100)
    assert pixel() == original
    panel.picture_strength.setValue(70)
    again = MainWindow(window.settings_store)
    assert again.paint_panel.show_picture.isChecked()
    assert again.paint_panel.picture_strength.value() == 70
    again.close()


def test_fill_zoom_and_cancel_replacement(window, app, tmp_path, monkeypatch):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    panel = _make_chart(window, app, tmp_path)
    canvas = panel.canvas
    panel.tool_buttons["fill"].click()
    panel.add_color((215, 27, 32), "Cherry red")
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=_stitch(canvas, 1, 1))
    assert panel.painter.changed() > 1
    assert not panel.brush.isEnabled()
    canvas.set_cell(32)
    app.processEvents()
    viewport = panel.scroll.viewport()
    pos = QPoint(200, 146)
    point = canvas.mapFrom(viewport, pos)
    at = canvas.cell_at(point)
    canvas.zoom_requested.emit(1.25, point)
    assert canvas.cell == 40 and canvas.cell_at(canvas.mapFrom(viewport, pos)) == at
    window.tabs.setCurrentWidget(window.gallery)
    assert not window._paint_stale
    questions = []

    def decline(*args):
        questions.append(args[2])
        return QtWidgets.QMessageBox.StandardButton.No

    monkeypatch.setattr(QtWidgets.QMessageBox, "question", decline)
    window.make_btn.click()
    assert questions and window.thread is None
    assert "Cherry red" in window.pattern_view.toPlainText()


def test_switch_to_2d_from_running_3d_and_pending_review(window, app, tmp_path, monkeypatch):
    # Switch before dispatching the queued completion, even if the worker finishes immediately.
    monkeypatch.setattr(jobs, "prepare_3d", lambda s, **kw: object())
    monkeypatch.setattr(window.check_panel, "show_prepared", lambda prepared: None)
    monkeypatch.setattr(jobs, "run_3d", lambda s, **kw: jobs.Outcome(tmp_path, "Rnd 1", "Toy"))
    window.kind_3d.click()
    window.model.setText(str(tmp_path / "model.obj"))
    assert window.prepare3d.currentData() != "off"
    window.make_btn.click()
    window.kind_flat.click()
    assert window.thread.wait(10000)
    app.processEvents()
    assert window.kind_flat.isChecked() and window.source.start.isVisible()
    assert window.fields.isEnabled() and window.open_btn.isEnabled()
    window.source.start.example.click()
    assert window.make_btn.isEnabled()
    window.kind_3d.click()
    assert window.tabs.currentWidget() is window.check_panel
    window.kind_flat.click()
    assert window.fields.isEnabled() and window.actions.isVisible()
    window.kind_3d.click()
    window.check_panel.ok_btn.click()
    window.kind_flat.click()
    assert window.thread.wait(10000)
    app.processEvents()
    assert window.kind_flat.isChecked() and window.tabs.currentWidget() is window.source
    assert window.outcome is None and window.make_btn.isEnabled()
    window.kind_3d.click()
    assert window.pattern_view.toPlainText() == "Rnd 1" and window.fields.isEnabled()
    window.kind_flat.click()
    assert window.source.gallery.isVisible() or window.source.message.isVisible()
    # The last 3D result must not intercept a new chart or be replaced by it.
    real = jobs.run_2d
    monkeypatch.setattr(jobs, "run_2d", lambda s, **kw: real(s, tmp_path / "flat", **kw))
    window.width2d.setValue(15)
    window.make_btn.click()
    window.kind_3d.click()
    assert window.thread.wait(30000)
    app.processEvents()
    assert window.pattern_view.toPlainText() == "Rnd 1"
    window.kind_flat.click()
    assert window.paint_panel.isVisible() and window.paint_panel.isEnabled()
    assert window.outcome.folder == tmp_path / "flat"


def test_chart_progress_reuses_stitch_grid_and_stops_at_completion(window, app, tmp_path, monkeypatch):
    from crochetgen.make2d import Stage2D

    seen = []
    draws = []
    run = jobs.run_2d
    draw = window.live_chart.set_chart

    def observe(settings, log, on_progress):
        def update(stage, chart):
            seen.append(stage)
            on_progress(stage, chart)
        return run(settings, tmp_path / "job", log, on_progress=update)

    def render(chart, square):
        draw(chart, square)
        draws.append((chart, window.live_chart.pix.size(), window.job_strip.detail.text()))

    monkeypatch.setattr(jobs, "run_2d", observe)
    monkeypatch.setattr(window.live_chart, "set_chart", render)
    window.picture.setText(str(Path(__file__).resolve().parents[1] / "examples" / "scene.png"))
    window.width2d.setValue(18)
    window.make_btn.click()
    assert window.job_strip.isVisible() and window.job_strip.timer.isActive()
    assert window.thread.wait(30000)
    app.processEvents()
    assert seen == list(Stage2D)
    assert len(draws) == 1
    chart, size, text = draws[0]
    assert chart is window.outcome.result.chart and text == "Step 4 of 6"
    assert (size.width(), size.height()) == (chart.cols, chart.rows)
    assert window.flat.indexOf(window.live_chart) < 0 and window.live_chart.pix.isNull()
    assert not window.job_strip.isVisible() and not window.job_strip.timer.isActive()
    assert window.paint_panel.isVisible()


def test_background_progress_draws_only_latest_shape_on_return(window, app, tmp_path, monkeypatch):
    from crochetgen.live import Snapshot

    draws = []
    monkeypatch.setattr(window.live_panel, "show_snapshot", lambda snap: draws.append(snap.sims))
    monkeypatch.setattr(jobs, "run_3d", lambda s, **kw: jobs.Outcome(tmp_path, "Rnd 1", "Report"))
    window.kind_3d.click()
    window.src_shape.click()
    window.make_btn.click()
    window.kind_flat.click()
    assert window.thread.wait(10000)
    # Simulate successive updates before dispatching the queued completion.
    for n in (5, 6, 7):
        window.show_live(Snapshot(sims=n, expected=10, version=n))
    assert window.job_strip.jump.isVisible() and "7 of up to 10" in window.job_strip.detail.text()
    assert window.progress.maximum() == 0 and not draws  # a moving line
    window.job_strip.jump.click()
    assert window.tabs.currentWidget() is window.live_panel
    assert draws == [7] and not window.job_strip.jump.isVisible()
    app.processEvents()
    assert not window.job_strip.timer.isActive() and window.progress.value() == 0
    window.show_live(Snapshot(sims=9, expected=10))
    assert draws == [7]
