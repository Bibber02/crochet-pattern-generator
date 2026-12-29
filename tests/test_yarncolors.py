"""The yarn swatches and the dialog that adds a yarn colour."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_dialog_keeps_wheel_code_and_name_together(app):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    from crochetgen.app.yarncolors import SHADES, YarnDialog

    d = YarnDialog("New yarn", (198, 47, 56))
    d.show()
    assert d.yarn_name() == "Red" and d.code.text() == "#c62f38"
    navy = next(b for b, (name, _) in zip(d.shades, SHADES) if name == "Navy")
    navy.click()
    assert d.yarn_name() == "Navy" and d.rgb() == (0x1E, 0x2C, 0x50) and navy.isChecked()
    assert sum(b.isChecked() for b in d.shades) == 1
    d.code.clear()
    QTest.keyClicks(d.code, "2f9e44")
    assert d.rgb() == (0x2F, 0x9E, 0x44) and "green" in d.yarn_name().lower()  # the name follows the colour
    d.name.selectAll()
    QTest.keyClicks(d.name, "Meadow; no. 5|")
    assert d.yarn_name() == "Meadow  no. 5"  # without the signs that separate yarns in the settings
    middle = d.field.SIDE // 2
    QTest.mouseClick(d.field, Qt.MouseButton.LeftButton, pos=QPoint(d.field.SIDE - 10, middle))  # the ring: red
    assert d.field.h == pytest.approx(0, abs=0.01) and d.name.text().startswith("Meadow")
    assert d.code.text() == d.field.colour().name()
    d.code.clear()
    QTest.keyClicks(d.code, "12")
    assert not d.ok.isEnabled()
    d.grab()
    d.close()


def test_both_colour_lists_use_the_dialog(app, tmp_path, monkeypatch):
    from pathlib import Path

    from PySide6.QtCore import QSettings

    from crochetgen.app import jobs, paintview, window

    win = window.MainWindow(QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
    win.resize(900, 620)
    win.show()
    for module in (window, paintview):
        monkeypatch.setattr(module, "ask_yarn", lambda *a, **k: ("Plum", (71, 42, 75)))
    win._pick_color()
    assert win.my_colors() == [("Plum", "#472a4b")]
    scene = Path(__file__).resolve().parents[1] / "examples" / "scene.png"
    win.picture.setText(str(scene))
    win.show_outcome(jobs.run_2d(jobs.Settings2D(picture=str(scene), width_cm=20, colors=4), tmp_path / "o"))
    panel = win.paint_panel
    assert sum(b.share for b in panel.yarn_buttons) == pytest.approx(1)
    for _ in range(14):  # more than fit: the newest is scrolled into view
        panel.add_btn.click()
    for _ in range(5):  # laying out the row takes a few turns
        app.processEvents()
    newest = panel.yarn_buttons[-1]
    assert newest.isChecked() and panel.yarn_name.text() == "Plum" and panel.yarn_use.text() == "Not used yet"
    assert newest.visibleRegion().boundingRect().width() == newest.width() == newest.sizeHint().width()
    monkeypatch.setattr(paintview, "ask_yarn", lambda *a, **k: None)
    before = len(panel.yarn_buttons)
    panel.add_btn.click()  # cancelled
    assert len(panel.yarn_buttons) == before
    win.close()


def test_letters_can_be_read_on_every_shade(app):
    from PySide6.QtGui import QColor

    from crochetgen.app.yarncolors import SHADES, ink_on

    def light(c):
        v = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in (c.redF(), c.greenF(), c.blueF())]
        return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]

    for _, code in SHADES:
        a, b = sorted((light(QColor(code)), light(ink_on(QColor(code)))))
        assert (b + 0.05) / (a + 0.05) > 4
