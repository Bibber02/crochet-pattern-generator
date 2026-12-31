"""The graphics chip draws the same picture as the processor (skipped where there is none)."""
import numpy as np
import pytest

from crochetgen.chart2d import Gauge
from crochetgen.render3d import view_matrix
from crochetgen.rounds import pattern_from_counts
from crochetgen.simulate import simulate
from crochetgen.stitchview import Canvas

QtWidgets = pytest.importorskip("PySide6.QtWidgets")


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(scope="module")
def ball():
    return simulate(pattern_from_counts([6, 12, 18, 24, 24, 18, 12, 6]), Gauge(20, 22))


def _pixels(img):
    from PySide6.QtGui import QImage

    img = img.convertToFormat(QImage.Format.Format_RGBA8888_Premultiplied)
    return np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.bytesPerLine())[:, :4 * img.width()] \
        .reshape(img.height(), img.width(), 4).astype(float)


def test_same_picture_as_the_processor(app, ball):
    from crochetgen.app.gpuview import gpu

    chip = gpu()
    if chip is None:
        pytest.skip("no graphics chip here")
    X, s = ball.positions - ball.positions.mean(axis=0), ball.stitches()
    R = np.linalg.norm(X, axis=1).max()
    rgb = np.random.default_rng(1).integers(80, 255, (len(X), 3)).astype(float)
    turn = view_matrix(35, 20)
    for shape, draw, part in ((chip.crochet(s, X, rgb), lambda c: c.crochet(s, X, rgb), None),
                              (chip.crochet(s, X, rgb), lambda c: c.crochet(s, X, rgb, 0, 60), 60),
                              (chip.mesh(X, ball.triangles, (190, 190, 195)),
                               lambda c: c.mesh(X, ball.triangles, (190, 190, 195)), None)):
        canvas = Canvas(300, 260, turn, np.zeros(3), 110 / R)
        draw(canvas)
        a, b = _pixels(chip.draw([(shape, part)], 300, 260, turn, 110 / R, R)), canvas.rgba.astype(float)
        assert np.mean((a[..., 3] > 127) != (b[..., 3] > 127)) < 0.01  # the same outline
        both = (a[..., 3] == 255) & (b[..., 3] == 255)
        assert np.abs(a - b)[both].mean() < 8  # and colours; the edges of strands are smoother


def test_the_processor_takes_over(app, ball, monkeypatch):
    from crochetgen.app import gpuview
    from crochetgen.app.liveview import Crochet, ShapeView

    class Broken:
        def crochet(self, *a):
            raise RuntimeError("driver restarted")

    monkeypatch.setattr(gpuview, "_gpu", Broken())
    monkeypatch.setattr(gpuview, "_tried", True)
    view = ShapeView()
    view.resize(400, 300)
    view.set_panel(1, [Crochet(ball.positions, ball.stitches(), (200, 100, 50))], "")
    view.grab()
    assert view.panels[1].canvas.rgba[..., 3].any() and gpuview.gpu() is None
