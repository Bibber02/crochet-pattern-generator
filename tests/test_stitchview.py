"""Pieces drawn as crochet: every stitch has its patch, and they can be made one after another."""
from dataclasses import replace

import numpy as np
import pytest

from crochetgen.chart2d import Gauge
from crochetgen.pattern import Pattern, ShortRows
from crochetgen.render3d import view_matrix
from crochetgen.rounds import pattern_from_counts
from crochetgen.simulate import simulate
from crochetgen.stitchview import Canvas

GAUGE = Gauge(20, 22)


def _short() -> Pattern:
    p = pattern_from_counts([6, 12, 18, 18, 18, 18])
    p.rows[3] = replace(p.rows[3], short=ShortRows(12, 6))
    return p


def _oval() -> Pattern:
    from tests.test_oval import _round, oval_start

    return Pattern([oval_start(5), _round(12, 18), _round(18, 18), _round(18, 12), _round(12, 6)])


@pytest.mark.parametrize("pattern, closed", [(pattern_from_counts([6, 12, 18, 18, 12, 6]), True), (_short(), False),
                                             (_oval(), True)])
def test_every_stitch_has_a_patch_and_they_leave_no_holes(pattern, closed):
    sim = simulate(pattern, GAUGE, closed=closed)
    s = sim.stitches()
    worked = {st.id for st in sim.graph.stitches} - set(sim.graph.chain)
    assert set(s.stitch.tolist()) == worked
    assert len(s) == len(worked) + (len(sim.rounds[-1]) if closed else 0)  # and the end drawn together
    assert (np.diff(s.round) >= 0).all() and s.rounds == len(pattern.rows)  # round by round
    if closed:  # the outline is as full as that of the simulated surface
        X = sim.positions
        c = X.mean(axis=0)
        for turn, tip in ((0, 0), (70, 40), (200, -60)):
            a, b = (Canvas(160, 160, view_matrix(turn, tip), c, 70 / np.linalg.norm(X - c, axis=1).max()) for _ in "ab")
            a.mesh(X, sim.triangles, (200, 200, 200))
            b.crochet(s, X, (200, 200, 200))
            assert np.mean((a.rgba[..., 3] > 0) != (b.rgba[..., 3] > 0)) < 0.02


def test_adding_stitches_gives_the_same_picture_as_drawing_them_at_once():
    sim = simulate(pattern_from_counts([6, 12, 18, 18, 12, 6]), GAUGE)
    s, X = sim.stitches(), sim.positions
    rgb = np.random.default_rng(0).integers(60, 255, (len(X), 3))
    once, grown = (Canvas(200, 200, view_matrix(30, 20), X.mean(axis=0), 25.0) for _ in range(2))
    once.crochet(s, X, rgb)
    for k in range(0, len(s), 7):
        grown.crochet(s, X, rgb, k, k + 7)
    assert np.mean(once.rgba != grown.rgba) < 0.01  # only pixels exactly on the edge between two patches
    assert len(np.unique(once.rgba[..., :3].reshape(-1, 3), axis=0)) > 500  # relief, not flat colour


def test_the_closest_shape_is_crocheted_round_by_round():
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    from crochetgen.app.liveview import LivePanel
    from crochetgen.live import Snapshot

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    a, b = (simulate(pattern_from_counts(c), GAUGE) for c in ([6, 12, 18, 12, 6], [6, 12, 12, 12, 6]))
    panel = LivePanel()
    panel.resize(700, 420)

    def snap(sim, version):
        return Snapshot(sims=version, score=0.1, points=sim.positions, triangles=sim.triangles, stitches=sim.stitches(),
                        version=version)

    panel.show_snapshot(snap(a, 1))
    shape = panel.view.panels[1]
    seen = []
    while shape.upto < shape.total:
        if len(seen) == 2:
            panel.show_snapshot(snap(b, 2))  # closer, but the piece in hand is made first
        panel._ticked -= 0.1
        panel._tick()
        panel.grab()
        seen.append(shape.caption)
        assert panel.view.panels[1] is shape
    assert "Round 1 of 5" in seen[0] and "Round 5 of 5" in seen[-1] and len(seen) > 5
    panel._tick()
    assert panel.view.panels[1] is not shape and panel._growing.stitches is b.stitches() and panel.view.panels[1].upto == 0
    panel.show_snapshot(Snapshot(version=3))  # another piece: nothing of the one before
    assert panel.view.panels[1].V is None and not panel._timer.isActive()
    del app


def test_turning_stays_sharp_and_the_finished_toy_goes_on_growing(monkeypatch):
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    from crochetgen.app.liveview import SMOOTH, FinishedPanel
    from crochetgen.finish3d import Finished, Placed

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    sim = simulate(pattern_from_counts([6, 12, 18, 12, 6]), GAUGE)
    X, F = sim.positions, sim.triangles
    grey = np.full((len(X), 3), 150.0)
    pieces = [Placed(k, "AB"[k], ("body", "head")[k], X + [0, 0, 5.0 * k], F, grey, sim=sim) for k in range(2)]
    toy = Finished((X, F), pieces, 5.0, 0.05, 0.1)
    panel = FinishedPanel()
    panel.resize(900, 600)
    panel.show()
    panel.show_finished(toy, crocheted={0})
    shape = panel.view.panels[1]
    assert shape.grow == 1 and shape.total == len(sim.stitches()) and panel._timer.isActive()
    panel._ticked -= 1
    panel._tick()
    assert 0 < shape.upto < shape.total and shape.caption.startswith("Head")
    panel.play_btn.click()  # skip to the end
    assert panel.view.panels[1].grow is None and not panel._timer.isActive()
    panel.grab()
    from crochetgen.app import gpuview

    monkeypatch.setattr(gpuview, "_gpu", None)  # the processor draws
    monkeypatch.setattr(gpuview, "_tried", True)
    panel.view._fine_seconds = 2 * SMOOTH  # and slowly
    panel.view._turning()
    panel.grab()
    right = panel.view.panels[1].canvas
    assert right.w >= round(panel.view.width() * panel.view.ratio) - 1  # never coarser than the screen
    panel.show_finished(toy, crocheted={0, 1})
    assert panel.view.panels[1].grow is None
    panel.close()
    del app
