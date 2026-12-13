"""Gradient optimizer, stitch heights, fabric model, calibration, parallel runs."""
import json

import numpy as np
import pytest

from crochetgen import check, errors, write
from crochetgen.calibrate import Calibration, TEST_PIECES, make_tests
from crochetgen.compare3d import kabsch
from crochetgen.inverse3d import dp_counts, height_runs, size_gradient
from crochetgen.make3d import DEFAULT_AMI_GAUGE as G
from crochetgen.optimize3d import GPSurrogate
from crochetgen.parallel import pmap
from crochetgen.pattern import Op, Pattern, Row, RowKind
from crochetgen.rounds import pattern_from_counts
from crochetgen import simulate as S


def _ok(c):
    return all(b <= 2 * a and 2 * b >= a for a, b in zip(c, c[1:]))


def test_dp_counts_is_feasible_and_close():
    target = np.array([5.6, 11.2, 17.1, 22.8, 28.4, 30.2, 30.1, 24.4, 16.6, 9.2, 4.4])
    c = dp_counts(target)
    assert _ok(c) and min(c) >= 3
    assert np.abs(np.array(c) - target).max() <= 1.0
    c6 = dp_counts(target, step=6)
    assert _ok(c6) and all(x % 6 == 0 for x in c6) and c6[0] == 6
    # an impossible jump gets the closest workable sequence
    c = dp_counts(np.array([6, 30, 6]))
    assert _ok(c)


def test_height_runs_are_readable():
    eta = np.r_[np.ones(10), np.full(8, 1.9), np.ones(6), [1.6], np.ones(5)]
    kinds = height_runs(eta)
    assert set(kinds) <= {"sc", "hdc", "dc"} and len(kinds) == len(eta)
    # no run shorter than 3 stitches (going round the circle)
    k = np.array(kinds)
    starts = np.nonzero(k != np.roll(k, 1))[0]
    if len(starts):
        lengths = np.diff(np.r_[starts, starts[0] + len(k)])
        assert lengths.min() >= 3
    assert "dc" in kinds or "hdc" in kinds
    assert height_runs(np.ones(12)) == ["sc"] * 12


def test_taller_stitches_make_a_taller_piece_and_pattern_checks():
    rows = [Row(RowKind.MAGIC_RING, (Op("sc", 6),), 6), Row(RowKind.ROUND, (Op("inc", 6),), 12),
            Row(RowKind.ROUND, (Op("inc", 12),), 24)]
    short = rows + [Row(RowKind.ROUND, (Op("sc", 24),), 24)] * 4
    tall = rows + [Row(RowKind.ROUND, (Op("dc", 24),), 24)] * 4
    tail = [Row(RowKind.ROUND, (Op("dec", 12),), 12), Row(RowKind.ROUND, (Op("dec", 6),), 6)]
    hs = []
    for body in (short, tall):
        p = Pattern(body + tail, name="x")
        assert not errors(check(p))
        r = S.simulate(p, G)
        hs.append(np.ptp(r.profile()[1]))
    assert hs[1] > hs[0] * 1.2
    assert "dc 24" in write(Pattern(tall + tail, name="x"))


@pytest.mark.parametrize("model", [None, S.YarnModel()])
def test_adjoint_gradient_matches_finite_differences(model):
    pat = pattern_from_counts([6, 12, 18, 18, 12, 6])
    base = S.simulate(pat, G, tol=1e-8, material=model)
    load = dict(material=model, filling=base.aux["filling"]) if model else dict(pressure=base.aux["p"])
    tgt = base.positions * [0.97, 1.0, 1.06] + np.random.default_rng(1).normal(0, 0.03, base.positions.shape)

    s0 = S.simulate(pat, G, **load, x0=base.positions, tol=1e-8)

    def J(sim):
        R, t = kabsch(sim.positions, s0.positions)  # nothing holds the piece in place, so it may turn a little
        x = sim.positions @ R.T + t
        return 0.5 * np.sum((x - x.mean(0) - (tgt - tgt.mean(0))) ** 2)

    g = S.rest_gradient(s0, s0.positions - s0.positions.mean(0) - (tgt - tgt.mean(0)))
    e = 1e-4
    solve = lambda **kw: J(S.simulate(pat, G, **load, x0=s0.positions, tol=1e-8, **kw))
    wide, tall = size_gradient(s0, g, len(s0.rounds))
    for i in range(len(s0.rounds)):  # the stitches of one round a little wider or narrower
        up, dn = np.ones(len(s0.rounds)), np.ones(len(s0.rounds))
        up[i] += e
        dn[i] -= e
        fd = (solve(round_scale=up) - solve(round_scale=dn)) / (2 * e)
        assert wide[i] == pytest.approx(fd, rel=0.03)
    ones = np.ones(len(s0.graph.stitches))  # all stitches a little taller
    fd = (solve(height=(1 + e) * ones) - solve(height=(1 - e) * ones)) / (2 * e)
    assert tall == pytest.approx(fd, rel=0.03)


def test_fabric_stiffness_changes_little_but_runs():
    pat = pattern_from_counts([6, 12, 18, 24, 24, 24, 18, 12, 6])
    saved = dict(S.FABRIC)
    try:
        S.FABRIC.update(shear=0.3, bend=0.05)
        r = S.simulate(pat, G)
        assert r.converged and 0 < r.mean_strain < 0.15
        assert (r.aux["kind"] == 3).any() and (r.aux["kind"] == 4).any()
    finally:
        S.FABRIC.clear()
        S.FABRIC.update(saved)


def test_calibration_files_and_round_trip(tmp_path):
    files = make_tests(tmp_path, "20x22")
    assert {f.name for f in files} >= {"ball.txt", "cone.txt", "capsule.txt", "measurements.json", "test-pieces.pdf"}
    m = json.loads((tmp_path / "measurements.json").read_text())
    assert set(m["pieces"]) == set(TEST_PIECES) and m["gauge"] == "20x22"
    cal = Calibration("20x22", 0.07, 0.4, 0.2, 0.03, 0.9)
    cal.save(tmp_path / "c.json")
    back = Calibration.load(tmp_path / "c.json")
    assert back == cal
    assert back.gauge_obj().stitch_h_cm == pytest.approx(10 / 22 * 0.9)


def _square(x):
    return x * x


def test_pmap_serial_and_parallel():
    assert pmap(_square, range(5), jobs=1) == [0, 1, 4, 9, 16]
    assert pmap(_square, range(5), jobs=2) == [0, 1, 4, 9, 16]


def test_gp_surrogate_interpolates():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 3))
    y = (X ** 2).sum(1)
    gp = GPSurrogate(X, y)
    assert np.abs(gp.predict(X) - y).max() < 0.05 * y.max()
    assert gp.predict(np.zeros((1, 3)))[0] < gp.predict(np.full((1, 3), 2.0))[0]
