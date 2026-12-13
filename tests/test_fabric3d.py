"""Constitutive checks independent of distance to any target surface."""

import numpy as np
import pytest

from crochetgen import pattern_from_counts
from crochetgen import simulate as S
from crochetgen.chart2d import Gauge
from crochetgen.fabric3d import Filling, YarnModel, current_material, use_material
from crochetgen.make3d import make_3d

PAT = pattern_from_counts([6, 12, 18, 18, 18, 12, 6])
G = Gauge(18, 20)
MODEL = YarnModel()


def test_compressible_filling():
    f = Filling(100., .2)
    assert f.response(100.) == f.response(120.) == (0., 0., 0.)
    assert f.response(0.)[0] == np.inf
    for v in (30., 70., 95.):
        energy, p, slope = f.response(v)
        assert min(energy, p, slope) > 0
        h = 1e-4
        fd = (np.array(f.response(v-h)) - f.response(v+h)) / (2*h)
        np.testing.assert_allclose(fd[:2], [p, slope], rtol=1e-7)
    with pytest.raises(ValueError):
        S.simulate(PAT, G, filling=f, pressure=1.)
    with pytest.raises(ValueError):
        YarnModel(loft=1)
    with pytest.raises(ValueError):
        MODEL.filling(PAT, G, -1.)


@pytest.mark.parametrize("closed", [False, True])
def test_energy_force_and_tangent(closed):
    sim = S.simulate(PAT, G, closed=closed, material=MODEL)
    assert sim.converged
    x, a = sim.positions, sim.aux
    *_, stiff, _, _ = S._structure(PAT, G, closed)
    sys = S._Balance(a["G"], a["rest"], stiff, a["kind"], a["tris"], len(x), .5,
                     material=MODEL, filling=a["filling"], width=G.stitch_w_cm)
    assert a["p"] > 0 and np.linalg.norm(a["volume_mode"]) > 0
    v = np.random.default_rng(42).normal(size=x.shape)
    h = 1.e-6
    # Test the force away from equilibrium and the combined Hessian at equilibrium.
    y = x + .03*v
    fd = (sys.energy(y+h*v, 0.)[0] - sys.energy(y-h*v, 0.)[0]) / (2*h)
    assert fd == pytest.approx(np.vdot(sys.energy(y, 0.)[1], v), rel=1e-7)
    fd = (sys.energy(x+h*v, 0.)[1] - sys.energy(x-h*v, 0.)[1]) / (2*h)
    np.testing.assert_allclose(S.hessian(sim) @ v.ravel(), fd.ravel(), atol=1e-7)
    np.testing.assert_allclose(sys.energy(y, 0.)[1].sum(axis=0), 0., atol=1e-12)
    assert (a["stiff"][a["kind"] == S.STITCH] == MODEL.course).all()
    assert (a["stiff"][a["kind"] == S.STEM] == 1.).all()
    for kind in (S.STITCH, S.STEM, S.SHEAR, S.BEND):
        assert np.any(a["tangent"][a["kind"] == kind] > a["stiff"][a["kind"] == kind])


def test_more_fibre_increases_volume_pressure_and_stretch():
    sims = [S.simulate(PAT, G, material=MODEL, target_strain=level) for level in (0., .03, .05, .07)]
    assert all(s.converged for s in sims)
    assert sims[0].aux["p"] == 0.
    for key in ("volume", "p", "mean_extension"):
        assert np.all(np.diff([s.aux[key] for s in sims]) > 0)
    a = sims[2].aux
    larger = S.simulate(PAT, Gauge(9, 10), material=MODEL)
    assert larger.aux["volume"] == pytest.approx(8*a["volume"], rel=1e-4)
    assert larger.aux["p"] == pytest.approx(a["p"]/2, rel=1e-4)


def test_model_scope_and_reporting():
    assert current_material() is None
    with use_material(MODEL):
        assert S.simulate(PAT, G).aux["material"] is MODEL
    assert "material" not in S.simulate(PAT, G).aux
    result = make_3d(shape="sphere", height_cm=5, step=6, iterations=1, material=MODEL, target_strain=.07)
    assert "firm stuffing" in result.report and "peaks at" in result.report
    assert result.ami.sim.aux["material"] is MODEL and current_material() is None


def test_synthetic_yarn_calibration(tmp_path):
    import json
    from crochetgen.calibrate import Calibration, TEST_PIECES, _sim_size, fit

    reference = Calibration(yarn_load=3.0, row_height_scale=.94)
    data = {}
    for name in ("ball", "capsule"):
        width, height = _sim_size(TEST_PIECES[name], reference)
        data[name] = dict(width_cm=width, height_cm=height)
    path = tmp_path / "measurements.json"
    path.write_text(json.dumps({"pieces": data}))
    fitted = fit(path, yarn_model=True, max_evals=12)
    fitted.save(tmp_path / "yarn.json")
    saved = Calibration.load(tmp_path / "yarn.json")
    assert saved.material().load == pytest.approx(3., rel=.02)
    assert saved.row_height_scale == pytest.approx(.94, rel=.01)
    assert saved.fitted_error < .001
    assert Calibration().material() is None


def test_cli_light_stuffing(tmp_path):
    from crochetgen.cli import main

    assert main(["ami", "--shape", "sphere", "--height-cm", "7", "--gauge", "18x20",
                 "--stuffing", "light", "--out", str(tmp_path)]) == 0
    assert "light stuffing" in (tmp_path / "report.txt").read_text(encoding="utf-8")
    assert "stuffing lightly" in (tmp_path / "pattern.txt").read_text(encoding="utf-8")
