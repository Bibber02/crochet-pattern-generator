"""Milestone 5: amigurumi from any closed 3D model (geodesic rounds)."""
import numpy as np
import pytest
import trimesh

from crochetgen import check, errors, parse
from crochetgen.cli import main
from crochetgen.geodesic3d import EFFORT, GeoTarget, make_geodesic, place_stitches, plan, surface_fit, to_pattern
from crochetgen.make3d import DEFAULT_AMI_GAUGE as G
from crochetgen.make3d import make_3d
from crochetgen.mesh3d import Surface, close_holes, load_surface, loop_length
from crochetgen.simulate import SimResult
from crochetgen.optimize3d import Objective, _ok, count_search, fps_seeds, run_method
from crochetgen.stitches import Terms


def _radial(fn, sub=4):
    m = trimesh.creation.icosphere(subdivisions=sub, radius=1.0)
    d = m.vertices / np.linalg.norm(m.vertices, axis=1, keepdims=True)
    return trimesh.Trimesh(d * fn(d)[:, None], m.faces)


def _ang(d, a):
    a = np.asarray(a, float) / np.linalg.norm(a)
    return np.arccos(np.clip(d @ a, -1, 1))


@pytest.fixture(scope="module")
def sphere_surface(tmp_path_factory):
    p = tmp_path_factory.mktemp("m5") / "sphere.stl"
    trimesh.creation.icosphere(subdivisions=3, radius=1.0).export(p)
    surf, _ = load_surface(p, height_cm=8)
    return surf


def test_heat_geodesic_matches_great_circle(sphere_surface):
    s = sphere_surface
    src = int(np.argmin(s.V[:, 2]))
    phi = s.geodesic(src)
    R = np.linalg.norm(s.V, axis=1).mean()
    cosang = s.V @ s.V[src] / (np.linalg.norm(s.V, axis=1) * np.linalg.norm(s.V[src]))
    exact = np.arccos(np.clip(cosang, -1, 1)) * R
    assert np.abs(phi - exact).mean() < 0.01 * np.pi * R
    assert np.abs(phi - exact).max() < 0.02 * np.pi * R
    loops = s.level_loops(phi, 2.0)
    assert len(loops) == 1
    assert loop_length(loops[0]) == pytest.approx(2 * np.pi * R * np.sin(2.0 / R), rel=0.02)


def test_close_holes_makes_open_tube_watertight():
    tube = trimesh.creation.cylinder(radius=1, height=2, sections=24)
    keep = np.abs(tube.face_normals[:, 2]) < 0.5  # drop both end caps
    V, F, n = close_holes(np.asarray(tube.vertices), np.asarray(tube.faces)[keep])
    assert n == 2
    m = trimesh.Trimesh(V, F)
    assert m.is_watertight and m.is_winding_consistent


def test_place_stitches_totals_and_placement():
    keys = place_stitches(18, 24, np.linspace(0, 18, 24, endpoint=False))
    assert keys.count("inc") == 6 and len(keys) == 18
    # all the new stitches crowd onto the first half of the round below: increases go there
    x = np.r_[np.linspace(0, 9, 22, endpoint=False), np.linspace(9, 18, 8, endpoint=False)]
    keys = place_stitches(18, 30, x)
    pos = np.cumsum([2 if k == "dec" else 1 for k in keys]) - 1
    incs = pos[[k == "inc" for k in keys]]
    assert len(incs) == 12 and (incs < 9).sum() >= 9
    # growing on one side while shrinking on the other is allowed
    x = np.r_[np.linspace(0, 9, 14, endpoint=False), np.linspace(9, 18, 4, endpoint=False)]
    keys = place_stitches(18, 18, x)
    assert sum(2 if k == "dec" else 1 for k in keys) == 18
    assert sum(2 if k == "inc" else 1 for k in keys) == 18


def test_plan_on_sphere_is_regular_and_checks(sphere_surface):
    s = sphere_surface
    t = GeoTarget(s, int(np.argmin(s.V[:, 2])), G)
    assert not t.branches
    p = plan(t, step=6)
    assert p.counts[0] == 6 and p.counts[1] == 12 and max(p.counts) in (42, 48)
    pat = to_pattern(p, "Ball", Terms.US)
    assert not errors(check(pat))
    text = __import__("crochetgen").write(pat)
    assert "(sc 2, inc) x6" in text or "(inc, sc 2) x6" in text or "(sc, inc, sc) x6" in text
    pc = plan(t, step=1, spacing="curvature")
    assert abs(len(pc.counts) - len(p.counts)) <= 2


def test_surface_fit_aligns_a_turned_copy(sphere_surface):
    m = trimesh.Trimesh(sphere_surface.V * [1.0, 0.8, 1.3], sphere_surface.F)
    target = Surface(np.asarray(m.vertices), np.asarray(m.faces))
    R = trimesh.transformations.rotation_matrix(0.7, [1, 2, 3])[:3, :3]
    moved = target.V @ R.T + [3.0, -1.0, 2.0]
    sim = SimResult(moved, target.F, [], 0, None, 0.0, 0.0, True, 0)
    fit, X, vd = surface_fit(target, sim)
    assert fit.shape_err_mean < 0.003 and abs(fit.height_err) < 0.01
    # the shape looks the same after half a turn about each axis, so its points can end up on others
    assert vd.max() < 0.05


def test_branching_model_is_refused(tmp_path):
    horns = _radial(lambda d: 2.5 + 2.5 * np.exp(-_ang(d, [0.6, 0, 1]) ** 2 / 0.06)
                    + 2.5 * np.exp(-_ang(d, [-0.6, 0, 1]) ** 2 / 0.06), sub=4)
    p = tmp_path / "horns.stl"
    horns.export(p)
    surf, _ = load_surface(p, height_cm=7)
    with pytest.raises(ValueError, match="branches"):
        make_geodesic(surf, G, iterations=1)


def test_lopsided_model_end_to_end(tmp_path):
    shape = _radial(lambda d: 3 + 1.0 * np.exp(-_ang(d, [1, 0, 0.3]) ** 2 / 0.3), sub=4)
    p = tmp_path / "lump.stl"
    shape.export(p)
    out = tmp_path / "out"
    r = make_3d(mesh=p, height_cm=6, iterations=3, step=1, spacing="uniform", start="-3,0,0",
                method="geodesic", effort="quick", out_dir=out)
    for f in ("pattern.txt", "report.txt", "compare.png", "preview.png", "simulated.obj", "pattern.pdf"):
        assert (out / f).stat().st_size > 0
    pat = parse(r.pattern_text)
    assert not errors(check(pat))
    assert r.ami.fit.shape_err_mean < 0.04
    assert "confidence" in r.report
    # shaping is not the same all the way round: at least one round is not a plain repeat
    assert any("x6" not in line and "inc" in line for line in r.pattern_text.splitlines()[3:])


def test_cli_mesh(tmp_path):
    p = tmp_path / "egg.stl"
    m = trimesh.creation.icosphere(subdivisions=3)
    m.vertices[:, 2] *= 1.3
    m.export(p)
    out = tmp_path / "o"
    assert main(["ami", "--mesh", str(p), "--height-cm", "5", "--start", "bottom", "--counts", "exact",
                 "--spacing", "uniform", "--method", "geodesic", "--iterations", "2", "--effort", "quick", "--quiet",
                 "--out", str(out)]) == 0
    assert not errors(check(parse((out / "pattern.txt").read_text(encoding="utf-8"))))
    assert main(["ami", "--shape", "sphere", "--width-cm", "4", "--start", "1,2,3", "--out", str(out)]) == 2


def test_fps_seeds_spread_over_the_surface(sphere_surface):
    s = sphere_surface
    seeds = fps_seeds(s, 8, first=[int(np.argmin(s.V[:, 2]))])
    assert len(set(seeds)) == 8
    P = s.V[seeds]
    d = np.linalg.norm(P[:, None] - P[None], axis=2) + np.eye(8) * 1e9
    assert d.min() > 0.5 * np.linalg.norm(s.V, axis=1).mean()  # no two start points bunched


def test_optimizers_never_lose_the_rule_result(sphere_surface):
    s = sphere_surface
    t = GeoTarget(s, int(np.argmin(s.V[:, 2])), G)
    rule = run_method(t, "rule", step=1, spacing="uniform", budget=10)
    port = run_method(t, "portfolio", step=1, spacing="uniform", budget=16)
    assert port.sims <= 17
    assert port.best.fit.score <= rule.best.fit.score + 1e-12
    assert all(b <= a + 1e-12 for a, b in zip(port.trace, port.trace[1:]))  # best-so-far only improves
    assert not errors(check(port.best.pattern))


def test_count_search_keeps_counts_workable(sphere_surface):
    s = sphere_surface
    t = GeoTarget(s, int(np.argmin(s.V[:, 2])), G)
    obj = Objective(t, step=6, spacing="uniform")
    r = run_method(t, "rule", step=6, spacing="uniform", budget=10).best
    count_search(obj, r, budget=6)
    for res in obj.cache.values():
        assert _ok(res.counts, 6) and all(c % 6 == 0 for c in res.counts)


def test_parallel_search_with_several_optimizers(sphere_surface):
    s = sphere_surface
    saved = dict(EFFORT["normal"])
    EFFORT["normal"]["budget"] = 12  # keep the test short
    try:
        r = make_geodesic(s, G, seed=int(np.argmin(s.V[:, 2])), step=1, spacing="uniform", iterations=3,
                          methods=["rule+counts", "hybrid"], jobs=2)
    finally:
        EFFORT["normal"].update(saved)
    assert r.sims_total > 3
    assert sum("simulations)" in t for t in r.tried) == 2
    assert not errors(check(r.pattern))


def test_curvature_spacing_ends_where_distance_lines_jump():
    """Two neighbouring distance lines further apart than a round (the main loop jumping from
    a leg to the body) once made the round spacing loop for ever, until memory ran out."""
    import numpy as np

    from crochetgen.geodesic3d import GeoTarget
    from crochetgen.mesh3d import Surface

    t = GeoTarget.__new__(GeoTarget)
    ang = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    ring = lambda z, r: np.c_[r * np.cos(ang), r * np.sin(ang), np.full(48, z)]
    zs = [0.5, 1.0, 1.5, 6.0, 6.5, 7.0]  # a jump of 4.5 cm between the 3rd and 4th line
    t.surf = Surface(np.array([[0, 0, 0.0], [0, 0, 7.5]]), np.zeros((0, 3), dtype=int))
    t.seed, t.top, t.D, t.open = 0, 1, 7.5, False
    t.end_pts = t.surf.V[[1]]
    t.fine = np.array(zs)
    t._pts = [ring(z, 1.0) for z in zs]
    lv = t.levels(0.5, "curvature")
    assert 3 <= len(lv) < 40 and np.all(np.diff(lv) > 0)
