"""The 3D review (v0.12): settled shapes, stitch size from the thinnest part, parts sewn on open,
and the finished toy put together."""
import os
from dataclasses import replace

import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")

from crochetgen.chart2d import Gauge  # noqa: E402
from crochetgen.compare3d import ModelIndex, align, best_turn, kabsch, surface_fit  # noqa: E402
from crochetgen.finish3d import inside, rounder  # noqa: E402
from crochetgen.make3d import (FEWEST_AROUND, STITCH_SIZES, _plan, ami_thickness, gauge_for, make_3d,  # noqa: E402
                               shape_detail, size_hint)
from crochetgen.mesh3d import Surface  # noqa: E402
from crochetgen.parallel import pmap, pool  # noqa: E402
from crochetgen.pieces3d import cap, cut_surface, smooth_stump  # noqa: E402
from crochetgen.rounds import pattern_from_counts  # noqa: E402
from crochetgen.simulate import simulate  # noqa: E402
from crochetgen.yarn import YarnSetup  # noqa: E402

G = Gauge(22, 25)


def _surf(m) -> Surface:
    return Surface(np.asarray(m.vertices, float), np.asarray(m.faces, np.int64))


def _bear(path):
    """A round body on two legs, with two arms that are clearly thinner than it is."""
    parts = [trimesh.creation.icosphere(subdivisions=4, radius=3.0)]
    for x in (-1.3, 1.3):
        leg = trimesh.creation.capsule(height=2.6, radius=0.8, count=[20, 20])
        leg.apply_translation([x, 0, -5.0])
        parts.append(leg)
    trimesh.util.concatenate(parts).export(path)
    return str(path)


@pytest.fixture(scope="module")
def bear(tmp_path_factory):
    return _bear(tmp_path_factory.mktemp("bear") / "bear.stl")


@pytest.fixture(scope="module")
def made(bear, tmp_path_factory):
    out = tmp_path_factory.mktemp("made")
    return make_3d(mesh=bear, height_cm=9, yarn_setup=YarnSetup(weight="worsted"), prepare="some", effort="quick",
                   jobs=1, out_dir=out), out


# ------------------------------------------------------------------ the simulated shape

def test_a_pattern_has_one_shape_wherever_the_simulation_starts():
    """Without bending stiffness the same pattern settled in different shapes."""
    pat = pattern_from_counts([6, 12, 18, 24, 24, 18, 18, 24, 24, 18, 12, 6])
    a = simulate(pat, G)
    rng = np.random.default_rng(3)
    b = simulate(pat, G, x0=a.positions + rng.normal(0, 0.2, a.positions.shape))
    assert a.converged and b.converged
    R, t = kabsch(b.positions, a.positions)
    off = np.linalg.norm(b.positions @ R.T + t - a.positions, axis=1)
    # the last rounds can pucker either way where they are pulled closed
    assert off[: sum([6, 12, 18, 24, 24, 18, 18, 24])].max() < 0.1


def test_an_open_edge_keeps_the_size_of_its_seam():
    pat = pattern_from_counts([6, 12, 18, 18, 18])
    ang = np.linspace(0, 2 * np.pi, 18, endpoint=False)
    for radius in (1.1, 1.5):
        rim = radius * np.column_stack([np.cos(ang), np.sin(ang), 0 * ang])
        s = simulate(pat, G, closed=False, rim=rim)
        edge = s.positions[s.rounds[-1]]
        assert s.converged and s.top is None
        assert np.linalg.norm(edge - edge.mean(axis=0), axis=1).mean() == pytest.approx(radius, rel=0.12)


# ------------------------------------------------------------------ comparing shapes

def test_lining_up_finds_a_turned_copy_and_measures_a_bigger_one():
    m = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
    m.vertices *= [2.0, 1.4, 1.0]
    target = _surf(m)
    index = ModelIndex.of(target)
    small = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    small.vertices *= [2.0, 1.4, 1.0]
    X = np.asarray(small.vertices, float)
    F = np.asarray(small.faces)
    R = trimesh.transformations.rotation_matrix(0.9, [1, 2, 3])[:3, :3]
    moved = best_turn(index, X @ R.T + [4, 5, 6], F)
    assert index.nearest(moved)[0].max() < 0.03
    near = trimesh.transformations.rotation_matrix(0.2, [0, 1, 1])[:3, :3]
    assert index.nearest(align(index, X @ near.T + 0.1, F)[0])[0].max() < 0.03

    class Sim:
        positions, triangles = 1.1 * X, F

    fit, _, _ = surface_fit(target, Sim)
    assert fit.size_err == pytest.approx(0.1, abs=0.02)
    assert fit.shape_err_mean == pytest.approx(0.1 * 1.35 / 4, rel=0.25)  # a tenth of the radius, of a length of 4


# ------------------------------------------------------------------ stitch size

def test_stitch_size_follows_the_thinnest_part(bear):
    d = shape_detail(mesh=bear, height_cm=9)
    assert d.longest_cm == pytest.approx(9, rel=0.01)
    assert d.thin_cm == pytest.approx(1.6 * 9 / 9.1, rel=0.25)  # the legs
    ball = shape_detail(shape="sphere", height_cm=9)
    assert ball.thin_cm is None and ball.area_cm2 == pytest.approx(np.pi * 81, rel=0.02)
    thick = {s: ami_thickness(d, s)[0] for s in STITCH_SIZES}
    assert thick["small"] < thick["medium"] < thick["big"]
    thin = replace(d, thin_cm=0.9)
    assert ami_thickness(thin, "small")[0] < ami_thickness(d, "small")[0]
    assert ami_thickness(thin)[0] >= 1.5  # but the medium size stays with yarn that is pleasant to work with
    with pytest.raises(ValueError, match="stitch size"):
        _plan(YarnSetup(), None, d, "huge")


def test_advice_when_a_part_is_too_thin(bear):
    g, said = gauge_for(YarnSetup(weight="bulky"), None, mesh=bear, height_cm=9)
    assert "stitches around" in said[-1] and "thinner yarn" in said[-1]
    d = shape_detail(mesh=bear, height_cm=9)
    better = int(said[-1].split("about ")[-1].split(" cm")[0])
    grown = shape_detail(mesh=bear, height_cm=better)
    assert np.pi * grown.thin_cm / g.stitch_w_cm >= FEWEST_AROUND - 0.5
    assert size_hint(d, Gauge(60, 66)) is None  # plenty of stitches: nothing to say
    _, said = gauge_for(None, None, mesh=bear, height_cm=9)
    assert said == []


# ------------------------------------------------------------------ cutting parts off

def test_a_cut_off_part_leaves_no_stump():
    ball = trimesh.creation.icosphere(subdivisions=5, radius=2.0)
    V = np.asarray(ball.vertices, float)
    d = V / np.linalg.norm(V, axis=1, keepdims=True)
    V = V + d * (1.5 * np.exp(-(np.arccos(np.clip(d[:, 2], -1, 1)) / 0.45) ** 4))[:, None]  # a horn on top
    s = Surface(V, np.asarray(ball.faces, np.int64))
    phi = s.geodesic(int(np.argmax(V[:, 2])))
    _, (Vr, Fr, lr) = cut_surface(s, phi, 1.9)
    Vr, Fr, cr = cap(Vr, Fr, lr, s.mean_edge())
    flat = smooth_stump(Vr, Fr, cr, lr, 1.0)
    before, after = np.linalg.norm(Vr, axis=1).max() - 2.0, np.linalg.norm(flat, axis=1).max() - 2.0
    assert before > 0.4 and after < 0.2 * before
    assert trimesh.Trimesh(flat, Fr, process=False).is_watertight


# ------------------------------------------------------------------ the whole toy

def test_parts_are_open_and_sewn_onto_the_body(made):
    res, _ = made
    body = next(r for r in res.pieces if r.label == "body")
    legs = next(r for r in res.pieces if r.label.startswith("leg"))
    assert legs.count == 2
    assert body.geo.sim.top is not None and legs.geo.sim.top is None
    assert f"sew its open edge ({legs.geo.counts[-1]} stitches) onto piece {body.letter}" in res.pattern_text
    assert "leave a long tail for sewing" in res.pattern_text
    for pl in res.placements:
        assert 2 <= len(pl.pins) <= 4 and pl.pins[0][0] == 1
        assert f"Pin {pl.child} to {pl.parent}" in res.pattern_text
        for edge, r, s in pl.pins:
            assert 1 <= edge <= pl.edge
            assert 1 <= pl.rounds[0] <= r <= pl.rounds[1] <= len(body.geo.counts)
            assert 1 <= s <= body.geo.counts[r - 1]


def test_search_scores_the_shift_when_the_first_copy_is_sewn_on(made):
    from crochetgen.geodesic3d import GeoTarget, seam_error

    res, _ = made
    legs = next(r for r in res.pieces if r.label.startswith("leg"))
    g = legs.geo
    first = res.finished.pieces[legs.members[0]]
    shift = np.linalg.norm(first.moved)
    target = GeoTarget(g.target, g.seed, g.gauge)
    size = ModelIndex.of(g.target).size
    expected = seam_error(shift, g.counts[-1], target.end_length, g.gauge.stitch_w_cm)
    assert g.target.onto is not None
    assert g.fit.seam_err == pytest.approx(expected / size, abs=1e-8)
    assert replace(g.fit, seam_err=0.1).score > replace(g.fit, seam_err=0).score


def test_sewing_has_some_ease_but_rejects_a_large_gap_or_oversized_edge():
    from crochetgen.geodesic3d import seam_error

    assert seam_error(0.25, 21, 10, 0.5) == 0
    assert seam_error(1.25, 20, 10, 0.5) == pytest.approx(1.0)
    for n in (16, 24):
        assert seam_error(0.0, n, 10, 0.5) == pytest.approx(1 / (2 * np.pi))


def test_the_finished_toy(made, bear):
    res, out = made
    f = res.finished
    assert len(f.pieces) == 3 and f.mean_cm < 0.03 * f.size and f.mean_cm < f.most_cm
    assert f.describe() in res.report
    body = next(p for p in f.pieces if p.label == "body")
    legs = [p for p in f.pieces if p is not body]
    # one on each side, below the body, not mirrored, with the edge on the body's surface
    assert legs[0].V[:, 0].mean() * legs[1].V[:, 0].mean() < 0
    rounds = next(r for r in res.pieces if r.label.startswith("leg")).geo.sim.rounds
    on = ModelIndex.of(Surface(body.V, body.F))
    for p in legs:
        assert p.V[:, 2].mean() < body.V[:, 2].mean()
        assert on.nearest(p.V[rounds[-1]])[0].max() < 0.05
        assert trimesh.Trimesh(p.V, p.F, process=False).face_normals.shape == (len(p.F), 3)
    R, t = kabsch(legs[0].V[: rounds[2][0]], legs[1].V[: rounds[2][0]])
    assert np.linalg.norm(legs[0].V[: rounds[2][0]] @ R.T + t - legs[1].V[: rounds[2][0]], axis=1).max() < 1e-6
    # pulled apart: the body stays, the legs move away from it
    apart = f.meshes(apart=1.0, smooth=0)
    for (V, _, C), p in zip(apart, f.pieces):
        assert len(C) == len(p.F)
        assert np.allclose(V - p.V, p.apart)
    assert np.allclose(body.apart, 0) and all(p.apart[2] < -0.5 for p in legs)
    assert (out / "finished.png").stat().st_size > 10_000


def test_inside_and_rounder():
    m = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    V, F = np.asarray(m.vertices, float), np.asarray(m.faces)
    P = np.array([[0, 0, 0], [0.8, 0, 0], [1.2, 0, 0], [0.9, 0.9, 0.9]])
    assert inside(P, V, F).tolist() == [True, True, False, False]
    W, K, C = rounder(V, F, np.full((len(V), 3), 100.0), 1)
    assert np.allclose(W[: len(V)], V) and len(K) == len(C) == 4 * len(F)
    # the new points are on the ball, not on the flat sides
    assert np.abs(np.linalg.norm(W, axis=1) - 1).max() < 0.3 * (1 - np.linalg.norm(V[F].mean(axis=1), axis=1).min())


# ------------------------------------------------------------------ speed

def _pid(_):
    return os.getpid()


def test_helper_processes_stay_open():
    with pool(2):
        first = set(pmap(_pid, range(8)))
        second = set(pmap(_pid, range(8)))
    assert os.getpid() not in first | second
    assert len(first | second) <= 2


def test_search_stops_when_it_only_repeats_itself():
    from crochetgen.optimize3d import cma

    class Same:  # every proposal turns out to be a pattern that was simulated before
        sims, calls = 1, 0

        def plan(self, **kw):
            return type("Plan", (), {})()

        def __call__(self, p):
            self.calls += 1
            return 1.0

    obj = Same()
    cma(obj, np.zeros(9), budget=80)
    assert obj.calls < 60


# ------------------------------------------------------------------ where the parts end up

def test_parts_are_made_to_reach_the_stuffed_body(made):
    """Each part ends up within a stitch or so of its place on the model, though the stuffed body is a
    little off it."""
    res, _ = made
    w = res.pieces[0].geo.gauge.stitch_w_cm
    for p in res.finished.pieces:
        assert np.linalg.norm(p.moved) < 0.75 * w, p.label


def test_the_sewing_place_is_where_the_stitches_are_once_stuffed(made):
    res, _ = made
    body = next(r for r in res.pieces if r.label == "body")
    legs = [p for p in res.finished.pieces if p.label.startswith("leg")]
    assert len(res.placements) == 2
    for pl, leg in zip(res.placements, legs):
        row = body.geo.sim.rounds[pl.centre_round - 1]
        at = body.geo.aligned[row[pl.centre_stitch - 1]]
        assert np.linalg.norm(at - leg.seat.mean(axis=0)) < 1.2 * body.geo.gauge.stitch_h_cm
        assert pl.rounds[0] <= pl.centre_round <= pl.rounds[1]


def _remeshed(m):
    """The shape with even triangles, as ``prepare`` makes them."""
    from crochetgen.prepare3d import rebuild, voxelize

    grid = voxelize(np.asarray(m.vertices, float), np.asarray(m.faces), 0.1, gap=0.1)
    return Surface(*rebuild(grid, blur_cm=0.12, mesh_pitch=0.15))


def test_a_part_can_be_made_longer_or_shorter():
    from crochetgen.geodesic3d import GeoTarget
    from crochetgen.pieces3d import Piece, end_gap, set_length

    m = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
    m.apply_scale([1, 1, 3])  # cut near the middle, where it is straight
    s = _remeshed(m)
    tip = int(np.argmin(s.V[:, 2]))
    (V, F, loop), _ = cut_surface(s, s.geodesic(tip), 3.5)
    W, K, closing = cap(V, F, loop, s.mean_edge())
    part = lambda: Piece(_surf(trimesh.Trimesh(W, K, process=False)), tip=int(np.argmin(W[:, 2])), cap=closing,
                         uncapped=(V, F, loop))
    end = V[loop][:, 2].mean()
    for by in (0.6, -0.6):
        wall = trimesh.creation.box(extents=[8, 8, 4.0]).subdivide().subdivide().subdivide()
        wall.apply_translation([0, 0, end + by + 2.0])
        p = part()
        assert end_gap(p, (np.asarray(wall.vertices, float), np.asarray(wall.faces))) == pytest.approx(by, abs=0.02)
        set_length(p, 3.5, by)
        t = GeoTarget(p.surf, p.tip, G)
        assert t.open and t.D == pytest.approx(3.5 + by, abs=0.02)
        assert t.end[2] == pytest.approx(end + by, abs=0.08)
        assert p.surf.V[np.unique(p.surf.shown)][:, 2].max() == pytest.approx(end + by, abs=0.2)


def test_hidden_places_hardly_count():
    """Under a sewn-on leg nobody sees a dent."""
    m = trimesh.creation.icosphere(subdivisions=4, radius=2.0)
    s, under = _surf(m), _surf(m)
    under.covered = under.V[under.F].mean(axis=1)[:, 2] > 1.5
    X = s.V.copy()
    X[X[:, 2] > 1.5, 2] = 1.5  # the simulated piece is flat there

    class Sim:
        positions, triangles = X, s.F

    seen, hidden = surface_fit(s, Sim, guide=s.V)[0], surface_fit(under, Sim, guide=s.V)[0]
    assert hidden.shape_err_mean < 0.35 * seen.shape_err_mean


def test_the_end_is_closed_without_folds():
    from crochetgen.geodesic3d import plausible

    c = np.array([5.7, 11.3, 16.8, 22, 22, 16.8, 11.3, 5.7])
    assert plausible([6, 12, 17, 22, 22, 20, 14, 10], c, 1, closed=True)[-2:] == [12, 6]
    assert plausible([6, 12, 17, 22, 22, 20, 14, 8], c, 1)[-2:] == [14, 8]  # an open edge can be fuller


def test_a_box_and_its_corners_are_one_piece():
    """Corners stick out, but not far enough to be parts of their own."""
    from crochetgen.pieces3d import needs_split
    from crochetgen.prepare3d import all_limbs, voxelize

    m = trimesh.creation.box(extents=[4, 6, 8])
    s = _remeshed(m)
    assert all_limbs(s, voxelize(np.asarray(m.vertices, float), np.asarray(m.faces), 0.1, gap=0.1), G) == []
    assert not needs_split(s, G)


def test_no_more_stitches_at_the_end_than_a_flat_circle_has():
    """Where a body ends in a ridge instead of a point, the distance lines there are long and narrow.
    Crocheted, the end is round, and stitches that do not fit fold up."""
    from crochetgen.geodesic3d import plausible

    c = np.array([5.2, 9.5, 13, 16.1, 19.4, 22.9, 26.6, 30.1, 30, 29.9, 26.3, 22.4, 18, 12.6])
    assert plausible([6, 12, 12, 18, 18, 24, 30, 30, 30, 30, 30, 18, 18, 12], c, 6, closed=True)[-3:] == [18, 12, 6]
    assert plausible([6, 10, 13, 16, 19, 23, 27, 30, 30, 30, 26, 24, 20, 14], c, 1, closed=True)[-3:] == [18, 12, 6]
