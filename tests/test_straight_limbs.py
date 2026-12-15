"""Arms and legs are worked in rounds square to them, so a straight shin gets plain rounds even
when the leg starts at the toe and turns at the ankle."""
import numpy as np
import pytest
import trimesh

from crochetgen.assembly3d import open_end
from crochetgen.chart2d import Gauge
from crochetgen.geodesic3d import GeoTarget, plan
from crochetgen.prepare3d import find_pieces, prepare
from tests.test_whole_body import _egg, _limb

G = Gauge(20, 22)


@pytest.fixture(scope="module")
def booted(tmp_path_factory):
    """An egg on two legs, each a shin with a foot pointing forward (an L, like Little Fella's)."""
    parts = [_egg()]
    for x in (1.6, -1.6):
        parts += [_limb([x, 0, -4.0], [x, 0, -9.0], 0.8), _limb([x, 0.3, -9.3], [x, -2.4, -9.3], 0.9)]
    path = tmp_path_factory.mktemp("booted") / "booted.stl"
    trimesh.util.concatenate(parts).export(path)
    P = prepare(path, G, height_cm=15, smooth="some")
    split = find_pieces(P, G)
    join_of = {j.child: j for j in split.joins}
    legs = [(p, join_of[i]) for i, p in enumerate(split.pieces) if p.tip is not None]
    assert len(legs) == 2
    c, scale = P.transform
    return legs, (-8.0 - c[2]) * scale, (-5.5 - c[2]) * scale  # where the shin is, well clear of the foot and body


def _plane(P):
    c = P.mean(axis=0)
    return c, np.linalg.svd(P - c)[2][2]


def _slant(n: np.ndarray) -> float:
    """How far (degrees) a round leans towards the toe, from square to the shin (which runs up
    the z axis; the foot points along -y). Sideways, the top follows the curve of the body."""
    return float(np.degrees(np.arcsin(abs(n[1]))))


def test_leg_is_cut_off_square(booted):
    """Cut along a distance line from the toe, the top of the leg slanted towards the toe."""
    j = booted[0][0][1]
    _, n = _plane(j.loop)
    assert _slant(n) < 10


def test_shin_rounds_run_square_and_plain(booted):
    legs, low, high = booted
    p, j = legs[0]
    open_end(p, j.child_level)
    t = GeoTarget(p.surf, p.tip, G)

    def on_shin(L):
        return low < L[:, 2].min() and L[:, 2].max() < high

    shin = [lv for lv in np.linspace(0.05, 0.99, 60) * t.D if on_shin(t.loop(lv))]
    assert len(shin) >= 10
    # distance lines from the toe cross it at 25 to 38 degrees; the rounds now run within a few
    assert max(_slant(_plane(t.loop(lv))[1]) for lv in shin) < 12
    # rounds that go round the shin: hardly any with an increase on one side and a decrease on the
    # other (with distance lines from the toe, most had one)
    for spacing in ("uniform", "curvature"):
        pl = plan(t, spacing=spacing)
        keys = [k for lv, k in zip(pl.levels[1:], pl.keys) if on_shin(t.loop(lv))]
        assert len(keys) >= 4
        assert len([k for k in keys if "inc" in k and "dec" in k]) <= 1


def test_rounds_round_the_tip_are_as_long_as_the_model(booted):
    """Square rounds bunch up close to the magic ring; there the rounds are rings round it, or
    the first rounds come out short and leave a point at the toe."""
    from crochetgen.mesh3d import loop_length

    legs, _, _ = booted
    p, j = legs[0]
    open_end(p, j.child_level)
    t = GeoTarget(p.surf, p.tip, G)
    geo = p.surf.geodesic(p.tip)
    for lv in (0.2, 0.4):
        ring = max(p.surf.level_loops(geo, lv), key=loop_length)
        assert loop_length(t.loop(lv)) > 0.95 * loop_length(ring)


def test_no_short_round_just_after_the_magic_ring():
    from crochetgen.geodesic3d import plausible

    n = plausible([6, 8, 16, 20, 20], [6.0, 11.0, 16.0, 20.0, 20.0])
    assert n[1] >= 9 and n[2] >= 14
