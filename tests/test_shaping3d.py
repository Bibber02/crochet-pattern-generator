"""Round markers, tapering, and placement search on a lopsided piece."""

import numpy as np
import pytest
import trimesh

from crochetgen import check, errors
from crochetgen.assembly3d import seam_pins, twins
from crochetgen.geodesic3d import GeoTarget, place_stitches, plausible, refine
from crochetgen.make3d import DEFAULT_AMI_GAUGE
from crochetgen.mesh3d import Surface
from crochetgen.pieces3d import Join, Piece, Split
from crochetgen.shaping3d import _best_edit, refine_shaping, slide_prices
from crochetgen.stitches import Terms


def test_projection_across_marker_does_not_gather_the_round():
    # One sample just behind the marker used to cause seven increases
    # followed by seven decreases on a nominally cylindrical section.
    x = np.arange(35, dtype=float)
    x[0] = 34.15
    for offset in (0, 7, 34):
        assert place_stitches(35, 35, np.roll(x, offset)) == ["sc"] * 35
    line = np.linspace(0, 35, 39, endpoint=False) - 0.8
    assert place_stitches(35, 39, line) == place_stitches(35, 39, np.roll(line, 11))


@pytest.mark.parametrize("step", [1, 6])
def test_closure_does_not_force_counts_back_up(step):
    rng = np.random.default_rng(42)
    for _ in range(80):
        raw = rng.integers(3, 80, size=20)
        out = plausible(raw, raw, step, closed=True)
        assert out[-1] <= 6
        assert all(n % step == 0 and n >= 3 for n in out)
        assert all(b <= 2 * a and a <= 2 * b and a - b <= 6 for a, b in zip(out, out[1:]))
    assert plausible([6, 12, 18, 24], np.array([6, 12, 18, 24]), step)[-1] == 24


def test_slide_sign_and_budget_of_a_pair():
    price = np.array([0., -1., -2., -3., 1., 1., 1., 1.])
    for sign, first, last in ((1, "inc", "dec"), (-1, "dec", "inc")):
        cost, row = _best_edit(["sc"] * 8, sign * price)
        assert cost == -6
        assert [k for k in row if k != "sc"] == [first, last]
        assert row.count("sc") == 5
    assert _best_edit(["hdc"] + ["sc"] * 7, price) is None


def test_edits_consume_and_produce_the_same_stitch_counts():
    rng = np.random.default_rng(3)
    for n in range(4, 60):
        for alphabet in (["sc"], ["sc", "dec"], ["sc", "inc", "dec"]):
            keys = rng.choice(alphabet, size=n).tolist()
            edit = _best_edit(keys, rng.normal(size=n))
            if edit is None:
                continue
            cost, row = edit
            assert cost < 0
            for kind in ("inc", "dec"):
                assert len(keys) + keys.count(kind) == len(row) + row.count(kind)


def test_simulated_shaping_improves_a_bent_piece():
    m = trimesh.creation.icosphere(subdivisions=3)
    v = np.asarray(m.vertices) * [1.4, 1.4, 3.8]
    v[:, 0] += 0.12 * v[:, 2] ** 2
    t = GeoTarget(Surface(v, np.asarray(m.faces)), np.argmin(v[:, 2]), DEFAULT_AMI_GAUGE)
    initial = refine(t, name="bend", terms=Terms.US, step=1, spacing="uniform",
                     iterations=3, target_strain=0.05, compression=0.5)
    prices = slide_prices(t, initial)
    assert list(map(len, prices)) == list(map(len, initial.plan.keys))
    result, sims = refine_shaping(t, initial, budget=12, target_strain=0.05)
    assert 0 < sims <= 12
    assert result.counts == initial.counts
    assert result.fit.score < initial.fit.score
    assert not errors(check(result.pattern))
    assert result.sim.converged


def test_front_and_back_legs_can_have_different_bends():
    m = trimesh.creation.icosphere(subdivisions=1)
    s = Surface(np.asarray(m.vertices), np.asarray(m.faces))
    parts = [Piece(s, 0, label=f"leg ({end}, {side})")
             for end in ("front", "back") for side in ("left", "right")]
    joins = [Join(i, s.V[:8], parent=4, child_level=4.) for i in range(4)]
    assert twins(Split(parts + [Piece(s, None, label="body")], joins)) == [[0, 1], [2, 3], [4]]


def test_seam_pins_use_actual_stitch_order_on_both_pieces():
    x = np.arange(36).reshape(12, 3)
    rounds = [[7, 8, 9], [0, 1, 2, 3], [4, 5, 6]]
    seat = x[[0, 1, 4, 5, 6, 3, 9, 8]]
    assert seam_pins(rounds, x, seat) == ((1, 2, 1), (3, 3, 1), (5, 3, 3), (7, 1, 3))
