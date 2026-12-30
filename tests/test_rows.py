"""Writing a pattern row by row (grow3d.py), and cutting a model into whole parts (parts3d.py)."""
import numpy as np
import pytest
from scipy.spatial import cKDTree

trimesh = pytest.importorskip("trimesh")

from crochetgen import check, errors, parse, write  # noqa: E402
from crochetgen.chart2d import Gauge  # noqa: E402
from crochetgen.geodesic3d import GeoTarget  # noqa: E402
from crochetgen.grow3d import (_short_rows, cost, girth, grow, lumps, make_piece, next_round,  # noqa: E402
                               whole_counts)
from crochetgen.mesh3d import Surface, loop_length  # noqa: E402
from crochetgen.prepare3d import find_pieces, prepare, surface_nets  # noqa: E402

G = Gauge(20, 22)


def _tube(bend: float = 0.0, length: float = 9.0, r: float = 1.5) -> Surface:
    """A round-ended tube, its middle line bent through ``bend`` radians."""
    a = np.linspace(-0.5, 0.5, 60)
    if bend:
        R = length / bend
        line = np.column_stack([R - R * np.cos(a * bend), 0 * a, R * np.sin(a * bend)])
    else:
        line = np.column_stack([0 * a, 0 * a, a * length])
    lo, pitch = line.min(axis=0) - r - 0.6, 0.2
    n = np.ceil((line.max(axis=0) + r + 0.6 - lo) / pitch).astype(int)
    X = lo + pitch * np.stack(np.mgrid[:n[0], :n[1], :n[2]], axis=-1)
    d = cKDTree(line).query(X.reshape(-1, 3))[0].reshape(n) - r
    return Surface(*surface_nets(d, lo, pitch))


def _egg(wide=3.0, deep=2.4, high=4.2) -> Surface:
    m = trimesh.creation.icosphere(subdivisions=5, radius=1.0)
    V = m.vertices * [wide, deep, high]
    V[:, :2] *= (1 - 0.18 * m.vertices[:, 2:])  # narrower at the top
    return Surface(np.asarray(V, float), np.asarray(m.faces))


# ------------------------------------------------------------------ how many stitches

def test_counts_change_seldom_and_never_go_up_and_down():
    want = 30 + 0.8 * np.sin(np.arange(19) * 2.4)  # a tube of 30, measured on a rough model
    assert whole_counts(want, first=30) == [30] * 19


def test_counts_of_a_ball_grow_evenly_and_shrink_again():
    ball = 36 * np.sin(np.pi * np.arange(1, 19) / 19)
    counts = whole_counts(ball, first=6)
    top = counts.index(max(counts))
    assert counts[0] == 6 and abs(max(counts) - 36) <= 2
    assert counts[:top] == sorted(counts[:top]) and counts[top:] == sorted(counts[top:], reverse=True)
    assert all(b <= 2 * a and a <= 2 * b for a, b in zip(counts, counts[1:]))
    assert all(c % 6 == 0 for c in whole_counts(ball, first=6, multiple=6))


def test_a_flat_start_has_no_room_for_more():
    """However wide the model is right after the start, a round takes only what lies flat round the last."""
    most = np.array([6, 12, 18, 24, 30, 36.0])
    assert whole_counts(np.array([14, 22, 27, 30, 32, 33.0]), first=6, most=most)[:3] == [6, 12, 18]


# ------------------------------------------------------------------ where they change

def test_shaping_is_even_until_the_drift_adds_up():
    s = np.arange(24) / 24
    keys, sit = next_round(s, 30, np.zeros(0), 1)
    gaps = np.diff(np.flatnonzero([k == "inc" for k in keys]))
    assert keys.count("inc") == 6 and set(gaps) == {4} and len(sit) == 30
    # one side of the piece has grown wider: its stitches are further apart, and the increases go there
    x = np.linspace(0, 1, 25)[:-1]
    s = x + 0.05 * np.sin(2 * np.pi * x)
    keys, _ = next_round(s, 28, np.zeros(0), 1)
    at = [i for i, k in enumerate(keys) if k == "inc"]
    assert len(at) - keys.count("dec") == 4
    spread = np.diff(np.r_[s, s[0] + 1])
    assert np.mean(spread[at]) > 1.05 * spread.mean()


def test_short_rows_go_on_the_low_side():
    low = np.array([0, 0, 1, 2.2, 2.6, 2.3, 2, 1, 0, 0, 0, 0.0])
    pair = _short_rows(low, ["sc"] * 12)
    assert (pair.after, pair.width) == (7, 4)
    assert _short_rows(0.5 * low, ["sc"] * 12) is None  # not two rows apart yet
    row = ["sc"] * 6 + ["inc"] + ["sc"] * 4
    assert _short_rows(low, row).after != 7  # that would turn in the middle of the increase


# ------------------------------------------------------------------ a whole piece

def test_an_egg_comes_out_smooth_and_easy_to_follow():
    """The body that came out as a potato: wider than it is deep, so every round is an oval."""
    egg = _egg()
    r = make_piece(egg, G, effort="quick", jobs=1)
    assert r.method == "rows" and not errors(check(parse(write(r.pattern))))
    assert r.fit.score < 0.03
    assert lumps(egg, r.aligned, r.sim.triangles, G) < 0.06
    assert sum("inc" in k and "dec" in k for k in r.plan.keys) <= 1
    top = r.counts.index(max(r.counts))
    assert r.counts[:top] == sorted(r.counts[:top]) and r.counts[top:] == sorted(r.counts[top:], reverse=True)
    assert r.sims_total <= 30


def test_a_bent_tube_gets_short_rows_and_bends():
    tube = _tube(bend=1.4)
    seed = int(np.argmin(tube.V[:, 2]))
    t = GeoTarget(tube, seed, G, rounds="even")
    plain, bent = grow(t, passes=6), grow(t, passes=6, bend=2.0)
    assert bent.plan.turns and not plain.plan.turns
    assert not errors(check(parse(write(bent.pattern))))
    assert cost(bent, tube) < 0.8 * cost(plain, tube)
    assert grow(GeoTarget(_tube(), int(np.argmin(_tube().V[:, 2])), G, rounds="even"), passes=2, bend=2.0) is None


def test_even_rounds_end_together():
    """Rounds of an egg that is wider than it is deep: at equal distance from the start they end in a long
    slit, now in a ring."""
    egg = _egg(3.4, 2.0)
    seed = int(np.argmin(egg.V[:, 2]))
    for rounds, slit in (("distance", True), ("even", False)):
        t = GeoTarget(egg, seed, G, rounds=rounds)
        last = t.loop(t.D - 0.4)
        long, short = np.sort(np.linalg.svd(last - last.mean(axis=0))[1])[::-1][:2]
        assert (long > 2 * short) == slit
        assert np.allclose(girth(t, [0.5 * t.D])[0], loop_length(t.loop(0.5 * t.D)), rtol=0.03)


# ------------------------------------------------------------------ whole parts

def test_both_ears_are_made_and_a_nose_stays_on(tmp_path):
    """Ears are low, and used to be left on the head as bumps, or on one side only."""
    head = trimesh.creation.icosphere(subdivisions=4, radius=4.0)
    ears = [trimesh.creation.icosphere(subdivisions=3, radius=1.3).apply_translation([x, 0, 3.9]) for x in (2.4, -2.4)]
    nose = trimesh.creation.icosphere(subdivisions=3, radius=1.0).apply_translation([0, -3.75, -0.5])
    path = tmp_path / "bear.stl"
    trimesh.util.concatenate([head, *ears, nose]).export(path)
    P = prepare(path, G, height_cm=10, smooth="some")
    split = find_pieces(P, G)
    assert len(split.pieces) == 3
    body = next(p for p in split.pieces if p.tip is None).surf
    assert body.V[:, 1].min() < -4.2 * P.transform[1] < body.V[:, 1].max()  # the nose sticks out at the front
    a, b = [p.surf for p in split.pieces if p.tip is not None]
    assert a.area == pytest.approx(b.area, rel=0.02)


# ------------------------------------------------------------------ thin limbs are kept

def _fella(path):
    """An egg with thin arms, and thin legs on fat feet."""
    parts = [trimesh.creation.icosphere(subdivisions=4, radius=1.0)]
    parts[0].apply_scale([4.0, 3.4, 5.2])
    for s in (-1, 1):
        parts.append(trimesh.creation.cylinder(radius=0.42, segment=[[3 * s, 0, 0], [7.2 * s, 0, 0.6]], sections=20))
        parts.append(trimesh.creation.cylinder(radius=0.42, segment=[[1.9 * s, 0, -3], [1.9 * s, 0, -8]], sections=20))
        foot = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
        foot.apply_scale([0.9, 1.5, 0.8])
        foot.apply_translation([1.9 * s, -0.6, -8.2])
        parts.append(foot)
    trimesh.util.concatenate(parts).export(path)
    return path


@pytest.mark.parametrize("gauge", [Gauge(18, 20), Gauge(13.7, 15.2)])
@pytest.mark.parametrize("smooth", ["none", "some", "strong"])
def test_thin_arms_and_legs_are_made_thicker_not_left_out(tmp_path, gauge, smooth):
    P = prepare(_fella(tmp_path / "fella.stl"), gauge, height_cm=10, smooth=smooth)
    split = find_pieces(P, gauge)
    assert len(split.pieces) == 5 and not split.notes
    for j in split.joins:
        assert loop_length(j.loop) >= 5 * gauge.stitch_w_cm


def test_a_limb_too_thin_on_one_side_only_is_made_like_the_other(tmp_path, monkeypatch):
    from crochetgen import parts3d

    real, dropped = parts3d.limb_piece, []

    def one_missing(surf, limb, body, gauge):
        if not dropped and limb.tip[0] > 0:
            dropped.append(limb)
            return None
        return real(surf, limb, body, gauge)

    monkeypatch.setattr(parts3d, "limb_piece", one_missing)
    P = prepare(_fella(tmp_path / "fella.stl"), G, height_cm=14)
    split = find_pieces(P, G)
    assert dropped and len(split.pieces) == 5 and not split.notes
    x = sorted(float(j.loop[:, 0].mean()) - P.mirror[1] for j in split.joins)
    assert np.allclose(x, -np.array(x[::-1]), atol=0.05)  # as many on the left as on the right, in the same places
