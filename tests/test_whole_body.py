"""The body of a toy with parts stuck on is made whole, without the stumps the cuts leave."""
import numpy as np
import trimesh

from crochetgen.chart2d import Gauge
from crochetgen.mesh3d import Surface, surface_distance
from crochetgen.prepare3d import find_pieces, prepare


def _egg(sub=3):
    m = trimesh.creation.icosphere(subdivisions=sub)
    V = m.vertices.copy()
    z = V[:, 2]
    V[:, 0] *= 3.5 * (1 - 0.12 * z)
    V[:, 1] *= 3.2 * (1 - 0.12 * z)
    V[:, 2] *= 5.0
    return trimesh.Trimesh(V, m.faces)


def _limb(a, b, r):
    a, b = np.array(a, float), np.array(b, float)
    d = b - a
    c = trimesh.creation.capsule(height=float(np.linalg.norm(d)), radius=r, count=[16, 16])
    c.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], d / np.linalg.norm(d)))
    c.apply_translation((a + b) / 2)
    return c


def test_body_comes_out_an_egg_not_a_potato(tmp_path):
    """An egg with two arms and two legs, as separate overlapping shapes (as modelled)."""
    parts = [_egg(), _limb([2.6, 0, 0.5], [5.2, 0, -1.8], 0.9), _limb([-2.6, 0, 0.5], [-5.2, 0, -1.8], 0.9),
             _limb([1.5, 0, -4.0], [1.7, 0, -6.5], 1.0), _limb([-1.5, 0, -4.0], [-1.7, 0, -6.5], 1.0)]
    path = tmp_path / "fella.stl"
    trimesh.util.concatenate(parts).export(path)
    g = Gauge(20, 22)
    P = prepare(path, g, height_cm=15, smooth="some")
    split = find_pieces(P, g)
    assert len(split.pieces) == 5
    body = next(p for p in split.pieces if p.tip is None).surf
    c, s = P.transform
    egg = _egg()
    true = Surface((egg.vertices - c) * s, np.asarray(egg.faces))
    d = surface_distance(body.V, true)
    # cut and patched, the body kept stumps up to 8.6 mm high; made whole, it stays within a few mm
    assert d.max() < 0.45 and d.mean() < 0.1
    # every part ends in a straight round, whose middle is where it meets the body: a crocheter's arm
    # has a flat end, and the seam follows the body (a slanted end took rows of uneven shaping)
    for j in split.joins:
        middle = j.loop.mean(axis=0)
        flat = np.linalg.svd(j.loop - middle, full_matrices=False)[2][2]
        assert np.abs((j.loop - middle) @ flat).max() < 0.15
        assert surface_distance(middle[None], split.pieces[j.parent].surf)[0] < 0.4


def test_symmetric_model_gives_matching_left_and_right_parts(tmp_path):
    """Arms resting against the sides of a symmetric body: cut one after the other, they used to
    come out different (41 and 56 cm2 here), so they got two different patterns."""
    parts = [_egg(), _limb([3.2, 0, 0.8], [3.9, 0, -2.5], 0.8), _limb([-3.2, 0, 0.8], [-3.9, 0, -2.5], 0.8),
             _limb([1.5, 0, -4.0], [1.7, 0, -6.5], 1.0), _limb([-1.5, 0, -4.0], [-1.7, 0, -6.5], 1.0)]
    path = tmp_path / "hugging.stl"
    trimesh.util.concatenate(parts).export(path)
    g = Gauge(20, 22)
    P = prepare(path, g, height_cm=15, smooth="some")
    assert P.mirror is not None and P.mirror[0] == 0
    split = find_pieces(P, g)
    sides = sorted(p.surf.area for p in split.pieces if p.tip is not None)
    assert len(sides) == 4
    assert np.isclose(sides[0], sides[1]) and np.isclose(sides[2], sides[3])


def test_front_legs_end_at_the_body_and_the_head_stays(tmp_path):
    """An animal on four legs, its head above the front ones. The head was taken for the upper end of the front
    legs: they ran up through it, and it was wiped off the body."""
    body, head = trimesh.creation.icosphere(subdivisions=3), trimesh.creation.icosphere(subdivisions=3)
    body.apply_scale([3.2, 4.4, 3.2])
    head.apply_scale(2.5)
    head.apply_translation([0, -4.7, 2.2])
    legs = [_limb([x, y, -1.6], [x, y, -5.2], 1.2) for x in (-1.9, 1.9) for y in (-2.4, 2.5)]
    nose = _limb([0, -6.5, 1.8], [0, -8.4, -2.5], 0.8)
    path = tmp_path / "animal.stl"
    trimesh.util.concatenate([body, head, nose, *legs]).export(path)
    g = Gauge(20, 22)
    P = prepare(path, g, height_cm=11.1, smooth="some")
    split = find_pieces(P, g)
    made = [(p, next(j for j in split.joins if j.child == i)) for i, p in enumerate(split.pieces)
            if p.label.startswith("leg")]
    assert len(made) == 4
    long = [j.child_level for _, j in made]
    assert max(long) < 1.3 * min(long)
    assert len({j.parent for _, j in made}) == 1 and split.pieces[made[0][1].parent].label == "body"
    top = (np.array([[0, -4.7, 4.7]]) - P.transform[0]) * P.transform[1]
    assert min(surface_distance(top, p.surf)[0] for p in split.pieces) < 0.4


def test_lopsided_model_is_left_as_it_is():
    from crochetgen.prepare3d import Grid, symmetrize

    inside = np.zeros((30, 30, 30), dtype=bool)
    inside[5:25, 5:25, 5:25] = True
    inside[20:29, 17:27, 12:18] = True  # a bump off to one side, both ways
    grid, axis, _ = symmetrize(Grid(inside, np.zeros(3), 0.1))
    assert axis is None and (grid.inside == inside).all()


def test_a_small_nose_stays_on_the_body(tmp_path):
    """A nose three rounds high is shaped into the body, not made and sewn on; the arms and legs
    are still made on their own."""
    nose = trimesh.creation.icosphere(subdivisions=2, radius=0.6)
    nose.apply_translation([0, -3.1, 1.0])
    parts = [_egg(), nose, _limb([2.6, 0, 0.5], [5.2, 0, -1.8], 0.9), _limb([-2.6, 0, 0.5], [-5.2, 0, -1.8], 0.9),
             _limb([1.5, 0, -4.0], [1.7, 0, -6.5], 1.0), _limb([-1.5, 0, -4.0], [-1.7, 0, -6.5], 1.0)]
    path = tmp_path / "nose.stl"
    trimesh.util.concatenate(parts).export(path)
    g = Gauge(20, 22)
    P = prepare(path, g, height_cm=15, smooth="some")
    notes = []
    split = find_pieces(P, g, log=notes.append)
    assert len(split.pieces) == 5
    assert any("kept a bump" in n for n in notes)
    body = next(p for p in split.pieces if p.tip is None).surf
    c, s = P.transform
    tip = (np.array([0, -3.7, 1.0]) - c) * s  # the nose still sticks out of the body
    assert np.linalg.norm(body.V - tip, axis=1).min() < 0.5


def test_a_head_is_sewn_onto_the_neck_not_built_into_the_body(tmp_path):
    """A head on a neck: the body is rebuilt under the legs, but it keeps its neck, and the head
    stays a piece of its own rather than also being part of the new body."""
    head = trimesh.creation.icosphere(subdivisions=3, radius=2.6)
    head.apply_translation([0, 0, 7.6])
    neck = _limb([0, 0, 3.5], [0, 0, 5.8], 1.5)
    parts = [_egg(), neck, head, _limb([1.5, 0, -4.0], [1.7, 0, -6.5], 1.0),
             _limb([-1.5, 0, -4.0], [-1.7, 0, -6.5], 1.0)]
    path = tmp_path / "doll.stl"
    trimesh.util.concatenate(parts).export(path)
    g = Gauge(20, 22)
    P = prepare(path, g, height_cm=18, smooth="some")
    split = find_pieces(P, g)
    necks = [j for j in split.joins if j.neck]
    assert len(necks) == 1
    head_piece = split.pieces[necks[0].child].surf
    body = next(p for p in split.pieces if p.tip is None).surf
    up = np.argmax(np.ptp(P.surf.V, axis=0))  # the model's long axis
    sign = 1 if head_piece.V[:, up].mean() > body.V[:, up].mean() else -1
    seam = float(np.mean(necks[0].loop[:, up] * sign))
    top = float((body.V[:, up] * sign).max())
    assert top < seam + 1.0  # the body ends at the neck (in a closed, rounded top), not over the head
    assert top > seam - 0.5  # and keeps the neck up to there
