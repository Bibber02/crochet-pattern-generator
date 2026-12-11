"""Milestone 6: branching models in separate pieces, with sewing instructions."""
import numpy as np
import pytest
import trimesh

from crochetgen import check, errors, parse
from crochetgen.assembly3d import AssemblyResult, twins
from crochetgen.geodesic3d import GeoTarget
from crochetgen.make3d import DEFAULT_AMI_GAUGE as G
from crochetgen.make3d import make_3d
from crochetgen.mesh3d import Surface, load_surface
from crochetgen.pieces3d import cap, cut_surface, genus, needs_split, split_model, tips


def _radial(fn, sub=4):
    m = trimesh.creation.icosphere(subdivisions=sub, radius=1.0)
    d = m.vertices / np.linalg.norm(m.vertices, axis=1, keepdims=True)
    return trimesh.Trimesh(d * fn(d)[:, None], m.faces)


def _ang(d, a):
    a = np.asarray(a, float) / np.linalg.norm(a)
    return np.arccos(np.clip(d @ a, -1, 1))


def _horns(d):
    return 2.5 + 2.5 * np.exp(-_ang(d, [0.6, 0, 1]) ** 2 / 0.06) + 2.5 * np.exp(-_ang(d, [-0.6, 0, 1]) ** 2 / 0.06)


@pytest.fixture(scope="module")
def horns(tmp_path_factory):
    p = tmp_path_factory.mktemp("m6") / "horns.stl"
    _radial(_horns, sub=5).export(p)
    return p


@pytest.fixture(scope="module")
def horns_split(horns):
    surf, _ = load_surface(horns, height_cm=8)
    return surf, split_model(surf, G)


def _closed(V, F) -> bool:
    return trimesh.Trimesh(V, F, process=False).is_watertight


def test_genus_and_ring_refused(tmp_path):
    torus = trimesh.creation.torus(major_radius=3, minor_radius=1)
    s = Surface(np.asarray(torus.vertices, float), np.asarray(torus.faces))
    assert genus(s) == 1
    ball = trimesh.creation.icosphere(3)
    assert genus(Surface(np.asarray(ball.vertices, float), np.asarray(ball.faces))) == 0
    with pytest.raises(ValueError, match="hole through"):
        split_model(s, G)


def test_cut_and_cap_make_two_closed_pieces():
    m = trimesh.creation.icosphere(subdivisions=4, radius=3.0)
    s = Surface(np.asarray(m.vertices, float), np.asarray(m.faces))
    phi = s.geodesic(int(np.argmin(s.V[:, 2])))
    (Va, Fa, la), (Vb, Fb, lb) = cut_surface(s, phi, 3.0)
    assert len(la) > 10 and len(lb) > 10
    # the opening lies on the distance line
    assert abs(np.linalg.norm(Va[la] - s.V[np.argmin(s.V[:, 2])], axis=1).mean() - 2 * 3 * np.sin(0.5)) < 0.1
    Va, Fa, ca = cap(Va, Fa, la, s.mean_edge())
    Vb, Fb, cb = cap(Vb, Fb, lb, s.mean_edge())
    assert _closed(Va, Fa) and _closed(Vb, Fb)
    # both keep pointing outward
    assert trimesh.Trimesh(Va, Fa, process=False).volume > 0 and trimesh.Trimesh(Vb, Fb, process=False).volume > 0
    # the caps continue the sphere instead of lying flat (a flat cap would come to 3 cos 1 = 1.6 cm
    # from the centre): they bulge outward
    assert np.linalg.norm(Vb[cb], axis=1).min() > 2.0


def test_tips_find_the_horns(horns):
    surf, _ = load_surface(horns, height_cm=8)
    found = surf.V[tips(surf, 0.2 * G.stitch_h_cm)]
    for sx in (1, -1):
        d = np.array([0.6 * sx, 0, 1]) / np.linalg.norm([0.6, 0, 1])
        assert min(np.arccos(np.clip(f @ d / np.linalg.norm(f), -1, 1)) for f in found) < 0.25


def test_split_horns_into_body_and_two_matching_parts(horns_split):
    surf, sp = horns_split
    assert needs_split(surf, G)
    assert len(sp.pieces) == 3 and len(sp.joins) == 2
    body = next(i for i, p in enumerate(sp.pieces) if p.tip is None)
    assert sp.pieces[body].label == "body"
    for j in sp.joins:
        assert j.parent == body
        assert j.child_level > 2 * G.stitch_h_cm
    for p in sp.pieces:
        assert _closed(p.surf.V, p.surf.F) and genus(p.surf) == 0
        # every piece can now be crocheted in rounds from its start
        if p.tip is not None:
            assert not GeoTarget(p.surf, p.tip, G).branches
    assert sorted(map(len, twins(sp))) == [1, 2]
    # the pieces together are the model plus two caps per join (one on each side of the cut)
    assert surf.area < sum(p.surf.area for p in sp.pieces) < 1.3 * surf.area


def test_round_models_stay_one_piece():
    m = trimesh.creation.icosphere(subdivisions=4, radius=3.0)
    assert not needs_split(Surface(np.asarray(m.vertices, float), np.asarray(m.faces)), G)


def test_thin_part_is_left_out_with_a_note(tmp_path):
    from crochetgen.geodesic3d import _small_part_notes

    nose = _radial(lambda d: 3 + 1.5 * np.exp(-_ang(d, [1, 0, 0]) ** 2 / 0.02), sub=5)
    p = tmp_path / "nose.stl"
    nose.export(p)
    surf, _ = load_surface(p, height_cm=7.5)
    t = GeoTarget(surf, int(np.argmin(surf.V[:, 1])), G)  # from the side: the rounds pass the nose
    assert not t.branches  # too thin to count as a branch
    notes = _small_part_notes(t, lambda c: ", ".join(f"{x:.1f}" for x in c))
    assert len(notes) == 1 and "too thin" in notes[0]


def test_pieces_end_to_end(horns, tmp_path):
    out = tmp_path / "horns_out"
    res = make_3d(mesh=horns, height_cm=8, effort="quick", iterations=3, out_dir=out)
    assert isinstance(res, AssemblyResult)
    assert [r.count for r in res.pieces] == [1, 2]
    assert "make 2" in res.pattern_text and "Assembly" in res.pattern_text
    assert len(res.placements) == 2
    body = res.pieces[0]
    for pl in res.placements:
        assert pl.parent == body.letter
        assert 1 <= pl.centre_round <= len(body.geo.counts)
        assert 1 <= pl.centre_stitch <= body.geo.counts[pl.centre_round - 1]
        assert pl.rounds[0] <= pl.centre_round <= pl.rounds[1]
    # the two horns sit in different places
    a, b = res.placements
    assert (a.centre_round, a.centre_stitch) != (b.centre_round, b.centre_stitch)
    for name in ("pattern.txt", "report.txt", "pattern.pdf", "assembly.png", "pieces/A.txt", "pieces/B.txt",
                 "pieces/A_compare.png"):
        assert (out / name).exists(), name
    for r in res.pieces:
        pat = parse((out / "pieces" / f"{r.letter}.txt").read_text(encoding="utf-8"))
        assert not errors(check(pat))


def test_one_piece_option_refuses_branches(horns):
    with pytest.raises(ValueError, match="branches"):
        make_3d(mesh=horns, height_cm=8, effort="quick", iterations=1, pieces="one")
