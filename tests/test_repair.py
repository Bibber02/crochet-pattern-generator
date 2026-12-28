"""Open and broken models are made into one closed surface on load (no 3D program needed)."""
import numpy as np
import pytest
import trimesh

from crochetgen.app import jobs
from crochetgen.mesh3d import Surface, closest_points, load_surface
from crochetgen.repair3d import GUESS_ALERT, boundary_loops, make_closed, marching_tetrahedra, weld_cracks


def _closed(m):
    return m.is_watertight and m.is_winding_consistent and m.volume > 0


def _cut(mesh, keep_fn):
    keep = keep_fn(mesh.triangles_center)
    out = trimesh.Trimesh(mesh.vertices, mesh.faces[keep])
    out.remove_unreferenced_vertices()
    return out


@pytest.fixture(scope="module")
def ball():
    return trimesh.creation.icosphere(4, radius=3)


def test_open_tube_gets_both_ends_closed():
    tube = trimesh.creation.cylinder(radius=1, height=2, sections=24)
    open_tube = trimesh.Trimesh(tube.vertices, tube.faces[np.abs(tube.face_normals[:, 2]) < 0.5])
    out, rep = make_closed(open_tube)
    assert _closed(out) and rep.holes == 2 and not rep.rebuilt


def test_small_hole_is_patched_close_to_the_true_shape(ball):
    m = _cut(ball, lambda c: c[:, 2] < 2.8)  # a small cap off the top
    out, rep = make_closed(m)
    assert _closed(out) and rep.holes == 1
    r = np.linalg.norm(out.vertices, axis=1)
    assert np.abs(r - 3).max() < 0.03 * 3  # the patch follows the ball's curve
    assert out.volume == pytest.approx(ball.volume, rel=0.01)
    assert rep.guessed == pytest.approx(2 * np.pi * 3 * 0.2 / ball.area, rel=0.15)  # the cap's share
    assert not rep.big and not any(GUESS_ALERT in w for w in rep.messages())


def test_large_missing_part_is_closed_with_a_warning(ball):
    m = _cut(ball, lambda c: c[:, 2] < 0.5)  # nearly half the ball is missing
    out, rep = make_closed(m)
    assert _closed(out)
    assert rep.big and rep.guessed > 0.2
    alerts = [w for w in rep.messages() if GUESS_ALERT in w]
    assert len(alerts) == 1 and "%" in alerts[0]


def test_bean_cut_open_is_patched_accurately():
    bean = trimesh.creation.capsule(height=6, radius=1.6, count=[32, 32])
    tip = bean.vertices[bean.vertices[:, 2].argmax()]
    m = _cut(bean, lambda c: np.linalg.norm(c - tip, axis=1) > 1.2)
    out, rep = make_closed(m)
    assert _closed(out)
    patch = np.flatnonzero(np.linalg.norm(out.vertices - tip, axis=1) < 1.2)
    d, _ = closest_points(np.asarray(out.vertices)[patch], Surface(np.asarray(bean.vertices), np.asarray(bean.faces)))
    assert d.max() < 0.03 * bean.extents.max()  # the patch is within 3% of the model's size


def test_holes_that_share_a_corner_are_found_separately():
    # two triangles touching at one vertex: their rims meet there (a bow tie)
    F = np.array([[0, 1, 2], [0, 3, 4]])
    loops = boundary_loops(F)
    assert sorted(sorted(l) for l in loops) == [[0, 1, 2], [0, 3, 4]]


def test_cracks_are_welded_without_patches(ball):
    V = np.asarray(ball.vertices).copy()
    F = np.asarray(ball.faces)
    # duplicate the vertices of the top half and nudge them: a crack along the equator
    top = np.unique(F[ball.triangles_center[:, 2] > 0])
    copy = {int(v): len(V) + i for i, v in enumerate(top)}
    V = np.vstack([V, V[top] + 1e-7])
    F = F.copy()
    sel = ball.triangles_center[:, 2] > 0
    F[sel] = np.vectorize(copy.get)(F[sel])
    cracked = trimesh.Trimesh(V, F, process=False)
    assert not cracked.is_watertight
    welded, n = weld_cracks(cracked)
    assert n > 0 and welded.is_watertight


def test_tangled_faces_are_removed_and_the_gap_patched(ball):
    m = _cut(ball, lambda c: c[:, 2] < 2.6)
    a, b = m.faces[0][:2]
    V = np.vstack([m.vertices, [[0, 0, 0]]])
    F = np.vstack([m.faces, [[a, b, len(V) - 1]]])  # a fin: one edge now has three faces
    out, rep = make_closed(trimesh.Trimesh(V, F, process=False))
    assert _closed(out) and not rep.rebuilt
    assert out.volume == pytest.approx(ball.volume, rel=0.03)


def test_badly_tangled_open_model_is_rebuilt(ball):
    m = _cut(ball, lambda c: c[:, 2] < 2.6)
    pick = np.random.default_rng(0).choice(len(m.faces), size=len(m.faces) // 20, replace=False)
    tips = m.triangles_center[pick] - 0.3 * m.face_normals[pick]
    V = np.vstack([m.vertices, tips])
    F = np.vstack([m.faces, np.c_[m.faces[pick][:, :2], len(m.vertices) + np.arange(len(pick))]])
    out, rep = make_closed(trimesh.Trimesh(V, F, process=False))
    assert _closed(out) and rep.rebuilt
    assert out.volume == pytest.approx(ball.volume, rel=0.03)
    r = np.linalg.norm(out.vertices, axis=1)
    on_model = out.vertices[:, 2] < 2.3
    assert np.abs(r[on_model] - 3).max() < 0.01 * 3  # pulled back onto the model's own surface
    assert rep.guessed == pytest.approx(2 * np.pi * 3 * 0.4 / ball.area, rel=0.2)  # just the missing cap


def test_overlapping_parts_are_joined(tmp_path):
    body = trimesh.creation.icosphere(4, radius=2.0)
    head = trimesh.creation.icosphere(4, radius=1.4)
    head.apply_translation([0, 0, 2.6])
    f = tmp_path / "snowman.stl"
    trimesh.util.concatenate([body, head]).export(f)
    surf, (centre, scale) = load_surface(f)
    assert any("joined into one shape" in w for w in surf.warnings)
    assert not any("only the largest" in w for w in surf.warnings)
    m = trimesh.Trimesh(surf.V, surf.F, process=False)
    assert _closed(m)
    assert m.extents[2] == pytest.approx(2 + 2.6 + 1.4, rel=0.02)  # head and body both there
    assert m.volume < body.volume + head.volume  # the overlap is counted once


def test_separate_parts_far_apart_still_use_the_largest(tmp_path):
    a = trimesh.creation.icosphere(3, radius=2.0)
    b = trimesh.creation.icosphere(3, radius=1.0)
    b.apply_translation([10, 0, 0])
    f = tmp_path / "two.stl"
    trimesh.util.concatenate([a, b]).export(f)
    surf, _ = load_surface(f)
    assert any("only the largest was used" in w for w in surf.warnings)
    assert np.ptp(surf.V[:, 0]) == pytest.approx(4.0, rel=0.02)


def test_flat_sheet_is_refused_with_a_reason():
    sheet = trimesh.creation.box(extents=[4, 4, 0.01])
    sheet = trimesh.Trimesh(sheet.vertices, sheet.faces[sheet.face_normals[:, 2] > 0.5])  # one side only
    with pytest.raises(ValueError, match="does not enclose any space"):
        make_closed(sheet, rebuild=True)


def test_marching_tetrahedra_give_a_closed_surface():
    g = np.stack(np.mgrid[:24, :24, :24], axis=-1).astype(float)
    f = 8.0 - np.linalg.norm(g - 11.5, axis=-1)  # inside a ball of radius 8
    V, F = marching_tetrahedra(f, 0.0)
    m = trimesh.Trimesh(V, F, process=True)
    assert _closed(m)
    assert m.volume == pytest.approx(4 / 3 * np.pi * 8 ** 3, rel=0.03)


def test_open_model_file_end_to_end_and_the_app_alert(tmp_path):
    ball = trimesh.creation.icosphere(3, radius=3)
    _cut(ball, lambda c: c[:, 2] < 0.0).export(tmp_path / "bowl.stl")  # half a ball
    out = jobs.run_3d(jobs.Settings3D(model=str(tmp_path / "bowl.stl"), height_cm=6, effort="quick"),
                      tmp_path / "out", jobs=1)
    assert "\nR1: " in out.pattern_text and "fasten off" in out.pattern_text
    assert out.alerts and GUESS_ALERT in out.alerts[0]
    assert GUESS_ALERT in out.report  # also in the report's notes


def test_faces_turned_the_wrong_way_are_turned_back(ball):
    F = np.asarray(ball.faces).copy()
    F[::7] = F[::7, ::-1]
    out, rep = make_closed(trimesh.Trimesh(ball.vertices, F, process=False))
    assert _closed(out) and not rep.rebuilt and rep.guessed == 0
    assert out.volume == pytest.approx(ball.volume)
