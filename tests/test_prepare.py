"""Preparing a 3D model for crochet: rebuilding it from loose parts, and finding its limbs."""
import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")

from crochetgen.chart2d import Gauge  # noqa: E402
from crochetgen.prepare3d import _pinched, find_pieces, limb_parts, prepare, surface_nets  # noqa: E402

GAUGE = Gauge(22, 25)


def test_surface_nets_closed_and_outward():
    g = np.stack(np.meshgrid(*[np.arange(-12, 13)] * 3, indexing="ij"), -1).astype(float)
    d = np.linalg.norm(g * [1, 1.3, 0.8], axis=-1) - 9
    V, F = surface_nets(d, np.zeros(3), 1.0)
    m = trimesh.Trimesh(V, F, process=True)
    assert m.is_watertight and m.is_winding_consistent
    assert m.volume == pytest.approx(4 / 3 * np.pi * 9 ** 3 / 1.3 / 0.8, rel=0.05)  # outward, right size
    assert len(_pinched(F)) == 0


def _animal(path, gap=0.0):
    """A four-legged animal the way models often come: overlapping parts, not joined, and paws
    floating a hair below the legs."""
    parts = [trimesh.creation.capsule(height=5.0, radius=1.3, count=[24, 24])]
    parts[0].apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    parts[0].apply_translation([0, 0, 3.0])
    for x in (-0.7, 0.7):
        for y in (-2.0, 2.0):
            leg = trimesh.creation.capsule(height=2.2, radius=0.45, count=[16, 16])
            leg.apply_translation([x, y, 1.4])
            paw = trimesh.creation.icosphere(subdivisions=2, radius=0.5)
            paw.apply_translation([x, y - 0.1, 0.0 - gap])
            parts += [leg, paw]
    tail = trimesh.creation.cylinder(radius=0.32, segment=[[0, 3.0, 3.2], [0, 5.4, 5.6]], sections=16)
    parts.append(tail)
    trimesh.util.concatenate(parts).export(path)
    return str(path)


def test_loose_parts_become_one_closed_shape(tmp_path):
    P = prepare(_animal(tmp_path / "animal.stl", gap=0.02), GAUGE, height_cm=10)
    m = trimesh.Trimesh(P.surf.V, P.surf.F, process=False)
    assert m.is_watertight and m.euler_number == 2  # one ball-like surface, no handles
    assert P.surf.V[:, 2].min() < P.from_file([0, 0, 0.0])[2] - 0.2  # the floating paws were kept
    assert np.allclose(P.to_file(P.from_file([1.0, 2.0, 3.0])), [1, 2, 3])
    assert len(P.surf.V) < 20_000  # a few points per stitch, not millions


def test_legs_and_tail_are_separate_pieces(tmp_path):
    P = prepare(_animal(tmp_path / "animal.stl"), GAUGE, height_cm=10)
    assert len(limb_parts(P.surf, P.grid, GAUGE)) == 5
    split = find_pieces(P, GAUGE)
    labels = sorted(p.label for p in split.pieces)
    assert labels.count("body") == 1 and labels.count("tail") == 1
    legs = [lab for lab in labels if lab.startswith("leg")]
    assert sorted(legs) == ["leg (back, left)", "leg (back, right)", "leg (front, left)", "leg (front, right)"]


def test_thin_parts_are_made_fuller(tmp_path):
    from crochetgen.prepare3d import MIN_TUBE

    body = trimesh.creation.icosphere(subdivisions=3, radius=2.0)
    whisker = trimesh.creation.cylinder(radius=0.05, height=3.0)
    whisker.apply_translation([0, 0, 3.0])
    trimesh.util.concatenate([body, whisker]).export(tmp_path / "w.stl")
    P = prepare(tmp_path / "w.stl", GAUGE, width_cm=4)
    top = P.surf.V[P.surf.V[:, 2] > P.surf.V[:, 2].max() - 1.0]
    across = np.ptp(top[:, 0])
    assert across > 0.6 * MIN_TUBE * GAUGE.stitch_w_cm  # about as thick as a 6-stitch tube now
