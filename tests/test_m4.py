"""Milestone 4: amigurumi (round 3D) from shapes, profiles and meshes."""
import numpy as np
import pytest

from crochetgen import check, errors, parse
from crochetgen.amigurumi import _feasible, compare, make_amigurumi, plan_counts
from crochetgen.chart2d import Gauge
from crochetgen.cli import main
from crochetgen.make3d import DEFAULT_AMI_GAUGE, load_shape, make_3d
from crochetgen.profile3d import builtin, cylinder, egg, profile_from_mesh, read_profile, sphere
from crochetgen.rounds import pattern_from_counts
from crochetgen.simulate import simulate

G = DEFAULT_AMI_GAUGE


def _rule_ok(n):
    return all(b <= 2 * a and 2 * b >= a for a, b in zip(n, n[1:]))


def test_feasible_keeps_double_halve_rule_and_multiples_of_six():
    targets = np.array([3, 30, 50, 52, 40, 5, 2.0])
    for step in (1, 6):
        n = _feasible(targets, step)
        assert _rule_ok(n)
        assert min(n) >= (6 if step == 6 else 3)
        if step == 6:
            assert all(x % 6 == 0 for x in n) and n[0] == 6


def test_sphere_plan_is_symmetric_and_sized():
    p = sphere(8.0)
    counts, u = plan_counts(p, G, step=6)
    assert counts[0] == 6 and counts[-1] <= 12
    assert np.all(np.diff(u) > 0)
    widest = max(counts)
    assert abs(widest - np.pi * 8.0 / G.stitch_w_cm) <= 6  # equator circumference / stitch width
    assert counts == counts[::-1] or abs(len(counts) - 2 * counts.index(widest)) <= 3


def test_profiles_have_requested_size():
    e = egg(6, 8)
    assert e.height == pytest.approx(8, rel=1e-3) and 2 * e.max_radius == pytest.approx(6, rel=1e-3)
    c = cylinder(4, 8)
    assert c.closed and c.height == pytest.approx(8, rel=1e-3)
    with pytest.raises(ValueError):
        builtin("egg", width=5)


def test_simulator_converges_with_small_strain():
    counts = [6, 12, 18, 24, 30, 36, 36, 36, 36, 30, 24, 18, 12, 6]
    sim = simulate(pattern_from_counts(counts), G, closed=True)
    assert sim.converged
    assert 0.0 < sim.mean_strain < 0.12
    r, z = sim.profile()
    width = 2 * np.abs(r).max()
    # 36 stitches round at 18 st / 10 cm is 20 cm around: about 6.4 cm across
    assert width == pytest.approx(36 * G.stitch_w_cm / np.pi, rel=0.15)
    assert z.max() - z.min() > 2.0
    assert sim.to_obj().startswith(("v ", "#"))


def test_refinement_reaches_a_close_sphere():
    res = make_amigurumi(sphere(7.0), G, step=1, iterations=6)
    assert res.fit.score <= res.history[0][1].score + 1e-9
    assert abs(res.fit.width_err) < 0.06 and abs(res.fit.height_err) < 0.06
    assert res.fit.shape_err_mean < 0.03
    assert not errors(check(res.pattern))
    assert compare(res.target, res.sim).score == pytest.approx(res.fit.score, rel=1e-6)


def test_make_3d_writes_all_files_and_round_trips(tmp_path):
    out = tmp_path / "egg"
    r = make_3d(shape="egg", width_cm=5, height_cm=6, iterations=3, out_dir=out)
    for f in ("pattern.txt", "report.txt", "profile.png", "preview.png", "simulated.obj", "pattern.pdf"):
        assert (out / f).stat().st_size > 0
    p = parse(r.pattern_text)
    assert not errors(check(p))
    assert p.flat() == r.ami.pattern.flat()
    assert "stuff" in r.pattern_text.lower()
    assert "height" in r.report


def test_read_profile_adds_centre_for_flat_base(tmp_path):
    f = tmp_path / "vase.csv"
    f.write_text("# r, z\n2,0\n2.5,3\n1.5,6\n0,6.5\n", encoding="utf-8")
    p = read_profile(f)
    assert p.r[0] == 0 and p.closed and p.height == pytest.approx(6.5)


def _lathe(profile, axis_vec):
    import trimesh

    pts = np.c_[profile.r, profile.z]
    mesh = trimesh.creation.revolve(pts, sections=64)
    # revolve spins around z; rotate z onto the requested axis
    rot = trimesh.geometry.align_vectors([0, 0, 1], axis_vec)
    mesh.apply_transform(rot)
    return mesh


@pytest.mark.parametrize("axis_vec", [[0, 0, 1], [1, 1, 0]])
def test_profile_from_mesh_recovers_egg(tmp_path, axis_vec):
    target = egg(4, 6, n=80)
    path = tmp_path / "egg.stl"
    _lathe(target, np.array(axis_vec, float)).export(path)
    mp = profile_from_mesh(path)
    assert abs(abs(mp.axis @ (np.array(axis_vec) / np.linalg.norm(axis_vec))) - 1) < 1e-3
    assert mp.profile.height == pytest.approx(6, rel=0.03)
    assert 2 * mp.profile.max_radius == pytest.approx(4, rel=0.03)


def test_load_shape_scales_and_flips(tmp_path):
    f = tmp_path / "cone.csv"
    f.write_text("0,0\n3,0.1\n0,10\n", encoding="utf-8")
    p, _, name = load_shape(profile=f, height_cm=5)
    assert name == "cone" and p.height == pytest.approx(5, rel=1e-6)
    top, _, _ = load_shape(profile=f, height_cm=5, start="top")
    assert top.r[0] == pytest.approx(0) and top.z[0] == pytest.approx(0)
    assert top.max_radius == pytest.approx(p.max_radius) and top.height == pytest.approx(5, rel=1e-6)
    with pytest.raises(ValueError):
        load_shape(shape="sphere", profile=f)


def test_cli_ami(tmp_path, capsys):
    out = tmp_path / "ball"
    assert main(["ami", "--shape", "sphere", "--width-cm", "5", "--counts", "even",
                 "--iterations", "2", "--out", str(out)]) == 0
    text = (out / "pattern.txt").read_text(encoding="utf-8")
    assert "R1:" in text or "Magic ring" in text or "magic ring" in text
    assert not errors(check(parse(text)))
