"""Milestone 6: colours of a 3D model on the stitches."""
import numpy as np
import pytest
import trimesh
from PIL import Image

from crochetgen import check, errors, parse
from crochetgen.chart2d import Yarn
from crochetgen.cli import main
from crochetgen.make3d import make_3d
from crochetgen.mesh3d import load_surface
from crochetgen.paint3d import choose_palette, clean_rounds


def _striped_ball(path, axis=2):
    m = trimesh.creation.icosphere(subdivisions=4, radius=3.0)
    z = m.vertices[:, axis]
    rgb = np.where(z[:, None] > 1.0, [245, 240, 230], np.where(z[:, None] > -0.8, [200, 40, 40], [40, 70, 170]))
    m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=np.c_[rgb, np.full(len(rgb), 255)].astype(np.uint8))
    m.export(path)
    return path


@pytest.fixture(scope="module")
def striped(tmp_path_factory):
    return _striped_ball(tmp_path_factory.mktemp("col") / "ball.ply")


def test_vertex_colours_are_read_and_found(striped):
    surf, _ = load_surface(striped, height_cm=6)
    assert surf.paint is not None and surf.paint.kind == "vertex"
    # model is scaled from radius 3 to 6 cm tall: top is white, middle red, bottom blue
    rgb = surf.paint.colors_at(np.array([[0, 0, 3.0], [3.0, 0, 0], [0, 0, -3.0]]))
    assert rgb.tolist() == [[245, 240, 230], [200, 40, 40], [40, 70, 170]]


def test_texture_colours_are_read(tmp_path):
    s = trimesh.creation.uv_sphere(radius=3.0, count=[32, 32])
    lon = (np.arctan2(s.vertices[:, 1], s.vertices[:, 0]) / (2 * np.pi)) % 1.0
    uv = np.c_[lon, 1 - np.arccos(np.clip(s.vertices[:, 2] / 3, -1, 1)) / np.pi]
    img = np.zeros((64, 128, 3), np.uint8)
    img[:] = (240, 220, 120)
    img[:, 64:] = (40, 120, 60)
    s.visual = trimesh.visual.TextureVisuals(uv=uv, image=Image.fromarray(img))
    p = tmp_path / "tex.glb"
    s.export(p)
    surf, _ = load_surface(p, height_cm=6)
    assert surf.paint is not None and surf.paint.kind == "texture"
    rgb = surf.paint.colors_at(np.array([[0, 3.0, 0], [0, -3.0, 0]]))  # longitude 90 and 270 degrees
    assert rgb.tolist() == [[240, 220, 120], [40, 120, 60]]


def test_palette_from_yarns_and_by_itself():
    rgb = np.array([[250, 250, 250]] * 50 + [[200, 30, 30]] * 30 + [[30, 30, 200]] * 20, np.uint8)
    pal, lab = choose_palette(rgb)
    assert len(pal.letters) == 3 and np.bincount(lab).tolist() == [50, 30, 20]
    yarns = [Yarn("Cream", (245, 240, 225)), Yarn("Cherry", (192, 57, 43)), Yarn("Navy", (31, 42, 85)),
             Yarn("Grass", (63, 154, 72))]
    pal, lab = choose_palette(rgb, yarns=yarns)
    assert pal.names == ["Cream", "Cherry", "Navy"]
    pal, lab = choose_palette(rgb, n_colors=2, yarns=yarns)
    assert pal.names == ["Cream", "Cherry"] and set(lab.tolist()) == {0, 1}


def test_clean_rounds_removes_lone_stitches_and_snaps_stripes():
    rounds = [np.zeros(12, int), np.array([0] * 5 + [1] + [0] * 6), np.array([0] * 8 + [1] * 4),
              np.ones(12, int)]
    out = clean_rounds(rounds)
    assert (out[1] == 0).all()  # a lone stitch of another colour is gone
    # round 3 only moves from colour 0 to colour 1: it is worked all in its main colour
    assert len(np.unique(out[2])) == 1


def test_striped_ball_becomes_stripes(striped, tmp_path):
    out = tmp_path / "out"
    res = make_3d(mesh=striped, height_cm=6, effort="quick", iterations=3, out_dir=out)
    pat = res.ami.pattern
    assert len(pat.colors) == 3
    # it starts at one of the coloured ends, so every round is a single colour
    for row in pat.rows:
        cols = [c for _, c in row.stitches() if c is not None]
        assert len(set(cols)) <= 1
    assert (out / "colors.png").exists()
    text = (out / "pattern.txt").read_text(encoding="utf-8")
    assert "[B]" in text and "[C]" in text
    assert not errors(check(parse(text)))
    assert res.painted.error < 5


def test_colours_can_be_ignored(striped):
    res = make_3d(mesh=striped, height_cm=6, effort="quick", iterations=2, colors=0)
    assert not res.ami.pattern.colors and res.painted is None


def test_cli_with_yarn_list(striped, tmp_path, capsys):
    yarns = tmp_path / "yarns.txt"
    yarns.write_text("Cream #f5ecd7\nCherry #c0392b\nNavy #1f2a55\n", encoding="utf-8")
    out = tmp_path / "cli"
    code = main(["ami", "--mesh", str(striped), "--height-cm", "6", "--effort", "quick", "--iterations", "2",
                 "--yarns", str(yarns), "--quiet", "--out", str(out)])
    assert code == 0
    text = (out / "pattern.txt").read_text(encoding="utf-8")
    assert "Colors:" in text and "Cherry" in text and "Navy" in text


def test_yarn_per_colour_and_advice_on_a_coloured_model(striped):
    from crochetgen.yarn import YarnSetup

    yarns = [Yarn("Cream", (245, 236, 215)), Yarn("Cherry", (192, 57, 43)), Yarn("Grass", (63, 154, 72))]
    res = make_3d(mesh=striped, height_cm=6, effort="quick", iterations=2, yarns=yarns,
                  yarn_setup=YarnSetup(weight="dk", hook_mm=3))
    rep = res.report
    assert "Yarn to buy" in rep and "Cherry" in rep.split("Yarn to buy")[1].split("Ideal colours")[0]
    assert "Ideal colours for this piece" in rep
    assert "Best yarn to add" in rep and "blue" in rep.split("Best yarn to add")[1].splitlines()[0]
