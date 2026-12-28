"""Photos to stitches, seeing whether a picture is a photo, and limits per row."""

import io

import numpy as np
import pytest
from PIL import Image
from scipy import ndimage as ndi

from crochetgen import rows2d
from crochetgen.chart2d import Gauge, Yarn, cell_average_lab, make_chart
from crochetgen.color import rgb8_to_eye, rgb8_to_oklab
from crochetgen.make2d import make_2d
from crochetgen.rows2d import limit_row_changes, limit_row_colors
from crochetgen.shade2d import shade_palette
from crochetgen.style2d import picture_style
from tests.test_colors_edges import card, ring
from tests.test_drawing import cartoon

GAUGE = Gauge(16, 16)


def photo(size=(480, 360), seed=0) -> np.ndarray:
    """Like a photo: soft light, texture and a bit of camera noise. A brown animal on a dark
    ground, with a small green eye."""
    rng = np.random.default_rng(seed)
    w, h = size
    y, x = np.mgrid[:h, :w] / h
    light = 0.75 + 0.35 * np.sin(2.2 * x + 1.1 * y)
    fur = sum(ndi.gaussian_filter(rng.normal(size=(h, w)), s, mode="reflect") * s for s in (2, 5, 14))
    im = np.array([70, 58, 48]) * (light + 0.12 * fur)[..., None]
    body = ndi.gaussian_filter((np.hypot(x - 0.65, (y - 0.55) * 1.2) < 0.36).astype(float), 3)[..., None]
    im = im * (1 - body) + body * np.array([176, 128, 88]) * (light + 0.16 * fur)[..., None]
    eye = ndi.gaussian_filter((np.hypot(x - 0.62, y - 0.45) < 0.045).astype(float), 1.5)[..., None]
    im = im * (1 - eye) + eye * np.array([110, 170, 40])
    return np.clip(im + rng.normal(0, 3, im.shape), 0, 255).astype(np.uint8)


def nearest(image, chart) -> np.ndarray:
    """Every stitch simply the yarn nearest to its average colour."""
    lab = rgb8_to_oklab(np.array([p.rgb for p in chart.palette], dtype=float))
    target = cell_average_lab(image, chart.rows, chart.cols)
    return ((target[..., None, :] - lab) ** 2).sum(-1).argmin(-1)


def patches(grid) -> int:
    return sum(ndi.label(grid == c)[1] for c in np.unique(grid))


def changes(grid) -> int:
    return int((grid[:, 1:] != grid[:, :-1]).sum())


def damaged(image: np.ndarray, quality=45, noise=0.0) -> np.ndarray:
    a = image + np.random.default_rng(3).normal(0, noise, image.shape)
    f = io.BytesIO()
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(f, "JPEG", quality=quality)
    return np.asarray(Image.open(f).convert("RGB"))


# ------------------------------------------------------------------ drawing or photo

def test_sees_what_a_picture_is():
    drawing = np.asarray(cartoon())
    for image in (drawing, ring(), damaged(drawing), damaged(drawing, 80, noise=4)):
        assert picture_style("auto", image) == picture_style(None, image) == "drawing"
    for image in (photo(), damaged(photo()), photo((1200, 900))):
        assert picture_style("auto", image) == "photo"
    assert picture_style("photo", drawing) == "photo" and picture_style("drawing", photo()) == "drawing"


def test_plain_pictures_are_drawings():
    assert picture_style("auto", np.full((40, 50, 3), 90, np.uint8)) == "drawing"
    assert picture_style("auto", np.full((1, 1, 3), 90, np.uint8)) == "drawing"


def test_report_says_what_the_program_saw(tmp_path):
    path = tmp_path / "animal.png"
    Image.fromarray(photo()).save(path)
    seen = make_2d(path, "graphgan", cols=30, n_colors=4).report
    told = make_2d(path, "graphgan", cols=30, n_colors=4, style="photo").report
    assert "Picture type: photo" in seen and "Picture type: photo" in told
    assert len(seen) > len(told)  # (when it was not told, it says how to choose the other one)


# ------------------------------------------------------------------ photos

def test_photo_has_clean_areas_and_stays_close_to_the_picture():
    image = photo()
    chart = make_chart(image, GAUGE, cols=80, n_colors=6, style="photo", min_patch=1)
    plain = nearest(image, chart)
    assert patches(chart.grid) < 0.75 * patches(plain) and changes(chart.grid) < 0.75 * changes(plain)
    lab = rgb8_to_oklab(np.array([p.rgb for p in chart.palette], dtype=float))
    off = np.linalg.norm(lab[chart.grid] - chart.target_lab, axis=-1).mean()
    assert off < 1.25 * np.linalg.norm(lab[plain] - chart.target_lab, axis=-1).mean()


def test_small_clearly_different_colour_in_a_photo_gets_a_yarn():
    chart = make_chart(photo(), GAUGE, cols=80, n_colors=5, style="photo")
    r, c = round(0.45 * chart.rows), round(0.62 * chart.rows)
    red, green, blue = chart.palette[chart.grid[r, c]].rgb
    assert green > red + 20 and green > blue + 60


def test_no_yarn_for_the_soft_edge_of_a_detail():
    chart = make_chart(photo(), GAUGE, cols=80, n_colors=6, style="photo", min_patch=1)
    used = np.bincount(chart.grid.ravel())
    assert used.min() > 0.0025 * chart.grid.size  # (the green eye is the smallest)
    assert sum(p.rgb[1] > p.rgb[0] for p in chart.palette) == 1


def test_no_third_colour_along_an_edge():
    image = np.zeros((400, 400, 3), np.uint8)
    y, x = np.mgrid[:400, :400]
    image[:] = (235, 235, 230)
    image[y > 90 + 0.37 * x] = (30, 32, 40)
    image[:60, :120] = (130, 130, 132)  # a grey that is just what a stitch on the edge averages to
    chart = make_chart(image, GAUGE, cols=40, n_colors=3, style="photo")
    grey = min(range(3), key=lambda i: abs(sum(chart.palette[i].rgb) - 392))
    assert (chart.grid[:6, :12] == grey).all()
    assert (chart.grid == grey).sum() == 72


def test_photo_with_own_yarns():
    yarns = [Yarn("Coffee", (72, 56, 46)), Yarn("Camel", (178, 130, 90)), Yarn("Lime", (112, 168, 44)),
             Yarn("Sky", (120, 180, 230)), Yarn("Pink", (240, 150, 180)), Yarn("Chocolate", (45, 34, 28))]
    chart = make_chart(photo(), GAUGE, cols=60, n_colors=4, yarns=yarns, style="photo")
    names = {p.name for p in chart.palette}
    assert {"Coffee", "Camel", "Lime"} <= names and not names & {"Sky", "Pink"}
    assert {p.rgb for p in chart.palette} <= {y.rgb for y in yarns}


def test_shade_palette_gives_at_most_k_different_colours():
    eye = rgb8_to_eye(photo()[::4, ::4].reshape(-1, 3))
    for k in (1, 2, 7, 20):
        colours, _ = shade_palette(eye, np.ones(len(eye)), k)
        assert 1 <= len(colours) <= k
        gap = np.linalg.norm(colours[:, None] - colours[None], axis=-1) + np.eye(len(colours))
        assert gap.min() > 0.02


@pytest.mark.parametrize("shape", [(1, 1), (1, 40), (3, 200), (200, 3), (17, 23)])
def test_odd_photos_do_not_break(shape):
    image = np.random.default_rng(0).integers(0, 256, (*shape, 3), dtype=np.uint8)
    for cols in (1, 5, 30):
        chart = make_chart(image, GAUGE, cols=cols, n_colors=4, style="photo")
        assert chart.cols == cols and 1 <= len(chart.palette) <= 4


# ------------------------------------------------------------------ limits per row

def test_colours_per_row_without_stripes():
    image = photo()
    free = make_chart(image, GAUGE, cols=80, n_colors=8, style="photo")
    few = make_chart(image, GAUGE, cols=80, n_colors=8, style="photo", max_colors_per_row=3)
    assert max(len(set(row)) for row in few.letters().tolist()) <= 3

    def stripes(chart):  # borders between rows
        return int((chart.grid[1:] != chart.grid[:-1]).sum())
    assert stripes(few) <= 1.25 * stripes(free)


def test_row_limits_change_nothing_that_is_within_them():
    grid = make_chart(card(), GAUGE, cols=40, n_colors=5).grid
    eye = rgb8_to_eye(np.random.default_rng(0).integers(0, 256, (5, 3)).astype(np.uint8))
    assert (limit_row_colors(grid, eye, 5) == grid).all()
    assert (limit_row_changes(grid, eye, 40) == grid).all()


@pytest.mark.parametrize("k, most", [(5, 1), (6, 3), (26, 3), (26, 12)])
def test_row_limits_hold(k, most):
    rng = np.random.default_rng(k)
    eye = rgb8_to_eye(rng.integers(0, 256, (k, 3)).astype(np.uint8))
    grid = np.sort(rng.integers(0, k, (30, 50)), axis=1)
    out = limit_row_colors(grid, eye, most)
    assert max(len(set(r)) for r in out.tolist()) <= most
    out = limit_row_changes(grid, eye, most)
    assert changes(out[:, :]) <= most * 30 and (out[:, 1:] != out[:, :-1]).sum(axis=1).max() <= most
    for before, after in zip(grid.tolist(), out.tolist()):
        assert set(after) <= set(before)  # no yarn a row did not have


def test_too_many_sets_to_try_them_all(monkeypatch):
    rng = np.random.default_rng(2)
    eye = rgb8_to_eye(rng.integers(0, 256, (9, 3)).astype(np.uint8))
    grid = np.sort(rng.integers(0, 9, (40, 60)), axis=1)

    def wrong(out):
        return np.linalg.norm(eye[grid] - eye[out], axis=-1).sum()
    best = wrong(limit_row_colors(grid, eye, 3))
    monkeypatch.setattr(rows2d, "ALL_SETS", 10)
    assert wrong(limit_row_colors(grid, eye, 3)) < 1.1 * best
