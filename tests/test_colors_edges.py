"""Colour choice that keeps small distinct colours, picture styles, and smooth edges."""

import numpy as np
import pytest
from PIL import Image, ImageDraw

from crochetgen import check, errors, parse, write
from crochetgen.chart2d import Gauge, Yarn, assign_cells, make_chart, salient_palette
from crochetgen.cli import main
from crochetgen.color import kmeans, rgb8_to_oklab
from crochetgen.edges2d import edge_offsets, stitch_keys, sub_row_error, sub_row_target
from crochetgen.make2d import make_2d
from crochetgen.patterns2d import graphgan_pattern

RED = (200, 30, 35)


def card() -> np.ndarray:
    """A drawing like the tarot card: big shaded sky and white areas, black outlines, and a
    small red cape (about 2% of the picture) that plain k-means drops."""
    w, h = 300, 400
    y = np.linspace(0, 1, h)[:, None, None]
    sky = (np.array([150, 195, 215]) * (1 - y) + np.array([185, 215, 225]) * y)
    im = Image.fromarray(np.broadcast_to(sky, (h, w, 3)).astype(np.uint8))
    d = ImageDraw.Draw(im)
    d.ellipse([20, 180, 280, 390], fill=(236, 226, 214), outline=(25, 20, 25), width=3)  # horse
    d.ellipse([60, 230, 200, 330], fill=(205, 192, 185), outline=(25, 20, 25), width=3)  # shading
    d.rectangle([120, 60, 180, 200], fill=(140, 140, 150), outline=(25, 20, 25), width=3)  # armour
    d.polygon([(180, 80), (230, 95), (215, 135)], fill=RED, outline=(25, 20, 25))  # cape
    d.ellipse([130, 30, 165, 62], fill=(225, 180, 150), outline=(25, 20, 25), width=2)  # face
    return np.asarray(im)


def _nearest_de(palette, rgb) -> float:
    lab = rgb8_to_oklab(np.array(rgb))
    return min(float(np.linalg.norm(rgb8_to_oklab(np.array(p.rgb)) - lab)) * 100 for p in palette)


def test_small_distinct_colour_survives_colour_reduction():
    img = card()
    chart = make_chart(img, Gauge(16, 16), cols=60, n_colors=5)
    assert _nearest_de(chart.palette, RED) < 8, [p.hex for p in chart.palette]
    # plain k-means on the same cells spends its colours on sky and horse shading instead
    lab = rgb8_to_oklab(img.reshape(-1, 3)[::7].astype(float))
    centres, _ = kmeans(lab, 5)
    red = rgb8_to_oklab(np.array(RED))
    assert np.linalg.norm(centres - red, axis=1).min() * 100 > 8


def test_yarn_list_keeps_the_accent_yarn():
    yarns = [Yarn("Sky", (160, 200, 220)), Yarn("Pale sky", (185, 215, 225)), Yarn("Cream", (236, 226, 214)),
             Yarn("Stone", (205, 192, 185)), Yarn("Black", (25, 20, 25)), Yarn("Cherry", (198, 35, 40)),
             Yarn("Grey", (140, 140, 150))]
    chart = make_chart(card(), Gauge(16, 16), cols=60, n_colors=5, yarns=yarns)
    assert "Cherry" in {p.name for p in chart.palette}


def test_fixed_candidates_are_returned_unchanged():
    pts = rgb8_to_oklab(np.array([[255, 255, 255]] * 50 + [[0, 0, 0]] * 50 + [[200, 30, 35]] * 3, dtype=float))
    cand = rgb8_to_oklab(np.array([[250, 250, 250], [10, 10, 10], [190, 40, 40], [120, 120, 120]], dtype=float))
    out, idx = salient_palette(pts, np.ones(len(pts)), 3, candidates=cand)
    assert sorted(idx) == [0, 1, 2]
    assert np.allclose(out, cand[idx])


def test_near_blacks_are_not_two_colours():
    pts = rgb8_to_oklab(np.array([[0, 0, 0]] * 300 + [[12, 6, 4]] * 300 + [[230, 110, 70]] * 40
                                 + [[240, 240, 235]] * 300, dtype=float))
    out, _ = salient_palette(pts, np.ones(len(pts)), 3)
    lab_orange = rgb8_to_oklab(np.array([230, 110, 70]))
    assert np.linalg.norm(out - lab_orange, axis=1).min() < 0.02  # orange kept, not a second black


def test_mixed_cells_take_the_colour_covering_most_of_them():
    # each 4x4 cell: 3 columns white, 1 column black (a thin outline); the average is grey,
    # and the closest palette colour to that grey is a mid red that is nowhere in the cell.
    fine = np.zeros((4, 8, 3))
    white, black, mid = (rgb8_to_oklab(np.array(c)) for c in [(255, 255, 255), (0, 0, 0), (190, 120, 120)])
    fine[:] = white
    fine[:, 3] = black
    fine[:, 7] = black
    pal = np.array([white, black, mid])
    assert (assign_cells(fine, pal, 1, 2) == 0).all()
    avg = fine.reshape(1, 4, 2, 4, 3).mean(axis=(1, 3))
    assert (np.linalg.norm(avg[..., None, :] - pal, axis=-1).argmin(-1) == 2).all()  # what averaging would do


def test_photo_style_places_colours_by_cell_average():
    img = card()
    photo = make_chart(img, Gauge(16, 16), cols=60, n_colors=6, style="photo", min_patch=1)
    lab = np.array([rgb8_to_oklab(np.array(p.rgb)) for p in photo.palette])
    nearest = np.linalg.norm(photo.target_lab[..., None, :] - lab, axis=-1).argmin(-1)
    # soft: each stitch is its average colour (up to rounding of the yarn colours to RGB)
    assert (photo.grid == nearest).mean() > 0.99
    drawing = make_chart(img, Gauge(16, 16), cols=60, n_colors=6, style="drawing", min_patch=1)
    lab = np.array([rgb8_to_oklab(np.array(p.rgb)) for p in drawing.palette])
    nearest = np.linalg.norm(drawing.target_lab[..., None, :] - lab, axis=-1).argmin(-1)
    assert (drawing.grid != nearest).mean() > 0.01  # crisp: outline stitches take their main colour
    with pytest.raises(ValueError):
        make_chart(img, Gauge(16, 16), cols=10, style="cartoonish")


# ------------------------------------------------------------------ smooth edges

def slope() -> np.ndarray:
    im = Image.new("RGB", (400, 400), (240, 240, 230))
    d = ImageDraw.Draw(im)
    d.polygon([(0, 400), (400, 170), (400, 400)], fill=(40, 60, 160))
    d.ellipse([80, 40, 260, 220], fill=(200, 40, 40))
    return np.asarray(im)


def test_smooth_edges_follow_the_outline_better():
    chart = make_chart(slope(), Gauge(15, 11), cols=30, n_colors=3, smooth_edges=True)
    before, after = chart.edge_error
    assert after < 0.85 * before
    off = chart.edge_offsets
    assert off.shape == (chart.rows + 1, chart.cols)
    assert set(np.unique(off)) <= {-1, 0, 1}
    assert (off[0] == 0).all() and (off[-1] == 0).all()  # straight bottom and top
    assert (off[:, 0] == 0).all() and (off[:, -1] == 0).all()  # straight sides
    assert (np.abs(np.diff(off, axis=0)) <= 1).all()  # only sc, hdc, dc
    kinds = chart.stitch_keys()
    assert set(np.unique(kinds.astype(str))) == {"sc", "hdc", "dc"}
    assert ((kinds == "sc").sum(axis=0) == (kinds == "dc").sum(axis=0)).all()  # each column evens out


def test_no_height_changes_where_nothing_changes():
    flat = np.full((100, 100, 3), 120, dtype=np.uint8)
    chart = make_chart(flat, Gauge(15, 11), cols=20, n_colors=2, smooth_edges=True)
    assert (chart.edge_offsets == 0).all()
    # a boundary exactly on a row line needs no help either
    two = np.zeros((90, 100, 3), dtype=np.uint8)
    two[45:] = 255
    grid = np.zeros((6, 10), dtype=int)
    grid[3:] = 1
    pal = np.array([rgb8_to_oklab(np.array(c)) for c in [(0, 0, 0), (255, 255, 255)]])
    sub = sub_row_target(two, 6, 10)
    off = edge_offsets(grid, pal, sub)
    assert (off == 0).all()
    assert sub_row_error(grid, pal, sub, off) == pytest.approx(sub_row_error(grid, pal, sub))


def test_stitch_keys_from_offsets():
    off = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]])  # bottom first: row 1 taller, row 2 shorter
    k = stitch_keys(off)
    assert k[:, 1].tolist() == ["sc", "dc"]  # picture orientation: top row first
    assert (k[:, [0, 2]] == "hdc").all()


def test_smooth_graphgan_pattern_checks_and_round_trips():
    chart = make_chart(slope(), Gauge(15, 11), cols=24, n_colors=3, smooth_edges=True)
    p = graphgan_pattern(chart)
    assert not errors(check(p))
    text = write(p)
    rows = [ln for ln in text.splitlines() if ln.startswith("Row ")]
    assert all("ch 2, turn" in ln for ln in rows[:-1])  # hdc rows: turning chain of 2
    q = parse(text)
    assert q.flat() == p.flat()
    worked = [s for row in p.rows[1:] for s, _ in row.stitches()]
    assert sorted(worked) == sorted(chart.stitch_keys().ravel().tolist())


def test_make_2d_smooth_edges(tmp_path):
    img = tmp_path / "slope.png"
    Image.fromarray(slope()).save(img)
    res = make_2d(img, "graphgan", cols=24, n_colors=3, smooth_edges=True, out_dir=tmp_path / "out", pdf=False)
    assert not res.problems
    assert res.chart.gauge == Gauge(15, 11)  # hdc rows: hdc gauge by default
    assert "Smooth edges:" in res.report and res.pattern_text.startswith("Smooth edges")
    svg = (tmp_path / "out" / "chart.svg").read_text()
    assert "polyline" in svg
    with pytest.raises(ValueError):
        make_2d(img, "c2c", cols=10, smooth_edges=True)


def test_cli_style_and_smooth_edges(tmp_path):
    img = tmp_path / "card.png"
    Image.fromarray(card()).save(img)
    out = tmp_path / "out"
    assert main(["chart", str(img), "--stitches", "30", "--colors", "5", "--style", "photo",
                 "--smooth-edges", "--no-pdf", "--out", str(out)]) == 0
    report = (out / "report.txt").read_text()
    assert "Picture style: photo" in report and "Smooth edges:" in report


# ------------------------------------------------------------------ outlines (drawing style)

def ring(width=4) -> np.ndarray:
    im = Image.new("RGB", (400, 400), (240, 235, 225))
    d = ImageDraw.Draw(im)
    d.ellipse([60, 60, 340, 340], fill=(200, 40, 40), outline=(20, 20, 25), width=width)
    return np.asarray(im)


def test_thin_outline_becomes_a_one_stitch_line():
    from scipy import ndimage as ndi

    from crochetgen.chart2d import find_outlines

    chart = make_chart(ring(), Gauge(16, 16), cols=40, n_colors=3)
    dark = min(chart.palette, key=lambda p: sum(p.rgb))
    assert sum(dark.rgb) < 120  # a 4-pixel line in 10-pixel stitches still gets its own yarn
    line = chart.grid == chart.palette.index(dark)
    # a closed ring, about as many stitches as the circle is long, and one stitch wide
    circumference = np.pi * 28  # diameter 280 px = 28 stitches
    assert 0.8 * circumference < line.sum() < 1.6 * circumference
    filled = ndi.binary_fill_holes(line)
    assert filled.sum() > line.sum() + 400  # it encloses the red inside
    assert not ndi.binary_erosion(line).any()  # never two stitches thick both ways
    # inside is red, outside is the background: the ink does not bleed into either
    red = min(chart.palette, key=lambda p: abs(p.rgb[0] - 200) + p.rgb[1])
    assert (chart.grid[18:22, 18:22] == chart.palette.index(red)).all()
    assert find_outlines(ring(), 40, 40) is not None


def test_no_outlines_in_flat_colour_or_photo_style():
    from crochetgen.chart2d import find_outlines

    flat = np.zeros((200, 200, 3), dtype=np.uint8)
    flat[:, :100] = (200, 40, 40)
    flat[:, 100:] = (40, 60, 160)
    assert find_outlines(flat, 20, 20) is None
    photo = make_chart(ring(), Gauge(16, 16), cols=40, n_colors=3, style="photo")
    assert len(photo.palette) <= 3  # no outline yarn: a hairline is only a blend in photo style


def test_at_most_n_colours_never_adds_look_alikes():
    """A flat cartoon with 4 colours and anti-aliased edges, asked for up to 12: the chart
    uses each real colour once, not near-duplicates or edge blends, and areas stay clean."""
    im = Image.new("RGB", (800, 800), (120, 190, 230))
    d = ImageDraw.Draw(im)
    d.ellipse([100, 100, 700, 700], fill=(250, 245, 232), outline=(5, 5, 5), width=12)
    d.rectangle([300, 300, 500, 500], fill=(220, 40, 40), outline=(5, 5, 5), width=12)
    big = im.resize((1600, 1600), Image.Resampling.NEAREST).resize((800, 800), Image.Resampling.LANCZOS)
    img = np.asarray(big)
    chart = make_chart(img, Gauge(16, 16), cols=80, n_colors=12)
    assert len(chart.palette) == 4, [p.hex for p in chart.palette]
    lab = np.array([rgb8_to_oklab(np.array(p.rgb)) for p in chart.palette])
    gaps = np.linalg.norm(lab[:, None] - lab[None], axis=-1) + np.eye(len(lab))
    assert gaps.min() > 0.05
    # inside the circle, away from the square, everything is the cream
    cream = int(np.argmax([sum(p.rgb) for p in chart.palette]))
    assert (chart.grid[14:24, 30:50] == cream).all()


def test_outline_uses_the_nearest_yarn():
    yarns = [Yarn("Cream", (240, 235, 225)), Yarn("Cherry", (200, 40, 40)), Yarn("Black", (15, 15, 20)),
             Yarn("Navy", (30, 40, 90))]
    chart = make_chart(ring(), Gauge(16, 16), cols=40, n_colors=3, yarns=yarns)
    assert {p.name for p in chart.palette} == {"Cream", "Cherry", "Black"}


def test_mid_grey_takes_a_grey_not_a_pale_blue():
    # the knight's crossguard: a grey between the dark and light grey yarns came out sky blue,
    # which is a hair closer in plain OKLab but clearly the wrong kind of colour
    pal = np.array([[0.778, -0.054, -0.070], [0.535, 0.0, 0.0], [0.817, 0.0, 0.0]])
    fine = np.full((4, 4, 3), [0.674, 0.0, 0.0])
    assert assign_cells(fine, pal, 1, 1, chroma_weight=1.0)[0, 0] == 0
    assert assign_cells(fine, pal, 1, 1, chroma_weight=1.5)[0, 0] in (1, 2)


def test_pixel_perfect_drops_doubled_corners():
    from crochetgen.chart2d import pixel_perfect
    m = np.zeros((5, 5), bool)
    m[2, 0:3] = True
    m[0:2, 2] = True  # an L: right, right, then up
    m[1, 3] = False
    out = pixel_perfect(m)
    assert not out[2, 2] and out[2, 1] and out[1, 2]  # the corner goes, the line still touches


def test_bold_outlines_are_even():
    # a gently sloping ink line about two stitches thick: every column of the chart shows
    # it exactly two stitches tall, not one here and three there
    from PIL import Image, ImageDraw
    from crochetgen.chart2d import find_outlines
    img = Image.new("RGB", (400, 400), (120, 190, 230))
    ImageDraw.Draw(img).line([(0, 150), (400, 250)], fill=(0, 0, 0), width=20)
    lines = find_outlines(np.asarray(img), 40, 40)
    assert lines is not None and lines.bold
    per_col = lines.stitches[:, 3:-3].sum(axis=0)
    assert (per_col == 2).all(), per_col
