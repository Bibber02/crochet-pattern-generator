"""Drawings to stitches: colours inside the lines, lines in place and even (drawing2d)."""

import io

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage as ndi

from crochetgen import drawing2d
from crochetgen.chart2d import Gauge, Yarn, _salience_distance, make_chart
from crochetgen.make2d import make_2d

SKY, CREAM, RED, INK = (120, 190, 230), (250, 245, 232), (220, 40, 40), (5, 5, 5)
G = Gauge(16, 16)


def cartoon(size=800, width=14, ss=3) -> Image.Image:
    """Flat colours with ink lines and soft (anti-aliased) edges: a cream blob with pointed tips
    (like a plume) and a red patch on blue, with a sloping line from side to side."""
    s = size * ss / 800
    im = Image.new("RGB", (size * ss, size * ss), SKY)
    d = ImageDraw.Draw(im)
    w = round(width * s * 1.0)

    def shape(pts, fill):
        pts = [(x * s, y * s) for x, y in pts]
        d.polygon(pts, fill=fill)
        d.line(pts + pts[:2], fill=INK, width=w, joint="curve")

    d.line([(0, 90 * s), (800 * s, 190 * s)], fill=INK, width=w)
    shape([(150, 600), (200, 330), (420, 260), (700, 250), (560, 340), (720, 380), (560, 470), (430, 640)], CREAM)
    shape([(260, 400), (400, 380), (420, 520), (280, 540)], RED)
    return im.resize((size, size), Image.Resampling.LANCZOS)


def sorted_picture(chart, image):
    """The picture in the chart's colours, to measure the chart against."""
    rgb, px, soft = drawing2d.resample(image, chart.rows, chart.cols)
    return drawing2d.sort_drawing(rgb, px, soft, drawing2d.find_blends(rgb, soft, px),
                                  [p.rgb for p in chart.palette], _salience_distance)


def colour(chart, rgb) -> int:
    d = [np.abs(np.subtract(p.rgb, rgb)).max() for p in chart.palette]
    assert min(d) < 30, [p.hex for p in chart.palette]
    return int(np.argmin(d))


@pytest.mark.parametrize("cols", [40, 57, 80, 111])
def test_colours_stay_inside_the_lines(cols):
    image = np.asarray(cartoon())
    chart = make_chart(image, Gauge(16, 18), cols=cols, n_colors=12)
    assert len(chart.palette) == 4  # the real colours, no edge blends or look-alikes
    assert chart.leaks == []
    assert drawing2d.outside_lines(chart.grid, sorted_picture(chart, image), 4) < 0.005
    # so each area is closed: filling from a corner of the sky never reaches the cream or the red
    ink = colour(chart, INK)
    for inner in (CREAM, RED):
        part = chart.grid == colour(chart, inner)
        beside = ndi.binary_dilation(part) & ~part
        touching = set(np.unique(chart.grid[beside]).tolist())
        assert touching == {ink}


def test_lines_are_even_and_in_place():
    # a gently sloping line 2.3 stitches thick: two in every column, centred on the line
    im = Image.new("RGB", (1600, 1600), SKY)
    ImageDraw.Draw(im).line([(-80, 584), (1680, 1016)], fill=INK, width=89)
    image = np.asarray(im.resize((800, 800), Image.Resampling.LANCZOS))
    chart = make_chart(image, G, cols=40, n_colors=3)
    line = chart.grid == colour(chart, INK)
    assert chart.line_width[1] == 2 and 2.1 < chart.line_width[0] < 2.5
    # (a slope of 2 wide is a little over 2 tall, so very rarely a column needs a third)
    assert (line.sum(axis=0) == 2).mean() > 0.9 and set(line.sum(axis=0).tolist()) <= {2, 3}, line.sum(axis=0)
    rows = np.arange(40)[:, None] + 0.5
    middle = (line * rows).sum(axis=0) / line.sum(axis=0)
    true = (584 + (np.arange(40) * 40 + 20 + 80) * (1016 - 584) / 1760) / 40
    assert np.abs(middle - true).max() < 0.65  # at most half a stitch, plus a calmer step


def test_hairlines_stay_whole():
    # 0.4 stitches thick: an average would fade it, a nearest pixel would break it up
    im = Image.new("RGB", (1200, 1200), CREAM)
    ImageDraw.Draw(im).ellipse([180, 180, 1020, 1020], outline=INK, width=12)
    chart = make_chart(np.asarray(im.resize((400, 400), Image.Resampling.LANCZOS)), G, cols=40, n_colors=3)
    line = chart.grid == colour(chart, INK)
    assert ndi.label(line, structure=np.ones((3, 3)))[1] == 1
    holes = ndi.label(~line)[1]
    assert holes == 2  # inside and outside, no gap in the ring
    assert not ndi.binary_erosion(line, structure=np.ones((2, 2))).any()  # one stitch wide


def test_lines_are_left_out_only_when_the_shapes_show_without_them():
    im = cartoon(width=12)
    small = make_chart(np.asarray(im), G, cols=18, n_colors=6)
    assert small.line_width[1] == 0  # 0.3 stitches: drawn one stitch wide they'd cover the picture
    assert all(sum(p.rgb) > 100 for p in small.palette)
    assert {colour(small, c) for c in (SKY, CREAM, RED)} == {0, 1, 2}
    # the same picture as black and white line art is nothing but lines: they have to stay
    grey = np.asarray(im.convert("L"))
    art = np.where(grey[..., None] < 50, 0, 255).astype(np.uint8).repeat(3, axis=-1)
    chart = make_chart(art, G, cols=18, n_colors=2)
    assert chart.line_width[1] == 1 and len(chart.palette) == 2
    assert 0.1 < (chart.grid == colour(chart, (0, 0, 0))).mean() < 0.6


def test_colour_between_close_lines_keeps_its_stitches():
    # two lines with a red strip of one stitch between them
    im = np.full((400, 400, 3), CREAM, dtype=np.uint8)
    im[:, 194:198] = im[:, 208:212] = INK
    im[:, 198:208] = RED
    chart = make_chart(im, G, cols=40, n_colors=4)
    red = chart.grid == colour(chart, RED)
    assert red.any(axis=1).mean() > 0.9


def test_soft_edges_are_not_a_colour():
    # white against black with a wide grey blur: the grey yarn is for grey areas, not for edges
    im = Image.new("RGB", (600, 600), (250, 250, 250))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 299, 600], fill=(10, 10, 10))
    d.rectangle([400, 400, 520, 520], fill=(130, 130, 130))
    image = np.asarray(im.filter(ImageFilter.GaussianBlur(3)))
    yarns = [Yarn("White", (250, 250, 250)), Yarn("Black", (10, 10, 10)), Yarn("Grey", (130, 130, 130))]
    chart = make_chart(image, G, cols=60, n_colors=3, yarns=yarns)
    grey = chart.grid == [p.name for p in chart.palette].index("Grey")
    assert grey[40:52, 40:52].mean() > 0.95
    assert grey.sum() <= 13 * 13  # only the square


def test_one_part_one_colour():
    # a bar whose colour lies halfway between two yarns, with a little shading along it, used to
    # come out as patches of both
    im = np.full((300, 600, 3), 250, dtype=np.uint8)
    im[100:200, 50:550] = np.linspace(112, 124, 500)[None, :, None]
    yarns = [Yarn("White", (250, 250, 250)), Yarn("Light", (150, 150, 150)), Yarn("Dark", (87, 87, 87))]
    chart = make_chart(im, G, cols=60, n_colors=3, yarns=yarns)
    bar = chart.grid[11:19, 6:54]
    assert len(np.unique(bar)) == 1


@pytest.mark.parametrize("damage", ["blur", "jpeg", "small", "noise"])
def test_a_poor_copy_gives_nearly_the_same_chart(damage):
    im = cartoon()
    good = make_chart(np.asarray(im), G, cols=60, n_colors=10)
    if damage == "blur":
        bad = im.filter(ImageFilter.GaussianBlur(2))
    elif damage == "jpeg":
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=30)
        bad = Image.open(buf).convert("RGB")
    elif damage == "small":
        bad = im.resize((200, 200), Image.Resampling.BOX)
    else:
        noise = np.random.default_rng(0).normal(0, 8, (800, 800, 3))
        bad = Image.fromarray(np.clip(np.asarray(im) + noise, 0, 255).astype(np.uint8))
    chart = make_chart(np.asarray(bad), G, cols=60, n_colors=10)
    assert len(chart.palette) == 4, [p.hex for p in chart.palette]
    assert chart.leaks == []
    to = np.array([colour(chart, p.rgb) for p in good.palette])
    assert (to[good.grid] != chart.grid).mean() < 0.02


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 10_000), st.integers(8, 45), st.integers(2, 12))
def test_never_a_leak(seed, cols, width):
    """Whatever the drawing and the size: two stitches with a line between them in the picture
    never touch in the chart."""
    rng = np.random.default_rng(seed)
    im = Image.new("RGB", (300, 260), SKY)
    d = ImageDraw.Draw(im)
    for k in range(5):
        x, y = rng.integers(0, 300), rng.integers(0, 260)
        w, h = rng.integers(20, 160, 2)
        fill = tuple(int(v) for v in (CREAM, RED, SKY, (90, 160, 90), (200, 160, 60))[k])
        d.ellipse([x - w // 2, y - h // 2, x + w // 2, y + h // 2], fill=fill, outline=INK, width=width)
    chart = make_chart(np.asarray(im), Gauge(16, 18), cols=cols, n_colors=8)
    assert chart.leaks == []
    assert 1 <= len(chart.palette) <= 8


@pytest.mark.parametrize("shape", [(1, 1), (3, 2), (2, 300), (300, 2)])
def test_odd_pictures_do_not_break(shape):
    rng = np.random.default_rng(1)
    image = rng.integers(0, 255, (*shape, 3)).astype(np.uint8)
    for cols in (1, 2, 7):
        chart = make_chart(image, G, cols=cols, n_colors=3)
        assert chart.cols == cols and chart.grid.max() < len(chart.palette)


def test_settling_keeps_lines_and_areas_whole():
    # a one-stitch diagonal line: a calmer edge may not eat it away
    ink = np.eye(12, dtype=int)
    labels = np.repeat(np.repeat(ink, 6, axis=0), 6, axis=1)
    drawing = drawing2d.Drawing(labels, 6, 1, (1.0, 1))
    grid = drawing2d.to_stitches(drawing, 2)
    assert (grid == ink).all()


def test_report_says_how_the_lines_came_out(tmp_path):
    path = tmp_path / "cartoon.png"
    cartoon(width=14).save(path)
    res = make_2d(path, "graphgan", cols=80, n_colors=6)
    assert "wide in the picture, drawn 1 wide" in res.report and "no colour runs across a line" in res.report
    res = make_2d(path, "graphgan", cols=16, n_colors=6)
    assert "left out" in res.report
    res = make_2d(path, "graphgan", cols=80, n_colors=6, style="photo")
    assert "Lines:" not in res.report
    # runs of at least four stitches cannot keep steep lines: the report says so
    res = make_2d(path, "graphgan", cols=80, n_colors=6, min_run=4)
    assert res.chart.leaks and "because of the limits" in res.report


def test_equal_eyes_come_out_equal():
    im = Image.new("RGB", (900, 700), (90, 200, 220))
    d = ImageDraw.Draw(im)
    for x, y in ((250, 300), (613, 307)):  # (not a whole number of stitches apart)
        d.ellipse([x - 47, y - 47, x + 47, y + 47], fill="white")
        d.ellipse([x - 21, y - 21, x + 21, y + 21], fill="black")
    chart = make_chart(np.asarray(im), Gauge(16, 16), cols=60, n_colors=3, style="drawing")
    for rgb in ((255, 255, 255), (0, 0, 0)):
        parts, n = ndi.label(chart.grid == colour(chart, rgb), np.ones((3, 3)))
        one, two = (parts[box] > 0 for box in ndi.find_objects(parts))
        assert n == 2 and one.shape == two.shape and (one == two).all()
        assert (one == one[:, ::-1]).all() and (one == one[::-1]).all()  # and round


@pytest.mark.parametrize("slope", [0.15, 0.4, 0.75, 1.0, 1.8])
def test_sloping_lines_are_one_stitch_wide(slope):
    im = Image.new("RGB", (1600, 1600), (240, 235, 225))
    d = ImageDraw.Draw(im)
    dx, dy = np.array([1, slope]) / np.hypot(1, slope) * 620
    d.line([(800 - dx, 800 - dy), (800 + dx, 800 + dy)], fill=(10, 10, 15), width=36)
    chart = make_chart(np.asarray(im.resize((800, 800), Image.Resampling.BOX)), Gauge(16, 16), cols=50, n_colors=2)
    line = chart.grid == colour(chart, (10, 10, 15))
    assert ndi.label(line, np.ones((3, 3)))[1] == 1  # whole ...
    across = line.sum(axis=0) if slope > 1 else line.sum(axis=1)
    along = line.sum(axis=1) if slope > 1 else line.sum(axis=0)
    assert set(along[along > 0].tolist()) == {1}  # ... never thicker in the direction it runs ...
    runs = across[across > 0][1:-1]
    assert runs.max() - runs.min() <= 1  # ... and in even steps
