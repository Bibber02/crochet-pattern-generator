import re

import numpy as np
import pytest
from PIL import Image, ImageDraw

from crochetgen import check, errors, parse, write
from crochetgen.chart2d import Gauge, limit_row_changes, make_chart, make_filet_chart, otsu_threshold
from crochetgen.color import rgb8_to_eye
from crochetgen.make2d import YarnUse, make_2d
from crochetgen.pattern import RowKind
from crochetgen.patterns2d import (Hand, check_filet, filet_rows, filet_text, tapestry_pattern,
                                   tapestry_rows)

from tests.test_2d import scene


def _save(tmp_path, arr, name="img.png"):
    p = tmp_path / name
    Image.fromarray(arr).save(p)
    return p


def test_tapestry_limits_colours_per_row_and_round_trips():
    chart = make_chart(scene(), Gauge(16, 18), cols=60, n_colors=6, max_colors_per_row=2)
    assert max(len(set(r)) for r in chart.letters().tolist()) <= 2
    p = tapestry_pattern(chart)
    assert not errors(check(p))
    text = write(p)
    assert "# carry" in text
    assert parse(text).flat() == p.flat()


def test_tapestry_in_the_round_is_a_tube_worked_one_way():
    chart = make_chart(scene(), Gauge(16, 18), cols=30, n_colors=4)
    p = tapestry_pattern(chart, in_round=True)
    assert p.rows[0].kind is RowKind.CHAIN_RING and p.in_the_round
    assert all(r.kind is RowKind.ROUND for r in p.rows[1:])
    assert not errors(check(p))
    text = write(p)
    assert "join with sl st into a ring" in text
    q = parse(text)
    assert q.in_the_round and q.flat() == p.flat()
    letters = chart.letters()[::-1]
    rounds = tapestry_rows(chart, Hand.RIGHT, in_round=True)
    assert rounds[1] == list(letters[1][::-1])  # round 2 also right to left


def test_lean_correction_shifts_each_round():
    chart = make_chart(scene(), Gauge(16, 18), cols=30, n_colors=4)
    letters = chart.letters()[::-1]
    rounds = tapestry_rows(chart, Hand.LEFT, in_round=True, lean=1.0)
    for k in range(5):
        assert rounds[k] == list(np.roll(letters[k], k))


def test_limit_row_changes():
    rng = np.random.default_rng(0)
    pal = rgb8_to_eye(np.array([(255, 255, 255), (0, 0, 0), (200, 0, 0)], dtype=np.uint8))
    grid = rng.integers(0, 3, size=(6, 40))
    out = limit_row_changes(grid, pal, 5)
    assert ((out[:, 1:] != out[:, :-1]).sum(axis=1) <= 5).all()


def test_filet_of_a_drawing_is_line_art():
    # grey and dark blue are both dark: without its lines this would be one filled shape
    im = Image.new("RGB", (400, 400), "white")
    d = ImageDraw.Draw(im)
    d.ellipse([40, 40, 360, 360], fill=(120, 120, 125), outline="black", width=12)
    d.ellipse([140, 140, 260, 260], fill=(60, 80, 150), outline="black", width=12)
    filled = make_filet_chart(np.asarray(im), Gauge(4, 4), cols=40).letters() == "X"
    assert not filled[20, 20] and not filled[20, 8]  # both shapes are open ...
    from scipy import ndimage as ndi

    assert ndi.label(filled, np.ones((3, 3)))[1] == 2  # ... inside two whole rings
    assert ndi.label(~filled)[1] == 3
    shadow = make_filet_chart(np.asarray(im), Gauge(4, 4), cols=40, style="photo").letters() == "X"
    assert shadow[20, 20] and shadow[20, 8]


@pytest.mark.parametrize("cols", [8, 30])
def test_filet_of_a_picture_without_lines_is_dark_and_light(cols):
    letters = make_filet_chart(scene(), Gauge(4, 4), cols=cols).letters()
    assert (letters[0] == "O").all() and (letters[-1] == "X").all()  # the sky open, the grass filled


def test_otsu_splits_two_groups():
    v = np.r_[np.full(50, 0.2), np.full(50, 0.8)]
    assert 0.2 < otsu_threshold(v) < 0.8


def test_filet_dark_shape_becomes_blocks():
    im = Image.new("RGB", (200, 200), "white")
    ImageDraw.Draw(im).rectangle([50, 50, 150, 150], fill="black")
    chart = make_filet_chart(np.asarray(im), Gauge(4, 4), cols=20)
    letters = chart.letters()
    assert letters[10, 10] == "X" and letters[0, 0] == "O"
    inv = make_filet_chart(np.asarray(im), Gauge(4, 4), cols=20, invert=True)
    assert inv.letters()[10, 10] == "O"
    rows = filet_rows(chart)
    assert check_filet(rows, chart.cols) == []
    text = filet_text(chart)
    assert f"Foundation: ch {3 * 20 + 3}." in text
    assert "8th ch from hook" in text  # bottom-right square is open


def test_yarn_metres_include_carried_strands_for_tapestry(tmp_path):
    img = _save(tmp_path, scene())
    yarn = YarnUse.from_swatch(400, 1500, spare_pct=10)
    g = make_2d(img, "graphgan", cols=40, yarn=yarn, pdf=False)
    t = make_2d(img, "tapestry", cols=40, yarn=yarn, max_colors_per_row=6, pdf=False)
    counts = g.chart.counts()
    for k, n in counts.items():
        assert abs(g.yarn_m[k] - n * 3.75 * 1.1 / 100) < 1e-9
    assert sum(t.yarn_m.values()) > sum(g.yarn_m.values())


def test_all_techniques_write_checked_files_and_pdf(tmp_path):
    img = _save(tmp_path, scene())
    for tech in ("graphgan", "c2c", "tapestry", "tapestry-round", "filet"):
        out = tmp_path / tech
        res = make_2d(img, tech, cols=24, out_dir=out)
        assert res.problems == [], tech
        pdf = (out / "pattern.pdf").read_bytes()
        assert pdf.startswith(b"%PDF")
        assert len(re.findall(rb"/Type\s*/Page\b", pdf)) >= 3  # summary, chart, instructions
        assert "every row adds up" in (out / "report.txt").read_text()


def test_big_chart_is_split_over_pages(tmp_path):
    img = _save(tmp_path, scene())
    out = tmp_path / "big"
    make_2d(img, "graphgan", cols=150, out_dir=out)
    pdf = (out / "pattern.pdf").read_bytes()
    assert len(re.findall(rb"/Type\s*/Page\b", pdf)) >= 5
