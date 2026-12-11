import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from PIL import Image, ImageDraw

from crochetgen import check, errors, parse, write
from crochetgen.chart2d import Gauge, Yarn, cleanup, grid_size, make_chart
from crochetgen.cli import main
from crochetgen.color import rgb8_to_oklab
from crochetgen.patterns2d import Corner, Hand, c2c_rows, check_c2c, graphgan_pattern, graphgan_rows

SCENE_COLOURS = {(120, 180, 230), (250, 210, 60), (70, 150, 70), (190, 50, 50), (110, 60, 40), (80, 50, 30)}


def scene() -> np.ndarray:
    im = Image.new("RGB", (600, 400), (120, 180, 230))
    d = ImageDraw.Draw(im)
    d.ellipse([430, 40, 530, 140], fill=(250, 210, 60))
    d.ellipse([-200, 250, 800, 700], fill=(70, 150, 70))
    d.rectangle([150, 200, 300, 320], fill=(190, 50, 50))
    d.polygon([(130, 200), (225, 130), (320, 200)], fill=(110, 60, 40))
    d.rectangle([205, 260, 245, 320], fill=(80, 50, 30))
    return np.asarray(im)


def test_grid_keeps_finished_proportions_with_non_square_stitches():
    g = Gauge(16, 18)  # stitches wider than tall
    rows, cols = grid_size((500, 500), g, cols=80)
    width, height = cols * g.stitch_w_cm, rows * g.stitch_h_cm
    assert abs(height / width - 1.0) < 0.02  # a square picture stays square in fabric
    assert rows > cols  # so it needs more rows than stitches


def test_flat_art_colours_are_recovered_exactly():
    chart = make_chart(scene(), Gauge(16, 18), cols=96, n_colors=6)
    found = {p.rgb for p in chart.palette}
    # every colour within 2 RGB steps of a colour actually in the picture
    for rgb in found:
        assert min(max(abs(a - b) for a, b in zip(rgb, t)) for t in SCENE_COLOURS) <= 2
    assert len(found) == 6
    acc = chart.accuracy()
    assert acc["mean"] < 1.0 and acc["p95"] < 2.0


def test_yarn_list_picks_closest_yarns():
    yarns = [Yarn("Sky", (122, 180, 228)), Yarn("Grass", (63, 154, 72)), Yarn("Navy", (31, 42, 85)),
             Yarn("Cherry", (192, 57, 43)), Yarn("Lime", (180, 230, 60))]
    chart = make_chart(scene(), Gauge(16, 18), cols=60, n_colors=3, yarns=yarns)
    assert {p.name for p in chart.palette} == {"Sky", "Grass", "Cherry"}


def test_cleanup_merges_lone_stitch_into_best_neighbour():
    pal = np.array([rgb8_to_oklab(np.array(c)) for c in [(255, 255, 255), (0, 0, 0), (250, 0, 0)]])
    grid = np.zeros((5, 5), dtype=int)
    grid[2, 2] = 1  # lone black stitch in white
    target = pal[grid]
    out = cleanup(grid, pal, target, min_patch=2)
    assert (out == 0).all()


def test_min_run_removes_short_runs_in_rows():
    pal = np.array([rgb8_to_oklab(np.array(c)) for c in [(255, 255, 255), (0, 0, 0)]])
    grid = np.zeros((3, 10), dtype=int)
    grid[:, 4] = 1  # one-stitch-wide vertical line: a colour change every row
    out = cleanup(grid, pal, pal[grid], min_patch=1, min_run=2)
    assert all(len(set(r)) == 1 for r in out.tolist())


def test_graphgan_pattern_checks_and_round_trips():
    chart = make_chart(scene(), Gauge(16, 18), cols=48, n_colors=6)
    p = graphgan_pattern(chart)
    assert not errors(check(p))
    q = parse(write(p))
    assert q.flat() == p.flat()
    # every stitch's colour matches the chart
    worked = [c for row in q.flat()[1:] for _, c in row]
    assert sorted(worked) == sorted(chart.letters().ravel().tolist())


def test_graphgan_row_directions():
    chart = make_chart(scene(), Gauge(16, 18), cols=20, n_colors=6)
    letters = chart.letters()
    rh, lh = graphgan_rows(chart, Hand.RIGHT), graphgan_rows(chart, Hand.LEFT)
    assert rh[0] == list(letters[-1][::-1])  # row 1: bottom row, right to left
    assert rh[1] == list(letters[-2])  # row 2: left to right
    assert lh[0] == list(letters[-1])


class _Fake:
    """Stand-in chart whose every cell has a unique label, to track where tiles go."""

    def __init__(self, h, w):
        self.labels = np.array([[f"{r},{c}" for c in range(w)] for r in range(h)])

    def letters(self):
        return self.labels


@settings(max_examples=150, deadline=None)
@given(st.integers(1, 25), st.integers(1, 25), st.sampled_from(list(Corner)))
def test_c2c_visits_every_tile_once_and_edges_add_up(h, w, corner):
    rows = c2c_rows(_Fake(h, w), corner)
    tiles = [t for r in rows for t in r.colors]
    assert sorted(tiles) == sorted(_Fake(h, w).labels.ravel().tolist())
    assert check_c2c(rows, w, h) == []
    assert len(rows) == w + h - 1


def test_c2c_starts_in_the_chosen_corner():
    f = _Fake(4, 6)
    assert c2c_rows(f, Corner.BOTTOM_RIGHT)[0].colors == ("3,5",)
    assert c2c_rows(f, Corner.BOTTOM_LEFT)[0].colors == ("3,0",)
    # row 2 starts at the side edge: the tile above tile 1
    assert c2c_rows(f, Corner.BOTTOM_RIGHT)[1].colors == ("2,5", "3,4")


def test_cli_chart_writes_files(tmp_path):
    img = tmp_path / "scene.png"
    Image.fromarray(scene()).save(img)
    out = tmp_path / "out"
    assert main(["chart", str(img), "--technique", "c2c", "--stitches", "20", "--out", str(out)]) == 0
    for f in ("pattern.txt", "chart.png", "chart.svg", "report.txt"):
        assert (out / f).stat().st_size > 0
    assert "every row adds up" in (out / "report.txt").read_text()
