"""Recolouring a finished 2D chart by hand: the painter, the pattern written again, the app tab."""
from pathlib import Path

import numpy as np
import pytest

from crochetgen import check, errors
from crochetgen.app import jobs
from crochetgen.compress import compress, runs
from crochetgen.recolor2d import Painter

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _job(tmp_path, technique="graphgan", **kw):
    s = jobs.Settings2D(picture=str(EXAMPLES / "scene.png"), technique=technique, width_cm=20, colors=4, **kw)
    return jobs.run_2d(s, tmp_path / technique)


def test_paint_fill_replace_undo_redo(tmp_path):
    out = _job(tmp_path)
    p = Painter(out.result.chart)
    before = p.grid.copy()
    p.begin()
    n = p.paint([(0, 0), (0, 1), (0, 1), (-1, 5), (0, 999)], 1)  # repeats and squares off the chart ignored
    p.paint([(1, 0)], 1)
    p.end()
    assert n <= 2 and p.can_undo
    assert (p.grid[0, :2] == 1).all() and p.grid[1, 0] == 1
    patch = p.area(5, 5)
    assert all(p.grid[r, c] == p.grid[5, 5] for r, c in patch)
    k = p.add_color((200, 30, 30), "Red")
    assert p.fill(5, 5, k) == len(patch)
    assert p.undo() and p.grid[5, 5] != k  # the fill
    assert p.undo() and len(p.palette) == k  # the new yarn
    assert p.undo() and (p.grid == before).all()  # the whole stroke at once
    assert not p.undo()
    assert p.redo() and p.grid[1, 0] == 1
    assert p.redo() and p.palette[-1].name == "Red"
    assert p.redo() and p.grid[5, 5] == k
    assert p.changed() >= len(patch)


def test_unused_yarns_are_left_out_and_lettered_again(tmp_path):
    out = _job(tmp_path)
    p = Painter(out.result.chart)
    assert p.replace(1, 0) > 0
    assert p.letters()[1] is None and p.letters()[:3] == ["A", None, "B"]
    chart = p.chart()
    assert [x.letter for x in chart.palette] == [L for L in p.letters() if L]
    assert chart.grid.max() == len(chart.palette) - 1
    assert (out.result.chart.grid == p.original.grid).all()  # the generated chart is kept


@pytest.mark.parametrize("technique,kw", [("graphgan", {}), ("graphgan", {"smooth_edges": True}), ("c2c", {}),
                                          ("tapestry", {}), ("tapestry-round", {}), ("filet", {})])
def test_pattern_and_files_follow_the_paint(tmp_path, technique, kw):
    out = _job(tmp_path, technique, **kw)
    p = Painter(out.result.chart)
    if p.filet:
        assert p.paint([(0, c) for c in range(p.cols)], 0) > 0  # top row all filled blocks
        with pytest.raises(ValueError):
            p.add_color((1, 2, 3))
    else:
        k = p.add_color((200, 30, 30), "Cherry red")
        p.paint([(r, 3) for r in range(p.rows)], k)  # a red stripe down the chart
    pdf_before = out.pdf.stat().st_mtime_ns
    quick = jobs.repaint_2d(out, p, files=False)
    assert quick.pdf.stat().st_mtime_ns == pdf_before
    full = jobs.repaint_2d(out, p)
    assert full.pattern_text == quick.pattern_text
    assert (out.folder / "pattern.txt").read_text(encoding="utf-8") == full.pattern_text
    assert full.pdf.stat().st_mtime_ns != pdf_before
    assert "Recoloured by hand" in full.report and "Pattern check: OK" in full.report
    if not p.filet:
        assert "Cherry red" in full.pattern_text and "Cherry red" in full.report
    assert full.result.chart.rows == p.rows
    if technique in ("graphgan", "tapestry"):
        from crochetgen.text import parse

        assert not errors(check(parse(full.pattern_text.split("\n\n", 1)[-1] if kw else full.pattern_text)))


def test_painted_report_has_yarn_amounts_per_colour(tmp_path):
    from crochetgen.yarn import YarnSetup

    out = _job(tmp_path, yarn=YarnSetup(weight="dk"))
    p = Painter(out.result.chart)
    k = p.add_color((20, 160, 60), "Grass")
    p.paint([(r, c) for r in range(p.rows) for c in range(4)], k)
    rep = jobs.repaint_2d(out, p, files=False).report
    assert "Grass" in rep.split("Technique:")[0]  # in the yarn to buy, before the details


def test_compress_is_unchanged_and_remembers_rows():
    rng = np.random.default_rng(3)
    for _ in range(300):
        toks = [(str(rng.choice(["sc", "inc"])), rng.choice([None, None, "A", "B"])) for _ in range(rng.integers(0, 30))]
        got = compress(toks)
        flat = [(it.stitch, it.color if i == 0 else None) for it in runs(toks) for i in range(it.count)]
        expand = []
        for it in got:
            body = [it] if hasattr(it, "stitch") else list(it.body) * it.times
            for op in body:
                expand += [(op.stitch, op.color if i == 0 else None) for i in range(op.count)]
        assert expand == flat == [(k, c) for k, c in toks]
