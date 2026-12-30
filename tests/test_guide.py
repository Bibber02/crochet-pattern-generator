"""Every style of the instructions says the same as the pattern: stitch for stitch, colour for colour."""

import re
from dataclasses import replace

import pytest
from PIL import Image, ImageDraw

from crochetgen.guide import STYLES, _LONG, Section, Guide, rounds_of, write_guide
from crochetgen.guide_follow import follow_data
from crochetgen.guide_pages import WIDTH, Pages, book_lines, map_strips, word_steps
from crochetgen.make2d import make_2d
from crochetgen.make3d import make_3d
from crochetgen.pattern import Op, Pattern, Repeat, Row, RowKind, ShortRows, oval_start
from crochetgen.patterns2d import c2c_rows, filet_rows
from crochetgen.stitches import Terms, spec

COLORS = {"A": ("Red", (200, 40, 40)), "B": ("Cream", (245, 235, 210)), "C": ("Dark blue", (30, 40, 110))}


def _read_short(text: str, terms: Terms) -> list[str]:
    """The stitches the pattern book's short words ask for."""
    keys = {spec(k).name(terms): k for k in ("sc", "hdc", "dc", "slst")}
    keys |= {"inc": "inc", "dec": "dec", "tile": "tile", "tiles": "tile", "bl": "bl", "sp": "sp"}
    while m := re.search(r"\(([^()]*)\) × (\d+)", text):
        text = text[:m.start()] + ", ".join([m[1]] * int(m[2])) + text[m.end():]
    out = []
    for word in text.split(", "):
        m = re.fullmatch(r"(?:(\d+) )?(.+)", word.strip())
        out += [keys[m[2]]] * int(m[1] or 1)
    return out


def _read_long(text: str, terms: Terms) -> list[str]:
    """The stitches the plain words ask for."""
    times = {"twice": 2, **{f"{n} times": n for n in range(3, 400)}}
    if m := re.fullmatch(r"do this (twice|\d+ times): (.*)", text):
        return sum((_read_long(t, terms) for t in m[2].split(", then ")), []) * times[m[1]]
    sc = _LONG[terms]["sc"]
    for key, one in (("inc", f"2 {sc} in the same stitch"), ("dec", f"{sc} 2 stitches together")):
        if m := re.fullmatch(re.escape(one) + r"(?: \((.*) in a row\))?", text):
            return [key] * times.get(m[1], 1)
    keys = {v: k for k, v in _LONG[terms].items()} | {"slip stitch": "slst", "slip stitches": "slst", "tile": "tile",
                                                      "tiles": "tile", "block": "bl", "blocks": "bl", "space": "sp",
                                                      "spaces": "sp"}
    m = re.fullmatch(r"(\d+) (.*)", text)
    return [keys[m[2]]] * int(m[1])


def _asked(g: Guide, s: Section, r) -> dict[str, list[tuple[str, str]]]:
    """(stitch, colour) in working order, read back from each style. Things to say are left out."""
    said = {p.say[0] for p in r.parts if p.say}
    book = []
    for _, color, text in book_lines(g, s, r):
        text = text.replace(" in a magic ring", "")
        for t in said:
            text = text.replace(t, "")
        text = re.sub(r"(, )+", ", ", text).strip(", ")
        book += [(k, color) for k in _read_short(text, g.terms)] if text else []
    words, color, long = [], "", {p.say[1] for p in r.parts if p.say}
    for yarn, c, text in word_steps(g, s, r):
        color = c or color
        assert bool(yarn) == bool(c)
        if text in long:
            continue
        text = re.sub(r"^make a magic ring and work (.*) into it, then pull it tight$", r"\1", text)
        words += [(k, color) for k in _read_long(text, g.terms)]
    boxes = [(k, c) for b in map_strips(g, s, r, WIDTH - 200) for k, n, c in getattr(b, "used", ()) for _ in range(n)]
    data = follow_data(g)["sections"][g.sections.index(s)]["rounds"][s.rounds.index(r)]
    taps = [(a["s"], a["c"]) for a in data["atoms"] if "s" in a for _ in range(a["n"])]
    return dict(book=book, words=words, map=boxes, follow=taps)


def _check(g: Guide, s: Section, truth: list[list[tuple[str, str]]]) -> None:
    """``truth``: per round every stitch with its colour."""
    data = follow_data(g)
    follow = data["sections"][g.sections.index(s)]["rounds"]
    assert len(s.rounds) == len(truth) == len(follow)
    lazy = Guide(g.name, g.terms, g.colors, [replace(s, shot=None)])
    before = None
    for r, want in zip(s.rounds, truth):
        got = _asked(lazy, lazy.sections[0], r)
        for style, stitches in got.items():
            assert stitches == want, (style, r.number)
        for p in r.parts:  # a change of yarn is always announced, and only then
            if p.runs:
                assert p.change == (before is not None and p.color != before), r.number
                before = p.color
            elif p.color:
                before = p.color


def _expand(pattern: Pattern, first: str = "A") -> list[list[tuple[str, str]]]:
    out, color = [], first
    for row in pattern.rows:
        if row.kind in (RowKind.CHAIN, RowKind.CHAIN_RING):
            continue
        stitches = []
        for key, c in row.stitches():
            color = c or color
            stitches.append((key, color))
        out.append(stitches)
    return out


@pytest.mark.parametrize("terms", list(Terms))
def test_styles_match_a_toy_pattern(terms):
    p = Pattern([
        Row(RowKind.MAGIC_RING, (Op("sc", 6, "A"),)),
        Row(RowKind.ROUND, (Repeat((Op("inc"),), 6),)),
        Row(RowKind.ROUND, (Repeat((Op("sc", 1), Op("inc")), 6),)),
        Row(RowKind.ROUND, (Op("sc", 5, "B"), Op("inc"), Op("inc", 2), Op("sc", 4, "C"), Op("dec", 3), Op("sc", 2, "A"))),
        Row(RowKind.ROUND, (Op("hdc", 3), Op("dc", 2, "B"), Op("slst", 1), Op("sc", 3))),
    ], terms=terms)
    s = Section("Ball", rounds_of(p, COLORS))
    _check(Guide("Ball", terms, COLORS, [s]), s, _expand(p))


def test_short_rows_and_an_oval_start_are_written_out():
    p = Pattern([oval_start(6), Row(RowKind.ROUND, (Op("sc", 14),), short=ShortRows(8, 5)), Row(RowKind.ROUND, (Op("sc", 14),))])
    s = Section("Foot", rounds_of(p, COLORS))
    g = Guide("Foot", Terms.US, COLORS, [s])
    first = word_steps(g, s, s.rounds[0])[0][2]
    assert first.startswith("Chain 7.") and "3 single crochet in the last chain" in first
    short = _asked(g, s, s.rounds[1])
    assert all(v == [("sc", "A")] * 14 for v in short.values()), short
    assert any("5" in p.say[1] and "turn" in p.say[1].lower() for p in s.rounds[1].parts if p.say)


@pytest.fixture(scope="module")
def picture(tmp_path_factory):
    im = Image.new("RGB", (120, 90), (120, 180, 230))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 60, 120, 90], fill=(70, 150, 70))
    d.rectangle([20, 30, 60, 70], fill=(190, 50, 50))
    d.ellipse([85, 10, 105, 30], fill=(250, 210, 60))
    path = tmp_path_factory.mktemp("pic") / "house.png"
    im.save(path)
    return path


@pytest.mark.parametrize("technique", ["graphgan", "c2c", "tapestry", "tapestry-round", "filet"])
def test_styles_match_a_chart(picture, technique):
    from crochetgen.text import parse

    r = make_2d(picture, technique, cols=24, n_colors=4, pdf=False)
    s = r.guide.sections[0]
    if technique == "c2c":
        truth = [[("tile", c) for c in row.colors] for row in c2c_rows(r.chart, r.job.corner)]
    elif technique == "filet":
        truth = [[("bl" if c == "X" else "sp", "A") for c in row] for row in filet_rows(r.chart, r.job.hand)]
        truth[0] = truth[0][1:]  # worked out of the chain, which is said in words
        assert "first" in s.rounds[0].parts[0].say[1]
    else:
        truth = _expand(parse(r.pattern_text))
    _check(r.guide, s, truth)


def test_yarns_that_look_alike_get_different_names(picture):
    g = make_2d(picture, "graphgan", cols=20, n_colors=4, pdf=False).guide
    names = [n for n, _ in g.colors.values()]
    assert len(set(names)) == len(names) and all(names)


def test_every_style_prints_and_the_page_to_follow_stands_alone(picture, tmp_path):
    g = make_2d(picture, "tapestry", cols=20, n_colors=4, pdf=False).guide
    for style in STYLES:
        out = tmp_path / style
        out.mkdir()
        write_guide(out, g, style)
        assert (out / "pattern.pdf").read_bytes()[:4] == b"%PDF"
        assert len(Pages(g, style)) >= 1
    html = (tmp_path / "book" / "follow-along.html").read_text(encoding="utf-8")
    assert "/*DATA*/" not in html and "http" not in re.sub(r"http://www\.w3\.org\S*", "", html)


def test_a_name_cannot_break_the_page():
    s = Section("Ball", rounds_of(Pattern([Row(RowKind.MAGIC_RING, (Op("sc", 6),))]), COLORS))
    from crochetgen.guide_follow import write_follow
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        write_follow(Path(d) / "x.html", Guide("</script><b>", Terms.US, COLORS, [s]))
        html = (Path(d) / "x.html").read_text(encoding="utf-8")
    assert html.count("</script>") == 1


def test_a_shape_gets_a_guide_that_matches(tmp_path):
    r = make_3d(shape="egg", width_cm=5, height_cm=6, out_dir=tmp_path, iterations=2)
    from crochetgen.text import parse

    s = r.guide.sections[0]
    truth = [[(k, next(iter(r.guide.colors))) for k, _ in row] for row in _expand(parse(r.pattern_text))]
    _check(r.guide, s, truth)
    assert (tmp_path / "follow-along.html").exists() and (tmp_path / "pattern.pdf").exists()
