"""Print a ``guide.Guide`` on A4 pages in one of three styles (``guide.STYLES``):

* ``book``: a pattern book. Short words, one line per colour, the colour always named.
* ``words``: every round in whole sentences, with pictures of the piece so far.
* ``map``: every round as a strip of boxes in the yarn's colour, to follow from its start.

Everything is laid out first and drawn page by page, so a window can show a long pattern
without drawing all of it (``Pages.draw``).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable

from PIL import Image, ImageDraw, ImageFont

from .guide import STYLES, Guide, Round, Section, sentence
from .pdf import DPI, PAGE

MARGIN = 80
WIDTH = PAGE[0] - 2 * MARGIN
INK, SOFT, LINE = (28, 36, 48), (86, 98, 115), (213, 219, 227)
BLUE, PANEL, PEACH = (31, 78, 128), (238, 243, 249), (255, 233, 217)
BODY, SMALL = 22, 18
DATA = Path(__file__).parent / "data"


@lru_cache(maxsize=64)
def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(str(DATA / "Nunito.ttf"), size)
    f.set_variation_by_axes([800 if bold else 450])
    return f


def light(rgb) -> bool:
    return 0.3 * rgb[0] + 0.59 * rgb[1] + 0.11 * rgb[2] > 140


# ------------------------------------------------------------------ text with colours in it

@dataclass(frozen=True)
class T:
    """A piece of text; with ``chip`` a dot of that colour goes before it, and with ``tag`` it is
    a small label. ``whole``: never broken over two lines."""

    text: str
    bold: bool = False
    chip: tuple | None = None
    tag: bool = False
    whole: bool = False
    size: int = 0
    ink: tuple = INK
    glue: bool = False  # no space before it


def _wrap(spans: list[T], width: int, size: int = BODY):
    """[(x, y, span, text)], height: words placed line by line. Too long a word is cut."""
    line_h = round(size * 1.42)
    x, y, out = 0, 0, []
    for s in spans:
        f = font(s.size or size, s.bold)
        space = f.getlength(" ")
        if s.glue:
            x = max(0, x - space)
        words = [s.text] if s.whole and _width(s, s.text, f) <= width else s.text.split()
        for i, w in enumerate(words):
            t = s if i == 0 else T(s.text, s.bold, None, s.tag, s.whole, s.size, s.ink)
            wide = _width(t, w, f)
            if x and x + wide > width:
                x, y = 0, y + line_h
            while wide > width and len(w) > 1:  # a name without spaces, longer than the line
                n = max(1, next((k for k in range(len(w) - 1, 0, -1) if _width(t, w[:k], f) <= width), 1))
                out.append((x, y, t, w[:n]))
                w, y, t = w[n:], y + line_h, T(s.text, s.bold, None, s.tag, s.whole, s.size, s.ink)
                wide = _width(t, w, f)
            out.append((x, y, t, w))
            x += wide + space
    return out, y + line_h


def _width(s: T, text: str, f) -> float:
    return f.getlength(text) + (f.size * 1.02 if s.chip else 0) + (14 if s.tag else 0)


def _put(d: ImageDraw.ImageDraw, placed, x: float, y: float, size: int = BODY) -> None:
    for dx, dy, s, text in placed:
        f = font(s.size or size, s.bold)
        px, base = x + dx, y + dy + round(size * 1.05)
        if s.chip:
            r = f.size * 0.36
            cy = base - f.size * 0.34
            d.ellipse([px, cy - r, px + 2 * r, cy + r], fill=tuple(s.chip), outline=(90, 90, 90), width=2)
            px += f.size * 1.02
        if s.tag:
            d.rounded_rectangle([px, base - f.size * 0.95, px + f.getlength(text) + 12, base + f.size * 0.32], 6, fill=PEACH)
            px += 6
        d.text((px, base), text, fill=s.ink, font=f, anchor="ls")


@dataclass
class Block:
    """Something that stays in one piece on a page."""

    h: float
    draw: Callable[[Image.Image, ImageDraw.ImageDraw, float, float], None]
    keep: bool = False  # never the last thing on a page
    source: object = None  # the round it is for


def _text(spans, width=WIDTH, size=BODY, after=0, dx=0, keep=False) -> Block:
    spans = [T(spans)] if isinstance(spans, str) else spans
    placed, h = _wrap(spans, width, size)
    return Block(h + after, lambda im, d, x, y: _put(d, placed, x + dx, y, size), keep)


def _gap(h) -> Block:
    return Block(h, lambda *a: None)


def _panel(title: str, lines: list[list[T]], fill=PANEL) -> Block:
    placed, y = [], 14
    for spans in [[T(title, True)]] + lines if title else lines:
        p, h = _wrap(spans, WIDTH - 48)
        placed.append((p, y))
        y += h + 2
    h = y + 12

    def draw(im, d, x, top):
        d.rounded_rectangle([x, top, x + WIDTH, top + h], 12, fill=fill)
        for p, dy in placed:
            _put(d, p, x + 24, top + dy)

    return Block(h + 16, draw)


def _paste(im: Image.Image, pic: Image.Image, x: float, y: float) -> None:
    im.paste(pic, (round(x), round(y)))


def _fit(pic, w, h):
    s = min(w / pic.width, h / pic.height)
    return pic.resize((max(1, round(pic.width * s)), max(1, round(pic.height * s))),
                      Image.NEAREST if s > 2 else Image.LANCZOS)


# ------------------------------------------------------------------ strips of boxes

CELL = 17


def _cells(g: Guide, r_runs, unit: float, flat: bool):
    """[(width, stitch, count, colour, label)] for the runs of a round."""
    out = []
    f = font(SMALL, True)
    for key, n, color in r_runs:
        name = "" if key in ("sc", "tile") else g.stitch(key)
        if key in ("inc", "dec"):
            out.append((max(2 * unit if key == "inc" else 1.35 * unit, 26), key, 1, color, key))
            continue
        for k in ([n] if flat else [10] * (n // 10) + ([n % 10] if n % 10 else [])):
            label = f"{k} {name}".strip()
            out.append((max(k * unit, f.getlength(label) + 8 if flat else 0), key, k, color, label))
    return out


def strip(g: Guide, runs, width: int, *, flat: bool = False, way: str = "") -> Block:
    """Boxes in working order. A chart row that goes left starts at the right, like on the chart."""
    total = max(1, sum(n * (2 if k == "inc" else 1) for k, n, _ in runs))
    unit = min(CELL, max(3.0, width / total)) if flat else CELL
    gap = 0 if flat else 3
    f = font(SMALL - (0 if flat else 1), True)
    lines, x = [[]], 0.0
    for c in _cells(g, runs, unit, flat):
        w = max(c[0], 0 if flat else f.getlength(c[4]) + 3)
        if lines[-1] and x + w > width + 0.5:
            lines.append([])
            x = 0.0
        lines[-1].append((x, w, c))
        x += w + gap
    box, line_h = (34, 42) if flat else (30, 58)

    def draw(im, d, x0, y0):
        for i, line in enumerate(lines):
            y = y0 + i * line_h
            for x, w, (_, key, n, color, label) in line:
                rgb = tuple(g.colors[color][1])
                ink = INK if light(rgb) else (255, 255, 255)
                a = x0 + (width - x - w if way == "left" else x)
                hollow = key == "sp"
                d.rounded_rectangle([a, y, a + w, y + box], 0 if flat else 5, fill="white" if hollow else rgb,
                                    outline=(80, 80, 80), width=2 if not flat else 1)
                if hollow:
                    ink = INK
                if key in ("inc", "dec"):
                    m, top, low = a + w / 2, y + 8, y + box - 8
                    pts = [(a + 6, top), (m, low), (a + w - 6, top)] if key == "inc" else [(a + 6, low), (m, top), (a + w - 6, low)]
                    d.line(pts, fill=ink, width=3, joint="curve")
                elif not flat:
                    for k in range(1, n):
                        cx = a + w * k / n
                        d.line([(cx, y + 2), (cx, y + box - 2)], fill=tuple(int(v * 0.72) for v in rgb))
                if flat:
                    d.text((a + w / 2, y + box / 2), label, fill=ink, font=f, anchor="mm")
                else:
                    d.text((a + w / 2, y + box + 3), label, fill=INK, font=f, anchor="mt")

    b = Block(len(lines) * line_h, draw)
    b.used = [(c[1], c[2], c[3]) for line in lines for _, _, c in line]  # what is drawn, for the tests
    return b


# ------------------------------------------------------------------ one round in each style

LABEL, COUNT = 158, 130


def _ticks(n: int, width: int) -> Block:
    per = max(1, width // 27)
    rows = -(-n // per)

    def draw(im, d, x, y):
        for i in range(n):
            a, b = x + 27 * (i % per), y + 27 * (i // per) + 2
            d.rounded_rectangle([a, b, a + 19, b + 19], 4, outline=SOFT, width=2)

    return Block(27 * rows, draw)


def _label(s: Section, r: Round, last: int) -> str:
    return f"{s.word} {r.number}" if last == r.number else f"{s.word}s {r.number}–{last}"


def _arrow(d, x, y, way, ink=SOFT):
    a, b = (x + 34, x) if way == "left" else (x, x + 34)
    s = 1 if way == "left" else -1
    d.line([(a, y), (b, y)], fill=ink, width=3)
    d.line([(b + 9 * s, y - 7), (b, y), (b + 9 * s, y + 7)], fill=ink, width=3)


def _more(r: Round, last: int) -> str:
    if r.more is None:
        return ""
    return f"{r.more} more" if r.more > 0 else f"{-r.more} fewer" if r.more else "same"


def _row(s: Section, r: Round, last: int, body: list[Block], *, ticks: int, small: str = "") -> Block:
    """Label and boxes to tick on the left, the count on the right, ``body`` between them."""
    label, _ = _wrap([T(_label(s, r, last), True)], LABEL + 20)
    many, one = ticks > 10, ticks == 1  # a single box goes next to the number
    beside = font(BODY, True).getlength(_label(s, r, last)) + 10
    tick = _ticks(ticks, WIDTH - LABEL - COUNT if many else LABEL - 15)
    if many:
        body = body + [tick]
    for n in r.notes + r.marks:  # what to carry comes with every row: say it quietly
        body = body + [_text([T(n, ink=SOFT)], WIDTH - LABEL - COUNT, 20) if n.startswith("Carry ") else
                       _note(n, WIDTH - LABEL)]
    left = 32 + (28 if r.way and last == r.number else 0) + (0 if many or one else tick.h)
    h = max(left, sum(b.h for b in body), 34) + 14

    def draw(im, d, x, y):
        y += 6
        _put(d, label, x, y)
        ty = y + 34
        if r.way and last == r.number:
            _arrow(d, x, y + 46, r.way)
            ty += 28
        if not many:
            tick.draw(im, d, x + (beside if one else 0), y + 4 if one else ty)
        yy = y
        for b in body:
            b.draw(im, d, x + LABEL, yy)
            yy += b.h
        if r.count is not None:
            d.text((x + WIDTH - (76 if small else 0), y + 23), str(r.count), fill=INK, font=font(25, True), anchor="rs")
            if small:
                d.text((x + WIDTH, y + 23), small, fill=SOFT, font=font(17), anchor="rs")
        d.line([(x, y + h - 8), (x + WIDTH, y + h - 8)], fill=LINE, width=1)

    return Block(h, draw, source=(s, r, last))


def _note(text: str, width: int) -> Block:
    placed, h = _wrap([T(text, True)], width - 28, 20)

    def draw(im, d, x, y):
        d.rounded_rectangle([x, y + 4, x + width, y + h + 14], 8, fill=PEACH)
        _put(d, placed, x + 14, y + 9, 20)

    return Block(h + 20, draw)


def _chip(g: Guide, color: str, **kw) -> T:
    name, rgb = g.colors[color]
    return T(name, True, chip=rgb, **kw)


def _chip_width(g: Guide) -> int:
    return round(min(240, max(_width(_chip(g, L), g.colors[L][0], font(BODY, True)) for L in g.colors)) + 18)


def book_lines(g: Guide, s: Section, r: Round) -> list[tuple[bool, str, str]]:
    """The pattern book's lines for a round: (change yarn?, colour, what to do)."""
    out: list[tuple[bool, str, str]] = []
    for p in r.parts:
        if p.say:
            if out:
                c, color, text = out[-1]
                out[-1] = (c, color, f"{text}, {p.say[0]}")
            else:
                out.append((False, p.color, p.say[0]))
        else:
            text = g.short(p.items) + (" in a magic ring" if r.ring else "")
            if out and out[-1][1] == p.color and not p.change:
                out[-1] = (*out[-1][:2], f"{out[-1][2]}, {text}")
            else:
                out.append((p.change, p.color, text))
    return out


def _book(g: Guide, s: Section, r: Round, last: int) -> Block:
    width = WIDTH - LABEL - COUNT
    if s.flat:
        spans: list[T] = []
        for p in r.parts:
            if p.say:
                spans.append(T(p.say[0] + "  ", ink=SOFT, whole=True))
                continue
            text = g.short(p.items)
            spans += [_chip(g, p.color, whole=True), T(text + "  ", whole=True)]
        return _row(s, r, last, [_text(spans, width)], ticks=last - r.number + 1)
    any_change = len(g.colors) > 1
    tag, chip = 102 if any_change else 0, _chip_width(g)
    body = []
    for change, color, text in book_lines(g, s, r):
        c, ch = _wrap([_chip(g, color)], chip)
        t, th = _wrap([T(text)], width - tag - chip)
        lab, _ = _wrap([T("Change to", True, tag=True, size=16, whole=True)], 130)

        def draw(im, d, x, y, c=c, t=t, lab=lab, change=change):
            if change:
                _put(d, lab, x, y)
            _put(d, c, x + tag, y)
            _put(d, t, x + tag + chip, y)

        body.append(Block(max(ch, th), draw))
    return _row(s, r, last, body, ticks=(last - r.number + 1) * s.make, small=_more(r, last))


def word_steps(g: Guide, s: Section, r: Round) -> list[tuple[str, str, str]]:
    """The plain words for a round, step by step: (what about the yarn, colour, what to do)."""
    out: list[tuple[str, str, str]] = []
    for p in r.parts:
        if p.say:
            out.append(("", "", p.say[1]))
            continue
        many = sum(1 for q in r.parts if q.runs) > 1
        yarn = "Change to" if p.change else "Stay with" if many and r.number > 1 else "Use"
        if r.ring:
            out.append((yarn, p.color, f"make a magic ring and work {g.long(p.items)[0]} into it, then pull it tight"))
            continue
        for k, text in enumerate(g.long(p.items)):
            out.append((yarn if k == 0 else "", p.color if k == 0 else "", text))
    return out


def _words(g: Guide, s: Section, r: Round, last: int) -> Block:
    width = WIDTH - LABEL - COUNT
    if s.flat:
        spans: list[T] = []
        for p in r.parts:
            if p.say:
                spans.append(T(sentence(p.say[1])))
            else:
                spans += [T("Change to" if p.change else "Use"), _chip(g, p.color, whole=True),
                          T("for " + ", then ".join(g.long(p.items)) + ".")]
        body = [_text(spans, width)]
    else:
        body = []
        for k, (yarn, color, text) in enumerate(word_steps(g, s, r), 1):
            what = [T(f"{k}.", ink=SOFT)]
            if color:
                what += [T(yarn), _chip(g, color, whole=True), T(": " + text + ".", glue=True)]
            else:
                what.append(T(sentence(text)))
            body.append(_text(what, width))
    if last > r.number:
        n = last - r.number + 1
        body.insert(0, _text([T(f"Do {n} {s.word.lower()}s the same way:", True)], width))
    if r.count is not None and not s.flat:
        more = f", {_more(r, last)} than before" if r.more else ""
        body.append(_text([T(f"Count: {r.count} stitches{more}.", True)], width))
    ticks = (last - r.number + 1) * (1 if s.flat else s.make)
    return _row(s, r, last, body, ticks=ticks)


def map_strips(g: Guide, s: Section, r: Round, width: int) -> list[Block]:
    body, runs = [], []

    def flush():
        if runs:
            body.append(strip(g, list(runs), width, flat=s.flat, way=r.way))
            runs.clear()

    for p in r.parts:
        if p.say:
            flush()
            body.append(_text([T(sentence(p.say[0]), ink=SOFT)], width, 20))
        else:
            if p.runs and r.ring:
                body.append(_text([T("In a magic ring:", ink=SOFT)], width, 20))
            runs += [(k, n, p.color) for k, n in p.runs]
    flush()
    return body


def _map(g: Guide, s: Section, r: Round, last: int) -> Block:
    body = map_strips(g, s, r, WIDTH - LABEL - COUNT)
    names = [_chip(g, c, whole=True, size=18) for c in dict.fromkeys(r.colors)]
    if names:
        body = [_text(names, WIDTH - LABEL - COUNT, 18)] + body
    return _row(s, r, last, body, ticks=(last - r.number + 1) * (1 if s.flat else s.make))


_ROUND = {"book": _book, "words": _words, "map": _map}


# ------------------------------------------------------------------ the whole thing

def _cover(g: Guide) -> list[Block]:
    pic = _fit(g.picture, 360, 400) if g.picture is not None else None
    w = WIDTH - (pic.width + 40 if pic else 0)
    title, h = _wrap([T(g.name, True)], w, 60)
    rows, y = [], h + 10
    facts = list(g.facts)
    yarn = [[_chip(g, L, whole=True)] + ([T(g.amounts[L], whole=True)] if L in g.amounts else [])
            for L in g.colors]
    if len(g.colors) > 1 or g.amounts:
        at = next((i for i, (k, _) in enumerate(facts) if k == "Yarn"), len(facts) - 1) + 1
        facts[at:at] = [("Colours" if i == 0 and len(yarn) > 1 else "Amount" if i == 0 else "", s) for i, s in enumerate(yarn)]
    for k, v in facts:
        a, ha = _wrap([T(k, True)] if k else [], 110)
        b, hb = _wrap([T(v)] if isinstance(v, str) else v, w - 120)
        rows.append((a, b, y))
        y += max(ha, hb) + 3
    tall = max(y, pic.height if pic else 0)

    def draw(im, d, x, top):
        _put(d, title, x, top, 60)
        for a, b, dy in rows:
            _put(d, a, x, top + dy)
            _put(d, b, x + 120, top + dy)
        if pic:
            _paste(im, pic, x + WIDTH - pic.width, top)

    return [Block(tall + 26, draw), _panel("Before you start", [[T("•"), T(t)] for t in g.tips])]


def _key(g: Guide, style: str) -> list[Block]:
    used = g.stitches_used()
    if style == "words" or not used:
        return []
    from .guide import _LONG

    sc = _LONG[g.terms]["sc"]
    long = dict(_LONG[g.terms], slst="slip stitch", inc=f"2 {sc} in the same stitch", dec=f"{sc} 2 stitches together",
                tile="one tile", bl="a filled block", sp="an open space")
    if style == "book":
        lines = [[T(g.stitch(k), True), T(long[k])] for k in used if k != "tile"]
        if any(p.items and any(hasattr(i, "times") for i in p.items) for s in g.sections for r in s.rounds for p in r.parts):
            lines.append([T("(…) × 3", True), T("do the part in brackets 3 times")])
        return [_panel(f"Short words ({g.terms.value} terms)", lines)] if lines else []
    flat = g.sections[0].flat
    first = next(iter(g.colors))
    rows = []
    for k in used:
        n = 1 if k in ("inc", "dec", "tile") else 3
        b = strip(g, [(k, n, first)], 140, flat=False)
        words = long[k] if n == 1 else f"3 {long[k]}, one in each stitch" if k in ("sc", "hdc", "dc") else f"3 times {long[k]}"
        rows.append((b, _wrap([T(words)], 385)))
    tips = ("Start at the arrow's tail: a row that goes left starts at the right end, like on the chart. "
            if flat and g.sections[0].rounds[0].way else "Start at the left. ") + "The colour of a box is the yarn to use."
    tip, th = _wrap([T(tips)], WIDTH - 48)
    n = -(-len(rows) // 2)
    head, hh = _wrap([T("How to read a strip", True)], WIDTH)
    h = 14 + hh + 66 * n + th + 14

    def draw(im, d, x, y):
        d.rounded_rectangle([x, y, x + WIDTH, y + h], 12, fill=PANEL)
        _put(d, head, x + 24, y + 14)
        for i, (b, (p, ph)) in enumerate(rows):
            a, c = x + 24 + (i % 2) * 520, y + 18 + hh + 66 * (i // 2)
            b.draw(im, d, a, c)
            _put(d, p, a + 130, c + 15 - ph / 2 + 2)
        _put(d, tip, x + 24, y + 14 + hh + 66 * n)

    return [Block(h + 16, draw)]


def _heading(title: str, sub: str, pic=None) -> Block:
    small = _fit(pic, 170, 150) if pic is not None else None
    h = max(150 if small else 0, 92)
    sub_p, _ = _wrap([T(sub, ink=SOFT)], WIDTH - 200, 20)

    def draw(im, d, x, y):
        y += 34
        d.text((x, y + h - 44), title, fill=INK, font=font(42, True), anchor="ls")
        _put(d, sub_p, x, y + h - 36, 20)
        if small:
            _paste(im, small, x + WIDTH - small.width, y + h - small.height - 6)
        d.line([(x, y + h), (x + WIDTH, y + h)], fill=BLUE, width=4)

    return Block(h + 50, draw, keep=True)


def _phase(title: str, pic=None, caption: str = "") -> Block:
    small = _fit(pic, 150, 120) if pic is not None else None
    h = 134 if small else 44

    def draw(im, d, x, y):
        d.text((x, y + h - 12), title, fill=BLUE, font=font(24, True), anchor="ls")
        if small:
            _paste(im, small, x + WIDTH - small.width, y + 8)
            d.text((x + WIDTH - small.width - 16, y + h - 12), caption, fill=SOFT, font=font(18), anchor="rs")

    return Block(h, draw, keep=True)


def _section(g: Guide, s: Section, style: str) -> list[Block]:
    n = len(s.rounds)
    unit = f"{n} {s.word.lower()}{'s' if n > 1 else ''}"
    make = f"Make {s.make}, {'both' if s.make == 2 else 'all'} the same. " if s.make > 1 else ""
    letter = f" In the pictures of the pieces this is {s.letter}." if s.letter else ""
    out = [_heading(s.title, f"{make}{unit[:1].upper() + unit[1:]}.{letter}",
                    s.shot.upto(n) if s.shot is not None and not s.flat else None)]
    if s.start:
        out.append(_text([T("Start", True), T(sentence(s.start[1 if style == "words" else 0]))], after=8))
    if s.flat or style == "map":
        return out + [_ROUND[style](g, s, r, last) for r, last in s.groups()]
    for title, groups in s.phases():
        last = groups[-1][1]
        show = style == "words" and s.shot is not None
        out.append(_phase(title, s.shot.upto(last) if show else None, f"after round {last}"))
        out += [_ROUND[style](g, s, r, k) for r, k in groups]
    return out


def _sew(g: Guide) -> list[Block]:
    if not g.sewing:
        return []
    out = [_heading("Sew it together", "Pin first, look at the picture, then sew.")]
    for k, j in enumerate(g.sewing, 1):
        pic = _fit(j.picture, 250, 300) if j.picture is not None else None
        left = 280 if pic else 0
        w = WIDTH - left
        head, hh = _wrap([T(f"{k}. {j.title}", True)], w, 26)
        say, hs = _wrap([T(j.say)], w)
        chunks = []  # each pinned copy is its own block, so a long list can go over a page
        for title, pins in j.pins:
            a, ha = _wrap([T(title, True)], w)
            rows = [(_wrap([T(p)], w // 2 - 10)[0], _wrap([T(q)], w // 2 - 10)[0]) for p, q in pins]
            chunks.append((a, ha, rows))

        def table(d, x, y, chunk, w=w):
            a, ha, rows = chunk
            _put(d, a, x, y)
            for i, (p, q) in enumerate(rows):
                yy = y + ha + 34 * i
                _put(d, p, x, yy)
                _put(d, q, x + w // 2, yy)
                d.line([(x, yy + 33), (x + w, yy + 33)], fill=LINE, width=1)
            return ha + 34 * len(rows) + 14

        first = 18 + hh + hs + 6 + (chunks[0][1] + 34 * len(chunks[0][2]) + 14 if chunks else 0)

        def draw(im, d, x, y, pic=pic, head=head, say=say, hh=hh, hs=hs, chunks=chunks, left=left, table=table):
            y += 18
            if pic:
                _paste(im, pic, x, y)
            _put(d, head, x + left, y, 26)
            _put(d, say, x + left, y + hh)
            if chunks:
                table(d, x + left, y + hh + hs + 6, chunks[0])

        rest = sum(c[1] + 34 * len(c[2]) + 14 for c in chunks[1:])
        need = pic.height + 24 if pic else 0
        # the picture may hang beside the copies that follow, as long as they stay on its page
        if len(chunks) > 1 and first + rest < 1500:
            def both(im, d, x, y, draw=draw, chunks=chunks, first=first, left=left, table=table):
                draw(im, d, x, y)
                yy = y + first
                for c in chunks[1:]:
                    yy += table(d, x + left, yy, c)

            out.append(Block(max(first + rest, need), both))
            continue
        out.append(Block(max(first, need), draw))
        for c in chunks[1:]:
            out.append(Block(c[1] + 34 * len(c[2]) + 14,
                             lambda im, d, x, y, c=c, left=left, table=table: table(d, x + left, y, c)))
    return out


class Pages:
    """A guide laid out in a style: ``len(pages)`` pages, each drawn when asked for."""

    def __init__(self, g: Guide, style: str = "book"):
        if style not in STYLES:
            raise ValueError(f"unknown instruction style {style!r}: use one of {', '.join(STYLES)}")
        self.guide, self.style = g, style
        self.blocks = _cover(g) + _key(g, style)
        for s in g.sections:
            self.blocks += _section(g, s, style)
        self.blocks += _sew(g)
        if g.details:
            self.blocks += [_heading("Details", "Marks and stuffing.")] + [_text(sentence(t), after=4) for t in g.details]
        self.pages: list[list[tuple[Block, float]]] = [[]]
        bottom, y = PAGE[1] - MARGIN - 20, MARGIN
        i = 0
        while i < len(self.blocks):
            j = i  # a heading goes with what follows it
            while j < len(self.blocks) - 1 and self.blocks[j].keep:
                j += 1
            group = self.blocks[i:j + 1]
            if self.pages[-1] and y + sum(b.h for b in group) > bottom:
                self.pages.append([])
                y = MARGIN
            for b in group:
                self.pages[-1].append((b, y))
                y += b.h
            i = j + 1

    def __len__(self) -> int:
        return len(self.pages)

    def draw(self, i: int) -> Image.Image:
        im = Image.new("RGB", PAGE, "white")
        d = ImageDraw.Draw(im)
        for b, y in self.pages[i]:
            b.draw(im, d, MARGIN, y)
        d.text((MARGIN, PAGE[1] - 48), self.guide.name, fill=SOFT, font=font(17), anchor="ls")
        d.text((PAGE[0] - MARGIN, PAGE[1] - 48), f"{i + 1} of {len(self)}", fill=SOFT, font=font(17), anchor="rs")
        return im


def write_guide_pdf(path, g: Guide, style: str = "book") -> int:
    """The guide in one style, its chart (flat patterns), then the full report. Returns the number of pages."""
    from .pdf import _text_pages

    pages = Pages(g, style)
    charts = g.charts() if g.charts is not None else []
    images = [pages.draw(0)] + list(charts) + [pages.draw(i) for i in range(1, len(pages))]
    if g.report:
        images += _text_pages(f"{g.name}: yarn, size and accuracy", g.report, size=16)
    images[0].save(path, save_all=True, append_images=images[1:], resolution=DPI)
    return len(images)
