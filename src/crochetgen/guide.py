"""The pattern as a guide for a person: the same rounds as ``pattern.txt``, ready to be laid out
in several styles.

``pattern.txt`` stays the exact, machine-readable text (``text.parse`` reads it back). A ``Guide``
holds what a page or a screen needs instead: every round split where the yarn changes, always with
the name of the colour, in short words and in whole sentences, with markers where other pieces
will be sewn on and pictures of the toy so far. ``guide_pages`` prints it (pattern book, plain
words, stitch map) and ``guide_follow`` turns it into a page to tap through round by round.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np

from .color import color_name
from .compress import compress
from .pattern import Op, Pattern, Repeat, Row, RowKind
from .stitches import Terms, spec
from .text import _oval_text, _turning_chain

STYLES = {"book": "Pattern book", "words": "Plain words", "map": "Stitch map"}  # the ones to print
PLAIN_RGB = (232, 190, 150)  # a toy without yarn colours
GHOST = np.array([226.0, 226, 230])  # rounds still to make

_LONG = {Terms.US: {"sc": "single crochet", "hdc": "half double crochet", "dc": "double crochet"},
         Terms.UK: {"sc": "double crochet", "hdc": "half treble crochet", "dc": "treble crochet"}}
_UNITS = {"tile": ("tile", "tiles"), "bl": ("block", "blocks"), "sp": ("space", "spaces")}


# ------------------------------------------------------------------ what a guide holds

class Unit(Op):
    """Like ``Op``, for chart squares made of several stitches: tiles, blocks and spaces."""

    def __post_init__(self) -> None:
        if self.stitch not in _UNITS:
            super().__post_init__()


@dataclass(frozen=True)
class Part:
    """Stitches in one colour, or (``say``) something to do between them, in short and long words."""

    color: str = ""
    change: bool = False  # the yarn changes just before these stitches
    items: tuple = ()  # pattern items without colours
    runs: tuple[tuple[str, int], ...] = ()  # (stitch, how many in a row), in working order
    say: tuple[str, str] | None = None


@dataclass
class Round:
    number: int
    parts: list[Part]
    count: int | None  # what to have at the end
    notes: list[str] = field(default_factory=list)
    marks: list[str] = field(default_factory=list)  # where to clip a marker
    ring: bool = False
    way: str = ""  # flat charts: "left" or "right", the way you work
    more: int | None = None  # stitches more (or fewer) than the round before

    @property
    def colors(self) -> list[str]:
        return [p.color for p in self.parts if p.runs]


@dataclass
class Shot:
    """A picture of a piece that can be shown finished up to any round."""

    full: np.ndarray  # (h, w, 3) uint8
    ghost: np.ndarray
    level: np.ndarray  # (h, w): the round each pixel belongs to (1, 2, ...), 0 outside
    pixelated: bool = False

    def upto(self, n: int):
        from PIL import Image

        return Image.fromarray(np.where((self.level > n)[..., None], self.ghost, self.full).astype(np.uint8))


@dataclass
class Section:
    title: str
    rounds: list[Round]
    make: int = 1
    letter: str = ""  # the piece's letter in pattern.txt and in the pictures
    word: str = "Round"
    unit: str = "stitches"
    start: tuple[str, str] | None = None  # the foundation chain
    shot: Shot | None = None

    @property
    def flat(self) -> bool:
        return self.word == "Row" or bool(self.rounds and self.rounds[0].way)

    def groups(self) -> list[tuple[Round, int]]:
        """(round, number of the last one like it): rounds that read the same are written once."""
        out: list[tuple[Round, int]] = []
        for r in self.rounds:
            if out:
                a, last = out[-1]
                b = replace(r.parts[0], change=a.parts[0].change) if r.parts else None
                same = r.parts == a.parts or (a.parts and a.parts[0].change and not r.parts[0].change
                                              and [b] + r.parts[1:] == a.parts)
                if (same and r.count == a.count and r.notes == a.notes and not r.marks and not a.marks
                        and not (r.ring or a.ring) and (r.more == a.more or not r.more)):
                    out[-1] = (a, r.number)
                    continue
            out.append((r, r.number))
        return out

    def phases(self) -> list[tuple[str, list[tuple[Round, int]]]]:
        """The groups under headings that say what the piece does: wider, the same, narrower."""
        names = {1: "It gets wider", 0: "It stays the same width", -1: "It gets narrower"}
        out: list[tuple[int, list]] = []
        for g, last in self.groups():
            t = 1 if g.number == 1 else int(np.sign(g.more or 0))
            if out and (out[-1][0] == t or (t == 0 and last == g.number)):
                out[-1][1].append((g, last))
            else:
                out.append((t, [(g, last)]))
        return [(names[t], gs) for t, gs in out]


@dataclass
class Sewing:
    title: str
    say: str
    pins: list[tuple[str, list[tuple[str, str]]]]  # (heading, [(on this piece, on the other piece)])
    picture: object = None  # PIL image


@dataclass
class Guide:
    name: str
    terms: Terms
    colors: dict[str, tuple[str, tuple[int, int, int]]]  # letter -> name, rgb
    sections: list[Section]
    facts: list[tuple[str, str]] = field(default_factory=list)
    amounts: dict[str, str] = field(default_factory=dict)  # letter -> how much yarn
    tips: list[str] = field(default_factory=list)
    sewing: list[Sewing] = field(default_factory=list)
    details: list[str] = field(default_factory=list)
    picture: object = None
    report: str = ""
    charts: Callable[[], list] | None = None  # chart pages to print (flat patterns)

    # ------------------------------------------------------------ words
    def stitch(self, key: str, n: int = 1) -> str:
        if key in _UNITS:
            return key if key != "tile" else _UNITS[key][n != 1]
        return spec(key).name(self.terms)

    def short(self, items) -> str:
        """Short pattern words: ``(6 sc, inc, 1 sc) × 4``."""
        return ", ".join(self._short(i) for i in items)

    def _short(self, i) -> str:
        if isinstance(i, Repeat):
            return f"({self.short(i.body)}) × {i.times}"
        if i.stitch in ("inc", "dec"):
            return i.stitch if i.count == 1 else f"{i.count} {i.stitch}"
        return f"{i.count} {self.stitch(i.stitch, i.count)}"

    def long(self, items) -> list[str]:
        """Whole words, one entry per thing to do."""
        return [self._long(i) for i in items]

    def _long(self, i) -> str:
        if isinstance(i, Repeat):
            return f"do this {_times(i.times)}: " + ", then ".join(self.long(i.body))
        if i.stitch in _UNITS:
            return f"{i.count} {_UNITS[i.stitch][i.count != 1]}"
        sc = _LONG[self.terms]["sc"]
        if i.stitch in ("inc", "dec"):
            one = f"2 {sc} in the same stitch" if i.stitch == "inc" else f"{sc} 2 stitches together"
            return one if i.count == 1 else f"{one} ({_times(i.count)} in a row)"
        if i.stitch == "slst":
            return f"{i.count} slip stitch" + ("es" if i.count > 1 else "")
        return f"{i.count} {_LONG[self.terms][i.stitch]}"

    def stitches_used(self) -> list[str]:
        used = {k for s in self.sections for r in s.rounds for p in r.parts for k, _ in p.runs}
        return [k for k in ("sc", "hdc", "dc", "slst", "inc", "dec", "tile", "bl", "sp") if k in used]


def _times(n: int) -> str:
    return "twice" if n == 2 else f"{n} times"


def sentence(text: str) -> str:
    text = text.strip()
    return text[:1].upper() + text[1:] + ("" if text[-1:] in ".!?" else ".") if text else ""


def and_list(words: list) -> str:
    words = [str(w) for w in words]
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


# ------------------------------------------------------------------ colours

def named_colors(entries: dict[str, tuple[str, tuple]]) -> dict[str, tuple[str, tuple[int, int, int]]]:
    """Names to print: without colour codes, and never the same name for two yarns."""
    out = {}
    for L, (name, rgb) in entries.items():
        rgb = tuple(int(v) for v in rgb)
        name = re.sub(r"\s*\(?#[0-9a-fA-F]{6}\)?", "", name or "").strip() or color_name(rgb)
        out[L] = (name[:1].upper() + name[1:], rgb)
    twice = {n for n, k in Counter(n.lower() for n, _ in out.values()).items() if k > 1}
    return {L: (f"{n} ({L})" if n.lower() in twice else n, rgb) for L, (n, rgb) in out.items()}


# ------------------------------------------------------------------ rounds

def _expand_colors(items):
    """Repeats with a colour change inside written out, so every part has one colour."""
    def has(i):
        return any(map(has, i.body)) if isinstance(i, Repeat) else i.color is not None

    for i in items:
        if isinstance(i, Repeat) and has(i):
            for _ in range(i.times):
                yield from _expand_colors(i.body)
        else:
            yield i


def _runs(items) -> tuple[tuple[str, int], ...]:
    out: list[list] = []
    for key, _ in Row(RowKind.ROUND, tuple(items)).stitches():
        if out and out[-1][0] == key and key not in ("inc", "dec"):
            out[-1][1] += 1
        else:
            out.append([key, 1])
    return tuple((k, n) for k, n in out)


def _parts(items, color: str, before: str | None) -> tuple[list[Part], str]:
    """Items split where the yarn changes. ``color``: the yarn in use; ``before``: the yarn the last
    stitch was made with (None at the very start: nothing to change)."""
    groups: list[tuple[str, list]] = []
    for i in _expand_colors(items):
        if isinstance(i, Op) and i.color is not None:
            color, i = i.color, Unit(i.stitch, i.count)
        if groups and groups[-1][0] == color:
            last = groups[-1][1][-1]
            if isinstance(i, Op) and isinstance(last, Op) and last.stitch == i.stitch:
                groups[-1][1][-1] = Unit(i.stitch, last.count + i.count)
            else:
                groups[-1][1].append(i)
        else:
            groups.append((color, [i]))
    out = []
    for c, its in groups:
        out.append(Part(c, before is not None and c != before, tuple(its), _runs(its)))
        before = c
    return out, color


def rounds_of(pattern: Pattern, colors: dict[str, tuple], ways: Callable[[int], str] | None = None) -> list[Round]:
    """The rows of a pattern, each stitch with its colour. The foundation chain is left out."""
    t = pattern.terms
    color, before = next(iter(colors)), None
    out: list[Round] = []
    chained = pattern.starts_with_chain
    for k, row in enumerate(pattern.rows):
        if row.kind in (RowKind.CHAIN, RowKind.CHAIN_RING):
            continue
        n = k if chained else k + 1
        if row.kind is RowKind.OVAL:
            color = next((c for _, c in row.stitches() if c), color)
            short = re.sub(r"^\[\w+\] ", "", _oval_text(row, t))
            sc, m = _LONG[t]["sc"], row.chain
            other = f"1 {sc} in each of the next {m - 2} chains, then " if m > 3 else f"1 {sc}, then " if m == 3 else ""
            along = f"1 {sc} in each of the next {m - 1} chains" if m > 2 else f"1 {sc}"
            long = (f"Chain {m + 1}. Start in the 2nd chain from the hook: {along}, then 3 {sc} in the last chain. "
                    f"Turn the work and go along the other side of the chain: {other}2 {sc} in the last chain.")
            parts, before = [Part(color, say=(short, long))], color
        elif row.short:
            tokens, cut, w = row.stitches(), row.turn_index(), row.short.width
            a, color = _parts(compress(tokens[:cut]), color, before)
            sc, lsc = spec("sc").name(t), _LONG[t]["sc"]
            say = Part(color, say=(f"turn, {sc} {w} back, turn, {sc} {w} forward",
                                   f"Turn without chaining. Work {w} {lsc} back. Turn again and work "
                                   f"{w} {lsc} forward over them"))
            b, color = _parts(compress(tokens[cut:]), color, color) if cut < len(tokens) else ([], color)
            parts, before = a + [say] + b, color
        else:
            parts, color = _parts(row.items, color, before)
            before = color
        notes = [_note(row.note, colors)] if row.note else []
        count = row.stated_count if row.stated_count is not None else row.produces()
        if row.kind is RowKind.ROW:
            nxt = pattern.rows[k + 1] if k + 1 < len(pattern.rows) else None
            if nxt is not None:
                ch = _turning_chain(nxt)
                parts = parts + [Part(color, say=(f"ch {ch}, turn", f"Chain {ch} and turn"))]
        more = count - out[-1].count if out else None
        out.append(Round(n, parts, count, notes, ring=row.kind is RowKind.MAGIC_RING, way=ways(n) if ways else "",
                         more=more))
    return out


def _note(note: str, colors: dict[str, tuple]) -> str:
    if m := re.fullmatch(r"carry ([A-Z](?:, [A-Z])*)", note):
        return f"Carry {and_list([colors[c][0] for c in m[1].split(', ')])} along inside the stitches."
    return sentence(note)


# ------------------------------------------------------------------ pictures

def _outlines(V, F, colors, turn: float, w: int, h: int, fit=None, elevation: float = 12.0):
    """Draw a mesh twice over: its colours, and which triangle each pixel shows (-1: none)."""
    from PIL import Image, ImageDraw

    from .render3d import _draw, view_matrix

    R = view_matrix(turn, elevation)
    box = (V[np.unique(F)] if fit is None else fit) @ R.T
    lo, hi = box.min(axis=0), box.max(axis=0)
    mid, k = (lo + hi) / 2, 2
    s = 0.94 * min(w / max(hi[0] - lo[0], 1e-9), h / max(hi[2] - lo[2], 1e-9))
    v = V @ R.T - mid
    im = Image.new("RGB", (k * w, k * h), "white")
    _draw(ImageDraw.Draw(im), v, F, colors, k * w / 2, k * h / 2, k * s)
    ids = Image.new("I", (w, h), 0)
    d = ImageDraw.Draw(ids)
    tri = v[F]
    for i in np.argsort(tri[:, :, 1].mean(axis=1))[::-1]:
        p = [(w / 2 + q[0] * s, h / 2 - q[2] * s) for q in tri[i]]
        d.polygon(p, fill=int(i) + 1, outline=int(i) + 1)
    return im.resize((w, h), Image.LANCZOS), np.asarray(ids) - 1


def piece_shot(sim, stitch_rgb, *, w: int = 520, h: int = 480) -> Shot:
    """The simulated piece standing on its first round, its colours towards you."""
    P, F = np.asarray(sim.positions, float), np.asarray(sim.triangles)
    rounds = [np.asarray(r) for r in sim.rounds]
    level = np.full(len(P), -1)
    rgb = np.tile(np.array(PLAIN_RGB, float), (len(P), 1))
    for i, idx in enumerate(rounds):
        level[idx] = i + 1
        if stitch_rgb is not None:
            n = min(len(idx), len(stitch_rgb[i]))
            rgb[idx[:n]] = stitch_rgb[i][:n]
    level[sim.bottom] = 1
    rgb[sim.bottom] = rgb[rounds[0]].mean(axis=0)
    if sim.top is not None:
        level[sim.top] = len(rounds)
        rgb[sim.top] = rgb[rounds[-1]].mean(axis=0)
    for _ in range(len(P)):  # stitches hidden under short rows, the chain of an oval start
        near = [(a, b) for t in F for a in t for b in t if level[a] < 0 <= level[b]] if (level[F] < 0).any() else []
        if not near:
            break
        for a, b in near:
            level[a], rgb[a] = max(level[a], level[b]), rgb[b]
    axis = P[rounds[-1]].mean(axis=0) - P[rounds[0]].mean(axis=0)
    if np.linalg.norm(axis) < 1e-6:
        axis = np.array([0.0, 0, 1])
    axis /= np.linalg.norm(axis)
    u = np.cross(axis, [1.0, 0, 0] if abs(axis[0]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    Q = (P - P[np.unique(F)].mean(axis=0)) @ np.array([u, np.cross(axis, u), axis]).T
    odd = np.linalg.norm(rgb - np.median(rgb, axis=0), axis=1) > 40
    look = Q[odd].mean(axis=0) if odd.any() else np.array([0.0, -1, 0])
    turn = 25 - 90 - np.degrees(np.arctan2(look[1], look[0]))
    colors = rgb[F].mean(axis=1)
    full, ids = _outlines(Q, F, colors, turn, w, h)
    ghost, _ = _outlines(Q, F, np.tile(GHOST, (len(F), 1)), turn, w, h)
    lv = np.r_[level[F].max(axis=1), 0]  # the last one: no triangle there
    return Shot(np.asarray(full), np.asarray(ghost), lv[ids])


def chart_shot(rgb: np.ndarray, level: np.ndarray) -> Shot:
    """A flat chart, one pixel per stitch (top row first)."""
    ghost = (0.25 * rgb + 0.75 * 255).astype(np.uint8)
    return Shot(rgb.astype(np.uint8), ghost, level.astype(int), pixelated=True)


# ------------------------------------------------------------------ toys

def _piece_title(label: str, letter: str) -> str:
    m = re.fullmatch(r"part \((.*)\)", label)
    name = f"{m[1].replace(', ', ' ')} part" if m else label
    return name[:1].upper() + name[1:] if name else f"Piece {letter}"


def _one(title: str, make: int) -> str:
    return title[:-1] if make > 1 and title.endswith("s") else title


def _mid(title: str) -> str:
    return title[:1].lower() + title[1:] if not re.search(r" [A-Z]$", title) else title


TOY_TIPS = ["Work in a spiral: do not join or turn. Move a marker to the first stitch of every round.",
            "Count at the end of every round. The big number is how many stitches you should have.",
            "Where it says “Change to”, finish the stitch before it with the new colour."]
SHORT_TIP = ("Some rounds turn back for a few stitches to make a bend. Turn without chaining, start each way in the "
             "stitch just made, then carry on at the next stitch you have not used. Count only the stitches around the edge.")


def _toy_guide(name, terms, colors, sections, size_cm, plan, stitches, report) -> Guide:
    facts = [("Size", f"about {size_cm:.0f} cm at its longest")]
    amounts = {}
    if plan is not None:
        facts += _plan_facts(plan)
        amounts = amounts_of(plan, {L: n * plan.cm_per_unit("sc") for L, n in stitches.items()})
    facts.append(("Also", "stuffing, stitch markers and a blunt needle"))
    if len(sections) > 1:
        facts.append(("Make", ", ".join(f"{s.make} {_mid(_one(s.title, s.make) if s.make == 1 else s.title)}"
                                        for s in sections)))
    tips = TOY_TIPS[:2] + (TOY_TIPS[2:] if len(colors) > 1 else [])
    if any(p.say and p.say[0].startswith("turn,") for s in sections for r in s.rounds for p in r.parts):
        tips = tips + [SHORT_TIP]
    return Guide(name, terms, colors, sections, facts, amounts, tips, report=report)


def _plan_facts(plan) -> list[tuple[str, str]]:
    strands = "" if plan.strands == 1 else f", {plan.strands} strands held together"
    return [("Yarn", f"{plan.weight.label}, {plan.fibre.name.lower()}{strands}"), ("Hook", f"{plan.hook_mm:g} mm")]


def amounts_of(plan, cm: dict[str, float]) -> dict[str, str]:
    out = {}
    for L, c in cm.items():
        a = plan.amount(c)
        out[L] = f"{max(a.grams, 1):.0f} g ({max(a.metres, 1):.0f} m)"
    return out


def _toy_colors(painted) -> dict:
    if painted is None:
        return {"A": ("Main yarn", PLAIN_RGB)}
    p = painted.palette
    return named_colors({L: (n, rgb) for L, n, rgb in zip(p.letters, p.names, p.rgb)})


def _stitch_rgb(painted, k: int):
    return None if painted is None else [painted.palette.rgb[lab] for lab in painted.labels[k]]


def guide_for_piece(name: str, pattern: Pattern, sim, *, size_cm: float, painted=None, plan=None,
                    report: str = "") -> Guide:
    """A toy made in one piece."""
    from .make3d import _stitches_by_colour

    colors = _toy_colors(painted)
    shot = piece_shot(sim, _stitch_rgb(painted, 0))
    s = Section("The toy", rounds_of(pattern, colors), shot=shot)
    g = _toy_guide(name, pattern.terms, colors, [s], size_cm, plan, _stitches_by_colour([pattern], [1], painted), report)
    g.picture = shot.upto(len(s.rounds))
    return g


def guide_for_assembly(name: str, res, terms: Terms) -> Guide:
    """A toy made in pieces (``assembly3d.AssemblyResult``), with how to sew them together."""
    from .make3d import _stitches_by_colour

    painted = res.painted
    colors = _toy_colors(painted)
    titles = [_piece_title(r.label, r.letter) for r in res.pieces]
    sections = []
    for k, (r, title) in enumerate(zip(res.pieces, titles)):
        if titles.count(title) > 1:
            title = f"{title} {r.letter}"
        sections.append(Section(title, rounds_of(r.geo.pattern, colors), r.count, r.letter,
                                shot=piece_shot(r.geo.sim, _stitch_rgb(painted, k))))
    by = {s.letter: s for s in sections}
    _add_marks(by, res.placements)
    if res.finished is not None:
        size = res.finished.size
    else:
        size = float(np.ptp(np.vstack([p.surf.V for p in res.split.pieces]), axis=0).max())
    counts = [r.count for r in res.pieces]
    g = _toy_guide(name, terms, colors, sections, size, res.yarn_plan,
                   _stitches_by_colour([r.geo.pattern for r in res.pieces], counts, painted), res.report)
    g.sewing = _sewing(by, res)
    g.details = list(res.details)
    if res.finished is not None:
        toy = res.finished.meshes()
        V, F, C = _merge(toy)
        g.picture = _outlines(V, F, C, 20.0, 460, 560)[0]
    return g


def _merge(meshes):
    at = np.cumsum([0] + [len(m[0]) for m in meshes[:-1]])
    return (np.vstack([m[0] for m in meshes]), np.vstack([m[1] + o for m, o in zip(meshes, at)]),
            np.vstack([m[2] for m in meshes]))


def _add_marks(by: dict[str, Section], places) -> None:
    """Say it while the round is on the hook: which stitches other pieces will be centred on."""
    at: dict[tuple, dict[str, list[int]]] = {}
    for pl in places:
        at.setdefault((pl.parent, pl.parent_nth, pl.centre_round), {}).setdefault(pl.child, []).append(pl.centre_stitch)
    for (parent, nth, n), children in sorted(at.items()):
        s = by[parent]
        if not 1 <= n <= len(s.rounds):
            continue
        what = []
        for child, sts in children.items():
            c = by[child]
            title = c.title if len(sts) > 1 or c.make == 1 else _one(c.title, c.make)
            what.append(f"stitch{'es' if len(sts) > 1 else ''} {and_list(sorted(sts))} for the {_mid(title)}")
        which = f"On {_mid(_one(s.title, s.make))} {nth}, clip" if nth else "Clip"
        s.rounds[n - 1].marks.append(f"{which} a marker on {and_list(what)}.")


def _sewing(by: dict[str, Section], res) -> list[Sewing]:
    order: list[str] = []  # what others are sewn onto comes first
    left = [pl for pl in res.placements]
    done = {s for s in by} - {pl.child for pl in left}
    while left:
        ready = [pl for pl in left if pl.parent in done] or left
        child = ready[0].child
        order.append(child)
        done.add(child)
        left = [pl for pl in left if pl.child != child]
    out, there = [], {s for s in by} - set(order)
    members = {r.letter: r.members for r in res.pieces}
    for letter in order:
        there.add(letter)
        s, places = by[letter], [pl for pl in res.placements if pl.child == letter]
        one = _one(s.title, s.make)
        parents = list(dict.fromkeys(pl.parent for pl in places))
        pins = []
        for pl in places:
            up = by[pl.parent]
            other = _one(up.title, up.make) + (f" {pl.parent_nth}" if pl.parent_nth else "")
            me = one + (f" {pl.nth}" if pl.nth else "")
            head = f"{me}: the middle goes on {_mid(other)}, round {pl.centre_round}, stitch {pl.centre_stitch}"
            pins.append((head, [(f"{one} edge, stitch {a}", f"{other} round {r}, stitch {k}") for a, r, k in pl.pins]))
        picture = _sewing_picture(res.finished, there, letter, members[letter]) if res.finished is not None else None
        up = and_list([_mid(by[p].title) for p in parents])
        out.append(Sewing(f"Sew the {_mid(s.title)} onto the {up}",
                          f"Stuff {'each one' if s.make > 1 else 'it'} first. The middle goes on your marker. "
                          "Pin these stitches together, check the picture, then sew all the way round.",
                          pins, picture))
    return out


def _sewing_picture(finished, there: set[str], letter: str, members: list[int]):
    """The toy so far, the new pieces in colour and numbered, from the side that shows them best."""
    from PIL import ImageDraw

    from .guide_pages import font

    show = [p for p in finished.pieces if p.letter in there]
    V, F, C = _merge([(p.V, p.F, p.yarn[p.F].mean(axis=1) if p.letter == letter
                       else np.tile(GHOST - 14, (len(p.F), 1))) for p in show])
    owner = np.concatenate([np.full(len(p.F), p.index) for p in show])
    fit = np.vstack([p.V[np.unique(p.F)] for p in finished.pieces])
    best = None  # from the front, unless another side shows the new pieces much better
    for turn in (20.0, 110.0, 200.0, 290.0):
        _, ids = _outlines(V, F, C, turn, 85, 105, fit)
        seen = np.where(ids >= 0, owner[ids], -1)
        score = min(int((seen == m).sum()) for m in members), int(np.isin(seen, members).sum())
        if best is None or score > (1.6 * best[0][0], 1.6 * best[0][1]):
            best = score, turn
    im, ids = _outlines(V, F, C, best[1], 340, 420, fit)
    if len(members) > 1:
        seen = np.where(ids >= 0, owner[ids], -1)
        d = ImageDraw.Draw(im)
        for n, m in enumerate(members, 1):
            y, x = np.nonzero(seen == m)
            if len(x) < 30:
                continue
            i = np.argmin(np.hypot(x - x.mean(), y - y.mean()))
            d.ellipse([x[i] - 13, y[i] - 13, x[i] + 13, y[i] + 13], fill="white", outline=(28, 36, 48), width=2)
            d.text((x[i], y[i]), str(n), fill=(28, 36, 48), font=font(19, True), anchor="mm")
    return im


# ------------------------------------------------------------------ flat charts

def _run_parts(cells, before: str | None, key=lambda c: "sc", color=lambda c: c) -> tuple[list[Part], str | None]:
    tokens = [(key(c), color(c)) for c in cells]
    items, last = [], None
    for k, c in tokens:
        items.append(Unit(k, 1, c if c != last else None))
        last = c
    parts, _ = _parts(items, tokens[0][1], before)
    return parts, last


def guide_for_chart(chart, job, *, pattern: Pattern | None = None, report: str = "", amounts=None, plan=None,
                    charts=None) -> Guide:
    """A flat chart in any technique. ``pattern``: its rows, for the ones made of plain rows."""
    from .patterns2d import Hand, c2c_rows, filet_rows

    H, W = chart.rows, chart.cols
    colors = named_colors({p.letter: (p.name, p.rgb) for p in chart.palette})
    rgb = np.array([p.rgb for p in chart.palette], np.uint8)[chart.grid]
    level = np.repeat(np.arange(H, 0, -1)[:, None], W, axis=1)
    right = job.hand is Hand.RIGHT
    t, dc = job.terms, spec("dc").name(job.terms)
    ldc = _LONG[t]["dc"]
    word, unit, start = "Row", "stitches", None

    def way(n: int) -> str:
        return "left" if (n % 2 == 1) == right else "right"

    if job.technique == "c2c":
        unit = "tiles"
        corner_right = job.corner.value == "bottom-right"
        x = np.arange(W)[::-1] if corner_right else np.arange(W)
        level = x[None, :] + np.arange(H)[::-1][:, None] + 1
        rounds, before = [], None
        short = {"increase": "add a tile", "decrease": "sl st across the last tile"}
        for r in c2c_rows(chart, job.corner):
            parts, before = _run_parts(r.colors, before, key=lambda _: "tile")
            if r.number > 1:
                edge = r.start_edge.value
                parts = ([Part(say=(f"start at the {edge}: {short[r.start]}", f"Start at the {edge}: {short[r.start]}"))]
                         + parts + [Part(say=(f"end: {short[r.end]}", f"At the end: {short[r.end]}"))])
            rounds.append(Round(r.number, parts, r.tiles))
        tips = [f"Start at the {job.corner.value.replace('-', ' ')} corner and work in diagonal rows. Turn after every row.",
                f"One tile is 3 {dc} worked around a ch-3 space.",
                f"Add a tile: ch 6, {dc} in the 4th ch from the hook and in the next 2 ch.",
                f"Sl st across the last tile: slip stitch over its 3 {dc}, so the row gets one tile shorter there.",
                "The number at the end of a row is how many tiles it has."]
    elif job.technique == "filet":
        unit, rounds = "stitches", []
        colors = {"A": ("Your thread", colors.get("X", ("", (70, 70, 80)))[1])}
        rows = filet_rows(chart, job.hand)
        for n, cells in enumerate(rows, 1):
            rest = cells[1:] if n == 1 else cells  # the first square of row 1 comes out of the chain
            parts, _ = _run_parts(rest, "A", key=lambda c: "bl" if c == "X" else "sp", color=lambda c: "A")
            if n == 1:
                first = ((f"{dc} in 4th ch from hook and next 2 ch makes the first block",
                          f"Work 1 {ldc} in the 4th chain from the hook and in the next 2 chains: this is the first block")
                         if cells[0] == "X" else
                         (f"ch 2 more, {dc} in 8th ch from hook makes the first space",
                          f"Chain 2 more, then 1 {ldc} in the 8th chain from the hook: this is the first space"))
                parts = [Part(say=first)] + parts
            else:
                parts = [Part(say=("ch 3, turn", "Chain 3 and turn"))] + parts
            rounds.append(Round(n, parts, 3 * W + 1, way=way(n)))
        start = (f"ch {3 * W + 3}", f"Chain {3 * W + 3}")
        tips = ["Every square of the chart is a filled block (bl) or an open space (sp), 3 stitches wide.",
                f"Block: {dc} in the next 3 stitches (over a space: 2 {dc} in the space, then {dc} in the next {dc}).",
                f"Space: ch 2, skip 2 stitches, {dc} in the next {dc}.",
                f"The ch 3 at the start counts as the first {dc}. Work the last {dc} of a row in the top of it.",
                "The number at the end of a row counts stitches, not squares."]
    else:
        in_round = pattern.in_the_round
        word = "Round" if in_round else "Row"
        rounds = rounds_of(pattern, colors, (lambda n: "left" if right else "right") if in_round else way)
        if in_round:
            start = (f"ch {W}, join with sl st into a ring (do not twist)",
                     f"Chain {W} and join with a slip stitch into a ring. Do not twist the chain")
        else:
            ch = _turning_chain(pattern.rows[1])
            start = (f"ch {W}, plus {ch} ch to turn", f"Chain {W}, plus {ch} more to turn")
        tips = ["Row 1 is the bottom row of the chart. The arrow shows which way to read each row on the chart."
                if not in_round else "Round 1 is the bottom row of the chart. Every round goes the same way.",
                "Finish the last stitch before a new colour with the new yarn.",
                f"Every {word.lower()} has {W} stitches. Count them often."]
        if chart.smooth_edges:
            tips.append(f"Most stitches are {spec('hdc').name(t)}. Some along outlines are taller or shorter: "
                        "watch for the other stitch names.")
        if job.technique.startswith("tapestry"):
            tips.append("Carry the colours you are not using inside the stitches.")
    section = Section("The picture", rounds, word=word, unit=unit, start=start, shot=chart_shot(rgb, level))
    w_cm, h_cm = chart.size_cm
    facts = [("Size", f"about {w_cm:.0f} × {h_cm:.0f} cm"),
             ("Chart", f"{W} × {H} {'tiles' if unit == 'tiles' else 'squares' if job.technique == 'filet' else 'stitches'}")]
    if plan is not None:
        facts += _plan_facts(plan)
    g = Guide(job.name, t, colors, [section], facts, amounts or {}, tips, report=report, charts=charts)
    from PIL import Image

    from .render import cell_size

    cw, ch = cell_size(chart, 20, job.technique == "c2c")
    s = min(460 / (W * cw), 460 / (H * ch))
    g.picture = Image.fromarray(rgb).resize((max(1, round(W * cw * s)), max(1, round(H * ch * s))), Image.NEAREST)
    return g


# ------------------------------------------------------------------ files

def write_guide(out, g: Guide, style: str = "book") -> None:
    """``pattern.pdf`` in a style (see ``STYLES``) and ``follow-along.html``."""
    from pathlib import Path

    from .guide_follow import write_follow
    from .guide_pages import write_guide_pdf

    write_guide_pdf(Path(out) / "pattern.pdf", g, style)
    write_follow(Path(out) / "follow-along.html", g)
