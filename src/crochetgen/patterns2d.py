"""Turn a colour chart into instructions for a specific technique.

Graphgan (single crochet rows): one chart square = one stitch. Row 1 is the
bottom row of the chart. A right-handed crocheter works row 1 from right to
left, turns, works row 2 from left to right, and so on (left-handed: mirrored).

Corner to corner (C2C): one chart square = one tile (3 dc around a ch-3 space).
Work starts at a bottom corner and goes up in diagonal rows. Each row begins
and ends at an edge of the blanket, where it either *increases* (adds a tile,
growing the edge) or *decreases* (slip stitches across the last tile, so the
row stops one tile short). The row lists colours in the order they are worked.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from enum import Enum

from .chart2d import Chart
from .compress import compress
from .pattern import Pattern, Row, RowKind
from .stitches import Terms


class Hand(str, Enum):
    RIGHT = "right"
    LEFT = "left"


# ------------------------------------------------------------------ graphgan

def graphgan_rows(chart: Chart, hand: Hand = Hand.RIGHT) -> list[list[str]]:
    """Colour letters per row in the order they are worked; row 1 first."""
    letters = chart.letters()[::-1]  # bottom row first
    out = []
    for i, row in enumerate(letters):
        right_to_left = (i % 2 == 0) == (hand is Hand.RIGHT)
        out.append(list(row[::-1] if right_to_left else row))
    return out


def _worked_order(rows_bottom_first, hand: Hand) -> list[list]:
    out = []
    for i, row in enumerate(rows_bottom_first):
        right_to_left = (i % 2 == 0) == (hand is Hand.RIGHT)
        out.append(list(row[::-1] if right_to_left else row))
    return out


def graphgan_pattern(chart: Chart, hand: Hand = Hand.RIGHT, terms: Terms = Terms.US,
                     name: str = "Graphgan") -> Pattern:
    """Rows of sc; with smooth edges (``chart.edge_offsets``) rows of hdc with some sc and dc."""
    rows = [Row(RowKind.CHAIN, chain=chart.cols)]
    stitches = _worked_order(chart.stitch_keys()[::-1], hand)
    for worked, kinds in zip(graphgan_rows(chart, hand), stitches):
        tokens, prev = [], None
        for j, (letter, kind) in enumerate(zip(worked, kinds)):
            # Name the colour at the start of every row and at every change.
            tokens.append((str(kind), letter if (j == 0 or letter != prev) else None))
            prev = letter
        rows.append(Row(RowKind.ROW, compress(tokens), chart.cols))
    return Pattern(rows, name=name, terms=terms, colors={p.letter: p.name for p in chart.palette})


# ------------------------------------------------------------------ C2C

class Corner(str, Enum):
    BOTTOM_RIGHT = "bottom-right"
    BOTTOM_LEFT = "bottom-left"


class Edge(str, Enum):
    BOTTOM = "bottom edge"
    SIDE = "side edge"


@dataclass(frozen=True)
class C2CRow:
    number: int
    colors: tuple[str, ...]  # letters in working order
    start_edge: Edge
    start: str  # "increase" or "decrease" (row 1: "start")
    end: str

    @property
    def tiles(self) -> int:
        return len(self.colors)


def c2c_rows(chart: Chart, corner: Corner = Corner.BOTTOM_RIGHT) -> list[C2CRow]:
    """Diagonal rows from the start corner.

    Coordinates from the start corner: x runs along the bottom edge (0..W-1),
    y runs up the side edge (0..H-1). Row k works the diagonal x + y = k - 1.
    Row 2 starts at the side edge (its first tile is the new one chained off the
    top of tile 1), so even rows start at the side edge and odd rows at the bottom.
    """
    letters = chart.letters()
    H, W = letters.shape

    def at(x: int, y: int) -> str:
        col = W - 1 - x if corner is Corner.BOTTOM_RIGHT else x
        return str(letters[H - 1 - y, col])

    out = []
    for d in range(W + H - 1):
        k = d + 1
        ys = range(max(0, d - W + 1), min(d, H - 1) + 1)  # cells on this diagonal, bottom upward
        bottom_action = "increase" if d <= W - 1 else "decrease"
        side_action = "increase" if d <= H - 1 else "decrease"
        if k % 2 == 1:  # odd: start at bottom edge, travel up
            order, start_edge, start, end = list(ys), Edge.BOTTOM, bottom_action, side_action
        else:
            order, start_edge, start, end = list(reversed(ys)), Edge.SIDE, side_action, bottom_action
        if k == 1:
            start = end = "start"
        out.append(C2CRow(k, tuple(at(d - y, y) for y in order), start_edge, start, end))
    return out


def check_c2c(rows: list[C2CRow], width: int, height: int) -> list[str]:
    """Problems with a C2C row list (empty when it is consistent)."""
    problems = []
    if sum(r.tiles for r in rows) != width * height:
        problems.append(f"tiles add up to {sum(r.tiles for r in rows)}, chart has {width * height}")
    for prev, cur in zip(rows, rows[1:]):
        delta = {"increase": 1, "decrease": -1}
        expected = prev.tiles + (delta[cur.start] + delta[cur.end]) // 2
        if cur.tiles != expected:
            problems.append(f"row {cur.number}: {cur.tiles} tiles, but its edges imply {expected}")
    return problems


def _runs(colors: tuple[str, ...]) -> str:
    out, i = [], 0
    while i < len(colors):
        j = i
        while j < len(colors) and colors[j] == colors[i]:
            j += 1
        out.append(f"{j - i}{colors[i]}")
        i = j
    return ", ".join(out)


def c2c_text(chart: Chart, corner: Corner = Corner.BOTTOM_RIGHT, terms: Terms = Terms.US,
             name: str = "C2C blanket") -> str:
    rows = c2c_rows(chart, corner)
    dc = "dc" if terms is Terms.US else "tr"
    lines = [
        f"Pattern: {name}",
        f"Technique: corner to corner (C2C), {chart.cols} x {chart.rows} tiles, start at the {corner.value} corner",
        f"Terms: {terms.value}",
        "Colors: " + ", ".join(f"{p.letter} = {p.name}" for p in chart.palette),
        "",
        f"Tile: 3 {dc} worked around a ch-3 space.",
        f"Increase at an edge: ch 6, {dc} in 4th ch from hook and next 2 ch (a new tile sticking out).",
        "Decrease at an edge: sl st across the 3 dc of the last tile, so the row ends one tile short.",
        "Colours are listed in working order, e.g. '3A, 1B' = 3 tiles in A, then 1 in B.",
        "",
    ]
    for r in rows:
        if r.number == 1:
            lines.append(f"Row 1 (1 tile): {_runs(r.colors)}")
            continue
        lines.append(
            f"Row {r.number} ({r.tiles} tile{'' if r.tiles == 1 else 's'}; begin at {r.start_edge.value}: {r.start}, end: {r.end}): {_runs(r.colors)}"
        )
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ tapestry

def tapestry_rows(chart: Chart, hand: Hand = Hand.RIGHT, in_round: bool = False,
                  lean: float = 0.0) -> list[list[str]]:
    """Colour letters per row/round in working order, row 1 first.

    Flat: like a graphgan, direction alternates. In the round: every round is
    worked with the right side facing, so every round reads the same way
    (right to left for right-handers). ``lean`` is how many stitches per round
    the design drifts to the left as you look at it (measure it on a striped
    test tube; negative for drift to the right); each round's chart row is
    shifted the other way so vertical lines come out straight.
    """
    if not in_round:
        return graphgan_rows(chart, hand)
    letters = chart.letters()[::-1]
    out = []
    for i, row in enumerate(letters):
        shift = int(round(i * lean))
        row = np.roll(row, shift)  # move the design right by `shift` to cancel a leftward drift
        out.append(list(row[::-1] if hand is Hand.RIGHT else row))
    return out


def tapestry_pattern(chart: Chart, hand: Hand = Hand.RIGHT, terms: Terms = Terms.US,
                     name: str = "Tapestry", in_round: bool = False, lean: float = 0.0) -> Pattern:
    kind_start = RowKind.CHAIN_RING if in_round else RowKind.CHAIN
    kind_row = RowKind.ROUND if in_round else RowKind.ROW
    rows = [Row(kind_start, chain=chart.cols)]
    for worked in tapestry_rows(chart, hand, in_round, lean):
        tokens, prev = [], None
        for j, letter in enumerate(worked):
            tokens.append(("sc", letter if (j == 0 or letter != prev) else None))
            prev = letter
        used = sorted(set(worked))
        carry = [c for c in used if c != worked[0]]
        note = f"carry {', '.join(carry)}" if carry else ""
        rows.append(Row(kind_row, compress(tokens), chart.cols, note=note))
    return Pattern(rows, name=name, terms=terms, colors={p.letter: p.name for p in chart.palette})


# ------------------------------------------------------------------ filet

FILET_HEADER = """Filet crochet: each chart square is a block (filled) or a space (open), 3 stitches wide.
Neighbouring squares share their edge {dc}, so a row of N squares has 3N + 1 stitches.
Block (bl): {dc} in next 3 sts (over a space: 2 {dc} in the ch-2 space, {dc} in next {dc}).
Space (sp): ch 2, skip 2 sts, {dc} in next {dc}.
Every row after row 1 begins: ch 3 (counts as first {dc}), turn. Work the last {dc} in the top of the turning ch.
"""


def filet_rows(chart: Chart, hand: Hand = Hand.RIGHT) -> list[list[str]]:
    """'X' (block) / 'O' (space) per row in working order, row 1 first."""
    return graphgan_rows(chart, hand)


def _filet_runs(cells: list[str]) -> str:
    out, i = [], 0
    while i < len(cells):
        j = i
        while j < len(cells) and cells[j] == cells[i]:
            j += 1
        out.append(f"{j - i} {'bl' if cells[i] == 'X' else 'sp'}")
        i = j
    return ", ".join(out)


def check_filet(rows: list[list[str]], width: int) -> list[str]:
    problems = []
    for n, r in enumerate(rows, 1):
        stitches = 1 + 3 * len(r)  # shared edge stitch + 3 per square
        if len(r) != width or stitches != 3 * width + 1:
            problems.append(f"row {n}: {len(r)} squares ({stitches} sts), expected {width} ({3 * width + 1} sts)")
        if set(r) - {"X", "O"}:
            problems.append(f"row {n}: unknown squares {sorted(set(r) - {'X', 'O'})}")
    return problems


def filet_text(chart: Chart, hand: Hand = Hand.RIGHT, terms: Terms = Terms.US, name: str = "Filet") -> str:
    dc = "dc" if terms is Terms.US else "tr"
    rows = filet_rows(chart, hand)
    first = rows[0][0] if rows else "X"
    lines = [
        f"Pattern: {name}",
        f"Technique: filet crochet, {chart.cols} x {chart.rows} squares",
        f"Terms: {terms.value}",
        "",
        FILET_HEADER.format(dc=dc),
        f"Foundation: ch {3 * chart.cols + 3}.",
        ("Row 1: " + (f"{dc} in 4th ch from hook and next 2 ch (first block)" if first == "X"
                      else f"ch 2 more, {dc} in 8th ch from hook (first space)")
         + f", then work the rest of the row: {_filet_runs(rows[0])} in total ({3 * chart.cols + 1} sts)"),
    ]
    for n, r in enumerate(rows[1:], 2):
        lines.append(f"Row {n}: {_filet_runs(r)} ({3 * chart.cols + 1} sts)")
    return "\n".join(lines) + "\n"
