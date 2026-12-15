"""Stitch graph: one node per physical stitch.

Each stitch records which row it is in, its kind, its yarn colour, and ``base``:
the stitches of the row below it is worked into. The sequence of stitch ids is
the order the crocheter makes them, so consecutive ids are neighbours along the
yarn. These two relations (along the yarn, and into the row below) are all a
simulator needs to rebuild the fabric's shape.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .pattern import Pattern, RowKind
from .stitches import spec


class PatternError(ValueError):
    """The pattern cannot be crocheted as written (e.g. a row uses more stitches than exist)."""


@dataclass(frozen=True)
class Stitch:
    id: int
    row: int  # index into Pattern.rows
    kind: str  # stitch key, or "ch" for foundation chain, "ring" never appears
    color: str | None
    base: tuple[int, ...]  # ids of stitches below this one is worked into


@dataclass
class Turn:
    """The two covered layers of a short-row pair, in round order.
    The third layer replaces the original stitches on the live edge."""
    start: int
    base: list[int]
    middle: list[int]


@dataclass
class StitchGraph:
    stitches: list[Stitch] = field(default_factory=list)
    rows: list[list[int]] = field(default_factory=list)  # live ids per row, in working order
    in_the_round: bool = False
    turns: dict[int, Turn] = field(default_factory=dict)
    chain: list[int] = field(default_factory=list)  # an oval start's foundation chain, in the order made

    def before_turn(self, r: int) -> list[int]:
        row = self.rows[r]
        if r not in self.turns:
            return row
        t = self.turns[r]
        return row[:t.start] + t.base + row[t.start + len(t.base):]

    def row_counts(self) -> list[int]:
        return [len(r) for r in self.rows]

    def children(self) -> dict[int, list[int]]:
        out: dict[int, list[int]] = {s.id: [] for s in self.stitches}
        for s in self.stitches:
            for b in s.base:
                out[b].append(s.id)
        return out


def build_graph(pattern: Pattern) -> StitchGraph:
    """Build the stitch graph, raising ``PatternError`` if the pattern does not add up."""
    g = StitchGraph(in_the_round=pattern.in_the_round)
    flat = pattern.flat(include_short=False)
    for r, (row, stitches) in enumerate(zip(pattern.rows, flat)):
        ids: list[int] = []
        if row.short is not None:
            try:
                row.turn_index()
            except ValueError as exc:
                raise PatternError(f"row {r + 1}: {exc}") from exc
        if row.kind in (RowKind.CHAIN, RowKind.CHAIN_RING):
            if r != 0:
                raise PatternError(f"row {r + 1}: a foundation chain must be the first row")
            for _, color in stitches:
                ids.append(_add(g, r, "ch", color, ()))
        elif row.kind is RowKind.OVAL:
            if r != 0:
                raise PatternError(f"row {r + 1}: an oval start must be the first round")
            first = stitches[0][1] if stitches else None
            g.chain = [_add(g, r, "ch", first, ()) for _ in range(row.chain)]
            # the side nearest the hook first (sc in the 2nd ch from the hook, along to the first ch
            # made), then round the end and back along the other side of the same chain stitches
            below = g.chain[::-1] + g.chain
            pos = 0
            for key, color in stitches:
                sp = spec(key)
                if pos + sp.consumes > len(below):
                    raise PatternError(f"round 1: needs more than the {len(below)} places along both sides of the chain")
                base = tuple(below[pos:pos + sp.consumes])
                pos += sp.consumes
                for _ in range(sp.produces):
                    ids.append(_add(g, r, "sc" if key == "inc" else key, color, base))
            if pos != len(below):
                raise PatternError(f"round 1: works {pos} of the {len(below)} places along both sides of the chain")
        elif row.kind is RowKind.MAGIC_RING:
            if r != 0:
                raise PatternError(f"row {r + 1}: a magic ring must be the first round")
            for key, color in stitches:
                if spec(key).consumes != 1 or spec(key).produces != 1:
                    raise PatternError(f"round 1: only plain stitches can go into a magic ring, got {key}")
                ids.append(_add(g, r, key, color, ()))
        else:
            if r == 0:
                raise PatternError("row 1 must be a magic ring or a foundation chain")
            prev = g.rows[r - 1]
            if row.kind is RowKind.ROW:
                if g.in_the_round:
                    raise PatternError(f"row {r + 1}: flat row in a pattern worked in the round")
                below = list(reversed(prev))  # turned the work: walk the row below backwards
            else:
                if not g.in_the_round:
                    raise PatternError(f"row {r + 1}: round in a pattern worked flat")
                below = list(prev)  # spiral: keep going the same way
            pos = 0
            for key, color in stitches:
                sp = spec(key)
                if pos + sp.consumes > len(below):
                    raise PatternError(
                        f"row {r + 1}: needs more than the {len(below)} stitches of the row below"
                    )
                base = tuple(below[pos : pos + sp.consumes])
                pos += sp.consumes
                for _ in range(sp.produces):
                    ids.append(_add(g, r, "sc" if key == "inc" else key, color, base))
                if row.short is not None and len(ids) == row.short.after:
                    start = len(ids) - row.short.width
                    covered = ids[start:]
                    back = [_add(g, r, "sc", color, (b,)) for b in reversed(covered)]
                    ids[start:] = [_add(g, r, "sc", color, (b,)) for b in reversed(back)]
                    g.turns[r] = Turn(start, covered, back[::-1])
            if pos != len(below):
                raise PatternError(
                    f"row {r + 1}: works {pos} of the {len(below)} stitches below, leaving {len(below) - pos} unworked"
                )
        g.rows.append(ids)
    return g


def _add(g: StitchGraph, row: int, kind: str, color: str | None, base: tuple[int, ...]) -> int:
    sid = len(g.stitches)
    g.stitches.append(Stitch(sid, row, kind, color, base))
    return sid
