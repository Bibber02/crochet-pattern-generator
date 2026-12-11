"""Pattern intermediate representation.

A pattern is a list of rows. Each row is a sequence of items: a single stitch
operation repeated ``count`` times (``Op``), or a bracketed group repeated
``times`` times (``Repeat``) -- written ``(sc 2, inc) x6`` in a pattern.

This IR is what the writer prints and what the parser reads back. The stitch
graph (``graph.py``) is built from it and is the single source of truth for
checks, charts and simulation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Iterator, Union

from .stitches import Terms, spec


@dataclass(frozen=True)
class Op:
    """``count`` consecutive stitches of one kind, optionally switching yarn colour first."""

    stitch: str
    count: int = 1
    color: str | None = None

    def __post_init__(self) -> None:
        spec(self.stitch)  # validates the key
        if self.count < 1:
            raise ValueError("Op.count must be >= 1")


@dataclass(frozen=True)
class Repeat:
    body: tuple["Item", ...]
    times: int

    def __post_init__(self) -> None:
        if self.times < 1:
            raise ValueError("Repeat.times must be >= 1")
        if not self.body:
            raise ValueError("Repeat.body must not be empty")


Item = Union[Op, Repeat]


class RowKind(str, Enum):
    MAGIC_RING = "magic_ring"  # first round: N stitches into an adjustable ring
    ROUND = "round"  # worked in a continuous spiral, same direction every round
    CHAIN = "chain"  # foundation chain for flat work
    CHAIN_RING = "chain_ring"  # foundation chain joined into a ring: a tube worked in rounds
    ROW = "row"  # flat work: turn at the end, next row goes the other way


@dataclass(frozen=True)
class Row:
    kind: RowKind
    items: tuple[Item, ...] = ()
    stated_count: int | None = None  # the "(18)" at the end of a written row
    chain: int = 0  # only for RowKind.CHAIN / CHAIN_RING: usable chain stitches
    note: str = ""  # shown after the row as a comment, e.g. which yarns to carry

    def stitches(self) -> list[tuple[str, str | None]]:
        """Flat list of (stitch key, colour or None meaning 'keep current yarn')."""
        return list(_expand(self.items))

    def consumes(self) -> int:
        if self.kind in (RowKind.MAGIC_RING, RowKind.CHAIN, RowKind.CHAIN_RING):
            return 0
        return sum(spec(s).consumes for s, _ in self.stitches())

    def produces(self) -> int:
        if self.kind in (RowKind.CHAIN, RowKind.CHAIN_RING):
            return self.chain
        if self.kind is RowKind.MAGIC_RING:
            # every stitch into the ring makes exactly one stitch; inc/dec are meaningless here
            return sum(1 for _ in self.stitches())
        return sum(spec(s).produces for s, _ in self.stitches())


@dataclass
class Pattern:
    rows: list[Row]
    name: str = "Untitled"
    terms: Terms = Terms.US
    # Colour letter -> human description, e.g. {"A": "white", "B": "red"}
    colors: dict[str, str] = field(default_factory=dict)

    @property
    def in_the_round(self) -> bool:
        return bool(self.rows) and self.rows[0].kind in (RowKind.MAGIC_RING, RowKind.CHAIN_RING)

    @property
    def starts_with_chain(self) -> bool:
        return bool(self.rows) and self.rows[0].kind in (RowKind.CHAIN, RowKind.CHAIN_RING)

    def flat(self) -> list[list[tuple[str, str | None]]]:
        """Every row expanded to explicit stitches with explicit colours.

        Colour carries over from stitch to stitch and row to row, as yarn does.
        Two patterns that crochet identically have identical ``flat()`` output,
        which is what round-trip tests compare.
        """
        out: list[list[tuple[str, str | None]]] = []
        current: str | None = None
        for row in self.rows:
            if row.kind in (RowKind.CHAIN, RowKind.CHAIN_RING):
                out.append([("ch", current)] * row.chain)
                continue
            flat_row = []
            for s, c in row.stitches():
                if c is not None:
                    current = c
                flat_row.append((s, current))
            out.append(flat_row)
        return out


def _expand(items: tuple[Item, ...]) -> Iterator[tuple[str, str | None]]:
    for item in items:
        if isinstance(item, Op):
            for i in range(item.count):
                yield item.stitch, item.color if i == 0 else None
        else:
            for _ in range(item.times):
                yield from _expand(item.body)
