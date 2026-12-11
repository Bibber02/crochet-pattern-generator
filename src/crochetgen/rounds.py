"""Plan the stitches of a round from its stitch count and the count below.

Going from 18 to 24 stitches needs 6 increases spread evenly: ``(sc 2, inc) x6``.
If every round put its increases in the same spots, the piece would grow
corners, so each round is rotated by a different ``phase`` (staggering).
"""

from __future__ import annotations

import math

from .compress import compress
from .pattern import Op, Pattern, Row, RowKind
from .stitches import Terms

GOLDEN = (math.sqrt(5) - 1) / 2  # ~0.618; successive multiples spread evenly around a circle


def plan_round(below: int, count: int, phase: float = 0.0, filler: str = "sc") -> list[str]:
    """Flat list of stitch keys that turns ``below`` stitches into ``count``.

    ``phase`` in [0, 1) rotates where the shaping falls, as a fraction of the
    spacing between increases/decreases.
    """
    if below < 1 or count < 1:
        raise ValueError("stitch counts must be positive")
    if count == below:
        return [filler] * below
    if count > below:
        k, shape, uses = count - below, "inc", 1
        if k > below:
            raise ValueError(f"cannot grow {below} to {count}: at most doubling per round ({2 * below})")
    else:
        k, shape, uses = below - count, "dec", 2
        if 2 * k > below:
            raise ValueError(f"cannot shrink {below} to {count}: at most halving per round ({math.ceil(below / 2)})")
    plain = below - k * uses  # filler stitches to spread between the k shaping stitches
    # Bresenham-style split of `plain` into k nearly equal gaps.
    gaps = [(plain * (i + 1)) // k - (plain * i) // k for i in range(k)]
    seq: list[str] = []
    for g in gaps:
        seq.extend([filler] * g)
        seq.append(shape)
    shift = round((phase % 1.0) * (len(seq) / k)) % len(seq)
    # Rotate left by `shift`: shaping moves earlier, keeping the even spacing.
    return seq[shift:] + seq[:shift]


def pattern_from_counts(counts: list[int], name: str = "Untitled", terms: Terms = Terms.US,
                        stagger: bool = True) -> Pattern:
    """Build a worked-in-the-round pattern from stitch counts per round, e.g. ``[6, 12, 18, 18, 12, 6]``."""
    if not counts:
        raise ValueError("need at least one round")
    rows = [Row(RowKind.MAGIC_RING, (Op("sc", counts[0]),), counts[0])]
    for r in range(1, len(counts)):
        phase = (r * GOLDEN) % 1.0 if stagger else 0.0
        keys = plan_round(counts[r - 1], counts[r], phase)
        rows.append(Row(RowKind.ROUND, compress([(k, None) for k in keys]), counts[r]))
    return Pattern(rows, name=name, terms=terms)
