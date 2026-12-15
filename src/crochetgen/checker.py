"""Pattern checks: the arithmetic a careful crocheter does, done for every row.

Errors mean the pattern cannot be worked as written. Warnings mean it can be
worked but the result will probably look wrong (for example increases stacked
in the same place every round, which turns a ball into a hexagon).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .pattern import Pattern, RowKind
from .stitches import spec


class Severity(str, Enum):
    ERROR = "error"
    WARNING = "warning"


@dataclass(frozen=True)
class Issue:
    severity: Severity
    row: int  # 1-based, as a crocheter counts
    message: str

    def __str__(self) -> str:
        return f"{self.severity.value}: row {self.row}: {self.message}"


def check(pattern: Pattern, stacking_rounds: int = 3) -> list[Issue]:
    issues: list[Issue] = []
    if not pattern.rows:
        return [Issue(Severity.ERROR, 1, "pattern has no rows")]

    first = pattern.rows[0]
    if first.kind not in (RowKind.MAGIC_RING, RowKind.CHAIN, RowKind.CHAIN_RING, RowKind.OVAL):
        issues.append(Issue(Severity.ERROR, 1, "must start with a magic ring or a foundation chain"))

    available = 0
    shaping_history: list[list[float] | None] = []
    for i, row in enumerate(pattern.rows):
        n = i + 1
        if i > 0 and row.kind in (RowKind.MAGIC_RING, RowKind.CHAIN, RowKind.CHAIN_RING, RowKind.OVAL):
            issues.append(Issue(Severity.ERROR, n, f"{row.kind.value} can only be the first row"))
        if i > 0 and pattern.in_the_round and row.kind is RowKind.ROW:
            issues.append(Issue(Severity.ERROR, n, "flat row in a pattern worked in the round"))
        if i > 0 and not pattern.in_the_round and row.kind is RowKind.ROUND:
            issues.append(Issue(Severity.ERROR, n, "round in a pattern worked flat"))

        produced = row.produces()
        if row.short is not None:
            try:
                row.turn_index()
            except ValueError as exc:
                issues.append(Issue(Severity.ERROR, n, str(exc)))
        if produced == 0:
            issues.append(Issue(Severity.ERROR, n, "row makes no stitches"))
        if row.kind is RowKind.MAGIC_RING:
            bad = sorted({s for s, _ in row.stitches() if spec(s).consumes != 1 or spec(s).produces != 1})
            if bad:
                issues.append(Issue(Severity.ERROR, n, f"{', '.join(bad)} cannot be worked into a magic ring"))
        if row.kind in (RowKind.ROUND, RowKind.ROW):
            used = row.consumes()
            if used != available:
                verb = "needs" if used > available else "only works"
                issues.append(Issue(
                    Severity.ERROR, n,
                    f"{verb} {used} stitches but the row below has {available}",
                ))
        if row.stated_count is not None and row.stated_count != produced:
            issues.append(Issue(
                Severity.ERROR, n,
                f"stated count ({row.stated_count}) does not match the stitches made ({produced})",
            ))

        shaping_history.append(_shaping_positions(row, available) if row.kind is RowKind.ROUND else None)
        available = produced

    issues.extend(_stacking_warnings(shaping_history, stacking_rounds))
    return issues


def errors(issues: list[Issue]) -> list[Issue]:
    return [i for i in issues if i.severity is Severity.ERROR]


def _shaping_positions(row, below: int) -> list[float] | None:
    """Where around the round (0..1) each inc/dec sits, or None if the round has none."""
    if below <= 0:
        return None
    pos, out, shaped_uses = 0, [], 0
    for key, _ in row.stitches():
        sp = spec(key)
        if sp.consumes != sp.produces:
            out.append((pos + sp.consumes / 2) / below)
            shaped_uses += sp.consumes
        pos += sp.consumes
    # With fewer than 2 plain stitches per gap the positions are forced
    # (e.g. "inc x6", "(sc, dec) x6" when closing a ball), so stacking there is
    # unavoidable and normal; only judge rounds where the designer had a choice.
    if not out or below - shaped_uses < 2 * len(out):
        return None
    return out


def _stacking_warnings(history: list[list[float] | None], k: int) -> list[Issue]:
    """Warn when shaping sits in the same spots for ``k`` shaped rounds in a row."""
    out: list[Issue] = []
    streak = 1
    for i in range(1, len(history)):
        cur, prev = history[i], history[i - 1]
        if cur and prev and _aligned(cur, prev):
            streak += 1
            if streak == k:
                out.append(Issue(
                    Severity.WARNING, i + 1,
                    f"increases/decreases sit in the same place for {k} rounds; "
                    "the piece will develop corners (stagger them)",
                ))
        else:
            streak = 1
    return out


def _aligned(cur: list[float], prev: list[float]) -> bool:
    # Tolerance: a quarter of the spacing between shaping points.
    tol = 0.25 / max(len(cur), len(prev))
    for p in cur:
        d = min(min(abs(p - q), 1 - abs(p - q)) for q in prev)
        if d > tol:
            return False
    return True
