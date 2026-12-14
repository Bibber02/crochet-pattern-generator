"""Write patterns as text crocheters read, and parse that text back.

Format (US terms shown; UK swaps stitch names, e.g. sc -> dc):

    Pattern: Ball
    Terms: US
    Colors: A = white, B = red

    R1: sc 6 in magic ring (6)
    R2: inc x6 (12)
    R3: (sc, inc) x6 (18)
    R4-6: sc 18 (18)

An oval start (round 1 worked along both sides of a foundation chain):

    R1: ch 9, sc in 2nd ch from hook, sc 6, 3 sc in last ch, along the other side: sc 6, 2 sc in last ch (18)

Flat work:

    Foundation: ch 10 (plus 1 ch to turn)
    Row 1: sc 10, ch 1, turn (10)
    Row 2: [A] sc 4, [B] sc 2, [A] sc 4, ch 1, turn (10)

``[A]`` means "switch to yarn A here". The number in brackets at the end of a row
is the stitch count after that row. Writing then parsing gives back a pattern
that crochets identically; the tests check this for random patterns.
"""

from __future__ import annotations

import re

from .compress import compress
from .pattern import Item, Op, Pattern, Repeat, Row, RowKind, ShortRows, oval_start
from .stitches import Terms, aliases, spec

_TURN_CHAIN = {"sc": 1, "slst": 1, "inc": 1, "dec": 1, "hdc": 2, "dc": 3}


class ParseError(ValueError):
    pass


# ---------------------------------------------------------------- writing

def write(pattern: Pattern, *, explain_turns: bool = True) -> str:
    t = pattern.terms
    lines = [f"Pattern: {pattern.name}", f"Terms: {t.value}"]
    if pattern.colors:
        lines.append("Colors: " + ", ".join(f"{k} = {v}" for k, v in pattern.colors.items()))
    lines.append("")
    rows = pattern.rows
    if explain_turns and any(row.short for row in rows):
        lines += ["# Short rows add height on one side. Turn without chaining. Start each pass in the stitch just made.",
                  "# After the forward pass, resume at the next unused base. If the round is complete, start the next one.",
                  "# Use only the live tops around the edge for the round total and for sewing.",
                  "# If the pair covers the round marker, move it to the first stitch of the forward pass.", ""]
    label = "R" if pattern.in_the_round else "Row "
    i = 0
    while i < len(rows):
        row = rows[i]
        if row.kind is RowKind.CHAIN:
            turn = _turning_chain(rows[i + 1]) if i + 1 < len(rows) else 1
            lines.append(f"Foundation: ch {row.chain} (plus {turn} ch to turn)")
            i += 1
            continue
        if row.kind is RowKind.CHAIN_RING:
            lines.append(f"Foundation: ch {row.chain}, join with sl st into a ring (do not twist)")
            i += 1
            continue
        j = i
        while j + 1 < len(rows) and rows[j + 1] == row and row.kind not in (RowKind.MAGIC_RING, RowKind.OVAL):
            if row.kind is RowKind.ROW and j + 2 < len(rows) and _turning_chain(rows[j + 2]) != _turning_chain(row):
                break  # the last row of a range must turn the same way as the others
            j += 1
        body = _oval_text(row, t) if row.kind is RowKind.OVAL else _items(row.items, t)
        if row.short:
            cut = row.turn_index()
            tokens = row.stitches()
            sc, width = spec("sc").name(t), row.short.width
            body = _items(compress(tokens[:cut]), t)
            body += f", turn, {sc} {width} back, turn, {sc} {width} forward"
            if cut < len(tokens):
                body += ", " + _items(compress(tokens[cut:]), t)
        if row.kind is RowKind.MAGIC_RING:
            body += " in magic ring"
        if row.kind is RowKind.ROW:
            nxt = rows[j + 1] if j + 1 < len(rows) else None
            body += f", ch {_turning_chain(nxt) if nxt else 1}, turn"
        n = _row_number(pattern, i)
        span = f"{n}" if j == i else f"{n}-{_row_number(pattern, j)}"
        count = f" ({row.stated_count})" if row.stated_count is not None else ""
        note = f"  # {row.note}" if row.note else ""
        lines.append(f"{label}{span}: {body}{count}{note}")
        i = j + 1
    return "\n".join(lines) + "\n"


def _oval_text(row: Row, t: Terms) -> str:
    """Round 1 of an oval start, the way crocheters write it."""
    if row != oval_start(row.chain, row.items[0].color if row.items and isinstance(row.items[0], Op) else None):
        raise ValueError("an oval start is written only in its usual form (see pattern.oval_start)")
    sc, n = spec("sc").name(t), row.chain
    first = row.items[0]
    color = f"[{first.color}] " if isinstance(first, Op) and first.color else ""
    side = f", {sc} {n - 2}" if n > 3 else f", {sc}" if n == 3 else ""
    other = f"{sc} {n - 2}, " if n > 3 else f"{sc}, " if n == 3 else ""
    return (f"{color}ch {n + 1}, {sc} in 2nd ch from hook{side}, 3 {sc} in last ch, "
            f"along the other side: {other}2 {sc} in last ch")


def _row_number(pattern: Pattern, index: int) -> int:
    # The foundation chain is not counted as a row.
    return index if pattern.starts_with_chain else index + 1


def _turning_chain(row: Row) -> int:
    keys = [s for s, _ in row.stitches()]
    return _TURN_CHAIN.get(keys[0], 1) if keys else 1


def _items(items: tuple[Item, ...], t: Terms) -> str:
    return ", ".join(_item(it, t) for it in items)


def _item(item: Item, t: Terms) -> str:
    if isinstance(item, Repeat):
        return f"({_items(item.body, t)}) x{item.times}"
    name = spec(item.stitch).name(t)
    color = f"[{item.color}] " if item.color else ""
    if item.count == 1:
        return f"{color}{name}"
    if item.stitch in ("inc", "dec"):
        return f"{color}{name} x{item.count}"
    return f"{color}{name} {item.count}"


# ---------------------------------------------------------------- parsing

_ROW_RE = re.compile(r"^(?:R|Row\s*|Round\s*|Rnd\s*)(\d+)(?:\s*-\s*(\d+))?\s*:\s*(.*?)\s*(?:\((\d+)\))?\s*$", re.I)
_FOUND_RE = re.compile(r"^Foundation\s*:\s*ch\s*(\d+)(.*)$", re.I)
_TURN_RE = re.compile(r",?\s*(?:ch\s*\d+\s*,\s*)?turn\s*$", re.I)
_SHORT_RE = re.compile(r",\s*turn\s*,\s*(sc|dc)\s+(\d+)\s+back\s*,\s*turn\s*,\s*"
                       r"\1\s+(\d+)\s+forward(?=\s*,|\s*$)", re.I)
_OVAL_RE = re.compile(r"^(?:\[(?P<color>[A-Za-z0-9]+)\]\s*)?ch\s*(?P<ch>\d+)\s*,\s*(?P<sc>[a-z]+)\s+in\s+2nd\s+ch\s+from\s+hook"
                      r".*\balong\s+the\s+other\s+side\b.*$", re.I)
_RING_RE = re.compile(r"\s+in\s+(?:the\s+)?(?:magic\s+ring|mr)\s*$", re.I)
_REPEAT_RE = re.compile(r"^\((.*)\)\s*x\s*(\d+)$", re.S)
_COLOR_RE = re.compile(r"^\[([A-Za-z0-9]+)\]\s*(.*)$", re.S)
_OP_RE = re.compile(r"^(?P<name>[a-z][a-z0-9 ]*?)\s*(?:x\s*(?P<x>\d+)|(?P<n>\d+))?$", re.I)
_OP_PREFIX_RE = re.compile(r"^(?P<n>\d+)\s+(?P<name>[a-z][a-z0-9 ]*)$", re.I)


def parse(text: str) -> Pattern:
    name, terms, colors = "Untitled", Terms.US, {}
    rows: list[Row] = []
    in_round: bool | None = None
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        low = line.lower()
        try:
            if low.startswith("pattern:"):
                name = line.split(":", 1)[1].strip()
            elif low.startswith("terms:"):
                terms = Terms(line.split(":", 1)[1].strip().upper())
            elif low.startswith("colors:") or low.startswith("colours:"):
                for part in line.split(":", 1)[1].split(","):
                    k, _, v = part.partition("=")
                    colors[k.strip()] = v.strip()
            elif m := _FOUND_RE.match(line):
                ring = "ring" in m.group(2).lower()
                rows.append(Row(RowKind.CHAIN_RING if ring else RowKind.CHAIN, (), None, chain=int(m.group(1))))
                in_round = ring
            elif m := _ROW_RE.match(line):
                first, last = int(m.group(1)), int(m.group(2) or m.group(1))
                body, count = m.group(3), m.group(4)
                is_round = low.startswith("r") and not low.startswith("row")
                stated = int(count) if count else None
                if first == 1 and not rows and (oval := _OVAL_RE.match(body)):
                    if aliases(terms).get(oval["sc"].lower()) != "sc":
                        raise ParseError("an oval start is worked in single crochet")
                    row = oval_start(int(oval["ch"]) - 1, oval["color"])
                    if stated is not None and stated != row.produces():
                        raise ParseError(f"an oval start round a chain of {oval['ch']} makes {row.produces()} stitches, "
                                         f"not {stated}")
                    if last != first:
                        raise ParseError("an oval start is one round")
                    rows.append(row)
                    in_round = True
                    continue
                if _RING_RE.search(body):
                    kind = RowKind.MAGIC_RING
                    body = _RING_RE.sub("", body)
                    in_round = True
                elif is_round:
                    kind = RowKind.ROUND
                else:
                    kind = RowKind.ROW
                    body = _TURN_RE.sub("", body)
                if in_round is None:
                    in_round = kind is not RowKind.ROW
                chained = bool(rows) and rows[0].kind in (RowKind.CHAIN, RowKind.CHAIN_RING)
                expected = len(rows) + (0 if chained else 1)
                if first != expected:
                    raise ParseError(f"expected row {expected}, found {first}")
                short = None
                if turn := _SHORT_RE.search(body):
                    if kind is not RowKind.ROUND or turn[1].lower() != spec("sc").name(terms):
                        raise ParseError("short rows use plain stitches in a round")
                    if int(turn[2]) != int(turn[3]):
                        raise ParseError("the forward pass must cover the entire return row")
                    prefix = body[:turn.start()]
                    short = ShortRows(Row(kind, _parse_items(prefix, terms)).produces(), int(turn[2]))
                    body = prefix + body[turn.end():]
                row = Row(kind, _parse_items(body, terms), stated, short=short)
                rows.extend([row] * (last - first + 1))
            else:
                raise ParseError("unrecognised line")
        except (ParseError, ValueError) as exc:
            raise ParseError(f"line {lineno}: {exc}: {raw!r}") from None
    return Pattern(rows, name=name, terms=terms, colors=colors)


def _split_top(s: str) -> list[str]:
    parts, depth, cur = [], 0, []
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise ParseError("unbalanced brackets")
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if depth:
        raise ParseError("unbalanced brackets")
    parts.append("".join(cur).strip())
    return [p for p in parts if p]


def _parse_items(body: str, terms: Terms) -> tuple[Item, ...]:
    return tuple(_parse_item(p, terms) for p in _split_top(body))


def _parse_item(s: str, terms: Terms) -> Item:
    if m := _REPEAT_RE.match(s):
        return Repeat(_parse_items(m.group(1), terms), int(m.group(2)))
    color = None
    if m := _COLOR_RE.match(s):
        color, s = m.group(1), m.group(2).strip()
    m = _OP_RE.match(s) or _OP_PREFIX_RE.match(s)
    if not m:
        raise ParseError(f"cannot read stitch {s!r}")
    raw_name = " ".join(m.group("name").lower().split())
    key = aliases(terms).get(raw_name)
    if key is None:
        raise ParseError(f"unknown stitch {raw_name!r} for {terms.value} terms")
    n = m.groupdict().get("x") or m.groupdict().get("n") or "1"
    return Op(key, int(n), color)
