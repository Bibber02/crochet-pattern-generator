"""Turn a flat list of stitches into the compact form crocheters read.

``sc, inc, sc, inc, sc, inc`` becomes ``(sc, inc) x3``, and ``sc, sc, sc``
becomes ``sc 3``. The search finds the single bracketed repeat (plus plain
stitches before and after it) that gives the shortest written row, which is
the style used in almost all amigurumi patterns:

    sc 2, inc, (sc 5, inc) x5, sc 3
"""

from __future__ import annotations

from .pattern import Item, Op, Repeat

Token = tuple[str, "str | None"]  # (stitch key, colour switch or None)


def runs(tokens: list[Token]) -> tuple[Op, ...]:
    """Run-length encode; a colour switch always starts a new run."""
    out: list[Op] = []
    for key, color in tokens:
        if out and out[-1].stitch == key and color is None:
            last = out[-1]
            out[-1] = Op(key, last.count + 1, last.color)
        else:
            out.append(Op(key, 1, color))
    return tuple(out)


def compress(tokens: list[Token]) -> tuple[Item, ...]:
    n = len(tokens)
    best_items: tuple[Item, ...] = runs(tokens)
    best_cost = len(best_items)
    if n < 4:
        return best_items
    for length in range(2, n // 2 + 1):
        # match[i] is True when the token L places later repeats token i
        i = 0
        while i + length < n:
            if tokens[i] != tokens[i + length]:
                i += 1
                continue
            j = i
            while j + length < n and tokens[j] == tokens[j + length]:
                j += 1
            # tokens[i : j + length] has period `length`
            span = j - i + length
            times = span // length
            if times >= 2:
                # Try every phase of the periodic stretch; the best start is not always i.
                for start in range(i, min(i + length, j + length - 2 * length + 1)):
                    t = (j + length - start) // length
                    if t < 2:
                        continue
                    end = start + t * length
                    unit = tokens[start : start + length]
                    unit_runs = runs(unit)
                    if len(unit_runs) == 1:
                        continue  # a plain run, already handled by runs()
                    pre, post = runs(tokens[:start]), runs(tokens[end:])
                    cost = len(pre) + len(unit_runs) + 1 + len(post)
                    if cost < best_cost:
                        best_cost = cost
                        best_items = pre + (Repeat(unit_runs, t),) + post
            i = j + 1
    return best_items
