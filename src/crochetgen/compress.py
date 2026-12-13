"""Turn a flat list of stitches into the compact form crocheters read.

``sc, inc, sc, inc, sc, inc`` becomes ``(sc, inc) x3``, and ``sc, sc, sc``
becomes ``sc 3``. The search finds the single bracketed repeat (plus plain
stitches before and after it) that gives the shortest written row, which is
the style used in almost all amigurumi patterns:

    sc 2, inc, (sc 5, inc) x5, sc 3
"""

from __future__ import annotations

from functools import lru_cache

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
    return _compress(tuple(tokens))


@lru_cache(maxsize=4096)  # rows that did not change (a chart recoloured by hand) are not searched again
def _compress(tokens: tuple[Token, ...]) -> tuple[Item, ...]:
    n = len(tokens)
    best_items: tuple[Item, ...] = runs(tokens)
    best_cost = len(best_items)
    if n < 4:
        return best_items
    # starts[i]: token i begins a new run; how many runs tokens[:a] and tokens[b:] have
    starts = [1] + [0 if tokens[i][0] == tokens[i - 1][0] and tokens[i][1] is None else 1 for i in range(1, n)]
    before = [0] * (n + 1)  # runs in tokens[:a]
    for i in range(n):
        before[i + 1] = before[i] + starts[i]

    def runs_from(b: int) -> int:  # runs in tokens[b:]: the first one always starts a run
        return 0 if b >= n else 1 + before[n] - before[b + 1]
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
                    n_unit = 1 + before[start + length] - before[start + 1]
                    if n_unit == 1:
                        continue  # a plain run, already handled by runs()
                    cost = before[start] + n_unit + 1 + runs_from(end)
                    if cost < best_cost:
                        best_cost = cost
                        best_items = (runs(tokens[:start]) + (Repeat(runs(tokens[start:start + length]), t),)
                                      + runs(tokens[end:]))
            i = j + 1
    return best_items
