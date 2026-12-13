"""Recolour the squares of a finished 2D chart by hand, then write the pattern again.

The generator picks a yarn for every stitch from the picture. Some choices are a matter of
taste: an eye one stitch wider, a stray square in the sky, a letter that reads better in
another colour. A ``Painter`` keeps the chart while those are changed:

- ``paint`` sets stitches to a yarn, ``fill`` changes a whole patch of one colour (the
  stitches of that colour that touch, side by side or above and below), ``replace`` swaps a
  yarn everywhere. A stroke made between ``begin`` and ``end`` is one step for ``undo``.
- ``add_color`` adds a yarn the chart did not have (not for filet, which has blocks and
  spaces only).
- ``chart`` gives the recoloured ``Chart``: yarns no longer used are left out and the others
  lettered again from A, smooth edges are placed again for the new outlines, and the places
  where colour runs across a line of the picture are found again.

``make2d.write_2d`` then writes the pattern, the report and the files from it, as for a chart
straight from the picture.
"""

from __future__ import annotations

import string
from collections import deque
from dataclasses import replace

import numpy as np

from .chart2d import Chart, PaletteColor
from .color import rgb8_to_oklab

LETTERS = string.ascii_uppercase


class Painter:
    def __init__(self, chart: Chart):
        self.original = chart
        self.grid = chart.grid.copy()
        self.palette: list[PaletteColor] = list(chart.palette)
        self.filet = [p.letter for p in chart.palette] == ["X", "O"]
        self._undo: list[list[tuple[str, object]]] = []
        self._redo: list[list[tuple[str, object]]] = []
        self._stroke: list[tuple[str, object]] | None = None
        self._removed: list[PaletteColor] = []  # yarns added and then undone, for redo

    # ---------------------------------------------------------------- reading
    @property
    def rows(self) -> int:
        return int(self.grid.shape[0])

    @property
    def cols(self) -> int:
        return int(self.grid.shape[1])

    def rgb(self) -> np.ndarray:
        """(rows, cols, 3) uint8: the yarn colour of every stitch, top row first."""
        return np.array([p.rgb for p in self.palette], np.uint8)[self.grid]

    def changed(self) -> int:
        """How many stitches now have another yarn than the generated chart gave them."""
        before = np.array([p.rgb for p in self.original.palette])[self.original.grid]
        return int((np.array([p.rgb for p in self.palette])[self.grid] != before).any(axis=-1).sum())

    def counts(self) -> list[int]:
        return np.bincount(self.grid.ravel(), minlength=len(self.palette)).tolist()

    def letters(self) -> list[str | None]:
        """The letter each yarn will have in the pattern (None: not used any more)."""
        if self.filet:
            return [p.letter for p in self.palette]
        used, out, k = self.counts(), [], 0
        for n in used:
            out.append(LETTERS[k] if n else None)
            k += bool(n)
        return out

    # ---------------------------------------------------------------- changing
    def begin(self) -> None:
        """Start a stroke: everything until ``end`` is undone in one step."""
        self.end()
        self._stroke = []

    def end(self) -> None:
        if self._stroke:
            self._undo.append(self._stroke)
            self._redo.clear()
        self._stroke = None

    def _record(self, kind: str, data) -> None:
        if self._stroke is not None:
            self._stroke.append((kind, data))
        else:
            self._undo.append([(kind, data)])
            self._redo.clear()

    def _check(self, color: int) -> None:
        if not 0 <= color < len(self.palette):
            raise ValueError(f"there is no yarn number {color}")

    def paint(self, cells, color: int) -> int:
        """Set stitches (``(row, col)``, top row 0) to yarn ``color``. Returns how many changed."""
        self._check(color)
        cells = np.asarray(list(cells), int).reshape(-1, 2)
        if not len(cells):
            return 0
        ok = (cells[:, 0] >= 0) & (cells[:, 0] < self.rows) & (cells[:, 1] >= 0) & (cells[:, 1] < self.cols)
        cells = np.unique(cells[ok], axis=0)
        r, c = cells[:, 0], cells[:, 1]
        old = self.grid[r, c]
        diff = old != color
        if not diff.any():
            return 0
        r, c, old = r[diff], c[diff], old[diff]
        self.grid[r, c] = color
        self._record("cells", (r, c, old, np.full(len(r), color)))
        return int(len(r))

    def area(self, row: int, col: int) -> list[tuple[int, int]]:
        """The stitches of the same colour as this one that touch it (side by side or above and
        below), and those that touch them, and so on."""
        g, want = self.grid, self.grid[row, col]
        seen = np.zeros(g.shape, bool)
        seen[row, col] = True
        todo, out = deque([(row, col)]), []
        while todo:
            r, c = todo.popleft()
            out.append((r, c))
            for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if 0 <= rr < self.rows and 0 <= cc < self.cols and not seen[rr, cc] and g[rr, cc] == want:
                    seen[rr, cc] = True
                    todo.append((rr, cc))
        return out

    def fill(self, row: int, col: int, color: int) -> int:
        """Recolour the whole patch this stitch belongs to."""
        return self.paint(self.area(row, col), color)

    def replace(self, old: int, new: int) -> int:
        """Use yarn ``new`` wherever yarn ``old`` is."""
        self._check(old)
        return self.paint(np.argwhere(self.grid == old), new)

    def add_color(self, rgb, name: str = "") -> int:
        """A new yarn to paint with; returns its number."""
        if self.filet:
            raise ValueError("filet has filled blocks and open spaces only: paint with those")
        if len(self.palette) >= len(LETTERS):
            raise ValueError(f"at most {len(LETTERS)} colours are supported")
        from .color import color_name, to_hex

        rgb = tuple(int(v) for v in rgb)
        used = {p.letter for p in self.palette}
        letter = next(L for L in LETTERS if L not in used)
        self.palette.append(PaletteColor(letter, rgb, name or f"{color_name(rgb)} ({to_hex(rgb)})"))
        self._record("add", None)
        return len(self.palette) - 1

    def undo(self) -> bool:
        self.end()
        if not self._undo:
            return False
        step = self._undo.pop()
        for kind, data in reversed(step):
            if kind == "cells":
                r, c, old, _ = data
                self.grid[r, c] = old
            elif kind == "add":
                self._removed.append(self.palette.pop())
        self._redo.append(step)
        return True

    def redo(self) -> bool:
        self.end()
        if not self._redo:
            return False
        step = self._redo.pop()
        for kind, data in step:
            if kind == "cells":
                r, c, _, new = data
                self.grid[r, c] = new
            elif kind == "add":
                self.palette.append(self._removed.pop())
        self._undo.append(step)
        return True

    @property
    def can_undo(self) -> bool:
        return bool(self._undo or self._stroke)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    # ---------------------------------------------------------------- the result
    def chart(self) -> Chart:
        """The recoloured chart, ready for ``make2d.write_2d``."""
        base = self.original
        grid, palette = self.grid.copy(), list(self.palette)
        if not self.filet:  # leave out unused yarns, letter the rest again from A
            letters = self.letters()
            keep = [i for i, L in enumerate(letters) if L is not None]
            remap = -np.ones(len(palette), int)
            remap[keep] = np.arange(len(keep))
            grid = remap[grid]
            palette = [replace(palette[i], letter=letters[i]) for i in keep]
            old_ink = next((i for i, p in enumerate(self.palette) if p.letter == base.ink_letter), None)
            ink_letter = letters[old_ink] if old_ink is not None else None
        else:
            ink_letter = None
        out = replace(base, grid=grid, palette=palette, ink_letter=ink_letter)
        if base.lines is not None and not self.filet:
            from . import drawing2d

            lines = base.lines
            ink = next((i for i, p in enumerate(palette) if p.letter == ink_letter), -1)
            saved = lines.ink
            try:
                lines.ink = ink  # -1: the line colour is gone, every line is crossed by colour
                out.leaks = drawing2d.leaks(grid, lines)
            finally:
                lines.ink = saved
        if base.edge_offsets is not None and base.edge_target is not None:
            from .edges2d import edge_offsets, sub_row_error

            lab = np.array([rgb8_to_oklab(np.array(p.rgb)) for p in palette])
            out.edge_offsets = edge_offsets(grid, lab, base.edge_target)
            out.edge_error = (sub_row_error(grid, lab, base.edge_target),
                              sub_row_error(grid, lab, base.edge_target, out.edge_offsets))
        return out
