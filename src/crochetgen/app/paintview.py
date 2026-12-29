"""Recolour the chart of a flat pattern by hand: paint squares, fill patches, add a yarn.

``ChartCanvas`` draws the chart one square per stitch (the picture can show through) and turns
mouse strokes into changes of a ``recolor2d.Painter``. ``PaintPanel`` adds the tools, the
yarns and undo, and says when the pattern has changed so the window can show it again.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPoint, QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QLabel,
                               QPushButton, QScrollArea, QSizePolicy, QSlider, QSpinBox, QWidget)

from ..recolor2d import Painter
from .theme import CANVAS, MUTED, button
from .widgets import bar, stack
from .yarncolors import YarnSwatch, ask_yarn

TOOLS = {"paint": "Paint", "fill": "Fill", "pick": "Pick"}
MARGIN_L, MARGIN_T = 34, 18  # room for the row and stitch numbers


def _qimage(rgb: np.ndarray) -> QImage:
    rgb = np.ascontiguousarray(rgb, np.uint8)
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


class ChartCanvas(QWidget):
    """The chart, square by square. Left button: use the tool; right button: pick the colour
    under the mouse; Ctrl + wheel: zoom."""

    stroke_done = Signal()  # a change was finished (mouse released)
    zoom_requested = Signal(float, QPoint)
    picked = Signal(int)  # a yarn was picked from the chart
    hovered = Signal(str)  # what is under the mouse, in words

    def __init__(self, parent=None):
        super().__init__(parent)
        self.painter: Painter | None = None
        self.cell = 12.0  # width of a square on screen, px
        self.fitting = True
        self.aspect = 1.0  # height / width of a stitch
        self.tool = "paint"
        self.color = 0
        self.brush = 1
        self.picture: QImage | None = None
        self.show_picture = False
        self.picture_opacity = 0.45
        self._last: tuple[int, int] | None = None
        self._busy = False
        self._pos = None
        self._modified = False
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)  # clicking keeps the focus here, so nothing scrolls away
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    # ---------------------------------------------------------------- setup
    def set_painter(self, painter: Painter, aspect: float, picture: QImage | None = None) -> None:
        self.painter, self.aspect, self.picture = painter, aspect, picture
        self._busy = False
        self._pos = self._last = None
        self.fit(QSize(900, 600))

    def fit(self, room: QSize) -> None:
        if self.painter is None:
            return
        p = self.painter
        w = (room.width() - MARGIN_L - 10) / p.cols
        h = (room.height() - MARGIN_T - 10) / (p.rows * self.aspect)
        self.set_cell(min(w, h, 48.0))
        self.fitting = True

    def set_cell(self, cell: float) -> None:
        self.fitting = False
        self.cell = float(np.clip(cell, 0.1, 80.0))
        self.updateGeometry()
        self.resize(self.sizeHint())
        self.update()

    def sizeHint(self) -> QSize:
        if self.painter is None:
            return QSize(400, 300)
        return QSize(int(MARGIN_L + self.painter.cols * self.cell) + 2,
                     int(MARGIN_T + self.painter.rows * self.cell * self.aspect) + 2)

    # ---------------------------------------------------------------- where is what
    def cell_at(self, pos) -> tuple[int, int] | None:
        if self.painter is None:
            return None
        c = int((pos.x() - MARGIN_L) // self.cell)
        r = int((pos.y() - MARGIN_T) // (self.cell * self.aspect))
        if 0 <= r < self.painter.rows and 0 <= c < self.painter.cols:
            return r, c
        return None

    def _brush_cells(self, r: int, c: int) -> list[tuple[int, int]]:
        k = self.brush
        lo = -(k // 2)
        return [(r + i, c + j) for i in range(lo, lo + k) for j in range(lo, lo + k)]

    def _line(self, a, b) -> list[tuple[int, int]]:
        """The squares between two mouse positions, so a quick stroke leaves no gaps."""
        n = max(abs(b[0] - a[0]), abs(b[1] - a[1]), 1)
        return sorted({(round(a[0] + (b[0] - a[0]) * t / n), round(a[1] + (b[1] - a[1]) * t / n))
                       for t in range(n + 1)})

    # ---------------------------------------------------------------- mouse
    def mousePressEvent(self, ev):
        rc = self.cell_at(ev.position())
        if rc is None or self.painter is None:
            return
        if ev.button() == Qt.MouseButton.RightButton or self.tool == "pick":
            self.picked.emit(int(self.painter.grid[rc]))
            return
        if ev.button() != Qt.MouseButton.LeftButton:
            return
        self._pos = rc
        self.painter.begin()
        self._busy = True
        if self.tool == "fill":
            self._modified = bool(self.painter.fill(*rc, self.color))
        else:
            self._modified = bool(self.painter.paint(self._brush_cells(*rc), self.color))
        self._last = rc
        self.update()

    def mouseMoveEvent(self, ev):
        rc = self.cell_at(ev.position())
        if rc != self._pos:
            self._pos = rc
            self.hovered.emit(self.describe(*rc) if rc else "")
            self.update()
        if not self._busy or self.tool != "paint" or rc is None or rc == self._last:
            return
        cells = [x for a in self._line(self._last, rc) for x in self._brush_cells(*a)]
        if self.painter.paint(cells, self.color):
            self._modified = True
            self.update()
        self._last = rc

    def mouseReleaseEvent(self, ev):
        if not self._busy or ev.button() != Qt.MouseButton.LeftButton:
            return
        self._busy = False
        self._last = None
        self.painter.end()
        if self._modified:
            self.stroke_done.emit()

    def leaveEvent(self, ev):
        self._pos = None
        self.hovered.emit("")
        self.update()

    def wheelEvent(self, ev):
        if ev.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.zoom_requested.emit(1.15 if ev.angleDelta().y() > 0 else 1 / 1.15, ev.position().toPoint())
            ev.accept()
        else:
            ev.ignore()

    def describe(self, r: int, c: int) -> str:
        p = self.painter
        yarn = p.palette[int(p.grid[r, c])]
        return f"Row {p.rows - r}   ·   Column {c + 1}   ·   {yarn.name}"

    # ---------------------------------------------------------------- drawing
    def paintEvent(self, ev):
        q = QPainter(self)
        q.fillRect(self.rect(), QColor(CANVAS))
        p = self.painter
        if p is None:
            q.end()
            return
        cw, ch = self.cell, self.cell * self.aspect
        area = QRect(MARGIN_L, MARGIN_T, int(round(p.cols * cw)), int(round(p.rows * ch)))
        img = _qimage(p.rgb())
        q.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        q.drawImage(area, img)
        if self.show_picture and self.picture is not None:
            q.setOpacity(self.picture_opacity)
            q.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            q.drawImage(area, self.picture)
            q.setOpacity(1.0)
        if min(cw, ch) >= 5:  # grid lines, darker every 10 stitches
            thin, thick = QPen(QColor(0, 0, 0, 40)), QPen(QColor(0, 0, 0, 110))
            for c in range(p.cols + 1):
                q.setPen(thick if c % 10 == 0 else thin)
                x = int(round(MARGIN_L + c * cw))
                q.drawLine(x, area.top(), x, area.bottom())
            for r in range(p.rows + 1):
                q.setPen(thick if (p.rows - r) % 10 == 0 else thin)
                y = int(round(MARGIN_T + r * ch))
                q.drawLine(area.left(), y, area.right(), y)
        if self._pos is not None and self.tool == "paint":
            r, c = self._pos
            k = self.brush
            x = round(MARGIN_L + (c - k // 2) * cw)
            y = round(MARGIN_T + (r - k // 2) * ch)
            box = QRect(x, y, round(cw * k), round(ch * k)).intersected(area)
            for ink, width in (("#15171b", 3), ("#fff7e8", 1)):
                q.setPen(QPen(QColor(ink), width))
                q.drawRect(box)
        q.setPen(QColor(MUTED))
        f = q.font()
        f.setPointSize(7)
        q.setFont(f)
        step = max(5, int(np.ceil(16 / (5 * ch))) * 5)
        for n in range(step, p.rows + 1, step):  # row numbers from the bottom, as in the chart
            y = MARGIN_T + (p.rows - n) * ch
            q.drawText(QRect(0, int(y), MARGIN_L - 4, int(max(ch, 10))), Qt.AlignmentFlag.AlignRight, str(n))
        step = max(5, int(np.ceil(34 / (5 * cw))) * 5)
        for n in range(step, p.cols + 1, step):
            x = MARGIN_L + (n - 1) * cw
            q.drawText(QRect(int(x - 10), 0, int(cw + 20), MARGIN_T - 2),
                       Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom, str(n))
        q.end()


class PaintPanel(QWidget):
    """One editable chart, kept alive while the 3D workspace is in use."""

    changed = Signal()
    settings_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.painter: Painter | None = None
        self.canvas = ChartCanvas()
        self.changed_count = 0
        self.yarn_buttons: list[QPushButton] = []
        layout = stack(self)

        tools, row = bar("tools", 10)
        self.tool_group = QButtonGroup(self)
        self.tool_buttons = {}
        for key, title in TOOLS.items():
            b = QPushButton(title)
            b.setCheckable(True)
            b.setObjectName("type")
            b.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            b.clicked.connect(lambda _=False, key=key: self.set_tool(key))
            self.tool_group.addButton(b)
            self.tool_buttons[key] = b
            row.addWidget(b)
        self.tool_buttons["paint"].setToolTip("Click or drag to recolour stitches")
        self.tool_buttons["fill"].setToolTip("Fill a connected patch of one colour")
        self.tool_buttons["pick"].setToolTip("Sample a colour from the chart · Right-click")
        self.brush = QSpinBox()
        self.brush.setRange(1, 9)
        self.brush.setMinimumHeight(28)
        self.brush.setAccessibleName("Brush width in stitches")
        self.brush.valueChanged.connect(lambda n: setattr(self.canvas, "brush", n))
        row.addWidget(QLabel("Brush"))
        row.addWidget(self.brush)
        row.addStretch()
        self.undo_btn = button("", "undo", "Undo (Ctrl+Z)")
        self.redo_btn = button("", "redo", "Redo (Ctrl+Y)")
        self.undo_btn.clicked.connect(self.undo)
        self.redo_btn.clicked.connect(self.redo)
        row.addWidget(self.undo_btn)
        row.addWidget(self.redo_btn)
        layout.addWidget(tools)

        palette, row = bar("", 10)
        row.setSpacing(12)
        now = QWidget()
        now.setFixedWidth(136)
        about = stack(now, 2)
        self.yarn_name, self.yarn_use = QLabel(), QLabel()
        self.yarn_name.setObjectName("yarnName")
        self.yarn_use.setObjectName("hint")
        about.addStretch()
        for label in (self.yarn_name, self.yarn_use):
            label.setTextFormat(Qt.TextFormat.PlainText)
            about.addWidget(label)
        about.addStretch()
        row.addWidget(now)
        self.yarns = QScrollArea()
        self.yarns.setWidgetResizable(True)
        self.yarns.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.yarns.setFixedHeight(68)  # the swatches, and a scroll bar when there are many
        holder, self.yarn_bar = bar()
        self.yarn_bar.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.yarns.setWidget(holder)
        # also once a yarn that was just added has its place
        self.yarns.horizontalScrollBar().rangeChanged.connect(
            self._reveal_yarn, Qt.ConnectionType.QueuedConnection)
        row.addWidget(self.yarns, 1)
        self.add_btn = button("Add colour…", "plus", "Add a yarn for painting")
        self.add_btn.clicked.connect(lambda: self.add_color())
        row.addWidget(self.add_btn)
        layout.addWidget(palette)

        self.scroll = QScrollArea()
        self.scroll.viewport().setObjectName("paintboard")
        self.scroll.setWidget(self.canvas)
        self.scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.scroll, 1)
        status, row = bar("", 10)
        self.where = QLabel()
        self.where.setObjectName("hint")
        self.where.setTextFormat(Qt.TextFormat.PlainText)
        self.where.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.info = QLabel()
        self.info.setObjectName("hint")
        row.addWidget(self.where, 1)
        row.addWidget(self.info)
        layout.addWidget(status)

        footer, row = bar("tools", 10)
        self.show_picture = QCheckBox("Overlay original")
        self.show_picture.setToolTip("Show the original image over the stitches (O)")
        self.show_picture.toggled.connect(self._toggle_picture)
        self.picture_strength = QSlider(Qt.Orientation.Horizontal)
        self.picture_strength.setObjectName("overlay")
        self.picture_strength.setRange(0, 100)
        self.picture_strength.setValue(45)
        self.picture_strength.setEnabled(False)
        self.picture_strength.setMaximumWidth(172)
        self.picture_strength.setAccessibleName("Original image opacity")
        self.picture_strength.valueChanged.connect(self._picture_strength)
        self.strength_label = QLabel("45%")
        self.strength_label.setMinimumWidth(40)
        row.addWidget(self.show_picture)
        row.addWidget(self.picture_strength, 1)
        row.addWidget(self.strength_label)
        row.addStretch()
        for title, symbol, tip, action in (
            ("", "minus", "Zoom out", lambda: self._zoom(1 / 1.25)),
            ("", "plus", "Zoom in · Ctrl+scroll", lambda: self._zoom(1.25)),
            ("Fit", "fit", "Show the whole chart", self._fit),
        ):
            b = button(title, symbol, tip)
            b.setFlat(True)
            b.clicked.connect(action)
            row.addWidget(b)
        layout.addWidget(footer)

        self.canvas.stroke_done.connect(self._after_change)
        self.canvas.zoom_requested.connect(self._zoom)
        self.canvas.picked.connect(self.choose)
        self.canvas.hovered.connect(self._hovered)
        QShortcut(QKeySequence.StandardKey.Undo, self, self.undo)
        QShortcut(QKeySequence.StandardKey.Redo, self, self.redo)
        QShortcut(QKeySequence("O"), self, self.show_picture.toggle)

    def _hovered(self, text):
        self.where.setText(text or "Drag to paint   ·   Right-click to pick")

    def show_chart(self, chart, picture: np.ndarray, square: bool = False):
        from ..render import cell_size

        self.painter = Painter(chart)
        cw, ch = cell_size(chart, 20, square)
        # Use the same rotated, alpha-composited image as the generator. A later
        # file selection must never replace the reference for an existing chart.
        self.canvas.set_painter(self.painter, ch / cw, _qimage(picture))
        self.set_tool("paint")
        self.choose(0)
        self._refresh()
        self._hovered("")
        if self.isVisible():
            self._fit()

    def _zoom(self, factor, point=None):
        # Keep the stitch under the cursor (or the centre for the +/- buttons) in place.
        viewport = self.scroll.viewport()
        if point is None:
            point = self.canvas.mapFrom(viewport, viewport.rect().center())
        before = self.canvas.mapTo(viewport, point)
        old = self.canvas.cell
        self.canvas.set_cell(old * factor)
        origin = QPoint(MARGIN_L, MARGIN_T)
        target = origin + (point - origin) * (self.canvas.cell / old)
        delta = self.canvas.mapTo(viewport, target) - before
        for scrollbar, shift in ((self.scroll.horizontalScrollBar(), delta.x()),
                           (self.scroll.verticalScrollBar(), delta.y())):
            scrollbar.setValue(scrollbar.value() + shift)

    def _fit(self):
        self.canvas.fit(self.scroll.maximumViewportSize())

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        if self.canvas.fitting:
            self._fit()

    def showEvent(self, ev):
        super().showEvent(ev)
        if self.canvas.fitting:
            self._fit()

    def _toggle_picture(self, on):
        self.canvas.show_picture = on
        self.picture_strength.setEnabled(on)
        self.canvas.update()
        self.settings_changed.emit()

    def _picture_strength(self, value):
        self.canvas.picture_opacity = value / 100
        self.strength_label.setText(f"{value}%")
        self.canvas.update()
        self.settings_changed.emit()

    def _rebuild_yarns(self):
        p = self.painter
        while len(self.yarn_buttons) > len(p.palette):
            b = self.yarn_buttons.pop()
            self.yarn_bar.removeWidget(b)
            b.hide()
            b.deleteLater()
        while len(self.yarn_buttons) < len(p.palette):
            i = len(self.yarn_buttons)
            b = YarnSwatch()
            b.clicked.connect(lambda _=False, k=i: self.choose(k))
            self.yarn_buttons.append(b)
            self.yarn_bar.addWidget(b)
        for i, (b, yarn, letter, count) in enumerate(zip(self.yarn_buttons, p.palette, p.letters(), p.counts())):
            b.set_yarn(yarn.rgb, letter or "–", count / p.grid.size)
            b.setChecked(i == self.canvas.color)
            b.setAccessibleName(f"{letter or 'Unused'} · {yarn.name}")
            b.setToolTip(f"{yarn.name}  {yarn.hex}  ·  {count} squares" if count else
                         f"{yarn.name}  ·  Unused yarns are left out of the pattern")
        self._describe_yarn()
        self.add_btn.setEnabled(not p.filet)
        self.add_btn.setToolTip("Filet has only filled blocks and open spaces" if p.filet else
                                "Add a yarn for painting")

    def _describe_yarn(self):
        """Name the yarn that is being painted with, and how much of the chart it covers."""
        if self.painter is None or self.canvas.color >= len(self.painter.palette):
            return
        yarn, count = self.painter.palette[self.canvas.color], self.painter.counts()[self.canvas.color]
        name = yarn.name.removesuffix(f"({yarn.hex})").strip() or yarn.name
        name = name[:1].upper() + name[1:]
        self.yarn_name.setText(self.yarn_name.fontMetrics().elidedText(name, Qt.TextElideMode.ElideRight, 132))
        self.yarn_name.setToolTip(yarn.name)
        share = 100 * count / self.painter.grid.size
        self.yarn_use.setText("Not used yet" if not count else
                              f"{count:,} squares · {'<1' if share < 1 else round(share)}%")

    def choose(self, k):
        self.canvas.color = k
        self._describe_yarn()
        for i, b in enumerate(self.yarn_buttons):
            b.setChecked(i == k)
        self._reveal_yarn()
        if self.canvas.tool == "pick":
            self.set_tool("paint")

    def _reveal_yarn(self, *_):
        if self.canvas.color < len(self.yarn_buttons):
            self.yarns.ensureWidgetVisible(self.yarn_buttons[self.canvas.color], 4, 0)

    def set_tool(self, key):
        self.canvas.tool = key
        self.tool_buttons[key].setChecked(True)
        self.brush.setEnabled(key == "paint")
        self.canvas.update()

    def add_color(self, rgb=None, name: str | None = None) -> int | None:
        if rgb is None:
            current = self.painter.palette[self.canvas.color].rgb
            chosen = ask_yarn(self, "New yarn to paint with", current)
            if chosen is None:
                return None
            name, rgb = chosen
        try:
            k = self.painter.add_color(rgb, name or "")
        except ValueError as exc:
            self.info.setText(str(exc))
            return None
        self._refresh()
        self.choose(k)
        return k

    # ---------------------------------------------------------------- changes
    def undo(self) -> None:
        if self.painter is not None and self.painter.undo():
            self.canvas.color = min(self.canvas.color, len(self.painter.palette) - 1)
            self._after_change()

    def redo(self) -> None:
        if self.painter is not None and self.painter.redo():
            self._after_change()

    def _after_change(self) -> None:
        h, v = self.scroll.horizontalScrollBar(), self.scroll.verticalScrollBar()
        pos = (h.value(), v.value())
        self._refresh()
        self.canvas.update()
        self.changed.emit()
        h.setValue(pos[0])  # the chart stays where it was, whatever else changed around it
        v.setValue(pos[1])

    def _refresh(self) -> None:
        p = self.painter
        self._rebuild_yarns()
        self.undo_btn.setEnabled(p.can_undo)
        self.redo_btn.setEnabled(p.can_redo)
        self.changed_count = p.changed()
        self.info.setText(f"{p.cols} × {p.rows}   ·   {self.changed_count} changed")
