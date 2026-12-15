"""Recolour the chart of a flat pattern by hand: paint squares, fill patches, add a yarn.

``ChartCanvas`` draws the chart one square per stitch (the picture can show through) and turns
mouse strokes into changes of a ``recolor2d.Painter``. ``PaintPanel`` adds the tools, the
yarns and undo, and says when the pattern has changed so the window can show it again.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QImage, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QColorDialog, QFrame, QSlider, QHBoxLayout, QInputDialog, QLabel,
                               QPushButton, QScrollArea, QSizePolicy, QSpinBox, QToolButton, QVBoxLayout, QWidget)

from ..recolor2d import Painter
from . import theme
from .widgets import FlowLayout, mark, segmented

TOOLS = {"paint": "Paint squares", "fill": "Fill a patch", "pick": "Pick a colour"}
MARGIN_L, MARGIN_T = 34, 18  # room for the row and stitch numbers


def _qimage(rgb: np.ndarray) -> QImage:
    rgb = np.ascontiguousarray(rgb, np.uint8)
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


class ChartCanvas(QWidget):
    """The chart, square by square. Left button: use the tool; right button: pick the colour
    under the mouse; Ctrl + wheel: zoom."""

    stroke_done = Signal()  # a change was finished (mouse released)
    picked = Signal(int)  # a yarn was picked from the chart
    hovered = Signal(str)  # what is under the mouse, in words

    def __init__(self, parent=None):
        super().__init__(parent)
        self.painter: Painter | None = None
        self.cell = 12.0  # width of a square on screen, px
        self.aspect = 1.0  # height / width of a stitch
        self.tool = "paint"
        self.color = 0
        self.brush = 1
        self.picture: QImage | None = None
        self.show_picture = False
        self.picture_opacity = 0.45
        self._last: tuple[int, int] | None = None
        self._busy = False
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)  # clicking keeps the focus here, so nothing scrolls away
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    # ---------------------------------------------------------------- setup
    def set_painter(self, painter: Painter, aspect: float, picture: QImage | None = None) -> None:
        self.painter, self.aspect, self.picture = painter, aspect, picture
        self.fit(QSize(900, 600))

    def fit(self, room: QSize) -> None:
        if self.painter is None:
            return
        p = self.painter
        w = (room.width() - MARGIN_L - 10) / p.cols
        h = (room.height() - MARGIN_T - 10) / (p.rows * self.aspect)
        self.set_cell(max(3.0, min(w, h, 30.0)))

    def set_cell(self, cell: float) -> None:
        self.cell = float(np.clip(cell, 2.0, 60.0))
        self.updateGeometry()
        self.adjustSize()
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
        self.painter.begin()
        self._busy = True
        if self.tool == "fill":
            self.painter.fill(*rc, self.color)
        else:
            self.painter.paint(self._brush_cells(*rc), self.color)
        self._last = rc
        self.update()

    def mouseMoveEvent(self, ev):
        rc = self.cell_at(ev.position())
        if rc is not None and self.painter is not None:
            self.hovered.emit(self.describe(*rc))
        if not self._busy or self.tool != "paint" or rc is None or rc == self._last:
            return
        cells = [x for a in self._line(self._last, rc) for x in self._brush_cells(*a)]
        if self.painter.paint(cells, self.color):
            self.update()
        self._last = rc

    def mouseReleaseEvent(self, ev):
        if not self._busy:
            return
        self._busy = False
        self._last = None
        self.painter.end()
        self.stroke_done.emit()

    def wheelEvent(self, ev):
        if ev.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.set_cell(self.cell * (1.15 if ev.angleDelta().y() > 0 else 1 / 1.15))
            ev.accept()
        else:
            ev.ignore()

    def describe(self, r: int, c: int) -> str:
        p = self.painter
        yarn = p.palette[int(p.grid[r, c])]
        letter = p.letters()[int(p.grid[r, c])]
        return f"Row {p.rows - r} from the bottom, square {c + 1} from the left: {letter} {yarn.name}"

    # ---------------------------------------------------------------- drawing
    def paintEvent(self, ev):
        q = QPainter(self)
        q.fillRect(self.rect(), QColor(theme.current.surface))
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
        if cw >= 6:  # grid lines, darker every 10 stitches
            thin, thick = QPen(QColor(0, 0, 0, 40)), QPen(QColor(0, 0, 0, 110))
            for c in range(p.cols + 1):
                q.setPen(thick if c % 10 == 0 else thin)
                x = int(round(MARGIN_L + c * cw))
                q.drawLine(x, area.top(), x, area.bottom())
            for r in range(p.rows + 1):
                q.setPen(thick if (p.rows - r) % 10 == 0 else thin)
                y = int(round(MARGIN_T + r * ch))
                q.drawLine(area.left(), y, area.right(), y)
        q.setPen(QColor(theme.current.muted))
        f = q.font()
        f.setPointSize(7)
        q.setFont(f)
        step = 10 if ch < 12 else 5
        for n in range(step, p.rows + 1, step):  # row numbers from the bottom, as in the chart
            y = MARGIN_T + (p.rows - n) * ch
            q.drawText(QRect(0, int(y), MARGIN_L - 4, int(max(ch, 10))), Qt.AlignmentFlag.AlignRight, str(n))
        step = 10 if cw < 12 else 5
        for n in range(step, p.cols + 1, step):
            x = MARGIN_L + (n - 1) * cw
            q.drawText(QRect(int(x - 10), 0, int(cw + 20), MARGIN_T - 2),
                       Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom, str(n))
        q.end()


def _swatch(rgb, size: int = 18) -> QIcon:
    pix = QPixmap(size, size)
    pix.fill(QColor(*[int(v) for v in rgb]))
    q = QPainter(pix)
    q.setPen(QColor(60, 60, 60))
    q.drawRect(0, 0, size - 1, size - 1)
    q.end()
    return QIcon(pix)


class PaintPanel(QWidget):
    """Shown with a flat pattern: recolour its chart. ``changed`` is sent after every stroke,
    undo and redo; the window then writes the pattern again."""

    changed = Signal()
    settings_changed = Signal()  # the overlay was switched or made stronger, to remember

    def __init__(self, parent=None):
        super().__init__(parent)
        v = QVBoxLayout(self)
        v.setContentsMargins(16, 14, 16, 14)
        v.setSpacing(10)
        intro = QLabel("Fine-tune the chart by hand: pick a yarn, then click or drag over the squares. "
                       "The written pattern, the yarn amounts, the chart and the PDF follow your changes. "
                       "Right-click a square to pick its colour; hold Ctrl and scroll to zoom.")
        intro.setObjectName("panelIntro")
        intro.setWordWrap(True)
        v.addWidget(intro)

        bar = QFrame()
        bar.setObjectName("toolbar")
        tools = FlowLayout(bar, spacing=8)
        tools.setContentsMargins(10, 8, 10, 8)
        self.tool_group = QButtonGroup(self)
        self.tool_buttons = {}
        seg = []
        for key, text in TOOLS.items():
            b = QToolButton()
            b.setText(text)
            b.setCheckable(True)
            b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
            self.tool_group.addButton(b)
            self.tool_buttons[key] = b
            b.clicked.connect(lambda _=False, k=key: self.set_tool(k))
            seg.append(b)
        self.tool_buttons["paint"].setChecked(True)
        tools.addWidget(segmented(seg))
        brush = QWidget()
        bh = QHBoxLayout(brush)
        bh.setContentsMargins(0, 0, 0, 0)
        bh.addWidget(QLabel("Brush"))
        self.brush = QSpinBox()
        self.brush.setRange(1, 9)
        self.brush.setSuffix(" square(s) wide")
        self.brush.setMaximumWidth(160)
        self.brush.valueChanged.connect(lambda n: setattr(self.canvas, "brush", n))
        bh.addWidget(self.brush)
        tools.addWidget(brush)
        self.undo_btn, self.redo_btn = QPushButton("Undo"), QPushButton("Redo")
        self.undo_btn.setToolTip("Undo (Ctrl+Z)")
        self.redo_btn.setToolTip("Redo (Ctrl+Y)")
        self.undo_btn.clicked.connect(self.undo)
        self.redo_btn.clicked.connect(self.redo)
        tools.addWidget(segmented([self.undo_btn, self.redo_btn]))
        zoom_out, zoom_in, fit = QPushButton("−"), QPushButton("+"), QPushButton("Fit")
        zoom_out.setToolTip("Smaller squares")
        zoom_in.setToolTip("Bigger squares")
        fit.setToolTip("Show the whole chart")
        zoom_out.clicked.connect(lambda: self.canvas.set_cell(self.canvas.cell / 1.25))
        zoom_in.clicked.connect(lambda: self.canvas.set_cell(self.canvas.cell * 1.25))
        fit.clicked.connect(lambda: self.canvas.fit(self.scroll.viewport().size()))
        tools.addWidget(segmented([zoom_out, zoom_in, fit]))
        overlay = QWidget()
        oh = QHBoxLayout(overlay)
        oh.setContentsMargins(0, 0, 0, 0)
        self.show_picture = QCheckBox("Overlay the picture")
        self.show_picture.setToolTip("Lay your picture over the chart to compare the two (O)")
        self.show_picture.toggled.connect(self._toggle_picture)
        self.picture_strength = QSlider(Qt.Orientation.Horizontal)
        self.picture_strength.setRange(10, 90)
        self.picture_strength.setValue(45)
        self.picture_strength.setFixedWidth(110)
        self.picture_strength.setEnabled(False)
        self.picture_strength.setToolTip("How strongly the picture shows over the chart")
        self.picture_strength.valueChanged.connect(self._picture_strength)
        self.strength_label = QLabel("45%")
        self.strength_label.setProperty("hint", True)
        self.strength_label.setFixedWidth(34)
        oh.addWidget(self.show_picture)
        oh.addWidget(self.picture_strength)
        oh.addWidget(self.strength_label)
        tools.addWidget(overlay)
        for b in seg + [self.undo_btn, self.redo_btn, zoom_out, zoom_in, fit, self.show_picture]:
            b.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        v.addWidget(bar)

        yarns = QWidget()
        self.yarn_bar = FlowLayout(yarns, spacing=6)
        v.addWidget(yarns)

        self.canvas = ChartCanvas()
        self.scroll = QScrollArea()
        self.scroll.setObjectName("chartScroll")
        self.scroll.setWidget(self.canvas)
        self.scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        v.addWidget(self.scroll, 1)
        self.where = QLabel(" ")
        self.where.setProperty("hint", True)
        v.addWidget(self.where)
        self.info = QLabel("")
        self.info.setWordWrap(True)
        self.info.setMinimumHeight(2 * self.info.fontMetrics().lineSpacing() + 4)  # the chart keeps its size
        v.addWidget(self.info)

        self.canvas.stroke_done.connect(self._after_change)
        self.canvas.picked.connect(self.choose)
        self.canvas.hovered.connect(self.where.setText)
        QShortcut(QKeySequence.StandardKey.Undo, self, self.undo)
        QShortcut(QKeySequence.StandardKey.Redo, self, self.redo)
        QShortcut(QKeySequence("O"), self, lambda: self.show_picture.isEnabled() and self.show_picture.toggle())
        self.painter: Painter | None = None
        self.yarn_buttons: list[QPushButton] = []

    # ---------------------------------------------------------------- setup
    def show_chart(self, chart, picture_path: str | None = None, square: bool = False) -> None:
        from ..render import cell_size

        self.painter = Painter(chart)
        cw, ch = cell_size(chart, 20, square)
        picture = QImage(picture_path) if picture_path else None
        if picture is not None and picture.isNull():
            picture = None
        self.show_picture.setEnabled(picture is not None)
        self.picture_strength.setEnabled(picture is not None and self.show_picture.isChecked())
        self.canvas.set_painter(self.painter, ch / cw, picture)
        self.choose(0)
        self._refresh()

    def _toggle_picture(self, on: bool) -> None:
        self.canvas.show_picture = on
        self.picture_strength.setEnabled(on)
        self.canvas.update()
        self.settings_changed.emit()

    def _picture_strength(self, value: int) -> None:
        self.canvas.picture_opacity = value / 100
        self.strength_label.setText(f"{value}%")
        self.canvas.update()
        self.settings_changed.emit()

    def showEvent(self, ev):
        super().showEvent(ev)
        if self.painter is not None and not getattr(self, "_fitted", False):
            self._fitted = True
            self.canvas.fit(self.scroll.viewport().size())

    # ---------------------------------------------------------------- yarns
    def _rebuild_yarns(self) -> None:
        p = self.painter
        if len(self.yarn_buttons) == len(p.palette):  # the usual case after a stroke: change the buttons in place
            for i, (b, yarn, L, n) in enumerate(zip(self.yarn_buttons, p.palette, p.letters(), p.counts())):
                b.setIcon(_swatch(yarn.rgb))
                b.setText(f"{L or '–'}  {yarn.name}")
                b.setChecked(i == self.canvas.color)
                b.setToolTip(f"{n} squares" if n else "Not used at the moment: left out of the pattern")
            return
        fw = QApplication.focusWidget()
        if fw is not None and self.yarn_bar.parentWidget() is not None and self.yarn_bar.parentWidget().isAncestorOf(fw):
            self.canvas.setFocus()  # not left to Qt, which would move it to whatever comes next
        while self.yarn_bar.count():
            item = self.yarn_bar.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self.yarn_buttons = []
        p = self.painter
        letters, counts = p.letters(), p.counts()
        for i, (yarn, L, n) in enumerate(zip(p.palette, letters, counts)):
            b = QPushButton(_swatch(yarn.rgb), f"{L or '–'}  {yarn.name}")
            b.setIconSize(QSize(16, 16))
            b.setCheckable(True)
            b.setChecked(i == self.canvas.color)
            b.setToolTip(f"{n} squares" if n else "Not used at the moment: left out of the pattern")
            b.clicked.connect(lambda _=False, k=i: self.choose(k))
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            self.yarn_bar.addWidget(b)
            self.yarn_buttons.append(b)
        add = QPushButton("Add colour…")
        add.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        add.setEnabled(not p.filet)
        add.setToolTip("Filet has filled blocks and open spaces only" if p.filet else
                       "Paint with a yarn the chart does not have yet")
        add.clicked.connect(self.add_color)
        mark(add, flat=True)
        self.yarn_bar.addWidget(add)
        self.yarn_bar.invalidate()

    def choose(self, k: int) -> None:
        self.canvas.color = k
        for i, b in enumerate(self.yarn_buttons):
            b.setChecked(i == k)
        if self.canvas.tool == "pick":
            self.set_tool("paint")

    def set_tool(self, key: str) -> None:
        self.canvas.tool = key
        self.tool_buttons[key].setChecked(True)

    def add_color(self, rgb=None, name: str | None = None) -> int | None:
        if rgb is None:
            c = QColorDialog.getColor(parent=self, title="Pick the colour of the new yarn")
            if not c.isValid():
                return None
            text, ok = QInputDialog.getText(self, "New yarn", "Name of this yarn (for example Cream):")
            if not ok:
                return None
            rgb, name = (c.red(), c.green(), c.blue()), text.strip()
        try:
            k = self.painter.add_color(rgb, name or "")
        except ValueError as exc:
            self.info.setText(str(exc))
            return None
        self.choose(k)
        self._refresh()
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
        n = p.changed()
        self.info.setText("No squares changed yet." if n == 0 else
                          f"{n} square{'s' if n != 1 else ''} recoloured. The Pattern and Yarn tabs already "
                          "show the change; the chart pictures and the PDF are made again when you open "
                          "them or save.")
