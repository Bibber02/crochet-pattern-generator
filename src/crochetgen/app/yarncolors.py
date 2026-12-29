"""Choosing yarn colours: crocheted swatches to click, and one dialog to mix or name a new yarn."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (QColor, QConicalGradient, QIcon, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap)
from PySide6.QtWidgets import (QAbstractButton, QDialog, QDialogButtonBox, QGridLayout, QHBoxLayout, QLabel,
                               QLineEdit, QSizePolicy, QStyle, QStyledItemDelegate, QVBoxLayout, QWidget)

from ..color import color_name, parse_hex
from .theme import ACCENT, CANVAS, MUTED, TEXT

# Shades most yarn ranges have, light to dark in each column (a hue).
SHADES = (
    ("White", "#fbfaf6"), ("Cream", "#f5ecd7"), ("Blush", "#f3cfc8"), ("Peach", "#f9c9a3"), ("Butter", "#f9e7a0"),
    ("Mint", "#c3e3cd"), ("Sky", "#b9dcef"), ("Lilac", "#d6c8e8"),
    ("Silver", "#c3c6c9"), ("Oatmeal", "#d8c4a4"), ("Rose", "#e08a9b"), ("Orange", "#ee8636"), ("Mustard", "#dca92f"),
    ("Sage", "#8fae86"), ("Denim", "#5d87b4"), ("Lavender", "#9a83c4"),
    ("Grey", "#83878c"), ("Camel", "#b58754"), ("Red", "#c62f38"), ("Rust", "#a94e2b"), ("Olive", "#80803a"),
    ("Green", "#3f8350"), ("Royal blue", "#2b56a6"), ("Purple", "#66428f"),
    ("Black", "#1d1d20"), ("Chocolate", "#573726"), ("Burgundy", "#701e32"), ("Brick", "#793322"), ("Khaki", "#57532c"),
    ("Forest", "#23503a"), ("Navy", "#1e2c50"), ("Plum", "#472a4b"),
)


def ink_on(colour: QColor) -> QColor:
    """Black or white, whichever reads better on this colour (WCAG relative luminance)."""
    light = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
             for c in (colour.redF(), colour.greenF(), colour.blueF())]
    return QColor("#16181c" if 0.2126 * light[0] + 0.7152 * light[1] + 0.0722 * light[2] > 0.18 else "#ffffff")


def paint_yarn(p: QPainter, rect: QRectF, colour: QColor, radius: float = 6, stitch: float = 9) -> None:
    """A small crocheted square: the exact yarn colour, with rows of stitches a little darker and lighter."""
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    shape = QPainterPath()
    shape.addRoundedRect(rect, radius, radius)
    p.fillPath(shape, colour)
    p.setClipPath(shape)
    dark = colour.lightnessF() < 0.2
    for ink, dy in ((QColor(255, 255, 255, 34 if dark else 60), 1.1), (QColor(0, 0, 0, 80 if dark else 34), 0)):
        p.setPen(QPen(ink, 1.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        y = rect.top() - stitch * 0.3
        while y < rect.bottom():
            x = rect.left() - stitch / 2
            while x < rect.right():
                p.drawPolyline([QPointF(x, y + dy), QPointF(x + stitch / 2, y + stitch * 0.55 + dy), QPointF(x + stitch, y + dy)])
                x += stitch
            y += stitch * 0.72
    p.setClipping(False)
    p.setPen(QPen(QColor(255, 255, 255, 46), 1))  # an edge, so that black yarn shows on a dark window
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), radius, radius)
    p.restore()


def yarn_icon(rgb, size: int = 22) -> QIcon:
    pix = QPixmap(3 * size, 3 * size)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.scale(3, 3)
    paint_yarn(p, QRectF(0, 0, size, size), QColor(*rgb), 5, 7)
    p.end()
    return QIcon(pix)


class YarnSwatch(QAbstractButton):
    """One yarn: a crocheted square with its letter, and a bar for how much of the chart it covers."""

    def __init__(self, side: int = 40, parent=None):
        super().__init__(parent)
        self.side = side
        self.colour, self.letter, self.share = QColor("white"), "", None
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def set_yarn(self, rgb, letter: str = "", share: float | None = None) -> None:
        """``share``: the part of the chart in this yarn (0 to 1), None for no bar."""
        self.colour, self.letter, self.share = QColor(*rgb), letter, share
        self.setText(letter)
        self.setFixedSize(self.sizeHint())
        self.update()

    def sizeHint(self) -> QSize:
        return QSize(self.side + 8, self.side + (15 if self.share is not None else 8))

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not self.isEnabled():
            p.setOpacity(0.45)
        box = QRectF(4, 4, self.side, self.side)
        if self.isChecked() or self.hasFocus() or self.underMouse():
            p.setPen(QPen(QColor(ACCENT if self.isChecked() or self.hasFocus() else "#737b8a"),
                          2.4 if self.isChecked() else 1.4))
            p.drawRoundedRect(box.adjusted(-2.6, -2.6, 2.6, 2.6), 8.5, 8.5)
        paint_yarn(p, box, self.colour)
        if self.letter:
            font = p.font()
            font.setBold(True)
            font.setPixelSize(round(self.side * 0.4))
            p.setFont(font)
            ink = ink_on(self.colour)
            halo = QPainterPath()
            fm = p.fontMetrics()
            halo.addText(box.center().x() - fm.horizontalAdvance(self.letter) / 2,
                         box.center().y() + fm.capHeight() / 2, font, self.letter)
            p.strokePath(halo, QPen(self.colour, 4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                                    Qt.PenJoinStyle.RoundJoin))  # the stitches make way for the letter
            p.fillPath(halo, ink)
        if self.share is not None:
            line = QRectF(5, self.side + 10, self.side - 2, 3)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#474c57"))
            p.drawRoundedRect(line, 1.5, 1.5)
            if self.share > 0:
                p.setBrush(QColor(ACCENT if self.isChecked() else "#c3c9d4"))
                line.setWidth(max(3.0, line.width() * min(1.0, self.share)))
                p.drawRoundedRect(line, 1.5, 1.5)
        p.end()


class YarnDelegate(QStyledItemDelegate):
    """A row of the yarn list: the crocheted colour, its name, and its colour code at the right."""

    def sizeHint(self, option, index):
        return QSize(120, 34)

    def paint(self, p, option, index):
        name, code = index.data(Qt.ItemDataRole.UserRole)
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        row = QRectF(option.rect).adjusted(2, 1, -2, -1)
        picked = bool(option.state & QStyle.StateFlag.State_Selected)
        if picked or option.state & QStyle.StateFlag.State_MouseOver:
            p.setPen(QPen(QColor(ACCENT), 1) if picked else Qt.PenStyle.NoPen)
            p.setBrush(QColor("#49433f" if picked else "#2d3038"))
            p.drawRoundedRect(row.adjusted(0.5, 0.5, -0.5, -0.5), 5, 5)
        paint_yarn(p, QRectF(row.left() + 5, row.center().y() - 12, 24, 24), QColor(code), 5, 7)
        text = row.adjusted(38, 0, -8, 0)
        p.setPen(QColor(MUTED))
        p.drawText(text, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, code)
        fm = p.fontMetrics()
        room = int(text.width()) - fm.horizontalAdvance(code) - 10
        p.setPen(QColor(TEXT))
        p.drawText(text, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                   fm.elidedText(name, Qt.TextElideMode.ElideRight, max(room, 20)))
        p.restore()


class ColourField(QWidget):
    """The hue on a ring; how strong and how light in the square inside it."""

    changed = Signal(QColor)
    SIDE, RING = 224, 20

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(self.SIDE, self.SIDE)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setAccessibleName("Colour. Left and right change the strength, up and down the lightness, "
                               "Page Up and Page Down the hue")
        self.h, self.s, self.v = 0.0, 0.0, 1.0
        self._on_ring = False

    def colour(self) -> QColor:
        return QColor.fromHsvF(self.h, self.s, self.v)

    def set_colour(self, c: QColor) -> None:
        if c.hsvHueF() >= 0:  # a grey has no hue: the ring stays where it was
            self.h = min(c.hsvHueF(), 0.9999)
        self.s, self.v = c.hsvSaturationF(), c.valueF()
        self.update()

    def _square(self) -> QRectF:
        side = (self.SIDE - 2 * self.RING - 14) / 2 ** 0.5
        c = self.SIDE / 2
        return QRectF(c - side / 2, c - side / 2, side, side)

    def _pick(self, pos) -> None:
        if self._on_ring:
            from math import atan2, pi

            d = pos - QPointF(self.SIDE / 2, self.SIDE / 2)
            self.h = (atan2(-d.y(), d.x()) / (2 * pi)) % 1.0
        else:
            box = self._square()
            self.s = min(1.0, max(0.0, (pos.x() - box.left()) / box.width()))
            self.v = min(1.0, max(0.0, 1 - (pos.y() - box.top()) / box.height()))
        self.update()
        self.changed.emit(self.colour())

    def mousePressEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton:
            d = ev.position() - QPointF(self.SIDE / 2, self.SIDE / 2)
            self._on_ring = (d.x() ** 2 + d.y() ** 2) ** 0.5 > self.SIDE / 2 - self.RING - 5
            self._pick(ev.position())

    def mouseMoveEvent(self, ev):
        if ev.buttons() & Qt.MouseButton.LeftButton:
            self._pick(ev.position())

    def keyPressEvent(self, ev):
        K = Qt.Key
        ds, dv, dh = {K.Key_Left: (-.02, 0, 0), K.Key_Right: (.02, 0, 0), K.Key_Up: (0, .02, 0), K.Key_Down: (0, -.02, 0),
                      K.Key_PageUp: (0, 0, .01), K.Key_PageDown: (0, 0, -.01)}.get(ev.key(), (0, 0, 0))
        if not (ds or dv or dh):
            super().keyPressEvent(ev)
            return
        self.s, self.v = min(1., max(0., self.s + ds)), min(1., max(0., self.v + dv))
        self.h = (self.h + dh) % 1.0
        self.update()
        self.changed.emit(self.colour())

    def paintEvent(self, ev):
        from math import cos, pi, sin

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        centre, r = QPointF(self.SIDE / 2, self.SIDE / 2), self.SIDE / 2 - self.RING / 2 - 2
        wheel = QConicalGradient(centre, 0)
        for k in range(13):
            wheel.setColorAt(k / 12, QColor.fromHsvF((k / 12) % 1.0, 0.85, 0.95))
        p.setPen(QPen(wheel, self.RING))
        p.drawEllipse(centre, r, r)
        box = self._square()
        shape = QPainterPath()
        shape.addRoundedRect(box, 5, 5)
        across = QLinearGradient(box.topLeft(), box.topRight())
        across.setColorAt(0, QColor("white"))
        across.setColorAt(1, QColor.fromHsvF(self.h, 1, 1))
        p.fillPath(shape, across)
        down = QLinearGradient(box.topLeft(), box.bottomLeft())
        down.setColorAt(0, QColor(0, 0, 0, 0))
        down.setColorAt(1, QColor("black"))
        p.fillPath(shape, down)
        a = 2 * pi * self.h
        for at, fill, size in ((centre + QPointF(cos(a), -sin(a)) * r, QColor.fromHsvF(self.h, .85, .95), 8),
                               (QPointF(box.left() + self.s * box.width(), box.bottom() - self.v * box.height()),
                                self.colour(), 7)):
            p.setBrush(fill)
            p.setPen(QPen(QColor(CANVAS), 4))
            p.drawEllipse(at, size, size)
            p.setPen(QPen(QColor(ACCENT if self.hasFocus() else "white"), 2))
            p.drawEllipse(at, size, size)
        p.end()


class YarnDialog(QDialog):
    """Mix a colour or start from a common yarn shade, with a name that follows the colour until it is typed."""

    def __init__(self, title: str, rgb=(224, 138, 155), parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self._typed = False
        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 18, 20, 16)
        outer.setSpacing(16)
        top = QHBoxLayout()
        top.setSpacing(22)
        self.field = ColourField()
        top.addWidget(self.field)
        side = QVBoxLayout()
        side.setSpacing(5)
        self.preview = YarnSwatch(84)
        self.preview.setCheckable(False)
        self.preview.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.preview.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        side.addWidget(self.preview)
        side.addStretch(1)
        self.name, self.code = QLineEdit(), QLineEdit()
        for label, edit, tip in (("Name", self.name, "For example the name on the yarn label"),
                                 ("Colour code", self.code, "Six letters and numbers, like #e08a9b")):
            text = QLabel(label)
            text.setObjectName("hint")
            text.setBuddy(edit)
            edit.setAccessibleName(label)
            edit.setToolTip(tip)
            edit.setMinimumWidth(190)
            side.addWidget(text)
            side.addWidget(edit)
        top.addLayout(side, 1)
        outer.addLayout(top)
        text = QLabel("Common yarn shades")
        text.setObjectName("hint")
        outer.addWidget(text)
        grid = QGridLayout()
        grid.setSpacing(3)
        self.shades = []
        for k, (name, code) in enumerate(SHADES):
            b = YarnSwatch(32)
            b.setAutoExclusive(False)
            b.set_yarn(parse_hex(code))
            b.setToolTip(name)
            b.setAccessibleName(name)
            b.clicked.connect(lambda _=False, name=name, code=code: self._shade(name, code))
            self.shades.append(b)
            grid.addWidget(b, k // 8, k % 8)
        outer.addLayout(grid)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.ok = buttons.addButton("Add yarn", QDialogButtonBox.ButtonRole.AcceptRole)
        self.ok.setObjectName("primary")
        self.ok.setDefault(True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)
        self.field.changed.connect(self._show)
        self.code.textEdited.connect(self._code_typed)
        self.name.textEdited.connect(self._name_typed)
        self.field.set_colour(QColor(*rgb))
        self._show(QColor(*rgb))
        self.layout().setSizeConstraint(QVBoxLayout.SizeConstraint.SetFixedSize)

    def _show(self, c: QColor, code: bool = True, name: str | None = None) -> None:
        self._colour = QColor(c)
        rgb = self.rgb()
        self.preview.set_yarn(rgb)
        if code:
            self.code.setText(c.name())
        self.ok.setEnabled(True)
        if name or not self._typed:
            shade = next((n for n, code in SHADES if code == c.name()), None)
            self.name.setText(name or shade or color_name(rgb).capitalize())
        for b in self.shades:
            b.setChecked(b.colour.rgb() == c.rgb())

    def _shade(self, name: str, code: str) -> None:
        self._typed = False
        c = QColor(code)
        self.field.set_colour(c)
        self._show(c, name=name)

    def _name_typed(self, text: str) -> None:
        self._typed = bool(text.strip())

    def _code_typed(self, text: str) -> None:
        digits = text.strip().lstrip("#")
        c = QColor("#" + digits) if len(digits) == 6 else QColor()
        self.ok.setEnabled(c.isValid())
        if c.isValid():
            self.field.set_colour(c)
            self._show(c, code=False)

    def rgb(self) -> tuple[int, int, int]:
        return self._colour.red(), self._colour.green(), self._colour.blue()

    def yarn_name(self) -> str:
        # names are kept in the settings between | and ; signs
        return self.name.text().replace("|", " ").replace(";", " ").strip() or self._colour.name()


def ask_yarn(parent, title: str, rgb=None) -> tuple[str, tuple[int, int, int]] | None:
    """(name, colour) of a yarn the person chose, or None."""
    d = YarnDialog(title, *([rgb] if rgb is not None else []), parent=parent)
    return (d.yarn_name(), d.rgb()) if d.exec() == QDialog.DialogCode.Accepted else None
