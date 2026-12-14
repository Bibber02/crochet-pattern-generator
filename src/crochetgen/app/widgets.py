"""Small building blocks of the window: numbered step cards that can fold away, big choice
cards, segmented buttons, a layout that wraps like text, and the welcome page."""

from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QAbstractButton, QButtonGroup, QFrame, QGridLayout, QHBoxLayout, QLabel, QLayout,
                               QRadioButton, QSizePolicy, QVBoxLayout, QWidget)

from . import theme


def hint(text: str, rich: bool = False) -> QLabel:
    """A muted line of help text that wraps."""
    lab = QLabel(text)
    lab.setWordWrap(True)
    lab.setProperty("hint", True)
    if rich:
        lab.setTextFormat(Qt.TextFormat.RichText)
    return lab


def mark(w, **props):
    """Set style properties such as ``primary=True`` and redraw."""
    for k, v in props.items():
        w.setProperty(k, v)
    theme.repolish(w)
    return w


class Section(QFrame):
    """A card with a numbered title. A ``foldable`` card shows a one-line summary when folded."""

    toggled = Signal(bool)

    def __init__(self, number: int | None, title: str, summary: str = "", foldable: bool = False,
                 open: bool = True, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self.foldable = foldable
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 12, 14, 12)
        outer.setSpacing(10)

        self.header = _Header()
        self.header.setObjectName("cardHeader")
        h = QHBoxLayout(self.header)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(10)
        if number is not None:
            badge = QLabel(str(number))
            badge.setObjectName("stepNumber")
            badge.setFixedSize(22, 22)
            badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            h.addWidget(badge)
        texts = QVBoxLayout()
        texts.setSpacing(0)
        self.title = QLabel(title)
        self.title.setObjectName("cardTitle")
        texts.addWidget(self.title)
        self.summary = QLabel(summary)
        self.summary.setObjectName("cardSummary")
        self.summary.setVisible(bool(summary))
        texts.addWidget(self.summary)
        h.addLayout(texts, 1)
        self.chevron = QLabel()
        self.chevron.setObjectName("chevron")
        self.chevron.setVisible(foldable)
        h.addWidget(self.chevron)
        outer.addWidget(self.header)

        self.body = QWidget()
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(0, 0, 0, 0)
        self.body_layout.setSpacing(8)
        outer.addWidget(self.body)
        if foldable:
            self.header.setCursor(Qt.CursorShape.PointingHandCursor)
            self.header.clicked.connect(lambda: self.set_open(not self.is_open()))
            self.header.setToolTip("Click to show or hide")
        self._open = True
        self.set_open(open)

    def add(self, w) -> None:
        if isinstance(w, QLayout):
            self.body_layout.addLayout(w)
        else:
            self.body_layout.addWidget(w)

    def is_open(self) -> bool:
        return self._open

    def set_open(self, on: bool) -> None:
        self._open = on or not self.foldable
        self.body.setVisible(self._open)
        self.chevron.setText("▾" if self._open else "▸")
        self.summary.setVisible(bool(self.summary.text()) and (not self._open or not self.foldable))
        self.toggled.emit(self._open)

    def set_summary(self, text: str) -> None:
        self.summary.setText(text)
        self.summary.setVisible(bool(text) and (not self._open or not self.foldable))


class _Header(QAbstractButton):
    """A clickable row that holds other widgets (QAbstractButton needs a paintEvent)."""

    def paintEvent(self, ev):
        pass

    def sizeHint(self):
        return self.layout().sizeHint() if self.layout() else super().sizeHint()

    def minimumSizeHint(self):
        return self.layout().minimumSize() if self.layout() else super().minimumSizeHint()


class ChoiceCard(QRadioButton):
    """A big radio button: a small drawing, a title and a line of explanation."""

    def __init__(self, title: str, detail: str, icon: str, parent=None):
        super().__init__(title, parent)
        self.detail, self.icon = detail, icon
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMinimumHeight(112)

    def sizeHint(self) -> QSize:
        return QSize(190, 112)

    def hitButton(self, pos: QPoint) -> bool:
        return self.rect().contains(pos)

    def paintEvent(self, ev):
        t = theme.current
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        on = self.isChecked()
        hover = self.underMouse()
        p.setPen(QPen(QColor(t.accent if on else (t.muted if hover else t.border_strong)), 2 if on else 1))
        p.setBrush(QColor(t.accent_soft if on else t.surface))
        p.drawRoundedRect(r, 12, 12)
        # the little drawing
        box = QRectF(r.left() + 14, r.top() + 12, 28, 28)
        accent = QColor(t.accent)
        soft = QColor(t.accent if on else t.muted)
        if self.icon == "grid":
            n = 4
            s = box.width() / n
            for i in range(n):
                for j in range(n):
                    filled = (i + j) % 3 == 0 or (i in (1, 2) and j in (1, 2))
                    p.setPen(Qt.PenStyle.NoPen)
                    c = QColor(accent if filled else soft)
                    c.setAlpha(255 if filled else 70)
                    p.setBrush(c)
                    p.drawRoundedRect(QRectF(box.left() + j * s + 1, box.top() + i * s + 1, s - 2, s - 2), 2, 2)
        else:  # a little stuffed ball with rounds
            p.setPen(QPen(accent, 2))
            c = QColor(accent)
            c.setAlpha(50)
            p.setBrush(c)
            p.drawEllipse(box)
            p.setBrush(Qt.BrushStyle.NoBrush)
            for k in (0.3, 0.55, 0.8):
                path = QPainterPath()
                y = box.top() + box.height() * k
                half = box.width() / 2 * (1 - abs(k - 0.55) * 1.2)
                path.moveTo(box.center().x() - half, y)
                path.quadTo(box.center().x(), y + 4, box.center().x() + half, y)
                p.setPen(QPen(accent, 1.2))
                p.drawPath(path)
        # the words
        f = QFont(self.font())
        f.setBold(True)
        f.setPointSizeF(self.font().pointSizeF() + 1)
        p.setFont(f)
        p.setPen(QColor(t.text))
        text_r = QRectF(r.left() + 14, box.bottom() + 6, r.width() - 28, 22)
        p.drawText(text_r, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self.text())
        f.setBold(False)
        f.setPointSizeF(self.font().pointSizeF() - 0.5)
        p.setFont(f)
        p.setPen(QColor(t.muted))
        p.drawText(QRectF(r.left() + 14, text_r.bottom() + 1, r.width() - 28, r.bottom() - text_r.bottom() - 8),
                   Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap, self.detail)
        if on:  # a tick in the corner
            c = QRectF(r.right() - 26, r.top() + 10, 16, 16)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(accent)
            p.drawEllipse(c)
            p.setPen(QPen(QColor(t.accent_text), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                          Qt.PenJoinStyle.RoundJoin))
            path = QPainterPath()
            path.moveTo(c.left() + 4.5, c.center().y())
            path.lineTo(c.left() + 7, c.center().y() + 2.6)
            path.lineTo(c.right() - 4, c.top() + 5)
            p.drawPath(path)
        p.end()

    def enterEvent(self, ev):
        self.update()
        super().enterEvent(ev)

    def leaveEvent(self, ev):
        self.update()
        super().leaveEvent(ev)


def segmented(buttons, group: QButtonGroup | None = None) -> QWidget:
    """Buttons side by side that look like one control with a selected part."""
    w = QWidget()
    h = QHBoxLayout(w)
    h.setContentsMargins(0, 0, 0, 0)
    h.setSpacing(0)
    for k, b in enumerate(buttons):
        pos = "first" if k == 0 else "last" if k == len(buttons) - 1 else "mid"
        mark(b, segment=True, pos=pos)
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        if group is not None:
            group.addButton(b)
        h.addWidget(b)
    h.addStretch(1)
    return w


class FlowLayout(QLayout):
    """Lays its widgets out left to right and wraps onto the next line, like words."""

    def __init__(self, parent=None, spacing: int = 6):
        super().__init__(parent)
        self._items = []
        self._space = spacing
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item):
        self._items.append(item)

    def count(self):
        return len(self._items)

    def itemAt(self, i):
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i):
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def expandingDirections(self):
        return Qt.Orientation(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self._do(QRect(0, 0, width, 0), True)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._do(rect, False)

    def sizeHint(self):
        return self.minimumSize()

    def minimumSize(self):
        s = QSize()
        for it in self._items:
            s = s.expandedTo(it.minimumSize())
        m = self.contentsMargins()
        return s + QSize(m.left() + m.right(), m.top() + m.bottom())

    def _do(self, rect, test):
        m = self.contentsMargins()
        r = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        x, y, line = r.x(), r.y(), 0
        for it in self._items:
            if it.widget() is not None and not it.widget().isVisibleTo(it.widget().parentWidget()):
                continue
            hint = it.sizeHint()
            nx = x + hint.width() + self._space
            if nx - self._space > r.right() and line > 0:
                x, y = r.x(), y + line + self._space
                nx = x + hint.width() + self._space
                line = 0
            if not test:
                it.setGeometry(QRect(QPoint(x, y), hint))
            x = nx
            line = max(line, hint.height())
        return y + line - rect.y() + m.bottom()


class EmptyState(QFrame):
    """What the result side shows before anything has been made."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("emptyState")
        v = QVBoxLayout(self)
        v.setContentsMargins(40, 40, 40, 40)
        v.addStretch(2)
        title = QLabel("Your pattern will appear here")
        title.setObjectName("emptyTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        v.addWidget(title)
        sub = hint("Choose what to make on the left, then press Make the pattern. You will get the written "
                   "pattern, pictures of the result, how much yarn to buy and a PDF to print.")
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub.setMaximumWidth(520)
        sub.setMinimumWidth(420)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(sub)
        row.addStretch(1)
        v.addLayout(row)
        v.addSpacing(24)
        steps = QGridLayout()
        steps.setHorizontalSpacing(14)
        for k, (head, text) in enumerate((("Choose", "A picture for a flat chart, or a 3D model or simple shape "
                                                     "for an amigurumi"),
                                          ("Adjust", "The size, and your yarn, hook and colours if you "
                                                     "already have them"),
                                          ("Make", "Read, check and fine-tune the pattern, then print the PDF "
                                                   "or save all files"))):
            card = QFrame()
            card.setObjectName("emptyStep")
            card.setMaximumWidth(220)
            cv = QVBoxLayout(card)
            cv.setContentsMargins(14, 12, 14, 14)
            num = QLabel(f"{k + 1}  {head}")
            num.setObjectName("emptyStepNumber")
            cv.addWidget(num)
            cv.addWidget(hint(text))
            cv.addStretch(1)
            steps.addWidget(card, 0, k)
        wrap = QHBoxLayout()
        wrap.addStretch(1)
        wrap.addLayout(steps)
        wrap.addStretch(1)
        v.addLayout(wrap)
        v.addStretch(3)
