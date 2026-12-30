"""The Pattern tab: the instructions in the style the person likes best, as they will print."""

from __future__ import annotations

from collections import OrderedDict

from PySide6.QtCore import QRectF, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QImage, QKeySequence, QPainter, QPixmap, QShortcut
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QHBoxLayout, QLabel, QPushButton, QScrollArea, QSizePolicy, QStackedWidget,
                               QVBoxLayout, QWidget)

from ..guide import STYLES as guide_styles
from .theme import CANVAS, button
from .widgets import Reader, bar, stack

STYLES = {  # key -> (button, what it is good for)
    "book": ("Pattern book", "Short crochet words, one line per colour, with boxes to tick"),
    "words": ("Plain words", "Every round in whole sentences, with pictures of the piece so far"),
    "map": ("Stitch map", "Every round as a strip of coloured boxes to follow"),
    "follow": ("Follow along", "One round at a time on a screen. It remembers where you were"),
    "text": ("Text", "Plain text to search and copy"),
}


def _qimage(im) -> QImage:
    im = im.convert("RGB")
    return QImage(im.tobytes(), im.width, im.height, 3 * im.width, QImage.Format.Format_RGB888).copy()


class _Sheets(QWidget):
    """Pages under each other, each drawn when it first comes into view."""

    GAP = 18

    def __init__(self):
        super().__init__()
        self.pages, self.cache = None, OrderedDict()
        self.scale = 1.0

    def set_pages(self, pages):
        self.pages = pages
        self.cache.clear()
        self.update()

    def place(self, width: int):
        from ..pdf import PAGE

        w = max(200, min(width - 2 * self.GAP, round(PAGE[0] * self.scale * 0.72)))
        self.page_w, self.page_h = w, round(w * PAGE[1] / PAGE[0])
        n = len(self.pages) if self.pages else 0
        self.setFixedSize(max(width, w + 2 * self.GAP), n * (self.page_h + self.GAP) + self.GAP)

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(event.rect(), QColor(CANVAS))
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        step = self.page_h + self.GAP
        x = (self.width() - self.page_w) / 2
        for i in range(max(0, event.rect().top() // step), min(len(self.pages or ()), event.rect().bottom() // step + 1)):
            p.drawPixmap(QRectF(x, self.GAP + i * step, self.page_w, self.page_h), self._page(i), QRectF())
        p.end()

    def _page(self, i: int) -> QPixmap:
        sharp = self.devicePixelRatioF()
        key = (i, self.page_w, sharp)
        if key not in self.cache:
            im = _qimage(self.pages.draw(i))
            self.cache[key] = QPixmap.fromImage(im.scaled(
                round(self.page_w * sharp), round(self.page_h * sharp), Qt.AspectRatioMode.IgnoreAspectRatio,
                Qt.TransformationMode.SmoothTransformation))
            while len(self.cache) > 12:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]


class PageView(QScrollArea):
    def __init__(self):
        super().__init__()
        self.sheets = _Sheets()
        self.setWidget(self.sheets)
        self.setFrameShape(QScrollArea.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setAccessibleName("The pattern, page by page")

    def set_pages(self, pages, keep=False):
        at = self.verticalScrollBar().value() if keep else 0
        self.sheets.set_pages(pages)
        self.sheets.place(self.viewport().width())
        self.verticalScrollBar().setValue(at)

    def zoom(self, factor: float):
        bar, old = self.verticalScrollBar(), max(1, self.sheets.height())
        at = bar.value() / old
        self.sheets.scale = min(2.5, max(0.5, self.sheets.scale * factor))
        self.sheets.place(self.viewport().width())
        bar.setValue(round(at * self.sheets.height()))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.sheets.place(self.viewport().width())


class PatternPane(QWidget):
    """``style_changed``: the person chose another style (its key)."""

    style_changed = Signal(str)
    follow_requested = Signal()

    def __init__(self):
        super().__init__()
        layout = stack(self)
        self.reader = Reader(pattern=True)
        self.text, self.find = self.reader.text, self.reader.find
        self.guide, self.style, self._stale = None, "book", True
        self._paper, self._keep = "book", False
        self.tools, row = bar("tools", 10)
        self.group, self.buttons = QButtonGroup(self), {}
        for key, (name, tip) in STYLES.items():
            b = QPushButton(name)
            b.setCheckable(True)
            b.setObjectName("style")
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, k=key: self.choose(k))
            self.group.addButton(b)
            self.buttons[key] = b
            row.addWidget(b)
        self.menu = QComboBox()  # instead of the buttons when there is no room for them
        self.menu.setAccessibleName("Style of the instructions")
        for i, (key, (name, tip)) in enumerate(STYLES.items()):
            self.menu.addItem(name, key)
            self.menu.setItemData(i, tip, Qt.ItemDataRole.ToolTipRole)
        self.menu.activated.connect(lambda i: self.choose(self.menu.itemData(i)))
        self.menu.hide()
        row.addWidget(self.menu)
        row.addStretch(1)
        self.tools.setMinimumWidth(1)
        self.zooms = [button("", "minus", "Smaller pages"), button("", "plus", "Larger pages")]
        for b, f in zip(self.zooms, (1 / 1.2, 1.2)):
            b.setFlat(True)
            b.clicked.connect(lambda _=False, f=f: self.view.zoom(f))
            row.addWidget(b)
        layout.addWidget(self.tools)
        self.view = PageView()
        self.card = self._follow_card()
        self.stack = QStackedWidget()
        for w in (self.view, self.card, self.reader):
            self.stack.addWidget(w)
        layout.addWidget(self.stack, 1)
        self.find_key = QShortcut(QKeySequence.StandardKey.Find, self, self._find)
        self.show_guide(None)

    def _follow_card(self) -> QWidget:
        w = QWidget()
        outer = QVBoxLayout(w)
        outer.addStretch(1)
        self.follow_picture = QLabel()
        self.follow_picture.setAlignment(Qt.AlignmentFlag.AlignCenter)
        outer.addWidget(self.follow_picture)
        title = QLabel("Follow along, one step at a time")
        title.setObjectName("brand")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        outer.addWidget(title)
        words = QLabel("This opens in your web browser. It shows the row or round you are on, the colour to use and how the "
                       "piece should look, and it remembers where you were. To use it on a phone or tablet, choose "
                       "Save all and copy the file follow-along.html to it.")
        words.setWordWrap(True)
        words.setAlignment(Qt.AlignmentFlag.AlignCenter)
        words.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        outer.addWidget(words)
        row = QHBoxLayout()
        row.addStretch(1)
        self.follow_btn = button("Start following along", "play", "Open the pattern in your web browser",
                                 primary=True)
        self.follow_btn.clicked.connect(self.follow_requested)
        row.addWidget(self.follow_btn)
        row.addStretch(1)
        outer.addLayout(row)
        outer.addStretch(1)
        outer.setContentsMargins(40, 20, 40, 20)
        outer.setSpacing(14)
        return w

    @property
    def print_style(self) -> str:
        """The style to print: the last one chosen that is for paper."""
        return self._paper

    def choose(self, style: str):
        """Show another style, and tell the window so that it is remembered."""
        if style in STYLES:
            self.set_style(style)
            self.style_changed.emit(style)

    def set_style(self, style: str):
        if style not in STYLES:
            return
        if style != self.style:
            self._stale = True
        self.style = style
        if style in guide_styles:
            self._paper = style
        self._sync()

    def show_guide(self, guide, keep=False):
        """The pattern to show. ``keep``: the same pattern, changed a little: stay where we are."""
        self.guide, self._stale, self._keep = guide, True, keep
        self._sync()

    def _find(self):
        """Ctrl+F: only the text can be searched, so show that for now."""
        self.set_style("text")
        self.reader._focus_find()

    def _sync(self):
        shown = self.style if self.guide is not None else "text"
        self.tools.setVisible(self.guide is not None)
        self.buttons[self.style].setChecked(True)
        self.menu.setCurrentIndex(self.menu.findData(self.style))
        for b in self.zooms:
            b.setVisible(shown in guide_styles)
        self.find_key.setEnabled(shown != "text")  # the reader has its own
        self.stack.setCurrentWidget(self.reader if shown == "text" else self.card if shown == "follow" else self.view)
        if self.isVisible():
            self._fill()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        narrow = event.size().width() < 560
        self.menu.setVisible(narrow)
        for b in self.buttons.values():
            b.setVisible(not narrow)

    def showEvent(self, event):
        super().showEvent(event)
        self._fill()

    def _fill(self):
        """Lay the pages out only when someone looks at them."""
        if not self._stale or self.guide is None or self.style == "text":
            return
        self._stale = False
        if self.style == "follow":
            pic = QPixmap.fromImage(_qimage(self.guide.picture))
            self.follow_picture.setPixmap(pic.scaled(260, 260, Qt.AspectRatioMode.KeepAspectRatio,
                                                     Qt.TransformationMode.SmoothTransformation))
            return
        from ..guide_pages import Pages

        self.view.set_pages(Pages(self.guide, self.style), self._keep)
        self._keep = False


def open_file(path) -> None:
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
