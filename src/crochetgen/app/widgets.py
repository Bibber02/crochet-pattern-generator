"""Reusable controls for the properties panel and pattern reader."""

import re
from pathlib import Path

from PySide6.QtCore import QElapsedTimer, QEvent, Qt, QTimer, Signal
from PySide6.QtGui import (QColor, QFont, QFontDatabase, QKeySequence, QShortcut, QSyntaxHighlighter,
                           QTextCursor, QTextDocument)
from PySide6.QtWidgets import (QAbstractSpinBox, QApplication, QComboBox, QFormLayout, QHBoxLayout,
                               QLabel, QLineEdit, QPlainTextEdit, QPushButton, QSizePolicy, QVBoxLayout,
                               QWidget)

from .theme import ACCENT, MUTED, button, icon


def stack(widget, space=0):
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(space)
    return layout


def bar(name="", margin=0):
    w = QWidget()
    w.setObjectName(name)
    row = QHBoxLayout(w)
    row.setContentsMargins(margin, margin // 2, margin, margin // 2)
    row.setSpacing(6)
    return w, row


class JobStrip(QWidget):
    """The job stays visible even when the user switches workspace or hides Properties."""

    def __init__(self):
        super().__init__()
        self.setObjectName("job")
        row = QHBoxLayout(self)
        row.setContentsMargins(12, 4, 12, 4)
        row.setSpacing(14)
        self.mode = QLabel()
        self.mode.setObjectName("jobMode")
        self.stage = QLabel()
        self.stage.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.detail = QLabel()
        self.clock = QLabel()
        self.clock.setObjectName("subtle")
        self.clock.setToolTip("Elapsed time for this job")
        for label in (self.mode, self.stage, self.detail, self.clock):
            label.setTextFormat(Qt.TextFormat.PlainText)
            row.addWidget(label, int(label is self.stage))
        self.jump = button("Show progress", "panel", "Return to the running job")
        row.addWidget(self.jump)
        self.setMinimumHeight(self.jump.sizeHint().height() + 8)
        self.elapsed = QElapsedTimer()
        self.timer = QTimer(self)
        self.timer.setInterval(1000)
        self.timer.timeout.connect(self._tick)
        self.hide()

    def start(self, title):
        self.mode.setText(title)
        self.set_stage("Starting…")
        self.detail.clear()
        self.elapsed.start()
        self._tick()
        self.timer.start()
        self.show()

    def _tick(self):
        minutes, seconds = divmod(self.elapsed.elapsed() // 1000, 60)
        self.clock.setText(f"{minutes:02d}:{seconds:02d}")

    def set_stage(self, text):
        self.stage.setText(text)
        self.stage.setToolTip(text)

    def finish(self):
        self.timer.stop()
        self.hide()


def form(widget):
    layout = QFormLayout(widget)
    layout.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
    layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    layout.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    layout.setContentsMargins(14, 12, 14, 14)
    layout.setVerticalSpacing(7)
    layout.setHorizontalSpacing(8)
    return layout


def choices(items, names=None):
    """Use short menu labels, keeping explanations and job values on the item."""
    combo = QComboBox()
    for label, key in items.items():
        combo.addItem(names[key] if names else label, key)
        combo.setItemData(combo.count() - 1, label, Qt.ItemDataRole.ToolTipRole)
    return combo


class FileField(QWidget):
    """Show just the name, keeping the full file path for the job and tooltip."""

    textChanged = Signal(str)

    def __init__(self, title, browse):
        super().__init__()
        self.path = ""
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.name = QLineEdit()
        self.name.setReadOnly(True)
        self.name.setPlaceholderText(title)
        self.name.setAccessibleName(title)
        pick = button("", "folder", title)
        pick.clicked.connect(browse)
        self.setFocusProxy(pick)
        row.addWidget(self.name, 1)
        row.addWidget(pick)

    def text(self):
        return self.path

    def setText(self, path):
        self.path = path
        self.name.setText(Path(path).name)
        self.name.setToolTip(path)
        self.textChanged.emit(path)


class Properties(QWidget):
    """Scroll past fields without accidentally changing them with the mouse wheel."""

    def prepare_fields(self):
        for layout in self.findChildren(QFormLayout):
            for i in range(layout.rowCount()):
                item = layout.itemAt(i, QFormLayout.ItemRole.LabelRole)
                if item and isinstance(item.widget(), QLabel):
                    item.widget().setMinimumWidth(100)
                    field = layout.itemAt(i, QFormLayout.ItemRole.FieldRole).widget()
                    item.widget().setBuddy(field)
                    field.setAccessibleName(item.widget().text())
        for w in self.findChildren(QWidget):
            if isinstance(w, (QComboBox, QAbstractSpinBox)):
                w.installEventFilter(self)
                if isinstance(w, QAbstractSpinBox):
                    w.setMinimumHeight(29)
                    w.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.PlusMinus)
                    w.lineEdit().setTextMargins(5, 0, 3, 0)
                w.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
                w.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
                if isinstance(w, QComboBox):
                    w.view().setMinimumWidth(w.sizeHint().width())

    def eventFilter(self, widget, event):
        if event.type() == QEvent.Type.Wheel and not widget.hasFocus():
            event.ignore()
            return True
        return super().eventFilter(widget, event)


class Section(QWidget):
    def __init__(self, name, body, expanded=True):
        super().__init__()
        layout = stack(self)
        self.toggle = QPushButton(name)
        self.toggle.setObjectName("section")
        self.toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.toggle.setCheckable(True)
        layout.addWidget(self.toggle)
        layout.addWidget(body)
        self.toggle.toggled.connect(body.setVisible)
        self.toggle.toggled.connect(self._arrow)
        self.toggle.setChecked(expanded)
        body.setVisible(expanded)
        self._arrow(expanded)

    def _arrow(self, expanded):
        self.toggle.setIcon(icon("down" if expanded else "next", MUTED))


class _Highlight(QSyntaxHighlighter):
    def highlightBlock(self, text):
        heading = re.match(r"^[^:]{1,25}:", text)
        if heading:
            self.setFormat(0, heading.end(), QColor(ACCENT))
        for match in re.finditer(r"\[[A-Z]+\]|\(\d+\)$", text):
            self.setFormat(match.start(), len(match[0]), QColor("#87c9e7"))


class Reader(QWidget):
    def __init__(self, pattern=False):
        super().__init__()
        layout = stack(self)
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.document().setDocumentMargin(14)
        if pattern:
            font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
            font.setStyleHint(QFont.StyleHint.Monospace)
            font.setPointSizeF(11)
            self.text.setFont(font)
        self.highlighter = _Highlight(self.text.document())
        layout.addWidget(self.text)
        tools, row = bar("tools", 10)
        self.find = QLineEdit()
        self.find.setPlaceholderText("Find in pattern" if pattern else "Find in report")
        self.find.setClearButtonEnabled(True)
        self.find.setAccessibleName(self.find.placeholderText())
        self.find.returnPressed.connect(self._next)
        self.feedback = QLabel()
        self.feedback.setObjectName("hint")
        self.find.textChanged.connect(self.feedback.clear)
        row.addWidget(self.find)
        row.addWidget(self.feedback)
        for title, symbol, tip, action in (
            ("", "back", "Previous match", lambda: self._next(True)),
            ("", "next", "Next match · Enter", self._next),
            ("", "minus", "Smaller text", lambda: self.text.zoomOut()),
            ("", "plus", "Larger text", lambda: self.text.zoomIn()),
            ("Copy all", "copy", "Copy all text", lambda: QApplication.clipboard().setText(self.text.toPlainText())),
        ):
            b = button(title, symbol, tip)
            b.setFlat(True)
            b.clicked.connect(action)
            row.addWidget(b)
        layout.addWidget(tools)
        QShortcut(QKeySequence.StandardKey.Find, self, self._focus_find)

    def _focus_find(self):
        self.find.setFocus()
        self.find.selectAll()

    def _next(self, backwards=False):
        term = self.find.text()
        if not term:
            self._focus_find()
            return
        flags = QTextDocument.FindFlag.FindBackward if backwards else QTextDocument.FindFlag(0)
        if not self.text.find(term, flags):
            previous = self.text.textCursor()
            self.text.moveCursor(QTextCursor.MoveOperation.End if backwards else QTextCursor.MoveOperation.Start)
            if not self.text.find(term, flags):
                self.text.setTextCursor(previous)
                self.find.selectAll()
                self.feedback.setText("No match")
