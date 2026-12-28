"""The app window: choose a picture or a 3D model, a few plain settings, Make, then read,
look and save. The work runs on a background thread so the window stays responsive."""

from __future__ import annotations

import shutil
from functools import partial
from pathlib import Path

from PySide6.QtCore import QObject, QSettings, Qt, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QFrame, QLayout, QHBoxLayout, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
                               QRadioButton, QScrollArea, QSizePolicy, QSpinBox, QStackedWidget, QTabWidget,
                               QVBoxLayout, QWidget)

from . import jobs, theme
from .widgets import ChoiceCard, EmptyState, Section, hint, mark, segmented

APP_NAME = "Crochet Pattern Maker"


class Worker(QObject):
    progress = Signal(str)
    live = Signal(object)  # live.Snapshot, a few times a second (3D only)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, settings, watch: bool | None = None):
        super().__init__()
        self.fn, self.settings = fn, settings
        self.watch = None
        if watch if watch is not None else isinstance(settings, jobs.Settings3D):
            from ..live import Watch

            self.watch = Watch(self.live.emit)

    def stop(self):
        """Stop searching and keep the closest pattern so far (3D only)."""
        if self.watch is not None:
            self.watch.stop()

    def run(self):
        try:
            kw = {"watch": self.watch} if self.watch is not None else {}
            out = self.fn(self.settings, log=self.progress.emit, **kw)
        except (ValueError, OSError) as exc:  # the library's own, readable messages
            self.failed.emit(str(exc))
        except Exception as exc:  # anything else: still a message, not a crash
            self.failed.emit(f"Something went wrong: {exc!r}")
        else:
            self.finished.emit(out)


def _file_row(placeholder: str, filt: str, parent) -> tuple[QWidget, QLineEdit]:
    w = QWidget()
    h = QHBoxLayout(w)
    h.setContentsMargins(0, 0, 0, 0)
    h.setSpacing(6)
    edit = QLineEdit()
    edit.setPlaceholderText("Nothing chosen yet")
    edit.setReadOnly(True)
    btn = QPushButton("Browse…")
    btn.setCursor(Qt.CursorShape.PointingHandCursor)

    def pick():
        f, _ = QFileDialog.getOpenFileName(parent, placeholder, edit.text() or str(Path.home()), filt)
        if f:
            edit.setText(f)

    btn.clicked.connect(pick)
    h.addWidget(edit, 1)
    h.addWidget(btn)
    return w, edit


def _gauge_row() -> tuple[QWidget, QCheckBox, QDoubleSpinBox, QDoubleSpinBox]:
    w = QWidget()
    v = QVBoxLayout(w)
    v.setContentsMargins(0, 0, 0, 0)
    v.setSpacing(6)
    own = QCheckBox("I crocheted a test square and measured it")
    own.setToolTip("Crochet a small square with your yarn and hook, count the stitches and rows across 10 cm "
                   "(for corner to corner: tiles) and enter them here. Sizes then match your own tension exactly")
    st, rw = QDoubleSpinBox(), QDoubleSpinBox()
    for sb, suffix in ((st, " stitches"), (rw, " rows")):
        sb.setRange(1, 60)
        sb.setDecimals(1)
        sb.setSuffix(suffix)
        sb.setEnabled(False)
    st.setValue(18)
    rw.setValue(20)
    own.toggled.connect(st.setEnabled)
    own.toggled.connect(rw.setEnabled)
    v.addWidget(own)
    h = QHBoxLayout()
    h.setContentsMargins(24, 0, 0, 0)
    h.addWidget(st)
    h.addWidget(rw)
    h.addWidget(QLabel("in 10 cm"))
    h.addStretch(1)
    v.addLayout(h)
    return w, own, st, rw


def _form() -> QFormLayout:
    f = QFormLayout()
    f.setContentsMargins(0, 0, 0, 0)
    f.setHorizontalSpacing(14)
    f.setVerticalSpacing(9)
    f.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    f.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    f.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
    return f


_CAPTIONS = {"finished": "The model, and the finished toy with all its pieces sewn on",
             "assembly": "Where the pieces go", "colors": "The finished piece in your yarn colours",
             "compare": "The model (grey) and the simulated stuffed piece (blue = close, red = off)",
             "preview": "The simulated stuffed piece", "chart": "The chart", "profile": "Outline: model and simulation"}


def _sentence(text: str) -> str:
    text = text.strip()
    return text[:1].upper() + text[1:] + ("" if text.endswith(".") else ".")


def _caption(p: Path) -> str:
    stem = p.stem
    if "_" in stem:  # pieces/B_colors.png
        letter, kind = stem.split("_", 1)
        return f"Piece {letter}: " + _CAPTIONS.get(kind, kind).lower()
    return _CAPTIONS.get(stem, stem)


class MainWindow(QMainWindow):
    def __init__(self, settings_store: QSettings | None = None):
        super().__init__()
        theme.apply()
        theme.follow_system(on_change=self._theme_changed)
        self.setWindowTitle(APP_NAME)
        self.resize(1280, 840)
        self.setMinimumSize(1000, 640)
        self.settings_store = settings_store or QSettings("crochetgen", "app")
        self.outcome: jobs.Outcome | None = None
        self.thread: QThread | None = None
        self.worker = None
        self._live_piece = None
        self._prepared = None

        root = QWidget()
        lay = QHBoxLayout(root)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self._left(), 0)
        lay.addWidget(self._right(), 1)
        self.setCentralWidget(root)
        self._restore()
        self._update_summaries()

    def _theme_changed(self):
        for w in self.findChildren(QWidget):
            w.update()

    # ---------------------------------------------------------------- left: what to make
    def _left(self) -> QWidget:
        outer = QFrame()
        outer.setObjectName("sidebar")
        outer.setFixedWidth(470)
        ov = QVBoxLayout(outer)
        ov.setContentsMargins(0, 0, 0, 0)
        ov.setSpacing(0)

        head = QWidget()
        hv = QVBoxLayout(head)
        hv.setContentsMargins(22, 20, 22, 12)
        hv.setSpacing(2)
        title = QLabel(APP_NAME)
        title.setObjectName("appTitle")
        sub = QLabel("Turn a picture or a 3D model into a pattern you can crochet.")
        sub.setObjectName("appSubtitle")
        sub.setWordWrap(True)
        hv.addWidget(title)
        hv.addWidget(sub)
        ov.addWidget(head)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        w = QWidget()
        w.setObjectName("sidebarInner")
        v = QVBoxLayout(w)
        v.setContentsMargins(16, 4, 12, 16)
        v.setSpacing(12)
        scroll.setWidget(w)

        what = Section(1, "What would you like to make?")
        self.kind_flat = ChoiceCard("Flat pattern", "A blanket or chart from a picture", "grid")
        self.kind_3d = ChoiceCard("Amigurumi", "A toy from a 3D model or a shape", "ball")
        self.kind_group = QButtonGroup(self)
        row = QHBoxLayout()
        row.setSpacing(10)
        for b in (self.kind_flat, self.kind_3d):
            self.kind_group.addButton(b)
            row.addWidget(b)
        what.add(row)
        self.kind_flat.setChecked(True)
        v.addWidget(what)

        self.piece_section = Section(2, "Your picture")
        self.pages = QStackedWidget()
        self.pages.addWidget(self._page_2d())
        self.pages.addWidget(self._page_3d())
        self.piece_section.add(self.pages)
        v.addWidget(self.piece_section)
        self.pages.currentChanged.connect(self._fit_page)
        self.kind_flat.toggled.connect(self._kind_changed)
        self._fit_page(0)

        self.yarn_section = Section(3, "Yarn and hook", foldable=True, open=False)
        self.yarn_section.add(self._yarn_box())
        v.addWidget(self.yarn_section)
        self.colors_section = Section(4, "Your yarn colours", foldable=True, open=False)
        self.colors_section.add(self._colors_box())
        v.addWidget(self.colors_section)

        self.terms_section = Section(5, "Stitch names and hand", foldable=True, open=False)
        f = _form()
        self.terms = QComboBox()
        self.terms.addItems(["US (single crochet = sc)", "UK (double crochet = dc)"])
        self.hand = QComboBox()
        self.hand.addItems(["Right-handed", "Left-handed"])
        f.addRow("Stitch names", self.terms)
        f.addRow("I crochet", self.hand)
        self.terms_section.add(f)
        v.addWidget(self.terms_section)
        v.addStretch(1)
        ov.addWidget(scroll, 1)

        bar = QFrame()
        bar.setObjectName("actionBar")
        bv = QVBoxLayout(bar)
        bv.setContentsMargins(18, 14, 18, 14)
        bv.setSpacing(8)
        self.make_btn = QPushButton("Make the pattern")
        mark(self.make_btn, primary=True, big=True)
        self.make_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.make_btn.setMinimumHeight(46)
        self.make_btn.setShortcut("Ctrl+Return")
        self.make_btn.setToolTip("Make the pattern (Ctrl+Enter)")
        self.make_btn.clicked.connect(self.make)
        bv.addWidget(self.make_btn)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        bv.addWidget(self.progress)
        self.status = QLabel("Choose what to make, then press the button.")
        self.status.setObjectName("status")
        self.status.setWordWrap(True)
        bv.addWidget(self.status)
        ov.addWidget(bar)

        for sig in (self.yarn_weight.currentIndexChanged, self.fibre.currentIndexChanged,
                    self.strands.currentIndexChanged, self.hook.currentIndexChanged, self.own_swatch.toggled,
                    self.st.valueChanged, self.rw.valueChanged, self.use_mine.toggled, self.terms.currentIndexChanged,
                    self.hand.currentIndexChanged):
            sig.connect(self._update_summaries)
        model = self.color_list.model()
        for sig in (model.rowsInserted, model.rowsRemoved):
            sig.connect(self._update_summaries)
        return outer

    def _kind_changed(self, flat: bool) -> None:
        self.pages.setCurrentIndex(0 if flat else 1)
        self.piece_section.title.setText("Your picture" if flat else "Your model")

    def _update_summaries(self, *_):
        """The one-line summaries of the folded cards."""
        if not hasattr(self, "terms"):
            return
        bits = []
        if self.yarn_weight.currentIndex() > 0:
            bits.append(self.yarn_weight.currentText())
        if self.fibre.currentIndex() > 0:
            bits.append(self.fibre.currentText())
        if self.strands.currentIndex() > 0:
            bits.append(self.strands.currentText())
        if self.hook.currentIndex() > 0:
            bits.append(f"{self.hook.currentText()} hook")
        if self.own_swatch.isChecked():
            bits.append(f"{self.st.value():g} st × {self.rw.value():g} rows")
        self.yarn_section.set_summary(" · ".join(bits) if bits else "Recommended for you. Open to enter your own.")
        n = self.color_list.count()
        self.colors_section.set_summary(
            (f"Only the {n} colour{'s' if n != 1 else ''} you have" if n else "Only yarns you have (add them here)")
            if self.use_mine.isChecked() else "Any colours: the best ones are chosen for you")
        self.terms_section.set_summary(f"{'US' if self.terms.currentIndex() == 0 else 'UK'} terms · "
                                       f"{self.hand.currentText().lower()}")

    def _fit_page(self, index: int) -> None:
        """The settings box is as tall as the page shown, not the tallest page."""
        for i in range(self.pages.count()):
            pol = QSizePolicy.Policy.Preferred if i == index else QSizePolicy.Policy.Ignored
            self.pages.widget(i).setSizePolicy(pol, pol)
        self.pages.adjustSize()

    def _page_2d(self) -> QWidget:
        w = QWidget()
        f = _form()
        w.setLayout(f)
        row, self.picture = _file_row("Choose a picture", jobs.PICTURE_FILES, self)
        f.addRow("Picture", row)
        self.thumb = QLabel()
        self.thumb.setAlignment(Qt.AlignmentFlag.AlignLeft)
        self.thumb.setVisible(False)
        f.addRow("", self.thumb)
        self.picture.textChanged.connect(self._show_thumb)
        self.technique = QComboBox()
        self.technique.addItems(list(jobs.TECHNIQUES))
        f.addRow("Technique", self.technique)
        self.width2d = QDoubleSpinBox()
        self.width2d.setRange(5, 400)
        self.width2d.setValue(60)
        self.width2d.setSuffix(" cm wide")
        f.addRow("Size", self.width2d)
        self.colors2d = QSpinBox()
        self.colors2d.setRange(2, 16)
        self.colors2d.setValue(6)
        self.colors2d.setSuffix(" colours at most")
        f.addRow("Colours", self.colors2d)
        self.style2d = QComboBox()
        self.style2d.addItems(list(jobs.STYLES))
        self.style2d.setToolTip("Drawing: every clearly different colour gets a yarn and stays inside the lines.\n"
                                "Photo: the shading becomes clean areas of colour.\n"
                                "The report says which of the two the program saw.")
        f.addRow("Picture type", self.style2d)
        self.smooth2d = QCheckBox("Smooth the edges")
        self.smooth2d.setToolTip("Rows of hdc; along outlines some stitches are dc (taller) or sc (shorter)\n"
                                 "so curves and slopes look less like stairs. The chart marks them.")
        f.addRow("Edges", self.smooth2d)
        self._form2d = f

        def technique(t):
            graphgan = jobs.TECHNIQUES.get(t) == "graphgan"
            self.smooth2d.setEnabled(graphgan)
            f.setRowVisible(self.smooth2d, graphgan)

        self.technique.currentTextChanged.connect(technique)
        technique(self.technique.currentText())
        return w

    def _show_thumb(self, path: str) -> None:
        pix = QPixmap(path) if path else QPixmap()
        if pix.isNull():
            self.thumb.clear()
            self.thumb.setVisible(False)
            return
        pix = pix.scaled(260, 110, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self.thumb.setPixmap(pix)
        self.thumb.setVisible(True)

    def _page_3d(self) -> QWidget:
        w = QWidget()
        outer = QVBoxLayout(w)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(8)
        f = _form()
        outer.addLayout(f)
        self.src_model = QRadioButton("3D model file")
        self.src_shape = QRadioButton("Simple shape")
        self.src_model.setChecked(True)
        self.src_group = QButtonGroup(self)
        f.addRow("Start from", segmented([self.src_model, self.src_shape], self.src_group))
        self.model_row, self.model = _file_row("Choose a 3D model", jobs.MODEL_FILES, self)
        self.model_row.setToolTip("A 3D model file: STL, OBJ, PLY, GLB or 3MF, for example from a 3D printing site")
        f.addRow("Model", self.model_row)
        self.shape = QComboBox()
        self.shape.addItems(list(jobs.SHAPES))
        self.shape.setEnabled(False)
        f.addRow("Shape", self.shape)

        def source(on):
            self.model_row.setEnabled(on)
            self.shape.setEnabled(not on)
            f.setRowVisible(self.model_row, on)
            f.setRowVisible(self.shape, not on)
            f.setRowVisible(self.prepare3d, on)

        self.height3d = QDoubleSpinBox()
        self.height3d.setRange(2, 100)
        self.height3d.setValue(10)
        self.height3d.setSuffix(" cm tall (longest side)")
        f.addRow("Size", self.height3d)
        self.stitch_size = QComboBox()
        self.stitch_size.addItems(list(jobs.STITCH_SIZES))
        f.addRow("Stitch size", self.stitch_size)
        self.effort = QComboBox()
        self.effort.addItems(list(jobs.EFFORTS))
        self.effort.setCurrentIndex(1)
        f.addRow("Accuracy", self.effort)
        self.colors3d = QComboBox()
        self.colors3d.addItems(["As in the model", "One colour (ignore the model's colours)"]
                               + [f"{n} colours at most" for n in range(2, 9)])
        f.addRow("Colours", self.colors3d)
        self.prepare3d = QComboBox()
        self.prepare3d.addItems(list(jobs.PREPARE))
        self.prepare3d.setToolTip("Before the pattern is made, the model is rebuilt the way it will be crocheted:\n"
                                  "loose parts joined, parts too thin to crochet made fuller, tiny details\n"
                                  "smoothed, and legs, tail and ears found as separate pieces. You see it first.")
        f.addRow("Prepare", self.prepare3d)
        self.src_model.toggled.connect(self.prepare3d.setEnabled)

        more_btn = QPushButton("More options ▸")
        mark(more_btn, flat=True)
        more_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        more = QWidget()
        mf = _form()
        more.setLayout(mf)
        self.stuffing = QComboBox()
        self.stuffing.addItem("Classic", None)
        for level in ("light", "regular", "firm"):
            self.stuffing.addItem(f"Yarn model • {level} stuffing", level)
        self.stuffing.setToolTip("The experimental yarn model lets pressure change with volume. "
                                 "Firmness is approximate. Test it with your own yarn and filling.")
        mf.addRow("Simulation", self.stuffing)
        self.short_rows = QCheckBox("Try short rows for bends (experimental)")
        self.short_rows.setToolTip("Tests extra pairs of turns and compares the sewn shapes. Takes longer. "
                                   "For a file with colours, choose One colour above.")
        self.short_rows.setEnabled(self.src_model.isChecked())
        self.src_model.toggled.connect(self.short_rows.setEnabled)
        mf.addRow(self.short_rows)
        more.setVisible(False)

        def toggle_more():
            on = not more.isVisible()
            more.setVisible(on)
            more_btn.setText("Fewer options ▾" if on else "More options ▸")

        more_btn.clicked.connect(toggle_more)
        row = QHBoxLayout()
        row.addWidget(more_btn)
        row.addStretch(1)
        outer.addLayout(row)
        outer.addWidget(more)
        outer.addWidget(hint("Arms, legs and ears are made as separate pieces, and the pattern says where to "
                             "sew each one."))
        self.src_model.toggled.connect(source)
        source(self.src_model.isChecked())
        return w

    def _yarn_box(self) -> QWidget:
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(10)
        v.addWidget(hint("Fill in what you have. Anything left on <i>Recommend for me</i> is chosen for you, and "
                         "the result says why, how much yarn to buy, and warns if the hook would leave gaps.",
                         rich=True))
        f = _form()
        v.addLayout(f)
        self.yarn_weight = QComboBox()
        self.yarn_weight.addItems(list(jobs.YARN_WEIGHTS))
        self.yarn_weight.setToolTip("The thickness on the yarn label (the number 0-7 is the symbol in a ball of yarn)")
        f.addRow("Thickness", self.yarn_weight)
        self.fibre = QComboBox()
        self.fibre.addItems(list(jobs.FIBRES))
        f.addRow("Fibre", self.fibre)
        self.strands = QComboBox()
        self.strands.addItems(list(jobs.STRANDS))
        self.strands.setToolTip("Holding 2 or 3 strands together makes thin yarn work up like thicker yarn")
        f.addRow("Strands", self.strands)
        self.hook = QComboBox()
        self.hook.addItems(list(jobs.hooks()))
        f.addRow("Hook", self.hook)
        ball = QWidget()
        h = QHBoxLayout(ball)
        h.setContentsMargins(0, 0, 0, 0)
        self.ball_g = QSpinBox()
        self.ball_g.setRange(5, 2000)
        self.ball_g.setValue(100)
        self.ball_g.setSuffix(" g")
        self.ball_m = QSpinBox()
        self.ball_m.setRange(0, 5000)
        self.ball_m.setSpecialValueText("length unknown")
        self.ball_m.setSuffix(" m")
        h.addWidget(self.ball_g, 1)
        h.addWidget(self.ball_m, 1)
        ball.setToolTip("From the yarn label: how much one ball or skein weighs, and how long it is")
        f.addRow("One ball", ball)
        g, self.own_swatch, self.st, self.rw = _gauge_row()
        v.addWidget(g)
        for sig in (self.yarn_weight.currentIndexChanged, self.hook.currentIndexChanged, self.own_swatch.toggled):
            sig.connect(self._stitch_size_matters)
        self._stitch_size_matters()
        return box

    def _stitch_size_matters(self, *_):
        """The stitch size setting picks the yarn and hook; someone who chose those has chosen it."""
        free = (self.yarn_weight.currentIndex() == 0 and self.hook.currentIndex() == 0
                and not self.own_swatch.isChecked())
        self.stitch_size.setEnabled(free)
        self.stitch_size.setToolTip(
            "Smaller stitches follow the model more closely, above all its thin parts, but there are more\n"
            "of them to make. The yarn and hook are recommended to match." if free else
            "Your yarn, hook or swatch decides the stitch size. Set the yarn thickness and the hook\n"
            "to 'Recommend for me' to choose it here.")

    def _colors_box(self) -> QWidget:
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(8)
        self.use_mine = QCheckBox("Only use yarn colours I have")
        v.addWidget(self.use_mine)
        self.color_list = QListWidget()
        self.color_list.setMaximumHeight(130)
        self.color_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        v.addWidget(self.color_list)
        bar = QHBoxLayout()
        add, remove, load = QPushButton("Add colour…"), QPushButton("Remove"), QPushButton("Load a list…")
        add.clicked.connect(self._pick_color)
        remove.clicked.connect(lambda: [self.color_list.takeItem(self.color_list.row(i))
                                        for i in self.color_list.selectedItems()])
        load.clicked.connect(self._load_colors)
        for b in (add, remove, load):
            bar.addWidget(b)
        bar.addStretch(1)
        v.addLayout(bar)
        v.addWidget(hint("The pattern picks the best of your colours. The result also shows the ideal colours "
                         "for the piece, and which one yarn to add for a closer match."))
        for wdg in (self.color_list, add, remove, load):
            wdg.setEnabled(False)
            self.use_mine.toggled.connect(wdg.setEnabled)
        return box

    def add_color(self, name: str, hex_: str) -> None:
        from PySide6.QtGui import QColor, QIcon

        pix = QPixmap(16, 16)
        pix.fill(QColor(hex_))
        item = QListWidgetItem(QIcon(pix), f"{name}  {hex_}")
        item.setData(Qt.ItemDataRole.UserRole, (name, hex_))
        self.color_list.addItem(item)

    def my_colors(self) -> list[tuple[str, str]]:
        return [tuple(self.color_list.item(i).data(Qt.ItemDataRole.UserRole)) for i in range(self.color_list.count())]

    def _pick_color(self):
        from PySide6.QtWidgets import QColorDialog, QInputDialog

        c = QColorDialog.getColor(parent=self, title="Pick the colour of your yarn")
        if not c.isValid():
            return
        name, ok = QInputDialog.getText(self, APP_NAME, "Name of this yarn (for example Cream):")
        if ok:
            self.add_color(name.strip() or c.name(), c.name())

    def _load_colors(self):
        f, _ = QFileDialog.getOpenFileName(self, "A list of your yarns", str(Path.home()), "Text files (*.txt)")
        if not f:
            return
        try:
            yarns = jobs._yarns(f)
        except (ValueError, OSError) as exc:
            QMessageBox.information(self, APP_NAME, str(exc))
            return
        from ..color import to_hex

        for y in yarns:
            self.add_color(y.name, to_hex(y.rgb))

    # ---------------------------------------------------------------- right: the result
    def _right(self) -> QWidget:
        w = QWidget()
        w.setObjectName("results")
        v = QVBoxLayout(w)
        v.setContentsMargins(18, 14, 18, 18)
        self.results_stack = QStackedWidget()
        self.empty_state = EmptyState()
        self.results_stack.addWidget(self.empty_state)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(False)
        self.results_stack.addWidget(self.tabs)
        self.pattern_view = QPlainTextEdit()
        self.pattern_view.setReadOnly(True)
        self.pattern_view.setFont(theme.mono_font())
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self.scroll = scroll
        self._new_pictures()
        self.report_view = QPlainTextEdit()
        self.report_view.setReadOnly(True)
        self.report_view.setFont(theme.mono_font())
        from .liveview import LivePanel

        self.live_panel = LivePanel()  # its tab is shown only while a 3D pattern is being made
        self.live_panel.stop_requested.connect(self.stop)
        from .liveview import CheckPanel

        self.check_panel = CheckPanel()  # shown when a model file has been prepared, to approve
        self.check_panel.accepted.connect(self.make_from_check)
        self.check_panel.rejected.connect(self.back_from_check)
        from .liveview import FinishedPanel

        self.finished_panel = FinishedPanel()  # shown with the result of a 3D model
        from .paintview import PaintPanel

        self.paint_panel = PaintPanel()  # shown with a flat pattern: recolour its chart by hand
        self.paint_panel.changed.connect(self._painted)
        self.paint_panel.settings_changed.connect(self._remember_overlay)
        self._paint_stale = False  # the chart was recoloured since the pictures and PDF were written
        self.tabs.addTab(self.pattern_view, "Pattern")
        self.tabs.addTab(scroll, "Pictures")
        self.tabs.addTab(self.report_view, "Yarn and accuracy")
        self.tabs.currentChanged.connect(self._tab_changed)
        self.results_head = QWidget()
        bar = QHBoxLayout(self.results_head)
        bar.setContentsMargins(4, 0, 0, 8)
        bar.setSpacing(8)
        self.results_title = QLabel("Your pattern")
        self.results_title.setObjectName("resultsTitle")
        bar.addWidget(self.results_title)
        bar.addStretch(1)
        self.pdf_btn = QPushButton("Open the PDF")
        mark(self.pdf_btn, primary=True)
        self.pdf_btn.setToolTip("The pattern, chart and pictures, ready to print")
        self.save_btn = QPushButton("Save all files…")
        self.save_btn.setToolTip("Copy the pattern, PDF and pictures into a folder you choose")
        for b in (self.save_btn, self.pdf_btn):
            b.setEnabled(False)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            bar.addWidget(b)
        self.results_head.setVisible(False)
        v.addWidget(self.results_head)
        v.addWidget(self.results_stack, 1)
        self.pdf_btn.clicked.connect(self.open_pdf)
        self.save_btn.clicked.connect(self.save)
        return w

    def _show_results(self, on: bool = True) -> None:
        """The tabs with the result, or the welcome page while there is nothing to show."""
        self.results_stack.setCurrentWidget(self.tabs if on else self.empty_state)
        self.results_head.setVisible(on)

    # ---------------------------------------------------------------- actions
    def yarn_setup(self):
        from ..yarn import YarnSetup

        return YarnSetup(weight=jobs.YARN_WEIGHTS[self.yarn_weight.currentText()],
                         fibre=jobs.FIBRES[self.fibre.currentText()],
                         strands=jobs.STRANDS[self.strands.currentText()],
                         hook_mm=jobs.hooks()[self.hook.currentText()],
                         ball_g=float(self.ball_g.value()), ball_m=float(self.ball_m.value()) or None)

    def gather(self):
        """The settings as the job needs them, or an error message for the person."""
        terms = "US" if self.terms.currentIndex() == 0 else "UK"
        hand = "right" if self.hand.currentIndex() == 0 else "left"
        gauge = (self.st.value(), self.rw.value()) if self.own_swatch.isChecked() else None
        mine = self.my_colors() if self.use_mine.isChecked() else None
        if self.use_mine.isChecked() and not mine:
            return None, "Add your yarn colours first (Add colour…), or untick 'Only use yarn colours I have'."
        if self.kind_flat.isChecked():
            if not self.picture.text():
                return None, "Choose a picture first."
            s = jobs.Settings2D(picture=self.picture.text(), technique=jobs.TECHNIQUES[self.technique.currentText()],
                                width_cm=self.width2d.value(), colors=self.colors2d.value(), gauge=gauge,
                                terms=terms, hand=hand, yarn=self.yarn_setup(), my_colors=mine,
                                style=jobs.STYLES[self.style2d.currentText()],
                                smooth_edges=self.smooth2d.isChecked() and self.smooth2d.isEnabled())
            return (jobs.run_2d, s), None
        if self.src_model.isChecked() and not self.model.text():
            return None, "Choose a 3D model file first (or pick a simple shape)."
        ci = self.colors3d.currentIndex()
        colors = None if ci == 0 else 0 if ci == 1 else ci
        s = jobs.Settings3D(model=self.model.text() if self.src_model.isChecked() else None,
                            shape=jobs.SHAPES[self.shape.currentText()], height_cm=self.height3d.value(),
                            gauge=gauge, effort=jobs.EFFORTS[self.effort.currentText()], colors=colors,
                            short_rows=self.src_model.isChecked() and self.short_rows.isChecked(),
                            stuffing=self.stuffing.currentData(),
                            terms=terms, hand=hand, yarn=self.yarn_setup(), my_colors=mine,
                            stitch_size=jobs.STITCH_SIZES[self.stitch_size.currentText()],
                            prepare=jobs.PREPARE[self.prepare3d.currentText()] if self.src_model.isChecked() else "off")
        return (jobs.run_3d, s), None

    def make(self):
        job, problem = self.gather()
        if problem:
            QMessageBox.information(self, APP_NAME, problem)
            return
        self._remember()
        fn, settings = job
        self._close_check()
        if isinstance(settings, jobs.Settings3D) and settings.model and settings.prepare != "off":
            # first rebuild the model for crochet and show it, then make the pattern once approved
            self._start(jobs.prepare_3d, settings, self.show_check, watch=False)
            return
        self._start(fn, settings, self.show_outcome)

    def _start(self, fn, settings, done, watch: bool | None = None):
        self.make_btn.setEnabled(False)
        self.progress.setRange(0, 0)  # busy
        self.status.setText("Working… you can leave this window open.")
        self.thread = QThread()
        self.worker = Worker(fn, settings, watch)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.status.setText)
        if self.worker.watch is not None:
            self.live_panel.reset()
            self.tabs.insertTab(0, self.live_panel, "Watch it work")
            self.tabs.setCurrentIndex(0)
            self.results_title.setText("Making your pattern…")
            self._show_results()
            self.worker.live.connect(self.show_live)
        self.worker.finished.connect(done)
        self.worker.failed.connect(self.show_error)
        for sig in (self.worker.finished, self.worker.failed):
            sig.connect(self.thread.quit)
        self.thread.start()

    def show_check(self, prepared):
        """The model rebuilt for crochet, in its pieces: make the pattern from it, or go back."""
        self._done()
        self._prepared = (self.worker.settings, prepared)
        self.check_panel.show_prepared(prepared)
        self.tabs.insertTab(0, self.check_panel, "Check the model")
        self.tabs.setCurrentIndex(0)
        self.results_title.setText("Check the model")
        self._show_results()
        self.status.setText("Check how the model will be crocheted, then press 'Looks good: make the pattern'.")

    def _close_check(self):
        i = self.tabs.indexOf(self.check_panel)
        if i >= 0:
            self.tabs.removeTab(i)

    def make_from_check(self):
        if self._prepared is None:
            return
        settings, prepared = self._prepared
        self._prepared = None
        self._close_check()
        self._start(partial(jobs.run_3d, prepared=prepared), settings, self.show_outcome, watch=True)

    def back_from_check(self):
        self._prepared = None
        self._close_check()
        self.tabs.setCurrentIndex(0)
        self._show_results(self.outcome is not None)
        self.status.setText("Change the settings on the left, then press 'Make the pattern' again.")

    def show_live(self, snap):
        if self.tabs.indexOf(self.live_panel) < 0:  # a late update after the job ended
            return
        self.live_panel.show_snapshot(snap)
        frac = snap.fraction
        if frac is not None:
            if self.progress.maximum() != 1000 or snap.piece != self._live_piece:
                self.progress.setRange(0, 1000)
                self.progress.setValue(0)
                self._live_piece = snap.piece
            self.progress.setValue(max(self.progress.value(), int(1000 * frac)))  # never backwards

    def stop(self):
        if self.worker is not None and self.thread is not None and self.thread.isRunning():
            self.worker.stop()
            self.status.setText("Stopping: finishing the patterns being tested right now, then keeping "
                                "the closest one.")

    def _close_finished(self):
        i = self.tabs.indexOf(self.finished_panel)
        if i >= 0:
            self.tabs.removeTab(i)

    def _done(self):
        self.make_btn.setEnabled(True)
        i = self.tabs.indexOf(self.live_panel)
        if i >= 0:
            self.tabs.removeTab(i)
        self.progress.setRange(0, 1)
        self.progress.setValue(1)

    def show_error(self, msg: str):
        self._done()
        self.progress.setValue(0)
        self.status.setText("It did not work. See the message.")
        self._show_results(self.outcome is not None)
        QMessageBox.warning(self, APP_NAME, msg)

    def show_outcome(self, out: jobs.Outcome):
        self._done()
        self.outcome = out
        self._paint_stale = False
        self.pattern_view.setPlainText(out.pattern_text)
        self.report_view.setPlainText(out.report)
        self._show_pictures(out)
        self._close_finished()
        self._close_paint()
        show = 0
        if out.finished is not None:
            self.finished_panel.show_finished(out.finished)
            self.tabs.insertTab(1, self.finished_panel, "Finished toy")
            show = 1
        if getattr(out.result, "job", None) is not None:
            self.paint_panel.show_chart(out.result.chart, self.picture.text() or None,
                                        square=out.result.job.technique == "c2c")
            self.tabs.insertTab(1, self.paint_panel, "Paint the chart")
        self.pdf_btn.setEnabled(out.pdf is not None)
        self.save_btn.setEnabled(True)
        self.tabs.setCurrentIndex(show)
        src = (self.picture.text() if getattr(out.result, "job", None) is not None
               else self.model.text() if self.src_model.isChecked() else self.shape.currentText())
        self.results_title.setText(f"Your pattern: {Path(src).stem}" if src else "Your pattern")
        self._show_results()
        self.status.setText("Done. Read the pattern, look at the pictures, then save the files.")
        if getattr(out.result, "job", None) is not None:
            self.status.setText("Done. Read the pattern, fine-tune the colours under 'Paint the chart', "
                                "then save the files.")
        if getattr(out, "stopped_early", False):
            self.status.setText("Stopped early, as you asked: this is the closest pattern found until then.")
        if out.alerts:
            self.status.setText("Done, but part of the model was missing and had to be guessed. See the message.")
            QMessageBox.warning(self, APP_NAME, "\n\n".join(_sentence(a) for a in out.alerts))

    def _show_pictures(self, out: jobs.Outcome):
        self._new_pictures()
        width = max(400, self.scroll.viewport().width() - 60)
        for p in out.pictures:
            cap = QLabel(_caption(p))
            cap.setObjectName("pictureCaption")
            cap.setWordWrap(True)
            img = QLabel()
            pix = QPixmap(str(p))
            if pix.width() > width:
                pix = pix.scaledToWidth(width, Qt.TransformationMode.SmoothTransformation)
            img.setPixmap(pix)
            img.setFixedSize(pix.size())
            self.pictures_lay.addWidget(cap)
            self.pictures_lay.addWidget(img, 0, Qt.AlignmentFlag.AlignHCenter)
            self.pictures_lay.addSpacing(10)
        self.pictures_lay.addStretch(1)

    # ---------------------------------------------------------------- recolouring a flat chart
    def _close_paint(self):
        i = self.tabs.indexOf(self.paint_panel)
        if i >= 0:
            self.tabs.removeTab(i)

    def _painted(self):
        """After a stroke: the pattern and report at once; pictures and PDF when they are looked at."""
        if self.outcome is None or self.paint_panel.painter is None:
            return
        try:
            self.outcome = jobs.repaint_2d(self.outcome, self.paint_panel.painter, files=False)
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        self._paint_stale = True
        for view, text in ((self.pattern_view, self.outcome.pattern_text), (self.report_view, self.outcome.report)):
            pos = view.verticalScrollBar().value()
            view.setPlainText(text)
            view.verticalScrollBar().setValue(pos)
        self.status.setText("Chart recoloured: the pattern and yarn amounts are updated.")

    def write_painted(self):
        """Make the chart pictures and the PDF again for the recoloured chart."""
        if not self._paint_stale or self.outcome is None:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.outcome = jobs.repaint_2d(self.outcome, self.paint_panel.painter, files=True)
        finally:
            QApplication.restoreOverrideCursor()
        self._paint_stale = False
        self._show_pictures(self.outcome)

    def _tab_changed(self, i: int):
        if self.tabs.widget(i) is self.scroll:
            self.write_painted()

    def _new_pictures(self):
        self.pictures = QWidget()
        self.pictures.setObjectName("pictures")
        self.pictures_lay = QVBoxLayout(self.pictures)
        self.pictures_lay.setContentsMargins(24, 16, 24, 24)
        self.pictures_lay.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        self.scroll.setWidget(self.pictures)  # the old one is deleted with it

    def open_pdf(self):
        self.write_painted()
        if self.outcome and self.outcome.pdf:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.outcome.pdf)))

    def _name(self) -> str:
        """What the pattern is of: the picture's or model's file name, or the shape."""
        return Path(self.picture.text() or self.model.text() or self.shape.currentText()).stem or "pattern"

    def save(self, folder: str | None = None):
        if not self.outcome:
            return
        self.write_painted()
        if not folder:
            folder = QFileDialog.getExistingDirectory(self, "Save the pattern files in", str(Path.home()))
        if not folder:
            return
        stem = self._name()
        dest = Path(folder) / f"{stem} pattern"
        i = 2
        while dest.exists():
            dest = Path(folder) / f"{stem} pattern {i}"
            i += 1
        shutil.copytree(self.outcome.folder, dest)
        self.status.setText(f"Saved in {dest}")
        return dest

    # ---------------------------------------------------------------- remembering settings
    def _widgets(self):
        return {"technique": self.technique, "width2d": self.width2d, "colors2d": self.colors2d,
                "picture_type": self.style2d, "smooth2d": self.smooth2d,
                "height3d": self.height3d, "effort": self.effort, "stitch_size": self.stitch_size, "prepare3d": self.prepare3d, "terms": self.terms, "hand": self.hand,
                "short_rows": self.short_rows, "stuffing": self.stuffing, "st": self.st, "rw": self.rw,
                "own_swatch": self.own_swatch, "colors3d": self.colors3d,
                "yarn_weight": self.yarn_weight, "fibre": self.fibre, "strands": self.strands, "hook": self.hook,
                "ball_g": self.ball_g, "ball_m": self.ball_m, "use_mine": self.use_mine}

    def _remember_overlay(self):
        if getattr(self, "_restoring", False):
            return
        self.settings_store.setValue("overlay", self.paint_panel.show_picture.isChecked())
        self.settings_store.setValue("overlay_strength", self.paint_panel.picture_strength.value())

    def _remember(self):
        s = self.settings_store
        for k, wdg in self._widgets().items():
            if isinstance(wdg, QComboBox):
                s.setValue(k, wdg.currentIndex())
            elif isinstance(wdg, QCheckBox):
                s.setValue(k, wdg.isChecked())
            else:
                s.setValue(k, wdg.value())
        s.setValue("kind3d", self.kind_3d.isChecked())
        s.setValue("my_colors", ";".join(f"{n}|{h}" for n, h in self.my_colors()))

    def _restore(self):
        s = self.settings_store
        for k, wdg in self._widgets().items():
            val = s.value(k)
            if val is None:
                continue
            try:
                if isinstance(wdg, QComboBox):
                    wdg.setCurrentIndex(int(val))
                elif isinstance(wdg, QCheckBox):
                    wdg.setChecked(val in (True, "true", "1"))
                elif isinstance(wdg, QSpinBox):
                    wdg.setValue(int(float(val)))
                else:
                    wdg.setValue(float(val))
            except (TypeError, ValueError):
                pass
        self._restoring = True
        try:
            self.paint_panel.picture_strength.setValue(int(s.value("overlay_strength", 45)))
        except (TypeError, ValueError):
            pass
        self.paint_panel.show_picture.setChecked(s.value("overlay") in (True, "true"))
        self._restoring = False
        if s.value("kind3d") in (True, "true"):
            self.kind_3d.setChecked(True)
        for part in str(s.value("my_colors") or "").split(";"):
            name, _, hx = part.partition("|")
            if hx.startswith("#"):
                self.add_color(name, hx)
