"""Crochet Pattern Maker's workspace and background job lifecycle."""

from __future__ import annotations

import shutil
from functools import partial
from pathlib import Path

from PySide6.QtCore import QObject, QSettings, QSize, QTemporaryDir, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
                               QLabel, QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
                               QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSpinBox, QSplitter,
                               QStackedWidget, QTabWidget, QVBoxLayout, QWidget)

from ..color import to_hex
from . import jobs
from .liveview import CheckPanel, FinishedPanel, LivePanel
from .paintview import PaintPanel
from .patternview import PatternPane, open_file
from .preview import Gallery, ImageView, Source, sample
from .theme import ACCENT, apply_theme, button, icon, logo
from .widgets import FileField, JobStrip, Properties, Reader, Section, bar, choices, form, stack
from .yarncolors import YarnDelegate, ask_yarn, yarn_icon

APP_NAME = "Crochet Pattern Maker"
PICTURES = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}
MODELS = {".stl", ".obj", ".ply", ".glb", ".gltf", ".off"}


class Worker(QObject):
    progress = Signal(str)
    chart_progress = Signal(object, object)  # Stage2D, read-only chart when available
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
            if isinstance(self.settings, jobs.Settings2D):
                kw["on_progress"] = self.chart_progress.emit
            out = self.fn(self.settings, log=self.progress.emit, **kw)
        except (ValueError, OSError) as exc:  # the library's own, readable messages
            self.failed.emit(str(exc))
        except Exception as exc:  # anything else: still a message, not a crash
            self.failed.emit(f"Something went wrong: {exc!r}")
        else:
            self.finished.emit(out)


def _size(low, high, value):
    field = QDoubleSpinBox()
    field.setRange(low, high)
    field.setValue(value)
    field.setSuffix(" cm")
    return field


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


class Workspace(QTabWidget):
    """Keep source, result and view state together when the other mode is active."""

    def __init__(self, flat: bool):
        super().__init__()
        self.flat = flat
        self.outcome: jobs.Outcome | None = None
        self.settings: jobs.Settings2D | jobs.Settings3D | None = None
        self.name = ""
        self.setDocumentMode(True)
        self.setUsesScrollButtons(True)
        self.setMinimumWidth(395)
        self.pattern = PatternPane()
        self.report = Reader()
        self.gallery = Gallery()
        self.source = Source()
        self.source.load("", flat)
        self.addTab(self.pattern, icon("list"), "Pattern")
        self.addTab(self.gallery, icon("chart"), "Chart" if flat else "Pictures")
        self.addTab(self.report, icon("yarn"), "Yarn && accuracy")
        self.setTabToolTip(self.indexOf(self.report), "Yarn & accuracy")
        self.addTab(self.source, icon("picture" if flat else "cube", ACCENT), "Source")
        self.setCurrentWidget(self.source)
        for i in range(3):
            self.setTabVisible(i, False)

    def resizeEvent(self, event):
        # Make room for the editing tab when the properties panel is wide.
        compact = event.size().width() < 600
        self.setIconSize(QSize(0, 0) if compact else QSize(16, 16))
        self.setTabText(self.indexOf(self.report), "Yarn" if compact else "Yarn && accuracy")
        super().resizeEvent(event)

    def display(self, out, settings, name):
        self.outcome, self.settings, self.name = out, settings, name
        self.pattern.find.clear()
        self.report.find.clear()
        self.pattern.text.setPlainText(out.pattern_text)
        self.pattern.show_guide(out.guide)
        self.report.text.setPlainText(out.report)
        self.gallery.set_pictures(out.pictures, _caption)
        for tab in (self.pattern, self.gallery, self.report):
            self.setTabVisible(self.indexOf(tab), tab != self.gallery or bool(out.pictures))


class MainWindow(QMainWindow):
    def __init__(self, settings_store: QSettings | None = None):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        available = self.screen().availableGeometry()
        self.resize(min(1280, available.width() - 32), min(820, available.height() - 64))
        self.settings_store = settings_store or QSettings("crochetgen", "app")
        self._running: Workspace | None = None
        self.thread: QThread | None = None
        self.worker = None
        self._live_piece = None
        self._pending_snap = None
        self._live_timer = QTimer(self)  # leaves the processor to the search between two drawings
        self._live_timer.setSingleShot(True)
        self._live_timer.timeout.connect(self._sync_job_view)
        self._prepared = None
        self._paint_stale = False
        self._unsaved_paint = False
        self._sample_dir = QTemporaryDir()

        root = QWidget()
        layout = stack(root)
        self.top = self._toolbar()
        self.top.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._wide_width = None
        layout.addWidget(self.top)
        self.split = QSplitter()
        self.split.setChildrenCollapsible(False)
        self.split.setHandleWidth(4)
        self.split.addWidget(self._workspace())
        self.inspector = self._inspector()
        self.split.addWidget(self.inspector)
        self.split.setStretchFactor(0, 1)
        self.split.setStretchFactor(1, 0)
        self.split.setSizes([900, 368])
        self.toggle_panel.toggled.connect(self.inspector.setVisible)
        layout.addWidget(self.split, 1)
        layout.addWidget(self.progress)
        self.job_strip = JobStrip()
        self.job_strip.jump.clicked.connect(self._jump_to_job)
        layout.addWidget(self.job_strip)
        layout.addWidget(self._footer())
        self.setCentralWidget(root)
        apply_theme(self)
        self._restore()
        self._wire()
        self._switch_mode(self.kind_flat.isChecked())
        self.setAcceptDrops(True)
        self.setFocus()

    def _toolbar(self):
        top, row = bar("top", 16)
        mark = QLabel()
        mark.setPixmap(logo(30, max(2.0, self.devicePixelRatioF())))
        row.addWidget(mark)
        brand = QLabel(APP_NAME)
        self._brand = brand
        brand.setObjectName("brand")
        brand.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        row.addWidget(brand)
        row.addSpacing(18)
        self.kind_flat = button("2D Chart", "picture", "Flat patterns from pictures")
        self.kind_3d = button("3D Amigurumi", "cube", "Stuffed toys from models or shapes")
        self.kind_group = QButtonGroup(self)
        for mode in (self.kind_flat, self.kind_3d):
            self.kind_group.addButton(mode)
            mode.setObjectName("mode")
            mode.setCheckable(True)
            row.addWidget(mode)
        self.kind_flat.setChecked(True)
        row.addStretch(1)

        self.open_btn = button("Open…", "folder", "Open a picture or a model (Ctrl+O)")
        self.open_btn.clicked.connect(self._browse)
        self.open_btn.setShortcut(QKeySequence.StandardKey.Open)
        self.pdf_btn = button("Open PDF", "page", "Open the printable pattern")
        self.save_btn = button("Save all…", "save", "Save all generated files (Ctrl+S)")
        self.save_btn.setShortcut(QKeySequence.StandardKey.Save)
        self.pdf_btn.clicked.connect(self.open_pdf)
        self.save_btn.clicked.connect(lambda: self.save())
        self.pdf_btn.setEnabled(False)
        self.save_btn.setEnabled(False)
        self.toggle_panel = button("", "panel", "Show or hide properties (F4)")
        self.toggle_panel.setCheckable(True)
        self.toggle_panel.setChecked(True)
        self.toggle_panel.setShortcut("F4")
        for b in (self.open_btn, self.pdf_btn, self.save_btn, self.toggle_panel):
            row.addWidget(b)
        self._file_actions = [(b, b.text()) for b in (self.open_btn, self.pdf_btn, self.save_btn)]
        for b, label in self._file_actions:
            b.setAccessibleName(label)
        return top

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._wide_width is None:
            self._wide_width = self.top.layout().minimumSize().width()
        # Leave both workspace switches available with wide fonts and narrow windows.
        compact = event.size().width() < self._wide_width
        self._brand.setVisible(not compact)
        for b, label in self._file_actions:
            title = "" if compact else label
            if title != b.text():
                shortcut = b.shortcut()
                b.setText(title)
                b.setShortcut(shortcut)

    def _footer(self):
        foot, row = bar("foot", 12)
        self.status = QLabel()
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setObjectName("hint")
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        row.addWidget(self.status, 1)
        self.summary = QLabel()
        self.summary.setObjectName("hint")
        row.addWidget(self.summary)
        return foot

    def _inspector(self):
        panel = QWidget()
        panel.setMinimumWidth(340)
        panel.setMaximumWidth(540)
        layout = stack(panel)
        header, row = bar("heading", 14)
        label = QLabel()
        label.setPixmap(icon("tune", ACCENT).pixmap(17, 17))
        row.addWidget(label)
        row.addWidget(QLabel("<b>Properties</b>"), 1)
        header.setMinimumHeight(38)
        layout.addWidget(header)
        self.settings_scroll = QScrollArea()
        self.settings_scroll.setWidgetResizable(True)
        self.settings_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.fields = Properties()
        self.fields.setObjectName("properties")
        fields = stack(self.fields, 2)
        self.flat_section = Section("Chart settings", self._page_2d())
        self.toy_section = Section("Model settings", self._page_3d())
        fields.addWidget(self.flat_section)
        fields.addWidget(self.toy_section)
        fields.addWidget(Section("Yarn && hook", self._yarn_box()))
        self.palette_section = Section("Yarn palette", self._colors_box(), False)
        fields.addWidget(self.palette_section)
        terms = QWidget()
        f = form(terms)
        self.terms = QComboBox()
        self.terms.addItems(["US (single crochet = sc)", "UK (double crochet = dc)"])
        self.hand = QComboBox()
        self.hand.addItems(["Right-handed", "Left-handed"])
        f.addRow("Terminology", self.terms)
        f.addRow("Hand", self.hand)
        fields.addWidget(Section("Instructions", terms, False))
        fields.addStretch(1)
        self.fields.prepare_fields()
        self.settings_scroll.setWidget(self.fields)
        layout.addWidget(self.settings_scroll, 1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setFixedHeight(3)
        self.progress.setTextVisible(False)
        self.actions, row = bar("actions", 16)
        self.make_btn = button("Make the pattern", "play", "Generate pattern (Ctrl+Enter)", primary=True)
        self.make_btn.setMinimumHeight(24)
        self.make_btn.clicked.connect(self.make)
        row.addWidget(self.make_btn)
        layout.addWidget(self.actions)
        QShortcut(QKeySequence("Ctrl+Return"), self, self.make_btn.click)
        QShortcut(QKeySequence("Ctrl+Enter"), self, self.make_btn.click)
        return panel

    def _page_2d(self):
        w = QWidget()
        self.chart_form = f = form(w)
        self.picture = FileField("Choose a picture", self._browse)
        f.addRow("Picture", self.picture)
        self.technique = choices(jobs.TECHNIQUES, {
            "graphgan": "Graphgan", "c2c": "Corner to corner (C2C)", "tapestry": "Tapestry, flat",
            "tapestry-round": "Tapestry in the round", "filet": "Filet lace",
        })
        f.addRow("Technique", self.technique)
        self.style2d = choices(jobs.STYLES)
        self.style2d.setToolTip("Drawing keeps colours inside outlines. Photo follows shading and soft edges.")
        f.addRow("Image type", self.style2d)
        self.width2d = _size(5, 400, 60)
        f.addRow("Width", self.width2d)
        self.colors2d = QSpinBox()
        self.colors2d.setRange(2, 16)
        self.colors2d.setValue(6)
        f.addRow("Max colours", self.colors2d)
        self.smooth2d = QCheckBox("Smooth edges with varying stitch heights")
        self.smooth2d.setToolTip("Work rows of hdc and vary the height along outlines with dc and sc.\n"
                                 "The chart marks taller and shorter stitches.")
        f.addRow(self.smooth2d)
        return w

    def _page_3d(self):
        w = QWidget()
        self.toy_form = f = form(w)
        src, row = bar()
        self.src_model = button("Model file", "cube")
        self.src_shape = button("Built-in shape", "chart")
        self.source_group = QButtonGroup(self)
        for b in (self.src_model, self.src_shape):
            b.setCheckable(True)
            b.setObjectName("type")
            self.source_group.addButton(b)
            row.addWidget(b, 1)
        self.src_model.setChecked(True)
        f.addRow(src)
        self.model = FileField("Choose a 3D model", self._browse)
        f.addRow("Model", self.model)
        self.shape = choices(jobs.SHAPES)
        f.addRow("Shape", self.shape)
        self.height3d = _size(2, 100, 10)
        self.width3d = _size(2, 100, 7)
        f.addRow("Height", self.height3d)
        f.addRow("Width", self.width3d)
        self.stitch_size = choices(jobs.STITCH_SIZES, {
            "medium": "Medium (recommended)", "small": "Small (more detail)", "big": "Big (faster)",
        })
        f.addRow("Stitch size", self.stitch_size)
        self.effort = choices(jobs.EFFORTS)
        self.effort.setCurrentIndex(1)
        f.addRow("Accuracy", self.effort)
        self.stuffing = QComboBox()
        self.stuffing.addItem("Classic", None)
        for level in ("light", "regular", "firm"):
            self.stuffing.addItem(f"Yarn model • {level} stuffing", level)
        self.stuffing.setToolTip("The experimental yarn model lets pressure change with volume. "
                                 "Firmness is approximate. Test it with your own yarn and filling.")
        f.addRow("Simulation", self.stuffing)
        self.short_rows = QCheckBox("Try short rows for bends (experimental)")
        self.short_rows.setToolTip("Tests extra pairs of turns and compares the sewn shapes. Takes longer. "
                                   "For a file with colours, choose One colour.")
        self.short_rows.setEnabled(self.src_model.isChecked())
        self.src_model.toggled.connect(self.short_rows.setEnabled)
        self.prepare3d = choices(jobs.PREPARE, {
            "some": "Smooth tiny details", "none": "Keep every detail",
            "strong": "Smooth strongly", "off": "Off (use original)",
        })
        self.prepare3d.setToolTip("Join loose parts, thicken thin areas and identify separate pieces.\n"
                                  "Review the model before making the pattern, or choose Off to skip this step.")
        f.addRow("Preparation", self.prepare3d)
        self.colors3d = QComboBox()
        self.colors3d.addItems(["As in the model", "One colour"] + [f"Up to {n} colours" for n in range(2, 9)])
        f.addRow("Colours", self.colors3d)
        f.addRow(self.short_rows)
        return w

    def _yarn_box(self):
        box = QWidget()
        f = form(box)
        self.yarn_weight = choices(jobs.YARN_WEIGHTS)
        self.yarn_weight.setToolTip("The yarn label lists the weight category from 0 to 7.")
        f.addRow("Weight", self.yarn_weight)
        self.fibre = choices(jobs.FIBRES)
        f.addRow("Fibre", self.fibre)
        self.strands = choices(jobs.STRANDS)
        self.strands.setToolTip("Holding two or three strands together makes thin yarn work up like thicker yarn.")
        f.addRow("Strands", self.strands)
        self.hook = choices(jobs.hooks())
        f.addRow("Hook", self.hook)
        ball, row = bar()
        self.ball_g = QSpinBox()
        self.ball_g.setRange(5, 2000)
        self.ball_g.setValue(100)
        self.ball_g.setSuffix(" g")
        self.ball_g.setAccessibleName("Weight per ball in grams")
        self.ball_m = QSpinBox()
        self.ball_m.setRange(0, 5000)
        self.ball_m.setSpecialValueText("— m")
        self.ball_m.setSuffix(" m")
        self.ball_m.setAccessibleName("Length per ball in metres")
        row.addWidget(self.ball_g)
        row.addWidget(self.ball_m)
        ball.setToolTip("Weight and length per ball. Leave the length at zero if unknown.")
        f.addRow("Per ball", ball)
        self.own_swatch = QCheckBox("Use my measured gauge (per 10 cm)")
        self.gauge_row, row = bar()
        self.st, self.rw = QDoubleSpinBox(), QDoubleSpinBox()
        for sb, suffix, value in ((self.st, " stitches", 18), (self.rw, " rows", 20)):
            sb.setRange(1, 60)
            sb.setDecimals(1)
            sb.setValue(value)
            sb.setSuffix(suffix)
            sb.setAccessibleName(suffix.strip() + " per 10 cm")
            row.addWidget(sb)
        f.addRow(self.own_swatch)
        f.addRow(self.gauge_row)
        self.gauge_row.hide()
        self.own_swatch.toggled.connect(self.gauge_row.setVisible)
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
        self.use_mine = QCheckBox("Only use yarn colours I have")
        v.addWidget(self.use_mine)
        self.color_list = QListWidget()
        self.color_list.setFixedHeight(182)  # five yarns
        self.color_list.setItemDelegate(YarnDelegate(self.color_list))
        self.color_list.setMouseTracking(True)
        self.color_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        v.addWidget(self.color_list)
        buttons, row = bar()
        add, remove, load = QPushButton("Add colour…"), QPushButton("Remove"), QPushButton("Load a list…")
        add.clicked.connect(self._pick_color)
        remove.clicked.connect(lambda: [self.color_list.takeItem(self.color_list.row(i))
                                        for i in self.color_list.selectedItems()])
        load.clicked.connect(self._load_colors)
        for b in (add, remove, load):
            row.addWidget(b, 1)
        v.addWidget(buttons)
        note = QLabel("The pattern picks the best of your colours. The result also shows the ideal colours "
                      "for the piece, and which one yarn to add for a closer match.")
        note.setWordWrap(True)
        v.addWidget(note)
        for wdg in (self.color_list, buttons):
            wdg.hide()
            self.use_mine.toggled.connect(wdg.setVisible)
        remove.setEnabled(False)
        self.color_list.itemSelectionChanged.connect(lambda: remove.setEnabled(bool(self.color_list.selectedItems())))
        return box

    def add_color(self, name: str, hex_: str) -> None:
        item = QListWidgetItem(yarn_icon(QColor(hex_).getRgb()[:3]), f"{name}  {hex_}")
        item.setToolTip(f"{name}  {hex_}")
        item.setData(Qt.ItemDataRole.UserRole, (name, hex_))
        self.color_list.addItem(item)

    def my_colors(self) -> list[tuple[str, str]]:
        return [tuple(self.color_list.item(i).data(Qt.ItemDataRole.UserRole)) for i in range(self.color_list.count())]

    def _pick_color(self):
        chosen = ask_yarn(self, "A yarn you have")
        if chosen is not None:
            self.add_color(chosen[0], to_hex(chosen[1]))

    def _load_colors(self):
        f, _ = QFileDialog.getOpenFileName(self, "A list of your yarns", str(Path.home()), "Text files (*.txt)")
        if not f:
            return
        try:
            yarns = jobs._yarns(f)
        except (ValueError, OSError) as exc:
            QMessageBox.information(self, APP_NAME, str(exc))
            return
        for y in yarns:
            self.add_color(y.name, to_hex(y.rgb))

    def _workspace(self):
        w = QWidget()
        layout = stack(w)
        self.workspaces = QStackedWidget()
        self.flat = Workspace(True)
        self.toy = Workspace(False)
        self.workspaces.addWidget(self.flat)
        self.workspaces.addWidget(self.toy)
        self.paint_panel = PaintPanel()
        self.live_chart = ImageView()
        self.live_panel = LivePanel()
        self.live_panel.stop_requested.connect(self.stop)
        self.check_panel = CheckPanel()
        self.check_panel.accepted.connect(self.make_from_check)
        self.check_panel.rejected.connect(self.back_from_check)
        self.finished_panel = FinishedPanel()
        layout.addWidget(self.workspaces, 1)
        self.notice = QLabel()
        self.notice.setObjectName("notice")
        self.notice.setTextFormat(Qt.TextFormat.PlainText)
        self.notice.setWordWrap(True)
        self.notice.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.notice.hide()
        layout.addWidget(self.notice)
        return w

    def _wire(self):
        for space in (self.flat, self.toy):
            space.currentChanged.connect(self._tab_changed)
            space.pattern.style_changed.connect(self._style_chosen)
            space.pattern.follow_requested.connect(self.follow_along)
            space.source.start.open.clicked.connect(self._browse)
            space.source.start.example.clicked.connect(self._example)
        self.paint_panel.changed.connect(self._painted)
        self.paint_panel.settings_changed.connect(self._remember_overlay)
        self.kind_flat.toggled.connect(self._switch_mode)
        for signal in (self.picture.textChanged, self.model.textChanged, self.src_model.toggled,
                       self.shape.currentIndexChanged):
            signal.connect(self._source_changed)
        self.technique.currentIndexChanged.connect(self._options)
        self.width3d.valueChanged.connect(self._resize_shape)
        self.height3d.valueChanged.connect(self._resize_shape)
        for control in self._widgets().values():
            if isinstance(control, QComboBox):
                control.currentIndexChanged.connect(self._edited)
            elif isinstance(control, QCheckBox):
                control.toggled.connect(self._edited)
            else:
                control.valueChanged.connect(self._edited)
        self.color_list.model().rowsInserted.connect(self._edited)
        self.color_list.model().rowsRemoved.connect(self._edited)
        self.palette_section.toggle.setChecked(self.use_mine.isChecked())

    @property
    def outcome(self):
        return self.tabs.outcome

    def _export_workspace(self):
        # Until a workspace has its own result, keep the previous export accessible.
        if self.outcome:
            return self.tabs
        return self.toy if self.tabs.flat else self.flat

    def _switch_mode(self, flat):
        self.tabs = self.flat if flat else self.toy
        self.workspaces.setCurrentWidget(self.tabs)
        self.pattern, self.report = self.tabs.pattern, self.tabs.report
        self.pattern_view, self.report_view = self.pattern.text, self.report.text
        self.gallery, self.source = self.tabs.gallery, self.tabs.source
        self._options()
        self.settings_scroll.verticalScrollBar().setValue(0)
        if not flat and self._prepared is not None:
            # Yarn and gauge are shared. Never approve geometry prepared with
            # settings that changed in the other workspace.
            job, _ = self.gather()
            if not job or job[1] != self._prepared[0]:
                self._prepared = None
                self._close_check()
                self.tabs.setCurrentWidget(self.source)
        self._sync_actions()
        self._edited()
        self._tab_changed()

    def _tab_changed(self, *_):
        if isinstance(self.sender(), Workspace) and self.sender() is not self.tabs:
            return
        page = self.tabs.currentWidget()
        self._sync_job_view()
        self.actions.setVisible(page is not self.check_panel)
        if page is self.flat.gallery and self._paint_stale:
            if not self.write_painted():
                self.flat.setCurrentWidget(self.paint_panel)
                return
        if page is self.paint_panel:
            self.status.setText("Paint the chart   ·   O toggles the original image   ·   Ctrl+Z undoes a stroke")
        elif page is self.check_panel:
            self.status.setText("Review the pieces, then choose Make pattern or Change settings.")
        elif page is self.source:
            self._source_hint()
        elif page is self.live_panel:
            self.status.setText("Drag to rotate  ·  Scroll to zoom  ·  Double-click to reset")
        elif page is self.live_chart:
            pix = self.live_chart.pix
            self.status.setText(f"{pix.width()} × {pix.height()}   ·   Drag to pan   ·   Scroll to zoom")
        elif self.outcome:
            self.status.setText(f"Pattern ready   ·   {self.tabs.name}   ·   Save all files to keep a copy")

    def _options(self):
        flat, model = self.kind_flat.isChecked(), self.src_model.isChecked()
        graphgan = self.technique.currentData() == "graphgan"
        filet = self.technique.currentData() == "filet"
        self.smooth2d.setEnabled(graphgan)
        self.chart_form.setRowVisible(self.smooth2d, graphgan)
        self.chart_form.setRowVisible(self.style2d, not filet or "auto" in jobs.STYLES.values())
        self.chart_form.setRowVisible(self.colors2d, not filet)
        self.flat_section.setVisible(flat)
        self.toy_section.setVisible(not flat)
        self.toy_form.setRowVisible(self.shape, not model)
        sphere = self.shape.currentData() == "sphere"
        self.toy_form.setRowVisible(self.width3d, not model and not sphere)
        label = "Longest side" if model else ("Diameter" if sphere else "Height")
        self.toy_form.labelForField(self.height3d).setText(label)
        self.height3d.setAccessibleName(label)
        for field in (self.model, self.short_rows, self.prepare3d, self.colors3d):
            self.toy_form.setRowVisible(field, model)
        self.palette_section.setVisible(not filet if flat else model)
        self.st.setSuffix({"c2c": " tiles", "filet": " squares"}.get(self.technique.currentData(),
                          " stitches") if flat else " stitches")

    def _edited(self, *_):
        self.summary.setText(f"{self.terms.currentText()[:2]} terms     ·     {self.hand.currentText()}")
        export = self._export_workspace()
        if export is not self.tabs and export.outcome:
            kind = "2D chart" if export.flat else "3D pattern"
            self.notice.setText(f"Open PDF and Save all still use the {kind} ({export.name}).")
            self.notice.show()
        elif export.outcome:
            job, _ = self.gather()
            self.notice.setText(f"Open PDF and Save all use the last result ({export.name}). "
                                "Make a new pattern to apply your changes.")
            self.notice.setVisible(not job or job[1] != export.settings)
        else:
            self.notice.hide()

    def _source_changed(self, *_):
        self._options()
        self._edited()
        self.settings_scroll.verticalScrollBar().setValue(0)
        flat = self.kind_flat.isChecked()
        shape = not flat and self.src_shape.isChecked()
        path = (self.picture if flat else self.model).text()
        self.tabs.setCurrentWidget(self.source)
        index = self.tabs.indexOf(self.source)
        self.tabs.setTabText(index, "Shape" if shape else "Source")
        if shape:
            self._resize_shape()
        else:
            self.source.load(path, flat)
        self._sync_actions()
        self._source_hint()

    def _has_source(self):
        return bool(self.picture.text() if self.tabs.flat else self.src_shape.isChecked() or self.model.text())

    def _source_hint(self):
        if self._has_source():
            self.status.setText("Drag to pan  ·  Scroll to zoom  ·  Double-click to fit" if self.tabs.flat else
                                "Drag to rotate  ·  Scroll to zoom  ·  Double-click to reset")
        else:
            self.status.setText("Ready   ·   Open a file or drop it into the workspace")

    def _resize_shape(self, *_):
        if self.kind_3d.isChecked() and self.src_shape.isChecked():
            self.source.shape(self.shape.currentData(), self.height3d.value(),
                              None if self.shape.currentData() == "sphere" else self.width3d.value(),
                              self.shape.currentText())

    def _example(self):
        if self.kind_flat.isChecked():
            path = self._sample_dir.filePath("Sunset.png")
            if self._sample_dir.isValid() and sample().scaled(720, 440).save(path):
                self.picture.setText(path)
            else:
                QMessageBox.warning(self, APP_NAME, "Could not create the sample picture.")
        else:
            self.src_shape.setChecked(True)

    def _browse(self):
        flat = self.kind_flat.isChecked()
        edit = self.picture if flat else self.model
        filters = [jobs.PICTURE_FILES, jobs.MODEL_FILES]
        if not flat:
            filters.reverse()
        path, _ = QFileDialog.getOpenFileName(self, "Open picture or model", edit.text() or str(Path.home()),
                                              ";;".join(filters))
        if path:
            self._open_path(path)

    def _open_path(self, path):
        flat = Path(path).suffix.lower() in PICTURES
        if self._running is (self.flat if flat else self.toy):
            return
        (self.kind_flat if flat else self.kind_3d).setChecked(True)
        if not flat:
            if self._prepared is not None:
                self.back_from_check()
            self.src_model.setChecked(True)
        edit = self.picture if flat else self.model
        edit.setText(path)

    def _drop_path(self, event):
        urls = event.mimeData().urls()
        if not self.open_btn.isEnabled() or len(urls) != 1 or not urls[0].isLocalFile():
            return None
        path = Path(urls[0].toLocalFile())
        if path.suffix.lower() in PICTURES | MODELS and path.is_file():
            return str(path)
        return None

    def dragEnterEvent(self, event):
        if self._drop_path(event):
            event.acceptProposedAction()

    def dropEvent(self, event):
        path = self._drop_path(event)
        if path:
            self._open_path(path)
            event.acceptProposedAction()

    # ---------------------------------------------------------------- actions
    def yarn_setup(self):
        from ..yarn import YarnSetup

        return YarnSetup(weight=self.yarn_weight.currentData(),
                         fibre=self.fibre.currentData(),
                         strands=self.strands.currentData(),
                         hook_mm=self.hook.currentData(),
                         ball_g=float(self.ball_g.value()), ball_m=float(self.ball_m.value()) or None)

    def gather(self):
        """The settings as the job needs them, or an error message for the person."""
        terms = "US" if self.terms.currentIndex() == 0 else "UK"
        hand = "right" if self.hand.currentIndex() == 0 else "left"
        gauge = (self.st.value(), self.rw.value()) if self.own_swatch.isChecked() else None
        use_palette = self.use_mine.isChecked() and not self.palette_section.isHidden()
        mine = self.my_colors() if use_palette else None
        if use_palette and not mine:
            return None, "Add your yarn colours first (Add colour…), or untick 'Only use yarn colours I have'."
        if self.kind_flat.isChecked():
            if not self.picture.text():
                return None, "Choose a picture first."
            s = jobs.Settings2D(picture=self.picture.text(), technique=self.technique.currentData(),
                                width_cm=self.width2d.value(), colors=self.colors2d.value(), gauge=gauge,
                                terms=terms, hand=hand, yarn=self.yarn_setup(), my_colors=mine,
                                style=self.style2d.currentData(),
                                smooth_edges=self.smooth2d.isChecked() and self.smooth2d.isEnabled())
            return (jobs.run_2d, s), None
        if self.src_model.isChecked() and not self.model.text():
            return None, "Choose a 3D model file first (or pick a simple shape)."
        ci = self.colors3d.currentIndex() if self.src_model.isChecked() else 0
        colors = None if ci == 0 else 0 if ci == 1 else ci
        s = jobs.Settings3D(model=self.model.text() if self.src_model.isChecked() else None,
                            shape=self.shape.currentData(), height_cm=self.height3d.value(),
                            width_cm=self.width3d.value() if self.src_shape.isChecked()
                            and self.shape.currentData() != "sphere" else None,
                            gauge=gauge, effort=self.effort.currentData(), colors=colors,
                            short_rows=self.src_model.isChecked() and self.short_rows.isChecked(),
                            stuffing=self.stuffing.currentData(),
                            terms=terms, hand=hand, yarn=self.yarn_setup(), my_colors=mine,
                            stitch_size=self.stitch_size.currentData(),
                            prepare=self.prepare3d.currentData() if self.src_model.isChecked() else "off")
        return (jobs.run_3d, s), None

    def make(self):
        if self._running is not None:
            return
        if self.tabs is self.toy and self._prepared is not None:
            if self.tabs.currentWidget() is self.check_panel:
                self.make_from_check()
            else:
                self.tabs.setCurrentWidget(self.check_panel)
            return
        job, problem = self.gather()
        if problem:
            self.toggle_panel.setChecked(True)
            if self.use_mine.isChecked() and not self.my_colors():
                self.palette_section.toggle.setChecked(True)
                self.settings_scroll.ensureWidgetVisible(self.use_mine)
            QMessageBox.information(self, APP_NAME, problem)
            return
        if self.tabs is self.flat and self._unsaved_paint:
            answer = QMessageBox.question(
                self, "Replace the painted chart?",
                "Making a new chart will discard your unsaved stitches and undo history. "
                "Choose No to go back and save your pattern first.\n\nReplace the chart?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                return
        self._remember()
        fn, settings = job
        if isinstance(settings, jobs.Settings3D) and settings.model and settings.prepare != "off":
            # first rebuild the model for crochet and show it, then make the pattern once approved
            self._start(jobs.prepare_3d, settings, self.show_check, watch=False)
            return
        self._start(fn, settings, self.show_outcome)

    def _sync_actions(self):
        review = self.tabs is self.toy and self._prepared is not None
        locked = self._running is self.tabs or review
        for w in (self.open_btn, self.fields, self.source.start):
            w.setEnabled(not locked)
        self.paint_panel.setEnabled(self._running is not self.flat)
        self.check_panel.ok_btn.setEnabled(self._running is None)
        self.make_btn.setEnabled(self._running is None and (review or self._has_source()))
        if self._running:
            title = "Making 2D chart…" if self._running.flat else "Working on 3D model…"
        elif review:
            title = "Review model"
        elif self.tabs.flat and self.paint_panel.changed_count:
            title = "Regenerate from picture"
        else:
            title = "Make the pattern"
        self.make_btn.setText(title)
        out = self._export_workspace().outcome
        self.save_btn.setEnabled(out is not None)
        self.pdf_btn.setEnabled(out is not None and out.pdf is not None)

    def closeEvent(self, event):
        if self.thread and self.thread.isRunning():
            self.status.setText("A pattern is in progress. Wait until it finishes before closing.")
            event.ignore()
            return
        super().closeEvent(event)

    def _start(self, fn, settings, done, watch: bool | None = None):
        self._running = self.tabs
        self._sync_actions()
        self._live_piece = None
        self.progress.setRange(0, 0)  # busy
        self.status.setText("Working… you can leave this window open.")
        self.thread = QThread()
        self.worker = Worker(fn, settings, watch)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        if self._running.flat:
            self.job_strip.start("2D Chart")
            self.flat.setCurrentWidget(self.flat.source)
            self.worker.chart_progress.connect(self._chart_progress)
        else:
            self.worker.progress.connect(self.job_strip.set_stage)
            self.job_strip.start("3D Search" if self.worker.watch else "3D Preparation")
            if self.worker.watch is None:
                self.toy.setCurrentWidget(self.toy.source)
        if self.worker.watch:
            self.live_panel.reset()
            self.toy.insertTab(0, self.live_panel, icon("cube", ACCENT), "Watch it work")
            self.toy.setCurrentWidget(self.live_panel)
            self.worker.live.connect(self.show_live)
        self._sync_job_view()
        # Request exit on the worker thread before notifying the UI. _done can
        # then join it safely before a new job takes ownership of self.thread.
        for sig in (self.worker.finished, self.worker.failed):
            sig.connect(self.thread.quit, Qt.ConnectionType.DirectConnection)
        self.worker.finished.connect(done)
        self.worker.failed.connect(self.show_error)
        self.thread.start()

    def _job_view(self):
        space = self._running
        live = self.live_chart if space.flat else self.live_panel
        return live if space.indexOf(live) >= 0 else space.source

    def _jump_to_job(self):
        if self._running:
            (self.kind_flat if self._running.flat else self.kind_3d).setChecked(True)
            self._running.setCurrentWidget(self._job_view())

    def _sync_job_view(self):
        if not self._running:
            return
        watching = self.tabs is self._running and self.tabs.currentWidget() is self._job_view()
        self.job_strip.jump.setVisible(not watching)
        if watching and self._pending_snap is not None:
            self.live_panel.show_snapshot(self._pending_snap)
            self._pending_snap = None
            self.live_panel.view.repaint()  # now, to know how long it takes
            self._live_timer.start(self.live_panel.rest())

    def _chart_progress(self, stage, chart):
        if self._running is not self.flat or self.sender() is not self.worker:
            return
        stages = list(type(stage))
        completed = stages.index(stage)
        self.progress.setRange(0, len(stages))
        self.progress.setValue(completed)
        self.job_strip.set_stage(stage.value)
        self.job_strip.detail.setText(f"Step {completed + 1} of {len(stages)}")
        if chart is not None:
            self.live_chart.set_chart(chart, self.worker.settings.technique == "c2c")
            self.flat.insertTab(0, self.live_chart, icon("chart", ACCENT), "Chart preview")
            if self.flat.currentWidget() is self.flat.source:
                self.flat.setCurrentWidget(self.live_chart)
            self._sync_job_view()

    def show_check(self, prepared):
        """The model rebuilt for crochet, in its pieces: make the pattern from it, or go back."""
        self._done()
        self._prepared = (self.worker.settings, prepared)
        self.check_panel.show_prepared(prepared)
        self.toy.insertTab(0, self.check_panel, icon("cube", ACCENT), "Check the model")
        self.toy.setCurrentWidget(self.check_panel)
        self._sync_actions()
        if self.tabs is self.flat:
            self.status.setText("3D model ready for review   ·   Open 3D Amigurumi to continue")

    def _close_check(self):
        i = self.toy.indexOf(self.check_panel)
        if i >= 0:
            self.toy.removeTab(i)

    def make_from_check(self):
        if self._prepared is None or self._running is not None or self.tabs is not self.toy:
            return
        settings, prepared = self._prepared
        self._prepared = None
        self._close_check()
        self._start(partial(jobs.run_3d, prepared=prepared), settings, self.show_outcome, watch=True)

    def back_from_check(self):
        self._prepared = None
        self._close_check()
        self._sync_actions()
        self._edited()
        self.toy.setCurrentWidget(self.toy.source)
        self.toggle_panel.setChecked(True)
        self.status.setText("Adjust the properties, then make the pattern again.")

    def show_live(self, snap):
        if self.toy.indexOf(self.live_panel) < 0 or self.sender() not in (None, self.worker):
            return
        # Don't transform or draw meshes for a hidden tab. Retain only the newest one.
        self._pending_snap = snap
        if not self._live_timer.isActive():
            self._sync_job_view()
        count = f"{snap.sims:,} tested"
        if snap.expected:
            count = f"{snap.sims:,} of up to {snap.expected:,} tested"
        self.job_strip.detail.setText(count)
        if snap.stopping:
            self.job_strip.set_stage("Stopping after the current simulations")
        elif snap.stage:
            self.job_strip.set_stage(snap.stage)
        elif snap.sims and self.worker.settings.model is None:
            self.job_strip.set_stage("Comparing stuffed shapes")
        frac = snap.fraction
        if snap.piece != self._live_piece or frac is None:
            self._live_piece = snap.piece
            self.progress.setRange(0, 0)
        if frac is not None:
            if self.progress.maximum() != 1000:
                self.progress.setRange(0, 1000)
                self.progress.setValue(0)
            self.progress.setValue(max(self.progress.value(), int(1000 * frac)))  # never backwards

    def stop(self):
        if self.worker is not None and self.thread is not None and self.thread.isRunning():
            self.worker.stop()
            self.status.setText("Stopping: finishing the patterns being tested right now, then keeping "
                                "the closest one.")

    def _done(self):
        if self.thread:
            self.thread.wait()
        self._running = None
        self._pending_snap = None
        self._live_timer.stop()
        self.job_strip.finish()
        for space, view in ((self.toy, self.live_panel), (self.flat, self.live_chart)):
            i = space.indexOf(view)
            if i >= 0:
                space.removeTab(i)
        self.live_chart.set_image(QPixmap())
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self._sync_actions()

    def show_error(self, msg: str):
        self._done()
        self._edited()
        self.status.setText("Generation failed. Check your input and settings.")
        QMessageBox.warning(self, APP_NAME, msg)

    def show_outcome(self, out: jobs.Outcome):
        space = self._running or self.tabs
        if self._running:
            settings = self.worker.settings
        else:
            job, _ = self.gather()
            settings = job[1] if job else None
        self._done()
        if space.flat:
            self._paint_stale = False
            self._unsaved_paint = False
            name = out.result.job.name if out.result else Path(self.picture.text()).stem
        else:
            name = Path(settings.model).stem if settings and settings.model else self.shape.currentText()

        for panel in (self.finished_panel, self.paint_panel):
            i = space.indexOf(panel)
            if i >= 0:
                space.removeTab(i)
        space.display(out, settings, name)
        show = space.gallery if out.pictures else space.pattern
        if space.flat and out.result is not None:
            job = out.result.job
            self.paint_panel.show_chart(out.result.chart, job.image, square=job.technique == "c2c")
            space.insertTab(1, self.paint_panel, icon("paint", ACCENT), "Paint the chart")
            show = self.paint_panel
        elif out.finished is not None:
            self.finished_panel.show_finished(out.finished)
            space.insertTab(1, self.finished_panel, icon("cube"), "Finished toy")
            show = self.finished_panel
        space.setCurrentWidget(show)
        self._sync_actions()
        self._edited()
        if space is not self.tabs:
            mode = "2D Chart" if space.flat else "3D Amigurumi"
            self.status.setText(f"Pattern ready   ·   Open {mode} to see {name}")
        else:
            self._tab_changed()
        if getattr(out, "stopped_early", False):
            self.status.setText("Stopped early, as you asked: this is the closest pattern found until then.")
        if out.alerts:
            self.status.setText("Done, but part of the model was missing and had to be guessed. See the message.")
            QMessageBox.warning(self, APP_NAME, "\n\n".join(_sentence(a) for a in out.alerts))

    def _painted(self):
        """Update the readers now. Rendering print files can wait until they're needed."""
        self._paint_stale = True
        self._unsaved_paint = bool(self.paint_panel.changed_count)
        self._sync_actions()
        try:
            out = jobs.repaint_2d(self.flat.outcome, self.paint_panel.painter, files=False)
        except ValueError as exc:
            self.status.setText(f"Could not update the pattern. {exc}")
            return
        self.flat.outcome = out
        for reader, text in ((self.flat.pattern, out.pattern_text), (self.flat.report, out.report)):
            scroll = reader.text.verticalScrollBar()
            pos = scroll.value()
            reader.text.setPlainText(text)
            scroll.setValue(pos)
        self.flat.pattern.show_guide(out.guide, keep=True)
        self.status.setText("Pattern and yarn totals updated   ·   Save all files to keep your edits")

    def write_painted(self):
        if not self._paint_stale:
            return True
        try:
            out = jobs.repaint_2d(self.flat.outcome, self.paint_panel.painter)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, APP_NAME, f"Could not update the chart files. {exc}")
            return False
        self.flat.outcome = out
        self.flat.gallery.set_pictures(out.pictures, _caption)
        self._paint_stale = False
        return True

    def _style_chosen(self, style: str):
        for space in (self.flat, self.toy):
            space.pattern.set_style(style)
        self.settings_store.setValue("instructions", style)

    def _files_ready(self, space) -> bool:
        """Bring the files up to date: painted stitches, and the PDF in the chosen style."""
        if space is self.flat and not self.write_painted():
            return False
        if space.outcome is None:
            return False
        try:
            jobs.print_style(space.outcome, space.pattern.print_style)
        except OSError as exc:
            QMessageBox.warning(self, APP_NAME, "Could not write the PDF. If it is open in another program, "
                                f"close it there and try again. {exc}")
            return False
        return True

    def open_pdf(self):
        space = self._export_workspace()
        if self._files_ready(space) and space.outcome.pdf:
            open_file(space.outcome.pdf)

    def follow_along(self):
        space = self._export_workspace()
        if self._files_ready(space):
            open_file(space.outcome.folder / "follow-along.html")

    def save(self, folder: str | None = None):
        space = self._export_workspace()
        if not space.outcome:
            return
        if not folder:
            folder = QFileDialog.getExistingDirectory(self, "Save the pattern files in", str(Path.home()))
        if not folder or not self._files_ready(space):
            return
        stem = space.name or "pattern"
        dest = Path(folder) / f"{stem} pattern"
        i = 2
        while dest.exists():
            dest = Path(folder) / f"{stem} pattern {i}"
            i += 1
        try:
            shutil.copytree(space.outcome.folder, dest)
        except OSError as exc:
            QMessageBox.warning(self, APP_NAME, f"Could not save the pattern. {exc}")
            return
        if space is self.flat:
            self._unsaved_paint = False
        self.status.setText(f"Saved in {dest}")
        return dest

    # ---------------------------------------------------------------- remembering settings
    def _widgets(self):
        # The automatic style added in v0.17 shifted the numeric choices by one.
        style_key = "picture_type" if "auto" in jobs.STYLES.values() else "style2d"
        return {"technique": self.technique, "width2d": self.width2d, "colors2d": self.colors2d,
                style_key: self.style2d, "smooth2d": self.smooth2d,
                "height3d": self.height3d, "width3d": self.width3d, "effort": self.effort,
                "stitch_size": self.stitch_size, "prepare3d": self.prepare3d,
                "terms": self.terms, "hand": self.hand,
                "short_rows": self.short_rows, "stuffing": self.stuffing, "st": self.st, "rw": self.rw,
                "own_swatch": self.own_swatch, "colors3d": self.colors3d,
                "yarn_weight": self.yarn_weight, "fibre": self.fibre, "strands": self.strands, "hook": self.hook,
                "ball_g": self.ball_g, "ball_m": self.ball_m, "use_mine": self.use_mine}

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

    def _remember_overlay(self):
        self.settings_store.setValue("overlay", self.paint_panel.show_picture.isChecked())
        self.settings_store.setValue("overlay_strength", self.paint_panel.picture_strength.value())

    def _restore(self):
        s = self.settings_store
        self.paint_panel.show_picture.setChecked(s.value("overlay") in (True, "true", "1"))
        try:
            self.paint_panel.picture_strength.setValue(int(s.value("overlay_strength", 45)))
        except (TypeError, ValueError):
            pass
        for space in (self.flat, self.toy):
            space.pattern.set_style(str(s.value("instructions") or "book"))
        for k, wdg in self._widgets().items():
            val = s.value(k)
            if val is None:
                continue
            try:
                if isinstance(wdg, QComboBox):
                    if 0 <= int(val) < wdg.count():
                        wdg.setCurrentIndex(int(val))
                elif isinstance(wdg, QCheckBox):
                    wdg.setChecked(val in (True, "true", "1"))
                elif isinstance(wdg, QSpinBox):
                    wdg.setValue(int(float(val)))
                else:
                    wdg.setValue(float(val))
            except (TypeError, ValueError):
                pass
        if s.value("kind3d") in (True, "true"):
            self.kind_3d.setChecked(True)
        for part in str(s.value("my_colors") or "").split(";"):
            name, _, hx = part.partition("|")
            if hx.startswith("#"):
                self.add_color(name, hx)
