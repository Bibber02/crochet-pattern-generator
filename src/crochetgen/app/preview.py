"""Source previews and generated charts. Decoding files stays off the GUI thread."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, QPointF, QRectF, QRunnable, Qt, QThreadPool, Signal, Slot
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QComboBox, QHBoxLayout, QLabel, QPushButton, QSizePolicy,
                               QStackedWidget, QVBoxLayout, QWidget)

from .liveview import ShapeView, thin
from .theme import button, grid


def sample() -> QImage:
    """A small, six-colour sunset. Each pixel is one stitch in the welcome swatch."""
    sky, peach, sun, light, ridge, pine = [QColor(c) for c in (
        "#648fb4", "#ffad78", "#ffdf9d", "#ffefcf", "#386076", "#183846")]
    image = QImage(36, 22, QImage.Format.Format_RGB32)
    for y in range(22):
        for x in range(36):
            colour = sky if y < 7 else peach
            if (x - 25) ** 2 + (y - 7) ** 2 <= 17:
                colour = sun
            if (y == 4 and 3 <= x <= 7) or (y == 3 and 5 <= x <= 6) or (y == 6 and 14 <= x <= 17):
                colour = light
            for peak, top in ((-1, 9), (11, 5), (19, 10), (33, 9)):
                if y >= top + abs(x - peak):
                    colour = light if y < top + 4 - x % 2 else ridge
            if y >= 16 + min(x, 35 - x) // 5:
                colour = pine
            for centre, top in ((3, 11), (7, 14), (27, 13), (32, 10)):
                dy = y - top
                if dy >= 0 and (abs(x - centre) <= dy // 2 - (dy in (3, 5)) or x == centre):
                    colour = pine
            image.setPixelColor(x, y, colour)
    return image


def _bear():
    """The amigurumi workspace has its own stitched mark."""
    head = QImage(36, 22, QImage.Format.Format_ARGB32)
    head.fill(Qt.GlobalColor.transparent)
    p = QPainter(head)
    p.setPen(Qt.PenStyle.NoPen)

    def oval(x, y, w, h, colour):
        p.setBrush(QColor(colour))
        p.drawEllipse(x, y, w, h)

    for x in (6, 22):
        oval(x, 0, 8, 8, "#e99153")
        oval(x + 2, 2, 4, 4, "#ab6042")
    oval(7, 2, 22, 20, "#dc8147")
    oval(7, 2, 22, 18, "#f5ad6c")
    for x in (12, 22):
        oval(x, 9, 2, 3, "#372a29")
    oval(13, 12, 10, 7, "#ffedc5")
    oval(16, 12, 4, 3, "#553533")
    p.end()
    return head


def _swatch(image):
    pix = QPixmap(432, 264)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    for y in range(image.height()):
        for x in range(image.width()):
            centre = QPointF(12 * x + 6, 12 * y + 9)
            colour = image.pixelColor(x, y)
            if not colour.alpha():
                continue
            for side in (-1, 1):
                p.setPen(QPen(colour if side == 1 else colour.lighter(112), 5,
                              Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawLine(centre, centre + QPointF(side * 3.3, -6.4))
    p.end()
    pix.setDevicePixelRatio(2)
    return pix


class StartPage(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.setSpacing(12)
        self.art = QLabel()
        self.artwork = {True: _swatch(sample()), False: _swatch(_bear())}
        self.title, self.hint, self.formats = QLabel(), QLabel(), QLabel()
        self.title.setObjectName("title")
        self.hint.setObjectName("subtle")
        self.formats.setObjectName("hint")
        for label in (self.art, self.title, self.hint):
            layout.addWidget(label, alignment=Qt.AlignmentFlag.AlignCenter)
        bar = QHBoxLayout()
        bar.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.open = button("", "folder", primary=True)
        self.example = QPushButton()
        self.example.setMinimumHeight(22)
        bar.addWidget(self.open)
        bar.addWidget(self.example)
        layout.addSpacing(4)
        layout.addLayout(bar)
        layout.addWidget(self.formats, alignment=Qt.AlignmentFlag.AlignCenter)

    def configure(self, flat):
        self.art.setPixmap(self.artwork[flat])
        self.title.setText("Start with a picture" if flat else "Start with a 3D model")
        self.hint.setText("Drop an image here to turn it into a crochet chart." if flat else
                          "Drop a model here or choose a built-in shape.")
        self.open.setText("Open picture…" if flat else "Open model…")
        self.example.setText("Try sample" if flat else "Use a shape")
        self.formats.setText("PNG   ·   JPG   ·   WEBP   ·   BMP   ·   GIF" if flat else
                             "STL   ·   OBJ   ·   PLY   ·   GLB   ·   GLTF   ·   OFF")

    def paintEvent(self, event):
        p = QPainter(self)
        grid(p, self.rect())
        p.end()


class ImageView(QWidget):
    """Keep the original pixmap. Fit follows resizes, manual zoom stays under the pointer."""

    changed = Signal(float)

    def __init__(self):
        super().__init__()
        self.pix = QPixmap()
        self.aspect = 1.0
        self.zoom = 1.0
        self.fitting = True
        self.offset = QPointF()
        self.drag = None
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    def set_image(self, pix, aspect=1.0):
        self.pix = pix
        self.aspect = aspect
        self.fit()

    def set_chart(self, chart, square):
        """Show one pixel per stitch from the finished grid, before print rendering."""
        import numpy as np

        from ..render import cell_size

        rgb = np.array([p.rgb for p in chart.palette], dtype=np.uint8)[chart.grid]
        image = QImage(rgb.data, chart.cols, chart.rows, 3 * chart.cols, QImage.Format.Format_RGB888)
        w, h = cell_size(chart, 20, square)
        self.set_image(QPixmap.fromImage(image), h / w)

    def fit(self):
        self.fitting = True
        self.offset = QPointF()
        if not self.pix.isNull():
            self.zoom = max(0.001, min(32, (self.width() - 48) / self.pix.width(),
                                       (self.height() - 48) / (self.pix.height() * self.aspect)))
            self.changed.emit(self.zoom)
        self.update()

    def scale_by(self, factor, anchor=QPointF()):
        self.fitting = False
        zoom = min(32., max(0.001, self.zoom * factor))
        self.offset = anchor + (self.offset - anchor) * (zoom / self.zoom)
        self.zoom = zoom
        self.changed.emit(zoom)
        self.update()

    def resizeEvent(self, event):
        if self.fitting:
            self.fit()

    def wheelEvent(self, event):
        self.scale_by(1.2 ** (event.angleDelta().y() / 120), event.position() - QPointF(self.rect().center()))

    def mousePressEvent(self, event):
        self.drag = event.position()
        self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        if self.drag is not None:
            self.offset += event.position() - self.drag
            self.drag = event.position()
            self.fitting = False
            self.update()

    def mouseReleaseEvent(self, event):
        self.drag = None
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    def mouseDoubleClickEvent(self, event):
        self.fit()

    def paintEvent(self, event):
        p = QPainter(self)
        grid(p, self.rect())
        if not self.pix.isNull():
            target = QRectF(self.pix.rect())
            target.setHeight(target.height() * self.aspect)
            target.setSize(target.size() * self.zoom)
            target.moveCenter(QPointF(self.rect().center()) + self.offset)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self.zoom < 1)
            p.drawPixmap(target, self.pix, QRectF(self.pix.rect()))
        p.end()


class Gallery(QWidget):
    """One full-resolution picture at a time, even for a model with many separate pieces."""

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.view = ImageView()
        self.view.setToolTip("Drag to pan · Scroll to zoom · Double-click to fit")
        layout.addWidget(self.view, 1)
        tools = QWidget()
        tools.setObjectName("tools")
        row = QHBoxLayout(tools)
        row.setContentsMargins(10, 5, 10, 5)
        self.name = QLabel()
        self.name.setTextFormat(Qt.TextFormat.PlainText)
        self.name.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.picker = QComboBox()
        self.picker.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.picker.currentIndexChanged.connect(self._choose)
        self.picker.hide()
        row.addWidget(self.name, 1)
        row.addWidget(self.picker, 1)
        minus = button("", "minus", "Zoom out")
        plus = button("", "plus", "Zoom in")
        self.percent = QPushButton()
        self.percent.setToolTip("Actual size (100%)")
        self.percent.setMinimumWidth(64)
        fit = button("Fit", "fit", "Fit to window · Double-click the picture")
        for b in (minus, self.percent, plus, fit):
            b.setFlat(True)
            row.addWidget(b)
        minus.clicked.connect(lambda: self.view.scale_by(1 / 1.25))
        plus.clicked.connect(lambda: self.view.scale_by(1.25))
        self.percent.clicked.connect(lambda: self.view.scale_by(1 / self.view.zoom))
        fit.clicked.connect(self.view.fit)
        self.view.changed.connect(lambda zoom: self.percent.setText(f"{zoom:.0%}" if zoom >= .01 else f"{zoom:.1%}"))
        layout.addWidget(tools)

    def set_pictures(self, pictures, caption):
        self.picker.clear()
        self.name.setVisible(len(pictures) <= 1)
        self.picker.setVisible(len(pictures) > 1)
        self.view.set_image(QPixmap())
        for path in pictures:
            self.picker.addItem(caption(path), str(path))

    def _choose(self, index):
        if index >= 0:
            self.display(QPixmap(self.picker.itemData(index)), self.picker.itemText(index))

    def display(self, pix, caption):
        self.name.setText(caption if not pix.isNull() else "Preview unavailable")
        self.name.setToolTip(caption)
        self.picker.setToolTip(caption)
        self.view.set_image(pix)


class _Loaded(QObject):
    ready = Signal(int, object)


class _Load(QRunnable):
    def __init__(self, path, flat, request):
        super().__init__()
        self.path, self.flat, self.request = path, flat, request
        self.signals = _Loaded()

    def run(self):
        try:
            if self.flat:
                from PIL import Image, ImageOps

                with Image.open(self.path) as image:
                    image.thumbnail((4096, 4096))
                    rgba = ImageOps.exif_transpose(image).convert("RGBA")
                    background = Image.new("RGBA", rgba.size, "white")
                    background.alpha_composite(rgba)
                    data = QImage(background.tobytes(), *rgba.size, QImage.Format.Format_RGBA8888).copy()
            else:
                import trimesh

                mesh = trimesh.load(self.path, force="mesh", process=False)
                if not isinstance(mesh, trimesh.Trimesh) or mesh.is_empty:
                    raise ValueError("No triangles found")
                data = thin(mesh.vertices, mesh.faces)
        except Exception as exc:
            data = str(exc)
        self.signals.ready.emit(self.request, data)


class Source(QStackedWidget):
    def __init__(self):
        super().__init__()
        self.start = StartPage()
        self.gallery = Gallery()
        self.model = ShapeView()
        self.message = QLabel()
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        self.message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.message.setWordWrap(True)
        self.request = 0
        for w in (self.start, self.gallery, self.model, self.message):
            self.addWidget(w)

    def load(self, path, flat):
        self.request += 1
        if not path:
            self.start.configure(flat)
            self.setCurrentWidget(self.start)
            return
        self.filename = Path(path).name
        self.message.setText(f"Loading {self.filename}…")
        self.setCurrentWidget(self.message)
        task = _Load(path, flat, self.request)
        task.signals.ready.connect(self._loaded)
        QThreadPool.globalInstance().start(task)

    @Slot(int, object)
    def _loaded(self, request, data):
        if request != self.request:
            return  # another file or mode was selected while the old one was loading
        if isinstance(data, str):
            self.message.setText(f"Could not preview {self.filename}\n{data}\n\nOpen a different file to try again.")
        elif isinstance(data, QImage):
            self.gallery.display(QPixmap.fromImage(data), self.filename)
            self.setCurrentWidget(self.gallery)
        else:
            self._show_mesh(*data, self.filename)

    def shape(self, key, height, width, caption):
        import numpy as np

        from ..profile3d import builtin

        self.request += 1
        profile = builtin(key, height=height, width=width).resampled(40)
        sides = 48
        angle = np.linspace(0, 2 * np.pi, sides, endpoint=False)
        x, y = profile.r[:, None] * np.cos(angle), profile.r[:, None] * np.sin(angle)
        vertices = np.stack((x, y, np.broadcast_to(profile.z[:, None], x.shape)), axis=-1)
        indices = np.arange(x.size).reshape(x.shape)
        a, b = indices[:-1].ravel(), np.roll(indices, -1, axis=1)[:-1].ravel()
        # Each end of the profile is on the axis. At these poles the
        # collapsed triangles would draw dark radial lines over the cap.
        faces = np.vstack((np.c_[a, b, a + sides][sides:], np.c_[b, b + sides, a + sides][:-sides]))
        self._show_mesh(vertices.reshape(-1, 3), faces, caption)

    def _show_mesh(self, vertices, faces, caption):
        if self.currentWidget() is not self.model:
            self.model.clear()
        self.model.set_basis(None, upright=True)
        self.model.set_panel(1, [(vertices, faces, (246, 175, 124))], caption, whole=True)
        self.setCurrentWidget(self.model)
