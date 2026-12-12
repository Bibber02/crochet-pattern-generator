"""The live view of a 3D search: the model next to the closest simulated piece so far, which
can be turned with the mouse, how far along the search is, and a Stop button.

Drawing is plain QPainter triangles, far to near. Large meshes are thinned for the view
(vertex clustering) so a frame stays cheap, the model is drawn once per view angle, and the
search sends at most a few updates a second, so watching costs the search almost nothing.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPolygonF
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from ..live import Snapshot

MAX_FACES = 4000
MODEL_RGB = (190, 190, 195)
SIM_RGB = (235, 150, 120)


def thin(V: np.ndarray, F: np.ndarray, max_faces: int = MAX_FACES) -> tuple[np.ndarray, np.ndarray]:
    """A coarser copy of a mesh for drawing: vertices in the same grid cell are merged."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    if len(F) <= max_faces:
        return V, F
    ext = float(np.ptp(V, axis=0).max()) or 1.0
    cells = int(np.sqrt(max_faces / 4)) + 2  # a closed surface has about 4 * cells^2 faces
    for _ in range(8):
        key = np.floor((V - V.min(axis=0)) / (ext / cells)).astype(np.int64)
        _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        sums = np.zeros((len(cnt), 3))
        np.add.at(sums, inv, V)
        newV = sums / cnt[:, None]
        newF = inv[F]
        ok = (newF[:, 0] != newF[:, 1]) & (newF[:, 1] != newF[:, 2]) & (newF[:, 0] != newF[:, 2])
        newF = np.unique(np.sort(newF[ok], axis=1), axis=0) if ok.any() else newF[:0]
        if len(newF) <= max_faces or cells <= 4:
            return newV, newF
        cells = int(cells * 0.8)
    return newV, newF


def _view_basis(axes: np.ndarray | None, V: np.ndarray) -> np.ndarray:
    """Rows: screen right, depth, up, with the model's longest direction up."""
    if axes is None:
        c = V - V.mean(axis=0)
        _, vec = np.linalg.eigh(np.cov(c.T))
        axes = vec[:, ::-1].T
    return np.array([axes[1], axes[2], axes[0]])


def render(img: QImage, rect: QRectF, V: np.ndarray, F: np.ndarray, basis: np.ndarray, azimuth: float,
           elevation: float, scale: float, centre: np.ndarray, rgb) -> None:
    """Draw a shaded mesh into ``rect`` of ``img``."""
    if len(F) == 0:
        return
    a, e = np.radians(azimuth), np.radians(elevation)
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    v = ((V - centre) @ basis.T) @ rz.T @ rx.T
    tri = v[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    light = np.array([-0.4, -0.7, 0.6])
    light /= np.linalg.norm(light)
    shade = 0.35 + 0.65 * np.clip(np.abs(n @ light), 0, 1)
    order = np.argsort(tri[:, :, 1].mean(axis=1))[::-1]  # far to near
    cx, cy = rect.center().x(), rect.center().y()
    xs = cx + tri[order, :, 0] * scale
    ys = cy - tri[order, :, 2] * scale
    cols = (np.array(rgb)[None, :] * shade[order, None]).astype(int)
    p = QPainter(img)
    p.setClipRect(rect)
    for (x0, x1, x2), (y0, y1, y2), (r, g, b) in zip(xs.tolist(), ys.tolist(), cols.tolist()):
        c = QColor(r, g, b)
        p.setPen(c)
        p.setBrush(c)
        p.drawPolygon(QPolygonF([QPointF(x0, y0), QPointF(x1, y1), QPointF(x2, y2)]))
    p.end()


class ShapeView(QWidget):
    """The model (left, grey) and the closest piece so far (right), turned together by dragging."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(360, 220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setToolTip("Drag to turn")
        self.azimuth, self.elevation = 35.0, 15.0
        self._drag = None
        self.clear()

    def clear(self) -> None:
        self.model = None  # (V, F) thinned
        self.shape = None
        self.basis = None
        self._centre = None
        self._radius = None
        self._model_img = None
        self._shape_img = None
        self._key = None
        self.update()

    def set_model(self, model, axes) -> None:
        if model is None:
            self.model, self.basis, self._centre, self._radius = None, None, None, None
        else:
            V, F = thin(*model)
            self.model = (V, F)
            self.basis = _view_basis(axes, V)
            self._centre = V.mean(axis=0)
            self._radius = float(np.linalg.norm(V - self._centre, axis=1).max())
        self._model_img = self._shape_img = None
        self.update()

    def set_shape(self, points, triangles) -> None:
        if points is None:
            self.shape = None
        else:
            self.shape = thin(points, triangles)
            if self.basis is None:  # no model: keep the first shape's directions, so the view holds still
                self.basis = _view_basis(None, self.shape[0])
        self._shape_img = None
        self.update()

    # -- mouse
    def mousePressEvent(self, ev):
        self._drag = ev.position()
        self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, ev):
        if self._drag is None:
            return
        d = ev.position() - self._drag
        self._drag = ev.position()
        self.azimuth = (self.azimuth - d.x() * 0.6) % 360
        self.elevation = float(np.clip(self.elevation + d.y() * 0.6, -89, 89))
        self._model_img = self._shape_img = None
        self.update()

    def mouseReleaseEvent(self, ev):
        self._drag = None
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    def resizeEvent(self, ev):
        self._model_img = self._shape_img = None
        super().resizeEvent(ev)

    # -- drawing
    def _panels(self) -> tuple[QRectF, QRectF]:
        w, h = self.width(), self.height() - 24
        if self.model is None:
            return None, QRectF(0, 0, w, h)
        return QRectF(0, 0, w / 2, h), QRectF(w / 2, 0, w / 2, h)

    def _layout(self, rect: QRectF, V: np.ndarray):
        basis = self.basis if self.basis is not None else _view_basis(None, V)
        centre = self._centre if self._centre is not None else V.mean(axis=0)
        radius = self._radius if self._radius is not None else float(np.linalg.norm(V - centre, axis=1).max())
        if self._centre is not None:
            # the piece is aligned to the model: same centre and scale, so sizes compare directly
            radius = max(radius, float(np.linalg.norm(V - centre, axis=1).max()))
        scale = 0.46 * min(rect.width(), rect.height()) / max(radius, 1e-9)
        return basis, centre, scale

    def _image(self, rect: QRectF, mesh, rgb) -> QImage:
        img = QImage(int(rect.width()), int(rect.height()), QImage.Format.Format_ARGB32_Premultiplied)
        img.fill(Qt.GlobalColor.transparent)
        if mesh is not None:
            basis, centre, scale = self._layout(QRectF(0, 0, rect.width(), rect.height()), mesh[0])
            render(img, QRectF(0, 0, rect.width(), rect.height()), mesh[0], mesh[1], basis, self.azimuth,
                   self.elevation, scale, centre, rgb)
        return img

    def paintEvent(self, ev):
        left, right = self._panels()
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("white"))
        p.setPen(QColor(80, 80, 80))
        if left is not None:
            if self._model_img is None:
                self._model_img = self._image(left, self.model, MODEL_RGB)
            p.drawImage(left.topLeft(), self._model_img)
            p.drawText(QRectF(left.x(), left.bottom(), left.width(), 24), Qt.AlignmentFlag.AlignCenter,
                       "Your model")
        if self._shape_img is None:
            self._shape_img = self._image(right, self.shape, SIM_RGB)
        p.drawImage(right.topLeft(), self._shape_img)
        label = "Closest crocheted shape so far (simulated, stuffed)" if self.shape is not None else \
            "The first shapes are being tested…"
        p.drawText(QRectF(right.x(), right.bottom(), right.width(), 24), Qt.AlignmentFlag.AlignCenter, label)
        p.end()


def closeness(score: float) -> str:
    """The search's score (about the fraction of the size the piece is off) in plain words."""
    pct = 100 * score
    word = "very close" if score < 0.02 else "close" if score < 0.04 else "roughly right" if score < 0.08 \
        else "still far off"
    return f"{word} (about {pct:.1f}% off the model)"


def duration(seconds: float) -> str:
    if seconds < 60:
        return "less than a minute"
    m = int(round(seconds / 60))
    if m < 60:
        return f"about {m} minute{'s' if m != 1 else ''}"
    h, m = divmod(m, 60)
    return f"about {h} h {m:02d} min"


def describe(s: Snapshot) -> str:
    """One or two lines about how far along the search is, for someone who crochets."""
    parts = []
    piece = f"{s.piece}: " if s.piece and "piece" in s.piece else ""
    if s.expected:
        parts.append(f"{piece}tested {s.sims} of up to {s.expected} possible patterns")
    else:
        parts.append(f"{piece}tested {s.sims} possible patterns")
    if s.score is not None:
        parts.append("the closest so far is " + closeness(s.score))
    line = ", ".join(parts) + "."
    left = s.seconds_left
    if s.stopping:
        line += "\nStopping: finishing the patterns being tested right now, then keeping the closest."
    elif left is not None:
        line += f"\nTime left: {duration(left)} at most" + (" for this piece." if piece else ".")
    return line[:1].upper() + line[1:]


class LivePanel(QWidget):
    """Shown while a 3D pattern is being made."""

    stop_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        v = QVBoxLayout(self)
        intro = QLabel("The app tries many possible patterns, simulates how each would look crocheted and "
                       "stuffed, and keeps the one closest to your model. You can watch it get closer here. "
                       "If the shape already looks good enough, press Stop: the closest pattern so far is kept.")
        intro.setWordWrap(True)
        v.addWidget(intro)
        self.view = ShapeView()
        v.addWidget(self.view, 1)
        self.info = QLabel("Starting…")
        self.info.setWordWrap(True)
        v.addWidget(self.info)
        bar = QHBoxLayout()
        self.stop_btn = QPushButton("Stop, this is good enough")
        self.stop_btn.setMinimumHeight(36)
        self.stop_btn.setToolTip("Stop searching and make the pattern from the closest shape found so far")
        self.stop_btn.clicked.connect(self._stop)
        bar.addWidget(self.stop_btn)
        bar.addStretch(1)
        v.addLayout(bar)
        self._version = -1
        self._model_id = None

    def reset(self) -> None:
        self.view.clear()
        self.info.setText("Starting…")
        self.stop_btn.setEnabled(True)
        self.stop_btn.setText("Stop, this is good enough")
        self._version = -1
        self._model_id = None

    def _stop(self) -> None:
        self.stop_btn.setEnabled(False)
        self.stop_btn.setText("Stopping…")
        self.stop_requested.emit()

    def show_snapshot(self, s: Snapshot) -> None:
        mid = id(s.model[0]) if s.model is not None else None
        if mid != self._model_id:
            self._model_id = mid
            self.view.set_model(s.model, s.axes)
        if s.version != self._version:
            self._version = s.version
            self.view.set_shape(s.points, s.triangles)
        self.info.setText(describe(s))
