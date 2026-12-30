"""The live view of a 3D search: the model next to the closest simulated piece so far, which
can be turned with the mouse, how far along the search is, and a Stop button.

Pieces are drawn as crochet (``stitchview``) and grow round by round, in the order the stitches are
made. The search itself tests whole patterns, not rounds, so what grows is the closest pattern
so far; when a closer one is found it is crocheted next. A growing piece costs only its new
stitches, plain meshes are thinned, turning uses a coarser picture until the mouse rests, and
the search sends at most a few updates a second, so watching costs the search almost nothing.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (QCheckBox, QHBoxLayout, QLabel, QPushButton, QScrollArea, QSizePolicy, QSlider, QVBoxLayout,
                               QWidget)

from ..live import Snapshot
from ..stitchview import Canvas, Stitches
from .theme import button, grid

MAX_FACES = 4000
FINE_PIXELS = 900_000  # at most, for a picture at rest
DRAFT_PIXELS = 120_000  # and while it is being turned
TICK = 0.08  # seconds between steps of a growing piece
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
        newF = newF[ok]
        if len(newF):  # each triangle once, still turned the way it was
            newF = newF[np.sort(np.unique(np.sort(newF, axis=1), axis=0, return_index=True)[1])]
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


def _rotation(azimuth, elevation):
    a, e = np.radians(azimuth), np.radians(elevation)
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    return rx @ rz


@dataclass
class Crochet:
    """A piece to draw stitch by stitch: its points, its stitches and a colour (one, or one per point)."""

    V: np.ndarray
    stitches: Stitches
    rgb: object


class _Panel:
    """One side of the view: what is in it, a caption, and the frame it is drawn in. ``grow``: from this
    item on, the stitches appear one after another, ``upto`` of them so far."""

    def __init__(self, items=(), caption: str = "", frame=None, grow: int | None = None):
        self.items = list(items)
        self.V = np.vstack([it.V if isinstance(it, Crochet) else it[0] for it in self.items]) if self.items else None
        self.caption = caption
        if frame is None and self.V is not None:
            c = self.V.mean(axis=0)
            frame = (c, float(np.linalg.norm(self.V - c, axis=1).max()))
        self.frame = frame
        self.grow = grow
        self.upto = 0
        self.canvas = None
        self._drawn = 0

    @property
    def total(self) -> int:
        """How many stitches the growing items have."""
        return 0 if self.grow is None else sum(len(it.stitches) for it in self.items[self.grow:])

    def at(self) -> tuple[int, int]:
        """(which item is growing now, its round, from 1)."""
        left = self.upto
        for k, it in enumerate(self.items[self.grow:], start=self.grow):
            if left <= len(it.stitches):
                return k, int(it.stitches.round[max(left - 1, 0)]) + 1
            left -= len(it.stitches)
        return len(self.items) - 1, self.items[-1].stitches.rounds

    def draw(self, width: int, height: int, turn: np.ndarray, zoom: float) -> None:
        """Draw what is not in the picture yet."""
        if self.canvas is None:
            centre, radius = self.frame
            radius = max(radius, float(np.linalg.norm(self.V - centre, axis=1).max()), 1e-9)
            self.canvas = Canvas(width, height, turn, centre, zoom * 0.44 * min(width, height) / radius)
            self._drawn = 0
            for it in self.items[:self.grow]:
                if isinstance(it, Crochet):
                    self.canvas.crochet(it.stitches, it.V, it.rgb)
                else:
                    self.canvas.mesh(*it)
        if self.grow is None or self._drawn >= self.upto:
            return
        start = 0
        for it in self.items[self.grow:]:
            a, b = max(self._drawn - start, 0), min(self.upto - start, len(it.stitches))
            if a < b:
                self.canvas.crochet(it.stitches, it.V, it.rgb, a, b)
            start += len(it.stitches)
        self._drawn = self.upto


class ShapeView(QWidget):
    """Two pictures side by side (e.g. the model and the closest piece so far), turned together
    by dragging. Each is a list of meshes with their colours, or of crocheted pieces."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(320, 170)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setToolTip("Drag to rotate · Scroll to zoom · Double-click to reset")
        self._drag = None
        self._thin: dict = {}
        self.seconds = 0.0  # how long the last drawing took
        self.ratio = 0.5  # how much of the width the left picture gets
        self._draft = False
        self._rest = QTimer(self)
        self._rest.setSingleShot(True)
        self._rest.setInterval(160)
        self._rest.timeout.connect(self._settle)
        self.clear()

    def clear(self) -> None:
        self.panels = [_Panel(), _Panel()]
        self.zoom = 1.0
        self.azimuth, self.elevation = 35.0, 15.0
        self._thin.clear()
        self.basis = None
        self.update()

    def thinned(self, V, F):
        key = (id(V), id(F), len(V), len(F))
        if key not in self._thin:
            if len(self._thin) > 64:
                self._thin.clear()
            self._thin[key] = (V, F, thin(V, F))  # keep V, F alive so their ids stay theirs
        return self._thin[key][2]

    def set_basis(self, axes, V=None, upright: bool = False) -> None:
        """``upright``: the model's own z axis is up (prepared models), rather than its longest side."""
        if upright:
            self.basis = np.eye(3)
        else:
            self.basis = _view_basis(axes, V) if (axes is not None or V is not None) else None
        self._invalidate()

    def set_panel(self, i: int, meshes, caption: str, frame=None, whole: bool = False,
                  grow: int | None = None) -> None:
        """``meshes``: ``Crochet`` pieces, or (V, F, rgb), thinned here for drawing unless ``whole`` (then
        ``rgb`` may be a colour per triangle). ``grow``: this item and those after it, all crochet,
        start empty and appear with ``set_grown``."""
        items = [m if whole or isinstance(m, Crochet) else (*self.thinned(m[0], m[1]), m[2]) for m in meshes]
        self.panels[i] = _Panel(items, caption, frame, grow)
        if self.basis is None and self.panels[i].V is not None:
            self.basis = _view_basis(None, self.panels[i].V)
        self.update()

    def set_grown(self, i: int, upto: int, caption: str | None = None) -> None:
        """The first ``upto`` stitches of what grows in picture ``i`` are made."""
        panel = self.panels[i]
        if upto < panel.upto:
            panel.canvas = None
        panel.upto = min(upto, panel.total)
        if caption is not None:
            panel.caption = caption
        self.update()

    @property
    def shape(self):
        """(points, triangles) of the right picture; no triangles for a crocheted piece."""
        items = self.panels[1].items
        if not items:
            return None
        return (items[0].V, None) if isinstance(items[0], Crochet) else items[0][:2]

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
        self._turning()

    def mouseReleaseEvent(self, ev):
        self._drag = None
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    def wheelEvent(self, ev):
        self.zoom = float(np.clip(self.zoom * 1.15 ** (ev.angleDelta().y() / 120), 0.25, 8))
        self._turning()

    def mouseDoubleClickEvent(self, ev):
        self.zoom = 1.0
        self.azimuth, self.elevation = 35.0, 15.0
        self._invalidate()

    def _turning(self):
        """Coarse and quick while the view moves; the fine picture follows when it rests."""
        self._draft = True
        self._rest.start()
        self._invalidate()

    def _settle(self):
        self._draft = False
        self._invalidate()

    def _invalidate(self):
        for panel in self.panels:
            panel.canvas = None
        self.update()

    def resizeEvent(self, ev):
        self._invalidate()
        super().resizeEvent(ev)

    # -- drawing
    def _image(self, rect: QRectF, panel: _Panel) -> QImage | None:
        if panel.V is None or rect.width() < 1 or rect.height() < 1:
            return None
        most = DRAFT_PIXELS if self._draft else FINE_PIXELS
        ratio = min(2.0 * self.devicePixelRatioF(), (most / (rect.width() * rect.height())) ** 0.5)
        w, h = max(1, round(rect.width() * ratio)), max(1, round(rect.height() * ratio))
        if panel.canvas is not None and (panel.canvas.w, panel.canvas.h) != (w, h):
            panel.canvas = None
        panel.draw(w, h, _rotation(self.azimuth, self.elevation) @ self.basis, self.zoom)
        return QImage(panel.canvas.rgba.data, w, h, 4 * w, QImage.Format.Format_RGBA8888_Premultiplied)

    def _axes(self, p):
        """Project the model axes with the same camera as the mesh."""
        orientation = _rotation(self.azimuth, self.elevation) @ self.basis
        centre = QPointF(self.width() - 54, 54)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        font = p.font()
        font.setPixelSize(11)
        font.setBold(True)
        p.setFont(font)
        for i in np.argsort(orientation[1])[::-1]:
            colour = QColor(("#f88178", "#9bd579", "#81baff")[i])
            end = centre + QPointF(orientation[0, i], -orientation[2, i]) * 32
            p.setPen(QPen(colour, 2))
            p.drawLine(centre, end)
            p.setBrush(colour)
            p.drawEllipse(end, 8, 8)
            p.setPen(QColor("#182028"))
            p.drawText(QRectF(end.x() - 8, end.y() - 8, 16, 16), Qt.AlignmentFlag.AlignCenter, "XYZ"[i])

    def paintEvent(self, ev):
        w, h = self.width(), self.height() - 24
        left = round(w * self.ratio)
        rects = [QRectF(0, 0, left, h), QRectF(left, 0, w - left, h)]
        if self.panels[0].V is None and not self.panels[0].caption:
            rects = [None, QRectF(0, 0, w, h)]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        grid(p, self.rect())
        p.fillRect(0, h, w, 24, QColor("#292c33"))
        if rects[0] is not None:
            p.fillRect(left, 0, 1, self.height(), QColor("#424650"))
        p.setPen(QColor("#c7ced8"))
        began = time.perf_counter()
        for rect, panel in zip(rects, self.panels):
            if rect is None:
                continue
            img = self._image(rect, panel)
            if img is not None:
                p.drawImage(rect, img)
            p.drawText(QRectF(rect.x(), rect.bottom(), rect.width(), 24), Qt.AlignmentFlag.AlignCenter,
                       self.fontMetrics().elidedText(panel.caption, Qt.TextElideMode.ElideRight,
                                                     int(rect.width()) - 12))
        self.seconds = time.perf_counter() - began
        if self.basis is not None and w >= 460 and h >= 280:
            self._axes(p)
        p.end()


PIECE_RGB = [(230, 140, 100), (110, 160, 230), (120, 200, 120), (200, 120, 220), (240, 200, 80),
             (230, 110, 110), (140, 220, 220), (180, 180, 90)]
TODO_RGB = (104, 110, 122)  # a piece of the toy that is still to be made
MADE_RGB = (238, 214, 178)  # one that is finished
TOY_FACES = 4500  # for the whole toy so far, drawn again whenever the closest shape changes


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
    if s.parts and not s.current and s.made and len(s.made) == len(s.parts):
        return "Every piece is made. Sewing them together and writing the pattern."
    parts = []
    piece = f"{s.piece}: " if s.piece and "piece" in s.piece.lower() else ""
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


_INTRO = ("Comparing stuffed shapes. The closest pattern so far is crocheted round by round. Stop at any time "
          "to keep it.")
_INTRO_TOY = ("Your toy takes shape piece by piece: orange is being shaped now, cream is finished and grey is "
              "still to make. Stop at any time to keep the closest pattern so far.")


class LivePanel(QWidget):
    """Shown while a 3D pattern is being made."""

    stop_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        v = QVBoxLayout(self)
        self.intro = QLabel()
        self.intro.setWordWrap(True)
        v.addWidget(self.intro)
        self.view = ShapeView()
        v.addWidget(self.view, 1)
        self.info = QLabel("Starting…")
        self.info.setWordWrap(True)
        v.addWidget(self.info)
        bar = QHBoxLayout()
        self.stop_btn = QPushButton("Stop and keep closest")
        self.stop_btn.setMinimumHeight(36)
        self.stop_btn.setToolTip("Stop searching and make the pattern from the closest shape found so far")
        self.stop_btn.clicked.connect(self._stop)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._tick)
        bar.addWidget(self.stop_btn)
        bar.addStretch(1)
        v.addLayout(bar)
        self.reset()

    def reset(self) -> None:
        self.view.clear()
        self.view.ratio = 0.5
        self.intro.setText(_INTRO)
        self.info.setText("Starting…")
        self.stop_btn.setEnabled(True)
        self.stop_btn.setText("Stop and keep closest")
        self._version = -1
        self._left_key = None
        self._basis_for = None
        self._frame = None
        self._toy_key = None
        self._toy_frame = None
        self._small: dict = {}  # thinned pieces: they stay the same for most updates
        self._timer.stop()
        self._snap = None
        self._shown = None  # the snapshot whose shape is crocheted now
        self._first = True  # the first time for this piece: it grows on the toy as well

    def _stop(self) -> None:
        self.stop_btn.setEnabled(False)
        self.stop_btn.setText("Stopping…")
        self.stop_requested.emit()

    def _thinned(self, key, V, F, most: int):
        old = self._small.get(key)
        if old is None or old[0] is not V:
            old = self._small[key] = (V, thin(V, F, most))
        return old[1]

    def _toy_of(self, s: Snapshot) -> tuple:
        """What the picture of the toy depends on."""
        return s.current, s.parts, s.made, self._shown

    def _show_toy(self, s: Snapshot) -> None:
        """The whole toy as it is now: finished pieces sewn on, the closest shape so far of the piece
        being made, and the model's own shape for what is still to come."""
        view, made = self.view, s.made or {}
        self._toy_key = self._toy_of(s)
        if self._basis_for is not s.parts:
            allV = np.vstack([V for V, _ in s.parts])
            view.set_basis(None, allV, upright=True)
            self.intro.setText(_INTRO_TOY)
            self._basis_for = s.parts
            c = 0.5 * (allV.min(axis=0) + allV.max(axis=0))  # one frame, so the toy stays put as it changes
            self._toy_frame = (c, float(np.linalg.norm(allV - c, axis=1).max()))
            self._small.clear()
        most = max(400, TOY_FACES // len(s.parts))
        meshes, now, shown = [], [], self._shown
        for k, (V, F) in enumerate(s.parts):
            if k in s.current[:1] and shown is not None:
                now.append(_piece(shown.points, shown.triangles, shown.stitches, SIM_RGB))
            elif k in made:
                meshes.append(_piece(*made[k], SIM_RGB if k in s.current else MADE_RGB))
            else:
                meshes.append((*self._thinned(("model", k), V, F, most), TODO_RGB))
        n = len(made)
        view.ratio = 1.0 if n == len(s.parts) and not s.current else 0.6  # all made: only the toy is left to see
        view._invalidate()
        grow = len(meshes) if self._first and now and isinstance(now[0], Crochet) else None
        view.set_panel(0, meshes + now, f"Your toy so far  ·  {n} of {len(s.parts)} pieces made", self._toy_frame,
                       whole=True, grow=grow)
        if grow is not None:
            view.set_grown(0, view.panels[1].upto)

    def rest(self) -> int:
        """Milliseconds to wait before drawing the next update, so that watching takes only a small
        part of one processor, however slow the computer or big the toy."""
        return int(min(2000, 15000 * self.view.seconds))

    # -- crocheting the closest shape so far
    def _crochet(self, s: Snapshot) -> None:
        """Start making the shape of ``s``, from its first round."""
        self._shown = s
        shape = _piece(s.points, s.triangles, s.stitches, SIM_RGB)
        grow = 0 if isinstance(shape, Crochet) else None
        self.view.set_panel(1, [shape], "", self._frame, grow=grow)
        if grow is None:  # the stitches are not known: only the shape
            self.view.panels[1].caption = "Closest stuffed shape so far"
            return
        self._seconds = growing_time(s.stitches.rounds)
        self._grown = 0.0
        self._ticked = time.monotonic()
        self._timer.start(int(1000 * TICK))

    def _tick(self) -> None:
        """The next few stitches. When the piece is whole and a closer shape was found, make that one."""
        panel = self.view.panels[1]
        if panel.grow is None:
            return
        now = time.monotonic()
        self._grown += min((now - self._ticked) / self._seconds, 0.1)
        self._ticked = now
        if panel.upto >= panel.total:
            newest = self._snap
            if newest is not None and newest.stitches is not None and newest.points is not self._shown.points:
                self._first = False
                self._crochet(newest)
                if newest.parts:
                    self._show_toy(newest)
            return  # else wait: the next closer shape starts it again
        self._grow_to(max(panel.upto + 1, int(self._grown * panel.total)))
        self._timer.start(int(1000 * (TICK if panel.upto < panel.total else 0.8)))

    def _grow_to(self, upto: int) -> None:
        view, s = self.view, self._shown
        panel = view.panels[1]
        view.set_grown(1, upto)
        view.set_grown(1, upto, f"Closest so far  ·  round {panel.at()[1]} of {s.stitches.rounds}")
        if self._first and view.panels[0].grow is not None:
            view.set_grown(0, upto)

    def show_snapshot(self, s: Snapshot) -> None:
        view = self.view
        left_key = (s.current, id(s.model[0]) if s.model is not None else None)
        if left_key != self._left_key:
            self._left_key = left_key
            if s.model is not None and not s.parts:
                if self._basis_for is not s.model[0]:
                    view.set_basis(s.axes, s.model[0])
                    self._basis_for = s.model[0]
                view.set_panel(0, [(s.model[0], s.model[1], MODEL_RGB)], "Your model")
            self._frame = None
            if s.model is not None:
                V = s.model[0]
                c = V.mean(axis=0)
                self._frame = (c, float(np.linalg.norm(V - c, axis=1).max()))
            self._version = -1  # the shape needs drawing in the new frame too
            self._shown, self._first = None, True
            self._timer.stop()
        self._snap = s
        changed = s.version != self._version
        self._version = s.version
        if s.points is None:
            if changed:
                self._shown, self._first = None, True
                self._timer.stop()
                if s.current or not s.parts:
                    view.set_panel(1, [], "The first shapes are being tested…", self._frame)
                elif s.made:
                    view.set_panel(1, [], "Every piece is made")
        elif self._shown is None or s.stitches is None and changed:
            self._crochet(s)
        elif not self._timer.isActive() and s.points is not self._shown.points:
            self._timer.start(0)  # the piece before is whole: this one is next
        if s.parts:
            old, new = self._toy_key, self._toy_of(s)
            if old is None or old[0] != new[0] or any(a is not b for a, b in zip(old[1:], new[1:])):
                self._show_toy(s)
        self.info.setText(describe(s))


def growing_time(rounds: int) -> float:
    """How many seconds a piece takes to appear."""
    return float(np.clip(0.09 * rounds, 1.5, 6.0))


def _piece(V, F, stitches, rgb):
    """A simulated piece to draw: as crochet when its stitches are known."""
    return (*thin(V, F), rgb) if stitches is None else Crochet(np.asarray(V, float), stitches, rgb)


class FinishedPanel(QWidget):
    """The finished toy next to the model: every piece simulated, stuffed and sewn on. It can be
    turned, pulled apart to see how the pieces join, and shown in yarn or piece colours."""

    def __init__(self, parent=None):
        super().__init__(parent)
        v = QVBoxLayout(self)
        self.intro = QLabel("")
        self.intro.setWordWrap(True)
        v.addWidget(self.intro)
        self.view = ShapeView()
        v.addWidget(self.view, 1)
        bar = QHBoxLayout()
        self.apart_label = QLabel("Assembled")
        self.apart = QSlider(Qt.Orientation.Horizontal)
        self.apart.setRange(0, 100)
        self.apart.setToolTip("Slide to pull the pieces apart and see where each one goes")
        self.apart_end = QLabel("Separated")
        self.by_piece = QCheckBox("Colour by piece")
        self.play_btn = button("Watch it being made", "play", "See every piece appear round by round")
        self.play_btn.clicked.connect(self._play)
        bar.addWidget(self.apart_label)
        bar.addWidget(self.apart, 1)
        bar.addWidget(self.apart_end)
        bar.addSpacing(20)
        bar.addWidget(self.by_piece)
        bar.addStretch(0)
        bar.addWidget(self.play_btn)
        v.addLayout(bar)
        self.info = QLabel("")
        self.info.setWordWrap(True)
        v.addWidget(self.info)
        self.finished = None
        self._timer = QTimer(self)
        self._timer.setInterval(int(1000 * TICK))
        self._timer.timeout.connect(self._tick)
        self.apart.valueChanged.connect(self._draw)
        self.by_piece.toggled.connect(self._draw)

    def show_finished(self, finished) -> None:
        self.finished = None  # no drawing while the controls are set
        several = len(finished.pieces) > 1
        for w in (self.apart_label, self.apart, self.apart_end, self.by_piece):
            w.setVisible(several)
        self.apart.setValue(0)
        self.by_piece.setChecked(several and not finished.painted)
        self.intro.setText("Compare the original model with the simulated toy. Drag to rotate both views.")
        self.info.setText(finished.describe())
        self.finished = finished
        self.play_btn.setVisible(all(p.stitches is not None for p in finished.pieces))
        self.view.clear()
        V, F = finished.model
        self.view.set_basis(None, V, upright=True)
        c = 0.5 * (V.min(axis=0) + V.max(axis=0))
        self.view.set_panel(0, [(*thin(V, F, 2 * MAX_FACES), MODEL_RGB)], "Your model", whole=True, frame=(c, float(np.linalg.norm(V - c, axis=1).max())))
        self._draw()

    def _draw(self, *_, grow: int | None = None) -> None:
        if self.finished is None:
            return
        f = self.finished
        self._timer.stop()
        self.play_btn.setText("Watch it being made" if grow is None else "Show the finished toy")
        apart = self.apart.value() / 100
        plain = f.meshes(apart=apart, by_piece=self.by_piece.isChecked(), smooth=0)
        items = [mesh if p.stitches is None else Crochet(p.V + apart * p.apart, p.stitches, rgb)
                 for p, rgb, mesh in zip(f.pieces, f.colours(self.by_piece.isChecked()), plain)]
        self.view.set_panel(1, items, "The finished toy", self.view.panels[0].frame, whole=True, grow=grow)

    def _play(self) -> None:
        """Crochet the toy again, piece by piece, or skip to the end."""
        if self._timer.isActive():
            self._draw()
            return
        self._draw(grow=0)
        self._seconds = min(sum(growing_time(p.stitches.rounds) for p in self.finished.pieces), 40.0)
        self._grown = 0.0
        self._ticked = time.monotonic()
        self._timer.start()

    def _tick(self) -> None:
        if not self.isVisible():  # another tab: go on from here later
            self._ticked = time.monotonic()
            return
        panel, now = self.view.panels[1], time.monotonic()
        self._grown += min((now - self._ticked) / self._seconds, 0.1)
        self._ticked = now
        self.view.set_grown(1, max(panel.upto + 1, int(self._grown * panel.total)))
        if panel.upto >= panel.total:
            self._draw()
            return
        k, rnd = panel.at()
        p = self.finished.pieces[k]
        name = f"{p.label[:1].upper()}{p.label[1:]}  ·  " if p.label else ""
        panel.caption = f"{name}round {rnd} of {p.stitches.rounds}"


def piece_list(split) -> str:
    """The pieces in plain words, for the check before making the pattern."""
    from collections import Counter

    kinds = Counter(p.label.split(" (")[0] for p in split.pieces)
    names = {"body": "body", "head": "head", "leg": "leg", "tail": "tail", "ear": "ear", "arm": "arm", "part": "other part"}
    words = []
    for k in ("body", "head", "arm", "leg", "tail", "ear", "part"):
        n = kinds.get(k, 0)
        if n:
            words.append(f"{n} {names[k]}{'s' if n > 1 else ''}" if n > 1 else f"1 {names[k]}")
    return ", ".join(words)


class CheckPanel(QWidget):
    """Shown before a pattern is made from a model file: the model as it is and as it will be
    crocheted (rebuilt, in pieces), to approve or go back and change the settings."""

    accepted = Signal()
    rejected = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        v = QVBoxLayout(self)
        intro = QLabel("Check the prepared model. Each colour represents a separate crochet piece. "
                       "Drag to rotate both views.")
        intro.setWordWrap(True)
        v.addWidget(intro)
        self.view = ShapeView()
        v.addWidget(self.view, 1)
        self.info = QLabel("")
        self.info.setWordWrap(True)
        self.notes = QScrollArea()
        self.notes.setWidgetResizable(True)
        self.notes.setWidget(self.info)
        self.notes.setMinimumHeight(75)
        self.notes.setMaximumHeight(146)
        self.info.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.info.setTextFormat(Qt.TextFormat.PlainText)
        self.info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.notes)
        bar = QHBoxLayout()
        self.ok_btn = button("Make pattern", "play", primary=True)
        self.back_btn = QPushButton("Change settings")
        for b in (self.ok_btn, self.back_btn):
            b.setMinimumHeight(36)
            bar.addWidget(b)
        bar.addStretch(1)
        v.addLayout(bar)
        self.ok_btn.clicked.connect(self.accepted.emit)
        self.back_btn.clicked.connect(self.rejected.emit)

    def show_prepared(self, P) -> None:
        self.view.clear()
        self.notes.verticalScrollBar().setValue(0)
        Vb, Fb = P.before
        self.view.set_basis(None, P.surf.V, upright=True)
        self.view.set_panel(0, [(Vb, Fb, MODEL_RGB)], "The model as it is")
        split = P.split
        if split is None or len(split.pieces) <= 1:
            self.view.set_panel(1, [(P.surf.V, P.surf.F, PIECE_RGB[0])], "Ready for crochet: one piece")
            text = "It is crocheted in one piece."
        else:
            meshes = [(p.surf.V, p.surf.F, PIECE_RGB[k % len(PIECE_RGB)]) for k, p in enumerate(split.pieces)]
            self.view.set_panel(1, meshes, f"Ready for crochet: {len(split.pieces)} pieces")
            text = f"It is crocheted in {len(split.pieces)} pieces: {piece_list(split)}."
        notes = [n for n in P.notes + (split.notes if split is not None else []) if n]
        if notes:
            text += "\n" + "\n".join(n[:1].upper() + n[1:] + ("" if n.endswith(".") else ".") for n in notes)
        text += "".join("\n" + a[:1].upper() + a[1:] + ("" if a.endswith(".") else ".") for a in P.advice)
        text += ("\nIf a part you want is missing or two parts should be one, go back and choose "
                 "'Keep every detail' or 'Smooth strongly' under Preparation.")
        self.info.setText(text)
