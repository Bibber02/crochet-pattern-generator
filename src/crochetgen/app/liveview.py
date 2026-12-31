"""The live view of a 3D search: the model next to the closest simulated piece so far, which
can be turned with the mouse, how far along the search is, and a Stop button.

Pieces are drawn as crochet (``stitchview``) and grow round by round, in the order the stitches are
made. The search itself tests whole patterns, not rounds, so what grows is the closest pattern
so far; when a closer one is found it is crocheted next. A growing piece costs only its new
stitches, plain meshes are thinned, and the search sends at most a few updates a second, so
watching costs the search little. The search often finishes a piece sooner than it can be shown;
then the picture runs behind, a little faster, so that every piece is seen growing.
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
from .gpuview import give_up, gpu
from .theme import button, grid

MAX_FACES = 4000
FINE_PIXELS = 900_000  # at most, for a picture at rest
SMOOTH = 0.045  # seconds a drawing may take while turning, before it goes down to the screen's own pixels
TICK = 0.12  # seconds between steps of a growing piece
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
    solid: bool = False  # whole, with its inside out of sight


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
        self._reach = None
        self._chip, self._shapes = None, []  # the items as the graphics chip has them
        self.picture = None  # of what it made the last picture, and that picture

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

    def draw_on(self, chip, width: int, height: int, turn: np.ndarray, zoom: float) -> QImage:
        """The picture, made by the graphics chip."""
        centre, radius = self.frame
        if self._chip is not chip:
            self._chip, self._shapes = chip, [
                chip.crochet(it.stitches, it.V - centre, it.rgb) if isinstance(it, Crochet)
                else chip.mesh(it[0] - centre, it[1], it[2]) for it in self.items]
        left, parts = self.upto, []
        for k, shape in enumerate(self._shapes):
            if self.grow is None or k < self.grow:
                parts.append((shape, None))
            elif left > 0:
                parts.append((shape, left))
                left -= len(self.items[k].stitches)
        reach = self.reach
        return chip.draw(parts, width, height, turn, zoom * 0.44 * min(width, height) / reach, reach)

    def free(self) -> None:
        if self._chip is not None:
            self._chip.free(self._shapes)
            self._chip, self._shapes = None, []

    @property
    def reach(self) -> float:
        """How far anything is from the middle of the frame."""
        if self._reach is None:
            centre, radius = self.frame
            self._reach = max(radius, float(np.linalg.norm(self.V - centre, axis=1).max()), 1e-9)
        return self._reach

    def draw(self, width: int, height: int, turn: np.ndarray, zoom: float) -> None:
        """Draw what is not in the picture yet."""
        if self.canvas is None:
            self.canvas = Canvas(width, height, turn, self.frame[0], zoom * 0.44 * min(width, height) / self.reach)
            self._drawn = 0
            for it in self.items[:self.grow]:
                if isinstance(it, Crochet):
                    self.canvas.crochet(it.stitches, it.V, it.rgb, solid=it.solid)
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
        self.pixels = FINE_PIXELS
        self._fine_seconds = 0.0  # how long drawing everything at its finest takes
        self._rest = QTimer(self)
        self._rest.setSingleShot(True)
        self._rest.setInterval(160)
        self._rest.timeout.connect(self._settle)
        self.clear()

    def clear(self) -> None:
        for panel in getattr(self, "panels", ()):
            panel.free()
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
        self.panels[i].free()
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
        """Always sharp, but without the extra smoothing of edges if that is too slow to follow the mouse."""
        self._draft = True
        self._rest.start()
        self._invalidate()

    def _settle(self):
        self._draft = False
        if self._fine_seconds > SMOOTH:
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
        screen, area = self.devicePixelRatioF(), rect.width() * rect.height()
        turn = _rotation(self.azimuth, self.elevation) @ self.basis
        chip = gpu()
        if chip is not None:
            w, h = max(1, round(rect.width() * screen)), max(1, round(rect.height() * screen))
            what = (w, h, self.azimuth, self.elevation, self.zoom, panel.upto, self.basis.tobytes())
            if panel.picture is None or panel.picture[0] != what:
                try:
                    panel.picture = what, panel.draw_on(chip, w, h, turn, self.zoom)
                except Exception:  # e.g. the driver restarted
                    give_up()
                    return self._image(rect, panel)
            return panel.picture[1]
        fine = max(min(2.0 * screen, (self.pixels / area) ** 0.5), 1.0)
        ratio = min(screen, fine) if self._draft and self._fine_seconds > SMOOTH else fine
        w, h = max(1, round(rect.width() * ratio)), max(1, round(rect.height() * ratio))
        if panel.canvas is not None and (panel.canvas.w, panel.canvas.h) != (w, h):
            panel.canvas = None
        panel.draw(w, h, turn, self.zoom)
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
        whole = any(panel.canvas is None and panel.V is not None for panel in self.panels)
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
        if whole and not self._draft:
            self._fine_seconds = self.seconds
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
_INTRO_TOY = ("Your toy is crocheted round by round: orange is being made now, cream is finished and grey is still "
              "to make. Stop at any time to keep the closest pattern so far.")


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
        self.view.pixels = FINE_PIXELS // 2  # leave the processor to the search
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
        self._whole: dict = {}  # pieces of the toy that have been crocheted here: part -> as they looked then
        self._growing = None  # the one being crocheted now
        self._grown, self._ticked = 0.0, time.monotonic()  # how much of it, and when that was
        self._toy_frame = None
        self._small: dict = {}  # thinned pieces: they stay the same for most updates
        self._timer.stop()
        self._snap = None
        self._shown = None  # the snapshot whose shape is crocheted now

    def _stop(self) -> None:
        self.stop_btn.setEnabled(False)
        self.stop_btn.setText("Stopping…")
        self.stop_requested.emit()

    def _thinned(self, key, V, F, most: int):
        old = self._small.get(key)
        if old is None or old[0] is not V:
            old = self._small[key] = (V, thin(V, F, most))
        return old[1]

    # -- the toy, piece by piece
    def _next_piece(self):
        """(part, points, triangles, stitches) to crochet next: a finished piece that was not shown yet,
        else the closest shape so far of the piece being searched. None: nothing new."""
        s = self._snap
        made = s.made or {}
        for k, piece in made.items():
            if k not in self._whole and piece[2] is not None:
                return k, *piece
        if s.current and s.points is not None and s.stitches is not None:
            k = s.current[0]
            if k not in made and (k not in self._whole or self._whole[k].source is not s.points):
                return k, s.points, s.triangles, s.stitches
        return None

    def _show_toy(self) -> None:
        """Every piece as far as it has been crocheted here, and the model's own shape for the rest."""
        s, view = self._snap, self.view
        made = s.made or {}
        if self._basis_for is not s.parts:
            allV = np.vstack([V for V, _ in s.parts])
            view.set_basis(None, allV, upright=True)
            self.intro.setText(_INTRO_TOY)
            self._basis_for = s.parts
            c = 0.5 * (allV.min(axis=0) + allV.max(axis=0))  # one frame, so the toy stays put as it changes
            self._toy_frame = (c, float(np.linalg.norm(allV - c, axis=1).max()))
            self._small.clear()
        self._toy_key = (s.current, s.parts, s.made, self._growing)
        most = max(400, TOY_FACES // len(s.parts))
        now = self._growing
        items = []
        for k, (V, F) in enumerate(s.parts):
            if now is not None and k == now.part:
                continue
            rgb = SIM_RGB if k in s.current else MADE_RGB
            if k in self._whole and k in made:
                items.append(_piece(*made[k], rgb))
            elif k in self._whole:
                items.append(_piece(self._whole[k].source, None, self._whole[k].stitches, SIM_RGB))
            elif k in made and made[k][2] is None:  # its stitches are not known: only the shape
                items.append(_piece(*made[k], rgb))
            else:
                items.append((*self._thinned(("model", k), V, F, most), TODO_RGB))
        n = sum(k in self._whole or made[k][2] is None for k in made)
        self._count = f"{n} of {len(s.parts)} pieces made"
        upto = 0
        if now is not None:
            old = view.panels[1]
            upto = old.upto if old.grow is not None and old.items[-1].V is now.V else 0
            items.append(Crochet(now.V, now.stitches, SIM_RGB))
        view.set_panel(1, items, f"Your toy so far  ·  {self._count}", self._toy_frame, whole=True,
                       grow=None if now is None else len(items) - 1)
        if now is not None:
            view.set_grown(1, upto)

    def finish(self) -> None:
        """The search is over."""
        self._timer.stop()

    def crocheted(self) -> set[int]:
        """The pieces that have been seen growing until they were whole."""
        return set(self._whole)

    def rest(self) -> int:
        """Milliseconds until the next update of the search is looked at. The picture has its own pace."""
        return int(min(500, 100 + 2000 * self.view.seconds))

    # -- crocheting
    def _start(self, part: int, points, stitches) -> None:
        """Start making a piece, from its first round."""
        self._growing = _Growing(part, points, np.asarray(points, float), stitches)
        self._grown = 0.0
        self._ticked = time.monotonic()
        if self._snap.parts:
            self._show_toy()
        else:
            self.view.set_panel(1, [Crochet(self._growing.V, stitches, SIM_RGB)], "", self._frame, grow=0)
        self._timer.start(int(1000 * TICK))

    def _tick(self) -> None:
        """The next few stitches; after the last one, the next piece."""
        now, s = self._growing, self._snap
        if now is None:
            self._go_on()
            return
        panel = self.view.panels[1]
        behind = sum(k not in self._whole for k in s.made or {} if k != now.part)
        t = time.monotonic()
        self._grown += min((t - self._ticked) * (1 + behind) / growing_time(now.stitches.rounds), 0.1)
        self._ticked = t
        upto = min(max(panel.upto + 1, int(self._grown * panel.total)), panel.total)
        self.view.set_grown(1, upto)
        caption = f"Round {panel.at()[1]} of {now.stitches.rounds}  ·  "
        self.view.set_grown(1, upto, caption + (self._count if s.parts else "closest so far"))
        if upto < panel.total:
            self._timer.start(int(1000 * TICK))
            return
        self._whole[now.part] = now
        self._growing = None
        if s.parts:
            self._timer.start(100 if behind else 600)  # a moment to look at it
        else:
            self._timer.start(800)

    def _go_on(self) -> None:
        """Nothing is being crocheted: start the next piece, if there is one."""
        s = self._snap
        if s is None or self._growing is not None:
            return
        if s.parts:
            piece = self._next_piece()
            if piece is not None:
                self._start(piece[0], piece[1], piece[3])
            elif self._toy_key is None or self._toy_key[0] != s.current or any(
                    a is not b for a, b in zip(self._toy_key[1:], (s.parts, s.made, None))):  # recoloured
                self._show_toy()
        elif s.points is not None and s.stitches is not None:
            old = self._whole.get(0)
            if old is None or old.source is not s.points:
                self._start(0, s.points, s.stitches)

    def show_snapshot(self, s: Snapshot) -> None:
        view = self.view
        changed = s.version != self._version
        self._version, self._snap = s.version, s
        self.info.setText(describe(s))
        if s.parts:
            if not self._timer.isActive():
                self._go_on()
            return
        model_key = id(s.model[0]) if s.model is not None else None
        if model_key != self._left_key:
            self._left_key = model_key
            self._frame = None
            if s.model is not None:
                V = s.model[0]
                view.set_basis(s.axes, V)
                view.set_panel(0, [(V, s.model[1], MODEL_RGB)], "Your model")
                c = V.mean(axis=0)
                self._frame = (c, float(np.linalg.norm(V - c, axis=1).max()))
        if s.points is None:
            if changed or view.panels[1].V is None:  # a new search: nothing of the one before
                self._timer.stop()
                self._growing = None
                self._whole.clear()
                view.set_panel(1, [], "The first shapes are being tested…", self._frame)
        elif s.stitches is None:  # only the shape is known
            if changed:
                view.set_panel(1, [(s.points, s.triangles, SIM_RGB)], "Closest stuffed shape so far", self._frame)
        elif not self._timer.isActive():
            self._go_on()


@dataclass
class _Growing:
    """A piece being crocheted in the picture."""

    part: int
    source: object  # the points as they came, to tell one shape from the next
    V: np.ndarray
    stitches: Stitches


def growing_time(rounds: int) -> float:
    """How many seconds a piece takes to appear."""
    return float(np.clip(0.09 * rounds, 1.5, 6.0))


def _piece(V, F, stitches, rgb):
    """A simulated piece to draw: as crochet when its stitches are known."""
    return (*thin(V, F), rgb) if stitches is None else Crochet(np.asarray(V, float), stitches, rgb, solid=True)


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
        self.play_btn.clicked.connect(self._play_or_skip)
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

    def show_finished(self, finished, crocheted: set | None = None) -> None:
        """``crocheted``: the pieces (by their number in the split) that were already seen growing; the
        others are crocheted here first. None: show the finished toy at once."""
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
        if crocheted is not None and any(p.index not in crocheted for p in finished.pieces) \
                and all(p.stitches is not None for p in finished.pieces):
            self._play(crocheted)

    def _draw(self, *_, done: set | None = None) -> None:
        """The finished toy, or with ``done`` only those pieces, and the rest ready to be crocheted."""
        if self.finished is None:
            return
        f = self.finished
        self._timer.stop()
        self.play_btn.setText("Watch it being made" if done is None else "Show the finished toy")
        apart = self.apart.value() / 100
        by_piece = self.by_piece.isChecked()
        plain = f.meshes(apart=apart, by_piece=by_piece, smooth=0)
        items = [mesh if p.stitches is None else Crochet(p.V + apart * p.apart, p.stitches, rgb, solid=apart == 0)
                 for p, rgb, mesh in zip(f.pieces, f.colours(by_piece), plain)]
        self._order = list(f.pieces)
        grow = None
        if done is not None:
            order = sorted(range(len(items)), key=lambda k: f.pieces[k].index not in done)
            items, self._order = [items[k] for k in order], [f.pieces[k] for k in order]
            grow = sum(p.index in done for p in f.pieces)
        self.view.set_panel(1, items, "The finished toy", self.view.panels[0].frame, whole=True, grow=grow)

    def _play_or_skip(self) -> None:
        if self._timer.isActive():
            self._draw()
        else:
            self._play(set())

    def _play(self, done: set) -> None:
        """Crochet the toy piece by piece, except what is already ``done``."""
        self._draw(done=done)
        self._seconds = min(sum(growing_time(p.stitches.rounds) for p in self._order if p.index not in done), 40.0)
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
        p = self._order[k]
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
