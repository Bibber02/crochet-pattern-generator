"""Pictures for 3D results: target vs simulated outline, and a shaded preview."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .profile3d import Profile

INK = (20, 20, 20)
TARGET = (150, 150, 150)
SIM = (30, 100, 200)


def profile_image(target: Profile, sim_r: np.ndarray, sim_z: np.ndarray, *, size: int = 700,
                  title: str = "") -> Image.Image:
    """Side view: the target outline (grey) and the simulated piece (blue), both sides mirrored.
    Dots mark where each round sits on the simulated piece."""
    sim_z = sim_z - sim_z.min()
    W = max(target.max_radius, float(np.max(sim_r))) * 2
    H = max(target.height, float(np.ptp(sim_z)))
    pad = 50
    scale = (size - 2 * pad) / max(W, H, 1e-9)
    im = Image.new("RGB", (size, size + 40), "white")
    d = ImageDraw.Draw(im)
    cx = size / 2
    base = size - pad

    def pts(r, z, side):
        return [(cx + side * ri * scale, base - zi * scale) for ri, zi in zip(r, z)]

    for side in (-1, 1):
        d.line(pts(target.r, target.z - target.z.min(), side), fill=TARGET, width=3)
        d.line(pts(sim_r, sim_z, side), fill=SIM, width=2)
        for x, y in pts(sim_r[1:-1], sim_z[1:-1], side):
            d.ellipse([x - 2.5, y - 2.5, x + 2.5, y + 2.5], fill=SIM)
    d.line([(cx, pad - 10), (cx, base + 10)], fill=(220, 220, 220))
    f = ImageFont.load_default(size=14)
    if title:
        d.text((pad, 12), title, fill=INK, font=f)
    # 1 cm scale bar
    d.line([(pad, size + 10), (pad + scale, size + 10)], fill=INK, width=3)
    d.text((pad + scale + 8, size + 10), "1 cm", fill=INK, font=f, anchor="lm")
    d.text((size - pad, size + 10), "grey: target   blue: simulated, dots = rounds", fill=INK, font=f, anchor="rm")
    return im


def preview_image(positions: np.ndarray, triangles: np.ndarray, *, size: int = 600,
                  azimuth: float = 35.0, elevation: float = 15.0,
                  color: tuple[int, int, int] = (235, 150, 120)) -> Image.Image:
    """Shaded view of the simulated shape (painter's algorithm, no extra dependencies)."""
    x = positions - positions[triangles.ravel()].mean(axis=0)
    # make the shape's own axis vertical: from first to last point of the build
    a, e = np.radians(azimuth), np.radians(elevation)
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    v = x @ rz.T @ rx.T  # view: x right, z up, y depth
    tri = v[triangles]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    light = np.array([-0.4, -0.7, 0.6])
    light /= np.linalg.norm(light)
    shade = 0.35 + 0.65 * np.clip(np.abs(n @ light), 0, 1)
    order = np.argsort(tri[:, :, 1].mean(axis=1))[::-1]  # far to near
    ext = max(np.ptp(v[:, 0]), np.ptp(v[:, 2]), 1e-9)
    s = (size * 0.85) / ext
    im = Image.new("RGB", (size, size), "white")
    d = ImageDraw.Draw(im)
    cx, cy = size / 2, size / 2
    for i in order:
        p = [(cx + q[0] * s, cy - q[2] * s) for q in tri[i]]
        c = tuple(int(ch * shade[i]) for ch in color)
        d.polygon(p, fill=c, outline=c)
    return im


def _deviation_color(d: np.ndarray, top: float) -> np.ndarray:
    """0 cm = blue, ``top`` cm or more = red, through yellow."""
    t = np.clip(d / max(top, 1e-9), 0, 1)[:, None]
    blue, yellow, red = np.array([40, 110, 210]), np.array([240, 200, 60]), np.array([215, 50, 40])
    return np.where(t < 0.5, blue + (yellow - blue) * (t / 0.5), yellow + (red - yellow) * ((t - 0.5) / 0.5))


def _draw(d: ImageDraw.ImageDraw, v: np.ndarray, tris: np.ndarray, colors: np.ndarray, cx: float, cy: float,
          s: float) -> None:
    tri = v[tris]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    light = np.array([-0.4, -0.7, 0.6])
    light /= np.linalg.norm(light)
    shade = 0.4 + 0.6 * np.clip(np.abs(n @ light), 0, 1)
    for i in np.argsort(tri[:, :, 1].mean(axis=1))[::-1]:
        p = [(cx + q[0] * s, cy - q[2] * s) for q in tri[i]]
        c = tuple(int(ch) for ch in colors[i] * shade[i])
        d.polygon(p, fill=c, outline=c)


def compare_image(target_V: np.ndarray, target_F: np.ndarray, sim_V: np.ndarray, sim_F: np.ndarray,
                  sim_dist: np.ndarray, *, axes: np.ndarray, panel: int = 330, title: str = "") -> Image.Image:
    """The model (grey) next to the simulated stuffed piece coloured by how far each part is
    from the model, from the front and from the side. ``axes``: the model's principal axes
    (the first is drawn vertical)."""
    centre = target_V.mean(axis=0)
    base = np.array([axes[1], axes[2], axes[0]])  # x right, y depth, z up
    views = []
    for turn in (0.0, 90.0):
        a = np.radians(turn + 20)
        e = np.radians(12)
        rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
        views.append(rx @ rz @ base)
    pts = [(target_V - centre), (sim_V - centre)]
    ext = max(np.ptp(p @ R.T, axis=0)[[0, 2]].max() for p in pts for R in views)
    s = panel * 0.85 / max(ext, 1e-9)
    # colour scale: up to 5% of the model's length, or further if the simulation strays further
    top = max(float(np.percentile(sim_dist, 99)), 0.05 * float(np.ptp(target_V @ axes[0])))
    head = 50
    im = Image.new("RGB", (4 * panel, head + panel + 50), "white")
    d = ImageDraw.Draw(im)
    f = ImageFont.load_default(size=14)
    grey = np.tile(np.array([175.0, 175.0, 175.0]), (len(target_F), 1))
    fcol = _deviation_color(sim_dist[sim_F].mean(axis=1), top)
    k = 0
    for R in views:
        for V, F, col in ((pts[0], target_F, grey), (pts[1], sim_F, fcol)):
            _draw(d, V @ R.T, F, col, panel * (k + 0.5), head + panel / 2, s)
            k += 1
    for i, label in enumerate(["model, front", "simulated, front", "model, side", "simulated, side"]):
        d.text((panel * (i + 0.5), head - 8), label, fill=INK, font=f, anchor="mm")
    if title:
        d.text((10, 8), title, fill=INK, font=f)
    # colour key and scale bar
    y = head + panel + 8
    for i in range(200):
        c = tuple(int(x) for x in _deviation_color(np.array([i / 199 * top]), top)[0])
        d.line([(20 + i, y), (20 + i, y + 12)], fill=c)
    d.text((20, y + 16), "0 cm", fill=INK, font=f)
    d.text((220, y + 16), f"{top:.1f} cm from the model", fill=INK, font=f, anchor="ra")
    d.line([(4 * panel - 40 - s, y + 6), (4 * panel - 40, y + 6)], fill=INK, width=3)
    d.text((4 * panel - 48 - s, y + 6), "1 cm", fill=INK, font=f, anchor="rm")
    return im


PIECE_COLORS = [(230, 140, 110), (120, 170, 220), (150, 200, 120), (235, 200, 90), (190, 140, 210),
                (110, 200, 190), (240, 160, 190), (180, 180, 180), (200, 120, 90), (120, 140, 200)]


def pieces_image(surfaces: list[tuple[np.ndarray, np.ndarray]], labels: list[str], *, panel: int = 420,
                 title: str = "") -> Image.Image:
    """All pieces where they sit on the model, one colour each, from the front and the side
    (the model file's z axis up), with a key."""
    allV = np.vstack([V for V, _ in surfaces])
    centre = allV.mean(axis=0)
    views = []
    for turn in (20.0, 110.0):
        a, e = np.radians(turn), np.radians(12)
        rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
        views.append(rx @ rz)
    ext = max(np.ptp(allV, axis=0).max(), 1e-9)
    s = panel * 0.85 / ext
    key_h = 22 * ((len(labels) + 1) // 2) + 10
    im = Image.new("RGB", (2 * panel, panel + 30 + key_h), "white")
    d = ImageDraw.Draw(im)
    if title:
        d.text((10, 8), title, fill=(0, 0, 0))
    for k, R in enumerate(views):
        V = np.vstack([V for V, _ in surfaces])
        F = np.vstack([Fi + off for (Vi, Fi), off in zip(surfaces, np.cumsum([0] + [len(Vi) for Vi, _ in surfaces[:-1]]))])
        col = np.vstack([np.tile(PIECE_COLORS[i % len(PIECE_COLORS)], (len(Fi), 1))
                         for i, (_, Fi) in enumerate(surfaces)]).astype(float)
        v = (V - centre) @ R.T
        _draw(d, v, F, col, panel * k + panel / 2, 30 + panel / 2, s)
    y = panel + 36
    for i, lab in enumerate(labels):
        x = 10 + (i % 2) * panel
        yy = y + 22 * (i // 2)
        d.rectangle([x, yy, x + 14, yy + 14], fill=PIECE_COLORS[i % len(PIECE_COLORS)])
        d.text((x + 20, yy + 1), lab, fill=(0, 0, 0))
    return im


def colored_preview(positions: np.ndarray, triangles: np.ndarray, rounds: list[list[int]],
                    stitch_rgb: list[np.ndarray], *, axes: np.ndarray | None = None, panel: int = 420,
                    title: str = "") -> Image.Image:
    """The simulated piece in its yarn colours, from the front and the back."""
    rgb_v = np.full((len(positions), 3), 200.0)
    for idx, rgb in zip(rounds, stitch_rgb):
        n = min(len(idx), len(rgb))
        rgb_v[np.asarray(idx[:n])] = rgb[:n]
    # nodes without a stitch (ring centre, closing point): colour of the nearest stitch round
    ring = [i for r in rounds for i in r]
    if ring:
        rgb_v[[i for i in range(len(positions)) if i not in set(ring)]] = rgb_v[ring].mean(axis=0)
    tri_rgb = rgb_v[triangles].mean(axis=1)
    c = positions.mean(axis=0)
    base = np.eye(3) if axes is None else np.array([axes[1], axes[2], axes[0]])
    x = (positions - c) @ base.T
    ext = max(np.ptp(x, axis=0).max(), 1e-9)
    s = panel * 0.85 / ext
    im = Image.new("RGB", (2 * panel, panel + 30), "white")
    d = ImageDraw.Draw(im)
    if title:
        d.text((10, 8), title, fill=(0, 0, 0))
    for k, turn in enumerate((20.0, 200.0)):
        a, e = np.radians(turn), np.radians(12)
        rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
        _draw(d, x @ (rx @ rz).T, triangles, tri_rgb, panel * k + panel / 2, 30 + panel / 2, s)
    return im


def finished_image(finished, *, width: int = 1260, title: str = "", by_piece: bool = False) -> Image.Image:
    """The model above the finished toy (``finish3d.Finished``: every piece simulated, stuffed and
    sewn on), from the front, the side and the back."""
    from .stitchview import Canvas

    turns = (("front", 20.0), ("side", 110.0), ("back", 200.0))
    V0, F0 = finished.model
    toy = finished.meshes(by_piece=by_piece, smooth=0)
    centre = 0.5 * (V0.min(axis=0) + V0.max(axis=0))
    e = np.radians(12)
    rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    views = []
    for _, turn in turns:
        a = np.radians(turn)
        views.append(rx @ np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]))
    allV = np.vstack([V0] + [V for V, _, _ in toy]) - centre
    lo = np.min([(allV @ R.T).min(axis=0) for R in views], axis=0)
    hi = np.max([(allV @ R.T).max(axis=0) for R in views], axis=0)
    col = width // len(views)
    s = 0.9 * min(col / (2 * max(-lo[0], hi[0])), 1.3 * col / (hi[2] - lo[2]))
    row = int(s * (hi[2] - lo[2]) / 0.9)
    head = 34 if title else 8
    k = 2  # drawn twice as large, then shrunk: smooth edges
    im = Image.new("RGB", (k * width, k * (head + 2 * (row + 26) + 26)), "white")
    d = ImageDraw.Draw(im)
    f = ImageFont.load_default(size=k * 14)
    if title:
        d.text((k * 10, k * 8), title, fill=INK, font=f)
    for r, what in enumerate(("model", "finished toy")):
        top = head + r * (row + 26)
        for c, ((name, _), R) in enumerate(zip(turns, views)):
            canvas = Canvas(k * col, k * row, R, centre + 0.5 * (hi[2] + lo[2]) * R[2], k * s)
            if r == 0:
                canvas.mesh(V0, F0, (180, 180, 185))
            else:
                for piece, rgb, (V, F, C) in zip(finished.pieces, finished.colours(by_piece), toy):
                    if piece.stitches is None:
                        canvas.mesh(V, F, C)
                    else:
                        canvas.crochet(piece.stitches, piece.V, rgb)
            tile = Image.fromarray(canvas.rgba)
            im.paste(tile, (k * col * c, k * top), tile)
            d.text((k * col * (c + 0.5), k * (top + row + 12)), f"{what}, {name}", fill=INK, font=f, anchor="mm")
    y = k * (head + 2 * (row + 26) + 10)
    d.line([(k * (width - 30 - s), y), (k * (width - 30), y)], fill=INK, width=3 * k)
    d.text((k * (width - 38 - s), y), "1 cm", fill=INK, font=f, anchor="rm")
    return im.resize((im.width // k, im.height // k), Image.LANCZOS)


# ------------------------------------------------------------------ pictures for a design session

VIEWS = (("front", 20.0), ("right", 110.0), ("back", 200.0), ("left", 290.0))
STRAIGHT = (("front", 0.0), ("right", 90.0), ("back", 180.0), ("left", 270.0))
MODEL_GREY = (180.0, 180.0, 185.0)
AXIS_COLORS = {"x": (200, 60, 50), "y": (40, 150, 60), "z": (40, 90, 200)}


def view_matrix(turn: float, elevation: float = 12.0) -> np.ndarray:
    """Rotation from model coordinates (z up) to a view: x to the right, y away from the
    camera, z up the picture. ``turn``: degrees around the vertical axis."""
    a, e = np.radians(turn), np.radians(elevation)
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    return rx @ rz


def offset_colors(d: np.ndarray, top: float) -> np.ndarray:
    """Signed distance from the model: inside (negative) blue, on it pale, outside red."""
    t = np.clip(np.asarray(d, float) / max(top, 1e-9), -1, 1)[:, None]
    blue, pale, red = np.array([45.0, 105, 205]), np.array([226.0, 222, 214]), np.array([215.0, 60, 40])
    return np.where(t < 0, pale + (blue - pale) * (-t), pale + (red - pale) * t)


def scene_image(rows, *, views=VIEWS, panel: int = 300, title: str = "", footer: str = "",
                centre: np.ndarray | None = None, fit: np.ndarray | None = None, supersample: int = 2) -> Image.Image:
    """Rows of shaded meshes, each seen from every view in ``views`` ((name, turn) pairs), all at
    one scale so sizes compare. ``rows``: (label, meshes, labels) with meshes (V, F, colour per
    face) and labels (point, outward normal, text, colour[, key]), each text (or key, to show the
    same text in several places) drawn once per view where it faces the camera most and nothing is
    in front of it. ``fit``: points that must fit in every
    panel (default: everything), to look closer at part of a scene; the rest is cut off at the
    panel's edge. Each panel has a small key of the model's x, y, z axes."""
    from scipy.spatial import cKDTree

    k = max(1, int(supersample))
    Rs = [view_matrix(t) for _, t in views]
    allV = np.vstack([V for _, meshes, _ in rows for V, _, _ in meshes])
    box = allV if fit is None else np.asarray(fit, float)
    if centre is None:
        centre = 0.5 * (box.min(axis=0) + box.max(axis=0))
    lo = np.min([((box - centre) @ R.T).min(axis=0) for R in Rs], axis=0)
    hi = np.max([((box - centre) @ R.T).max(axis=0) for R in Rs], axis=0)
    s = 0.86 * min(panel / max(2 * max(-lo[0], hi[0]), 1e-9), panel / max(hi[2] - lo[2], 1e-9))
    head = 30 if title else 6
    cap = 22  # view names
    left = 92  # row labels
    width = left + panel * len(views)
    height = head + cap + panel * len(rows) + (34 if footer else 26)
    im = Image.new("RGB", (k * width, k * height), "white")
    d = ImageDraw.Draw(im)
    f = ImageFont.load_default(size=k * 14)
    small = ImageFont.load_default(size=k * 12)
    if title:
        d.text((k * 10, k * 8), title, fill=INK, font=f)
    for c, (name, _) in enumerate(views):
        d.text((k * (left + panel * (c + 0.5)), k * (head + cap / 2)), name, fill=INK, font=f, anchor="mm")
    zmid = 0.5 * (hi[2] + lo[2])
    depth_tol = 0.03 * float(np.ptp(box, axis=0).max())
    for r, (label, meshes, labels) in enumerate(rows):
        top = head + cap + r * panel
        for line, txt in enumerate(str(label).split("\n")):
            d.text((k * 8, k * (top + panel / 2 - 8 + 16 * line)), txt, fill=INK, font=f if line == 0 else small,
                   anchor="lm")
        if not meshes:
            continue
        V = np.vstack([m[0] for m in meshes]) - centre
        offs = np.cumsum([0] + [len(m[0]) for m in meshes[:-1]])
        F = np.vstack([m[1] + o for m, o in zip(meshes, offs)])
        C = np.vstack([np.asarray(m[2], float) for m in meshes])
        for c, R in enumerate(Rs):
            tile = Image.new("RGB", (k * panel, k * panel), "white")
            td = ImageDraw.Draw(tile)
            cx, cy = panel / 2, panel / 2 + s * zmid
            v = V @ R.T
            _draw(td, v, F, C, k * cx, k * cy, k * s)
            if labels:
                mid = v[F].mean(axis=1)
                tree = cKDTree(mid[:, [0, 2]])
                best: dict = {}  # each text (or key) once per view: where it faces the camera most
                for item in labels:
                    p, n, txt, col = item[:4]
                    key = item[4] if len(item) > 4 else txt
                    q = (np.asarray(p, float) - centre) @ R.T
                    facing = -(np.asarray(n, float) @ R.T)[1]
                    if facing < 0.15:
                        continue  # faces away from the camera
                    near = tree.query_ball_point(q[[0, 2]], r=6.0 / s)  # within 6 pixels
                    if near and mid[near, 1].min() < q[1] - depth_tol:
                        continue  # something is in front of it
                    if key not in best or facing > best[key][0]:
                        best[key] = (facing, q, col, txt)
                for _, q, col, txt in best.values():
                    x, y = k * (cx + q[0] * s), k * (cy - q[2] * s)
                    td.text((x, y), txt, fill=col, font=small, anchor="mm", stroke_width=k * 2, stroke_fill="white")
            _axes_key(td, R, k * 24, k * (panel - 24), k)
            im.paste(tile, (k * (left + panel * c), k * top))
    if footer:
        d.text((k * 10, k * (height - 18)), footer, fill=INK, font=small, anchor="lm")
    bar = next((b for b in (1.0, 0.5, 0.2, 0.1) if b * s <= width / 4), 0.1)
    d.line([(k * (width - 30 - bar * s), k * (height - 14)), (k * (width - 30), k * (height - 14))], fill=INK,
           width=3 * k)
    d.text((k * (width - 38 - bar * s), k * (height - 14)), "1 cm" if bar == 1 else f"{10 * bar:g} mm", fill=INK,
           font=small, anchor="rm")
    return im.resize((width, height), Image.LANCZOS) if k > 1 else im


def _axes_key(d: ImageDraw.ImageDraw, R: np.ndarray, x0: float, y0: float, k: int) -> None:
    """Which way the model's x, y and z axes point in this view."""
    f = ImageFont.load_default(size=k * 11)
    for i, name in enumerate("xyz"):
        v = R[:, i]
        tip = (x0 + 16 * k * v[0], y0 - 16 * k * v[2])
        col = AXIS_COLORS[name]
        if np.hypot(v[0], v[2]) < 0.25:  # along the line of sight
            d.ellipse([x0 - 2 * k, y0 - 2 * k, x0 + 2 * k, y0 + 2 * k], outline=col, width=k)
            d.text((x0 + 5 * k, y0 + 5 * k), ("+" if v[1] < 0 else "-") + name, fill=col, font=f, anchor="lt")
            continue
        d.line([(x0, y0), tip], fill=col, width=2 * k)
        d.text((x0 + 22 * k * v[0], y0 - 22 * k * v[2]), name, fill=col, font=f, anchor="mm")


def disc(point: np.ndarray, normal: np.ndarray, radius: float, rgb, sides: int = 10,
         lift: float = 0.02) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A small flat disc lying on a surface (to mark a spot such as an eye), as (V, F, colours)."""
    n = np.asarray(normal, float)
    n = n / max(np.linalg.norm(n), 1e-12)
    a = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(n, a)
    t = 2 * np.pi * np.arange(sides) / sides
    c = np.asarray(point, float) + lift * n
    V = np.vstack([c, c + radius * (np.outer(np.cos(t), a) + np.outer(np.sin(t), b))])
    F = np.array([[0, 1 + i, 1 + (i + 1) % sides] for i in range(sides)])
    return V, F, np.tile(np.asarray(rgb, float), (sides, 1))
