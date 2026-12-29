"""A model made ready for crochet, before any pattern is made: the step an assistant (or a person)
checks first.

``prepare_file`` reads a model, rebuilds it for crochet (``prepare3d``) and cuts it into the pieces
a crocheter would make, in seconds rather than the minutes the patterns take. ``Draft.describe``
and ``Draft.picture`` show what came out: the size, the stitch size, each piece, and where the
rebuilt model lost detail the file had (a pointed ear smoothed round, a thin tail thickened). If
that is not what the toy should be, prepare again with other settings before making the pattern
(``studio.Studio.from_draft``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .chart2d import Gauge


@dataclass
class Draft:
    path: Path
    prepared: object  # prepare3d.Prepared, with its split
    gauge: Gauge  # the stitch size the pieces were cut for
    swatch: Gauge | None
    setup: object  # yarn.YarnSetup
    settings: dict
    letters: dict = field(default_factory=dict)  # piece index in the split -> letter, as the pattern will name it
    lost: dict = field(default_factory=dict)  # letter -> mm the file reaches out beyond the rebuilt piece

    @property
    def split(self):
        return self.prepared.split

    def groups(self) -> list[tuple[str, list[int]]]:
        out: dict[str, list[int]] = {}
        for i, L in sorted(self.letters.items()):
            out.setdefault(L, []).append(i)
        return sorted(out.items())

    def describe(self) -> str:
        P, g = self.prepared, self.gauge
        surf = P.surf
        ext = surf.extents(surf.principal_axes()[1])
        lines = [f"{self.settings.get('name') or self.path.stem}: {ext[0]:.1f} cm long, {ext[1]:.1f} x {ext[2]:.1f} cm "
                 f"across, rebuilt for crochet with '{self.settings.get('prepare')}' smoothing.",
                 f"Stitches about {10 * g.stitch_w_cm:.1f} mm wide, rounds {10 * g.stitch_h_cm:.1f} mm tall "
                 f"({self.settings.get('stitch_size')} stitch size).", "", "Pieces the pattern will have:"]
        join_of = {j.child: j for j in self.split.joins}
        for L, members in self.groups():
            p = self.split.pieces[members[0]]
            j = join_of.get(members[0])
            onto = f", sewn onto {self.letters[j.parent]}" if j is not None else ""
            e = p.surf.extents(p.surf.principal_axes()[1])
            out = self.lost.get(L, 0.0)
            detail = ""
            if out >= 0.5 * 10 * g.stitch_w_cm:
                detail = f"; the model file reaches up to {out:.1f} mm further out (smoothed away: a tip, a ridge)"
            around = e[1] * np.pi / g.stitch_w_cm
            lines.append(f"  {L} {p.label or 'part'}{', make ' + str(len(members)) if len(members) > 1 else ''}{onto}: "
                         f"{e[0]:.1f} cm long, about {around:.0f} stitches around at its widest{detail}")
        notes = list(P.notes) + list(getattr(P, "advice", []) or [])
        if notes:
            lines += ["", "Notes:"] + [f"  {n}" for n in notes]
        return "\n".join(lines)

    def picture(self, panel: int = 300, straight: bool = False):
        from .render3d import MODEL_GREY, PIECE_COLORS, STRAIGHT, VIEWS, offset_colors, scene_image
        from .finish3d import vertex_normals

        P = self.prepared
        V0, F0 = P.before
        rows = [("model file", [(np.asarray(V0, float), np.asarray(F0), np.tile(MODEL_GREY, (len(F0), 1)))], [])]
        surf = P.surf
        d = _file_offset(P)
        top = max(0.5 * self.gauge.stitch_w_cm, float(d.max()))
        rows.append(("rebuilt\n(red: the file\nsticks out\nfurther)", [(surf.V, surf.F, offset_colors(
            d[surf.F].mean(axis=1), top))], []))
        meshes, labels = [], []
        order = sorted(set(self.letters.values()))
        for i, p in enumerate(self.split.pieces):
            L = self.letters.get(i, "?")
            col = np.array(PIECE_COLORS[order.index(L) % len(PIECE_COLORS)] if L in order else MODEL_GREY, float)
            F = p.surf.shown if getattr(p.surf, "shown", None) is not None else p.surf.F
            meshes.append((p.surf.V, F, np.tile(col, (len(F), 1))))
            used = np.unique(F)
            nrm = vertex_normals(p.surf.V, p.surf.F)
            c = p.surf.V[used].mean(axis=0)
            for axis in range(3):
                for sgn in (1, -1):
                    k = used[np.argmax(sgn * (p.surf.V[used] - c)[:, axis])]
                    labels.append((p.surf.V[k], nrm[k], L, (20, 20, 20), (i, L)))
        rows.append(("pieces", meshes, labels))
        return scene_image(rows, views=STRAIGHT if straight else VIEWS, panel=panel,
                           title=f"{self.settings.get('name') or self.path.stem}: the model file, rebuilt for crochet, "
                                 "and cut into pieces",
                           footer=f"red: how far the model file reaches out beyond the rebuilt model, up to "
                                  f"{10 * top:.1f} mm")


def _file_offset(P) -> np.ndarray:
    """For each point of the rebuilt model: how far the model file reaches out beyond it there
    (cm, 0 where it does not): tips and ridges the rebuilding smoothed away. Places where the
    file lies inside are not counted, since files often have parts inside (eyes, a mouth)."""
    from scipy.spatial import cKDTree

    from .compare3d import ModelIndex
    from .studio import _signed

    surf = P.surf
    V0, F0 = (np.asarray(x) for x in P.before)
    pts = np.vstack([V0, V0[F0].mean(axis=1)])
    d = _signed(ModelIndex.of(surf), pts)
    out = np.zeros(len(surf.V))
    keep = d > 0
    if keep.any():
        _, j = cKDTree(surf.V).query(pts[keep])
        np.maximum.at(out, j, d[keep])
    return out


def letters_of(split) -> dict[int, str]:
    """Piece index -> letter, in the order the generator makes and names them (``assembly3d``)."""
    from .assembly3d import _depth, twins

    groups = twins(split)
    join_of = {j.child: j for j in split.joins}
    groups.sort(key=lambda g: (_depth(g[0], join_of), -split.pieces[g[0]].surf.area))
    return {i: chr(ord("A") + n) for n, g in enumerate(groups) for i in g}


def prepare_file(path: str | Path, *, height_cm: float, prepare: str = "some", stitch_size: str = "medium",
                 yarn: str | None = None, hook_mm: float | None = None, gauge: str | Gauge | None = None,
                 name: str | None = None, log=None) -> Draft:
    from .make3d import gauge_for
    from .pieces3d import Piece, Split
    from .prepare3d import find_pieces
    from .prepare3d import prepare as prepare_model
    from .yarn import YarnSetup

    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"no model file at {path}")
    if prepare not in ("none", "some", "strong"):
        raise ValueError("prepare must be none, some or strong")
    if height_cm is None or not 0.5 <= float(height_cm) <= 300:
        raise ValueError("give the toy's length (its longest side) in cm, between 0.5 and 300")
    swatch = Gauge.parse(gauge) if isinstance(gauge, str) else gauge
    setup = YarnSetup(weight=yarn, hook_mm=hook_mm)
    g, _ = gauge_for(setup, swatch, stitch_size=stitch_size, mesh=path, height_cm=height_cm)
    P = prepare_model(path, g, height_cm=height_cm, smooth=prepare, log=log)
    find_pieces(P, g, log=log)
    if P.split is None:
        P.split = Split([Piece(P.surf, None, label="body")], [])
    settings = dict(model=str(path), height_cm=height_cm, prepare=prepare, stitch_size=stitch_size, yarn=yarn,
                    hook_mm=hook_mm, gauge=gauge if isinstance(gauge, str) or gauge is None else
                    f"{gauge.stitches_per_10cm:g}x{gauge.rows_per_10cm:g}", name=name)
    d = Draft(path, P, g, swatch, setup, settings, letters_of(P.split))
    try:
        off = 10 * _file_offset(P)
        from scipy.spatial import cKDTree

        owner = np.full(len(P.surf.V), -1)
        dist = np.full(len(P.surf.V), np.inf)
        for i, p in enumerate(P.split.pieces):
            dd, _ = cKDTree(p.surf.V).query(P.surf.V)
            better = dd < dist
            owner[better], dist[better] = i, dd[better]
        for L, members in d.groups():
            m = np.isin(owner, members)
            if m.any():
                d.lost[L] = float(np.percentile(off[m], 99.5))
    except Exception:  # detail measures are advice only
        pass
    return d
