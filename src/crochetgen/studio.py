"""Refine a generated 3D pattern by hand, or with an assistant, measuring every change.

The generator (``make3d``) finds the pattern whose simulated, stuffed shape comes closest to the
model. Some changes it cannot judge, and they often decide how a toy looks: a cat's ears are
pointed even where the model was smoothed round, a snout reads better when it sticks out a
little, eyes go where the face looks friendly. Those are judgment calls. A ``Studio`` keeps a
design session in which they are made round by round:

- ``Studio.open`` makes the pattern with the generator and keeps what it found: the model, the
  pieces it was cut into and, for each piece, where its rounds lie on the model.
- ``Studio.edit`` changes a piece: rewrite rounds as a crocheter writes them, change stitch
  counts (the increases and decreases are placed again), add notes, mark spots such as eyes,
  choose how firmly a piece is stuffed, or move where it is sewn on. Every change is checked
  (the stitch counts must add up), simulated stuffed, compared with the model, and the whole toy
  is put together again. A change that does not check is not made.
- Every change is a new version of the piece: ``undo`` and ``use_version`` go back.
- ``rounds`` gives, per round, how wide the model and the simulated piece are and how far the
  piece bulges out or pulls in; ``picture`` draws the model next to a piece or the whole toy.
- ``save`` writes the pattern, the PDF and the pictures as the generator does, plus a list of
  the changes and a session file to carry on from.

``mcp_server`` offers all of this to a language model over the Model Context Protocol; the same
calls work from Python.
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .amigurumi import _with_notes
from .assembly3d import AssemblyResult, PieceResult, _report, _text, placements, write_assembly_files
from .chart2d import Gauge
from .checker import Severity, check
from .compare3d import ModelIndex, surface_fit
from .fabric3d import use_material
from .finish3d import put_together, vertex_normals
from .geodesic3d import (GeoPlan, GeoResult, GeoTarget, dent_warnings, place_stitches, seam_error,
                         shape_warnings)
from .mesh3d import Surface, loop_length, project_on_loop, resample_loop
from .pattern import Pattern, Row, RowKind, ShortRows
from .pieces3d import Piece, Split
from .rounds import GOLDEN, plan_round
from .compress import compress
from .simulate import simulate
from .stitches import Terms
from .text import ParseError, parse, write

STUFFING = {"none": 0.0, "light": 0.03, "regular": 0.05, "firm": 0.07}
OPS = ("replace", "insert", "delete", "count", "note", "stuffing", "mark", "unmark", "sew_at")


class EditError(ValueError):
    """A change that cannot be made as asked; the message says why, in crochet terms."""


@dataclass(frozen=True)
class Spot:
    """A marked place on a piece (an eye, the nose), kept as a point on the model (cm), so it
    stays in place when rounds around it change. Its round and stitch are found again for every
    version of the piece."""

    label: str
    point: tuple[float, float, float]


@dataclass
class Version:
    why: str
    rows: list[Row]  # magic ring first; notes are only those added by hand
    levels: np.ndarray  # where each round starts out on the model: its distance from the start, cm
    geo: GeoResult
    stuffing: str | None = None  # a key of STUFFING, None: as generated
    spots: tuple[Spot, ...] = ()
    seats: dict = field(default_factory=dict)  # copy (1, 2, ...) -> point on the parent piece, cm
    toy: tuple[float, float] | None = None  # the whole toy after this change: (mean, 90%) cm from the model
    changes: list[str] = field(default_factory=list)
    base: int | None = None  # the version (index) this one was made from; None: the generator's


@dataclass
class PieceState:
    piece: PieceResult
    versions: list[Version]
    at: int = 0
    target: GeoTarget | None = None
    parent: str | None = None  # letter of the piece it is sewn onto

    def lineage(self) -> list[int]:
        """The versions (indices) the one in use was made from, the generator's first."""
        out, i = [], self.at
        while i is not None and i not in out:
            out.append(i)
            i = self.versions[i].base
        if out[-1] != 0:
            out.append(0)
        return out[::-1]

    @property
    def now(self) -> Version:
        return self.versions[self.at]


class Studio:
    """One model, its pieces and every version of their patterns. Thread safe: the methods
    that read or change the session hold a lock."""

    def __init__(self, *, name: str, model: Surface, split: Split, results: list[PieceResult], gauge: Gauge,
                 terms: Terms = Terms.US, hand: str = "right", target_strain: float = 0.05, material=None,
                 yarn_plan=None, original: tuple[np.ndarray, np.ndarray] | None = None, settings: dict | None = None,
                 generated_toy=None, notes: list[str] | None = None):
        self.name, self.model, self.split, self.gauge = name, model, split, gauge
        self.terms, self.hand, self.target_strain, self.material = terms, hand, target_strain, material
        self.yarn_plan, self.original, self.settings = yarn_plan, original, dict(settings or {})
        self.notes = list(notes or [])
        self.lost: dict = {}  # letter -> mm the model file reaches out beyond the rebuilt model (draft3d)
        self.lock = threading.RLock()
        join_of = {j.child: j for j in split.joins}
        letter_of = {i: r.letter for r in results for i in r.members}
        self.pieces: dict[str, PieceState] = {}
        for r in results:
            g = r.geo
            rows = [replace(row, note="") for row in g.pattern.rows]
            j = join_of.get(r.members[0])
            self.pieces[r.letter] = PieceState(
                r, [Version("made by the generator", rows, np.asarray(g.plan.levels, float), g)],
                parent=letter_of.get(j.parent) if j is not None else None)
        self.toy = generated_toy if generated_toy is not None else put_together(model, split, results)
        self.generated_toy = self.toy
        for st in self.pieces.values():
            st.now.toy = (self.toy.mean_cm, self.toy.most_cm)

    def __getstate__(self):  # the lock cannot be copied or pickled
        state = dict(self.__dict__)
        state.pop("lock", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.lock = threading.RLock()

    # ------------------------------------------------------------------ making the first pattern

    @classmethod
    def open(cls, path: str | Path, *, height_cm: float, prepare: str = "some", effort: str = "normal",
             stitch_size: str = "medium", short_rows: bool = False, stuffing: str | None = None,
             yarn: str | None = None, hook_mm: float | None = None, gauge: str | Gauge | None = None,
             terms: str = "US", hand: str = "right", name: str | None = None, jobs: int | None = None,
             log=None) -> "Studio":
        """Make the pattern for a model file with the generator and start a session on it.
        ``prepare``: how the model is rebuilt for crochet first (``none``, ``some``, ``strong``
        smoothing). ``stuffing``: ``light``, ``regular`` or ``firm`` switches on the experimental
        yarn model; None uses the classic simulator. ``yarn``/``hook_mm``: the crocheter's yarn
        weight and hook (None: recommended); ``gauge``: a measured swatch, e.g. ``"18x20"``.
        Takes from about a minute (``effort="quick"``) to several (``"thorough"``). The same as
        ``draft3d.prepare_file`` and then ``from_draft``."""
        from .draft3d import prepare_file

        draft = prepare_file(path, height_cm=height_cm, prepare=prepare, stitch_size=stitch_size, yarn=yarn,
                             hook_mm=hook_mm, gauge=gauge, name=name, log=log)
        return cls.from_draft(draft, effort=effort, short_rows=short_rows, stuffing=stuffing, terms=terms, hand=hand,
                              name=name, jobs=jobs, log=log)

    @classmethod
    def from_draft(cls, draft, *, effort: str = "normal", short_rows: bool = False, stuffing: str | None = None,
                   terms: str = "US", hand: str = "right", name: str | None = None, jobs: int | None = None,
                   log=None) -> "Studio":
        """Make the pattern for a model prepared by ``draft3d.prepare_file`` (and looked at)."""
        from .fabric3d import FIRMNESS, YarnModel
        from .make3d import _plan, make_3d, shape_detail

        P, path = draft.prepared, draft.path
        name = name or draft.settings.get("name")
        material, strain = (YarnModel(), FIRMNESS[stuffing]) if stuffing else (None, 0.05)
        stitch_size = draft.settings.get("stitch_size", "medium")
        res = make_3d(mesh=path, height_cm=draft.settings["height_cm"], gauge=draft.swatch, yarn_setup=draft.setup,
                      prepare=P, effort=effort, stitch_size=stitch_size, short_rows=short_rows, colors=0,
                      terms=Terms(terms), hand=hand, name=name or path.stem, jobs=jobs, log=log, material=material,
                      target_strain=strain)
        detail = shape_detail(mesh=path, height_cm=draft.settings["height_cm"])
        plan = _plan(draft.setup, draft.swatch, detail, stitch_size)
        settings = dict(draft.settings, effort=effort, short_rows=short_rows, stuffing=stuffing, terms=terms,
                        hand=hand, name=name)
        if isinstance(res, AssemblyResult):
            split, results = res.split, res.pieces
        else:  # one piece
            geo = res.ami
            one = P.split is not None and len(P.split.pieces) == 1
            split = P.split if one else Split([Piece(P.surf, None, label="body")], [])
            label = split.pieces[0].label or "body"
            results = [PieceResult("A", label, 1, [0], geo)]
        st = cls(name=name or path.stem, model=P.surf, split=split, results=results, gauge=plan.gauge,
                 terms=Terms(terms), hand=hand, target_strain=strain, material=material, yarn_plan=plan,
                 original=P.before, settings=settings, generated_toy=res.finished, notes=list(res.warnings))
        st.lost = dict(draft.lost)
        return st

    # ------------------------------------------------------------------ reading

    def letters(self) -> list[str]:
        return list(self.pieces)

    def _piece(self, letter: str) -> PieceState:
        key = str(letter).strip().upper()
        if key not in self.pieces:
            raise EditError(f"there is no piece {letter!r}: the pieces are {', '.join(self.pieces)}")
        return self.pieces[key]

    def _target(self, st: PieceState) -> GeoTarget:
        if st.target is None:
            g = st.versions[0].geo
            st.target = GeoTarget(g.target, g.seed, g.gauge, self.hand, getattr(g, "rounds", "distance"))
        return st.target

    def overview(self) -> str:
        with self.lock:
            g = self.gauge
            ext = self.model.extents(self.model.principal_axes()[1])
            n = sum(st.piece.count for st in self.pieces.values())
            lines = [f"{self.name}: {ext[0]:.1f} cm long, {ext[1]:.1f} x {ext[2]:.1f} cm across; "
                     f"{n} piece{'s' if n != 1 else ''} ({len(self.pieces)} pattern{'s' if len(self.pieces) != 1 else ''}).",
                     f"Stitches {10 * g.stitch_w_cm:.1f} mm wide, rounds {10 * g.stitch_h_cm:.1f} mm tall "
                     f"({g.stitches_per_10cm:.3g} x {g.rows_per_10cm:.3g} per 10 cm).",
                     _toy_line(self.toy, self.generated_toy), "", "Pieces (score: lower is closer to the model):"]
            for L, st in self.pieces.items():
                v, p = st.now, st.piece
                f = v.geo.fit
                sewn = f", sewn onto {st.parent}" if st.parent else ""
                made = f", make {p.count}" if p.count > 1 else ""
                state = f"v{st.at + 1} of {len(st.versions)}"
                lines.append(f"  {L} {p.label}{made}{sewn}: {len(v.rows)} rounds, {_stitches(v.geo)} stitches, "
                             f"score {f.score:.3f} (length {100 * f.height_err:+.0f}%, width {100 * f.width_err:+.0f}%, "
                             f"surface {100 * f.shape_err_mean:.1f}%), {state}" +
                             (f", stuffing {v.stuffing}" if v.stuffing else "") +
                             (f", marks: {', '.join(s.label for s in v.spots)}" if v.spots else ""))
            changed = [(L, st) for L, st in self.pieces.items() if len(st.versions) > 1]
            if changed:
                lines += ["", "Changes in use (each made from the one before; history shows every version tried):"]
                for L, st in changed:
                    steps = st.lineage()[1:]
                    if not steps:
                        lines.append(f"  {L}: the generator's version ({len(st.versions) - 1} other version(s) tried)")
                    for i in steps:
                        lines.append(f"  {L} v{i + 1}: {st.versions[i].why}")
            if self.notes:
                lines += ["", "Notes from the generator:"] + [f"  {w}" for w in self.notes[:12]]
            return "\n".join(lines)

    def pattern(self, letter: str | None = None) -> str:
        """The written pattern of one piece, or of the whole toy with the sewing instructions."""
        with self.lock:
            if letter is not None:
                st = self._piece(letter)
                return f"Piece {st.piece.letter}: {st.piece.label}" + (
                    f", make {st.piece.count}" if st.piece.count > 1 else "") + "\n" + _body(st.now.geo.pattern)
            return self._full_text()

    def rounds(self, letter: str) -> str:
        """Round by round: stitches, the model's and the simulated piece's width, how far the piece
        sits out from (+) or in from (-) the model, which way the stitches face, and the text."""
        with self.lock:
            st = self._piece(letter)
            v, T = st.now, self._target(st)
            g = v.geo
            w = g.gauge.stitch_w_cm
            X, sim = g.aligned, g.sim
            off = _signed(ModelIndex.of(T.surf), X)
            nrm = vertex_normals(X, sim.triangles)
            spots = self._spot_stitches(st, v)
            end = (f"the open edge, sewn onto piece {st.parent}" if T.open else "the closing round")
            start = ("R1 is worked round a foundation chain (an oval start)" if v.rows[0].kind is RowKind.OVAL
                     else "R1 is the magic ring at the tip")
            lines = [f"Piece {st.piece.letter} ({st.piece.label}), version {st.at + 1} of {len(st.versions)}: "
                     f"{start}, R{len(v.rows)} is {end}.",
                     f"Stitch width {10 * w:.1f} mm. 'model' and 'sim': how many stitches wide the model and the "
                     "stuffed simulated round are. 'off': how far the round sits outside (+) or inside (-) the model, "
                     "mm. 'faces': which way its stitches face (x, y: the model's axes as drawn in the pictures; "
                     "up/down: z). Stitch 1 is the first stitch of the round.",
                     "", f"{'R':>3} {'st':>4} {'model':>6} {'sim':>6} {'off':>6}  {'faces':<34} instructions"]
            texts = _round_texts(g.pattern)
            for i, row in enumerate(sim.rounds):
                ids = np.asarray(row)
                model_st = float(T.length_at(v.levels[i])) / w if i < len(v.levels) else float("nan")
                sim_st = loop_length(X[ids]) / w
                faces = _facing(nrm[ids])
                lines.append(f"{i + 1:>3} {len(ids):>4} {model_st:>6.1f} {sim_st:>6.1f} {10 * off[ids].mean():>+6.1f}  "
                             f"{faces:<34} {texts[i] if i < len(texts) else ''}")
            if spots:
                lines += ["", "Marked: " + "; ".join(f"{lab} at R{r} st {s}" for lab, r, s in spots)]
            if g.warnings:
                lines += [""] + [f"Note: {w_}" for w_ in g.warnings]
            return "\n".join(lines)

    def history(self, letter: str) -> str:
        with self.lock:
            st = self._piece(letter)
            out = [f"Piece {st.piece.letter} ({st.piece.label}):"]
            for i, v in enumerate(st.versions):
                f = v.geo.fit
                toy = f", toy {10 * v.toy[0]:.2f} mm" if v.toy else ""
                mark = "  <- in use" if i == st.at else ""
                out.append(f"  v{i + 1}: score {f.score:.3f}{toy}, {len(v.rows)} rounds, {_stitches(v.geo)} stitches: "
                           f"{v.why}{mark}")
            return "\n".join(out)

    # ------------------------------------------------------------------ changing

    def edit(self, letter: str, ops: list[dict], why: str = "") -> str:
        """Apply ``ops`` (see ``mcp_server`` for the list, or ``OPS``) to a piece, in order. Round
        numbers in each op refer to the pattern as the ops before it left it. Returns what changed
        and how the simulated piece and the whole toy compare with the model before and after."""
        with self.lock:
            st = self._piece(letter)
            if not ops:
                raise EditError("no changes given")
            old = st.now
            T = self._target(st)
            rows = list(old.rows)
            levels = [float(x) for x in old.levels]
            stuffing, spots, seats = old.stuffing, list(old.spots), dict(old.seats)
            explicit: set[int] = set()  # rows (as objects' positions after all ops) written by the caller
            new_marks: list[tuple[str, int, int, str | None]] = []
            said: list[str] = []
            for k, op in enumerate(ops, 1):
                kind = str(op.get("op", "")).strip().lower()
                where = f"change {k} ({kind})" if len(ops) > 1 else kind
                try:
                    if kind in ("replace", "insert", "delete"):
                        rows, levels, explicit, msg = _rewrite(kind, op, rows, levels, explicit, self.terms)
                    elif kind == "count":
                        rows, msg = self._recount(T, op, rows, levels, explicit, old.geo)
                    elif kind == "note":
                        r = _round_no(op.get("round"), rows)
                        rows[r - 1] = replace(rows[r - 1], note=str(op.get("text") or "").strip())
                        msg = f"note on R{r}" if rows[r - 1].note else f"note on R{r} removed"
                    elif kind == "stuffing":
                        level = str(op.get("level", "")).strip().lower()
                        if level not in (*STUFFING, "default"):
                            raise EditError(f"stuffing level must be one of {', '.join(STUFFING)} or default")
                        stuffing = None if level == "default" else level
                        msg = f"stuffing {level}"
                    elif kind == "mark":
                        label = str(op.get("label") or "").strip()
                        if not label:
                            raise EditError("a mark needs a label, e.g. 'eye'")
                        mirror = str(op.get("mirror") or "").strip().lower() or None
                        if mirror not in (None, "x", "y"):
                            raise EditError("mirror is x (left and right, for a model that faces -y or +y) or y")
                        new_marks.append((label, int(op.get("round", 0)), int(op.get("stitch", 0)), mirror))
                        msg = (f"mark {label!r} at R{op.get('round')} st {op.get('stitch')}"
                               + (f" and its mirror image across the middle ({mirror})" if mirror else ""))
                    elif kind == "unmark":
                        label = str(op.get("label") or "").strip()
                        before = len(spots)
                        spots = [s for s in spots if label and s.label != label]
                        new_marks = [m for m in new_marks if label and m[0] != label]
                        msg = f"removed {before - len(spots)} mark(s) {label!r}" if label else "removed all marks"
                    elif kind == "sew_at":
                        msg = self._sew_at(st, op, seats)
                    else:
                        raise EditError(f"unknown change {kind!r}: use one of {', '.join(OPS)}")
                except (EditError, ParseError, ValueError) as exc:
                    raise EditError(f"{where}: {exc}") from None
                said.append(msg)
            rows, fixed = _fit_rounds(T, rows, levels, explicit)
            said += fixed
            rows = [replace(r, stated_count=r.produces()) if r.stated_count is None else r for r in rows]
            problems = _problems(rows, self.terms)
            if problems:
                raise EditError("the pattern would not add up, nothing was changed:\n  " + "\n  ".join(problems))
            levels = _settle_levels(levels, T)
            geo = self._simulate(st, rows, np.asarray(levels), stuffing)
            v = Version(why.strip() or "; ".join(said), rows, np.asarray(levels), geo, stuffing, tuple(spots),
                        seats, changes=said, base=st.at)
            for label, r, s, mirror in new_marks:
                p = _stitch_point(geo, r, s)
                v.spots += (Spot(label, tuple(float(c) for c in p)),)
                if mirror:
                    c, n = _mirror_plane(T.surf.V, "xy".index(mirror))
                    q = np.asarray(p, float) - 2 * ((np.asarray(p, float) - c) @ n) * n
                    nodes = np.concatenate([np.asarray(x) for x in geo.sim.rounds])
                    k = nodes[np.argmin(np.linalg.norm(geo.aligned[nodes] - q, axis=1))]
                    v.spots += (Spot(label, tuple(float(c) for c in geo.aligned[k])),)
            geo.pattern = self._written(st, v)
            st.versions.append(v)
            st.at = len(st.versions) - 1
            before_toy = self.toy
            self._assemble()
            v.toy = (self.toy.mean_cm, self.toy.most_cm)
            return self._compare(st, old, v, before_toy, warnings=_warnings(rows, self.terms))

    def remake(self, letter: str, *, effort: str = "thorough", method: str = "auto", why: str = "",
               jobs: int | None = None, log=None) -> str:
        """Make one piece again with the generator, with more effort or the other way of planning
        its rounds (``method``: ``auto``, row by row where it can; ``geodesic``: the round search,
        which can also bunch rounds where the model curves). Marks, stuffing and seams stay. A new
        version, compared like an edit."""
        from .grow3d import make_piece
        from .parallel import pool
        from .pieces3d import way_out

        if effort not in ("quick", "normal", "thorough"):
            raise EditError("effort is quick, normal or thorough")
        if method not in ("auto", "geodesic"):
            raise EditError("method is auto or geodesic")
        with self.lock:
            st = self._piece(letter)
            old = st.now
            p = self.split.pieces[st.piece.members[0]]
            gauge = st.versions[0].geo.gauge
        with use_material(self.material), pool(jobs):
            geo = make_piece(p.surf, gauge, method=method, name=f"{self.name}, piece {st.piece.letter}",
                             terms=self.terms, seed=p.tip, effort=effort, hand=self.hand,
                             target_strain=self.target_strain, log=log, jobs=jobs, out_of=way_out(p))
        with self.lock:
            rows = [replace(row, note="") for row in geo.pattern.rows]
            levels = np.asarray(geo.plan.levels, float)
            if old.stuffing is not None:
                geo = self._simulate(st, rows, levels, old.stuffing)
            said = [f"made again by the generator ({effort} effort{', round search' if method == 'geodesic' else ''})"]
            v = Version(why.strip() or said[0], rows, levels, geo, old.stuffing, old.spots, dict(old.seats),
                        changes=said, base=st.at)
            geo.pattern = self._written(st, v)
            st.versions.append(v)
            st.at = len(st.versions) - 1
            before_toy = self.toy
            self._assemble()
            v.toy = (self.toy.mean_cm, self.toy.most_cm)
            return self._compare(st, old, v, before_toy, warnings=_warnings(rows, self.terms))

    def review(self) -> str:
        """What looks most worth fixing, most important first, each with a way to look at it and
        the kind of change that may help; then what is not done yet. Measured, not judged: the
        assistant still decides from the pictures."""
        with self.lock:
            w_mm = 10 * self.gauge.stitch_w_cm
            index = ModelIndex.of(self.model)
            far: dict[str, list[float]] = {}
            for p in self.toy.pieces:
                d = np.abs(_signed(index, p.V[np.unique(p.F)])) * 10
                far.setdefault(p.letter, []).append(float(np.percentile(d, 90)))
            issues: list[tuple[float, str]] = []
            for L, st in self.pieces.items():
                v, name = st.now, f"{L} ({st.piece.label})"
                f = v.geo.fit
                toy90 = max(far.get(L, [0.0]))
                if toy90 > 1.5 * w_mm:
                    issues.append((toy90 / w_mm, f"{name}: in the finished toy, 9 in 10 of its points are within "
                                   f"{toy90:.1f} mm of the model ({toy90 / w_mm:.1f} stitches). Look: look(what='toy', "
                                   f"focus=['{L}']). If it sits in the wrong place, sew_at; if its shape is off, "
                                   "show_rounds and look(what='piece')."))
                if abs(f.height_err) > 0.06:
                    issues.append((20 * abs(f.height_err), f"{name}: {100 * abs(f.height_err):.0f}% too "
                                   f"{'short' if f.height_err < 0 else 'long'} against the model. Insert or delete "
                                   "rounds where show_rounds shows the model's width changing least."))
                if abs(f.width_err) > 0.06:
                    issues.append((20 * abs(f.width_err), f"{name}: {100 * abs(f.width_err):.0f}% too "
                                   f"{'narrow' if f.width_err < 0 else 'wide'} against the model. "
                                   + (f"Try remake_piece(piece='{L}', method='geodesic') first (the round search "
                                      "follows bent or lopsided parts more closely); otherwise change"
                                      if abs(f.width_err) > 0.12 and st.at == 0 else "Change")
                                   + " stitch counts (count) where show_rounds shows the model and the simulated "
                                   "piece differ most."))
                lost = getattr(self, 'lost', {}).get(L, 0.0)
                if lost > w_mm and st.at == 0:
                    issues.append((lost / w_mm, f"{name}: the model file reaches up to {lost:.1f} mm further out than "
                                   "the model rebuilt for crochet (a tip or ridge was smoothed away). Compare in "
                                   f"look(what='piece', piece='{L}') (top row: the file); a pointier start "
                                   "(fewer stitches in the first rounds, slower increases) brings tips back."))
                for wn in [w for w in v.geo.warnings if "smoothed away" not in w][:2]:
                    issues.append((1.0, f"{name}: {wn}"))
            issues.sort(key=lambda t: -t[0])
            lines = ["To look at next (measured; most important first):"]
            lines += [f"  {k}. {txt}" for k, (_, txt) in enumerate(issues[:8], 1)] or ["  nothing stands out"]
            todo = []
            labels = " ".join(st.piece.label or "" for st in self.pieces.values())
            if not any(sp.label.lower().startswith("eye") for st in self.pieces.values() for sp in st.now.spots):
                face = next((L for L, st in self.pieces.items() if "head" in (st.piece.label or "")), "A")
                todo.append(f"no eyes are marked: find the face in look(what='toy') and mark them on piece {face} "
                            "(mark with mirror='x' for the second; check with look(straight=true))"
                            if "head" in labels or len(self.pieces) > 1 else
                            "no marks yet (eyes, nose, where to sew details): add them if the toy has a face")
            if not any(st.at for st in self.pieces.values()):
                todo.append("nothing has been changed by hand yet: compare look(what='model') with "
                            "look(what='toy') for what the generator could not judge (pointed tips, a muzzle, "
                            "thin parts that should stay unstuffed)")
            todo.append("when it looks right: save to a folder")
            lines += ["", "Not done yet:"] + [f"  - {t}" for t in todo]
            lines.append("")
            lines.append(_toy_line(self.toy, self.generated_toy))
            return "\n".join(lines)

    def undo(self, letter: str) -> str:
        with self.lock:
            st = self._piece(letter)
            if st.now.base is None:
                raise EditError(f"piece {st.piece.letter} is at the generator's version: there is nothing to undo")
            return self.use_version(letter, st.now.base + 1)  # the version this one was made from

    def use_version(self, letter: str, version: int) -> str:
        with self.lock:
            st = self._piece(letter)
            if not 1 <= int(version) <= len(st.versions):
                raise EditError(f"piece {st.piece.letter} has versions 1 to {len(st.versions)}")
            old = st.now
            st.at = int(version) - 1
            st.piece.geo = st.now.geo
            before = self.toy
            self._assemble()
            st.now.toy = (self.toy.mean_cm, self.toy.most_cm)
            return (f"Piece {st.piece.letter} now uses version {version}: {st.now.why}\n"
                    + self._score_lines(old, st.now, before))

    # ------------------------------------------------------------------ pictures

    def picture(self, what: str = "toy", letter: str | None = None, versions: list[int] | None = None,
                focus: list[str] | None = None, panel: int = 300, straight: bool = False):
        """``toy``: the model above the finished toy, every piece in its own colour and lettered
        (``versions``: [1] adds the toy as first generated; ``focus``: piece letters to look at
        closely). ``piece``: the piece's part of the model (and of the model file as it was, before
        it was rebuilt for crochet) above the simulated piece, coloured by how far it sits out (red)
        or in (blue), with round numbers and marks (``versions``: which versions to show, default
        the one in use). ``model``: the model file as it was and as rebuilt for crochet.
        ``straight``: look straight at the front, sides and back (to judge symmetry) instead of a
        little from the side (to see depth)."""
        from functools import partial

        from .render3d import MODEL_GREY, STRAIGHT, VIEWS
        from .render3d import scene_image as draw

        scene_image = partial(draw, views=STRAIGHT if straight else VIEWS)

        with self.lock:
            what = (what or "toy").lower()
            if what == "model":
                rows = [("model file", [_grey(*self.original)], [])] if self.original is not None else []
                rows.append(("rebuilt for\ncrochet", [_grey(self.model.V, self.model.F)], []))
                return scene_image(rows, title=f"{self.name}: the model as it was and as rebuilt for crochet",
                                   panel=panel)
            if what == "toy":
                rows = [("model", [(self.model.V, self.model.F, np.tile(MODEL_GREY, (len(self.model.F), 1)))], [])]
                if versions and 1 in [int(x) for x in versions] and self.generated_toy is not self.toy:
                    rows.append(("as generated", *self._toy_meshes(self.generated_toy, first=True)))
                rows.append(("now" if len(rows) > 1 else "finished toy", *self._toy_meshes(self.toy)))
                foot = _toy_line(self.toy, self.generated_toy)
                fit, centre = None, _middle(self.model.V)
                if focus:
                    want = {self._piece(x).piece.letter for x in focus}
                    fit = np.vstack([p.V[np.unique(p.F)] for p in self.toy.pieces if p.letter in want])
                    centre = None
                return scene_image(rows, title=f"{self.name}: the model and the finished toy (letters: pieces)",
                                   footer=foot, panel=panel, centre=centre, fit=fit)
            if what != "piece":
                raise EditError("picture what: toy, piece or model")
            if letter is None:
                raise EditError("say which piece to draw")
            st = self._piece(letter)
            T = self._target(st)
            want = [st.at + 1] if not versions else [int(x) for x in versions]
            for x in want:
                if not 1 <= x <= len(st.versions):
                    raise EditError(f"piece {st.piece.letter} has versions 1 to {len(st.versions)}")
            surf = T.surf
            F = surf.shown
            rows = [("model", [(surf.V, F, np.tile(MODEL_GREY, (len(F), 1)))], [])]
            near = self._original_near(surf)
            if near is not None:
                rows.insert(0, ("model file\n(before it was\nrebuilt)", [near], []))
            top = max(0.5 * self.gauge.stitch_w_cm,
                      max(float(np.percentile(np.abs(_signed(ModelIndex.of(surf), st.versions[x - 1].geo.aligned)), 98))
                          for x in want))
            for x in want:
                v = st.versions[x - 1]
                rows.append((f"v{x}" + (" (in use)" if x - 1 == st.at else "") + f"\nscore {v.geo.fit.score:.3f}",
                             *self._piece_meshes(st, v, top)))
            return scene_image(rows, title=f"Piece {st.piece.letter} ({st.piece.label}): model and simulated piece. "
                               "Red: outside the model, blue: inside. Numbers: rounds. Dark line: stitch 1.",
                               footer=f"colour scale: +/- {10 * top:.1f} mm", panel=panel,
                               centre=_middle(surf.V[np.unique(F)]))

    def _original_near(self, surf: Surface):
        """The faces of the model file (as it was) that lie on this piece's part of the model."""
        if self.original is None:
            return None
        from scipy.spatial import cKDTree

        V0, F0 = self.original
        used = np.unique(surf.shown)
        tol = max(1.5 * self.gauge.stitch_w_cm, 0.02 * float(np.ptp(surf.V[used], axis=0).max()))
        d, _ = cKDTree(surf.V[used]).query(np.asarray(V0, float)[np.asarray(F0)].mean(axis=1))
        keep = np.asarray(F0)[d < tol]
        if len(keep) < 20:
            return None
        used, inv = np.unique(keep, return_inverse=True)
        return _grey(np.asarray(V0, float)[used], inv.reshape(-1, 3))

    def _piece_meshes(self, st: PieceState, v: Version, top: float):
        from .render3d import disc, offset_colors

        g = v.geo
        X, sim = g.aligned, g.sim
        off = _signed(ModelIndex.of(st.versions[0].geo.target), X)
        col = offset_colors(off, top)
        for i, row in enumerate(sim.rounds):
            ids = np.asarray(row)
            if (i + 1) % 5 == 0:
                col[ids] *= 0.55  # every fifth round a dark band
            col[ids[0]] = (60, 30, 30)  # stitch 1: the start of each round
        tri = sim.triangles
        meshes = [(X, tri, col[tri].mean(axis=1))]
        nrm = vertex_normals(X, tri)
        labels = []
        n = len(sim.rounds)
        show = sorted({0, n - 1, *range(4, n, 5)})
        for i in show:
            ids = np.asarray(sim.rounds[i])
            for j in ids[:: max(1, len(ids) // 6)]:
                labels.append((X[j], nrm[j], str(i + 1), (20, 20, 20)))
        w = self.gauge.stitch_w_cm
        for lab, r, s in self._spot_stitches(st, v):
            node = sim.rounds[r - 1][s - 1]
            meshes.append(disc(X[node], nrm[node], 0.45 * w, (20, 20, 20)))
            labels.append((X[node] + 0.6 * w * nrm[node], nrm[node], lab, (150, 20, 120), ("mark", lab, r, s)))
        return meshes, labels

    def _toy_meshes(self, toy, first: bool = False):
        from .render3d import PIECE_COLORS, disc

        letters = list(self.pieces)
        meshes, labels = [], []
        w = self.gauge.stitch_w_cm
        for p in toy.pieces:
            col = np.array(PIECE_COLORS[letters.index(p.letter) % len(PIECE_COLORS)], float)
            meshes.append((p.V, p.F, np.tile(col, (len(p.F), 1))))
            used = np.unique(p.F)
            nrm = vertex_normals(p.V, p.F)
            c = p.V[used].mean(axis=0)
            for axis in range(3):
                for sgn in (1, -1):
                    j = used[np.argmax(sgn * (p.V[used] - c)[:, axis])]
                    labels.append((p.V[j], nrm[j], p.letter, (20, 20, 20)))
            st = self.pieces[p.letter]
            v = st.versions[0] if first else st.now
            for lab, r, s in self._spot_stitches(st, v):
                node = v.geo.sim.rounds[r - 1][s - 1]
                if node < len(p.V):
                    meshes.append(disc(p.V[node], nrm[node], 0.45 * w, (20, 20, 20)))
        return meshes, labels

    # ------------------------------------------------------------------ saving

    def save(self, folder: str | Path, style: str = "book") -> list[Path]:
        """Write pattern.txt, pattern.pdf (in a style of ``guide.STYLES``), follow-along.html, report.txt,
        the pictures, changes.txt (every change and what it did) and session.json (the settings and every piece's rounds as they are now)."""
        with self.lock:
            out = Path(folder).expanduser()
            out.mkdir(parents=True, exist_ok=True)
            res = self.result()
            write_assembly_files(out, self.name, res, self.terms, style)
            (out / "changes.txt").write_text(self._changes_text(), encoding="utf-8")
            self.picture("toy", versions=[1]).save(out / "toy-before-after.png")
            for L, st in self.pieces.items():
                if st.at:
                    self.picture("piece", L, versions=[1, st.at + 1]).save(out / "pieces" / f"{L}_before_after.png")
            (out / "session.json").write_text(json.dumps(self._session(), indent=1), encoding="utf-8")
            return sorted(p for p in out.rglob("*") if p.is_file())

    def result(self) -> AssemblyResult:
        """The session as the generator's own result: what ``write_assembly_files`` writes."""
        results = [st.piece for st in self.pieces.values()]
        places = placements(self.split, results, self.toy.pieces)
        return AssemblyResult(results, places, self._full_text(places), self._report(places), list(self.notes),
                              self.split, None, self.toy, yarn_plan=self.yarn_plan, details=self._details())

    def _full_text(self, places=None) -> str:
        results = [st.piece for st in self.pieces.values()]
        if places is None:
            places = placements(self.split, results, self.toy.pieces)
        text = _text(self.name, self.terms, results, places)
        extra = self._details()
        if extra:
            text = text.rstrip("\n") + "\n\nDetails:\n" + "\n".join("  " + d for d in extra) + "\n"
        return text

    def _details(self) -> list[str]:
        """Where marks such as eyes go, and how to stuff the pieces that ask for something else."""
        extra = []
        for L, st in self.pieces.items():
            for lab, r, s in self._spot_stitches(st, st.now):
                extra.append(f"Piece {L}: {lab} at round {r}, stitch {s}.")
            if st.now.stuffing:
                how = {"none": "do not stuff it", "light": "stuff it lightly", "regular": "stuff it evenly",
                       "firm": "stuff it firmly"}[st.now.stuffing]
                extra.append(f"Piece {L}: {how}.")
        return extra

    def _report(self, places) -> str:
        from .make3d import _stitches_by_colour, with_yarn

        results = [st.piece for st in self.pieces.values()]
        rep = _report(self.name, self.gauge, results, places, self.split, self.toy)
        rep = with_yarn(rep, self.yarn_plan, _stitches_by_colour([r.geo.pattern for r in results],
                                                                 [r.count for r in results]))
        changed = [(L, st) for L, st in self.pieces.items() if st.at]
        if changed:
            rep = rep.rstrip("\n") + "\n\nChanged by hand after the generator (see changes.txt):\n" + "\n".join(
                f"  Piece {L}: " + "; ".join(st.versions[i].why for i in st.lineage()[1:]) for L, st in changed
                if st.at) + "\n"
        return rep

    def _changes_text(self) -> str:
        lines = [f"{self.name}: changes made after the generator", "",
                 f"Generated: {_toy_line(self.generated_toy, None)}", f"Now: {_toy_line(self.toy, self.generated_toy)}", ""]
        for L, st in self.pieces.items():
            if len(st.versions) == 1:
                continue
            lines.append(f"Piece {L} ({st.piece.label}), version {st.at + 1} in use, made step by step:")
            used = st.lineage()
            for i in used:
                v = st.versions[i]
                toy = f"; toy {10 * v.toy[0]:.2f} mm from the model" if v.toy else ""
                lines.append(f"  v{i + 1}: {v.why} (score {v.geo.fit.score:.3f}{toy})")
                lines += [f"      - {c}" for c in v.changes]
            others = [i for i in range(len(st.versions)) if i not in used]
            if others:
                lines.append("  Also tried, not in use:")
                for i in others:
                    v = st.versions[i]
                    lines.append(f"  v{i + 1}: {v.why} (score {v.geo.fit.score:.3f})")
            lines.append("")
        return "\n".join(lines) + "\n"

    def _session(self) -> dict:
        out = dict(format="crochetgen-studio/1", name=self.name, settings=self.settings, pieces={})
        for L, st in self.pieces.items():
            v = st.now
            out["pieces"][L] = dict(label=st.piece.label, version=st.at + 1, why=v.why,
                                    rounds=_body(Pattern(v.rows, terms=self.terms)).splitlines(),
                                    levels=[round(float(x), 4) for x in v.levels], stuffing=v.stuffing,
                                    marks=[dict(label=s.label, point=list(s.point)) for s in v.spots],
                                    seats={str(c): list(p) for c, p in v.seats.items()})
        return out

    def resume(self, session: str | Path | dict) -> str:
        """Bring back the pieces of a saved session (``session.json``) made from the same model and
        settings: each piece whose letter and label match gets its saved rounds as a new version."""
        with self.lock:
            data = session if isinstance(session, dict) else json.loads(Path(session).read_text(encoding="utf-8"))
            if data.get("format") != "crochetgen-studio/1":
                raise EditError("this is not a session file from crochetgen")
            said = []
            for L, p in data.get("pieces", {}).items():
                if L not in self.pieces or self.pieces[L].piece.label != p.get("label"):
                    said.append(f"piece {L} ({p.get('label')}): not in this model, skipped")
                    continue
                if int(p.get("version", 1)) == 1 and not p.get("marks") and not p.get("stuffing"):
                    continue
                st = self.pieces[L]
                rows = parse(f"Terms: {self.terms.value}\n" + "\n".join(p["rounds"])).rows
                for r in rows:
                    if r.kind not in (RowKind.MAGIC_RING, RowKind.OVAL, RowKind.ROUND):
                        raise EditError(f"piece {L}: the saved rounds are not worked in the round")
                levels = np.asarray(p.get("levels") or st.now.levels, float)
                if len(levels) != len(rows):
                    levels = np.interp(np.linspace(0, 1, len(rows)), np.linspace(0, 1, len(levels)), levels)
                geo = self._simulate(st, rows, levels, p.get("stuffing"))
                v = Version(p.get("why") or "from a saved session", rows, levels, geo, p.get("stuffing"),
                            tuple(Spot(m["label"], tuple(m["point"])) for m in p.get("marks", [])),
                            {int(c): tuple(x) for c, x in p.get("seats", {}).items()}, changes=["from a saved session"],
                            base=st.at)
                geo.pattern = self._written(st, v)
                st.versions.append(v)
                st.at = len(st.versions) - 1
                said.append(f"piece {L}: saved version restored")
            self._assemble()
            for st in self.pieces.values():
                st.now.toy = (self.toy.mean_cm, self.toy.most_cm)
            return "\n".join(said) + "\n" + _toy_line(self.toy, self.generated_toy)

    # ------------------------------------------------------------------ inside

    def _simulate(self, st: PieceState, rows: list[Row], levels: np.ndarray, stuffing: str | None) -> GeoResult:
        """Simulate one version of a piece where it sits on the model and score it, as the
        generator does (``geodesic3d.evaluate``), for any rounds."""
        T = self._target(st)
        g0 = st.versions[0].geo
        counts = [r.produces() for r in rows]
        points = _points(T, levels, counts, g0.plan)
        chain = rows[0].chain if rows[0].kind is RowKind.OVAL else 0
        start = T.chain_points(chain) if chain and T.chain is not None else T.start
        pattern = Pattern([replace(r, note="") for r in rows], name=g0.pattern.name, terms=self.terms)
        strain = self.target_strain if stuffing is None else STUFFING[stuffing]
        with use_material(self.material):
            sim = simulate(pattern, T.gauge, closed=not T.open, target_strain=strain, compression=g0.compression,
                           init=(points, start, T.end), rim=points[-1] if T.open else None)
        fit, X, vd = surface_fit(T.surf, sim, np.vstack(points))
        if T.open and T.surf.onto is not None:
            from scipy.spatial import cKDTree

            from .finish3d import seam_shift

            surf = T.surf
            if "parent_tree" not in surf._cache:
                V, F = surf.onto
                surf._cache["parent_tree"] = cKDTree(V[F].mean(axis=1))
            moved = seam_shift(X[sim.rounds[-1]], surf.onto, surf._cache["parent_tree"])
            fit.seam_err = seam_error(float(np.linalg.norm(moved)), counts[-1], T.end_length,
                                      T.gauge.stitch_w_cm) / ModelIndex.of(surf).size
        keys = [[s for s, _ in r.stitches()] for r in rows[1:]]
        turns = tuple((i, r.short) for i, r in enumerate(rows) if r.short is not None)
        plan = GeoPlan(counts, np.asarray(levels, float), points, keys, 0.0, turns=turns, chain=chain)
        geo = GeoResult(pattern, counts, sim, fit, T.surf, T.seed, g0.spacing, g0.step, X, vd,
                        np.asarray(levels, float), T.phi, history=list(g0.history), tried=list(g0.tried),
                        plan=plan, sims_total=g0.sims_total, compression=g0.compression, gauge=g0.gauge)
        geo.warnings = list(T.surf.warnings) + dent_warnings(geo) + shape_warnings(geo)
        if not sim.converged:
            geo.warnings.append("the simulation of this version did not fully settle: treat its numbers with care")
        return geo

    def _written(self, st: PieceState, v: Version) -> Pattern:
        """The pattern as printed: the generator's notes (when to stuff, how to finish) with the
        ones added by hand and where the marks go."""
        T = self._target(st)
        g = v.geo
        counts = [r.produces() for r in v.rows]
        bare = Pattern([replace(r, note="") for r in v.rows], name=g.pattern.name, terms=self.terms)
        auto = _with_notes(bare, counts, not T.open, sewn=T.open, firmness=g.sim.aux.get("firmness")).rows
        if v.stuffing == "none":
            auto = [replace(r, note="") if "stuff" in r.note and i < len(auto) - 1 else
                    replace(r, note=r.note.replace("; stuff it through the open end", "").replace(
                        " stuff it through the open end", "")) for i, r in enumerate(auto)]
        marks: dict[int, list[str]] = {}
        for lab, r, s in self._spot_stitches(st, v):
            marks.setdefault(r, []).append(f"{lab} at stitch {s}")
        rows = []
        for i, (a, own) in enumerate(zip(auto, v.rows), 1):
            note = "; ".join(x for x in (a.note, own.note, "; ".join(marks.get(i, []))) if x)
            rows.append(replace(own, note=note))
        return Pattern(rows, name=g.pattern.name, terms=self.terms)

    def _spot_stitches(self, st: PieceState, v: Version) -> list[tuple[str, int, int]]:
        """Each mark's round and stitch (from 1) in this version: the stitch nearest its point."""
        out = []
        if not v.spots:
            return out
        g = v.geo
        refs = [(r, s) for r, row in enumerate(g.sim.rounds, 1) for s in range(1, len(row) + 1)]
        P = g.aligned[np.concatenate([np.asarray(r) for r in g.sim.rounds])]
        for spot in v.spots:
            j = int(np.argmin(np.linalg.norm(P - np.asarray(spot.point), axis=1)))
            out.append((spot.label, *refs[j]))
        return out

    def _sew_at(self, st: PieceState, op: dict, seats: dict) -> str:
        if st.parent is None:
            sewn = [L for L, o in self.pieces.items() if o.parent == st.piece.letter]
            hint = f": sew_at is a change to the piece that is sewn on ({', '.join(sewn)})" if sewn else ""
            raise EditError(f"piece {st.piece.letter} is not sewn onto another piece{hint}")
        copy = int(op.get("copy") or 1)
        if not 1 <= copy <= st.piece.count:
            raise EditError(f"piece {st.piece.letter} is made {st.piece.count} time(s): copy 1 to {st.piece.count}")
        if op.get("reset"):
            seats.pop(copy, None)
            return f"copy {copy} sewn where the generator put it"
        parent = self.pieces[st.parent]
        r, s = int(op.get("round", 0)), int(op.get("stitch", 0))
        seats[copy] = tuple(float(c) for c in _stitch_point(parent.now.geo, r, s))
        return f"copy {copy} centred on piece {st.parent} R{r} st {s}"

    def _recount(self, T: GeoTarget, op: dict, rows: list[Row], levels: list[float], explicit: set[int], geo=None):
        a = _round_no(op.get("from", op.get("round")), rows)
        b = _round_no(op.get("to", a), rows)
        if b < a:
            a, b = b, a
        if a == 1:
            raise EditError("R1 is the start (a magic ring or a chain): rewrite it with a replace instead "
                            "(e.g. 'R1: sc 8 in magic ring')")
        if (op.get("stitches") is None) == (op.get("add") is None):
            raise EditError("give either stitches (the new count) or add (stitches to add, negative to take away)")
        how = str(op.get("where") or "spread").strip().lower()
        towards = _direction(how)
        if how not in ("spread", "model", "even") and towards is None and not re.match(r"^\s*\d+\s*-\s*\d+\s*$", how):
            raise EditError("where must be spread, model, even, a direction the stitches face (+x, -x, +y, -y, up, "
                            "down, or two together like '-y down') or a stitch range of the round below like '10-17'")
        if towards is not None and (geo is None or len(geo.sim.rounds) != len(rows)):
            raise EditError("a direction can only be used when no rounds were added or removed earlier in the same "
                            "edit: make it a separate edit, or give a stitch range")
        counts = [r.produces() for r in rows]
        for i in range(a - 1, b):
            counts[i] = int(op["stitches"]) if op.get("stitches") is not None else counts[i] + int(op["add"])
            if counts[i] < 3:
                raise EditError(f"R{i + 1} would have {counts[i]} stitches; a round needs at least 3")
        out = list(rows)
        if how in ("model", "even"):
            pts = _points(T, levels, counts)
            for i in range(a - 1, b):
                out[i] = _replan(T, out[i], counts[i - 1], counts[i], how, levels, counts, pts, i)
        else:
            span = None
            if how != "spread" and towards is None:
                lo, hi = (int(x) for x in how.split("-"))
                span = (lo, hi, rows[a - 2].produces())
            nrm = vertex_normals(geo.aligned, geo.sim.triangles) if towards is not None else None
            for i in range(a - 1, min(b + 1, len(out))):
                want = counts[i] if i < b else out[i].produces()  # the round after keeps its count
                if towards is not None:  # around the stitches of the round below that face that way most
                    span = _facing_span(nrm[np.asarray(geo.sim.rounds[i - 1])], towards,
                                        abs(want - rows[i].produces()) + abs(out[i - 1].produces() - rows[i - 1].produces()))
                out[i] = _adjust(out[i], out[i - 1].produces(), want, span, i)
        for i in range(a - 1, min(b + 1, len(out))):
            explicit.discard(i)
        word = f"{op['stitches']} stitches" if op.get("stitches") is not None else f"{int(op['add']):+d} stitches"
        where = {"spread": "spread around the round", "model": "placed by the model", "even": "evenly"}.get(
            how, f"on the side facing {how}" if towards is not None else f"in stitches {how}")
        span_txt = f"R{a}" if a == b else f"R{a}-{b}"
        return out, f"{span_txt}: {word}, shaping {where}"

    def _assemble(self) -> None:
        results = [st.piece for st in self.pieces.values()]
        at = {}
        for st in self.pieces.values():
            st.piece.geo = st.now.geo
            for copy, point in st.now.seats.items():
                if copy <= len(st.piece.members):
                    at[st.piece.members[copy - 1]] = np.asarray(point, float)
        self.toy = put_together(self.model, self.split, results, at=at or None)

    def _compare(self, st: PieceState, old: Version, new: Version, before_toy, warnings: list[str]) -> str:
        L = st.piece.letter
        lines = [f"Piece {L} ({st.piece.label}): version {st.at + 1} made ({new.why}).",
                 "Changes: " + "; ".join(new.changes) + ".", self._score_lines(old, new, before_toy)]
        moved = _round_shift(old, new)
        if moved:
            lines.append("Where the piece moved most (mm, + = further out): " + moved)
        if warnings:
            lines += [f"Check: {w}" for w in warnings]
        spots = self._spot_stitches(st, new)
        if spots:
            lines.append("Marks: " + "; ".join(f"{lab} at R{r} st {s}" for lab, r, s in spots))
        new_notes = [w for w in new.geo.warnings if w not in old.geo.warnings]
        lines += [f"Note: {w}" for w in new_notes]
        lines.append(f"Undo with undo(piece='{L}') or use_version(piece='{L}', version={new.base + 1}).")
        return "\n".join(lines)

    def _score_lines(self, old: Version, new: Version, before_toy) -> str:
        a, b = old.geo.fit, new.geo.fit
        return (f"Piece vs its part of the model: score {a.score:.3f} -> {b.score:.3f} "
                f"(length {100 * a.height_err:+.1f}% -> {100 * b.height_err:+.1f}%, width {100 * a.width_err:+.1f}% -> "
                f"{100 * b.width_err:+.1f}%, surface {100 * a.shape_err_mean:.2f}% -> {100 * b.shape_err_mean:.2f}%); "
                f"{_stitches(old.geo)} -> {_stitches(new.geo)} stitches.\n"
                f"Whole toy vs the model: {10 * before_toy.mean_cm:.2f} -> {10 * self.toy.mean_cm:.2f} mm on average, "
                f"90% within {10 * before_toy.most_cm:.2f} -> {10 * self.toy.most_cm:.2f} mm. "
                "(A deliberate change away from the model, like a pointier ear, raises these: judge it in the pictures.)")


# ------------------------------------------------------------------ helpers: rounds


def parse_rounds(text: str, terms: Terms = Terms.US, before: int | None = None) -> list[Row]:
    """Rounds as a crocheter writes them, one per line: ``R5: (sc 3, inc) x6 (30)``. The round
    numbers may be left out or be anything (they are numbered again); ``R5-7: sc 30`` is three
    rounds; ``# words`` after a round is a note. Common ways of writing are read too: a count as
    ``[30]``, ``- 30 sts`` or ``= 30``; ``[sc 3, inc] x6``, ``*sc 3, inc* x6`` or ``(sc 3, inc) 6
    times``; ``sc around`` or ``sc in each st around`` (``before``: the stitch count of the round
    the first line is worked into)."""
    out: list[Row] = []
    count = before
    for lineno, raw in enumerate(str(text).splitlines(), 1):
        body, _, note = raw.partition("#")
        body = body.strip()
        if not body or re.match(r"^(pattern|terms|colou?rs)\s*:", body, re.I):
            continue
        n = 1
        m = re.match(r"^(?:R|Rnd|Round|Row)\s*(\d+)\s*(?:-\s*(?:R|Rnd)?\s*(\d+))?\s*[:.)]\s*(.*)$", body, re.I)
        if (m and body.lower().startswith("row")) or re.search(r"\bturn\s*$|^foundation|^ch\s*\d+\s*$", body, re.I):
            raise EditError("pieces are worked in the round: write rounds (R...), not rows or chains")
        if m:
            first, last = int(m.group(1)), int(m.group(2) or m.group(1))
            if last < first:
                raise EditError(f"text line {lineno}: round range {first}-{last} goes backwards")
            n, body = last - first + 1, m.group(3)
        body, stated = _tidy_round(body)
        around = re.fullmatch(r"(sc|hdc|dc|inc|dec|sl st|slst)\s+(?:in\s+(?:each|every)\s+(?:st|stitch)\s*)?"
                              r"(?:around|all around|round)?", body, re.I)
        if around and (around.group(0).lower() != around.group(1).lower()):
            name = around.group(1).lower()
            if count is None and stated is None:
                raise EditError(f"text line {lineno}: '{body}' needs the stitch count: write it out, e.g. 'sc 24 (24)'")
            if name == "inc":
                k = count if count is not None else stated // 2
            elif name == "dec":
                k = count // 2 if count is not None else stated
            else:
                k = count if count is not None else stated
            body = f"{name} {k}"
        label = "R1" if n == 1 else f"R1-{n}"
        line = f"{label}: {body}" + (f" ({stated})" if stated is not None else "")
        try:
            rows = parse(f"Terms: {terms.value}\n{line}").rows
        except ParseError as exc:
            msg = re.sub(r"^line \d+: ", "", str(exc))
            msg = re.sub(r": 'R1(-\d+)?: .*'$", "", msg)
            raise EditError(f"text line {lineno} ({raw.strip()!r}): {msg}") from None
        if note.strip():
            rows[0] = replace(rows[0], note=note.strip())
        for r in rows:
            if r.kind not in (RowKind.MAGIC_RING, RowKind.OVAL, RowKind.ROUND):
                raise EditError("pieces are worked in the round: write rounds (R...), not rows or chains")
            count = r.produces()
        out.extend(rows)
    if not out:
        raise EditError("no rounds in the text")
    return out


def _tidy_round(body: str) -> tuple[str, int | None]:
    """A round's stitches in this package's spelling, and its stated count if it has one."""
    s = body.strip().rstrip(".;,").strip()
    s = s.replace("\u00d7", "x").replace("\u2013", "-").replace("\u2014", "-")
    stated = None
    m = re.search(r"\s*(?:[\[(]\s*(\d+)\s*(?:sts?|stitches)?\s*[\])]|[-=:]\s*(\d+)\s*(?:sts?|stitches)?|"
                  r"(\d+)\s*(?:sts?|stitches))\s*$", s, re.I)
    if m and m.start() > 0:
        stated = int(next(g for g in m.groups() if g))
        s = s[:m.start()].rstrip(" ,;-")
    s = re.sub(r"\*\s*([^*]+?)\s*\*", r"(\1)", s)  # *sc 3, inc* x6
    s = re.sub(r"\[([^\]]*[ ,][^\]]*)\]", r"(\1)", s)  # [sc 3, inc] x6 (but not a colour [A])
    s = re.sub(r"\)\s*(?:x|\*)?\s*(\d+)\s*(?:times|x)?", r") x \1", s, flags=re.I)  # ) 6 times, )*6, )x6
    s = re.sub(r"\b(\d+)\s*(sc|hdc|dc|inc|dec|sc2tog|invdec)\b", r"\2 \1", s, flags=re.I)  # 3 sc -> sc 3
    s = re.sub(r"\binc\s+in\s+(?:next\s+)?st\b", "inc", s, flags=re.I)
    s = re.sub(r"\bsc\s+in\s+next\s+(\d+)\s*(?:sts?|stitches)?", r"sc \1", s, flags=re.I)
    return s.strip(), stated


def _round_no(x, rows: list[Row]) -> int:
    try:
        r = int(x)
    except (TypeError, ValueError):
        raise EditError(f"which round? got {x!r}") from None
    if not 1 <= r <= len(rows):
        raise EditError(f"there is no round {r}: the piece has R1 to R{len(rows)}")
    return r


def _rewrite(kind: str, op: dict, rows: list[Row], levels: list[float], explicit: set[int], terms: Terms):
    n = len(rows)
    if kind == "insert":
        after = int(op.get("after", -1))
        if not 1 <= after <= n:
            raise EditError(f"insert after a round from R1 to R{n}")
        a, b = after + 1, after  # an empty range just after it
    else:
        a = _round_no(op.get("from", op.get("round")), rows)
        b = _round_no(op.get("to", a), rows)
        if b < a:
            raise EditError(f"from R{a} to R{b} goes backwards")
    new = [] if kind == "delete" else parse_rounds(op.get("text", ""), terms, rows[a - 2].produces() if a > 1 else None)
    if a == 1 and (not new or new[0].kind not in (RowKind.MAGIC_RING, RowKind.OVAL)):
        raise EditError("R1 is the start: a new R1 must say 'in magic ring', e.g. 'R1: sc 6 in magic ring (6)', or "
                        "start on a chain, e.g. 'R1: ch 9, sc in 2nd ch from hook, sc 6, 3 sc in last ch, along the "
                        "other side: sc 6, 2 sc in last ch (18)'")
    if any(r.kind in (RowKind.MAGIC_RING, RowKind.OVAL) for r in new[(1 if a == 1 else 0):]):
        raise EditError("only R1 can be the start (a magic ring or a chain)")
    if kind == "delete" and b - a + 1 >= n:
        raise EditError("a piece needs at least one round")
    out_rows = rows[:a - 1] + new + rows[b:]
    if len(out_rows) < 2:
        raise EditError("a piece needs at least two rounds")
    out_levels = levels[:a - 1] + [float("nan")] * len(new) + levels[b:]
    shift = len(new) - (b - a + 1)
    moved = {i if i < a - 1 else i + shift for i in explicit if not (a - 1 <= i < b)}
    moved |= set(range(a - 1, a - 1 + len(new)))
    if kind == "delete":
        msg = f"removed R{a}" + (f"-{b}" if b > a else "")
    elif kind == "insert":
        msg = f"{len(new)} round(s) added after R{a - 1}"
    else:
        msg = (f"R{a}" + (f"-{b}" if b > a else "") + f" rewritten as {len(new)} round(s)")
    return out_rows, out_levels, moved, msg


def _replan(T: GeoTarget, row: Row, below: int, count: int, how: str, levels, counts, pts, i: int) -> Row:
    """One round's stitches for ``below`` -> ``count``: increases and decreases placed by the model
    (``model``: where the model grows or shrinks, as the generator does), evenly (``even``), or
    spread over stitches ``a-b`` of the round below."""
    if not (below + 1) // 2 <= count <= 2 * below:
        raise EditError(f"R{i + 1} cannot go from {below} to {count} stitches: a round can at most double "
                        f"({2 * below}) or halve ({(below + 1) // 2})")
    phase = ((i * GOLDEN) % 1.0) - 0.5
    if how == "model" and pts is not None and i < len(levels) and not np.isnan(levels[i]) and not np.isnan(levels[i - 1]):
        loop = T.loop(levels[i - 1])
        L = loop_length(loop)
        s0 = project_on_loop(loop, pts[i - 1][:1])[0]
        s = project_on_loop(loop, pts[i])
        keys = place_stitches(below, count, ((s - s0) % L) / L * below, phase)
    elif how in ("model", "even"):
        keys = plan_round(below, count, phase + 0.5)
    else:
        keys = _keys_in_range(below, count, how)
    short = row.short
    new = Row(RowKind.ROUND, compress([(k, None) for k in keys]), count, note=row.note)
    if short is not None:
        new = _keep_turn(new, short)
    return new


def _keys_in_range(below: int, count: int, how: str) -> list[str]:
    m = re.match(r"^\s*(\d+)\s*-\s*(\d+)\s*$", how)
    if not m:
        raise EditError("where must be 'model', 'even' or a stitch range of the round below like '10-17'")
    a, b = int(m.group(1)), int(m.group(2))
    if not (1 <= a <= below and 1 <= b <= below):
        raise EditError(f"stitches {a}-{b}: the round below has stitches 1 to {below}")
    parts = [(a, b)] if a <= b else [(a, below), (1, b)]
    k = abs(count - below)
    if count == below:
        return ["sc"] * below
    lengths = [y - x + 1 for x, y in parts]
    uses = 1 if count > below else 2
    if k * uses > sum(lengths):
        raise EditError(f"{k} {'increases' if count > below else 'decreases'} do not fit in stitches {a}-{b} "
                        f"({sum(lengths)} stitches)")
    share = [int(round(k * n / sum(lengths))) for n in lengths]
    share[-1] = k - sum(share[:-1])
    keys = ["sc"] * below
    pieces: dict[int, list[str]] = {}
    for (x, y), kk in zip(parts, share):
        n = y - x + 1
        if kk * uses > n:  # rounding pushed too many into one part
            raise EditError(f"spread the shaping over a longer range than {a}-{b}")
        pieces[x] = plan_round(n, n + kk if count > below else n - kk, 0.5) if kk else ["sc"] * n
    out, pos = [], 1
    while pos <= below:
        if pos in pieces:
            out += pieces[pos]
            pos += sum(2 if s == "dec" else 1 for s in pieces[pos])
        else:
            out.append(keys[pos - 1])
            pos += 1
    return out


def _adjust(row: Row, below: int, count: int, span, i: int) -> Row:
    """Change as few stitches of a round as possible so it works into ``below`` stitches and makes
    ``count``: plain stitches added or taken away, increases and decreases added, removed or turned
    into plain stitches, spread evenly over the round or over a stitch range ``span`` = (first,
    last, stitches in the round it was counted on), mapped onto this round's round below."""
    if not (below + 1) // 2 <= count <= 2 * below:
        raise EditError(f"R{i + 1} cannot go from {below} to {count} stitches: a round can at most double "
                        f"({2 * below}) or halve ({(below + 1) // 2})")
    keys = [k for k, _ in row.stitches()]
    dC, dP = below - row.consumes(), count - row.produces()
    if dC == 0 and dP == 0:
        return row
    phase = (i * GOLDEN) % 1.0
    n_old = row.consumes()
    where = "the round" if span is None else f"stitches {span[0]}-{span[1]}"

    def inside(kind: str | None = None, pair: bool = False) -> list[int]:
        """Stitches (indices into ``keys``) of ``kind`` that start in the span; with ``pair``, plain
        stitches followed by another plain stitch."""
        out, pos = [], 0
        lo = hi = None
        if span is not None:
            a, b, n0 = span
            lo = int(np.floor((a - 1) * n_old / max(n0, 1)))
            hi = int(np.ceil(b * n_old / max(n0, 1))) - 1
        for j, k in enumerate(keys):
            ok = lo is None or ((lo <= pos <= hi) if lo <= hi else (pos >= lo or pos <= hi))
            if ok and (kind is None or k == kind) and (not pair or (j + 1 < len(keys) and keys[j + 1] == "sc")):
                out.append(j)
            pos += 2 if k == "dec" else 1
        return out

    def pick(cands: list[int], n: int, apart: bool = False) -> list[int]:
        """``n`` of ``cands`` spread evenly (with ``apart``, no two side by side)."""
        if n <= 0:
            return []
        if n > len(cands):
            raise EditError(f"R{i + 1}: not enough room in {where} for this change; use a wider range or 'spread'")
        chosen = sorted({cands[int((j + phase) * len(cands) / n) % len(cands)] for j in range(n)})
        if apart:
            kept = []
            for j in chosen:
                if not kept or j > kept[-1] + 1:
                    kept.append(j)
            extra = [j for j in cands if all(abs(j - x) > 1 for x in kept)]
            while len(kept) < n and extra:
                kept.append(extra.pop(0))
                kept.sort()
                extra = [j for j in extra if all(abs(j - x) > 1 for x in kept)]
            if len(kept) < n:
                raise EditError(f"R{i + 1}: not enough plain stitches side by side in {where}")
            chosen = kept
        return chosen

    def apply(change: dict[int, list[str]]) -> None:
        nonlocal keys
        out = []
        for j, k in enumerate(keys):
            out += change.get(j, [k])
        keys = out

    def swap(kind: str, into: list[str], n: int, fallback: str, fallback_into: list[str], pair: bool) -> None:
        """Turn up to ``n`` stitches of ``kind`` into ``into``, the rest of ``fallback`` (or pairs of
        plain stitches) into ``fallback_into``."""
        have = inside(kind)
        change = {j: list(into) for j in pick(have, min(n, len(have)))}
        first = list(change)
        rest = n - len(first)
        if rest:
            cands = [j for j in inside(fallback, pair=pair) if j not in change and (j + 1 not in change or not pair)]
            for j in pick(cands, rest, apart=pair):
                change[j] = list(fallback_into)
                if pair:
                    change[j + 1] = []
        apply(change)

    if dC and dP and np.sign(dC) == np.sign(dP):  # plain stitches in or out
        m = min(abs(dC), abs(dP))
        if dC > 0:
            apply({j: ["sc", keys[j]] for j in pick(inside(), m)})
        else:
            apply({j: [] for j in pick(inside("sc"), m)})
        dC -= int(np.sign(dC)) * m
        dP -= int(np.sign(dP)) * m
    if dP > 0:  # more made from the same stitches: a decrease becomes two stitches, else an increase
        swap("dec", ["sc", "sc"], dP, "sc", ["inc"], False)
    elif dP < 0:  # fewer made: an increase becomes one stitch, else two stitches are worked together
        swap("inc", ["sc"], -dP, "sc", ["dec"], True)
    if dC > 0:  # one more stitch below, the same made: an increase becomes two stitches, else a decrease
        swap("inc", ["sc", "sc"], dC, "sc", ["dec"], False)
    elif dC < 0:  # one fewer below: a decrease becomes one stitch, else two stitches become an increase
        swap("dec", ["sc"], -dC, "sc", ["inc"], True)
    new = Row(RowKind.ROUND, compress([(k, None) for k in keys]), count, note=row.note)
    if new.consumes() != below or new.produces() != count:
        raise EditError(f"R{i + 1}: could not rework the round to go from {below} to {count} stitches")
    return _keep_turn(new, row.short) if row.short is not None else new


def _keep_turn(row: Row, short: ShortRows) -> Row:
    """Keep a pair of short rows on a round whose stitches changed, at the nearest place it fits."""
    n = row.produces()
    width = min(short.width, n - 1)
    done, ends = 0, []
    for s, _ in row.stitches():
        done += 2 if s == "inc" else 1
        ends.append(done)
    ok = [e for e in ends if width <= e <= n]
    if not ok or width < 2:
        return row
    after = min(ok, key=lambda e: abs(e - short.after))
    return replace(row, short=ShortRows(after, width))


def _fit_rounds(T: GeoTarget, rows: list[Row], levels: list[float], explicit: set[int]) -> tuple[list[Row], list[str]]:
    """Rounds that no longer work into the round below (because that one changed) are planned
    again with the same stitch count, unless they were written in this change: then it is an
    error the writer should see."""
    out, said = list(rows), []
    bad = [f"R{i + 1} works into {out[i].consumes()} stitches, but R{i} has {out[i - 1].produces()}"
           for i in sorted(explicit) if 0 < i < len(out) and out[i].consumes() != out[i - 1].produces()]
    if bad:  # the writer's own rounds first: the rounds after them follow from these
        raise EditError("the pattern would not add up, nothing was changed:\n  " + "\n  ".join(bad))
    for i in range(1, len(out)):
        below, row = out[i - 1].produces(), out[i]
        if row.consumes() == below:
            continue
        count = row.produces()
        try:
            out[i] = _adjust(row, below, count, None, i)
        except EditError:
            counts = [r.produces() for r in out]
            try:
                out[i] = _replan(T, row, below, count, "model", levels, counts, _points_safe(T, levels, counts), i)
            except EditError as exc:
                raise EditError(f"{exc}. R{i + 1} keeps its {count} stitches when R{i} changes: change R{i + 1} "
                                "in the same edit too") from None
        said.append(f"R{i + 1} reworked to go from {below} to {count} stitches")
    return out, said


def _problems(rows: list[Row], terms: Terms) -> list[str]:
    pattern = Pattern(rows, terms=terms)
    out = []
    for i in range(1, len(rows)):
        if rows[i].consumes() != rows[i - 1].produces():
            out.append(f"R{i + 1} works into {rows[i].consumes()} stitches, but R{i} has {rows[i - 1].produces()}")
    if not out:
        out = [str(x) for x in check(pattern) if x.severity is Severity.ERROR]
    return out


def _warnings(rows: list[Row], terms: Terms) -> list[str]:
    return [str(x) for x in check(Pattern(rows, terms=terms)) if x.severity is not Severity.ERROR]


def _settle_levels(levels: list[float], T: GeoTarget) -> list[float]:
    """Where new rounds start out: between their neighbours on the model. An open piece's last
    round is always its edge."""
    lv = np.array(levels, float)
    n = len(lv)
    if T.open and not np.isnan(lv[-1]) and lv[-1] < T.D - 1e-6:
        lv[-1] = T.D
    if T.open and np.isnan(lv[-1]):
        known = np.where(~np.isnan(lv))[0]
        if len(known) and lv[known[-1]] >= T.D - 1e-6:
            lv[known[-1]] = np.nan  # the old edge is now an ordinary round
        lv[-1] = T.D
    idx = np.arange(n)
    known = ~np.isnan(lv)
    xs = np.r_[-1, idx[known], n] if not T.open else np.r_[-1, idx[known]]
    ys = np.r_[0.0, lv[known], T.D] if not T.open else np.r_[0.0, lv[known]]
    lv = np.interp(idx, xs, ys)
    for i in range(1, n):  # strictly increasing
        lv[i] = max(lv[i], lv[i - 1] + 1e-4)
    return list(np.minimum(lv, T.D))


def _points(T: GeoTarget, levels, counts: list[int], like: GeoPlan | None = None) -> list[np.ndarray]:
    """Each round's stitches spread along its distance line on the model, as ``geodesic3d.plan``
    places them: where the simulation starts from, and the guide for lining it up. Rounds that are the
    same in the plan ``like`` stay exactly where it has them, so that what was not changed stays put."""
    if T.chain is not None:  # round 1 starts at the chain's last stitch, as geodesic3d.plan has it
        ref = T.start_pts[-1]
    else:
        _, axes = T.surf.principal_axes()
        ref = T.start + 1e3 * axes[1]
    loops = [T.loop(float(lv)) for lv in levels]
    out = [resample_loop(loops[0], counts[0], start=loops[0][np.argmin(np.linalg.norm(loops[0] - ref, axis=1))])]
    for i in range(1, len(counts)):
        out.append(resample_loop(loops[i], counts[i], start=out[-1][0]))
    if like is None:
        return out
    for i, (lv, n) in enumerate(zip(levels, counts)):
        k = int(np.argmin(np.abs(like.levels - lv)))
        known = like.points[k] if abs(like.levels[k] - lv) < 1e-6 else None
        if known is not None and len(known) == n:
            out[i] = known
        else:
            out[i] = resample_loop(loops[i], n, start=known[0] if known is not None else out[max(i - 1, 0)][0])
    return out


def _points_safe(T: GeoTarget, levels, counts):
    lv = np.asarray(levels, float)
    if np.isnan(lv).any():
        return None
    return _points(T, lv, counts)


def _stitch_point(geo: GeoResult, r: int, s: int) -> np.ndarray:
    rounds = geo.sim.rounds
    if not 1 <= r <= len(rounds):
        raise EditError(f"there is no round {r}: the piece has R1 to R{len(rounds)}")
    if not 1 <= s <= len(rounds[r - 1]):
        raise EditError(f"R{r} has stitches 1 to {len(rounds[r - 1])}")
    return geo.aligned[rounds[r - 1][s - 1]]


def _round_texts(pattern: Pattern) -> list[str]:
    out = []
    for row in pattern.rows:
        one = write(Pattern([row], terms=pattern.terms), explain_turns=False).splitlines()[-1]
        out.append(re.sub(r"^(R|Row )\d+(-\d+)?:\s*", "", one))
    return out


def _body(pattern: Pattern) -> str:
    lines = write(pattern).split("\n")
    return "\n".join(ln for ln in lines if not ln.startswith(("Pattern:", "Terms:", "Colors:"))).strip("\n") + "\n"


def _stitches(geo: GeoResult) -> int:
    return int(sum(r.worked() for r in geo.pattern.rows))


# ------------------------------------------------------------------ helpers: geometry and words


def _signed(index: ModelIndex, X: np.ndarray) -> np.ndarray:
    """Distance of each point from the model, cm: + outside, - inside."""
    d, _, _ = index.look(X)
    _, j = index.tree.query(X)
    side = np.einsum("ij,ij->i", X - index.P[j], index.N[j])
    return np.where(side < 0, -d, d)


_DIRS = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
_DIR_NAMES = ["+x", "-x", "+y", "-y", "up", "down"]


def _mirror_plane(V: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """The upright plane (a point and its normal, near the ``axis`` direction) that the part of
    the model ``V`` is most nearly symmetric about: a head may be turned a little."""
    from scipy.spatial import cKDTree

    V = np.asarray(V, float)
    P = V[:: max(1, len(V) // 1500)]
    tree = cKDTree(P)
    best = (np.inf, None, None)
    for turn in np.radians(np.arange(-40, 41, 2)):
        base = np.eye(3)[axis]
        n = np.array([base[0] * np.cos(turn) - base[1] * np.sin(turn), base[0] * np.sin(turn) + base[1] * np.cos(turn), 0])
        c = P.mean(axis=0)
        for _ in range(3):  # the plane's place: the middle of the part and its mirror image
            M = P - 2 * ((P - c) @ n)[:, None] * n
            d, j = tree.query(M)
            c = c + 0.5 * ((P[j] - M) @ n).mean() * n
        M = P - 2 * ((P - c) @ n)[:, None] * n
        err = float(np.mean(tree.query(M)[0]))
        if err < best[0]:
            best = (err, c, n)
    return best[1], best[2]


def _direction(text: str) -> np.ndarray | None:
    """'-y', 'up', '-y down', '+x,-y': a unit vector in the model's axes, or None if it is not one."""
    words = re.findall(r"[+-]?[xyz]|up|down", text)
    if not words or re.sub(r"[+-]?[xyz]|up|down|[\s,&]|and", "", text):
        return None
    v = np.zeros(3)
    for w in words:
        if w in ("up", "down"):
            v += _DIRS[4 if w == "up" else 5]
        else:
            axis = "xyz".index(w[-1])
            v[axis] += -1.0 if w.startswith("-") else 1.0
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else None


def _facing_span(normals: np.ndarray, towards: np.ndarray, change: int) -> tuple[int, int, int]:
    """A stitch range (first, last, stitches in the round) centred on the stitch that faces
    ``towards`` most, wide enough for ``change`` stitch changes kept apart."""
    n = len(normals)
    score = normals @ towards
    score = np.convolve(np.concatenate([score[-1:], score, score[:1]]), np.ones(3) / 3, mode="valid")  # less noisy
    j = int(np.argmax(score))
    w = int(min(n - 1, max(2 * max(change, 1) + 2, round(n / 4))))
    lo = (j - w // 2) % n
    return lo + 1, (lo + w - 1) % n + 1, n


def _facing(normals: np.ndarray, limit: int = 4) -> str:
    """Which way a round's stitches face, as runs of stitches: ``+x 1-8, up 9-15, ...``."""
    lab = np.argmax(normals @ _DIRS.T, axis=1)
    n = len(lab)
    if (lab == lab[0]).all():
        return _DIR_NAMES[lab[0]]
    start = int(np.nonzero(lab != np.roll(lab, 1))[0][0])  # begin at a change so runs do not wrap
    order = np.roll(np.arange(n), -start)
    runs: list[list] = []
    for i in order:
        if runs and runs[-1][0] == lab[i]:
            runs[-1][2] = i
        else:
            runs.append([lab[i], i, i])
    runs = [r for r in runs if (r[2] - r[1]) % n + 1 >= 2] or runs  # a single odd stitch is noise
    merged: list[list] = []
    for r in runs:
        if merged and merged[-1][0] == r[0]:
            merged[-1][2] = r[2]
        else:
            merged.append(list(r))
    merged.sort(key=lambda r: r[1])
    parts = [f"{_DIR_NAMES[d]} {a + 1}-{b + 1}" if a != b else f"{_DIR_NAMES[d]} {a + 1}" for d, a, b in merged]
    return ", ".join(parts[:limit + 2])


def _round_shift(old: Version, new: Version, show: int = 4) -> str:
    """The rounds whose distance from the model changed most."""
    if len(old.rows) != len(new.rows):
        return ""
    idx = ModelIndex.of(new.geo.target)
    a = _signed(idx, old.geo.aligned)
    b = _signed(idx, new.geo.aligned)
    da = np.array([a[np.asarray(r)].mean() for r in old.geo.sim.rounds])
    db = np.array([b[np.asarray(r)].mean() for r in new.geo.sim.rounds])
    if len(da) != len(db):
        return ""
    diff = db - da
    top = [i for i in np.argsort(-np.abs(diff))[:show] if abs(diff[i]) >= 0.02]
    return ", ".join(f"R{i + 1} {10 * diff[i]:+.1f} (now {10 * db[i]:+.1f})" for i in sorted(top))


def _toy_line(toy, generated) -> str:
    line = (f"Finished toy (all pieces simulated, stuffed and sewn on) vs the model: {10 * toy.mean_cm:.2f} mm on "
            f"average, 90% within {10 * toy.most_cm:.2f} mm")
    if generated is not None and generated is not toy:
        line += f" (as generated: {10 * generated.mean_cm:.2f} mm and {10 * generated.most_cm:.2f} mm)"
    return line + "."


def _grey(V, F):
    from .render3d import MODEL_GREY

    return (np.asarray(V, float), np.asarray(F), np.tile(MODEL_GREY, (len(F), 1)))


def _middle(V: np.ndarray) -> np.ndarray:
    return 0.5 * (V.min(axis=0) + V.max(axis=0))
