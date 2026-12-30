"""An MCP server, so an LLM (Claude Desktop, Claude Code or any MCP client) can make an amigurumi
pattern from a 3D model, or a colour chart from a picture, with the generator and then refine it
by hand.

The generator does the heavy lifting: it splits the model into pieces, plans every round and
fits the stitch counts by simulating the crocheted fabric. What it cannot do is judgement: an
ear that should stay pointed although the smoothed model is round, a snout that needs a few
extra stitches on one side, where the eyes go, whether a part is stuffed at all. The LLM looks
at pictures of the model and the simulated toy, changes rounds, and every change is simulated
and scored again, so it can see what it did and undo it. For pictures it tries sizes and colour
counts, finds the details the chart lost and recolours stitches by hand.

Run it with ``crochetgen-mcp`` (or ``python -m crochetgen.mcp_server``); it talks MCP over
stdin/stdout. It needs the ``mcp`` package: ``pip install "crochetgen[mcp]"``.
"""

from __future__ import annotations

import io
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from PIL import Image as PILImage

try:
    import anyio
    from mcp.server.mcpserver import Context, Image, MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from pydantic import BaseModel, Field
except ImportError as exc:  # pragma: no cover
    raise ImportError('the MCP server needs the mcp package (version 2): pip install "crochetgen[mcp]"') from exc

from . import live
from .chartstudio import ChartError, ChartStudio
from .studio import EditError, Studio

INSTRUCTIONS = """\
Crochet pattern generator: amigurumi patterns from 3D models, and colour charts (graphgan, C2C,
tapestry, filet) from pictures; refined by you. Files are read from this computer by absolute path:
a file attached in the chat is not on this computer, so ask where it is saved.

When asked for a pattern, do the whole job yourself: make it, review it, look at the pictures,
fix what is off, check again, and save; then say what you changed and what is left. Do not stop
after the first result. The prompts amigurumi_from_model and chart_from_picture spell out the loop.

3D model -> amigurumi:
1. prepare_model rebuilds the model for crochet (smoothing details smaller than a stitch) and
   splits it into pieces (body, head, legs, ears...), with a picture. Check the split and what
   smoothing took away; call it again with other settings if needed.
2. make_pattern plans every round of single crochet and simulates the stuffed fabric until each
   piece matches its part of the model: a minute or a few. It returns while it works; call
   wait_for_pattern until it is done. (open_model does steps 1 and 2 in one go.)
3. review lists what is most worth fixing, measured. Your job is the judgement the generator
   cannot make. look(what="model") and look(what="toy") show the model and the finished toy; for a
   piece worth improving, read show_rounds (every round's stitch count, how wide the model and the
   simulated piece are there, how far each round sits out (+) or in (-) in mm, which way its
   stitches face) and look(what="piece", piece=...) (red: the simulated piece sits outside the
   model, blue: inside; round numbers; every 5th round darker). Change it with edit_piece, or let
   the generator make it again with remake_piece; look again, keep it or undo it. save writes the
   pattern, the PDF, pictures and a session file.

Picture -> chart: make_chart (try a few sizes and colour counts; use_chart takes one back),
review_chart, look_chart up close, recolor_chart to fix stitches by hand, save_chart.

Good changes are small and deliberate: a pointier ear tip (fewer stitches in its first rounds,
slower increases), a muzzle (a few extra stitches over some rounds, where="-y" to put them on the
side facing forward: see which way that is in the pictures and in show_rounds), eyes marked where
they go (mark one with mirror="x" for the other: rounds cross a face at a slant, so the other eye
is rarely on the same round; check with look(straight=true)), an ear left unstuffed, a part sewn
a little higher. Change a stitch
count with a "count" change: it edits the round with as few stitches changed as possible and
reworks the round after it so it still adds up. Write rounds yourself with "replace"/"insert"
when you want full control; every round must work into exactly the stitches of the round before
(sc: 1 into 1, inc: 1 into 2, dec: 2 into 1); if it does not, nothing changes and you are told
which round is off.

The score compares a piece with its part of the model (lower is closer). A deliberate change
away from the model, like a pointier ear than the smoothed model, raises it: judge those in the
pictures (look(what="piece") shows the model file as it was too, before smoothing).

Pictures: four views around the model. The front view looks at the -y side, right at -x, back at
+y, left at +x, each turned 20 degrees to show depth (straight=true: straight on); a small key
shows x (red), y (green) and z (blue, up). show_rounds names which way
stitches face with the same axes (+x, -y, up, ...). Rounds are numbered from the start (R1: the
magic ring, or for a flattened piece the round worked along both sides of a foundation chain,
'R1: ch 9, sc in 2nd ch from hook, sc 6, 3 sc in last ch, along the other side: sc 6, 2 sc in
last ch (18)'); stitches from the first stitch of the round.
"""

server = MCPServer("crochetgen", instructions=INSTRUCTIONS)


# ------------------------------------------------------------------ the session and its job

@dataclass
class _Job:
    """The generator, working on a background thread: ``work(log)`` runs there and its result is
    handed to ``finish`` (also off the event loop), which says what came of it."""
    what: str
    work: object = None
    finish: object = None
    thread: threading.Thread | None = None
    watch: object = None
    started: float = field(default_factory=time.monotonic)
    log: list = field(default_factory=list)
    value: object = None
    error: str = ""
    told: list | None = None  # what finish said, so a second wait says it again

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()


class _State:
    def __init__(self):
        self.lock = threading.Lock()
        self.studio: Studio | None = None
        self.draft = None  # draft3d.Draft: the model prepared by prepare_model, before generating
        self.chart = ChartStudio()
        self.job: _Job | None = None


STATE = _State()


def _studio() -> Studio:
    s = STATE.studio
    if s is None:
        job = STATE.job
        if job is not None and job.running:
            raise ToolError("the generator is still working: call wait_for_pattern")
        raise ToolError("no pattern is open: call prepare_model and make_pattern (or open_model) first")
    return s


def _run(job: _Job) -> None:
    def log(msg):
        job.log.append(str(msg).strip())
        del job.log[:-20]

    try:
        with job.watch:
            job.value = job.work(log)
    except Exception as exc:  # reported on the next wait_for_pattern
        job.error = f"{type(exc).__name__}: {exc}" if not isinstance(exc, (ValueError, FileNotFoundError)) else str(exc)


def _start(what: str, work, finish, *, replaces_toy: bool) -> _Job:
    with STATE.lock:
        job = STATE.job
        if job is not None and job.running:
            raise ToolError(f"the generator is already working on {job.what}: call wait_for_pattern or stop_generating")
        # (the watch is there before the work starts, so a stop that comes right away is not lost)
        job = _Job(what=what, work=work, finish=finish, watch=live.Watch())
        if replaces_toy:
            STATE.studio = None  # the toy that was open is replaced, not edited while the new one is made
        job.thread = threading.Thread(target=_run, args=(job,), name="crochetgen-job", daemon=True)
        STATE.job = job
        job.thread.start()
    return job


def _progress(job: _Job) -> str:
    secs = time.monotonic() - job.started
    snap = getattr(job.watch, "snap", None)
    parts = [f"The generator is still working on {job.what} ({secs:.0f} s so far)."]
    if snap is not None:
        if snap.piece:
            parts.append(f"Now: {snap.piece}.")
        if snap.stage:
            parts.append(snap.stage + ".")
        if snap.expected:
            parts.append(f"{snap.sims} of at most {snap.expected} simulations for this piece.")
        if snap.score is not None:
            parts.append(f"Closest so far: score {snap.score:.3f}.")
    if job.log:
        parts.append(f"Last step: {job.log[-1]}.")
    parts.append("Call wait_for_pattern to keep waiting, or stop_generating to keep the closest shapes so far.")
    return " ".join(parts)


async def _wait(job: _Job, seconds: float, ctx: Context | None) -> list:
    end = time.monotonic() + max(0.0, float(seconds))
    while job.running and time.monotonic() < end:
        await anyio.sleep(0.5)
        if ctx is not None:
            snap = getattr(job.watch, "snap", None)
            frac = snap.fraction if snap is not None else None
            try:
                await ctx.report_progress(round(100 * frac) if frac else 0, 100, _progress(job)[:200])
            except Exception:  # progress is a courtesy
                pass
    if job.running:
        return [_progress(job)]
    if job.error:
        return [f"The generator stopped with an error: {job.error}"]
    if job.told is None:
        out = await anyio.to_thread.run_sync(job.finish, job)
        job.told = out if isinstance(out, list) else [out]
    took = time.monotonic() - job.started
    return [f"Done in {took:.0f} s.\n\n" + job.told[0], *job.told[1:]]


def _pattern_done(session: dict | None):
    def finish(job: _Job) -> list:
        studio = job.value
        if job.watch.was_stopped:
            studio.notes.insert(0, "the generator was stopped early: it kept the closest shapes it had found")
        head = ""
        if session is not None:
            head = f"Restored from the saved session:\n{studio.resume(session)}\n\n"
        STATE.studio = studio
        return [head + studio.overview() + "\n\nNext: review, then look(what='toy') and look(what='model'); "
                "show_rounds for a piece you want to improve."]
    return finish


def _png(img, caption: str) -> list:
    buf = io.BytesIO()
    img.convert("RGB").quantize(256, method=PILImage.Quantize.MEDIANCUT).save(buf, format="PNG")  # half the bytes
    return [caption, Image(data=buf.getvalue(), format="png")]


def _call(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except (EditError, ChartError, ValueError, FileNotFoundError, KeyError) as exc:
        raise ToolError(str(exc)) from None


# ------------------------------------------------------------------ making the pattern

_FILE_DESC = ("Absolute path of the 3D model file on this computer (.stl, .obj, .glb, .gltf, .ply, .off). A file "
              "attached in the chat is not on this computer: ask for the path where it is saved.")


Style = Literal["book", "words", "map"]
STYLE = Field("book", description="How pattern.pdf looks: book (short crochet words, one line per colour), words "
                                  "(whole sentences, for beginners) or map (strips of coloured boxes).")


@server.tool(structured_output=False)
async def prepare_model(
    model_path: str = Field(description=_FILE_DESC),
    length_cm: float = Field(description="How long the finished toy should be, along its longest side, in cm (e.g. 20)."),
    prepare: Literal["none", "some", "strong"] = Field(
        "some", description="How much the model is rebuilt for crochet: joining loose parts and smoothing details "
        "smaller than a stitch. 'some' suits most models; 'none' keeps it exactly as it is (sharp tips stay, but "
        "thin parts may fail); 'strong' for messy scans."),
    stitch_size: Literal["big", "medium", "small"] = Field("medium", description="Stitch size relative to the toy: "
                                                            "big stitches are easier, small ones keep more detail."),
    yarn: str | None = Field(None, description="Yarn weight: lace, fingering, sport, dk, worsted, aran, bulky, "
                                               "super-bulky or jumbo. Empty: recommended for the size."),
    hook_mm: float | None = Field(None, description="Hook size in mm. Empty: recommended for the yarn."),
    gauge: str | None = Field(None, description="A measured swatch: stitches x rounds per 10 cm, e.g. '18x20'."),
    name: str | None = Field(None, description="The toy's name, for the pattern. Empty: the file's name."),
    wait_seconds: float = Field(50, description="How long to wait before returning (it keeps working after; then "
                                                "call wait_for_pattern)."),
    ctx: Context | None = None,
) -> list:
    """Step 1 for a 3D model: rebuild it for crochet and split it into the pieces the pattern
    will have, without making the pattern yet (about half a minute). Returns the pieces (what
    each is, how many to make, what it is sewn onto, how long, how many stitches around) and a
    picture: the file as it was, the rebuilt model (red where the file reaches further out: tips
    and ridges smoothing took away) and the pieces in colour. Check that the split makes sense
    and that nothing important was smoothed away; if not, call it again with other settings
    (prepare, length_cm, stitch_size). Then make_pattern makes the pattern from it."""
    path = Path(model_path).expanduser()
    if not path.is_file():
        raise ToolError(f"no model file at {model_path!r}: give the absolute path of a .stl, .obj, .glb, .gltf, "
                        ".ply or .off file on this computer")
    from .draft3d import prepare_file

    kw = dict(height_cm=length_cm, prepare=prepare, stitch_size=stitch_size, yarn=yarn, hook_mm=hook_mm,
              gauge=gauge, name=name)

    def finish(job: _Job) -> list:
        draft = job.value
        STATE.draft = draft
        img = draft.picture(260)
        return [draft.describe() + "\n\nNext: check the pieces in the picture. If the split or the smoothing is "
                "wrong, call prepare_model again with other settings; otherwise make_pattern.",
                *_png(img, "Top: the model file. Middle: rebuilt for crochet (red: the file reaches further out "
                      "there). Bottom: the pieces, lettered.")]

    job = _start(f"preparing {path.name}", lambda log: prepare_file(path, log=log, **kw), finish, replaces_toy=False)
    return await _wait(job, wait_seconds, ctx)


@server.tool(structured_output=False)
async def make_pattern(
    effort: Literal["quick", "normal", "thorough"] = Field(
        "normal", description="How hard the generator searches: quick (about a minute for an animal), normal "
        "(a few minutes), thorough (longer, closest fit)."),
    short_rows: bool = Field(False, description="Allow short rows (turning part way round) where a piece bends."),
    stuffing: Literal["light", "regular", "firm"] | None = Field(
        None, description="Use the experimental yarn model with this stuffing; leave empty for the standard simulator."),
    terms: Literal["US", "UK"] = Field("US", description="Crochet terms for the written pattern."),
    name: str | None = Field(None, description="The toy's name. Empty: as given to prepare_model."),
    wait_seconds: float = Field(40, description="How long to wait before returning (it keeps working after; then "
                                                "call wait_for_pattern)."),
    ctx: Context | None = None,
) -> list:
    """Step 2: make the pattern from the model prepare_model prepared, and open it for refining
    (replaces the pattern that was open). Every round is planned and each piece simulated,
    stuffed, until it matches its part of the model. Returns the overview when done, otherwise
    how far it got (call wait_for_pattern)."""
    draft = STATE.draft
    if draft is None:
        raise ToolError("no model is prepared: call prepare_model first")
    kw = dict(effort=effort, short_rows=short_rows, stuffing=stuffing, terms=terms, name=name or draft.settings.get("name"))
    job = _start(draft.path.name, lambda log: Studio.from_draft(draft, log=log, **kw), _pattern_done(None),
                 replaces_toy=True)
    return await _wait(job, wait_seconds, ctx)


@server.tool(structured_output=False)
async def open_model(
    model_path: str = Field(description=_FILE_DESC),
    length_cm: float = Field(description="How long the finished toy should be, along its longest side, in cm (e.g. 20)."),
    prepare: Literal["none", "some", "strong"] = Field(
        "some", description="How much the model is rebuilt for crochet first: joining loose parts and smoothing "
        "details smaller than a stitch. 'some' suits most models; 'none' keeps it exactly as it is."),
    effort: Literal["quick", "normal", "thorough"] = Field(
        "normal", description="How hard the generator searches: quick (about a minute for an animal), normal "
        "(a few minutes), thorough (longer, closest fit)."),
    stitch_size: Literal["big", "medium", "small"] = Field("medium", description="Stitch size relative to the toy: "
                                                            "big stitches are easier, small ones show more detail."),
    short_rows: bool = Field(False, description="Allow short rows (turning part way round) where a piece bends."),
    stuffing: Literal["light", "regular", "firm"] | None = Field(
        None, description="Use the experimental yarn model with this stuffing; leave empty for the standard simulator."),
    yarn: str | None = Field(None, description="Yarn weight: lace, fingering, sport, dk, worsted, aran, bulky, "
                                               "super-bulky or jumbo. Empty: recommended for the size."),
    hook_mm: float | None = Field(None, description="Hook size in mm. Empty: recommended for the yarn."),
    gauge: str | None = Field(None, description="A measured swatch: stitches x rounds per 10 cm, e.g. '18x20'."),
    terms: Literal["US", "UK"] = Field("US", description="Crochet terms for the written pattern."),
    name: str | None = Field(None, description="The toy's name, for the pattern. Empty: the file's name."),
    session_file: str | None = Field(None, description="A session.json written by save: opens the model with the "
                                                       "settings it was saved with and brings back every changed piece "
                                                       "(the other settings here are then ignored, except model_path "
                                                       "if the model moved)."),
    wait_seconds: float = Field(40, description="How long to wait for the generator before returning (it keeps "
                                                "working after; then call wait_for_pattern)."),
    ctx: Context | None = None,
) -> list:
    """prepare_model and make_pattern in one step, without looking in between (or bring back a
    session saved by save, with session_file). Takes from about a minute to several: returns the overview when done, otherwise how far it got (call
    wait_for_pattern). Opening a model replaces the one that was open."""
    session = None
    kw = dict(height_cm=length_cm, prepare=prepare, effort=effort, stitch_size=stitch_size, short_rows=short_rows,
              stuffing=stuffing, yarn=yarn, hook_mm=hook_mm, gauge=gauge, terms=terms, name=name)
    path = Path(model_path).expanduser() if model_path else None
    if session_file:
        try:
            session = json.loads(Path(session_file).expanduser().read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ToolError(f"cannot read the session file: {exc}") from None
        if session.get("format") != "crochetgen-studio/1":
            raise ToolError("this is not a session file written by save")
        saved = dict(session.get("settings") or {})
        saved_model = Path(saved.pop("model", "") or "")
        kw = {k: saved[k] for k in kw if k in saved}
        kw["height_cm"] = saved.get("height_cm") or length_cm
        if path is None or not path.is_file():
            path = saved_model
    if path is None or not path.is_file():
        raise ToolError(f"no model file at {model_path!r}: give the absolute path of a .stl, .obj, .glb, .gltf, .ply or .off file")
    kw = dict(path=path, **kw)
    job = _start(path.name, lambda log: Studio.open(log=log, **kw), _pattern_done(session), replaces_toy=True)
    return await _wait(job, wait_seconds, ctx)


@server.tool(structured_output=False)
async def wait_for_pattern(seconds: float = Field(45, description="How long to wait at most, in seconds."),
                           ctx: Context | None = None) -> list:
    """Wait for the generator (prepare_model, make_pattern, open_model or remake_piece): what it
    made when it is done, otherwise how far it got."""
    job = STATE.job
    if job is None:
        raise ToolError("nothing is being made: call prepare_model or make_pattern")
    return await _wait(job, seconds, ctx)


@server.tool(structured_output=False)
async def stop_generating(ctx: Context | None = None) -> list:
    """Stop the generator early: it finishes the simulations already running and keeps the
    closest shapes it found, so the pattern is usable but fits the model less well."""
    job = STATE.job
    if job is None or not job.running:
        raise ToolError("the generator is not working")
    if job.watch is not None:
        job.watch.stop()
    return await _wait(job, 60, ctx)


# ------------------------------------------------------------------ reading

@server.tool(structured_output=False)
def overview() -> str:
    """The open toy: its size, the stitch size, every piece (rounds, stitches, how close it is to
    the model, which version is in use) and how close the finished toy is to the model."""
    return _call(_studio().overview)


@server.tool(structured_output=False)
def review() -> str:
    """What is most worth fixing next, measured and ranked: pieces whose size or width is off,
    pieces far from the model in the finished toy, tips the rebuilt model smoothed away, the
    generator's warnings; then what is not done yet (eyes marked, a look at the pictures). Each
    item says how to look at it and what kind of change may help. Call it after the pattern is
    made and again after changes; it measures, you judge from the pictures."""
    return _call(_studio().review)


@server.tool(structured_output=False)
def show_rounds(piece: str = Field(description="The piece's letter, e.g. 'C'.")) -> str:
    """Every round of a piece, as a table: its stitch count, how wide the model is there and how
    wide the simulated piece is (both in stitches), how far the round sits out (+) or in (-) from
    the model in mm, which way its stitches face (+x/-x/+y/-y/up/down, with stitch ranges), and
    the instructions. Also its marks and any warnings. Read this before changing a piece."""
    return _call(_studio().rounds, piece)


@server.tool(structured_output=False)
def show_pattern(piece: str | None = Field(None, description="A piece's letter for just that piece; empty for "
                                                               "the whole pattern with the assembly instructions.")) -> str:
    """The written pattern as a crocheter will read it."""
    return _call(_studio().pattern, piece)


@server.tool(structured_output=False)
def history(piece: str = Field(description="The piece's letter.")) -> str:
    """Every version of a piece: why it was made, its score, and which one is in use."""
    return _call(_studio().history, piece)


_SIZES = {"small": 220, "normal": 300, "large": 420}


@server.tool(structured_output=False)
def look(
    what: Literal["toy", "piece", "model"] = Field(
        "toy", description="'toy': the model above the finished toy, each piece in its own colour and lettered. "
        "'piece': one piece's part of the model (and of the model file as it was, before smoothing) above the "
        "simulated piece, coloured by how far it sits out (red) or in (blue), with round numbers and marks. "
        "'model': the model file as it was and as rebuilt for crochet."),
    piece: str | None = Field(None, description="For what='piece': the piece's letter."),
    versions: list[int] | None = Field(
        None, description="For 'piece': which versions to show (e.g. [1, 3] to compare the generator's with yours); "
        "default the one in use. For 'toy': [1] adds the toy as first generated."),
    focus: list[str] | None = Field(None, description="For 'toy': piece letters to look at closely, e.g. ['C', 'F'] "
                                                       "for the head and ears."),
    size: Literal["small", "normal", "large"] = Field("normal", description="Picture size."),
    straight: bool = Field(False, description="Look straight at the front, sides and back, to judge symmetry "
                                              "(e.g. two eyes); by default each view is turned a little to show depth."),
) -> list:
    """A picture to look at: four views around the model (front looks at the -y side, right at -x,
    back at +y, left at +x, each turned 20 degrees unless straight; a small key shows the axes, z is
    up)."""
    s = _studio()
    if what == "piece" and not piece:
        raise ToolError("which piece? give its letter, e.g. piece='C'")
    img = _call(s.picture, what, piece, versions, focus, _SIZES[size], straight)
    captions = {"toy": "The model (grey) and the finished toy, each piece lettered.",
                "piece": f"Piece {str(piece).upper()}: its part of the model (grey) and the simulated piece "
                         "(red: outside the model, blue: inside; every 5th round darker; numbers: rounds).",
                "model": "The model file as it was and as rebuilt for crochet."}
    return _png(img, captions[what])


# ------------------------------------------------------------------ changing

class Change(BaseModel):
    """One change to a piece. Round numbers refer to the pattern as the changes before this one
    in the same edit_piece call left it."""
    op: Literal["replace", "insert", "delete", "count", "note", "stuffing", "mark", "unmark", "sew_at"] = Field(description=(
        "replace: rewrite rounds `round` to `to` with `text`. "
        "insert: add the rounds in `text` after round `after`. "
        "delete: remove rounds `round` to `to`. "
        "count: change the stitch count of rounds `round` to `to` to `stitches` (or by `add`), placing the "
        "increases or decreases by `where`; the round after is reworked to fit. "
        "note: a note for the crocheter on round `round` (`text`; empty removes it). "
        "stuffing: how this piece is stuffed (`level`). "
        "mark: mark round `round`, stitch `stitch` with `label` (e.g. 'eye', 'nose'): it is written into the "
        "pattern and drawn in the pictures, and stays at that spot on the piece when rounds change; with `mirror`, "
        "its mirror image too (the other eye). "
        "unmark: remove the marks with `label` (empty: all). "
        "sew_at: sew copy `copy` of this piece onto its parent piece centred on the parent's round `round`, "
        "stitch `stitch` (`reset`: back where the generator put it)."))
    round: int | None = Field(None, description="The round (or the first round of a range).")
    to: int | None = Field(None, description="The last round of a range (default: just `round`).")
    after: int | None = Field(None, description="insert: the round the new rounds come after.")
    text: str | None = Field(None, description="replace/insert: the rounds, one per line, e.g. "
                                               "'R3: (sc, inc) x6 (18)\\nR4: sc 18 (18)' (round numbers are renumbered; "
                                               "'sc around', '[18]' and '6 times' are understood). note: the note.")
    stitches: int | None = Field(None, description="count: the new stitch count.")
    add: int | None = Field(None, description="count: stitches to add (negative to take away) instead of `stitches`.")
    where: str | None = Field(None, description="count: 'spread' (default: as few changes as possible, spread "
                                                "around); a direction, e.g. '-y' or '-y down', to put all the change on "
                                                "the side of each round that faces that way (a muzzle, a belly, a bump: "
                                                "the side stays put although each round starts somewhere else); a "
                                                "stitch range of the round below, e.g. '10-17'; 'model' (re-plan the "
                                                "round where the model grows or shrinks) or 'even' (re-plan evenly).")
    level: Literal["none", "light", "regular", "firm", "default"] | None = Field(
        None, description="stuffing: none (e.g. a flat ear), light, regular, firm, or default (as generated).")
    label: str | None = Field(None, description="mark/unmark: what is there, e.g. 'eye', 'nose', 'safety eye 9 mm'.")
    stitch: int | None = Field(None, description="mark/sew_at: the stitch of the round, counted from 1.")
    mirror: Literal["x", "y"] | None = Field(None, description="mark: also mark the mirror image across the model's "
                                                              "middle along this axis, e.g. 'x' for the other eye of a "
                                                              "model that faces -y (snapped to the nearest stitch).")
    copy_: int | None = Field(None, alias="copy", description="sew_at: which copy of a piece made more than once (1 or 2).")
    reset: bool | None = Field(None, description="sew_at: true to sew it where the generator put it.")


@server.tool(structured_output=False)
def edit_piece(
    piece: str = Field(description="The piece's letter."),
    changes: list[Change] = Field(description="The changes, applied in order."),
    why: str = Field("", description="What the changes are for, in a few words (kept in the history and "
                                     "changes.txt), e.g. 'pointier ear tip'."),
    show_picture: bool = Field(True, description="Also return a picture of the piece before and after."),
) -> list:
    """Change a piece, simulate it again and compare it with the model. All changes apply
    together or not at all: if any round would not add up, nothing changes and you are told why.
    Returns what changed, the score before and after, how the whole toy moved, the rounds that
    moved most and any warnings; undo brings back the version before."""
    s = _studio()
    ops = [c.model_dump(exclude_none=True, by_alias=True) for c in changes]
    text = _call(s.edit, piece, ops, why)
    if not show_picture:
        return [text]
    st = s._piece(piece)
    img = _call(s.picture, "piece", piece, [st.now.base + 1, st.at + 1], None, 260)
    return [text, *_png(img, "Before (top) and after: red sits outside the model, blue inside.")]


@server.tool(structured_output=False)
async def remake_piece(
    piece: str = Field(description="The piece's letter."),
    effort: Literal["quick", "normal", "thorough"] = Field("thorough", description="How hard the generator searches."),
    method: Literal["auto", "geodesic"] = Field(
        "auto", description="auto: rounds planned row by row where the shape allows (the usual). geodesic: the "
        "round search, which follows a bent or lopsided part more closely; try it when a piece's shape is off."),
    why: str = Field("", description="What it is for, in a few words."),
    wait_seconds: float = Field(40, description="How long to wait before returning (then wait_for_pattern)."),
    ctx: Context | None = None,
) -> list:
    """Let the generator make one piece again, with more effort or the other way of planning its
    rounds; the other pieces stay as they are. Marks, stuffing and where it is sewn stay. A new
    version, compared with the one before like an edit (undo goes back)."""
    s = _studio()
    letter = str(piece).strip().upper()
    _call(s._piece, letter)

    def finish(job: _Job) -> list:
        st = s._piece(letter)
        img = s.picture("piece", letter, [st.now.base + 1, st.at + 1], None, 260)
        return [job.value, *_png(img, "Before (top) and after: red sits outside the model, blue inside.")]

    job = _start(f"piece {letter}", lambda log: s.remake(letter, effort=effort, method=method, why=why, log=log),
                 finish, replaces_toy=False)
    return await _wait(job, wait_seconds, ctx)


@server.tool(structured_output=False)
def undo(piece: str = Field(description="The piece's letter.")) -> str:
    """Go back to the version the one in use was made from (the newer one is kept in the history,
    so use_version can bring it back)."""
    return _call(_studio().undo, piece)


@server.tool(structured_output=False)
def use_version(piece: str = Field(description="The piece's letter."),
                version: int = Field(description="The version, from history (1 is the generator's).")) -> str:
    """Use an earlier or later version of a piece."""
    return _call(_studio().use_version, piece, version)


@server.tool(structured_output=False)
def save(folder: str = Field(description="Absolute path of a folder to write into (made if needed)."),
         style: Style = STYLE) -> str:
    """Write the pattern as it is now: pattern.txt and pattern.pdf (every piece and how to sew them
    together, with marks and stuffing), follow-along.html (one round at a time, for a phone or
    computer), report.txt, pictures (finished toy, where each piece sits,
    each piece against the model, before and after for changed pieces), changes.txt (every change
    and what it did) and session.json (open_model(session_file=...) brings the session back)."""
    files = _call(_studio().save, folder, style)
    root = Path(folder).expanduser()
    return "Saved:\n" + "\n".join(f"  {p.relative_to(root)}" for p in files) + f"\n(in {root})"


@server.tool(structured_output=False)
def check_pattern(text: str = Field(description="A pattern, one round or row per line, e.g. "
                                                "'R1: sc 6 in magic ring (6)\\nR2: inc x6 (12)'.")) -> str:
    """Check that a written pattern adds up (any pattern, not only the open one): every round works
    into the stitches of the round before and makes the count it says; also warns when increases
    stack up in the same place round after round."""
    from .checker import check
    from .text import ParseError, parse

    try:
        pat = parse(text)
    except (ParseError, ValueError) as exc:
        raise ToolError(f"cannot read the pattern: {exc}") from None
    issues = check(pat)
    if not issues:
        return f"OK: {len(pat.rows)} rounds/rows, every stitch count adds up."
    return "\n".join(str(i) for i in issues)


# ------------------------------------------------------------------ 2D charts from a picture

def _chart_pic(rows=None, stitches=None, caption=""):
    img = _call(STATE.chart.picture, rows=rows, stitches=stitches)
    if max(img.size) > 1400:
        k = 1400 / max(img.size)
        img = img.resize((round(img.width * k), round(img.height * k)), PILImage.LANCZOS)
    return _png(img, caption)


@server.tool(structured_output=False)
async def make_chart(
    image_path: str = Field(description="Absolute path of the picture on this computer (.png, .jpg, ...). A picture "
                                        "attached in the chat is not on this computer: ask for the path where it is "
                                        "saved."),
    technique: Literal["graphgan", "c2c", "tapestry", "tapestry-round", "filet"] = Field(
        "graphgan", description="graphgan: a blanket of single crochet, one colour per stitch. c2c: corner to corner "
        "tiles. tapestry: carried strands, worked flat; tapestry-round: in the round (a bag, a hat). filet: filled "
        "blocks and open squares, one colour."),
    width_cm: float | None = Field(None, description="How wide the finished piece should be, in cm."),
    stitches_wide: int | None = Field(None, description="Instead of width_cm: how many stitches (or tiles) wide."),
    colors: int | None = Field(6, description="At most this many colours (fewer if the picture needs fewer)."),
    style: Literal["auto", "drawing", "photo"] = Field(
        "auto", description="drawing: flat colours and outlines kept crisp; photo: shading by colour averages; auto: "
        "decided from the picture."),
    smooth_edges: bool = Field(False, description="graphgan only: hdc rows with sc and dc along outlines, for smoother "
                                                  "curves."),
    min_patch: int = Field(2, description="Patches of a colour smaller than this many stitches are merged away "
                                          "(1 keeps every single stitch: more detail, more yarn changes)."),
    yarn: str | None = Field(None, description="Yarn weight: lace, fingering, sport, dk, worsted, aran, bulky... "
                                               "Empty: recommended for the size and the picture's detail."),
    hook_mm: float | None = Field(None, description="Hook size in mm. Empty: recommended for the yarn."),
    name: str | None = Field(None, description="The pattern's name. Empty: the file's name."),
    terms: Literal["US", "UK"] = Field("US", description="Crochet terms."),
) -> list:
    """Make a colour chart and pattern from a picture: a new attempt each time (the earlier ones
    are kept, so sizes, colour counts and techniques can be compared; use_chart takes one back).
    Returns the report (size, yarn and how much to buy, colours, how close the colours are, how
    the picture's lines came out) and the picture beside the chart. Then review_chart."""
    text = await anyio.to_thread.run_sync(lambda: _call(
        STATE.chart.make, image_path, technique=technique, width_cm=width_cm, cols=stitches_wide, n_colors=colors,
        style=style, smooth_edges=smooth_edges, min_patch=min_patch, yarn=yarn, hook_mm=hook_mm, name=name,
        terms=terms))
    return [text, *_chart_pic(caption="The picture (left) and the chart in yarn colours (right), with row numbers "
                                      "from the bottom and stitch numbers from the right every 10.")]


@server.tool(structured_output=False)
def review_chart() -> str:
    """What is most worth a closer look in the chart in use, measured and ranked: details of the
    picture the chart lost (eyes, highlights: where and in what colour), colour running across
    the picture's lines, the parts furthest from the picture's colours, single stitches of a
    colour (fiddly yarn changes), very big charts. Each item says where (rows from the bottom,
    stitches from the right) and what may help."""
    return _call(STATE.chart.review)


@server.tool(structured_output=False)
def look_chart(
    rows: list[int] | None = Field(None, description="[first, last] rows to look at closely (from the bottom), e.g. "
                                                     "[20, 40]. Empty with stitches empty: the whole chart."),
    stitches: list[int] | None = Field(None, description="[first, last] stitches (from the right), e.g. [25, 50]."),
) -> list:
    """The chart in use beside the picture: the whole chart, or a part up close with every stitch
    lettered (the letters recolor_chart uses) and the same part of the picture."""
    if rows is not None and len(rows) != 2 or stitches is not None and len(stitches) != 2:
        raise ToolError("rows and stitches are [first, last]")
    cap = ("Up close: the picture (left) and the chart, each stitch lettered with its yarn."
           if rows or stitches else "The picture (left) and the chart in yarn colours (right).")
    return _chart_pic(rows, stitches, cap)


class Recolor(BaseModel):
    """One recolouring. Give `yarn`, and one of cells, rows/stitches, fill or replace."""
    yarn: str = Field(description="The yarn to use: a letter of the chart's key (e.g. 'C'), or a new colour as "
                                  "'#rrggbb' (added as a yarn).")
    cells: list[list[int]] | None = Field(None, description="Stitches as [row, stitch] pairs, e.g. [[30, 41], [30, 42]].")
    rows: list[int] | None = Field(None, description="With stitches: a rectangle, [first, last] rows.")
    stitches: list[int] | None = Field(None, description="With rows: [first, last] stitches.")
    fill: list[int] | None = Field(None, description="[row, stitch]: the whole patch of one colour that stitch is in.")
    replace: str | None = Field(None, description="A letter: that yarn everywhere becomes `yarn`.")


@server.tool(structured_output=False)
def recolor_chart(
    changes: list[Recolor] = Field(description="The recolourings, applied in order (one step to undo)."),
    show_rows: list[int] | None = Field(None, description="[first, last] rows to show up close afterwards "
                                                          "(default: around the changes)."),
    show_stitches: list[int] | None = Field(None, description="[first, last] stitches to show up close afterwards."),
) -> list:
    """Recolour stitches of the chart in use by hand (an eye a stitch wider, a lost highlight, a
    stray stitch): the pattern is written again from it. Rows from the bottom, stitches from the
    right, as numbered on the chart. Returns what changed and a close look."""
    ops = [c.model_dump(exclude_none=True) for c in changes]
    text = _call(STATE.chart.recolor, ops)
    if show_rows is None and show_stitches is None:
        pts = []
        for c in changes:
            pts += [tuple(x) for x in (c.cells or [])]
            if c.fill:
                pts.append(tuple(c.fill))
            if c.rows and c.stitches:
                pts += [(c.rows[0], c.stitches[0]), (c.rows[1], c.stitches[1])]
        if pts:
            r = [p[0] for p in pts]
            k = [p[1] for p in pts]
            show_rows, show_stitches = [min(r) - 6, max(r) + 6], [min(k) - 8, max(k) + 8]
    if show_rows is None:
        return [text]
    p = STATE.chart.now.painter
    show_rows = [max(1, show_rows[0]), min(p.rows, show_rows[1])]
    show_stitches = [max(1, (show_stitches or [1, p.cols])[0]), min(p.cols, (show_stitches or [1, p.cols])[1])]
    return [text, *_chart_pic(show_rows, show_stitches, "After the change, up close.")]


@server.tool(structured_output=False)
def undo_chart() -> str:
    """Undo the last recolor_chart call on the chart in use."""
    return _call(STATE.chart.undo)


@server.tool(structured_output=False)
def use_chart(attempt: int = Field(description="The attempt's number, from make_chart's list.")) -> str:
    """Take back an earlier attempt (with its own hand recolouring)."""
    return _call(STATE.chart.use, attempt)


@server.tool(structured_output=False)
def save_chart(folder: str = Field(description="Absolute path of a folder to write into (made if needed)."),
               style: Style = STYLE) -> str:
    """Write the chart in use: pattern.txt (row by row), pattern.pdf, follow-along.html (one row at a
    time, for a phone or computer), report.txt (yarn to buy, colours), chart.png and chart.svg."""
    return _call(STATE.chart.save, folder, style)


# ------------------------------------------------------------------ prompts: the whole job in one request

@server.prompt()
def amigurumi_from_model(model_path: str, length_cm: str = "20", wishes: str = "") -> str:
    """Make a good amigurumi pattern from a 3D model, iterating until it is right."""
    return f"""Make a good amigurumi crochet pattern from the 3D model at {model_path}, about {length_cm} cm long.
{('What I want: ' + wishes) if wishes else ''}

Work through this yourself, without asking me unless something is truly unclear:
1. prepare_model, then look at its picture. Is every part (head, ears, legs, tail...) its own piece where
   a crocheter would make it separately, and did smoothing take away something that matters (red in the
   middle row)? If not, prepare again with other settings (prepare='none' keeps tips; a bigger length or
   stitch_size='small' keeps more detail). Say what you chose and why.
2. make_pattern (wait_for_pattern until it is done).
3. Loop, at least three rounds of improvement: review; look(what='toy') and look(what='model'); pick the
   most important problem; show_rounds and look(what='piece') for that piece; fix it with edit_piece (or
   remake_piece with method='geodesic' or effort='thorough' if its shape is badly off); look again and
   keep the change only if it is better (otherwise undo). Typical fixes: pointed ear tips, a muzzle or
   belly on one side (count with where), parts too thin or too wide, a flat ear left unstuffed, a part
   sewn in the wrong place (sew_at).
4. Mark the eyes (and nose) on the face: mark one with mirror='x', check with look(straight=true).
5. show_pattern and read it as a crocheter would: is every round clear and does it add up?
6. save to a folder next to the model (e.g. the model's folder + '/pattern') and tell me what you changed
   and why, what is left that you could not fix, and where the files are.
"""


@server.prompt()
def chart_from_picture(image_path: str, width_cm: str = "", technique: str = "graphgan", wishes: str = "") -> str:
    """Make a good 2D crochet chart (graphgan, C2C, tapestry, filet) from a picture, iterating until it is right."""
    size = f"about {width_cm} cm wide" if width_cm else "a size that suits it (say which and why)"
    return f"""Make a good {technique} crochet chart from the picture at {image_path}, {size}.
{('What I want: ' + wishes) if wishes else ''}

Work through this yourself, without asking me unless something is truly unclear:
1. make_chart, and look at the picture beside the chart: does it read as the picture at a glance?
2. Try at least two other attempts (a different width, colour count, style or min_patch) and compare them
   with the report and the pictures; use_chart the best one. Bigger charts keep detail but take longer
   to make; fewer colours are easier.
3. review_chart, then look_chart up close at what it lists and at the parts that matter most (faces, eyes,
   text, outlines). Fix what the generator got wrong with recolor_chart: a lost highlight or nose, an eye a
   stitch too small, a broken outline, stray single stitches. Look again after each change.
4. save_chart to a folder next to the picture and tell me which attempt you chose and why, what you
   recoloured, how much yarn to buy, and where the files are.
"""


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()
