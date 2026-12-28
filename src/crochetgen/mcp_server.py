"""An MCP server, so an LLM (Claude Desktop, Claude Code or any MCP client) can make an amigurumi
pattern from a 3D model with the generator and then refine it by hand.

The generator does the heavy lifting: it splits the model into pieces, plans every round and
fits the stitch counts by simulating the crocheted fabric. What it cannot do is judgement: an
ear that should stay pointed although the smoothed model is round, a snout that needs a few
extra stitches on one side, where the eyes go, whether a part is stuffed at all. The LLM looks
at pictures of the model and the simulated toy, changes rounds, and every change is simulated
and scored again, so it can see what it did and undo it.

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
from .studio import EditError, Studio

INSTRUCTIONS = """\
Crochet pattern generator: amigurumi patterns from 3D models, refined by you.

How it works: open_model runs the generator, which rebuilds the model for crochet (smoothing
details smaller than a stitch), splits it into pieces (body, head, legs, ears...), plans every
round of single crochet and simulates the stuffed fabric until each piece matches its part of
the model. That takes about a minute or two: open_model returns while it works, then call
wait_for_pattern until it is done.

Your job is the judgement the generator cannot make. Look first: look(what="model") shows the
model file as it was and as rebuilt for crochet (smoothing can round off a pointed ear or a
snout); look(what="toy") shows the finished toy against the model. Then, for a piece worth
improving, read show_rounds (every round's stitch count, how wide the model and the simulated
piece are there, how far each round sits out (+) or in (-) in mm, and which way its stitches face)
and look(what="piece", piece=...) (red: the simulated piece sits outside the model, blue:
inside; round numbers; every 5th round darker). Change it with edit_piece, look again, keep it
or undo it. save writes the pattern, the PDF, pictures and a session file.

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
    """The generator, working on a background thread."""
    what: str
    thread: threading.Thread | None = None
    watch: object = None
    started: float = field(default_factory=time.monotonic)
    log: list = field(default_factory=list)
    studio: Studio | None = None
    resumed: str = ""
    error: str = ""

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()


class _State:
    def __init__(self):
        self.lock = threading.Lock()
        self.studio: Studio | None = None
        self.job: _Job | None = None


STATE = _State()


def _studio() -> Studio:
    s = STATE.studio
    if s is None:
        job = STATE.job
        if job is not None and job.running:
            raise ToolError("the generator is still working: call wait_for_pattern")
        raise ToolError("no model is open: call open_model first")
    return s


def _run(job: _Job, kw: dict, session: dict | None) -> None:
    def log(msg):
        job.log.append(str(msg).strip())
        del job.log[:-20]

    try:
        with job.watch:
            studio = Studio.open(log=log, **kw)
        if job.watch.was_stopped:
            studio.notes.insert(0, "the generator was stopped early: it kept the closest shapes it had found")
        if session is not None:
            job.resumed = studio.resume(session)
        job.studio = studio
        STATE.studio = studio
    except Exception as exc:  # reported on the next wait_for_pattern
        job.error = f"{type(exc).__name__}: {exc}" if not isinstance(exc, (ValueError, FileNotFoundError)) else str(exc)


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


async def _wait(job: _Job, seconds: float, ctx: Context | None) -> str:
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
        return _progress(job)
    if job.error:
        return f"The generator stopped with an error: {job.error}"
    studio = job.studio
    out = await anyio.to_thread.run_sync(studio.overview)
    took = time.monotonic() - job.started
    head = f"Done in {took:.0f} s.\n\n"
    if job.resumed:
        head += f"Restored from the saved session:\n{job.resumed}\n\n"
    return (head + out + "\n\nNext: look(what='model') and look(what='toy'), then show_rounds for a piece you want "
            "to improve.")


def _png(img, caption: str) -> list:
    buf = io.BytesIO()
    img.convert("RGB").quantize(256, method=PILImage.Quantize.MEDIANCUT).save(buf, format="PNG")  # half the bytes
    return [caption, Image(data=buf.getvalue(), format="png")]


def _call(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except (EditError, ValueError, FileNotFoundError, KeyError) as exc:
        raise ToolError(str(exc)) from None


# ------------------------------------------------------------------ making the pattern

@server.tool(structured_output=False)
async def open_model(
    model_path: str = Field(description="Absolute path of the 3D model file on this computer (.stl, .obj, .glb, "
                                        ".gltf, .ply, .off)."),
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
    """Make the pattern for a 3D model with the generator and open it for refining. Takes from
    about a minute to several: returns the overview when done, otherwise how far it got (call
    wait_for_pattern). Opening a model replaces the one that was open."""
    with STATE.lock:
        job = STATE.job
        if job is not None and job.running:
            raise ToolError(f"the generator is already working on {job.what}: call wait_for_pattern or stop_generating")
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
        # (the watch is there before the work starts, so a stop that comes right away is not lost)
        job = _Job(what=path.name, watch=live.Watch())
        STATE.studio = None  # the toy that was open is replaced, not edited while the new one is made
        job.thread = threading.Thread(target=_run, args=(job, dict(path=path, **kw), session), name="crochetgen-job",
                                      daemon=True)
        STATE.job = job
        job.thread.start()
    return [await _wait(job, wait_seconds, ctx)]


@server.tool(structured_output=False)
async def wait_for_pattern(seconds: float = Field(45, description="How long to wait at most, in seconds."),
                           ctx: Context | None = None) -> list:
    """Wait for the generator started by open_model: the overview when it is done, otherwise how
    far it got."""
    job = STATE.job
    if job is None:
        raise ToolError("nothing is being made: call open_model")
    return [await _wait(job, seconds, ctx)]


@server.tool(structured_output=False)
async def stop_generating(ctx: Context | None = None) -> list:
    """Stop the generator early: it finishes the simulations already running and keeps the
    closest shapes it found, so the pattern is usable but fits the model less well."""
    job = STATE.job
    if job is None or not job.running:
        raise ToolError("the generator is not working")
    if job.watch is not None:
        job.watch.stop()
    return [await _wait(job, 60, ctx)]


# ------------------------------------------------------------------ reading

@server.tool(structured_output=False)
def overview() -> str:
    """The open toy: its size, the stitch size, every piece (rounds, stitches, how close it is to
    the model, which version is in use) and how close the finished toy is to the model."""
    return _call(_studio().overview)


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
def save(folder: str = Field(description="Absolute path of a folder to write into (made if needed).")) -> str:
    """Write the pattern as it is now: pattern.txt and pattern.pdf (every piece and how to sew them
    together, with marks and stuffing), report.txt, pictures (finished toy, where each piece sits,
    each piece against the model, before and after for changed pieces), changes.txt (every change
    and what it did) and session.json (open_model(session_file=...) brings the session back)."""
    files = _call(_studio().save, folder)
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


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()
