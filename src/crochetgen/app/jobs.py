"""The work behind the app's Make button, as plain functions (no Qt), so it can be tested and
run on a background thread.

Each job writes its files into a fresh folder and returns what the window shows: the pattern
text, the report, and the pictures to preview (most useful first).
"""

from __future__ import annotations

import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

# friendly names shown in the app -> the library's names
TECHNIQUES = {
    "Graphgan (blanket, one square per stitch)": "graphgan",
    "Corner to corner (C2C blanket)": "c2c",
    "Tapestry, flat (bags, pictures)": "tapestry",
    "Tapestry in the round (hats, baskets)": "tapestry-round",
    "Filet (lace picture, one colour)": "filet",
}
STYLES = {"See for itself (recommended)": "auto", "Drawing, cartoon or logo": "drawing",
          "Photo or painting": "photo"}
EFFORTS = {"Quick (about a minute)": "quick", "Normal (a minute or two)": "normal",
           "Thorough (a few minutes)": "thorough"}
STITCH_SIZES = {"Medium (recommended)": "medium", "Small: closer to the model, more work": "small",
                "Big: quick to make, less detail": "big"}
PREPARE = {"Smooth away tiny details (recommended)": "some", "Keep every detail": "none",
           "Smooth strongly (main shapes only)": "strong", "Off: use the model exactly as it is": "off"}
SHAPES = {"Ball": "sphere", "Egg": "egg", "Oval (ellipsoid)": "ellipsoid", "Cone": "cone", "Cylinder": "cylinder"}
MODEL_FILES = "3D models (*.stl *.obj *.ply *.glb *.gltf *.off)"
PICTURE_FILES = "Pictures (*.png *.jpg *.jpeg *.bmp *.gif *.webp)"
RECOMMEND = "Recommend for me"
# yarn thickness as a crocheter names it -> the library's key (None = recommend)
YARN_WEIGHTS = {RECOMMEND: None, "Lace / crochet thread (0)": "lace", "Fingering / sock / 4 ply (1)": "fingering",
                "Sport / 5 ply (2)": "sport", "DK / 8 ply (3)": "dk", "Worsted / 10 ply (4)": "worsted",
                "Aran (4)": "aran", "Chunky / bulky (5)": "bulky", "Super bulky (6)": "super-bulky",
                "Jumbo (7)": "jumbo"}
FIBRES = {RECOMMEND: None, "Acrylic": "acrylic", "Cotton": "cotton", "Wool": "wool",
          "Blend (cotton or wool mix)": "blend", "Alpaca or mohair (fluffy)": "fluffy"}
STRANDS = {RECOMMEND: None, "1 strand": 1, "2 strands held together": 2, "3 strands held together": 3}


def hooks() -> dict[str, float | None]:
    from ..yarn import HOOKS_MM

    return {RECOMMEND: None, **{f"{h:g} mm": h for h in HOOKS_MM}}


@dataclass
class Settings2D:
    picture: str
    technique: str = "graphgan"
    width_cm: float = 60.0
    colors: int = 6
    yarns_file: str | None = None
    gauge: tuple[float, float] | None = None  # stitches, rows per 10 cm; None = the technique's default
    terms: str = "US"
    hand: str = "right"
    style: str = "auto"  # or "drawing", "photo": see style2d
    smooth_edges: bool = False  # graphgan only: hdc rows with dc and sc along outlines
    yarn: object = None  # yarn.YarnSetup: yarn, hook and amounts; None = the old gauge defaults
    my_colors: list[tuple[str, str]] | None = None  # (name, #rrggbb) of the crocheter's yarns


@dataclass
class Settings3D:
    model: str | None = None  # a file, or None for a built-in shape
    shape: str = "sphere"
    height_cm: float = 10.0
    width_cm: float | None = None  # built-in shapes only
    gauge: tuple[float, float] | None = None
    effort: str = "normal"
    colors: int | None = None  # None = from the model, 0 = ignore its colours
    yarns_file: str | None = None
    terms: str = "US"
    hand: str = "right"
    yarn: object = None  # yarn.YarnSetup
    my_colors: list[tuple[str, str]] | None = None
    prepare: str = "off"  # model files: rebuild for crochet first ("none", "some", "strong") or "off"
    stitch_size: str = "medium"  # how fine the recommended stitches are: make3d.STITCH_SIZES
    short_rows: bool = False
    stuffing: str | None = None  # None selects the classic simulator


@dataclass
class Outcome:
    folder: Path
    pattern_text: str
    report: str
    pictures: list[Path] = field(default_factory=list)
    pdf: Path | None = None
    warnings: list[str] = field(default_factory=list)
    stopped_early: bool = False  # the person pressed Stop: the closest pattern found until then
    finished: object = None  # finish3d.Finished: the toy with all its pieces sewn on, to turn around
    result: object = None  # make2d.Result2D: the chart, to recolour by hand (repaint_2d)
    guide: object = None  # guide.Guide: the instructions in every style
    style: str = "book"  # the style pattern.pdf is in

    @property
    def alerts(self) -> list[str]:
        """Warnings to show in a message, not only in the report: a large part of the
        model was missing and had to be guessed."""
        from ..repair3d import GUESS_ALERT

        return [w for w in self.warnings if GUESS_ALERT in w]


def print_style(out: Outcome, style: str) -> None:
    """Write the printable pattern again in this style, unless it already is."""
    from ..guide_pages import write_guide_pdf

    if out.guide is None or out.style == style:
        return
    path = out.folder / "pattern.pdf"
    write_guide_pdf(path, out.guide, style)
    out.pdf, out.style = path, style


def _yarns(path: str | None, my_colors=None):
    from ..chart2d import Yarn
    from ..color import parse_hex

    if my_colors:
        return [Yarn(name or hx, parse_hex(hx)) for name, hx in my_colors]
    if not path:
        return None

    yarns = Yarn.parse_list(Path(path).read_text(encoding="utf-8"))
    if not yarns:
        raise ValueError("the yarn list has no colours in it: write one yarn per line, like 'Cream #f5ecd7'")
    return yarns


def _gauge(g, default=None):
    from ..chart2d import Gauge

    return Gauge(*g) if g else default


def _collect(folder: Path, text: str, report: str, warnings=()) -> Outcome:
    order = ["finished.png", "assembly.png", "colors.png", "compare.png", "preview.png", "chart.png", "profile.png"]
    pics = [folder / n for n in order if (folder / n).exists()]
    pdir = folder / "pieces"
    if pdir.is_dir():
        pics += sorted(pdir.glob("*_colors.png")) + sorted(pdir.glob("*_compare.png"))
    pdf = folder / "pattern.pdf"
    return Outcome(folder, text, report, pics, pdf if pdf.exists() else None, list(warnings))


def run_2d(s: Settings2D, folder: Path | None = None, log=None, *, on_progress=None) -> Outcome:
    from ..make2d import make_2d
    from ..patterns2d import Hand
    from ..stitches import Terms

    folder = Path(folder or tempfile.mkdtemp(prefix="crochet-"))
    say = log or (lambda *_: None)
    say("Reading the picture and choosing colours")
    res = make_2d(s.picture, s.technique, gauge=_gauge(s.gauge), width_cm=s.width_cm, n_colors=s.colors,
                  yarns=_yarns(s.yarns_file, s.my_colors), hand=Hand(s.hand), terms=Terms(s.terms),
                  style=s.style, smooth_edges=s.smooth_edges and s.technique == "graphgan",
                  name=Path(s.picture).stem, yarn_setup=s.yarn, out_dir=folder, on_progress=on_progress)
    say("Done")
    out = _collect(folder, res.pattern_text, res.report, res.problems)
    out.result, out.guide = res, res.guide
    return out


def repaint_2d(out: Outcome, painter, files: bool = True) -> Outcome:
    """The pattern and report again for the chart as recoloured by hand (``recolor2d.Painter``),
    and with ``files`` the chart pictures and the PDF too, in the same folder (a second or two
    for a big chart; the text alone takes a moment). Returns the outcome to show."""
    from ..make2d import write_2d

    res = out.result
    if res is None or getattr(res, "job", None) is None:
        raise ValueError("only a flat pattern made in this window can be recoloured")
    new = write_2d(painter.chart(), res.job, out.folder if files else None, painted=painter.changed(),
                   pages=out.style)
    if files:
        fresh = _collect(out.folder, new.pattern_text, new.report, new.problems)
    else:
        fresh = Outcome(out.folder, new.pattern_text, new.report, list(out.pictures), out.pdf, list(new.problems))
    fresh.result, fresh.guide, fresh.style = new, new.guide, out.style
    return fresh


STOPPED_NOTE = ("Stopped early when you asked: this is the closest pattern found up to then. "
                "Let it run to the end for a closer match.")


def _gauge_3d(s: Settings3D):
    from ..make3d import DEFAULT_AMI_GAUGE, gauge_for

    return gauge_for(s.yarn, _gauge(s.gauge, None if s.yarn is not None else DEFAULT_AMI_GAUGE),
                     stitch_size=s.stitch_size, mesh=s.model, height_cm=s.height_cm)


def prepare_3d(s: Settings3D, log=None):
    """The model rebuilt for crochet and cut into pieces (``prepare3d.Prepared``), for the person
    to look at before the pattern is made. Takes seconds."""
    from ..prepare3d import find_pieces, prepare

    say = log or (lambda *_: None)
    gauge, advice = _gauge_3d(s)
    say("Reading the model and rebuilding it for crochet")
    P = prepare(s.model, gauge, height_cm=s.height_cm, smooth=s.prepare if s.prepare != "off" else "none",
                log=lambda m: say(_friendly(m)))
    find_pieces(P, gauge, log=lambda m: say(_friendly(m)))
    P.advice = advice
    say("Done: check the pieces")
    return P


def run_3d(s: Settings3D, folder: Path | None = None, log=None, jobs: int | None = None,
           watch=None, prepared=None) -> Outcome:
    """``watch``: a ``live.Watch`` to follow the search (closest shape so far, Stop).
    ``prepared``: the model as ``prepare_3d`` made it (and the person approved)."""
    from contextlib import nullcontext

    with watch if watch is not None else nullcontext():
        out = _run_3d(s, folder, log, jobs, prepared)
    if watch is not None and watch.was_stopped:
        out.stopped_early = True
        out.report = STOPPED_NOTE + "\n\n" + out.report
        if (out.folder / "report.txt").exists():
            (out.folder / "report.txt").write_text(out.report, encoding="utf-8")
    return out


def _run_3d(s: Settings3D, folder: Path | None, log, jobs: int | None, prepared=None) -> Outcome:
    from ..fabric3d import FIRMNESS, YarnModel
    from ..make3d import DEFAULT_AMI_GAUGE, make_3d
    from ..stitches import Terms

    folder = Path(folder or tempfile.mkdtemp(prefix="crochet-"))
    say = log or (lambda *_: None)
    say("Reading the model and closing any holes in it" if s.model else "Reading the model")
    gauge = _gauge(s.gauge, None if s.yarn is not None else DEFAULT_AMI_GAUGE)
    kw = dict(gauge=gauge, yarn_setup=s.yarn, terms=Terms(s.terms), hand=s.hand, effort=s.effort,
              log=lambda m: say(_friendly(m)), jobs=jobs, out_dir=folder, stitch_size=s.stitch_size)
    if s.stuffing:
        kw.update(material=YarnModel(), target_strain=FIRMNESS[s.stuffing])
    if s.model:
        prep = prepared if prepared is not None else (None if s.prepare == "off" else s.prepare)
        res = make_3d(mesh=s.model, height_cm=s.height_cm, colors=s.colors, yarns=_yarns(s.yarns_file, s.my_colors),
                      name=Path(s.model).stem, prepare=prep, short_rows=s.short_rows, **kw)
    else:
        res = make_3d(shape=s.shape, height_cm=s.height_cm, width_cm=s.width_cm,
                      name=next((k for k, v in SHAPES.items() if v == s.shape), s.shape), **kw)
    say("Done")
    out = _collect(folder, res.pattern_text, res.report, res.warnings)
    out.finished, out.guide = getattr(res, "finished", None), res.guide
    return out


def _friendly(msg: str) -> str:
    """Progress lines from the library, shortened for a status bar."""
    m = msg.strip()
    if done := re.match(r"\d+ rounds, score .*\((\d+) simulations\)", m):
        return f"Kept the closest of {done[1]} shapes"
    if m.startswith("trying") and "start point" in m:
        return "Trying where to start the magic ring"
    if m.startswith("writing it row by row"):
        return "Writing the pattern row by row"
    if m.startswith("it bends"):
        return "Trying short rows where the part bends"
    if m.startswith("trying") and "combination" in m:
        return "Trying round spacings and stitch counts"
    if m.startswith("optimizing"):
        return "Fine-tuning the stitch counts (this is the slow part)"
    if m.startswith("piece "):
        return "Making " + m.split(":")[0]
    if m.startswith("checking a second way"):
        return "Checking another way of planning the rounds"
    if m.startswith("rebuilding the model"):
        return "Rebuilding the model for crochet: joining loose parts, smoothing tiny details"
    if m.startswith("finding the parts"):
        return "Finding the parts to make separately (legs, tail, ears, head)"
    if m.startswith("putting the finished"):
        return "Putting the finished pieces together"
    if m.startswith("cut off"):
        return "Splitting the model into pieces"
    return m[:1].upper() + m[1:]
