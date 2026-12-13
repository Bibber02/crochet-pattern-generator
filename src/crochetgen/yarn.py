"""Yarn, hook and how much yarn to buy, in a crocheter's own terms.

A crocheter thinks in yarn thickness (DK, worsted...), fibre, hook size in mm and balls of
yarn, not in stitches per 10 cm. This module turns those into the gauge the pattern
generator needs, and back into advice:

- **Hook**: given, or recommended for the yarn and the kind of fabric the piece needs
  (tight for amigurumi so the stuffing doesn't show, softer for a blanket).
- **Gaps**: how big the hook is compared with the yarn decides whether the fabric has
  holes. Cotton doesn't stretch or fluff up, so gaps show sooner; wool and fluffy yarns
  fill them a little.
- **Yarn**: given, or recommended from how much detail the piece needs (see ``make2d`` and
  ``make3d``), with strands held together when one strand of the crocheter's yarn is too thin.
- **Amounts**: metres, grams and balls per colour.

The numbers are estimates from a simple model of a stitch, calibrated on measured swatches
(single crochet in chunky yarn on a 6 mm hook: 20 x 20 stitches were 16 x 14.6 cm and used
19 g; double crochet used twice the yarn per stitch). They are good starting points; a
measured swatch (``swatch``) replaces the estimated stitch size.

The stitch model, for yarn ``d`` mm thick on a hook ``h`` mm:

- single crochet is ``0.552 h + 1.25 d`` mm wide and 0.9 times that tall
- it uses ``0.318 x (width + height)`` cm of yarn (both in mm)
- strands held together act as one yarn ``sqrt(strands)`` times as thick
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .chart2d import Gauge

# Hook sizes on sale (mm). Steel hooks below 2 mm are for thread.
HOOKS_MM = (1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 8.0,
            9.0, 10.0, 12.0, 15.0, 20.0, 25.0)


@dataclass(frozen=True)
class YarnWeight:
    """A yarn thickness, by its usual names (Craft Yarn Council number in brackets)."""

    key: str
    name: str
    cyc: int  # Craft Yarn Council category 0-7, printed on many labels
    thickness_mm: float  # diameter of one strand
    m_per_100g: float  # typical, for wool or acrylic
    also: str  # other names, e.g. UK/Australian ply

    @property
    def label(self) -> str:
        return f"{self.name} ({self.cyc})"


WEIGHTS = (
    YarnWeight("lace", "Lace / crochet thread", 0, 0.9, 800, "crochet thread size 10, 2 ply"),
    YarnWeight("fingering", "Fingering / sock", 1, 1.6, 400, "4 ply, baby"),
    YarnWeight("sport", "Sport", 2, 1.85, 300, "5 ply, baby"),
    YarnWeight("dk", "DK / light worsted", 3, 2.25, 230, "8 ply"),
    YarnWeight("worsted", "Worsted", 4, 2.8, 190, "10 ply, afghan"),
    YarnWeight("aran", "Aran", 4, 3.15, 165, "10-12 ply"),
    YarnWeight("bulky", "Chunky / bulky", 5, 3.65, 120, "12 ply, craft"),
    YarnWeight("super-bulky", "Super bulky", 6, 5.1, 70, "14 ply, roving"),
    YarnWeight("jumbo", "Jumbo", 7, 8.5, 30, "roving"),
)
WEIGHT = {w.key: w for w in WEIGHTS}


@dataclass(frozen=True)
class Fibre:
    key: str
    name: str
    length_factor: float  # metres per gram compared with wool of the same thickness
    gap_factor: float  # how much bigger a hook can be before gaps show, compared with acrylic
    note: str


FIBRES = (
    Fibre("acrylic", "Acrylic", 1.05, 1.0,
          "soft, cheap and machine washable; a good all-rounder for toys and blankets"),
    Fibre("cotton", "Cotton", 0.85, 0.93,
          "crisp, even stitches with no fuzz, so shapes and colour changes stay sharp; it doesn't "
          "stretch, so gaps show sooner"),
    Fibre("wool", "Wool", 1.0, 1.05, "warm and springy and fills small gaps; it can felt in a hot wash"),
    Fibre("blend", "Blend (cotton or wool mix)", 0.95, 1.0, "behaves between its fibres"),
    Fibre("fluffy", "Alpaca or mohair (fluffy)", 1.15, 1.12,
          "the fluffy halo hides gaps, but also blurs stitches and colour edges"),
)
FIBRE = {f.key: f for f in FIBRES}


@dataclass(frozen=True)
class Purpose:
    """What the fabric needs for a kind of piece: hook size as a multiple of the yarn's thickness."""

    ratio: float  # recommended hook / yarn thickness
    max_ok: float  # above this (for acrylic), gaps show
    fabric: str  # what the recommended hook gives, in words
    gaps: str  # what gaps would do, in words
    fibres: tuple[str, ...]  # recommended fibres, best first
    why_fibre: str


PURPOSES = {
    "amigurumi": Purpose(1.3, 1.5, "tight fabric, so the stuffing doesn't show through",
                         "the stuffing will show through the gaps", ("cotton", "acrylic"),
                         "cotton keeps the shape crisp; acrylic is softer and cheaper. Avoid fluffy yarn: "
                         "it hides the shaping"),
    "tapestry": Purpose(1.65, 2.0, "firm fabric that hides the carried yarns",
                        "the carried colours will show between the stitches", ("cotton", "wool"),
                        "cotton shows the colour changes crisply; wool is warmer"),
    "graphgan": Purpose(1.85, 2.4, "soft fabric for a blanket, without holes",
                        "the blanket will have small holes and the picture looks less sharp",
                        ("acrylic", "blend"),
                        "acrylic or a blend is light, soft and washable; a cotton blanket gets heavy"),
    "c2c": Purpose(2.0, 2.5, "soft, drapey tiles", "the gaps between the tiles get large",
                   ("acrylic", "blend"),
                   "acrylic or a blend is light, soft and washable; a cotton blanket gets heavy"),
    "filet": Purpose(2.0, 3.0, "even open squares", "the open squares lose their shape", ("cotton",),
                     "mercerised cotton thread keeps the squares crisp"),
}
PURPOSES["tapestry-round"] = PURPOSES["tapestry"]

TOO_TIGHT = 1.05  # hook under this many times the yarn: very hard to work, stiff fabric
SC_ROW_RATIO = 0.9  # a single crochet is a bit wider than tall
C2C_TILE = 2.6  # a C2C tile is about this many sc widths square
FILET_W, FILET_H = 2.25, 2.1  # a filet square in sc widths
YARN_PER_SC = 0.318  # cm of yarn per mm of (width + height) of a single crochet
# yarn per chart unit, in single crochets of the same size
YARN_UNITS = {"sc": 1.0, "c2c": 7.5, "filet-block": 6.0, "filet-space": 2.8}


def sc_width_mm(hook_mm: float, thickness_mm: float) -> float:
    return 0.552 * hook_mm + 1.25 * thickness_mm


def nearest_hook(mm: float) -> float:
    return min(HOOKS_MM, key=lambda h: abs(math.log(h / mm)))


def technique_gauge(technique: str, sc_w_mm: float, sc_h_mm: float | None = None) -> Gauge:
    """The gauge the chart uses (stitches, tiles or squares per 10 cm) for a single crochet this size."""
    sc_h_mm = sc_h_mm or sc_w_mm * SC_ROW_RATIO
    if technique == "c2c":
        t = C2C_TILE * sc_w_mm
        return Gauge(100 / t, 100 / t)
    if technique == "filet":
        return Gauge(100 / (FILET_W * sc_w_mm), 100 / (FILET_H * sc_w_mm))
    return Gauge(100 / sc_w_mm, 100 / sc_h_mm)


def sc_size_from_gauge(technique: str, gauge: Gauge) -> tuple[float, float]:
    """Single crochet width and height (mm) behind a technique's gauge (from a swatch)."""
    if technique == "c2c":
        w = 100 / gauge.stitches_per_10cm / C2C_TILE
        return w, w * SC_ROW_RATIO
    if technique == "filet":
        w = 100 / gauge.stitches_per_10cm / FILET_W
        return w, w * SC_ROW_RATIO
    return 100 / gauge.stitches_per_10cm, 100 / gauge.rows_per_10cm


def weight_from_label(ball_g: float, ball_m: float, fibre: str = "acrylic") -> YarnWeight:
    """The yarn thickness that matches a ball's label (e.g. 50 g, 125 m)."""
    per100 = ball_m / ball_g * 100 / FIBRE[fibre].length_factor
    return min(WEIGHTS, key=lambda w: abs(math.log(w.m_per_100g / per100)))


@dataclass
class YarnSetup:
    """What the crocheter chooses. ``None`` means: recommend it for me."""

    weight: str | None = None  # a key of WEIGHT
    fibre: str | None = None  # None = recommend
    strands: int | None = None  # strands held together
    hook_mm: float | None = None
    ball_g: float = 100.0  # one ball or skein, from the label
    ball_m: float | None = None  # its length from the label, if known
    swatch: Gauge | None = None  # measured: replaces the estimated stitch size
    spare_pct: float = 10.0

    def __post_init__(self):
        if self.weight is not None and self.weight not in WEIGHT:
            raise ValueError(f"unknown yarn weight {self.weight!r}: use one of {', '.join(WEIGHT)}")
        if self.fibre is not None and self.fibre not in FIBRE:
            raise ValueError(f"unknown fibre {self.fibre!r}: use one of {', '.join(FIBRE)}")
        if self.strands is not None and not 1 <= self.strands <= 4:
            raise ValueError("hold 1 to 4 strands together")
        if self.hook_mm is not None and not 0.5 <= self.hook_mm <= 30:
            raise ValueError("the hook size is in mm, between 0.5 and 30")
        if self.ball_g <= 0 or (self.ball_m is not None and self.ball_m <= 0):
            raise ValueError("the ball's weight and length must be more than 0")


@dataclass
class YarnAmount:
    metres: float
    grams: float
    balls: int


@dataclass
class YarnPlan:
    """The yarn, strands and hook to use, the stitch size they give, and the advice behind them."""

    technique: str
    weight: YarnWeight
    fibre: Fibre
    strands: int
    hook_mm: float
    sc_w_mm: float  # single crochet width and height
    sc_h_mm: float
    measured: bool  # stitch size from a swatch
    recommended: set[str]  # which of weight, strands, hook were chosen for the crocheter
    ball_g: float
    m_per_g: float  # one strand
    spare_pct: float
    notes: list[str] = field(default_factory=list)  # why, and any warnings (gaps)
    gap_warning: str | None = None
    swatch: Gauge | None = None

    @property
    def thickness_mm(self) -> float:
        return self.weight.thickness_mm * math.sqrt(self.strands)

    @property
    def ratio(self) -> float:
        return self.hook_mm / self.thickness_mm

    @property
    def gauge(self) -> Gauge:
        """The technique's gauge (what the chart and the 3D search use)."""
        if self.swatch is not None:
            return self.swatch
        return technique_gauge(self.technique, self.sc_w_mm, self.sc_h_mm)

    @property
    def sc_gauge(self) -> Gauge:
        return Gauge(100 / self.sc_w_mm, 100 / self.sc_h_mm)

    def cm_per_unit(self, unit: str = "sc") -> float:
        """Yarn (all strands) per stitch, tile or square, in cm."""
        return YARN_PER_SC * (self.sc_w_mm + self.sc_h_mm) * YARN_UNITS[unit] * self.strands

    def amount(self, cm: float) -> YarnAmount:
        """``cm`` of yarn (all strands, no spare yet) in metres, grams and balls, with spare."""
        m = cm / 100 * (1 + self.spare_pct / 100)
        g = m / self.m_per_g
        return YarnAmount(m, g, max(1, math.ceil(g / self.ball_g - 0.02)))

    def describe(self) -> list[str]:
        """Report lines: the yarn and hook, and why."""
        rec = lambda k: "  (recommended)" if k in self.recommended else ""  # noqa: E731
        strands = "1 strand" if self.strands == 1 else f"{self.strands} strands held together"
        lines = [
            "Yarn and hook:",
            f"  Yarn: {self.weight.label}{rec('weight')}",
            f"        also called {self.weight.also}; about {self.m_per_g * 100:.0f} m per 100 g",
            f"  Fibre: {self.fibre.name}{rec('fibre')}",
            f"  Strands: {strands}{rec('strands')}",
        ]
        if self.strands > 1:
            lines.append(f"        {self.strands} strands of {self.weight.name} work up like one "
                         f"{equivalent_weight(self.thickness_mm).name} yarn")
        lines.append(f"  Hook: {self.hook_mm:g} mm{rec('hook')}")
        g = self.gauge
        unit = {"c2c": "tiles", "filet": "squares"}.get(self.technique, "stitches")
        if self.measured:
            lines.append(f"  Stitch size: {g.stitches_per_10cm:g} {unit} x {g.rows_per_10cm:g} rows in 10 cm, "
                         "from your swatch")
        else:
            sg = self.sc_gauge
            size = (f"about {sg.stitches_per_10cm:.0f} single crochet x {sg.rows_per_10cm:.0f} rows in 10 cm"
                    + ("" if unit == "stitches" else f" ({g.stitches_per_10cm:.1f} {unit} in 10 cm)"))
            lines.append(f"  Stitch size: {size}, estimated. Everyone crochets a little tighter or looser: "
                         "crochet a small square first and enter what you measure as your swatch for "
                         "exact sizes")
        lines += [f"  {n}" for n in self.notes]
        if self.gap_warning:
            lines.append(f"  Warning: {self.gap_warning}")
        return lines


def equivalent_weight(thickness_mm: float) -> YarnWeight:
    return min(WEIGHTS, key=lambda w: abs(math.log(w.thickness_mm / thickness_mm)))


def _hook_for(purpose: Purpose, thickness: float) -> float:
    return nearest_hook(purpose.ratio * thickness)


def _strands_for_hook(weight: YarnWeight, hook: float, purpose: Purpose, fibre: Fibre) -> int:
    """Strands that suit this hook best for the fabric the piece needs (one unless more clearly helps)."""
    def cost(n):
        r = hook / (weight.thickness_mm * math.sqrt(n))
        return abs(math.log(r / purpose.ratio)) + 0.05 * (n - 1)
    return min((1, 2, 3), key=cost)


def _strands_for_thickness(weight: YarnWeight, ideal_mm: float) -> int:
    """Strands that bring this yarn closest to the ideal thickness; one strand unless more clearly helps."""
    def cost(n):
        return abs(math.log(weight.thickness_mm * math.sqrt(n) / ideal_mm)) + 0.12 * (n - 1)
    return min((1, 2, 3), key=cost)


def plan_yarn(setup: YarnSetup, technique: str, ideal_thickness_mm: float | None = None,
              ideal_reason: str | None = None) -> YarnPlan:
    """Choose what the crocheter left open, and check what they chose.

    ``technique``: a 2D technique or ``amigurumi``. ``ideal_thickness_mm``: the yarn thickness the
    piece's detail calls for (from ``make2d`` / ``make3d``), used when the yarn or strands are left
    open; ``ideal_reason`` says why, in words.
    """
    purpose = PURPOSES[technique]
    recommended: set[str] = set()
    notes: list[str] = []
    if setup.fibre is None:
        recommended.add("fibre")
        fibre = FIBRE[purpose.fibres[0]]
    else:
        fibre = FIBRE[setup.fibre]
    strands = setup.strands

    if setup.weight:
        weight = WEIGHT[setup.weight]
    elif setup.ball_m:
        weight = weight_from_label(setup.ball_g, setup.ball_m, fibre.key)
        notes.append(f"From the label ({setup.ball_g:g} g, {setup.ball_m:g} m) this is {weight.name} yarn.")
    else:
        recommended.add("weight")
        n = strands or 1
        if setup.hook_mm:
            target = setup.hook_mm / purpose.ratio
            why = f"it suits a {setup.hook_mm:g} mm hook for {purpose.fabric}"
        else:
            target = ideal_thickness_mm or WEIGHT["worsted"].thickness_mm
            why = ideal_reason or "it is the most common thickness"
        # thread only for lace, or when the piece is so small that it was asked for
        thread = technique == "filet" or (technique == "amigurumi" and target < 1.2)
        choices = [w for w in WEIGHTS if thread or w.key != "lace"]
        weight = min(choices, key=lambda w: abs(math.log(w.thickness_mm * math.sqrt(n) / target)))
        notes.append(f"Why this yarn: {why}.")

    if strands is None:
        recommended.add("strands")
        if "weight" in recommended:
            strands = 1
        elif setup.hook_mm:
            strands = _strands_for_hook(weight, setup.hook_mm, purpose, fibre)
            if strands > 1:
                notes.append(f"Why {strands} strands: one strand of {weight.name} is too thin for a "
                             f"{setup.hook_mm:g} mm hook and would leave gaps (or use one strand with a "
                             f"{_hook_for(purpose, weight.thickness_mm):g} mm hook).")
        elif ideal_thickness_mm:
            strands = _strands_for_thickness(weight, ideal_thickness_mm)
            if strands > 1:
                notes.append(f"Why {strands} strands: one strand of {weight.name} is thinner than this piece "
                             "needs, so it would take many more stitches for little more detail; holding "
                             f"{strands} together makes it work up like "
                             f"{equivalent_weight(weight.thickness_mm * math.sqrt(strands)).name}.")
        else:
            strands = 1
    thickness = weight.thickness_mm * math.sqrt(strands)

    if setup.hook_mm:
        hook = setup.hook_mm
    else:
        recommended.add("hook")
        hook = _hook_for(purpose, thickness)
        notes.append(f"Why this hook: it gives {purpose.fabric}."
                     + (" The hook on the yarn label is bigger: that is for looser fabric." if purpose.ratio < 1.9
                        else ""))

    if "fibre" in recommended:
        notes.append(f"Why this fibre: {purpose.why_fibre}.")
    else:
        notes.append(f"{fibre.name}: {fibre.note}.")
    if "fibre" not in recommended and fibre.key not in purpose.fibres:
        notes.append(f"Tip: {' or '.join(FIBRE[f].name.lower() for f in purpose.fibres)} usually works better "
                     f"for this: {purpose.why_fibre}.")

    ratio = hook / thickness
    limit = purpose.max_ok * fibre.gap_factor
    gap = None
    if ratio < TOO_TIGHT:
        bigger = _hook_for(purpose, thickness)
        gap = (f"a {hook:g} mm hook is very small for this yarn: it will be hard to work and the fabric "
               f"stiff. Try a {bigger:g} mm hook" + (" or fewer strands." if strands > 1 else "."))
    elif ratio > limit:
        smaller = _hook_for(purpose, thickness)
        more = _strands_for_hook(weight, hook, purpose, fibre)
        size = "large gaps" if ratio > limit * 1.25 else "small gaps"
        gap = (f"a {hook:g} mm hook is big for this yarn: expect {size}, and {purpose.gaps}. Use a "
               f"{smaller:g} mm hook")
        if more > strands:
            gap += f", or hold {more} strands together"
        gap += "."
        if fibre.key == "cotton":
            gap += " Cotton shows gaps sooner than other fibres."

    if setup.swatch:
        sc_w, sc_h = sc_size_from_gauge(technique, setup.swatch)
    else:
        sc_w = sc_width_mm(hook, thickness)
        sc_h = sc_w * SC_ROW_RATIO
    if setup.ball_m:
        m_per_g = setup.ball_m / setup.ball_g
    else:
        m_per_g = weight.m_per_100g * fibre.length_factor / 100
    return YarnPlan(technique, weight, fibre, strands, hook, sc_w, sc_h, setup.swatch is not None, recommended,
                    setup.ball_g, m_per_g, setup.spare_pct, notes, gap, setup.swatch)


def amounts_lines(plan: YarnPlan, cm_by_colour: dict[str, float], names: dict[str, str]) -> list[str]:
    """'Yarn to buy' report lines: one per colour and a total."""
    lines = [f"Yarn to buy (with {plan.spare_pct:g}% spare; balls of {plan.ball_g:g} g):"]
    total_m = total_g = 0.0
    width = max((len(names.get(k, k)) for k in cm_by_colour), default=4)
    for k, cm in cm_by_colour.items():
        a = plan.amount(cm)
        total_m += a.metres
        total_g += a.grams
        ball = "ball" if a.balls == 1 else "balls"
        grams = f"{a.grams:>5.0f} g" if a.grams >= 1 else "  < 1 g"
        lines.append(f"  {k}  {names.get(k, ''):<{width}}  {max(a.metres, 1):>6.0f} m  {grams}   {a.balls} {ball}")
    if len(cm_by_colour) > 1:
        lines.append(f"  Total: {total_m:.0f} m, {total_g:.0f} g")
    if plan.strands > 1:
        lines.append(f"  (already counts all {plan.strands} strands: you can wind {plan.strands} balls together, "
                     "or use both ends of one ball)")
    lines.append("  Estimated from the stitch size; how tightly you crochet changes it by 10-20%.")
    return lines
