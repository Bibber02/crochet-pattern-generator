"""Stitch vocabulary.

Every stitch operation *consumes* some stitches of the row below and *produces*
some stitches in the current row. That bookkeeping is what lets the checker prove
a pattern adds up, the same way a crocheter counts stitches at the end of a round.

Plain-language meanings (US terms):
    sc   single crochet: the short basic stitch, about square.
    hdc  half double crochet: a bit taller than sc.
    dc   double crochet: about twice as tall as sc.
    slst slip stitch: almost no height; used to join or move along.
    inc  increase: two sc into the same stitch below (one stitch in, two out).
    dec  decrease: one sc worked over two stitches below (two in, one out).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Terms(str, Enum):
    """US and UK patterns use different names for the same stitch."""

    US = "US"
    UK = "UK"


@dataclass(frozen=True)
class StitchSpec:
    key: str
    consumes: int
    produces: int
    us: str
    uk: str
    description: str

    def name(self, terms: Terms) -> str:
        return self.us if terms is Terms.US else self.uk


SC = StitchSpec("sc", 1, 1, "sc", "dc", "single crochet")
HDC = StitchSpec("hdc", 1, 1, "hdc", "htr", "half double crochet")
DC = StitchSpec("dc", 1, 1, "dc", "tr", "double crochet")
SLST = StitchSpec("slst", 1, 1, "sl st", "ss", "slip stitch")
INC = StitchSpec("inc", 1, 2, "inc", "inc", "2 sc in the same stitch")
DEC = StitchSpec("dec", 2, 1, "dec", "dec", "sc 2 together (invisible decrease)")

STITCHES: dict[str, StitchSpec] = {s.key: s for s in (SC, HDC, DC, SLST, INC, DEC)}

# Names that may appear in pattern text, per terminology, mapped to internal keys.
_ALIASES_US = {"sc": "sc", "hdc": "hdc", "dc": "dc", "sl st": "slst", "slst": "slst",
               "ss": "slst", "inc": "inc", "dec": "dec", "sc2tog": "dec", "invdec": "dec"}
_ALIASES_UK = {"dc": "sc", "htr": "hdc", "tr": "dc", "ss": "slst", "sl st": "slst",
               "slst": "slst", "inc": "inc", "dec": "dec", "dc2tog": "dec", "invdec": "dec"}


def aliases(terms: Terms) -> dict[str, str]:
    return _ALIASES_US if terms is Terms.US else _ALIASES_UK


def spec(key: str) -> StitchSpec:
    try:
        return STITCHES[key]
    except KeyError as exc:
        raise ValueError(f"unknown stitch {key!r}") from exc
