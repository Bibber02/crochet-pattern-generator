"""Unfinished ideas that can be switched on to measure them, all off for normal use.

``CROCHETGEN_TRIAL="slant sew apart lean=0.25"`` (an environment variable, so the helper processes see it too):

- ``lean=0.25``: a single crochet leans back by this much of its width, so rounds that are never turned
  creep sideways. The planner allows for it. See ``simulate.FABRIC``.
- ``slant``: a limb that meets the body at an angle gets an end cut along the body, not straight across.
- ``sew``: a part is judged held at its seam on the stuffed body, and nowhere else, instead of on its own.
- ``apart``: left and right parts each get their own pattern.

What they do to the finished toy: ``bench/sewn.md``.
"""

from __future__ import annotations

import os

_ON = dict(w.partition("=")[::2] for w in os.environ.get("CROCHETGEN_TRIAL", "").split())
SLANT = "slant" in _ON
SEW = "sew" in _ON
APART = "apart" in _ON
LEAN = float(_ON.get("lean") or 0.0)
