"""Unfinished ideas that can be switched on to measure them, all off for normal use.

``CROCHETGEN_TRIAL="wedge apart lean=0.25"`` (an environment variable, so the helper processes see it too):

- ``lean=0.25``: a single crochet leans back by this much of its width, so rounds that are never turned
  creep sideways. The planner allows for it. See ``simulate.FABRIC``.
- ``wedge``: a part is made as always, and then taller stitches or short rows on one side of its last rounds slant
  its end, so that it points the right way when it is sewn on.
- ``apart``: left and right parts each get their own pattern.

What they do to the finished toy: ``bench/sewn.md``.
"""

from __future__ import annotations

import os

_ON = dict(w.partition("=")[::2] for w in os.environ.get("CROCHETGEN_TRIAL", "").split())
WEDGE = "wedge" in _ON
APART = "apart" in _ON
LEAN = float(_ON.get("lean") or 0.0)
