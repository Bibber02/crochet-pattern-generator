"""Crochet Pattern Maker (the crochetgen package): accurate crochet pattern generation.

Foundation milestone: pattern model, stitch graph, checker, text writer/parser,
and a round planner that spreads increases and decreases evenly.
"""

from .checker import Issue, Severity, check, errors
from .graph import PatternError, StitchGraph, build_graph
from .pattern import Op, Pattern, Repeat, Row, RowKind, ShortRows
from .rounds import pattern_from_counts, plan_round
from .stitches import Terms
from .text import ParseError, parse, write

__all__ = [
    "Issue", "Op", "ParseError", "Pattern", "PatternError", "Repeat", "Row", "RowKind",
    "Severity", "ShortRows", "StitchGraph", "Terms", "build_graph", "check", "errors", "parse",
    "pattern_from_counts", "plan_round", "write",
]
__version__ = "0.1.0"
