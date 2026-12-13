"""Short rows must survive writing, checking, simulating and sewing."""

from dataclasses import replace

import numpy as np
import pytest
import trimesh

from crochetgen import (Op, ParseError, PatternError, Row, RowKind, ShortRows, Terms,
                        build_graph, check, errors, parse, pattern_from_counts, write)
from crochetgen.geodesic3d import GeoPlan, GeoTarget, plan_key, refine, to_pattern
from crochetgen.fabric3d import YarnModel
from crochetgen.make3d import DEFAULT_AMI_GAUGE as GAUGE, _stitches_by_colour
from crochetgen.mesh3d import Surface
from crochetgen.shortrows3d import _stagger_plans, candidates, refine_short_rows
from crochetgen.simulate import simulate


@pytest.mark.parametrize("terms", [Terms.US, Terms.UK])
def test_short_rows_change_the_live_edge_and_preserve_counts(terms):
    p = pattern_from_counts([6, 6, 6], terms=terms)
    p.rows[1] = replace(p.rows[1], short=ShortRows(4, 3))
    parsed = parse(write(p))
    assert not errors(check(parsed))
    assert parsed.rows[1].short == p.rows[1].short
    g = build_graph(parsed)
    assert g.stitches == build_graph(p).stitches
    assert g.row_counts() == [6, 6, 6]
    assert g.before_turn(1) == [6, 7, 8, 9, 16, 17]
    assert [s.base[0] for s in g.stitches[10:16]] == [9, 8, 7, 12, 11, 10]
    assert [s.base[0] for s in g.stitches[18:]] == g.rows[1] == [6, 13, 14, 15, 16, 17]
    assert len(g.stitches) == sum(r.worked() for r in p.rows) == 24
    assert len(parsed.flat()[1]) == 12
    assert _stitches_by_colour([p], [2]) == {"A": 48}


@pytest.mark.parametrize("after,width", [(2, 1), (4, 5), (12, 12), (13, 2), (5, 2)])
def test_turn_cannot_split_an_increase_or_exceed_the_worked_arc(after, width):
    p = pattern_from_counts([6, 12])
    p.rows[1] = replace(p.rows[1], short=ShortRows(after, width))
    assert errors(check(p))
    with pytest.raises(PatternError):
        build_graph(p)


def test_a_partial_return_or_a_turn_in_a_magic_ring_is_rejected():
    with pytest.raises(ParseError):
        parse("R1: sc 6 in magic ring (6)\nR2: sc 6, turn, sc 3 back, turn, sc 2 forward (6)")
    p = pattern_from_counts([6, 6])
    p.rows[0] = replace(p.rows[0], short=ShortRows(4, 3))
    assert errors(check(p))
    with pytest.raises(PatternError):
        build_graph(p)


def test_between_shaping_stitches_and_at_the_marker():
    p = pattern_from_counts([6, 6, 6, 6])
    p.rows[1] = Row(RowKind.ROUND, (Op("inc"), Op("dec"), Op("sc", 3)), 6, short=ShortRows(3, 3))
    p.rows[2] = replace(p.rows[2], short=ShortRows(6, 3))
    q = parse(write(p))
    assert build_graph(q).stitches == build_graph(p).stitches
    assert q.rows[1].short == ShortRows(3, 3)
    assert q.rows[2].short == ShortRows(6, 3)
    assert q.rows[3].short is None
    assert not errors(check(q))


def test_stagger_can_break_a_stack_without_moving_a_turn():
    counts = [8, 9, 10, 11]
    keys = [["inc"] + ["sc"] * (n - 1) for n in counts[:-1]]
    p = GeoPlan(counts, np.arange(4), [], keys, 0., turns=((2, ShortRows(5, 3)),))
    warnings = check(to_pattern(p, "stack", Terms.US))
    assert len(warnings) == 1 and warnings[0].row == 4
    plans = list(_stagger_plans(p, warnings[0].row))
    assert all(q.keys[1] == keys[1] and q.turns == p.turns for q in plans)
    alternatives = [to_pattern(q, "stack", Terms.US) for q in plans]
    assert any(not check(pat) for pat in alternatives)
    assert all(build_graph(pat).row_counts() == counts for pat in alternatives)


@pytest.mark.parametrize("model", [None, YarnModel()])
def test_short_rows_add_bend_without_holes_or_extra_live_stitches(model):
    p = pattern_from_counts([6, 12] + [16] * 12)
    angles = []
    for pairs in range(4):
        if pairs:
            i = 3 + pairs * 2
            p.rows[i] = replace(p.rows[i], short=ShortRows(12, 8))
        s = simulate(parse(write(p)), GAUGE, closed=False, material=model)
        assert s.converged and len(s.rounds[-1]) == 16
        # Include the temporary pressure cap, then check every triangle edge.
        mesh = trimesh.Trimesh(s.positions, s.aux["tris"], process=False)
        assert mesh.is_watertight and mesh.is_winding_consistent and mesh.euler_number == 2
        assert mesh.area_faces.min() > 0
        centres = np.array([s.positions[row].mean(axis=0) for row in s.rounds])
        a, b = centres[4] - centres[2], centres[-1] - centres[-3]
        cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
        angles.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    assert angles[0] < 2 and np.all(np.diff(angles) > 10)


def test_search_on_a_bent_piece_and_trading_a_round():
    m = trimesh.creation.icosphere(subdivisions=3)
    v = np.asarray(m.vertices) * [1.4, 1.4, 3.8]
    v[:, 0] += 0.12 * v[:, 2] ** 2
    t = GeoTarget(Surface(v, np.asarray(m.faces)), np.argmin(v[:, 2]), GAUGE)
    initial = refine(t, name="bend", terms=Terms.US, step=1, spacing="uniform",
                     iterations=3, target_strain=0.05, compression=0.5)
    p = initial.plan
    original = plan_key(p)
    options = list(candidates(p, [np.zeros(n) for n in p.counts]))
    assert {len(o.counts) for o in options} == {len(p.counts), len(p.counts) - 1}
    for o in options:
        assert plan_key(o) != original
        assert len(o.counts) == len(o.points) == len(o.levels) == len(o.keys) + 1
        assert not errors(check(to_pattern(o, "bend", Terms.US, tidy=False)))
    assert refine_short_rows(t, initial, budget=0, target_strain=0.05)[0] is initial
    best, used = refine_short_rows(t, initial, budget=24, target_strain=0.05)
    assert 0 < used <= 24 and best.sim.converged
    assert best.fit.score < initial.fit.score and best.plan.turns
    assert build_graph(parse(write(best.pattern))).stitches == best.sim.graph.stitches
    assert plan_key(initial.plan) == original
