"""Oval starts: round 1 worked along both sides of a foundation chain."""
import numpy as np
import pytest
import trimesh

from crochetgen import check, errors, parse
from crochetgen.geodesic3d import GeoTarget, evaluate, oval_candidates, plan, start_label, to_pattern
from crochetgen.graph import build_graph
from crochetgen.make3d import DEFAULT_AMI_GAUGE as G
from crochetgen.mesh3d import Surface
from crochetgen.pattern import Op, Pattern, Repeat, Row, RowKind, oval_start
from crochetgen.rounds import plan_round
from crochetgen.simulate import simulate
from crochetgen.stitches import Terms
from crochetgen.text import ParseError, write


def _round(below: int, n: int) -> Row:
    return Row(RowKind.ROUND, tuple(Op(k) for k in plan_round(below, n, 0.0)), n)


def _oval_piece(chain: int = 8) -> Pattern:
    """An oval base growing only at its two ends, straight up, then closed."""
    rows = [oval_start(chain)]
    side = chain - 2
    for k in range(4):  # (sc side, (sc k, inc) x3) x2: 3 more stitches round each end
        end = (Repeat((Op("sc", k), Op("inc")), 3),) if k else (Op("inc", 3),)
        rows.append(Row(RowKind.ROUND, (Repeat((Op("sc", side),) + end, 2),), None))
    n = 2 * chain + 2 + 4 * 6
    rows += [_round(n, n)] * 8
    while n > 6:
        m = max(6, n - 6)
        rows.append(_round(n, m))
        n = m
    return Pattern(rows)


@pytest.mark.parametrize("chain", [2, 3, 4, 12])
def test_oval_start_reads_back_and_adds_up(chain):
    p = Pattern([oval_start(chain), _round(2 * chain + 2, 2 * chain + 2)])
    assert p.rows[0].produces() == 2 * chain + 2
    for terms in Terms:
        p.terms = terms
        text = write(p)
        assert "2nd ch from hook" in text and "along the other side" in text
        q = parse(text)
        assert q.rows[0] == p.rows[0] and q.flat() == p.flat()
        assert not errors(check(q))


def test_oval_start_written_count_must_match():
    with pytest.raises(ParseError):
        parse("R1: ch 9, sc in 2nd ch from hook, sc 6, 3 sc in last ch, along the other side: sc 6, "
              "2 sc in last ch (20)\n")


def test_oval_graph_works_both_sides_of_the_chain():
    g = build_graph(Pattern([oval_start(5)]))
    assert len(g.chain) == 5 and len(g.rows[0]) == 12
    into = [g.stitches[s].base[0] for s in g.rows[0]]
    # first side from the last chain stitch (2nd from the hook) to the first, then back along the other
    assert into[0] == g.chain[-1] and into[-1] == g.chain[-1]
    per = {c: into.count(c) for c in g.chain}
    assert per[g.chain[0]] == 3 and per[g.chain[-1]] == 3  # 3 sc round each end
    assert all(per[c] == 2 for c in g.chain[1:-1])  # one on each side


def test_oval_piece_simulates_and_stays_long_at_the_base():
    sim = simulate(_oval_piece(), G)
    assert sim.converged
    x = sim.positions
    low = x[sim.rounds[2]] - x[sim.rounds[2]].mean(axis=0)
    s = np.linalg.svd(low, compute_uv=False)
    assert s[0] / s[1] > 1.3  # round the chain, the base is clearly longer than wide
    ring = simulate(Pattern([Row(RowKind.MAGIC_RING, (Op("sc", 6),), 6), _round(6, 12), _round(12, 18)]), G)
    assert ring.converged


def _flat_egg(tmp_path) -> Surface:
    m = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    V = m.vertices * np.array([3.6, 2.6, 5.0])
    return Surface(V, np.asarray(m.faces))


def test_oval_starts_offered_only_for_flat_pieces(tmp_path):
    flat = _flat_egg(tmp_path)
    seeds = oval_candidates(flat, G)
    assert seeds and all(s < 0 for s in seeds)
    assert "oval start" in start_label(flat, seeds[0], lambda p: ", ".join(f"{v:.1f}" for v in p))
    m = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    round_egg = Surface(m.vertices * np.array([3.0, 3.0, 5.0]), np.asarray(m.faces))
    assert oval_candidates(round_egg, G) == []


def test_oval_plan_starts_on_a_chain(tmp_path):
    flat = _flat_egg(tmp_path)
    t = GeoTarget(flat, oval_candidates(flat, G)[0], G)
    assert t.chain is not None and t.chain_cm > 2 * G.stitch_w_cm
    p = plan(t, step=1)
    assert p.chain >= 2 and p.counts[0] == 2 * p.chain + 2
    pattern = to_pattern(p, "egg", Terms.US)
    assert pattern.rows[0].kind is RowKind.OVAL and not errors(check(pattern))
    r = evaluate(t, p, name="egg", terms=Terms.US, spacing="uniform", step=1, target_strain=0.05, compression=0.5)
    assert r.sim.converged and r.fit.score < 0.1
    six = plan(t, step=6)
    assert six.counts[0] % 6 == 0
