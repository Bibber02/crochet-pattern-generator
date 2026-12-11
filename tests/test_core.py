import pytest

from crochetgen import (Op, Pattern, Repeat, Row, RowKind, Severity, Terms, build_graph, check,
                        errors, parse, pattern_from_counts, plan_round, write)
from crochetgen.graph import PatternError

BALL = [6, 12, 18, 24, 30, 30, 30, 30, 24, 18, 12, 6]


def test_ball_is_valid_and_staggered():
    p = pattern_from_counts(BALL, "Ball")
    assert check(p) == []
    g = build_graph(p)
    assert g.row_counts() == BALL


def test_unstaggered_ball_warns_about_corners():
    p = pattern_from_counts([6, 12, 18, 24, 30, 36, 42, 42], stagger=False)
    issues = check(p)
    assert not errors(issues)
    assert any(i.severity is Severity.WARNING and "corners" in i.message for i in issues)


def test_forced_shaping_when_closing_is_not_flagged():
    # the last rounds of a ball cannot avoid stacking; that is normal, not a defect
    p = parse("R1: sc 6 in mr (6)\nR2: inc x6 (12)\nR3: (sc, inc) x6 (18)\nR4: (sc, dec) x6 (12)\nR5: dec x6 (6)\n")
    assert check(p) == []


def test_standard_sphere_text_parses_and_checks():
    text = """
    Pattern: Sphere
    R1: 6 sc in MR (6)
    Rnd 2: inc x6 (12)
    R3: (sc, inc) x6 (18)
    R4: sc, inc, (sc 2, inc) x5, sc (24)
    R5-7: sc 24 (24)
    R8: sc, dec, (sc 2, dec) x5, sc (18)
    R9: (sc, dec) x6 (12)
    R10: dec x6 (6)
    """
    p = parse(text)
    assert [r.produces() for r in p.rows] == [6, 12, 18, 24, 24, 24, 24, 18, 12, 6]
    assert not errors(check(p))


def test_checker_catches_wrong_stated_count():
    p = parse("R1: sc 6 in magic ring (6)\nR2: (sc, inc) x6 (12)\n")
    msgs = [str(i) for i in check(p)]
    assert any("row 2" in m and "needs 12" in m for m in msgs)
    assert any("stated count (12)" in m and "(18)" in m for m in msgs)


def test_checker_catches_unworked_stitches():
    p = parse("R1: sc 6 in magic ring (6)\nR2: inc x5 (10)\n")
    assert any("only works 5" in str(i) for i in check(p))


def test_dec_in_magic_ring_is_an_error():
    p = Pattern([Row(RowKind.MAGIC_RING, (Op("dec", 3),), 3)])
    assert errors(check(p))


def test_graph_records_what_each_stitch_is_worked_into():
    p = parse("R1: sc 2 in magic ring (2)\nR2: inc, sc (3)\nR3: dec, sc (2)\n")
    g = build_graph(p)
    r1, r2, r3 = g.rows
    assert [g.stitches[i].base for i in r2] == [(r1[0],), (r1[0],), (r1[1],)]
    assert [g.stitches[i].base for i in r3] == [(r2[0], r2[1]), (r2[2],)]


def test_flat_rows_turn_and_work_back_along_the_row_below():
    p = parse("Foundation: ch 3 (plus 1 ch to turn)\nRow 1: sc 3, ch 1, turn (3)\nRow 2: sc 3, ch 1, turn (3)\n")
    assert not errors(check(p))
    g = build_graph(p)
    chain, row1, row2 = g.rows
    assert g.stitches[row1[0]].base == (chain[-1],)
    assert g.stitches[row2[0]].base == (row1[-1],)


def test_graph_refuses_impossible_pattern():
    p = parse("R1: sc 6 in magic ring (6)\nR2: inc x7 (14)\n")
    with pytest.raises(PatternError):
        build_graph(p)


def test_uk_terms():
    p = pattern_from_counts([6, 12], terms=Terms.UK)
    text = write(p)
    assert "dc 6 in magic ring" in text
    assert parse(text).flat() == p.flat()


def test_colour_changes_round_trip():
    rows = [
        Row(RowKind.CHAIN, chain=6),
        Row(RowKind.ROW, (Op("sc", 2, "A"), Op("sc", 2, "B"), Op("sc", 2, "A")), 6),
        Row(RowKind.ROW, (Repeat((Op("sc", 1, "A"), Op("sc", 1, "B")), 3),), 6),
    ]
    p = Pattern(rows, "Stripes", colors={"A": "white", "B": "red"})
    text = write(p)
    assert "[B] sc 2" in text and "ch 1, turn" in text
    q = parse(text)
    assert q.flat() == p.flat()
    assert q.colors == p.colors


@pytest.mark.parametrize("below,count", [(6, 12), (18, 24), (24, 18), (30, 15), (7, 7), (5, 9)])
def test_plan_round_counts(below, count):
    keys = plan_round(below, count, phase=0.3)
    consumed = sum(2 if k == "dec" else 1 for k in keys)
    produced = sum(2 if k == "inc" else 1 for k in keys)
    assert (consumed, produced) == (below, count)


@pytest.mark.parametrize("below,count", [(6, 13), (10, 4)])
def test_plan_round_rejects_impossible_change(below, count):
    with pytest.raises(ValueError):
        plan_round(below, count)
