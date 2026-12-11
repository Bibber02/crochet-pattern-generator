"""Property tests: thousands of random patterns must survive write -> parse unchanged."""

from hypothesis import given, settings
from hypothesis import strategies as st

from crochetgen import (Op, Pattern, Row, RowKind, Terms, build_graph, check, errors, parse,
                        pattern_from_counts, write)
from crochetgen.compress import compress
from crochetgen.rounds import plan_round


@st.composite
def round_counts(draw):
    counts = [draw(st.integers(3, 12))]
    for _ in range(draw(st.integers(0, 25))):
        prev = counts[-1]
        counts.append(draw(st.integers((prev + 1) // 2, min(2 * prev, 200))))
    return counts


@settings(max_examples=300, deadline=None)
@given(round_counts(), st.sampled_from(list(Terms)), st.booleans())
def test_generated_rounds_are_valid_and_round_trip(counts, terms, stagger):
    p = pattern_from_counts(counts, terms=terms, stagger=stagger)
    assert not errors(check(p))
    assert build_graph(p).row_counts() == counts
    q = parse(write(p))
    assert q.flat() == p.flat()
    assert [r.stated_count for r in q.rows] == counts


@settings(max_examples=300, deadline=None)
@given(st.integers(1, 200), st.integers(1, 200), st.floats(0, 0.999))
def test_plan_round_any_feasible_change(below, count, phase):
    if not ((below + 1) // 2 <= count <= 2 * below):
        return
    keys = plan_round(below, count, phase)
    assert sum(2 if k == "dec" else 1 for k in keys) == below
    assert sum(2 if k == "inc" else 1 for k in keys) == count


tokens = st.lists(st.tuples(st.sampled_from(["sc", "inc", "dec", "hdc"]),
                            st.sampled_from([None, None, None, "A", "B"])), min_size=1, max_size=60)


@settings(max_examples=500, deadline=None)
@given(tokens)
def test_compress_preserves_stitches(toks):
    items = compress(toks)
    expanded = Row(RowKind.ROUND, items).stitches()
    # A colour marker repeated by a bracket repeat is a no-op switch to the same yarn;
    # compare the yarn actually in use, as Pattern.flat() does.
    assert _resolve(expanded) == _resolve(toks)


def _resolve(seq):
    cur, out = None, []
    for k, c in seq:
        cur = c if c is not None else cur
        out.append((k, cur))
    return out


@st.composite
def flat_colour_patterns(draw):
    width = draw(st.integers(1, 40))
    rows = [Row(RowKind.CHAIN, chain=width)]
    for _ in range(draw(st.integers(1, 12))):
        cells = draw(st.lists(st.sampled_from(["A", "B", "C"]), min_size=width, max_size=width))
        toks = [("sc", c) for c in cells]
        # mark only actual colour changes, like a crocheter would
        prev, marked = None, []
        for k, c in toks:
            marked.append((k, c if c != prev else None))
            prev = c
        rows.append(Row(RowKind.ROW, compress(marked), width))
    return Pattern(rows, "Chart", colors={"A": "white", "B": "red", "C": "blue"})


@settings(max_examples=200, deadline=None)
@given(flat_colour_patterns())
def test_colour_charts_round_trip(p):
    assert not errors(check(p))
    q = parse(write(p))
    assert q.flat() == p.flat()
