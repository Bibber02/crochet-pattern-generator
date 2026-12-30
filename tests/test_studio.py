"""The design session (studio.py): a generated pattern refined by hand, every change simulated
and scored again. Used by the MCP server, so an LLM can make the judgement calls."""
import copy
import json

import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")

from crochetgen import check, errors, parse, write  # noqa: E402
from crochetgen.pattern import Pattern  # noqa: E402
from crochetgen.studio import EditError, Studio, _adjust, parse_rounds  # noqa: E402


def _radial(fn, sub=4):
    m = trimesh.creation.icosphere(subdivisions=sub, radius=1.0)
    d = m.vertices / np.linalg.norm(m.vertices, axis=1, keepdims=True)
    return trimesh.Trimesh(d * fn(d)[:, None], m.faces)


def _ang(d, a):
    a = np.asarray(a, float) / np.linalg.norm(a)
    return np.arccos(np.clip(d @ a, -1, 1))


def _horns(d):
    return 2.5 + 2.5 * np.exp(-_ang(d, [0.6, 0, 1]) ** 2 / 0.06) + 2.5 * np.exp(-_ang(d, [-0.6, 0, 1]) ** 2 / 0.06)


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """A head with two horns: a body (A) and a horn made twice (B), as the generator makes them."""
    p = tmp_path_factory.mktemp("studio") / "horns.stl"
    _radial(_horns, sub=5).export(p)
    return Studio.open(p, height_cm=8, effort="quick", prepare="none")


@pytest.fixture
def studio(made):
    return copy.deepcopy(made)


def _ok(st: Studio, letter: str):
    pat = parse(write(st.pieces[letter].now.geo.pattern))
    assert not errors(check(pat)), st.pattern(letter)
    return pat


# ------------------------------------------------------------------ reading what people write

def test_parse_rounds_reads_common_ways_of_writing():
    rows = parse_rounds("Rnd 5: [sc 3, inc] x6 (30 sts)\nRnd 6: sc around - 30\nR7: *sc 3, dec* x 6 = 24", before=24)
    assert [r.produces() for r in rows] == [30, 30, 24]
    assert [r.stated_count for r in rows] == [30, 30, 24]
    rows = parse_rounds("R1: sc 6 in magic ring (6)\nR2: inc in each st around (12)\nR3: (sc, inc) 6 times [18]")
    assert [r.produces() for r in rows] == [6, 12, 18]
    rows = parse_rounds("R4-6: sc around  # the cheeks", before=18)
    assert len(rows) == 3 and rows[0].note == "the cheeks" and rows[2].produces() == 18
    with pytest.raises(EditError, match="text line 2"):
        parse_rounds("R1: sc 6 in magic ring (6)\nR2: sc 6, frobnicate")
    with pytest.raises(EditError, match="needs the stitch count"):
        parse_rounds("R2: sc around")
    with pytest.raises(EditError, match="in the round"):
        parse_rounds("Row 1: sc 10, ch 1, turn (10)")


@pytest.mark.parametrize("text,below,count", [
    ("(sc 2, inc) x6", 18, 27), ("(sc 2, inc) x6", 18, 21), ("sc 24", 24, 24), ("sc 24", 24, 20),
    ("(sc 2, dec) x6", 24, 20), ("(sc 2, dec) x6", 26, 18)])
def test_adjust_changes_as_few_stitches_as_it_can(text, below, count):
    """A stitch count change edits the round, it does not re-plan it."""
    row = parse_rounds(text)[0]
    new = _adjust(row, below, count, None, 5)
    assert new.consumes() == below and new.produces() == count
    old, now = [k for k, _ in row.stitches()], [k for k, _ in new.stitches()]
    assert len(old) - _common(old, now) <= 2 * (abs(count - row.produces()) + abs(below - row.consumes()))
    if "inc" in old and count < row.produces() and below == row.consumes():  # increases taken out: spread out
        gone = [j for j in range(2, len(old), 3) if now[j] != "inc"]
        assert len(gone) == row.produces() - count and min(np.diff(gone)) >= 6


def _common(a, b) -> int:
    """Length of the longest common subsequence."""
    L = np.zeros((len(a) + 1, len(b) + 1), int)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            L[i + 1, j + 1] = L[i, j] + 1 if x == y else max(L[i, j + 1], L[i + 1, j])
    return int(L[-1, -1])


# ------------------------------------------------------------------ changing a piece

def test_overview_and_rounds_describe_the_pieces(studio):
    over = studio.overview()
    assert "A body" in over and "make 2" in over and "score" in over
    table = studio.rounds("B")
    assert "model" in table and "sim" in table and "faces" in table
    assert len([ln for ln in table.splitlines() if ln.strip()[:2].strip().isdigit()]) == len(studio.pieces["B"].now.rows)


def test_count_edits_the_round_and_reworks_the_next(studio):
    st = studio.pieces["B"]
    before = [r.produces() for r in st.now.rows]
    out = studio.edit("B", [{"op": "count", "round": 3, "add": -2}], why="narrower")
    assert "score" in out and "undo" in out.lower()
    after = [r.produces() for r in st.now.rows]
    assert after[2] == before[2] - 2 and after[:2] == before[:2]
    assert after[3:] == before[3:]  # the round after keeps its count: it is reworked to fit
    _ok(studio, "B")
    assert st.at == 1 and len(st.versions) == 2
    studio.undo("B")
    assert [r.produces() for r in st.now.rows] == before
    studio.use_version("B", 2)
    assert [r.produces() for r in st.now.rows] == after
    assert "v2" in studio.history("B") and "narrower" in studio.history("B")


def test_count_in_a_stitch_range_puts_the_shaping_there(studio):
    st = studio.pieces["A"]
    r = 8
    below = st.now.rows[r - 2].produces()
    studio.edit("A", [{"op": "count", "round": r, "add": 3, "where": f"1-{below // 3}"}])
    _ok(studio, "A")
    row = st.now.rows[r - 1]
    assert row.produces() == st.versions[0].rows[r - 1].produces() + 3


def test_count_towards_a_direction_puts_the_shaping_on_that_side(studio):
    st = studio.pieces["A"]
    r = 10

    def halves():  # stitches of round r on the -y side of the piece and on the +y side
        g = st.now.geo
        X = g.aligned[np.asarray(g.sim.rounds[r - 1])]
        side = (X - g.aligned.mean(axis=0)) @ np.array([0.0, -1.0, 0.0])
        return int((side > 0).sum()), int((side <= 0).sum())

    front, back = halves()
    out = studio.edit("A", [{"op": "count", "round": r, "add": 4, "where": "-y"}])
    assert "facing -y" in out
    _ok(studio, "A")
    front2, back2 = halves()
    assert front2 - front >= 3 and abs(back2 - back) <= 1, (front, back, front2, back2)
    with pytest.raises(EditError, match="direction"):
        studio.edit("A", [{"op": "count", "round": r, "add": 1, "where": "sideways"}])


def test_undo_goes_back_to_the_version_it_was_made_from(studio):
    studio.edit("B", [{"op": "count", "round": 3, "add": -1}])
    studio.use_version("B", 1)
    out = studio.edit("B", [{"op": "count", "round": 4, "add": 1}])
    assert "version=1" in out
    studio.undo("B")
    assert studio.pieces["B"].at == 0
    with pytest.raises(EditError, match="nothing to undo"):
        studio.undo("B")


def test_a_round_that_does_not_add_up_changes_nothing(studio):
    st = studio.pieces["B"]
    n = st.now.rows[1].produces()
    with pytest.raises(EditError, match="R3 works into"):
        studio.edit("B", [{"op": "replace", "round": 3, "text": f"R3: (sc, inc) x{n + 2} ({3 * (n + 2) // 2})"}])
    assert len(st.versions) == 1 and st.at == 0


def test_replace_insert_and_delete(studio):
    st = studio.pieces["B"]
    n = len(st.now.rows)
    last = st.now.rows[-1].produces()
    studio.edit("B", [{"op": "insert", "after": n, "text": "sc around"},
                      {"op": "replace", "round": 1, "text": "R1: sc 5 in magic ring (5)"}])
    assert len(st.now.rows) == n + 1 and st.now.rows[-1].produces() == last
    _ok(studio, "B")
    studio.edit("B", [{"op": "delete", "round": n + 1}])
    assert len(st.now.rows) == n
    with pytest.raises(EditError, match="magic ring"):
        studio.edit("B", [{"op": "replace", "round": 1, "text": "R1: sc 6 (6)"}])


def test_marks_stay_on_their_spot_when_rounds_move(studio):
    studio.edit("A", [{"op": "mark", "label": "eye", "round": 6, "stitch": 4}])
    st = studio.pieces["A"]
    assert studio._spot_stitches(st, st.now) == [("eye", 6, 4)]
    assert "eye at stitch 4" in studio.pattern("A")
    studio.edit("A", [{"op": "insert", "after": 2, "text": f"sc {st.now.rows[1].produces()}"}])
    (label, r, _), = studio._spot_stitches(st, st.now)
    assert label == "eye" and r in (6, 7, 8)
    studio.edit("A", [{"op": "unmark", "label": "eye"}])
    assert not st.now.spots


def test_a_mirrored_mark_lands_on_the_other_side(studio):
    st = studio.pieces["A"]
    r = len(st.now.rows) // 2
    n = st.now.rows[r - 1].produces()
    out = studio.edit("A", [{"op": "mark", "label": "eye", "round": r, "stitch": n // 8 + 1, "mirror": "x"}])
    assert "mirror image" in out
    a, b = (np.asarray(s.point) for s in st.now.spots)
    size = np.ptp(st.now.geo.aligned, axis=0).max()
    assert abs(a[0] + b[0]) < 0.1 * size and np.sign(a[0]) != np.sign(b[0])  # the horns are symmetric in x
    assert np.allclose(a[1:], b[1:], atol=0.1 * size)
    assert studio.picture("piece", "A", panel=120, straight=True).size[0] > 4 * 120


def test_stuffing_and_notes_are_written(studio):
    studio.edit("B", [{"op": "stuffing", "level": "none"}, {"op": "note", "round": 2, "text": "keep it flat"}])
    text = studio.pattern()
    assert "keep it flat" in text and "do not stuff it" in text


def test_sew_a_copy_somewhere_else(studio):
    before = studio.toy.pieces
    st = studio.pieces["B"]
    with pytest.raises(EditError, match="sewn on"):
        studio.edit("A", [{"op": "sew_at", "copy": 1, "round": 10, "stitch": 1}])
    studio.edit("B", [{"op": "sew_at", "copy": 2, "round": 12, "stitch": 1}])
    moved = [p for p in studio.toy.pieces if p.letter == "B"]
    was = [p for p in before if p.letter == "B"]
    assert np.allclose(moved[0].V, was[0].V)  # copy 1 stays
    assert not np.allclose(moved[1].V, was[1].V)  # copy 2 moved
    studio.edit("B", [{"op": "sew_at", "copy": 2, "reset": True}])
    assert np.allclose([p for p in studio.toy.pieces if p.letter == "B"][1].V, was[1].V, atol=1e-6)
    assert st.at == 2


def test_pictures(studio):
    for what, letter in (("toy", None), ("piece", "B"), ("model", None)):
        img = studio.picture(what, letter, panel=160)
        assert img.size[0] > 4 * 160 and img.size[1] > 160
    studio.edit("B", [{"op": "count", "round": 3, "add": -1}])
    two = studio.picture("piece", "B", versions=[1, 2], panel=160)
    one = studio.picture("piece", "B", panel=160)
    assert two.size[1] > one.size[1]


def test_save_and_resume(studio, tmp_path):
    studio.edit("B", [{"op": "count", "round": 4, "add": -1}, {"op": "mark", "label": "eye", "round": 3, "stitch": 2}],
                why="slimmer")
    saved = [r.produces() for r in studio.pieces["B"].now.rows]
    files = {p.relative_to(tmp_path).as_posix() for p in studio.save(tmp_path)}
    for name in ("pattern.txt", "pattern.pdf", "report.txt", "changes.txt", "session.json", "finished.png",
                 "toy-before-after.png", "pieces/B_before_after.png", "pieces/B.txt", "follow-along.html"):
        assert name in files, name
    assert "slimmer" in (tmp_path / "changes.txt").read_text(encoding="utf-8")
    assert "eye" in (tmp_path / "pattern.txt").read_text(encoding="utf-8")
    assert "eye" in (tmp_path / "follow-along.html").read_text(encoding="utf-8")
    for L in ("A", "B"):
        pat = parse((tmp_path / "pieces" / f"{L}.txt").read_text(encoding="utf-8"))
        assert not errors(check(pat))
    session = json.loads((tmp_path / "session.json").read_text(encoding="utf-8"))
    studio.use_version("B", 1)
    studio.resume(session)
    st = studio.pieces["B"]
    assert [r.produces() for r in st.now.rows] == saved
    assert [s.label for s in st.now.spots] == ["eye"]
    assert isinstance(Pattern(st.now.rows), Pattern)


# ------------------------------------------------------------------ prepare first, remake, review

def test_prepare_first_then_make_from_it(tmp_path):
    from crochetgen.draft3d import prepare_file

    p = tmp_path / "horns.stl"
    _radial(_horns, sub=4).export(p)
    draft = prepare_file(p, height_cm=8, prepare="none")
    text = draft.describe()
    assert "Pieces the pattern will have" in text and "A " in text and "make 2" in text
    img = draft.picture(160)
    assert img.width > 300 and img.height > 300
    st = Studio.from_draft(draft, effort="quick")
    assert set(st.pieces) == set(draft.letters.values())
    assert st.settings["height_cm"] == 8 and st.settings["prepare"] == "none"


def test_remake_makes_a_new_version_that_undo_takes_back(studio):
    out = studio.remake("b", effort="quick", method="geodesic", why="try the round search")
    st = studio.pieces["B"]
    assert "made again by the generator" in out and st.at == 1 and st.now.why == "try the round search"
    _ok(studio, "B")
    studio.undo("B")
    assert st.at == 0
    with pytest.raises(EditError, match="method"):
        studio.remake("B", method="sideways")


def test_review_ranks_what_to_fix_and_says_what_is_left(studio):
    text = studio.review()
    assert text.startswith("To look at next")
    assert "Not done yet" in text and "save" in text and "no eyes are marked" in text
    studio.edit("A", [{"op": "mark", "label": "eye", "round": 8, "stitch": 3}])
    assert "no eyes are marked" not in studio.review()
