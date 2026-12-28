"""Every part that is made gets a line that tells where to sew it on, also one that sits on a copy of a piece."""
from types import SimpleNamespace as NS

import numpy as np

from crochetgen.assembly3d import PieceResult, _sew_line, placements


def _tube(rounds=8, stitches=12):
    """Stitches of a tube along x, 1 cm between rounds."""
    a = 2 * np.pi * np.arange(stitches) / stitches
    V = np.array([[r, 2 * np.cos(t), 2 * np.sin(t)] for r in range(rounds) for t in a])
    return V, [list(range(r * stitches, (r + 1) * stitches)) for r in range(rounds)]


def _piece(letter, members, V, rows):
    sim = NS(rounds=rows, top=None)
    return PieceResult(letter, letter, len(members), members, NS(aligned=V, sim=sim, counts=[len(r) for r in rows]))


def _seat(V, rows, r, s):
    """A small ring round stitch ``s`` of round ``r`` (from 1)."""
    a = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    return V[rows[r - 1][s - 1]] + 0.3 * np.c_[np.cos(a), np.sin(a), 0 * a]


def test_a_part_on_the_second_of_a_pair_is_told_where_to_go():
    """An elephant's pattern said to make two front legs and told where to sew only one: the other sat on the
    second ear."""
    V, rows = _tube()
    # body 0, two ears 1 and 2 on it, a leg 3 on the body and its twin 4 on the second ear
    turn = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])  # the second ear lies another way round
    ears = {1: V + [0, 10, 0], 2: V @ turn.T + [0, -10, 0]}
    moved = {0: np.zeros(3), 1: np.zeros(3), 2: np.array([0.0, 0, 0.5]), 3: np.zeros(3), 4: np.zeros(3)}
    seats = {1: _seat(V, rows, 3, 1), 2: _seat(V, rows, 3, 7), 3: _seat(V, rows, 6, 4), 4: _seat(ears[2], rows, 5, 9)}
    pieces = [NS(index=0, V=V, seat=None, moved=moved[0])] + [
        NS(index=i, V=ears.get(i, V), seat=seats[i], moved=moved[i]) for i in seats]
    results = [_piece("A", [0], V, rows), _piece("B", [1, 2], ears[1], rows), _piece("C", [3, 4], V, rows)]
    split = NS(joins=[NS(parent=p, child=c, loop=None) for p, c in ((0, 1), (0, 2), (2, 4), (0, 3))])
    places = placements(split, results, pieces)
    assert [(p.child, p.nth, p.parent, p.parent_nth) for p in places] == [
        ("B", 1, "A", 0), ("B", 2, "A", 0), ("C", 1, "B", 2), ("C", 2, "A", 0)]
    assert [(p.centre_round, p.centre_stitch) for p in places] == [(3, 1), (3, 7), (5, 9), (6, 4)]
    line = _sew_line(places[2])
    assert line.startswith("Piece C (first): ") and "onto piece B (second), centred on stitch 9 of round 5" in line
    assert "onto piece A, centred" in _sew_line(places[3])
