"""An arm that leaves the body at an angle: a straight end, sewn on all round, would make it stick straight out."""
import numpy as np
import trimesh

from crochetgen import grow3d, trial
from crochetgen.assembly3d import open_end
from crochetgen.chart2d import Gauge
from crochetgen.geodesic3d import evaluate, target_of
from crochetgen.prepare3d import find_pieces, prepare
from crochetgen.stitches import Terms
from tests.test_whole_body import _egg, _limb

G = Gauge(20, 22)


def _angle(r) -> float:
    """Degrees between where the sewn arm ``r`` points and where it points in the model."""
    tip, rim = r.aligned[r.sim.bottom], r.aligned[r.sim.rounds[-1]].mean(axis=0)
    a, b = tip - rim, target_of(r).start - r.plan.points[-1].mean(axis=0)
    return float(np.degrees(np.arccos(a @ b / np.linalg.norm(a) / np.linalg.norm(b))))


def test_end_is_slanted_so_that_the_arm_points_down(tmp_path, monkeypatch):
    path = tmp_path / "arms.stl"
    trimesh.util.concatenate([_egg(), _limb([2.6, 0, 0.5], [5.2, 0, -1.8], 0.9),
                              _limb([-2.6, 0, 0.5], [-5.2, 0, -1.8], 0.9)]).export(path)
    split = find_pieces(prepare(path, G, height_cm=15, smooth="some"), G)
    j = split.joins[0]
    arm, body = split.pieces[j.child], split.pieces[j.parent].surf
    open_end(arm, j.child_level)
    arm.surf.onto = body.V, body.F
    plain = grow3d.row_by_row(arm.surf, G, seed=arm.tip, jobs=1)
    monkeypatch.setattr(trial, "WEDGE", True)
    cut = grow3d.row_by_row(arm.surf, G, seed=arm.tip, jobs=1)
    plain.gauge = cut.gauge = G
    straight = evaluate(target_of(plain), plain.plan, sewn=True, flat=0.0, name="arm", terms=Terms.US,
                        spacing="uniform", step=1, target_strain=0.05, compression=0.5)
    straight.gauge = G
    print(_angle(straight), _angle(cut), cut.plan.keys[-3:], cut.plan.turns, plain.counts, cut.counts)
    assert _angle(straight) > 20
    assert _angle(cut) < 10
    # the arm itself stays as it was: only its last rounds are different
    n = len(cut.counts) - 6
    assert cut.counts[:n] == plain.counts[:n] and cut.plan.keys[:n - 1] == plain.plan.keys[:n - 1]
