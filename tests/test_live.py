"""Live progress of the 3D search: snapshots, the shape so far, and stopping early."""
import threading

import numpy as np
import pytest

from crochetgen import live
from crochetgen.app import jobs


def test_without_a_watch_nothing_happens():
    assert live.active() is None and not live.stopped()
    live.simulated(0.1, np.zeros((3, 3)), np.array([[0, 1, 2]]))  # no error, no cost
    live.begin()
    live.expect(10)


def test_stage_changes_and_close_cancel_prior_snapshots():
    snaps = []
    with live.Watch(snaps.append, interval=60) as watch:
        live.begin(piece="Body")
        live.expect(20)
        first = watch._timer
        live.stage("Shaping")
        live.expect(10)
        second = watch._timer
        assert first is not None and first is not second
        assert first.finished.is_set()
    assert second.finished.is_set()
    assert watch._timer is None
    # A timer which was already awake must not deliver to a deleted Qt worker.
    watch._emit_pending()
    assert [s.stage for s in snaps] == ["", "Shaping"]


def test_snapshots_follow_the_search(tmp_path):
    snaps = []
    w = live.Watch(snaps.append, interval=0.0)
    out = jobs.run_3d(jobs.Settings3D(shape="egg", height_cm=6, width_cm=4, effort="quick"), tmp_path, jobs=1, watch=w)
    assert not out.stopped_early and not out.report.startswith("Stopped")
    assert live.active() is None  # closed again
    shaped = [s for s in snaps if s.points is not None]
    assert shaped and snaps[-1].sims > 0
    scores = [s.score for s in shaped]
    assert scores == sorted(scores, reverse=True)  # only ever closer
    assert all(s.triangles.max() < len(s.points) for s in shaped)
    assert any(s.expected for s in snaps)


def test_stop_before_the_search_keeps_a_full_pattern(tmp_path):
    w = live.Watch()
    w.stop()
    out = jobs.run_3d(jobs.Settings3D(shape="sphere", height_cm=6, effort="normal"), tmp_path, jobs=1, watch=w)
    assert out.stopped_early and out.report.startswith("Stopped early")
    assert (tmp_path / "report.txt").read_text(encoding="utf-8").startswith("Stopped early")
    assert out.pattern_text.strip() and out.pdf.exists()


def _egg(path):
    trimesh = pytest.importorskip("trimesh")
    m = trimesh.creation.icosphere(subdivisions=3)
    m.vertices[:, 2] *= 1.3
    m.export(path)
    return str(path)


def test_stop_reaches_helper_processes(tmp_path):
    """With the work spread over processes, their shapes still arrive, and Stop still ends it."""
    first = threading.Event()

    def seen(s):
        if s.points is not None:
            first.set()

    w = live.Watch(seen, interval=0.05)
    threading.Thread(target=lambda: first.wait(120) and w.stop(), daemon=True).start()
    out = jobs.run_3d(jobs.Settings3D(model=_egg(tmp_path / "egg.ply"), height_cm=8, effort="normal"),
                      tmp_path / "out", jobs=2, watch=w)
    assert first.is_set() and out.stopped_early
    assert out.pattern_text.strip()
    # stopped during the first stage: far fewer simulations than a full search
    assert w.snap.sims < 200


def test_view_thins_large_meshes():
    from crochetgen.app.liveview import thin

    trimesh = pytest.importorskip("trimesh")
    m = trimesh.creation.icosphere(subdivisions=5)  # 20480 faces
    V, F = thin(m.vertices, m.faces, 4000)
    assert 500 < len(F) <= 4000 and F.max() < len(V)
    small = trimesh.creation.icosphere(subdivisions=2)
    V2, F2 = thin(small.vertices, small.faces, 4000)
    assert len(F2) == len(small.faces)


def test_progress_in_plain_words():
    from crochetgen.app.liveview import closeness, describe, duration

    s = live.Snapshot(sims=40, expected=400, elapsed=60, score=0.015)
    text = describe(s)
    assert "40 of up to 400" in text and "very close" in text and "Time left: about" in text
    assert "still far off" in closeness(0.2)
    assert duration(30) == "less than a minute" and duration(3700).startswith("about 1 h")
    s.stopping = True
    assert "Stopping" in describe(s)
