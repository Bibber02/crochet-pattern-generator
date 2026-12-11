"""Milestone 7: the desktop app. The jobs are tested without Qt; the window runs headless."""
from pathlib import Path

import pytest

from crochetgen.app import jobs

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_run_2d_job(tmp_path):
    out = jobs.run_2d(jobs.Settings2D(picture=str(EXAMPLES / "scene.png"), width_cm=30, colors=4), tmp_path)
    assert out.pattern_text.strip() and out.report.strip()
    assert out.pdf and out.pdf.exists()
    assert out.pictures and all(p.exists() for p in out.pictures)


def test_run_3d_shape_job(tmp_path):
    msgs = []
    out = jobs.run_3d(jobs.Settings3D(shape="sphere", height_cm=6, effort="quick"), tmp_path, msgs.append, jobs=1)
    assert "magic ring" in out.pattern_text.lower()
    assert out.pdf and out.pdf.exists()
    assert msgs[0] == "Reading the model" and msgs[-1] == "Done"


def test_bad_yarn_list_is_a_plain_message(tmp_path):
    f = tmp_path / "yarns.txt"
    f.write_text("\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="one yarn per line"):
        jobs.run_2d(jobs.Settings2D(picture=str(EXAMPLES / "scene.png"), yarns_file=str(f)), tmp_path / "o")


def test_friendly_progress():
    assert jobs._friendly("optimizing counts, round 3") .startswith("Fine-tuning")
    assert jobs._friendly("piece body: 24 rounds") == "Making piece body"
