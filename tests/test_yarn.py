"""Yarn, hook, strands, amounts and colour advice."""
from pathlib import Path

import numpy as np
import pytest

from crochetgen.chart2d import Gauge, Yarn, load_image
from crochetgen.cli import main
from crochetgen.color import color_name
from crochetgen.make2d import detail_thickness, make_2d
from crochetgen.make3d import make_3d
from crochetgen.palette import advice_lines
from crochetgen.yarn import (WEIGHT, YarnSetup, plan_yarn, sc_width_mm, weight_from_label)

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
SCENE = EXAMPLES / "scene.png"


def test_stitch_model_matches_measured_swatches():
    # Interweave: chunky yarn (about 106 m per 100 g), 6 mm hook, 20 x 20 sc = 15.9 x 14.6 cm, 19 g
    plan = plan_yarn(YarnSetup(weight="bulky", hook_mm=6, ball_g=100, ball_m=106, spare_pct=0), "graphgan")
    assert plan.sc_w_mm == pytest.approx(7.9, rel=0.05)
    assert plan.sc_h_mm == pytest.approx(7.3, rel=0.1)
    assert plan.amount(400 * plan.cm_per_unit()).grams == pytest.approx(19, rel=0.1)
    # the old defaults: worsted on 5 mm for a blanket, 3.75 mm for amigurumi
    g = plan_yarn(YarnSetup(weight="worsted", hook_mm=5), "graphgan").gauge
    assert (round(g.stitches_per_10cm), round(g.rows_per_10cm)) == (16, 18)
    g = plan_yarn(YarnSetup(weight="worsted", hook_mm=3.75), "amigurumi").gauge
    assert (round(g.stitches_per_10cm), round(g.rows_per_10cm)) == (18, 20)


def test_hook_recommendation_depends_on_the_piece():
    ami = plan_yarn(YarnSetup(weight="worsted"), "amigurumi")
    blanket = plan_yarn(YarnSetup(weight="worsted"), "graphgan")
    assert "hook" in ami.recommended and ami.hook_mm < blanket.hook_mm
    assert 3.25 <= ami.hook_mm <= 4.0 and 4.5 <= blanket.hook_mm <= 5.5
    assert ami.gap_warning is None and blanket.gap_warning is None
    assert plan_yarn(YarnSetup(weight="dk"), "amigurumi").hook_mm < ami.hook_mm


def test_a_big_hook_warns_about_gaps_sooner_in_cotton():
    wool = plan_yarn(YarnSetup(weight="worsted", fibre="wool", hook_mm=4.0, strands=1), "amigurumi")
    cotton = plan_yarn(YarnSetup(weight="worsted", fibre="cotton", hook_mm=4.0, strands=1), "amigurumi")
    assert wool.gap_warning is None
    assert cotton.gap_warning and "stuffing will show" in cotton.gap_warning and "Cotton" in cotton.gap_warning
    tight = plan_yarn(YarnSetup(weight="bulky", hook_mm=3.0, strands=1), "graphgan")
    assert tight.gap_warning and "hard to work" in tight.gap_warning


def test_strands_for_a_hook_and_for_detail():
    p = plan_yarn(YarnSetup(weight="fingering", hook_mm=5.0), "graphgan")
    assert p.strands >= 2 and "strands" in p.recommended and p.gap_warning is None
    one = plan_yarn(YarnSetup(weight="fingering", strands=1, hook_mm=5.0), "graphgan")
    assert one.gap_warning  # one strand on that hook leaves gaps
    assert plan_yarn(YarnSetup(weight="fingering"), "graphgan", ideal_thickness_mm=2.8).strands == 3
    assert plan_yarn(YarnSetup(weight="worsted"), "graphgan", ideal_thickness_mm=2.8).strands == 1
    # more strands: more yarn per stitch
    two = plan_yarn(YarnSetup(weight="dk", strands=2, hook_mm=5), "graphgan")
    single = plan_yarn(YarnSetup(weight="dk", strands=1, hook_mm=5), "graphgan")
    assert two.cm_per_unit() > 1.9 * single.cm_per_unit()


def test_yarn_from_the_label_and_recommended():
    assert weight_from_label(50, 125).key == "dk"
    assert weight_from_label(100, 190).key == "worsted"
    p = plan_yarn(YarnSetup(ball_g=50, ball_m=125), "graphgan")
    assert p.weight.key == "dk" and p.m_per_g == 2.5 and "weight" not in p.recommended
    rec = plan_yarn(YarnSetup(), "amigurumi", ideal_thickness_mm=WEIGHT["dk"].thickness_mm)
    assert rec.weight.key == "dk" and rec.fibre.key == "cotton"
    assert {"weight", "fibre", "strands", "hook"} <= rec.recommended
    # a hook but no yarn: a yarn that suits the hook
    assert plan_yarn(YarnSetup(hook_mm=3.75), "amigurumi").weight.key == "worsted"


def test_bad_settings_are_plain_messages():
    with pytest.raises(ValueError, match="unknown yarn weight"):
        YarnSetup(weight="medium-ish")
    with pytest.raises(ValueError, match="in mm"):
        YarnSetup(hook_mm=50)


def test_amounts_round_up_to_whole_balls():
    p = plan_yarn(YarnSetup(weight="worsted", hook_mm=5, ball_g=50, spare_pct=10), "graphgan")
    a = p.amount(100 * 100)  # 100 m
    assert a.metres == pytest.approx(110) and a.balls == int(np.ceil(a.grams / 50))


def test_thicker_yarn_for_a_bigger_blanket():
    image = load_image(SCENE)
    small, _ = detail_thickness(image, "graphgan", YarnSetup(), width_cm=40)
    big, why = detail_thickness(image, "graphgan", YarnSetup(), width_cm=200)
    assert big > small and "stitches" in why
    assert detail_thickness(image, "graphgan", YarnSetup(), cols=80) == (None, None)


def test_make_2d_with_yarn_settings(tmp_path):
    res = make_2d(SCENE, "graphgan", width_cm=40, n_colors=4,
                  yarn_setup=YarnSetup(weight="dk", fibre="cotton", hook_mm=4, ball_g=50), out_dir=tmp_path)
    plan = res.yarn_plan
    assert res.chart.gauge == plan.gauge
    assert res.chart.cols == round(400 / plan.sc_w_mm)
    assert "Yarn to buy" in res.report and " g " in res.report and "Hook: 4 mm" in res.report
    assert res.report.index("Yarn and hook") < res.report.index("Technique")
    assert (tmp_path / "pattern.pdf").exists()
    # a measured swatch wins over the estimate
    res = make_2d(SCENE, "graphgan", width_cm=40, n_colors=4, gauge=Gauge(20, 22), yarn_setup=YarnSetup(weight="dk"))
    assert res.chart.gauge == Gauge(20, 22) and "from your swatch" in res.report


def test_c2c_and_filet_amounts():
    c2c = make_2d(SCENE, "c2c", width_cm=60, n_colors=3, yarn_setup=YarnSetup(weight="worsted"))
    assert "tiles in 10 cm" in c2c.report and "Yarn to buy" in c2c.report
    filet = make_2d(SCENE, "filet", width_cm=30, yarn_setup=YarnSetup())
    assert "thread" in filet.report and filet.yarn_plan.fibre.key == "cotton"


def test_colour_advice_from_my_yarns():
    yarns = Yarn.parse_list((EXAMPLES / "yarns.txt").read_text(encoding="utf-8"))
    res = make_2d(SCENE, "graphgan", width_cm=40, n_colors=4, yarns=yarns, yarn_setup=YarnSetup())
    assert "Ideal colours for this piece" in res.report
    assert "Use one more of your yarns: adding Chocolate" in res.report  # the picture has brown in it
    # no own yarns: the chosen colours are the ideal ones, and they are named
    free = make_2d(SCENE, "graphgan", width_cm=40, n_colors=4, yarn_setup=YarnSetup())
    assert "Ideal colours" not in free.report and "blue (#" in free.report


def test_advice_suggests_a_new_yarn():
    lab_red = np.array([0.63, 0.22, 0.13])
    lab_blue = np.array([0.45, -0.03, -0.31])
    lab = np.array([lab_red] * 50 + [lab_blue] * 50)
    lines = advice_lines(lab, [(250, 0, 0)], ["Red"], own_yarns=True)
    assert any("Best yarn to add" in ln and "blue" in ln for ln in lines)


def test_colour_names():
    assert color_name((255, 0, 0)) == "red"
    assert color_name((0, 0, 255)) == "blue"
    assert color_name((255, 255, 255)) == "white"
    assert color_name((139, 69, 19)) == "brown"
    assert color_name((245, 236, 215)) == "cream"
    assert color_name((128, 128, 128)) == "grey"


def test_amigurumi_with_yarn_settings(tmp_path):
    res = make_3d(shape="sphere", height_cm=6, iterations=2, yarn_setup=YarnSetup(weight="dk", fibre="cotton"),
                  out_dir=tmp_path)
    assert "Hook: 3 mm" in res.report and "main colour" in res.report and "(from your yarn and hook)" in res.report
    stitches = sum(res.ami.counts)
    plan = plan_yarn(YarnSetup(weight="dk", fibre="cotton"), "amigurumi")
    grams = plan.amount(stitches * plan.cm_per_unit()).grams
    assert f"{grams:.0f} g" in res.report
    # recommended: a bigger toy gets thicker yarn
    small = make_3d(shape="sphere", height_cm=5, iterations=1, yarn_setup=YarnSetup())
    big = make_3d(shape="sphere", height_cm=25, iterations=1, yarn_setup=YarnSetup())
    th = lambda r: [w for w in WEIGHT.values() if f"Yarn: {w.label}" in r.report][0].thickness_mm  # noqa: E731
    assert th(big) > th(small)


def test_cli_yarn_options(tmp_path, capsys):
    code = main(["chart", str(SCENE), "--width-cm", "30", "--colors", "3", "--yarn", "dk", "--hook", "auto",
                 "--ball", "50:125", "--no-pdf", "--out", str(tmp_path)])
    out = capsys.readouterr().out
    assert code == 0 and "Yarn to buy" in out and "balls of 50 g" in out
    code = main(["chart", str(SCENE), "--width-cm", "30", "--colors", "3", "--no-pdf", "--out", str(tmp_path)])
    assert "Yarn to buy" not in capsys.readouterr().out  # no yarn options: as before


def test_sc_width_grows_with_hook_and_yarn():
    assert sc_width_mm(5, 2.8) > sc_width_mm(4, 2.8) > sc_width_mm(4, 2.2)
