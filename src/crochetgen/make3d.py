"""One call from a round 3D shape to finished amigurumi files and a report."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .amigurumi import AmiResult, make_amigurumi
from .chart2d import Gauge
from .pdf import MARGIN, PAGE, _fit, _page, _text_pages
from .profile3d import Profile, builtin, profile_from_mesh, read_profile
from .render3d import preview_image, profile_image
from .stitches import Terms
from .text import write

DEFAULT_AMI_GAUGE = Gauge(18, 20)  # tight sc for amigurumi; a starting point, measure your own


@dataclass
class Result3D:
    ami: AmiResult
    pattern_text: str
    report: str
    warnings: list[str]


def load_shape(*, shape: str | None = None, profile: str | Path | None = None, mesh: str | Path | None = None,
               width_cm: float | None = None, height_cm: float | None = None, axis: str = "auto",
               start: str = "bottom") -> tuple[Profile, list[str], str]:
    warnings: list[str] = []
    if sum(x is not None for x in (shape, profile, mesh)) != 1:
        raise ValueError("give exactly one of a shape, a profile file or a mesh file")
    if shape:
        prof, name = builtin(shape, width=width_cm, height=height_cm), shape
    else:
        if profile:
            prof, name = read_profile(profile), Path(profile).stem
        else:
            mp = profile_from_mesh(mesh, axis=axis)
            prof, name = mp.profile, Path(mesh).stem
            warnings += mp.warnings
        if height_cm:
            prof = prof.scaled(height_cm / prof.height)
        elif width_cm:
            prof = prof.scaled(width_cm / (2 * prof.max_radius))
        elif mesh:
            warnings.append("no size given: mesh units were taken as cm")
    if start == "top":
        prof = prof.reversed()
    if not prof.closed and prof.r[0] > 1e-6:
        raise ValueError("the outline must start on the axis, where the magic ring goes")
    return prof, warnings, name


def sharp_rounds(result: AmiResult, angle_deg: float = 50.0) -> list[int]:
    """Rounds where the outline turns sharply (e.g. the edge of a flat base)."""
    r, z = result.sim.profile()
    pr = result.target
    out = []
    n = len(result.counts)
    s_t = pr.s / pr.length
    tang = np.arctan2(np.gradient(pr.z), np.gradient(pr.r))
    for i in range(1, n - 1):
        u = (i + 1) / (n + 1)
        lo, hi = np.searchsorted(s_t, [u - 0.6 / n, u + 0.6 / n])
        lo, hi = max(lo, 0), min(hi, len(tang) - 1)
        if hi > lo:
            turn = np.degrees(np.abs(np.angle(np.exp(1j * (tang[hi] - tang[lo])))))
            if turn > angle_deg:
                out.append(i + 1)
    # keep one round per corner
    return [x for k, x in enumerate(out) if k == 0 or x - out[k - 1] > 1]


def make_3d(*, shape: str | None = None, profile: str | Path | None = None, mesh: str | Path | None = None,
            width_cm: float | None = None, height_cm: float | None = None, gauge: Gauge | None = None,
            terms: Terms = Terms.US, name: str | None = None, axis: str = "auto", start: str = "bottom",
            step: str | int = "auto", iterations: int = 10, target_strain: float = 0.05,
            out_dir: str | Path | None = None) -> Result3D:
    gauge = gauge or DEFAULT_AMI_GAUGE
    prof, warnings, auto_name = load_shape(shape=shape, profile=profile, mesh=mesh, width_cm=width_cm,
                                           height_cm=height_cm, axis=axis, start=start)
    name = name or auto_name
    kw = dict(name=name, terms=terms, iterations=iterations, target_strain=target_strain)
    if step == "auto":
        # Easy-to-follow counts (multiples of 6) unless they cost visible accuracy.
        even = make_amigurumi(prof, gauge, step=6, **kw)
        exact = make_amigurumi(prof, gauge, step=1, **kw)
        ami = even if even.fit.score <= exact.fit.score + 0.02 else exact
        chosen = "multiples of 6" if ami is even else "exact counts (multiples of 6 cost too much accuracy here)"
    else:
        ami = make_amigurumi(prof, gauge, step=int(step), **kw)
        chosen = "multiples of 6" if int(step) == 6 else f"step {step}"
    text = write(ami.pattern)
    sharp = sharp_rounds(ami)
    report = _report(ami, gauge, chosen, sharp, warnings)
    if out_dir is not None:
        _write_files(Path(out_dir), ami, name, text, report)
    return Result3D(ami, text, report, warnings)


def _report(ami: AmiResult, gauge: Gauge, chosen: str, sharp: list[int], warnings: list[str]) -> str:
    t, f = ami.target, ami.fit
    r, z = ami.sim.profile()
    stitches = sum(ami.counts)
    lines = [
        f"Target: {2 * t.max_radius:.1f} cm wide, {t.height:.1f} cm tall, {'closed' if t.closed else 'open top'}",
        f"Gauge: {gauge.stitches_per_10cm:g} stitches x {gauge.rows_per_10cm:g} rounds per 10 cm "
        "(a starting point: measure a swatch in your yarn and pass --gauge)",
        f"Pattern: {len(ami.counts)} rounds, {stitches} stitches, {chosen}",
        "",
        "Simulated stuffed piece vs target:",
        f"  width  {2 * r.max():.1f} cm ({f.width_err * 100:+.1f}%)",
        f"  height {np.ptp(z):.1f} cm ({f.height_err * 100:+.1f}%)",
        f"  outline distance: mean {f.shape_err_mean * 100:.1f}%, worst {f.shape_err_max * 100:.1f}% of the piece's size",
        f"  stitches stretched by stuffing: {ami.sim.mean_strain * 100:.1f}% on average",
        f"  refinement: {len(ami.history)} simulations, score {ami.history[0][1].score:.3f} -> {f.score:.3f} (lower is better)",
    ]
    if sharp:
        lines += ["", "Sharp edges at round(s) " + ", ".join(map(str, sharp)) + ": working those rounds in the back "
                  "loops only gives a crisper edge (the simulator does not model this yet)."]
    if warnings:
        lines += [""] + [f"Note: {w}" for w in warnings]
    lines += ["", "The simulation is a model: real tension and stuffing vary. Test pieces measured against "
              "these numbers will calibrate it."]
    return "\n".join(lines) + "\n"


def _upright(ami: AmiResult) -> np.ndarray:
    x = ami.sim.positions
    c0 = x[ami.sim.bottom]
    end = x[ami.sim.top] if ami.sim.top is not None else x[ami.sim.rounds[-1]].mean(axis=0)
    a = end - c0
    a /= max(np.linalg.norm(a), 1e-12)
    zhat = np.array([0.0, 0.0, 1.0])
    v = np.cross(a, zhat)
    c = float(a @ zhat)
    if np.linalg.norm(v) < 1e-9:
        R = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + vx + vx @ vx / (1 + c)
    return (x - c0) @ R.T


def _write_files(out: Path, ami: AmiResult, name: str, text: str, report: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "pattern.txt").write_text(text, encoding="utf-8")
    (out / "report.txt").write_text(report, encoding="utf-8")
    pos = _upright(ami)
    r, z = ami.sim.profile()
    prof_img = profile_image(ami.target, r, z, title=f"{name}: target vs simulated")
    prev_img = preview_image(pos, ami.sim.triangles)
    prof_img.save(out / "profile.png")
    prev_img.save(out / "preview.png")
    lines = ["# crochetgen simulated shape (cm)"]
    lines += [f"v {a:.5f} {b:.5f} {c:.5f}" for a, b, c in pos]
    lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in ami.sim.triangles]
    (out / "simulated.obj").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # PDF: report with both pictures, then the instructions
    page = _text_pages(name, report, size=16)[0]
    y = MARGIN + 50 + int(16 * 1.45) * (len(report.splitlines()) + 1)
    half = (PAGE[0] - 2 * MARGIN - 20) // 2
    room = PAGE[1] - y - MARGIN
    a = _fit(prof_img, half, room)
    b = _fit(prev_img, half, room)
    page.paste(a, (MARGIN, y))
    page.paste(b, (MARGIN + half + 20, y))
    pages = [page] + _text_pages(f"{name}: instructions", text)
    pages[0].save(out / "pattern.pdf", save_all=True, append_images=pages[1:], resolution=150)
