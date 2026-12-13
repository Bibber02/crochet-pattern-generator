"""Calibrate the simulator to one crocheter's yarn, hook, tension and stuffing.

1. ``crochetgen calibrate --make-tests out/`` writes three small test pieces (ball, cone,
   capsule) as patterns and a measurements file to fill in.
2. The crocheter makes them in the yarn and hook they will use, stuffs them as usual, and
   writes down each piece's width and height (or gives a 3D scan of it).
3. ``crochetgen calibrate --measurements out/measurements.json`` finds the simulator settings
   (stuffing stretch, how easily the fabric squashes, shear and bending stiffness, and the real
   height of a round) that make the simulated pieces match, and writes ``calibration.json``.
4. ``crochetgen ami ... --calibration calibration.json`` then uses them.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import simulate as S
from .chart2d import Gauge
from .fabric3d import YarnModel
from .rounds import pattern_from_counts
from .text import write

TEST_PIECES = {
    "ball": [6, 12, 18, 24, 30, 36] + [36] * 6 + [30, 24, 18, 12, 6],
    "cone": [6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 36, 30, 24, 18, 12, 6],
    "capsule": [6, 12, 18, 24] + [24] * 14 + [18, 12, 6],
}


@dataclass
class Calibration:
    gauge: str = "18x20"
    target_strain: float = 0.05
    compression: float = 0.5
    shear: float = S.FABRIC["shear"]
    bend: float = S.FABRIC["bend"]
    row_height_scale: float = 1.0  # real round height / height from the flat swatch
    fitted_error: float | None = None  # mean relative size error on the test pieces after fitting
    yarn_load: float | None = None  # None in classic and older calibration files

    def material(self) -> YarnModel | None:
        return YarnModel(load=self.yarn_load) if self.yarn_load is not None else None

    def gauge_obj(self) -> Gauge:
        g = Gauge.parse(self.gauge)
        return Gauge(g.stitches_per_10cm, g.rows_per_10cm / self.row_height_scale)

    def apply(self) -> None:
        """Make the simulator use these fabric settings (this process)."""
        S.FABRIC.update(shear=self.shear, bend=self.bend)

    @staticmethod
    def load(path: str | Path) -> "Calibration":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return Calibration(**{k: v for k, v in data.items() if k in Calibration.__dataclass_fields__})

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")


def make_tests(out: str | Path, gauge: str = "18x20") -> list[Path]:
    from .pdf import _text_pages

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    text_all = []
    for name, counts in TEST_PIECES.items():
        p = pattern_from_counts(counts, name=f"Calibration {name}")
        t = write(p) + "\nStuff firmly, as you normally would, before closing. Close the last round tightly.\n"
        (out / f"{name}.txt").write_text(t, encoding="utf-8")
        written.append(out / f"{name}.txt")
        text_all.append(t)
    meas = {
        "gauge": gauge,
        "how": "Use the yarn and hook you will use for real pieces. First crochet a flat swatch of sc, at "
               "least 12 x 12 cm, and count stitches and rows across 10 cm: put them in 'gauge' as "
               "stitches x rows. Then make the three pieces, stuff them, and measure each one: width = "
               "widest point across, height = from the magic ring to the closing point, both in cm. "
               "Instead of measuring you can give a 3D scan of the piece as 'scan' (STL/OBJ/PLY).",
        "pieces": {name: {"width_cm": None, "height_cm": None, "scan": None} for name in TEST_PIECES},
    }
    (out / "measurements.json").write_text(json.dumps(meas, indent=2) + "\n", encoding="utf-8")
    written.append(out / "measurements.json")
    pages = _text_pages("Calibration test pieces", "\n\n".join(text_all) + "\n\n" + meas["how"])
    pages[0].save(out / "test-pieces.pdf", save_all=True, append_images=pages[1:], resolution=150)
    written.append(out / "test-pieces.pdf")
    return written


def _measure_scan(path: str | Path) -> tuple[float, float]:
    from .mesh3d import load_surface

    surf, _ = load_surface(path)
    e = surf.extents()
    return float(e[1]), float(e[0])  # width across, height along the long axis


def _sim_size(counts, cal: Calibration) -> tuple[float, float]:
    cal.apply()
    r = S.simulate(pattern_from_counts(counts), cal.gauge_obj(), target_strain=cal.target_strain,
                   compression=cal.compression, material=cal.material())
    rr, z = r.profile()
    return 2 * float(rr.max()), float(np.ptp(z))


def fit(measurements: str | Path, *, log=None, max_evals: int = 120, yarn_model=False) -> Calibration:
    """Settings that make the simulated test pieces match the measured ones (least squares on
    relative width and height errors; Nelder-Mead, since each evaluation is three simulations)."""
    from scipy.optimize import minimize

    say = log or (lambda *_: None)
    saved = dict(S.FABRIC)
    m = json.loads(Path(measurements).read_text(encoding="utf-8"))
    base = Path(measurements).parent
    data = []
    for name, v in m["pieces"].items():
        if name not in TEST_PIECES:
            continue
        if v.get("scan"):
            w, h = _measure_scan(base / v["scan"])
        elif v.get("width_cm") and v.get("height_cm"):
            w, h = float(v["width_cm"]), float(v["height_cm"])
        else:
            continue
        if not (np.isfinite(w) and np.isfinite(h) and min(w, h) > 0):
            raise ValueError(f"{name} needs positive finite dimensions")
        data.append((TEST_PIECES[name], w, h))
    if not data:
        raise ValueError("no measured pieces in the measurements file")
    gauge = m.get("gauge", "18x20")
    if yarn_model:
        # Width and height cannot identify a complete yarn stress-strain
        # curve. Fit only the effective fill load and round height.
        from scipy.optimize import least_squares

        def residual(x):
            cal = Calibration(gauge, yarn_load=float(x[0]), row_height_scale=float(x[1]))
            errors = []
            for counts, width, height in data:
                w, h = _sim_size(counts, cal)
                errors.extend([w / width - 1, h / height - 1])
            say(f"  load {x[0]:.3f}, height factor {x[1]:.3f}, rms {100*np.sqrt(np.mean(np.square(errors))):.2f}%")
            return errors

        try:
            res = least_squares(residual, [YarnModel().load, 1.], bounds=([.1, .7], [10., 1.4]),
                                diff_step=.01, max_nfev=max_evals, xtol=1e-4)
            return Calibration(gauge, yarn_load=float(res.x[0]), row_height_scale=float(res.x[1]),
                               fitted_error=float(np.sqrt(np.mean(res.fun**2))))
        finally:
            S.FABRIC.clear()
            S.FABRIC.update(saved)
    lo = np.array([0.0, 0.1, 0.0, 0.0, 0.7])
    hi = np.array([0.20, 1.0, 1.0, 0.3, 1.4])

    def unpack(x):
        x = np.clip(x, lo, hi)
        return Calibration(gauge, float(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]))

    def loss(x):
        cal = unpack(x)
        err = []
        for counts, w, h in data:
            sw, sh = _sim_size(counts, cal)
            err += [sw / w - 1, sh / h - 1]
        out = float(np.mean(np.square(err))) + 1e-3 * float(np.sum(np.square(np.clip(x, lo, hi) - x)))
        say(f"  {asdict(cal)} -> rms error {np.sqrt(np.mean(np.square(err))) * 100:.1f}%")
        return out

    x0 = np.array([0.05, 0.5, saved["shear"], saved["bend"], 1.0])
    res = minimize(loss, x0, method="Nelder-Mead",
                   options={"maxfev": max_evals, "xatol": 1e-3, "fatol": 1e-6,
                            "initial_simplex": np.vstack([x0] + [x0 + np.eye(5)[i] * s for i, s in
                                                                 enumerate([0.03, 0.2, 0.2, 0.05, 0.1])])})
    cal = unpack(res.x)
    cal.fitted_error = float(np.sqrt(res.fun))
    S.FABRIC.clear()
    S.FABRIC.update(saved)
    return cal
