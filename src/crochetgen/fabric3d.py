"""Optional effective stitch mechanics. Distances are in centimetres.

Stiffness is relative to an ordinary vertical stitch link. The defaults
are hypotheses for swatch testing, not measured yarn constants.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from math import isfinite, pi

FIRMNESS = {"light": 0.03, "regular": 0.05, "firm": 0.07}


@dataclass(frozen=True)
class Filling:
    """Fixed amount of compressible fibre, with no suction in slack fabric."""

    loose_cm3: float
    modulus: float  # force / area in the simulator's relative force units

    def __post_init__(self):
        if not (isfinite(self.loose_cm3) and self.loose_cm3 > 0 and isfinite(self.modulus) and self.modulus >= 0):
            raise ValueError("filling needs a positive loose volume and nonnegative modulus")

    def response(self, volume: float) -> tuple[float, float, float]:
        """Stored energy, pressure and -dp/dV. Integrate the inverse-cube
        law from the loose state. A trial crossing zero volume is invalid."""
        if not isfinite(volume) or volume <= 0:
            return float("inf"), 0., 0.
        if volume >= self.loose_cm3 or not self.modulus:
            return 0., 0., 0.
        z = volume / self.loose_cm3
        k = self.modulus
        energy = k * self.loose_cm3 * (1-z)**2 * (2*z + 1) / (2*z*z)
        return energy, k * (z**-3 - 1), 3 * k / (volume * z**3)


@dataclass(frozen=True)
class YarnModel:
    """Directional stiffness and dimensionless strain-hardening coefficients."""

    course: float = 1.2
    tension: float = 12.
    packing: float = 5.
    shear: float = 6.
    fold: float = 2.
    loft: float = 1.4
    load: float = 2.5

    def __post_init__(self):
        if (not all(isfinite(x) and x >= 0 for x in vars(self).values())
                or self.course == 0 or self.loft <= 1 or self.load == 0):
            raise ValueError("invalid fabric settings")

    def filling(self, pattern, gauge, firmness: float, *, closed=True) -> Filling:
        """Estimate one fill quantity from the written pattern before solving.
        This intentionally ignores the target mesh, initial positions and
        continuous surrogate stitch scales used by the optimiser."""
        from .simulate import HEIGHT
        from .stitches import spec

        if not isfinite(firmness) or firmness < 0:
            raise ValueError("firmness must be finite and nonnegative")
        # A circular band of circumference n*w sweeps area (n*w)^2/(4*pi).
        # Partial passes contribute only the fraction of the band they cover.
        radii, steps = [], []
        for row in pattern.rows:
            n = row.produces()
            height = sum(spec(s).produces * HEIGHT.get(s, 1.) for s, _ in row.stitches())
            if row.short:
                height += 2 * row.short.width
            radii.append(n * gauge.stitch_w_cm / (2*pi))
            steps.append(gauge.stitch_h_cm * height / n)
        # A sloping course contributes less axial distance. Estimate its
        # slope with a centred difference. This stays finite even when a
        # sudden count change exceeds the height of a row.
        around = [0., *radii, 0. if closed else radii[-1]]
        volume = 0.
        for i, (r, ds) in enumerate(zip(radii, steps), 1):
            slope = (around[i+1] - around[i-1]) / (2*ds)
            volume += pi * r*r * ds / (1 + slope*slope)**0.5
        radius = max(radii)
        # Scale the nominal load inversely with radius (membrane balance).
        # The firmness setting changes the amount placed inside a given shell.
        ratio = self.loft**3 - 1
        loose = volume * (1 + ratio * firmness / 0.05)**(1/3)
        return Filling(loose, self.load * 0.05 / (radius * ratio) if firmness else 0.)


_material: ContextVar[YarnModel | None] = ContextVar("crochet_material", default=None)


def current_material() -> YarnModel | None:
    return _material.get()


@contextmanager
def use_material(model: YarnModel | None):
    """Keep independent app jobs and nested benchmarks isolated."""
    token = _material.set(model)
    try:
        yield
    finally:
        _material.reset(token)
