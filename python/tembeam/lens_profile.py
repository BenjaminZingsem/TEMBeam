"""One-dimensional Glaser profile calibration, independent of transport.

The cutoff is measured in units of the underlying Glaser scale, not the
half-width after truncation. All integrals use increasing global z.
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import ConfigDict, Field, model_validator

from .base import StrictModel
from .units import Length, MagneticFluxDensity, si_value, u


Match = Literal["peak", "integral", "squared-integral"]


def _shape(c: float | None) -> tuple[float, float, float]:
    """HWHM, integral and squared integral for unit scale and peak."""
    if c is None:
        return 1.0, math.pi, math.pi / 2

    # f(x) = (1 - (x/c)^2)/(1 + x^2) for |x| < c, zero otherwise.
    half = c / math.hypot(c, math.sqrt(2))
    if c < 0.5:
        # The closed form subtracts nearly equal large terms for small c.
        # Integrate the power series in x = c*t, t in [-1,1]. At c < 1/2
        # 32 terms leave a truncation error below double precision.
        area = power = 0.0
        for n in reversed(range(32)):
            k = 2 * n + 1
            area = 4 / (k * (k + 2)) - c * c * area
            power = 16 * (n + 1) / (k * (k + 2) * (k + 4)) - c * c * power
        return half, c * area, c * power

    # Integrate f(x) = (1 + t^2)/(1 + x^2) - t^2 and its square.
    t = 1 / c
    a = (1 + t * t) * math.atan(c)
    return half, 2 * (a - t), (1 - 3 * t * t) * a + t * (1 + 3 * t * t)


class GlaserProfile(StrictModel):
    """Signed axial Bz profile on x=y=0. This is not a simulation field.

    The scale a sets x=(z-center_z)/a. A finite cutoff c subtracts the
    boundary value of the Glaser bell and restores the central peak, so
    HWHM refers to that normalized shape, even when the lens is off.
    """

    model_config = ConfigDict(frozen=True)
    peak: MagneticFluxDensity
    center_z: Length
    width: Length
    width_kind: Literal["scale", "hwhm"]
    cutoff_scales: float | None = Field(default=None, gt=0, strict=True, allow_inf_nan=False)

    def _lengths(self) -> tuple[float, float, float, float]:
        half, area, power = _shape(self.cutoff_scales)
        width = si_value(self.width, "m")
        scale = width if self.width_kind == "scale" else width / half
        return scale, scale * half, scale * area, scale * power

    @model_validator(mode="after")
    def _check(self) -> "GlaserProfile":
        peak = si_value(self.peak, "T")
        z = si_value(self.center_z, "m")
        scale, half, area, power = self._lengths()
        if not all(math.isfinite(x) and x > 0 for x in (scale, half, area, power)):
            raise ValueError("width must be positive with representable SI dimensions")
        if not math.isfinite(z) or not math.isfinite(peak):
            raise ValueError("peak and center_z must be finite in SI units")
        if peak and not all(math.isfinite(x) and x != 0 for x in (peak * area, peak * power * peak)):
            raise ValueError("profile moments out of floating-point range")
        if self.cutoff_scales is not None:
            span = self.cutoff_scales * scale
            if not -math.inf < z - span < z < z + span < math.inf:
                raise ValueError("support edges must be distinct and finite in metres")
        return self

    def audit(self) -> dict:
        """Return JSON-compatible metadata and whole-axis moments in SI."""
        scale, half, area, power = self._lengths()
        peak, z = si_value(self.peak, "T"), si_value(self.center_z, "m")
        c = self.cutoff_scales
        return {
            "profile": "glaser_full" if c is None else "glaser_edge_subtracted",
            "axis": "Bz on global x=y=0, increasing z",
            "normalization": "signed central peak",
            "center_z_m": z,
            "peak_T": peak,
            "width_kind": self.width_kind,
            "scale_m": scale,
            "hwhm_m": half,
            "cutoff_scales": c,
            "support_z_m": None if c is None else [z - c * scale, z + c * scale],
            "integral_T_m": peak * area,
            "squared_integral_T2_m": peak * power * peak,
            "validity": (
                "Isolated on-axis model only; no off-axis validity or transport implied."
                + (" Finite profile has derivative jumps at the edges." if c is not None else "")
            ),
        }

    def convert(self, cutoff_scales: float | None, match: Match = "peak") -> "GlaserProfile":
        """Preserve centre, supplied width, polarity and one calibration quantity.

        A target of None selects the unbounded profile. Squared integral
        matching retains the input polarity; the moment alone has no sign.
        """
        shape = dict(center_z=self.center_z, width=self.width,
                     width_kind=self.width_kind, cutoff_scales=cutoff_scales)
        target = GlaserProfile(peak="0 T", **shape)
        peak = si_value(self.peak, "T")
        _, _, area, power = self._lengths()
        _, _, new_area, new_power = target._lengths()
        if match == "integral":
            new_peak = peak * area / new_area
        elif match == "squared-integral":
            # Take roots separately; the ratio of squared moments may overflow.
            magnitude = math.sqrt(peak * power * peak) / math.sqrt(new_power)
            new_peak = math.copysign(magnitude, peak)
        elif match == "peak":
            new_peak = peak
        else:
            raise ValueError("match must be peak, integral or squared-integral")
        if not math.isfinite(new_peak) or (peak and new_peak == 0):
            raise ValueError("target peak out of floating-point range")
        return GlaserProfile(peak=new_peak * u.T, **shape)
