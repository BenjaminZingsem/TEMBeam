"""Ideal analytical electrostatic biprism reference field.

The model in this module deliberately represents a well-posed ideal boundary
value problem rather than an empirical TEM biprism calibration.  A perfectly
conducting cylindrical wire of radius ``a`` and voltage ``V`` is concentric
with a grounded cylindrical shield of radius ``R``.  Both conductors are
treated as infinite, so in the vacuum annulus ``a <= r <= R``

``phi(r) = V * log(R / r) / log(R / a)``

and ``E = -grad(phi)``.  The gauge is fixed by ``phi(R) = 0``; consequently
``wire_voltage`` is the wire potential relative to the grounded shield.

An explicitly finite axial validity interval is nevertheless required so a
scene cannot silently treat the no-end-effects approximation as globally
valid.  The interval coordinates are absolute/global coordinates along the
selected wire axis.  This is a user-parameterized analytical reference field,
not a manufacturer-calibrated component model.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from .base import StrictModel
from .units import Length, quantity_type, si_value, u


ElectricPotential = quantity_type("volt", "electric potential")


class IdealCoaxialBiprismField(StrictModel):
    """Static field of an ideal wire in a grounded coaxial shield.

    The wire may run along global ``x`` or global ``y``.  ``center`` is a
    point on its axis, while ``validity_axial_domain`` contains global
    coordinates along that axis.  The analytic continuation outside the
    vacuum annulus or axial interval is available only through the visibly
    non-default ``allow_explicit_extrapolation`` setting.
    """

    type: Literal["ideal_coaxial_biprism"] = "ideal_coaxial_biprism"
    name: str = Field(default="ideal_coaxial_biprism", min_length=1)
    axis: Literal["x", "y"]
    center: tuple[Length, Length, Length] = Field(
        default_factory=lambda: (0.0 * u.m, 0.0 * u.m, 0.0 * u.m)
    )
    wire_radius: Length
    shield_radius: Length
    wire_voltage: ElectricPotential
    validity_axial_domain: tuple[Length, Length]
    outside_validity: Literal["error", "allow_explicit_extrapolation"] = "error"
    approximation: Literal[
        "infinite_cylindrical_wire_in_grounded_coaxial_cylindrical_shield"
    ] = "infinite_cylindrical_wire_in_grounded_coaxial_cylindrical_shield"
    provenance: Literal["user_parameterized_analytical_reference_field"] = (
        "user_parameterized_analytical_reference_field"
    )
    potential_reference: Literal["zero_at_grounded_coaxial_shield"] = (
        "zero_at_grounded_coaxial_shield"
    )
    manufacturer_calibrated: Literal[False] = False
    trajectory_assumption: Literal["none"] = "none"
    evaluation_dtype: Literal["float64"] = "float64"

    @model_validator(mode="after")
    def geometry_and_validity_are_physical(self) -> "IdealCoaxialBiprismField":
        wire_radius_m = si_value(self.wire_radius, "meter")
        shield_radius_m = si_value(self.shield_radius, "meter")
        if wire_radius_m <= 0.0:
            raise ValueError("wire_radius must be positive")
        if shield_radius_m <= wire_radius_m:
            raise ValueError("shield_radius must be greater than wire_radius")
        lower, upper = (si_value(value, "meter") for value in self.validity_axial_domain)
        if lower >= upper:
            raise ValueError("validity_axial_domain must be strictly increasing")
        return self

    @property
    def _axis_index(self) -> int:
        return 0 if self.axis == "x" else 1

    @property
    def _transverse_indices(self) -> tuple[int, int]:
        return (1, 2) if self.axis == "x" else (0, 2)

    def _cylindrical_position_si(self, position_m: np.ndarray) -> tuple[np.ndarray, float]:
        position = np.asarray(position_m, dtype=np.float64)
        if position.shape != (3,) or not np.all(np.isfinite(position)):
            raise ValueError("position_m must be a finite three-vector")

        center = np.asarray([si_value(value, "meter") for value in self.center], dtype=np.float64)
        local = position - center
        first, second = self._transverse_indices
        radius = float(np.hypot(local[first], local[second]))
        wire_radius_m = si_value(self.wire_radius, "meter")
        shield_radius_m = si_value(self.shield_radius, "meter")
        axial_lower, axial_upper = (
            si_value(value, "meter") for value in self.validity_axial_domain
        )
        in_domain = (
            wire_radius_m <= radius <= shield_radius_m
            and axial_lower <= position[self._axis_index] <= axial_upper
        )
        if not in_domain and self.outside_validity == "error":
            raise ValueError(
                "position lies inside the wire conductor, outside the grounded "
                "shield, or outside the declared axial validity domain"
            )
        # Even an explicitly requested analytic continuation cannot define
        # log(R/r) or its gradient on the ideal line singularity.
        if radius == 0.0:
            raise ValueError("the ideal coaxial biprism field is singular on the wire axis")
        return local, radius

    def potential_si(self, position_m: np.ndarray, time_s: float = 0.0) -> float:
        """Return electrostatic potential in volts, with zero at the shield."""

        if not np.isfinite(time_s):
            raise ValueError("time_s must be finite")
        _, radius = self._cylindrical_position_si(position_m)
        wire_radius_m = si_value(self.wire_radius, "meter")
        shield_radius_m = si_value(self.shield_radius, "meter")
        voltage_v = si_value(self.wire_voltage, "volt")
        logarithmic_span = np.log(shield_radius_m / wire_radius_m)
        return float(voltage_v * np.log(shield_radius_m / radius) / logarithmic_span)

    def evaluate_si(self, position_m: np.ndarray, time_s: float) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(E, B)`` in V/m and T; the prescribed magnetic field is zero."""

        if not np.isfinite(time_s):
            raise ValueError("time_s must be finite")
        local, radius = self._cylindrical_position_si(position_m)
        wire_radius_m = si_value(self.wire_radius, "meter")
        shield_radius_m = si_value(self.shield_radius, "meter")
        voltage_v = si_value(self.wire_voltage, "volt")
        radial_coefficient = voltage_v / (
            np.log(shield_radius_m / wire_radius_m) * radius * radius
        )
        electric = np.zeros(3, dtype=np.float64)
        first, second = self._transverse_indices
        electric[first] = radial_coefficient * local[first]
        electric[second] = radial_coefficient * local[second]
        return electric, np.zeros(3, dtype=np.float64)
