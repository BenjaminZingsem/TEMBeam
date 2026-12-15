"""Ideal static, current-free transverse magnetic multipoles.

This module deliberately contains a field primitive rather than an empirical
component model.  It makes no claim about a manufacturer's pole geometry,
coil excitation, fringe field, saturation, hysteresis, or calibration.
Particle tracking remains fully three-dimensional; only the prescribed field
is the ideal two-dimensional, z-invariant approximation.

The normal-multipole convention in the element's pole frame is

``B_y + i B_x = G_n (x + i y)**(n - 1)``.

Here ``n=1, 2, 3, 4`` denotes dipole, quadrupole, hexapole, and octupole,
respectively, and ``G_n`` has units ``T / m**(n - 1)``.  Equivalently, the
magnetic-flux scalar potential is

``Phi_B = -(G_n / n) Im((x + i y)**n)`` and ``B = -grad(Phi_B)``.

The potential is harmonic, so the model obeys both ``div(B)=0`` and
``curl(B)=0`` exactly in its declared current-free validity domain.  The
orientation rotates the pole-frame +x axis counter-clockwise toward the
declared frame's +y axis when viewed from +z.  Inputs and returned vector
components are both expressed in ``field_coordinate_frame``; a component
compiler is responsible for transforming a ``component_local`` field into a
global simulation frame.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

import numpy as np
import pint
from pydantic import (
    BeforeValidator,
    Field,
    PlainSerializer,
    WithJsonSchema,
    model_validator,
)

from .base import StrictModel
from .units import Angle, Length, Quantity, si_value, u


def _parse_explicit_strength(value: Any) -> Quantity:
    """Parse a scalar quantity while rejecting unitless public inputs."""

    if isinstance(value, Quantity):
        quantity = value
    elif isinstance(value, str):
        try:
            quantity = u.Quantity(value)
        except (pint.PintError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid multipole strength: {value!r}") from exc
    elif isinstance(value, dict):
        if set(value) != {"value", "unit"}:
            raise ValueError("strength objects require exactly 'value' and 'unit'")
        magnitude = value["value"]
        unit = value["unit"]
        if isinstance(magnitude, bool) or not isinstance(magnitude, (int, float)):
            raise ValueError("strength value must be a number")
        if not isinstance(unit, str) or not unit.strip():
            raise ValueError("strength unit must be a non-empty string")
        try:
            quantity = u.Quantity(magnitude, unit)
        except (pint.PintError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid multipole strength unit: {unit!r}") from exc
    else:
        raise ValueError(
            "multipole strength requires an explicit unit; "
            f"bare value {value!r} is invalid"
        )

    if np.ndim(quantity.magnitude) != 0:
        raise ValueError("multipole strength must be scalar")
    if not np.isfinite(float(quantity.magnitude)):
        raise ValueError("multipole strength must be finite")
    return quantity


def _serialize_strength(value: Quantity) -> dict[str, float | str]:
    return {"value": float(value.magnitude), "unit": f"{value.units:~}"}


MultipoleStrength = Annotated[
    Quantity,
    BeforeValidator(_parse_explicit_strength),
    PlainSerializer(_serialize_strength, return_type=dict),
    WithJsonSchema(
        {
            "oneOf": [
                {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["value", "unit"],
                    "properties": {
                        "value": {"type": "number"},
                        "unit": {"type": "string", "minLength": 1},
                    },
                },
                {"type": "string", "minLength": 2},
            ],
            "description": (
                "Normal multipole coefficient; units must be compatible with "
                "T / m**(order - 1). Bare numbers are invalid."
            ),
            "x-tembeam-order-dependent-unit": "tesla / meter ** (order - 1)",
        }
    ),
]


class IdealMagneticMultipoleField(StrictModel):
    """Ideal z-invariant magnetic multipole in a declared Cartesian frame.

    ``center`` and ``orientation`` are expressed in
    ``field_coordinate_frame``.  The validity axial interval contains
    coordinates relative to ``center[2]``; both interval endpoints and the
    radial boundary are inclusive.  Outside-domain evaluation is a hard error
    unless the caller opts into the visibly named extrapolation policy.

    The field is static and has ``B_z = 0``.  That restriction applies to the
    field representation only: its three-component Lorentz force may be used
    with unconstrained 3D particle position and momentum.
    """

    type: Literal["ideal_magnetic_multipole"] = "ideal_magnetic_multipole"
    name: str = Field(default="ideal_magnetic_multipole", min_length=1)
    order: int = Field(strict=True, ge=1)
    strength: MultipoleStrength
    center: tuple[Length, Length, Length]
    orientation: Angle
    field_coordinate_frame: Literal["global", "component_local"]
    validity_radius: Length
    validity_axial_domain: tuple[Length, Length]
    outside_validity: Literal["error", "allow_explicit_extrapolation"] = "error"

    approximation: Literal["ideal_z_invariant_current_free_2d_magnetic_multipole"] = (
        "ideal_z_invariant_current_free_2d_magnetic_multipole"
    )
    convention: Literal["B_y_plus_i_B_x_equals_G_n_times_x_plus_i_y_power_n_minus_1"] = (
        "B_y_plus_i_B_x_equals_G_n_times_x_plus_i_y_power_n_minus_1"
    )
    provenance: Literal["user_configured_analytical_model"] = (
        "user_configured_analytical_model"
    )
    calibrated_geometry: Literal[False] = False
    manufacturer_claim: Literal[False] = False
    trajectory_assumption: Literal["none"] = "none"
    time_dependence: Literal["static"] = "static"
    evaluation_dtype: Literal["float64"] = "float64"

    @model_validator(mode="after")
    def units_and_validity_are_physical(self) -> "IdealMagneticMultipoleField":
        expected_unit = u.tesla / u.meter ** (self.order - 1)
        try:
            self.strength.to(expected_unit)
        except pint.DimensionalityError as exc:
            raise ValueError(
                "strength for multipole order "
                f"{self.order} must be compatible with {expected_unit:~}, "
                f"got {self.strength.units:~}"
            ) from exc

        if si_value(self.validity_radius, "meter") <= 0.0:
            raise ValueError("validity_radius must be positive")
        lower, upper = (
            si_value(value, "meter") for value in self.validity_axial_domain
        )
        if lower >= upper:
            raise ValueError("validity_axial_domain must be strictly increasing")
        return self

    @property
    def family(self) -> str:
        """Return the conventional name for common orders."""

        return {
            1: "dipole",
            2: "quadrupole",
            3: "hexapole",
            4: "octupole",
        }.get(self.order, f"{2 * self.order}-pole")

    def strength_si(self) -> float:
        """Return ``G_n`` in ``T / m**(order - 1)``."""

        unit = u.tesla / u.meter ** (self.order - 1)
        return float(self.strength.to(unit).magnitude)

    def _local_position_and_rotation_si(
        self, position_m: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        position = np.asarray(position_m, dtype=np.float64)
        if position.shape != (3,) or not np.all(np.isfinite(position)):
            raise ValueError("position_m must be a finite three-vector")

        center = np.asarray(
            [si_value(value, "meter") for value in self.center], dtype=np.float64
        )
        displacement = position - center
        angle = si_value(self.orientation, "radian")
        cosine = float(np.cos(angle))
        sine = float(np.sin(angle))
        rotation = np.asarray(
            ((cosine, -sine, 0.0), (sine, cosine, 0.0), (0.0, 0.0, 1.0)),
            dtype=np.float64,
        )
        local = rotation.T @ displacement

        radius = float(np.hypot(local[0], local[1]))
        lower, upper = (
            si_value(value, "meter") for value in self.validity_axial_domain
        )
        in_domain = (
            radius <= si_value(self.validity_radius, "meter")
            and lower <= local[2] <= upper
        )
        if not in_domain and self.outside_validity == "error":
            raise ValueError(
                "position lies outside the declared multipole validity "
                "radius/axial domain"
            )
        return local, rotation

    def evaluate_si(
        self, position_m: np.ndarray, time_s: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return electric and magnetic fields in SI units and the declared frame."""

        if np.ndim(time_s) != 0 or not np.isfinite(float(time_s)):
            raise ValueError("time_s must be finite")
        local, rotation = self._local_position_and_rotation_si(position_m)
        coordinate = complex(float(local[0]), float(local[1]))
        complex_field = self.strength_si() * coordinate ** (self.order - 1)
        magnetic_local = np.asarray(
            (complex_field.imag, complex_field.real, 0.0), dtype=np.float64
        )
        magnetic = rotation @ magnetic_local
        if not np.all(np.isfinite(magnetic)):
            raise FloatingPointError("multipole evaluation produced a non-finite field")
        return np.zeros(3, dtype=np.float64), magnetic

    def magnetic_jacobian_si(self, position_m: np.ndarray) -> np.ndarray:
        """Return the analytic Jacobian ``d B_i / d x_j`` in SI units.

        The returned matrix is symmetric (zero curl) and traceless (zero
        divergence), apart from roundoff in the two frame rotations.
        """

        local, rotation = self._local_position_and_rotation_si(position_m)
        if self.order == 1:
            derivative = 0.0j
        else:
            coordinate = complex(float(local[0]), float(local[1]))
            derivative = (
                self.strength_si()
                * (self.order - 1)
                * coordinate ** (self.order - 2)
            )
        real = float(derivative.real)
        imaginary = float(derivative.imag)
        local_jacobian = np.asarray(
            (
                (imaginary, real, 0.0),
                (real, -imaginary, 0.0),
                (0.0, 0.0, 0.0),
            ),
            dtype=np.float64,
        )
        jacobian = rotation @ local_jacobian @ rotation.T
        if not np.all(np.isfinite(jacobian)):
            raise FloatingPointError("multipole derivative produced a non-finite value")
        return jacobian
