"""Analytical field models supported by the executable reference backend.

The round-lens model in this module is a *field* approximation near the
optical axis.  It does not make a paraxial approximation to particle motion;
the tracker remains free to integrate arbitrary three-dimensional momentum.
"""

from __future__ import annotations

from typing import Annotated, Literal

import numpy as np
from pydantic import AliasChoices, Field, model_validator

from .base import StrictModel
from .biprism_fields import IdealCoaxialBiprismField
from .electrostatic_gap import IdealParallelPlateGapField
from .fieldmaps import RectilinearFieldMap
from .multipoles import IdealMagneticMultipoleField
from .units import (
    ElectricFieldStrength,
    Length,
    MagneticFluxDensity,
    quantity_type,
    si_value,
    u,
)


ElectricPotential = quantity_type("volt", "electric potential")


class UniformField(StrictModel):
    type: Literal["uniform"] = "uniform"
    name: str = Field(default="uniform_field", min_length=1)
    approximation: Literal["exact_prescribed_uniform_field"] = "exact_prescribed_uniform_field"
    provenance: Literal["user_configured_analytical_model"] = "user_configured_analytical_model"
    electric: tuple[ElectricFieldStrength, ElectricFieldStrength, ElectricFieldStrength] = Field(
        default_factory=lambda: (0.0 * u.V / u.m, 0.0 * u.V / u.m, 0.0 * u.V / u.m),
        validation_alias=AliasChoices("electric", "E"),
    )
    magnetic: tuple[MagneticFluxDensity, MagneticFluxDensity, MagneticFluxDensity] = Field(
        default_factory=lambda: (0.0 * u.T, 0.0 * u.T, 0.0 * u.T),
        validation_alias=AliasChoices("magnetic", "B"),
    )

    def evaluate_si(self, position_m: np.ndarray, time_s: float) -> tuple[np.ndarray, np.ndarray]:
        del position_m, time_s
        electric = np.asarray([si_value(v, "volt / meter") for v in self.electric], dtype=np.float64)
        magnetic = np.asarray([si_value(v, "tesla") for v in self.magnetic], dtype=np.float64)
        return electric, magnetic


class GlaserRoundLensField(StrictModel):
    """Third-order near-axis source-free magnetic round-lens field.

    The prescribed on-axis profile is the Glaser bell

    ``B0(z) = peak / (1 + ((z - center_z) / characteristic_length)**2)``.

    In a rotationally symmetric, current-free beam region the retained terms
    from the axial field expansion are

    ``B_r = -r/2 B0' + r**3/16 B0'''`` and
    ``B_z = B0 - r**2/4 B0''``.

    They satisfy ``div(B)=0`` exactly at the retained orders and cancel the
    azimuthal curl through order ``r``; the first curl residual is order
    ``r**3 B0''''``. ``validity_radius`` and ``validity_axial_domain`` are
    therefore mandatory scientific claims, not inferred tolerances.

    This is a near-axis expansion of the field, not a paraxial trajectory
    model.  It is suitable as a generic round-lens reference field and does
    not claim to reproduce a particular pole-piece geometry.
    """

    type: Literal["glaser_round_lens"] = "glaser_round_lens"
    name: str = Field(default="glaser_round_lens", min_length=1)
    peak_magnetic_field: MagneticFluxDensity
    center: tuple[Length, Length, Length] = Field(
        default_factory=lambda: (0.0 * u.m, 0.0 * u.m, 0.0 * u.m)
    )
    characteristic_length: Length
    validity_radius: Length
    validity_axial_domain: tuple[Length, Length]
    outside_validity: Literal["error", "allow_explicit_extrapolation"] = "error"
    approximation: Literal[
        "third_order_near_axis_source_free_expansion_of_glaser_axial_field"
    ] = "third_order_near_axis_source_free_expansion_of_glaser_axial_field"
    provenance: Literal[
        "analytical_glaser_profile_user_parameters"
    ] = "analytical_glaser_profile_user_parameters"
    trajectory_assumption: Literal["none"] = "none"
    evaluation_dtype: Literal["float64"] = "float64"

    @model_validator(mode="after")
    def validity_metadata_is_physical(self) -> "GlaserRoundLensField":
        if si_value(self.characteristic_length, "meter") <= 0.0:
            raise ValueError("characteristic_length must be positive")
        if si_value(self.validity_radius, "meter") <= 0.0:
            raise ValueError("validity_radius must be positive")
        lower, upper = (si_value(value, "meter") for value in self.validity_axial_domain)
        if lower >= upper:
            raise ValueError("validity_axial_domain must be strictly increasing")
        return self

    def axial_field_derivatives_si(self, z_m: float) -> tuple[float, float, float, float, float]:
        """Return ``B0`` and its first four axial derivatives in SI units."""

        if not np.isfinite(z_m):
            raise ValueError("z_m must be finite")
        center_z = si_value(self.center[2], "meter")
        length = si_value(self.characteristic_length, "meter")
        peak = si_value(self.peak_magnetic_field, "tesla")
        scaled_z = (float(z_m) - center_z) / length
        denominator = 1.0 + scaled_z * scaled_z
        axial = peak / denominator
        first = -2.0 * peak * scaled_z / (length * denominator**2)
        second = peak * (-2.0 + 6.0 * scaled_z**2) / (length**2 * denominator**3)
        third = (
            24.0
            * peak
            * scaled_z
            * (1.0 - scaled_z**2)
            / (length**3 * denominator**4)
        )
        fourth = (
            24.0
            * peak
            * (1.0 - 10.0 * scaled_z**2 + 5.0 * scaled_z**4)
            / (length**4 * denominator**5)
        )
        return tuple(float(value) for value in (axial, first, second, third, fourth))

    def axial_field_and_derivative_si(self, z_m: float) -> tuple[float, float]:
        """Compatibility helper returning the on-axis field and first derivative."""

        axial, first, _, _, _ = self.axial_field_derivatives_si(z_m)
        return axial, first

    def evaluate_si(self, position_m: np.ndarray, time_s: float) -> tuple[np.ndarray, np.ndarray]:
        del time_s
        position = np.asarray(position_m, dtype=np.float64)
        if position.shape != (3,) or not np.all(np.isfinite(position)):
            raise ValueError("position_m must be a finite three-vector")

        center = np.asarray([si_value(value, "meter") for value in self.center], dtype=np.float64)
        local = position - center
        radius = float(np.hypot(local[0], local[1]))
        axial_lower, axial_upper = (
            si_value(value, "meter") for value in self.validity_axial_domain
        )
        in_domain = (
            radius <= si_value(self.validity_radius, "meter")
            and axial_lower <= position[2] <= axial_upper
        )
        if not in_domain and self.outside_validity == "error":
            raise ValueError(
                "position lies outside the declared round-lens validity radius/axial domain"
            )

        axial, first, second, third, _ = self.axial_field_derivatives_si(float(position[2]))
        # The cylindrical expansion is written directly in Cartesian form so
        # the axis needs no branch and rotational symmetry is preserved.
        radial_factor = -0.5 * first + 0.0625 * radius * radius * third
        magnetic = np.asarray(
            (
                local[0] * radial_factor,
                local[1] * radial_factor,
                axial - 0.25 * radius * radius * second,
            ),
            dtype=np.float64,
        )
        return np.zeros(3, dtype=np.float64), magnetic


class GaussianElectrostaticRoundLensField(StrictModel):
    """Manufactured near-axis electrostatic round-lens test field.

    For cylindrical radius ``r`` and a Gaussian on-axis potential

    ``phi0(z) = peak_potential * exp(-((z - center_z) / characteristic_length)**2)``,

    this model retains the axisymmetric Laplace expansion through quadratic
    order in radius:

    ``phi(r,z) = phi0(z) - r**2/4 * phi0''(z)``.

    Consequently ``laplacian(phi) = -r**2/4 * phi0''''(z)``: Laplace's
    equation is satisfied through order ``r**0``, and the first omitted
    residual is explicitly order ``r**2``.  The field returned here is the
    exact analytic negative gradient of this *truncated potential*,

    ``E_r = r/2 * phi0''`` and
    ``E_z = -phi0' + r**2/4 * phi0'''``.

    This is a manufactured verification field.  It is not calibrated to an
    electrode geometry, and its near-axis field approximation does not impose
    a paraxial approximation on particle trajectories.
    """

    type: Literal["gaussian_electrostatic_round_lens"] = (
        "gaussian_electrostatic_round_lens"
    )
    name: str = Field(default="gaussian_electrostatic_round_lens", min_length=1)
    peak_potential: ElectricPotential
    center: tuple[Length, Length, Length] = Field(
        default_factory=lambda: (0.0 * u.m, 0.0 * u.m, 0.0 * u.m)
    )
    characteristic_length: Length
    validity_radius: Length
    validity_axial_domain: tuple[Length, Length]
    outside_validity: Literal["error", "allow_explicit_extrapolation"] = "error"
    approximation: Literal[
        "quadratic_radial_near_axis_laplace_expansion_of_gaussian_axial_potential"
    ] = "quadratic_radial_near_axis_laplace_expansion_of_gaussian_axial_potential"
    provenance: Literal["manufactured_analytical_verification_field"] = (
        "manufactured_analytical_verification_field"
    )
    potential_reference: Literal["zero_as_absolute_z_tends_to_infinity"] = (
        "zero_as_absolute_z_tends_to_infinity"
    )
    calibrated_geometry: Literal[False] = False
    trajectory_assumption: Literal["none"] = "none"
    evaluation_dtype: Literal["float64"] = "float64"

    @model_validator(mode="after")
    def validity_metadata_is_physical(self) -> "GaussianElectrostaticRoundLensField":
        if si_value(self.characteristic_length, "meter") <= 0.0:
            raise ValueError("characteristic_length must be positive")
        if si_value(self.validity_radius, "meter") <= 0.0:
            raise ValueError("validity_radius must be positive")
        lower, upper = (si_value(value, "meter") for value in self.validity_axial_domain)
        if lower >= upper:
            raise ValueError("validity_axial_domain must be strictly increasing")
        return self

    def axial_potential_derivatives_si(
        self, z_m: float
    ) -> tuple[float, float, float, float, float]:
        """Return ``phi0`` and its first four axial derivatives in SI units."""

        if not np.isfinite(z_m):
            raise ValueError("z_m must be finite")
        center_z = si_value(self.center[2], "meter")
        length = si_value(self.characteristic_length, "meter")
        peak = si_value(self.peak_potential, "volt")
        scaled_z = (float(z_m) - center_z) / length
        axial_potential = peak * np.exp(-(scaled_z * scaled_z))
        first = (-2.0 * scaled_z / length) * axial_potential
        second = ((4.0 * scaled_z * scaled_z - 2.0) / (length * length)) * axial_potential
        third = (
            (12.0 * scaled_z - 8.0 * scaled_z**3) / (length**3)
        ) * axial_potential
        fourth = (
            (16.0 * scaled_z**4 - 48.0 * scaled_z * scaled_z + 12.0)
            / (length**4)
        ) * axial_potential
        return (
            float(axial_potential),
            float(first),
            float(second),
            float(third),
            float(fourth),
        )

    def _local_position_si(self, position_m: np.ndarray) -> tuple[np.ndarray, float]:
        position = np.asarray(position_m, dtype=np.float64)
        if position.shape != (3,) or not np.all(np.isfinite(position)):
            raise ValueError("position_m must be a finite three-vector")
        center = np.asarray([si_value(value, "meter") for value in self.center], dtype=np.float64)
        local = position - center
        radius_squared = float(local[0] * local[0] + local[1] * local[1])
        axial_lower, axial_upper = (
            si_value(value, "meter") for value in self.validity_axial_domain
        )
        in_domain = (
            radius_squared <= si_value(self.validity_radius, "meter") ** 2
            and axial_lower <= position[2] <= axial_upper
        )
        if not in_domain and self.outside_validity == "error":
            raise ValueError(
                "position lies outside the declared electrostatic-lens validity "
                "radius/axial domain"
            )
        return local, radius_squared

    def potential_si(self, position_m: np.ndarray, time_s: float = 0.0) -> float:
        """Evaluate the truncated scalar potential in volts."""

        del time_s
        local, radius_squared = self._local_position_si(position_m)
        axial, _, second, _, _ = self.axial_potential_derivatives_si(
            float(local[2] + si_value(self.center[2], "meter"))
        )
        return axial - 0.25 * radius_squared * second

    def evaluate_si(self, position_m: np.ndarray, time_s: float) -> tuple[np.ndarray, np.ndarray]:
        del time_s
        local, radius_squared = self._local_position_si(position_m)
        global_z = float(local[2] + si_value(self.center[2], "meter"))
        _, first, second, third, _ = self.axial_potential_derivatives_si(global_z)
        electric = np.asarray(
            (
                0.5 * local[0] * second,
                0.5 * local[1] * second,
                -first + 0.25 * radius_squared * third,
            ),
            dtype=np.float64,
        )
        return electric, np.zeros(3, dtype=np.float64)


# Compatibility spelling for callers interested in the physical component
# rather than the particular axial-profile family.
RoundLensField = GlaserRoundLensField


FieldModel = Annotated[
    UniformField
    | GlaserRoundLensField
    | GaussianElectrostaticRoundLensField
    | IdealParallelPlateGapField
    | IdealCoaxialBiprismField
    | IdealMagneticMultipoleField
    | RectilinearFieldMap,
    Field(discriminator="type"),
]
