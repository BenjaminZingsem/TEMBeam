"""Compile declarative component/field links into a strict runtime program.

The canonical scene deliberately keeps fields and physical components separate.
This module is the narrow boundary that gives an executable meaning to a safe
subset of those links.  Existing analytical fields and rectilinear maps
declare global coordinates, so component transforms are normalized as
placement provenance but are deliberately *not* applied during field
sampling.  Applying them would double-translate existing lens centers and
silently reinterpret map axes.  Local field placement remains blocked until
the canonical binding declares an explicit coordinate frame.

Direct, static :class:`~tembeam.components.FieldRegion` bindings compile.
Selected physical components may additionally bind a compatible analytical
field under the explicit
``effective_prescribed_field_at_constant_drive`` contract: the field is
already effective at one matching constant current or voltage and is never
scaled.  The v4 descriptor preserves the physical component geometry and
drive in canonical SI units so a deserializer can re-check the exact
component/field agreement.  It also supports one deliberately narrow response
adapter: a validated static piecewise-linear current-to-dipole-strength
calibration for a magnetic deflector.  Varying drives and arbitrary response
maps remain blocked.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from typing import Annotated, Any, Literal, cast

import numpy as np
from pydantic import Field, FiniteFloat, model_validator

from .base import StrictModel
from .biprism_fields import IdealCoaxialBiprismField
from .components import (
    EFFECTIVE_PRESCRIBED_FIELD_APPROXIMATION,
    Biprism,
    ElectrostaticAccelerator,
    ElectrostaticLens,
    EffectivePrescribedFieldBinding,
    FieldRegion,
    MagneticDeflector,
    MagneticRoundLens,
    MultipoleElement,
    PhysicalComponent,
)
from .electrostatic_gap import IdealParallelPlateGapField
from .fieldmaps import RectilinearFieldMap
from .fields import (
    GaussianElectrostaticRoundLensField,
    GlaserRoundLensField,
    UniformField,
)
from .multipoles import IdealMagneticMultipoleField
from .response_models import (
    STATIC_DIPOLE_STRENGTH_CALIBRATION_APPROXIMATION,
    CalibrationProvenance,
    ResponseModel,
    StaticDipoleStrengthCalibration,
)
from .units import si_value, u
from .waveforms import Constant


_FieldDeclaration = (
    UniformField
    | GlaserRoundLensField
    | GaussianElectrostaticRoundLensField
    | IdealCoaxialBiprismField
    | IdealMagneticMultipoleField
    | IdealParallelPlateGapField
    | RectilinearFieldMap
)
_FIELD_TYPES = (
    UniformField,
    GlaserRoundLensField,
    GaussianElectrostaticRoundLensField,
    IdealCoaxialBiprismField,
    IdealMagneticMultipoleField,
    IdealParallelPlateGapField,
    RectilinearFieldMap,
)


def _canonical_float(value: float) -> float:
    """Return a finite Python float with a canonical representation of zero."""

    result = float(value)
    return 0.0 if result == 0.0 else result


def _vector(values, unit: str) -> tuple[float, float, float]:
    return cast(
        tuple[float, float, float],
        tuple(_canonical_float(si_value(value, unit)) for value in values),
    )


class CompiledRigidTransform(StrictModel):
    """SI-normalized component placement retained as runtime provenance.

    The transform itself means ``p_g = R p_l + t`` for component geometry.
    It does not transform fields in descriptor v4 because those fields already
    use global coordinates.
    """

    transform_kind: Literal["proper_active_rigid_local_to_global"] = (
        "proper_active_rigid_local_to_global"
    )
    translation_m: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    rotation_local_to_global: tuple[
        tuple[FiniteFloat, FiniteFloat, FiniteFloat],
        tuple[FiniteFloat, FiniteFloat, FiniteFloat],
        tuple[FiniteFloat, FiniteFloat, FiniteFloat],
    ]
    runtime_role: Literal["component_placement_provenance_only"] = (
        "component_placement_provenance_only"
    )
    field_sampling_effect: Literal["none_fields_remain_global"] = (
        "none_fields_remain_global"
    )

    @model_validator(mode="after")
    def rotation_is_proper_and_orthonormal(self) -> "CompiledRigidTransform":
        rotation = np.asarray(self.rotation_local_to_global, dtype=np.float64)
        if not np.allclose(
            rotation.T @ rotation, np.eye(3), rtol=0.0, atol=1.0e-12
        ) or not np.isclose(np.linalg.det(rotation), 1.0, rtol=0.0, atol=1.0e-12):
            raise ValueError("rotation_local_to_global must be a proper orthonormal matrix")
        return self


class CompiledUniformField(StrictModel):
    type: Literal["uniform"] = "uniform"
    name: str = Field(min_length=1)
    electric_v_per_m: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    magnetic_t: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    approximation: Literal["exact_prescribed_uniform_field"]
    provenance: Literal["user_configured_analytical_model"]


class CompiledGlaserRoundLensField(StrictModel):
    type: Literal["glaser_round_lens"] = "glaser_round_lens"
    name: str = Field(min_length=1)
    peak_magnetic_field_t: FiniteFloat
    center_m: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    characteristic_length_m: FiniteFloat = Field(gt=0.0)
    validity_radius_m: FiniteFloat = Field(gt=0.0)
    validity_axial_domain_m: tuple[FiniteFloat, FiniteFloat]
    outside_validity: Literal["error", "allow_explicit_extrapolation"]
    approximation: Literal[
        "third_order_near_axis_source_free_expansion_of_glaser_axial_field"
    ]
    provenance: Literal["analytical_glaser_profile_user_parameters"]
    evaluation_dtype: Literal["float64"]

    @model_validator(mode="after")
    def axial_domain_is_ordered(self) -> "CompiledGlaserRoundLensField":
        if self.validity_axial_domain_m[0] >= self.validity_axial_domain_m[1]:
            raise ValueError("validity_axial_domain_m must be strictly increasing")
        return self


class CompiledGaussianElectrostaticRoundLensField(StrictModel):
    type: Literal["gaussian_electrostatic_round_lens"] = (
        "gaussian_electrostatic_round_lens"
    )
    name: str = Field(min_length=1)
    peak_potential_v: FiniteFloat
    center_m: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    characteristic_length_m: FiniteFloat = Field(gt=0.0)
    validity_radius_m: FiniteFloat = Field(gt=0.0)
    validity_axial_domain_m: tuple[FiniteFloat, FiniteFloat]
    outside_validity: Literal["error", "allow_explicit_extrapolation"]
    approximation: Literal[
        "quadratic_radial_near_axis_laplace_expansion_of_gaussian_axial_potential"
    ]
    provenance: Literal["manufactured_analytical_verification_field"]
    evaluation_dtype: Literal["float64"]

    @model_validator(mode="after")
    def axial_domain_is_ordered(self) -> "CompiledGaussianElectrostaticRoundLensField":
        if self.validity_axial_domain_m[0] >= self.validity_axial_domain_m[1]:
            raise ValueError("validity_axial_domain_m must be strictly increasing")
        return self


class CompiledIdealParallelPlateGapField(StrictModel):
    """SI descriptor for the finite-support ideal accelerating gap field."""

    type: Literal["ideal_parallel_plate_gap"] = "ideal_parallel_plate_gap"
    name: str = Field(min_length=1)
    axis: Literal["x", "y", "z"]
    center_m: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    gap_length_m: FiniteFloat = Field(gt=0.0)
    gap_voltage_v: FiniteFloat
    validity_radius_m: FiniteFloat = Field(gt=0.0)
    outside_validity: Literal["error", "allow_explicit_extrapolation"]
    approximation: Literal["infinite_parallel_plates_with_abrupt_hard_edges"]
    provenance: Literal["user_parameterized_analytical_reference_field"]
    field_coordinate_frame: Literal["global"]
    voltage_semantics: Literal["downstream_minus_upstream_electrode_potential"]
    potential_reference: Literal["upstream_region_zero"]
    support_policy: Literal["zero_outside_closed_gap_with_interior_field_on_faces"]
    calibrated_geometry: Literal[False]
    manufacturer_calibrated: Literal[False]
    manufacturer_claim: Literal[False]
    trajectory_assumption: Literal["none"]
    time_dependence: Literal["static"]
    evaluation_dtype: Literal["float64"]


class CompiledIdealCoaxialBiprismField(StrictModel):
    type: Literal["ideal_coaxial_biprism"] = "ideal_coaxial_biprism"
    name: str = Field(min_length=1)
    axis: Literal["x", "y"]
    center_m: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    wire_radius_m: FiniteFloat = Field(gt=0.0)
    shield_radius_m: FiniteFloat = Field(gt=0.0)
    wire_voltage_v: FiniteFloat
    validity_axial_domain_m: tuple[FiniteFloat, FiniteFloat]
    outside_validity: Literal["error", "allow_explicit_extrapolation"]
    approximation: Literal[
        "infinite_cylindrical_wire_in_grounded_coaxial_cylindrical_shield"
    ]
    provenance: Literal["user_parameterized_analytical_reference_field"]
    potential_reference: Literal["zero_at_grounded_coaxial_shield"]
    manufacturer_calibrated: Literal[False]
    trajectory_assumption: Literal["none"]
    evaluation_dtype: Literal["float64"]

    @model_validator(mode="after")
    def geometry_and_domain_are_physical(self) -> "CompiledIdealCoaxialBiprismField":
        if self.shield_radius_m <= self.wire_radius_m:
            raise ValueError("shield_radius_m must be greater than wire_radius_m")
        if self.validity_axial_domain_m[0] >= self.validity_axial_domain_m[1]:
            raise ValueError("validity_axial_domain_m must be strictly increasing")
        return self


class CompiledIdealMagneticMultipoleField(StrictModel):
    type: Literal["ideal_magnetic_multipole"] = "ideal_magnetic_multipole"
    name: str = Field(min_length=1)
    order: int = Field(strict=True, ge=1)
    strength_si_t_per_m_power_order_minus_one: FiniteFloat
    strength_length_exponent: int = Field(ge=0)
    center_m: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    orientation_rad: FiniteFloat
    field_coordinate_frame: Literal["global"] = "global"
    validity_radius_m: FiniteFloat = Field(gt=0.0)
    validity_axial_domain_relative_to_center_m: tuple[FiniteFloat, FiniteFloat]
    outside_validity: Literal["error", "allow_explicit_extrapolation"]
    approximation: Literal["ideal_z_invariant_current_free_2d_magnetic_multipole"]
    convention: Literal[
        "B_y_plus_i_B_x_equals_G_n_times_x_plus_i_y_power_n_minus_1"
    ]
    provenance: Literal["user_configured_analytical_model"]
    calibrated_geometry: Literal[False]
    manufacturer_claim: Literal[False]
    trajectory_assumption: Literal["none"]
    time_dependence: Literal["static"]
    evaluation_dtype: Literal["float64"]

    @model_validator(mode="after")
    def order_and_domain_are_consistent(self) -> "CompiledIdealMagneticMultipoleField":
        if self.strength_length_exponent != self.order - 1:
            raise ValueError("strength_length_exponent must equal order - 1")
        lower, upper = self.validity_axial_domain_relative_to_center_m
        if lower >= upper:
            raise ValueError(
                "validity_axial_domain_relative_to_center_m must be strictly increasing"
            )
        return self


class CompiledRectilinearFieldMap(StrictModel):
    type: Literal["rectilinear_field_map"] = "rectilinear_field_map"
    name: str = Field(min_length=1)
    resolved_path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    bounds_m: tuple[
        tuple[FiniteFloat, FiniteFloat],
        tuple[FiniteFloat, FiniteFloat],
        tuple[FiniteFloat, FiniteFloat],
    ]
    out_of_bounds: Literal["error", "zero", "clamp"]
    format: Literal["tembeam_rectilinear_npz_v1"]
    source_coordinate_unit: Literal["m"]
    source_electric_field_unit: Literal["V/m"]
    source_magnetic_field_unit: Literal["T"]
    handedness: Literal["right_handed"]
    source_axes: Literal["global_cartesian_xyz"]
    approximation: Literal["componentwise_trilinear_interpolation"]
    provenance: Literal["user_supplied_sha256_verified_npz"]
    evaluation_dtype: Literal["float64"]
    storage_dtype: Literal["float64"]

    @model_validator(mode="after")
    def bounds_are_ordered(self) -> "CompiledRectilinearFieldMap":
        if any(lower >= upper for lower, upper in self.bounds_m):
            raise ValueError("bounds_m axes must be strictly increasing")
        return self


CompiledField = Annotated[
    CompiledUniformField
    | CompiledGlaserRoundLensField
    | CompiledGaussianElectrostaticRoundLensField
    | CompiledIdealParallelPlateGapField
    | CompiledIdealCoaxialBiprismField
    | CompiledIdealMagneticMultipoleField
    | CompiledRectilinearFieldMap,
    Field(discriminator="type"),
]


class CompiledComponentProvenance(StrictModel):
    source_class: Literal[
        "generic", "public", "restricted", "user_supplied", "estimated", "fitted"
    ]
    source: str = Field(min_length=1)
    citation: str | None = Field(default=None, min_length=1)
    calibration_identifier: str | None = Field(default=None, min_length=1)
    confidence: Literal["unknown", "low", "medium", "high"]


class CompiledMagneticRoundLensContract(StrictModel):
    """Runtime-relevant magnetic round-lens declaration in SI units."""

    component_type: Literal["magnetic_round_lens"] = "magnetic_round_lens"
    effective_length_m: FiniteFloat = Field(gt=0.0)
    bore_radius_m: FiniteFloat = Field(gt=0.0)
    current_a: FiniteFloat


class CompiledElectrostaticLensContract(StrictModel):
    """Runtime-relevant electrostatic round-lens declaration in SI units."""

    component_type: Literal["electrostatic_lens"] = "electrostatic_lens"
    effective_length_m: FiniteFloat = Field(gt=0.0)
    bore_radius_m: FiniteFloat = Field(gt=0.0)
    voltage_v: FiniteFloat


class CompiledElectrostaticAcceleratorContract(StrictModel):
    """Runtime-relevant finite accelerating-gap declaration in SI units."""

    component_type: Literal["electrostatic_accelerator"] = (
        "electrostatic_accelerator"
    )
    gap_length_m: FiniteFloat = Field(gt=0.0)
    bore_radius_m: FiniteFloat = Field(gt=0.0)
    axis_local: Literal["x", "y", "z"]
    voltage_semantics: Literal["downstream_minus_upstream_electrode_potential"]
    voltage_v: FiniteFloat


class CompiledBiprismContract(StrictModel):
    """Runtime-relevant finite biprism declaration in SI units."""

    component_type: Literal["biprism"] = "biprism"
    wire_radius_m: FiniteFloat = Field(gt=0.0)
    wire_length_m: FiniteFloat = Field(gt=0.0)
    wire_axis_local: Literal["x", "y"]
    voltage_v: FiniteFloat


class CompiledMultipoleElementContract(StrictModel):
    """Runtime-relevant ideal magnetic multipole declaration in SI units."""

    component_type: Literal["multipole_element"] = "multipole_element"
    order: int = Field(strict=True, ge=1)
    effective_length_m: FiniteFloat = Field(gt=0.0)
    bore_radius_m: FiniteFloat = Field(gt=0.0)
    current_a: FiniteFloat
    axial_model: Literal["z_invariant_over_declared_validity_domain"]


class CompiledMagneticDeflectorContract(StrictModel):
    """Runtime-relevant ideal magnetic dipole declaration in SI units.

    ``effective_length_m`` fixes the exact hard validity interval checked
    below.  It does not window the z-invariant field or imply finite support.
    """

    component_type: Literal["magnetic_deflector"] = "magnetic_deflector"
    effective_length_m: FiniteFloat = Field(gt=0.0)
    bore_radius_m: FiniteFloat = Field(gt=0.0)
    current_a: FiniteFloat
    axial_model: Literal["z_invariant_over_declared_validity_domain"]
    field_convention: Literal[
        "at_zero_pole_frame_angle_B_local_plus_y_bends_plus_x_electron_travelling_plus_z"
    ]


CompiledDrivenComponentContract = Annotated[
    CompiledMagneticRoundLensContract
    | CompiledElectrostaticLensContract
    | CompiledElectrostaticAcceleratorContract
    | CompiledBiprismContract
    | CompiledMultipoleElementContract
    | CompiledMagneticDeflectorContract,
    Field(discriminator="component_type"),
]


_GEOMETRY_RTOL = 1.0e-12
_GEOMETRY_ATOL_M = 1.0e-15


def _same_scalar(left: float, right: float, *, atol: float = 0.0) -> bool:
    return bool(np.isclose(left, right, rtol=_GEOMETRY_RTOL, atol=atol))


def _same_position(
    left: Sequence[float], right: Sequence[float]
) -> bool:
    return bool(
        np.allclose(
            np.asarray(left, dtype=np.float64),
            np.asarray(right, dtype=np.float64),
            rtol=_GEOMETRY_RTOL,
            atol=_GEOMETRY_ATOL_M,
        )
    )


def _same_rotation(left: Sequence[Sequence[float]], right: np.ndarray) -> bool:
    return bool(
        np.allclose(
            np.asarray(left, dtype=np.float64),
            np.asarray(right, dtype=np.float64),
            rtol=0.0,
            atol=1.0e-12,
        )
    )


class CompiledEffectivePrescribedFieldBinding(StrictModel):
    """Executable single-operating-point field/drive contract in SI units."""

    mode: Literal["effective_prescribed_field_at_constant_drive"] = (
        "effective_prescribed_field_at_constant_drive"
    )
    field_reference: str = Field(min_length=1)
    field_coordinate_frame: Literal["global"] = "global"
    drive_name: Literal["current", "voltage"]
    reference_drive_value_si: FiniteFloat
    reference_drive_unit_si: Literal["ampere", "volt"]
    response_semantics: Literal[
        "field_is_effective_only_at_reference_drive_no_scaling_or_interpolation"
    ] = "field_is_effective_only_at_reference_drive_no_scaling_or_interpolation"

    @model_validator(mode="after")
    def drive_and_si_unit_match(self) -> "CompiledEffectivePrescribedFieldBinding":
        expected_unit = "ampere" if self.drive_name == "current" else "volt"
        if self.reference_drive_unit_si != expected_unit:
            raise ValueError(
                f"drive {self.drive_name!r} requires canonical SI unit {expected_unit!r}"
            )
        return self


class CompiledStaticDipoleStrengthCalibration(StrictModel):
    """Validated static current-to-dipole-strength runtime contract."""

    mode: Literal["static_piecewise_linear_dipole_strength_calibration"] = (
        "static_piecewise_linear_dipole_strength_calibration"
    )
    response_model_reference: str = Field(min_length=1)
    response_model_version: Literal["1.0"] = "1.0"
    response_model_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    response_model_snapshot: StaticDipoleStrengthCalibration
    calibration_identifier: str = Field(min_length=1)
    evidence_scope: Literal[
        "hardware_calibration",
        "digitized_published_data",
        "user_supplied_measurements",
        "manufactured_software_validation",
    ]
    calibration_provenance: CalibrationProvenance
    component_reference: str = Field(min_length=1)
    field_reference: str = Field(min_length=1)
    drive_name: Literal["current"] = "current"
    drive_unit_si: Literal["ampere"] = "ampere"
    response_quantity: Literal["signed_dipole_strength"] = "signed_dipole_strength"
    response_unit_si: Literal["tesla"] = "tesla"
    interpolation: Literal["piecewise_linear"] = "piecewise_linear"
    extrapolation: Literal["error"] = "error"
    training_observation_count: int = Field(ge=2)
    holdout_observation_count: int = Field(ge=1)
    reference_training_current_a: FiniteFloat
    reference_anchor_strength_t: FiniteFloat
    applied_current_a: FiniteFloat
    applied_current_standard_uncertainty_a: FiniteFloat = Field(gt=0.0)
    bracket_currents_a: tuple[FiniteFloat, FiniteFloat]
    bracket_strengths_t: tuple[FiniteFloat, FiniteFloat]
    bracket_strength_standard_uncertainties_t: tuple[
        FiniteFloat,
        FiniteFloat,
    ]
    interpolation_fraction: FiniteFloat = Field(ge=0.0, le=1.0)
    applied_strength_t: FiniteFloat
    applied_strength_standard_uncertainty_t: FiniteFloat = Field(gt=0.0)
    maximum_absolute_holdout_error_t: FiniteFloat = Field(gt=0.0)
    maximum_standardized_holdout_residual: FiniteFloat = Field(gt=0.0, le=3.0)
    empirical_maximum_absolute_holdout_residual_t: FiniteFloat = Field(ge=0.0)
    empirical_maximum_standardized_holdout_residual: FiniteFloat = Field(ge=0.0)
    source_payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    current_uncertainty_source: str = Field(min_length=1)
    uncertainty_propagation: Literal[
        "sqrt((1-t)^2*u0^2+t^2*u1^2+slope^2*u_current^2)"
    ] = "sqrt((1-t)^2*u0^2+t^2*u1^2+slope^2*u_current^2)"
    training_current_uncertainty_role: Literal[
        "recorded_as_raw_evidence_not_propagated_by_v1_formula"
    ] = "recorded_as_raw_evidence_not_propagated_by_v1_formula"
    runtime_field_effect: Literal["immutable_copy_replace_strength_only"] = (
        "immutable_copy_replace_strength_only"
    )
    response_semantics: Literal["static_mean_only"] = "static_mean_only"
    nonclaims: tuple[
        Literal["no_spatial_shape_calibration"],
        Literal["no_finite_support_or_fringe_calibration"],
        Literal["no_hysteresis_saturation_temperature_or_crosstalk"],
        Literal["no_dynamic_waveform_stochastic_or_feedback_response"],
        Literal["no_bend_angle_beam_rigidity_or_instrument_trajectory_calibration"],
        Literal["no_trajectory_confidence_interval"],
    ] = (
        "no_spatial_shape_calibration",
        "no_finite_support_or_fringe_calibration",
        "no_hysteresis_saturation_temperature_or_crosstalk",
        "no_dynamic_waveform_stochastic_or_feedback_response",
        "no_bend_angle_beam_rigidity_or_instrument_trajectory_calibration",
        "no_trajectory_confidence_interval",
    )

    @model_validator(mode="after")
    def interpolation_contract_is_canonical(
        self,
    ) -> "CompiledStaticDipoleStrengthCalibration":
        lower, upper = self.bracket_currents_a
        if lower >= upper or not lower <= self.applied_current_a <= upper:
            raise ValueError("applied current must lie in its increasing calibration bracket")
        if not (
            lower
            <= self.applied_current_a
            - 3.0 * self.applied_current_standard_uncertainty_a
            <= self.applied_current_a
            + 3.0 * self.applied_current_standard_uncertainty_a
            <= upper
        ):
            raise ValueError(
                "applied current plus or minus three standard uncertainties must remain "
                "inside its descriptor calibration bracket"
            )
        expected_fraction = (self.applied_current_a - lower) / (upper - lower)
        if not _same_scalar(self.interpolation_fraction, expected_fraction):
            raise ValueError("descriptor interpolation fraction is inconsistent")
        lower_strength, upper_strength = self.bracket_strengths_t
        expected_strength = lower_strength + expected_fraction * (
            upper_strength - lower_strength
        )
        if not _same_scalar(self.applied_strength_t, expected_strength):
            raise ValueError("descriptor applied strength is inconsistent with its bracket")
        lower_uncertainty, upper_uncertainty = (
            self.bracket_strength_standard_uncertainties_t
        )
        if lower_uncertainty <= 0.0 or upper_uncertainty <= 0.0:
            raise ValueError("descriptor bracket strength uncertainties must be positive")
        slope = (upper_strength - lower_strength) / (upper - lower)
        expected_uncertainty = math.sqrt(
            (1.0 - expected_fraction) ** 2 * lower_uncertainty**2
            + expected_fraction**2 * upper_uncertainty**2
            + slope**2 * self.applied_current_standard_uncertainty_a**2
        )
        if not _same_scalar(
            self.applied_strength_standard_uncertainty_t,
            expected_uncertainty,
        ):
            raise ValueError("descriptor applied strength uncertainty is inconsistent")
        if self.empirical_maximum_absolute_holdout_residual_t > (
            self.maximum_absolute_holdout_error_t
        ):
            raise ValueError("empirical holdout residual exceeds its declared absolute limit")
        if self.empirical_maximum_standardized_holdout_residual > (
            self.maximum_standardized_holdout_residual
        ):
            raise ValueError("empirical standardized holdout residual exceeds its limit")
        if self.calibration_identifier != (
            self.calibration_provenance.calibration_identifier
        ):
            raise ValueError("compiled calibration identifier does not match provenance")
        if self.evidence_scope != self.calibration_provenance.evidence_scope:
            raise ValueError("compiled calibration evidence scope does not match provenance")
        if self.source_payload_sha256 != (
            self.calibration_provenance.source_payload_sha256
        ):
            raise ValueError("compiled calibration payload digest does not match provenance")
        snapshot = self.response_model_snapshot
        if self.calibration_provenance != snapshot.provenance:
            raise ValueError(
                "descriptor calibration provenance does not match its response snapshot"
            )
        if self.response_model_reference != snapshot.name:
            raise ValueError("descriptor response reference does not match its snapshot")
        if self.response_model_reference != self.calibration_identifier:
            raise ValueError("response reference must equal the calibration identifier")
        if self.response_model_version != snapshot.model_version:
            raise ValueError("descriptor response-model version does not match its snapshot")
        if self.response_model_sha256 != _response_model_sha256(snapshot):
            raise ValueError("descriptor response-model digest does not match its snapshot")
        if self.component_reference != snapshot.component_reference:
            raise ValueError("descriptor component reference does not match its snapshot")
        if self.field_reference != snapshot.field_reference:
            raise ValueError("descriptor field reference does not match its snapshot")
        if self.training_observation_count != len(snapshot.training_observations):
            raise ValueError("descriptor training count does not match its snapshot")
        if self.holdout_observation_count != len(snapshot.holdout_observations):
            raise ValueError("descriptor holdout count does not match its snapshot")
        snapshot_reference_current = si_value(
            snapshot.reference_training_current, "ampere"
        )
        if not _same_scalar(
            self.reference_training_current_a, snapshot_reference_current
        ):
            raise ValueError("descriptor reference current does not match its snapshot")
        snapshot_reference = next(
            item
            for item in snapshot.training_observations
            if _same_scalar(
                si_value(item.current, "ampere"), snapshot_reference_current
            )
        )
        if not _same_scalar(
            self.reference_anchor_strength_t,
            si_value(snapshot_reference.strength, "tesla"),
        ):
            raise ValueError("descriptor reference anchor does not match its snapshot")
        interval = snapshot.training_interval_index_for_closed_current_si(
            self.applied_current_a
        )
        snapshot_lower = snapshot.training_observations[interval]
        snapshot_upper = snapshot.training_observations[interval + 1]
        expected_bracket_currents = (
            si_value(snapshot_lower.current, "ampere"),
            si_value(snapshot_upper.current, "ampere"),
        )
        expected_bracket_strengths = (
            si_value(snapshot_lower.strength, "tesla"),
            si_value(snapshot_upper.strength, "tesla"),
        )
        expected_bracket_uncertainties = (
            si_value(snapshot_lower.strength_standard_uncertainty, "tesla"),
            si_value(snapshot_upper.strength_standard_uncertainty, "tesla"),
        )
        if not all(
            _same_scalar(actual, expected)
            for actual, expected in zip(
                self.bracket_currents_a, expected_bracket_currents, strict=True
            )
        ):
            raise ValueError("descriptor current bracket does not match its snapshot")
        if not all(
            _same_scalar(actual, expected)
            for actual, expected in zip(
                self.bracket_strengths_t, expected_bracket_strengths, strict=True
            )
        ):
            raise ValueError("descriptor strength bracket does not match its snapshot")
        if not all(
            _same_scalar(actual, expected)
            for actual, expected in zip(
                self.bracket_strength_standard_uncertainties_t,
                expected_bracket_uncertainties,
                strict=True,
            )
        ):
            raise ValueError(
                "descriptor bracket strength uncertainties do not match its snapshot"
            )
        if not _same_scalar(
            self.maximum_absolute_holdout_error_t,
            si_value(snapshot.maximum_absolute_holdout_error, "tesla"),
        ) or not _same_scalar(
            self.maximum_standardized_holdout_residual,
            snapshot.maximum_standardized_holdout_residual,
        ):
            raise ValueError("descriptor holdout limits do not match its snapshot")
        recomputed_absolute: list[float] = []
        recomputed_standardized: list[float] = []
        for holdout in snapshot.holdout_observations:
            _, _, prediction, prediction_uncertainty = _interpolate_dipole_strength(
                snapshot,
                current_a=si_value(holdout.current, "ampere"),
                current_standard_uncertainty_a=si_value(
                    holdout.current_standard_uncertainty, "ampere"
                ),
                require_three_sigma_containment=False,
            )
            absolute = abs(prediction - si_value(holdout.strength, "tesla"))
            standardized = absolute / math.hypot(
                prediction_uncertainty,
                si_value(holdout.strength_standard_uncertainty, "tesla"),
            )
            recomputed_absolute.append(absolute)
            recomputed_standardized.append(standardized)
        if not _same_scalar(
            self.empirical_maximum_absolute_holdout_residual_t,
            max(recomputed_absolute),
        ):
            raise ValueError("descriptor empirical absolute residual is inconsistent")
        if not _same_scalar(
            self.empirical_maximum_standardized_holdout_residual,
            max(recomputed_standardized),
        ):
            raise ValueError("descriptor empirical standardized residual is inconsistent")
        return self


class CompiledComponentFieldBinding(StrictModel):
    component_name: str = Field(min_length=1)
    component_type: Literal[
        "field_region",
        "magnetic_round_lens",
        "electrostatic_lens",
        "electrostatic_accelerator",
        "biprism",
        "multipole_element",
        "magnetic_deflector",
    ] = "field_region"
    component_model_version: str = Field(min_length=1)
    component_contract: CompiledDrivenComponentContract | None = None
    field_name: str = Field(min_length=1)
    reference_kind: Literal["analytical", "imported_3d"]
    transform: CompiledRigidTransform
    field: CompiledField
    validity_statement: str = Field(min_length=1)
    minimum_fidelity: Literal["F0", "F1", "F2", "F3", "F4"]
    calibrated: bool
    supported_fidelity: tuple[Literal["F0", "F1", "F2", "F3", "F4"], ...]
    symmetry: tuple[Literal["none", "axial", "mirror_x", "mirror_y", "periodic"], ...]
    approximation_flags: tuple[str, ...]
    provenance: CompiledComponentProvenance
    effective_field_binding: CompiledEffectivePrescribedFieldBinding | None = None
    static_dipole_strength_calibration: (
        CompiledStaticDipoleStrengthCalibration | None
    ) = None

    @model_validator(mode="after")
    def binding_is_canonical(self) -> "CompiledComponentFieldBinding":
        if self.field_name != self.field.name:
            raise ValueError("field_name must match the compiled field name")
        expected_kind = (
            "imported_3d"
            if isinstance(self.field, CompiledRectilinearFieldMap)
            else "analytical"
        )
        if self.reference_kind != expected_kind:
            raise ValueError("reference_kind does not match the compiled field type")
        if self.supported_fidelity != tuple(
            sorted(
                set(self.supported_fidelity),
                key=("F0", "F1", "F2", "F3", "F4").index,
            )
        ):
            raise ValueError("supported_fidelity must be unique and canonically ordered")
        if self.symmetry != tuple(sorted(set(self.symmetry))):
            raise ValueError("symmetry must be unique and canonically ordered")
        if self.approximation_flags != tuple(sorted(set(self.approximation_flags))):
            raise ValueError("approximation_flags must be unique and canonically ordered")
        if self.component_type == "field_region":
            if self.effective_field_binding is not None:
                raise ValueError("field_region cannot carry an effective drive binding")
            if self.static_dipole_strength_calibration is not None:
                raise ValueError("field_region cannot carry a response calibration")
            if self.component_contract is not None:
                raise ValueError("field_region cannot carry a driven component contract")
            return self

        binding = self.effective_field_binding
        response = self.static_dipole_strength_calibration
        contract = self.component_contract
        if (binding is None) == (response is None):
            raise ValueError(
                f"{self.component_type} requires exactly one exact binding or response calibration"
            )
        if contract is None:
            raise ValueError(f"{self.component_type} requires a compiled component contract")
        if contract.component_type != self.component_type:
            raise ValueError(
                "compiled component contract discriminator must match component_type"
            )
        if binding is not None:
            if binding.field_reference != self.field_name:
                raise ValueError("effective field binding reference must match the compiled field")
            if EFFECTIVE_PRESCRIBED_FIELD_APPROXIMATION not in self.approximation_flags:
                raise ValueError(
                    "concrete effective binding requires the explicit no-scaling approximation flag"
                )
        else:
            assert response is not None
            if self.component_type != "magnetic_deflector":
                raise ValueError(
                    "static dipole strength calibration is limited to magnetic_deflector"
                )
            if response.component_reference != self.component_name:
                raise ValueError("response calibration component reference must match binding")
            if response.field_reference != self.field_name:
                raise ValueError("response calibration field reference must match binding")
            if (
                STATIC_DIPOLE_STRENGTH_CALIBRATION_APPROXIMATION
                not in self.approximation_flags
            ):
                raise ValueError(
                    "response calibration requires its explicit approximation flag"
                )
        if binding is not None and self.provenance.source_class == "generic":
            raise ValueError("concrete effective binding requires non-generic provenance")
        if self.calibrated and self.provenance.calibration_identifier is None:
            raise ValueError("calibrated concrete binding requires a calibration identifier")
        rotation = np.asarray(self.transform.rotation_local_to_global, dtype=np.float64)
        translation = self.transform.translation_m

        if isinstance(contract, CompiledMagneticRoundLensContract):
            if binding.drive_name != "current" or binding.reference_drive_unit_si != "ampere":
                raise ValueError("magnetic_round_lens requires a current/ampere binding")
            if not _same_scalar(contract.current_a, binding.reference_drive_value_si):
                raise ValueError("magnetic lens current must equal its reference drive")
            if not isinstance(self.field, CompiledGlaserRoundLensField):
                raise ValueError("magnetic_round_lens requires a GlaserRoundLensField")
            if not _same_position(translation, self.field.center_m):
                raise ValueError("magnetic lens transform translation must match field center")
            if not np.allclose(rotation[:, 2], (0.0, 0.0, 1.0), rtol=0.0, atol=1.0e-12):
                raise ValueError("magnetic lens local +z axis must match field global +z axis")
            half_length = 0.5 * contract.effective_length_m
            if self.field.validity_radius_m + _GEOMETRY_ATOL_M < contract.bore_radius_m:
                raise ValueError("magnetic lens field validity radius must cover its bore")
            if (
                self.field.validity_axial_domain_m[0]
                > self.field.center_m[2] - half_length + _GEOMETRY_ATOL_M
                or self.field.validity_axial_domain_m[1]
                < self.field.center_m[2] + half_length - _GEOMETRY_ATOL_M
            ):
                raise ValueError("magnetic lens field axial validity must cover its full length")
        elif isinstance(contract, CompiledElectrostaticLensContract):
            if binding.drive_name != "voltage" or binding.reference_drive_unit_si != "volt":
                raise ValueError("electrostatic_lens requires a voltage/volt binding")
            if not _same_scalar(contract.voltage_v, binding.reference_drive_value_si):
                raise ValueError("electrostatic lens voltage must equal its reference drive")
            if not isinstance(self.field, CompiledGaussianElectrostaticRoundLensField):
                raise ValueError(
                    "electrostatic_lens requires a compiled Gaussian electrostatic lens field"
                )
            if not _same_position(translation, self.field.center_m):
                raise ValueError(
                    "electrostatic lens transform translation must match field center"
                )
            if not np.allclose(rotation[:, 2], (0.0, 0.0, 1.0), rtol=0.0, atol=1.0e-12):
                raise ValueError(
                    "electrostatic lens local +z axis must match field global +z axis"
                )
            half_length = 0.5 * contract.effective_length_m
            if self.field.validity_radius_m + _GEOMETRY_ATOL_M < contract.bore_radius_m:
                raise ValueError("electrostatic lens field validity radius must cover its bore")
            if (
                self.field.validity_axial_domain_m[0]
                > self.field.center_m[2] - half_length + _GEOMETRY_ATOL_M
                or self.field.validity_axial_domain_m[1]
                < self.field.center_m[2] + half_length - _GEOMETRY_ATOL_M
            ):
                raise ValueError(
                    "electrostatic lens field axial validity must cover its full length"
                )
        elif isinstance(contract, CompiledElectrostaticAcceleratorContract):
            if binding.drive_name != "voltage" or binding.reference_drive_unit_si != "volt":
                raise ValueError("electrostatic_accelerator requires a voltage/volt binding")
            if not _same_scalar(contract.voltage_v, binding.reference_drive_value_si):
                raise ValueError("accelerator voltage must equal its reference drive")
            if not isinstance(self.field, CompiledIdealParallelPlateGapField):
                raise ValueError(
                    "electrostatic_accelerator requires an IdealParallelPlateGapField"
                )
            if not _same_scalar(
                contract.voltage_v,
                self.field.gap_voltage_v,
            ):
                raise ValueError(
                    "accelerator field gap voltage must equal the component voltage"
                )
            if not _same_scalar(
                contract.gap_length_m,
                self.field.gap_length_m,
                atol=_GEOMETRY_ATOL_M,
            ):
                raise ValueError("accelerator component and field gap lengths must match")
            if not _same_position(translation, self.field.center_m):
                raise ValueError("accelerator transform translation must match field center")
            axis_indices = {"x": 0, "y": 1, "z": 2}
            mapped_axis = rotation[:, axis_indices[contract.axis_local]]
            expected_axis = np.eye(3, dtype=np.float64)[:, axis_indices[self.field.axis]]
            if not np.allclose(
                mapped_axis, expected_axis, rtol=0.0, atol=1.0e-12
            ):
                raise ValueError(
                    "accelerator transformed local directed axis must match the global "
                    "field voltage axis"
                )
            if self.field.outside_validity != "error":
                raise ValueError(
                    "accelerator binding requires hard-error radial validity"
                )
            if self.field.validity_radius_m + _GEOMETRY_ATOL_M < contract.bore_radius_m:
                raise ValueError("accelerator field validity radius must cover its bore")
        elif isinstance(contract, CompiledBiprismContract):
            if binding.drive_name != "voltage" or binding.reference_drive_unit_si != "volt":
                raise ValueError("biprism requires a voltage/volt binding")
            if not _same_scalar(contract.voltage_v, binding.reference_drive_value_si):
                raise ValueError("biprism voltage must equal its reference drive")
            if not isinstance(self.field, CompiledIdealCoaxialBiprismField):
                raise ValueError("biprism requires a compiled ideal coaxial biprism field")
            if not _same_scalar(
                contract.voltage_v, self.field.wire_voltage_v
            ):
                raise ValueError("biprism field wire voltage must equal the component voltage")
            if not _same_scalar(
                contract.wire_radius_m,
                self.field.wire_radius_m,
                atol=_GEOMETRY_ATOL_M,
            ):
                raise ValueError("biprism component and field wire radii must match")
            if not _same_position(translation, self.field.center_m):
                raise ValueError("biprism transform translation must match field center")
            local_axis_index = 0 if contract.wire_axis_local == "x" else 1
            global_axis_index = 0 if self.field.axis == "x" else 1
            expected_axis = np.eye(3, dtype=np.float64)[:, global_axis_index]
            mapped_axis = rotation[:, local_axis_index]
            if not _same_scalar(abs(float(mapped_axis @ expected_axis)), 1.0, atol=1.0e-12):
                raise ValueError(
                    "biprism transformed local wire axis must be parallel to the global field axis"
                )
            center_axis_m = translation[global_axis_index]
            component_lower = center_axis_m - 0.5 * contract.wire_length_m
            component_upper = center_axis_m + 0.5 * contract.wire_length_m
            field_lower, field_upper = self.field.validity_axial_domain_m
            if (
                field_lower < component_lower - _GEOMETRY_ATOL_M
                or field_upper > component_upper + _GEOMETRY_ATOL_M
            ):
                raise ValueError(
                    "biprism field axial validity must lie within the finite component wire span"
                )
        elif isinstance(contract, CompiledMultipoleElementContract):
            if binding.drive_name != "current" or binding.reference_drive_unit_si != "ampere":
                raise ValueError("multipole_element requires a current/ampere binding")
            if not _same_scalar(contract.current_a, binding.reference_drive_value_si):
                raise ValueError("multipole current must equal its reference drive")
            if not isinstance(self.field, CompiledIdealMagneticMultipoleField):
                raise ValueError(
                    "multipole_element requires a compiled ideal magnetic multipole field"
                )
            if contract.order != self.field.order:
                raise ValueError("multipole component and field orders must match")
            if not _same_position(translation, self.field.center_m):
                raise ValueError("multipole transform translation must match field center")
            cosine = float(np.cos(self.field.orientation_rad))
            sine = float(np.sin(self.field.orientation_rad))
            expected_rotation = np.asarray(
                ((cosine, -sine, 0.0), (sine, cosine, 0.0), (0.0, 0.0, 1.0)),
                dtype=np.float64,
            )
            if not _same_rotation(rotation, expected_rotation):
                raise ValueError(
                    "multipole component transform must match the field pole-frame orientation"
                )
            if self.field.outside_validity != "error":
                raise ValueError(
                    "ideal multipole binding requires hard-error validity, not extrapolation"
                )
            if not _same_scalar(
                self.field.validity_radius_m,
                contract.bore_radius_m,
                atol=_GEOMETRY_ATOL_M,
            ):
                raise ValueError(
                    "ideal multipole field validity radius must exactly equal its bore radius"
                )
            half_length = 0.5 * contract.effective_length_m
            field_lower, field_upper = (
                self.field.validity_axial_domain_relative_to_center_m
            )
            if not (
                _same_scalar(field_lower, -half_length, atol=_GEOMETRY_ATOL_M)
                and _same_scalar(field_upper, half_length, atol=_GEOMETRY_ATOL_M)
            ):
                raise ValueError(
                    "z-invariant ideal multipole field validity must exactly equal the "
                    "component axial domain"
                )
        elif isinstance(contract, CompiledMagneticDeflectorContract):
            if binding is not None:
                if binding.drive_name != "current" or binding.reference_drive_unit_si != "ampere":
                    raise ValueError("magnetic_deflector requires a current/ampere binding")
                if not _same_scalar(contract.current_a, binding.reference_drive_value_si):
                    raise ValueError("magnetic deflector current must equal its reference drive")
            else:
                assert response is not None
                if not _same_scalar(contract.current_a, response.applied_current_a):
                    raise ValueError(
                        "magnetic deflector current must equal calibrated applied current"
                    )
            if not isinstance(self.field, CompiledIdealMagneticMultipoleField):
                raise ValueError(
                    "magnetic_deflector requires an IdealMagneticMultipoleField"
                )
            if self.field.order != 1:
                raise ValueError("magnetic deflector requires multipole field order exactly 1")
            if response is not None and not _same_scalar(
                self.field.strength_si_t_per_m_power_order_minus_one,
                response.applied_strength_t,
            ):
                raise ValueError("runtime dipole strength must equal calibrated strength")
            if not _same_position(translation, self.field.center_m):
                raise ValueError(
                    "magnetic deflector transform translation must match field center"
                )
            cosine = float(np.cos(self.field.orientation_rad))
            sine = float(np.sin(self.field.orientation_rad))
            expected_rotation = np.asarray(
                ((cosine, -sine, 0.0), (sine, cosine, 0.0), (0.0, 0.0, 1.0)),
                dtype=np.float64,
            )
            if not _same_rotation(rotation, expected_rotation):
                raise ValueError(
                    "magnetic deflector transform must match the field pole-frame orientation"
                )
            if self.field.outside_validity != "error":
                raise ValueError(
                    "magnetic deflector requires hard-error validity, not extrapolation"
                )
            if not _same_scalar(
                self.field.validity_radius_m,
                contract.bore_radius_m,
                atol=_GEOMETRY_ATOL_M,
            ):
                raise ValueError(
                    "magnetic deflector field validity radius must exactly equal its bore radius"
                )
            half_length = 0.5 * contract.effective_length_m
            field_lower, field_upper = (
                self.field.validity_axial_domain_relative_to_center_m
            )
            if not (
                _same_scalar(field_lower, -half_length, atol=_GEOMETRY_ATOL_M)
                and _same_scalar(field_upper, half_length, atol=_GEOMETRY_ATOL_M)
            ):
                raise ValueError(
                    "z-invariant magnetic deflector field validity must exactly equal the "
                    "component axial domain; effective_length does not create finite support"
                )
        else:
            raise AssertionError(
                f"unhandled compiled component contract {type(contract).__name__}"
            )
        return self


class CompiledComponentFieldProgram(StrictModel):
    """Deterministically ordered, JSON-safe runtime field program."""

    descriptor_version: Literal["tembeam.component_field_program.v4"] = (
        "tembeam.component_field_program.v4"
    )
    coordinate_convention: Literal["right_handed_global_cartesian_xyz"] = (
        "right_handed_global_cartesian_xyz"
    )
    field_coordinate_frame: Literal["global"] = "global"
    component_transform_field_effect: Literal[
        "none_until_explicit_binding_frame_is_declared"
    ] = "none_until_explicit_binding_frame_is_declared"
    superposition_order: Literal[
        "component_name_then_field_name_unicode_codepoint"
    ] = "component_name_then_field_name_unicode_codepoint"
    time_semantics: Literal["static_prescribed_fields_only"] = "static_prescribed_fields_only"
    bindings: tuple[CompiledComponentFieldBinding, ...] = ()

    @model_validator(mode="after")
    def bindings_are_unique_and_ordered(self) -> "CompiledComponentFieldProgram":
        keys = [(binding.component_name, binding.field_name) for binding in self.bindings]
        if len(keys) != len(set(keys)):
            raise ValueError("compiled component-field bindings must be unique")
        field_names = [binding.field_name for binding in self.bindings]
        if len(field_names) != len(set(field_names)):
            raise ValueError("each compiled field may have only one enabled component binding")
        if keys != sorted(keys):
            raise ValueError("compiled component-field bindings are not canonically ordered")
        return self

    def to_json_safe(self) -> dict[str, Any]:
        """Return built-in JSON values only; useful at the Python/Rust ABI."""

        revalidated = type(self).model_validate(self.model_dump(mode="python"))
        return revalidated.model_dump(mode="json")

    def serialize(self, *, indent: int | None = None) -> str:
        return json.dumps(self.to_json_safe(), sort_keys=True, indent=indent)


def _compile_transform(component: PhysicalComponent) -> CompiledRigidTransform:
    rotation = component.transform.rotation_matrix_local_to_global()
    return CompiledRigidTransform(
        translation_m=tuple(
            _canonical_float(value)
            for value in component.transform.translation_global_m().tolist()
        ),
        rotation_local_to_global=tuple(
            tuple(_canonical_float(value) for value in row) for row in rotation.tolist()
        ),
    )


def _compile_field(field: _FieldDeclaration) -> CompiledField:
    if isinstance(field, UniformField):
        return CompiledUniformField(
            name=field.name,
            electric_v_per_m=_vector(field.electric, "volt / meter"),
            magnetic_t=_vector(field.magnetic, "tesla"),
            approximation=field.approximation,
            provenance=field.provenance,
        )
    if isinstance(field, GlaserRoundLensField):
        return CompiledGlaserRoundLensField(
            name=field.name,
            peak_magnetic_field_t=si_value(field.peak_magnetic_field, "tesla"),
            center_m=_vector(field.center, "meter"),
            characteristic_length_m=si_value(field.characteristic_length, "meter"),
            validity_radius_m=si_value(field.validity_radius, "meter"),
            validity_axial_domain_m=tuple(
                _canonical_float(si_value(value, "meter"))
                for value in field.validity_axial_domain
            ),
            outside_validity=field.outside_validity,
            approximation=field.approximation,
            provenance=field.provenance,
            evaluation_dtype=field.evaluation_dtype,
        )
    if isinstance(field, GaussianElectrostaticRoundLensField):
        return CompiledGaussianElectrostaticRoundLensField(
            name=field.name,
            peak_potential_v=si_value(field.peak_potential, "volt"),
            center_m=_vector(field.center, "meter"),
            characteristic_length_m=si_value(field.characteristic_length, "meter"),
            validity_radius_m=si_value(field.validity_radius, "meter"),
            validity_axial_domain_m=tuple(
                _canonical_float(si_value(value, "meter"))
                for value in field.validity_axial_domain
            ),
            outside_validity=field.outside_validity,
            approximation=field.approximation,
            provenance=field.provenance,
            evaluation_dtype=field.evaluation_dtype,
        )
    if isinstance(field, IdealParallelPlateGapField):
        return CompiledIdealParallelPlateGapField(
            name=field.name,
            axis=field.axis,
            center_m=_vector(field.center, "meter"),
            gap_length_m=si_value(field.gap_length, "meter"),
            gap_voltage_v=si_value(field.gap_voltage, "volt"),
            validity_radius_m=si_value(field.validity_radius, "meter"),
            outside_validity=field.outside_validity,
            approximation=field.approximation,
            provenance=field.provenance,
            field_coordinate_frame=field.field_coordinate_frame,
            voltage_semantics=field.voltage_semantics,
            potential_reference=field.potential_reference,
            support_policy=field.support_policy,
            calibrated_geometry=field.calibrated_geometry,
            manufacturer_calibrated=field.manufacturer_calibrated,
            manufacturer_claim=field.manufacturer_claim,
            trajectory_assumption=field.trajectory_assumption,
            time_dependence=field.time_dependence,
            evaluation_dtype=field.evaluation_dtype,
        )
    if isinstance(field, IdealCoaxialBiprismField):
        return CompiledIdealCoaxialBiprismField(
            name=field.name,
            axis=field.axis,
            center_m=_vector(field.center, "meter"),
            wire_radius_m=si_value(field.wire_radius, "meter"),
            shield_radius_m=si_value(field.shield_radius, "meter"),
            wire_voltage_v=si_value(field.wire_voltage, "volt"),
            validity_axial_domain_m=tuple(
                _canonical_float(si_value(value, "meter"))
                for value in field.validity_axial_domain
            ),
            outside_validity=field.outside_validity,
            approximation=field.approximation,
            provenance=field.provenance,
            potential_reference=field.potential_reference,
            manufacturer_calibrated=field.manufacturer_calibrated,
            trajectory_assumption=field.trajectory_assumption,
            evaluation_dtype=field.evaluation_dtype,
        )
    if isinstance(field, IdealMagneticMultipoleField):
        if field.field_coordinate_frame != "global":
            raise ValueError(
                "component-local multipole fields are not executable until the component "
                "transform is applied during field sampling"
            )
        return CompiledIdealMagneticMultipoleField(
            name=field.name,
            order=field.order,
            strength_si_t_per_m_power_order_minus_one=field.strength_si(),
            strength_length_exponent=field.order - 1,
            center_m=_vector(field.center, "meter"),
            orientation_rad=si_value(field.orientation, "radian"),
            field_coordinate_frame=field.field_coordinate_frame,
            validity_radius_m=si_value(field.validity_radius, "meter"),
            validity_axial_domain_relative_to_center_m=tuple(
                _canonical_float(si_value(value, "meter"))
                for value in field.validity_axial_domain
            ),
            outside_validity=field.outside_validity,
            approximation=field.approximation,
            convention=field.convention,
            provenance=field.provenance,
            calibrated_geometry=field.calibrated_geometry,
            manufacturer_claim=field.manufacturer_claim,
            trajectory_assumption=field.trajectory_assumption,
            time_dependence=field.time_dependence,
            evaluation_dtype=field.evaluation_dtype,
        )
    if isinstance(field, RectilinearFieldMap):
        return CompiledRectilinearFieldMap(
            name=field.name,
            resolved_path=field.path.resolve(strict=True).as_posix(),
            sha256=field.sha256,
            bounds_m=tuple(
                tuple(_canonical_float(value) for value in bounds)
                for bounds in field.bounds_si
            ),
            out_of_bounds=field.out_of_bounds,
            format=field.format,
            source_coordinate_unit=field.coordinate_unit,
            source_electric_field_unit=field.electric_field_unit,
            source_magnetic_field_unit=field.magnetic_field_unit,
            handedness=field.handedness,
            source_axes=field.axes,
            approximation=field.approximation,
            provenance=field.provenance,
            evaluation_dtype=field.evaluation_dtype,
            storage_dtype=field.storage_dtype,
        )
    raise TypeError(f"unsupported field declaration type: {type(field).__name__}")


def _expected_reference_kind(field: _FieldDeclaration) -> Literal["analytical", "imported_3d"]:
    if isinstance(field, RectilinearFieldMap):
        return "imported_3d"
    return "analytical"


def _compile_effective_field_binding(
    binding: EffectivePrescribedFieldBinding,
) -> CompiledEffectivePrescribedFieldBinding:
    return CompiledEffectivePrescribedFieldBinding(
        field_reference=binding.field_reference,
        drive_name=binding.drive_name,
        reference_drive_value_si=_canonical_float(binding.reference_drive_value_si),
        reference_drive_unit_si=binding.reference_drive_unit_si,
    )


def _response_model_sha256(response_model: ResponseModel) -> str:
    payload = json.dumps(
        response_model.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _interpolate_dipole_strength(
    response_model: StaticDipoleStrengthCalibration,
    *,
    current_a: float,
    current_standard_uncertainty_a: float,
    require_three_sigma_containment: bool,
) -> tuple[int, float, float, float]:
    """Return interval, fraction, mean strength and propagated standard uncertainty."""

    if not math.isfinite(current_standard_uncertainty_a) or (
        current_standard_uncertainty_a <= 0.0
    ):
        raise ValueError("calibration query current standard uncertainty must be positive")
    observations = response_model.training_observations
    currents = [si_value(item.current, "ampere") for item in observations]
    lower_query = current_a - 3.0 * current_standard_uncertainty_a
    upper_query = current_a + 3.0 * current_standard_uncertainty_a
    if require_three_sigma_containment:
        interval = next(
            (
                index
                for index, (lower, upper) in enumerate(
                    zip(currents, currents[1:], strict=False)
                )
                if lower <= lower_query and upper_query <= upper
            ),
            None,
        )
    else:
        interval = response_model.training_interval_index_for_closed_current_si(
            current_a
        )
    if interval is None:
        raise ValueError(
            "calibration query plus or minus three standard uncertainties must remain "
            "inside one validated interpolation interval"
        )
    lower_observation = observations[interval]
    upper_observation = observations[interval + 1]
    lower_current_a = currents[interval]
    upper_current_a = currents[interval + 1]
    lower_strength_t = si_value(lower_observation.strength, "tesla")
    upper_strength_t = si_value(upper_observation.strength, "tesla")
    fraction = (current_a - lower_current_a) / (upper_current_a - lower_current_a)
    slope_t_per_a = (upper_strength_t - lower_strength_t) / (
        upper_current_a - lower_current_a
    )
    strength_t = lower_strength_t + fraction * (
        upper_strength_t - lower_strength_t
    )
    lower_uncertainty_t = si_value(
        lower_observation.strength_standard_uncertainty, "tesla"
    )
    upper_uncertainty_t = si_value(
        upper_observation.strength_standard_uncertainty, "tesla"
    )
    variance_t2 = (
        (1.0 - fraction) ** 2 * lower_uncertainty_t**2
        + fraction**2 * upper_uncertainty_t**2
        + slope_t_per_a**2 * current_standard_uncertainty_a**2
    )
    return interval, fraction, strength_t, math.sqrt(variance_t2)


def _compile_static_dipole_strength_calibration(
    *,
    response_model: StaticDipoleStrengthCalibration,
    component: MagneticDeflector,
    field: IdealMagneticMultipoleField,
) -> tuple[
    CompiledStaticDipoleStrengthCalibration,
    IdealMagneticMultipoleField,
]:
    """Validate holdouts and create an immutable runtime dipole field copy."""

    if response_model.component_reference != component.name:
        raise ValueError("response model component_reference does not match the component")
    if response_model.field_reference != field.name:
        raise ValueError("response model field_reference does not match the field")
    if component.response_map_reference != response_model.name:
        raise ValueError("component response_map_reference does not resolve bidirectionally")
    if component.effective_field_binding is not None:
        raise ValueError("exact effective binding and response calibration are mutually exclusive")
    if not isinstance(component.current, Constant) or component.current.uncertainty is None:
        raise ValueError("static dipole calibration requires Constant current and uncertainty")
    if field.order != 1 or field.field_coordinate_frame != "global":
        raise ValueError("static dipole calibration requires a global order-1 multipole field")

    reference_current_a = si_value(response_model.reference_training_current, "ampere")
    reference_observation = next(
        item
        for item in response_model.training_observations
        if math.isclose(
            si_value(item.current, "ampere"),
            reference_current_a,
            rel_tol=_GEOMETRY_RTOL,
            abs_tol=1.0e-15,
        )
    )
    reference_strength_t = si_value(reference_observation.strength, "tesla")
    if not _same_scalar(field.strength_si(), reference_strength_t, atol=1.0e-15):
        raise ValueError(
            "canonical dipole field strength must match the reference training observation"
        )

    maximum_absolute_error_t = si_value(
        response_model.maximum_absolute_holdout_error, "tesla"
    )
    empirical_absolute: list[float] = []
    empirical_standardized: list[float] = []
    for holdout in response_model.holdout_observations:
        holdout_current_a = si_value(holdout.current, "ampere")
        holdout_current_uncertainty_a = si_value(
            holdout.current_standard_uncertainty, "ampere"
        )
        _, _, predicted_strength_t, predicted_uncertainty_t = (
            _interpolate_dipole_strength(
                response_model,
                current_a=holdout_current_a,
                current_standard_uncertainty_a=holdout_current_uncertainty_a,
                require_three_sigma_containment=False,
            )
        )
        observed_strength_t = si_value(holdout.strength, "tesla")
        observed_uncertainty_t = si_value(
            holdout.strength_standard_uncertainty, "tesla"
        )
        absolute_residual_t = abs(predicted_strength_t - observed_strength_t)
        combined_uncertainty_t = math.hypot(
            predicted_uncertainty_t, observed_uncertainty_t
        )
        standardized_residual = absolute_residual_t / combined_uncertainty_t
        if absolute_residual_t > maximum_absolute_error_t:
            raise ValueError(
                f"holdout observation {holdout.observation_id!r} exceeds the declared "
                "maximum absolute calibration error"
            )
        if standardized_residual > response_model.maximum_standardized_holdout_residual:
            raise ValueError(
                f"holdout observation {holdout.observation_id!r} exceeds the declared "
                "maximum standardized calibration residual"
            )
        empirical_absolute.append(absolute_residual_t)
        empirical_standardized.append(standardized_residual)

    applied_current_a = float(component.current.value.quantity().to("ampere").magnitude)
    applied_current_uncertainty_a = float(
        component.current.uncertainty.standard_deviation.quantity()
        .to("ampere")
        .magnitude
    )
    interval, fraction, applied_strength_t, applied_uncertainty_t = (
        _interpolate_dipole_strength(
            response_model,
            current_a=applied_current_a,
            current_standard_uncertainty_a=applied_current_uncertainty_a,
            require_three_sigma_containment=True,
        )
    )
    lower = response_model.training_observations[interval]
    upper = response_model.training_observations[interval + 1]
    compiled = CompiledStaticDipoleStrengthCalibration(
        response_model_reference=response_model.name,
        response_model_sha256=_response_model_sha256(response_model),
        response_model_snapshot=response_model.model_copy(deep=True),
        calibration_identifier=response_model.provenance.calibration_identifier,
        evidence_scope=response_model.provenance.evidence_scope,
        calibration_provenance=response_model.provenance.model_copy(deep=True),
        component_reference=component.name,
        field_reference=field.name,
        training_observation_count=len(response_model.training_observations),
        holdout_observation_count=len(response_model.holdout_observations),
        reference_training_current_a=reference_current_a,
        reference_anchor_strength_t=reference_strength_t,
        applied_current_a=applied_current_a,
        applied_current_standard_uncertainty_a=applied_current_uncertainty_a,
        bracket_currents_a=(
            si_value(lower.current, "ampere"),
            si_value(upper.current, "ampere"),
        ),
        bracket_strengths_t=(
            si_value(lower.strength, "tesla"),
            si_value(upper.strength, "tesla"),
        ),
        bracket_strength_standard_uncertainties_t=(
            si_value(lower.strength_standard_uncertainty, "tesla"),
            si_value(upper.strength_standard_uncertainty, "tesla"),
        ),
        interpolation_fraction=fraction,
        applied_strength_t=applied_strength_t,
        applied_strength_standard_uncertainty_t=applied_uncertainty_t,
        maximum_absolute_holdout_error_t=maximum_absolute_error_t,
        maximum_standardized_holdout_residual=(
            response_model.maximum_standardized_holdout_residual
        ),
        empirical_maximum_absolute_holdout_residual_t=max(empirical_absolute),
        empirical_maximum_standardized_holdout_residual=max(empirical_standardized),
        source_payload_sha256=response_model.provenance.source_payload_sha256,
        current_uncertainty_source=component.current.uncertainty.source,
    )
    runtime_field = field.model_copy(update={"strength": applied_strength_t * u.tesla})
    return compiled, runtime_field


_DrivenComponent = (
    MagneticRoundLens
    | ElectrostaticLens
    | ElectrostaticAccelerator
    | Biprism
    | MultipoleElement
    | MagneticDeflector
)


def _effective_component_contract(
    component: _DrivenComponent,
) -> tuple[
    EffectivePrescribedFieldBinding,
    Constant,
    Literal["current", "voltage"],
    Literal["ampere", "volt"],
]:
    """Return and re-check one concrete component's exact drive contract."""

    binding = component.effective_field_binding
    if binding is None:
        raise ValueError(
            f"{component.type} {component.name!r} requires an explicit effective "
            "prescribed-field binding; a general drive-to-field response/scaling is "
            "not implemented"
        )
    if isinstance(component, (MagneticRoundLens, MultipoleElement, MagneticDeflector)):
        drive = component.current
        drive_name: Literal["current", "voltage"] = "current"
        drive_unit: Literal["ampere", "volt"] = "ampere"
    else:
        drive = component.voltage
        drive_name = "voltage"
        drive_unit = "volt"
    if binding.field_coordinate_frame != "global":
        raise ValueError(
            f"{component.type} {component.name!r} effective field must use the global "
            "coordinate frame"
        )
    if binding.drive_name != drive_name:
        raise ValueError(
            f"{component.type} {component.name!r} effective binding drive must be "
            f"{drive_name!r}"
        )
    if component.field_references != [binding.field_reference]:
        raise ValueError(
            f"{component.type} {component.name!r} effective binding must name its one "
            "existing field_reference"
        )
    if not isinstance(drive, Constant):
        raise ValueError(
            f"{component.type} {component.name!r} effective binding requires a Constant "
            f"{drive_name} waveform"
        )
    try:
        drive_si = float(drive.value.quantity().to(drive_unit).magnitude)
        reference_si = float(
            binding.reference_drive.quantity().to(drive_unit).magnitude
        )
    except Exception as exc:
        raise ValueError(
            f"{component.type} {component.name!r} {drive_name} and reference drive must "
            f"both have {drive_name} dimensions"
        ) from exc
    if not _same_scalar(drive_si, reference_si):
        raise ValueError(
            f"{component.type} {component.name!r} Constant {drive_name} does not equal "
            "its effective field reference drive"
        )
    if EFFECTIVE_PRESCRIBED_FIELD_APPROXIMATION not in component.approximation_flags:
        raise ValueError(
            f"{component.type} {component.name!r} requires approximation flag "
            f"{EFFECTIVE_PRESCRIBED_FIELD_APPROXIMATION!r}"
        )
    if component.provenance.source_class == "generic":
        raise ValueError(
            f"{component.type} {component.name!r} effective binding requires explicit "
            "non-generic parameter provenance"
        )
    if component.validity.calibrated and component.provenance.calibration_identifier is None:
        raise ValueError(
            f"{component.type} {component.name!r} claims calibration without a "
            "calibration_identifier"
        )
    return binding, drive, drive_name, drive_unit


def _compile_component_contract(
    component: _DrivenComponent,
    *,
    response_model: StaticDipoleStrengthCalibration | None = None,
) -> CompiledDrivenComponentContract:
    if response_model is None:
        binding, drive, _, drive_unit = _effective_component_contract(component)
        del binding
    else:
        if not isinstance(component, MagneticDeflector):
            raise ValueError(
                "static dipole response calibration is limited to magnetic deflectors"
            )
        if component.response_map_reference != response_model.name:
            raise ValueError("component response-map reference does not match calibration")
        if not isinstance(component.current, Constant):
            raise ValueError("static dipole response calibration requires Constant current")
        drive = component.current
        drive_unit = "ampere"
    drive_value = _canonical_float(
        float(drive.value.quantity().to(drive_unit).magnitude)
    )
    if isinstance(component, MagneticRoundLens):
        return CompiledMagneticRoundLensContract(
            effective_length_m=si_value(component.effective_length, "meter"),
            bore_radius_m=si_value(component.bore_radius, "meter"),
            current_a=drive_value,
        )
    if isinstance(component, ElectrostaticLens):
        return CompiledElectrostaticLensContract(
            effective_length_m=si_value(component.effective_length, "meter"),
            bore_radius_m=si_value(component.bore_radius, "meter"),
            voltage_v=drive_value,
        )
    if isinstance(component, ElectrostaticAccelerator):
        return CompiledElectrostaticAcceleratorContract(
            gap_length_m=si_value(component.gap_length, "meter"),
            bore_radius_m=si_value(component.bore_radius, "meter"),
            axis_local=component.axis_local,
            voltage_semantics=component.voltage_semantics,
            voltage_v=drive_value,
        )
    if isinstance(component, Biprism):
        return CompiledBiprismContract(
            wire_radius_m=si_value(component.wire_radius, "meter"),
            wire_length_m=si_value(component.wire_length, "meter"),
            wire_axis_local=component.wire_axis,
            voltage_v=drive_value,
        )
    if isinstance(component, MultipoleElement):
        return CompiledMultipoleElementContract(
            order=component.order,
            effective_length_m=si_value(component.effective_length, "meter"),
            bore_radius_m=si_value(component.bore_radius, "meter"),
            current_a=drive_value,
            axial_model=component.axial_model,
        )
    return CompiledMagneticDeflectorContract(
        effective_length_m=si_value(component.effective_length, "meter"),
        bore_radius_m=si_value(component.bore_radius, "meter"),
        current_a=drive_value,
        axial_model=component.axial_model,
        field_convention=component.field_convention,
    )


def _validate_component_for_compilation(
    component: PhysicalComponent,
    response_model: StaticDipoleStrengthCalibration | None = None,
) -> FieldRegion | _DrivenComponent:
    if component.local_frame != "component_local_cartesian_xyz":
        raise ValueError(
            f"component {component.name!r} has unsupported local_frame {component.local_frame!r}"
        )
    if component.controls:
        raise ValueError(
            f"component {component.name!r} has control channels, but runtime field modulation "
            "is not implemented"
        )
    if component.response_map_reference is not None and response_model is None:
        raise ValueError(
            f"component {component.name!r} requires response map "
            f"{component.response_map_reference!r}, but response-map calibration execution "
            "requires a matching supported response model supplied to the compiler"
        )
    if response_model is not None:
        if not isinstance(component, MagneticDeflector):
            raise ValueError(
                "static dipole strength calibration is executable only for MagneticDeflector"
            )
        if component.effective_field_binding is not None:
            raise ValueError(
                "response-calibrated deflector cannot also declare an exact field binding"
            )
        if component.response_map_reference != response_model.name:
            raise ValueError("component response-map reference does not match response model")
    if component.materials:
        raise ValueError(
            f"component {component.name!r} declares materials whose field response is not "
            "implemented by the static prescribed-field compiler"
        )
    if isinstance(component, FieldRegion):
        if component.reference_kind == "custom_scripted":
            raise ValueError(
                f"component {component.name!r} requests a custom scripted field, which this runtime "
                "compiler does not execute"
            )
        return component
    if isinstance(
        component,
        (
            MagneticRoundLens,
            ElectrostaticLens,
            ElectrostaticAccelerator,
            Biprism,
            MultipoleElement,
            MagneticDeflector,
        ),
    ):
        if response_model is None:
            _effective_component_contract(component)
        else:
            _compile_component_contract(component, response_model=response_model)
        return component
    raise ValueError(
        f"enabled component {component.name!r} binds fields through unsupported component "
        f"type {component.type!r}; use a FieldRegion or a validated exact "
        "effective-prescribed-field contract"
    )


def compile_component_field_program(
    *,
    fields: Sequence[_FieldDeclaration],
    components: Sequence[PhysicalComponent],
    response_models: Sequence[ResponseModel] = (),
) -> CompiledComponentFieldProgram:
    """Compile enabled component field bindings into an SI runtime descriptor.

    Disabled components and enabled components without ``field_references`` do
    not contribute bindings.  Every contributing component and field is
    validated again at this boundary so mutable scene lists cannot create an
    ambiguous native-runtime program.
    """

    if any(not isinstance(field, _FIELD_TYPES) for field in fields):
        unsupported = next(field for field in fields if not isinstance(field, _FIELD_TYPES))
        raise TypeError(f"unsupported field declaration type: {type(unsupported).__name__}")
    component_local_multipole = next(
        (
            field
            for field in fields
            if isinstance(field, IdealMagneticMultipoleField)
            and field.field_coordinate_frame != "global"
        ),
        None,
    )
    if component_local_multipole is not None:
        raise ValueError(
            f"component-local multipole field {component_local_multipole.name!r} is not "
            "executable until the component transform is applied during field sampling"
        )
    if any(not isinstance(component, PhysicalComponent) for component in components):
        unsupported = next(
            component for component in components if not isinstance(component, PhysicalComponent)
        )
        raise TypeError(f"unsupported component declaration type: {type(unsupported).__name__}")
    if any(
        not isinstance(response_model, StaticDipoleStrengthCalibration)
        for response_model in response_models
    ):
        unsupported = next(
            response_model
            for response_model in response_models
            if not isinstance(response_model, StaticDipoleStrengthCalibration)
        )
        raise TypeError(
            f"unsupported response model type: {type(unsupported).__name__}"
        )

    field_names = [field.name for field in fields]
    if len(field_names) != len(set(field_names)):
        raise ValueError("field names must be unique at component compilation")
    component_names = [component.name for component in components]
    if len(component_names) != len(set(component_names)):
        raise ValueError("component names must be unique at component compilation")
    fields_by_name = {field.name: field for field in fields}
    response_model_names = [response_model.name for response_model in response_models]
    if len(response_model_names) != len(set(response_model_names)):
        raise ValueError("response model names must be unique at component compilation")
    response_models_by_name = {
        response_model.name: response_model for response_model in response_models
    }
    referenced_response_names = {
        component.response_map_reference
        for component in components
        if component.response_map_reference is not None
    }
    unreferenced_response_names = set(response_model_names) - referenced_response_names
    if unreferenced_response_names:
        raise ValueError(
            "response models must be referenced by exactly one component; unreferenced: "
            f"{sorted(unreferenced_response_names)!r}"
        )
    for response_model in response_models:
        referencing_components = [
            component
            for component in components
            if component.response_map_reference == response_model.name
        ]
        if len(referencing_components) != 1:
            raise ValueError(
                f"response model {response_model.name!r} must be referenced by exactly one "
                "component"
            )
        if referencing_components[0].name != response_model.component_reference:
            raise ValueError(
                f"response model {response_model.name!r} component_reference does not match "
                "its referencing component"
            )

    bindings: list[CompiledComponentFieldBinding] = []
    field_owners: dict[str, str] = {}
    for declaration in components:
        if not declaration.enabled or not declaration.field_references:
            continue
        response_model = (
            response_models_by_name.get(declaration.response_map_reference)
            if declaration.response_map_reference is not None
            else None
        )
        component = _validate_component_for_compilation(
            declaration, response_model=response_model
        )
        if len(component.field_references) != len(set(component.field_references)):
            raise ValueError(
                f"component {component.name!r} has duplicate field references at compilation"
            )
        for field_name in component.field_references:
            field = fields_by_name.get(field_name)
            if field is None:
                raise ValueError(
                    f"component {component.name!r} references unknown field {field_name!r}"
                )
            prior_owner = field_owners.get(field_name)
            if prior_owner is not None:
                raise ValueError(
                    f"field {field_name!r} has ambiguous enabled component bindings: "
                    f"{prior_owner!r} and {component.name!r}"
                )
            field_owners[field_name] = component.name
            expected_kind = _expected_reference_kind(field)
            reference_kind: Literal["analytical", "imported_3d"]
            if isinstance(component, FieldRegion):
                reference_kind = cast(
                    Literal["analytical", "imported_3d"], component.reference_kind
                )
            else:
                reference_kind = "analytical"
            if reference_kind != expected_kind:
                raise ValueError(
                    f"component {component.name!r} declares reference_kind "
                    f"{reference_kind!r} for {field_name!r}, but that field requires "
                    f"{expected_kind!r}"
                )
            compiled_response = None
            runtime_field = field
            if response_model is not None:
                if not isinstance(component, MagneticDeflector) or not isinstance(
                    field, IdealMagneticMultipoleField
                ):
                    raise ValueError(
                        "static dipole calibration requires MagneticDeflector and "
                        "IdealMagneticMultipoleField"
                    )
                compiled_response, runtime_field = (
                    _compile_static_dipole_strength_calibration(
                        response_model=response_model,
                        component=component,
                        field=field,
                    )
                )
            bindings.append(
                CompiledComponentFieldBinding(
                    component_name=component.name,
                    component_type=component.type,
                    component_model_version=component.model_version,
                    component_contract=(
                        None
                        if isinstance(component, FieldRegion)
                        else _compile_component_contract(
                            component, response_model=response_model
                        )
                    ),
                    field_name=field.name,
                    reference_kind=reference_kind,
                    transform=_compile_transform(component),
                    field=_compile_field(runtime_field),
                    validity_statement=component.validity.statement,
                    minimum_fidelity=component.validity.minimum_fidelity,
                    calibrated=component.validity.calibrated,
                    supported_fidelity=tuple(
                        sorted(
                            component.supported_fidelity,
                            key=("F0", "F1", "F2", "F3", "F4").index,
                        )
                    ),
                    symmetry=tuple(sorted(component.symmetry)),
                    approximation_flags=tuple(sorted(component.approximation_flags)),
                    provenance=CompiledComponentProvenance(
                        source_class=component.provenance.source_class,
                        source=component.provenance.source,
                        citation=component.provenance.citation,
                        calibration_identifier=component.provenance.calibration_identifier,
                        confidence=component.provenance.confidence,
                    ),
                    effective_field_binding=(
                        _compile_effective_field_binding(component.effective_field_binding)
                        if not isinstance(component, FieldRegion)
                        and component.effective_field_binding is not None
                        else None
                    ),
                    static_dipole_strength_calibration=compiled_response,
                )
            )

    bindings.sort(key=lambda binding: (binding.component_name, binding.field_name))
    return CompiledComponentFieldProgram(bindings=tuple(bindings))


def active_fields_for_component_program(
    *,
    fields: Sequence[_FieldDeclaration],
    components: Sequence[PhysicalComponent],
    response_models: Sequence[ResponseModel] = (),
) -> tuple[_FieldDeclaration, ...]:
    """Return standalone fields plus fields owned by enabled compiled components.

    A field referenced by any component is component-owned. It is active only
    when an enabled, compiler-approved binding owns it. Unreferenced fields
    remain standalone prescribed fields. This makes ``component.enabled`` an
    actual runtime switch without evaluating a bound field twice.
    """

    program = compile_component_field_program(
        fields=fields,
        components=components,
        response_models=response_models,
    )
    component_owned_names = {
        field_name
        for component in components
        for field_name in component.field_references
    }
    enabled_bound_names = {binding.field_name for binding in program.bindings}
    runtime_fields_by_name: dict[str, _FieldDeclaration] = {field.name: field for field in fields}
    for binding in program.bindings:
        response = binding.static_dipole_strength_calibration
        if response is None:
            continue
        canonical = runtime_fields_by_name[binding.field_name]
        if not isinstance(canonical, IdealMagneticMultipoleField):
            raise AssertionError("compiled dipole calibration does not reference a multipole")
        runtime_fields_by_name[binding.field_name] = canonical.model_copy(
            update={"strength": response.applied_strength_t * u.tesla}
        )
    return tuple(
        runtime_fields_by_name[field.name]
        for field in fields
        if field.name not in component_owned_names or field.name in enabled_bound_names
    )


__all__ = [
    "CompiledBiprismContract",
    "CompiledComponentFieldBinding",
    "CompiledComponentFieldProgram",
    "CompiledDrivenComponentContract",
    "CompiledElectrostaticAcceleratorContract",
    "CompiledElectrostaticLensContract",
    "CompiledEffectivePrescribedFieldBinding",
    "CompiledField",
    "CompiledIdealParallelPlateGapField",
    "CompiledMagneticDeflectorContract",
    "CompiledMagneticRoundLensContract",
    "CompiledMultipoleElementContract",
    "CompiledRigidTransform",
    "CompiledStaticDipoleStrengthCalibration",
    "active_fields_for_component_program",
    "compile_component_field_program",
]
