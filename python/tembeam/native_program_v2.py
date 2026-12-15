"""Canonical Python descriptor for native static-field program ABI v2.

ABI v2 is additive to :mod:`tembeam.native_program`.  It preserves every
runtime-active field as one declaration-ordered opcode and extends the fused
program vocabulary to the ideal hard-edge accelerating gap and the global
ideal magnetic multipole.  Component enablement, exact-drive validation, and
response adjustment remain upstream component-compiler responsibilities.

The first v2 contract deliberately rejects response models.  Passing only an
adjusted numerical field would discard the component-field-program v4
calibration provenance; a later contract must link that descriptor explicitly
before calibrated response execution can cross this ABI.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from typing import Annotated, Any, Literal, cast

from pydantic import Field, FiniteFloat, model_validator

from .base import StrictModel
from .electrostatic_gap import IdealParallelPlateGapField
from .fields import GlaserRoundLensField, UniformField
from .multipoles import IdealMagneticMultipoleField
from .units import si_value


NATIVE_STATIC_FIELD_PROGRAM_V2_VERSION = "tembeam.native_static_field_program.v2"
NATIVE_STATIC_FIELD_PROGRAM_V2_ABI_VERSION = 2

_MAX_U32 = 2**32 - 1

_FieldType = Literal[
    "uniform",
    "glaser_round_lens",
    "ideal_parallel_plate_gap",
    "ideal_magnetic_multipole",
]

_EligibilityReason = Literal[
    "eligible",
    "response_models_not_supported",
    "no_active_fields",
    "unsupported_field_type",
    "duplicate_field_names",
    "glaser_requires_hard_error_validity",
    "gap_requires_hard_error_validity",
    "multipole_requires_hard_error_validity",
    "multipole_requires_global_coordinates",
    "multipole_order_exceeds_u32",
    "derived_value_is_not_finite",
]

_SupportedField = (
    UniformField
    | GlaserRoundLensField
    | IdealParallelPlateGapField
    | IdealMagneticMultipoleField
)
_SUPPORTED_FIELD_TYPES = (
    UniformField,
    GlaserRoundLensField,
    IdealParallelPlateGapField,
    IdealMagneticMultipoleField,
)


def _canonical_float(value: float) -> float:
    """Return a finite binary64 value with one representation for zero."""

    result = float(value)
    if not math.isfinite(result):
        raise ValueError("native static-field program v2 values must be finite")
    return 0.0 if result == 0.0 else result


def _vector_si(values: Sequence[Any], unit: str) -> tuple[float, float, float]:
    return cast(
        tuple[float, float, float],
        tuple(_canonical_float(si_value(value, unit)) for value in values),
    )


def _canonical_json_bytes(value: dict[str, Any]) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


class NativeStaticFieldProgramV2Eligibility(StrictModel):
    """Structured representability result for native program ABI v2."""

    eligible: bool
    reason: _EligibilityReason
    detail: str = Field(min_length=1)

    @model_validator(mode="after")
    def reason_matches_boolean(self) -> "NativeStaticFieldProgramV2Eligibility":
        if self.eligible != (self.reason == "eligible"):
            raise ValueError("eligible must be true exactly when reason is 'eligible'")
        return self


class NativeStaticFieldV2Identity(StrictModel):
    declaration_index: int = Field(strict=True, ge=0)
    name: str = Field(min_length=1)
    type: _FieldType


class NativeUniformFieldV2Opcode(StrictModel):
    declaration_index: int = Field(strict=True, ge=0)
    type: Literal["uniform"] = "uniform"
    name: str = Field(min_length=1)
    electric_v_per_m: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    magnetic_t: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    approximation: Literal["exact_prescribed_uniform_field"]
    provenance: Literal["user_configured_analytical_model"]


class NativeGlaserRoundLensV2Opcode(StrictModel):
    declaration_index: int = Field(strict=True, ge=0)
    type: Literal["glaser_round_lens"] = "glaser_round_lens"
    name: str = Field(min_length=1)
    peak_magnetic_field_t: FiniteFloat
    center_m: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    characteristic_length_m: FiniteFloat = Field(gt=0.0)
    validity_radius_m: FiniteFloat = Field(gt=0.0)
    validity_axial_domain_global_z_m: tuple[FiniteFloat, FiniteFloat]
    outside_validity: Literal["error"] = "error"
    approximation: Literal[
        "third_order_near_axis_source_free_expansion_of_glaser_axial_field"
    ]
    provenance: Literal["analytical_glaser_profile_user_parameters"]
    trajectory_assumption: Literal["none"] = "none"
    evaluation_dtype: Literal["float64"] = "float64"

    @model_validator(mode="after")
    def axial_domain_is_ordered(self) -> "NativeGlaserRoundLensV2Opcode":
        if (
            self.validity_axial_domain_global_z_m[0]
            >= self.validity_axial_domain_global_z_m[1]
        ):
            raise ValueError(
                "validity_axial_domain_global_z_m must be strictly increasing"
            )
        return self


class NativeIdealParallelPlateGapV2Opcode(StrictModel):
    declaration_index: int = Field(strict=True, ge=0)
    type: Literal["ideal_parallel_plate_gap"] = "ideal_parallel_plate_gap"
    name: str = Field(min_length=1)
    axis: Literal["x", "y", "z"]
    axis_index: Literal[0, 1, 2]
    center_m: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    gap_length_m: FiniteFloat = Field(gt=0.0)
    half_gap_length_m: FiniteFloat = Field(gt=0.0)
    gap_voltage_v: FiniteFloat
    interior_electric_field_v_per_m: tuple[
        FiniteFloat,
        FiniteFloat,
        FiniteFloat,
    ]
    validity_radius_m: FiniteFloat = Field(gt=0.0)
    outside_validity: Literal["error"] = "error"
    approximation: Literal["infinite_parallel_plates_with_abrupt_hard_edges"]
    provenance: Literal["user_parameterized_analytical_reference_field"]
    field_coordinate_frame: Literal["global"] = "global"
    potential_reference: Literal["upstream_region_zero"]
    voltage_semantics: Literal[
        "downstream_minus_upstream_electrode_potential"
    ]
    support_policy: Literal[
        "zero_outside_closed_gap_with_interior_field_on_faces"
    ]
    calibrated_geometry: Literal[False]
    manufacturer_calibrated: Literal[False]
    manufacturer_claim: Literal[False]
    trajectory_assumption: Literal["none"]
    time_dependence: Literal["static"]
    evaluation_dtype: Literal["float64"]

    @model_validator(mode="after")
    def derived_gap_values_are_canonical(
        self,
    ) -> "NativeIdealParallelPlateGapV2Opcode":
        expected_index = {"x": 0, "y": 1, "z": 2}[self.axis]
        if self.axis_index != expected_index:
            raise ValueError("gap axis_index does not match axis")
        expected_half = _canonical_float(0.5 * self.gap_length_m)
        if self.half_gap_length_m != expected_half:
            raise ValueError("gap half_gap_length_m is inconsistent")
        expected_electric = [0.0, 0.0, 0.0]
        expected_electric[expected_index] = _canonical_float(
            -self.gap_voltage_v / self.gap_length_m
        )
        if self.interior_electric_field_v_per_m != tuple(expected_electric):
            raise ValueError("gap interior electric field is inconsistent")
        return self


class NativeIdealMagneticMultipoleV2Opcode(StrictModel):
    declaration_index: int = Field(strict=True, ge=0)
    type: Literal["ideal_magnetic_multipole"] = "ideal_magnetic_multipole"
    name: str = Field(min_length=1)
    order: int = Field(strict=True, ge=1, le=_MAX_U32)
    strength_si_t_per_m_power_order_minus_one: FiniteFloat
    strength_length_exponent: int = Field(strict=True, ge=0)
    center_m: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    orientation_rad: FiniteFloat
    orientation_cos: FiniteFloat
    orientation_sin: FiniteFloat
    field_coordinate_frame: Literal["global"] = "global"
    validity_radius_m: FiniteFloat = Field(gt=0.0)
    validity_axial_domain_relative_to_center_m: tuple[FiniteFloat, FiniteFloat]
    outside_validity: Literal["error"] = "error"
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
    def derived_multipole_values_are_canonical(
        self,
    ) -> "NativeIdealMagneticMultipoleV2Opcode":
        if self.strength_length_exponent != self.order - 1:
            raise ValueError("multipole strength_length_exponent must equal order - 1")
        lower, upper = self.validity_axial_domain_relative_to_center_m
        if lower >= upper:
            raise ValueError(
                "validity_axial_domain_relative_to_center_m must be strictly increasing"
            )
        if self.orientation_cos != _canonical_float(math.cos(self.orientation_rad)):
            raise ValueError("multipole orientation_cos is inconsistent")
        if self.orientation_sin != _canonical_float(math.sin(self.orientation_rad)):
            raise ValueError("multipole orientation_sin is inconsistent")
        return self


NativeStaticFieldV2Opcode = Annotated[
    NativeUniformFieldV2Opcode
    | NativeGlaserRoundLensV2Opcode
    | NativeIdealParallelPlateGapV2Opcode
    | NativeIdealMagneticMultipoleV2Opcode,
    Field(discriminator="type"),
]


class NativeStaticFieldProgramV2(StrictModel):
    """Digest-attested, kernel-ready SI program for native ABI v2."""

    descriptor_version: Literal["tembeam.native_static_field_program.v2"] = (
        NATIVE_STATIC_FIELD_PROGRAM_V2_VERSION
    )
    abi_version: Literal[2] = NATIVE_STATIC_FIELD_PROGRAM_V2_ABI_VERSION
    coordinate_convention: Literal["right_handed_global_cartesian_xyz"] = (
        "right_handed_global_cartesian_xyz"
    )
    field_coordinate_frame: Literal["global"] = "global"
    component_transform_field_effect: Literal["none_fields_are_already_global"] = (
        "none_fields_are_already_global"
    )
    time_semantics: Literal["static_prescribed_fields_only"] = (
        "static_prescribed_fields_only"
    )
    sampling_semantics: Literal[
        "all_opcodes_at_one_predicted_second_order_spatial_midpoint"
    ] = "all_opcodes_at_one_predicted_second_order_spatial_midpoint"
    superposition_semantics: Literal[
        "electric_and_magnetic_terms_left_folded_in_active_field_declaration_order"
    ] = (
        "electric_and_magnetic_terms_left_folded_in_active_field_declaration_order"
    )
    validity_semantics: Literal[
        "hard_error_at_initial_predicted_midpoint_and_returned_positions_for_every_bounded_opcode"
    ] = (
        "hard_error_at_initial_predicted_midpoint_and_returned_positions_for_every_bounded_opcode"
    )
    gap_support_semantics: Literal[
        "closed_axial_gap_includes_both_faces_and_is_zero_outside"
    ] = "closed_axial_gap_includes_both_faces_and_is_zero_outside"
    multipole_support_semantics: Literal[
        "validity_domain_is_not_finite_support_and_field_is_z_invariant_within_it"
    ] = (
        "validity_domain_is_not_finite_support_and_field_is_z_invariant_within_it"
    )
    descriptor_numeric_semantics: Literal[
        "finite_binary64_si_source_and_kernel_derived_values"
    ] = "finite_binary64_si_source_and_kernel_derived_values"
    response_model_semantics: Literal[
        "response_models_not_supported_until_component_program_provenance_is_linked"
    ] = (
        "response_models_not_supported_until_component_program_provenance_is_linked"
    )
    source_field_order: tuple[NativeStaticFieldV2Identity, ...]
    opcodes: tuple[NativeStaticFieldV2Opcode, ...]
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    def _payload_without_digest(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude={"payload_sha256"})

    def expected_payload_sha256(self) -> str:
        return hashlib.sha256(
            _canonical_json_bytes(self._payload_without_digest())
        ).hexdigest()

    @model_validator(mode="after")
    def structure_and_digest_are_canonical(self) -> "NativeStaticFieldProgramV2":
        identities = self.source_field_order
        if not identities:
            raise ValueError("native static-field program v2 requires at least one opcode")
        indices = [identity.declaration_index for identity in identities]
        if indices != list(range(len(identities))):
            raise ValueError("source field declaration indices must be contiguous and ordered")
        names = [identity.name for identity in identities]
        if len(names) != len(set(names)):
            raise ValueError("source field names must be unique")
        if len(self.opcodes) != len(identities):
            raise ValueError("opcodes must cover every source field exactly once")
        for identity, opcode in zip(identities, self.opcodes, strict=True):
            if (
                opcode.declaration_index != identity.declaration_index
                or opcode.name != identity.name
                or opcode.type != identity.type
            ):
                raise ValueError(
                    "opcodes must match source_field_order in declaration order"
                )
        if self.payload_sha256 != self.expected_payload_sha256():
            raise ValueError("native static-field program v2 payload SHA-256 does not match")
        return self

    def to_json_safe(self) -> dict[str, Any]:
        """Revalidate nested state and return only canonical JSON-compatible values."""

        revalidated = type(self).model_validate(self.model_dump(mode="python"))
        return revalidated.model_dump(mode="json")

    def serialize(self, *, indent: int | None = None) -> str:
        return json.dumps(
            self.to_json_safe(),
            allow_nan=False,
            ensure_ascii=False,
            indent=indent,
            sort_keys=True,
        )


def native_static_field_program_v2_eligibility(
    fields: Sequence[object],
    *,
    response_models: Sequence[object] = (),
) -> NativeStaticFieldProgramV2Eligibility:
    """Report whether active fields are exactly representable by ABI v2."""

    if response_models:
        return NativeStaticFieldProgramV2Eligibility(
            eligible=False,
            reason="response_models_not_supported",
            detail=(
                "native static-field program v2 does not yet link component-field-program "
                "response provenance"
            ),
        )
    if not fields:
        return NativeStaticFieldProgramV2Eligibility(
            eligible=False,
            reason="no_active_fields",
            detail="native static-field program v2 requires at least one active field",
        )
    unsupported = next(
        (field for field in fields if not isinstance(field, _SUPPORTED_FIELD_TYPES)),
        None,
    )
    if unsupported is not None:
        return NativeStaticFieldProgramV2Eligibility(
            eligible=False,
            reason="unsupported_field_type",
            detail=f"unsupported active field type: {type(unsupported).__name__}",
        )
    typed_fields = cast(Sequence[_SupportedField], fields)
    names = [field.name for field in typed_fields]
    if len(names) != len(set(names)):
        return NativeStaticFieldProgramV2Eligibility(
            eligible=False,
            reason="duplicate_field_names",
            detail="active field names must be unique at native program compilation",
        )
    for field in typed_fields:
        if (
            isinstance(field, GlaserRoundLensField)
            and field.outside_validity != "error"
        ):
            return NativeStaticFieldProgramV2Eligibility(
                eligible=False,
                reason="glaser_requires_hard_error_validity",
                detail=(
                    f"Glaser field {field.name!r} permits extrapolation; ABI v2 requires "
                    "outside_validity='error'"
                ),
            )
        if (
            isinstance(field, IdealParallelPlateGapField)
            and field.outside_validity != "error"
        ):
            return NativeStaticFieldProgramV2Eligibility(
                eligible=False,
                reason="gap_requires_hard_error_validity",
                detail=(
                    f"parallel-plate gap {field.name!r} permits extrapolation; ABI v2 "
                    "requires outside_validity='error'"
                ),
            )
        if isinstance(field, IdealMagneticMultipoleField):
            if field.field_coordinate_frame != "global":
                return NativeStaticFieldProgramV2Eligibility(
                    eligible=False,
                    reason="multipole_requires_global_coordinates",
                    detail=(
                        f"multipole {field.name!r} is component-local; ABI v2 does not "
                        "apply component transforms"
                    ),
                )
            if field.outside_validity != "error":
                return NativeStaticFieldProgramV2Eligibility(
                    eligible=False,
                    reason="multipole_requires_hard_error_validity",
                    detail=(
                        f"multipole {field.name!r} permits extrapolation; ABI v2 requires "
                        "outside_validity='error'"
                    ),
                )
            if field.order > _MAX_U32:
                return NativeStaticFieldProgramV2Eligibility(
                    eligible=False,
                    reason="multipole_order_exceeds_u32",
                    detail=(
                        f"multipole {field.name!r} order {field.order} exceeds the ABI v2 "
                        "unsigned-32-bit opcode representation"
                    ),
                )
    try:
        for field in typed_fields:
            if isinstance(field, UniformField):
                _vector_si(field.electric, "volt / meter")
                _vector_si(field.magnetic, "tesla")
            elif isinstance(field, GlaserRoundLensField):
                _canonical_float(si_value(field.peak_magnetic_field, "tesla"))
                _vector_si(field.center, "meter")
                _canonical_float(si_value(field.characteristic_length, "meter"))
                _canonical_float(si_value(field.validity_radius, "meter"))
                for value in field.validity_axial_domain:
                    _canonical_float(si_value(value, "meter"))
            elif isinstance(field, IdealParallelPlateGapField):
                gap_length_m = _canonical_float(si_value(field.gap_length, "meter"))
                gap_voltage_v = _canonical_float(si_value(field.gap_voltage, "volt"))
                _canonical_float(0.5 * gap_length_m)
                _canonical_float(-gap_voltage_v / gap_length_m)
                _vector_si(field.center, "meter")
                _canonical_float(si_value(field.validity_radius, "meter"))
            else:
                _canonical_float(field.strength_si())
                _vector_si(field.center, "meter")
                orientation_rad = _canonical_float(si_value(field.orientation, "radian"))
                _canonical_float(math.cos(orientation_rad))
                _canonical_float(math.sin(orientation_rad))
                _canonical_float(si_value(field.validity_radius, "meter"))
                for value in field.validity_axial_domain:
                    _canonical_float(si_value(value, "meter"))
    except (ArithmeticError, TypeError, ValueError):
        return NativeStaticFieldProgramV2Eligibility(
            eligible=False,
            reason="derived_value_is_not_finite",
            detail="SI conversion or a kernel-derived ABI v2 value is not finite",
        )
    return NativeStaticFieldProgramV2Eligibility(
        eligible=True,
        reason="eligible",
        detail="active fields are exactly representable by native static-field program v2",
    )


def compile_native_static_field_program_v2(
    fields: Sequence[object],
    *,
    response_models: Sequence[object] = (),
) -> NativeStaticFieldProgramV2:
    """Compile runtime-active fields into a canonical ordered ABI-v2 descriptor."""

    eligibility = native_static_field_program_v2_eligibility(
        fields, response_models=response_models
    )
    if not eligibility.eligible:
        raise ValueError(
            "native static-field program v2 is ineligible: "
            f"{eligibility.reason}: {eligibility.detail}"
        )
    typed_fields = cast(Sequence[_SupportedField], fields)
    identities: list[NativeStaticFieldV2Identity] = []
    opcodes: list[NativeStaticFieldV2Opcode] = []
    for declaration_index, field in enumerate(typed_fields):
        identities.append(
            NativeStaticFieldV2Identity(
                declaration_index=declaration_index,
                name=field.name,
                type=field.type,
            )
        )
        if isinstance(field, UniformField):
            opcodes.append(
                NativeUniformFieldV2Opcode(
                    declaration_index=declaration_index,
                    name=field.name,
                    electric_v_per_m=_vector_si(field.electric, "volt / meter"),
                    magnetic_t=_vector_si(field.magnetic, "tesla"),
                    approximation=field.approximation,
                    provenance=field.provenance,
                )
            )
            continue
        if isinstance(field, GlaserRoundLensField):
            opcodes.append(
                NativeGlaserRoundLensV2Opcode(
                    declaration_index=declaration_index,
                    name=field.name,
                    peak_magnetic_field_t=_canonical_float(
                        si_value(field.peak_magnetic_field, "tesla")
                    ),
                    center_m=_vector_si(field.center, "meter"),
                    characteristic_length_m=_canonical_float(
                        si_value(field.characteristic_length, "meter")
                    ),
                    validity_radius_m=_canonical_float(
                        si_value(field.validity_radius, "meter")
                    ),
                    validity_axial_domain_global_z_m=cast(
                        tuple[float, float],
                        tuple(
                            _canonical_float(si_value(value, "meter"))
                            for value in field.validity_axial_domain
                        ),
                    ),
                    approximation=field.approximation,
                    provenance=field.provenance,
                    trajectory_assumption=field.trajectory_assumption,
                    evaluation_dtype=field.evaluation_dtype,
                )
            )
            continue
        if isinstance(field, IdealParallelPlateGapField):
            axis_index = {"x": 0, "y": 1, "z": 2}[field.axis]
            gap_length_m = _canonical_float(si_value(field.gap_length, "meter"))
            gap_voltage_v = _canonical_float(si_value(field.gap_voltage, "volt"))
            electric = [0.0, 0.0, 0.0]
            electric[axis_index] = _canonical_float(-gap_voltage_v / gap_length_m)
            opcodes.append(
                NativeIdealParallelPlateGapV2Opcode(
                    declaration_index=declaration_index,
                    name=field.name,
                    axis=field.axis,
                    axis_index=axis_index,
                    center_m=_vector_si(field.center, "meter"),
                    gap_length_m=gap_length_m,
                    half_gap_length_m=_canonical_float(0.5 * gap_length_m),
                    gap_voltage_v=gap_voltage_v,
                    interior_electric_field_v_per_m=cast(
                        tuple[float, float, float], tuple(electric)
                    ),
                    validity_radius_m=_canonical_float(
                        si_value(field.validity_radius, "meter")
                    ),
                    approximation=field.approximation,
                    provenance=field.provenance,
                    potential_reference=field.potential_reference,
                    voltage_semantics=field.voltage_semantics,
                    support_policy=field.support_policy,
                    calibrated_geometry=field.calibrated_geometry,
                    manufacturer_calibrated=field.manufacturer_calibrated,
                    manufacturer_claim=field.manufacturer_claim,
                    trajectory_assumption=field.trajectory_assumption,
                    time_dependence=field.time_dependence,
                    evaluation_dtype=field.evaluation_dtype,
                )
            )
            continue
        orientation_rad = _canonical_float(si_value(field.orientation, "radian"))
        opcodes.append(
            NativeIdealMagneticMultipoleV2Opcode(
                declaration_index=declaration_index,
                name=field.name,
                order=field.order,
                strength_si_t_per_m_power_order_minus_one=_canonical_float(
                    field.strength_si()
                ),
                strength_length_exponent=field.order - 1,
                center_m=_vector_si(field.center, "meter"),
                orientation_rad=orientation_rad,
                orientation_cos=_canonical_float(math.cos(orientation_rad)),
                orientation_sin=_canonical_float(math.sin(orientation_rad)),
                validity_radius_m=_canonical_float(
                    si_value(field.validity_radius, "meter")
                ),
                validity_axial_domain_relative_to_center_m=cast(
                    tuple[float, float],
                    tuple(
                        _canonical_float(si_value(value, "meter"))
                        for value in field.validity_axial_domain
                    ),
                ),
                approximation=field.approximation,
                convention=field.convention,
                provenance=field.provenance,
                calibrated_geometry=field.calibrated_geometry,
                manufacturer_claim=field.manufacturer_claim,
                trajectory_assumption=field.trajectory_assumption,
                time_dependence=field.time_dependence,
                evaluation_dtype=field.evaluation_dtype,
            )
        )

    payload: dict[str, Any] = {
        "descriptor_version": NATIVE_STATIC_FIELD_PROGRAM_V2_VERSION,
        "abi_version": NATIVE_STATIC_FIELD_PROGRAM_V2_ABI_VERSION,
        "coordinate_convention": "right_handed_global_cartesian_xyz",
        "field_coordinate_frame": "global",
        "component_transform_field_effect": "none_fields_are_already_global",
        "time_semantics": "static_prescribed_fields_only",
        "sampling_semantics": (
            "all_opcodes_at_one_predicted_second_order_spatial_midpoint"
        ),
        "superposition_semantics": (
            "electric_and_magnetic_terms_left_folded_in_active_field_declaration_order"
        ),
        "validity_semantics": (
            "hard_error_at_initial_predicted_midpoint_and_returned_positions_"
            "for_every_bounded_opcode"
        ),
        "gap_support_semantics": (
            "closed_axial_gap_includes_both_faces_and_is_zero_outside"
        ),
        "multipole_support_semantics": (
            "validity_domain_is_not_finite_support_and_field_is_z_invariant_within_it"
        ),
        "descriptor_numeric_semantics": (
            "finite_binary64_si_source_and_kernel_derived_values"
        ),
        "response_model_semantics": (
            "response_models_not_supported_until_component_program_provenance_is_linked"
        ),
        "source_field_order": [item.model_dump(mode="json") for item in identities],
        "opcodes": [item.model_dump(mode="json") for item in opcodes],
    }
    return NativeStaticFieldProgramV2(
        **payload,
        payload_sha256=hashlib.sha256(_canonical_json_bytes(payload)).hexdigest(),
    )


__all__ = [
    "NATIVE_STATIC_FIELD_PROGRAM_V2_ABI_VERSION",
    "NATIVE_STATIC_FIELD_PROGRAM_V2_VERSION",
    "NativeGlaserRoundLensV2Opcode",
    "NativeIdealMagneticMultipoleV2Opcode",
    "NativeIdealParallelPlateGapV2Opcode",
    "NativeStaticFieldProgramV2",
    "NativeStaticFieldProgramV2Eligibility",
    "NativeStaticFieldV2Identity",
    "NativeStaticFieldV2Opcode",
    "NativeUniformFieldV2Opcode",
    "compile_native_static_field_program_v2",
    "native_static_field_program_v2_eligibility",
]
