"""Versioned descriptor for the first fused native static-field program.

The compiler in this module deliberately accepts *runtime-active* fields, not
an entire :class:`~tembeam.simulation.Simulation`.  Its caller is responsible
for applying component enablement and any response adjustment before this
boundary.  Native program v1 nevertheless rejects scenes that declare response
models: support for calibrated response provenance must be designed into a
later ABI rather than being silently discarded here.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from typing import Any, Literal, cast

from pydantic import Field, FiniteFloat, model_validator

from .base import StrictModel
from .fields import GlaserRoundLensField, UniformField
from .units import si_value


NATIVE_STATIC_FIELD_PROGRAM_VERSION = "tembeam.native_static_field_program.v1"
NATIVE_STATIC_FIELD_PROGRAM_ABI_VERSION = 1

_EligibilityReason = Literal[
    "eligible",
    "response_models_not_supported",
    "no_active_fields",
    "glaser_field_required",
    "unsupported_field_type",
    "glaser_requires_hard_error_validity",
    "duplicate_field_names",
    "uniform_aggregate_is_not_finite",
]


def _canonical_float(value: float) -> float:
    """Return a finite float while giving signed zero one representation."""

    result = float(value)
    if not math.isfinite(result):
        raise ValueError("native static-field program values must be finite")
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


class NativeStaticFieldProgramEligibility(StrictModel):
    """Structured result explaining whether native program v1 can represent fields."""

    eligible: bool
    reason: _EligibilityReason
    detail: str = Field(min_length=1)

    @model_validator(mode="after")
    def reason_matches_boolean(self) -> "NativeStaticFieldProgramEligibility":
        if self.eligible != (self.reason == "eligible"):
            raise ValueError("eligible must be true exactly when reason is 'eligible'")
        return self


class NativeStaticFieldIdentity(StrictModel):
    declaration_index: int = Field(strict=True, ge=0)
    name: str = Field(min_length=1)
    type: Literal["uniform", "glaser_round_lens"]


class NativeUniformFieldAggregate(StrictModel):
    """Declaration-order sum of all uniform fields in SI units."""

    source_count: int = Field(strict=True, ge=0)
    source_names: tuple[str, ...] = ()
    electric_v_per_m: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    magnetic_t: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    aggregation_semantics: Literal["left_fold_in_active_field_declaration_order"] = (
        "left_fold_in_active_field_declaration_order"
    )

    @model_validator(mode="after")
    def source_metadata_agrees(self) -> "NativeUniformFieldAggregate":
        if self.source_count != len(self.source_names):
            raise ValueError("uniform source_count must match source_names")
        if len(self.source_names) != len(set(self.source_names)):
            raise ValueError("uniform source_names must be unique")
        return self


class NativeGlaserRoundLensDescriptor(StrictModel):
    declaration_index: int = Field(strict=True, ge=0)
    type: Literal["glaser_round_lens"] = "glaser_round_lens"
    name: str = Field(min_length=1)
    peak_magnetic_field_t: FiniteFloat
    center_m: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    characteristic_length_m: FiniteFloat = Field(gt=0.0)
    validity_radius_m: FiniteFloat = Field(gt=0.0)
    validity_axial_domain_m: tuple[FiniteFloat, FiniteFloat]
    outside_validity: Literal["error"] = "error"
    approximation: Literal[
        "third_order_near_axis_source_free_expansion_of_glaser_axial_field"
    ]
    provenance: Literal["analytical_glaser_profile_user_parameters"]
    trajectory_assumption: Literal["none"] = "none"
    evaluation_dtype: Literal["float64"] = "float64"

    @model_validator(mode="after")
    def axial_domain_is_ordered(self) -> "NativeGlaserRoundLensDescriptor":
        if self.validity_axial_domain_m[0] >= self.validity_axial_domain_m[1]:
            raise ValueError("validity_axial_domain_m must be strictly increasing")
        return self


class NativeStaticFieldProgram(StrictModel):
    """Canonical, digest-attested SI descriptor for fused native execution."""

    descriptor_version: Literal["tembeam.native_static_field_program.v1"] = (
        NATIVE_STATIC_FIELD_PROGRAM_VERSION
    )
    abi_version: Literal[1] = NATIVE_STATIC_FIELD_PROGRAM_ABI_VERSION
    coordinate_convention: Literal["right_handed_global_cartesian_xyz"] = (
        "right_handed_global_cartesian_xyz"
    )
    field_coordinate_frame: Literal["global"] = "global"
    time_semantics: Literal["static_prescribed_fields_only"] = (
        "static_prescribed_fields_only"
    )
    sampling_semantics: Literal[
        "all_fields_at_one_predicted_second_order_spatial_midpoint"
    ] = "all_fields_at_one_predicted_second_order_spatial_midpoint"
    superposition_semantics: Literal[
        "uniform_left_fold_then_glaser_left_fold_in_declaration_order"
    ] = "uniform_left_fold_then_glaser_left_fold_in_declaration_order"
    validity_semantics: Literal[
        "hard_error_if_any_glaser_sample_is_outside_its_declared_validity"
    ] = "hard_error_if_any_glaser_sample_is_outside_its_declared_validity"
    descriptor_numeric_semantics: Literal["finite_binary64_si_values"] = (
        "finite_binary64_si_values"
    )
    response_model_semantics: Literal["response_models_not_supported"] = (
        "response_models_not_supported"
    )
    source_field_order: tuple[NativeStaticFieldIdentity, ...]
    uniform: NativeUniformFieldAggregate
    glaser_fields: tuple[NativeGlaserRoundLensDescriptor, ...]
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    def _payload_without_digest(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude={"payload_sha256"})

    def expected_payload_sha256(self) -> str:
        return hashlib.sha256(_canonical_json_bytes(self._payload_without_digest())).hexdigest()

    @model_validator(mode="after")
    def structure_and_digest_are_canonical(self) -> "NativeStaticFieldProgram":
        identities = self.source_field_order
        indices = [identity.declaration_index for identity in identities]
        if indices != list(range(len(identities))):
            raise ValueError("source field declaration indices must be contiguous and ordered")
        names = [identity.name for identity in identities]
        if len(names) != len(set(names)):
            raise ValueError("source field names must be unique")

        expected_uniform_names = tuple(
            identity.name for identity in identities if identity.type == "uniform"
        )
        if self.uniform.source_names != expected_uniform_names:
            raise ValueError("uniform sources must match source_field_order")

        expected_glaser_identities = tuple(
            identity for identity in identities if identity.type == "glaser_round_lens"
        )
        if not expected_glaser_identities:
            raise ValueError("native static-field program v1 requires at least one Glaser field")
        if len(self.glaser_fields) != len(expected_glaser_identities):
            raise ValueError("glaser_fields must cover every Glaser source exactly once")
        for descriptor, identity in zip(
            self.glaser_fields, expected_glaser_identities, strict=True
        ):
            if (
                descriptor.declaration_index != identity.declaration_index
                or descriptor.name != identity.name
                or descriptor.type != identity.type
            ):
                raise ValueError("glaser_fields must follow source declaration order")

        if self.payload_sha256 != self.expected_payload_sha256():
            raise ValueError("native static-field program payload SHA-256 does not match")
        return self

    def to_json_safe(self) -> dict[str, Any]:
        """Revalidate nested state and return built-in canonical descriptor values."""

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


def native_static_field_program_eligibility(
    fields: Sequence[object],
    *,
    response_models: Sequence[object] = (),
) -> NativeStaticFieldProgramEligibility:
    """Report whether active fields can be represented exactly by native ABI v1."""

    if response_models:
        return NativeStaticFieldProgramEligibility(
            eligible=False,
            reason="response_models_not_supported",
            detail="native static-field program v1 does not carry response-model provenance",
        )
    if not fields:
        return NativeStaticFieldProgramEligibility(
            eligible=False,
            reason="no_active_fields",
            detail="native static-field program v1 requires active fields",
        )
    unsupported = next(
        (field for field in fields if not isinstance(field, (UniformField, GlaserRoundLensField))),
        None,
    )
    if unsupported is not None:
        return NativeStaticFieldProgramEligibility(
            eligible=False,
            reason="unsupported_field_type",
            detail=f"unsupported active field type: {type(unsupported).__name__}",
        )
    typed_fields = cast(Sequence[UniformField | GlaserRoundLensField], fields)
    names = [field.name for field in typed_fields]
    if len(names) != len(set(names)):
        return NativeStaticFieldProgramEligibility(
            eligible=False,
            reason="duplicate_field_names",
            detail="active field names must be unique at native program compilation",
        )
    glasers = [field for field in typed_fields if isinstance(field, GlaserRoundLensField)]
    if not glasers:
        return NativeStaticFieldProgramEligibility(
            eligible=False,
            reason="glaser_field_required",
            detail="native static-field program v1 requires at least one Glaser field",
        )
    extrapolating = next(
        (field for field in glasers if field.outside_validity != "error"),
        None,
    )
    if extrapolating is not None:
        return NativeStaticFieldProgramEligibility(
            eligible=False,
            reason="glaser_requires_hard_error_validity",
            detail=(
                f"Glaser field {extrapolating.name!r} permits extrapolation; "
                "native program v1 requires outside_validity='error'"
            ),
        )

    electric = [0.0, 0.0, 0.0]
    magnetic = [0.0, 0.0, 0.0]
    for field in typed_fields:
        if not isinstance(field, UniformField):
            continue
        field_electric = _vector_si(field.electric, "volt / meter")
        field_magnetic = _vector_si(field.magnetic, "tesla")
        for axis in range(3):
            electric[axis] += field_electric[axis]
            magnetic[axis] += field_magnetic[axis]
            if not math.isfinite(electric[axis]) or not math.isfinite(magnetic[axis]):
                return NativeStaticFieldProgramEligibility(
                    eligible=False,
                    reason="uniform_aggregate_is_not_finite",
                    detail="declaration-order uniform field aggregation overflowed",
                )

    return NativeStaticFieldProgramEligibility(
        eligible=True,
        reason="eligible",
        detail="active fields are representable by native static-field program v1",
    )


def compile_native_static_field_program(
    fields: Sequence[object],
    *,
    response_models: Sequence[object] = (),
) -> NativeStaticFieldProgram:
    """Compile already-active fields into the canonical fused native descriptor.

    ``fields`` is consumed in its caller-provided declaration order. Uniform
    fields are left-folded in that order; Glaser descriptors retain their
    original indices and relative declaration order.
    """

    eligibility = native_static_field_program_eligibility(
        fields, response_models=response_models
    )
    if not eligibility.eligible:
        raise ValueError(
            f"native static-field program v1 is ineligible: "
            f"{eligibility.reason}: {eligibility.detail}"
        )
    typed_fields = cast(Sequence[UniformField | GlaserRoundLensField], fields)

    identities: list[NativeStaticFieldIdentity] = []
    uniform_names: list[str] = []
    electric = [0.0, 0.0, 0.0]
    magnetic = [0.0, 0.0, 0.0]
    glasers: list[NativeGlaserRoundLensDescriptor] = []
    for declaration_index, field in enumerate(typed_fields):
        identities.append(
            NativeStaticFieldIdentity(
                declaration_index=declaration_index,
                name=field.name,
                type=field.type,
            )
        )
        if isinstance(field, UniformField):
            uniform_names.append(field.name)
            field_electric = _vector_si(field.electric, "volt / meter")
            field_magnetic = _vector_si(field.magnetic, "tesla")
            for axis in range(3):
                electric[axis] = _canonical_float(electric[axis] + field_electric[axis])
                magnetic[axis] = _canonical_float(magnetic[axis] + field_magnetic[axis])
            continue
        glasers.append(
            NativeGlaserRoundLensDescriptor(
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
                validity_axial_domain_m=cast(
                    tuple[float, float],
                    tuple(
                        _canonical_float(si_value(value, "meter"))
                        for value in field.validity_axial_domain
                    ),
                ),
                approximation=field.approximation,
                provenance=field.provenance,
            )
        )

    payload: dict[str, Any] = {
        "descriptor_version": NATIVE_STATIC_FIELD_PROGRAM_VERSION,
        "abi_version": NATIVE_STATIC_FIELD_PROGRAM_ABI_VERSION,
        "coordinate_convention": "right_handed_global_cartesian_xyz",
        "field_coordinate_frame": "global",
        "time_semantics": "static_prescribed_fields_only",
        "sampling_semantics": "all_fields_at_one_predicted_second_order_spatial_midpoint",
        "superposition_semantics": (
            "uniform_left_fold_then_glaser_left_fold_in_declaration_order"
        ),
        "validity_semantics": (
            "hard_error_if_any_glaser_sample_is_outside_its_declared_validity"
        ),
        "descriptor_numeric_semantics": "finite_binary64_si_values",
        "response_model_semantics": "response_models_not_supported",
        "source_field_order": [item.model_dump(mode="json") for item in identities],
        "uniform": NativeUniformFieldAggregate(
            source_count=len(uniform_names),
            source_names=tuple(uniform_names),
            electric_v_per_m=cast(tuple[float, float, float], tuple(electric)),
            magnetic_t=cast(tuple[float, float, float], tuple(magnetic)),
        ).model_dump(mode="json"),
        "glaser_fields": [item.model_dump(mode="json") for item in glasers],
    }
    return NativeStaticFieldProgram(
        **payload,
        payload_sha256=hashlib.sha256(_canonical_json_bytes(payload)).hexdigest(),
    )


__all__ = [
    "NATIVE_STATIC_FIELD_PROGRAM_ABI_VERSION",
    "NATIVE_STATIC_FIELD_PROGRAM_VERSION",
    "NativeGlaserRoundLensDescriptor",
    "NativeStaticFieldIdentity",
    "NativeStaticFieldProgram",
    "NativeStaticFieldProgramEligibility",
    "NativeUniformFieldAggregate",
    "compile_native_static_field_program",
    "native_static_field_program_eligibility",
]
