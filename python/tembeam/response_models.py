"""Typed, auditable static component-response declarations.

The first response model is intentionally narrow.  It maps a constant magnetic
deflector current to the signed strength of one ideal global dipole field.  It
does not claim waveform response, hysteresis, saturation, temperature response,
cross-talk, fringe fields, or a spatial field shape.
"""

from __future__ import annotations

import math
from datetime import date
from typing import Literal

from pydantic import Field, field_validator, model_validator

from .base import StrictModel
from .units import ElectricCurrent, MagneticFluxDensity, si_value


STATIC_DIPOLE_STRENGTH_CALIBRATION_APPROXIMATION = (
    "static_piecewise_linear_dipole_strength_calibration"
)


class CalibrationProvenance(StrictModel):
    """Mandatory evidence and applicability metadata for a response model."""

    calibration_identifier: str = Field(min_length=1)
    evidence_scope: Literal[
        "hardware_calibration",
        "digitized_published_data",
        "user_supplied_measurements",
        "manufactured_software_validation",
    ]
    manufacturer: str = Field(min_length=1)
    instrument_model: str = Field(min_length=1)
    configuration_identifier: str = Field(min_length=1)
    serial_identifier: str = Field(min_length=1)
    parameter_name: Literal["signed_dipole_strength"] = "signed_dipole_strength"
    input_unit: Literal["ampere"] = "ampere"
    output_unit: Literal["tesla"] = "tesla"
    calibration_date: date
    measurement_conditions: str = Field(min_length=1)
    processing_history: list[str] = Field(min_length=1)
    source_uri: str = Field(min_length=1)
    citation: str = Field(min_length=1)
    source_page: str = Field(min_length=1)
    source_payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    access_date: date
    license_identifier: str = Field(min_length=1)
    redistribution_permission: Literal["permitted", "restricted", "unknown"]
    confidence: Literal["low", "medium", "high"]
    measurement_probe: str = Field(min_length=1)
    field_coordinate_frame: Literal["global_cartesian_xyz"] = "global_cartesian_xyz"
    sign_convention: Literal[
        "positive_strength_means_at_zero_pole_frame_angle_B_global_plus_y"
    ] = "positive_strength_means_at_zero_pole_frame_angle_B_global_plus_y"

    @field_validator(
        "calibration_identifier",
        "manufacturer",
        "instrument_model",
        "configuration_identifier",
        "serial_identifier",
        "measurement_conditions",
        "source_uri",
        "citation",
        "source_page",
        "license_identifier",
        "measurement_probe",
    )
    @classmethod
    def text_is_not_only_whitespace(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("calibration provenance text cannot be only whitespace")
        return value

    @field_validator("processing_history")
    @classmethod
    def processing_steps_are_explicit(cls, value: list[str]) -> list[str]:
        if any(not step.strip() for step in value):
            raise ValueError("calibration processing history cannot contain blank steps")
        return value


def _validate_observation_uncertainties(
    *,
    current_standard_uncertainty: ElectricCurrent,
    strength_standard_uncertainty: MagneticFluxDensity,
) -> None:
    if si_value(current_standard_uncertainty, "ampere") <= 0.0:
        raise ValueError("current_standard_uncertainty must be positive")
    if si_value(strength_standard_uncertainty, "tesla") <= 0.0:
        raise ValueError("strength_standard_uncertainty must be positive")


class DipoleStrengthTrainingObservation(StrictModel):
    """Raw observation included in the piecewise-linear calibration fit."""

    observation_id: str = Field(min_length=1)
    source_record_reference: str = Field(min_length=1)
    role: Literal["training"] = "training"
    current: ElectricCurrent
    current_standard_uncertainty: ElectricCurrent
    strength: MagneticFluxDensity
    strength_standard_uncertainty: MagneticFluxDensity

    @field_validator("observation_id", "source_record_reference")
    @classmethod
    def identifiers_are_not_only_whitespace(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("observation identifiers cannot be only whitespace")
        return value

    @model_validator(mode="after")
    def uncertainties_are_positive(self) -> "DipoleStrengthTrainingObservation":
        _validate_observation_uncertainties(
            current_standard_uncertainty=self.current_standard_uncertainty,
            strength_standard_uncertainty=self.strength_standard_uncertainty,
        )
        return self


class DipoleStrengthHoldoutObservation(StrictModel):
    """Independent observation reserved exclusively for response validation."""

    observation_id: str = Field(min_length=1)
    source_record_reference: str = Field(min_length=1)
    role: Literal["holdout"] = "holdout"
    excluded_from_fit: Literal[True]
    current: ElectricCurrent
    current_standard_uncertainty: ElectricCurrent
    strength: MagneticFluxDensity
    strength_standard_uncertainty: MagneticFluxDensity

    @field_validator("observation_id", "source_record_reference")
    @classmethod
    def identifiers_are_not_only_whitespace(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("observation identifiers cannot be only whitespace")
        return value

    @model_validator(mode="after")
    def uncertainties_are_positive(self) -> "DipoleStrengthHoldoutObservation":
        _validate_observation_uncertainties(
            current_standard_uncertainty=self.current_standard_uncertainty,
            strength_standard_uncertainty=self.strength_standard_uncertainty,
        )
        return self


class CalibrationAcceptanceCriteriaProvenance(StrictModel):
    """Attestation that holdout gates were fixed before holdout evaluation."""

    preregistered: Literal[True]
    registered_before_holdout_evaluation: Literal[True]
    registration_identifier: str = Field(min_length=1)
    registration_date: date
    source_uri: str = Field(min_length=1)
    citation: str = Field(min_length=1)
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_validator("registration_identifier", "source_uri", "citation")
    @classmethod
    def registration_text_is_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("acceptance-criteria provenance text cannot be blank")
        return value


class StaticDipoleStrengthCalibration(StrictModel):
    """Static piecewise-linear current-to-dipole-strength response evidence."""

    type: Literal["static_dipole_strength_calibration"] = (
        "static_dipole_strength_calibration"
    )
    name: str = Field(min_length=1)
    model_version: Literal["1.0"] = "1.0"
    component_reference: str = Field(min_length=1)
    field_reference: str = Field(min_length=1)
    drive_name: Literal["current"] = "current"
    response_quantity: Literal["signed_dipole_strength"] = "signed_dipole_strength"
    model_scope: Literal["static_mean_dipole_strength_only"] = (
        "static_mean_dipole_strength_only"
    )
    interpolation: Literal["piecewise_linear"] = "piecewise_linear"
    extrapolation: Literal["error"] = "error"
    reference_training_current: ElectricCurrent
    training_observations: list[DipoleStrengthTrainingObservation] = Field(min_length=2)
    holdout_observations: list[DipoleStrengthHoldoutObservation] = Field(min_length=1)
    maximum_absolute_holdout_error: MagneticFluxDensity
    maximum_standardized_holdout_residual: float = Field(gt=0.0, le=3.0)
    acceptance_criteria_provenance: CalibrationAcceptanceCriteriaProvenance
    provenance: CalibrationProvenance

    @field_validator("name", "component_reference", "field_reference")
    @classmethod
    def references_are_not_only_whitespace(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("response-model names and references cannot be only whitespace")
        return value

    @model_validator(mode="after")
    def dataset_is_partitioned_and_covers_each_interval(
        self,
    ) -> "StaticDipoleStrengthCalibration":
        if self.provenance.calibration_identifier != self.name:
            raise ValueError(
                "calibration provenance calibration_identifier must equal response-model name"
            )
        if si_value(self.maximum_absolute_holdout_error, "tesla") <= 0.0:
            raise ValueError("maximum_absolute_holdout_error must be positive")

        training_currents = [
            si_value(observation.current, "ampere")
            for observation in self.training_observations
        ]
        if any(
            right <= left
            for left, right in zip(
                training_currents, training_currents[1:], strict=False
            )
        ):
            raise ValueError("training observation currents must be strictly increasing")

        holdout_currents = [
            si_value(observation.current, "ampere")
            for observation in self.holdout_observations
        ]
        if any(
            right <= left
            for left, right in zip(holdout_currents, holdout_currents[1:], strict=False)
        ):
            raise ValueError("holdout observation currents must be strictly increasing")

        observations = [*self.training_observations, *self.holdout_observations]
        observation_ids = [observation.observation_id for observation in observations]
        if len(observation_ids) != len(set(observation_ids)):
            raise ValueError("training and holdout observation_id values must be disjoint")
        source_records = [observation.source_record_reference for observation in observations]
        if len(source_records) != len(set(source_records)):
            raise ValueError(
                "training and holdout source_record_reference values must be disjoint"
            )

        reference_current = si_value(self.reference_training_current, "ampere")
        if sum(
            math.isclose(current, reference_current, rel_tol=1.0e-12, abs_tol=1.0e-15)
            for current in training_currents
        ) != 1:
            raise ValueError(
                "reference_training_current must identify exactly one training observation"
            )

        for lower, upper in zip(
            training_currents, training_currents[1:], strict=False
        ):
            if not any(lower < current < upper for current in holdout_currents):
                raise ValueError(
                    "every training interpolation interval requires an independent "
                    "strictly interior holdout observation"
                )
        return self

    def training_current_range_si(self) -> tuple[float, float]:
        """Return the closed calibrated current range in amperes."""

        return (
            si_value(self.training_observations[0].current, "ampere"),
            si_value(self.training_observations[-1].current, "ampere"),
        )

    def training_interval_index_for_closed_current_si(self, current_a: float) -> int:
        """Locate a finite current in a closed training interval; never extrapolate."""

        if not math.isfinite(current_a):
            raise ValueError("current must be finite")
        currents = [
            si_value(observation.current, "ampere")
            for observation in self.training_observations
        ]
        for index, (lower, upper) in enumerate(
            zip(currents, currents[1:], strict=False)
        ):
            if lower <= current_a <= upper:
                return index
        raise ValueError("current lies outside the closed calibrated training range")


ResponseModel = StaticDipoleStrengthCalibration
