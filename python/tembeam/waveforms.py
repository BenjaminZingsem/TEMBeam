"""Strict, unit-aware declarations for time-dependent component controls.

Waveforms are part of the canonical scene contract even when the selected
execution backend cannot yet evaluate them.  Values retain their declared
units so voltage, current, field-strength, and future control channels can use
the same discriminated representation without erasing dimensional meaning.
"""

from __future__ import annotations

import math
from typing import Annotated, Literal, Union

import pint
from pydantic import Field, field_validator, model_validator

from .base import StrictModel
from .units import Angle, Time, si_value, u


Interpolation = Literal[
    "constant",
    "analytical",
    "zero_order_hold",
    "linear",
    "cubic",
    "monotone_cubic",
]
Extrapolation = Literal["error", "hold", "zero", "linear", "periodic"]


class QuantityValue(StrictModel):
    """A scalar physical value whose dimension is defined by its control channel."""

    value: float
    unit: str = Field(min_length=1)

    @model_validator(mode="after")
    def value_and_unit_are_physical(self) -> "QuantityValue":
        if not math.isfinite(self.value):
            raise ValueError("waveform values must be finite")
        try:
            quantity = self.value * u(self.unit)
        except (pint.PintError, ValueError) as exc:
            raise ValueError(f"invalid waveform unit {self.unit!r}") from exc
        if quantity.magnitude is None or not math.isfinite(float(quantity.magnitude)):
            raise ValueError("waveform values must be finite scalars")
        return self

    def quantity(self) -> pint.Quantity:
        return self.value * u(self.unit)


class ClockReference(StrictModel):
    """Clock and trigger metadata shared by every waveform."""

    name: str = Field(default="simulation_clock", min_length=1)
    domain: Literal["global", "component_local", "external"] = "global"
    epoch: Time = Field(default_factory=lambda: 0.0 * u.s)
    trigger_time: Time | None = None
    synchronization_group: str | None = Field(default=None, min_length=1)


class WaveformUncertainty(StrictModel):
    standard_deviation: QuantityValue
    confidence_level: float | None = Field(default=None, gt=0.0, lt=1.0)
    source: str = Field(min_length=1)


def _require_uncertainty_dimension(
    uncertainty: WaveformUncertainty | None, expected_unit: pint.Unit
) -> None:
    if uncertainty is None:
        return
    try:
        uncertainty.standard_deviation.quantity().to(expected_unit)
    except pint.DimensionalityError as exc:
        raise ValueError("waveform uncertainty must match the waveform value dimension") from exc


class WaveformDeclaration(StrictModel):
    """Metadata required for reproducible time-control interpretation."""

    clock: ClockReference = Field(default_factory=ClockReference)
    absolute_phase: Angle = Field(default_factory=lambda: 0.0 * u.rad)
    interpolation: Interpolation
    extrapolation: Extrapolation
    uncertainty: WaveformUncertainty | None = None


class Constant(WaveformDeclaration):
    type: Literal["constant"] = "constant"
    value: QuantityValue
    interpolation: Literal["constant"] = "constant"
    extrapolation: Literal["hold", "error"] = "hold"

    @model_validator(mode="after")
    def uncertainty_matches_value(self) -> "Constant":
        _require_uncertainty_dimension(self.uncertainty, self.value.quantity().units)
        return self


class Sine(WaveformDeclaration):
    type: Literal["sine"] = "sine"
    offset: QuantityValue
    amplitude: QuantityValue
    frequency: QuantityValue
    interpolation: Literal["analytical"] = "analytical"
    extrapolation: Literal["periodic", "error"] = "periodic"

    @model_validator(mode="after")
    def sine_dimensions_are_consistent(self) -> "Sine":
        try:
            self.amplitude.quantity().to(self.offset.quantity().units)
            frequency = self.frequency.quantity().to("hertz")
        except pint.DimensionalityError as exc:
            raise ValueError("sine offset/amplitude must match and frequency must be a rate") from exc
        if float(frequency.magnitude) <= 0.0:
            raise ValueError("sine frequency must be positive")
        _require_uncertainty_dimension(self.uncertainty, self.offset.quantity().units)
        return self


class WaveformPoint(StrictModel):
    time: Time
    value: QuantityValue


class Piecewise(WaveformDeclaration):
    type: Literal["piecewise"] = "piecewise"
    points: list[WaveformPoint] = Field(min_length=2)
    interpolation: Literal["zero_order_hold", "linear"] = "zero_order_hold"
    extrapolation: Literal["error", "hold", "zero", "linear"] = "error"
    continuity: Literal["discontinuous", "c0"] = "discontinuous"

    @model_validator(mode="after")
    def points_are_ordered_and_compatible(self) -> "Piecewise":
        times = [si_value(point.time, "second") for point in self.points]
        if any(right <= left for left, right in zip(times, times[1:], strict=False)):
            raise ValueError("piecewise waveform times must be strictly increasing")
        reference_unit = self.points[0].value.quantity().units
        try:
            for point in self.points[1:]:
                point.value.quantity().to(reference_unit)
        except pint.DimensionalityError as exc:
            raise ValueError("all piecewise values must have compatible dimensions") from exc
        if self.continuity == "c0" and self.interpolation == "zero_order_hold":
            raise ValueError("zero-order-hold interpolation is declared discontinuous")
        _require_uncertainty_dimension(self.uncertainty, reference_unit)
        return self


class Tabulated(WaveformDeclaration):
    type: Literal["tabulated"] = "tabulated"
    uri: str = Field(min_length=1)
    time_dataset: str = Field(min_length=1)
    value_dataset: str = Field(min_length=1)
    time_unit: str = Field(min_length=1)
    value_unit: str = Field(min_length=1)
    checksum_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    interpolation: Literal["zero_order_hold", "linear", "cubic", "monotone_cubic"] = "linear"
    extrapolation: Literal["error", "hold", "zero", "linear", "periodic"] = "error"

    @field_validator("time_unit")
    @classmethod
    def time_unit_is_temporal(cls, value: str) -> str:
        try:
            (1.0 * u(value)).to("second")
        except (pint.PintError, pint.DimensionalityError, ValueError) as exc:
            raise ValueError("tabulated waveform time_unit must be a time unit") from exc
        return value

    @field_validator("value_unit")
    @classmethod
    def value_unit_is_known(cls, value: str) -> str:
        try:
            u(value)
        except (pint.PintError, ValueError) as exc:
            raise ValueError("tabulated waveform value_unit is invalid") from exc
        return value

    @model_validator(mode="after")
    def uncertainty_matches_value(self) -> "Tabulated":
        _require_uncertainty_dimension(self.uncertainty, u(self.value_unit).units)
        return self


Waveform = Annotated[
    Union[Constant, Sine, Piecewise, Tabulated],
    Field(discriminator="type"),
]


def waveform_dimension(waveform: Waveform) -> pint.Unit:
    """Return the declared value dimension for component-level validation."""

    if isinstance(waveform, Constant):
        return waveform.value.quantity().units
    if isinstance(waveform, Sine):
        return waveform.offset.quantity().units
    if isinstance(waveform, Piecewise):
        return waveform.points[0].value.quantity().units
    return u(waveform.value_unit)


def require_waveform_dimension(waveform: Waveform, expected_unit: str, channel: str) -> None:
    try:
        (1.0 * waveform_dimension(waveform)).to(expected_unit)
    except pint.DimensionalityError as exc:
        raise ValueError(f"{channel} waveform values must be compatible with {expected_unit}") from exc
