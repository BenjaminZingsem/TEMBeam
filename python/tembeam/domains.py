"""Tracking domains, intentionally separate from field support and time limits."""

from __future__ import annotations

from typing import Annotated, Literal, Union

import numpy as np
from pydantic import AliasChoices, Field, model_validator

from .base import StrictModel
from .units import Length, si_value, u


BoundaryPolicy = Literal["terminate", "record_exit_and_remove"]


class AxisAlignedBox(StrictModel):
    type: Literal["axis_aligned_box"] = "axis_aligned_box"
    minimum: tuple[Length, Length, Length]
    maximum: tuple[Length, Length, Length]
    guard_region: Length = Field(default_factory=lambda: 0.0 * u.m)
    boundary_policy: BoundaryPolicy = "record_exit_and_remove"

    @model_validator(mode="after")
    def bounds_are_ordered(self) -> "AxisAlignedBox":
        low = np.asarray([si_value(v, "meter") for v in self.minimum])
        high = np.asarray([si_value(v, "meter") for v in self.maximum])
        if np.any(low >= high):
            raise ValueError("each box minimum must be less than its maximum")
        if si_value(self.guard_region, "meter") < 0.0:
            raise ValueError("guard_region cannot be negative")
        return self

    def contains_si(self, position_m: np.ndarray) -> bool:
        return self.signed_margin_si(position_m) >= 0.0

    def signed_margin_si(self, position_m: np.ndarray) -> float:
        """Signed distance-like margin: positive inside, zero on the boundary."""

        low = np.asarray([si_value(v, "meter") for v in self.minimum])
        high = np.asarray([si_value(v, "meter") for v in self.maximum])
        position = np.asarray(position_m, dtype=np.float64)
        if position.shape != (3,) or not np.all(np.isfinite(position)):
            raise ValueError("position_m must be a finite three-vector")
        return float(np.min(np.minimum(position - low, high - position)))


class Cylinder(StrictModel):
    type: Literal["cylinder"] = "cylinder"
    axis: Literal["x", "y", "z"] = "z"
    axial_min: Length = Field(validation_alias=AliasChoices("axial_min", "z_min"))
    axial_max: Length = Field(validation_alias=AliasChoices("axial_max", "z_max"))
    radius: Length
    center_transverse: tuple[Length, Length] = Field(
        default_factory=lambda: (0.0 * u.m, 0.0 * u.m)
    )
    guard_region: Length = Field(default_factory=lambda: 0.0 * u.m)
    boundary_policy: BoundaryPolicy = "record_exit_and_remove"

    @model_validator(mode="after")
    def dimensions_are_valid(self) -> "Cylinder":
        if si_value(self.axial_min, "meter") >= si_value(self.axial_max, "meter"):
            raise ValueError("axial_min must be less than axial_max")
        if si_value(self.radius, "meter") <= 0.0:
            raise ValueError("cylinder radius must be positive")
        if si_value(self.guard_region, "meter") < 0.0:
            raise ValueError("guard_region cannot be negative")
        return self

    def contains_si(self, position_m: np.ndarray) -> bool:
        return self.signed_margin_si(position_m) >= 0.0

    def signed_margin_si(self, position_m: np.ndarray) -> float:
        """Signed distance-like margin: positive inside, zero on the boundary."""

        position = np.asarray(position_m, dtype=np.float64)
        if position.shape != (3,) or not np.all(np.isfinite(position)):
            raise ValueError("position_m must be a finite three-vector")
        axial_index = {"x": 0, "y": 1, "z": 2}[self.axis]
        transverse_indices = [index for index in range(3) if index != axial_index]
        transverse_center = np.asarray([si_value(v, "meter") for v in self.center_transverse])
        transverse = position[transverse_indices] - transverse_center
        axial = float(position[axial_index])
        radial_margin = si_value(self.radius, "meter") - float(np.linalg.norm(transverse))
        return min(
            axial - si_value(self.axial_min, "meter"),
            si_value(self.axial_max, "meter") - axial,
            radial_margin,
        )


TrackingDomain = Annotated[Union[AxisAlignedBox, Cylinder], Field(discriminator="type")]
