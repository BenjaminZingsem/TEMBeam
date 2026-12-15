"""Ideal hard-edge electrostatic field between infinite parallel plates.

The plates are normal to one selected global Cartesian axis and separated by
``gap_length`` about ``center``.  The selected positive axis points from the
upstream/negative-axis electrode to the downstream/positive-axis electrode.
The signed accelerator-voltage convention is

``gap_voltage = phi(downstream electrode) - phi(upstream electrode)``.

The upstream region fixes the zero-potential gauge.  The potential rises
linearly across the gap and is continued as the constant ``gap_voltage`` in
the downstream region, making it continuous everywhere while the ideal
surface-charge sheets produce hard jumps in its gradient.  In terms of the
signed axial displacement ``s`` and gap ``g``,

``phi(s) = V * clip(s / g + 1/2, 0, 1)``

and the field is ``E = -(V/g) e_axis`` on the closed gap ``|s| <= g/2`` and
exactly zero outside it.  Thus a positive gap voltage gives an electron moving
downstream an ideal kinetic-energy increase of ``e V``.  This is an
infinite-plate, zero-fringing analytical reference field, not a calibrated
electrode model.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from .base import StrictModel
from .units import Length, quantity_type, si_value, u


ElectricPotential = quantity_type("volt", "electric potential")


class IdealParallelPlateGapField(StrictModel):
    """Uniform global-axis electric field in an ideal parallel-plate gap.

    ``center`` is the midpoint of the gap.  The negative-axis direction is
    upstream and the positive-axis direction is downstream.  ``validity_radius``
    is the radial distance from the selected global axis through ``center``;
    its boundary is inclusive.  Evaluation beyond that transverse validity
    radius is a hard error unless ``allow_explicit_extrapolation`` is selected.
    Axially, the model is defined everywhere: the field is uniform on the
    closed gap and identically zero beyond its two hard edges.
    """

    type: Literal["ideal_parallel_plate_gap"] = "ideal_parallel_plate_gap"
    name: str = Field(default="ideal_parallel_plate_gap", min_length=1)
    axis: Literal["x", "y", "z"]
    center: tuple[Length, Length, Length] = Field(
        default_factory=lambda: (0.0 * u.m, 0.0 * u.m, 0.0 * u.m)
    )
    gap_length: Length
    gap_voltage: ElectricPotential
    validity_radius: Length
    outside_validity: Literal["error", "allow_explicit_extrapolation"] = "error"

    approximation: Literal["infinite_parallel_plates_with_abrupt_hard_edges"] = (
        "infinite_parallel_plates_with_abrupt_hard_edges"
    )
    provenance: Literal["user_parameterized_analytical_reference_field"] = (
        "user_parameterized_analytical_reference_field"
    )
    field_coordinate_frame: Literal["global"] = "global"
    potential_reference: Literal["upstream_region_zero"] = "upstream_region_zero"
    voltage_semantics: Literal[
        "downstream_minus_upstream_electrode_potential"
    ] = "downstream_minus_upstream_electrode_potential"
    support_policy: Literal[
        "zero_outside_closed_gap_with_interior_field_on_faces"
    ] = "zero_outside_closed_gap_with_interior_field_on_faces"
    calibrated_geometry: Literal[False] = False
    manufacturer_calibrated: Literal[False] = False
    manufacturer_claim: Literal[False] = False
    trajectory_assumption: Literal["none"] = "none"
    time_dependence: Literal["static"] = "static"
    evaluation_dtype: Literal["float64"] = "float64"

    @model_validator(mode="after")
    def geometry_and_values_are_finite(self) -> "IdealParallelPlateGapField":
        center_m = [si_value(value, "meter") for value in self.center]
        gap_length_m = si_value(self.gap_length, "meter")
        validity_radius_m = si_value(self.validity_radius, "meter")
        voltage_v = si_value(self.gap_voltage, "volt")

        if not np.all(np.isfinite(center_m)):
            raise ValueError("center must be finite in SI units")
        if not np.isfinite(gap_length_m) or gap_length_m <= 0.0:
            raise ValueError("gap_length must be positive and finite in SI units")
        if not np.isfinite(validity_radius_m) or validity_radius_m <= 0.0:
            raise ValueError("validity_radius must be positive and finite in SI units")
        if not np.isfinite(voltage_v):
            raise ValueError(
                "gap_voltage must be finite in SI units"
            )
        return self

    @property
    def _axis_index(self) -> int:
        return {"x": 0, "y": 1, "z": 2}[self.axis]

    def _local_position_si(self, position_m: np.ndarray) -> np.ndarray:
        position = np.asarray(position_m, dtype=np.float64)
        if position.shape != (3,) or not np.all(np.isfinite(position)):
            raise ValueError("position_m must be a finite three-vector")

        center = np.asarray(
            [si_value(value, "meter") for value in self.center], dtype=np.float64
        )
        local = position - center
        transverse = np.delete(local, self._axis_index)
        radius = float(np.hypot(transverse[0], transverse[1]))
        if (
            radius > si_value(self.validity_radius, "meter")
            and self.outside_validity == "error"
        ):
            raise ValueError(
                "position lies outside the declared transverse validity radius"
            )
        return local

    @staticmethod
    def _validate_time(time_s: float) -> None:
        if np.ndim(time_s) != 0 or not np.isfinite(float(time_s)):
            raise ValueError("time_s must be finite")

    def potential_si(self, position_m: np.ndarray, time_s: float = 0.0) -> float:
        """Return potential in volts with the upstream region fixed at zero."""

        self._validate_time(time_s)
        local = self._local_position_si(position_m)
        gap_length_m = si_value(self.gap_length, "meter")
        voltage_v = si_value(self.gap_voltage, "volt")
        normalized_axial = float(local[self._axis_index]) / gap_length_m
        gap_fraction = float(np.clip(normalized_axial + 0.5, 0.0, 1.0))
        potential_v = voltage_v * gap_fraction
        if not np.isfinite(potential_v):
            raise FloatingPointError("parallel-plate potential is not finite")
        return float(potential_v)

    def evaluate_si(
        self, position_m: np.ndarray, time_s: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(E, B)`` in V/m and T in the global Cartesian frame."""

        self._validate_time(time_s)
        local = self._local_position_si(position_m)
        gap_length_m = si_value(self.gap_length, "meter")
        half_gap_m = 0.5 * gap_length_m
        electric = np.zeros(3, dtype=np.float64)
        if abs(float(local[self._axis_index])) <= half_gap_m:
            electric[self._axis_index] = -si_value(self.gap_voltage, "volt") / gap_length_m
        if not np.all(np.isfinite(electric)):
            raise FloatingPointError("parallel-plate field is not finite")
        return electric, np.zeros(3, dtype=np.float64)
