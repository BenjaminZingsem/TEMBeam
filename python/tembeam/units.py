"""Unit handling at TEMBeam's public and serialization boundaries.

Bare numeric values are deliberately rejected for physical quantities.  A
number acquires physical meaning only when accompanied by an explicit unit.
"""

from __future__ import annotations

from typing import Annotated, Any

import numpy as np
import pint
from pydantic import PlainSerializer, PlainValidator, WithJsonSchema


u = pint.UnitRegistry(autoconvert_offset_to_baseunit=True)
ureg = u
Q_ = u.Quantity
Quantity = pint.Quantity


def _quantity_schema(canonical_unit: str, description: str) -> dict[str, Any]:
    return {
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
        "description": f"{description}; compatible with {canonical_unit}. Bare numbers are invalid.",
        "x-tembeam-canonical-unit": canonical_unit,
    }


def _serialize_quantity(value: Quantity) -> dict[str, float | str]:
    return {"value": float(value.magnitude), "unit": f"{value.units:~}"}


def quantity_type(canonical_unit: str, description: str):
    """Create a Pydantic annotation for a scalar quantity of a dimension."""

    def parse(value: Any) -> Quantity:
        if isinstance(value, Quantity):
            quantity = value
        elif isinstance(value, str):
            try:
                quantity = u.Quantity(value)
            except (pint.PintError, ValueError) as exc:
                raise ValueError(f"invalid {description}: {value!r}") from exc
        elif isinstance(value, dict):
            if set(value) != {"value", "unit"}:
                raise ValueError("quantity objects require exactly 'value' and 'unit'")
            if isinstance(value["value"], bool) or not isinstance(value["value"], (int, float)):
                raise ValueError("quantity value must be a number")
            if not isinstance(value["unit"], str) or not value["unit"].strip():
                raise ValueError("quantity unit must be a non-empty string")
            quantity = u.Quantity(value["value"], value["unit"])
        else:
            raise ValueError(
                f"{description} requires an explicit unit; bare value {value!r} is invalid"
            )
        if np.ndim(quantity.magnitude) != 0:
            raise ValueError(f"{description} must be scalar")
        if not np.isfinite(float(quantity.magnitude)):
            raise ValueError(f"{description} must be finite")
        try:
            quantity.to(canonical_unit)
        except pint.DimensionalityError as exc:
            raise ValueError(
                f"{description} must be compatible with {canonical_unit}, got {quantity.units}"
            ) from exc
        return quantity

    return Annotated[
        Quantity,
        PlainValidator(parse),
        PlainSerializer(_serialize_quantity, return_type=dict),
        WithJsonSchema(_quantity_schema(canonical_unit, description)),
    ]


Length = quantity_type("meter", "length")
Time = quantity_type("second", "time")
Energy = quantity_type("joule", "energy")
Momentum = quantity_type("kilogram * meter / second", "kinetic momentum")
Velocity = quantity_type("meter / second", "velocity")
ElectricFieldStrength = quantity_type("volt / meter", "electric-field strength")
MagneticFluxDensity = quantity_type("tesla", "magnetic-flux density")
ElectricCurrent = quantity_type("ampere", "electric current")
ElectricCharge = quantity_type("coulomb", "electric charge")
Mass = quantity_type("kilogram", "mass")
Angle = quantity_type("radian", "angle")


def si_value(value: Quantity, unit: str) -> float:
    """Return a scalar in an explicitly named SI execution unit."""

    return float(value.to(unit).magnitude)
