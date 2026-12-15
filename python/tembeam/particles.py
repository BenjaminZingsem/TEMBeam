"""Particle state models with explicit kinetic-momentum conventions."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, FiniteFloat

from .base import StrictModel
from .constants import ELECTRON_CHARGE_C, ELECTRON_MASS_KG
from .units import ElectricCharge, Length, Mass, Momentum, Time, u


class ParticleState(StrictModel):
    """A coordinate-time particle state in the global Cartesian frame.

    ``momentum`` is kinetic (mechanical), never canonical, momentum.
    """

    position: tuple[Length, Length, Length]
    momentum: tuple[Momentum, Momentum, Momentum]
    time: Time = Field(default_factory=lambda: 0.0 * u.s)
    charge: ElectricCharge = Field(default_factory=lambda: ELECTRON_CHARGE_C * u.C)
    mass: Mass = Field(default_factory=lambda: ELECTRON_MASS_KG * u.kg)
    weight: FiniteFloat = Field(default=1.0, gt=0.0)
    source_sample_id: int = Field(default=0, ge=0)
    status: Literal["active", "exited", "time_limit", "max_steps"] = "active"
