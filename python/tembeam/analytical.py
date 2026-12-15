"""Analytical relativistic helpers used by validation and source generation."""

from __future__ import annotations

import math

import numpy as np

from .constants import SPEED_OF_LIGHT_M_S


def gamma_from_momentum(momentum_kg_m_s: np.ndarray, mass_kg: float) -> float:
    p2 = float(np.dot(momentum_kg_m_s, momentum_kg_m_s))
    return math.sqrt(1.0 + p2 / (mass_kg * mass_kg * SPEED_OF_LIGHT_M_S**2))


def velocity_from_momentum(momentum_kg_m_s: np.ndarray, mass_kg: float) -> np.ndarray:
    gamma = gamma_from_momentum(momentum_kg_m_s, mass_kg)
    return momentum_kg_m_s / (gamma * mass_kg)


def kinetic_energy_joule(momentum_kg_m_s: np.ndarray, mass_kg: float) -> float:
    gamma = gamma_from_momentum(momentum_kg_m_s, mass_kg)
    return (gamma - 1.0) * mass_kg * SPEED_OF_LIGHT_M_S**2


def momentum_magnitude_from_kinetic_energy(energy_joule: float, mass_kg: float) -> float:
    if energy_joule < 0.0:
        raise ValueError("kinetic energy cannot be negative")
    rest_energy = mass_kg * SPEED_OF_LIGHT_M_S**2
    return math.sqrt(energy_joule * (energy_joule + 2.0 * rest_energy)) / SPEED_OF_LIGHT_M_S


def cyclotron_angular_frequency(charge_c: float, magnetic_t: float, gamma: float, mass_kg: float) -> float:
    return abs(charge_c) * abs(magnetic_t) / (gamma * mass_kg)


def cyclotron_period(charge_c: float, magnetic_t: float, gamma: float, mass_kg: float) -> float:
    omega = cyclotron_angular_frequency(charge_c, magnetic_t, gamma, mass_kg)
    if omega == 0.0:
        return math.inf
    return 2.0 * math.pi / omega
