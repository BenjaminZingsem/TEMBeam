"""CPU reference for scalar paraxial propagation through prescribed electrostatic slices."""

from __future__ import annotations

import math

import numpy as np
from pydantic import Field, model_validator

from .coherent_imaging import (
    CoherentImage,
    _PLANCK_J_S,
    _WaveGrid,
    _absolute_bins,
    _complex_wave,
)
from .constants import ELECTRON_MASS_KG, ELEMENTARY_CHARGE_C, SPEED_OF_LIGHT_M_S
from .units import Length, si_value


# Scope of the linearized potential coupling, not a phase-accuracy guarantee.
_MAX_POTENTIAL_RATIO = 0.01


class ElectrostaticMultislice(_WaveGrid):
    """One coherent electron mode, static potential in volts, +z forward.

    phi[z,y,x] is relative to the reference vacuum (A = 0), constant in
    each slab of thickness slice_thickness. Use the same periodic transverse
    grid at entrance, through all slices and at exit. Keep the phase due to
    any constant potential offset; remove only the reference vacuum carrier.
    No filtering, resampling, absorption, magnetic terms or detector model.
    """

    slice_thickness: Length
    substeps: int = Field(default=1, strict=True, ge=1)

    @property
    def interaction_constant_rad_per_V_m(self) -> float:
        """Positive e/(hbar v); electron potential energy is -e phi."""
        energy = si_value(self.kinetic_energy, "J")
        momentum = _PLANCK_J_S / self.wavelength_m
        velocity = momentum / (ELECTRON_MASS_KG + energy / SPEED_OF_LIGHT_M_S**2)
        return math.tau * ELEMENTARY_CHARGE_C / (_PLANCK_J_S * velocity)

    @model_validator(mode="after")
    def _validate_slices(self) -> "ElectrostaticMultislice":
        dz = si_value(self.slice_thickness, "m")
        try:
            step = dz / self.substeps
        except OverflowError as exc:
            raise ValueError("substeps is not representable in float64") from exc
        if not 0 < step < math.inf:
            raise ValueError("slice_thickness and substep length must be finite and positive in SI")
        return self

    def apply(self, entrance_wave: np.ndarray, potential_V: np.ndarray) -> CoherentImage:
        """Return the envelope at the last slab's downstream face and point |wave|².

        entrance_wave is complex64/128 (ny,nx). potential_V is float32/64
        (nz,ny,nx) in volts, not a projected potential or potential energy.
        """
        wave = _complex_wave(entrance_wave, "entrance_wave")
        if (not isinstance(potential_V, np.ndarray) or np.ma.isMaskedArray(potential_V)
                or potential_V.dtype.kind != "f" or potential_V.dtype.itemsize not in (4, 8)
                or potential_V.ndim != 3 or not potential_V.shape[0]
                or potential_V.shape[1:] != wave.shape):
            raise ValueError("potential_V requires a nonempty float32/64 stack (nz, ny, nx) matching the wave")
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            return self._propagate(wave, np.asarray(potential_V))

    def _propagate(self, wave: np.ndarray, potential: np.ndarray) -> CoherentImage:
        nz, ny, nx = potential.shape
        energy = si_value(self.kinetic_energy, "J")
        pitch = si_value(self.pixel_size, "m")
        dz = si_value(self.slice_thickness, "m")
        thickness, step = nz * dz, dz / self.substeps
        if not math.isfinite(max(nx * pitch, ny * pitch, thickness)):
            raise ValueError("unrepresentable propagation domain")
        # Range check before any propagation; do not copy the volume to float64.
        peak = max(abs(float(potential.min())), abs(float(potential.max())))
        if not math.isfinite(peak):
            raise ValueError("potential_V must contain finite values")
        ratio = peak * ELEMENTARY_CHARGE_C / energy
        if ratio > _MAX_POTENTIAL_RATIO:
            raise ValueError("weak electrostatic model requires |e phi| <= 1% of kinetic energy")

        lam = self.wavelength_m
        sigma = self.interaction_constant_rad_per_V_m
        kx, ky = _absolute_bins(nx), _absolute_bins(ny)
        sx, sy = (lam / pitch) * (kx / nx), (lam / pitch) * (ky / ny)
        s2 = sx**2 + sy[:, None]**2
        if min(s2[0, 1], s2[1, 0]) <= 0:
            raise ValueError("unrepresentable spatial frequencies")
        max_s2 = float(s2.max())
        if max_s2 >= 1:
            raise ValueError("grid includes grazing or evanescent modes")
        phase_rate = math.pi / lam
        phase_scale = thickness * (sigma * peak + phase_rate * max_s2)
        if not math.isfinite(phase_scale) or math.ulp(phase_scale) >= 1:
            raise ValueError("accumulated phase cannot resolve radians in float64")
        half_drift = np.exp((-0.5j * phase_rate * step) * s2)

        initial = float(np.sum(np.abs(wave)**2))
        if not math.isfinite(initial) or (initial == 0 and np.any(wave)):
            raise ValueError("input power is outside floating-point range")
        edge = (20 * kx >= 9 * nx) | (20 * ky[:, None] >= 9 * ny)
        spectrum = np.fft.fft2(wave, norm="ortho")
        max_edge = float(np.sum(np.abs(spectrum[edge])**2))
        for slab in potential:
            phase = sigma * step * np.asarray(slab, dtype=np.float64)
            transmission = np.exp(1j * phase)
            for _ in range(self.substeps):
                # Strang split: half Fresnel drift, full phase screen, half drift.
                spectrum *= half_drift
                field = np.fft.ifft2(spectrum, norm="ortho")
                field *= transmission
                spectrum = np.fft.fft2(field, norm="ortho")
                # Only a phase screen can redistribute spectral power.
                max_edge = max(max_edge, float(np.sum(np.abs(spectrum[edge])**2)))
                spectrum *= half_drift
        # Point intensity contains differences of wave frequencies. This
        # conservative check flags even an isolated high-frequency carrier.
        half_band = (4 * kx >= nx) | (4 * ky[:, None] >= ny)
        high = float(np.sum(np.abs(spectrum[half_band])**2))
        out = np.fft.ifft2(spectrum, norm="ortho")
        intensity = np.abs(out)**2
        observed = float(intensity.sum())
        if not math.isfinite(observed) or (observed == 0 and initial):
            raise ValueError("output power is outside floating-point range")

        warnings = []
        if not initial:
            warnings.append("Zero incident power; relative diagnostics are undefined.")
        if max_s2 > .1**2:
            warnings.append("Grid extends beyond sine 0.1. Check occupied angles and paraxial error.")
        if max_edge > 1e-8 * initial:
            warnings.append("Spectral power near Nyquist. Check finer pixels for aliasing.")
        if high > 1e-8 * initial:
            warnings.append("Intensity may alias: exit wave has power at or above half Nyquist.")
        if sigma * step * peak >= math.pi:
            warnings.append("Large phase screen. Check thinner slabs and more substeps.")

        audit = {
            "model": "tembeam.electrostatic_multislice.v1",
            "backend": "numpy_fft_complex128",
            "propagation": "paraxial_strang",
            "kinetic_energy_J": energy,
            "wavelength_m": lam,
            "interaction_constant_rad_per_V_m": sigma,
            "pixel_size_m": pitch,
            "shape_zyx": [nz, ny, nx],
            "slice_thickness_m": dz,
            "substeps_per_slice": self.substeps,
            "thickness_m": thickness,
            "peak_abs_potential_V": peak,
            "max_abs_e_phi_over_K": ratio,
            "max_grid_sine": math.sqrt(max_s2),
            "max_abs_screen_phase_per_substep_rad": sigma * step * peak,
            "max_drift_phase_per_substep_rad": phase_rate * step * max_s2,
            "input_sum_abs2": initial,
            "output_sum_abs2": observed,
            "max_90pct_nyquist_power_over_input": max_edge / initial if initial else None,
            "exit_50pct_nyquist_power_over_input": high / initial if initial else None,
            "convention": (
                "+z, vacuum carrier removed; A=0, phi in volts relative to reference vacuum. "
                "Positive phi advances phase. Periodic y,x samples, no padding or filtering."
            ),
            "validity": (
                "One scalar mode, static weak electrostatic slices. No magnetic or detector model. "
                "Point intensity can alias. Check sampling, splitting and paraxial error separately."
            ),
            "warnings": warnings,
        }
        return CoherentImage(out, intensity, audit)
