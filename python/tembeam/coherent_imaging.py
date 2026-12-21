"""Coherent scalar readout of a supplied exit wave on a periodic grid.

This is a CPU observation plugin. It neither derives a wave from particles
nor propagates through electromagnetic fields. The angular spectrum treats
free-space dispersion exactly for the retained scalar plane waves; the
optional lens phase is a separate, small-angle approximation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
from pydantic import ConfigDict, model_validator

from .base import StrictModel
from .constants import ELECTRON_MASS_KG, SPEED_OF_LIGHT_M_S
from .units import Angle, Energy, Length, si_value, u


_PLANCK_J_S = 6.626_070_15e-34  # exact SI definition


@dataclass(frozen=True)
class CoherentImage:
    """Complex envelope, point-sampled |wave|² and JSON-compatible diagnostics."""

    wave: np.ndarray
    intensity: np.ndarray
    audit: dict


def _absolute_bins(n: int) -> np.ndarray:
    """Unsigned distances to DC in FFT order, exact at rational sampling thresholds."""
    i = np.arange(n)
    return np.minimum(i, n - i)


def _complex_wave(wave: np.ndarray, name: str) -> np.ndarray:
    if (not isinstance(wave, np.ndarray) or np.ma.isMaskedArray(wave)
            or wave.dtype.kind != "c" or wave.dtype.itemsize not in (8, 16)
            or wave.ndim != 2 or min(wave.shape) < 2):
        raise ValueError(f"{name} must be a complex64 or complex128 array of shape (ny, nx), both >= 2")
    if not np.isfinite(wave).all():
        raise ValueError(f"{name} must contain finite values")
    return np.asarray(wave, dtype=np.complex128)


class _WaveGrid(StrictModel):
    """Shared monoenergetic reference and square sampling pitch."""

    model_config = ConfigDict(frozen=True)
    kinetic_energy: Energy
    pixel_size: Length

    @property
    def wavelength_m(self) -> float:
        energy = si_value(self.kinetic_energy, "J")
        # p² = 2mK + K²/c². Do not subtract rest energy or square K directly.
        momentum = math.sqrt(energy) * math.sqrt(
            2.0 * ELECTRON_MASS_KG + energy / SPEED_OF_LIGHT_M_S**2
        )
        return _PLANCK_J_S / momentum

    @model_validator(mode="after")
    def _validate_grid(self) -> "_WaveGrid":
        for name, quantity, unit in (
            ("kinetic_energy", self.kinetic_energy, "J"),
            ("pixel_size", self.pixel_size, "m"),
        ):
            if not 0 < si_value(quantity, unit) < math.inf:
                raise ValueError(f"{name} must be finite and positive in SI")
        if not 0 < self.wavelength_m < math.inf:
            raise ValueError("electron wavelength is outside floating-point range")
        return self


class CoherentImaging(_WaveGrid):
    """Single coherent mode at fixed energy, square object-referred pixels.

    Input array order is (y, x), increasing along each Cartesian axis.
    The forward wave is exp(i k z); the common axial carrier is omitted.
    Positive defocus is downstream propagation, not positive underfocus.
    For s = wavelength * transverse frequency (cycles per metre), the
    paraxial transfer is exp(-i*pi*(defocus*s² + Cs*s⁴/2)/wavelength).
    The default replaces only defocus*s² with 2*defocus*(1-sqrt(1-s²)).
    A circular aperture admits s <= sin(aperture semi-angle).
    """

    defocus: Length = "0 m"
    spherical_aberration: Length = "0 m"
    aperture: Angle | None = None
    propagation: Literal["angular_spectrum", "paraxial"] = "angular_spectrum"

    @model_validator(mode="after")
    def _validate_si(self) -> "CoherentImaging":
        for value in (self.defocus, self.spherical_aberration):
            if not math.isfinite(si_value(value, "m")):
                raise ValueError("defocus and spherical aberration must be finite in metres")
        if self.aperture is not None:
            angle = si_value(self.aperture, "rad")
            if self.aperture.to_base_units().units != u.rad or not 0 < angle < math.pi / 2:
                raise ValueError("aperture requires an explicit semi-angle between 0 and pi/2")
        return self

    def apply(self, exit_wave: np.ndarray) -> CoherentImage:
        """Transfer one complex exit wave without intensity renormalization.

        Periodic boundaries, no padding, no detector response. Resolve an
        isolated object by testing larger fields of view and finer pixels.
        """
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            return self._transfer(_complex_wave(exit_wave, "exit_wave"))

    def _transfer(self, wave: np.ndarray) -> CoherentImage:
        ny, nx = wave.shape
        pitch = si_value(self.pixel_size, "m")
        z = si_value(self.defocus, "m")
        cs = si_value(self.spherical_aberration, "m")
        angle = None if self.aperture is None else si_value(self.aperture, "rad")
        lam = self.wavelength_m
        period_y, period_x = ny * pitch, nx * pitch
        scale = lam / pitch
        if not math.isfinite(max(period_x, period_y)) or not math.isfinite(scale):
            raise ValueError("unrepresentable spatial grid")
        kx, ky = _absolute_bins(nx), _absolute_bins(ny)
        sx, sy = scale * (kx / nx), scale * (ky / ny)
        x2, y2 = sx * sx, sy * sy
        if min(x2[1], y2[1]) <= 0:
            raise ValueError("unrepresentable spatial frequencies")
        cutoff = math.inf if angle is None else math.sin(angle)
        cutoff2 = cutoff**2
        if min(cutoff2, float(x2.max() + y2.max())) >= 1.0:
            raise ValueError("grid includes grazing or evanescent modes; supply a smaller aperture")
        if angle is not None:
            # Closed pupil: allow roundoff in pitch, scale, sine and radial norm.
            # Never extend this allowance to grazing or evanescent bins.
            cutoff += 8 * math.ulp(cutoff)
            cutoff2 = min(cutoff**2, math.nextafter(1., 0.))

        spectrum = np.fft.fft2(wave, norm="ortho")
        if not np.isfinite(spectrum).all():
            raise ValueError("exit_wave spectrum is outside floating-point range")
        # Tile only the transfer and reductions: the FFT still spans both axes.
        total = passed = discrepancy = edge = max_s2 = 0.0
        near_edge_x, near_edge_y = 20 * kx >= 9 * nx, 20 * ky >= 9 * ny
        for start in range(0, ny, 128):
            rows = slice(start, start + 128)
            tile = spectrum[rows]
            power = np.abs(tile)**2
            total += float(power.sum())
            near_edge = near_edge_x | near_edge_y[rows, None]
            edge += float(np.sum(power, where=near_edge))
            s2 = x2 + y2[rows, None]
            blocked = s2 > cutoff2
            tile[blocked] = 0
            power[blocked] = 0
            passed += float(power.sum())
            s2[blocked] = 0
            max_s2 = max(max_s2, float(s2.max()))

            # 1 - sqrt(1-s²) = s²/(1 + sqrt(1-s²)); avoids loss near the axis.
            # The exact departure from the quadratic phase uses the same identity.
            reduced = s2 / (1.0 + np.sqrt(1.0 - s2))
            delta = (math.pi * z / lam) * reduced**2
            discrepancy += float(np.sum(power * (2 * np.sin(0.5 * delta))**2))
            phase = (math.pi / lam) * s2 * (z + 0.5 * cs * s2)
            if self.propagation == "angular_spectrum":
                phase += delta
            tile *= np.exp(-1j * phase)

        out = np.fft.ifft2(spectrum, norm="ortho")
        intensity = np.abs(out)**2
        observed = float(intensity.sum())
        if not all(map(math.isfinite, (total, passed, discrepancy, observed))):
            raise ValueError("wave power is outside floating-point range")
        if (total == 0 and np.any(wave)) or (observed == 0 and np.any(spectrum)):
            raise ValueError("wave power underflow")

        root = math.sqrt(1.0 - max_s2)
        delta_max = (math.pi * abs(z) / lam) * (max_s2 / (1.0 + root))**2
        phase_scale = math.pi / lam * max_s2 * (abs(z) + 0.5 * abs(cs) * max_s2) + delta_max
        if not math.isfinite(phase_scale) or math.ulp(phase_scale) >= 1.0:
            raise ValueError("transfer phase cannot resolve radians in float64")
        # Bound phase variation over one grid step *inside* the retained band.
        # Absolute contributions add; opposite-signed terms may partially cancel.
        max_kx = int(kx[x2 <= cutoff2].max())
        max_ky = int(ky[y2 <= cutoff2].max())
        max_x, max_y = float(sx[max_kx]), float(sy[max_ky])
        slope_m = abs(z) / root if self.propagation == "angular_spectrum" else abs(z)
        step = math.tau * max(max_x / period_x, max_y / period_y) * (slope_m + abs(cs) * max_s2)
        if not math.isfinite(step):
            raise ValueError("transfer phase sampling bound is not representable")

        warnings = []
        if max_s2 == 0:
            warnings.append("Only the constant mode fits the pupil. Increase the field of view.")
        if angle is not None and cutoff >= 0.5 * scale:
            warnings.append("The full pupil does not fit strictly inside the Nyquist boundary.")
        if 4 * max_kx >= nx or 4 * max_ky >= ny:
            warnings.append("Intensity may alias: differences of passed frequencies can reach Nyquist.")
        if step >= math.pi:
            warnings.append("Transfer phase can be undersampled. Check a larger field of view.")
        if passed == 0:
            warnings.append("No transmitted power; relative wave error is undefined.")

        audit = {
            "model": "tembeam.coherent_imaging.v1",
            "backend": "numpy_fft_complex128",
            "propagation": self.propagation,
            "kinetic_energy_J": si_value(self.kinetic_energy, "J"),
            "wavelength_m": lam,
            "pixel_size_m": pitch,
            "shape_yx": [ny, nx],
            "defocus_m": z,
            "spherical_aberration_m": cs,
            "aperture_semi_angle_rad": angle,
            "max_passed_sine": math.sqrt(max_s2),
            "input_sum_abs2": total,
            "output_sum_abs2": observed,
            "transmitted_fraction": passed / total if total else None,
            "input_power_fraction_at_or_above_90pct_nyquist_either_axis": edge / total if total else None,
            "phase_step_upper_bound_rad": step,
            "max_dispersion_difference_rad": delta_max,
            "paraxial_vs_angular_relative_wave_l2": math.sqrt(discrepancy / passed) if passed else None,
            "convention": "Positive defocus downstream; common axial carrier removed; periodic y,x grid.",
            "validity": (
                "One supplied coherent mode; scalar propagating waves, quartic lens phase only. "
                "Point intensity, not detector counts. Sampling and convergence not established."
            ),
            "warnings": warnings,
        }
        return CoherentImage(out, intensity, audit)
