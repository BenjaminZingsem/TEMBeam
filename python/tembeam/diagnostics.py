"""Deterministic weighted phase-space diagnostics for particle ensembles.

The numerical entry point is deliberately named ``compute_beam_moments_si``:
all array arguments are explicit SI values.  Scene/result integration supplies
the unit-bearing boundary and provenance; this module owns only transparent,
independently testable reductions.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from .base import StrictModel
from .constants import SPEED_OF_LIGHT_M_S


class ConfidenceInterval(StrictModel):
    lower: float
    upper: float
    confidence_level: Literal[0.95] = 0.95


class SamplingUncertainty(StrictModel):
    standard_error: float
    confidence_interval: ConfidenceInterval
    unit: str


def _covariance_determinant(covariance: np.ndarray, name: str) -> float:
    """Return a PSD-safe determinant after dimensionless diagonal scaling.

    Beam covariance blocks mix metres and momentum units.  Testing a raw
    determinant against a tolerance derived from the largest matrix entry can
    therefore hide a physically material Cauchy--Schwarz violation.  Scaling
    to a correlation matrix makes the positive-semidefinite check
    dimensionless and numerically meaningful.
    """

    matrix = np.asarray(covariance, dtype=np.float64)
    diagonal = np.diag(matrix)
    if np.any(diagonal < 0.0):
        raise FloatingPointError(f"{name} covariance has a negative variance")
    if np.any(diagonal == 0.0):
        zero_indices = np.flatnonzero(diagonal == 0.0)
        if any(np.any(matrix[index, :] != 0.0) for index in zero_indices):
            raise FloatingPointError(
                f"{name} covariance has nonzero correlation with zero variance"
            )
        keep = diagonal > 0.0
        if not np.any(keep):
            return 0.0
        # A zero-variance dimension makes the full determinant exactly zero,
        # but the nonzero principal block must still be physically valid.
        _covariance_determinant(matrix[np.ix_(keep, keep)], name)
        return 0.0
    scales = np.sqrt(diagonal)
    correlation = matrix / np.outer(scales, scales)
    correlation = 0.5 * (correlation + correlation.T)
    eigenvalues = np.linalg.eigvalsh(correlation)
    tolerance = 512.0 * np.finfo(np.float64).eps * max(
        1.0, float(np.linalg.norm(correlation, ord=2))
    )
    if float(np.min(eigenvalues)) < -tolerance:
        raise FloatingPointError(f"{name} covariance is not positive semidefinite")
    determinant_correlation = float(np.prod(np.maximum(eigenvalues, 0.0)))
    return float(np.prod(diagonal) * determinant_correlation)


class BeamMomentsResult(StrictModel):
    """Weighted population moments at one common coordinate time or plane."""

    reference: Literal[
        "explicit_si_arrays",
        "particle_final_states_at_common_coordinate_time",
        "observation_plane_crossings",
    ]
    reference_name: str | None = None
    coordinate_time_s: float | None = None
    coordinate_time_tolerance_s: float | None = Field(default=None, ge=0.0)
    particle_count: int = Field(ge=2)
    source_particle_count: int = Field(ge=2)
    source_sample_ids: list[int]
    excluded_source_sample_ids: list[int] = Field(default_factory=list)
    weight_sum: float = Field(gt=0.0)
    effective_sample_size: float = Field(gt=0.0)
    normalized_weights: list[float]
    phase_space_order: tuple[Literal["x", "px", "y", "py", "z", "pz"], ...] = (
        "x",
        "px",
        "y",
        "py",
        "z",
        "pz",
    )
    phase_space_units: tuple[str, ...] = (
        "m",
        "kg*m/s",
        "m",
        "kg*m/s",
        "m",
        "kg*m/s",
    )
    centroid_si: tuple[float, float, float, float, float, float]
    covariance_si: list[list[float]]
    rms_size_x_m: float = Field(ge=0.0)
    rms_size_y_m: float = Field(ge=0.0)
    rms_slope_x_rad: float = Field(ge=0.0)
    rms_slope_y_rad: float = Field(ge=0.0)
    geometric_rms_emittance_x_m_rad: float = Field(ge=0.0)
    geometric_rms_emittance_y_m_rad: float = Field(ge=0.0)
    normalized_rms_emittance_x_m_rad: float = Field(ge=0.0)
    normalized_rms_emittance_y_m_rad: float = Field(ge=0.0)
    normalized_four_dimensional_emittance_m2: float = Field(ge=0.0)
    mean_kinetic_energy_j: float = Field(ge=0.0)
    rms_energy_spread_j: float = Field(ge=0.0)
    relative_rms_energy_spread: float = Field(ge=0.0)
    covariance_convention: Literal["normalized_weight_population"] = (
        "normalized_weight_population"
    )
    slope_convention: Literal["mechanical_px_over_pz_and_py_over_pz"] = (
        "mechanical_px_over_pz_and_py_over_pz"
    )
    normalized_emittance_convention: Literal["mechanical_covariance_over_mass_c"] = (
        "mechanical_covariance_over_mass_c"
    )
    bootstrap_resamples: int = Field(default=0, ge=0)
    bootstrap_seed: int | None = Field(default=None, ge=0)
    bootstrap_rng: Literal["numpy_pcg64dxsm"] | None = None
    sampling_uncertainty: dict[str, SamplingUncertainty] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def arrays_and_sampling_metadata_are_consistent(self) -> "BeamMomentsResult":
        weights = np.asarray(self.normalized_weights, dtype=np.float64)
        centroid = np.asarray(self.centroid_si, dtype=np.float64)
        covariance = np.asarray(self.covariance_si, dtype=np.float64)
        if weights.shape != (self.particle_count,) or not np.all(np.isfinite(weights)):
            raise ValueError("normalized_weights must be one finite value per particle")
        if len(self.source_sample_ids) != self.particle_count:
            raise ValueError("source_sample_ids must contain one ID per included particle")
        if len(self.source_sample_ids) != len(set(self.source_sample_ids)):
            raise ValueError("source_sample_ids must be unique")
        if any(value < 0 for value in self.source_sample_ids):
            raise ValueError("source_sample_ids cannot be negative")
        if len(self.excluded_source_sample_ids) != len(set(self.excluded_source_sample_ids)):
            raise ValueError("excluded_source_sample_ids must be unique")
        if any(value < 0 for value in self.excluded_source_sample_ids):
            raise ValueError("excluded_source_sample_ids cannot be negative")
        if set(self.source_sample_ids) & set(self.excluded_source_sample_ids):
            raise ValueError("included and excluded source sample IDs must be disjoint")
        if self.source_particle_count != (
            len(self.source_sample_ids) + len(self.excluded_source_sample_ids)
        ):
            raise ValueError(
                "source_particle_count must equal included plus excluded sample IDs"
            )
        if np.any(weights <= 0.0) or not np.isclose(np.sum(weights), 1.0, rtol=1e-13, atol=1e-15):
            raise ValueError("normalized_weights must be positive and sum to one")
        if not np.all(np.isfinite(centroid)):
            raise ValueError("beam centroid must be finite")
        if covariance.shape != (6, 6) or not np.all(np.isfinite(covariance)):
            raise ValueError("beam covariance must be a finite 6 by 6 matrix")
        if not np.allclose(covariance, covariance.T, rtol=1e-13, atol=0.0):
            raise ValueError("beam covariance must be symmetric")
        try:
            _covariance_determinant(covariance, "beam")
        except FloatingPointError as exc:
            raise ValueError(str(exc)) from exc
        if self.reference == "observation_plane_crossings":
            if not self.reference_name:
                raise ValueError("observation-plane moments require reference_name")
            if self.coordinate_time_s is not None or self.coordinate_time_tolerance_s is not None:
                raise ValueError(
                    "observation-plane moments contain per-crossing event times, not one coordinate time"
                )
        elif self.reference == "particle_final_states_at_common_coordinate_time":
            if self.reference_name is not None:
                raise ValueError("final-state moments cannot name a reference plane")
            if self.coordinate_time_s is None or self.coordinate_time_tolerance_s is None:
                raise ValueError(
                    "final-state moments require coordinate time and its matching tolerance"
                )
        elif self.reference_name is not None or self.coordinate_time_tolerance_s is not None:
            raise ValueError(
                "explicit SI-array moments cannot carry scene reference metadata"
            )
        if self.bootstrap_resamples == 0:
            if self.bootstrap_seed is not None or self.bootstrap_rng is not None or self.sampling_uncertainty:
                raise ValueError("bootstrap metadata requires bootstrap_resamples > 0")
        elif self.bootstrap_seed is None or self.bootstrap_rng is None:
            raise ValueError("bootstrap resampling requires seed and RNG metadata")
        return self


def _weighted_mean_covariance(
    samples: np.ndarray, normalized_weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    centroid = np.sum(samples * normalized_weights[:, None], axis=0)
    centered = samples - centroid
    covariance = (centered * normalized_weights[:, None]).T @ centered
    covariance = 0.5 * (covariance + covariance.T)
    return centroid, covariance


def _metric_values(
    positions: np.ndarray,
    momenta: np.ndarray,
    normalized_weights: np.ndarray,
    mass_kg: float,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    phase_space = np.column_stack(
        (
            positions[:, 0],
            momenta[:, 0],
            positions[:, 1],
            momenta[:, 1],
            positions[:, 2],
            momenta[:, 2],
        )
    )
    centroid, covariance = _weighted_mean_covariance(phase_space, normalized_weights)

    pz = momenta[:, 2]
    if np.any(pz == 0.0) or not (np.all(pz > 0.0) or np.all(pz < 0.0)):
        raise ValueError("beam-slope diagnostics require finite nonzero pz with one common sign")
    slopes = np.column_stack((momenta[:, 0] / pz, momenta[:, 1] / pz))
    slope_centroid, slope_covariance = _weighted_mean_covariance(slopes, normalized_weights)
    del slope_centroid

    def emittance(coordinate_index: int, momentum_index: int) -> tuple[float, float]:
        block = covariance[np.ix_([coordinate_index, momentum_index], [coordinate_index, momentum_index])]
        determinant = _covariance_determinant(block, "two-dimensional")
        normalized = np.sqrt(determinant) / (mass_kg * SPEED_OF_LIGHT_M_S)
        slope_index = 0 if coordinate_index == 0 else 1
        coordinate = positions[:, coordinate_index // 2]
        slope = slopes[:, slope_index]
        _, geometric_covariance = _weighted_mean_covariance(
            np.column_stack((coordinate, slope)), normalized_weights
        )
        geometric_determinant = _covariance_determinant(
            geometric_covariance, "geometric"
        )
        return float(np.sqrt(geometric_determinant)), float(normalized)

    geometric_x, normalized_x = emittance(0, 1)
    geometric_y, normalized_y = emittance(2, 3)
    transverse = covariance[np.ix_([0, 1, 2, 3], [0, 1, 2, 3])]
    determinant_4d = _covariance_determinant(transverse, "four-dimensional")

    rest_energy_j = mass_kg * SPEED_OF_LIGHT_M_S**2
    momentum_magnitude = np.hypot(np.hypot(momenta[:, 0], momenta[:, 1]), momenta[:, 2])
    momentum_energy_j = momentum_magnitude * SPEED_OF_LIGHT_M_S
    total_energy_j = np.hypot(rest_energy_j, momentum_energy_j)
    # Rationalized ``sqrt(E0^2 + (pc)^2) - E0`` avoids catastrophic
    # cancellation for low-energy particles without sacrificing the
    # relativistic high-energy limit.
    kinetic_energy = momentum_energy_j * (
        momentum_energy_j / (total_energy_j + rest_energy_j)
    )
    mean_energy = float(np.sum(normalized_weights * kinetic_energy))
    energy_variance = float(
        np.sum(normalized_weights * (kinetic_energy - mean_energy) ** 2)
    )
    energy_spread = float(np.sqrt(max(energy_variance, 0.0)))

    metrics = {
        "rms_size_x_m": float(np.sqrt(max(covariance[0, 0], 0.0))),
        "rms_size_y_m": float(np.sqrt(max(covariance[2, 2], 0.0))),
        "rms_slope_x_rad": float(np.sqrt(max(slope_covariance[0, 0], 0.0))),
        "rms_slope_y_rad": float(np.sqrt(max(slope_covariance[1, 1], 0.0))),
        "geometric_rms_emittance_x_m_rad": geometric_x,
        "geometric_rms_emittance_y_m_rad": geometric_y,
        "normalized_rms_emittance_x_m_rad": normalized_x,
        "normalized_rms_emittance_y_m_rad": normalized_y,
        "normalized_four_dimensional_emittance_m2": float(
            np.sqrt(determinant_4d) / (mass_kg * SPEED_OF_LIGHT_M_S) ** 2
        ),
        "mean_kinetic_energy_j": mean_energy,
        "rms_energy_spread_j": energy_spread,
        "relative_rms_energy_spread": energy_spread / mean_energy if mean_energy > 0.0 else 0.0,
    }
    return metrics, centroid, covariance


def compute_beam_moments_si(
    positions_m: np.ndarray,
    momenta_kg_m_s: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    mass_kg: float,
    reference: Literal[
        "explicit_si_arrays",
        "particle_final_states_at_common_coordinate_time",
        "observation_plane_crossings",
    ] = "explicit_si_arrays",
    reference_name: str | None = None,
    coordinate_time_s: float | None = None,
    coordinate_time_tolerance_s: float | None = None,
    source_sample_ids: list[int] | np.ndarray | None = None,
    source_particle_count: int | None = None,
    excluded_source_sample_ids: list[int] | np.ndarray | None = None,
    bootstrap_resamples: int = 0,
    bootstrap_seed: int = 0,
) -> BeamMomentsResult:
    """Compute deterministic weighted population moments and optional bootstrap CIs.

    Bootstrap rows are sampled uniformly with replacement and retain their
    associated physical/macroparticle weights, which are renormalized inside
    each replicate. This estimates finite-sample sensitivity; it is not an
    experimental or model-form uncertainty estimate.
    """

    positions = np.asarray(positions_m, dtype=np.float64)
    momenta = np.asarray(momenta_kg_m_s, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1:] != (3,) or positions.shape[0] < 2:
        raise ValueError("beam moments require positions shaped (N, 3) with N >= 2")
    if momenta.shape != positions.shape:
        raise ValueError("momenta must match the positions (N, 3) shape")
    if not (np.all(np.isfinite(positions)) and np.all(np.isfinite(momenta))):
        raise ValueError("beam positions and momenta must be finite")
    if not np.isfinite(mass_kg) or mass_kg <= 0.0:
        raise ValueError("mass_kg must be finite and positive")
    if coordinate_time_s is not None and not np.isfinite(coordinate_time_s):
        raise ValueError("coordinate_time_s must be finite when supplied")
    if coordinate_time_tolerance_s is not None and (
        not np.isfinite(coordinate_time_tolerance_s)
        or coordinate_time_tolerance_s < 0.0
    ):
        raise ValueError("coordinate_time_tolerance_s must be finite and nonnegative")
    if bootstrap_resamples < 0:
        raise ValueError("bootstrap_resamples cannot be negative")
    if bootstrap_seed < 0:
        raise ValueError("bootstrap_seed cannot be negative")

    def validated_ids(values, name: str) -> list[int]:
        raw = list(values)
        if any(
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            for value in raw
        ):
            raise ValueError(f"{name} must contain integers")
        return [int(value) for value in raw]

    included_ids = (
        list(range(positions.shape[0]))
        if source_sample_ids is None
        else validated_ids(source_sample_ids, "source_sample_ids")
    )
    excluded_ids = (
        []
        if excluded_source_sample_ids is None
        else validated_ids(excluded_source_sample_ids, "excluded_source_sample_ids")
    )
    if len(included_ids) != positions.shape[0]:
        raise ValueError("source_sample_ids must have length N")
    total_source_count = (
        len(included_ids) + len(excluded_ids)
        if source_particle_count is None
        else source_particle_count
    )

    if weights is None:
        physical_weights = np.ones(positions.shape[0], dtype=np.float64)
    else:
        physical_weights = np.asarray(weights, dtype=np.float64)
    if physical_weights.shape != (positions.shape[0],):
        raise ValueError("weights must have shape (N,)")
    if not np.all(np.isfinite(physical_weights)) or np.any(physical_weights <= 0.0):
        raise ValueError("beam weights must be finite and positive")
    weight_sum = float(np.sum(physical_weights))
    normalized_weights = physical_weights / weight_sum
    effective_sample_size = float(1.0 / np.sum(normalized_weights**2))

    metrics, centroid, covariance = _metric_values(
        positions, momenta, normalized_weights, mass_kg
    )
    uncertainties: dict[str, SamplingUncertainty] = {}
    if bootstrap_resamples:
        if bootstrap_resamples < 20:
            raise ValueError("bootstrap_resamples must be zero or at least 20")
        generator = np.random.Generator(np.random.PCG64DXSM(bootstrap_seed))
        replicated = {name: np.empty(bootstrap_resamples) for name in metrics}
        count = positions.shape[0]
        for replicate in range(bootstrap_resamples):
            indices = generator.integers(0, count, size=count)
            replicate_weights = physical_weights[indices]
            replicate_weights = replicate_weights / np.sum(replicate_weights)
            values, _, _ = _metric_values(
                positions[indices], momenta[indices], replicate_weights, mass_kg
            )
            for name, value in values.items():
                replicated[name][replicate] = value
        units = {
            "rms_size_x_m": "m",
            "rms_size_y_m": "m",
            "rms_slope_x_rad": "rad",
            "rms_slope_y_rad": "rad",
            "geometric_rms_emittance_x_m_rad": "m*rad",
            "geometric_rms_emittance_y_m_rad": "m*rad",
            "normalized_rms_emittance_x_m_rad": "m*rad",
            "normalized_rms_emittance_y_m_rad": "m*rad",
            "normalized_four_dimensional_emittance_m2": "m^2",
            "mean_kinetic_energy_j": "J",
            "rms_energy_spread_j": "J",
            "relative_rms_energy_spread": "1",
        }
        for name, samples in replicated.items():
            lower, upper = np.quantile(samples, [0.025, 0.975])
            uncertainties[name] = SamplingUncertainty(
                standard_error=float(np.std(samples, ddof=1)),
                confidence_interval=ConfidenceInterval(
                    lower=float(lower), upper=float(upper)
                ),
                unit=units[name],
            )

    warnings: list[str] = []
    if effective_sample_size < 10.0:
        warnings.append(
            "effective sample size is below 10; moment and bootstrap estimates may be unstable"
        )
    if bootstrap_resamples == 0:
        warnings.append("sampling uncertainty not estimated; bootstrap_resamples=0")

    return BeamMomentsResult(
        reference=reference,
        reference_name=reference_name,
        coordinate_time_s=coordinate_time_s,
        coordinate_time_tolerance_s=coordinate_time_tolerance_s,
        particle_count=positions.shape[0],
        source_particle_count=total_source_count,
        source_sample_ids=included_ids,
        excluded_source_sample_ids=excluded_ids,
        weight_sum=weight_sum,
        effective_sample_size=effective_sample_size,
        normalized_weights=[float(value) for value in normalized_weights],
        centroid_si=tuple(float(value) for value in centroid),
        covariance_si=[[float(value) for value in row] for row in covariance],
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=bootstrap_seed if bootstrap_resamples else None,
        bootstrap_rng="numpy_pcg64dxsm" if bootstrap_resamples else None,
        sampling_uncertainty=uncertainties,
        warnings=warnings,
        **metrics,
    )
