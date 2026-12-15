"""Deterministic observation-plane charge-fluence and current-density maps.

The public request is unit aware.  The numerical entry point is deliberately
named :func:`compute_plane_current_density_si`: source and crossing records are
explicit SI values, while the request supplies only auditable binning choices.

The estimator counts oriented particle crossings.  It must not be multiplied
by particle speed: doing so would count the flux twice.  Array axes are
``[local_y][local_x]`` and cover the full finite observation plane.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, StrictFloat, StrictInt, model_validator

from .base import StrictModel
from .units import Time, si_value, u


_NORMAL_TOLERANCE = 1.0e-12
_NORMALIZATION_RELATIVE_TOLERANCE = 2.0e-13
_NORMALIZATION_ABSOLUTE_TOLERANCE = np.finfo(np.float64).tiny
_StrictFiniteFloat = Annotated[
    StrictFloat,
    Field(allow_inf_nan=False),
]
_SourceSampleId = Annotated[
    StrictInt,
    Field(ge=0, le=2**64 - 1),
]

PLANE_CURRENT_DENSITY_APPROXIMATION = {
    "name": "finite_plane_current_density_binning",
    "justification": (
        "the requested observation-plane crossing cohort is accumulated into finite "
        "rectangular local-coordinate cells and averaged over one explicit "
        "coordinate-time gate"
    ),
    "validity_range": (
        "post-processing of unique recorded point-particle crossings on the selected "
        "finite observation plane"
    ),
    "estimated_error": (
        "no spatial discretization or model error estimate; optional bootstrap reports "
        "conditional representative-cohort sensitivity only"
    ),
}


def _values_match(left: float, right: float) -> bool:
    return math.isclose(
        left,
        right,
        rel_tol=_NORMALIZATION_RELATIVE_TOLERANCE,
        abs_tol=_NORMALIZATION_ABSOLUTE_TOLERANCE,
    )


class PlaneCurrentDensityRequest(StrictModel):
    """One regular-grid, time-gated observation-plane diagnostic request."""

    name: str = Field(min_length=1)
    observation_plane: str = Field(min_length=1)
    time_gate_start: Time = Field(default_factory=lambda: 0.0 * u.s)
    time_gate_end: Time
    grid_shape_xy: tuple[StrictInt, StrictInt] = (64, 64)
    bootstrap_resamples: StrictInt = Field(default=0, ge=0)
    bootstrap_seed: StrictInt | None = Field(default=None, ge=0, le=2**64 - 1)

    @model_validator(mode="after")
    def gate_grid_and_bootstrap_are_valid(self) -> "PlaneCurrentDensityRequest":
        start_s = si_value(self.time_gate_start, "second")
        end_s = si_value(self.time_gate_end, "second")
        if end_s <= start_s:
            raise ValueError("current-density time_gate_end must be greater than time_gate_start")
        bins_x, bins_y = self.grid_shape_xy
        if bins_x <= 0 or bins_y <= 0:
            raise ValueError("current-density grid dimensions must be positive")
        if 0 < self.bootstrap_resamples < 20:
            raise ValueError("bootstrap_resamples must be zero or at least 20")
        if self.bootstrap_resamples == 0 and self.bootstrap_seed is not None:
            raise ValueError("bootstrap_seed requires bootstrap_resamples > 0")
        return self

    @property
    def time_gate_s(self) -> tuple[float, float]:
        return (
            si_value(self.time_gate_start, "second"),
            si_value(self.time_gate_end, "second"),
        )


class PlaneCurrentSourceSampleSI(StrictModel):
    """Charge and multiplicity for one member of the complete source cohort."""

    source_sample_id: _SourceSampleId
    charge_c: _StrictFiniteFloat
    weight: _StrictFiniteFloat = Field(gt=0.0)


class PlaneCrossingSampleSI(StrictModel):
    """One crossing expressed in component-local position and oriented momentum."""

    source_sample_id: _SourceSampleId
    time_s: _StrictFiniteFloat
    local_position_xy_m: tuple[_StrictFiniteFloat, _StrictFiniteFloat]
    normal_momentum_kg_m_s: _StrictFiniteFloat

    @model_validator(mode="after")
    def crossing_has_an_orientation(self) -> "PlaneCrossingSampleSI":
        if self.normal_momentum_kg_m_s == 0.0:
            raise ValueError("plane crossing normal momentum cannot be zero or tangential")
        return self


class PlaneCurrentDensitySamplingUncertainty(StrictModel):
    """Conditional finite-cohort bootstrap sensitivity, not model uncertainty."""

    method: Literal[
        "paired_source_sample_bootstrap_fixed_total_represented_weight"
    ] = "paired_source_sample_bootstrap_fixed_total_represented_weight"
    resamples: StrictInt = Field(ge=20)
    seed: StrictInt = Field(ge=0, le=2**64 - 1)
    rng: Literal["numpy_pcg64dxsm"] = "numpy_pcg64dxsm"
    confidence_level: Literal[0.95] = 0.95
    scope: Literal[
        "conditional_finite_representative_cohort_sensitivity_only"
    ] = "conditional_finite_representative_cohort_sensitivity_only"
    standard_error_a_m2: list[list[_StrictFiniteFloat]]
    confidence_interval_lower_a_m2: list[list[_StrictFiniteFloat]]
    confidence_interval_upper_a_m2: list[list[_StrictFiniteFloat]]

    def validate_grid_shape(self, expected_shape: tuple[int, int]) -> None:
        for name, values in (
            ("standard_error_a_m2", self.standard_error_a_m2),
            ("confidence_interval_lower_a_m2", self.confidence_interval_lower_a_m2),
            ("confidence_interval_upper_a_m2", self.confidence_interval_upper_a_m2),
        ):
            array = np.asarray(values, dtype=np.float64)
            if array.shape != expected_shape or not np.all(np.isfinite(array)):
                raise ValueError(f"{name} must be one finite value per current-density cell")
        standard_error = np.asarray(self.standard_error_a_m2, dtype=np.float64)
        lower = np.asarray(self.confidence_interval_lower_a_m2, dtype=np.float64)
        upper = np.asarray(self.confidence_interval_upper_a_m2, dtype=np.float64)
        if np.any(standard_error < 0.0):
            raise ValueError("current-density bootstrap standard errors cannot be negative")
        if np.any(lower > upper):
            raise ValueError("current-density bootstrap confidence bounds must be ordered")


class PlaneCurrentDensityResult(StrictModel):
    """Strict regular-grid plane-current product with normalization identities."""

    schema_version: Literal["1.0"] = "1.0"
    request_name: str = Field(min_length=1)
    observation_plane: str = Field(min_length=1)
    coordinate_frame: Literal["component_local_xy"] = "component_local_xy"
    array_axis_order: Literal["local_y_local_x"] = "local_y_local_x"
    estimator: Literal[
        "oriented_point_crossing_rectangular_cell_time_average"
    ] = "oriented_point_crossing_rectangular_cell_time_average"
    time_gate_boundary: Literal["left_closed_right_open"] = "left_closed_right_open"
    spatial_bin_boundary: Literal[
        "left_closed_right_open_last_upper_closed"
    ] = "left_closed_right_open_last_upper_closed"
    plane_normal_global: tuple[_StrictFiniteFloat, _StrictFiniteFloat, _StrictFiniteFloat]
    plane_half_extent_m: tuple[_StrictFiniteFloat, _StrictFiniteFloat]
    time_gate_half_open_s: tuple[_StrictFiniteFloat, _StrictFiniteFloat]
    time_gate_duration_s: _StrictFiniteFloat = Field(gt=0.0)
    grid_shape_xy: tuple[StrictInt, StrictInt]
    x_bin_edges_m: list[_StrictFiniteFloat]
    y_bin_edges_m: list[_StrictFiniteFloat]
    cell_area_m2: _StrictFiniteFloat = Field(gt=0.0)
    computational_crossing_count: list[list[StrictInt]]
    physical_particle_equivalent_weight: list[list[_StrictFiniteFloat]]
    oriented_crossing_charge_c: list[list[_StrictFiniteFloat]]
    oriented_charge_fluence_c_m2: list[list[_StrictFiniteFloat]]
    time_averaged_normal_current_density_a_m2: list[list[_StrictFiniteFloat]]
    source_particle_count: StrictInt = Field(ge=1)
    source_sample_ids: list[_SourceSampleId]
    deposited_source_sample_ids: list[_SourceSampleId]
    outside_time_gate_source_sample_ids: list[_SourceSampleId]
    never_crossed_source_sample_ids: list[_SourceSampleId]
    source_weight_sum: _StrictFiniteFloat = Field(gt=0.0)
    deposited_weight_sum: _StrictFiniteFloat = Field(ge=0.0)
    outside_time_gate_weight_sum: _StrictFiniteFloat = Field(ge=0.0)
    never_crossed_weight_sum: _StrictFiniteFloat = Field(ge=0.0)
    integrated_oriented_crossing_charge_c: _StrictFiniteFloat
    integrated_time_averaged_normal_current_a: _StrictFiniteFloat
    sampling_uncertainty: PlaneCurrentDensitySamplingUncertainty | None = None
    limitations: tuple[
        Literal["finite_rectangular_bins_no_smoothing_or_particle_shape"],
        Literal["time_averaged_over_one_explicit_coordinate_time_gate"],
        Literal["not_solver_or_collective_current_deposition"],
    ] = (
        "finite_rectangular_bins_no_smoothing_or_particle_shape",
        "time_averaged_over_one_explicit_coordinate_time_gate",
        "not_solver_or_collective_current_deposition",
    )

    @model_validator(mode="after")
    def grid_cohorts_and_normalization_are_consistent(
        self,
    ) -> "PlaneCurrentDensityResult":
        bins_x, bins_y = self.grid_shape_xy
        if bins_x <= 0 or bins_y <= 0:
            raise ValueError("current-density grid dimensions must be positive")
        expected_shape = (bins_y, bins_x)
        normal = np.asarray(self.plane_normal_global, dtype=np.float64)
        if not math.isclose(
            float(np.linalg.norm(normal)),
            1.0,
            rel_tol=_NORMAL_TOLERANCE,
            abs_tol=_NORMAL_TOLERANCE,
        ):
            raise ValueError("current-density plane normal must have unit norm")
        half_extent = np.asarray(self.plane_half_extent_m, dtype=np.float64)
        if np.any(half_extent <= 0.0):
            raise ValueError("current-density plane half extents must be positive")
        gate_start_s, gate_end_s = self.time_gate_half_open_s
        if gate_end_s <= gate_start_s or self.time_gate_duration_s != gate_end_s - gate_start_s:
            raise ValueError("current-density time gate and duration are inconsistent")

        x_edges = np.asarray(self.x_bin_edges_m, dtype=np.float64)
        y_edges = np.asarray(self.y_bin_edges_m, dtype=np.float64)
        expected_x_edges = np.linspace(-half_extent[0], half_extent[0], bins_x + 1)
        expected_y_edges = np.linspace(-half_extent[1], half_extent[1], bins_y + 1)
        if not np.array_equal(x_edges, expected_x_edges) or not np.array_equal(
            y_edges, expected_y_edges
        ):
            raise ValueError("current-density bin edges must uniformly cover the full plane")
        expected_area = (2.0 * half_extent[0] / bins_x) * (
            2.0 * half_extent[1] / bins_y
        )
        if self.cell_area_m2 != expected_area:
            raise ValueError("current-density cell area is inconsistent with its bin edges")

        arrays: dict[str, np.ndarray] = {}
        for name, values in (
            ("computational_crossing_count", self.computational_crossing_count),
            ("physical_particle_equivalent_weight", self.physical_particle_equivalent_weight),
            ("oriented_crossing_charge_c", self.oriented_crossing_charge_c),
            ("oriented_charge_fluence_c_m2", self.oriented_charge_fluence_c_m2),
            (
                "time_averaged_normal_current_density_a_m2",
                self.time_averaged_normal_current_density_a_m2,
            ),
        ):
            array = np.asarray(values)
            if array.shape != expected_shape or not np.all(np.isfinite(array)):
                raise ValueError(f"{name} must be one finite value per current-density cell")
            arrays[name] = array
        counts = arrays["computational_crossing_count"]
        weights = arrays["physical_particle_equivalent_weight"].astype(np.float64)
        charges = arrays["oriented_crossing_charge_c"].astype(np.float64)
        fluence = arrays["oriented_charge_fluence_c_m2"].astype(np.float64)
        current = arrays["time_averaged_normal_current_density_a_m2"].astype(np.float64)
        if np.any(counts < 0) or np.any(weights < 0.0):
            raise ValueError("current-density cell counts and weights cannot be negative")
        if np.any((counts == 0) != (weights == 0.0)):
            raise ValueError(
                "current-density zero counts and zero weights must identify the same cells"
            )
        if not np.array_equal(fluence, charges / self.cell_area_m2):
            raise ValueError(
                "current-density charge fluence must equal charge divided by cell area"
            )
        if not np.array_equal(current, fluence / self.time_gate_duration_s):
            raise ValueError("current density must equal charge fluence divided by gate duration")

        source_ids = self.source_sample_ids
        deposited_ids = self.deposited_source_sample_ids
        outside_ids = self.outside_time_gate_source_sample_ids
        never_ids = self.never_crossed_source_sample_ids
        for name, values in (
            ("source_sample_ids", source_ids),
            ("deposited_source_sample_ids", deposited_ids),
            ("outside_time_gate_source_sample_ids", outside_ids),
            ("never_crossed_source_sample_ids", never_ids),
        ):
            if values != sorted(values) or len(values) != len(set(values)):
                raise ValueError(f"{name} must be sorted and unique")
            if any(value < 0 for value in values):
                raise ValueError(f"{name} cannot contain negative IDs")
        status_sets = [set(deposited_ids), set(outside_ids), set(never_ids)]
        if any(
            status_sets[left] & status_sets[right]
            for left in range(3)
            for right in range(left + 1, 3)
        ):
            raise ValueError("current-density source status cohorts must be disjoint")
        if set(source_ids) != set().union(*status_sets):
            raise ValueError("current-density source status cohorts must partition source IDs")
        if self.source_particle_count != len(source_ids):
            raise ValueError("current-density source_particle_count must match source IDs")
        if int(np.sum(counts)) != len(deposited_ids):
            raise ValueError("current-density cell counts must match deposited source IDs")
        if not _values_match(float(np.sum(weights)), self.deposited_weight_sum):
            raise ValueError("current-density cell weights must match deposited_weight_sum")
        if not _values_match(
            self.source_weight_sum,
            self.deposited_weight_sum
            + self.outside_time_gate_weight_sum
            + self.never_crossed_weight_sum,
        ):
            raise ValueError("current-density status weights must partition source_weight_sum")
        integrated_charge = float(np.sum(charges))
        integrated_current = float(np.sum(current) * self.cell_area_m2)
        if integrated_charge != self.integrated_oriented_crossing_charge_c:
            raise ValueError("current-density integrated crossing charge is inconsistent")
        if integrated_current != self.integrated_time_averaged_normal_current_a:
            raise ValueError("current-density integrated current is inconsistent")
        if not _values_match(
            integrated_current,
            integrated_charge / self.time_gate_duration_s,
        ):
            raise ValueError(
                "integrated current must equal crossing charge divided by gate duration"
            )
        if self.sampling_uncertainty is not None:
            self.sampling_uncertainty.validate_grid_shape(expected_shape)
        return self


def _validated_source_samples(
    values: Sequence[PlaneCurrentSourceSampleSI | dict],
) -> list[PlaneCurrentSourceSampleSI]:
    samples = [
        value
        if isinstance(value, PlaneCurrentSourceSampleSI)
        else PlaneCurrentSourceSampleSI.model_validate(value)
        for value in values
    ]
    if not samples:
        raise ValueError("current-density calculation requires at least one source sample")
    identifiers = [sample.source_sample_id for sample in samples]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("current-density source_sample_id values must be unique")
    if not np.isfinite(math.fsum(sample.weight for sample in samples)):
        raise ValueError("current-density source weight sum must be finite")
    return sorted(samples, key=lambda sample: sample.source_sample_id)


def _validated_crossings(
    values: Sequence[PlaneCrossingSampleSI | dict],
    source_ids: set[int],
) -> list[PlaneCrossingSampleSI]:
    crossings = [
        value
        if isinstance(value, PlaneCrossingSampleSI)
        else PlaneCrossingSampleSI.model_validate(value)
        for value in values
    ]
    identifiers = [crossing.source_sample_id for crossing in crossings]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError(
            "current-density diagnostic requires at most one crossing per source particle"
        )
    unknown = set(identifiers) - source_ids
    if unknown:
        raise ValueError(
            f"current-density crossings reference unknown source IDs: {sorted(unknown)!r}"
        )
    return sorted(crossings, key=lambda crossing: crossing.source_sample_id)


def _cell_index(value: float, edges: np.ndarray) -> int:
    if value < edges[0] or value > edges[-1]:
        raise ValueError("plane crossing lies outside the declared observation-plane extent")
    if value == edges[-1]:
        return len(edges) - 2
    return int(np.searchsorted(edges, value, side="right") - 1)


def _bootstrap_uncertainty(
    *,
    request: PlaneCurrentDensityRequest,
    sources: list[PlaneCurrentSourceSampleSI],
    source_cell_indices: np.ndarray,
    source_orientations: np.ndarray,
    cell_count: int,
    cell_area_m2: float,
    duration_s: float,
    default_bootstrap_seed: int | None,
) -> PlaneCurrentDensitySamplingUncertainty | None:
    if request.bootstrap_resamples == 0:
        return None
    charges = np.asarray([sample.charge_c for sample in sources], dtype=np.float64)
    if not np.all(charges == charges[0]):
        raise ValueError(
            "current-density bootstrap currently requires one common particle charge"
        )
    weights = np.asarray([sample.weight for sample in sources], dtype=np.float64)
    source_weight_sum = float(np.sum(weights))
    seed = (
        request.bootstrap_seed
        if request.bootstrap_seed is not None
        else default_bootstrap_seed
    )
    if seed is None:
        raise ValueError(
            "enabled current-density bootstrap requires request.bootstrap_seed or "
            "default_bootstrap_seed"
        )
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValueError("default_bootstrap_seed must be an integer")
    seed = int(seed)
    if not 0 <= seed <= 2**64 - 1:
        raise ValueError("default_bootstrap_seed must be in the uint64 range")
    generator = np.random.Generator(np.random.PCG64DXSM(seed))
    replicated = np.empty((request.bootstrap_resamples, cell_count), dtype=np.float64)
    for replicate in range(request.bootstrap_resamples):
        indices = generator.integers(0, len(sources), size=len(sources))
        replicate_weights = weights[indices]
        normalization = source_weight_sum / float(np.sum(replicate_weights))
        replicate_cells = source_cell_indices[indices]
        deposited = replicate_cells >= 0
        replicated_charge = np.bincount(
            replicate_cells[deposited],
            weights=(
                charges[indices][deposited]
                * replicate_weights[deposited]
                * normalization
                * source_orientations[indices][deposited]
            ),
            minlength=cell_count,
        )
        replicated[replicate] = replicated_charge / cell_area_m2 / duration_s
    bins_x, bins_y = request.grid_shape_xy
    shape = (bins_y, bins_x)
    return PlaneCurrentDensitySamplingUncertainty(
        resamples=request.bootstrap_resamples,
        seed=seed,
        standard_error_a_m2=np.std(replicated, axis=0, ddof=1).reshape(shape).tolist(),
        confidence_interval_lower_a_m2=np.quantile(
            replicated, 0.025, axis=0
        ).reshape(shape).tolist(),
        confidence_interval_upper_a_m2=np.quantile(
            replicated, 0.975, axis=0
        ).reshape(shape).tolist(),
    )


def compute_plane_current_density_si(
    request: PlaneCurrentDensityRequest | dict,
    *,
    plane_half_extent_m: tuple[float, float],
    plane_normal_global: tuple[float, float, float],
    source_samples: Sequence[PlaneCurrentSourceSampleSI | dict],
    crossings: Sequence[PlaneCrossingSampleSI | dict],
    default_bootstrap_seed: int | None = None,
) -> PlaneCurrentDensityResult:
    """Compute a deterministic oriented crossing-current map in explicit SI.

    Crossing momentum is the kinetic-momentum projection on
    ``plane_normal_global`` and is used only for its sign.  The caller owns the
    rigid-transform projection from a global event momentum.
    """

    configuration = (
        request
        if isinstance(request, PlaneCurrentDensityRequest)
        else PlaneCurrentDensityRequest.model_validate(request)
    )
    half_extent = np.asarray(plane_half_extent_m, dtype=np.float64)
    if (
        half_extent.shape != (2,)
        or not np.all(np.isfinite(half_extent))
        or np.any(half_extent <= 0.0)
    ):
        raise ValueError("plane_half_extent_m must contain two finite positive values")
    normal = np.asarray(plane_normal_global, dtype=np.float64)
    if normal.shape != (3,) or not np.all(np.isfinite(normal)) or not math.isclose(
        float(np.linalg.norm(normal)), 1.0, rel_tol=_NORMAL_TOLERANCE, abs_tol=_NORMAL_TOLERANCE
    ):
        raise ValueError("plane_normal_global must be a finite unit vector")
    sources = _validated_source_samples(source_samples)
    source_by_id = {sample.source_sample_id: sample for sample in sources}
    crossing_records = _validated_crossings(crossings, set(source_by_id))

    bins_x, bins_y = configuration.grid_shape_xy
    x_edges = np.linspace(-half_extent[0], half_extent[0], bins_x + 1)
    y_edges = np.linspace(-half_extent[1], half_extent[1], bins_y + 1)
    cell_area_m2 = float((2.0 * half_extent[0] / bins_x) * (2.0 * half_extent[1] / bins_y))
    gate_start_s, gate_end_s = configuration.time_gate_s
    duration_s = gate_end_s - gate_start_s
    cell_count = bins_x * bins_y
    counts = np.zeros(cell_count, dtype=np.int64)
    cell_weights = np.zeros(cell_count, dtype=np.float64)
    cell_charges = np.zeros(cell_count, dtype=np.float64)

    source_order = {sample.source_sample_id: index for index, sample in enumerate(sources)}
    source_cell_indices = np.full(len(sources), -1, dtype=np.int64)
    source_orientations = np.zeros(len(sources), dtype=np.float64)
    deposited_ids: list[int] = []
    outside_ids: list[int] = []
    crossing_ids: set[int] = set()
    for crossing in crossing_records:
        identifier = crossing.source_sample_id
        crossing_ids.add(identifier)
        x_m, y_m = crossing.local_position_xy_m
        x_index = _cell_index(x_m, x_edges)
        y_index = _cell_index(y_m, y_edges)
        if not gate_start_s <= crossing.time_s < gate_end_s:
            outside_ids.append(identifier)
            continue
        cell_index = y_index * bins_x + x_index
        source = source_by_id[identifier]
        orientation = 1.0 if crossing.normal_momentum_kg_m_s > 0.0 else -1.0
        counts[cell_index] += 1
        cell_weights[cell_index] += source.weight
        cell_charges[cell_index] += source.charge_c * source.weight * orientation
        source_index = source_order[identifier]
        source_cell_indices[source_index] = cell_index
        source_orientations[source_index] = orientation
        deposited_ids.append(identifier)

    source_ids = sorted(source_by_id)
    deposited_ids.sort()
    outside_ids.sort()
    never_ids = sorted(set(source_ids) - crossing_ids)
    source_weight_sum = math.fsum(source_by_id[value].weight for value in source_ids)
    outside_weight_sum = math.fsum(source_by_id[value].weight for value in outside_ids)
    never_weight_sum = math.fsum(source_by_id[value].weight for value in never_ids)
    deposited_weight_sum = float(np.sum(cell_weights))
    shape = (bins_y, bins_x)
    charge_grid = cell_charges.reshape(shape)
    fluence_grid = charge_grid / cell_area_m2
    current_grid = fluence_grid / duration_s
    uncertainty = _bootstrap_uncertainty(
        request=configuration,
        sources=sources,
        source_cell_indices=source_cell_indices,
        source_orientations=source_orientations,
        cell_count=cell_count,
        cell_area_m2=cell_area_m2,
        duration_s=duration_s,
        default_bootstrap_seed=default_bootstrap_seed,
    )
    return PlaneCurrentDensityResult(
        request_name=configuration.name,
        observation_plane=configuration.observation_plane,
        plane_normal_global=tuple(float(value) for value in normal),
        plane_half_extent_m=tuple(float(value) for value in half_extent),
        time_gate_half_open_s=(gate_start_s, gate_end_s),
        time_gate_duration_s=duration_s,
        grid_shape_xy=configuration.grid_shape_xy,
        x_bin_edges_m=x_edges.tolist(),
        y_bin_edges_m=y_edges.tolist(),
        cell_area_m2=cell_area_m2,
        computational_crossing_count=counts.reshape(shape).tolist(),
        physical_particle_equivalent_weight=cell_weights.reshape(shape).tolist(),
        oriented_crossing_charge_c=charge_grid.tolist(),
        oriented_charge_fluence_c_m2=fluence_grid.tolist(),
        time_averaged_normal_current_density_a_m2=current_grid.tolist(),
        source_particle_count=len(sources),
        source_sample_ids=source_ids,
        deposited_source_sample_ids=deposited_ids,
        outside_time_gate_source_sample_ids=outside_ids,
        never_crossed_source_sample_ids=never_ids,
        source_weight_sum=source_weight_sum,
        deposited_weight_sum=deposited_weight_sum,
        outside_time_gate_weight_sum=outside_weight_sum,
        never_crossed_weight_sum=never_weight_sum,
        integrated_oriented_crossing_charge_c=float(np.sum(charge_grid)),
        integrated_time_averaged_normal_current_a=float(
            np.sum(current_grid) * cell_area_m2
        ),
        sampling_uncertainty=uncertainty,
    )
