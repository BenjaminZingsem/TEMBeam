"""Deterministic component-local maps of recorded terminal particle losses.

The public request is unit aware, while :func:`compute_component_loss_map_si`
accepts explicit SI source and loss records.  A missing terminal-loss record is
only that: it is not evidence that a particle reached, intersected, or passed
the target component.  Consequently this module deliberately exposes no
transmission or survival estimator.

Array axes are ``[local_y][local_x]``.  Spatial bins are left-closed and
right-open except for the final upper edge, which is closed.  The time gate is
left-closed and right-open.  Losses are point deposits with no smoothing or
particle shape.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, StrictFloat, StrictInt, model_validator

from .base import StrictModel
from .units import Length, Time, si_value


_NORMALIZATION_RELATIVE_TOLERANCE = 2.0e-13
_NORMALIZATION_ABSOLUTE_TOLERANCE = np.finfo(np.float64).tiny
_StrictFiniteFloat = Annotated[StrictFloat, Field(allow_inf_nan=False)]
_StrictFraction = Annotated[
    StrictFloat,
    Field(ge=0.0, le=1.0, allow_inf_nan=False),
]
_StrictConfidenceLevel = Annotated[
    StrictFloat,
    Field(gt=0.0, lt=1.0, allow_inf_nan=False),
]
_SourceSampleId = Annotated[
    StrictInt,
    Field(ge=0, le=2**64 - 1),
]

COMPONENT_LOSS_MAP_APPROXIMATION = {
    "name": "finite_component_loss_binning",
    "justification": (
        "terminal loss events for the requested component are accumulated into finite "
        "rectangular component-local cells over one explicit coordinate-time gate"
    ),
    "validity_range": (
        "loss-only post-processing of unique recorded terminal events on one planar "
        "zero-thickness analytical aperture"
    ),
    "estimated_error": (
        "no spatial discretization or boundary-model error estimate; optional bootstrap "
        "reports conditional representative-cohort sensitivity only"
    ),
}


def _values_match(left: float, right: float) -> bool:
    return math.isclose(
        left,
        right,
        rel_tol=_NORMALIZATION_RELATIVE_TOLERANCE,
        abs_tol=_NORMALIZATION_ABSOLUTE_TOLERANCE,
    )


def _finite_weight_sum(values: Sequence[float], *, context: str) -> float:
    try:
        total = math.fsum(values)
    except OverflowError as exc:
        raise ValueError(f"{context} weight sum must be finite") from exc
    if not math.isfinite(total):
        raise ValueError(f"{context} weight sum must be finite")
    return total


def _unit_fraction(numerator: float, denominator: float, *, context: str) -> float:
    value = numerator / denominator
    if value < -_NORMALIZATION_RELATIVE_TOLERANCE or value > (
        1.0 + _NORMALIZATION_RELATIVE_TOLERANCE
    ):
        raise ValueError(f"{context} must be a unit-interval fraction")
    return min(1.0, max(0.0, value))


class ComponentLossMapRequest(StrictModel):
    """One regular-grid map of terminal losses at a named planar target."""

    name: str = Field(min_length=1)
    target_component: str = Field(min_length=1)
    half_extent_x: Length
    half_extent_y: Length
    cells_x: StrictInt = Field(default=64, ge=1)
    cells_y: StrictInt = Field(default=64, ge=1)
    time_start: Time
    time_end: Time
    bootstrap_resamples: StrictInt = Field(default=0, ge=0)
    bootstrap_confidence_level: _StrictConfidenceLevel = 0.95
    bootstrap_seed: StrictInt | None = Field(default=None, ge=0, le=2**64 - 1)

    @model_validator(mode="after")
    def extents_gate_and_bootstrap_are_valid(self) -> "ComponentLossMapRequest":
        half_x_m, half_y_m = self.half_extent_m
        if half_x_m <= 0.0 or half_y_m <= 0.0:
            raise ValueError("loss-map half extents must be positive")
        start_s, end_s = self.time_gate_s
        if end_s <= start_s:
            raise ValueError("loss-map time_end must be greater than time_start")
        if 0 < self.bootstrap_resamples < 20:
            raise ValueError("bootstrap_resamples must be zero or at least 20")
        if self.bootstrap_resamples == 0 and self.bootstrap_seed is not None:
            raise ValueError("bootstrap_seed requires bootstrap_resamples > 0")
        return self

    @property
    def half_extent_m(self) -> tuple[float, float]:
        return (
            si_value(self.half_extent_x, "meter"),
            si_value(self.half_extent_y, "meter"),
        )

    @property
    def time_gate_s(self) -> tuple[float, float]:
        return (
            si_value(self.time_start, "second"),
            si_value(self.time_end, "second"),
        )


class ComponentLossSourceSampleSI(StrictModel):
    """Charge and represented multiplicity of one complete-cohort sample."""

    source_sample_id: _SourceSampleId
    charge_c: _StrictFiniteFloat
    weight: _StrictFiniteFloat = Field(gt=0.0)


class ComponentTerminalLossSampleSI(StrictModel):
    """One terminal loss in the named component's local x/y coordinates."""

    source_sample_id: _SourceSampleId
    component_name: str = Field(min_length=1)
    reason: Literal["aperture_blocked", "material_entry"]
    time_s: _StrictFiniteFloat
    local_x_m: _StrictFiniteFloat
    local_y_m: _StrictFiniteFloat


class ComponentLossMapSamplingUncertainty(StrictModel):
    """Conditional paired-source bootstrap sensitivity, not model uncertainty."""

    method: Literal[
        "paired_source_sample_bootstrap_fixed_total_represented_weight"
    ] = "paired_source_sample_bootstrap_fixed_total_represented_weight"
    resamples: StrictInt = Field(ge=20)
    seed: StrictInt = Field(ge=0, le=2**64 - 1)
    rng: Literal["numpy_pcg64dxsm"] = "numpy_pcg64dxsm"
    confidence_level: _StrictConfidenceLevel
    scope: Literal[
        "conditional_finite_representative_cohort_sensitivity_only"
    ] = "conditional_finite_representative_cohort_sensitivity_only"
    standard_error_lost_charge_fluence_c_m2: list[list[_StrictFiniteFloat]]
    confidence_interval_lower_lost_charge_fluence_c_m2: list[
        list[_StrictFiniteFloat]
    ]
    confidence_interval_upper_lost_charge_fluence_c_m2: list[
        list[_StrictFiniteFloat]
    ]
    standard_error_target_component_loss_in_gate_weight_fraction: _StrictFiniteFloat = (
        Field(ge=0.0)
    )
    confidence_interval_target_component_loss_in_gate_weight_fraction: tuple[
        _StrictFraction, _StrictFraction
    ]
    standard_error_recorded_loss_weight_fraction: _StrictFiniteFloat = Field(ge=0.0)
    confidence_interval_recorded_loss_weight_fraction: tuple[
        _StrictFraction, _StrictFraction
    ]

    def validate_grid_shape(self, expected_shape: tuple[int, int]) -> None:
        for name, values in (
            (
                "standard_error_lost_charge_fluence_c_m2",
                self.standard_error_lost_charge_fluence_c_m2,
            ),
            (
                "confidence_interval_lower_lost_charge_fluence_c_m2",
                self.confidence_interval_lower_lost_charge_fluence_c_m2,
            ),
            (
                "confidence_interval_upper_lost_charge_fluence_c_m2",
                self.confidence_interval_upper_lost_charge_fluence_c_m2,
            ),
        ):
            array = np.asarray(values, dtype=np.float64)
            if array.shape != expected_shape or not np.all(np.isfinite(array)):
                raise ValueError(f"{name} must be one finite value per loss-map cell")
        standard_error = np.asarray(
            self.standard_error_lost_charge_fluence_c_m2, dtype=np.float64
        )
        lower = np.asarray(
            self.confidence_interval_lower_lost_charge_fluence_c_m2,
            dtype=np.float64,
        )
        upper = np.asarray(
            self.confidence_interval_upper_lost_charge_fluence_c_m2,
            dtype=np.float64,
        )
        if np.any(standard_error < 0.0):
            raise ValueError("loss-map bootstrap standard errors cannot be negative")
        if np.any(lower > upper):
            raise ValueError("loss-map bootstrap confidence bounds must be ordered")
        for name, bounds in (
            (
                "target-component in-gate loss fraction",
                self.confidence_interval_target_component_loss_in_gate_weight_fraction,
            ),
            (
                "recorded-loss fraction",
                self.confidence_interval_recorded_loss_weight_fraction,
            ),
        ):
            if bounds[0] > bounds[1]:
                raise ValueError(f"loss-map {name} confidence bounds must be ordered")


class ComponentLossMapResult(StrictModel):
    """Strict loss-only product with exact cohort and normalization identities."""

    schema_version: Literal["1.0"] = "1.0"
    request_name: str = Field(min_length=1)
    target_component: str = Field(min_length=1)
    coordinate_frame: Literal["target_component_local_xy"] = (
        "target_component_local_xy"
    )
    array_axis_order: Literal["local_y_local_x"] = "local_y_local_x"
    estimator: Literal["terminal_point_loss_rectangular_cell"] = (
        "terminal_point_loss_rectangular_cell"
    )
    time_gate_boundary: Literal["left_closed_right_open"] = (
        "left_closed_right_open"
    )
    spatial_bin_boundary: Literal[
        "left_closed_right_open_last_upper_closed"
    ] = "left_closed_right_open_last_upper_closed"
    half_extent_m: tuple[_StrictFiniteFloat, _StrictFiniteFloat]
    time_gate_half_open_s: tuple[_StrictFiniteFloat, _StrictFiniteFloat]
    grid_shape_xy: tuple[StrictInt, StrictInt]
    x_bin_edges_m: list[_StrictFiniteFloat]
    y_bin_edges_m: list[_StrictFiniteFloat]
    cell_area_m2: _StrictFiniteFloat = Field(gt=0.0)
    computational_loss_count: list[list[StrictInt]]
    physical_particle_equivalent_loss_weight: list[list[_StrictFiniteFloat]]
    signed_lost_charge_c: list[list[_StrictFiniteFloat]]
    signed_lost_charge_fluence_c_m2: list[list[_StrictFiniteFloat]]

    source_particle_count: StrictInt = Field(ge=1)
    source_sample_ids: list[_SourceSampleId]
    target_component_loss_in_gate_source_sample_ids: list[_SourceSampleId]
    target_component_loss_outside_gate_source_sample_ids: list[_SourceSampleId]
    other_component_loss_source_sample_ids: list[_SourceSampleId]
    no_recorded_loss_source_sample_ids: list[_SourceSampleId]

    source_weight_sum: _StrictFiniteFloat = Field(gt=0.0)
    target_component_loss_in_gate_weight_sum: _StrictFiniteFloat = Field(ge=0.0)
    target_component_loss_outside_gate_weight_sum: _StrictFiniteFloat = Field(ge=0.0)
    other_component_loss_weight_sum: _StrictFiniteFloat = Field(ge=0.0)
    no_recorded_loss_weight_sum: _StrictFiniteFloat = Field(ge=0.0)
    target_component_loss_weight_sum: _StrictFiniteFloat = Field(ge=0.0)
    recorded_loss_weight_sum: _StrictFiniteFloat = Field(ge=0.0)

    target_component_loss_in_gate_weight_fraction: _StrictFraction
    target_component_loss_outside_gate_weight_fraction: _StrictFraction
    other_component_loss_weight_fraction: _StrictFraction
    no_recorded_loss_weight_fraction: _StrictFraction
    target_component_loss_weight_fraction: _StrictFraction
    recorded_loss_weight_fraction: _StrictFraction

    integrated_signed_lost_charge_c: _StrictFiniteFloat
    sampling_uncertainty: ComponentLossMapSamplingUncertainty | None = None
    limitations: tuple[
        Literal["planar_target_local_xy_area_only"],
        Literal["finite_rectangular_bins_no_smoothing_or_particle_shape"],
        Literal["one_terminal_loss_record_per_source_maximum"],
        Literal[
            "no_recorded_loss_is_not_transmission_or_target_intersection_evidence"
        ],
        Literal["post_processed_terminal_loss_events_not_material_response"],
    ] = (
        "planar_target_local_xy_area_only",
        "finite_rectangular_bins_no_smoothing_or_particle_shape",
        "one_terminal_loss_record_per_source_maximum",
        "no_recorded_loss_is_not_transmission_or_target_intersection_evidence",
        "post_processed_terminal_loss_events_not_material_response",
    )

    @model_validator(mode="after")
    def grid_cohorts_and_normalization_are_consistent(
        self,
    ) -> "ComponentLossMapResult":
        bins_x, bins_y = self.grid_shape_xy
        if bins_x <= 0 or bins_y <= 0:
            raise ValueError("loss-map grid dimensions must be positive")
        expected_shape = (bins_y, bins_x)
        half_extent = np.asarray(self.half_extent_m, dtype=np.float64)
        if half_extent.shape != (2,) or np.any(half_extent <= 0.0):
            raise ValueError("loss-map half extents must be finite and positive")
        gate_start_s, gate_end_s = self.time_gate_half_open_s
        if gate_end_s <= gate_start_s:
            raise ValueError("loss-map time gate must have positive duration")

        x_edges = np.asarray(self.x_bin_edges_m, dtype=np.float64)
        y_edges = np.asarray(self.y_bin_edges_m, dtype=np.float64)
        expected_x_edges = np.linspace(-half_extent[0], half_extent[0], bins_x + 1)
        expected_y_edges = np.linspace(-half_extent[1], half_extent[1], bins_y + 1)
        if not np.array_equal(x_edges, expected_x_edges) or not np.array_equal(
            y_edges, expected_y_edges
        ):
            raise ValueError("loss-map bin edges must uniformly cover the full target extent")
        expected_area = (2.0 * half_extent[0] / bins_x) * (
            2.0 * half_extent[1] / bins_y
        )
        if self.cell_area_m2 != expected_area:
            raise ValueError("loss-map cell area is inconsistent with its bin edges")

        arrays: dict[str, np.ndarray] = {}
        for name, values in (
            ("computational_loss_count", self.computational_loss_count),
            (
                "physical_particle_equivalent_loss_weight",
                self.physical_particle_equivalent_loss_weight,
            ),
            ("signed_lost_charge_c", self.signed_lost_charge_c),
            ("signed_lost_charge_fluence_c_m2", self.signed_lost_charge_fluence_c_m2),
        ):
            array = np.asarray(values)
            if array.shape != expected_shape or not np.all(np.isfinite(array)):
                raise ValueError(f"{name} must be one finite value per loss-map cell")
            arrays[name] = array
        counts = arrays["computational_loss_count"]
        weights = arrays["physical_particle_equivalent_loss_weight"].astype(np.float64)
        charges = arrays["signed_lost_charge_c"].astype(np.float64)
        fluence = arrays["signed_lost_charge_fluence_c_m2"].astype(np.float64)
        if np.any(counts < 0) or np.any(weights < 0.0):
            raise ValueError("loss-map cell counts and weights cannot be negative")
        if np.any((counts == 0) != (weights == 0.0)):
            raise ValueError("loss-map zero counts and weights must identify the same cells")
        if not np.array_equal(fluence, charges / self.cell_area_m2):
            raise ValueError("lost-charge fluence must equal lost charge divided by cell area")

        cohorts = {
            "target_component_loss_in_gate_source_sample_ids": (
                self.target_component_loss_in_gate_source_sample_ids
            ),
            "target_component_loss_outside_gate_source_sample_ids": (
                self.target_component_loss_outside_gate_source_sample_ids
            ),
            "other_component_loss_source_sample_ids": (
                self.other_component_loss_source_sample_ids
            ),
            "no_recorded_loss_source_sample_ids": self.no_recorded_loss_source_sample_ids,
        }
        for name, identifiers in {
            "source_sample_ids": self.source_sample_ids,
            **cohorts,
        }.items():
            if identifiers != sorted(identifiers) or len(identifiers) != len(
                set(identifiers)
            ):
                raise ValueError(f"{name} must be sorted and unique")
        cohort_sets = [set(identifiers) for identifiers in cohorts.values()]
        if any(
            cohort_sets[left] & cohort_sets[right]
            for left in range(4)
            for right in range(left + 1, 4)
        ):
            raise ValueError("loss-map source cohorts must be disjoint")
        if set(self.source_sample_ids) != set().union(*cohort_sets):
            raise ValueError("loss-map source cohorts must partition source IDs")
        if self.source_particle_count != len(self.source_sample_ids):
            raise ValueError("loss-map source_particle_count must match source IDs")
        if int(np.sum(counts)) != len(
            self.target_component_loss_in_gate_source_sample_ids
        ):
            raise ValueError("loss-map cell counts must match target in-gate loss IDs")
        if not _values_match(
            float(np.sum(weights)), self.target_component_loss_in_gate_weight_sum
        ):
            raise ValueError("loss-map cell weights must match target in-gate loss weight")
        if not _values_match(
            self.source_weight_sum,
            self.target_component_loss_in_gate_weight_sum
            + self.target_component_loss_outside_gate_weight_sum
            + self.other_component_loss_weight_sum
            + self.no_recorded_loss_weight_sum,
        ):
            raise ValueError("loss-map cohort weights must partition source_weight_sum")
        if not _values_match(
            self.target_component_loss_weight_sum,
            self.target_component_loss_in_gate_weight_sum
            + self.target_component_loss_outside_gate_weight_sum,
        ):
            raise ValueError("target-component loss weight sum is inconsistent")
        if not _values_match(
            self.recorded_loss_weight_sum,
            self.target_component_loss_weight_sum + self.other_component_loss_weight_sum,
        ):
            raise ValueError("recorded-loss weight sum is inconsistent")

        expected_fractions = (
            (
                "target_component_loss_in_gate_weight_fraction",
                self.target_component_loss_in_gate_weight_sum,
            ),
            (
                "target_component_loss_outside_gate_weight_fraction",
                self.target_component_loss_outside_gate_weight_sum,
            ),
            ("other_component_loss_weight_fraction", self.other_component_loss_weight_sum),
            ("no_recorded_loss_weight_fraction", self.no_recorded_loss_weight_sum),
            ("target_component_loss_weight_fraction", self.target_component_loss_weight_sum),
            ("recorded_loss_weight_fraction", self.recorded_loss_weight_sum),
        )
        for field_name, numerator in expected_fractions:
            if not _values_match(
                getattr(self, field_name), numerator / self.source_weight_sum
            ):
                raise ValueError(f"{field_name} is inconsistent with its weight sum")
        if not _values_match(
            self.target_component_loss_in_gate_weight_fraction
            + self.target_component_loss_outside_gate_weight_fraction
            + self.other_component_loss_weight_fraction
            + self.no_recorded_loss_weight_fraction,
            1.0,
        ):
            raise ValueError("loss-map cohort weight fractions must sum to one")
        if float(np.sum(charges)) != self.integrated_signed_lost_charge_c:
            raise ValueError("loss-map integrated signed charge is inconsistent")
        if self.sampling_uncertainty is not None:
            self.sampling_uncertainty.validate_grid_shape(expected_shape)
        return self


def _validated_source_samples(
    values: Sequence[ComponentLossSourceSampleSI | dict],
) -> list[ComponentLossSourceSampleSI]:
    samples = [
        value
        if isinstance(value, ComponentLossSourceSampleSI)
        else ComponentLossSourceSampleSI.model_validate(value)
        for value in values
    ]
    if not samples:
        raise ValueError("loss-map calculation requires at least one source sample")
    identifiers = [sample.source_sample_id for sample in samples]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("loss-map source_sample_id values must be unique")
    _finite_weight_sum(
        [sample.weight for sample in samples], context="loss-map source"
    )
    return sorted(samples, key=lambda sample: sample.source_sample_id)


def _validated_terminal_losses(
    values: Sequence[ComponentTerminalLossSampleSI | dict],
    source_ids: set[int],
) -> list[ComponentTerminalLossSampleSI]:
    losses = [
        value
        if isinstance(value, ComponentTerminalLossSampleSI)
        else ComponentTerminalLossSampleSI.model_validate(value)
        for value in values
    ]
    identifiers = [loss.source_sample_id for loss in losses]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("loss-map diagnostic permits at most one terminal loss per source")
    unknown = set(identifiers) - source_ids
    if unknown:
        raise ValueError(f"loss-map records reference unknown source IDs: {sorted(unknown)!r}")
    return sorted(losses, key=lambda loss: loss.source_sample_id)


def _cell_index(value: float, edges: np.ndarray) -> int:
    if value < edges[0] or value > edges[-1]:
        raise ValueError("target-component loss lies outside the declared loss-map extent")
    if value == edges[-1]:
        return len(edges) - 2
    return int(np.searchsorted(edges, value, side="right") - 1)


def _validated_bootstrap_seed(
    request: ComponentLossMapRequest, default_bootstrap_seed: int | None
) -> int:
    seed = request.bootstrap_seed
    if seed is None:
        seed = default_bootstrap_seed
    if seed is None:
        raise ValueError(
            "enabled loss-map bootstrap requires request.bootstrap_seed or "
            "default_bootstrap_seed"
        )
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValueError("default_bootstrap_seed must be an integer")
    seed = int(seed)
    if not 0 <= seed <= 2**64 - 1:
        raise ValueError("default_bootstrap_seed must be in the uint64 range")
    return seed


def _bootstrap_uncertainty(
    *,
    request: ComponentLossMapRequest,
    sources: list[ComponentLossSourceSampleSI],
    source_cell_indices: np.ndarray,
    source_is_recorded_loss: np.ndarray,
    cell_count: int,
    cell_area_m2: float,
    default_bootstrap_seed: int | None,
) -> ComponentLossMapSamplingUncertainty | None:
    if request.bootstrap_resamples == 0:
        return None
    charges = np.asarray([sample.charge_c for sample in sources], dtype=np.float64)
    if not np.all(charges == charges[0]):
        raise ValueError("loss-map bootstrap currently requires one common particle charge")
    weights = np.asarray([sample.weight for sample in sources], dtype=np.float64)
    source_weight_sum = _finite_weight_sum(
        weights.tolist(), context="loss-map source"
    )
    seed = _validated_bootstrap_seed(request, default_bootstrap_seed)
    generator = np.random.Generator(np.random.PCG64DXSM(seed))
    replicated_fluence = np.empty(
        (request.bootstrap_resamples, cell_count), dtype=np.float64
    )
    replicated_target_fraction = np.empty(request.bootstrap_resamples, dtype=np.float64)
    replicated_recorded_fraction = np.empty(request.bootstrap_resamples, dtype=np.float64)
    for replicate in range(request.bootstrap_resamples):
        indices = generator.integers(0, len(sources), size=len(sources))
        # Normalize by the largest selected weight before restoring the fixed
        # source total. This avoids overflow when a resample repeats one very
        # large weight and avoids an all-zero underflow when it happens to
        # select only tiny weights from a high-dynamic-range source cohort.
        selected_weights = weights[indices]
        selected_scale = float(np.max(selected_weights))
        scaled_weights = selected_weights / selected_scale
        normalized_weights = source_weight_sum * (
            scaled_weights / float(np.sum(scaled_weights))
        )
        replicate_cells = source_cell_indices[indices]
        deposited = replicate_cells >= 0
        cell_charges = np.bincount(
            replicate_cells[deposited],
            weights=charges[indices][deposited] * normalized_weights[deposited],
            minlength=cell_count,
        )
        if not np.all(np.isfinite(cell_charges)):
            raise ValueError("loss-map bootstrap charge accumulation must be finite")
        replicated_fluence[replicate] = cell_charges / cell_area_m2
        replicated_target_fraction[replicate] = _unit_fraction(
            float(np.sum(normalized_weights[deposited])),
            source_weight_sum,
            context="bootstrap target-component in-gate loss fraction",
        )
        replicated_recorded_fraction[replicate] = _unit_fraction(
            float(np.sum(normalized_weights[source_is_recorded_loss[indices]])),
            source_weight_sum,
            context="bootstrap recorded-loss fraction",
        )

    alpha = 1.0 - request.bootstrap_confidence_level
    lower_quantile = alpha / 2.0
    upper_quantile = 1.0 - lower_quantile
    shape = (request.cells_y, request.cells_x)
    target_bounds = np.quantile(
        replicated_target_fraction, [lower_quantile, upper_quantile]
    )
    recorded_bounds = np.quantile(
        replicated_recorded_fraction, [lower_quantile, upper_quantile]
    )
    return ComponentLossMapSamplingUncertainty(
        resamples=request.bootstrap_resamples,
        seed=seed,
        confidence_level=request.bootstrap_confidence_level,
        standard_error_lost_charge_fluence_c_m2=np.std(
            replicated_fluence, axis=0, ddof=1
        )
        .reshape(shape)
        .tolist(),
        confidence_interval_lower_lost_charge_fluence_c_m2=np.quantile(
            replicated_fluence, lower_quantile, axis=0
        )
        .reshape(shape)
        .tolist(),
        confidence_interval_upper_lost_charge_fluence_c_m2=np.quantile(
            replicated_fluence, upper_quantile, axis=0
        )
        .reshape(shape)
        .tolist(),
        standard_error_target_component_loss_in_gate_weight_fraction=float(
            np.std(replicated_target_fraction, ddof=1)
        ),
        confidence_interval_target_component_loss_in_gate_weight_fraction=(
            float(target_bounds[0]),
            float(target_bounds[1]),
        ),
        standard_error_recorded_loss_weight_fraction=float(
            np.std(replicated_recorded_fraction, ddof=1)
        ),
        confidence_interval_recorded_loss_weight_fraction=(
            float(recorded_bounds[0]),
            float(recorded_bounds[1]),
        ),
    )


def compute_component_loss_map_si(
    request: ComponentLossMapRequest | dict,
    *,
    source_samples: Sequence[ComponentLossSourceSampleSI | dict],
    terminal_losses: Sequence[ComponentTerminalLossSampleSI | dict],
    default_bootstrap_seed: int | None = None,
) -> ComponentLossMapResult:
    """Map recorded target-component terminal losses in explicit SI units.

    The input source cohort must be complete for the run and terminal losses
    must contain at most one record per source. The caller owns transformation
    into the target's local frame and must use this charge-per-local-xy-area
    estimator only when local x/y form a physical planar surface chart. The
    public scene runtime therefore restricts this v1 product to executable
    zero-thickness apertures.
    """

    configuration = (
        request
        if isinstance(request, ComponentLossMapRequest)
        else ComponentLossMapRequest.model_validate(request)
    )
    sources = _validated_source_samples(source_samples)
    source_by_id = {sample.source_sample_id: sample for sample in sources}
    losses = _validated_terminal_losses(terminal_losses, set(source_by_id))

    half_x_m, half_y_m = configuration.half_extent_m
    x_edges = np.linspace(-half_x_m, half_x_m, configuration.cells_x + 1)
    y_edges = np.linspace(-half_y_m, half_y_m, configuration.cells_y + 1)
    cell_area_m2 = float(
        (2.0 * half_x_m / configuration.cells_x)
        * (2.0 * half_y_m / configuration.cells_y)
    )
    start_s, end_s = configuration.time_gate_s
    cell_count = configuration.cells_x * configuration.cells_y
    counts = np.zeros(cell_count, dtype=np.int64)
    cell_weights = np.zeros(cell_count, dtype=np.float64)
    cell_charges = np.zeros(cell_count, dtype=np.float64)

    source_order = {sample.source_sample_id: index for index, sample in enumerate(sources)}
    source_cell_indices = np.full(len(sources), -1, dtype=np.int64)
    source_is_recorded_loss = np.zeros(len(sources), dtype=np.bool_)
    target_in_gate_ids: list[int] = []
    target_outside_gate_ids: list[int] = []
    other_component_ids: list[int] = []
    recorded_ids: set[int] = set()
    for loss in losses:
        identifier = loss.source_sample_id
        recorded_ids.add(identifier)
        source_index = source_order[identifier]
        source_is_recorded_loss[source_index] = True
        if loss.component_name != configuration.target_component:
            other_component_ids.append(identifier)
            continue
        if not start_s <= loss.time_s < end_s:
            target_outside_gate_ids.append(identifier)
            continue
        x_index = _cell_index(loss.local_x_m, x_edges)
        y_index = _cell_index(loss.local_y_m, y_edges)
        cell_index = y_index * configuration.cells_x + x_index
        source = source_by_id[identifier]
        counts[cell_index] += 1
        cell_weights[cell_index] += source.weight
        cell_charges[cell_index] += source.charge_c * source.weight
        source_cell_indices[source_index] = cell_index
        target_in_gate_ids.append(identifier)

    source_ids = sorted(source_by_id)
    target_in_gate_ids.sort()
    target_outside_gate_ids.sort()
    other_component_ids.sort()
    no_recorded_loss_ids = sorted(set(source_ids) - recorded_ids)
    source_weight_sum = _finite_weight_sum(
        [source_by_id[value].weight for value in source_ids],
        context="loss-map source",
    )
    target_in_gate_weight_sum = float(np.sum(cell_weights))
    target_outside_gate_weight_sum = _finite_weight_sum(
        [source_by_id[value].weight for value in target_outside_gate_ids],
        context="target-component outside-gate loss",
    )
    other_component_weight_sum = _finite_weight_sum(
        [source_by_id[value].weight for value in other_component_ids],
        context="other-component loss",
    )
    no_recorded_loss_weight_sum = _finite_weight_sum(
        [source_by_id[value].weight for value in no_recorded_loss_ids],
        context="no-recorded-loss cohort",
    )
    target_component_loss_weight_sum = (
        target_in_gate_weight_sum + target_outside_gate_weight_sum
    )
    recorded_loss_weight_sum = (
        target_component_loss_weight_sum + other_component_weight_sum
    )
    shape = (configuration.cells_y, configuration.cells_x)
    charge_grid = cell_charges.reshape(shape)
    if not np.all(np.isfinite(cell_weights)) or not np.all(np.isfinite(charge_grid)):
        raise ValueError("loss-map weighted cell accumulation must be finite")
    fluence_grid = charge_grid / cell_area_m2
    uncertainty = _bootstrap_uncertainty(
        request=configuration,
        sources=sources,
        source_cell_indices=source_cell_indices,
        source_is_recorded_loss=source_is_recorded_loss,
        cell_count=cell_count,
        cell_area_m2=cell_area_m2,
        default_bootstrap_seed=default_bootstrap_seed,
    )
    return ComponentLossMapResult(
        request_name=configuration.name,
        target_component=configuration.target_component,
        half_extent_m=(half_x_m, half_y_m),
        time_gate_half_open_s=(start_s, end_s),
        grid_shape_xy=(configuration.cells_x, configuration.cells_y),
        x_bin_edges_m=x_edges.tolist(),
        y_bin_edges_m=y_edges.tolist(),
        cell_area_m2=cell_area_m2,
        computational_loss_count=counts.reshape(shape).tolist(),
        physical_particle_equivalent_loss_weight=cell_weights.reshape(shape).tolist(),
        signed_lost_charge_c=charge_grid.tolist(),
        signed_lost_charge_fluence_c_m2=fluence_grid.tolist(),
        source_particle_count=len(sources),
        source_sample_ids=source_ids,
        target_component_loss_in_gate_source_sample_ids=target_in_gate_ids,
        target_component_loss_outside_gate_source_sample_ids=target_outside_gate_ids,
        other_component_loss_source_sample_ids=other_component_ids,
        no_recorded_loss_source_sample_ids=no_recorded_loss_ids,
        source_weight_sum=source_weight_sum,
        target_component_loss_in_gate_weight_sum=target_in_gate_weight_sum,
        target_component_loss_outside_gate_weight_sum=target_outside_gate_weight_sum,
        other_component_loss_weight_sum=other_component_weight_sum,
        no_recorded_loss_weight_sum=no_recorded_loss_weight_sum,
        target_component_loss_weight_sum=target_component_loss_weight_sum,
        recorded_loss_weight_sum=recorded_loss_weight_sum,
        target_component_loss_in_gate_weight_fraction=_unit_fraction(
            target_in_gate_weight_sum,
            source_weight_sum,
            context="target-component in-gate loss fraction",
        ),
        target_component_loss_outside_gate_weight_fraction=_unit_fraction(
            target_outside_gate_weight_sum,
            source_weight_sum,
            context="target-component outside-gate loss fraction",
        ),
        other_component_loss_weight_fraction=_unit_fraction(
            other_component_weight_sum,
            source_weight_sum,
            context="other-component loss fraction",
        ),
        no_recorded_loss_weight_fraction=_unit_fraction(
            no_recorded_loss_weight_sum,
            source_weight_sum,
            context="no-recorded-loss fraction",
        ),
        target_component_loss_weight_fraction=_unit_fraction(
            target_component_loss_weight_sum,
            source_weight_sum,
            context="target-component loss fraction",
        ),
        recorded_loss_weight_fraction=_unit_fraction(
            recorded_loss_weight_sum,
            source_weight_sum,
            context="recorded-loss fraction",
        ),
        integrated_signed_lost_charge_c=float(np.sum(charge_grid)),
        sampling_uncertainty=uncertainty,
    )
