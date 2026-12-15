"""Deterministic maps of first-intersection aperture acceptance.

This module consumes an explicit complete source cohort and at most one recorded
*first* intersection with the requested aperture per source sample.  A source
without an intersection must explicitly say whether it suffered a terminal loss
before reaching the target or whether the run terminated first; absence is never
interpreted as either condition.

Map axes are ``[local_y][local_x]``.  Spatial bins are left-closed/right-open,
except that the final upper edge is closed.  The coordinate-time gate is
left-closed/right-open.  In-gate intersections outside the requested finite map
are retained in global acceptance statistics and reported as spatial overflow.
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
_SourceSampleId = Annotated[StrictInt, Field(ge=0, le=2**64 - 1)]
_NullableFraction = _StrictFraction | None

APERTURE_ACCEPTANCE_MAP_APPROXIMATION = {
    "name": "finite_aperture_acceptance_binning",
    "justification": (
        "explicit first-target-intersection outcomes are accumulated into finite "
        "rectangular aperture-local cells over one coordinate-time gate"
    ),
    "validity_range": (
        "first intersections with one executable zero-thickness analytical aperture "
        "using the hard-mask transmitted/blocked outcome"
    ),
    "estimated_error": (
        "no binning, event-location, or physical-model error estimate; optional "
        "bootstrap reports conditional finite representative-cohort sensitivity only"
    ),
}


def _values_match(left: float, right: float) -> bool:
    return math.isclose(
        left,
        right,
        rel_tol=_NORMALIZATION_RELATIVE_TOLERANCE,
        abs_tol=_NORMALIZATION_ABSOLUTE_TOLERANCE,
    )


def _finite_sum(values: Sequence[float], *, context: str) -> float:
    try:
        total = math.fsum(values)
    except OverflowError as exc:
        raise ValueError(f"{context} sum must be finite") from exc
    if not math.isfinite(total):
        raise ValueError(f"{context} sum must be finite")
    return total


def _unit_fraction(numerator: float, denominator: float, *, context: str) -> float:
    value = numerator / denominator
    if value < -_NORMALIZATION_RELATIVE_TOLERANCE or value > (
        1.0 + _NORMALIZATION_RELATIVE_TOLERANCE
    ):
        raise ValueError(f"{context} must be a unit-interval fraction")
    return min(1.0, max(0.0, value))


class ApertureAcceptanceMapRequest(StrictModel):
    """Finite component-local map and coordinate-time acceptance gate."""

    name: str = Field(min_length=1)
    target_component: str = Field(min_length=1)
    selector: Literal["first_target_intersection"] = "first_target_intersection"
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
    def extents_gate_and_bootstrap_are_valid(self) -> "ApertureAcceptanceMapRequest":
        half_x_m, half_y_m = self.half_extent_m
        if half_x_m <= 0.0 or half_y_m <= 0.0:
            raise ValueError("acceptance-map half extents must be positive")
        start_s, end_s = self.time_gate_s
        if end_s <= start_s:
            raise ValueError("acceptance-map time_end must be greater than time_start")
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


class ApertureAcceptanceSourceSampleSI(StrictModel):
    """One complete-cohort source sample and its explicit target-history state."""

    source_sample_id: _SourceSampleId
    charge_c: _StrictFiniteFloat
    weight: _StrictFiniteFloat = Field(gt=0.0)
    termination_reason: Literal[
        "target_intersection_recorded",
        "terminal_loss_before_target_intersection",
        "run_terminated_before_target_intersection",
    ]


class ApertureFirstIntersectionSampleSI(StrictModel):
    """The first intersection of one source sample with the requested aperture."""

    source_sample_id: _SourceSampleId
    component_name: str = Field(min_length=1)
    outcome: Literal["transmitted", "blocked"]
    time_s: _StrictFiniteFloat
    local_x_m: _StrictFiniteFloat
    local_y_m: _StrictFiniteFloat


class ApertureAcceptanceMapSamplingUncertainty(StrictModel):
    """Two-scope paired bootstrap sensitivity, not numerical/model uncertainty."""

    method: Literal[
        "paired_source_sample_bootstrap_fixed_total_represented_weight"
    ] = "paired_source_sample_bootstrap_fixed_total_represented_weight"
    resamples: StrictInt = Field(ge=20)
    seed: StrictInt = Field(ge=0, le=2**64 - 1)
    rng: Literal["numpy_pcg64dxsm"] = "numpy_pcg64dxsm"
    confidence_level: _StrictConfidenceLevel
    source_scope: Literal[
        "complete_source_cohort_throughput_sensitivity"
    ] = "complete_source_cohort_throughput_sensitivity"
    intercepted_scope: Literal[
        "in_gate_first_target_intersection_conditional_sensitivity"
    ] = "in_gate_first_target_intersection_conditional_sensitivity"
    source_scope_standard_error_in_gate_intercepted_weight_fraction: (
        _StrictFiniteFloat
    ) = Field(ge=0.0)
    source_scope_confidence_interval_in_gate_intercepted_weight_fraction: tuple[
        _StrictFraction, _StrictFraction
    ]
    source_scope_standard_error_transmitted_source_throughput_weight_fraction: (
        _StrictFiniteFloat
    ) = Field(ge=0.0)
    source_scope_confidence_interval_transmitted_source_throughput_weight_fraction: tuple[
        _StrictFraction, _StrictFraction
    ]
    source_scope_standard_error_source_normalized_signed_incident_charge_fluence_c_m2: list[
        list[_StrictFiniteFloat]
    ]
    source_scope_confidence_interval_lower_source_normalized_signed_incident_charge_fluence_c_m2: list[
        list[_StrictFiniteFloat]
    ]
    source_scope_confidence_interval_upper_source_normalized_signed_incident_charge_fluence_c_m2: list[
        list[_StrictFiniteFloat]
    ]
    source_scope_standard_error_source_normalized_signed_transmitted_charge_fluence_c_m2: list[
        list[_StrictFiniteFloat]
    ]
    source_scope_confidence_interval_lower_source_normalized_signed_transmitted_charge_fluence_c_m2: list[
        list[_StrictFiniteFloat]
    ]
    source_scope_confidence_interval_upper_source_normalized_signed_transmitted_charge_fluence_c_m2: list[
        list[_StrictFiniteFloat]
    ]
    source_scope_standard_error_source_normalized_signed_blocked_charge_fluence_c_m2: list[
        list[_StrictFiniteFloat]
    ]
    source_scope_confidence_interval_lower_source_normalized_signed_blocked_charge_fluence_c_m2: list[
        list[_StrictFiniteFloat]
    ]
    source_scope_confidence_interval_upper_source_normalized_signed_blocked_charge_fluence_c_m2: list[
        list[_StrictFiniteFloat]
    ]
    intercepted_scope_standard_error_conditional_transmitted_weight_fraction: (
        _StrictFiniteFloat | None
    ) = Field(default=None, ge=0.0)
    intercepted_scope_confidence_interval_conditional_transmitted_weight_fraction: (
        tuple[_StrictFraction, _StrictFraction] | None
    ) = None

    @model_validator(mode="after")
    def confidence_intervals_are_ordered_and_paired(
        self,
    ) -> "ApertureAcceptanceMapSamplingUncertainty":
        pairs = (
            (
                self.source_scope_standard_error_in_gate_intercepted_weight_fraction,
                self.source_scope_confidence_interval_in_gate_intercepted_weight_fraction,
                "source intercepted",
            ),
            (
                self.source_scope_standard_error_transmitted_source_throughput_weight_fraction,
                self.source_scope_confidence_interval_transmitted_source_throughput_weight_fraction,
                "source transmitted throughput",
            ),
            (
                self.intercepted_scope_standard_error_conditional_transmitted_weight_fraction,
                self.intercepted_scope_confidence_interval_conditional_transmitted_weight_fraction,
                "intercepted conditional transmission",
            ),
        )
        for standard_error, bounds, label in pairs:
            if (standard_error is None) != (bounds is None):
                raise ValueError(f"{label} bootstrap error and interval must be jointly nullable")
            if bounds is not None and bounds[0] > bounds[1]:
                raise ValueError(f"{label} bootstrap confidence bounds must be ordered")
        return self

    def validate_grid_shape(self, expected_shape: tuple[int, int]) -> None:
        for outcome in ("incident", "transmitted", "blocked"):
            standard_error = np.asarray(
                getattr(
                    self,
                    "source_scope_standard_error_source_normalized_signed_"
                    f"{outcome}_charge_fluence_c_m2",
                ),
                dtype=np.float64,
            )
            lower = np.asarray(
                getattr(
                    self,
                    "source_scope_confidence_interval_lower_source_normalized_signed_"
                    f"{outcome}_charge_fluence_c_m2",
                ),
                dtype=np.float64,
            )
            upper = np.asarray(
                getattr(
                    self,
                    "source_scope_confidence_interval_upper_source_normalized_signed_"
                    f"{outcome}_charge_fluence_c_m2",
                ),
                dtype=np.float64,
            )
            if any(
                array.shape != expected_shape or not np.all(np.isfinite(array))
                for array in (standard_error, lower, upper)
            ):
                raise ValueError(
                    f"{outcome} bootstrap fluence arrays must match the acceptance grid"
                )
            if np.any(standard_error < 0.0):
                raise ValueError("bootstrap fluence standard errors cannot be negative")
            if np.any(lower > upper):
                raise ValueError("bootstrap fluence confidence bounds must be ordered")


class ApertureAcceptanceMapResult(StrictModel):
    """Strict acceptance product with auditable cohort and map identities."""

    schema_version: Literal["1.0"] = "1.0"
    request_name: str = Field(min_length=1)
    target_component: str = Field(min_length=1)
    selector: Literal["first_target_intersection"] = "first_target_intersection"
    coordinate_frame: Literal["target_component_local_xy"] = (
        "target_component_local_xy"
    )
    array_axis_order: Literal["local_y_local_x"] = "local_y_local_x"
    estimator: Literal["first_target_intersection_rectangular_cell"] = (
        "first_target_intersection_rectangular_cell"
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

    computational_incident_count: list[list[StrictInt]]
    computational_transmitted_count: list[list[StrictInt]]
    computational_blocked_count: list[list[StrictInt]]
    physical_particle_equivalent_incident_weight: list[list[_StrictFiniteFloat]]
    physical_particle_equivalent_transmitted_weight: list[list[_StrictFiniteFloat]]
    physical_particle_equivalent_blocked_weight: list[list[_StrictFiniteFloat]]
    signed_incident_charge_c: list[list[_StrictFiniteFloat]]
    signed_transmitted_charge_c: list[list[_StrictFiniteFloat]]
    signed_blocked_charge_c: list[list[_StrictFiniteFloat]]
    signed_incident_charge_fluence_c_m2: list[list[_StrictFiniteFloat]]
    signed_transmitted_charge_fluence_c_m2: list[list[_StrictFiniteFloat]]
    signed_blocked_charge_fluence_c_m2: list[list[_StrictFiniteFloat]]
    conditional_transmitted_weight_fraction: list[list[_NullableFraction]]
    conditional_blocked_weight_fraction: list[list[_NullableFraction]]

    source_particle_count: StrictInt = Field(ge=1)
    source_sample_ids: list[_SourceSampleId]
    transmitted_in_gate_source_sample_ids: list[_SourceSampleId]
    blocked_in_gate_source_sample_ids: list[_SourceSampleId]
    transmitted_outside_gate_source_sample_ids: list[_SourceSampleId]
    blocked_outside_gate_source_sample_ids: list[_SourceSampleId]
    terminal_loss_before_target_intersection_source_sample_ids: list[_SourceSampleId]
    no_target_intersection_before_run_termination_source_sample_ids: list[
        _SourceSampleId
    ]
    transmitted_in_gate_mapped_source_sample_ids: list[_SourceSampleId]
    transmitted_in_gate_spatial_overflow_source_sample_ids: list[_SourceSampleId]
    blocked_in_gate_mapped_source_sample_ids: list[_SourceSampleId]
    blocked_in_gate_spatial_overflow_source_sample_ids: list[_SourceSampleId]

    source_weight_sum: _StrictFiniteFloat = Field(gt=0.0)
    source_signed_charge_sum_c: _StrictFiniteFloat
    transmitted_in_gate_weight_sum: _StrictFiniteFloat = Field(ge=0.0)
    blocked_in_gate_weight_sum: _StrictFiniteFloat = Field(ge=0.0)
    transmitted_outside_gate_weight_sum: _StrictFiniteFloat = Field(ge=0.0)
    blocked_outside_gate_weight_sum: _StrictFiniteFloat = Field(ge=0.0)
    terminal_loss_before_target_intersection_weight_sum: _StrictFiniteFloat = Field(
        ge=0.0
    )
    no_target_intersection_before_run_termination_weight_sum: _StrictFiniteFloat = (
        Field(ge=0.0)
    )
    transmitted_in_gate_mapped_weight_sum: _StrictFiniteFloat = Field(ge=0.0)
    transmitted_in_gate_spatial_overflow_weight_sum: _StrictFiniteFloat = Field(
        ge=0.0
    )
    blocked_in_gate_mapped_weight_sum: _StrictFiniteFloat = Field(ge=0.0)
    blocked_in_gate_spatial_overflow_weight_sum: _StrictFiniteFloat = Field(ge=0.0)
    transmitted_in_gate_signed_charge_sum_c: _StrictFiniteFloat
    blocked_in_gate_signed_charge_sum_c: _StrictFiniteFloat
    transmitted_outside_gate_signed_charge_sum_c: _StrictFiniteFloat
    blocked_outside_gate_signed_charge_sum_c: _StrictFiniteFloat
    terminal_loss_before_target_intersection_signed_charge_sum_c: _StrictFiniteFloat
    no_target_intersection_before_run_termination_signed_charge_sum_c: (
        _StrictFiniteFloat
    )
    transmitted_in_gate_mapped_signed_charge_sum_c: _StrictFiniteFloat
    transmitted_in_gate_spatial_overflow_signed_charge_sum_c: _StrictFiniteFloat
    blocked_in_gate_mapped_signed_charge_sum_c: _StrictFiniteFloat
    blocked_in_gate_spatial_overflow_signed_charge_sum_c: _StrictFiniteFloat

    transmitted_in_gate_weight_fraction: _StrictFraction
    blocked_in_gate_weight_fraction: _StrictFraction
    transmitted_outside_gate_weight_fraction: _StrictFraction
    blocked_outside_gate_weight_fraction: _StrictFraction
    terminal_loss_before_target_intersection_weight_fraction: _StrictFraction
    no_target_intersection_before_run_termination_weight_fraction: _StrictFraction
    global_source_intercepted_in_gate_weight_fraction: _StrictFraction
    global_source_throughput_transmitted_in_gate_weight_fraction: _StrictFraction
    global_source_blocked_in_gate_weight_fraction: _StrictFraction
    global_conditional_transmitted_weight_fraction: _NullableFraction
    global_conditional_blocked_weight_fraction: _NullableFraction
    integrated_mapped_signed_incident_charge_c: _StrictFiniteFloat
    integrated_mapped_signed_transmitted_charge_c: _StrictFiniteFloat
    integrated_mapped_signed_blocked_charge_c: _StrictFiniteFloat
    sampling_uncertainty: ApertureAcceptanceMapSamplingUncertainty | None = None
    limitations: tuple[
        Literal["explicit_first_target_intersection_events_required"],
        Literal["missing_intersection_is_never_used_to_infer_particle_history"],
        Literal["spatial_overflow_excluded_from_map_but_included_in_global_acceptance"],
        Literal["finite_rectangular_bins_no_smoothing_or_particle_shape"],
        Literal["coordinate_time_gate_not_arrival_time_distribution_model"],
        Literal["first_target_intersection_only"],
        Literal["target_transmission_is_not_downstream_survival"],
        Literal[
            "endpoint_sign_detection_may_miss_grazing_or_same_step_exit_reentry"
        ],
        Literal[
            "zero_thickness_hard_mask_without_diffraction_scattering_charging_or_finite_wall_transport"
        ],
        Literal["bootstrap_excludes_event_location_and_physical_model_error"],
        Literal[
            "conditional_finite_cohort_post_processing_not_solver_or_pic_deposition"
        ],
        Literal["no_inference_beyond_configured_tracking_interval"],
        Literal["terminal_loss_before_target_intersection_is_not_target_rejection"],
        Literal[
            "no_target_intersection_before_run_termination_is_not_transmission_survival_or_eventual_intersection_evidence"
        ],
    ] = (
        "explicit_first_target_intersection_events_required",
        "missing_intersection_is_never_used_to_infer_particle_history",
        "spatial_overflow_excluded_from_map_but_included_in_global_acceptance",
        "finite_rectangular_bins_no_smoothing_or_particle_shape",
        "coordinate_time_gate_not_arrival_time_distribution_model",
        "first_target_intersection_only",
        "target_transmission_is_not_downstream_survival",
        "endpoint_sign_detection_may_miss_grazing_or_same_step_exit_reentry",
        "zero_thickness_hard_mask_without_diffraction_scattering_charging_or_finite_wall_transport",
        "bootstrap_excludes_event_location_and_physical_model_error",
        "conditional_finite_cohort_post_processing_not_solver_or_pic_deposition",
        "no_inference_beyond_configured_tracking_interval",
        "terminal_loss_before_target_intersection_is_not_target_rejection",
        "no_target_intersection_before_run_termination_is_not_transmission_survival_or_eventual_intersection_evidence",
    )

    @model_validator(mode="after")
    def map_cohorts_and_normalizations_are_consistent(
        self,
    ) -> "ApertureAcceptanceMapResult":
        bins_x, bins_y = self.grid_shape_xy
        if bins_x <= 0 or bins_y <= 0:
            raise ValueError("acceptance-map grid dimensions must be positive")
        shape = (bins_y, bins_x)
        half_extent = np.asarray(self.half_extent_m, dtype=np.float64)
        if half_extent.shape != (2,) or np.any(half_extent <= 0.0):
            raise ValueError("acceptance-map half extents must be finite and positive")
        gate_start_s, gate_end_s = self.time_gate_half_open_s
        if gate_end_s <= gate_start_s:
            raise ValueError("acceptance-map time gate must have positive duration")
        x_edges = np.asarray(self.x_bin_edges_m, dtype=np.float64)
        y_edges = np.asarray(self.y_bin_edges_m, dtype=np.float64)
        expected_x = np.linspace(-half_extent[0], half_extent[0], bins_x + 1)
        expected_y = np.linspace(-half_extent[1], half_extent[1], bins_y + 1)
        if not np.array_equal(x_edges, expected_x) or not np.array_equal(
            y_edges, expected_y
        ):
            raise ValueError("acceptance-map bin edges must uniformly cover full extents")
        expected_area = (2.0 * half_extent[0] / bins_x) * (
            2.0 * half_extent[1] / bins_y
        )
        if self.cell_area_m2 != expected_area:
            raise ValueError("acceptance-map cell area is inconsistent with bin edges")

        arrays: dict[str, np.ndarray] = {}
        array_fields = (
            "computational_incident_count",
            "computational_transmitted_count",
            "computational_blocked_count",
            "physical_particle_equivalent_incident_weight",
            "physical_particle_equivalent_transmitted_weight",
            "physical_particle_equivalent_blocked_weight",
            "signed_incident_charge_c",
            "signed_transmitted_charge_c",
            "signed_blocked_charge_c",
            "signed_incident_charge_fluence_c_m2",
            "signed_transmitted_charge_fluence_c_m2",
            "signed_blocked_charge_fluence_c_m2",
        )
        for name in array_fields:
            array = np.asarray(getattr(self, name))
            if array.shape != shape or not np.all(np.isfinite(array)):
                raise ValueError(f"{name} must contain one finite value per map cell")
            arrays[name] = array
        for outcome in ("incident", "transmitted", "blocked"):
            counts = arrays[f"computational_{outcome}_count"]
            weights = arrays[
                f"physical_particle_equivalent_{outcome}_weight"
            ].astype(np.float64)
            if np.any(counts < 0) or np.any(weights < 0.0):
                raise ValueError("acceptance-map cell counts and weights cannot be negative")
            if np.any((counts == 0) != (weights == 0.0)):
                raise ValueError("zero counts and weights must identify the same cells")
            charge = arrays[f"signed_{outcome}_charge_c"].astype(np.float64)
            fluence = arrays[f"signed_{outcome}_charge_fluence_c_m2"].astype(
                np.float64
            )
            if not np.array_equal(fluence, charge / self.cell_area_m2):
                raise ValueError(f"signed {outcome} fluence must equal charge per cell area")
        for quantity in ("count",):
            if not np.array_equal(
                arrays[f"computational_incident_{quantity}"],
                arrays[f"computational_transmitted_{quantity}"]
                + arrays[f"computational_blocked_{quantity}"],
            ):
                raise ValueError("incident counts must equal transmitted plus blocked")
        for stem in ("physical_particle_equivalent", "signed"):
            suffix = "weight" if stem == "physical_particle_equivalent" else "charge_c"
            incident = arrays[f"{stem}_incident_{suffix}"].astype(np.float64)
            split = arrays[f"{stem}_transmitted_{suffix}"].astype(
                np.float64
            ) + arrays[f"{stem}_blocked_{suffix}"].astype(np.float64)
            if not np.allclose(
                incident,
                split,
                rtol=_NORMALIZATION_RELATIVE_TOLERANCE,
                atol=_NORMALIZATION_ABSOLUTE_TOLERANCE,
            ):
                raise ValueError(f"incident {suffix} must equal transmitted plus blocked")

        incident_weight = arrays[
            "physical_particle_equivalent_incident_weight"
        ].astype(np.float64)
        transmitted_weight = arrays[
            "physical_particle_equivalent_transmitted_weight"
        ].astype(np.float64)
        blocked_weight = arrays[
            "physical_particle_equivalent_blocked_weight"
        ].astype(np.float64)
        for name, numerator in (
            ("conditional_transmitted_weight_fraction", transmitted_weight),
            ("conditional_blocked_weight_fraction", blocked_weight),
        ):
            values = getattr(self, name)
            if len(values) != shape[0] or any(len(row) != shape[1] for row in values):
                raise ValueError(f"{name} must contain one value per map cell")
            for y_index in range(shape[0]):
                for x_index in range(shape[1]):
                    value = values[y_index][x_index]
                    denominator = incident_weight[y_index, x_index]
                    if denominator == 0.0:
                        if value is not None:
                            raise ValueError("empty-cell conditional fractions must be null")
                    elif value is None or not _values_match(
                        value, numerator[y_index, x_index] / denominator
                    ):
                        raise ValueError("nonempty-cell conditional fractions are inconsistent")

        top_cohorts = {
            "transmitted_in_gate": self.transmitted_in_gate_source_sample_ids,
            "blocked_in_gate": self.blocked_in_gate_source_sample_ids,
            "transmitted_outside_gate": self.transmitted_outside_gate_source_sample_ids,
            "blocked_outside_gate": self.blocked_outside_gate_source_sample_ids,
            "terminal_loss_before_target_intersection": (
                self.terminal_loss_before_target_intersection_source_sample_ids
            ),
            "no_target_intersection_before_run_termination": (
                self.no_target_intersection_before_run_termination_source_sample_ids
            ),
        }
        all_id_fields = {"source": self.source_sample_ids, **top_cohorts}
        split_cohorts = {
            "transmitted_in_gate_mapped": (
                self.transmitted_in_gate_mapped_source_sample_ids
            ),
            "transmitted_in_gate_spatial_overflow": (
                self.transmitted_in_gate_spatial_overflow_source_sample_ids
            ),
            "blocked_in_gate_mapped": self.blocked_in_gate_mapped_source_sample_ids,
            "blocked_in_gate_spatial_overflow": (
                self.blocked_in_gate_spatial_overflow_source_sample_ids
            ),
        }
        all_id_fields.update(split_cohorts)
        for name, identifiers in all_id_fields.items():
            if identifiers != sorted(identifiers) or len(identifiers) != len(
                set(identifiers)
            ):
                raise ValueError(f"{name} source sample IDs must be sorted and unique")
        top_sets = [set(values) for values in top_cohorts.values()]
        if any(
            top_sets[left] & top_sets[right]
            for left in range(len(top_sets))
            for right in range(left + 1, len(top_sets))
        ):
            raise ValueError("six acceptance source cohorts must be disjoint")
        if set(self.source_sample_ids) != set().union(*top_sets):
            raise ValueError("six acceptance source cohorts must partition source IDs")
        if self.source_particle_count != len(self.source_sample_ids):
            raise ValueError("source_particle_count must match source IDs")
        for outcome in ("transmitted", "blocked"):
            top = set(getattr(self, f"{outcome}_in_gate_source_sample_ids"))
            mapped = set(
                getattr(self, f"{outcome}_in_gate_mapped_source_sample_ids")
            )
            overflow = set(
                getattr(
                    self,
                    f"{outcome}_in_gate_spatial_overflow_source_sample_ids",
                )
            )
            if mapped & overflow or top != mapped | overflow:
                raise ValueError(
                    f"{outcome} in-gate mapped and overflow cohorts must partition outcome"
                )
        if int(np.sum(arrays["computational_transmitted_count"])) != len(
            self.transmitted_in_gate_mapped_source_sample_ids
        ) or int(np.sum(arrays["computational_blocked_count"])) != len(
            self.blocked_in_gate_mapped_source_sample_ids
        ):
            raise ValueError("mapped cell counts must match mapped source cohorts")

        top_weight_fields = (
            "transmitted_in_gate",
            "blocked_in_gate",
            "transmitted_outside_gate",
            "blocked_outside_gate",
            "terminal_loss_before_target_intersection",
            "no_target_intersection_before_run_termination",
        )
        if not _values_match(
            self.source_weight_sum,
            sum(getattr(self, f"{name}_weight_sum") for name in top_weight_fields),
        ):
            raise ValueError("six acceptance cohort weights must partition source weight")
        for outcome in ("transmitted", "blocked"):
            if not _values_match(
                getattr(self, f"{outcome}_in_gate_weight_sum"),
                getattr(self, f"{outcome}_in_gate_mapped_weight_sum")
                + getattr(self, f"{outcome}_in_gate_spatial_overflow_weight_sum"),
            ):
                raise ValueError(f"{outcome} mapped and overflow weights must partition outcome")
            if not _values_match(
                float(
                    np.sum(
                        arrays[
                            f"physical_particle_equivalent_{outcome}_weight"
                        ]
                    )
                ),
                getattr(self, f"{outcome}_in_gate_mapped_weight_sum"),
            ):
                raise ValueError(f"{outcome} mapped cell weight is inconsistent")
            if not _values_match(
                getattr(self, f"{outcome}_in_gate_signed_charge_sum_c"),
                getattr(self, f"{outcome}_in_gate_mapped_signed_charge_sum_c")
                + getattr(
                    self,
                    f"{outcome}_in_gate_spatial_overflow_signed_charge_sum_c",
                ),
            ):
                raise ValueError(
                    f"{outcome} mapped and overflow signed charge must partition outcome"
                )
            if not _values_match(
                float(np.sum(arrays[f"signed_{outcome}_charge_c"])),
                getattr(self, f"{outcome}_in_gate_mapped_signed_charge_sum_c"),
            ):
                raise ValueError(f"{outcome} mapped cell signed charge is inconsistent")
        if not _values_match(
            float(np.sum(incident_weight)),
            self.transmitted_in_gate_mapped_weight_sum
            + self.blocked_in_gate_mapped_weight_sum,
        ):
            raise ValueError("incident mapped cell weight is inconsistent")
        for name in top_weight_fields:
            expected = getattr(self, f"{name}_weight_sum") / self.source_weight_sum
            if not _values_match(getattr(self, f"{name}_weight_fraction"), expected):
                raise ValueError(f"{name} weight fraction is inconsistent")
        if not _values_match(
            self.source_signed_charge_sum_c,
            sum(
                getattr(self, f"{name}_signed_charge_sum_c")
                for name in top_weight_fields
            ),
        ):
            raise ValueError("six acceptance cohort signed charges must partition source charge")
        in_gate_weight = (
            self.transmitted_in_gate_weight_sum + self.blocked_in_gate_weight_sum
        )
        throughput_fields = (
            (
                "global_source_intercepted_in_gate_weight_fraction",
                in_gate_weight,
            ),
            (
                "global_source_throughput_transmitted_in_gate_weight_fraction",
                self.transmitted_in_gate_weight_sum,
            ),
            (
                "global_source_blocked_in_gate_weight_fraction",
                self.blocked_in_gate_weight_sum,
            ),
        )
        for name, numerator in throughput_fields:
            if not _values_match(getattr(self, name), numerator / self.source_weight_sum):
                raise ValueError(f"{name} is inconsistent")
        if not _values_match(
            self.global_source_intercepted_in_gate_weight_fraction,
            self.global_source_throughput_transmitted_in_gate_weight_fraction
            + self.global_source_blocked_in_gate_weight_fraction,
        ):
            raise ValueError("global source-throughput fractions must close")
        conditional_values = (
            self.global_conditional_transmitted_weight_fraction,
            self.global_conditional_blocked_weight_fraction,
        )
        if in_gate_weight == 0.0:
            if conditional_values != (None, None):
                raise ValueError("empty in-gate cohort requires null global conditionals")
        else:
            expected_conditionals = (
                self.transmitted_in_gate_weight_sum / in_gate_weight,
                self.blocked_in_gate_weight_sum / in_gate_weight,
            )
            if any(
                actual is None or not _values_match(actual, expected)
                for actual, expected in zip(
                    conditional_values, expected_conditionals, strict=True
                )
            ) or not _values_match(sum(conditional_values), 1.0):
                raise ValueError("global conditional acceptance fractions must close")

        for outcome in ("incident", "transmitted", "blocked"):
            if not _values_match(
                getattr(self, f"integrated_mapped_signed_{outcome}_charge_c"),
                float(np.sum(arrays[f"signed_{outcome}_charge_c"])),
            ):
                raise ValueError(f"integrated mapped signed {outcome} charge is inconsistent")
        if not _values_match(
            self.integrated_mapped_signed_incident_charge_c,
            self.integrated_mapped_signed_transmitted_charge_c
            + self.integrated_mapped_signed_blocked_charge_c,
        ):
            raise ValueError("integrated mapped incident charge must close by outcome")
        if self.sampling_uncertainty is not None:
            self.sampling_uncertainty.validate_grid_shape(shape)
            intercepted_null = (
                self.sampling_uncertainty.intercepted_scope_standard_error_conditional_transmitted_weight_fraction
                is None
            )
            if intercepted_null != (in_gate_weight == 0.0):
                raise ValueError("intercepted bootstrap scope nullability is inconsistent")
        return self


def _validated_sources(
    values: Sequence[ApertureAcceptanceSourceSampleSI | dict],
) -> list[ApertureAcceptanceSourceSampleSI]:
    sources = [
        value
        if isinstance(value, ApertureAcceptanceSourceSampleSI)
        else ApertureAcceptanceSourceSampleSI.model_validate(value)
        for value in values
    ]
    if not sources:
        raise ValueError("acceptance map requires at least one source sample")
    identifiers = [sample.source_sample_id for sample in sources]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("acceptance-map source sample IDs must be unique")
    return sorted(sources, key=lambda sample: sample.source_sample_id)


def _validated_intersections(
    values: Sequence[ApertureFirstIntersectionSampleSI | dict],
    *,
    source_by_id: dict[int, ApertureAcceptanceSourceSampleSI],
    target_component: str,
) -> list[ApertureFirstIntersectionSampleSI]:
    intersections = [
        value
        if isinstance(value, ApertureFirstIntersectionSampleSI)
        else ApertureFirstIntersectionSampleSI.model_validate(value)
        for value in values
    ]
    identifiers = [sample.source_sample_id for sample in intersections]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("at most one first target intersection is allowed per source sample")
    unknown = set(identifiers) - set(source_by_id)
    if unknown:
        raise ValueError("first target intersections reference unknown source IDs")
    mismatched = [
        sample.source_sample_id
        for sample in intersections
        if sample.component_name != target_component
    ]
    if mismatched:
        raise ValueError("first target intersections must name the requested component")
    intersection_ids = set(identifiers)
    recorded_ids = {
        identifier
        for identifier, source in source_by_id.items()
        if source.termination_reason == "target_intersection_recorded"
    }
    if intersection_ids != recorded_ids:
        raise ValueError(
            "exactly one first target intersection is required iff source termination_reason "
            "is target_intersection_recorded"
        )
    return sorted(intersections, key=lambda sample: sample.source_sample_id)


def _cell_index_or_none(value: float, edges: np.ndarray) -> int | None:
    if value < edges[0] or value > edges[-1]:
        return None
    return min(int(np.searchsorted(edges, value, side="right") - 1), len(edges) - 2)


def _validated_bootstrap_seed(
    request: ApertureAcceptanceMapRequest,
    default_bootstrap_seed: int | None,
) -> int | None:
    if request.bootstrap_resamples == 0:
        return None
    seed = request.bootstrap_seed
    if seed is None:
        seed = default_bootstrap_seed
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(
            "bootstrap requires an explicit integer request seed or default_bootstrap_seed"
        )
    if not 0 <= seed <= 2**64 - 1:
        raise ValueError("default_bootstrap_seed must be in [0, 2**64 - 1]")
    return seed


def _normalized_selected_weights(weights: np.ndarray, indices: np.ndarray) -> np.ndarray:
    selected = weights[indices]
    scale = float(np.max(selected))
    normalized = selected / scale
    denominator = float(np.sum(normalized))
    if not math.isfinite(denominator) or denominator <= 0.0:
        raise ValueError("bootstrap selected represented weights cannot be normalized")
    return normalized / denominator


def _bootstrap_summary(
    values: np.ndarray,
    confidence_level: float,
) -> tuple[float, tuple[float, float]]:
    alpha = (1.0 - confidence_level) / 2.0
    standard_error = float(np.std(values, ddof=1))
    lower, upper = np.quantile(values, [alpha, 1.0 - alpha])
    return (
        standard_error,
        (
            min(1.0, max(0.0, float(lower))),
            min(1.0, max(0.0, float(upper))),
        ),
    )


def _bootstrap_grid_summary(
    values: np.ndarray,
    confidence_level: float,
    shape: tuple[int, int],
) -> tuple[list[list[float]], list[list[float]], list[list[float]]]:
    alpha = (1.0 - confidence_level) / 2.0
    standard_error = np.std(values, axis=0, ddof=1)
    lower, upper = np.quantile(values, [alpha, 1.0 - alpha], axis=0)
    if not all(
        np.all(np.isfinite(array)) for array in (standard_error, lower, upper)
    ):
        raise ValueError("bootstrap source-normalized fluence must remain finite")
    return (
        standard_error.reshape(shape).tolist(),
        lower.reshape(shape).tolist(),
        upper.reshape(shape).tolist(),
    )


def _bootstrap_uncertainty(
    *,
    request: ApertureAcceptanceMapRequest,
    sources: list[ApertureAcceptanceSourceSampleSI],
    intersections: list[ApertureFirstIntersectionSampleSI],
    in_gate_ids: set[int],
    source_cell_indices: np.ndarray,
    source_outcome_codes: np.ndarray,
    cell_count: int,
    cell_area_m2: float,
    default_bootstrap_seed: int | None,
) -> ApertureAcceptanceMapSamplingUncertainty | None:
    seed = _validated_bootstrap_seed(request, default_bootstrap_seed)
    if seed is None:
        return None
    resamples = request.bootstrap_resamples
    confidence = request.bootstrap_confidence_level
    rng = np.random.Generator(np.random.PCG64DXSM(seed))
    weights = np.asarray([sample.weight for sample in sources], dtype=np.float64)
    charges = np.asarray([sample.charge_c for sample in sources], dtype=np.float64)
    outcome_by_id = {sample.source_sample_id: sample.outcome for sample in intersections}
    intercepted = np.asarray(
        [sample.source_sample_id in in_gate_ids for sample in sources], dtype=np.float64
    )
    transmitted = np.asarray(
        [
            sample.source_sample_id in in_gate_ids
            and outcome_by_id.get(sample.source_sample_id) == "transmitted"
            for sample in sources
        ],
        dtype=np.float64,
    )
    source_intercepted = np.empty(resamples, dtype=np.float64)
    source_transmitted = np.empty(resamples, dtype=np.float64)
    source_normalized_fluence = {
        outcome: np.zeros((resamples, cell_count), dtype=np.float64)
        for outcome in ("incident", "transmitted", "blocked")
    }
    for replicate in range(resamples):
        indices = rng.integers(0, len(sources), size=len(sources))
        normalized = _normalized_selected_weights(weights, indices)
        source_intercepted[replicate] = float(np.dot(normalized, intercepted[indices]))
        source_transmitted[replicate] = float(np.dot(normalized, transmitted[indices]))
        selected_cells = source_cell_indices[indices]
        selected_codes = source_outcome_codes[indices]
        normalized_charges = normalized * charges[indices] / cell_area_m2
        for outcome, code in (("incident", None), ("transmitted", 1), ("blocked", 2)):
            mask = selected_cells >= 0
            if code is not None:
                mask &= selected_codes == code
            if np.any(mask):
                source_normalized_fluence[outcome][replicate] = np.bincount(
                    selected_cells[mask],
                    weights=normalized_charges[mask],
                    minlength=cell_count,
                )
    source_intercepted_summary = _bootstrap_summary(source_intercepted, confidence)
    source_transmitted_summary = _bootstrap_summary(source_transmitted, confidence)
    shape = (request.cells_y, request.cells_x)
    fluence_summaries = {
        outcome: _bootstrap_grid_summary(values, confidence, shape)
        for outcome, values in source_normalized_fluence.items()
    }

    intercepted_sources = [
        source for source in sources if source.source_sample_id in in_gate_ids
    ]
    if intercepted_sources:
        intercepted_weights = np.asarray(
            [sample.weight for sample in intercepted_sources], dtype=np.float64
        )
        intercepted_transmitted = np.asarray(
            [
                outcome_by_id[sample.source_sample_id] == "transmitted"
                for sample in intercepted_sources
            ],
            dtype=np.float64,
        )
        conditional_transmitted = np.empty(resamples, dtype=np.float64)
        for replicate in range(resamples):
            indices = rng.integers(
                0, len(intercepted_sources), size=len(intercepted_sources)
            )
            normalized = _normalized_selected_weights(intercepted_weights, indices)
            conditional_transmitted[replicate] = float(
                np.dot(normalized, intercepted_transmitted[indices])
            )
        conditional_transmitted_summary = _bootstrap_summary(
            conditional_transmitted, confidence
        )
    else:
        conditional_transmitted_summary = (None, None)
    output: dict[str, object] = {
        "resamples": resamples,
        "seed": seed,
        "confidence_level": confidence,
        "source_scope_standard_error_in_gate_intercepted_weight_fraction": (
            source_intercepted_summary[0]
        ),
        "source_scope_confidence_interval_in_gate_intercepted_weight_fraction": (
            source_intercepted_summary[1]
        ),
        "source_scope_standard_error_transmitted_source_throughput_weight_fraction": (
            source_transmitted_summary[0]
        ),
        "source_scope_confidence_interval_transmitted_source_throughput_weight_fraction": (
            source_transmitted_summary[1]
        ),
        "intercepted_scope_standard_error_conditional_transmitted_weight_fraction": (
            conditional_transmitted_summary[0]
        ),
        "intercepted_scope_confidence_interval_conditional_transmitted_weight_fraction": (
            conditional_transmitted_summary[1]
        ),
    }
    for outcome, (standard_error, lower, upper) in fluence_summaries.items():
        output[
            "source_scope_standard_error_source_normalized_signed_"
            f"{outcome}_charge_fluence_c_m2"
        ] = standard_error
        output[
            "source_scope_confidence_interval_lower_source_normalized_signed_"
            f"{outcome}_charge_fluence_c_m2"
        ] = lower
        output[
            "source_scope_confidence_interval_upper_source_normalized_signed_"
            f"{outcome}_charge_fluence_c_m2"
        ] = upper
    return ApertureAcceptanceMapSamplingUncertainty.model_validate(output)


def compute_aperture_acceptance_map_si(
    request: ApertureAcceptanceMapRequest | dict,
    *,
    source_samples: Sequence[ApertureAcceptanceSourceSampleSI | dict],
    first_intersections: Sequence[ApertureFirstIntersectionSampleSI | dict],
    default_bootstrap_seed: int | None = None,
) -> ApertureAcceptanceMapResult:
    """Compute a finite first-intersection acceptance map from explicit SI records."""

    configuration = (
        request
        if isinstance(request, ApertureAcceptanceMapRequest)
        else ApertureAcceptanceMapRequest.model_validate(request)
    )
    sources = _validated_sources(source_samples)
    source_by_id = {sample.source_sample_id: sample for sample in sources}
    weighted_charge_by_id: dict[int, float] = {}
    for sample in sources:
        weighted_charge = sample.charge_c * sample.weight
        if not math.isfinite(weighted_charge):
            raise ValueError("acceptance-map weighted source charge must be finite")
        weighted_charge_by_id[sample.source_sample_id] = weighted_charge
    intersections = _validated_intersections(
        first_intersections,
        source_by_id=source_by_id,
        target_component=configuration.target_component,
    )
    half_x_m, half_y_m = configuration.half_extent_m
    x_edges = np.linspace(-half_x_m, half_x_m, configuration.cells_x + 1)
    y_edges = np.linspace(-half_y_m, half_y_m, configuration.cells_y + 1)
    cell_area_m2 = float(
        (2.0 * half_x_m / configuration.cells_x)
        * (2.0 * half_y_m / configuration.cells_y)
    )
    start_s, end_s = configuration.time_gate_s
    cell_count = configuration.cells_x * configuration.cells_y
    count_arrays = {
        name: np.zeros(cell_count, dtype=np.int64)
        for name in ("incident", "transmitted", "blocked")
    }
    weight_arrays = {
        name: np.zeros(cell_count, dtype=np.float64)
        for name in ("incident", "transmitted", "blocked")
    }
    charge_arrays = {
        name: np.zeros(cell_count, dtype=np.float64)
        for name in ("incident", "transmitted", "blocked")
    }
    cohort_ids: dict[str, list[int]] = {
        name: []
        for name in (
            "transmitted_in_gate",
            "blocked_in_gate",
            "transmitted_outside_gate",
            "blocked_outside_gate",
            "terminal_loss_before_target_intersection",
            "no_target_intersection_before_run_termination",
            "transmitted_in_gate_mapped",
            "transmitted_in_gate_spatial_overflow",
            "blocked_in_gate_mapped",
            "blocked_in_gate_spatial_overflow",
        )
    }
    intersection_by_id = {sample.source_sample_id: sample for sample in intersections}
    in_gate_ids: set[int] = set()
    source_cell_indices = np.full(len(sources), -1, dtype=np.int64)
    source_outcome_codes = np.zeros(len(sources), dtype=np.int8)
    for source_index, source in enumerate(sources):
        identifier = source.source_sample_id
        if source.termination_reason == "terminal_loss_before_target_intersection":
            cohort_ids["terminal_loss_before_target_intersection"].append(identifier)
            continue
        if source.termination_reason == "run_terminated_before_target_intersection":
            cohort_ids["no_target_intersection_before_run_termination"].append(identifier)
            continue
        intersection = intersection_by_id[identifier]
        if not start_s <= intersection.time_s < end_s:
            cohort_ids[f"{intersection.outcome}_outside_gate"].append(identifier)
            continue
        in_gate_ids.add(identifier)
        cohort_ids[f"{intersection.outcome}_in_gate"].append(identifier)
        x_index = _cell_index_or_none(intersection.local_x_m, x_edges)
        y_index = _cell_index_or_none(intersection.local_y_m, y_edges)
        if x_index is None or y_index is None:
            cohort_ids[
                f"{intersection.outcome}_in_gate_spatial_overflow"
            ].append(identifier)
            continue
        cohort_ids[f"{intersection.outcome}_in_gate_mapped"].append(identifier)
        cell_index = y_index * configuration.cells_x + x_index
        source_cell_indices[source_index] = cell_index
        source_outcome_codes[source_index] = (
            1 if intersection.outcome == "transmitted" else 2
        )
        weighted_charge = weighted_charge_by_id[identifier]
        for outcome in ("incident", intersection.outcome):
            count_arrays[outcome][cell_index] += 1
            weight_arrays[outcome][cell_index] += source.weight
            charge_arrays[outcome][cell_index] += weighted_charge

    if any(
        not np.all(np.isfinite(values))
        for values in (*weight_arrays.values(), *charge_arrays.values())
    ):
        raise ValueError("acceptance-map weighted cell accumulation must be finite")
    source_ids = [sample.source_sample_id for sample in sources]
    source_weight_sum = _finite_sum(
        [sample.weight for sample in sources], context="acceptance-map source weight"
    )
    weight_sums = {
        name: _finite_sum(
            [source_by_id[identifier].weight for identifier in identifiers],
            context=f"{name} weight",
        )
        for name, identifiers in cohort_ids.items()
    }
    charge_sums = {
        name: _finite_sum(
            [weighted_charge_by_id[identifier] for identifier in identifiers],
            context=f"{name} signed charge",
        )
        for name, identifiers in cohort_ids.items()
    }
    source_signed_charge_sum_c = _finite_sum(
        [weighted_charge_by_id[identifier] for identifier in source_ids],
        context="acceptance-map source signed charge",
    )
    shape = (configuration.cells_y, configuration.cells_x)
    conditional_arrays: dict[str, list[list[float | None]]] = {}
    for outcome in ("transmitted", "blocked"):
        values: list[list[float | None]] = []
        for y_index in range(configuration.cells_y):
            row: list[float | None] = []
            for x_index in range(configuration.cells_x):
                cell_index = y_index * configuration.cells_x + x_index
                denominator = weight_arrays["incident"][cell_index]
                row.append(
                    None
                    if denominator == 0.0
                    else _unit_fraction(
                        weight_arrays[outcome][cell_index],
                        denominator,
                        context=f"cell conditional {outcome} fraction",
                    )
                )
            values.append(row)
        conditional_arrays[outcome] = values
    in_gate_weight = (
        weight_sums["transmitted_in_gate"] + weight_sums["blocked_in_gate"]
    )
    uncertainty = _bootstrap_uncertainty(
        request=configuration,
        sources=sources,
        intersections=intersections,
        in_gate_ids=in_gate_ids,
        source_cell_indices=source_cell_indices,
        source_outcome_codes=source_outcome_codes,
        cell_count=cell_count,
        cell_area_m2=cell_area_m2,
        default_bootstrap_seed=default_bootstrap_seed,
    )
    output: dict[str, object] = {
        "request_name": configuration.name,
        "target_component": configuration.target_component,
        "selector": configuration.selector,
        "half_extent_m": (half_x_m, half_y_m),
        "time_gate_half_open_s": (start_s, end_s),
        "grid_shape_xy": (configuration.cells_x, configuration.cells_y),
        "x_bin_edges_m": x_edges.tolist(),
        "y_bin_edges_m": y_edges.tolist(),
        "cell_area_m2": cell_area_m2,
        "source_particle_count": len(sources),
        "source_sample_ids": source_ids,
        "source_weight_sum": source_weight_sum,
        "source_signed_charge_sum_c": source_signed_charge_sum_c,
        "global_source_intercepted_in_gate_weight_fraction": _unit_fraction(
            in_gate_weight,
            source_weight_sum,
            context="global in-gate incident source throughput",
        ),
        "global_source_throughput_transmitted_in_gate_weight_fraction": _unit_fraction(
            weight_sums["transmitted_in_gate"],
            source_weight_sum,
            context="global transmitted source throughput",
        ),
        "global_source_blocked_in_gate_weight_fraction": _unit_fraction(
            weight_sums["blocked_in_gate"],
            source_weight_sum,
            context="global blocked source throughput",
        ),
        "global_conditional_transmitted_weight_fraction": (
            None
            if in_gate_weight == 0.0
            else _unit_fraction(
                weight_sums["transmitted_in_gate"],
                in_gate_weight,
                context="global conditional transmitted fraction",
            )
        ),
        "global_conditional_blocked_weight_fraction": (
            None
            if in_gate_weight == 0.0
            else _unit_fraction(
                weight_sums["blocked_in_gate"],
                in_gate_weight,
                context="global conditional blocked fraction",
            )
        ),
        "sampling_uncertainty": uncertainty,
    }
    for outcome in ("incident", "transmitted", "blocked"):
        charge_grid = charge_arrays[outcome].reshape(shape)
        output[f"computational_{outcome}_count"] = count_arrays[outcome].reshape(
            shape
        ).tolist()
        output[f"physical_particle_equivalent_{outcome}_weight"] = weight_arrays[
            outcome
        ].reshape(shape).tolist()
        output[f"signed_{outcome}_charge_c"] = charge_grid.tolist()
        output[f"signed_{outcome}_charge_fluence_c_m2"] = (
            charge_grid / cell_area_m2
        ).tolist()
        output[f"integrated_mapped_signed_{outcome}_charge_c"] = float(
            np.sum(charge_grid)
        )
    output["conditional_transmitted_weight_fraction"] = conditional_arrays[
        "transmitted"
    ]
    output["conditional_blocked_weight_fraction"] = conditional_arrays["blocked"]
    for name, identifiers in cohort_ids.items():
        output[f"{name}_source_sample_ids"] = identifiers
        output[f"{name}_weight_sum"] = weight_sums[name]
        output[f"{name}_signed_charge_sum_c"] = charge_sums[name]
        if name in {
            "transmitted_in_gate",
            "blocked_in_gate",
            "transmitted_outside_gate",
            "blocked_outside_gate",
            "terminal_loss_before_target_intersection",
            "no_target_intersection_before_run_termination",
        }:
            output[f"{name}_weight_fraction"] = _unit_fraction(
                weight_sums[name],
                source_weight_sum,
                context=f"{name} source fraction",
            )
    return ApertureAcceptanceMapResult.model_validate(output)
