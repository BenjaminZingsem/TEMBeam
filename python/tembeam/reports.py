"""Machine-readable execution provenance, validity, and result products."""

from __future__ import annotations

import json
import math
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import (
    Field,
    FiniteFloat,
    StrictFloat,
    StrictInt,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)

from .base import StrictModel
from .components import Aperture, ComponentModel, ObservationPlane, SolidBoundary
from .constants import ELECTRON_CHARGE_C, ELECTRON_MASS_KG, SPEED_OF_LIGHT_M_S
from .diagnostics import BeamMomentsResult
from .geometry import (
    aperture_transmits_local,
    has_oriented_plane_crossing,
    is_executable_geometry_component,
    observation_contains_local,
    solid_contains_local,
)
from .loss_map import (
    COMPONENT_LOSS_MAP_APPROXIMATION,
    ComponentLossMapRequest,
    ComponentLossMapResult,
    ComponentLossSourceSampleSI,
    ComponentTerminalLossSampleSI,
    compute_component_loss_map_si,
)
from .migrations import (
    RESULT_1_0_TO_1_1_MIGRATION,
    SCHEMA_VERSION_1_0,
    SCHEMA_VERSION_1_1,
    SchemaMigrationRecord,
    migrate_result_payload,
)
from .plane_current_density import (
    PLANE_CURRENT_DENSITY_APPROXIMATION,
    PlaneCrossingSampleSI,
    PlaneCurrentDensityRequest,
    PlaneCurrentDensityResult,
    PlaneCurrentSourceSampleSI,
    compute_plane_current_density_si,
)
from .sources import (
    ContinuousBeamRepresentation,
    ContinuousSourceSamplingSummary,
    ExplicitParticleSource,
    FiniteEnsembleRepresentation,
    FiniteSourceSamplingSummary,
    ParticleSource,
    PulsedBunchRepresentation,
    PulsedSourceSamplingSummary,
    SourceSamplingSummary,
    _source_sample_manifest_sha256_si,
    _source_configuration_sha256,
)
from .settings import SolverSettings
from .units import si_value


_PARTICLE_SOURCE_ADAPTER = TypeAdapter(ParticleSource)
_COMPONENT_ADAPTER = TypeAdapter(ComponentModel)
_SOURCE_SAMPLING_SUMMARY_ADAPTER = TypeAdapter(SourceSamplingSummary)
_StrictFiniteFloat = Annotated[
    StrictFloat,
    Field(allow_inf_nan=False),
]
_StrictTrajectoryFloat = StrictFloat


def _sampling_values_match(left: float, right: float) -> bool:
    return math.isclose(
        left,
        right,
        rel_tol=2.0e-13,
        abs_tol=np.finfo(np.float64).tiny,
    )


class RegimeCheck(StrictModel):
    name: str
    passed: bool
    detail: str


class ConservationDiagnostic(StrictModel):
    quantity: str
    initial: float
    final: float
    maximum_relative_drift: float
    unit: str


class CalibrationResponseUncertainty(StrictModel):
    """One applied calibration uncertainty; not a trajectory confidence interval."""

    response_model_reference: str = Field(min_length=1)
    calibration_identifier: str = Field(min_length=1)
    component_name: str = Field(min_length=1)
    field_name: str = Field(min_length=1)
    applied_current_a: FiniteFloat
    applied_current_standard_uncertainty_a: FiniteFloat = Field(gt=0.0)
    applied_strength_t: FiniteFloat
    applied_strength_standard_uncertainty_t: FiniteFloat = Field(gt=0.0)
    empirical_maximum_absolute_holdout_residual_t: FiniteFloat = Field(ge=0.0)
    empirical_maximum_standardized_holdout_residual: FiniteFloat = Field(ge=0.0)
    uncertainty_kind: Literal["standard_uncertainty_one_sigma"] = (
        "standard_uncertainty_one_sigma"
    )
    propagation_method: Literal[
        "piecewise_linear_uncorrelated_training_strength_and_query_current"
    ] = "piecewise_linear_uncorrelated_training_strength_and_query_current"
    trajectory_confidence_interval_propagated: Literal[False] = False


class ValidityReport(StrictModel):
    status: Literal["valid", "warning", "invalid"]
    physical_model_assumptions: list[str] = Field(default_factory=list)
    regime_checks: list[RegimeCheck] = Field(default_factory=list)
    discretization_error: str | None = None
    time_step_convergence: Literal["not_run", "passed", "failed"] = "not_run"
    conservation_diagnostics: list[ConservationDiagnostic] = Field(default_factory=list)
    calibration_response_uncertainties: list[CalibrationResponseUncertainty] = Field(
        default_factory=list
    )
    warnings: list[str] = Field(default_factory=list)
    known_limitations: list[str] = Field(default_factory=list)

    def human_readable(self) -> str:
        lines = [f"Validity: {self.status}"]
        lines.extend(f"Warning: {warning}" for warning in self.warnings)
        lines.extend(f"Limitation: {item}" for item in self.known_limitations)
        return "\n".join(lines)


class BackendSelection(StrictModel):
    requested: str
    selected: Literal["python_reference", "native_cpu", "gpu"]
    precision: Literal["float64", "mixed_float32_fields", "float32"] = "float64"
    reason: str
    native_report: dict[str, Any] | None = None


class SimulationProvenance(StrictModel):
    schema_version: str
    tembeam_version: str
    software_commit: str | None = None
    python_version: str
    dependency_versions: dict[str, str]
    platform: str
    processor: str
    backend: BackendSelection
    precision_contract: dict[str, str] = Field(default_factory=dict)
    random_seed: StrictInt = Field(ge=0, le=2**64 - 1)
    complete_input: dict[str, Any]
    source_sampling: SourceSamplingSummary | None = None
    runtime_descriptors: dict[str, Any] = Field(default_factory=dict)
    units: dict[str, str]
    approximation_flags: list[dict[str, Any]]

    @model_validator(mode="after")
    def typed_source_sampling_matches_runtime_descriptor(
        self,
    ) -> "SimulationProvenance":
        runtime_sampling = self.runtime_descriptors.get("source_sampling")
        if self.source_sampling is None:
            if runtime_sampling is not None:
                raise ValueError(
                    "runtime source_sampling requires the typed provenance contract"
                )
            return self
        try:
            validated_runtime_sampling = (
                _SOURCE_SAMPLING_SUMMARY_ADAPTER.validate_python(runtime_sampling)
            )
        except ValidationError as exc:
            raise ValueError(
                "runtime source_sampling must satisfy the typed provenance contract"
            ) from exc
        expected = self.source_sampling.model_dump(mode="json")
        if validated_runtime_sampling.model_dump(mode="json") != expected:
            raise ValueError(
                "typed source_sampling must exactly match its runtime descriptor copy"
            )
        if self.source_sampling.root_random_seed != self.random_seed:
            raise ValueError(
                "source_sampling root_random_seed must match provenance random_seed"
            )
        complete_input_seed = self.complete_input.get("random_seed")
        if type(complete_input_seed) is not int or complete_input_seed != self.random_seed:
            raise ValueError(
                "source_sampling requires complete_input random_seed to match provenance"
            )
        if self.source_sampling.numpy_version != self.dependency_versions.get("numpy"):
            raise ValueError(
                "source_sampling NumPy version must match dependency provenance"
            )
        return self


class Trajectory(StrictModel):
    source_sample_id: StrictInt = Field(ge=0, le=2**64 - 1)
    weight: _StrictFiniteFloat = Field(default=1.0, gt=0.0)
    times_s: list[_StrictTrajectoryFloat] = Field(min_length=1)
    positions_m: list[
        tuple[_StrictTrajectoryFloat, _StrictTrajectoryFloat, _StrictTrajectoryFloat]
    ] = Field(min_length=1)
    momenta_kg_m_s: list[
        tuple[_StrictTrajectoryFloat, _StrictTrajectoryFloat, _StrictTrajectoryFloat]
    ] = Field(min_length=1)
    termination_reason: Literal[
        "exit_domain",
        "time_limit",
        "all_of",
        "max_steps",
        "aperture_loss",
        "solid_loss",
    ]

    @model_validator(mode="after")
    def samples_are_aligned_finite_and_ordered(self) -> "Trajectory":
        sample_count = len(self.times_s)
        if len(self.positions_m) != sample_count or len(self.momenta_kg_m_s) != sample_count:
            raise ValueError(
                "trajectory times, positions, and momenta must have equal non-zero lengths"
            )

        times = np.asarray(self.times_s, dtype=np.float64)
        positions = np.asarray(self.positions_m, dtype=np.float64)
        momenta = np.asarray(self.momenta_kg_m_s, dtype=np.float64)
        if not np.all(np.isfinite(times)):
            raise ValueError("trajectory times must all be finite")
        if positions.shape != (sample_count, 3) or not np.all(np.isfinite(positions)):
            raise ValueError("trajectory positions must be finite three-vectors")
        if momenta.shape != (sample_count, 3) or not np.all(np.isfinite(momenta)):
            raise ValueError("trajectory momenta must be finite three-vectors")
        if np.any(np.diff(times) < 0.0):
            raise ValueError("trajectory times must be nondecreasing")
        return self

    @property
    def time(self) -> np.ndarray:
        return np.asarray(self.times_s, dtype=np.float64)

    @property
    def position(self) -> np.ndarray:
        return np.asarray(self.positions_m, dtype=np.float64)

    @property
    def momentum(self) -> np.ndarray:
        return np.asarray(self.momenta_kg_m_s, dtype=np.float64)


def _validate_source_sampling_against_trajectories(
    provenance: SimulationProvenance,
    trajectories_by_id: dict[int, Trajectory],
) -> None:
    summary = provenance.source_sampling
    if summary is None:
        return

    source_payload = provenance.complete_input.get("source")
    if source_payload is None:
        raise ValueError("source_sampling requires complete_input.source")
    try:
        source = _PARTICLE_SOURCE_ADAPTER.validate_python(source_payload)
    except ValidationError as exc:
        raise ValueError(
            "source_sampling requires a valid complete_input.source"
        ) from exc

    if summary.source_configuration_sha256 is not None:
        actual_configuration_sha256 = _source_configuration_sha256(
            source.model_dump(mode="json")
        )
        if summary.source_configuration_sha256 != actual_configuration_sha256:
            raise ValueError(
                "source_sampling source-configuration digest must match complete_input.source"
            )

    representation = source.beam_representation
    if summary.beam_representation != representation.type:
        raise ValueError(
            "source_sampling beam representation must match complete_input.source"
        )

    if isinstance(source, ExplicitParticleSource):
        source_particles = source.particles
        ordered_ids = [particle.source_sample_id for particle in source_particles]
        charges_c = [si_value(particle.charge, "coulomb") for particle in source_particles]
        masses_kg = [si_value(particle.mass, "kilogram") for particle in source_particles]
    else:
        source_particles = None
        ordered_ids = list(range(source.particle_count))
        charges_c = [ELECTRON_CHARGE_C] * source.particle_count
        masses_kg = [ELECTRON_MASS_KG] * source.particle_count

    configured_count = len(ordered_ids)
    if len(set(ordered_ids)) != configured_count:
        raise ValueError("complete_input.source source_sample_id values must be unique")
    if summary.computational_particle_count != configured_count:
        raise ValueError(
            "source_sampling computational count must match complete_input.source"
        )
    if len(trajectories_by_id) != configured_count or set(trajectories_by_id) != set(
        ordered_ids
    ):
        raise ValueError(
            "source_sampling source IDs and count must match result trajectories"
        )

    if isinstance(representation, FiniteEnsembleRepresentation):
        assert isinstance(summary, FiniteSourceSamplingSummary)
        if summary.interpretation != representation.interpretation:
            raise ValueError(
                "finite source_sampling interpretation must match complete_input.source"
            )
    elif isinstance(representation, ContinuousBeamRepresentation):
        assert isinstance(summary, ContinuousSourceSamplingSummary)
        if source.current is None:
            raise ValueError("continuous source_sampling requires complete_input source current")
        if not (
            summary.statistical_model == representation.statistical_model
            and _sampling_values_match(
                summary.observation_time_s,
                si_value(representation.observation_time, "second"),
            )
            and _sampling_values_match(
                summary.conventional_current_magnitude_a,
                si_value(source.current, "ampere"),
            )
            and _sampling_values_match(
                summary.emission_window_half_open_s[0],
                si_value(source.emission_time, "second"),
            )
        ):
            raise ValueError(
                "continuous source_sampling parameters must match complete_input.source"
            )
    elif isinstance(representation, PulsedBunchRepresentation):
        assert isinstance(summary, PulsedSourceSamplingSummary)
        jitter_s = (
            0.0
            if representation.timing_jitter_rms is None
            else si_value(representation.timing_jitter_rms, "second")
        )
        repetition_rate_hz = (
            None
            if representation.repetition_rate is None
            else si_value(representation.repetition_rate, "hertz")
        )
        repetition_rate_matches = (
            summary.repetition_rate_hz is None
            if repetition_rate_hz is None
            else summary.repetition_rate_hz is not None
            and _sampling_values_match(summary.repetition_rate_hz, repetition_rate_hz)
        )
        if not (
            summary.temporal_profile == representation.temporal_profile
            and _sampling_values_match(
                summary.pulse_duration_fwhm_s,
                si_value(representation.pulse_duration_fwhm, "second"),
            )
            and _sampling_values_match(
                summary.bunch_charge_magnitude_c,
                si_value(representation.bunch_charge, "coulomb"),
            )
            and _sampling_values_match(
                summary.declared_pulse_center_time_s,
                si_value(source.emission_time, "second"),
            )
            and _sampling_values_match(
                summary.timing_jitter_standard_deviation_s,
                jitter_s,
            )
            and repetition_rate_matches
        ):
            raise ValueError(
                "pulsed source_sampling parameters must match complete_input.source"
            )

    ordered_trajectories = [trajectories_by_id[value] for value in ordered_ids]
    weights = np.asarray(
        [trajectory.weight for trajectory in ordered_trajectories], dtype=np.float64
    )
    times_s = np.asarray(
        [trajectory.times_s[0] for trajectory in ordered_trajectories], dtype=np.float64
    )
    positions_m = np.asarray(
        [trajectory.positions_m[0] for trajectory in ordered_trajectories],
        dtype=np.float64,
    )
    momenta_kg_m_s = np.asarray(
        [trajectory.momenta_kg_m_s[0] for trajectory in ordered_trajectories],
        dtype=np.float64,
    )

    total_weight = float(math.fsum(weights))
    minimum_weight = float(np.min(weights))
    maximum_weight = float(np.max(weights))
    uniform_weight = bool(np.all(weights == weights[0]))
    if not (
        _sampling_values_match(
            summary.total_represented_physical_particle_count, total_weight
        )
        and _sampling_values_match(summary.minimum_weight, minimum_weight)
        and _sampling_values_match(summary.maximum_weight, maximum_weight)
        and summary.uniform_weight == uniform_weight
    ):
        raise ValueError(
            "source_sampling weight sum must match initial trajectory weights and extrema"
        )

    if not (
        _sampling_values_match(summary.minimum_emission_time_s, float(np.min(times_s)))
        and _sampling_values_match(
            summary.maximum_emission_time_s, float(np.max(times_s))
        )
        and _sampling_values_match(summary.mean_emission_time_s, float(np.mean(times_s)))
    ):
        raise ValueError(
            "source_sampling emission-time summary must match initial trajectories"
        )

    signed_charge_c = float(
        math.fsum(
            weight * charge_c
            for weight, charge_c in zip(weights, charges_c, strict=True)
        )
    )
    if not _sampling_values_match(
        summary.signed_total_represented_charge_c, signed_charge_c
    ):
        raise ValueError(
            "source_sampling signed represented charge must match source particles"
        )

    if source_particles is not None:
        declared_weights = np.asarray(
            [particle.weight for particle in source_particles], dtype=np.float64
        )
        declared_times_s = np.asarray(
            [si_value(particle.time, "second") for particle in source_particles],
            dtype=np.float64,
        )
        declared_positions_m = np.asarray(
            [
                [si_value(value, "meter") for value in particle.position]
                for particle in source_particles
            ],
            dtype=np.float64,
        )
        declared_momenta_kg_m_s = np.asarray(
            [
                [
                    si_value(value, "kilogram * meter / second")
                    for value in particle.momentum
                ]
                for particle in source_particles
            ],
            dtype=np.float64,
        )
        if not (
            np.array_equal(weights, declared_weights)
            and np.array_equal(times_s, declared_times_s)
            and np.array_equal(positions_m, declared_positions_m)
            and np.array_equal(momenta_kg_m_s, declared_momenta_kg_m_s)
        ):
            raise ValueError(
                "finite explicit source initial trajectories must match declared particles"
            )

    manifest_sha256 = _source_sample_manifest_sha256_si(
        ordered_ids,
        times_s,
        weights,
        positions_m,
        momenta_kg_m_s,
        charges_c,
        masses_kg,
    )
    if summary.sample_manifest_sha256 != manifest_sha256:
        raise ValueError(
            "source_sampling manifest must match canonical initial trajectory states"
        )


def _validate_plane_current_density_products(
    provenance: SimulationProvenance,
    trajectories_by_id: dict[int, Trajectory],
    observation_hits: list[ObservationHit],
    products: list[PlaneCurrentDensityResult],
) -> None:
    output_payload = provenance.complete_input.get("outputs")
    request_payloads = (
        []
        if not isinstance(output_payload, dict)
        else output_payload.get("plane_current_density_maps", [])
    )
    if not isinstance(request_payloads, list):
        raise ValueError(
            "complete_input plane_current_density_maps must be a request list"
        )
    requests = [
        PlaneCurrentDensityRequest.model_validate(payload)
        for payload in request_payloads
    ]
    if len(requests) != len(products):
        raise ValueError(
            "plane-current-density result count must match complete_input requests"
        )
    request_names = [request.name for request in requests]
    if len(request_names) != len(set(request_names)):
        raise ValueError("plane-current-density request names must be unique")
    if [product.request_name for product in products] != request_names:
        raise ValueError(
            "plane-current-density products must follow request declaration order"
        )
    if not products:
        return

    component_payloads = provenance.complete_input.get("components")
    if not isinstance(component_payloads, list):
        raise ValueError("plane-current-density products require complete_input components")
    planes: dict[str, ObservationPlane] = {}
    for payload in component_payloads:
        if isinstance(payload, dict) and payload.get("type") == "observation_plane":
            plane = ObservationPlane.model_validate(payload)
            if plane.enabled:
                planes[plane.name] = plane

    source_payload = provenance.complete_input.get("source")
    if source_payload is None:
        raise ValueError("plane-current-density products require complete_input source")
    source = _PARTICLE_SOURCE_ADAPTER.validate_python(source_payload)
    if isinstance(source, ExplicitParticleSource):
        charge_by_id = {
            particle.source_sample_id: si_value(particle.charge, "coulomb")
            for particle in source.particles
        }
    else:
        charge_by_id = {
            identifier: ELECTRON_CHARGE_C for identifier in range(source.particle_count)
        }
    if set(charge_by_id) != set(trajectories_by_id):
        raise ValueError(
            "plane-current-density source cohort must match result trajectories"
        )
    source_samples = [
        PlaneCurrentSourceSampleSI(
            source_sample_id=identifier,
            charge_c=charge_by_id[identifier],
            weight=trajectories_by_id[identifier].weight,
        )
        for identifier in sorted(trajectories_by_id)
    ]

    for request, product in zip(requests, products, strict=True):
        plane = planes.get(request.observation_plane)
        if plane is None:
            raise ValueError(
                "plane-current-density product references an unknown or disabled plane"
            )
        normal_global = plane.transform.local_to_global_vector_si((0.0, 0.0, 1.0))
        crossings = [
            PlaneCrossingSampleSI(
                source_sample_id=hit.particle_id,
                time_s=hit.time_s,
                local_position_xy_m=(
                    hit.local_position_m[0],
                    hit.local_position_m[1],
                ),
                normal_momentum_kg_m_s=float(
                    np.dot(hit.momentum_kg_m_s, normal_global)
                ),
            )
            for hit in observation_hits
            if hit.component_name == request.observation_plane
        ]
        effective_request = request
        if request.bootstrap_resamples and request.bootstrap_seed is None:
            effective_request = request.model_copy(
                update={"bootstrap_seed": provenance.random_seed}
            )
        expected = compute_plane_current_density_si(
            effective_request,
            plane_half_extent_m=tuple(
                si_value(value, "meter") for value in plane.half_extent
            ),
            plane_normal_global=tuple(float(value) for value in normal_global),
            source_samples=source_samples,
            crossings=crossings,
        )
        if product.model_dump(mode="json") != expected.model_dump(mode="json"):
            raise ValueError(
                "plane-current-density product must match its source cohort and plane hits"
            )


def _validate_component_loss_map_products(
    provenance: SimulationProvenance,
    trajectories_by_id: dict[int, Trajectory],
    loss_events: list[LossEvent],
    products: list[ComponentLossMapResult],
) -> None:
    """Recompute loss-only products from their complete auditable inputs."""

    output_payload = provenance.complete_input.get("outputs")
    request_payloads = (
        []
        if not isinstance(output_payload, dict)
        else output_payload.get("component_loss_maps", [])
    )
    if not isinstance(request_payloads, list):
        raise ValueError("complete_input component_loss_maps must be a request list")
    requests = [ComponentLossMapRequest.model_validate(payload) for payload in request_payloads]
    if len(requests) != len(products):
        raise ValueError("component-loss-map result count must match complete_input requests")
    request_names = [request.name for request in requests]
    if len(request_names) != len(set(request_names)):
        raise ValueError("component-loss-map request names must be unique")
    if [product.request_name for product in products] != request_names:
        raise ValueError("component-loss-map products must follow request declaration order")
    if not products:
        return

    component_payloads = provenance.complete_input.get("components")
    if not isinstance(component_payloads, list):
        raise ValueError("component-loss-map products require complete_input components")
    enabled_targets: dict[str, Aperture] = {}
    for payload in component_payloads:
        try:
            component = _COMPONENT_ADAPTER.validate_python(payload)
        except ValidationError as exc:
            raise ValueError(
                "component-loss-map products require valid complete_input components"
            ) from exc
        if isinstance(component, Aperture) and component.enabled:
            if component.name in enabled_targets:
                raise ValueError("component-loss-map component names must be unique")
            enabled_targets[component.name] = component
    for request in requests:
        if request.target_component not in enabled_targets:
            raise ValueError(
                "component-loss-map product references an unknown, disabled, or "
                "non-planar-aperture component"
            )

    source_payload = provenance.complete_input.get("source")
    if source_payload is None:
        raise ValueError("component-loss-map products require complete_input source")
    source = _PARTICLE_SOURCE_ADAPTER.validate_python(source_payload)
    if isinstance(source, ExplicitParticleSource):
        charge_by_id = {
            particle.source_sample_id: si_value(particle.charge, "coulomb")
            for particle in source.particles
        }
    else:
        charge_by_id = {
            identifier: ELECTRON_CHARGE_C for identifier in range(source.particle_count)
        }
    if set(charge_by_id) != set(trajectories_by_id):
        raise ValueError("component-loss-map source cohort must match result trajectories")
    source_samples = [
        ComponentLossSourceSampleSI(
            source_sample_id=identifier,
            charge_c=charge_by_id[identifier],
            weight=trajectories_by_id[identifier].weight,
        )
        for identifier in sorted(trajectories_by_id)
    ]
    if any(event.decision_local_position_m is None for event in loss_events):
        raise ValueError(
            "component-loss-map products require geometry-decision coordinates on all "
            "terminal loss events"
        )
    terminal_losses = [
        ComponentTerminalLossSampleSI(
            source_sample_id=event.particle_id,
            component_name=event.component_name,
            reason=event.reason,
            time_s=event.time_s,
            local_x_m=event.decision_local_position_m[0],
            local_y_m=event.decision_local_position_m[1],
        )
        for event in loss_events
    ]
    for request, product in zip(requests, products, strict=True):
        effective_request = request
        if request.bootstrap_resamples and request.bootstrap_seed is None:
            effective_request = request.model_copy(
                update={"bootstrap_seed": provenance.random_seed}
            )
        expected = compute_component_loss_map_si(
            request=effective_request,
            source_samples=source_samples,
            terminal_losses=terminal_losses,
        )
        if product.model_dump(mode="json") != expected.model_dump(mode="json"):
            raise ValueError(
                "component-loss-map product must match its source cohort and terminal losses"
            )


def _validate_particle_event_component_coordinates(
    provenance: SimulationProvenance,
    events: list[ParticleEvent],
) -> None:
    """Bind every recorded component-local event coordinate to complete_input."""

    if not events:
        return
    component_payloads = provenance.complete_input.get("components")
    if not isinstance(component_payloads, list):
        raise ValueError("particle events require complete_input components")
    try:
        solver = SolverSettings.model_validate(provenance.complete_input.get("solver"))
    except ValidationError as exc:
        raise ValueError("particle events require valid complete_input solver settings") from exc
    event_time_tolerance_s = si_value(solver.event_time_tolerance, "second")
    solid_tolerance_floor_m = si_value(
        solver.solid_event_spatial_tolerance_floor, "meter"
    )
    components: dict[str, ComponentModel] = {}
    for payload in component_payloads:
        try:
            component = _COMPONENT_ADAPTER.validate_python(payload)
        except ValidationError as exc:
            raise ValueError("particle events require valid complete_input components") from exc
        if component.name in components:
            raise ValueError("particle-event component names must be unique")
        components[component.name] = component
    for event in events:
        component = components.get(event.component_name)
        if component is None or not component.enabled:
            raise ValueError("particle event references an unknown or disabled component")
        if isinstance(event, ObservationHit) and not isinstance(component, ObservationPlane):
            raise ValueError("observation hit must reference an observation plane")
        if isinstance(event, LossEvent) and not isinstance(
            component, (Aperture, SolidBoundary)
        ):
            raise ValueError("loss event must reference an aperture or solid boundary")
        expected_local = component.transform.global_to_local_point_si(event.position_m)
        if not np.array_equal(
            np.asarray(event.local_position_m, dtype=np.float64),
            np.asarray(expected_local, dtype=np.float64),
        ):
            raise ValueError(
                "particle-event local position must exactly match the component transform"
            )
        if isinstance(event, ObservationHit):
            if not observation_contains_local(component, event.local_position_m):
                raise ValueError("observation hit lies outside its finite observation plane")
            local_scale = max(
                1.0,
                float(np.linalg.norm(event.local_position_m)),
            )
            normal_tolerance_m = (
                SPEED_OF_LIGHT_M_S * event_time_tolerance_s
                + 256.0 * np.finfo(np.float64).eps * local_scale
            )
            if abs(event.local_position_m[2]) > normal_tolerance_m:
                raise ValueError("observation hit is not localized on its component plane")
            continue

        assert isinstance(event, LossEvent)
        if event.policy != component.interaction:
            raise ValueError("loss-event policy must match the component interaction policy")
        if event.decision_local_position_m is not None:
            decision_global = component.transform.local_to_global_point_si(
                event.decision_local_position_m
            )
            separation_m = float(
                np.linalg.norm(np.asarray(decision_global) - np.asarray(event.position_m))
            )
            coordinate_scale = max(
                1.0,
                float(np.linalg.norm(event.position_m)),
                float(np.linalg.norm(decision_global)),
            )
            allowed_separation_m = (
                SPEED_OF_LIGHT_M_S * event_time_tolerance_s
                + (event.event_spatial_tolerance_m or 0.0)
                + 256.0 * np.finfo(np.float64).eps * coordinate_scale
            )
            if separation_m > allowed_separation_m:
                raise ValueError(
                    "loss-event geometry decision is too far from the canonical terminal state"
                )
        if isinstance(component, Aperture):
            if event.reason != "aperture_blocked":
                raise ValueError("aperture loss event must use aperture_blocked reason")
            if event.decision_local_position_m is not None:
                decision_local = np.asarray(
                    event.decision_local_position_m, dtype=np.float64
                )
                try:
                    transmitted = aperture_transmits_local(component, decision_local)
                except ValueError as exc:
                    raise ValueError(
                        "aperture loss event requires executable zero-thickness geometry"
                    ) from exc
                if transmitted:
                    raise ValueError(
                        "aperture_blocked decision lies inside the closed aperture opening"
                    )
                plane_tolerance_m = (
                    SPEED_OF_LIGHT_M_S * event_time_tolerance_s
                    + 256.0
                    * np.finfo(np.float64).eps
                    * max(1.0, float(np.linalg.norm(decision_local)))
                )
                if abs(decision_local[2]) > plane_tolerance_m:
                    raise ValueError(
                        "aperture loss decision is not localized on its component plane"
                    )
            continue

        if event.reason != "material_entry":
            raise ValueError("solid-boundary loss event must use material_entry reason")
        material = component.materials[0]
        if (
            event.material_name != material.name
            or event.material_identifier != material.identifier
            or event.material_source != material.source
            or event.component_provenance_source != component.provenance.source
        ):
            raise ValueError(
                "material-entry loss metadata must match the component material and provenance"
            )
        if event.solid_event_subdivisions != solver.solid_event_subdivisions:
            raise ValueError(
                "material-entry subdivisions must match complete_input solver settings"
            )
        if (
            event.event_spatial_tolerance_m is None
            or event.event_spatial_tolerance_m < solid_tolerance_floor_m
        ):
            raise ValueError(
                "material-entry spatial tolerance must respect the configured solver floor"
            )
        if event.decision_local_position_m is not None:
            if not solid_contains_local(
                component,
                event.decision_local_position_m,
                spatial_tolerance_m=event.event_spatial_tolerance_m,
            ):
                raise ValueError(
                    "material-entry decision must lie on or inside the declared solid"
                )


def _validate_automatic_diagnostic_approximation_flags(
    provenance: SimulationProvenance,
    *,
    has_plane_current_density_maps: bool,
    has_component_loss_maps: bool,
) -> None:
    for expected, required in (
        (PLANE_CURRENT_DENSITY_APPROXIMATION, has_plane_current_density_maps),
        (COMPONENT_LOSS_MAP_APPROXIMATION, has_component_loss_maps),
    ):
        matches = [
            item
            for item in provenance.approximation_flags
            if item.get("name") == expected["name"]
        ]
        if required and matches != [expected]:
            raise ValueError(
                f"diagnostic product requires exact {expected['name']!r} approximation provenance"
            )
        if not required and matches:
            raise ValueError(
                f"automatic {expected['name']!r} approximation provenance requires its product"
            )



class ParticleEvent(StrictModel):
    """Versioned state captured at one executable geometry event."""

    schema_version: Literal["1.0"] = "1.0"
    component_name: str = Field(min_length=1)
    particle_id: StrictInt = Field(ge=0, le=2**64 - 1)
    time_s: _StrictTrajectoryFloat
    position_m: tuple[
        _StrictTrajectoryFloat, _StrictTrajectoryFloat, _StrictTrajectoryFloat
    ]
    momentum_kg_m_s: tuple[
        _StrictTrajectoryFloat, _StrictTrajectoryFloat, _StrictTrajectoryFloat
    ]
    local_position_m: tuple[
        _StrictTrajectoryFloat, _StrictTrajectoryFloat, _StrictTrajectoryFloat
    ]
    reason: str = Field(min_length=1)
    policy: str = Field(min_length=1)

    @model_validator(mode="after")
    def state_is_finite(self) -> "ParticleEvent":
        if not np.isfinite(self.time_s):
            raise ValueError("particle-event time must be finite")
        for name, value in (
            ("position_m", self.position_m),
            ("momentum_kg_m_s", self.momentum_kg_m_s),
            ("local_position_m", self.local_position_m),
        ):
            vector = np.asarray(value, dtype=np.float64)
            if vector.shape != (3,) or not np.all(np.isfinite(vector)):
                raise ValueError(f"particle-event {name} must be a finite three-vector")
        return self


class ObservationHit(ParticleEvent):
    type: Literal["observation_hit"] = "observation_hit"
    reason: Literal["plane_crossing"] = "plane_crossing"
    policy: Literal["record"] = "record"


class LossEvent(ParticleEvent):
    type: Literal["loss_event"] = "loss_event"
    reason: Literal["aperture_blocked", "material_entry"] = "aperture_blocked"
    policy: Literal["absorb", "record_and_absorb"]
    decision_local_position_m: tuple[
        _StrictTrajectoryFloat, _StrictTrajectoryFloat, _StrictTrajectoryFloat
    ] | None = None
    material_name: str | None = Field(default=None, min_length=1)
    material_identifier: str | None = Field(default=None, min_length=1)
    material_source: str | None = Field(default=None, min_length=1)
    component_provenance_source: str | None = Field(default=None, min_length=1)
    event_spatial_tolerance_m: _StrictFiniteFloat | None = Field(default=None, ge=0.0)
    solid_event_subdivisions: StrictInt | None = Field(default=None, ge=4)

    @model_validator(mode="after")
    def material_entry_has_auditable_geometry_contract(self) -> "LossEvent":
        if self.decision_local_position_m is not None and not np.all(
            np.isfinite(np.asarray(self.decision_local_position_m, dtype=np.float64))
        ):
            raise ValueError(
                "loss-event decision_local_position_m must be a finite three-vector"
            )
        solid_metadata = (
            self.material_name,
            self.material_source,
            self.component_provenance_source,
            self.event_spatial_tolerance_m,
            self.solid_event_subdivisions,
        )
        if self.reason == "material_entry" and any(value is None for value in solid_metadata):
            raise ValueError(
                "material_entry loss requires material/provenance and solid-event tolerance metadata"
            )
        if self.reason == "aperture_blocked" and any(
            value is not None
            for value in (
                self.material_name,
                self.material_identifier,
                self.material_source,
                self.component_provenance_source,
                self.event_spatial_tolerance_m,
                self.solid_event_subdivisions,
            )
        ):
            raise ValueError("aperture_blocked loss cannot carry solid material metadata")
        return self


class ApertureIntersectionEvent(ParticleEvent):
    """One causally reachable ownership/contact with an aperture plane."""

    type: Literal["aperture_intersection_event"] = "aperture_intersection_event"
    reason: Literal["aperture_plane_intersection"] = "aperture_plane_intersection"
    contact_kind: Literal["initial_state_ownership", "plane_crossing"]
    crossing_direction: Literal[
        "positive_local_z",
        "negative_local_z",
        "tangential_initial_contact",
    ]
    encounter_index: StrictInt = Field(ge=0, le=2**64 - 1)
    outcome: Literal["transmitted", "blocked"]
    policy: Literal["transmit", "absorb", "record_and_absorb"]

    @model_validator(mode="after")
    def direction_and_policy_are_self_consistent(self) -> "ApertureIntersectionEvent":
        if (
            self.crossing_direction == "tangential_initial_contact"
            and self.contact_kind != "initial_state_ownership"
        ):
            raise ValueError(
                "tangential aperture contact is only valid for initial-state ownership"
            )
        if self.outcome == "transmitted" and self.policy != "transmit":
            raise ValueError("transmitted aperture intersection requires transmit policy")
        if self.outcome == "blocked" and self.policy == "transmit":
            raise ValueError("blocked aperture intersection requires an absorbing policy")
        return self


def _validate_aperture_intersection_events(
    provenance: SimulationProvenance,
    trajectories: dict[int, Trajectory],
    loss_events: list[LossEvent],
    events: list[ApertureIntersectionEvent],
) -> None:
    """Bind the opt-in raw stream to input geometry, trajectories, and losses."""

    output_payload = provenance.complete_input.get("outputs")
    requested = bool(
        isinstance(output_payload, dict)
        and output_payload.get("aperture_intersection_events") is True
    )
    full_trajectory_retention = bool(
        isinstance(output_payload, dict)
        and output_payload.get("particle_trajectories", True) is True
    )
    if not requested:
        if events:
            raise ValueError(
                "aperture-intersection events require the corresponding output request"
            )
        return

    component_payloads = provenance.complete_input.get("components")
    if not isinstance(component_payloads, list):
        raise ValueError("aperture-intersection events require complete_input components")
    try:
        solver = SolverSettings.model_validate(provenance.complete_input.get("solver"))
    except ValidationError as exc:
        raise ValueError(
            "aperture-intersection events require valid complete_input solver settings"
        ) from exc
    event_time_tolerance_s = si_value(solver.event_time_tolerance, "second")

    components: dict[str, Aperture] = {}
    all_component_names: set[str] = set()
    for payload in component_payloads:
        try:
            component = _COMPONENT_ADAPTER.validate_python(payload)
        except ValidationError as exc:
            raise ValueError(
                "aperture-intersection events require valid complete_input components"
            ) from exc
        if component.name in all_component_names:
            raise ValueError("aperture-intersection component names must be unique")
        all_component_names.add(component.name)
        if isinstance(component, Aperture):
            components[component.name] = component

    expected_encounter_index: dict[tuple[int, str], int] = {}
    previous_order: dict[int, tuple[float, str, int]] = {}
    first_blocked_time: dict[int, float] = {}
    blocked_particle_ids: set[int] = set()

    for event in events:
        trajectory = trajectories.get(event.particle_id)
        if trajectory is None:
            raise ValueError(
                "aperture-intersection event references a particle with no trajectory"
            )
        component = components.get(event.component_name)
        if (
            component is None
            or not component.enabled
            or not is_executable_geometry_component(component)
        ):
            raise ValueError(
                "aperture-intersection event must reference an enabled executable aperture"
            )

        encounter_key = (event.particle_id, event.component_name)
        expected_index = expected_encounter_index.get(encounter_key, 0)
        if event.encounter_index != expected_index:
            raise ValueError(
                "aperture encounter_index must be zero-based and contiguous per particle/component"
            )
        expected_encounter_index[encounter_key] = expected_index + 1

        order = (event.time_s, event.component_name, event.encounter_index)
        previous = previous_order.get(event.particle_id)
        if previous is not None and order < previous:
            raise ValueError(
                "aperture-intersection events must use causal time and stable component-name order"
            )
        previous_order[event.particle_id] = order

        terminal_time_allowance_s = (
            event_time_tolerance_s if event.outcome == "blocked" else 0.0
        )
        if not (
            trajectory.times_s[0]
            <= event.time_s
            <= trajectory.times_s[-1] + terminal_time_allowance_s
        ):
            raise ValueError(
                "aperture-intersection time must lie within its trajectory interval"
            )
        blocked_at = first_blocked_time.get(event.particle_id)
        if blocked_at is not None and event.time_s > blocked_at:
            raise ValueError(
                "aperture-intersection event cannot occur after a terminal blocked encounter"
            )

        expected_local = component.transform.global_to_local_point_si(event.position_m)
        if not np.array_equal(
            np.asarray(event.local_position_m, dtype=np.float64),
            np.asarray(expected_local, dtype=np.float64),
        ):
            raise ValueError(
                "aperture-intersection local position must exactly match the component transform"
            )
        local_scale = max(1.0, float(np.linalg.norm(event.local_position_m)))
        plane_tolerance_m = (
            SPEED_OF_LIGHT_M_S * event_time_tolerance_s
            + 256.0 * np.finfo(np.float64).eps * local_scale
        )
        if abs(event.local_position_m[2]) > plane_tolerance_m:
            raise ValueError(
                "aperture-intersection event is not localized on its component plane"
            )

        transmitted = aperture_transmits_local(component, event.local_position_m)
        expected_outcome = "transmitted" if transmitted else "blocked"
        if event.outcome != expected_outcome:
            raise ValueError(
                "aperture-intersection outcome must match the closed aperture opening"
            )
        expected_policy = "transmit" if transmitted else component.interaction
        if event.policy != expected_policy:
            raise ValueError(
                "aperture-intersection policy must match its outcome and component interaction"
            )

        local_momentum = component.transform.global_to_local_vector_si(
            event.momentum_kg_m_s
        )
        local_normal_momentum = float(local_momentum[2])
        expected_direction = (
            "positive_local_z"
            if local_normal_momentum > 0.0
            else "negative_local_z"
            if local_normal_momentum < 0.0
            else "tangential_initial_contact"
        )
        if event.crossing_direction != expected_direction:
            raise ValueError(
                "aperture crossing_direction must match local kinetic momentum"
            )

        if event.contact_kind == "initial_state_ownership":
            if event.time_s != trajectory.times_s[0] or not (
                np.array_equal(event.position_m, trajectory.positions_m[0])
                and np.array_equal(event.momentum_kg_m_s, trajectory.momenta_kg_m_s[0])
            ):
                raise ValueError(
                    "initial aperture ownership must match the trajectory initial state exactly"
                )
        elif event.time_s <= trajectory.times_s[0]:
            raise ValueError(
                "aperture plane crossing must occur after the trajectory initial state"
            )
        else:
            exact_samples = [
                index
                for index, sample_time_s in enumerate(trajectory.times_s)
                if sample_time_s == event.time_s
            ]
            if exact_samples:
                if not any(
                    np.array_equal(event.position_m, trajectory.positions_m[index])
                    and np.array_equal(
                        event.momentum_kg_m_s, trajectory.momenta_kg_m_s[index]
                    )
                    for index in exact_samples
                ):
                    raise ValueError(
                        "aperture intersection at a retained time must match its trajectory sample"
                    )
            else:
                bracket_index = next(
                    (
                        index
                        for index in range(len(trajectory.times_s) - 1)
                        if trajectory.times_s[index]
                        < event.time_s
                        < trajectory.times_s[index + 1]
                    ),
                    None,
                )
                if bracket_index is None:
                    if not (
                        event.outcome == "blocked"
                        and trajectory.times_s[-1]
                        < event.time_s
                        <= trajectory.times_s[-1] + event_time_tolerance_s
                    ):
                        raise ValueError(
                            "aperture plane crossing requires a retained trajectory-time bracket"
                        )
                    terminal_position = np.asarray(
                        trajectory.positions_m[-1], dtype=np.float64
                    )
                    event_position = np.asarray(event.position_m, dtype=np.float64)
                    coordinate_scale = max(
                        1.0,
                        float(np.linalg.norm(terminal_position)),
                        float(np.linalg.norm(event_position)),
                    )
                    if float(
                        np.linalg.norm(event_position - terminal_position)
                    ) > (
                        SPEED_OF_LIGHT_M_S * event_time_tolerance_s
                        + 256.0 * np.finfo(np.float64).eps * coordinate_scale
                    ):
                        raise ValueError(
                            "blocked aperture intersection is not causally adjacent to its "
                            "configured-tolerance terminal state"
                        )
                else:
                    before_time_s = trajectory.times_s[bracket_index]
                    after_time_s = trajectory.times_s[bracket_index + 1]
                    before_position = np.asarray(
                        trajectory.positions_m[bracket_index], dtype=np.float64
                    )
                    after_position = np.asarray(
                        trajectory.positions_m[bracket_index + 1], dtype=np.float64
                    )
                    event_position = np.asarray(event.position_m, dtype=np.float64)
                    coordinate_scale = max(
                        1.0,
                        float(np.linalg.norm(before_position)),
                        float(np.linalg.norm(event_position)),
                        float(np.linalg.norm(after_position)),
                    )
                    roundoff_m = 256.0 * np.finfo(np.float64).eps * coordinate_scale
                    if (
                        float(np.linalg.norm(event_position - before_position))
                        > SPEED_OF_LIGHT_M_S
                        * (event.time_s - before_time_s + event_time_tolerance_s)
                        + roundoff_m
                        or float(np.linalg.norm(after_position - event_position))
                        > SPEED_OF_LIGHT_M_S
                        * (after_time_s - event.time_s + event_time_tolerance_s)
                        + roundoff_m
                    ):
                        raise ValueError(
                            "aperture-intersection state violates its trajectory causal bracket"
                        )
                    if full_trajectory_retention and not has_oriented_plane_crossing(
                        component, before_position, after_position
                    ):
                        raise ValueError(
                            "aperture plane crossing is not bracketed by retained trajectory samples"
                        )

        if event.outcome == "blocked":
            if trajectory.termination_reason != "aperture_loss":
                raise ValueError(
                    "blocked aperture intersection requires aperture_loss trajectory termination"
                )
            if abs(event.time_s - trajectory.times_s[-1]) > event_time_tolerance_s:
                raise ValueError(
                    "blocked aperture intersection must coincide with terminal trajectory time"
                )
            matching_losses = [
                loss
                for loss in loss_events
                if loss.particle_id == event.particle_id
                and loss.component_name == event.component_name
                and loss.reason == "aperture_blocked"
                and loss.decision_local_position_m is not None
                and float(
                    np.linalg.norm(
                        np.asarray(loss.decision_local_position_m, dtype=np.float64)
                        - np.asarray(event.local_position_m, dtype=np.float64)
                    )
                )
                <= plane_tolerance_m
                and abs(loss.time_s - event.time_s) <= event_time_tolerance_s
            ]
            if len(matching_losses) != 1:
                raise ValueError(
                    "blocked aperture intersection must match exactly one raw terminal loss"
                )
            first_blocked_time.setdefault(event.particle_id, event.time_s)
            blocked_particle_ids.add(event.particle_id)

    aperture_loss_particle_ids = {
        particle_id
        for particle_id, trajectory in trajectories.items()
        if trajectory.termination_reason == "aperture_loss"
    }
    if blocked_particle_ids != aperture_loss_particle_ids:
        raise ValueError(
            "requested aperture-intersection stream requires a blocked event for each "
            "aperture_loss trajectory"
        )


class SimulationResult(StrictModel):
    schema_version: Literal["1.1"] = "1.1"
    schema_migrations: list[SchemaMigrationRecord] = Field(default_factory=list)
    trajectories: list[Trajectory]
    observation_hits: list[ObservationHit] = Field(default_factory=list)
    loss_events: list[LossEvent] = Field(default_factory=list)
    aperture_intersection_events: list[ApertureIntersectionEvent] = Field(
        default_factory=list
    )
    beam_moments: BeamMomentsResult | None = None
    plane_current_density_maps: list[PlaneCurrentDensityResult] = Field(
        default_factory=list
    )
    component_loss_maps: list[ComponentLossMapResult] = Field(default_factory=list)
    provenance: SimulationProvenance
    validity: ValidityReport

    @field_validator("schema_migrations")
    @classmethod
    def schema_migration_history_is_canonical(
        cls, value: list[SchemaMigrationRecord]
    ) -> list[SchemaMigrationRecord]:
        if not value:
            return value
        if len(value) != 1:
            raise ValueError("result schema_migrations must contain at most one known migration")
        record = value[0]
        if (
            record.name != RESULT_1_0_TO_1_1_MIGRATION
            or record.source_schema_version != SCHEMA_VERSION_1_0
            or record.target_schema_version != SCHEMA_VERSION_1_1
        ):
            raise ValueError("result schema_migrations contains an unknown migration record")
        return value

    def serialize(self, *, indent: int | None = 2) -> str:
        """Serialize a canonical current-version result."""

        return json.dumps(self.model_dump(mode="json"), sort_keys=True, indent=indent)

    @classmethod
    def deserialize(cls, payload: str | bytes | bytearray) -> "SimulationResult":
        """Migrate and validate a versioned result payload."""

        decoded = json.loads(payload)
        return cls.model_validate(migrate_result_payload(decoded))

    @model_validator(mode="after")
    def particle_events_match_trajectories(self) -> "SimulationResult":
        trajectories = {trajectory.source_sample_id: trajectory for trajectory in self.trajectories}
        if len(trajectories) != len(self.trajectories):
            raise ValueError("simulation-result trajectory source_sample_id values must be unique")
        _validate_source_sampling_against_trajectories(self.provenance, trajectories)
        _validate_particle_event_component_coordinates(
            self.provenance,
            [*self.observation_hits, *self.loss_events],
        )
        _validate_aperture_intersection_events(
            self.provenance,
            trajectories,
            self.loss_events,
            self.aperture_intersection_events,
        )
        _validate_plane_current_density_products(
            self.provenance,
            trajectories,
            self.observation_hits,
            self.plane_current_density_maps,
        )
        _validate_component_loss_map_products(
            self.provenance,
            trajectories,
            self.loss_events,
            self.component_loss_maps,
        )
        _validate_automatic_diagnostic_approximation_flags(
            self.provenance,
            has_plane_current_density_maps=bool(self.plane_current_density_maps),
            has_component_loss_maps=bool(self.component_loss_maps),
        )
        last_event_time: dict[int, float] = {}
        loss_time: dict[int, float] = {}
        loss_terminations: dict[int, set[str]] = {}
        for event in [*self.observation_hits, *self.loss_events]:
            trajectory = trajectories.get(event.particle_id)
            if trajectory is None:
                raise ValueError("particle event references a particle with no trajectory")
            if not trajectory.times_s[0] <= event.time_s <= trajectory.times_s[-1]:
                raise ValueError("particle-event time must lie within its trajectory time interval")
            previous = last_event_time.get(event.particle_id)
            if previous is not None and event.time_s < previous:
                raise ValueError("particle events must be nondecreasing per particle")
            last_event_time[event.particle_id] = event.time_s
            if isinstance(event, LossEvent):
                expected_termination = {
                    "aperture_blocked": "aperture_loss",
                    "material_entry": "solid_loss",
                }[event.reason]
                if trajectory.termination_reason not in {"aperture_loss", "solid_loss"}:
                    raise ValueError(
                        "loss event requires an aperture_loss or solid_loss trajectory termination"
                    )
                if event.time_s != trajectory.times_s[-1] or not (
                    np.array_equal(event.position_m, trajectory.positions_m[-1])
                    and np.array_equal(event.momentum_kg_m_s, trajectory.momenta_kg_m_s[-1])
                ):
                    raise ValueError("loss event must match the trajectory terminal state exactly")
                loss_time[event.particle_id] = event.time_s
                loss_terminations.setdefault(event.particle_id, set()).add(expected_termination)
        for hit in self.observation_hits:
            if hit.particle_id in loss_time and hit.time_s > loss_time[hit.particle_id]:
                raise ValueError("observation hit cannot occur after particle loss")
        lost_particles = {
            trajectory.source_sample_id
            for trajectory in self.trajectories
            if trajectory.termination_reason in {"aperture_loss", "solid_loss"}
        }
        if lost_particles != set(loss_time):
            raise ValueError(
                "each aperture_loss trajectory or solid_loss trajectory must have at least one "
                "matching terminal loss event"
            )
        for particle_id, expected_terminations in loss_terminations.items():
            if trajectories[particle_id].termination_reason not in expected_terminations:
                raise ValueError("loss-event reason is inconsistent with trajectory termination")
        if self.beam_moments is not None:
            moment_ids = set(self.beam_moments.source_sample_ids)
            excluded_ids = set(self.beam_moments.excluded_source_sample_ids)
            trajectory_ids = set(trajectories)
            if moment_ids | excluded_ids != trajectory_ids:
                raise ValueError(
                    "beam-moment included/excluded source IDs must partition result trajectories"
                )
            if self.beam_moments.source_particle_count != len(trajectories):
                raise ValueError(
                    "beam-moment source particle count must match result trajectories"
                )
            selected_weights = np.asarray(
                [
                    trajectories[value].weight
                    for value in self.beam_moments.source_sample_ids
                ],
                dtype=np.float64,
            )
            selected_weight_sum = float(np.sum(selected_weights))
            if not np.isclose(
                self.beam_moments.weight_sum,
                selected_weight_sum,
                rtol=1.0e-13,
                atol=0.0,
            ):
                raise ValueError(
                    "beam-moment weight sum must match included trajectory weights"
                )
            expected_normalized_weights = selected_weights / selected_weight_sum
            if not np.allclose(
                self.beam_moments.normalized_weights,
                expected_normalized_weights,
                rtol=1.0e-13,
                atol=1.0e-15,
            ):
                raise ValueError(
                    "beam-moment normalized weights must match included trajectory weights"
                )
            if (
                self.beam_moments.reference
                == "particle_final_states_at_common_coordinate_time"
            ):
                if excluded_ids:
                    raise ValueError("final-state beam moments cannot exclude particles")
                times = np.asarray(
                    [trajectories[value].times_s[-1] for value in self.beam_moments.source_sample_ids],
                    dtype=np.float64,
                )
                tolerance = self.beam_moments.coordinate_time_tolerance_s
                assert tolerance is not None
                if float(np.max(times) - np.min(times)) > tolerance:
                    raise ValueError(
                        "final-state beam-moment particles do not share the declared coordinate time"
                    )
                coordinate_time = self.beam_moments.coordinate_time_s
                assert coordinate_time is not None
                if np.any(np.abs(times - coordinate_time) > tolerance):
                    raise ValueError(
                        "final-state beam-moment coordinate time does not match trajectories"
                    )
            elif self.beam_moments.reference == "observation_plane_crossings":
                selected_hits = [
                    hit
                    for hit in self.observation_hits
                    if hit.component_name == self.beam_moments.reference_name
                ]
                selected = {hit.particle_id for hit in selected_hits}
                if len(selected_hits) != len(selected):
                    raise ValueError(
                        "plane beam moments require exactly one recorded crossing per particle"
                    )
                if moment_ids != selected:
                    raise ValueError(
                        "plane beam-moment particle IDs must match unique recorded crossings"
                    )
        return self
