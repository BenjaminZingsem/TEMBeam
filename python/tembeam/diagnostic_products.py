"""Assemble requested ensemble diagnostics from versioned particle products."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .diagnostics import BeamMomentsResult, compute_beam_moments_si
from .loss_map import (
    ComponentLossMapResult,
    ComponentLossSourceSampleSI,
    ComponentTerminalLossSampleSI,
    compute_component_loss_map_si,
)
from .particles import ParticleState
from .plane_current_density import (
    PlaneCrossingSampleSI,
    PlaneCurrentDensityResult,
    PlaneCurrentSourceSampleSI,
    compute_plane_current_density_si,
)
from .reports import LossEvent, ObservationHit, Trajectory
from .units import si_value


class BeamMomentAssemblyError(ValueError):
    """Raised when the requested particle cohort is scientifically ambiguous."""


def assemble_requested_component_loss_maps(
    simulation,
    particles: Sequence[ParticleState],
    loss_events: Sequence[LossEvent],
) -> list[ComponentLossMapResult]:
    """Assemble requested loss-only maps from the complete terminal event stream."""

    if not simulation.outputs.component_loss_maps:
        return []
    source_samples = [
        ComponentLossSourceSampleSI(
            source_sample_id=particle.source_sample_id,
            charge_c=si_value(particle.charge, "coulomb"),
            weight=particle.weight,
        )
        for particle in particles
    ]
    terminal_losses = [
        ComponentTerminalLossSampleSI(
            source_sample_id=event.particle_id,
            component_name=event.component_name,
            reason=event.reason,
            time_s=event.time_s,
            local_x_m=(
                event.decision_local_position_m[0]
                if event.decision_local_position_m is not None
                else event.local_position_m[0]
            ),
            local_y_m=(
                event.decision_local_position_m[1]
                if event.decision_local_position_m is not None
                else event.local_position_m[1]
            ),
        )
        for event in loss_events
    ]
    products: list[ComponentLossMapResult] = []
    for request in simulation.outputs.component_loss_maps:
        effective_request = request
        if request.bootstrap_resamples and request.bootstrap_seed is None:
            effective_request = request.model_copy(
                update={"bootstrap_seed": simulation.random_seed}
            )
        products.append(
            compute_component_loss_map_si(
                request=effective_request,
                source_samples=source_samples,
                terminal_losses=terminal_losses,
            )
        )
    return products


def assemble_requested_plane_current_density_maps(
    simulation,
    particles: Sequence[ParticleState],
    observation_hits: Sequence[ObservationHit],
) -> list[PlaneCurrentDensityResult]:
    """Assemble requested oriented crossing-current maps from recorded plane hits."""

    if not simulation.outputs.plane_current_density_maps:
        return []
    planes_by_name = {
        component.name: component
        for component in simulation.components
        if getattr(component, "type", None) == "observation_plane" and component.enabled
    }
    source_samples = [
        PlaneCurrentSourceSampleSI(
            source_sample_id=particle.source_sample_id,
            charge_c=si_value(particle.charge, "coulomb"),
            weight=particle.weight,
        )
        for particle in particles
    ]
    products: list[PlaneCurrentDensityResult] = []
    for request in simulation.outputs.plane_current_density_maps:
        plane = planes_by_name.get(request.observation_plane)
        if plane is None:
            raise ValueError(
                "plane-current-density request references an unknown or disabled plane"
            )
        normal_global = plane.transform.local_to_global_vector_si((0.0, 0.0, 1.0))
        crossing_samples = [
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
                update={"bootstrap_seed": simulation.random_seed}
            )
        products.append(
            compute_plane_current_density_si(
                effective_request,
                plane_half_extent_m=tuple(
                    si_value(value, "meter") for value in plane.half_extent
                ),
                plane_normal_global=tuple(float(value) for value in normal_global),
                source_samples=source_samples,
                crossings=crossing_samples,
            )
        )
    return products


def assemble_requested_beam_moments(
    simulation,
    particles: Sequence[ParticleState],
    trajectories: Sequence[Trajectory],
    observation_hits: Sequence[ObservationHit],
) -> BeamMomentsResult | None:
    """Build the configured beam-moment product without inventing missing states.

    Final-state moments require all source particles at one common coordinate
    time. Observation-plane moments use the unique crossing cohort and record
    source particles that never reached the plane. A particle crossing the
    selected plane more than once is rejected because silently choosing a pass
    would bias the phase-space distribution.
    """

    if not simulation.outputs.beam_moments:
        return None
    configuration = simulation.outputs.beam_moment_settings
    particles_by_id = {particle.source_sample_id: particle for particle in particles}
    if len(particles_by_id) != len(particles):
        raise BeamMomentAssemblyError(
            "beam moments require unique source_sample_id values"
        )
    source_ids = set(particles_by_id)
    bootstrap_seed = (
        configuration.bootstrap_seed
        if configuration.bootstrap_seed is not None
        else simulation.random_seed
    )

    if configuration.reference == "final_state":
        trajectories_by_id = {
            trajectory.source_sample_id: trajectory for trajectory in trajectories
        }
        if len(trajectories_by_id) != len(trajectories):
            raise BeamMomentAssemblyError(
                "final-state beam moments require one trajectory per source particle"
            )
        if set(trajectories_by_id) != source_ids:
            raise BeamMomentAssemblyError(
                "final-state beam moments require a final state for every source particle"
            )
        ordered_ids = sorted(source_ids)
        selected_trajectories = [trajectories_by_id[value] for value in ordered_ids]
        times = np.asarray(
            [trajectory.times_s[-1] for trajectory in selected_trajectories],
            dtype=np.float64,
        )
        event_tolerance_s = si_value(
            simulation.solver.event_time_tolerance, "second"
        )
        if float(np.max(times) - np.min(times)) > event_tolerance_s:
            raise BeamMomentAssemblyError(
                "final-state beam moments require one common coordinate time; "
                "select an observation plane for differently terminated particles"
            )
        positions = np.asarray(
            [trajectory.positions_m[-1] for trajectory in selected_trajectories],
            dtype=np.float64,
        )
        momenta = np.asarray(
            [trajectory.momenta_kg_m_s[-1] for trajectory in selected_trajectories],
            dtype=np.float64,
        )
        reference = "particle_final_states_at_common_coordinate_time"
        reference_name = None
        coordinate_time_s = float(np.mean(times))
        excluded_ids: list[int] = []
    else:
        plane_name = configuration.observation_plane
        assert plane_name is not None
        selected_hits = [
            hit for hit in observation_hits if hit.component_name == plane_name
        ]
        hits_by_id: dict[int, ObservationHit] = {}
        for hit in selected_hits:
            if hit.particle_id not in source_ids:
                raise BeamMomentAssemblyError(
                    f"observation hit references unknown source particle {hit.particle_id}"
                )
            if hit.particle_id in hits_by_id:
                raise BeamMomentAssemblyError(
                    f"particle {hit.particle_id} crossed observation plane "
                    f"{plane_name!r} more than once; pass selection is required"
                )
            hits_by_id[hit.particle_id] = hit
        if len(hits_by_id) < 2:
            raise BeamMomentAssemblyError(
                f"observation-plane beam moments require at least two unique hits; "
                f"{plane_name!r} recorded {len(hits_by_id)}"
            )
        ordered_ids = sorted(hits_by_id)
        positions = np.asarray(
            [hits_by_id[value].position_m for value in ordered_ids], dtype=np.float64
        )
        momenta = np.asarray(
            [hits_by_id[value].momentum_kg_m_s for value in ordered_ids],
            dtype=np.float64,
        )
        reference = "observation_plane_crossings"
        reference_name = plane_name
        coordinate_time_s = None
        excluded_ids = sorted(source_ids - set(ordered_ids))

    selected_particles = [particles_by_id[value] for value in ordered_ids]
    masses = np.asarray(
        [si_value(particle.mass, "kilogram") for particle in selected_particles],
        dtype=np.float64,
    )
    if not np.all(masses == masses[0]):
        raise BeamMomentAssemblyError(
            "normalized beam emittance currently requires one common particle mass"
        )
    weights = np.asarray(
        [particle.weight for particle in selected_particles], dtype=np.float64
    )
    return compute_beam_moments_si(
        positions,
        momenta,
        weights=weights,
        mass_kg=float(masses[0]),
        reference=reference,
        reference_name=reference_name,
        coordinate_time_s=coordinate_time_s,
        coordinate_time_tolerance_s=(
            event_tolerance_s if reference == "particle_final_states_at_common_coordinate_time" else None
        ),
        source_sample_ids=ordered_ids,
        source_particle_count=len(particles),
        excluded_source_sample_ids=excluded_ids,
        bootstrap_resamples=configuration.bootstrap_resamples,
        bootstrap_seed=bootstrap_seed,
    )
