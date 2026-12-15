"""Executable surface and bounded finite-solid event helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .components import Aperture, ObservationPlane, SolidBoundary
from .units import si_value


GeometryComponent = Aperture | ObservationPlane
AdvanceFraction = Callable[[float], tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class LocatedPlaneCrossing:
    elapsed_s: float
    position_m: np.ndarray
    momentum_kg_m_s: np.ndarray
    local_position_m: np.ndarray
    tolerance_met: bool


@dataclass(frozen=True)
class LocatedSolidEntry:
    elapsed_s: float
    position_m: np.ndarray
    momentum_kg_m_s: np.ndarray
    local_position_m: np.ndarray
    tolerance_met: bool
    spatial_tolerance_m: float
    subdivisions: int


def is_executable_geometry_component(component) -> bool:
    if isinstance(component, ObservationPlane):
        # The rigid transform supplies arbitrary orientation. Restrict the
        # local normal until a tangent-basis convention exists for non-default
        # normals and rectangular extents.
        return component.normal == (0.0, 0.0, 1.0)
    if isinstance(component, Aperture):
        return component.shape != "custom" and si_value(component.thickness, "meter") == 0.0
    if isinstance(component, SolidBoundary):
        return True
    return False


def solid_signed_distance_local_m(component: SolidBoundary, local_position_m) -> float:
    """Return a standard SDF: negative inside, zero on, positive outside."""

    local = np.asarray(local_position_m, dtype=np.float64)
    if local.shape != (3,) or not np.all(np.isfinite(local)):
        raise ValueError("local_position_m must be a finite three-vector")
    geometry = component.geometry
    if geometry.type == "box":
        half_extent = np.asarray(
            [si_value(value, "meter") for value in geometry.half_extent],
            dtype=np.float64,
        )
        offset = np.abs(local) - half_extent
        outside = float(np.linalg.norm(np.maximum(offset, 0.0)))
        inside = min(float(np.max(offset)), 0.0)
        return outside + inside
    radius_m = si_value(geometry.radius, "meter")
    half_length_m = si_value(geometry.half_length, "meter")
    offset = np.asarray(
        (float(np.hypot(local[0], local[1])) - radius_m, abs(float(local[2])) - half_length_m),
        dtype=np.float64,
    )
    outside = float(np.linalg.norm(np.maximum(offset, 0.0)))
    inside = min(float(np.max(offset)), 0.0)
    return outside + inside


def solid_signed_distance_m(component: SolidBoundary, global_position_m) -> float:
    return solid_signed_distance_local_m(
        component, component.transform.global_to_local_point_si(global_position_m)
    )


def solid_contains_local(
    component: SolidBoundary, local_position_m, *, spatial_tolerance_m: float = 0.0
) -> bool:
    """Return closed-volume ownership within a nonnegative spatial tolerance."""

    if not np.isfinite(spatial_tolerance_m) or spatial_tolerance_m < 0.0:
        raise ValueError("spatial_tolerance_m must be finite and nonnegative")
    return solid_signed_distance_local_m(component, local_position_m) <= spatial_tolerance_m


def solid_contains(
    component: SolidBoundary, global_position_m, *, spatial_tolerance_m: float = 0.0
) -> bool:
    return solid_contains_local(
        component,
        component.transform.global_to_local_point_si(global_position_m),
        spatial_tolerance_m=spatial_tolerance_m,
    )


def _solid_characteristic_length_m(component: SolidBoundary) -> float:
    geometry = component.geometry
    if geometry.type == "box":
        return max(si_value(value, "meter") for value in geometry.half_extent)
    return max(
        si_value(geometry.radius, "meter"),
        si_value(geometry.half_length, "meter"),
    )


def locate_first_solid_entry(
    *,
    component: SolidBoundary,
    position_before_m: np.ndarray,
    momentum_before_kg_m_s: np.ndarray,
    position_after_m: np.ndarray,
    momentum_after_kg_m_s: np.ndarray,
    dt_s: float,
    advance_fraction: AdvanceFraction,
    time_tolerance_s: float,
    spatial_tolerance_floor_m: float,
    max_iterations: int,
    subdivisions: int,
) -> LocatedSolidEntry | None:
    """Locate the first resolved material entry on one accepted trajectory.

    The accepted trajectory is uniformly sampled at the declared bounded
    ``subdivisions`` count.  This exposes same-endpoint-sign entry/exit pairs
    whenever at least one sample reaches the strict interior.  The first such
    bracket is refined by bisection.  Tangent contact without strict interior
    penetration is deliberately not an entry.

    The spatial tolerance is ``max(user floor, sampled maximum secant speed *
    time tolerance, floating-point local-coordinate floor)``.  A sampled
    penetration beyond that tolerance establishes a real entry rather than a
    tangent. The preceding outside-to-inside zero-distance bracket is then
    located, and the returned state is its first post-entry endpoint.
    """

    if not np.isfinite(dt_s) or dt_s <= 0.0:
        raise ValueError("solid-entry dt_s must be finite and positive")
    if not np.isfinite(time_tolerance_s) or time_tolerance_s <= 0.0:
        raise ValueError("solid-entry time_tolerance_s must be finite and positive")
    if not np.isfinite(spatial_tolerance_floor_m) or spatial_tolerance_floor_m < 0.0:
        raise ValueError("solid-entry spatial tolerance floor must be finite and nonnegative")
    if subdivisions < 4:
        raise ValueError("solid-entry subdivisions must be at least four")

    times = np.linspace(0.0, float(dt_s), subdivisions + 1, dtype=np.float64)
    positions = [np.asarray(position_before_m, dtype=np.float64)]
    momenta = [np.asarray(momentum_before_kg_m_s, dtype=np.float64)]
    for index in range(1, subdivisions):
        position, momentum = advance_fraction(float(times[index]))
        positions.append(np.asarray(position, dtype=np.float64))
        momenta.append(np.asarray(momentum, dtype=np.float64))
    positions.append(np.asarray(position_after_m, dtype=np.float64))
    momenta.append(np.asarray(momentum_after_kg_m_s, dtype=np.float64))
    if any(
        position.shape != (3,)
        or momentum.shape != (3,)
        or not np.all(np.isfinite(position))
        or not np.all(np.isfinite(momentum))
        for position, momentum in zip(positions, momenta, strict=True)
    ):
        raise ValueError("solid-entry trajectory samples must be finite three-vector states")

    local_positions = [
        component.transform.global_to_local_point_si(position) for position in positions
    ]
    distances = np.asarray(
        [solid_signed_distance_local_m(component, local) for local in local_positions],
        dtype=np.float64,
    )
    sample_dt_s = dt_s / subdivisions
    maximum_secant_speed_m_s = max(
        float(np.linalg.norm(positions[index + 1] - positions[index])) / sample_dt_s
        for index in range(subdivisions)
    )
    local_scale_m = max(
        _solid_characteristic_length_m(component),
        max(float(np.max(np.abs(local))) for local in local_positions),
        np.finfo(np.float64).tiny,
    )
    roundoff_floor_m = 64.0 * np.finfo(np.float64).eps * local_scale_m
    spatial_tolerance_m = max(
        spatial_tolerance_floor_m,
        maximum_secant_speed_m_s * time_tolerance_s,
        roundoff_floor_m,
    )

    if distances[0] <= 0.0:
        return LocatedSolidEntry(
            elapsed_s=0.0,
            position_m=positions[0],
            momentum_kg_m_s=momenta[0],
            local_position_m=local_positions[0],
            tolerance_met=True,
            spatial_tolerance_m=spatial_tolerance_m,
            subdivisions=subdivisions,
        )

    assured_interior = distances + spatial_tolerance_m < 0.0
    interior_indices = np.flatnonzero(assured_interior)
    if not len(interior_indices):
        return None
    high_index = int(interior_indices[0])
    outside_indices = np.flatnonzero(distances[:high_index] >= 0.0)
    if not len(outside_indices):
        raise RuntimeError("solid-entry interior sample has no preceding outside bracket")
    low_index = int(outside_indices[-1])
    low_t = float(times[low_index])
    high_t = float(times[high_index])
    high_position = positions[high_index]
    high_momentum = momenta[high_index]

    for _ in range(max_iterations):
        if high_t - low_t <= time_tolerance_s:
            break
        mid_t = 0.5 * (low_t + high_t)
        mid_position, mid_momentum = advance_fraction(mid_t)
        mid_position = np.asarray(mid_position, dtype=np.float64)
        mid_momentum = np.asarray(mid_momentum, dtype=np.float64)
        mid_distance = solid_signed_distance_m(component, mid_position)
        if mid_distance < 0.0:
            high_t = mid_t
            high_position = mid_position
            high_momentum = mid_momentum
        else:
            low_t = mid_t

    return LocatedSolidEntry(
        elapsed_s=high_t,
        position_m=high_position,
        momentum_kg_m_s=high_momentum,
        local_position_m=component.transform.global_to_local_point_si(high_position),
        tolerance_met=high_t - low_t <= time_tolerance_s,
        spatial_tolerance_m=spatial_tolerance_m,
        subdivisions=subdivisions,
    )


def plane_signed_distance_m(component: GeometryComponent, global_position_m) -> float:
    """Return local z; component planes are the local ``z = 0`` surface."""

    return float(component.transform.global_to_local_point_si(global_position_m)[2])


def has_oriented_plane_crossing(
    component: GeometryComponent, start_position_m, end_position_m
) -> bool:
    """Detect a strict sign bracket, including arrival exactly at the plane.

    A segment beginning on the plane is suppressed. This prevents duplicate
    hits after a located event and gives deterministic grazing semantics.
    """

    start = plane_signed_distance_m(component, start_position_m)
    end = plane_signed_distance_m(component, end_position_m)
    if start == 0.0:
        return False
    return end == 0.0 or (start < 0.0 < end) or (end < 0.0 < start)


def locate_oriented_plane_crossing(
    *,
    component: GeometryComponent,
    position_before_m: np.ndarray,
    momentum_before_kg_m_s: np.ndarray,
    position_after_m: np.ndarray,
    momentum_after_kg_m_s: np.ndarray,
    dt_s: float,
    advance_fraction: AdvanceFraction,
    time_tolerance_s: float,
    max_iterations: int,
) -> LocatedPlaneCrossing:
    """Locate the first bracketed plane crossing and return the post-crossing state."""

    if not has_oriented_plane_crossing(component, position_before_m, position_after_m):
        raise ValueError("oriented-plane locator requires a sign-changing bracket")
    low_t, high_t = 0.0, float(dt_s)
    low_position = np.asarray(position_before_m, dtype=np.float64)
    low_momentum = np.asarray(momentum_before_kg_m_s, dtype=np.float64)
    high_position = np.asarray(position_after_m, dtype=np.float64)
    high_momentum = np.asarray(momentum_after_kg_m_s, dtype=np.float64)
    low_distance = plane_signed_distance_m(component, low_position)
    high_distance = plane_signed_distance_m(component, high_position)

    if high_distance == 0.0:
        return LocatedPlaneCrossing(
            elapsed_s=high_t,
            position_m=high_position,
            momentum_kg_m_s=high_momentum,
            local_position_m=component.transform.global_to_local_point_si(high_position),
            tolerance_met=True,
        )

    for _ in range(max_iterations):
        if high_t - low_t <= time_tolerance_s:
            break
        mid_t = 0.5 * (low_t + high_t)
        mid_position, mid_momentum = advance_fraction(mid_t)
        mid_distance = plane_signed_distance_m(component, mid_position)
        if mid_distance == 0.0:
            return LocatedPlaneCrossing(
                elapsed_s=mid_t,
                position_m=np.asarray(mid_position, dtype=np.float64),
                momentum_kg_m_s=np.asarray(mid_momentum, dtype=np.float64),
                local_position_m=component.transform.global_to_local_point_si(mid_position),
                tolerance_met=True,
            )
        if (mid_distance > 0.0) == (low_distance > 0.0):
            low_t = mid_t
            low_position = np.asarray(mid_position, dtype=np.float64)
            low_momentum = np.asarray(mid_momentum, dtype=np.float64)
            low_distance = mid_distance
        else:
            high_t = mid_t
            high_position = np.asarray(mid_position, dtype=np.float64)
            high_momentum = np.asarray(mid_momentum, dtype=np.float64)
            high_distance = mid_distance

    del low_position, low_momentum, high_distance
    # The high endpoint is always on the post-crossing side. Choosing it makes
    # forward progress and duplicate suppression deterministic when consuming
    # the remainder of the accepted outer step.
    return LocatedPlaneCrossing(
        elapsed_s=high_t,
        position_m=high_position,
        momentum_kg_m_s=high_momentum,
        local_position_m=component.transform.global_to_local_point_si(high_position),
        tolerance_met=high_t - low_t <= time_tolerance_s,
    )


def observation_contains_local(component: ObservationPlane, local_position_m) -> bool:
    local = np.asarray(local_position_m, dtype=np.float64)
    half_x, half_y = (si_value(value, "meter") for value in component.half_extent)
    return bool(abs(float(local[0])) <= half_x and abs(float(local[1])) <= half_y)


def aperture_transmits_local(component: Aperture, local_position_m) -> bool:
    """Return whether a point lies in the closed aperture opening."""

    if component.shape == "custom":
        raise ValueError("custom aperture geometry is not executable")
    if si_value(component.thickness, "meter") != 0.0:
        raise ValueError("nonzero-thickness apertures require an executable solid model")
    local = np.asarray(local_position_m, dtype=np.float64)
    x, y = float(local[0]), float(local[1])
    first, second = (si_value(value, "meter") for value in component.opening)
    if component.shape == "circular":
        return x * x + y * y <= first * first
    if component.shape == "rectangular":
        return abs(x) <= first and abs(y) <= second
    radius = float(np.hypot(x, y))
    return first <= radius <= second
