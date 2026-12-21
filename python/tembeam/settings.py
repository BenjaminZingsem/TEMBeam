"""Explicit physical-model, numerical, precision, and backend settings."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, field_validator, model_validator

from .base import StrictModel
from .loss_map import ComponentLossMapRequest
from .plane_current_density import PlaneCurrentDensityRequest
from .units import Length, Momentum, Time, u


NativePrecision = Literal["float64", "mixed_float32_fields", "float32"]


class Approximation(StrictModel):
    name: str = Field(min_length=1)
    justification: str = Field(min_length=1)
    validity_range: str = Field(min_length=1)
    estimated_error: str | None = None


class PrecisionSettings(StrictModel):
    profile: Literal["reference", "accurate", "balanced", "fast", "custom"] = "accurate"
    particle_dtype: Literal["float64", "float32"] = "float64"
    field_dtype: Literal["float64", "float32"] = "float64"
    time_dtype: Literal["float64"] = "float64"
    deterministic: bool = True
    relative_tolerance: float = Field(default=1e-10, gt=0.0)

    @model_validator(mode="before")
    @classmethod
    def named_profile_expands_to_visible_values(cls, value):
        if not isinstance(value, dict):
            return value
        expanded = dict(value)
        profile = expanded.get("profile", "accurate")
        defaults = {
            "reference": {
                "particle_dtype": "float64",
                "field_dtype": "float64",
                "relative_tolerance": 1e-12,
            },
            "accurate": {
                "particle_dtype": "float64",
                "field_dtype": "float64",
                "relative_tolerance": 1e-10,
            },
            "balanced": {
                "particle_dtype": "float64",
                "field_dtype": "float32",
                "relative_tolerance": 1e-7,
            },
            "fast": {
                "particle_dtype": "float32",
                "field_dtype": "float32",
                "relative_tolerance": 1e-5,
            },
        }.get(profile)
        if defaults is not None:
            for name, default in defaults.items():
                expanded.setdefault(name, default)
        return expanded

    @model_validator(mode="after")
    def profile_is_expanded_consistently(self) -> "PrecisionSettings":
        required_dtypes = {
            "reference": ("float64", "float64"),
            "accurate": ("float64", "float64"),
            "balanced": ("float64", "float32"),
            "fast": ("float32", "float32"),
        }
        required = required_dtypes.get(self.profile)
        if required is not None and (
            self.particle_dtype,
            self.field_dtype,
        ) != required:
            raise ValueError(
                f"{self.profile!r} profile requires particle_dtype={required[0]!r} "
                f"and field_dtype={required[1]!r}; use profile='custom' for other combinations"
            )
        return self

    def native_precision(self) -> NativePrecision:
        """Return the exact arithmetic contract required from a native backend."""

        combination = (self.particle_dtype, self.field_dtype)
        native_precision_by_dtype: dict[tuple[str, str], NativePrecision] = {
            ("float64", "float64"): "float64",
            ("float64", "float32"): "mixed_float32_fields",
            ("float32", "float32"): "float32",
        }
        try:
            return native_precision_by_dtype[combination]
        except KeyError as exc:
            raise ValueError(
                "native execution does not support float32 particle state with float64 fields"
            ) from exc


class BackendSettings(StrictModel):
    requested: Literal["auto", "python_reference", "native_cpu", "gpu"] = "auto"
    device_index: int = Field(default=0, ge=0)


class PhysicsSettings(StrictModel):
    relativistic: bool = True
    space_charge: Literal[
        "none", "direct_nbody", "electrostatic_pic", "electromagnetic_pic", "envelope"
    ] = "none"
    quantum_coherence: Literal["none", "phase", "coherent_modes", "wigner"] = "none"
    spin: bool = False


class QuantumProbe(StrictModel):
    """A requested quantum/coherence product on a named observation plane."""

    plane: str = Field(min_length=1)
    observables: list[
        Literal[
            "phase",
            "intensity",
            "mutual_coherence",
            "complex_degree_of_coherence",
            "coherent_mode_weights",
            "visibility",
        ]
    ] = Field(min_length=1)
    reference_phase: Literal["source", "plane_mean", "explicit"] = "source"
    unwrap_phase: bool = False

    @field_validator("observables")
    @classmethod
    def observables_are_unique(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("quantum-probe observables must be unique")
        return value


class BeamMomentSettings(StrictModel):
    """Reference surface and finite-sample uncertainty controls for beam moments."""

    reference: Literal["final_state", "observation_plane"] = "final_state"
    observation_plane: str | None = Field(default=None, min_length=1)
    bootstrap_resamples: int = Field(default=0, ge=0)
    bootstrap_seed: int | None = Field(default=None, ge=0, le=2**64 - 1)

    @model_validator(mode="after")
    def reference_and_bootstrap_are_unambiguous(self) -> "BeamMomentSettings":
        if self.reference == "observation_plane" and self.observation_plane is None:
            raise ValueError("observation-plane beam moments require observation_plane")
        if self.reference == "final_state" and self.observation_plane is not None:
            raise ValueError("final-state beam moments cannot name an observation plane")
        if 0 < self.bootstrap_resamples < 20:
            raise ValueError("bootstrap_resamples must be zero or at least 20")
        if self.bootstrap_resamples == 0 and self.bootstrap_seed is not None:
            raise ValueError("bootstrap_seed requires bootstrap_resamples > 0")
        return self


class OutputSettings(StrictModel):
    particle_trajectories: bool = True
    final_particle_state: bool = True
    beam_moments: bool = False
    beam_moment_settings: BeamMomentSettings = Field(default_factory=BeamMomentSettings)
    loss_events: bool = True
    aperture_intersection_events: bool = False
    component_loss_maps: list[ComponentLossMapRequest] = Field(default_factory=list)
    quantum_probes: list[QuantumProbe] = Field(default_factory=list)
    plane_current_density_maps: list[PlaneCurrentDensityRequest] = Field(
        default_factory=list
    )

    @field_validator("plane_current_density_maps")
    @classmethod
    def current_density_request_names_are_unique(
        cls, value: list[PlaneCurrentDensityRequest]
    ) -> list[PlaneCurrentDensityRequest]:
        names = [request.name for request in value]
        if len(names) != len(set(names)):
            raise ValueError("plane-current-density request names must be unique")
        return value

    @field_validator("component_loss_maps")
    @classmethod
    def component_loss_map_request_names_are_unique(
        cls, value: list[ComponentLossMapRequest]
    ) -> list[ComponentLossMapRequest]:
        names = [request.name for request in value]
        if len(names) != len(set(names)):
            raise ValueError("component-loss-map request names must be unique")
        return value


class CheckpointReference(StrictModel):
    uri: str = Field(min_length=1)
    checksum_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    schema_version: str = Field(min_length=1)


class CheckpointSettings(StrictModel):
    enabled: bool = False
    every_steps: int | None = Field(default=None, gt=0)
    every_wall_time: Time | None = None
    output_uri: str | None = Field(default=None, min_length=1)
    retain_last: int = Field(default=2, ge=1)
    resume_from: CheckpointReference | None = None

    @model_validator(mode="after")
    def enabled_checkpointing_is_scheduled(self) -> "CheckpointSettings":
        if self.every_wall_time is not None and self.every_wall_time.to("second").magnitude <= 0.0:
            raise ValueError("checkpoint wall-time interval must be positive")
        if self.enabled and self.every_steps is None and self.every_wall_time is None:
            raise ValueError("enabled checkpointing requires a step or wall-time interval")
        if self.enabled and self.output_uri is None:
            raise ValueError("enabled checkpointing requires output_uri")
        return self


class ProgressSettings(StrictModel):
    enabled: bool = False
    every_steps: int = Field(default=1000, gt=0)
    phases: list[
        Literal[
            "initialization",
            "field_setup",
            "generation",
            "advance",
            "collective",
            "quantum",
            "diagnostic",
            "checkpoint",
            "output",
        ]
    ] = Field(
        default_factory=lambda: [
            "initialization",
            "field_setup",
            "generation",
            "advance",
            "diagnostic",
            "output",
        ]
    )
    include_convergence: bool = True
    include_resource_usage: bool = True

    @field_validator("phases")
    @classmethod
    def phases_are_unique(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("progress phases cannot be empty")
        if len(value) != len(set(value)):
            raise ValueError("progress phases must be unique")
        return value


class RuntimeSettings(StrictModel):
    checkpoint: CheckpointSettings = Field(default_factory=CheckpointSettings)
    progress: ProgressSettings = Field(default_factory=ProgressSettings)
    cancellation: Literal["cooperative"] = "cooperative"


class AuthoringProvenance(StrictModel):
    """Records which user-facing interface authored or exported the scene."""

    interface: Literal["python_script", "gui", "service", "imported_json"] = "python_script"
    application: str = Field(default="tembeam", min_length=1)
    application_version: str = Field(default="0.3.0", min_length=1)
    source_uri: str | None = Field(default=None, min_length=1)
    exported_script_uri: str | None = Field(default=None, min_length=1)
    parent_scene_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    notes: str | None = Field(default=None, min_length=1)


class AdaptiveStepSettings(StrictModel):
    """Strict local step-doubling controller configuration.

    The controller is disabled by default. Its tolerances control a local
    Richardson estimate; they are not a global trajectory-error claim.
    """

    enabled: bool = False
    position_absolute_tolerance: Length = Field(default_factory=lambda: 1.0e-12 * u.m)
    momentum_absolute_tolerance: Momentum = Field(
        default_factory=lambda: 1.0e-28 * u.kg * u.m / u.s
    )
    relative_tolerance: float = Field(default=1.0e-6, gt=0.0)
    minimum_step: Time = Field(default_factory=lambda: 1.0e-18 * u.s)
    maximum_step: Time = Field(default_factory=lambda: 1.0e-12 * u.s)
    safety_factor: float = Field(default=0.9, gt=0.0, le=1.0)
    minimum_factor: float = Field(default=0.2, gt=0.0, lt=1.0)
    maximum_factor: float = Field(default=5.0, gt=1.0)
    rejection_limit: int = Field(default=16, ge=1)

    @model_validator(mode="after")
    def bounds_are_consistent(self) -> "AdaptiveStepSettings":
        if self.position_absolute_tolerance.to("meter").magnitude <= 0.0:
            raise ValueError("adaptive position_absolute_tolerance must be positive")
        if self.momentum_absolute_tolerance.to("kilogram * meter / second").magnitude <= 0.0:
            raise ValueError("adaptive momentum_absolute_tolerance must be positive")
        if self.minimum_step.to("second").magnitude <= 0.0:
            raise ValueError("adaptive minimum_step must be positive")
        if self.maximum_step.to("second").magnitude < self.minimum_step.to("second").magnitude:
            raise ValueError("adaptive maximum_step must be greater than or equal to minimum_step")
        return self


class SolverSettings(StrictModel):
    integrator: Literal["relativistic_boris", "higuera_cary"] = "relativistic_boris"
    time_step: Time = Field(default_factory=lambda: 1.0e-15 * u.s)
    max_steps: int = Field(default=1_000_000, gt=0)
    event_time_tolerance: Time = Field(default_factory=lambda: 1.0e-18 * u.s)
    event_max_iterations: int = Field(default=64, ge=8)
    solid_event_subdivisions: int = Field(default=64, ge=4)
    solid_event_spatial_tolerance_floor: Length = Field(default_factory=lambda: 0.0 * u.m)
    adaptive: AdaptiveStepSettings = Field(default_factory=AdaptiveStepSettings)

    @model_validator(mode="after")
    def time_controls_are_positive(self) -> "SolverSettings":
        if self.time_step.to("second").magnitude <= 0.0:
            raise ValueError("solver time_step must be positive")
        if self.event_time_tolerance.to("second").magnitude <= 0.0:
            raise ValueError("event_time_tolerance must be positive")
        if self.solid_event_spatial_tolerance_floor.to("meter").magnitude < 0.0:
            raise ValueError("solid_event_spatial_tolerance_floor cannot be negative")
        if self.adaptive.enabled:
            configured_step = self.time_step.to("second").magnitude
            if configured_step < self.adaptive.minimum_step.to("second").magnitude:
                raise ValueError("adaptive time_step must be greater than or equal to minimum_step")
            if configured_step > self.adaptive.maximum_step.to("second").magnitude:
                raise ValueError("adaptive time_step must be less than or equal to maximum_step")
        return self
