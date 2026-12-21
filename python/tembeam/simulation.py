"""Authoritative Python scene model and execution entry point."""

from __future__ import annotations

import json
import math
import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, ValidationError, field_validator, model_validator

from .backend import run_native, select_backend
from .base import StrictModel
from .biprism_fields import IdealCoaxialBiprismField
from .component_compiler import compile_component_field_program
from .components import (
    Aperture,
    ComponentModel,
    MagneticDeflector,
    ObservationPlane,
    PhysicalComponent,
    SolidBoundary,
)
from .domains import TrackingDomain
from .fields import (
    FieldModel,
    GaussianElectrostaticRoundLensField,
    GlaserRoundLensField,
    IdealParallelPlateGapField,
    RectilinearFieldMap,
    UniformField,
)
from .geometry import is_executable_geometry_component
from .migrations import (
    SCENE_1_0_TO_1_1_MIGRATION,
    SCHEMA_VERSION_1_0,
    SCHEMA_VERSION_1_1,
    SchemaMigrationRecord,
    migrate_scene_payload,
)
from .multipoles import IdealMagneticMultipoleField
from .reports import CalibrationResponseUncertainty, RegimeCheck, ValidityReport
from .response_models import ResponseModel, StaticDipoleStrengthCalibration
from .settings import (
    Approximation,
    AuthoringProvenance,
    BackendSettings,
    OutputSettings,
    PhysicsSettings,
    PrecisionSettings,
    RuntimeSettings,
    SolverSettings,
)
from .sources import (
    ColdFEG,
    ContinuousBeamRepresentation,
    FiniteEnsembleRepresentation,
    ParticleSource,
    PulsedBunchRepresentation,
)
from .stop import StopCondition, contains_exit_domain, contains_unexecutable_exit_conjunction
from .units import si_value
from .waveforms import Constant


class CoordinateConvention(StrictModel):
    handedness: Literal["right_handed"] = "right_handed"
    axes: Literal["global_cartesian_xyz"] = "global_cartesian_xyz"
    optical_axis: Literal["positive_z"] = "positive_z"
    momentum_convention: Literal["kinetic"] = "kinetic"
    time_origin: str = "source-defined global coordinate time t=0"


class Simulation(StrictModel):
    schema_version: Literal["1.1"] = "1.1"
    schema_migrations: list[SchemaMigrationRecord] = Field(default_factory=list)
    name: str = Field(min_length=1)
    coordinate_convention: CoordinateConvention = Field(default_factory=CoordinateConvention)
    precision: PrecisionSettings = Field(default_factory=PrecisionSettings)
    backend: BackendSettings = Field(default_factory=BackendSettings)
    physics: PhysicsSettings = Field(default_factory=PhysicsSettings)
    solver: SolverSettings = Field(default_factory=SolverSettings)
    approximations: list[Approximation] = Field(default_factory=list)
    source: ParticleSource | None = None
    fields: list[FieldModel] = Field(default_factory=list)
    components: list[ComponentModel] = Field(default_factory=list)
    response_models: list[ResponseModel] = Field(default_factory=list)
    outputs: OutputSettings = Field(default_factory=OutputSettings)
    runtime: RuntimeSettings = Field(default_factory=RuntimeSettings)
    authoring_provenance: AuthoringProvenance = Field(default_factory=AuthoringProvenance)
    tracking_domain: TrackingDomain | None = None
    stop_when: StopCondition | None = None
    random_seed: int = Field(default=0, ge=0, le=2**64 - 1)
    software_commit: str | None = Field(default_factory=lambda: os.getenv("TEMBEAM_COMMIT"))

    @field_validator("schema_migrations")
    @classmethod
    def schema_migration_history_is_canonical(
        cls, value: list[SchemaMigrationRecord]
    ) -> list[SchemaMigrationRecord]:
        if not value:
            return value
        if len(value) != 1:
            raise ValueError("scene schema_migrations must contain at most one known migration")
        record = value[0]
        if (
            record.name != SCENE_1_0_TO_1_1_MIGRATION
            or record.source_schema_version != SCHEMA_VERSION_1_0
            or record.target_schema_version != SCHEMA_VERSION_1_1
        ):
            raise ValueError("scene schema_migrations contains an unknown migration record")
        return value

    @field_validator("precision", mode="before")
    @classmethod
    def expand_precision_shorthand(cls, value):
        if value == "float64":
            return {"profile": "accurate", "particle_dtype": "float64", "field_dtype": "float64"}
        if isinstance(value, str) and value in {"reference", "accurate", "balanced", "fast"}:
            if value in {"reference", "accurate"}:
                return {"profile": value, "particle_dtype": "float64", "field_dtype": "float64"}
            return {"profile": value}
        return value

    @field_validator("backend", mode="before")
    @classmethod
    def expand_backend_shorthand(cls, value):
        return {"requested": value} if isinstance(value, str) else value

    @model_validator(mode="after")
    def configuration_is_internally_consistent(self) -> "Simulation":
        if self.stop_when is not None and contains_exit_domain(self.stop_when) and self.tracking_domain is None:
            raise ValueError("ExitDomain stopping requires an explicit tracking_domain")
        if self.stop_when is not None and contains_unexecutable_exit_conjunction(self.stop_when):
            raise ValueError(
                "all_of cannot combine ExitDomain with other conditions while domain exit "
                "removes the particle; use any_of or a supported simulation-level condition"
            )
        reduced_precision = self.precision.particle_dtype != "float64" or self.precision.field_dtype != "float64"
        if reduced_precision and not any(item.name == "reduced_precision" for item in self.approximations):
            raise ValueError("reduced precision requires an explicit 'reduced_precision' approximation record")
        automatic_approximation_names = {
            "finite_plane_current_density_binning",
            "finite_component_loss_binning",
        }
        reserved = {
            item.name for item in self.approximations
        } & automatic_approximation_names
        if reserved:
            raise ValueError(
                "diagnostic approximation names are runtime-owned and cannot be declared "
                f"manually: {sorted(reserved)!r}"
            )
        field_names = [field.name for field in self.fields]
        if len(field_names) != len(set(field_names)):
            raise ValueError("field names must be unique")
        component_names = [component.name for component in self.components]
        if len(component_names) != len(set(component_names)):
            raise ValueError("component names must be unique")
        response_model_names = [model.name for model in self.response_models]
        if len(response_model_names) != len(set(response_model_names)):
            raise ValueError("response model names must be unique")
        declared_fields = set(field_names)
        for component in self.components:
            missing = set(component.field_references) - declared_fields
            if missing:
                raise ValueError(
                    f"component {component.name!r} references unknown fields: {sorted(missing)!r}"
                )
        self._validate_static_dipole_strength_response_models()
        plane_names = {
            component.name for component in self.components if isinstance(component, ObservationPlane)
        }
        missing_planes = {probe.plane for probe in self.outputs.quantum_probes} - plane_names
        if missing_planes:
            raise ValueError(
                f"quantum probes reference unknown observation planes: {sorted(missing_planes)!r}"
            )
        enabled_plane_names = {
            component.name
            for component in self.components
            if isinstance(component, ObservationPlane) and component.enabled
        }
        missing_current_density_planes = {
            request.observation_plane
            for request in self.outputs.plane_current_density_maps
        } - enabled_plane_names
        if missing_current_density_planes:
            raise ValueError(
                "plane-current-density maps reference unknown or disabled observation "
                f"planes: {sorted(missing_current_density_planes)!r}"
            )
        enabled_loss_map_target_names = {
            component.name
            for component in self.components
            if isinstance(component, Aperture)
            and component.enabled
            and is_executable_geometry_component(component)
        }
        missing_loss_map_components = {
            request.target_component for request in self.outputs.component_loss_maps
        } - enabled_loss_map_target_names
        if missing_loss_map_components:
            raise ValueError(
                "component-loss maps reference unknown, disabled, or non-executable "
                "planar aperture "
                f"components: {sorted(missing_loss_map_components)!r}"
            )
        if self.outputs.component_loss_maps and not self.outputs.loss_events:
            raise ValueError(
                "component-loss maps require loss_events so the derived product remains auditable"
            )
        if self.outputs.quantum_probes and self.physics.quantum_coherence == "none":
            raise ValueError("quantum probes require a selected quantum_coherence model")
        if (
            self.outputs.beam_moments
            and self.outputs.beam_moment_settings.reference == "observation_plane"
            and self.outputs.beam_moment_settings.observation_plane not in plane_names
        ):
            raise ValueError("beam moments reference an unknown observation plane")
        return self

    def _validate_static_dipole_strength_response_models(self) -> None:
        """Resolve and validate the first narrow, static calibration contract."""

        models_by_name = {model.name: model for model in self.response_models}
        components_by_name = {component.name: component for component in self.components}
        fields_by_name = {field.name: field for field in self.fields}

        for component in self.components:
            reference = component.response_map_reference
            if reference is None:
                continue
            if reference not in models_by_name:
                raise ValueError(
                    f"component {component.name!r} references unknown response model "
                    f"{reference!r}"
                )

        for response_model in self.response_models:
            if not isinstance(response_model, StaticDipoleStrengthCalibration):
                raise ValueError(
                    f"unsupported response model type {type(response_model).__name__!r}"
                )
            component = components_by_name.get(response_model.component_reference)
            if component is None:
                raise ValueError(
                    f"response model {response_model.name!r} references unknown component "
                    f"{response_model.component_reference!r}"
                )
            if not isinstance(component, MagneticDeflector):
                raise ValueError(
                    "static dipole strength calibration requires a MagneticDeflector component"
                )
            if component.response_map_reference != response_model.name:
                raise ValueError(
                    f"response model {response_model.name!r} and component "
                    "response_map_reference must resolve bidirectionally"
                )
            if component.field_references != [response_model.field_reference]:
                raise ValueError(
                    "static dipole strength calibration requires exactly one component "
                    "field_reference matching its field_reference"
                )

            field = fields_by_name.get(response_model.field_reference)
            if field is None:
                raise ValueError(
                    f"response model {response_model.name!r} references unknown field "
                    f"{response_model.field_reference!r}"
                )
            if not isinstance(field, IdealMagneticMultipoleField) or field.order != 1:
                raise ValueError(
                    "static dipole strength calibration requires an order-1 "
                    "IdealMagneticMultipoleField"
                )
            if field.field_coordinate_frame != "global":
                raise ValueError(
                    "static dipole strength calibration requires a global field anchor"
                )

            reference_current_a = si_value(
                response_model.reference_training_current, "ampere"
            )
            reference_observation = next(
                observation
                for observation in response_model.training_observations
                if math.isclose(
                    si_value(observation.current, "ampere"),
                    reference_current_a,
                    rel_tol=1.0e-12,
                    abs_tol=1.0e-15,
                )
            )
            reference_strength_t = si_value(reference_observation.strength, "tesla")
            if not math.isclose(
                field.strength_si(),
                reference_strength_t,
                rel_tol=1.0e-12,
                abs_tol=1.0e-15,
            ):
                raise ValueError(
                    "canonical dipole field strength must equal the reference training "
                    "observation strength"
                )

            if not isinstance(component.current, Constant):
                raise ValueError(
                    "static dipole strength calibration requires a Constant component current"
                )
            if component.current.uncertainty is None:
                raise ValueError(
                    "static dipole strength calibration requires current uncertainty"
                )
            current_a = float(component.current.value.quantity().to("ampere").magnitude)
            uncertainty_a = float(
                component.current.uncertainty.standard_deviation.quantity()
                .to("ampere")
                .magnitude
            )
            if uncertainty_a <= 0.0:
                raise ValueError(
                    "static dipole strength calibration current uncertainty must be positive"
                )
            response_model.training_interval_index_for_closed_current_si(current_a)
            query_lower_a = current_a - 3.0 * uncertainty_a
            query_upper_a = current_a + 3.0 * uncertainty_a
            training_currents_a = [
                si_value(observation.current, "ampere")
                for observation in response_model.training_observations
            ]
            if not any(
                lower <= query_lower_a and query_upper_a <= upper
                for lower, upper in zip(
                    training_currents_a, training_currents_a[1:], strict=False
                )
            ):
                raise ValueError(
                    "component current plus or minus three standard uncertainties must "
                    "remain inside one validated interpolation interval"
                )

    def add(self, model: FieldModel | ComponentModel) -> "Simulation":
        if isinstance(
            model,
            (
                UniformField,
                GlaserRoundLensField,
                GaussianElectrostaticRoundLensField,
                IdealCoaxialBiprismField,
                IdealParallelPlateGapField,
                IdealMagneticMultipoleField,
                RectilinearFieldMap,
            ),
        ):
            if any(existing.name == model.name for existing in self.fields):
                raise ValueError(f"field name {model.name!r} is already declared")
            self.fields.append(model)
            return self
        if isinstance(model, PhysicalComponent):
            if any(existing.name == model.name for existing in self.components):
                raise ValueError(f"component name {model.name!r} is already declared")
            missing = set(model.field_references) - {field.name for field in self.fields}
            if missing:
                raise ValueError(
                    f"component {model.name!r} references unknown fields: {sorted(missing)!r}"
                )
            self.components.append(model)
            return self
        raise TypeError("Simulation.add accepts canonical field or physical-component models")

    def validate_configuration(self) -> ValidityReport:
        warnings: list[str] = []
        compiled_component_names: set[str] = set()
        calibration_response_uncertainties: list[CalibrationResponseUncertainty] = []
        try:
            # Public collections remain ergonomic mutable lists. Revalidate a
            # canonical snapshot before execution so in-place mutation cannot
            # bypass whole-scene names, references, units, or precision rules.
            type(self).model_validate(self.model_dump(mode="python"))
        except ValidationError as exc:
            canonical_integrity = RegimeCheck(
                name="canonical_scene_integrity",
                passed=False,
                detail=f"current in-memory scene fails canonical revalidation: {exc}",
            )
        else:
            canonical_integrity = RegimeCheck(
                name="canonical_scene_integrity",
                passed=True,
                detail="current in-memory scene passes canonical whole-model revalidation",
            )
        try:
            component_field_program = compile_component_field_program(
                fields=self.fields,
                components=self.components,
                response_models=self.response_models,
            )
        except (OSError, TypeError, ValueError) as exc:
            component_field_bindings = RegimeCheck(
                name="implemented_component_field_bindings",
                passed=False,
                detail=f"component-to-field compilation failed: {exc}",
            )
        else:
            compiled_component_names = {
                binding.component_name for binding in component_field_program.bindings
            }
            calibration_response_uncertainties = [
                CalibrationResponseUncertainty(
                    response_model_reference=response.response_model_reference,
                    calibration_identifier=response.calibration_identifier,
                    component_name=binding.component_name,
                    field_name=binding.field_name,
                    applied_current_a=response.applied_current_a,
                    applied_current_standard_uncertainty_a=(
                        response.applied_current_standard_uncertainty_a
                    ),
                    applied_strength_t=response.applied_strength_t,
                    applied_strength_standard_uncertainty_t=(
                        response.applied_strength_standard_uncertainty_t
                    ),
                    empirical_maximum_absolute_holdout_residual_t=(
                        response.empirical_maximum_absolute_holdout_residual_t
                    ),
                    empirical_maximum_standardized_holdout_residual=(
                        response.empirical_maximum_standardized_holdout_residual
                    ),
                )
                for binding in component_field_program.bindings
                if (response := binding.static_dipole_strength_calibration) is not None
            ]
            component_field_bindings = RegimeCheck(
                name="implemented_component_field_bindings",
                passed=True,
                detail=(
                    f"compiled {len(component_field_program.bindings)} static prescribed-field "
                    "bindings in deterministic global-coordinate order"
                ),
            )
        if self.source is None:
            source_particle_count = None
        elif hasattr(self.source, "particles"):
            source_particle_count = len(self.source.particles)
        else:
            source_particle_count = self.source.particle_count
        enabled_absorber_present = any(
            isinstance(component, (Aperture, SolidBoundary)) and component.enabled
            for component in self.components
        )
        checks = [
            canonical_integrity,
            component_field_bindings,
            RegimeCheck(name="source_defined", passed=self.source is not None, detail="a particle source is required"),
            RegimeCheck(name="stopping_defined", passed=self.stop_when is not None, detail="an explicit stopping condition is required"),
            RegimeCheck(name="relativistic", passed=self.physics.relativistic, detail="reference kernel requires relativistic dynamics"),
            RegimeCheck(
                name="implemented_physics",
                passed=(
                    self.physics.space_charge == "none"
                    and self.physics.quantum_coherence == "none"
                    and not self.physics.spin
                ),
                detail="first executable milestone supports independent classical particles",
            ),
            RegimeCheck(
                name="implemented_source_representation",
                passed=(
                    self.source is None
                    or isinstance(self.source.beam_representation, FiniteEnsembleRepresentation)
                    or (
                        isinstance(
                            self.source.beam_representation,
                            ContinuousBeamRepresentation,
                        )
                        and self.source.beam_representation.statistical_model
                        in {"steady_state", "poisson_arrivals"}
                    )
                    or (
                        isinstance(
                            self.source.beam_representation,
                            PulsedBunchRepresentation,
                        )
                        and self.source.beam_representation.temporal_profile
                        in {"gaussian", "uniform"}
                    )
                ),
                detail=(
                    "finite ensembles, continuous steady-state/Poisson windows, and one-bunch "
                    "Gaussian/uniform temporal profiles execute with explicit physical weights; "
                    "user/tabulated temporal distributions remain unsupported"
                ),
            ),
            RegimeCheck(
                name="implemented_source_distribution",
                passed=(
                    not isinstance(self.source, ColdFEG)
                    or (
                        (
                            self.source.emission_model == "energy_only"
                            and self.source.transverse_distribution == "point_source"
                            and self.source.virtual_source_size is None
                            and self.source.angular_spread_rms is None
                            and self.source.position_angle_correlation_x == 0.0
                            and self.source.position_angle_correlation_y == 0.0
                        )
                        or (
                            self.source.emission_model == "gaussian_6d"
                            and self.source.transverse_distribution == "gaussian"
                        )
                    )
                ),
                detail=(
                    "the executable cold-FEG sampler supports an energy-only point source or "
                    "the explicit correlated Gaussian 6D transverse model"
                ),
            ),
            RegimeCheck(
                name="implemented_components",
                passed=all(
                    (
                        is_executable_geometry_component(component)
                        or component.name in compiled_component_names
                    )
                    for component in self.components
                    if component.enabled
                ),
                detail=(
                    "enabled components must be observation planes with local normal +z, "
                    "circular/rectangular/annular zero-thickness apertures, finite analytic "
                    "box/cylinder absorbing solids, or a compiler-approved "
                    "static prescribed-field binding; exact-reference constant-drive magnetic "
                    "lenses are supported, while scaled/time-varying drives, custom fields, and "
                    "arbitrary mesh/CSG solids remain unsupported"
                ),
            ),
            RegimeCheck(
                name="implemented_outputs",
                passed=(
                    not self.outputs.quantum_probes
                    and self.outputs.final_particle_state
                    and (
                        not self.outputs.beam_moments
                        or (
                            source_particle_count is not None
                            and source_particle_count >= 2
                        )
                    )
                    and (
                        self.outputs.loss_events
                        or not enabled_absorber_present
                    )
                    and not (
                        self.outputs.beam_moments
                        and self.outputs.beam_moment_settings.reference == "final_state"
                        and enabled_absorber_present
                    )
                    and not (
                        self.outputs.beam_moments
                        and self.outputs.beam_moment_settings.reference
                        == "observation_plane"
                        and not any(
                            isinstance(component, ObservationPlane)
                            and component.enabled
                            and component.name
                            == self.outputs.beam_moment_settings.observation_plane
                            for component in self.components
                        )
                    )
                ),
                detail=(
                    "particle trajectories may be retained or suppressed and final particle "
                    "state is required; absorbing geometry requires loss events; final-state beam "
                    "moments require no early absorbing component and plane moments require one "
                    "enabled named observation plane; moments require at least two source samples; "
                    "time-gated plane-current maps require one enabled named observation plane; "
                    "component-loss maps require one enabled executable planar aperture and retained "
                    "raw loss events; "
                    "quantum/coherence probes remain unsupported"
                ),
            ),
            RegimeCheck(
                name="implemented_runtime",
                passed=(
                    not self.runtime.checkpoint.enabled
                    and self.runtime.checkpoint.resume_from is None
                    and not self.runtime.progress.enabled
                ),
                detail="checkpoint, restart, and progress streaming are declarative only",
            ),
            RegimeCheck(
                name="float64_reference",
                passed=(
                    (
                        self.precision.particle_dtype == "float64"
                        and self.precision.field_dtype == "float64"
                    )
                    or self.backend.requested != "python_reference"
                ),
                detail=(
                    "the Python reference backend is float64 only; native reduced-precision "
                    "capability is checked exactly during backend selection"
                ),
            ),
            RegimeCheck(
                name="implemented_precision_contract",
                passed=(
                    (self.precision.particle_dtype, self.precision.field_dtype)
                    != ("float32", "float64")
                ),
                detail=(
                    "implemented contracts are float64 state/fields, float64 state with "
                    "float32 applied fields, and float32 state/fields; backend capability "
                    "is negotiated separately"
                ),
            ),
            RegimeCheck(
                name="implemented_response_calibration_backend",
                passed=(
                    not self.response_models
                    or self.backend.requested == "python_reference"
                ),
                detail=(
                    "static dipole response calibration currently executes only on the "
                    "explicit Python reference backend; native CPU/GPU must first implement "
                    "the same component-field descriptor v4 contract"
                ),
            ),
        ]
        if not self.fields:
            warnings.append("no fields configured; simulation is free drift")
        if any(isinstance(field, IdealParallelPlateGapField) for field in self.fields):
            warnings.append(
                "ideal parallel-plate gap faces are hard field discontinuities; runtime "
                "orchestration splits nonzero face transitions to the configured temporal "
                "tolerance or a recorded execution-precision floor, while same-side "
                "exit/re-entry wholly inside one effective-tolerance interval remains a bounded "
                "unresolved case"
            )
        passed = all(check.passed for check in checks)
        return ValidityReport(
            status="valid" if passed else "invalid",
            regime_checks=checks,
            calibration_response_uncertainties=calibration_response_uncertainties,
            warnings=warnings,
            known_limitations=[
                "prescribed static fields plus oriented observation-plane and zero-thickness "
                "aperture events plus analytic box/cylinder absorbing solids execute; arbitrary "
                "mesh/CSG and general driven field-producing components, temporal user/tabulated "
                "source distributions, collective/quantum physics, and managed runtime services "
                "remain declarative; weighted temporal samples are independent particles and do "
                "not imply space-charge or current deposition"
            ],
        )

    def validate(self) -> ValidityReport:
        """Return a machine-readable preflight validity report."""

        return self.validate_configuration()

    def serialize(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.model_dump(mode="json"), sort_keys=True, indent=indent)

    @classmethod
    def deserialize(cls, payload: str | bytes | bytearray) -> "Simulation":
        decoded = json.loads(payload)
        return cls.model_validate(migrate_scene_payload(decoded))

    def write_json(self, path: str | Path) -> None:
        Path(path).write_text(self.serialize() + "\n", encoding="utf-8")

    @classmethod
    def read_json(cls, path: str | Path) -> "Simulation":
        return cls.deserialize(Path(path).read_text(encoding="utf-8"))

    @staticmethod
    def package_version() -> str:
        try:
            return version("tembeam")
        except PackageNotFoundError:
            return "0.3.0+uninstalled"

    def run(self):
        validation = self.validate_configuration()
        if validation.status == "invalid":
            failures = ", ".join(check.name for check in validation.regime_checks if not check.passed)
            raise ValueError(f"simulation preflight failed: {failures}")
        selection, native_module = select_backend(self.backend, self.precision)
        if selection.selected == "python_reference":
            from .reference import run_python_reference

            return run_python_reference(self, selection)
        if callable(getattr(native_module, "run_uniform_fields", None)):
            from .reference import run_native_uniform_fields

            return run_native_uniform_fields(self, selection, native_module)
        # The optional extension owns its result/provenance contract. Invalid or
        # incomplete native results fail validation; execution never falls back.
        return run_native(native_module, self.serialize(indent=None))
