"""Transparent NumPy float64 relativistic Boris reference implementation."""

from __future__ import annotations

import platform
import sys
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import numpy as np

from .analytical import kinetic_energy_joule, velocity_from_momentum
from .biprism_fields import IdealCoaxialBiprismField
from .component_compiler import (
    active_fields_for_component_program,
    compile_component_field_program,
)
from .components import Aperture, ObservationPlane, SolidBoundary
from .constants import SPEED_OF_LIGHT_M_S
from .diagnostic_products import (
    assemble_requested_beam_moments,
    assemble_requested_component_loss_maps,
    assemble_requested_plane_current_density_maps,
)
from .loss_map import COMPONENT_LOSS_MAP_APPROXIMATION
from .plane_current_density import PLANE_CURRENT_DENSITY_APPROXIMATION
from .electrostatic_gap import IdealParallelPlateGapField
from .fieldmaps import RectilinearFieldMap
from .fields import GaussianElectrostaticRoundLensField, GlaserRoundLensField, UniformField
from .geometry import (
    aperture_transmits_local,
    has_oriented_plane_crossing,
    locate_first_solid_entry,
    locate_oriented_plane_crossing,
    observation_contains_local,
    solid_contains_local,
)
from .native_program import (
    NATIVE_STATIC_FIELD_PROGRAM_ABI_VERSION,
    NativeStaticFieldProgram,
    compile_native_static_field_program,
    native_static_field_program_eligibility,
)
from .native_program_v2 import (
    NATIVE_STATIC_FIELD_PROGRAM_V2_ABI_VERSION,
    NATIVE_STATIC_FIELD_PROGRAM_V2_VERSION,
    NativeStaticFieldProgramV2,
    compile_native_static_field_program_v2,
    native_static_field_program_v2_eligibility,
)
from .multipoles import IdealMagneticMultipoleField
from .reports import (
    ApertureIntersectionEvent,
    CalibrationResponseUncertainty,
    ConservationDiagnostic,
    LossEvent,
    ObservationHit,
    RegimeCheck,
    SimulationProvenance,
    SimulationResult,
    Trajectory,
    ValidityReport,
)
from .stop import TimeLimit, evaluate_stop, future_time_boundaries_s
from .units import si_value


def relativistic_boris_step(
    position_m: np.ndarray,
    momentum_kg_m_s: np.ndarray,
    *,
    charge_c: float,
    mass_kg: float,
    electric_v_m: np.ndarray,
    magnetic_t: np.ndarray,
    dt_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance kinetic momentum and position by one coordinate-time step.

    The momentum rotation is the standard relativistic Boris update. Position
    uses the trapezoidal average of the old and new relativistic velocities.
    All arguments are explicit SI float64 values.
    """

    if dt_s <= 0.0 or not np.isfinite(dt_s):
        raise ValueError("Boris time step must be finite and positive")
    p_old = np.asarray(momentum_kg_m_s, dtype=np.float64)
    x_old = np.asarray(position_m, dtype=np.float64)
    electric = np.asarray(electric_v_m, dtype=np.float64)
    magnetic = np.asarray(magnetic_t, dtype=np.float64)

    p_minus = p_old + charge_c * electric * (0.5 * dt_s)
    gamma_minus = np.sqrt(
        1.0 + np.dot(p_minus, p_minus) / (mass_kg**2 * SPEED_OF_LIGHT_M_S**2)
    )
    rotation = charge_c * magnetic * dt_s / (2.0 * gamma_minus * mass_kg)
    rotation_twice = 2.0 * rotation / (1.0 + np.dot(rotation, rotation))
    p_prime = p_minus + np.cross(p_minus, rotation)
    p_plus = p_minus + np.cross(p_prime, rotation_twice)
    p_new = p_plus + charge_c * electric * (0.5 * dt_s)

    velocity_old = velocity_from_momentum(p_old, mass_kg)
    velocity_new = velocity_from_momentum(p_new, mass_kg)
    x_new = x_old + 0.5 * (velocity_old + velocity_new) * dt_s
    return x_new, p_new


def relativistic_higuera_cary_step(
    position_m: np.ndarray,
    momentum_kg_m_s: np.ndarray,
    *,
    charge_c: float,
    mass_kg: float,
    electric_v_m: np.ndarray,
    magnetic_t: np.ndarray,
    dt_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance one coordinate-time step with Higuera–Cary Eq. (20).

    This is an independent second-order, volume-preserving relativistic
    momentum update that also preserves the relativistic crossed-field drift.
    See Higuera and Cary, Physics of Plasmas 24, 052104 (2017),
    https://doi.org/10.1063/1.4979989. Position uses the same explicit,
    documented trapezoidal drift as the Boris reference path.
    """

    if dt_s <= 0.0 or not np.isfinite(dt_s):
        raise ValueError("Higuera-Cary time step must be finite and positive")
    if not np.isfinite(mass_kg) or mass_kg <= 0.0:
        raise ValueError("mass_kg must be finite and positive")
    p_old = np.asarray(momentum_kg_m_s, dtype=np.float64)
    x_old = np.asarray(position_m, dtype=np.float64)
    electric = np.asarray(electric_v_m, dtype=np.float64)
    magnetic = np.asarray(magnetic_t, dtype=np.float64)
    if any(value.shape != (3,) for value in (p_old, x_old, electric, magnetic)) or not all(
        np.all(np.isfinite(value)) for value in (p_old, x_old, electric, magnetic)
    ):
        raise ValueError("position, momentum, electric, and magnetic inputs must be finite 3-vectors")

    electric_half_impulse = charge_c * electric * (0.5 * dt_s)
    p_minus = p_old + electric_half_impulse
    beta = charge_c * magnetic * dt_s / (2.0 * mass_kg)
    beta_squared = float(np.dot(beta, beta))
    mass_times_c = mass_kg * SPEED_OF_LIGHT_M_S
    normalized_p_minus = p_minus / mass_times_c
    gamma_minus = float(np.hypot(1.0, np.linalg.norm(normalized_p_minus)))
    beta_dot_u_over_c = float(np.dot(beta, normalized_p_minus))
    a = gamma_minus * gamma_minus - beta_squared
    b = beta_squared + beta_dot_u_over_c * beta_dot_u_over_c
    discriminant_sqrt = float(np.hypot(a, 2.0 * np.sqrt(b)))
    gamma_squared = (
        0.5 * (a + discriminant_sqrt)
        if a >= 0.0
        else 2.0 * b / (discriminant_sqrt - a)
    )
    gamma_hc = np.sqrt(gamma_squared)
    rotation = beta / gamma_hc
    rotation_twice = 2.0 * rotation / (1.0 + np.dot(rotation, rotation))
    p_prime = p_minus + np.cross(p_minus, rotation)
    p_plus = p_minus + np.cross(p_prime, rotation_twice)
    p_new = p_plus + electric_half_impulse

    velocity_old = velocity_from_momentum(p_old, mass_kg)
    velocity_new = velocity_from_momentum(p_new, mass_kg)
    x_new = x_old + 0.5 * (velocity_old + velocity_new) * dt_s
    return x_new, p_new


def _advance_state(
    position: np.ndarray,
    momentum: np.ndarray,
    *,
    charge_c: float,
    mass_kg: float,
    electric: np.ndarray,
    magnetic: np.ndarray,
    dt_s: float,
    integrator: str,
    backend_selection,
    native_module,
    device_index: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance one state through the selected, explicitly reported kernel."""

    if native_module is None:
        if integrator == "relativistic_boris":
            return relativistic_boris_step(
                position,
                momentum,
                charge_c=charge_c,
                mass_kg=mass_kg,
                electric_v_m=electric,
                magnetic_t=magnetic,
                dt_s=dt_s,
            )
        if integrator == "higuera_cary":
            return relativistic_higuera_cary_step(
                position,
                momentum,
                charge_c=charge_c,
                mass_kg=mass_kg,
                electric_v_m=electric,
                magnetic_t=magnetic,
                dt_s=dt_s,
            )
        raise ValueError(f"unsupported Python reference integrator: {integrator}")

    positions, momenta = _advance_native_batch(
        np.asarray([position], dtype=np.float64),
        np.asarray([momentum], dtype=np.float64),
        charge_c=charge_c,
        mass_kg=mass_kg,
        electric=electric,
        magnetic=magnetic,
        dt_s=dt_s,
        steps=1,
        integrator=integrator,
        backend_selection=backend_selection,
        native_module=native_module,
        device_index=device_index,
    )
    return positions[0], momenta[0]


def _advance_native_batch(
    positions: np.ndarray,
    momenta: np.ndarray,
    *,
    charge_c: float,
    mass_kg: float,
    electric: np.ndarray,
    magnetic: np.ndarray,
    dt_s: float,
    steps: int,
    integrator: str,
    backend_selection,
    native_module,
    device_index: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance an SoA-compatible homogeneous particle batch in one native call."""

    position_array = np.asarray(positions, dtype=np.float64)
    momentum_array = np.asarray(momenta, dtype=np.float64)
    if (
        position_array.ndim != 2
        or position_array.shape[1:] != (3,)
        or momentum_array.shape != position_array.shape
        or position_array.shape[0] == 0
    ):
        raise ValueError("native batch positions and momenta must be non-empty matching (N, 3) arrays")
    if not (np.all(np.isfinite(position_array)) and np.all(np.isfinite(momentum_array))):
        raise ValueError("native batch positions and momenta must be finite")
    if steps <= 0:
        raise ValueError("native batch steps must be positive")

    native_backend = "gpu" if backend_selection.selected == "gpu" else "cpu"
    native_integrator = {
        "relativistic_boris": "boris",
        "higuera_cary": "higuera_cary",
    }.get(integrator)
    if native_integrator is None:
        raise ValueError(f"unsupported native integrator: {integrator}")
    native_result = native_module.run_uniform_fields(
        positions=[tuple(float(v) for v in row) for row in position_array],
        momenta=[tuple(float(v) for v in row) for row in momentum_array],
        electric_field=tuple(float(v) for v in electric),
        magnetic_field=tuple(float(v) for v in magnetic),
        charge_c=charge_c,
        mass_kg=mass_kg,
        dt_s=dt_s,
        steps=steps,
        backend=native_backend,
        precision=backend_selection.precision,
        device_index=device_index,
        integrator=native_integrator,
    )
    if not isinstance(native_result, dict):
        raise TypeError("tembeam_core.run_uniform_fields must return a dictionary")
    _validate_native_precision_metadata(
        native_result.get("metadata"),
        requested_precision=backend_selection.precision,
        callable_name="tembeam_core.run_uniform_fields",
    )
    try:
        next_position = native_result["positions"]
        next_momentum = native_result["momenta"]
        if len(next_position) != len(position_array) or len(next_momentum) != len(position_array):
            raise ValueError("native result particle count differs from input")
        position_new = np.asarray(next_position, dtype=np.float64)
        momentum_new = np.asarray(next_momentum, dtype=np.float64)
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise ValueError("invalid state returned by tembeam_core.run_uniform_fields") from exc
    if position_new.shape != position_array.shape or momentum_new.shape != momentum_array.shape or not (
        np.all(np.isfinite(position_new)) and np.all(np.isfinite(momentum_new))
    ):
        raise ValueError("native backend returned a non-finite or incorrectly shaped batch state")
    return position_new, momentum_new


def _native_glaser_is_eligible(fields, native_module) -> bool:
    return (
        native_module is not None
        and len(fields) == 1
        and isinstance(fields[0], GlaserRoundLensField)
        and fields[0].outside_validity == "error"
        and callable(getattr(native_module, "run_glaser_fields", None))
    )


def _native_static_program_capability(
    native_module,
    *,
    precision: str,
    integrator: str,
) -> tuple[bool, str]:
    """Validate the advertised low-level ABI before dispatching an eligible program."""

    callable_name = "run_static_field_program_v1"
    if native_module is None or not callable(getattr(native_module, callable_name, None)):
        return False, f"selected tembeam_core module has no {callable_name} callable"
    reporter = getattr(native_module, "backend_report", None)
    if not callable(reporter):
        return False, "selected tembeam_core module has no backend_report callable"
    report = reporter()
    if not isinstance(report, dict):
        return False, "tembeam_core.backend_report() did not return a dictionary"
    abi_versions = report.get("static_field_program_abi_versions")
    if not isinstance(abi_versions, (list, tuple)) or (
        NATIVE_STATIC_FIELD_PROGRAM_ABI_VERSION not in abi_versions
    ):
        return False, "tembeam_core did not advertise static field program ABI v1"
    callables = report.get("callables")
    if not isinstance(callables, (list, tuple)) or callable_name not in callables:
        return False, f"tembeam_core did not advertise {callable_name}"
    integrators = report.get("available_integrators")
    native_integrator = {
        "relativistic_boris": "boris",
        "higuera_cary": "higuera_cary",
    }.get(integrator)
    if native_integrator is None:
        return False, f"unsupported native integrator: {integrator}"
    if not isinstance(integrators, (list, tuple)) or native_integrator not in integrators:
        return False, f"tembeam_core did not advertise integrator {native_integrator!r}"
    capabilities = report.get("field_model_capabilities")
    capability = (
        capabilities.get("static_field_program_v1")
        if isinstance(capabilities, dict)
        else None
    )
    if not isinstance(capability, dict):
        return False, "tembeam_core omitted static_field_program_v1 capability metadata"
    if capability.get("callable") != callable_name:
        return False, "static field program capability named a different callable"
    if capability.get("abi_version") != NATIVE_STATIC_FIELD_PROGRAM_ABI_VERSION:
        return False, "static field program capability named a different ABI version"
    precisions = capability.get("precisions")
    if not isinstance(precisions, (list, tuple)) or precision not in precisions:
        return False, f"static field program does not advertise precision {precision!r}"
    return True, "tembeam_core advertised static field program ABI v1"


def _native_static_program_is_eligible(
    fields,
    native_module,
    *,
    response_models=(),
    precision: str = "float64",
    integrator: str = "relativistic_boris",
) -> bool:
    eligibility = native_static_field_program_eligibility(
        fields, response_models=response_models
    )
    if not eligibility.eligible:
        return False
    capable, _ = _native_static_program_capability(
        native_module,
        precision=precision,
        integrator=integrator,
    )
    return capable


def _native_static_program_v2_capability(
    native_module,
    *,
    precision: str,
    integrator: str,
    selected_backend: str,
) -> tuple[bool, bool, str]:
    """Return ``(advertised, capable, detail)`` for the ABI-v2 raw runner.

    Any one v2 advertisement makes the contract authoritative.  A partial or
    internally inconsistent advertisement is therefore reported as incapable
    instead of silently falling back to Python field sampling or ABI v1.
    """

    if native_module is None:
        return False, False, "no selected tembeam_core module"
    reporter = getattr(native_module, "backend_report", None)
    if not callable(reporter):
        return False, False, "selected tembeam_core module has no backend_report callable"
    report = reporter()
    if not isinstance(report, dict):
        return False, False, "tembeam_core.backend_report() did not return a dictionary"
    callables = report.get("callables")
    abi_versions = report.get("static_field_program_abi_versions")
    capabilities = report.get("field_model_capabilities")
    capability = (
        capabilities.get("static_field_program_v2")
        if isinstance(capabilities, dict)
        else None
    )
    callable_name = "run_static_field_program_v2"
    advertised = bool(
        isinstance(capability, dict)
        or (
            isinstance(abi_versions, (list, tuple))
            and NATIVE_STATIC_FIELD_PROGRAM_V2_ABI_VERSION in abi_versions
        )
        or (isinstance(callables, (list, tuple)) and callable_name in callables)
    )
    if not advertised:
        return False, False, "tembeam_core did not advertise static field program ABI v2"
    if not callable(getattr(native_module, callable_name, None)):
        return True, False, f"selected tembeam_core module has no {callable_name} callable"
    if not isinstance(abi_versions, (list, tuple)) or (
        NATIVE_STATIC_FIELD_PROGRAM_V2_ABI_VERSION not in abi_versions
    ):
        return True, False, "tembeam_core did not advertise static field program ABI v2"
    if not isinstance(callables, (list, tuple)) or callable_name not in callables:
        return True, False, f"tembeam_core did not advertise {callable_name}"
    if not isinstance(capability, dict):
        return True, False, "tembeam_core omitted static_field_program_v2 capability metadata"
    if capability.get("callable") != callable_name:
        return True, False, "static field program v2 capability named a different callable"
    if capability.get("abi_version") != NATIVE_STATIC_FIELD_PROGRAM_V2_ABI_VERSION:
        return True, False, "static field program v2 capability named a different ABI version"
    if capability.get("descriptor_version") != NATIVE_STATIC_FIELD_PROGRAM_V2_VERSION:
        return True, False, "static field program v2 capability named a different descriptor version"
    native_integrator = {
        "relativistic_boris": "boris",
        "higuera_cary": "higuera_cary",
    }.get(integrator)
    if native_integrator is None:
        return True, False, f"unsupported native integrator: {integrator}"
    integrators = capability.get("integrators", report.get("available_integrators"))
    if not isinstance(integrators, (list, tuple)) or native_integrator not in integrators:
        return True, False, f"static field program v2 does not advertise integrator {native_integrator!r}"
    precisions = capability.get("precisions")
    if not isinstance(precisions, (list, tuple)) or precision not in precisions:
        return True, False, f"static field program v2 does not advertise precision {precision!r}"
    native_backend = "cuda" if selected_backend == "gpu" else "cpu"
    backends = capability.get("backends")
    if not isinstance(backends, (list, tuple)) or native_backend not in backends:
        return True, False, f"static field program v2 does not advertise backend {native_backend!r}"
    return True, True, "tembeam_core advertised static field program ABI v2"


_PREPARED_STATIC_PROGRAM_V2_CONTRACT_VERSION = 1
_PREPARED_STATIC_PROGRAM_V2_CALLABLES = {
    "prepare_callable": "prepare_static_field_program_v2",
    "run_callable": "run_prepared_static_field_program_v2",
    "release_callable": "release_prepared_static_field_program_v2",
}
_PREPARED_STATIC_PROGRAM_V2_BOUND_CONFIGURATION = [
    "descriptor_version",
    "payload_sha256",
    "backend",
    "precision",
    "device_index",
    "integrator",
]


def _native_static_program_v2_prepared_capability(
    native_module,
    *,
    precision: str,
    integrator: str,
    selected_backend: str,
) -> tuple[bool, bool, str]:
    """Return whether the optional prepared-program contract is selected."""

    reporter = getattr(native_module, "backend_report", None)
    if not callable(reporter):
        return False, False, "selected tembeam_core module has no backend_report callable"
    report = reporter()
    if not isinstance(report, dict):
        raise TypeError("tembeam_core.backend_report() did not return a dictionary")
    capabilities = report.get("field_model_capabilities")
    v2_capability = (
        capabilities.get("static_field_program_v2")
        if isinstance(capabilities, dict)
        else None
    )
    prepared = (
        v2_capability.get("prepared_execution")
        if isinstance(v2_capability, dict)
        else None
    )
    if prepared is None:
        return False, False, "prepared static field program execution was not advertised"
    if not isinstance(prepared, dict):
        raise TypeError("static field program v2 prepared_execution must be a dictionary")

    required_literals = {
        "contract_version": _PREPARED_STATIC_PROGRAM_V2_CONTRACT_VERSION,
        **_PREPARED_STATIC_PROGRAM_V2_CALLABLES,
        "immutable_program": True,
        "particle_call_semantics": "stateless",
        "cross_call_program_residency": True,
        "cross_call_particle_state_residency": False,
        "native_event_orchestration": False,
    }
    mismatched = [
        key for key, value in required_literals.items() if prepared.get(key) != value
    ]
    if mismatched:
        raise TypeError(
            "static field program v2 prepared_execution has an invalid contract: "
            + ", ".join(mismatched)
        )
    bound_configuration = prepared.get("bound_configuration")
    if not isinstance(bound_configuration, (list, tuple)) or list(
        bound_configuration
    ) != _PREPARED_STATIC_PROGRAM_V2_BOUND_CONFIGURATION:
        raise TypeError(
            "static field program v2 prepared_execution has an invalid contract: "
            "bound_configuration"
        )
    advertised_backends = prepared.get("backends")
    workspace_residency = prepared.get(
        "cross_call_state_workspace_residency_by_backend"
    )
    if not isinstance(advertised_backends, (list, tuple)) or not isinstance(
        workspace_residency, dict
    ):
        raise TypeError(
            "static field program v2 prepared_execution has an invalid contract: "
            "cross_call_state_workspace_residency_by_backend"
        )
    expected_workspace_residency = {"cpu": False, "cuda": True}
    invalid_workspace_backends = [
        backend
        for backend in advertised_backends
        if backend not in expected_workspace_residency
        or workspace_residency.get(backend)
        is not expected_workspace_residency[backend]
    ]
    if invalid_workspace_backends:
        raise TypeError(
            "static field program v2 prepared_execution has an invalid contract: "
            "cross_call_state_workspace_residency_by_backend"
        )
    advertised_callables = report.get("callables")
    for callable_name in _PREPARED_STATIC_PROGRAM_V2_CALLABLES.values():
        if (
            not isinstance(advertised_callables, (list, tuple))
            or callable_name not in advertised_callables
            or not callable(getattr(native_module, callable_name, None))
        ):
            raise TypeError(
                "static field program v2 prepared_execution advertised an unavailable "
                f"callable {callable_name!r}"
            )

    native_integrator = {
        "relativistic_boris": "boris",
        "higuera_cary": "higuera_cary",
    }.get(integrator)
    if native_integrator is None:
        return True, False, f"unsupported native integrator: {integrator}"
    native_backend = "cuda" if selected_backend == "gpu" else "cpu"
    supported = {
        "backends": native_backend,
        "precisions": precision,
        "integrators": native_integrator,
    }
    for key, selected in supported.items():
        advertised = prepared.get(key)
        if not isinstance(advertised, (list, tuple)):
            raise TypeError(
                f"static field program v2 prepared_execution omitted {key!r}"
            )
        if selected not in advertised:
            return True, False, f"prepared execution does not support {key[:-1]} {selected!r}"
    return True, True, "tembeam_core advertised compatible prepared ABI-v2 execution"


@dataclass
class _NativeStaticProgramV2Execution:
    program: NativeStaticFieldProgramV2
    integrator: str
    backend_selection: object
    native_module: object
    device_index: int
    prepared_selected: bool
    selection_reason: str
    handle: object | None = None
    prepare_metadata: dict | None = None
    release_metadata: dict | None = None
    prepare_attested: bool = False
    prepare_count: int = 0
    invocation_count: int = 0
    successful_invocation_count: int = 0
    release_count: int = 0
    release_attempted: bool = False
    released: bool = False

    @property
    def native_backend(self) -> str:
        return "gpu" if self.backend_selection.selected == "gpu" else "cpu"

    @property
    def backend_used(self) -> str:
        return "cuda" if self.backend_selection.selected == "gpu" else "cpu"

    @property
    def native_integrator(self) -> str:
        native_integrator = {
            "relativistic_boris": "boris",
            "higuera_cary": "higuera_cary",
        }.get(self.integrator)
        if native_integrator is None:
            raise ValueError(f"unsupported native integrator: {self.integrator}")
        return native_integrator

    def _common_attestation(self) -> dict:
        return {
            "backend_requested": self.native_backend,
            "backend_used": self.backend_used,
            "integrator": self.native_integrator,
            "field_model": "static_field_program_v2",
            "program_abi_version": self.program.abi_version,
            "descriptor_version": self.program.descriptor_version,
            "payload_sha256": self.program.payload_sha256,
            "program_payload_sha256": self.program.payload_sha256,
            "descriptor_digest_verified": True,
            "opcode_count": len(self.program.opcodes),
            "field_term_count": len(self.program.opcodes),
            "opcode_order": [opcode.type for opcode in self.program.opcodes],
            "source_field_names": [
                identity.name for identity in self.program.source_field_order
            ],
            "program_order_preserved": True,
            "prepared_execution_contract_version": (
                _PREPARED_STATIC_PROGRAM_V2_CONTRACT_VERSION
            ),
            "immutable_program": True,
            "particle_call_semantics": "stateless",
            "cross_call_particle_state_residency": False,
        }

    def _validate_attestation(
        self,
        metadata,
        *,
        callable_name: str,
        extra: dict,
        require_diagnostics_precision: bool,
    ) -> None:
        if require_diagnostics_precision:
            _validate_native_precision_metadata(
                metadata,
                requested_precision=self.backend_selection.precision,
                callable_name=callable_name,
            )
        else:
            expected_precision = {
                "float64": ("float64", "float64"),
                "mixed_float32_fields": ("float64", "float32"),
                "float32": ("float32", "float32"),
            }[self.backend_selection.precision]
            required_precision = {
                "precision": self.backend_selection.precision,
                "state_precision": expected_precision[0],
                "field_precision": expected_precision[1],
            }
            if not isinstance(metadata, dict) or any(
                metadata.get(key) != value
                for key, value in required_precision.items()
            ):
                raise ValueError(
                    f"{callable_name} did not attest the requested bound precision"
                )
        required = {**self._common_attestation(), **extra}
        if not isinstance(metadata, dict) or any(
            metadata.get(key) != value for key, value in required.items()
        ):
            raise ValueError(f"{callable_name} returned mismatched prepared attestation metadata")
        memory_location = metadata.get("program_memory_location", "not_attested")
        cross_call_program_residency = metadata.get(
            "cross_call_program_residency", False
        )
        if memory_location not in {"host", "cuda_device", "not_attested"}:
            raise ValueError(f"{callable_name} returned an invalid program_memory_location")
        if cross_call_program_residency is not True and memory_location == "cuda_device":
            raise ValueError(
                f"{callable_name} claimed CUDA program residency without attesting it"
            )
        if memory_location == "cuda_device" and self.backend_used != "cuda":
            raise ValueError(f"{callable_name} returned inconsistent device residency metadata")

    def _ensure_prepared(self) -> None:
        if not self.prepared_selected or self.handle is not None:
            return
        callable_name = "tembeam_core.prepare_static_field_program_v2"
        self.prepare_count += 1
        result = self.native_module.prepare_static_field_program_v2(
            program=self.program.to_json_safe(),
            descriptor_version=self.program.descriptor_version,
            payload_sha256=self.program.payload_sha256,
            backend=self.native_backend,
            precision=self.backend_selection.precision,
            device_index=self.device_index,
            integrator=self.native_integrator,
        )
        if not isinstance(result, dict):
            raise TypeError(f"{callable_name} must return a dictionary")
        handle = result.get("handle")
        if handle is None:
            raise ValueError(f"{callable_name} returned no opaque handle")
        self.handle = handle
        try:
            metadata = result.get("metadata")
            if isinstance(metadata, dict):
                self.prepare_metadata = dict(metadata)
            self._validate_attestation(
                metadata,
                callable_name=callable_name,
                extra={
                    "device_index": self.device_index,
                    "cross_call_program_residency": True,
                    "native_event_orchestration": False,
                    "descriptor_upload_count": 1 if self.backend_used == "cuda" else 0,
                    "invocation_count": 0,
                    "release_count": 0,
                },
                require_diagnostics_precision=False,
            )
            self.prepare_attested = True
        except BaseException as primary:
            try:
                self.close()
            except BaseException as cleanup:
                raise ExceptionGroup(
                    "prepared ABI-v2 attestation and cleanup both failed",
                    [primary, cleanup],
                ) from None
            raise

    def advance(
        self,
        positions: np.ndarray,
        momenta: np.ndarray,
        *,
        charge_c: float,
        mass_kg: float,
        dt_s: float,
        steps: int,
        remainder_dt_s: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not self.prepared_selected:
            self.invocation_count += 1
            result = _advance_native_static_program_v2_batch(
                positions,
                momenta,
                program=self.program,
                charge_c=charge_c,
                mass_kg=mass_kg,
                dt_s=dt_s,
                steps=steps,
                remainder_dt_s=remainder_dt_s,
                integrator=self.integrator,
                backend_selection=self.backend_selection,
                native_module=self.native_module,
                device_index=self.device_index,
            )
            self.successful_invocation_count += 1
            return result
        if self.release_attempted:
            raise RuntimeError("prepared ABI-v2 execution was used after release")
        position_array = np.asarray(positions, dtype=np.float64)
        momentum_array = np.asarray(momenta, dtype=np.float64)
        if (
            position_array.ndim != 2
            or position_array.shape[1:] != (3,)
            or momentum_array.shape != position_array.shape
            or position_array.shape[0] == 0
        ):
            raise ValueError(
                "prepared static-program-v2 positions and momenta must be non-empty matching "
                "(N, 3) arrays"
            )
        if not (
            np.all(np.isfinite(position_array)) and np.all(np.isfinite(momentum_array))
        ):
            raise ValueError("prepared static-program-v2 positions and momenta must be finite")
        if steps <= 0:
            raise ValueError("prepared static-program-v2 batch steps must be positive")
        if not np.isfinite(dt_s) or dt_s <= 0.0:
            raise ValueError("prepared static-program-v2 dt_s must be finite and positive")
        if not np.isfinite(remainder_dt_s) or not 0.0 <= remainder_dt_s < dt_s:
            raise ValueError(
                "prepared static-program-v2 remainder must satisfy 0 <= remainder < dt"
            )

        self._ensure_prepared()
        callable_name = "tembeam_core.run_prepared_static_field_program_v2"
        self.invocation_count += 1
        result = self.native_module.run_prepared_static_field_program_v2(
            handle=self.handle,
            positions=[tuple(float(value) for value in row) for row in position_array],
            momenta=[tuple(float(value) for value in row) for row in momentum_array],
            charge_c=charge_c,
            mass_kg=mass_kg,
            dt_s=dt_s,
            steps=steps,
            remainder_dt_s=remainder_dt_s,
        )
        if not isinstance(result, dict):
            raise TypeError(f"{callable_name} must return a dictionary")
        metadata = result.get("metadata")
        self._validate_attestation(
            metadata,
            callable_name=callable_name,
            extra={
                "remainder_dt_s": remainder_dt_s,
                "has_remainder_step": remainder_dt_s > 0.0,
                "device_index": self.device_index,
                "cross_call_program_residency": True,
                "native_event_orchestration": False,
                "descriptor_upload_count": (
                    1 if self.backend_used == "cuda" else 0
                ),
                "invocation_count": self.invocation_count,
                "release_count": 0,
            },
            require_diagnostics_precision=True,
        )
        try:
            position_new = np.asarray(result["positions"], dtype=np.float64)
            momentum_new = np.asarray(result["momenta"], dtype=np.float64)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid state returned by {callable_name}") from exc
        if (
            position_new.shape != position_array.shape
            or momentum_new.shape != momentum_array.shape
            or not np.all(np.isfinite(position_new))
            or not np.all(np.isfinite(momentum_new))
        ):
            raise ValueError(
                "prepared static field program ABI v2 returned a non-finite or incorrectly "
                "shaped batch state"
            )
        self.successful_invocation_count += 1
        return position_new, momentum_new

    def close(self) -> None:
        if not self.prepared_selected or self.handle is None or self.release_attempted:
            return
        self.release_attempted = True
        self.release_count += 1
        callable_name = "tembeam_core.release_prepared_static_field_program_v2"
        result = self.native_module.release_prepared_static_field_program_v2(
            handle=self.handle
        )
        if not isinstance(result, dict):
            raise TypeError(f"{callable_name} must return a dictionary")
        metadata = result.get("metadata", result)
        required = {
            "prepared_execution_contract_version": (
                _PREPARED_STATIC_PROGRAM_V2_CONTRACT_VERSION
            ),
            "payload_sha256": self.program.payload_sha256,
            "released": True,
            "already_released": False,
            "release_count": 1,
            "invocation_count": self.invocation_count,
            "descriptor_upload_count": (
                1 if self.backend_used == "cuda" else 0
            ),
            "backend_used": self.backend_used,
            "cleanup_status": "released",
            "cross_call_program_residency": True,
            "cross_call_state_workspace_residency": (
                self.backend_used == "cuda"
            ),
            "cross_call_particle_state_residency": False,
            "native_event_orchestration": False,
        }
        if self.prepare_attested and self.prepare_metadata is not None:
            required["program_memory_location"] = self.prepare_metadata.get(
                "program_memory_location", "not_attested"
            )
        if not isinstance(metadata, dict) or any(
            metadata.get(key) != value for key, value in required.items()
        ):
            raise ValueError(f"{callable_name} returned mismatched cleanup attestation")
        resource_counters = {
            key: metadata.get(key)
            for key in (
                "workspace_capacity",
                "workspace_growth_count",
                "descriptor_resident_bytes",
            )
        }
        if any(
            not isinstance(value, int)
            or isinstance(value, bool)
            or value < 0
            for value in resource_counters.values()
        ):
            raise ValueError(f"{callable_name} returned invalid resource counters")
        if self.backend_used == "cpu" and any(resource_counters.values()):
            raise ValueError(f"{callable_name} returned CUDA resources for CPU execution")
        if self.backend_used == "cuda" and (
            resource_counters["descriptor_resident_bytes"] <= 0
            or (
                self.invocation_count > 0
                and (
                    resource_counters["workspace_capacity"] <= 0
                    or resource_counters["workspace_growth_count"] <= 0
                )
            )
        ):
            raise ValueError(f"{callable_name} returned invalid CUDA residency counters")
        self.release_metadata = dict(metadata)
        self.released = True

    def to_json_safe(self) -> dict:
        prepare_metadata = self.prepare_metadata or {}
        final_metadata = self.release_metadata or prepare_metadata
        return {
            "mode": "prepared_handle" if self.prepared_selected else "raw_descriptor_calls",
            "prepared_execution_contract_version": (
                _PREPARED_STATIC_PROGRAM_V2_CONTRACT_VERSION
                if self.prepared_selected
                else None
            ),
            "selection_reason": self.selection_reason,
            "prepare_count": self.prepare_count,
            "invocation_count": self.invocation_count,
            "successful_invocation_count": self.successful_invocation_count,
            "release_count": self.release_count,
            "cleanup_status": (
                "released"
                if self.released
                else "not_required"
                if not self.prepared_selected or self.handle is None
                else "pending"
            ),
            "payload_sha256": self.program.payload_sha256,
            "backend_requested": self.native_backend,
            "backend_used": self.backend_used,
            "integrator": self.native_integrator,
            "precision": self.backend_selection.precision,
            "device_index": self.device_index,
            "immutable_program": True,
            "particle_call_semantics": "stateless",
            "cross_call_particle_state_residency": False,
            "cross_call_program_residency": prepare_metadata.get(
                "cross_call_program_residency", False
            ),
            "cross_call_state_workspace_residency": prepare_metadata.get(
                "cross_call_state_workspace_residency", False
            ),
            "native_event_orchestration": prepare_metadata.get(
                "native_event_orchestration", False
            ),
            "descriptor_upload_count": final_metadata.get(
                "descriptor_upload_count", 0
            ),
            "workspace_capacity": final_metadata.get("workspace_capacity", 0),
            "workspace_growth_count": final_metadata.get(
                "workspace_growth_count", 0
            ),
            "descriptor_resident_bytes": final_metadata.get(
                "descriptor_resident_bytes", 0
            ),
            "program_memory_location": prepare_metadata.get(
                "program_memory_location", "not_attested"
            ),
            "device_program_residency_attested": prepare_metadata.get(
                "cross_call_program_residency", False
            )
            and prepare_metadata.get("program_memory_location") == "cuda_device",
            "opaque_handle_serialized": False,
        }


def _native_static_program_v2_execution_for_run(
    program: NativeStaticFieldProgramV2,
    simulation,
    backend_selection,
    native_module,
) -> _NativeStaticProgramV2Execution:
    advertised, supported, reason = _native_static_program_v2_prepared_capability(
        native_module,
        precision=backend_selection.precision,
        integrator=simulation.solver.integrator,
        selected_backend=backend_selection.selected,
    )
    return _NativeStaticProgramV2Execution(
        program=program,
        integrator=simulation.solver.integrator,
        backend_selection=backend_selection,
        native_module=native_module,
        device_index=simulation.backend.device_index,
        prepared_selected=advertised and supported,
        selection_reason=reason,
    )


def _compile_native_static_program_v2_for_run(
    simulation,
    fields,
    native_module,
    backend_selection,
) -> NativeStaticFieldProgramV2 | None:
    """Compile one canonical v2 descriptor for the complete simulation run."""

    v2_dispatch_required = len(fields) > 1 or any(
        isinstance(field, (IdealParallelPlateGapField, IdealMagneticMultipoleField))
        for field in fields
    )
    if not v2_dispatch_required:
        return None
    eligibility = native_static_field_program_v2_eligibility(
        fields, response_models=simulation.response_models
    )
    if not eligibility.eligible or native_module is None:
        return None
    advertised, capable, reason = _native_static_program_v2_capability(
        native_module,
        precision=backend_selection.precision,
        integrator=simulation.solver.integrator,
        selected_backend=backend_selection.selected,
    )
    if advertised and not capable:
        raise TypeError(
            "selected native backend advertised static field program ABI v2 but cannot "
            f"execute it: {reason}; refusing Python field-sampling fallback"
        )
    if not capable:
        return None
    return compile_native_static_field_program_v2(
        fields, response_models=simulation.response_models
    )


def _advance_native_static_program_v2_batch(
    positions: np.ndarray,
    momenta: np.ndarray,
    *,
    program: NativeStaticFieldProgramV2,
    charge_c: float,
    mass_kg: float,
    dt_s: float,
    steps: int,
    remainder_dt_s: float,
    integrator: str,
    backend_selection,
    native_module,
    device_index: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance a cohort with one fully attested ABI-v2 raw batch call."""

    position_array = np.asarray(positions, dtype=np.float64)
    momentum_array = np.asarray(momenta, dtype=np.float64)
    if (
        position_array.ndim != 2
        or position_array.shape[1:] != (3,)
        or momentum_array.shape != position_array.shape
        or position_array.shape[0] == 0
    ):
        raise ValueError(
            "native static-program-v2 positions and momenta must be non-empty matching "
            "(N, 3) arrays"
        )
    if not (
        np.all(np.isfinite(position_array)) and np.all(np.isfinite(momentum_array))
    ):
        raise ValueError("native static-program-v2 positions and momenta must be finite")
    if steps <= 0:
        raise ValueError("native static-program-v2 batch steps must be positive")
    if not np.isfinite(remainder_dt_s) or not 0.0 <= remainder_dt_s < dt_s:
        raise ValueError("native static-program-v2 remainder must satisfy 0 <= remainder < dt")
    native_integrator = {
        "relativistic_boris": "boris",
        "higuera_cary": "higuera_cary",
    }.get(integrator)
    if native_integrator is None:
        raise ValueError(f"unsupported native integrator: {integrator}")
    advertised, capable, reason = _native_static_program_v2_capability(
        native_module,
        precision=backend_selection.precision,
        integrator=integrator,
        selected_backend=backend_selection.selected,
    )
    if not advertised or not capable:
        raise TypeError(
            "eligible native static field program ABI v2 cannot be dispatched: "
            f"{reason}; refusing Python field-sampling fallback"
        )

    descriptor = program.to_json_safe()
    native_backend = "gpu" if backend_selection.selected == "gpu" else "cpu"
    native_result = native_module.run_static_field_program_v2(
        positions=[tuple(float(value) for value in row) for row in position_array],
        momenta=[tuple(float(value) for value in row) for row in momentum_array],
        program=descriptor,
        descriptor_version=program.descriptor_version,
        payload_sha256=program.payload_sha256,
        charge_c=charge_c,
        mass_kg=mass_kg,
        dt_s=dt_s,
        steps=steps,
        remainder_dt_s=remainder_dt_s,
        backend=native_backend,
        precision=backend_selection.precision,
        device_index=device_index,
        integrator=native_integrator,
    )
    callable_name = "tembeam_core.run_static_field_program_v2"
    if not isinstance(native_result, dict):
        raise TypeError(f"{callable_name} must return a dictionary")
    metadata = native_result.get("metadata")
    _validate_native_precision_metadata(
        metadata,
        requested_precision=backend_selection.precision,
        callable_name=callable_name,
    )
    opcode_order = [opcode.type for opcode in program.opcodes]
    expected_backend_used = "cuda" if backend_selection.selected == "gpu" else "cpu"
    required_metadata = {
        "backend_requested": native_backend,
        "backend_used": expected_backend_used,
        "integrator": native_integrator,
        "field_model": "static_field_program_v2",
        "program_abi_version": program.abi_version,
        "descriptor_version": program.descriptor_version,
        "payload_sha256": program.payload_sha256,
        "program_payload_sha256": program.payload_sha256,
        "descriptor_digest_verified": True,
        "opcode_count": len(program.opcodes),
        "field_term_count": len(program.opcodes),
        "opcode_order": opcode_order,
        "source_field_names": [identity.name for identity in program.source_field_order],
        "program_order_preserved": True,
        "remainder_dt_s": remainder_dt_s,
        "has_remainder_step": remainder_dt_s > 0.0,
        "raw_batch_call": True,
        "within_call_program_and_state_residency": True,
        "cross_call_program_residency": False,
        "cross_call_particle_state_residency": False,
    }
    if not isinstance(metadata, dict) or any(
        metadata.get(key) != value for key, value in required_metadata.items()
    ):
        raise ValueError(
            f"{callable_name} returned mismatched descriptor attestation metadata"
        )
    try:
        position_new = np.asarray(native_result["positions"], dtype=np.float64)
        momentum_new = np.asarray(native_result["momenta"], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid state returned by {callable_name}") from exc
    if (
        position_new.shape != position_array.shape
        or momentum_new.shape != momentum_array.shape
        or not np.all(np.isfinite(position_new))
        or not np.all(np.isfinite(momentum_new))
    ):
        raise ValueError(
            "native static field program ABI v2 returned a non-finite or incorrectly "
            "shaped batch state"
        )
    return position_new, momentum_new


def _advance_native_static_program_batch(
    positions: np.ndarray,
    momenta: np.ndarray,
    *,
    program: NativeStaticFieldProgram,
    charge_c: float,
    mass_kg: float,
    dt_s: float,
    steps: int,
    remainder_dt_s: float,
    integrator: str,
    backend_selection,
    native_module,
    device_index: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance a homogeneous cohort with one attested fused-program call."""

    position_array = np.asarray(positions, dtype=np.float64)
    momentum_array = np.asarray(momenta, dtype=np.float64)
    if (
        position_array.ndim != 2
        or position_array.shape[1:] != (3,)
        or momentum_array.shape != position_array.shape
        or position_array.shape[0] == 0
    ):
        raise ValueError(
            "native static-program positions and momenta must be non-empty matching (N, 3) arrays"
        )
    if not (
        np.all(np.isfinite(position_array)) and np.all(np.isfinite(momentum_array))
    ):
        raise ValueError("native static-program positions and momenta must be finite")
    if steps <= 0:
        raise ValueError("native static-program batch steps must be positive")
    if not np.isfinite(remainder_dt_s) or not 0.0 <= remainder_dt_s < dt_s:
        raise ValueError("native static-program remainder must satisfy 0 <= remainder < dt")
    native_integrator = {
        "relativistic_boris": "boris",
        "higuera_cary": "higuera_cary",
    }.get(integrator)
    if native_integrator is None:
        raise ValueError(f"unsupported native integrator: {integrator}")
    capable, reason = _native_static_program_capability(
        native_module,
        precision=backend_selection.precision,
        integrator=integrator,
    )
    if not capable:
        raise TypeError(
            f"eligible native static field program cannot be dispatched: {reason}; "
            "refusing Python field-sampling fallback"
        )
    descriptor = program.to_json_safe()
    glaser_fields = [
        (
            field.peak_magnetic_field_t,
            tuple(field.center_m),
            field.characteristic_length_m,
            field.validity_radius_m,
            tuple(field.validity_axial_domain_m),
        )
        for field in program.glaser_fields
    ]
    native_backend = "gpu" if backend_selection.selected == "gpu" else "cpu"
    native_result = native_module.run_static_field_program_v1(
        positions=[tuple(float(value) for value in row) for row in position_array],
        momenta=[tuple(float(value) for value in row) for row in momentum_array],
        electric_field=tuple(program.uniform.electric_v_per_m),
        magnetic_field=tuple(program.uniform.magnetic_t),
        glaser_fields=glaser_fields,
        charge_c=charge_c,
        mass_kg=mass_kg,
        dt_s=dt_s,
        steps=steps,
        remainder_dt_s=remainder_dt_s,
        backend=native_backend,
        precision=backend_selection.precision,
        device_index=device_index,
        integrator=native_integrator,
    )
    if not isinstance(native_result, dict):
        raise TypeError("tembeam_core.run_static_field_program_v1 must return a dictionary")
    metadata = native_result.get("metadata")
    _validate_native_precision_metadata(
        metadata,
        requested_precision=backend_selection.precision,
        callable_name="tembeam_core.run_static_field_program_v1",
    )
    required_metadata = {
        "field_model": "static_field_program_v1",
        "program_abi_version": descriptor["abi_version"],
        "uniform_aggregate_count": 1,
        "glaser_field_count": len(program.glaser_fields),
        "field_term_count": 1 + len(program.glaser_fields),
        "opcode_order": [
            "uniform_sum",
            *[f"glaser[{index}]" for index in range(len(program.glaser_fields))],
        ],
        "program_order_preserved": True,
        "remainder_dt_s": remainder_dt_s,
        "has_remainder_step": remainder_dt_s > 0.0,
    }
    if not isinstance(metadata, dict) or any(
        metadata.get(key) != value for key, value in required_metadata.items()
    ):
        raise ValueError(
            "tembeam_core.run_static_field_program_v1 returned mismatched program metadata"
        )
    try:
        position_new = np.asarray(native_result["positions"], dtype=np.float64)
        momentum_new = np.asarray(native_result["momenta"], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "invalid state returned by tembeam_core.run_static_field_program_v1"
        ) from exc
    if (
        position_new.shape != position_array.shape
        or momentum_new.shape != momentum_array.shape
        or not np.all(np.isfinite(position_new))
        or not np.all(np.isfinite(momentum_new))
    ):
        raise ValueError(
            "native static field program returned a non-finite or incorrectly shaped batch state"
        )
    return position_new, momentum_new


def _advance_native_glaser_batch(
    positions: np.ndarray,
    momenta: np.ndarray,
    *,
    field: GlaserRoundLensField,
    charge_c: float,
    mass_kg: float,
    dt_s: float,
    steps: int,
    integrator: str,
    backend_selection,
    native_module,
    device_index: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance a homogeneous batch with native spatial Glaser evaluation."""

    position_array = np.asarray(positions, dtype=np.float64)
    momentum_array = np.asarray(momenta, dtype=np.float64)
    if (
        position_array.ndim != 2
        or position_array.shape[1:] != (3,)
        or momentum_array.shape != position_array.shape
        or position_array.shape[0] == 0
    ):
        raise ValueError(
            "native Glaser positions and momenta must be non-empty matching (N, 3) arrays"
        )
    if not (
        np.all(np.isfinite(position_array))
        and np.all(np.isfinite(momentum_array))
    ):
        raise ValueError("native Glaser positions and momenta must be finite")
    if steps <= 0:
        raise ValueError("native Glaser batch steps must be positive")
    native_integrator = {
        "relativistic_boris": "boris",
        "higuera_cary": "higuera_cary",
    }.get(integrator)
    if native_integrator is None:
        raise ValueError(f"unsupported native integrator: {integrator}")
    native_backend = "gpu" if backend_selection.selected == "gpu" else "cpu"
    center_m = tuple(si_value(value, "meter") for value in field.center)
    axial_domain_m = tuple(
        si_value(value, "meter") for value in field.validity_axial_domain
    )
    native_result = native_module.run_glaser_fields(
        positions=[tuple(float(value) for value in row) for row in position_array],
        momenta=[tuple(float(value) for value in row) for row in momentum_array],
        peak_magnetic_field=si_value(field.peak_magnetic_field, "tesla"),
        center=center_m,
        characteristic_length=si_value(field.characteristic_length, "meter"),
        validity_radius=si_value(field.validity_radius, "meter"),
        validity_axial_domain=axial_domain_m,
        charge_c=charge_c,
        mass_kg=mass_kg,
        dt_s=dt_s,
        steps=steps,
        backend=native_backend,
        precision=backend_selection.precision,
        device_index=device_index,
        integrator=native_integrator,
    )
    if not isinstance(native_result, dict):
        raise TypeError("tembeam_core.run_glaser_fields must return a dictionary")
    _validate_native_precision_metadata(
        native_result.get("metadata"),
        requested_precision=backend_selection.precision,
        callable_name="tembeam_core.run_glaser_fields",
    )
    try:
        position_new = np.asarray(native_result["positions"], dtype=np.float64)
        momentum_new = np.asarray(native_result["momenta"], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("invalid state returned by tembeam_core.run_glaser_fields") from exc
    if (
        position_new.shape != position_array.shape
        or momentum_new.shape != momentum_array.shape
        or not np.all(np.isfinite(position_new))
        or not np.all(np.isfinite(momentum_new))
    ):
        raise ValueError(
            "native Glaser backend returned a non-finite or incorrectly shaped batch state"
        )
    return position_new, momentum_new


def _native_rectilinear_is_eligible(fields, native_module) -> bool:
    return (
        native_module is not None
        and len(fields) == 1
        and isinstance(fields[0], RectilinearFieldMap)
        and callable(getattr(native_module, "run_rectilinear_map_fields", None))
    )


def _advance_native_rectilinear_map_batch(
    positions: np.ndarray,
    momenta: np.ndarray,
    *,
    field: RectilinearFieldMap,
    charge_c: float,
    mass_kg: float,
    dt_s: float,
    steps: int,
    remainder_dt_s: float,
    integrator: str,
    backend_selection,
    native_module,
    device_index: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance a homogeneous batch while keeping one field map native-resident."""

    position_array = np.asarray(positions, dtype=np.float64)
    momentum_array = np.asarray(momenta, dtype=np.float64)
    if (
        position_array.ndim != 2
        or position_array.shape[1:] != (3,)
        or momentum_array.shape != position_array.shape
        or position_array.shape[0] == 0
    ):
        raise ValueError(
            "native rectilinear-map positions and momenta must be non-empty matching (N, 3) arrays"
        )
    if not (
        np.all(np.isfinite(position_array))
        and np.all(np.isfinite(momentum_array))
    ):
        raise ValueError("native rectilinear-map positions and momenta must be finite")
    if steps <= 0:
        raise ValueError("native rectilinear-map batch steps must be positive")
    if not np.isfinite(remainder_dt_s) or remainder_dt_s < 0.0 or remainder_dt_s >= dt_s:
        raise ValueError("native rectilinear-map remainder must satisfy 0 <= remainder < dt")

    native_integrator = {
        "relativistic_boris": "boris",
        "higuera_cary": "higuera_cary",
    }.get(integrator)
    if native_integrator is None:
        raise ValueError(f"unsupported native integrator: {integrator}")
    native_backend = "gpu" if backend_selection.selected == "gpu" else "cpu"
    x_axis, y_axis, z_axis, electric, magnetic = field.native_arrays_si()
    native_result = native_module.run_rectilinear_map_fields(
        positions=[tuple(float(value) for value in row) for row in position_array],
        momenta=[tuple(float(value) for value in row) for row in momentum_array],
        x_axis=[float(value) for value in x_axis],
        y_axis=[float(value) for value in y_axis],
        z_axis=[float(value) for value in z_axis],
        electric_field=[
            tuple(float(value) for value in row)
            for row in electric.reshape((-1, 3), order="C")
        ],
        magnetic_field=[
            tuple(float(value) for value in row)
            for row in magnetic.reshape((-1, 3), order="C")
        ],
        charge_c=charge_c,
        mass_kg=mass_kg,
        dt_s=dt_s,
        steps=steps,
        remainder_dt_s=remainder_dt_s,
        out_of_bounds=field.out_of_bounds,
        backend=native_backend,
        precision=backend_selection.precision,
        device_index=device_index,
        integrator=native_integrator,
    )
    if not isinstance(native_result, dict):
        raise TypeError("tembeam_core.run_rectilinear_map_fields must return a dictionary")
    metadata = native_result.get("metadata")
    _validate_native_precision_metadata(
        metadata,
        requested_precision=backend_selection.precision,
        callable_name="tembeam_core.run_rectilinear_map_fields",
    )
    map_storage_precision = (
        "float64" if backend_selection.precision == "float64" else "float32"
    )
    map_scalar_bytes = np.dtype(map_storage_precision).itemsize
    resident_map_bytes = map_scalar_bytes * (
        len(x_axis)
        + len(y_axis)
        + len(z_axis)
        + electric.size
        + magnetic.size
    )
    map_contract = {
        "field_model": "rectilinear_field_map",
        "interpolation": "componentwise_trilinear",
        "map_layout": "c_order_xyz_components",
        "out_of_bounds": field.out_of_bounds,
        "grid_shape": [len(x_axis), len(y_axis), len(z_axis)],
        "remainder_dt_s": remainder_dt_s,
        "map_storage_precision": map_storage_precision,
        "resident_map_bytes": resident_map_bytes,
    }
    if not isinstance(metadata, dict) or any(
        metadata.get(name) != value for name, value in map_contract.items()
    ):
        raise ValueError(
            "tembeam_core.run_rectilinear_map_fields did not attest the requested "
            f"map contract: {map_contract!r}"
        )
    try:
        position_new = np.asarray(native_result["positions"], dtype=np.float64)
        momentum_new = np.asarray(native_result["momenta"], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "invalid state returned by tembeam_core.run_rectilinear_map_fields"
        ) from exc
    if (
        position_new.shape != position_array.shape
        or momentum_new.shape != momentum_array.shape
        or not np.all(np.isfinite(position_new))
        or not np.all(np.isfinite(momentum_new))
    ):
        raise ValueError(
            "native rectilinear-map backend returned a non-finite or incorrectly shaped batch state"
        )
    return position_new, momentum_new


def _validate_native_precision_metadata(
    metadata,
    *,
    requested_precision: str,
    callable_name: str,
) -> None:
    expected = {
        "float64": {
            "state_precision": "float64",
            "field_precision": "float64",
        },
        "mixed_float32_fields": {
            "state_precision": "float64",
            "field_precision": "float32",
        },
        "float32": {
            "state_precision": "float32",
            "field_precision": "float32",
        },
    }[requested_precision]
    required = {
        "precision": requested_precision,
        **expected,
        "diagnostics_precision": "float64",
    }
    if not isinstance(metadata, dict) or any(
        metadata.get(name) != value for name, value in required.items()
    ):
        raise ValueError(
            f"{callable_name} did not attest the requested precision contract: {required!r}"
        )
    if not isinstance(metadata.get("precision_contract"), str) or not metadata[
        "precision_contract"
    ]:
        raise ValueError(f"{callable_name} returned an empty precision_contract")


def _sample_fields_at_predicted_midpoint(
    fields,
    *,
    position: np.ndarray,
    momentum: np.ndarray,
    mass_kg: float,
    time_s: float,
    dt_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample fields at an explicit second-order predicted spatial midpoint."""

    velocity_old = velocity_from_momentum(momentum, mass_kg)
    predicted_midpoint = position + 0.5 * dt_s * velocity_old
    midpoint_time_s = time_s + 0.5 * dt_s
    electric = np.zeros(3, dtype=np.float64)
    magnetic = np.zeros(3, dtype=np.float64)
    for field in fields:
        e_field, b_field = field.evaluate_si(predicted_midpoint, midpoint_time_s)
        electric += e_field
        magnetic += b_field
    return electric, magnetic


def _field_is_structurally_electric_free(field) -> bool:
    """Return whether a static field's electric component is identically zero.

    This is deliberately a structural check. Sampling only the final particle
    position is unsound for finite-support electric fields such as an
    accelerator gap: a particle can gain energy in the gap and finish where
    the electric field evaluates to zero.
    """

    if isinstance(field, UniformField):
        return all(si_value(value, "volt / meter") == 0.0 for value in field.electric)
    if isinstance(field, (GlaserRoundLensField, IdealMagneticMultipoleField)):
        return True
    if isinstance(field, IdealParallelPlateGapField):
        return si_value(field.gap_voltage, "volt") == 0.0
    if isinstance(field, GaussianElectrostaticRoundLensField):
        return si_value(field.peak_potential, "volt") == 0.0
    if isinstance(field, IdealCoaxialBiprismField):
        return si_value(field.wire_voltage, "volt") == 0.0
    if isinstance(field, RectilinearFieldMap):
        return bool(np.all(field.native_arrays_si()[3] == 0.0))
    return False


def _field_is_structurally_magnetic_free(field) -> bool:
    """Return whether a static field's magnetic component is identically zero."""

    if isinstance(field, UniformField):
        return all(si_value(value, "tesla") == 0.0 for value in field.magnetic)
    if isinstance(field, GlaserRoundLensField):
        return si_value(field.peak_magnetic_field, "tesla") == 0.0
    if isinstance(field, IdealMagneticMultipoleField):
        return field.strength_si() == 0.0
    if isinstance(
        field,
        (
            IdealParallelPlateGapField,
            GaussianElectrostaticRoundLensField,
            IdealCoaxialBiprismField,
        ),
    ):
        return True
    if isinstance(field, RectilinearFieldMap):
        return bool(np.all(field.native_arrays_si()[4] == 0.0))
    return False


def _fields_are_structurally_electric_free(fields) -> bool:
    return all(_field_is_structurally_electric_free(field) for field in fields)


def _fields_are_structurally_magnetic_free(fields) -> bool:
    return all(_field_is_structurally_magnetic_free(field) for field in fields)


@dataclass(frozen=True)
class _GapFace:
    field_index: int
    field_name: str
    axis_index: int
    coordinate_m: float
    face: str
    spatial_zero_tolerance_m: float
    spatial_search_guard_m: float


@dataclass(frozen=True)
class _GapFacePlan:
    faces: tuple[_GapFace, ...]
    nonzero_gap_count: int
    event_time_tolerance_s: float
    effective_event_time_tolerance_s: float
    event_max_iterations: int
    execution_precision: str


@dataclass(frozen=True)
class _GapFaceEvent:
    elapsed_s: float
    position_m: np.ndarray
    momentum_kg_m_s: np.ndarray
    field_name: str
    face: str
    final_bracket_width_s: float
    effective_time_tolerance_s: float


@dataclass
class _GapFaceRunDiagnostics:
    accepted_crossing_count: int = 0
    maximum_final_bracket_width_s: float = 0.0
    maximum_effective_time_tolerance_s: float = 0.0
    unresolved_sub_tolerance_same_side_interval_count: int = 0

    def record(self, events: list[_GapFaceEvent], unresolved_count: int = 0) -> None:
        self.accepted_crossing_count += len(events)
        self.unresolved_sub_tolerance_same_side_interval_count += unresolved_count
        if events:
            self.maximum_final_bracket_width_s = max(
                self.maximum_final_bracket_width_s,
                max(event.final_bracket_width_s for event in events),
            )
            self.maximum_effective_time_tolerance_s = max(
                self.maximum_effective_time_tolerance_s,
                max(event.effective_time_tolerance_s for event in events),
            )


@dataclass(frozen=True)
class _GapFaceBracket:
    elapsed_s: float
    position_m: np.ndarray
    momentum_kg_m_s: np.ndarray
    face: _GapFace
    final_bracket_width_s: float
    effective_time_tolerance_s: float


def _compile_gap_face_plan(
    fields,
    simulation,
    backend_selection,
) -> _GapFacePlan | None:
    """Compile nonzero execution-precision hard-gap faces once per run."""

    precision = backend_selection.precision
    faces: list[_GapFace] = []
    nonzero_gap_count = 0
    for field_index, field in enumerate(fields):
        if not isinstance(field, IdealParallelPlateGapField):
            continue
        axis_index = field._axis_index
        center = si_value(field.center[axis_index], "meter")
        length = si_value(field.gap_length, "meter")
        voltage = si_value(field.gap_voltage, "volt")
        if precision == "float32":
            center_exec = np.float32(center)
            length_exec = np.float32(length)
            voltage_exec = np.float32(voltage)
            half_exec = np.float32(0.5) * length_exec
            electric_exec = np.float32(-voltage_exec / length_exec)
            lower = float(np.float32(center_exec - half_exec))
            upper = float(np.float32(center_exec + half_exec))
        else:
            center_exec = float(center)
            length_exec = float(length)
            lower = center_exec - 0.5 * length_exec
            upper = center_exec + 0.5 * length_exec
            electric_exec = (
                np.float32(-voltage / length)
                if precision == "mixed_float32_fields"
                else -voltage / length
            )
        if float(electric_exec) == 0.0:
            continue
        nonzero_gap_count += 1
        for face_name, coordinate in (("upstream", lower), ("downstream", upper)):
            # Even full-FP32 native positions and faces are widened exactly to
            # binary64 at the Python boundary. Topological ownership therefore
            # needs only a binary64 equality floor; an f32-ULP band would erase
            # real crossings near translated faces.
            spacing = abs(float(np.spacing(np.asarray(coordinate, dtype=np.float64))))
            state_grid_spacing = (
                abs(float(np.spacing(np.float32(coordinate))))
                if precision == "float32"
                else 0.0
            )
            faces.append(
                _GapFace(
                    field_index=field_index,
                    field_name=field.name,
                    axis_index=axis_index,
                    coordinate_m=coordinate,
                    face=face_name,
                    spatial_zero_tolerance_m=max(8.0 * spacing, np.finfo(float).tiny),
                    spatial_search_guard_m=state_grid_spacing,
                )
            )
    if not faces:
        return None
    configured_tolerance_s = si_value(
        simulation.solver.event_time_tolerance, "second"
    )
    representability_floor_s = max(
        (face.spatial_search_guard_m / SPEED_OF_LIGHT_M_S for face in faces),
        default=0.0,
    )
    return _GapFacePlan(
        faces=tuple(faces),
        nonzero_gap_count=nonzero_gap_count,
        event_time_tolerance_s=configured_tolerance_s,
        effective_event_time_tolerance_s=max(
            configured_tolerance_s,
            representability_floor_s,
        ),
        event_max_iterations=simulation.solver.event_max_iterations,
        execution_precision=precision,
    )


def _gap_face_sign(position: np.ndarray, face: _GapFace) -> int:
    distance = float(position[face.axis_index]) - face.coordinate_m
    if abs(distance) <= face.spatial_zero_tolerance_m:
        return 0
    return -1 if distance < 0.0 else 1


def _gap_faces_crossed(
    start_position: np.ndarray,
    end_position: np.ndarray,
    faces: tuple[_GapFace, ...],
) -> list[_GapFace]:
    crossed: list[_GapFace] = []
    for face in faces:
        start_sign = _gap_face_sign(start_position, face)
        end_sign = _gap_face_sign(end_position, face)
        if start_sign != 0 and (end_sign == 0 or end_sign != start_sign):
            crossed.append(face)
    return crossed


def _gap_face_is_resolved_departure(
    *,
    start_sign: int,
    end_sign: int,
    start_momentum: np.ndarray,
    end_momentum: np.ndarray,
    face: _GapFace,
) -> bool:
    if start_sign != 0:
        return False
    start_normal = float(start_momentum[face.axis_index])
    end_normal = float(end_momentum[face.axis_index])
    start_direction = 0 if start_normal == 0.0 else (-1 if start_normal < 0.0 else 1)
    end_direction = 0 if end_normal == 0.0 else (-1 if end_normal < 0.0 else 1)
    if end_sign == 0:
        # A full-f32 state may remain on the same representable face for many
        # tiny trial durations. Consistent nonzero normal momentum identifies
        # that plateau as a departure, not an unresolved zero-time recross.
        return start_direction != 0 and end_direction == start_direction
    return start_direction in (0, end_sign) and end_direction == end_sign


def _gap_faces_uncertain(
    start_position: np.ndarray,
    end_position: np.ndarray,
    start_momentum: np.ndarray,
    end_momentum: np.ndarray,
    duration_s: float,
    faces: tuple[_GapFace, ...],
) -> bool:
    maximum_travel_m = SPEED_OF_LIGHT_M_S * duration_s
    for face in faces:
        start_sign = _gap_face_sign(start_position, face)
        end_sign = _gap_face_sign(end_position, face)
        if _gap_face_is_resolved_departure(
            start_sign=start_sign,
            end_sign=end_sign,
            start_momentum=start_momentum,
            end_momentum=end_momentum,
            face=face,
        ):
            # A face departure in the same direction at both endpoints is not
            # itself a crossing. A reversed direction remains uncertain and
            # is subdivided so a later recross cannot hide behind same-side
            # endpoints.
            continue
        start_distance = abs(
            float(start_position[face.axis_index]) - face.coordinate_m
        )
        end_distance = abs(float(end_position[face.axis_index]) - face.coordinate_m)
        if min(start_distance, end_distance) <= (
            maximum_travel_m + face.spatial_zero_tolerance_m
        ):
            return True
    return False


def _gap_face_safe_prefix_duration_s(
    position: np.ndarray,
    momentum: np.ndarray,
    end_position: np.ndarray,
    end_momentum: np.ndarray,
    faces: tuple[_GapFace, ...],
) -> float:
    """Return a relativistically crossing-free prefix, including state-grid guard."""

    safe_durations: list[float] = []
    for face in faces:
        start_sign = _gap_face_sign(position, face)
        end_sign = _gap_face_sign(end_position, face)
        if _gap_face_is_resolved_departure(
            start_sign=start_sign,
            end_sign=end_sign,
            start_momentum=momentum,
            end_momentum=end_momentum,
            face=face,
        ):
            continue
        distance_m = abs(float(position[face.axis_index]) - face.coordinate_m)
        guarded_distance_m = max(
            0.0,
            distance_m
            - face.spatial_zero_tolerance_m
            - face.spatial_search_guard_m,
        )
        safe_durations.append(guarded_distance_m / SPEED_OF_LIGHT_M_S)
    return min(safe_durations, default=0.0)


def _gap_face_local_time_tolerance_s(
    plan: _GapFacePlan,
    start_momentum: np.ndarray,
    end_momentum: np.ndarray,
    mass_kg: float,
) -> float:
    tolerance_s = plan.effective_event_time_tolerance_s
    if plan.execution_precision != "float32":
        return tolerance_s
    start_velocity = velocity_from_momentum(start_momentum, mass_kg)
    end_velocity = velocity_from_momentum(end_momentum, mass_kg)
    for face in plan.faces:
        normal_speed_m_s = max(
            abs(float(start_velocity[face.axis_index])),
            abs(float(end_velocity[face.axis_index])),
        )
        if normal_speed_m_s > 0.0:
            # Two state-grid intervals ensure a quantized endpoint can depart
            # one face value and expose the adjacent topological side.
            tolerance_s = max(
                tolerance_s,
                2.0 * face.spatial_search_guard_m / normal_speed_m_s,
            )
    return tolerance_s


def _advance_unsplit_sampled_step(
    fields,
    *,
    position: np.ndarray,
    momentum: np.ndarray,
    charge_c: float,
    mass_kg: float,
    time_s: float,
    dt_s: float,
    integrator: str,
    backend_selection,
    native_module,
    device_index: int,
    native_static_program_v2: NativeStaticFieldProgramV2 | None = None,
    native_static_program_v2_execution: _NativeStaticProgramV2Execution | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if native_static_program_v2_execution is not None:
        positions, momenta = native_static_program_v2_execution.advance(
            np.asarray([position], dtype=np.float64),
            np.asarray([momentum], dtype=np.float64),
            charge_c=charge_c,
            mass_kg=mass_kg,
            dt_s=dt_s,
            steps=1,
            remainder_dt_s=0.0,
        )
        return positions[0], momenta[0]
    if native_static_program_v2 is not None:
        positions, momenta = _advance_native_static_program_v2_batch(
            np.asarray([position], dtype=np.float64),
            np.asarray([momentum], dtype=np.float64),
            program=native_static_program_v2,
            charge_c=charge_c,
            mass_kg=mass_kg,
            dt_s=dt_s,
            steps=1,
            remainder_dt_s=0.0,
            integrator=integrator,
            backend_selection=backend_selection,
            native_module=native_module,
            device_index=device_index,
        )
        return positions[0], momenta[0]
    if _native_glaser_is_eligible(fields, native_module):
        positions, momenta = _advance_native_glaser_batch(
            np.asarray([position], dtype=np.float64),
            np.asarray([momentum], dtype=np.float64),
            field=fields[0],
            charge_c=charge_c,
            mass_kg=mass_kg,
            dt_s=dt_s,
            steps=1,
            integrator=integrator,
            backend_selection=backend_selection,
            native_module=native_module,
            device_index=device_index,
        )
        return positions[0], momenta[0]
    electric, magnetic = _sample_fields_at_predicted_midpoint(
        fields,
        position=position,
        momentum=momentum,
        mass_kg=mass_kg,
        time_s=time_s,
        dt_s=dt_s,
    )
    return _advance_state(
        position,
        momentum,
        charge_c=charge_c,
        mass_kg=mass_kg,
        electric=electric,
        magnetic=magnetic,
        dt_s=dt_s,
        integrator=integrator,
        backend_selection=backend_selection,
        native_module=native_module,
        device_index=device_index,
    )


def _search_first_gap_face(
    *,
    position: np.ndarray,
    momentum: np.ndarray,
    time_s: float,
    duration_s: float,
    plan: _GapFacePlan,
    mass_kg: float,
    advance_raw,
    preserve_unsplit_endpoint: bool,
    depth: int = 0,
    allow_safe_prefix: bool = True,
) -> tuple[_GapFaceBracket | None, np.ndarray, np.ndarray, int]:
    """Find the first support transition on a recursively bounded path."""

    end_position, end_momentum = advance_raw(
        position, momentum, time_s, duration_s
    )
    crossed = _gap_faces_crossed(position, end_position, plan.faces)
    uncertain = bool(crossed) or _gap_faces_uncertain(
        position,
        end_position,
        momentum,
        end_momentum,
        duration_s,
        plan.faces,
    )
    if not uncertain:
        return None, end_position, end_momentum, 0
    local_time_tolerance_s = _gap_face_local_time_tolerance_s(
        plan,
        momentum,
        end_momentum,
        mass_kg,
    )
    if duration_s <= local_time_tolerance_s:
        if crossed:
            face = min(
                crossed,
                key=lambda item: (item.field_index, item.face, item.axis_index),
            )
            return (
                _GapFaceBracket(
                    elapsed_s=duration_s,
                    position_m=np.asarray(end_position, dtype=np.float64),
                    momentum_kg_m_s=np.asarray(end_momentum, dtype=np.float64),
                    face=face,
                    final_bracket_width_s=duration_s,
                    effective_time_tolerance_s=local_time_tolerance_s,
                ),
                end_position,
                end_momentum,
                0,
            )
        # A same-side departure and return wholly inside this interval is below
        # the declared temporal event resolution. Keep the bounded residual
        # explicit in provenance instead of inventing an unbracketed crossing.
        return None, end_position, end_momentum, 1
    if depth >= plan.event_max_iterations:
        raise RuntimeError(
            "hard gap face event_time_tolerance could not be met within "
            f"event_max_iterations={plan.event_max_iterations}"
        )

    safe_prefix_s = (
        _gap_face_safe_prefix_duration_s(
            position,
            momentum,
            end_position,
            end_momentum,
            plan.faces,
        )
        if allow_safe_prefix
        else 0.0
    )
    if (
        safe_prefix_s > 0.0
        and safe_prefix_s < duration_s
        and time_s + safe_prefix_s > time_s
    ):
        prefix_position, prefix_momentum = advance_raw(
            position,
            momentum,
            time_s,
            safe_prefix_s,
        )
        if not _gap_faces_crossed(position, prefix_position, plan.faces):
            bracket, final_position, final_momentum, unresolved = (
                _search_first_gap_face(
                    position=prefix_position,
                    momentum=prefix_momentum,
                    time_s=time_s + safe_prefix_s,
                    duration_s=duration_s - safe_prefix_s,
                    plan=plan,
                    mass_kg=mass_kg,
                    advance_raw=advance_raw,
                    preserve_unsplit_endpoint=preserve_unsplit_endpoint,
                    depth=depth + 1,
                    allow_safe_prefix=False,
                )
            )
            if bracket is not None:
                bracket = _GapFaceBracket(
                    elapsed_s=safe_prefix_s + bracket.elapsed_s,
                    position_m=bracket.position_m,
                    momentum_kg_m_s=bracket.momentum_kg_m_s,
                    face=bracket.face,
                    final_bracket_width_s=bracket.final_bracket_width_s,
                    effective_time_tolerance_s=bracket.effective_time_tolerance_s,
                )
            return (
                bracket,
                (
                    end_position
                    if bracket is None and preserve_unsplit_endpoint
                    else final_position
                ),
                (
                    end_momentum
                    if bracket is None and preserve_unsplit_endpoint
                    else final_momentum
                ),
                unresolved,
            )

    first_duration = 0.5 * duration_s
    second_duration = duration_s - first_duration
    first_bracket, midpoint_position, midpoint_momentum, first_unresolved = (
        _search_first_gap_face(
            position=position,
            momentum=momentum,
            time_s=time_s,
            duration_s=first_duration,
            plan=plan,
            mass_kg=mass_kg,
            advance_raw=advance_raw,
            preserve_unsplit_endpoint=preserve_unsplit_endpoint,
            depth=depth + 1,
            allow_safe_prefix=False,
        )
    )
    if first_bracket is not None:
        return first_bracket, midpoint_position, midpoint_momentum, first_unresolved
    second_bracket, final_position, final_momentum, second_unresolved = (
        _search_first_gap_face(
            position=midpoint_position,
            momentum=midpoint_momentum,
            time_s=time_s + first_duration,
            duration_s=second_duration,
            plan=plan,
            mass_kg=mass_kg,
            advance_raw=advance_raw,
            preserve_unsplit_endpoint=preserve_unsplit_endpoint,
            depth=depth + 1,
            allow_safe_prefix=False,
        )
    )
    if second_bracket is not None:
        second_bracket = _GapFaceBracket(
            elapsed_s=first_duration + second_bracket.elapsed_s,
            position_m=second_bracket.position_m,
            momentum_kg_m_s=second_bracket.momentum_kg_m_s,
            face=second_bracket.face,
            final_bracket_width_s=second_bracket.final_bracket_width_s,
            effective_time_tolerance_s=second_bracket.effective_time_tolerance_s,
        )
    return (
        second_bracket,
        (
            end_position
            if second_bracket is None and preserve_unsplit_endpoint
            else final_position
        ),
        (
            end_momentum
            if second_bracket is None and preserve_unsplit_endpoint
            else final_momentum
        ),
        first_unresolved + second_unresolved,
    )


def _advance_sampled_step(
    fields,
    *,
    position: np.ndarray,
    momentum: np.ndarray,
    charge_c: float,
    mass_kg: float,
    time_s: float,
    dt_s: float,
    integrator: str,
    backend_selection,
    native_module,
    device_index: int,
    native_static_program_v2: NativeStaticFieldProgramV2 | None = None,
    native_static_program_v2_execution: _NativeStaticProgramV2Execution | None = None,
    gap_face_plan: _GapFacePlan | None = None,
    gap_event_collector: list[_GapFaceEvent] | None = None,
    gap_event_time_offset_s: float = 0.0,
    gap_unresolved_counter: list[int] | None = None,
    gap_preserve_unsplit_endpoint: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance one outer step, splitting every resolved hard-gap face."""

    if gap_face_plan is None:
        return _advance_unsplit_sampled_step(
            fields,
            position=position,
            momentum=momentum,
            charge_c=charge_c,
            mass_kg=mass_kg,
            time_s=time_s,
            dt_s=dt_s,
            integrator=integrator,
            backend_selection=backend_selection,
            native_module=native_module,
            device_index=device_index,
            native_static_program_v2=native_static_program_v2,
            native_static_program_v2_execution=native_static_program_v2_execution,
        )

    def advance_raw(current_position, current_momentum, current_time_s, duration_s):
        return _advance_unsplit_sampled_step(
            fields,
            position=current_position,
            momentum=current_momentum,
            charge_c=charge_c,
            mass_kg=mass_kg,
            time_s=current_time_s,
            dt_s=duration_s,
            integrator=integrator,
            backend_selection=backend_selection,
            native_module=native_module,
            device_index=device_index,
            native_static_program_v2=native_static_program_v2,
            native_static_program_v2_execution=native_static_program_v2_execution,
        )

    current_position = np.asarray(position, dtype=np.float64)
    current_momentum = np.asarray(momentum, dtype=np.float64)
    elapsed_s = 0.0
    remaining_s = dt_s
    unresolved_count = 0
    crossing_count = 0
    # Replaying recursively tiny slices through a full-f32 native state can
    # quantize every displacement to zero. Preserve each enclosing raw endpoint
    # during localization so subdivision observes the native execution path
    # instead of creating an artificial f32 step-size stall.
    preserve_unsplit_endpoint = (
        gap_preserve_unsplit_endpoint
        or gap_face_plan.execution_precision == "float32"
    )
    while remaining_s > 0.0:
        bracket, end_position, end_momentum, unresolved = _search_first_gap_face(
            position=current_position,
            momentum=current_momentum,
            time_s=time_s + elapsed_s,
            duration_s=remaining_s,
            plan=gap_face_plan,
            mass_kg=mass_kg,
            advance_raw=advance_raw,
            preserve_unsplit_endpoint=preserve_unsplit_endpoint,
        )
        unresolved_count += unresolved
        if bracket is None:
            current_position = np.asarray(end_position, dtype=np.float64)
            current_momentum = np.asarray(end_momentum, dtype=np.float64)
            elapsed_s = dt_s
            remaining_s = 0.0
            break
        if bracket.elapsed_s <= 0.0 or time_s + elapsed_s + bracket.elapsed_s == time_s + elapsed_s:
            raise RuntimeError("hard gap face splitting could not make positive time progress")
        crossing_group = sorted(
            _gap_faces_crossed(
                current_position,
                bracket.position_m,
                gap_face_plan.faces,
            ),
            key=lambda item: (item.field_index, item.face, item.axis_index),
        )
        if not crossing_group:
            crossing_group = [bracket.face]
        crossing_count += len(crossing_group)
        if crossing_count > gap_face_plan.event_max_iterations:
            raise RuntimeError(
                "hard gap face crossing count exhausted event_max_iterations within one "
                "accepted outer step"
            )
        event_position = np.asarray(bracket.position_m, dtype=np.float64).copy()
        for face in crossing_group:
            event_position[face.axis_index] = face.coordinate_m
        event_momentum = np.asarray(bracket.momentum_kg_m_s, dtype=np.float64).copy()
        elapsed_s += bracket.elapsed_s
        remaining_s = max(0.0, dt_s - elapsed_s)
        if gap_event_collector is not None:
            gap_event_collector.extend(
                _GapFaceEvent(
                    elapsed_s=gap_event_time_offset_s + elapsed_s,
                    position_m=event_position.copy(),
                    momentum_kg_m_s=event_momentum.copy(),
                    field_name=face.field_name,
                    face=face.face,
                    final_bracket_width_s=bracket.final_bracket_width_s,
                    effective_time_tolerance_s=bracket.effective_time_tolerance_s,
                )
                for face in crossing_group
            )
        current_position = event_position
        current_momentum = event_momentum
        if remaining_s <= gap_face_plan.effective_event_time_tolerance_s:
            if remaining_s > 0.0:
                current_position, current_momentum = advance_raw(
                    current_position,
                    current_momentum,
                    time_s + elapsed_s,
                    remaining_s,
                )
            elapsed_s = dt_s
            remaining_s = 0.0
    if gap_unresolved_counter is not None:
        gap_unresolved_counter.append(unresolved_count)
    return current_position, current_momentum


def _refined_two_half_step(
    fields,
    *,
    position: np.ndarray,
    momentum: np.ndarray,
    charge_c: float,
    mass_kg: float,
    time_s: float,
    dt_s: float,
    integrator: str,
    backend_selection,
    native_module,
    device_index: int,
    native_static_program_v2: NativeStaticFieldProgramV2 | None = None,
    native_static_program_v2_execution: _NativeStaticProgramV2Execution | None = None,
    gap_face_plan: _GapFacePlan | None = None,
    gap_event_collector: list[_GapFaceEvent] | None = None,
    gap_event_time_offset_s: float = 0.0,
    gap_unresolved_counter: list[int] | None = None,
    gap_preserve_unsplit_endpoint: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    half_dt_s = 0.5 * dt_s
    midpoint_position, midpoint_momentum = _advance_sampled_step(
        fields,
        position=position,
        momentum=momentum,
        charge_c=charge_c,
        mass_kg=mass_kg,
        time_s=time_s,
        dt_s=half_dt_s,
        integrator=integrator,
        backend_selection=backend_selection,
        native_module=native_module,
        device_index=device_index,
        native_static_program_v2=native_static_program_v2,
        native_static_program_v2_execution=native_static_program_v2_execution,
        gap_face_plan=gap_face_plan,
        gap_event_collector=gap_event_collector,
        gap_event_time_offset_s=gap_event_time_offset_s,
        gap_unresolved_counter=gap_unresolved_counter,
        gap_preserve_unsplit_endpoint=gap_preserve_unsplit_endpoint,
    )
    return _advance_sampled_step(
        fields,
        position=midpoint_position,
        momentum=midpoint_momentum,
        charge_c=charge_c,
        mass_kg=mass_kg,
        time_s=time_s + half_dt_s,
        dt_s=half_dt_s,
        integrator=integrator,
        backend_selection=backend_selection,
        native_module=native_module,
        device_index=device_index,
        native_static_program_v2=native_static_program_v2,
        native_static_program_v2_execution=native_static_program_v2_execution,
        gap_face_plan=gap_face_plan,
        gap_event_collector=gap_event_collector,
        gap_event_time_offset_s=gap_event_time_offset_s + half_dt_s,
        gap_unresolved_counter=gap_unresolved_counter,
        gap_preserve_unsplit_endpoint=gap_preserve_unsplit_endpoint,
    )


def _step_doubling_trial(
    fields,
    *,
    position: np.ndarray,
    momentum: np.ndarray,
    charge_c: float,
    mass_kg: float,
    time_s: float,
    dt_s: float,
    integrator: str,
    backend_selection,
    native_module,
    device_index: int,
    native_static_program_v2: NativeStaticFieldProgramV2 | None = None,
    native_static_program_v2_execution: _NativeStaticProgramV2Execution | None = None,
    gap_face_plan: _GapFacePlan | None = None,
    refined_gap_event_collector: list[_GapFaceEvent] | None = None,
    refined_gap_unresolved_counter: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    full_position, full_momentum = _advance_sampled_step(
        fields,
        position=position,
        momentum=momentum,
        charge_c=charge_c,
        mass_kg=mass_kg,
        time_s=time_s,
        dt_s=dt_s,
        integrator=integrator,
        backend_selection=backend_selection,
        native_module=native_module,
        device_index=device_index,
        native_static_program_v2=native_static_program_v2,
        native_static_program_v2_execution=native_static_program_v2_execution,
        gap_face_plan=gap_face_plan,
        gap_preserve_unsplit_endpoint=True,
    )
    refined_position, refined_momentum = _refined_two_half_step(
        fields,
        position=position,
        momentum=momentum,
        charge_c=charge_c,
        mass_kg=mass_kg,
        time_s=time_s,
        dt_s=dt_s,
        integrator=integrator,
        backend_selection=backend_selection,
        native_module=native_module,
        device_index=device_index,
        native_static_program_v2=native_static_program_v2,
        native_static_program_v2_execution=native_static_program_v2_execution,
        gap_face_plan=gap_face_plan,
        gap_event_collector=refined_gap_event_collector,
        gap_unresolved_counter=refined_gap_unresolved_counter,
        gap_preserve_unsplit_endpoint=True,
    )
    return full_position, full_momentum, refined_position, refined_momentum


def _normalized_step_doubling_error(
    full_position: np.ndarray,
    full_momentum: np.ndarray,
    refined_position: np.ndarray,
    refined_momentum: np.ndarray,
    *,
    position_absolute_tolerance_m: float,
    momentum_absolute_tolerance_kg_m_s: float,
    relative_tolerance: float,
) -> float:
    # The selected pushers are second order, hence 2**2 - 1 = 3.
    position_estimate = np.abs(refined_position - full_position) / 3.0
    momentum_estimate = np.abs(refined_momentum - full_momentum) / 3.0
    position_scale = position_absolute_tolerance_m + relative_tolerance * np.maximum(
        np.abs(refined_position), np.abs(full_position)
    )
    momentum_scale = momentum_absolute_tolerance_kg_m_s + relative_tolerance * np.maximum(
        np.abs(refined_momentum), np.abs(full_momentum)
    )
    return float(
        max(
            np.max(position_estimate / position_scale),
            np.max(momentum_estimate / momentum_scale),
        )
    )


@dataclass(frozen=True)
class _AdaptiveAdvance:
    position: np.ndarray
    momentum: np.ndarray
    accepted_dt_s: float
    next_dt_s: float
    normalized_error: float
    rejected_trials: int
    gap_face_events: tuple[_GapFaceEvent, ...] = ()
    unresolved_gap_face_intervals: int = 0


def _adaptive_advance(
    simulation,
    *,
    fields,
    position: np.ndarray,
    momentum: np.ndarray,
    charge_c: float,
    mass_kg: float,
    time_s: float,
    proposed_dt_s: float,
    boundary_remaining_s: float | None,
    backend_selection,
    native_module,
    particle_id: int,
    native_static_program_v2: NativeStaticFieldProgramV2 | None = None,
    native_static_program_v2_execution: _NativeStaticProgramV2Execution | None = None,
    gap_face_plan: _GapFacePlan | None = None,
) -> _AdaptiveAdvance:
    settings = simulation.solver.adaptive
    minimum_step_s = si_value(settings.minimum_step, "second")
    maximum_step_s = si_value(settings.maximum_step, "second")
    position_atol_m = si_value(settings.position_absolute_tolerance, "meter")
    momentum_atol = si_value(
        settings.momentum_absolute_tolerance, "kilogram * meter / second"
    )
    trial_dt_s = min(max(proposed_dt_s, minimum_step_s), maximum_step_s)
    if boundary_remaining_s is not None:
        trial_dt_s = min(trial_dt_s, boundary_remaining_s)
    rejected_trials = 0

    while True:
        if not np.isfinite(trial_dt_s) or trial_dt_s <= 0.0:
            raise RuntimeError(
                f"adaptive stepping produced an invalid trial step for particle {particle_id}"
            )
        refined_gap_events: list[_GapFaceEvent] = []
        refined_unresolved_counts: list[int] = []
        full_position, full_momentum, refined_position, refined_momentum = (
            _step_doubling_trial(
                fields,
                position=position,
                momentum=momentum,
                charge_c=charge_c,
                mass_kg=mass_kg,
                time_s=time_s,
                dt_s=trial_dt_s,
                integrator=simulation.solver.integrator,
                backend_selection=backend_selection,
                native_module=native_module,
                device_index=simulation.backend.device_index,
                native_static_program_v2=native_static_program_v2,
                native_static_program_v2_execution=(
                    native_static_program_v2_execution
                ),
                gap_face_plan=gap_face_plan,
                refined_gap_event_collector=refined_gap_events,
                refined_gap_unresolved_counter=refined_unresolved_counts,
            )
        )
        error = _normalized_step_doubling_error(
            full_position,
            full_momentum,
            refined_position,
            refined_momentum,
            position_absolute_tolerance_m=position_atol_m,
            momentum_absolute_tolerance_kg_m_s=momentum_atol,
            relative_tolerance=settings.relative_tolerance,
        )
        if not np.isfinite(error):
            raise RuntimeError(
                f"adaptive local-error estimate became non-finite for particle {particle_id}"
            )
        factor = (
            settings.maximum_factor
            if error == 0.0
            else settings.safety_factor * error ** (-1.0 / 3.0)
        )
        factor = float(np.clip(factor, settings.minimum_factor, settings.maximum_factor))
        if error <= 1.0:
            next_dt_s = float(np.clip(trial_dt_s * factor, minimum_step_s, maximum_step_s))
            return _AdaptiveAdvance(
                position=refined_position,
                momentum=refined_momentum,
                accepted_dt_s=trial_dt_s,
                next_dt_s=next_dt_s,
                normalized_error=error,
                rejected_trials=rejected_trials,
                gap_face_events=tuple(refined_gap_events),
                unresolved_gap_face_intervals=sum(refined_unresolved_counts),
            )

        rejected_trials += 1
        at_minimum = trial_dt_s <= minimum_step_s * (1.0 + 8.0 * np.finfo(float).eps)
        if at_minimum:
            raise RuntimeError(
                "adaptive stepping cannot satisfy the requested local tolerance for particle "
                f"{particle_id} at minimum_step={minimum_step_s:.17g} s "
                f"(normalized error {error:.6g})"
            )
        if rejected_trials >= settings.rejection_limit:
            raise RuntimeError(
                "adaptive stepping exhausted rejection_limit="
                f"{settings.rejection_limit} for particle {particle_id} "
                f"(last normalized error {error:.6g})"
            )
        reduced_dt_s = max(minimum_step_s, trial_dt_s * min(factor, 1.0))
        if reduced_dt_s >= trial_dt_s:
            raise RuntimeError(
                f"adaptive stepping cannot reduce the rejected step for particle {particle_id}"
            )
        trial_dt_s = reduced_dt_s


@dataclass
class _AdaptiveRunDiagnostics:
    enabled: bool
    accepted_steps: int = 0
    rejected_trials: int = 0
    minimum_accepted_step_s: float = np.inf
    maximum_accepted_step_s: float = 0.0
    maximum_accepted_normalized_error: float = 0.0

    def record(self, advance: _AdaptiveAdvance) -> None:
        self.accepted_steps += 1
        self.rejected_trials += advance.rejected_trials
        self.minimum_accepted_step_s = min(
            self.minimum_accepted_step_s, advance.accepted_dt_s
        )
        self.maximum_accepted_step_s = max(
            self.maximum_accepted_step_s, advance.accepted_dt_s
        )
        self.maximum_accepted_normalized_error = max(
            self.maximum_accepted_normalized_error, advance.normalized_error
        )


@dataclass(frozen=True)
class _ConsumedEventStep:
    position: np.ndarray
    momentum: np.ndarray
    elapsed_s: float
    crossed_domain_boundary: bool
    loss_termination: str | None
    observation_hits: tuple[ObservationHit, ...]
    loss_events: tuple[LossEvent, ...]
    aperture_intersection_events: tuple[ApertureIntersectionEvent, ...]
    warnings: tuple[str, ...]


def _aperture_crossing_direction(
    component: Aperture,
    momentum_kg_m_s: np.ndarray,
    *,
    contact_kind: str,
) -> str:
    local_momentum = component.transform.global_to_local_vector_si(momentum_kg_m_s)
    local_normal_momentum = float(local_momentum[2])
    if local_normal_momentum > 0.0:
        return "positive_local_z"
    if local_normal_momentum < 0.0:
        return "negative_local_z"
    if contact_kind == "initial_state_ownership":
        return "tangential_initial_contact"
    raise ValueError(
        "located aperture plane crossing has zero local-normal kinetic momentum"
    )


def _initial_geometry_events(
    simulation,
    *,
    particle_id: int,
    position_m: np.ndarray,
    momentum_kg_m_s: np.ndarray,
    time_s: float,
    aperture_encounter_counts: dict[str, int],
) -> tuple[
    tuple[ObservationHit, ...],
    tuple[LossEvent, ...],
    tuple[ApertureIntersectionEvent, ...],
]:
    """Consume enabled geometry that owns the particle's initial state.

    Planes own an initial state only at exact local ``z = 0``. Closed solids
    own states inside or on their boundary. Later plane steps suppress a
    start-on-surface bracket, so this explicit initialization records or
    absorbs once without duplicate hits.
    """

    observation_hits: list[ObservationHit] = []
    loss_events: list[LossEvent] = []
    aperture_intersection_events: list[ApertureIntersectionEvent] = []
    for component in sorted(
        (
            item
            for item in simulation.components
            if item.enabled and isinstance(item, (ObservationPlane, Aperture, SolidBoundary))
        ),
        key=lambda item: item.name,
    ):
        local_position = component.transform.global_to_local_point_si(position_m)
        state = {
            "component_name": component.name,
            "particle_id": particle_id,
            "time_s": time_s,
            "position_m": tuple(float(value) for value in position_m),
            "momentum_kg_m_s": tuple(float(value) for value in momentum_kg_m_s),
            "local_position_m": tuple(float(value) for value in local_position),
        }
        if isinstance(component, ObservationPlane):
            if float(local_position[2]) == 0.0 and observation_contains_local(
                component, local_position
            ):
                observation_hits.append(ObservationHit(**state))
        elif isinstance(component, Aperture):
            if float(local_position[2]) != 0.0:
                continue
            transmitted = aperture_transmits_local(component, local_position)
            if simulation.outputs.aperture_intersection_events:
                encounter_index = aperture_encounter_counts.get(component.name, 0)
                aperture_intersection_events.append(
                    ApertureIntersectionEvent(
                        **state,
                        contact_kind="initial_state_ownership",
                        crossing_direction=_aperture_crossing_direction(
                            component,
                            momentum_kg_m_s,
                            contact_kind="initial_state_ownership",
                        ),
                        encounter_index=encounter_index,
                        outcome="transmitted" if transmitted else "blocked",
                        policy="transmit" if transmitted else component.interaction,
                    )
                )
                aperture_encounter_counts[component.name] = encounter_index + 1
            if transmitted:
                continue
            loss_events.append(
                LossEvent(
                    **state,
                    policy=component.interaction,
                    decision_local_position_m=state["local_position_m"],
                )
            )
        elif solid_contains_local(
            component,
            local_position,
            spatial_tolerance_m=si_value(
                simulation.solver.solid_event_spatial_tolerance_floor, "meter"
            ),
        ):
            material = component.materials[0]
            loss_events.append(
                LossEvent(
                    **state,
                    reason="material_entry",
                    policy=component.interaction,
                    decision_local_position_m=state["local_position_m"],
                    material_name=material.name,
                    material_identifier=material.identifier,
                    material_source=material.source,
                    component_provenance_source=component.provenance.source,
                    event_spatial_tolerance_m=si_value(
                        simulation.solver.solid_event_spatial_tolerance_floor, "meter"
                    ),
                    solid_event_subdivisions=simulation.solver.solid_event_subdivisions,
                )
            )
    return (
        tuple(observation_hits),
        tuple(loss_events),
        tuple(aperture_intersection_events),
    )


def _consume_step_with_geometry_events(
    simulation,
    *,
    fields,
    particle_id: int,
    position_before: np.ndarray,
    momentum_before: np.ndarray,
    position_after: np.ndarray,
    momentum_after: np.ndarray,
    charge_c: float,
    mass_kg: float,
    time_s: float,
    dt_s: float,
    backend_selection,
    native_module,
    aperture_encounter_counts: dict[str, int],
    native_static_program_v2: NativeStaticFieldProgramV2 | None = None,
    native_static_program_v2_execution: _NativeStaticProgramV2Execution | None = None,
    gap_face_plan: _GapFacePlan | None = None,
) -> _ConsumedEventStep:
    """Inspect one accepted path, process ordered events, and preserve passive endpoints."""

    geometry_components = [
        component
        for component in simulation.components
        if component.enabled and isinstance(component, (ObservationPlane, Aperture, SolidBoundary))
    ]
    if simulation.tracking_domain is None and not geometry_components:
        return _ConsumedEventStep(
            position=np.asarray(position_after, dtype=np.float64),
            momentum=np.asarray(momentum_after, dtype=np.float64),
            elapsed_s=dt_s,
            crossed_domain_boundary=False,
            loss_termination=None,
            observation_hits=(),
            loss_events=(),
            aperture_intersection_events=(),
            warnings=(),
        )

    tolerance_s = si_value(simulation.solver.event_time_tolerance, "second")
    raw_plane_locator_tolerance_s = tolerance_s
    if simulation.outputs.aperture_intersection_events:
        # A separate raw-only locator provides a representable strict order
        # inside a configured-tolerance group.  The configured-tolerance
        # candidate below remains authoritative for integration, grouping,
        # loss events, warnings, and termination so enabling this diagnostic
        # cannot change simulation physics or any legacy output.
        coordinate_time_spacing_s = (
            abs(float(np.spacing(time_s))) if time_s != 0.0 else 0.0
        )
        raw_plane_locator_tolerance_s = max(
            abs(float(np.spacing(dt_s))),
            coordinate_time_spacing_s,
            dt_s * 2.0 ** (-simulation.solver.event_max_iterations),
        )
    start_position = np.asarray(position_before, dtype=np.float64)
    start_momentum = np.asarray(momentum_before, dtype=np.float64)
    end_position = np.asarray(position_after, dtype=np.float64)
    end_momentum = np.asarray(momentum_after, dtype=np.float64)
    warnings: list[str] = []

    def advance_fraction(fractional_dt_s: float):
        if simulation.solver.adaptive.enabled:
            return _refined_two_half_step(
                fields,
                position=start_position,
                momentum=start_momentum,
                charge_c=charge_c,
                mass_kg=mass_kg,
                time_s=time_s,
                dt_s=fractional_dt_s,
                integrator=simulation.solver.integrator,
                backend_selection=backend_selection,
                native_module=native_module,
                device_index=simulation.backend.device_index,
                native_static_program_v2=native_static_program_v2,
                native_static_program_v2_execution=(
                    native_static_program_v2_execution
                ),
                gap_face_plan=gap_face_plan,
            )
        return _advance_sampled_step(
            fields,
            position=start_position,
            momentum=start_momentum,
            charge_c=charge_c,
            mass_kg=mass_kg,
            time_s=time_s,
            dt_s=fractional_dt_s,
            integrator=simulation.solver.integrator,
            backend_selection=backend_selection,
            native_module=native_module,
            device_index=simulation.backend.device_index,
            native_static_program_v2=native_static_program_v2,
            native_static_program_v2_execution=native_static_program_v2_execution,
            gap_face_plan=gap_face_plan,
        )

    # Candidate tuple: (configured elapsed, stable name key, kind, component,
    # configured located state, raw-order located state).
    candidates: list[tuple[float, str, str, object, object, object]] = []
    if (
        simulation.tracking_domain is not None
        and simulation.tracking_domain.contains_si(start_position)
        and not simulation.tracking_domain.contains_si(end_position)
    ):
        located_domain = _locate_domain_exit(
            position_before=start_position,
            momentum_before=start_momentum,
            position_after=end_position,
            momentum_after=end_momentum,
            dt_s=dt_s,
            domain=simulation.tracking_domain,
            advance_fraction=advance_fraction,
            time_tolerance_s=tolerance_s,
            max_iterations=simulation.solver.event_max_iterations,
        )
        candidates.append(
            (located_domain[0], "", "domain", None, located_domain, located_domain)
        )

    for component in geometry_components:
        if isinstance(component, SolidBoundary):
            located = locate_first_solid_entry(
                component=component,
                position_before_m=start_position,
                momentum_before_kg_m_s=start_momentum,
                position_after_m=end_position,
                momentum_after_kg_m_s=end_momentum,
                dt_s=dt_s,
                advance_fraction=advance_fraction,
                time_tolerance_s=tolerance_s,
                spatial_tolerance_floor_m=si_value(
                    simulation.solver.solid_event_spatial_tolerance_floor, "meter"
                ),
                max_iterations=simulation.solver.event_max_iterations,
                subdivisions=simulation.solver.solid_event_subdivisions,
            )
            if located is not None:
                candidates.append(
                    (
                        located.elapsed_s,
                        component.name,
                        "geometry",
                        component,
                        located,
                        located,
                    )
                )
            continue
        if not has_oriented_plane_crossing(component, start_position, end_position):
            continue
        located = locate_oriented_plane_crossing(
            component=component,
            position_before_m=start_position,
            momentum_before_kg_m_s=start_momentum,
            position_after_m=end_position,
            momentum_after_kg_m_s=end_momentum,
            dt_s=dt_s,
            advance_fraction=advance_fraction,
            time_tolerance_s=tolerance_s,
            max_iterations=simulation.solver.event_max_iterations,
        )
        if isinstance(component, ObservationPlane) and not observation_contains_local(
            component, located.local_position_m
        ):
            continue
        raw_located = located
        if simulation.outputs.aperture_intersection_events and isinstance(
            component, Aperture
        ):
            raw_located = locate_oriented_plane_crossing(
                component=component,
                position_before_m=start_position,
                momentum_before_kg_m_s=start_momentum,
                position_after_m=end_position,
                momentum_after_kg_m_s=end_momentum,
                dt_s=dt_s,
                advance_fraction=advance_fraction,
                time_tolerance_s=raw_plane_locator_tolerance_s,
                max_iterations=simulation.solver.event_max_iterations,
            )
            if aperture_transmits_local(
                component, raw_located.local_position_m
            ) != aperture_transmits_local(component, located.local_position_m):
                raise ValueError(
                    "raw aperture intersection outcome is unresolved at the configured "
                    "event_time_tolerance; reduce the tolerance"
                )
        candidates.append(
            (
                located.elapsed_s,
                component.name,
                "geometry",
                component,
                located,
                raw_located,
            )
        )

    candidates.sort(key=lambda item: (item[0], item[1]))
    observation_hits: list[ObservationHit] = []
    loss_events: list[LossEvent] = []
    aperture_intersection_events: list[ApertureIntersectionEvent] = []
    cursor = 0
    while cursor < len(candidates):
        first_time = candidates[cursor][0]
        group_end = cursor + 1
        while group_end < len(candidates) and candidates[group_end][0] <= first_time + tolerance_s:
            group_end += 1
        group = candidates[cursor:group_end]
        domain_candidate = next((item for item in group if item[2] == "domain"), None)
        blocking_components = [
            item
            for item in group
            if isinstance(item[3], SolidBoundary)
            or (
                isinstance(item[3], Aperture)
                and not aperture_transmits_local(item[3], item[4].local_position_m)
            )
        ]

        # An absorbing aperture or solid has terminal priority over a
        # coincident domain exit. Candidate time and then component name choose
        # a stable state between absorbing components. Events grouped inside
        # the requested time tolerance share that canonical terminal state so
        # every terminal loss remains cross-consistent with the trajectory.
        terminal_candidate = blocking_components[0] if blocking_components else domain_candidate
        if terminal_candidate is not None:
            if terminal_candidate[2] == "domain":
                canonical_elapsed_s = terminal_candidate[4][0]
                canonical_position = np.asarray(terminal_candidate[4][1], dtype=np.float64)
                canonical_momentum = np.asarray(terminal_candidate[4][2], dtype=np.float64)
            else:
                canonical_elapsed_s = terminal_candidate[4].elapsed_s
                canonical_position = np.asarray(terminal_candidate[4].position_m, dtype=np.float64)
                canonical_momentum = np.asarray(
                    terminal_candidate[4].momentum_kg_m_s, dtype=np.float64
                )
        else:
            canonical_elapsed_s = None
            canonical_position = None
            canonical_momentum = None
        if terminal_candidate is None:
            raw_terminal_elapsed_s = None
        elif terminal_candidate[2] == "domain":
            raw_terminal_elapsed_s = terminal_candidate[5][0]
        else:
            raw_terminal_elapsed_s = terminal_candidate[5].elapsed_s

        for (
            event_elapsed_s,
            _,
            event_kind,
            component,
            located,
            raw_located,
        ) in group:
            if event_kind == "domain":
                if not located[3]:
                    warnings.append(
                        "event_time_tolerance not met for particle "
                        f"{particle_id}: requested {tolerance_s:.17g} s within "
                        f"{simulation.solver.event_max_iterations} iterations; returned the "
                        "closest boundary-bracket state"
                    )
                continue
            if (
                isinstance(component, Aperture)
                and simulation.outputs.aperture_intersection_events
                and (
                    raw_terminal_elapsed_s is None
                    or raw_located.elapsed_s <= raw_terminal_elapsed_s
                )
            ):
                transmitted = aperture_transmits_local(
                    component, raw_located.local_position_m
                )
                encounter_index = aperture_encounter_counts.get(component.name, 0)
                aperture_intersection_events.append(
                    ApertureIntersectionEvent(
                        component_name=component.name,
                        particle_id=particle_id,
                        time_s=time_s + raw_located.elapsed_s,
                        position_m=tuple(
                            float(value) for value in raw_located.position_m
                        ),
                        momentum_kg_m_s=tuple(
                            float(value) for value in raw_located.momentum_kg_m_s
                        ),
                        local_position_m=tuple(
                            float(value) for value in raw_located.local_position_m
                        ),
                        contact_kind="plane_crossing",
                        crossing_direction=_aperture_crossing_direction(
                            component,
                            raw_located.momentum_kg_m_s,
                            contact_kind="plane_crossing",
                        ),
                        encounter_index=encounter_index,
                        outcome="transmitted" if transmitted else "blocked",
                        policy="transmit" if transmitted else component.interaction,
                    )
                )
                aperture_encounter_counts[component.name] = encounter_index + 1
            event_position = (
                canonical_position if canonical_position is not None else located.position_m
            )
            event_momentum = (
                canonical_momentum
                if canonical_momentum is not None
                else located.momentum_kg_m_s
            )
            event_time_s = (
                canonical_elapsed_s
                if canonical_elapsed_s is not None
                else event_elapsed_s
            )
            event_local_position = component.transform.global_to_local_point_si(event_position)
            state = {
                "component_name": component.name,
                "particle_id": particle_id,
                "time_s": time_s + event_time_s,
                "position_m": tuple(float(value) for value in event_position),
                "momentum_kg_m_s": tuple(float(value) for value in event_momentum),
                "local_position_m": tuple(float(value) for value in event_local_position),
            }
            if not located.tolerance_met:
                warnings.append(
                    "geometry event_time_tolerance not met for particle "
                    f"{particle_id} at component {component.name!r}: requested "
                    f"{tolerance_s:.17g} s within {simulation.solver.event_max_iterations} iterations"
                )
            if isinstance(component, ObservationPlane):
                observation_hits.append(ObservationHit(**state))
            elif any(item[3] is component for item in blocking_components):
                if isinstance(component, SolidBoundary):
                    material = component.materials[0]
                    loss_events.append(
                        LossEvent(
                            **state,
                            reason="material_entry",
                            policy=component.interaction,
                            decision_local_position_m=tuple(
                                float(value) for value in located.local_position_m
                            ),
                            material_name=material.name,
                            material_identifier=material.identifier,
                            material_source=material.source,
                            component_provenance_source=component.provenance.source,
                            event_spatial_tolerance_m=located.spatial_tolerance_m,
                            solid_event_subdivisions=located.subdivisions,
                        )
                    )
                else:
                    loss_events.append(
                        LossEvent(
                            **state,
                            policy=component.interaction,
                            decision_local_position_m=tuple(
                                float(value) for value in located.local_position_m
                            ),
                        )
                    )

        # Coincident observation hits are always recorded before termination.
        if blocking_components:
            terminal_component = blocking_components[0][3]
            return _ConsumedEventStep(
                position=canonical_position,
                momentum=canonical_momentum,
                elapsed_s=canonical_elapsed_s,
                crossed_domain_boundary=False,
                loss_termination=(
                    "solid_loss"
                    if isinstance(terminal_component, SolidBoundary)
                    else "aperture_loss"
                ),
                observation_hits=tuple(observation_hits),
                loss_events=tuple(loss_events),
                aperture_intersection_events=tuple(aperture_intersection_events),
                warnings=tuple(warnings),
            )
        if domain_candidate is not None:
            return _ConsumedEventStep(
                position=canonical_position,
                momentum=canonical_momentum,
                elapsed_s=canonical_elapsed_s,
                crossed_domain_boundary=True,
                loss_termination=None,
                observation_hits=tuple(observation_hits),
                loss_events=tuple(loss_events),
                aperture_intersection_events=tuple(aperture_intersection_events),
                warnings=tuple(warnings),
            )
        cursor = group_end

    # Passive observation hits and aperture-hole passages do not perturb the
    # already accepted fixed/adaptive endpoint or its error estimate. A solid
    # without a resolved strict-interior entry is likewise non-interacting.
    return _ConsumedEventStep(
        position=end_position,
        momentum=end_momentum,
        elapsed_s=dt_s,
        crossed_domain_boundary=False,
        loss_termination=None,
        observation_hits=tuple(observation_hits),
        loss_events=tuple(loss_events),
        aperture_intersection_events=tuple(aperture_intersection_events),
        warnings=tuple(warnings),
    )


def _locate_domain_exit(
    *,
    position_before: np.ndarray,
    momentum_before: np.ndarray,
    position_after: np.ndarray,
    momentum_after: np.ndarray,
    dt_s: float,
    domain,
    advance_fraction,
    time_tolerance_s: float,
    max_iterations: int,
) -> tuple[float, np.ndarray, np.ndarray, bool]:
    """Bracket and locate a sign-changing first domain exit within one step."""

    margin_before = domain.signed_margin_si(position_before)
    margin_after = domain.signed_margin_si(position_after)
    if margin_before < 0.0 or margin_after >= 0.0:
        raise ValueError("domain exit locator requires an inside-to-outside bracket")

    low_t, high_t = 0.0, dt_s
    low_position, low_momentum, low_margin = position_before, momentum_before, margin_before
    high_position, high_momentum, high_margin = position_after, momentum_after, margin_after
    for _ in range(max_iterations):
        if high_t - low_t <= time_tolerance_s:
            break
        mid_t = 0.5 * (low_t + high_t)
        mid_position, mid_momentum = advance_fraction(mid_t)
        mid_margin = domain.signed_margin_si(mid_position)
        if mid_margin >= 0.0:
            low_t, low_position, low_momentum, low_margin = (
                mid_t,
                mid_position,
                mid_momentum,
                mid_margin,
            )
        else:
            high_t, high_position, high_momentum, high_margin = (
                mid_t,
                mid_position,
                mid_momentum,
                mid_margin,
            )

    # Select the bracket endpoint closest to the physical boundary. This keeps
    # the returned state on the numerical trajectory instead of linearly
    # projecting curved motion in state space.
    tolerance_met = high_t - low_t <= time_tolerance_s
    if abs(low_margin) <= abs(high_margin):
        return low_t, low_position, low_momentum, tolerance_met
    return high_t, high_position, high_momentum, tolerance_met


def _dependency_versions() -> dict[str, str]:
    dependencies: dict[str, str] = {}
    for distribution in ("numpy", "pint", "pydantic"):
        try:
            dependencies[distribution] = version(distribution)
        except PackageNotFoundError:
            dependencies[distribution] = "not-installed"
    return dependencies


@dataclass(frozen=True)
class _NativeFinalStatePlan:
    initial_time_s: float
    final_time_s: float
    full_steps: int
    remainder_s: float
    charge_c: float
    mass_kg: float
    electric_v_m: np.ndarray
    magnetic_t: np.ndarray
    field_mode: str
    static_program: NativeStaticFieldProgram | None
    static_program_v2: NativeStaticFieldProgramV2 | None
    glaser_field: GlaserRoundLensField | None
    rectilinear_field: RectilinearFieldMap | None


def _native_final_state_plan(
    simulation,
    particles,
    dt_s: float,
    native_module=None,
    fields=None,
    native_static_program_v2: NativeStaticFieldProgramV2 | None = None,
) -> tuple[_NativeFinalStatePlan | None, str]:
    """Return a conservative batch plan or a stable reason for event-aware fallback."""

    if simulation.solver.adaptive.enabled:
        return None, "adaptive step control requires independently evaluated trial steps"
    if simulation.outputs.particle_trajectories:
        return None, "full particle trajectories requested"
    if not simulation.outputs.final_particle_state:
        return None, "final particle state was not requested"
    if not isinstance(simulation.stop_when, TimeLimit):
        return None, "stopping condition is not a plain TimeLimit"
    if simulation.tracking_domain is not None:
        return None, "tracking domain requires event-aware stepping"
    if any(
        component.enabled
        and isinstance(component, (ObservationPlane, Aperture, SolidBoundary))
        for component in simulation.components
    ):
        return None, "geometry components require event-aware stepping"
    execution_fields = simulation.fields if fields is None else fields
    if any(
        isinstance(field, IdealParallelPlateGapField)
        and si_value(field.gap_voltage, "volt") != 0.0
        for field in execution_fields
    ):
        return None, "nonzero hard gap faces require event-aware one-step splitting"
    v2_dispatch_required = len(execution_fields) > 1 or any(
        isinstance(field, (IdealParallelPlateGapField, IdealMagneticMultipoleField))
        for field in execution_fields
    )
    if native_static_program_v2 is None and v2_dispatch_required:
        v2_eligibility = native_static_field_program_v2_eligibility(
            execution_fields,
            response_models=simulation.response_models,
        )
        if v2_eligibility.eligible and native_module is not None:
            selected_backend = (
                "gpu" if simulation.backend.requested == "gpu" else "native_cpu"
            )
            advertised, capable, v2_reason = _native_static_program_v2_capability(
                native_module,
                precision=simulation.precision.native_precision(),
                integrator=simulation.solver.integrator,
                selected_backend=selected_backend,
            )
            if advertised and not capable:
                raise TypeError(
                    "selected native backend advertised static field program ABI v2 but "
                    f"cannot execute it: {v2_reason}; refusing Python field-sampling fallback"
                )
            if capable:
                native_static_program_v2 = compile_native_static_field_program_v2(
                    execution_fields,
                    response_models=simulation.response_models,
                )
    program_eligibility = native_static_field_program_eligibility(
        execution_fields,
        response_models=simulation.response_models,
    )
    native_static_program = None
    # Preserve the independently validated single-Glaser specialized path.
    # ABI v1 becomes authoritative once simultaneous superposition is needed.
    if (
        program_eligibility.eligible
        and len(execution_fields) > 1
        and native_module is not None
        and native_static_program_v2 is None
    ):
        capable, capability_reason = _native_static_program_capability(
            native_module,
            precision=simulation.precision.native_precision(),
            integrator=simulation.solver.integrator,
        )
        if not capable:
            raise TypeError(
                "selected native backend cannot execute an eligible static field program: "
                f"{capability_reason}; refusing Python field-sampling fallback"
            )
        native_static_program = compile_native_static_field_program(
            execution_fields,
            response_models=simulation.response_models,
        )
    uniform_fields = all(isinstance(field, UniformField) for field in execution_fields)
    native_glaser = (
        native_static_program is None
        and native_static_program_v2 is None
        and _native_glaser_is_eligible(execution_fields, native_module)
    )
    rectilinear_declared = len(execution_fields) == 1 and isinstance(
        execution_fields[0], RectilinearFieldMap
    )
    native_rectilinear = _native_rectilinear_is_eligible(execution_fields, native_module)
    if rectilinear_declared and native_module is not None and not native_rectilinear:
        raise TypeError(
            "selected tembeam_core module has no run_rectilinear_map_fields callable; "
            "refusing to replace fused native map execution with Python field sampling"
        )
    if (
        not uniform_fields
        and native_static_program is None
        and native_static_program_v2 is None
        and not native_glaser
        and not native_rectilinear
    ):
        return None, "field composition has no fused native final-state implementation"
    if not particles:
        return None, "particle source produced an empty batch"

    initial_times = [si_value(particle.time, "second") for particle in particles]
    charges = [si_value(particle.charge, "coulomb") for particle in particles]
    masses = [si_value(particle.mass, "kilogram") for particle in particles]
    if any(time != initial_times[0] for time in initial_times[1:]):
        return None, "particles do not share one initial time"
    if any(charge != charges[0] for charge in charges[1:]):
        return None, "particles do not share one charge"
    if any(mass != masses[0] for mass in masses[1:]):
        return None, "particles do not share one mass"

    electric = np.zeros(3, dtype=np.float64)
    magnetic = np.zeros(3, dtype=np.float64)
    if native_static_program is not None:
        electric = np.asarray(
            native_static_program.uniform.electric_v_per_m, dtype=np.float64
        )
        magnetic = np.asarray(
            native_static_program.uniform.magnetic_t, dtype=np.float64
        )
    elif uniform_fields:
        for field in execution_fields:
            e_field, b_field = field.evaluate_si(
                np.zeros(3, dtype=np.float64), initial_times[0]
            )
            electric += e_field
            magnetic += b_field
    if _fields_are_structurally_electric_free(
        execution_fields
    ) and not _fields_are_structurally_magnetic_free(execution_fields):
        return None, "pure-magnetic conservation diagnostics require per-step energy history"

    limit_s = si_value(simulation.stop_when.limit, "second")
    duration_s = max(0.0, limit_s - initial_times[0])
    if duration_s == 0.0:
        full_steps = 0
        remainder_s = 0.0
        final_time_s = initial_times[0]
    else:
        full_steps = int(np.floor(duration_s / dt_s))
        remainder_s = duration_s - full_steps * dt_s
        if remainder_s < 0.0:
            # Guard only against a quotient rounded one integer upward. Never
            # discard a positive representable remainder.
            full_steps -= 1
            remainder_s = duration_s - full_steps * dt_s
        required_steps = full_steps + int(remainder_s > 0.0)
        # The event-aware loop checks the stop condition only at the beginning
        # of an iteration. Reaching the limit on its last allowed iteration is
        # therefore reported as max_steps, so keep that edge case on fallback.
        if required_steps >= simulation.solver.max_steps:
            return None, "max_steps semantics require event-aware stepping"
        final_time_s = limit_s

    return (
        _NativeFinalStatePlan(
            initial_time_s=initial_times[0],
            final_time_s=final_time_s,
            full_steps=full_steps,
            remainder_s=remainder_s,
            charge_c=charges[0],
            mass_kg=masses[0],
            electric_v_m=electric,
            magnetic_t=magnetic,
            field_mode=(
                "static_field_program_v2"
                if native_static_program_v2 is not None
                else "static_field_program"
                if native_static_program is not None
                else "glaser"
                if native_glaser
                else "rectilinear_map"
                if native_rectilinear
                else "uniform"
            ),
            static_program=native_static_program,
            static_program_v2=native_static_program_v2,
            glaser_field=execution_fields[0] if native_glaser else None,
            rectilinear_field=execution_fields[0] if native_rectilinear else None,
        ),
        (
            "eligible homogeneous native static-field-program ABI-v2 final-state batch"
            if native_static_program_v2 is not None
            else "eligible homogeneous native static-field-program final-state batch"
            if native_static_program is not None
            else "eligible homogeneous native Glaser final-state batch"
            if native_glaser
            else "eligible homogeneous native rectilinear-map final-state batch"
            if native_rectilinear
            else "eligible homogeneous uniform-field final-state batch"
        ),
    )


def _run_native_final_state_batch(
    simulation,
    particles,
    plan: _NativeFinalStatePlan,
    backend_selection,
    native_module,
    dt_configured_s: float,
    fields=None,
    native_static_program_v2_execution: _NativeStaticProgramV2Execution | None = None,
) -> tuple[list[Trajectory], list[ConservationDiagnostic]]:
    execution_fields = simulation.fields if fields is None else fields
    positions = np.asarray(
        [[si_value(value, "meter") for value in particle.position] for particle in particles],
        dtype=np.float64,
    )
    momenta = np.asarray(
        [
            [si_value(value, "kilogram * meter / second") for value in particle.momentum]
            for particle in particles
        ],
        dtype=np.float64,
    )
    initial_positions = positions.copy()
    initial_momenta = momenta.copy()

    def advance_batch(
        current_positions: np.ndarray, current_momenta: np.ndarray, dt_s: float, steps: int
    ) -> tuple[np.ndarray, np.ndarray]:
        if plan.field_mode == "glaser":
            assert plan.glaser_field is not None
            return _advance_native_glaser_batch(
                current_positions,
                current_momenta,
                field=plan.glaser_field,
                charge_c=plan.charge_c,
                mass_kg=plan.mass_kg,
                dt_s=dt_s,
                steps=steps,
                integrator=simulation.solver.integrator,
                backend_selection=backend_selection,
                native_module=native_module,
                device_index=simulation.backend.device_index,
            )
        if plan.field_mode == "rectilinear_map":
            assert plan.rectilinear_field is not None
            return _advance_native_rectilinear_map_batch(
                current_positions,
                current_momenta,
                field=plan.rectilinear_field,
                charge_c=plan.charge_c,
                mass_kg=plan.mass_kg,
                dt_s=dt_s,
                steps=steps,
                remainder_dt_s=0.0,
                integrator=simulation.solver.integrator,
                backend_selection=backend_selection,
                native_module=native_module,
                device_index=simulation.backend.device_index,
            )
        return _advance_native_batch(
            current_positions,
            current_momenta,
            charge_c=plan.charge_c,
            mass_kg=plan.mass_kg,
            electric=plan.electric_v_m,
            magnetic=plan.magnetic_t,
            dt_s=dt_s,
            steps=steps,
            integrator=simulation.solver.integrator,
            backend_selection=backend_selection,
            native_module=native_module,
            device_index=simulation.backend.device_index,
        )

    if plan.field_mode == "static_field_program_v2" and plan.final_time_s > plan.initial_time_s:
        assert plan.static_program_v2 is not None
        if native_static_program_v2_execution is None:
            raise RuntimeError("ABI-v2 final-state execution has no run-scoped dispatcher")
        if plan.full_steps > 0:
            positions, momenta = native_static_program_v2_execution.advance(
                positions,
                momenta,
                charge_c=plan.charge_c,
                mass_kg=plan.mass_kg,
                dt_s=dt_configured_s,
                steps=plan.full_steps,
                remainder_dt_s=plan.remainder_s,
            )
        else:
            positions, momenta = native_static_program_v2_execution.advance(
                positions,
                momenta,
                charge_c=plan.charge_c,
                mass_kg=plan.mass_kg,
                dt_s=plan.remainder_s,
                steps=1,
                remainder_dt_s=0.0,
            )
    elif plan.field_mode == "static_field_program" and plan.final_time_s > plan.initial_time_s:
        assert plan.static_program is not None
        if plan.full_steps > 0:
            positions, momenta = _advance_native_static_program_batch(
                positions,
                momenta,
                program=plan.static_program,
                charge_c=plan.charge_c,
                mass_kg=plan.mass_kg,
                dt_s=dt_configured_s,
                steps=plan.full_steps,
                remainder_dt_s=plan.remainder_s,
                integrator=simulation.solver.integrator,
                backend_selection=backend_selection,
                native_module=native_module,
                device_index=simulation.backend.device_index,
            )
        else:
            positions, momenta = _advance_native_static_program_batch(
                positions,
                momenta,
                program=plan.static_program,
                charge_c=plan.charge_c,
                mass_kg=plan.mass_kg,
                dt_s=plan.remainder_s,
                steps=1,
                remainder_dt_s=0.0,
                integrator=simulation.solver.integrator,
                backend_selection=backend_selection,
                native_module=native_module,
                device_index=simulation.backend.device_index,
            )
    elif plan.field_mode == "rectilinear_map" and plan.final_time_s > plan.initial_time_s:
        assert plan.rectilinear_field is not None
        if plan.full_steps > 0:
            positions, momenta = _advance_native_rectilinear_map_batch(
                positions,
                momenta,
                field=plan.rectilinear_field,
                charge_c=plan.charge_c,
                mass_kg=plan.mass_kg,
                dt_s=dt_configured_s,
                steps=plan.full_steps,
                remainder_dt_s=plan.remainder_s,
                integrator=simulation.solver.integrator,
                backend_selection=backend_selection,
                native_module=native_module,
                device_index=simulation.backend.device_index,
            )
        else:
            positions, momenta = _advance_native_rectilinear_map_batch(
                positions,
                momenta,
                field=plan.rectilinear_field,
                charge_c=plan.charge_c,
                mass_kg=plan.mass_kg,
                dt_s=plan.remainder_s,
                steps=1,
                remainder_dt_s=0.0,
                integrator=simulation.solver.integrator,
                backend_selection=backend_selection,
                native_module=native_module,
                device_index=simulation.backend.device_index,
            )
    elif plan.full_steps > 0:
        positions, momenta = advance_batch(
            positions, momenta, dt_configured_s, plan.full_steps
        )
    if (
        plan.field_mode
        not in {"rectilinear_map", "static_field_program", "static_field_program_v2"}
        and plan.remainder_s > 0.0
    ):
        positions, momenta = advance_batch(positions, momenta, plan.remainder_s, 1)

    moved = plan.final_time_s > plan.initial_time_s
    trajectories: list[Trajectory] = []
    energy_diagnostics: list[ConservationDiagnostic] = []
    applied_electric_is_zero = _fields_are_structurally_electric_free(execution_fields)
    for index, particle in enumerate(particles):
        times = [plan.initial_time_s]
        position_rows = [tuple(float(value) for value in initial_positions[index])]
        momentum_rows = [tuple(float(value) for value in initial_momenta[index])]
        if moved:
            times.append(plan.final_time_s)
            position_rows.append(tuple(float(value) for value in positions[index]))
            momentum_rows.append(tuple(float(value) for value in momenta[index]))
        trajectories.append(
            Trajectory(
                source_sample_id=particle.source_sample_id,
                weight=particle.weight,
                times_s=times,
                positions_m=position_rows,
                momenta_kg_m_s=momentum_rows,
                termination_reason="time_limit",
            )
        )
        if applied_electric_is_zero:
            initial_energy = kinetic_energy_joule(initial_momenta[index], plan.mass_kg)
            final_energy = kinetic_energy_joule(momentum_rows[-1], plan.mass_kg)
            denominator = max(abs(initial_energy), np.finfo(np.float64).tiny)
            energy_diagnostics.append(
                ConservationDiagnostic(
                    quantity="relativistic kinetic energy",
                    initial=initial_energy,
                    final=final_energy,
                    maximum_relative_drift=abs(final_energy - initial_energy) / denominator,
                    unit="J",
                )
            )
    return trajectories, energy_diagnostics


def run_particle_simulation(simulation, backend_selection, native_module=None) -> SimulationResult:
    """Run one simulation and release any prepared native program exactly once."""

    executions: list[_NativeStaticProgramV2Execution] = []
    try:
        result = _run_particle_simulation_impl(
            simulation,
            backend_selection,
            native_module,
            prepared_executions=executions,
        )
    except BaseException as primary:
        cleanup_errors: list[BaseException] = []
        for execution in reversed(executions):
            try:
                execution.close()
            except BaseException as cleanup:
                cleanup_errors.append(cleanup)
        if cleanup_errors:
            raise ExceptionGroup(
                "simulation execution and prepared ABI-v2 cleanup failed",
                [primary, *cleanup_errors],
            ) from None
        raise
    for execution in reversed(executions):
        execution.close()
    return result


def _run_particle_simulation_impl(
    simulation,
    backend_selection,
    native_module=None,
    *,
    prepared_executions: list[_NativeStaticProgramV2Execution],
) -> SimulationResult:
    """Run a prescribed-field simulation with the selected particle kernel.

    Event-sensitive or full-trajectory runs keep Python-authoritative stepping.
    Eligible uniform-field final-state requests instead batch homogeneous
    particles and full time steps into the native CPU/GPU kernel.
    """
    execution_fields = active_fields_for_component_program(
        fields=simulation.fields,
        components=simulation.components,
        response_models=simulation.response_models,
    )
    gap_face_plan = _compile_gap_face_plan(
        execution_fields,
        simulation,
        backend_selection,
    )
    gap_face_diagnostics = _GapFaceRunDiagnostics()
    native_static_program_v2 = _compile_native_static_program_v2_for_run(
        simulation,
        execution_fields,
        native_module,
        backend_selection,
    )
    native_static_program_v2_execution = None
    if native_static_program_v2 is not None:
        native_static_program_v2_execution = _native_static_program_v2_execution_for_run(
            native_static_program_v2,
            simulation,
            backend_selection,
            native_module,
        )
        prepared_executions.append(native_static_program_v2_execution)
    native_static_program_v2_used = False
    source_sample_batch = simulation.source.sample_with_metadata(simulation.random_seed)
    particles = source_sample_batch.particles
    source_sampling_descriptor = source_sample_batch.descriptor
    if source_sampling_descriptor["beam_representation"] in {
        "continuous_beam",
        "pulsed_bunch",
    }:
        for particle in particles:
            initial_position = np.asarray(
                [si_value(value, "meter") for value in particle.position],
                dtype=np.float64,
            )
            initially_exited = (
                simulation.tracking_domain is not None
                and not simulation.tracking_domain.contains_si(initial_position)
            )
            initially_stopped, reason = evaluate_stop(
                simulation.stop_when,
                exited_domain=initially_exited,
                time_s=si_value(particle.time, "second"),
            )
            if initially_stopped:
                raise ValueError(
                    "temporal source sample "
                    f"{particle.source_sample_id} already satisfies stopping condition "
                    f"{reason!r} at its emission time; samples are never clipped or resampled"
                )
    dt_configured = si_value(simulation.solver.time_step, "second")
    trajectories: list[Trajectory] = []
    energy_diagnostics: list[ConservationDiagnostic] = []
    warning_messages: list[str] = []
    observation_hits: list[ObservationHit] = []
    loss_events: list[LossEvent] = []
    aperture_intersection_events: list[ApertureIntersectionEvent] = []
    adaptive_diagnostics = _AdaptiveRunDiagnostics(
        enabled=simulation.solver.adaptive.enabled
    )
    execution_is_electric_free = _fields_are_structurally_electric_free(execution_fields)

    if native_module is not None:
        batch_plan, _fallback_reason = _native_final_state_plan(
            simulation,
            particles,
            dt_configured,
            native_module,
            execution_fields,
            native_static_program_v2=native_static_program_v2,
        )
        if batch_plan is not None:
            trajectories, energy_diagnostics = _run_native_final_state_batch(
                simulation,
                particles,
                batch_plan,
                backend_selection,
                native_module,
                dt_configured,
                execution_fields,
                native_static_program_v2_execution=(
                    native_static_program_v2_execution
                ),
            )
            if native_static_program_v2_execution is not None:
                native_static_program_v2_execution.close()
            return _build_simulation_result(
                simulation,
                particles,
                backend_selection,
                trajectories,
                energy_diagnostics,
                warning_messages,
                observation_hits,
                loss_events,
                aperture_intersection_events,
                execution_composition=_execution_composition(
                    backend_selection,
                    batched_native=True,
                    spatial_native=(
                        batch_plan.field_mode
                        if batch_plan.field_mode
                        in {
                            "glaser",
                            "rectilinear_map",
                            "static_field_program",
                            "static_field_program_v2",
                        }
                        else None
                    ),
                    native_static_program_v2_execution=(
                        native_static_program_v2_execution
                    ),
                ),
                adaptive_diagnostics=adaptive_diagnostics,
                source_sampling_descriptor=source_sampling_descriptor,
                native_static_program_v2=(
                    native_static_program_v2
                    if batch_plan.field_mode == "static_field_program_v2"
                    and batch_plan.final_time_s > batch_plan.initial_time_s
                    else None
                ),
                native_static_program_v2_execution=(
                    native_static_program_v2_execution
                    if batch_plan.field_mode == "static_field_program_v2"
                    and batch_plan.final_time_s > batch_plan.initial_time_s
                    else None
                ),
                gap_face_plan=gap_face_plan,
                gap_face_diagnostics=gap_face_diagnostics,
            )

    for particle in particles:
        aperture_encounter_counts: dict[str, int] = {}
        position = np.asarray([si_value(v, "meter") for v in particle.position], dtype=np.float64)
        momentum = np.asarray(
            [si_value(v, "kilogram * meter / second") for v in particle.momentum], dtype=np.float64
        )
        time_s = si_value(particle.time, "second")
        charge_c = si_value(particle.charge, "coulomb")
        mass_kg = si_value(particle.mass, "kilogram")
        exited = simulation.tracking_domain is not None and not simulation.tracking_domain.contains_si(position)
        times = [time_s]
        positions = [tuple(float(v) for v in position)]
        momenta = [tuple(float(v) for v in momentum)]
        initial_energy = kinetic_energy_joule(momentum, mass_kg)
        energies = [initial_energy]
        termination_reason = None
        next_adaptive_dt_s = dt_configured
        if simulation.solver.adaptive.enabled:
            next_adaptive_dt_s = float(
                np.clip(
                    next_adaptive_dt_s,
                    si_value(simulation.solver.adaptive.minimum_step, "second"),
                    si_value(simulation.solver.adaptive.maximum_step, "second"),
                )
            )
        accepted_steps = 0

        initial_stopped, initial_reason = evaluate_stop(
            simulation.stop_when, exited_domain=exited, time_s=time_s
        )
        if initial_stopped:
            termination_reason = initial_reason
        else:
            initial_hits, initial_losses, initial_aperture_intersections = (
                _initial_geometry_events(
                    simulation,
                    particle_id=particle.source_sample_id,
                    position_m=position,
                    momentum_kg_m_s=momentum,
                    time_s=time_s,
                    aperture_encounter_counts=aperture_encounter_counts,
                )
            )
            observation_hits.extend(initial_hits)
            loss_events.extend(initial_losses)
            aperture_intersection_events.extend(initial_aperture_intersections)
            if initial_losses:
                termination_reason = (
                    "solid_loss"
                    if initial_losses[0].reason == "material_entry"
                    else "aperture_loss"
                )

        while accepted_steps < simulation.solver.max_steps:
            if termination_reason is not None:
                break
            stopped, reason = evaluate_stop(
                simulation.stop_when, exited_domain=exited, time_s=time_s
            )
            if stopped:
                termination_reason = reason
                break

            boundaries = future_time_boundaries_s(simulation.stop_when, time_s)
            boundary_time_s = min(boundaries) if boundaries else None
            boundary_remaining_s = (
                boundary_time_s - time_s if boundary_time_s is not None else None
            )
            position_before = position
            momentum_before = momentum
            accepted_gap_events: list[_GapFaceEvent] = []
            accepted_gap_unresolved = 0
            if simulation.solver.adaptive.enabled:
                native_static_program_v2_used = (
                    native_static_program_v2_used
                    or native_static_program_v2 is not None
                )
                adaptive_advance = _adaptive_advance(
                    simulation,
                    fields=execution_fields,
                    position=position_before,
                    momentum=momentum_before,
                    charge_c=charge_c,
                    mass_kg=mass_kg,
                    time_s=time_s,
                    proposed_dt_s=next_adaptive_dt_s,
                    boundary_remaining_s=boundary_remaining_s,
                    backend_selection=backend_selection,
                    native_module=native_module,
                    particle_id=particle.source_sample_id,
                    native_static_program_v2=native_static_program_v2,
                    native_static_program_v2_execution=(
                        native_static_program_v2_execution
                    ),
                    gap_face_plan=gap_face_plan,
                )
                position = adaptive_advance.position
                momentum = adaptive_advance.momentum
                dt_s = adaptive_advance.accepted_dt_s
                next_adaptive_dt_s = adaptive_advance.next_dt_s
                adaptive_diagnostics.record(adaptive_advance)
                accepted_gap_events = list(adaptive_advance.gap_face_events)
                accepted_gap_unresolved = (
                    adaptive_advance.unresolved_gap_face_intervals
                )
            else:
                dt_s = dt_configured
                if boundary_remaining_s is not None:
                    dt_s = min(dt_s, boundary_remaining_s)
                native_static_program_v2_used = (
                    native_static_program_v2_used
                    or native_static_program_v2 is not None
                )
                position, momentum = _advance_sampled_step(
                    execution_fields,
                    position=position_before,
                    momentum=momentum_before,
                    charge_c=charge_c,
                    mass_kg=mass_kg,
                    time_s=time_s,
                    dt_s=dt_s,
                    integrator=simulation.solver.integrator,
                    backend_selection=backend_selection,
                    native_module=native_module,
                    device_index=simulation.backend.device_index,
                    native_static_program_v2=native_static_program_v2,
                    native_static_program_v2_execution=(
                        native_static_program_v2_execution
                    ),
                    gap_face_plan=gap_face_plan,
                    gap_event_collector=accepted_gap_events,
                    gap_unresolved_counter=(unresolved_counts := []),
                )
                accepted_gap_unresolved = sum(unresolved_counts)
            accepted_steps += 1
            consumed = _consume_step_with_geometry_events(
                simulation,
                fields=execution_fields,
                particle_id=particle.source_sample_id,
                position_before=position_before,
                momentum_before=momentum_before,
                position_after=position,
                momentum_after=momentum,
                charge_c=charge_c,
                mass_kg=mass_kg,
                time_s=time_s,
                dt_s=dt_s,
                backend_selection=backend_selection,
                native_module=native_module,
                aperture_encounter_counts=aperture_encounter_counts,
                native_static_program_v2=native_static_program_v2,
                native_static_program_v2_execution=(
                    native_static_program_v2_execution
                ),
                gap_face_plan=gap_face_plan,
            )
            position = consumed.position
            momentum = consumed.momentum
            step_duration_s = consumed.elapsed_s
            crossed_domain_boundary = consumed.crossed_domain_boundary
            observation_hits.extend(consumed.observation_hits)
            loss_events.extend(consumed.loss_events)
            aperture_intersection_events.extend(
                consumed.aperture_intersection_events
            )
            warning_messages.extend(consumed.warnings)

            event_tolerance_s = (
                gap_face_plan.effective_event_time_tolerance_s
                if gap_face_plan is not None
                else 0.0
            )
            accepted_gap_events = [
                event
                for event in accepted_gap_events
                if event.elapsed_s <= step_duration_s + event_tolerance_s
            ]
            gap_face_diagnostics.record(
                accepted_gap_events,
                accepted_gap_unresolved,
            )

            reached_time_boundary = (
                not crossed_domain_boundary
                and boundary_time_s is not None
                and step_duration_s == boundary_remaining_s
            )
            time_s = boundary_time_s if reached_time_boundary else time_s + step_duration_s
            if simulation.tracking_domain is not None:
                exited = exited or crossed_domain_boundary or not simulation.tracking_domain.contains_si(position)
            if simulation.outputs.particle_trajectories:
                for event in accepted_gap_events:
                    event_time_s = time_s - step_duration_s + event.elapsed_s
                    if not (
                        times[-1] < event_time_s < time_s
                    ):
                        continue
                    times.append(event_time_s)
                    positions.append(
                        tuple(float(value) for value in event.position_m)
                    )
                    momenta.append(
                        tuple(float(value) for value in event.momentum_kg_m_s)
                    )
                times.append(time_s)
                positions.append(tuple(float(v) for v in position))
                momenta.append(tuple(float(v) for v in momentum))
            energies.append(kinetic_energy_joule(momentum, mass_kg))
            if crossed_domain_boundary:
                termination_reason = "exit_domain"
                break
            if consumed.loss_termination is not None:
                termination_reason = consumed.loss_termination
                break
        else:
            termination_reason = "max_steps"
            warning_messages.append(
                f"particle {particle.source_sample_id} reached max_steps before its stopping condition"
            )

        if not simulation.outputs.particle_trajectories and time_s != times[0]:
            times.append(time_s)
            positions.append(tuple(float(v) for v in position))
            momenta.append(tuple(float(v) for v in momentum))

        trajectories.append(
            Trajectory(
                source_sample_id=particle.source_sample_id,
                weight=particle.weight,
                times_s=times,
                positions_m=positions,
                momenta_kg_m_s=momenta,
                termination_reason=termination_reason,
            )
        )
        # Kinetic energy is conserved only when every applied electric field is zero.
        if execution_is_electric_free:
            denominator = max(abs(initial_energy), np.finfo(np.float64).tiny)
            drift = max(abs(value - initial_energy) / denominator for value in energies)
            energy_diagnostics.append(
                ConservationDiagnostic(
                    quantity="relativistic kinetic energy",
                    initial=initial_energy,
                    final=energies[-1],
                    maximum_relative_drift=drift,
                    unit="J",
                )
            )

    if native_static_program_v2_execution is not None:
        native_static_program_v2_execution.close()
    return _build_simulation_result(
        simulation,
        particles,
        backend_selection,
        trajectories,
        energy_diagnostics,
        warning_messages,
        observation_hits,
        loss_events,
        aperture_intersection_events,
        execution_composition=_execution_composition(
            backend_selection,
            batched_native=False,
            spatial_native=(
                "static_field_program_v2"
                if native_static_program_v2_used
                else "glaser"
                if _native_glaser_is_eligible(execution_fields, native_module)
                else None
            ),
            native_static_program_v2_execution=(
                native_static_program_v2_execution
            ),
        ),
        adaptive_diagnostics=adaptive_diagnostics,
        source_sampling_descriptor=source_sampling_descriptor,
        native_static_program_v2=(
            native_static_program_v2 if native_static_program_v2_used else None
        ),
        native_static_program_v2_execution=(
            native_static_program_v2_execution
            if native_static_program_v2_used
            else None
        ),
        gap_face_plan=gap_face_plan,
        gap_face_diagnostics=gap_face_diagnostics,
    )


def _execution_composition(
    backend_selection,
    *,
    batched_native: bool,
    spatial_native: str | None = None,
    native_static_program_v2_execution: _NativeStaticProgramV2Execution | None = None,
) -> str:
    if backend_selection.selected == "python_reference":
        return "Python scene orchestration and NumPy float64 particle stepping"
    pusher = "CUDA GPU" if backend_selection.selected == "gpu" else "native CPU"
    if spatial_native == "static_field_program_v2" and batched_native:
        if (
            native_static_program_v2_execution is not None
            and native_static_program_v2_execution.prepared_selected
        ):
            return (
                "Python scene orchestration with the full homogeneous final-state cohort sent "
                f"through one run-scoped prepared static field program ABI v2 handle on the "
                f"{pusher}; the immutable program handle is reused while particle state is "
                "transferred independently for every stateless native invocation"
            )
        return (
            "Python scene orchestration with the full homogeneous final-state cohort sent "
            f"through static field program ABI v2 to the {pusher}; the ordered descriptor "
            "and particle state are resident only within this raw batch call, with no "
            "cross-call program or particle-state residency"
        )
    if spatial_native == "static_field_program_v2":
        if (
            native_static_program_v2_execution is not None
            and native_static_program_v2_execution.prepared_selected
        ):
            return (
                "Python stopping, trajectory, and event orchestration with one run-scoped "
                f"prepared static field program ABI v2 handle on the {pusher}; gap, adaptive, "
                "and geometry probes reuse the immutable program handle while every particle "
                "state call remains stateless with no cross-call particle-state residency"
            )
        return (
            "Python stopping, trajectory, and event orchestration with static field program "
            f"ABI v2 raw step calls on the {pusher}; every call transfers the ordered "
            "descriptor and particle state, with no cross-call program or particle-state "
            "residency"
        )
    if spatial_native == "static_field_program" and batched_native:
        return (
            "Python scene orchestration with the full homogeneous final-state cohort and "
            f"ordered static field program resident on the {pusher} for fused midpoint "
            "field superposition and particle integration"
        )
    if spatial_native == "rectilinear_map" and batched_native:
        return (
            "Python scene orchestration with the full homogeneous final-state cohort and "
            f"checksum-validated rectilinear map resident on the {pusher} for fused "
            "trilinear field evaluation and particle integration"
        )
    if spatial_native == "glaser" and batched_native:
        return (
            "Python scene orchestration with the full homogeneous final-state cohort sent to "
            f"the {pusher} for fused spatial Glaser evaluation and particle integration"
        )
    if spatial_native == "glaser":
        return (
            "Python stopping and event orchestration with fused spatial Glaser evaluation and "
            f"one-step particle integration on the {pusher}"
        )
    if batched_native:
        return (
            "Python scene orchestration with an optimized homogeneous final-state batch sent to "
            f"the {pusher} pusher; selected backend names the pusher, not full-scene execution"
        )
    return (
        "Python field sampling, stopping, and event orchestration with one-step "
        f"{pusher} particle pushes; selected backend names the pusher, not full-scene execution"
    )


def _build_simulation_result(
    simulation,
    particles,
    backend_selection,
    trajectories: list[Trajectory],
    energy_diagnostics: list[ConservationDiagnostic],
    warning_messages: list[str],
    observation_hits: list[ObservationHit],
    loss_events: list[LossEvent],
    aperture_intersection_events: list[ApertureIntersectionEvent],
    execution_composition: str,
    adaptive_diagnostics: _AdaptiveRunDiagnostics,
    source_sampling_descriptor: dict[str, Any],
    native_static_program_v2: NativeStaticFieldProgramV2 | None = None,
    native_static_program_v2_execution: _NativeStaticProgramV2Execution | None = None,
    gap_face_plan: _GapFacePlan | None = None,
    gap_face_diagnostics: _GapFaceRunDiagnostics | None = None,
) -> SimulationResult:
    component_field_program = compile_component_field_program(
        fields=simulation.fields,
        components=simulation.components,
        response_models=simulation.response_models,
    )
    effective_gap_time_tolerance_s = (
        max(
            gap_face_plan.effective_event_time_tolerance_s,
            (
                gap_face_diagnostics.maximum_effective_time_tolerance_s
                if gap_face_diagnostics is not None
                else 0.0
            ),
        )
        if gap_face_plan is not None
        else 0.0
    )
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
    beam_moments = assemble_requested_beam_moments(
        simulation, particles, trajectories, observation_hits
    )
    plane_current_density_maps = assemble_requested_plane_current_density_maps(
        simulation, particles, observation_hits
    )
    component_loss_maps = assemble_requested_component_loss_maps(
        simulation, particles, loss_events
    )
    if backend_selection.requested == "auto" and backend_selection.selected == "python_reference":
        warning_messages.append(backend_selection.reason)
    if adaptive_diagnostics.enabled:
        numerical_verification_warning = (
            "numerical verification incomplete: adaptive step doubling controlled a local "
            "Richardson error estimate, but no global time-step convergence study was run"
        )
        if adaptive_diagnostics.accepted_steps:
            adaptive_detail = (
                "enabled second-order step doubling (Richardson divisor 3, componentwise "
                "infinity norm, accepted refined two-half-step state): "
                f"accepted_steps={adaptive_diagnostics.accepted_steps}, "
                f"rejected_trials={adaptive_diagnostics.rejected_trials}, "
                f"accepted_dt_range_s=[{adaptive_diagnostics.minimum_accepted_step_s:.17g}, "
                f"{adaptive_diagnostics.maximum_accepted_step_s:.17g}], "
                "maximum_accepted_normalized_local_error="
                f"{adaptive_diagnostics.maximum_accepted_normalized_error:.6g}"
            )
        else:
            adaptive_detail = (
                "enabled second-order step doubling; no advance was needed before the stop "
                "condition"
            )
        discretization_error = (
            "local step-doubling estimate controlled at accepted advances; this is not a "
            "global trajectory-error estimate or convergence study"
        )
    else:
        numerical_verification_warning = (
            "numerical verification incomplete: no global time-step convergence study was run"
        )
        adaptive_detail = "disabled; fixed configured time_step used"
        discretization_error = (
            "not estimated; rerun with smaller fixed time_step values for a global convergence "
            "study"
        )
    warning_messages.append(numerical_verification_warning)
    status = "warning"
    validity = ValidityReport(
        status=status,
        physical_model_assumptions=[
            "independent classical point particles",
            *(
                [
                    "weighted temporal source samples represent physical-electron-equivalent "
                    "multiplicity; weight does not scale prescribed-field Lorentz dynamics"
                ]
                if source_sampling_descriptor["beam_representation"]
                in {"continuous_beam", "pulsed_bunch"}
                else []
            ),
            "prescribed static analytical or rectilinear-map electromagnetic fields",
            "coordinate-time relativistic Lorentz-force dynamics",
            "observation planes and apertures are oriented zero-thickness local-z surfaces",
            "solid boxes and finite cylinders are closed oriented local volumes with terminal "
            "absorption and no reflection, scattering, or secondary emission",
        ],
        regime_checks=[
            RegimeCheck(name="relativistic_model", passed=True, detail="exact momentum-velocity relation used"),
            RegimeCheck(name="finite_state", passed=True, detail="input validation rejects non-finite quantities"),
            RegimeCheck(name="execution_composition", passed=True, detail=execution_composition),
            RegimeCheck(
                name="execution_precision",
                passed=True,
                detail=(
                    f"native arithmetic contract={backend_selection.precision}; "
                    f"particle state={simulation.precision.particle_dtype}; "
                    f"applied fields={simulation.precision.field_dtype}; "
                    "coordinate time and Python diagnostics/reductions=float64"
                ),
            ),
            RegimeCheck(name="adaptive_step_control", passed=True, detail=adaptive_detail),
            RegimeCheck(
                name="geometry_events",
                passed=True,
                detail=(
                    "plane endpoint-sign brackets plus bounded solid SDF subdivision/bisection "
                    "active; "
                    f"recorded {len(observation_hits)} observation hits and "
                    f"{len(loss_events)} absorbing geometry loss events; solid subdivisions="
                    f"{simulation.solver.solid_event_subdivisions}, configured spatial tolerance "
                    "floor="
                    f"{si_value(simulation.solver.solid_event_spatial_tolerance_floor, 'meter'):.17g} m"
                ),
            ),
            RegimeCheck(
                name="beam_moments",
                passed=True,
                detail=(
                    "not requested"
                    if beam_moments is None
                    else (
                        f"computed {beam_moments.reference} for "
                        f"{beam_moments.particle_count}/{beam_moments.source_particle_count} "
                        "source particles with explicit covariance and sampling conventions"
                    )
                ),
            ),
            RegimeCheck(
                name="plane_current_density_maps",
                passed=True,
                detail=(
                    "not requested"
                    if not plane_current_density_maps
                    else (
                        f"computed {len(plane_current_density_maps)} oriented crossing-flux "
                        "map(s) on explicit regular local-plane grids and half-open "
                        "coordinate-time gates"
                    )
                ),
            ),
            RegimeCheck(
                name="component_loss_maps",
                passed=True,
                detail=(
                    "not requested"
                    if not component_loss_maps
                    else (
                        f"computed {len(component_loss_maps)} planar-aperture terminal-loss "
                        "map(s) with exact recorded-loss cohorts; no-recorded-loss is not "
                        "interpreted as transmission or target-intersection evidence"
                    )
                ),
            ),
            RegimeCheck(
                name="geometry_grazing_and_multiple_crossing_coverage",
                passed=False,
                detail=(
                    "solid tangent contact without strict interior penetration is intentionally "
                    "not a loss; same-endpoint-sign solid entry/exit is detected when the bounded "
                    "uniform subdivision samples its interior, but thinner crossings can be missed; "
                    "plane grazing and same-step multiple plane crossings remain unbracketed"
                ),
            ),
            RegimeCheck(
                name="global_time_step_convergence",
                passed=False,
                detail=numerical_verification_warning,
            ),
        ],
        discretization_error=discretization_error,
        time_step_convergence="not_run",
        conservation_diagnostics=energy_diagnostics,
        calibration_response_uncertainties=calibration_response_uncertainties,
        warnings=warning_messages,
        known_limitations=[
            "current executable backends support prescribed static analytical and rectilinear fields",
            "sign-changing boundary exits are located by sub-step bisection; an exit and re-entry entirely within one step can remain unbracketed",
            "plane crossings require an oriented-plane sign bracket; plane grazing contact and "
            "same-step exit/re-entry can remain undetected",
            "solid entry uses a bounded uniform time subdivision followed by SDF bisection; a "
            "crossing whose entire strict-interior residence lies between subdivision samples can "
            "remain undetected",
            "each geometry component is consumed at most once per particle per accepted outer step to suppress duplicate surface hits",
            "apertures are zero-thickness absorbers and solid boundaries are terminal absorbers; "
            "diffraction, reflection, scattering, secondary emission, and transport inside material "
            "are not modeled",
            "solid geometry is limited to oriented analytic boxes and local-z finite cylinders; "
            "arbitrary meshes, CSG, moving/deforming boundaries, and overlapping-material resolution "
            "are not implemented",
            "collective, quantum, spin, radiation, and resolved material-response effects are not implemented",
            *(
                [
                    "weighted continuous/pulsed samples are independent particles; this slice "
                    "does not model charge/current deposition, space charge, macroparticle "
                    "shape, current-noise spectra, pulse trains, or pulse overlap"
                ]
                if source_sampling_descriptor["beam_representation"]
                in {"continuous_beam", "pulsed_bunch"}
                else []
            ),
            *(
                [
                    "ideal parallel-plate gap face transitions are split to the configured "
                    "event_time_tolerance or the recorded execution-precision floor; a "
                    "same-side exit and re-entry wholly contained within one effective-tolerance "
                    "interval is not individually resolved, and "
                    "electrode apertures, material collisions, and fringe fields are not modeled"
                ]
                if any(
                    isinstance(field, IdealParallelPlateGapField)
                    for field in simulation.fields
                )
                else []
            ),
        ],
    )
    provenance = SimulationProvenance(
        schema_version=simulation.schema_version,
        tembeam_version=simulation.package_version(),
        software_commit=simulation.software_commit,
        python_version=sys.version.split()[0],
        dependency_versions=_dependency_versions(),
        platform=platform.platform(),
        processor=platform.processor(),
        backend=backend_selection,
        precision_contract={
            "profile": simulation.precision.profile,
            "native_arithmetic": backend_selection.precision,
            "particle_state": simulation.precision.particle_dtype,
            "applied_fields": simulation.precision.field_dtype,
            "coordinate_time": simulation.precision.time_dtype,
            "diagnostics_and_reductions": "float64",
        },
        random_seed=simulation.random_seed,
        complete_input=simulation.model_dump(mode="json"),
        source_sampling=source_sampling_descriptor,
        runtime_descriptors={
            "source_sampling": source_sampling_descriptor,
            "component_field_program": component_field_program.to_json_safe(),
            **(
                {
                    "native_static_field_program_v2": (
                        native_static_program_v2.to_json_safe()
                    )
                }
                if native_static_program_v2 is not None
                else {}
            ),
            **(
                {
                    "native_static_field_program_v2_execution": (
                        native_static_program_v2_execution.to_json_safe()
                    )
                }
                if native_static_program_v2_execution is not None
                else {}
            ),
            **(
                {
                    "gap_face_event_splitting": {
                        "enabled": True,
                        "support_semantics": (
                            "closed_gap_includes_both_faces_and_is_zero_outside"
                        ),
                        "locator": (
                            "recursive_temporal_subdivision_with_relativistic_speed_bound_"
                            "and_execution_precision_face_snap"
                        ),
                        "configured_event_time_tolerance_s": (
                            gap_face_plan.event_time_tolerance_s
                        ),
                        "effective_event_time_tolerance_s": (
                            effective_gap_time_tolerance_s
                        ),
                        "precision_tolerance_floor_applied": (
                            effective_gap_time_tolerance_s
                            > gap_face_plan.event_time_tolerance_s
                        ),
                        "event_max_iterations": gap_face_plan.event_max_iterations,
                        "execution_precision": gap_face_plan.execution_precision,
                        "nonzero_gap_count": gap_face_plan.nonzero_gap_count,
                        "face_count": len(gap_face_plan.faces),
                        "accepted_crossing_count": (
                            gap_face_diagnostics.accepted_crossing_count
                            if gap_face_diagnostics is not None
                            else 0
                        ),
                        "maximum_final_bracket_width_s": (
                            gap_face_diagnostics.maximum_final_bracket_width_s
                            if gap_face_diagnostics is not None
                            else 0.0
                        ),
                        "unresolved_sub_tolerance_same_side_interval_count": (
                            gap_face_diagnostics.unresolved_sub_tolerance_same_side_interval_count
                            if gap_face_diagnostics is not None
                            else 0
                        ),
                        "accepted_outer_step_semantics": (
                            "internal_face_substeps_do_not_increment_accepted_steps"
                        ),
                    }
                }
                if gap_face_plan is not None
                else {}
            ),
            "solid_event_search": {
                "strategy": "bounded_uniform_time_subdivision_then_signed_distance_bisection",
                "subdivisions_per_accepted_step": simulation.solver.solid_event_subdivisions,
                "spatial_tolerance": (
                    "max(configured_floor, sampled_maximum_secant_speed*event_time_tolerance, "
                    "64*float64_epsilon*local_coordinate_scale)"
                ),
                "configured_spatial_tolerance_floor_m": si_value(
                    simulation.solver.solid_event_spatial_tolerance_floor, "meter"
                ),
                "grazing_semantics": (
                    "initial closed-volume ownership absorbs; later tangent contact without "
                    "resolved strict-interior penetration does not"
                ),
            },
        },
        units={
            "position": "m",
            "kinetic_momentum": "kg*m/s",
            "time": "s",
            "electric_field": "V/m",
            "magnetic_flux_density": "T",
            "event_local_position": "m",
        },
        approximation_flags=[
            *[item.model_dump(mode="json") for item in simulation.approximations],
            *(
                [
                    {
                        "name": "weighted_statistical_temporal_source",
                        "justification": (
                            "the explicitly selected continuous/pulsed beam representation uses "
                            "a finite weighted computational ensemble"
                        ),
                        "validity_range": (
                            "independent-particle prescribed-field observables over the declared "
                            "single window or single bunch"
                        ),
                        "estimated_error": (
                            "finite-sample uncertainty is observable-dependent; collective and "
                            "current-noise errors are not estimated"
                        ),
                    }
                ]
                if source_sampling_descriptor["beam_representation"]
                in {"continuous_beam", "pulsed_bunch"}
                else []
            ),
            *(
                [dict(PLANE_CURRENT_DENSITY_APPROXIMATION)]
                if plane_current_density_maps
                else []
            ),
            *(
                [dict(COMPONENT_LOSS_MAP_APPROXIMATION)]
                if component_loss_maps
                else []
            ),
        ],
    )
    return SimulationResult(
        trajectories=trajectories,
        observation_hits=observation_hits,
        loss_events=loss_events,
        aperture_intersection_events=aperture_intersection_events,
        beam_moments=beam_moments,
        plane_current_density_maps=plane_current_density_maps,
        component_loss_maps=component_loss_maps,
        provenance=provenance,
        validity=validity,
    )


def run_python_reference(simulation, backend_selection) -> SimulationResult:
    return run_particle_simulation(simulation, backend_selection, native_module=None)


def run_native_uniform_fields(simulation, backend_selection, native_module) -> SimulationResult:
    if not callable(getattr(native_module, "run_uniform_fields", None)):
        raise TypeError("selected tembeam_core module has no run_uniform_fields callable")
    return run_particle_simulation(simulation, backend_selection, native_module=native_module)
