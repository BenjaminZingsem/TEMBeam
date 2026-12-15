"""Auditable optional-native backend discovery and execution adapter."""

from __future__ import annotations

import importlib
import json
from types import ModuleType
from typing import Any

from .reports import BackendSelection, SimulationResult
from .settings import BackendSettings, NativePrecision, PrecisionSettings


class BackendUnavailableError(RuntimeError):
    pass


def _native_module_and_report() -> tuple[ModuleType | None, dict[str, Any] | None]:
    try:
        module = importlib.import_module("tembeam_core")
    except ImportError:
        return None, None
    reporter = getattr(module, "backend_report", None)
    if not callable(reporter):
        return module, None
    report = reporter()
    if not isinstance(report, dict):
        raise BackendUnavailableError("tembeam_core.backend_report() must return a dictionary")
    return module, report


def _native_executor(module: ModuleType | None):
    if module is None:
        return None
    for name in ("run_uniform_fields", "run_simulation_json", "run_simulation"):
        function = getattr(module, name, None)
        if callable(function):
            return function
    return None


def _backend_precisions(
    report: dict[str, Any] | None, backend_names: tuple[str, ...]
) -> set[str]:
    if report is None:
        return set()
    by_backend = report.get("precision_by_backend", {})
    if not isinstance(by_backend, dict):
        return set()
    supported: set[str] = set()
    for backend_name in backend_names:
        values = by_backend.get(backend_name, [])
        if isinstance(values, (list, tuple, set)):
            supported.update(value for value in values if isinstance(value, str))
    return supported


def _require_precision(
    report: dict[str, Any] | None,
    backend_names: tuple[str, ...],
    required: NativePrecision,
) -> bool:
    return required in _backend_precisions(report, backend_names)


def select_backend(
    settings: BackendSettings,
    precision: PrecisionSettings | None = None,
) -> tuple[BackendSelection, ModuleType | None]:
    precision = precision or PrecisionSettings()
    required_precision = precision.native_precision()
    module, report = _native_module_and_report()
    executor = _native_executor(module)
    advertised = set(report.get("available_backends", [])) if report else set()

    if settings.requested == "python_reference":
        if required_precision != "float64":
            raise BackendUnavailableError(
                "the Python reference backend supports only float64; requested precision "
                f"contract is {required_precision!r}"
            )
        return (
            BackendSelection(
                requested=settings.requested,
                selected="python_reference",
                precision=required_precision,
                reason="explicitly requested NumPy float64 reference backend",
                native_report=report,
            ),
            None,
        )
    if settings.requested == "gpu":
        if not ({"gpu", "cuda"} & advertised) or executor is None:
            raise BackendUnavailableError(
                "GPU backend requested but tembeam_core did not explicitly report an executable GPU backend"
            )
        if not _require_precision(report, ("gpu", "cuda"), required_precision):
            raise BackendUnavailableError(
                f"GPU backend does not advertise required precision contract {required_precision!r}"
            )
        return BackendSelection(
            requested="gpu",
            selected="gpu",
            precision=required_precision,
            reason=f"GPU explicitly requested and reported {required_precision} support",
            native_report=report,
        ), module
    if settings.requested == "native_cpu":
        if not ({"native_cpu", "cpu"} & advertised) or executor is None:
            raise BackendUnavailableError(
                "native CPU backend requested but tembeam_core did not explicitly report an executable CPU backend"
            )
        if not _require_precision(report, ("native_cpu", "cpu"), required_precision):
            raise BackendUnavailableError(
                "native CPU backend does not advertise required precision contract "
                f"{required_precision!r}"
            )
        return BackendSelection(
            requested="native_cpu",
            selected="native_cpu",
            precision=required_precision,
            reason=f"native CPU explicitly requested and reported {required_precision} support",
            native_report=report,
        ), module

    if (
        ({"gpu", "cuda"} & advertised)
        and executor is not None
        and _require_precision(report, ("gpu", "cuda"), required_precision)
    ):
        return BackendSelection(
            requested="auto",
            selected="gpu",
            precision=required_precision,
            reason=f"auto selected native GPU with advertised {required_precision} support",
            native_report=report,
        ), module
    if (
        ({"native_cpu", "cpu"} & advertised)
        and executor is not None
        and _require_precision(report, ("native_cpu", "cpu"), required_precision)
    ):
        return BackendSelection(
            requested="auto",
            selected="native_cpu",
            precision=required_precision,
            reason=f"auto selected native CPU with advertised {required_precision} support",
            native_report=report,
        ), module
    if required_precision != "float64":
        raise BackendUnavailableError(
            "auto backend selection found no executable native backend advertising required "
            f"precision contract {required_precision!r}; execution will not silently change precision"
        )
    reason = (
        "auto selected NumPy float64 reference backend because tembeam_core is unavailable"
        if module is None
        else "auto selected NumPy float64 reference backend because tembeam_core reported no compatible executable backend"
    )
    return BackendSelection(
        requested="auto",
        selected="python_reference",
        precision="float64",
        reason=reason,
        native_report=report,
    ), None


def run_native(module: ModuleType, configuration_json: str) -> SimulationResult:
    executor = _native_executor(module)
    if executor is None:
        raise BackendUnavailableError("selected native module has no supported execution entry point")
    if getattr(executor, "__name__", "") == "run_uniform_fields":
        raise BackendUnavailableError(
            "run_uniform_fields requires the event-aware uniform-field adapter, not JSON execution"
        )
    raw = executor(configuration_json)
    if isinstance(raw, str):
        raw = json.loads(raw)
    if not isinstance(raw, dict):
        raise BackendUnavailableError("native execution result must be a JSON object or JSON string")
    return SimulationResult.model_validate(raw)
