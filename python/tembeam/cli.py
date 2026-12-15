"""CLI for canonical TEMBeam scenes and results. No server or network required."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import tempfile

from pint import PintError
from pydantic import ValidationError

from .backend import _native_executor, _native_module_and_report
from .fields import UniformField
from .lens_profile import GlaserProfile
from .reports import SimulationResult
from .schema import result_json_schema, scene_json_schema
from .settings import SolverSettings
from .simulation import Simulation
from .sources import MonoenergeticElectronSource
from .stop import TimeLimit


def _starter() -> Simulation:
    """A 300 keV electron along +z bends toward +x in a uniform +y field."""
    return Simulation(
        name="transverse_deflection",
        authoring_provenance={"application": "tembeam init"},
        software_commit=None,
        backend="python_reference",
        precision="float64",
        source=MonoenergeticElectronSource(kinetic_energy="300 keV"),
        fields=[UniformField(magnetic=("0 T", "10 mT", "0 T"))],
        solver=SolverSettings(time_step="50 fs", max_steps=250),
        stop_when=TimeLimit("10 ps"),
    )


def _backends() -> dict:
    module, report = _native_module_and_report()
    modes = {"python_reference": ["float64"]}
    if report and _native_executor(module) is not None:
        for name, key in (("native_cpu", "cpu"), ("gpu", "cuda")):
            if key in report.get("available_backends", ()):
                modes[name] = report.get("precision_by_backend", {}).get(key, [])
    return {
        "tembeam_version": Simulation.package_version(),
        "available_backends": modes,
        "native_version": (report or {}).get("version"),
        "cuda_devices": (report or {}).get("cuda_devices", []),
        "cuda_probe_error": (report or {}).get("cuda_probe_error"),
        "note": (
            "Advertised precision modes, not a guarantee of support for every scene. "
            "Explicit backend requests never fall back to another backend."
        ),
    }


def _summary(result: SimulationResult) -> dict:
    tracks = result.trajectories
    report = result.validity
    summary = {
        "schema_version": result.schema_version,
        "backend": result.provenance.backend.model_dump(exclude={"native_report"}),
        "status": report.status,
        "trajectories": len(tracks),
        "terminations": dict(Counter(t.termination_reason for t in tracks)),
        "recorded_plane_hits": len(result.observation_hits),
        "recorded_losses": len(result.loss_events),
        "time_step_convergence": report.time_step_convergence,
        "discretization_error": report.discretization_error,
        "conservation": [c.model_dump(mode="json") for c in report.conservation_diagnostics],
        "warnings": report.warnings,
    }
    if tracks:
        first = tracks[0]
        summary["first_endpoint"] = {
            "source_sample_id": first.source_sample_id,
            "time_s": first.times_s[-1],
            "position_m": first.positions_m[-1],
            "momentum_kg_m_s": first.momenta_kg_m_s[-1],
        }
    return summary


def _check_destination(path: Path) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"refusing to overwrite {path}")
    if not path.parent.is_dir():
        raise FileNotFoundError(f"output directory does not exist: {path.parent}")


def _publish(path: Path, model: Simulation | SimulationResult) -> None:
    """Publish a complete file exclusively, even if another run finishes first."""
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".tembeam-") as directory:
        tmp = Path(directory) / "data.json"
        with tmp.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(model.model_dump(mode="json"), stream, sort_keys=True,
                      indent=2 if isinstance(model, Simulation) else None, allow_nan=False)
            stream.write("\n")
        # Windows rename refuses replacement; POSIX rename would overwrite.
        if os.name == "nt":
            tmp.rename(path)
        else:
            os.link(tmp, path)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tembeam", description="Relativistic electron transport from a JSON scene.",
        epilog="Use trusted inputs. Relative field-map paths use the working directory.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {Simulation.package_version()}")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("backends", help="show available backends and precision modes")
    lens = commands.add_parser("lens-profile", help="audit an isolated axial Glaser profile",
                               description="Compare signed on-axis moments; no particle transport.")
    lens.add_argument("--peak", required=True, help="signed central Bz, e.g. '150 mT'")
    lens.add_argument("--center-z", required=True, help="global axial centre, e.g. '4 cm'")
    width = lens.add_mutually_exclusive_group(required=True)
    width.add_argument("--scale", help="underlying Glaser length scale, e.g. '2 mm'")
    width.add_argument("--hwhm", help="half-width at half maximum of the chosen shape")
    lens.add_argument("--cutoff", type=float, metavar="N",
                      help="input cutoff in scale lengths; omit for full profile")
    target = lens.add_mutually_exclusive_group()
    target.add_argument("--to-cutoff", type=float, metavar="N", help="compare to finite profile")
    target.add_argument("--to-full", action="store_true", help="compare to full profile")
    lens.add_argument("--match", choices=("peak", "integral", "squared-integral"),
                      help="quantity to preserve on conversion (default: peak)")
    schema = commands.add_parser("schema", help="print a canonical JSON Schema")
    schema.add_argument("kind", choices=("scene", "result"))
    init = commands.add_parser("init", help="write a 300 keV magnetic deflection scene")
    init.add_argument("output", type=Path, metavar="SCENE")
    inspect = commands.add_parser("inspect", help="read and summarize a result without rerunning")
    inspect.add_argument("result", type=Path)
    validate = commands.add_parser("validate", help="check the scene, not backend availability")
    run = commands.add_parser("run", help="simulate and save the complete result")
    for sub in (validate, run):
        sub.add_argument("scene", type=Path)
        sub.add_argument(
            "--backend", choices=("python_reference", "native_cpu", "gpu", "auto"),
            help="override only the scene's backend request, retaining precision and device",
        )
    run.add_argument("-o", "--output", required=True, type=Path, help="new result file")
    return parser


def _execute(args: argparse.Namespace) -> dict:
    if args.command == "lens-profile":
        use_scale = args.scale is not None
        profile = GlaserProfile(
            peak=args.peak, center_z=args.center_z,
            width=args.scale if use_scale else args.hwhm,
            width_kind="scale" if use_scale else "hwhm", cutoff_scales=args.cutoff,
        )
        report = {"source": profile.audit()}
        if args.to_full or args.to_cutoff is not None:
            match = args.match or "peak"
            report.update(match=match, target=profile.convert(args.to_cutoff, match).audit())
        elif args.match:
            raise ValueError("--match needs --to-full or --to-cutoff")
        return report
    if args.command == "backends":
        return _backends()
    if args.command == "schema":
        return scene_json_schema() if args.kind == "scene" else result_json_schema()
    if args.command == "inspect":
        return _summary(SimulationResult.deserialize(args.result.read_bytes()))
    if args.command in ("init", "run"):
        _check_destination(args.output)
    if args.command == "init":
        _publish(args.output, _starter())
        return {"scene": str(args.output), "backend": "python_reference"}

    scene = Simulation.read_json(args.scene)
    if args.backend is not None:
        scene.backend.requested = args.backend
    if args.command == "validate":
        return {
            **scene.validate_configuration().model_dump(mode="json"),
            "backend_requested": scene.backend.requested,
            "backend_availability_checked": False,
        }
    result = scene.run()
    _publish(args.output, result)
    return {"output": str(args.output), **_summary(result)}


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        payload = _execute(args)
        print(json.dumps(payload, indent=2, allow_nan=False))
        return 1 if payload.get("status") == "invalid" else 0
    except ValidationError as error:
        # Give field-specific errors instead of printing the entire input.
        for item in error.errors(include_input=False, include_url=False):
            location = ".".join(map(str, item["loc"]))
            print(f"tembeam: {location or 'input'}: {item['msg']}", file=sys.stderr)
    except (OSError, ValueError, RuntimeError, TypeError, ArithmeticError, PintError) as error:
        print(f"tembeam: {error}", file=sys.stderr)
    except KeyboardInterrupt:
        return 130
    return 1
