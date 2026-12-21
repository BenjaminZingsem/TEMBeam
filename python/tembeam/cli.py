"""CLI for canonical TEMBeam scenes and results. No server or network required."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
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


def _array(path: Path):
    import numpy as np

    with path.open("rb") as stream:
        return np.lib.format.read_array(stream, allow_pickle=False)


def _fingerprint(source, name):
    import hashlib
    import numpy as np

    return {f"{name}_shape": list(source.shape), f"{name}_dtype": source.dtype.str,
            f"{name}_c_order_sha256": hashlib.sha256(np.ascontiguousarray(source)).hexdigest()}


def _save_arrays(path: Path, source, audit: dict, **data) -> dict:
    import numpy as np

    audit = {**audit, **_fingerprint(source, "input")}
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".tembeam-") as directory:
        tmp = Path(directory) / "data.npz"
        np.savez(tmp, audit_json=json.dumps(audit, allow_nan=False, sort_keys=True), **data)
        if os.name == "nt":
            tmp.rename(path)
        else:
            os.link(tmp, path)
    return {"output": str(path), "arrays": sorted(data), **audit}


def _imaging(args):
    from .coherent_imaging import CoherentImaging

    _check_destination(args.output)
    model = CoherentImaging(kinetic_energy=args.energy, pixel_size=args.pixel_size,
                            defocus=args.defocus, spherical_aberration=args.cs,
                            aperture=args.aperture, propagation=args.propagation)
    source = _array(args.wave)
    result = model.apply(source)
    return _save_arrays(args.output, source, result.audit, wave=result.wave, intensity=result.intensity)


def _multislice(args):
    from .wave_transport import ElectrostaticMultislice

    _check_destination(args.output)
    model = ElectrostaticMultislice(kinetic_energy=args.energy, pixel_size=args.pixel_size,
                                   slice_thickness=args.slice_thickness, substeps=args.substeps)
    source, potential = _array(args.wave), _array(args.potential)
    result = model.apply(source, potential)
    audit = {**result.audit, **_fingerprint(potential, "potential")}
    return _save_arrays(args.output, source, audit, wave=result.wave, intensity=result.intensity)


def _transfer(args):
    from .transfer_maps import RoundLensSection

    _check_destination(args.output)
    spec = RoundLensSection.model_validate_json(args.section.read_bytes())
    rays = _array(args.rays)
    if args.screen_si is None and (args.refinements is not None or args.halvings is not None):
        raise ValueError("--refinements and --halvings require --screen-si")
    if args.mixed and args.cuda is None:
        raise ValueError("--mixed requires --cuda DEVICE")
    if args.direct:
        if args.check or args.half_widths_si is not None or args.chief_si is not None or args.order:
            raise ValueError("--direct does not take expansion or comparison options")
        section = spec.prepare()
        audit = {**section.audit(), "method": "round_lens_direct_v1",
                 "limits": "RK4 in +z; sampled stages only. No events, phase or error guarantee."}
        return _save_arrays(args.output, rays, audit, direct=section.trace_si(rays))
    if args.half_widths_si is None:
        raise ValueError("specify --half-widths-si X Y U V or --direct")
    chief = args.chief_si or [0.] * 4
    if args.screen_si is not None:
        from .transfer_validation import screen_si

        screened = screen_si(spec, chief, args.half_widths_si, order=args.order or 3,
                             position_tolerance_m=args.screen_si[0], slope_tolerance=args.screen_si[1],
                             refinements=args.refinements or 0,
                             halvings=2 if args.halvings is None else args.halvings)
        states, used = screened.transport_si(rays)
        selected = screened.model or screened.section
        audit = {**selected.audit(), "screen": screened.evidence,
                 "mapped_count": int(used.sum()), "direct_count": int((~used).sum())}
        outputs = {"states": states, "used_map": used}
        if args.check:
            from .transfer_validation import _maxima
            outputs["direct"] = screened.section.trace_si(rays)
            audit["selected_vs_direct"] = _maxima(states, outputs["direct"])
        return _save_arrays(args.output, rays, audit, **outputs)
    section = spec.prepare()
    model = section.expand_si(chief, args.half_widths_si, order=args.order or 3)
    audit = model.audit()
    evaluator = model
    if args.cuda is not None:
        from .map_acceleration import CudaTransferMap
        evaluator = CudaTransferMap(model, device=args.cuda, precision="mixed" if args.mixed else "float64")
        audit["evaluation"] = evaluator.audit()
    outputs = {"predicted": evaluator.predict_si(rays)}
    if args.check:
        outputs["direct"] = section.trace_si(rays)
        if args.cuda is None:
            audit["comparison"] = model._compare(rays, outputs["direct"])
        else:
            from .transfer_validation import _maxima
            audit["cuda_vs_direct"] = _maxima(outputs["predicted"], outputs["direct"])
            audit["cuda_vs_cpu_map"] = _maxima(outputs["predicted"], model.predict_si(rays))
    return _save_arrays(args.output, rays, audit, **outputs)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tembeam", description="Relativistic electron transport from a JSON scene.",
        epilog="Use trusted inputs. Relative field-map paths use the working directory.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {Simulation.package_version()}")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("backends", help="show available backends and precision modes")
    wave = commands.add_parser("phase-contrast", help="form a coherent image from an exit wave")
    wave.add_argument("wave", type=Path, help="complex 2D NumPy .npy, (y,x)")
    wave.add_argument("--energy", required=True, help="electron kinetic energy, e.g. '300 keV'")
    wave.add_argument("--pixel-size", required=True, help="object-plane pitch, e.g. '0.025 nm'")
    wave.add_argument("--defocus", default="0 m", help="positive downstream")
    wave.add_argument("--cs", default="0 m", help="signed spherical aberration coefficient")
    wave.add_argument("--aperture", help="circular semi-angle, e.g. '10 mrad'")
    wave.add_argument("--propagation", choices=("angular_spectrum", "paraxial"), default="angular_spectrum")
    wave.add_argument("-o", "--output", required=True, type=Path, help="new .npz archive")
    slices = commands.add_parser("multislice", help="propagate a scalar wave through electrostatic slices")
    slices.add_argument("wave", type=Path, help="complex entrance .npy (y,x)")
    slices.add_argument("potential", type=Path, help="real potential .npy (z,y,x) in volts, increasing z")
    slices.add_argument("--energy", required=True)
    slices.add_argument("--pixel-size", required=True)
    slices.add_argument("--slice-thickness", required=True)
    slices.add_argument("--substeps", type=int, default=1)
    slices.add_argument("-o", "--output", required=True, type=Path)
    column = commands.add_parser("column",help="trace a stack of +z sections in resumable batches")
    column.add_argument("spec",type=Path,help="column JSON")
    column.add_argument("rays",type=Path,help="N x 4 .npy in x_m, y_m, px/pz, py/pz")
    column.add_argument("--weights",type=Path,help="optional N nonnegative .npy weights")
    column.add_argument("--cuda",type=int,metavar="DEVICE",help="CUDA evaluation of accepted maps")
    column.add_argument("--mixed",action="store_true",help="FP32 CUDA nonlinear terms")
    column.add_argument("--batch-rows",type=int,default=16384)
    column.add_argument("--resume",action="store_true",help="verify and reuse complete batches")
    column.add_argument("-o","--output",type=Path,required=True,help="job directory")
    transfer = commands.add_parser("transfer-map", help="static round-lens map or direct axial RK4")
    transfer.add_argument("section", type=Path, help="RoundLensSection JSON")
    transfer.add_argument("rays", type=Path, help="N x 4 NumPy .npy in x_m, y_m, px/pz, py/pz")
    transfer.add_argument("--chief-si", nargs=4, type=float, metavar=("X", "Y", "U", "V"))
    transfer.add_argument("--half-widths-si", nargs=4, type=float, metavar=("X", "Y", "U", "V"))
    transfer.add_argument("--order", type=int, choices=(3, 5), help="ray expansion degree (default 3)")
    mode = transfer.add_mutually_exclusive_group()
    mode.add_argument("--direct", action="store_true", help="trace each input instead of mapping")
    mode.add_argument("--screen-si", type=float, nargs=2, metavar=("METRES", "SLOPE"),
                      help="sampled position and slope tolerances for CPU map/direct selection")
    mode.add_argument("--cuda", type=int, metavar="DEVICE", help="evaluate polynomial on CUDA via CuPy")
    transfer.add_argument("--mixed", action="store_true", help="use FP32 for CUDA nonlinear terms")
    transfer.add_argument("--refinements", type=int, help="allowed step and field refinements (default 0)")
    transfer.add_argument("--halvings", type=int, help="allowed map half-width reductions (default 2)")
    transfer.add_argument("--check", action="store_true", help="also save and compare same-step direct rays")
    transfer.add_argument("-o", "--output", required=True, type=Path, help="new .npz archive")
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
    if args.command == "column":
        from .column_job import run_column
        return run_column(args.spec,args.rays,args.output,weights=args.weights,batch_rows=args.batch_rows,
                          resume=args.resume,device=args.cuda,precision="mixed" if args.mixed else "float64")
    if args.command == "multislice":
        return _multislice(args)
    if args.command == "phase-contrast":
        return _imaging(args)
    if args.command == "transfer-map":
        return _transfer(args)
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
    tokens = sys.argv[1:] if argv is None else argv
    if tokens and tokens[0] == "transfer-map":
        # argparse can misclassify negative scientific notation as a flag.
        # float accepts leading whitespace, including for subnormal values.
        tokens = [" " + s if re.fullmatch(r"-(?:\d+\.?\d*|\.\d+)[eE][+-]?\d+", s) else s
                  for s in tokens]
    args = _parser().parse_args(tokens)
    try:
        payload = _execute(args)
        print(json.dumps(payload, indent=2, allow_nan=False))
        return 1 if payload.get("status") == "invalid" else 0
    except ValidationError as error:
        # Give field-specific errors instead of printing the entire input.
        for item in error.errors(include_input=False, include_url=False):
            location = ".".join(map(str, item["loc"]))
            print(f"tembeam: {location or 'input'}: {item['msg']}", file=sys.stderr)
    except (OSError, EOFError, ValueError, RuntimeError, TypeError, ArithmeticError, PintError) as error:
        print(f"tembeam: {error}", file=sys.stderr)
    except KeyboardInterrupt:
        return 130
    return 1
