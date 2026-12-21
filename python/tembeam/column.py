"""Piecewise static +z optics: direct through the final stop, then optional maps."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Literal

import numpy as np
from pydantic import Field, StrictFloat

from .base import StrictModel
from .transfer_maps import RoundLensSection, _immutable, _states
from .transfer_validation import screen_si, _probes
from .units import Angle, Length, si_value, u


class MapRequest(StrictModel):
    """SI coordinates in this section's local frame."""

    chief: tuple[StrictFloat, StrictFloat, StrictFloat, StrictFloat]
    half_widths: tuple[StrictFloat, StrictFloat, StrictFloat, StrictFloat]
    position_tolerance_m: float = Field(strict=True, gt=0, allow_inf_nan=False)
    slope_tolerance: float = Field(strict=True, gt=0, allow_inf_nan=False)
    order: Literal[3, 5] = 3
    halvings: int = Field(default=2, strict=True, ge=0)
    refinements: int = Field(default=0, strict=True, ge=0)


class Plane(StrictModel):
    """A complete field prescription on one slab; ellipse in local exit axes."""

    name: str = Field(min_length=1)
    section: RoundLensSection
    origin_xy: tuple[Length, Length] = ("0 m", "0 m")
    roll: Angle = "0 rad"
    aperture_semiaxes: tuple[Length, Length] | None = None
    screen: MapRequest | None = None


class Column(StrictModel):
    planes: tuple[Plane, ...] = Field(min_length=1)

    def prepare(self, *, device=None, precision="float64"):
        if (
            device is not None
            and (not isinstance(device, int) or isinstance(device, bool) or device < 0)
            or precision not in ("float64", "mixed")
            or device is None
            and precision != "float64"
        ):
            raise ValueError("specify a nonnegative CUDA device for mixed evaluation")
        last_stop = max((i for i, p in enumerate(self.planes) if p.aperture_semiaxes), default=-1)
        stack, evidence = [], []
        names = set()
        previous = energy = None
        for i, p in enumerate(self.planes):
            if not p.name.strip() or p.name in names:
                raise ValueError("plane names must be distinct and nonblank")
            names.add(p.name)
            s = p.section
            start, end = si_value(s.start_z, "m"), si_value(s.stop_z, "m")
            kinetic = si_value(s.kinetic_energy, "J")
            if i and (start != previous or kinetic != energy):
                raise ValueError(
                    "adjacent slabs must share the same z plane and kinetic energy in SI"
                )
            previous, energy = end, kinetic
            angle = si_value(p.roll, "rad")
            if not math.isfinite(angle) or p.roll.to_base_units().units != u.rad:
                raise ValueError("use an explicit angle such as '15 deg' or '-1 rad'")
            co, sn = math.cos(angle), math.sin(angle)
            origin = [si_value(v, "m") for v in p.origin_xy]
            axes = None
            if p.aperture_semiaxes:
                axes = tuple(si_value(v, "m") for v in p.aperture_semiaxes)
                if not all(0 < a < math.inf for a in axes):
                    raise ValueError("aperture semiaxes must be positive finite lengths")
                if max(math.ulp(x) for x in origin) > 1e-8 * min(axes):
                    raise ValueError("aperture cannot be resolved at this origin")
            if not all(map(math.isfinite, origin)):
                raise ValueError("unrepresentable local origin")
            info = dict(
                name=p.name,
                start_z_m=start,
                stop_z_m=end,
                origin_m=origin,
                roll_rad=angle,
                aperture_semiaxes_m=axes,
            )
            screen = cuda = None
            if p.screen is None:
                exact = s.prepare()
            else:
                if i <= last_stop:
                    raise ValueError("use direct sections through the last aperture")
                screen = screen_si(s, **p.screen.model_dump())
                exact = screen.section
                info["screen"] = screen.evidence
                if device is not None and screen.accepted_widths.any():
                    cuda, info["cuda"] = _device_check(screen, device, precision)
            info["direct"] = exact.audit()
            evidence.append(info)
            stack.append(_Slab(exact, screen, cuda, _immutable(origin), co, sn, axes))
        if device is not None and not any(s.cuda is not None for s in stack):
            raise ValueError("requested CUDA but no section has an accepted map")
        return PreparedColumn(
            tuple(stack),
            json.dumps(
                dict(
                    schema="tembeam.column.v1",
                    spec=self.model_dump(mode="json"),
                    planes=evidence,
                    convention="global +z; before aperture; normalized radii >= 1 - 8 eps blocked; slopes px/pz,py/pz",
                    limits="Sampled per-section checks only; no global tolerance or continuous collision test.",
                ),
                allow_nan=False,
                sort_keys=True,
            ),
        )


def _device_check(screen, device, precision):
    from .map_acceleration import CudaTransferMap

    cuda = CudaTransferMap(screen.model, device=device, precision=precision)
    w = screen.accepted_widths
    rays = np.vstack([_probes(screen.chief, w), _probes(screen.chief, w / 2)])
    delta = cuda.predict_si(rays) - screen.model.predict_si(rays)
    errors = [float(np.max(np.hypot(*delta[:, j : j + 2].T))) for j in (0, 2)]
    for error, key in zip(errors, ("position_tolerance_m", "slope_tolerance")):
        if not error <= 0.1 * screen.evidence[key]:
            raise ValueError(f"CUDA map arithmetic exceeds 10% of {key}; revise precision or box")
    runtime = cuda._cp.cuda.runtime
    gpu = runtime.getDeviceProperties(device)
    return cuda, dict(
        **cuda.audit(),
        sampled_arithmetic_errors=errors,
        name=gpu["name"].decode(),
        compute_capability=[gpu["major"], gpu["minor"]],
        pci=[gpu["pciDomainID"], gpu["pciBusID"], gpu["pciDeviceID"]],
        driver=runtime.driverGetVersion(),
        runtime=runtime.runtimeGetVersion(),
    )


@dataclass(frozen=True)
class _Slab:
    exact: object
    screen: object
    cuda: object
    origin: np.ndarray
    co: float
    sn: float
    axes: tuple | None

    def _rotate(self, q, sign):
        # Row-independent arithmetic, including for a single remaining ray.
        a = q.reshape(-1, 2)
        x, y = a.T
        s = sign * self.sn
        return np.column_stack((self.co * x - s * y, s * x + self.co * y)).reshape(-1, 4)

    def advance(self, incoming, direct):
        local = incoming.copy()
        local[:, :2] -= self.origin
        local = self._rotate(local, -1)
        use = np.zeros(len(local), dtype=bool)
        if not direct and self.screen is not None and self.screen.accepted_widths.any():
            c, w = self.screen.chief, self.screen.accepted_widths
            use = ((local >= c - w) & (local <= c + w)).all(axis=1)
        if use.any():
            model = self.cuda if self.cuda is not None else self.screen.model
            local[use] = model.predict_si(local[use])
        if not use.all():
            local[~use] = self.exact.trace_si(local[~use])
        blocked = np.zeros(len(local), dtype=bool)
        if self.axes:
            # A zero-thickness aperture, not a validity cylinder.
            with np.errstate(over="ignore"):
                blocked = (
                    np.hypot(local[:, 0] / self.axes[0], local[:, 1] / self.axes[1])
                    >= 1 - 8 * np.finfo(float).eps
                )
        out = self._rotate(local, 1)
        out[:, :2] += self.origin
        if not np.isfinite(out).all():
            raise ValueError("unrepresentable state in global coordinates")
        return out, blocked, use


@dataclass(frozen=True)
class PlaneHistory:
    """The source row is the ray identity, including blocked rays."""

    states: np.ndarray
    arrived: np.ndarray
    used_map: np.ndarray
    blocked_at: np.ndarray
    weights: np.ndarray

    @property
    def transmitted(self):
        return self.blocked_at == -1


def _weights(weights, n):
    if weights is None:
        return np.ones(n)
    if isinstance(weights, (list, tuple)) and any(
        np.ma.isMaskedArray(x) or hasattr(x, "units") for x in weights
    ):
        raise ValueError("use unmasked numerical weights")
    a = np.asarray(weights)
    if (
        a.shape != (n,)
        or a.dtype.kind not in "iuf"
        or np.ma.isMaskedArray(weights)
        or hasattr(weights, "units")
    ):
        raise ValueError("expected a plain vector of ray weights")
    w = a.astype(float, copy=False)
    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("weights must be finite and nonnegative")
    return w


@dataclass(frozen=True)
class PreparedColumn:
    slabs: tuple[_Slab, ...]
    audit_json: str

    def trace_si(self, rays, *, weights=None, direct=False):
        """Trace one batch. Set direct=True for the same refined lattice without maps."""
        if not isinstance(direct, bool):
            raise ValueError("direct must be a boolean")
        q = _states(rays)
        n = len(q)
        w = _weights(weights, n)
        blocked = np.full(n, -1, dtype=np.int64)
        states = np.full((len(self.slabs), n, 4), np.nan)
        arrived = np.zeros(states.shape[:2], dtype=bool)
        used = np.zeros_like(arrived)
        for i, slab in enumerate(self.slabs):
            rows = np.flatnonzero(blocked < 0)
            if not len(rows):
                break
            out, stop, mapped = slab.advance(q[rows], direct)
            states[i, rows] = out
            arrived[i, rows] = True
            used[i, rows] = mapped
            blocked[rows[stop]] = i
            q = states[i]
        return PlaneHistory(*map(_immutable, (states, arrived, used, blocked, w)))
