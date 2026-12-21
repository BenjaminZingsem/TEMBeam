"""Local geometric maps of smooth magnetic sections; no events or wave phase."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import hashlib
import json
import math

import numpy as np
from pydantic import ConfigDict, Field

from .base import StrictModel
from .constants import ELECTRON_CHARGE_C, ELECTRON_MASS_KG, SPEED_OF_LIGHT_M_S
from .fields import GlaserRoundLensField
from .units import Energy, Length, si_value


class ExpansionDomainError(ValueError):
    """The retained polynomial does not fit the section's sampled domain."""


def _native():
    try:
        import tembeam_core
        return tembeam_core._round_lens_map_v2, tembeam_core._round_lens_direct_v1
    except (ImportError, AttributeError) as exc:
        raise RuntimeError("rebuild tembeam_core with guarded round-lens map v2 support") from exc


def _states(rays):
    def tagged(v):
        return np.ma.isMaskedArray(v) or hasattr(v, "units")
    if tagged(rays) or (isinstance(rays, (list, tuple)) and any(
        tagged(row) or (isinstance(row, (list, tuple)) and any(map(tagged, row)))
        for row in rays
    )):
        raise ValueError("use unmasked numerical SI ray states")
    a = np.asarray(rays)
    if a.dtype.kind not in "iuf" or a.ndim != 2 or a.shape[1] != 4 or len(a) == 0:
        raise ValueError("use a nonempty real array with columns x_m, y_m, px/pz, py/pz")
    q = a.astype(np.float64, copy=False)
    if not np.isfinite(q).all():
        raise ValueError("ray coordinates must be finite")
    return q


def _validate_box(c, w):
    """Reject unresolved boxes and probes before normalizing any offsets."""
    with np.errstate(over="raise", invalid="raise"):
        if not np.all((c-w < c-w/2) & (c-w/2 < c) & (c < c+w/2) & (c+w/2 < c+w)):
            raise ValueError("half-widths must give distinct finite boundaries and interior probes")
        # Rounding an endpoint when |c| >> w can move it appreciably
        # outside the normalized unit box or change the requested width.
        for side in (-1., 1.):
            if not np.all(np.abs(((c+side*w)-c)/w-side) <= 1e-10):
                raise ValueError("poorly resolved expansion box at this chief; increase the widths")


class RoundLensSection(StrictModel):
    """Fixed energy, global +z, common x=y=0 magnetic axis. Empty lenses = drift."""

    model_config = ConfigDict(frozen=True)
    kinetic_energy: Energy
    start_z: Length
    stop_z: Length
    lenses: tuple[GlaserRoundLensField, ...]
    radius: Length
    max_slope: float = Field(gt=0, strict=True, allow_inf_nan=False)
    steps: int = Field(gt=0, strict=True)
    field_order: Literal[3, 5, 7, 9] = 3
    radial_domain: Literal["scale", "local_series"] = "scale"

    def prepare(self) -> PreparedSection:
        """Freeze an independent SI snapshot and the shared RK4 half-step lattice."""
        start, stop, radius = (si_value(v, "m") for v in (self.start_z, self.stop_z, self.radius))
        energy = si_value(self.kinetic_energy, "J")
        if not (math.isfinite(start) and math.isfinite(stop) and start < stop
                and 0 < energy < math.inf and 0 < radius < math.inf):
            raise ValueError("need finite increasing planes, positive energy and radius")
        c = SPEED_OF_LIGHT_M_S
        p = math.sqrt(energy) * math.sqrt(energy / c**2 + 2 * ELECTRON_MASS_KG)
        if not 0 < p < math.inf:
            raise ValueError("electron momentum outside FP64 range")
        if not math.isfinite(stop-start):
            raise ValueError("unrepresentable axial span")
        # Form all stages relative to the entrance. Adding a large common
        # z origin first can round distinct internal nodes to the same point.
        z = np.linspace(0., stop-start, 2 * self.steps + 1)
        if not np.all(np.diff(z) > 0):
            raise ValueError("unrepresentable axial grid")
        b = np.zeros((len(z), 10))
        for lens in self.lenses:
            x, y, center = (si_value(v, "m") for v in lens.center)
            lo, hi = (si_value(v, "m") for v in lens.validity_axial_domain)
            if x != 0 or y != 0 or lens.outside_validity != "error":
                raise ValueError("only coaxial lenses with strict validity are supported")
            if not (lo <= start and stop <= hi and radius <= si_value(lens.validity_radius, "m")):
                raise ValueError("section exceeds the specified lens domain")
            a = si_value(lens.characteristic_length, "m")
            peak = si_value(lens.peak_magnetic_field, "T")
            # The harmonic radial series is in (r/(a-i*(z-center)))**2.
            # An off-centre slab may be wider than a if the nearest pole
            # of the analytic continuation remains beyond its entire bore.
            distance = max(start-center, center-stop, 0.) if self.radial_domain == "local_series" else 0.
            if not (0 < a < math.inf and radius < math.hypot(a,distance) < math.inf):
                raise ValueError("the radial domain must be strictly inside each Glaser scale or local series radius")
            # d[k] = (d/dt)^k [1/(1+t²)] / k!, via multiplication by
            # the denominator. The vacuum Laplace recurrence gives the
            # axial coefficients. Div B = 0 fixes the paired radial terms.
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                t = (z - (center-start)) / a
                d = 1 / (1 + t*t)
                previous, current = 0., d
                for j in range((self.field_order+1)//2):
                    odd = -(2*t*current + previous)*d
                    factor = peak * (-0.25)**j * math.comb(2*j, j) / a**(2*j)
                    b[:, 2*j] += factor * current
                    b[:, 2*j+1] -= factor * ((2*j+1)/(2*j+2)/a) * odd
                    previous, current = odd, -(2*t*odd+current)*d
        b *= ELECTRON_CHARGE_C / p
        if not np.isfinite(b).all():
            raise ValueError("field lattice outside FP64 range")
        definition = json.dumps(self.model_dump(mode="json"), allow_nan=False, sort_keys=True)
        return PreparedSection(definition, b.astype("<f8").tobytes(), (stop-start)/self.steps,
                               radius, self.max_slope, p)


def _immutable(a):
    values = np.asarray(a)
    return np.frombuffer(values.tobytes(), values.dtype).reshape(values.shape)


@dataclass(frozen=True)
class PreparedSection:
    """Immutable samples of the field coefficients, shared by both integrations."""

    definition: str
    _lattice: bytes
    step_m: float
    radius_m: float
    max_slope: float
    momentum_kg_m_s: float

    def _args(self):
        return (np.frombuffer(self._lattice, "<f8").reshape(-1, 10).tolist(),
                self.step_m, self.radius_m, self.max_slope)

    def trace_si(self, rays):
        """Integrate each ray independently in +z; reject the batch on invalidity."""
        q = _states(rays)
        result = np.empty(q.shape)
        run = _native()[1]
        args = self._args()
        for i in range(0, len(q), 16384):
            batch = slice(i, i + 16384)
            result[batch] = run(*args, q[batch].tolist())
        return result

    def audit(self):
        return {
            "backend": "native_cpu", "precision": "float64",
            "model": json.loads(self.definition),
            "field_lattice_sha256": hashlib.sha256(self._lattice).hexdigest(),
            "field_convention": "section field_order overrides individual lens near-axis truncation",
            "momentum_kg_m_s": self.momentum_kg_m_s,
            "coordinates": ["x_m", "y_m", "px/pz", "py/pz"],
        }

    def expand_si(self, chief, half_widths, *, order=3) -> TransferMap:
        """Expand in normalized offsets; both vectors follow (x_m,y_m,px/pz,py/pz)."""
        if type(order) is not int or order not in (3, 5):
            raise ValueError("map order must be 3 or 5")
        if any(np.ma.isMaskedArray(v) or hasattr(v, "units") for v in (chief, half_widths)):
            raise ValueError("masked expansion parameters")
        q, w = _states([chief, half_widths])
        _validate_box(q, w)
        # Native v2 tracks a tail estimate in addition to retained terms.
        try:
            powers, rows, needs_check = _native()[0](*self._args(), q.tolist(), w.tolist(), order)
        except ValueError as exc:
            if "sampled radius/slope outside" not in str(exc):
                raise
            raise ExpansionDomainError(str(exc)) from exc
        return TransferMap(self, _immutable(q), _immutable(w), _immutable(powers),
                           _immutable(rows), order, needs_check)


@dataclass(frozen=True, eq=False)
class TransferMap:
    section: PreparedSection
    chief: np.ndarray
    half_widths: np.ndarray
    exponents: np.ndarray
    coefficients: np.ndarray
    order: int
    requires_direct_check: bool = False

    def predict_si(self, rays, *, order=None):
        """Return out-of-box errors rather than extrapolating or silently tracing."""
        if order is None:
            order = self.order
        if type(order) is not int or not 1 <= order <= self.order:
            raise ValueError("order must be a positive integer no higher than the built map")
        q = _states(rays)
        lo, hi = self.chief-self.half_widths, self.chief+self.half_widths
        if not ((lo <= q) & (q <= hi)).all():
            raise ValueError("ray outside the expansion box; trace directly or build a new map")
        # Bound the temporary monomial matrix independently of the ray count.
        count = math.comb(order+4, 4)
        result = np.empty(q.shape)
        rows = (4 * 1024**2) // (count * 8)
        for i in range(0, len(q), rows):
            batch = slice(i, i + rows)
            if self.requires_direct_check:
                # trace_si rejects invalid intermediate sampled states too.
                self.section.trace_si(q[batch])
            u = (q[batch]-self.chief) / self.half_widths
            result[batch] = self._evaluate(u, count)
        if (not np.isfinite(result).all()
                or np.any(np.hypot(*result[:, :2].T) > self.section.radius_m)
                or np.any(np.hypot(*result[:, 2:].T) > self.section.max_slope)):
            raise ValueError("polynomial exit outside the declared domain; trace directly")
        return result

    def _evaluate(self, u, count):
        basis = np.empty((count, len(u)))
        basis[0] = 1
        basis[1:5] = u.T
        lookup = {tuple(p): j for j, p in enumerate(self.exponents[:count])}
        for j in range(5, count):
            p = self.exponents[j].copy()
            i = int(p.argmax())
            p[i] -= 1
            np.multiply(basis[1+i], basis[lookup[tuple(p)]], out=basis[j])
        return (self.coefficients[:, :count] @ basis).T

    def audit(self):
        return {
            **self.section.audit(),
            "method": "round_lens_taylor_v2",
            "map_order": self.order,
            "requires_direct_check": self.requires_direct_check,
            "sampled_stage_margin_fraction": 0.05,
            "chief": self.chief.tolist(), "half_widths": self.half_widths.tolist(),
            "variables": "(ray - chief) / half_widths",
            "powers": self.exponents.tolist(), "coefficients": self.coefficients.tolist(),
            "limits": "Sampled RK4 stages with FP64 Taylor tail estimates. No interval, path or accuracy guarantee.",
        }

    def compare_si(self, rays):
        """Compare truncations to independent rays with the same field and z mesh."""
        rays = _states(rays)
        return self._compare(rays, self.section.trace_si(rays))

    def _compare(self, rays, exact_grid):
        result = {}
        for order in range(1, self.order + 1):
            residual = self.predict_si(rays, order=order) - exact_grid
            row = {}
            for name, vec in (("position_m", residual[:, :2]), ("slope", residual[:, 2:])):
                norms = np.hypot(*vec.T)
                row[name] = {"rms": float(np.sqrt(np.mean(norms**2))),
                             "max": float(norms.max())}
            result[str(order)] = row
        return {"ray_count": len(rays), "same_grid_errors": result,
                "note": "sample differences only; repeat at finer steps and check field validity"}
