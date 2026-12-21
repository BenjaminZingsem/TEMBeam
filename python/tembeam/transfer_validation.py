"""Sampled validation of axial ray maps against an ideal harmonic lens extension.

This is an opt-in diagnostic for static Glaser sections, not a certificate for
untested rays or a physical calibration. All public ray arrays are in SI.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import math
import numpy as np

from .constants import ELECTRON_CHARGE_C
from .transfer_maps import (
    ExpansionDomainError, PreparedSection, RoundLensSection, TransferMap, _immutable, _states,
    _validate_box,
)
from .units import si_value


def _reference(spec, momentum, rays, steps):
    """Fifth-order Dormand-Prince in transverse direction cosines.

    The real part of f = 1/(1-i*(z-z0)/a) is the on-axis profile. Summing
    its vacuum radial series yields Bz = Re[f/sqrt(1-f² r²/a²)]. Integrating
    div B = 0 gives the paired Br/r without an axis singularity. Independent
    of the Rust lattice, radial truncation and kinetic-slope equations.
    """
    start, stop = si_value(spec.start_z, "m"), si_value(spec.stop_z, "m")
    lenses = [(si_value(v.center[2], "m")-start, si_value(v.characteristic_length, "m"),
               si_value(v.peak_magnetic_field, "T") * ELECTRON_CHARGE_C / momentum)
              for v in spec.lenses]
    radius = si_value(spec.radius, "m")
    h = (stop - start) / steps

    def slopes(q):
        x, y, nx, ny = q
        nz2 = 1 - nx*nx - ny*ny
        if not (np.all(np.hypot(x, y) <= radius) and np.all(nz2 > 0)):
            raise ValueError("independent trajectory exceeds radius or reverses")
        nz = np.sqrt(nz2)
        u, v = nx/nz, ny/nz
        if not np.all(np.hypot(u, v) <= spec.max_slope):
            raise ValueError("independent trajectory exceeds slope limit")
        return u, v

    def rhs(z, q):
        u, v = slopes(q)
        x, y = q[:2]
        r2 = x*x+y*y
        axial = radial = 0.
        for center, scale, peak in lenses:
            f = 1 / (1 - 1j*((z-center)/scale))
            root = np.sqrt(1 - (f/scale)**2*r2)
            axial += peak * (f/root).real
            radial += peak/scale * (f*f/(root*(1+root))).imag
        return np.array([u, v, v*axial - y*radial, x*radial - u*axial])

    with np.errstate(over="raise", divide="raise", invalid="raise"):
        q = rays.T.copy()
        q[2:] /= np.sqrt(1 + q[2]**2 + q[3]**2)
        for i in range(steps):
            z = i*h
            a = h*rhs(z, q)
            b = h*rhs(z+h/5, q+a/5)
            c = h*rhs(z+3*h/10, q+3*a/40+9*b/40)
            d = h*rhs(z+4*h/5, q+44*a/45-56*b/15+32*c/9)
            e = h*rhs(z+8*h/9, q+19372*a/6561-25360*b/2187+64448*c/6561-212*d/729)
            f = h*rhs(z+h, q+9017*a/3168-355*b/33+46732*c/5247+49*d/176-5103*e/18656)
            q += 35*a/384+500*c/1113+125*d/192-2187*e/6784+11*f/84
        q[2:] = slopes(q)
        return q.T


def _maxima(first, second):
    d = first - second
    return {"position_m": float(np.max(np.hypot(*d[:, :2].T))),
            "slope": float(np.max(np.hypot(*d[:, 2:].T)))}


def _within(error, position, slope, fraction=1.):
    return error["position_m"] <= position*fraction and error["slope"] <= slope*fraction


def _probes(q, w):
    corners = np.array(list(product((-1., 1.), repeat=4)))
    axes = np.eye(4)
    return q + w*np.vstack((np.zeros(4), axes, -axes, corners, corners/2))


@dataclass(frozen=True)
class ScreenedTransfer:
    """Reusable CPU decision. Only use for the exact prepared optics and box."""

    section: PreparedSection
    model: TransferMap | None
    chief: np.ndarray
    half_widths: np.ndarray
    accepted_widths: np.ndarray
    evidence: dict

    def transport_si(self, rays):
        """Return (states, used_map); never extrapolate from the screened input box."""
        q = _states(rays)
        c, w = self.chief, self.half_widths
        if not np.all((q >= c-w) & (q <= c+w)):
            raise ValueError("outside the screened input box; screen a new box or trace directly")
        d = self.accepted_widths
        use = np.all((q >= c-d) & (q <= c+d), axis=1) & np.all(d > 0)
        out = np.empty_like(q)
        if use.any():
            out[use] = self.model.predict_si(q[use])
        if not use.all():
            out[~use] = self.section.trace_si(q[~use])
        return out, use


def screen_si(section: RoundLensSection, chief, half_widths, *, position_tolerance_m,
              slope_tolerance, order=3, refinements=0, halvings=2):
    """Check independent convergence, then try nested boxes before using direct rays.

    Each optional refinement doubles RK4 steps and raises the section field
    order by two (up to 9). Only the section is changed, never the scene law.
    No untested ray is guaranteed accurate; all bounds are sampled differences.
    """
    for t in (position_tolerance_m, slope_tolerance):
        if isinstance(t, (bool, np.bool_)) or not isinstance(t, (float, int, np.floating)) or not 0 < t < math.inf:
            raise ValueError("specify positive finite position and slope tolerances")
    for n in (refinements, halvings):
        if type(n) is not int or n < 0:
            raise ValueError("refinements and halvings must be nonnegative integers")
    if type(order) is not int or order not in (3, 5):
        raise ValueError("map order must be 3 or 5")
    c, w = _states([chief, half_widths])
    pilots = []
    for i in range(halvings+1):
        widths = np.ldexp(w, -i)
        _validate_box(c, widths)
        pilots.append(_probes(c, widths))
    rays = np.vstack(pilots)
    original = section.prepare()
    span = original.step_m * section.steps
    count = max(64, min(section.steps, 256))
    minimum = max((8*span/si_value(l.characteristic_length, "m")
                   for l in section.lenses), default=0.)
    # Do not let two largely field-free samplings masquerade as convergence.
    if count * 2**refinements < minimum:
        raise ValueError("independent grid too coarse for lens width; allow more refinements")
    tol = float(position_tolerance_m), float(slope_tolerance)
    report = {"method": "axial_probe_screen_v1", "position_tolerance_m": tol[0],
              "slope_tolerance": tol[1], "original_section": original.audit(),
              "reference": "harmonic Glaser continuation; direction-cosine DP5",
              "probes_per_box": len(pilots[0]), "reference_checks": [], "attempts": [],
              "limits": "Sampled maxima only. Not a bound on other rays, physical lenses or continuous paths."}
    while count < minimum:
        count *= 2
    target = _reference(section, original.momentum_kg_m_s, rays, count)
    while True:
        count *= 2
        finer = _reference(section, original.momentum_kg_m_s, rays, count)
        shift = _maxima(target, finer)
        report["reference_checks"].append({"steps": count, **shift})
        target = finer
        if _within(shift, *tol, .1):
            break
        if count >= 2*max(64, min(section.steps, 256))*2**refinements:
            raise ValueError(f"unresolved independent integration at {count} steps: {shift}")

    for i in range(refinements+1):
        steps = section.steps * 2**i
        spec = section.model_copy(update={"steps": steps,
                                          "field_order": min(9, section.field_order+2*i)})
        base = original if i == 0 else spec.prepare()
        direct = base.trace_si(rays)
        fine = spec.model_copy(update={"steps": steps*2}).prepare().trace_si(rays)
        errors = {"grid_change": _maxima(direct, fine),
                  "fine_vs_harmonic": _maxima(fine, target),
                  "direct_vs_harmonic": _maxima(direct, target)}
        report["attempts"].append({"steps": steps, "field_order": spec.field_order, **errors})
        if all(_within(e, *tol, .5) for e in errors.values()):
            break
    else:
        raise ValueError(f"unresolved direct mesh or radial field: {errors}; refine the section")
    model = None
    report.update(chief=c.tolist(), half_widths=w.tolist(), requested_order=order)
    report["boxes"] = []
    accepted = np.zeros(4)
    for i, batch in enumerate(pilots):
        if model is None:
            try:
                model = base.expand_si(c, np.ldexp(w, -i), order=order)
            except ExpansionDomainError:
                report["boxes"].append({"halvings": i, "passed": False,
                                        "reason": "polynomial domain check failed"})
                continue
        block = slice(i*len(batch), (i+1)*len(batch))
        predicted = model.predict_si(batch)
        absolute = _maxima(predicted, target[block])
        relative = _maxima(predicted, direct[block])
        ok = _within(absolute, *tol, .9) and _within(relative, *tol, .5)
        report["boxes"].append({"halvings": i, "map_vs_harmonic": absolute,
                                "map_vs_direct": relative, "passed": ok})
        if ok and not accepted.any():
            accepted = np.ldexp(w, -i)
        if not ok:
            # A larger box must not mask a failed interior check.
            accepted = np.zeros(4)
    report["accepted_half_widths_si"] = accepted.tolist()
    return ScreenedTransfer(base, model, _immutable(c), _immutable(w), _immutable(accepted), report)
