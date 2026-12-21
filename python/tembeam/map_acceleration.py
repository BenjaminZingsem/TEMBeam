"""Optional, explicit CUDA evaluation of an existing round-lens transfer map."""

from __future__ import annotations

from itertools import combinations_with_replacement
from typing import Literal

import numpy as np

from .backend import BackendUnavailableError
from .transfer_maps import TransferMap, _states


_TILE = 262144


def _terms(order):
    # Same graded ordering as the map builder, e.g. (), (0,), ..., (0, 0), (0, 1).
    return [t for d in range(order + 1) for t in combinations_with_replacement(range(4), d)]


def _kernel_source(order, precision):
    # Emit only indices in a fixed basis. Neither map data nor user strings
    # enter the source. Specialize once per degree and arithmetic policy.
    real = "float" if precision == "mixed" else "double"
    products = []
    for j, term in enumerate(_terms(order)[5:]):
        monomial = " * ".join(f"x[{k}]" for k in term)
        products.append(f"add(s, {monomial}, nonlinear + {4*j});")
    return f"typedef {real} Real;\n" + r"""
    __device__ __forceinline__ void add(Real *s, Real m, const Real *c) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) s[k] += m * c[k];
    }

    __device__ __forceinline__ bool inside(const double *q, const double *p) {
        return hypot(q[0], q[1]) <= p[16] && hypot(q[2], q[3]) <= p[17];
    }

    extern "C" __global__ void evaluate(double *rays, int n, const double *p,
                                       const double *affine, const Real *nonlinear,
                                       int *invalid) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        // p contains chief[4], widths[4], lo[4], hi[4], radius, slope limit.
        double *q = rays + 4*i;
        double u[4];
        Real x[4], s[4] = {};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (!(p[8+k] <= q[k] && q[k] <= p[12+k])) {
                atomicOr(invalid, 1);
                return;
            }
            u[k] = (q[k] - p[k]) / p[4+k];
            x[k] = Real(u[k]);
        }
        if (!inside(q, p)) {
            atomicOr(invalid, 2);
            return;
        }
    """ + "\n".join(products) + r"""
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            double y = affine[k];
            #pragma unroll
            for (int j = 0; j < 4; ++j) y += u[j] * affine[4*(j+1)+k];
            q[k] = y + double(s[k]);
        }
        if (!inside(q, p)) atomicOr(invalid, 4);
    }
    """


def _parameters(model, order, precision):
    if model.requires_direct_check:
        raise ValueError("this map requires direct ray checks; use CPU predict_si")
    expected = [[term.count(i) for i in range(4)] for term in _terms(model.order)]
    if not np.array_equal(model.exponents, expected):
        raise ValueError("expected the graded round-lens monomial basis")
    chief, width, coeff = model.chief, model.half_widths, model.coefficients
    for array, shape in ((chief, (4,)), (width, (4,)), (coeff, (4, len(expected)))):
        if (not isinstance(array, np.ndarray) or array.shape != shape
                or array.dtype != np.float64 or not np.isfinite(array).all()):
            raise ValueError("expected finite float64 map parameters in the standard shapes")
    limits = model.section.radius_m, model.section.max_slope
    with np.errstate(over="ignore"):
        lo, hi = chief - width, chief + width
    params = np.concatenate((chief, width, lo, hi, limits))
    if (not np.isfinite(params).all() or not all(v > 0 for v in limits)
            or not ((lo < chief) & (chief < hi)).all()):
        raise ValueError("invalid map box or section limits")
    affine = np.ascontiguousarray(coeff[:, :5].T)
    remainder = coeff[:, 5:len(_terms(order))].T
    if precision == "mixed":
        with np.errstate(over="ignore", under="ignore"):
            converted = remainder.astype(np.float32)
        if not np.isfinite(converted).all() or np.any((remainder != 0) & (converted == 0)):
            raise ValueError("nonlinear coefficient outside float32 range; use float64")
        remainder = converted
    return params, affine, np.ascontiguousarray(remainder)


class CudaTransferMap:
    """Keep the map on one CUDA device; evaluate bounded tiles of host rays.

    Mixed mode uses FP32 for the nonlinear correction only. Check it against
    FP64 on representative rays before using it for an observable.
    """

    def __init__(self, model: TransferMap, *, device: int = 0,
                 precision: Literal["float64", "mixed"] = "float64", order: int | None = None):
        if not isinstance(model, TransferMap) or type(model.order) is not int or model.order not in (3, 5):
            raise ValueError("expected a cubic or fifth-order TransferMap")
        if order is None:
            order = model.order
        if type(order) is not int or not 1 <= order <= model.order:
            raise ValueError("order must be a positive integer no higher than the built map")
        if type(device) is not int or device < 0:
            raise ValueError("device must be a nonnegative CUDA device ordinal")
        if type(precision) is not str or precision not in ("float64", "mixed"):
            raise ValueError("precision must be float64 or mixed")
        parameters = _parameters(model, order, precision)
        try:
            import cupy as cp
        except (ImportError, OSError) as exc:
            raise BackendUnavailableError("CUDA map evaluation requires CuPy with CUDA and NVRTC") from exc
        try:
            if cp.cuda.runtime.is_hip or device >= cp.cuda.runtime.getDeviceCount():
                raise BackendUnavailableError(f"CUDA device {device} unavailable")
            with cp.cuda.Device(device):
                self._kernel = cp.RawKernel(_kernel_source(order, precision), "evaluate")
                self._kernel.compile()
                self._parameters = tuple(cp.asarray(a, blocking=True) for a in parameters)
        except BackendUnavailableError:
            raise
        except Exception as exc:
            raise BackendUnavailableError(f"could not initialize CUDA map on device {device}: {exc}") from exc
        self._cp = cp
        self._device = device
        self._precision = precision
        self._order = order

    def audit(self):
        """Evaluation metadata, independent of the FP64 map construction audit."""
        nonlinear = "float32" if self._precision == "mixed" else "float64"
        return {
            "backend": "cupy_cuda", "device": self._device,
            "precision": self._precision, "evaluation_order": self._order,
            "nonlinear_precision": nonlinear if self._order > 1 else None,
            "affine_precision": "float64", "cupy_version": self._cp.__version__,
            "tile_rows": _TILE,
        }

    def _launch(self, tile, invalid):
        n = len(tile)
        self._kernel(((n + 127) // 128,), (128,),
                     (tile, np.int32(n), *self._parameters, invalid))

    @staticmethod
    def _check(invalid):
        # A blocking read on the same stream covers every launch in the call.
        status = int(invalid.get()[0])
        if status & 1:
            raise ValueError("ray outside the expansion box; trace directly or build a new map")
        if status:
            raise ValueError("ray or polynomial exit outside the declared domain; trace directly")

    def predict_si(self, rays):
        """Map host rays to host float64 states; reject invalid batches as a whole."""
        # Bound host conversion/finite checks for large arrays too. For Python
        # sequences use the shared validator before stripping any unit metadata.
        tiled = (isinstance(rays, np.ndarray) and rays.ndim == 2
                 and rays.shape[1] == 4 and len(rays) > _TILE)
        if not tiled:
            rays = _states(rays)
        n = len(rays)
        out = np.empty((n, 4))
        cp = self._cp
        with cp.cuda.Device(self._device):
            work = cp.empty((min(n, _TILE), 4), dtype=cp.float64)
            invalid = cp.zeros(1, dtype=cp.int32)
            for start in range(0, n, _TILE):
                batch = slice(start, start + _TILE)
                q = _states(rays[batch]) if tiled else rays[batch]
                tile = work[:len(q)]
                tile.set(np.ascontiguousarray(q))
                self._launch(tile, invalid)
                tile.get(out=out[batch])
            self._check(invalid)
        return out

    def predict_device_si(self, rays):
        """Return a new CuPy float64 array on the selected device.

        Use its current stream, synchronizing for the validity flag. If the
        inputs were produced on another stream, establish that dependency first.
        """
        cp = self._cp
        if (type(rays) is not cp.ndarray or rays.device.id != self._device
                or rays.dtype != cp.float64 or rays.ndim != 2 or rays.shape[1] != 4 or not len(rays)):
            raise ValueError("expected nonempty (n, 4) CuPy float64 states on the selected CUDA device")
        with cp.cuda.Device(self._device):
            # Materialize strided views in the output, not in another work array.
            out = rays.copy(order="C")
            invalid = cp.zeros(1, dtype=cp.int32)
            for start in range(0, len(out), _TILE):
                self._launch(out[start:start + _TILE], invalid)
            self._check(invalid)
        return out
