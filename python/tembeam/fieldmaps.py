"""Validated rectilinear electromagnetic field maps.

The deliberately small ``tembeam_rectilinear_npz_v1`` interchange format is
an NPZ archive containing exactly these arrays:

``x``, ``y``, ``z``
    Strictly increasing 1-D coordinate arrays with at least two points.
``electric_field``, ``magnetic_field``
    Arrays of shape ``(len(x), len(y), len(z), 3)``.  The final dimension is
    Cartesian x/y/z components.
``format``, ``coordinate_unit``, ``electric_field_unit``,
``magnetic_field_unit``, ``handedness``
    Scalar Unicode strings.  Version 1 requires ``m``, ``V/m``, ``T`` and
    ``right_handed`` for its physical metadata.  Every numeric array is
    stored as float64 in this accuracy-reference version.

Object arrays are never loaded.  The expected SHA-256 is supplied separately,
so corruption or substitution is detected before any map is accepted.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field, PrivateAttr, model_validator

from .base import StrictModel


_ARRAY_NAMES = {
    "format",
    "x",
    "y",
    "z",
    "electric_field",
    "magnetic_field",
    "coordinate_unit",
    "electric_field_unit",
    "magnetic_field_unit",
    "handedness",
}


def file_sha256(path: str | Path) -> str:
    """Return the lowercase SHA-256 digest of a file without loading it at once."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _scalar_text(array: np.ndarray, name: str) -> str:
    if array.shape != () or array.dtype.kind not in {"U", "S"}:
        raise ValueError(f"{name} must be a scalar non-object string")
    value = array.item()
    if isinstance(value, bytes):
        try:
            return value.decode("ascii")
        except UnicodeDecodeError as exc:
            raise ValueError(f"{name} must contain ASCII text") from exc
    return str(value)


def _coordinate(array: np.ndarray, name: str) -> np.ndarray:
    if array.ndim != 1 or len(array) < 2:
        raise ValueError(f"{name} must be a one-dimensional array with at least two points")
    if array.dtype != np.dtype(np.float64):
        raise ValueError(f"{name} must use float64 storage in format version 1")
    values = np.array(array, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} coordinates must all be finite")
    if not np.all(np.diff(values) > 0.0):
        raise ValueError(f"{name} coordinates must be strictly increasing")
    values.setflags(write=False)
    return values


def _field_array(array: np.ndarray, name: str, shape: tuple[int, int, int, int]) -> np.ndarray:
    if array.dtype != np.dtype(np.float64):
        raise ValueError(f"{name} must use float64 storage in format version 1")
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
    values = np.array(array, dtype=np.float64, copy=True, order="C")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} values must all be finite")
    values.setflags(write=False)
    return values


class RectilinearFieldMap(StrictModel):
    """A checksum-verified static 3-D map with deterministic trilinear interpolation."""

    type: Literal["rectilinear_field_map"] = "rectilinear_field_map"
    name: str = Field(default="rectilinear_field_map", min_length=1)
    path: Path
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    out_of_bounds: Literal["error", "zero", "clamp"]
    format: Literal["tembeam_rectilinear_npz_v1"] = "tembeam_rectilinear_npz_v1"
    coordinate_unit: Literal["m"] = "m"
    electric_field_unit: Literal["V/m"] = "V/m"
    magnetic_field_unit: Literal["T"] = "T"
    handedness: Literal["right_handed"] = "right_handed"
    axes: Literal["global_cartesian_xyz"] = "global_cartesian_xyz"
    approximation: Literal["componentwise_trilinear_interpolation"] = (
        "componentwise_trilinear_interpolation"
    )
    provenance: Literal["user_supplied_sha256_verified_npz"] = (
        "user_supplied_sha256_verified_npz"
    )
    evaluation_dtype: Literal["float64"] = "float64"
    storage_dtype: Literal["float64"] = "float64"

    _x: np.ndarray = PrivateAttr()
    _y: np.ndarray = PrivateAttr()
    _z: np.ndarray = PrivateAttr()
    _electric: np.ndarray = PrivateAttr()
    _magnetic: np.ndarray = PrivateAttr()

    @model_validator(mode="after")
    def load_and_validate(self) -> "RectilinearFieldMap":
        path = self.path
        if not path.is_file():
            raise ValueError(f"field-map path is not a regular file: {path}")
        actual_digest = file_sha256(path)
        if actual_digest != self.sha256:
            raise ValueError(
                f"field-map SHA-256 mismatch: expected {self.sha256}, got {actual_digest}"
            )

        try:
            with np.load(path, allow_pickle=False) as archive:
                names = set(archive.files)
                if names != _ARRAY_NAMES:
                    missing = sorted(_ARRAY_NAMES - names)
                    extra = sorted(names - _ARRAY_NAMES)
                    raise ValueError(
                        f"field-map arrays do not match format; missing={missing}, extra={extra}"
                    )
                metadata = {
                    "format": _scalar_text(archive["format"], "format"),
                    "coordinate_unit": _scalar_text(archive["coordinate_unit"], "coordinate_unit"),
                    "electric_field_unit": _scalar_text(
                        archive["electric_field_unit"], "electric_field_unit"
                    ),
                    "magnetic_field_unit": _scalar_text(
                        archive["magnetic_field_unit"], "magnetic_field_unit"
                    ),
                    "handedness": _scalar_text(archive["handedness"], "handedness"),
                }
                expected_metadata = {
                    "format": self.format,
                    "coordinate_unit": self.coordinate_unit,
                    "electric_field_unit": self.electric_field_unit,
                    "magnetic_field_unit": self.magnetic_field_unit,
                    "handedness": self.handedness,
                }
                for key, expected in expected_metadata.items():
                    if metadata[key] != expected:
                        raise ValueError(
                            f"field-map {key} must be {expected!r}, got {metadata[key]!r}"
                        )

                x = _coordinate(archive["x"], "x")
                y = _coordinate(archive["y"], "y")
                z = _coordinate(archive["z"], "z")
                shape = (len(x), len(y), len(z), 3)
                electric = _field_array(archive["electric_field"], "electric_field", shape)
                magnetic = _field_array(archive["magnetic_field"], "magnetic_field", shape)
        except (OSError, ValueError, TypeError) as exc:
            if isinstance(exc, ValueError) and str(exc).startswith("field-map"):
                raise
            raise ValueError(f"invalid field-map NPZ file {path}: {exc}") from exc

        self._x, self._y, self._z = x, y, z
        self._electric, self._magnetic = electric, magnetic
        return self

    @property
    def bounds_si(self) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
        """Closed x/y/z interpolation bounds in meters."""

        return (
            (float(self._x[0]), float(self._x[-1])),
            (float(self._y[0]), float(self._y[-1])),
            (float(self._z[0]), float(self._z[-1])),
        )

    def native_arrays_si(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return the validated, read-only, C-contiguous SI arrays for native execution.

        The returned arrays are the checksum-validated copies owned by this model;
        no NPZ file is reopened and no unit or layout conversion is deferred to the
        native boundary.  Coordinate axes are in metres and the field grids have
        logical shape ``(nx, ny, nz, 3)`` in V/m and T respectively.
        """

        arrays = (self._x, self._y, self._z, self._electric, self._magnetic)
        if any(
            array.dtype != np.dtype(np.float64)
            or not array.flags.c_contiguous
            or array.flags.writeable
            for array in arrays
        ):
            raise RuntimeError("validated field-map native array invariant was violated")
        # A read-only view cannot be made writable while its private base remains
        # read-only, unlike returning an owning array with only its flag cleared.
        x_view, y_view, z_view = self._x.view(), self._y.view(), self._z.view()
        electric_view, magnetic_view = self._electric.view(), self._magnetic.view()
        return x_view, y_view, z_view, electric_view, magnetic_view

    @staticmethod
    def _cell(axis: np.ndarray, coordinate: float) -> tuple[int, float]:
        index = int(np.searchsorted(axis, coordinate, side="right") - 1)
        index = min(max(index, 0), len(axis) - 2)
        fraction = (coordinate - float(axis[index])) / float(axis[index + 1] - axis[index])
        return index, fraction

    @staticmethod
    def _trilinear(
        values: np.ndarray,
        ix: int,
        iy: int,
        iz: int,
        tx: float,
        ty: float,
        tz: float,
    ) -> np.ndarray:
        # Fixed operation order makes repeated CPU evaluations deterministic.
        c00 = values[ix, iy, iz] * (1.0 - tx) + values[ix + 1, iy, iz] * tx
        c10 = values[ix, iy + 1, iz] * (1.0 - tx) + values[ix + 1, iy + 1, iz] * tx
        c01 = values[ix, iy, iz + 1] * (1.0 - tx) + values[ix + 1, iy, iz + 1] * tx
        c11 = values[ix, iy + 1, iz + 1] * (1.0 - tx) + values[ix + 1, iy + 1, iz + 1] * tx
        c0 = c00 * (1.0 - ty) + c10 * ty
        c1 = c01 * (1.0 - ty) + c11 * ty
        return np.asarray(c0 * (1.0 - tz) + c1 * tz, dtype=np.float64)

    def evaluate_si(self, position_m: np.ndarray, time_s: float) -> tuple[np.ndarray, np.ndarray]:
        del time_s
        position = np.asarray(position_m, dtype=np.float64)
        if position.shape != (3,) or not np.all(np.isfinite(position)):
            raise ValueError("position_m must be a finite three-vector")

        lower = np.asarray((self._x[0], self._y[0], self._z[0]), dtype=np.float64)
        upper = np.asarray((self._x[-1], self._y[-1], self._z[-1]), dtype=np.float64)
        outside = bool(np.any(position < lower) or np.any(position > upper))
        if outside:
            if self.out_of_bounds == "error":
                raise ValueError(
                    f"position {position.tolist()} lies outside field-map bounds {self.bounds_si}"
                )
            if self.out_of_bounds == "zero":
                return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
            position = np.clip(position, lower, upper)

        ix, tx = self._cell(self._x, float(position[0]))
        iy, ty = self._cell(self._y, float(position[1]))
        iz, tz = self._cell(self._z, float(position[2]))
        electric = self._trilinear(self._electric, ix, iy, iz, tx, ty, tz)
        magnetic = self._trilinear(self._magnetic, ix, iy, iz, tx, ty, tz)
        return electric, magnetic
