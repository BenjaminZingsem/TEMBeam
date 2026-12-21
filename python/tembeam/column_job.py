"""Resumable, single-writer transport of immutable local NumPy inputs."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import tempfile
from zipfile import BadZipFile

import numpy as np

from .column import Column, _weights


def _bytes(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _publish(path, write):
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".partial-") as work:
        tmp = Path(work) / "payload"
        with tmp.open("xb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        if os.name == "nt":
            tmp.rename(path)
        else:
            os.link(tmp, path)


def _input(path, rows=None):
    if path is None:
        return None
    data = np.load(path, allow_pickle=False, mmap_mode="r")
    if not isinstance(data, np.memmap):
        data.close()
        raise ValueError("use a plain .npy input")
    if (
        data.dtype.kind not in "iuf"
        or not data.size
        or ((data.ndim != 2 or data.shape[1] != 4) if rows is None else data.shape != (rows,))
    ):
        raise ValueError("expected nonempty real N x 4 rays and optional N weights")
    return data


def _identity(spec, rays, weights, rows, prepared):
    try:
        import tembeam_core.tembeam_core as native
    except ImportError as exc:
        raise RuntimeError("build the native tembeam_core extension to run a column") from exc
    folder = Path(__file__).parent
    data = {
        "column": _sha(spec),
        "rays": _sha(rays),
        "weights": None if weights is None else _sha(weights),
    }
    return _bytes(
        dict(
            schema="tembeam.column-job.v1",
            inputs=data,
            batch_rows=rows,
            runtime=dict(
                python=platform.python_version(),
                numpy=np.__version__,
                native=_sha(Path(native.__file__)),
                platform=platform.system(),
                sources={p.name: _sha(p) for p in folder.glob("*.py")},
            ),
            model=json.loads(prepared.audit_json),
        )
    )


def _seal(job, start, end, arrays, source):
    h = hashlib.sha256(_bytes([job, start, end, source.dtype.str]))
    h.update(source)
    for k in sorted(arrays):
        a = np.ascontiguousarray(arrays[k])
        h.update(_bytes([k, a.dtype.str, a.shape]))
        h.update(a)
    return h.hexdigest()


def _write(path, job, start, end, history, source):
    arrays = vars(history)
    receipt = _seal(job, start, end, arrays, source)
    _publish(path, lambda f: np.savez(f, **arrays, receipt=receipt))


def _read(path, job, start, end, stack, weight, source):
    n = end - start
    shape = (len(stack), n)
    spec = dict(
        states=(shape + (4,), np.float64),
        arrived=(shape, np.bool_),
        used_map=(shape, np.bool_),
        blocked_at=((n,), np.int64),
        weights=((n,), np.float64),
    )
    with np.load(path, allow_pickle=False) as archive:
        if sorted(archive.files) != sorted([*spec, "receipt"]):
            raise ValueError(f"invalid checkpoint inventory: {path.name}")
        a = {k: archive[k] for k in spec}
        if (
            any(a[k].shape != s or a[k].dtype != d for k, (s, d) in spec.items())
            or archive["receipt"].shape != ()
            or archive["receipt"].item() != _seal(job, start, end, a, source)
        ):
            raise ValueError(f"checkpoint contents do not match this job: {path.name}")
    stop = a["blocked_at"]
    valid = (stop == -1) | ((stop >= 0) & (stop < len(stack)))
    ok = a["arrived"]
    q = a["states"]
    used = a["used_map"]
    if (
        not valid.all()
        or not np.array_equal(a["weights"], weight)
        or not np.array_equal(ok, (stop == -1) | (np.arange(len(stack))[:, None] <= stop))
        or not np.isfinite(q[ok]).all()
        or not np.isnan(q[~ok]).all()
        or (used & ~ok).any()
        or any(
            (slab.axes is None and np.any(stop == i)) or (slab.screen is None and used[i].any())
            for i, slab in enumerate(stack)
        )
    ):
        raise ValueError(f"inconsistent checkpoint: {path.name}")
    return stop, used.sum(axis=1)


def run_column(
    spec,
    rays,
    output,
    *,
    weights=None,
    batch_rows=16384,
    resume=False,
    device=None,
    precision="float64",
    cancelled=None,
):
    """Use one writer and immutable local inputs. A complete run has a manifest."""
    if not isinstance(batch_rows, int) or isinstance(batch_rows, bool) or batch_rows < 1:
        raise ValueError("batch_rows must be a positive integer")
    if not isinstance(resume, bool):
        raise ValueError("resume must be boolean")
    spec, rays, root = map(Path, (spec, rays, output))
    weights = None if weights is None else Path(weights)
    if resume:
        if root.is_symlink() or not root.is_dir():
            raise ValueError("resume requires the original job directory")
    elif root.exists():
        raise FileExistsError(f"output directory exists: {root}")
    raw = spec.read_bytes()
    model = Column.model_validate_json(raw)
    q = _input(rays)
    w = _input(weights, len(q))
    prepared = model.prepare(device=device, precision=precision)
    stack = prepared.slabs
    identity = _identity(spec, rays, weights, batch_rows, prepared)
    if hashlib.sha256(raw).hexdigest() != json.loads(identity)["inputs"]["column"]:
        raise ValueError("column changed during preparation")
    job = hashlib.sha256(identity).hexdigest()
    header = root / "job.json"
    manifest = root / "manifest.json"
    if resume:
        if header.is_symlink() or header.read_bytes() != identity:
            raise ValueError("job identity changed; start in a fresh directory")
    else:
        root.mkdir()
        _publish(header, lambda f: f.write(identity))

    def check_cancel():
        if cancelled is not None and cancelled():
            raise InterruptedError("cancelled; only complete batches are reusable")

    count = len(stack)
    mapped = np.zeros(count, dtype=np.int64)
    blocked = np.zeros(count, dtype=np.int64)
    total = np.zeros(count + 1)
    digest = hashlib.sha256()
    for start in range(0, len(q), batch_rows):
        check_cancel()
        end = min(start + batch_rows, len(q))
        weight = _weights(None if w is None else w[start:end].copy(), end - start)
        source = q[start:end].copy(order="C")
        path = root / f"rows-{start}-{end}.npz"
        if path.is_symlink():
            raise ValueError("linked checkpoint")
        if not path.exists():
            if manifest.exists():
                raise ValueError("completed job has missing rows")
            block = prepared.trace_si(source, weights=weight)
            check_cancel()
            _write(path, job, start, end, block, source)
            del block
        elif not resume:
            raise ValueError("unexpected checkpoint")
        try:
            stop, local = _read(path, job, start, end, stack, weight, source)
        except (BadZipFile, EOFError, ValueError, TypeError) as exc:
            raise ValueError(f"unreadable or invalid checkpoint: {path.name}") from exc
        digest.update(_bytes([start, end, _sha(path)]))
        mapped += local
        blocked += np.bincount(stop + 1, minlength=count + 1)[1:]
        total += np.bincount(stop + 1, weights=weight, minlength=count + 1)
    if not np.isfinite(total).all():
        raise ValueError("unrepresentable weight totals")

    report = dict(
        job_sha256=job,
        rows=len(q),
        batch_rows=batch_rows,
        blocks_sha256=digest.hexdigest(),
        transmitted=len(q) - int(blocked.sum()),
        transmitted_weight=float(total[0]),
        planes=[
            dict(
                name=p.name,
                blocked=int(blocked[i]),
                blocked_weight=float(total[i + 1]),
                mapped=int(mapped[i]),
            )
            for i, p in enumerate(model.planes)
        ],
        retained_array_bytes_per_full_batch=min(batch_rows, len(q)) * (34 * count + 16),
    )
    if (
        header.read_bytes() != identity
        or _identity(spec, rays, weights, batch_rows, prepared) != identity
    ):
        raise ValueError("job inputs changed during evaluation")
    check_cancel()
    payload = _bytes(report)
    if manifest.exists():
        if manifest.is_symlink() or payload != manifest.read_bytes():
            raise ValueError("completed manifest mismatch")
    else:
        _publish(manifest, lambda f: f.write(payload))
    return report
