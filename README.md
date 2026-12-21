# TEMBeam

A command-line engine for relativistic electron transport in transmission electron optics.
Describe a source, fields, integration settings and stopping conditions in a unit-aware
JSON scene. Run with the Python reference or build the optional Rust CPU / NVIDIA CUDA
extension. Results include trajectory information, backend selection and diagnostics.

This is research software. It transports electrons through **specified fields**.
It does not determine pole material, solve a full microscope from a drawing, or
guarantee that a given field model is accurate for an instrument.

## First run

Use CPython 3.11 or 3.12. Run these commands from the repository root:

```sh
python -m venv .venv
# Activate:  .venv\Scripts\Activate.ps1  (PowerShell)
#       or:  . .venv/bin/activate         (bash)
python -m pip install .
tembeam backends
tembeam init scene.json
tembeam validate scene.json
tembeam run scene.json -o result.json
tembeam inspect result.json
```

`python -m tembeam` is equivalent to `tembeam`. The generated scene starts
a 300 keV electron along +z in a 10 mT field along +y. After 10 ps, expect
approximately **+12.9 µm in x** and **+2.328 mm in z**. The positive x
deflection follows from the negative electron charge. A convergence warning
is expected: a single trajectory does not establish integration accuracy.

Edit the scene and choose a new output name. `tembeam schema scene` and
`tembeam schema result` print the respective JSON schemas. Use `--help`
for command options. Validation checks configuration, not backend support
or numerical convergence. Use trusted input files; local map paths are
relative to the working directory. Review file paths and machine information
in provenance before sharing results.

## Audit a magnetic lens before transferring its calibration

Two lenses labelled with the same peak field and width can have different
axial integrals. Compare **isolated on-axis models** without running a scene:

```sh
tembeam lens-profile --peak "150 mT" --center-z "4 cm" --scale "2 mm" --to-cutoff 20
tembeam lens-profile --peak="-150 mT" --center-z "4 cm" --hwhm "2 mm" --cutoff 20 --to-full --match integral
```

For `x = (z - center_z) / scale`, the full Glaser shape is `1 / (1 + x²)`.
A finite cutoff `N > 0` in **scale lengths** subtracts the edge field and
renormalizes the peak: `(1 - (x/N)²) / (1 + x²)` inside `|x| < N`, zero
elsewhere. This is not a hard window applied to the original bell. The
half-width at half maximum (HWHM) of that normalized shape is
`scale × N / sqrt(N² + 2)`, versus `scale` for the full profile.

- Omit `--cutoff` for a full source. Supply **one** of `--scale` or `--hwhm`.
  A conversion keeps that particular width and the axial centre fixed.
- The JSON report gives SI units, signed central field and support
  (`null` means unbounded). The moments are `∫Bz dz` and `∫Bz² dz`
  from −∞ to +∞ along increasing global z, not the square of the integral.
- `--match peak` (default) holds the central field fixed. At fixed scale
  and cutoff 20 this retains about 93.88% of the full signed integral and
  99.54% of its squared-field integral. `--match integral` or
  `--match squared-integral` instead solves for a new peak preserving
  the chosen moment and original polarity. Matching one moment does not
  guarantee equal trajectories, especially with overlapping fields.

At constant beam momentum the signed integral controls paraxial Larmor
rotation, while the squared-field integral sets the weak, thin-lens
focusing power. These are different calibration targets. In particular,
reversing the field reverses rotation without changing that focusing power.

```python
from tembeam.lens_profile import GlaserProfile

lens = GlaserProfile(peak="150 mT", center_z="4 cm", width="2 mm", width_kind="scale")
finite = lens.convert(20, match="integral")
print(finite.audit())
```

The report is **not** a field descriptor. Finite profiles have derivative
jumps at the joins. This command does not assign physical validity outside
a measured domain, derive off-axis fields or change transport. The existing
`glaser_round_lens` scene field remains the full profile with a separately
declared validity domain; that domain is not a field cutoff.

## Reuse a local ray map

With the rebuilt Rust extension, `tembeam transfer-map` transports fixed-energy,
forward-going rays through smooth **coaxial** Glaser lenses in +z. A full
Lorentz slope equation is stepped in z with RK4. The solver propagates
multivariate Taylor coefficients around a chosen central ray, including mixed
terms. A cubic expansion has 35 terms per output; fifth order has 126.

For example, save this as `section.json`:

```json
{
  "kinetic_energy": "300 keV",
  "start_z": "-8 mm", "stop_z": "8 mm",
  "radius": "0.8 mm", "max_slope": 0.18,
  "steps": 512, "field_order": 7,
  "lenses": [{
    "peak_magnetic_field": "0.35 T",
    "characteristic_length": "2 mm",
    "validity_radius": "0.8 mm",
    "validity_axial_domain": ["-10 mm", "10 mm"]
  }]
}
```

Create a set of input rays using Python:

```python
import numpy as np
rng = np.random.default_rng(42)
q = rng.uniform(-1, 1, (1024, 4)) * [100e-6, 100e-6, .01, .01]
np.save("rays.npy", q)
```

```sh
tembeam transfer-map section.json rays.npy --half-widths-si 0.0001 0.0001 0.01 0.01 --order 5 --check -o comparison.npz
tembeam transfer-map section.json rays.npy --direct -o direct.npz
```

Rows, the optional `--chief-si` (zero by default) and the four positive
half-widths use **x in metres, y in metres, px/pz and py/pz**. The slopes
are dimensionless, not angles in degrees. The map uses normalized offsets;
it refuses inputs outside the box. `--check` also traces all supplied rays,
writing `predicted`, `direct` and `audit_json` to one new archive. Inspect
`comparison.same_grid_errors` for maximum and RMS position and slope errors.
The default map degree is 3. Reuse a built map for more samples:

```python
from pathlib import Path
from tembeam.transfer_maps import RoundLensSection
model = RoundLensSection.model_validate_json(Path("section.json").read_bytes())
section = model.prepare()
optics = section.expand_si([0.0]*4, [1e-4, 1e-4, .01, .01], order=5)
print(optics.compare_si(q[:32]))
out = optics.predict_si(q)
```

Choose three controls independently:

- `steps` sets the axial integration grid. Double it to check convergence.
- `field_order` sets the radial truncation of the **section** field. Order 3
  (default) reproduces the scene lens law. Orders 5, 7 and 9 use additional
  derivatives of its prescribed on-axis profile. They do not change the
  standard scene solver. The section must fit inside each lens validity
  region and by default have radius strictly smaller than every Glaser
  length scale. With `"radial_domain": "local_series"`, a slab away from
  the lens centre may instead use a radius below `hypot(scale, d)`, where
  d is the minimum distance from the centre to that axial interval.
  This follows from the radial expansion parameter
  `r² / (scale − i(z − centre))²`. It only ensures series convergence.
  Near the limit even ninth order can be inaccurate; test field order
  and step refinement against the independent harmonic reference.
- `--order` changes the ray expansion, not the field. Check independent rays
  at the centre, edges and interior. If the error matters for the requested
  observable, try smaller boxes, higher degree or direct tracing. A small
  same-grid residual does not check the integration grid or the lens model.

The Rust section and map builder use FP64 CPU even in a CUDA build; evaluation
of the stored polynomial uses NumPy. Rebuild after changing any optical state.
The radius and slope checks apply at sampled stages, using conservative sums
of absolute polynomial coefficients for a map. These checks do not certify
continuous containment. This method has no hard stops, loss events, reversal,
electric fields, time dependence, spin or phase. Use ordinary scene transport
for direct time stepping. Map terms are local geometric derivatives, not a
unique set of calibrated microscope aberrations.

### Check the optical approximation before reusing a map

An ordinary ray gives one endpoint. A Taylor map propagates its sensitivity
to four initial coordinates, including mixed terms. A polynomial is cheap
to reuse for more bundles through the same smooth optics. Rebuild after
changing energy, section, expansion point, field or aperture of validity.

```sh
tembeam transfer-map section.json rays.npy --half-widths-si 0.0001 0.0001 0.01 0.01 --order 3 --screen-si 1e-10 1e-7 --refinements 3 --halvings 2 --check -o screened.npz
```

The two positive tolerances are transverse distance in metres and the
dimensionless norm of slope differences. Screening is opt-in. The output
contains `states` in original row order, `used_map` (false means direct),
and `audit_json`. With `--check`, `direct` uses the selected section.
The original and selected optics and each decision are recorded.

- The screen tests the centre, eight face centres, 16 corners and 16 half-radius
  interior points of each nested box. It uses a separate fifth-order integrator
  in transverse direction cosines with a closed-form harmonic continuation
  of the specified Glaser field. The independent step-doubling shift must
  be at most 10% of each tolerance.
- Direct RK4 must agree with the independent result before and after mesh
  doubling, and with its doubled mesh, to 50% of each tolerance. Each allowed
  retry doubles the step count and raises the radial order by two up to 9.
  This changes only the diagnostic section, never the main solver. With no
  retries (default) inadequate resolution raises an error.
- Require the map to agree with the direct sample to 50% and with the
  independent sample to 90%. Reduce all four input half-widths together,
  up to two halvings by default. Failed inner checks disqualify larger boxes.
  Trace the remaining in-box rays directly; with no passing box trace them all.
  If a polynomial cannot fit the section domain, try the next smaller box.
  Invalid direct rays or failed independent checks still fail the batch.
- These are probes, **not error bounds**. Check separate rays, the beam
  distribution and relevant observables. The harmonic extension tests the
  assumed on-axis profile, not real lens hardware. The unscreened CPU map
  also checks direct trajectories at its own grid for every request if
  stage bounds including estimated omitted terms use more than 95% of the
  radius or slope limit. The Rust builder tracks absolute sums by degree
  through products and uses the residual of the squared polynomial for
  square roots. These floating-point estimates are not rigorous intervals.
  Rebuild the native extension with the matching 0.2.0 sources.

```python
from tembeam.transfer_validation import screen_si
screen = screen_si(model, [0.]*4, [1e-4, 1e-4, .01, .01],
                   position_tolerance_m=1e-10, slope_tolerance=1e-7, refinements=3)
states, used_map = screen.transport_si(q)
print(screen.evidence)
```

### Optional GPU evaluation

The Rust builder and direct axial solver stay on CPU. For large batches,
install CuPy with a compatible CUDA runtime, driver and NVRTC separately
(tested with CuPy 14, CUDA 12). Use `--cuda 0` on an unscreened map; add
`--check` to compare actual GPU results with the CPU polynomial and direct
rays. CUDA and `--screen-si` are separate modes. Maps requiring direct
boundary checks cannot run on this GPU path.

```python
from tembeam.map_acceleration import CudaTransferMap
cached = CudaTransferMap(optics, device=0)
out = cached.predict_si(q)  # includes transfers to and from the GPU
# Alternatively, for a CuPy float64 array on that device:
# out_device = cached.predict_device_si(q_device)
```

By default arithmetic is FP64. With `precision="mixed"` or `--mixed`, only
nonlinear terms use FP32. Test the change against the observable and domain
of interest. Time setup separately from warm reuse. For device input, order
producer streams before evaluation; the call synchronizes to check status.
There is no automatic backend switch.

## Trace a column with apertures

The 0.3.0 Python package uses the unchanged 0.2.0 native extension.
Build it as described below. Save this as `column.json` alongside the
`rays.npy` array described above. This example starts with an offset,
rolled elliptical stop in a drift. The lens field is defined only on
the second slab. To model overlapping fringes, include each contributing
lens on **every** slab where it acts.

```json
{
  "planes": [
    {
      "name": "entrance stop",
      "origin_xy": ["10 um", "0 um"],
      "roll": "20 deg",
      "aperture_semiaxes": ["90 um", "30 um"],
      "section": {
        "kinetic_energy": "300 keV", "start_z": "-9 mm", "stop_z": "-8 mm",
        "radius": "1 mm", "max_slope": 0.25, "steps": 4, "lenses": []
      }
    },
    {
      "name": "image",
      "section": {
        "kinetic_energy": "300 keV", "start_z": "-8 mm", "stop_z": "8 mm",
        "radius": "0.8 mm", "max_slope": 0.18, "steps": 128, "field_order": 7,
        "lenses": [{
          "peak_magnetic_field": "0.35 T", "center": ["0 m", "0 m", "0 m"],
          "characteristic_length": "2 mm", "validity_radius": "0.8 mm",
          "validity_axial_domain": ["-10 mm", "10 mm"]
        }]
      },
      "screen": {
        "chief": [0, 0, 0, 0], "half_widths": [0.00006, 0.00006, 0.003, 0.003],
        "position_tolerance_m": 1e-10, "slope_tolerance": 1e-7, "refinements": 3
      }
    }
  ]
}
```

```sh
tembeam column column.json rays.npy --batch-rows 8192 -o stack
tembeam column column.json rays.npy --batch-rows 8192 -o stack --resume
```

The input and output coordinates are global `x_m, y_m, px/pz, py/pz`,
for strictly forward, monoenergetic rays. Adjacent exit/entrance z
and energy must match exactly after SI conversion; reuse the same
quantities. Each slab's local +x axis rotates from global +x towards
+y by `roll`, about the translated optical axis `origin_xy`. These frame
changes do not create kicks. Slopes rotate with positions. Specify
aperture semiaxes, local lens axes and map boxes in this local frame.
An optional `--weights weights.npy` gives one nonnegative weight per
source row (default 1). The solver never renormalizes survivors.

- The direct solver traces through the last aperture. Its exit-plane
  mask blocks normalized elliptical radii ≥ 1 − 8 machine epsilons;
  rays within numerical uncertainty of the rim need a refinement check.
  A validity violation stops the batch. There is no model for scattering,
  material thickness, backward motion or continuous wall impacts.
- Omit `screen` for direct transport. After the last stop, screened
  sections use maps only inside accepted boxes and trace other rays
  directly on the selected mesh. Errors can accumulate. Compare
  `Column.model_validate_json(...).prepare().trace_si(q, direct=True)`
  in `tembeam.column` with the mapped result on held-out rays. This
  isolates map error; also vary field order and step count separately.
  `--cuda 0` uses CuPy only for accepted maps. Add `--mixed` for FP32
  nonlinear terms. GPU pilot errors must fit 10% of each tolerance
  relative to the CPU map. These sample checks are not error bounds.
- Keep the inputs immutable. Use a new directory and one writer per job.
  `--resume` checks the job identity and completed batches before reuse;
  it also verifies a completed job. Stale or damaged results fail closed.
  Use a fresh directory after changing inputs, software or batch size.
  Ctrl+C can leave a partial run. Only a verified `manifest.json`
  denotes completion. The reported array size excludes scratch, file
  cache, input, model, preparation and GPU storage.
- `job.json` records hashes, geometry and numerical choices.
  In each `rows-START-END.npz` (exclusive end), `states[plane,row,:]`
  is the global exit state **before** the aperture; `arrived` distinguishes
  missing states (NaN). `used_map` records actual use. `blocked_at[row]`
  is the first blocking plane (zero-based), or −1 for transmission.
  Use the batch row index plus START for source identity when reading
  a batch. Load with `numpy.load(path, allow_pickle=False)`.

## Propagate a wave through electrostatic slices

```python
import numpy as np
x = np.arange(256)
np.save("entrance.npy", np.ones((256,256), dtype=complex))
np.save("potential.npy", np.broadcast_to(5*np.cos(2*np.pi*8*x/256), (3,256,256)))
```

```sh
tembeam multislice entrance.npy potential.npy --energy "300 keV" --pixel-size "25 pm" --slice-thickness "1 nm" --substeps 4 -o transmitted.npz
```

The Python API is `tembeam.wave_transport.ElectrostaticMultislice(...).apply(entrance, potential)`.
Use a complex entrance envelope (y,x) and real **volts** (z,y,x) relative
to vacuum, ordered downstream. Each slab has constant potential along z.
The solver alternates half Fresnel propagation, a full phase advance
`+e phi dz / (hbar v)` for the electron and another half propagation.
This periodic scalar reference uses weak electrostatic coupling, no magnetic
field, absorption or spin. It rejects peak potential energy above 1% of
kinetic energy. This cutoff does not certify accuracy. Refine pixels,
window and physical slices as well as splitting steps. Inspect `audit_json`.
Save `np.load("transmitted.npz")["wave"]` to a new .npy for the imaging step.

## Form an image from a complex exit wave

Use an independently prepared 2D complex NumPy array (y,x). For a reproducible
pure-phase example with unit incident intensity:

```python
import numpy as np
x = np.arange(256)
wave = np.broadcast_to(np.exp(0.1j * np.cos(2*np.pi*8*x/256)), (256, 256))
np.save("exit.npy", wave)
```

```sh
tembeam phase-contrast exit.npy --energy "300 keV" --pixel-size "25 pm" --defocus "10 nm" --aperture "10 mrad" -o image.npz
```

```python
import json
with np.load("image.npz", allow_pickle=False) as image:
    print(image["intensity"].min(), image["intensity"].max())
    print(json.loads(str(image["audit_json"]))["warnings"])
```

The Python API is `tembeam.coherent_imaging.CoherentImaging(...).apply(wave)`.
Positive defocus is downstream. With `s = wavelength × spatial frequency`,
the field-free transfer phase relative to the axial carrier is
`2π z (sqrt(1-s²) − 1) / wavelength`. The default angular spectrum uses
this dispersion for the represented propagating modes. Compare with
`--propagation paraxial`. Optional `--cs` adds the small-angle phase
`−π Cs s⁴ / (2 wavelength)`. The circular pupil includes its edge with an
eight-ULP allowance in the sine of the semi-angle, excluding grazing modes.

This CPU readout saves the resulting complex `wave`, point `intensity` and
`audit_json`. It assumes a periodic field of view, one coherent mode, square
object-referred pixels and no detector response. Check larger windows and
finer sampling, including intensity aliasing. A particle density cannot
supply the missing exit-wave phase. No specimen interaction, magnetic phase
or partial coherence is inferred.

## Native acceleration

This repository ships source, not native binaries. Use a Rust toolchain
(edition 2021, Rust 1.81 or later), a platform C/C++ toolchain and the active
Python environment from above. On Windows use an x64 developer shell.

```sh
python -m pip install "maturin>=1.8,<2"
maturin develop --locked --release --manifest-path native/tembeam-core/Cargo.toml
tembeam backends
tembeam run scene.json --backend native_cpu -o cpu.json
```

For NVIDIA hardware, install a compatible CUDA toolkit, driver and supported
host compiler. Make `nvcc` available and set `CUDA_PATH` to the toolkit root.
Set `TEMBEAM_CUDA_ARCHS` to a comma-separated list of compute capabilities
supported by your GPU and toolkit, for example `86` for compute capability
8.6. Build this variant **instead of** the CPU-only extension:

```sh
maturin develop --locked --release --features cuda --manifest-path native/tembeam-core/Cargo.toml
tembeam backends
tembeam run scene.json --backend gpu -o gpu.json
```

Both native builds install the same extension name. Check the actual backend
and precision in the result. Hardware availability does not imply support for
every field combination. Use an explicit backend for reproducibility.

## Interpretation

- Field options include uniform fields, near-axis magnetic round lenses,
  electrostatic and multipole models and sampled field maps. Inspect each
  model's validity domain and the result diagnostics.
- The Glaser lens, for example, expands a prescribed axial field near the axis;
  the trajectory solver does not make that field valid far from the bore.
- Compare step sizes, conservation laws, loss events and physical observables
  before relying on a calculation. The trajectory of a classical particle is
  not a coherent detector image.

## License

[MIT](LICENSE) for TEMBeam. External dependencies and build tools retain their
own licenses. No vendor runtime or instrument data is distributed here.
