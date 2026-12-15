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
