use std::error::Error;
use std::fmt::{Display, Formatter};
use std::str::FromStr;

/// Exact speed of light in vacuum, in metres per second.
pub const SPEED_OF_LIGHT_M_PER_S: f64 = 299_792_458.0;
/// CODATA 2018 electron rest mass, in kilograms.
pub const ELECTRON_MASS_KG: f64 = 9.109_383_701_5e-31;
/// Exact elementary charge with the electron sign, in coulombs.
pub const ELECTRON_CHARGE_C: f64 = -1.602_176_634e-19;

#[derive(Debug, Clone, PartialEq)]
pub enum SimulationError {
    InvalidInput(String),
    BackendUnavailable(String),
    BackendFailure(String),
    NumericalFailure(String),
}

impl Display for SimulationError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidInput(message) => write!(formatter, "invalid simulation input: {message}"),
            Self::BackendUnavailable(message) => {
                write!(formatter, "backend unavailable: {message}")
            }
            Self::BackendFailure(message) => write!(formatter, "backend failure: {message}"),
            Self::NumericalFailure(message) => write!(formatter, "numerical failure: {message}"),
        }
    }
}

impl Error for SimulationError {}

/// Particle coordinates and mechanical momenta in structure-of-arrays form.
///
/// Positions are metres and momenta are kg m/s. All six arrays always have the
/// same length after validation.
#[derive(Debug, Clone, PartialEq)]
pub struct ParticleBatch {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub z: Vec<f64>,
    pub px: Vec<f64>,
    pub py: Vec<f64>,
    pub pz: Vec<f64>,
}

impl ParticleBatch {
    pub fn from_aos(
        positions_m: &[[f64; 3]],
        momenta_kg_m_per_s: &[[f64; 3]],
    ) -> Result<Self, SimulationError> {
        if positions_m.len() != momenta_kg_m_per_s.len() {
            return Err(SimulationError::InvalidInput(format!(
                "positions length {} does not match momenta length {}",
                positions_m.len(),
                momenta_kg_m_per_s.len()
            )));
        }

        let particle_count = positions_m.len();
        let mut particles = Self {
            x: Vec::with_capacity(particle_count),
            y: Vec::with_capacity(particle_count),
            z: Vec::with_capacity(particle_count),
            px: Vec::with_capacity(particle_count),
            py: Vec::with_capacity(particle_count),
            pz: Vec::with_capacity(particle_count),
        };
        for (position, momentum) in positions_m.iter().zip(momenta_kg_m_per_s) {
            particles.x.push(position[0]);
            particles.y.push(position[1]);
            particles.z.push(position[2]);
            particles.px.push(momentum[0]);
            particles.py.push(momentum[1]);
            particles.pz.push(momentum[2]);
        }
        particles.validate()?;
        Ok(particles)
    }

    pub fn len(&self) -> usize {
        self.x.len()
    }

    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }

    pub fn positions_aos(&self) -> Vec<[f64; 3]> {
        (0..self.len())
            .map(|index| [self.x[index], self.y[index], self.z[index]])
            .collect()
    }

    pub fn momenta_aos(&self) -> Vec<[f64; 3]> {
        (0..self.len())
            .map(|index| [self.px[index], self.py[index], self.pz[index]])
            .collect()
    }

    pub fn validate(&self) -> Result<(), SimulationError> {
        let particle_count = self.x.len();
        if particle_count == 0 {
            return Err(SimulationError::InvalidInput(
                "at least one particle is required".to_owned(),
            ));
        }
        for (name, length) in [
            ("y", self.y.len()),
            ("z", self.z.len()),
            ("px", self.px.len()),
            ("py", self.py.len()),
            ("pz", self.pz.len()),
        ] {
            if length != particle_count {
                return Err(SimulationError::InvalidInput(format!(
                    "SoA array `{name}` has length {length}, expected {particle_count}"
                )));
            }
        }
        for (name, values) in [
            ("x", &self.x),
            ("y", &self.y),
            ("z", &self.z),
            ("px", &self.px),
            ("py", &self.py),
            ("pz", &self.pz),
        ] {
            if let Some(index) = values.iter().position(|value| !value.is_finite()) {
                return Err(SimulationError::InvalidInput(format!(
                    "particle array `{name}` contains a non-finite value at index {index}"
                )));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UniformFields {
    /// Electric field in V/m.
    pub electric_v_per_m: [f64; 3],
    /// Magnetic flux density in tesla.
    pub magnetic_t: [f64; 3],
}

impl UniformFields {
    pub fn validate(&self) -> Result<(), SimulationError> {
        for (name, values) in [
            ("electric_v_per_m", self.electric_v_per_m),
            ("magnetic_t", self.magnetic_t),
        ] {
            if let Some(index) = values.iter().position(|value| !value.is_finite()) {
                return Err(SimulationError::InvalidInput(format!(
                    "field `{name}` contains a non-finite component at index {index}"
                )));
            }
        }
        Ok(())
    }
}

/// Source-free third-order near-axis expansion of a Glaser round-lens field.
///
/// The validity interval is expressed in global `z`, while radial validity is
/// measured around `center_m[0..2]`. All values use SI units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlaserMagneticField {
    pub peak_magnetic_t: f64,
    pub center_m: [f64; 3],
    pub characteristic_length_m: f64,
    pub validity_radius_m: f64,
    pub validity_z_m: [f64; 2],
}

impl GlaserMagneticField {
    pub fn validate(&self) -> Result<(), SimulationError> {
        if !self.peak_magnetic_t.is_finite() {
            return Err(SimulationError::InvalidInput(
                "Glaser peak_magnetic_t must be finite".to_owned(),
            ));
        }
        if let Some(index) = self.center_m.iter().position(|value| !value.is_finite()) {
            return Err(SimulationError::InvalidInput(format!(
                "Glaser center_m contains a non-finite component at index {index}"
            )));
        }
        if !self.characteristic_length_m.is_finite() || self.characteristic_length_m <= 0.0 {
            return Err(SimulationError::InvalidInput(
                "Glaser characteristic_length_m must be finite and greater than zero".to_owned(),
            ));
        }
        if !self.validity_radius_m.is_finite() || self.validity_radius_m <= 0.0 {
            return Err(SimulationError::InvalidInput(
                "Glaser validity_radius_m must be finite and greater than zero".to_owned(),
            ));
        }
        if self.validity_z_m.iter().any(|value| !value.is_finite())
            || self.validity_z_m[0] >= self.validity_z_m[1]
        {
            return Err(SimulationError::InvalidInput(
                "Glaser validity_z_m must contain finite, strictly increasing global-z bounds"
                    .to_owned(),
            ));
        }
        Ok(())
    }

    pub fn contains(self, position_m: [f64; 3]) -> bool {
        let radial_m = (position_m[0] - self.center_m[0]).hypot(position_m[1] - self.center_m[1]);
        radial_m <= self.validity_radius_m
            && position_m[2] >= self.validity_z_m[0]
            && position_m[2] <= self.validity_z_m[1]
    }

    pub fn magnetic_t(self, position_m: [f64; 3]) -> Result<[f64; 3], SimulationError> {
        if !self.contains(position_m) {
            return Err(SimulationError::InvalidInput(format!(
                "Glaser field evaluation position [{:.17e}, {:.17e}, {:.17e}] m is outside the declared validity radius/global-z interval",
                position_m[0], position_m[1], position_m[2]
            )));
        }
        let local_x = position_m[0] - self.center_m[0];
        let local_y = position_m[1] - self.center_m[1];
        let axial_offset = position_m[2] - self.center_m[2];
        let normalized_axial = axial_offset / self.characteristic_length_m;
        let denominator = 1.0 + normalized_axial * normalized_axial;
        let axial = self.peak_magnetic_t / denominator;
        let first_derivative = -2.0 * self.peak_magnetic_t * normalized_axial
            / (self.characteristic_length_m * denominator * denominator);
        let second_derivative = self.peak_magnetic_t
            * (-2.0 + 6.0 * normalized_axial * normalized_axial)
            / (self.characteristic_length_m.powi(2) * denominator.powi(3));
        let third_derivative = 24.0
            * self.peak_magnetic_t
            * normalized_axial
            * (1.0 - normalized_axial * normalized_axial)
            / (self.characteristic_length_m.powi(3) * denominator.powi(4));
        let radial_squared = local_x * local_x + local_y * local_y;
        let radial_factor = -0.5 * first_derivative + 0.0625 * radial_squared * third_derivative;
        let magnetic = [
            local_x * radial_factor,
            local_y * radial_factor,
            axial - 0.25 * radial_squared * second_derivative,
        ];
        if magnetic.iter().any(|value| !value.is_finite()) {
            return Err(SimulationError::NumericalFailure(
                "Glaser field evaluation produced a non-finite component; inspect parameter scales"
                    .to_owned(),
            ));
        }
        Ok(magnetic)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimulationConfig {
    pub charge_c: f64,
    pub mass_kg: f64,
    pub dt_s: f64,
    pub steps: u64,
}

impl SimulationConfig {
    pub fn electron(dt_s: f64, steps: u64) -> Self {
        Self {
            charge_c: ELECTRON_CHARGE_C,
            mass_kg: ELECTRON_MASS_KG,
            dt_s,
            steps,
        }
    }

    pub fn validate(&self) -> Result<(), SimulationError> {
        if !self.charge_c.is_finite() || self.charge_c == 0.0 {
            return Err(SimulationError::InvalidInput(
                "charge_c must be finite and non-zero".to_owned(),
            ));
        }
        if !self.mass_kg.is_finite() || self.mass_kg <= 0.0 {
            return Err(SimulationError::InvalidInput(
                "mass_kg must be finite and greater than zero".to_owned(),
            ));
        }
        if !self.dt_s.is_finite() || self.dt_s <= 0.0 {
            return Err(SimulationError::InvalidInput(
                "dt_s must be finite and greater than zero".to_owned(),
            ));
        }
        if self.steps == 0 {
            return Err(SimulationError::InvalidInput(
                "steps must be greater than zero".to_owned(),
            ));
        }
        let simulated_time = self.dt_s * self.steps as f64;
        if !simulated_time.is_finite() {
            return Err(SimulationError::InvalidInput(
                "dt_s * steps must be finite".to_owned(),
            ));
        }
        let mass_times_c = self.mass_kg * SPEED_OF_LIGHT_M_PER_S;
        if !mass_times_c.is_finite() || mass_times_c == 0.0 {
            return Err(SimulationError::InvalidInput(
                "mass_kg is outside the numerically representable range".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Relativistic momentum integrator used for each uniform-field time step.
///
/// `Boris` remains the default used by the compatibility entry points.
/// `HigueraCary` uses the volume-preserving, crossed-field-drift-preserving
/// rotation of Higuera and Cary, Physics of Plasmas 24, 052104 (2017),
/// Eq. (20), DOI 10.1063/1.4979989.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Integrator {
    #[default]
    Boris,
    HigueraCary,
}

impl Integrator {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Boris => "boris",
            Self::HigueraCary => "higuera_cary",
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn ffi_code(self) -> i32 {
        match self {
            Self::Boris => 0,
            Self::HigueraCary => 1,
        }
    }

    pub(crate) fn numerical_method(self) -> &'static str {
        match self {
            Self::Boris => "relativistic Boris momentum rotation with trapezoidal position drift",
            Self::HigueraCary => {
                "Higuera-Cary relativistic momentum rotation with trapezoidal position drift"
            }
        }
    }
}

impl FromStr for Integrator {
    type Err = SimulationError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.to_ascii_lowercase().as_str() {
            "boris" => Ok(Self::Boris),
            "higuera_cary" => Ok(Self::HigueraCary),
            _ => Err(SimulationError::InvalidInput(format!(
                "unknown integrator `{value}`; expected boris or higuera_cary"
            ))),
        }
    }
}

/// Explicit arithmetic/storage precision used by the particle pusher.
///
/// Python and public Rust particle batches always cross the API boundary as
/// `f64`. `Float32` performs state storage, field storage, and every physical
/// step calculation in `f32`, then widens the returned state for diagnostics.
/// `MixedFloat32Fields` retains `f64` state and pusher arithmetic but rounds
/// each field sample through `f32` before applying it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Precision {
    #[default]
    Float64,
    Float32,
    MixedFloat32Fields,
}

impl Precision {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Float64 => "float64",
            Self::Float32 => "float32",
            Self::MixedFloat32Fields => "mixed_float32_fields",
        }
    }

    pub fn state_precision(self) -> &'static str {
        match self {
            Self::Float32 => "float32",
            Self::Float64 | Self::MixedFloat32Fields => "float64",
        }
    }

    pub fn field_precision(self) -> &'static str {
        match self {
            Self::Float64 => "float64",
            Self::Float32 | Self::MixedFloat32Fields => "float32",
        }
    }

    pub fn precision_contract(self) -> &'static str {
        match self {
            Self::Float64 => {
                "state, field values, and per-step arithmetic are float64; diagnostics and reductions are float64"
            }
            Self::Float32 => {
                "Python/Rust boundary is float64; state, field values, and per-step physical arithmetic are explicitly cast to float32; returned state is widened to float64; validity decisions and diagnostics/reductions are float64"
            }
            Self::MixedFloat32Fields => {
                "state and per-step arithmetic are float64; each supplied or analytically sampled field component is explicitly rounded float64-to-float32-to-float64 before the momentum update; validity decisions and diagnostics/reductions are float64"
            }
        }
    }
}

impl FromStr for Precision {
    type Err = SimulationError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "float64" => Ok(Self::Float64),
            "float32" => Ok(Self::Float32),
            "mixed_float32_fields" => Ok(Self::MixedFloat32Fields),
            _ => Err(SimulationError::InvalidInput(format!(
                "unsupported precision `{value}`; expected float64, float32, or mixed_float32_fields"
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    CpuF64,
    CpuF32,
    CpuMixedFloat32Fields,
    CudaF64,
    CudaF32,
    CudaMixedFloat32Fields,
}

impl Backend {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::CpuF64 | Self::CpuF32 | Self::CpuMixedFloat32Fields => "cpu",
            Self::CudaF64 | Self::CudaF32 | Self::CudaMixedFloat32Fields => "cuda",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnergySummary {
    pub minimum_j: f64,
    pub maximum_j: f64,
    pub mean_j: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Diagnostics {
    pub particle_count: usize,
    pub steps: u64,
    pub simulated_time_s: f64,
    pub initial_kinetic_energy: EnergySummary,
    pub final_kinetic_energy: EnergySummary,
    /// Maximum of `|(K_f-K_i) - q E dot (x_f-x_i)|`.
    pub max_abs_energy_work_residual_j: f64,
    pub max_relative_energy_work_residual: f64,
    /// Defined only when E is exactly zero.
    pub max_relative_magnetic_energy_drift: Option<f64>,
    pub all_outputs_finite: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RunMetadata {
    pub backend_requested: String,
    pub backend_used: Backend,
    pub precision: &'static str,
    pub state_precision: &'static str,
    pub field_precision: &'static str,
    pub diagnostics_precision: &'static str,
    pub precision_contract: &'static str,
    pub integrator: Integrator,
    pub physical_model: &'static str,
    pub numerical_method: &'static str,
    pub state_time_centering: &'static str,
    pub field_representation: &'static str,
    pub deterministic: bool,
    pub approximations: Vec<String>,
    pub selection_reason: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SimulationOutcome {
    pub particles: ParticleBatch,
    pub diagnostics: Diagnostics,
    pub metadata: RunMetadata,
}

pub(crate) struct DiagnosticInputs {
    initial_x: Vec<f64>,
    initial_y: Vec<f64>,
    initial_z: Vec<f64>,
    initial_energies: Vec<f64>,
}

pub(crate) fn validate_inputs(
    particles: &ParticleBatch,
    fields: &UniformFields,
    config: &SimulationConfig,
) -> Result<(), SimulationError> {
    particles.validate()?;
    fields.validate()?;
    config.validate()?;
    Ok(())
}

pub(crate) fn capture_diagnostic_inputs(
    particles: &ParticleBatch,
    mass_kg: f64,
) -> DiagnosticInputs {
    DiagnosticInputs {
        initial_x: particles.x.clone(),
        initial_y: particles.y.clone(),
        initial_z: particles.z.clone(),
        initial_energies: kinetic_energies(particles, mass_kg),
    }
}

pub(crate) fn finish_diagnostics(
    particles: &ParticleBatch,
    initial: DiagnosticInputs,
    fields: UniformFields,
    config: SimulationConfig,
) -> Result<Diagnostics, SimulationError> {
    let all_outputs_finite = [
        &particles.x,
        &particles.y,
        &particles.z,
        &particles.px,
        &particles.py,
        &particles.pz,
    ]
    .into_iter()
    .all(|values| values.iter().all(|value| value.is_finite()));
    if !all_outputs_finite {
        return Err(SimulationError::NumericalFailure(
            "the integrator produced a non-finite particle state; reduce dt_s or inspect input scales"
                .to_owned(),
        ));
    }

    let final_energies = kinetic_energies(particles, config.mass_kg);
    if final_energies.iter().any(|energy| !energy.is_finite()) {
        return Err(SimulationError::NumericalFailure(
            "the kinetic-energy diagnostic overflowed".to_owned(),
        ));
    }

    let mut max_abs_residual: f64 = 0.0;
    let mut max_relative_residual: f64 = 0.0;
    let mut max_magnetic_drift: f64 = 0.0;
    for (index, final_energy) in final_energies.iter().copied().enumerate() {
        let displacement = [
            particles.x[index] - initial.initial_x[index],
            particles.y[index] - initial.initial_y[index],
            particles.z[index] - initial.initial_z[index],
        ];
        let field_work = config.charge_c * dot(fields.electric_v_per_m, displacement);
        let energy_delta = final_energy - initial.initial_energies[index];
        let residual = (energy_delta - field_work).abs();
        max_abs_residual = max_abs_residual.max(residual);
        let scale = initial.initial_energies[index]
            .abs()
            .max(final_energy.abs())
            .max(field_work.abs())
            .max(f64::MIN_POSITIVE);
        max_relative_residual = max_relative_residual.max(residual / scale);
        if fields.electric_v_per_m == [0.0; 3] {
            max_magnetic_drift = max_magnetic_drift.max(
                energy_delta.abs() / initial.initial_energies[index].abs().max(f64::MIN_POSITIVE),
            );
        }
    }

    Ok(Diagnostics {
        particle_count: particles.len(),
        steps: config.steps,
        simulated_time_s: config.dt_s * config.steps as f64,
        initial_kinetic_energy: summarize(&initial.initial_energies),
        final_kinetic_energy: summarize(&final_energies),
        max_abs_energy_work_residual_j: max_abs_residual,
        max_relative_energy_work_residual: max_relative_residual,
        max_relative_magnetic_energy_drift: (fields.electric_v_per_m == [0.0; 3])
            .then_some(max_magnetic_drift),
        all_outputs_finite,
    })
}

/// Finish diagnostics for a spatially varying field using the discrete work
/// accumulated from the exact field samples applied by the pusher.
pub(crate) fn finish_diagnostics_with_work(
    particles: &ParticleBatch,
    initial: DiagnosticInputs,
    accumulated_electric_work_j: &[f64],
    electric_field_is_zero: bool,
    config: SimulationConfig,
) -> Result<Diagnostics, SimulationError> {
    if accumulated_electric_work_j.len() != particles.len() {
        return Err(SimulationError::NumericalFailure(
            "spatial-field work diagnostic length does not match particle count".to_owned(),
        ));
    }
    let all_outputs_finite = [
        &particles.x,
        &particles.y,
        &particles.z,
        &particles.px,
        &particles.py,
        &particles.pz,
    ]
    .into_iter()
    .all(|values| values.iter().all(|value| value.is_finite()))
        && accumulated_electric_work_j
            .iter()
            .all(|value| value.is_finite());
    if !all_outputs_finite {
        return Err(SimulationError::NumericalFailure(
            "the spatial-field integrator or work diagnostic produced a non-finite value"
                .to_owned(),
        ));
    }
    let final_energies = kinetic_energies(particles, config.mass_kg);
    if final_energies.iter().any(|energy| !energy.is_finite()) {
        return Err(SimulationError::NumericalFailure(
            "the kinetic-energy diagnostic overflowed".to_owned(),
        ));
    }
    let mut max_abs_residual: f64 = 0.0;
    let mut max_relative_residual: f64 = 0.0;
    let mut max_magnetic_drift: f64 = 0.0;
    for index in 0..particles.len() {
        let energy_delta = final_energies[index] - initial.initial_energies[index];
        let work = accumulated_electric_work_j[index];
        let residual = (energy_delta - work).abs();
        max_abs_residual = max_abs_residual.max(residual);
        let scale = initial.initial_energies[index]
            .abs()
            .max(final_energies[index].abs())
            .max(work.abs())
            .max(f64::MIN_POSITIVE);
        max_relative_residual = max_relative_residual.max(residual / scale);
        if electric_field_is_zero {
            max_magnetic_drift = max_magnetic_drift.max(
                energy_delta.abs() / initial.initial_energies[index].abs().max(f64::MIN_POSITIVE),
            );
        }
    }
    Ok(Diagnostics {
        particle_count: particles.len(),
        steps: config.steps,
        simulated_time_s: config.dt_s * config.steps as f64,
        initial_kinetic_energy: summarize(&initial.initial_energies),
        final_kinetic_energy: summarize(&final_energies),
        max_abs_energy_work_residual_j: max_abs_residual,
        max_relative_energy_work_residual: max_relative_residual,
        max_relative_magnetic_energy_drift: electric_field_is_zero.then_some(max_magnetic_drift),
        all_outputs_finite,
    })
}

/// Advance synchronized `(x, p)` states with a relativistic Boris momentum
/// update bracketed by a trapezoidal drift.
pub fn run_uniform_cpu(
    particles: ParticleBatch,
    fields: UniformFields,
    config: SimulationConfig,
) -> Result<SimulationOutcome, SimulationError> {
    run_uniform_cpu_with_integrator(particles, fields, config, Integrator::Boris)
}

/// Advance synchronized `(x, p)` states with the selected relativistic
/// momentum update, bracketed by a trapezoidal drift.
///
/// This is the configurable entry point. [`run_uniform_cpu`] is retained as a
/// source-compatible Boris wrapper for existing callers.
pub fn run_uniform_cpu_with_integrator(
    particles: ParticleBatch,
    fields: UniformFields,
    config: SimulationConfig,
    integrator: Integrator,
) -> Result<SimulationOutcome, SimulationError> {
    run_uniform_cpu_with_precision(particles, fields, config, integrator, Precision::Float64)
}

/// Run the CPU uniform-field pusher with an explicit precision contract.
pub fn run_uniform_cpu_with_precision(
    mut particles: ParticleBatch,
    fields: UniformFields,
    config: SimulationConfig,
    integrator: Integrator,
    precision: Precision,
) -> Result<SimulationOutcome, SimulationError> {
    validate_inputs(&particles, &fields, &config)?;
    if precision == Precision::Float32 {
        return run_uniform_cpu_f32(particles, fields, config, integrator);
    }
    let diagnostic_inputs = capture_diagnostic_inputs(&particles, config.mass_kg);
    let pusher_fields = if precision == Precision::MixedFloat32Fields {
        quantize_uniform_fields_to_f32(fields)?
    } else {
        fields
    };
    let electric_half_impulse = [
        config.charge_c * pusher_fields.electric_v_per_m[0] * config.dt_s * 0.5,
        config.charge_c * pusher_fields.electric_v_per_m[1] * config.dt_s * 0.5,
        config.charge_c * pusher_fields.electric_v_per_m[2] * config.dt_s * 0.5,
    ];
    let magnetic_rotation_prefactor = config.charge_c * config.dt_s / (2.0 * config.mass_kg);

    match integrator {
        Integrator::Boris => advance_uniform_cpu::<false>(
            &mut particles,
            pusher_fields.magnetic_t,
            electric_half_impulse,
            magnetic_rotation_prefactor,
            config,
        ),
        Integrator::HigueraCary => advance_uniform_cpu::<true>(
            &mut particles,
            pusher_fields.magnetic_t,
            electric_half_impulse,
            magnetic_rotation_prefactor,
            config,
        ),
    }

    let diagnostics = finish_diagnostics(&particles, diagnostic_inputs, fields, config)?;
    Ok(SimulationOutcome {
        particles,
        diagnostics,
        metadata: RunMetadata {
            backend_requested: "cpu".to_owned(),
            backend_used: match precision {
                Precision::Float64 => Backend::CpuF64,
                Precision::MixedFloat32Fields => Backend::CpuMixedFloat32Fields,
                Precision::Float32 => unreachable!("float32 dispatch returned above"),
            },
            precision: precision.as_str(),
            state_precision: precision.state_precision(),
            field_precision: precision.field_precision(),
            diagnostics_precision: "float64",
            precision_contract: precision.precision_contract(),
            integrator,
            physical_model: "relativistic Lorentz force dp/dt = q(E + v cross B)",
            numerical_method: integrator.numerical_method(),
            state_time_centering: "synchronized position and mechanical momentum",
            field_representation: "uniform 3D electric and magnetic fields",
            deterministic: true,
            approximations: if precision == Precision::MixedFloat32Fields {
                vec!["uniform field components rounded float64-to-float32-to-float64 before every momentum update".to_owned()]
            } else {
                Vec::new()
            },
            selection_reason: format!(
                "CPU {} uniform-field backend explicitly selected",
                precision.as_str()
            ),
        },
    })
}

#[inline]
fn advance_uniform_cpu<const HIGUERA_CARY: bool>(
    particles: &mut ParticleBatch,
    magnetic_t: [f64; 3],
    electric_half_impulse: [f64; 3],
    magnetic_rotation_prefactor: f64,
    config: SimulationConfig,
) {
    for _ in 0..config.steps {
        for index in 0..particles.len() {
            let old_momentum = [
                particles.px[index],
                particles.py[index],
                particles.pz[index],
            ];
            let old_velocity = velocity(old_momentum, config.mass_kg);
            let new_momentum = if HIGUERA_CARY {
                higuera_cary_momentum_update(
                    old_momentum,
                    electric_half_impulse,
                    magnetic_t,
                    magnetic_rotation_prefactor,
                    config.mass_kg,
                )
            } else {
                boris_momentum_update(
                    old_momentum,
                    electric_half_impulse,
                    magnetic_t,
                    magnetic_rotation_prefactor,
                    config.mass_kg,
                )
            };
            let new_velocity = velocity(new_momentum, config.mass_kg);

            particles.px[index] = new_momentum[0];
            particles.py[index] = new_momentum[1];
            particles.pz[index] = new_momentum[2];
            particles.x[index] += 0.5 * config.dt_s * (old_velocity[0] + new_velocity[0]);
            particles.y[index] += 0.5 * config.dt_s * (old_velocity[1] + new_velocity[1]);
            particles.z[index] += 0.5 * config.dt_s * (old_velocity[2] + new_velocity[2]);
        }
    }
}

pub(crate) fn quantize_uniform_fields_to_f32(
    fields: UniformFields,
) -> Result<UniformFields, SimulationError> {
    Ok(UniformFields {
        electric_v_per_m: quantize_vector_to_f32(
            "uniform electric field",
            fields.electric_v_per_m,
        )?,
        magnetic_t: quantize_vector_to_f32("uniform magnetic field", fields.magnetic_t)?,
    })
}

pub(crate) fn quantize_vector_to_f32(
    name: &str,
    values: [f64; 3],
) -> Result<[f64; 3], SimulationError> {
    Ok([
        checked_f32(name, values[0])? as f64,
        checked_f32(name, values[1])? as f64,
        checked_f32(name, values[2])? as f64,
    ])
}

pub(crate) fn checked_f32(name: &str, value: f64) -> Result<f32, SimulationError> {
    let rounded = value as f32;
    if !rounded.is_finite() {
        return Err(SimulationError::InvalidInput(format!(
            "{name} value {value:.17e} is outside the finite float32 range"
        )));
    }
    Ok(rounded)
}

pub(crate) fn checked_nonzero_f32(name: &str, value: f64) -> Result<f32, SimulationError> {
    let rounded = checked_f32(name, value)?;
    if rounded == 0.0 {
        return Err(SimulationError::InvalidInput(format!(
            "{name} value {value:.17e} rounds to zero in float32 but must remain non-zero"
        )));
    }
    Ok(rounded)
}

#[derive(Debug)]
pub(crate) struct F32ParticleBatch {
    pub(crate) x: Vec<f32>,
    pub(crate) y: Vec<f32>,
    pub(crate) z: Vec<f32>,
    pub(crate) px: Vec<f32>,
    pub(crate) py: Vec<f32>,
    pub(crate) pz: Vec<f32>,
}

impl F32ParticleBatch {
    pub(crate) fn from_f64(particles: &ParticleBatch) -> Result<Self, SimulationError> {
        fn convert(name: &str, values: &[f64]) -> Result<Vec<f32>, SimulationError> {
            values
                .iter()
                .enumerate()
                .map(|(index, value)| checked_f32(&format!("particle `{name}`[{index}]"), *value))
                .collect()
        }
        Ok(Self {
            x: convert("x", &particles.x)?,
            y: convert("y", &particles.y)?,
            z: convert("z", &particles.z)?,
            px: convert("px", &particles.px)?,
            py: convert("py", &particles.py)?,
            pz: convert("pz", &particles.pz)?,
        })
    }

    pub(crate) fn into_f64(self) -> ParticleBatch {
        ParticleBatch {
            x: self.x.into_iter().map(f64::from).collect(),
            y: self.y.into_iter().map(f64::from).collect(),
            z: self.z.into_iter().map(f64::from).collect(),
            px: self.px.into_iter().map(f64::from).collect(),
            py: self.py.into_iter().map(f64::from).collect(),
            pz: self.pz.into_iter().map(f64::from).collect(),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.x.len()
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct F32Config {
    pub(crate) charge_c: f32,
    pub(crate) mass_kg: f32,
    pub(crate) dt_s: f32,
    pub(crate) steps: u64,
}

impl F32Config {
    pub(crate) fn from_f64(config: SimulationConfig) -> Result<Self, SimulationError> {
        Ok(Self {
            charge_c: checked_nonzero_f32("charge_c", config.charge_c)?,
            mass_kg: checked_nonzero_f32("mass_kg", config.mass_kg)?,
            dt_s: checked_nonzero_f32("dt_s", config.dt_s)?,
            steps: config.steps,
        })
    }
}

fn run_uniform_cpu_f32(
    particles: ParticleBatch,
    fields: UniformFields,
    config: SimulationConfig,
    integrator: Integrator,
) -> Result<SimulationOutcome, SimulationError> {
    let diagnostic_inputs = capture_diagnostic_inputs(&particles, config.mass_kg);
    let mut state = F32ParticleBatch::from_f64(&particles)?;
    let f32_fields = [
        checked_f32("uniform electric field x", fields.electric_v_per_m[0])?,
        checked_f32("uniform electric field y", fields.electric_v_per_m[1])?,
        checked_f32("uniform electric field z", fields.electric_v_per_m[2])?,
        checked_f32("uniform magnetic field x", fields.magnetic_t[0])?,
        checked_f32("uniform magnetic field y", fields.magnetic_t[1])?,
        checked_f32("uniform magnetic field z", fields.magnetic_t[2])?,
    ];
    let f32_config = F32Config::from_f64(config)?;
    let electric_half_impulse = [
        f32_config.charge_c * f32_fields[0] * f32_config.dt_s * 0.5_f32,
        f32_config.charge_c * f32_fields[1] * f32_config.dt_s * 0.5_f32,
        f32_config.charge_c * f32_fields[2] * f32_config.dt_s * 0.5_f32,
    ];
    let magnetic_rotation_prefactor =
        f32_config.charge_c * f32_config.dt_s / (2.0_f32 * f32_config.mass_kg);
    advance_uniform_cpu_f32(
        &mut state,
        [f32_fields[3], f32_fields[4], f32_fields[5]],
        electric_half_impulse,
        magnetic_rotation_prefactor,
        f32_config,
        integrator,
    );
    let particles = state.into_f64();
    let diagnostics = finish_diagnostics(&particles, diagnostic_inputs, fields, config)?;
    Ok(SimulationOutcome {
        particles,
        diagnostics,
        metadata: RunMetadata {
            backend_requested: "cpu".to_owned(),
            backend_used: Backend::CpuF32,
            precision: Precision::Float32.as_str(),
            state_precision: Precision::Float32.state_precision(),
            field_precision: Precision::Float32.field_precision(),
            diagnostics_precision: "float64",
            precision_contract: Precision::Float32.precision_contract(),
            integrator,
            physical_model: "relativistic Lorentz force dp/dt = q(E + v cross B)",
            numerical_method: integrator.numerical_method(),
            state_time_centering: "synchronized position and mechanical momentum",
            field_representation: "uniform 3D electric and magnetic fields",
            deterministic: true,
            approximations: vec![
                "boundary state, uniform fields, charge, mass, and step size rounded to float32 before integration; output state widened to float64".to_owned(),
            ],
            selection_reason: "CPU float32 uniform-field backend explicitly selected".to_owned(),
        },
    })
}

fn advance_uniform_cpu_f32(
    particles: &mut F32ParticleBatch,
    magnetic_t: [f32; 3],
    electric_half_impulse: [f32; 3],
    magnetic_rotation_prefactor: f32,
    config: F32Config,
    integrator: Integrator,
) {
    for _ in 0..config.steps {
        for index in 0..particles.len() {
            let old_momentum = [
                particles.px[index],
                particles.py[index],
                particles.pz[index],
            ];
            let old_velocity = velocity_f32(old_momentum, config.mass_kg);
            let new_momentum = match integrator {
                Integrator::Boris => boris_momentum_update_f32(
                    old_momentum,
                    electric_half_impulse,
                    magnetic_t,
                    magnetic_rotation_prefactor,
                    config.mass_kg,
                ),
                Integrator::HigueraCary => higuera_cary_momentum_update_f32(
                    old_momentum,
                    electric_half_impulse,
                    magnetic_t,
                    magnetic_rotation_prefactor,
                    config.mass_kg,
                ),
            };
            let new_velocity = velocity_f32(new_momentum, config.mass_kg);
            particles.px[index] = new_momentum[0];
            particles.py[index] = new_momentum[1];
            particles.pz[index] = new_momentum[2];
            particles.x[index] += 0.5_f32 * config.dt_s * (old_velocity[0] + new_velocity[0]);
            particles.y[index] += 0.5_f32 * config.dt_s * (old_velocity[1] + new_velocity[1]);
            particles.z[index] += 0.5_f32 * config.dt_s * (old_velocity[2] + new_velocity[2]);
        }
    }
}

/// Run the Glaser round-lens field with the backward-compatible Boris default.
pub fn run_glaser_cpu(
    particles: ParticleBatch,
    field: GlaserMagneticField,
    config: SimulationConfig,
) -> Result<SimulationOutcome, SimulationError> {
    run_glaser_cpu_with_integrator(particles, field, config, Integrator::Boris)
}

/// Run the spatial Glaser round-lens expansion using predicted-midpoint field
/// sampling and the selected relativistic momentum integrator.
pub fn run_glaser_cpu_with_integrator(
    particles: ParticleBatch,
    field: GlaserMagneticField,
    config: SimulationConfig,
    integrator: Integrator,
) -> Result<SimulationOutcome, SimulationError> {
    run_glaser_cpu_with_precision(particles, field, config, integrator, Precision::Float64)
}

/// Run the CPU Glaser pusher with an explicit precision contract.
pub fn run_glaser_cpu_with_precision(
    mut particles: ParticleBatch,
    field: GlaserMagneticField,
    config: SimulationConfig,
    integrator: Integrator,
    precision: Precision,
) -> Result<SimulationOutcome, SimulationError> {
    particles.validate()?;
    field.validate()?;
    config.validate()?;
    for index in 0..particles.len() {
        ensure_glaser_position_valid(
            field,
            [particles.x[index], particles.y[index], particles.z[index]],
            index,
            "initial",
        )?;
    }
    if precision == Precision::Float32 {
        return run_glaser_cpu_f32(particles, field, config, integrator);
    }
    let diagnostic_inputs = capture_diagnostic_inputs(&particles, config.mass_kg);
    match integrator {
        Integrator::Boris => {
            advance_glaser_cpu::<false>(
                &mut particles,
                field,
                config,
                precision == Precision::MixedFloat32Fields,
            )?;
        }
        Integrator::HigueraCary => {
            advance_glaser_cpu::<true>(
                &mut particles,
                field,
                config,
                precision == Precision::MixedFloat32Fields,
            )?;
        }
    }
    let zero_electric = UniformFields {
        electric_v_per_m: [0.0; 3],
        magnetic_t: [0.0; 3],
    };
    let diagnostics = finish_diagnostics(&particles, diagnostic_inputs, zero_electric, config)?;
    let mut approximations = vec![
        "third-order near-axis field: omits O(r^4) axial and O(r^5) radial terms".to_owned(),
        "hard validity cylinder/global-z interval; extrapolation disabled".to_owned(),
    ];
    if precision == Precision::MixedFloat32Fields {
        approximations.push("analytically sampled Glaser field components rounded float64-to-float32-to-float64 before every momentum update".to_owned());
    }
    Ok(SimulationOutcome {
        particles,
        diagnostics,
        metadata: RunMetadata {
            backend_requested: "cpu".to_owned(),
            backend_used: match precision {
                Precision::Float64 => Backend::CpuF64,
                Precision::MixedFloat32Fields => Backend::CpuMixedFloat32Fields,
                Precision::Float32 => unreachable!("float32 dispatch returned above"),
            },
            precision: precision.as_str(),
            state_precision: precision.state_precision(),
            field_precision: precision.field_precision(),
            diagnostics_precision: "float64",
            precision_contract: precision.precision_contract(),
            integrator,
            physical_model: "relativistic Lorentz force in a prescribed source-free Glaser round-lens magnetic expansion",
            numerical_method: match integrator {
                Integrator::Boris => "predicted-position midpoint Glaser sampling with relativistic Boris momentum rotation and trapezoidal position drift",
                Integrator::HigueraCary => "predicted-position midpoint Glaser sampling with Higuera-Cary relativistic momentum rotation and trapezoidal position drift",
            },
            state_time_centering: "synchronized position and mechanical momentum",
            field_representation: "source-free third-order near-axis Maxwell expansion of a static Glaser axial magnetic field",
            deterministic: true,
            approximations,
            selection_reason: format!(
                "CPU {} spatial Glaser backend explicitly selected",
                precision.as_str()
            ),
        },
    })
}

fn advance_glaser_cpu<const HIGUERA_CARY: bool>(
    particles: &mut ParticleBatch,
    field: GlaserMagneticField,
    config: SimulationConfig,
    quantize_field_to_f32: bool,
) -> Result<(), SimulationError> {
    let magnetic_rotation_prefactor = config.charge_c * config.dt_s / (2.0 * config.mass_kg);
    for step in 0..config.steps {
        for index in 0..particles.len() {
            let old_position = [particles.x[index], particles.y[index], particles.z[index]];
            let old_momentum = [
                particles.px[index],
                particles.py[index],
                particles.pz[index],
            ];
            let old_velocity = velocity(old_momentum, config.mass_kg);
            let predicted_midpoint = [
                old_position[0] + 0.5 * config.dt_s * old_velocity[0],
                old_position[1] + 0.5 * config.dt_s * old_velocity[1],
                old_position[2] + 0.5 * config.dt_s * old_velocity[2],
            ];
            ensure_glaser_position_valid(field, predicted_midpoint, index, "predicted midpoint")?;
            let mut magnetic_t = field.magnetic_t(predicted_midpoint)?;
            if quantize_field_to_f32 {
                magnetic_t = quantize_vector_to_f32("sampled Glaser magnetic field", magnetic_t)?;
            }
            let new_momentum = if HIGUERA_CARY {
                higuera_cary_momentum_update(
                    old_momentum,
                    [0.0; 3],
                    magnetic_t,
                    magnetic_rotation_prefactor,
                    config.mass_kg,
                )
            } else {
                boris_momentum_update(
                    old_momentum,
                    [0.0; 3],
                    magnetic_t,
                    magnetic_rotation_prefactor,
                    config.mass_kg,
                )
            };
            let new_velocity = velocity(new_momentum, config.mass_kg);
            let new_position = [
                old_position[0] + 0.5 * config.dt_s * (old_velocity[0] + new_velocity[0]),
                old_position[1] + 0.5 * config.dt_s * (old_velocity[1] + new_velocity[1]),
                old_position[2] + 0.5 * config.dt_s * (old_velocity[2] + new_velocity[2]),
            ];
            ensure_glaser_position_valid(field, new_position, index, "returned state").map_err(
                |error| {
                    SimulationError::InvalidInput(format!(
                        "particle {index} left the Glaser validity domain after step {step}: {error}"
                    ))
                },
            )?;
            particles.px[index] = new_momentum[0];
            particles.py[index] = new_momentum[1];
            particles.pz[index] = new_momentum[2];
            particles.x[index] = new_position[0];
            particles.y[index] = new_position[1];
            particles.z[index] = new_position[2];
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct F32GlaserField {
    pub(crate) peak_magnetic_t: f32,
    pub(crate) center_m: [f32; 3],
    pub(crate) characteristic_length_m: f32,
}

impl F32GlaserField {
    pub(crate) fn from_f64(field: GlaserMagneticField) -> Result<Self, SimulationError> {
        Ok(Self {
            peak_magnetic_t: checked_f32("Glaser peak_magnetic_t", field.peak_magnetic_t)?,
            center_m: [
                checked_f32("Glaser center_m x", field.center_m[0])?,
                checked_f32("Glaser center_m y", field.center_m[1])?,
                checked_f32("Glaser center_m z", field.center_m[2])?,
            ],
            characteristic_length_m: checked_nonzero_f32(
                "Glaser characteristic_length_m",
                field.characteristic_length_m,
            )?,
        })
    }

    pub(crate) fn magnetic_t(self, position_m: [f32; 3]) -> Result<[f32; 3], SimulationError> {
        let local_x = position_m[0] - self.center_m[0];
        let local_y = position_m[1] - self.center_m[1];
        let normalized_axial = (position_m[2] - self.center_m[2]) / self.characteristic_length_m;
        let denominator = 1.0_f32 + normalized_axial * normalized_axial;
        let denominator_squared = denominator * denominator;
        let denominator_cubed = denominator_squared * denominator;
        let denominator_fourth = denominator_cubed * denominator;
        let length_squared = self.characteristic_length_m * self.characteristic_length_m;
        let length_cubed = length_squared * self.characteristic_length_m;
        let axial = self.peak_magnetic_t / denominator;
        let first_derivative = -2.0_f32 * self.peak_magnetic_t * normalized_axial
            / (self.characteristic_length_m * denominator_squared);
        let second_derivative = self.peak_magnetic_t
            * (-2.0_f32 + 6.0_f32 * normalized_axial * normalized_axial)
            / (length_squared * denominator_cubed);
        let third_derivative = 24.0_f32
            * self.peak_magnetic_t
            * normalized_axial
            * (1.0_f32 - normalized_axial * normalized_axial)
            / (length_cubed * denominator_fourth);
        let radial_squared = local_x * local_x + local_y * local_y;
        let radial_factor =
            -0.5_f32 * first_derivative + 0.0625_f32 * radial_squared * third_derivative;
        let magnetic = [
            local_x * radial_factor,
            local_y * radial_factor,
            axial - 0.25_f32 * radial_squared * second_derivative,
        ];
        if magnetic.iter().any(|value| !value.is_finite()) {
            return Err(SimulationError::NumericalFailure(
                "float32 Glaser field evaluation produced a non-finite component; inspect parameter scales"
                    .to_owned(),
            ));
        }
        Ok(magnetic)
    }
}

fn run_glaser_cpu_f32(
    particles: ParticleBatch,
    field: GlaserMagneticField,
    config: SimulationConfig,
    integrator: Integrator,
) -> Result<SimulationOutcome, SimulationError> {
    let diagnostic_inputs = capture_diagnostic_inputs(&particles, config.mass_kg);
    let mut state = F32ParticleBatch::from_f64(&particles)?;
    let f32_field = F32GlaserField::from_f64(field)?;
    let f32_config = F32Config::from_f64(config)?;
    advance_glaser_cpu_f32(&mut state, f32_field, field, f32_config, integrator)?;
    let particles = state.into_f64();
    let diagnostics = finish_diagnostics(
        &particles,
        diagnostic_inputs,
        UniformFields {
            electric_v_per_m: [0.0; 3],
            magnetic_t: [0.0; 3],
        },
        config,
    )?;
    Ok(SimulationOutcome {
        particles,
        diagnostics,
        metadata: RunMetadata {
            backend_requested: "cpu".to_owned(),
            backend_used: Backend::CpuF32,
            precision: Precision::Float32.as_str(),
            state_precision: Precision::Float32.state_precision(),
            field_precision: Precision::Float32.field_precision(),
            diagnostics_precision: "float64",
            precision_contract: Precision::Float32.precision_contract(),
            integrator,
            physical_model: "relativistic Lorentz force in a prescribed source-free Glaser round-lens magnetic expansion",
            numerical_method: match integrator {
                Integrator::Boris => "predicted-position midpoint Glaser sampling with float32 relativistic Boris momentum rotation and trapezoidal position drift",
                Integrator::HigueraCary => "predicted-position midpoint Glaser sampling with float32 Higuera-Cary relativistic momentum rotation and trapezoidal position drift",
            },
            state_time_centering: "synchronized position and mechanical momentum",
            field_representation: "source-free third-order near-axis Maxwell expansion of a static Glaser axial magnetic field",
            deterministic: true,
            approximations: vec![
                "third-order near-axis field: omits O(r^4) axial and O(r^5) radial terms"
                    .to_owned(),
                "hard float64 validity cylinder/global-z interval; extrapolation disabled"
                    .to_owned(),
                "boundary state, Glaser field parameters, charge, mass, and step size rounded to float32 before physical integration; output state widened to float64"
                    .to_owned(),
            ],
            selection_reason: "CPU float32 spatial Glaser backend explicitly selected".to_owned(),
        },
    })
}

fn advance_glaser_cpu_f32(
    particles: &mut F32ParticleBatch,
    field: F32GlaserField,
    validity_field: GlaserMagneticField,
    config: F32Config,
    integrator: Integrator,
) -> Result<(), SimulationError> {
    let magnetic_rotation_prefactor = config.charge_c * config.dt_s / (2.0_f32 * config.mass_kg);
    for step in 0..config.steps {
        for index in 0..particles.len() {
            let old_position = [particles.x[index], particles.y[index], particles.z[index]];
            let old_momentum = [
                particles.px[index],
                particles.py[index],
                particles.pz[index],
            ];
            let old_velocity = velocity_f32(old_momentum, config.mass_kg);
            let predicted_midpoint = [
                old_position[0] + 0.5_f32 * config.dt_s * old_velocity[0],
                old_position[1] + 0.5_f32 * config.dt_s * old_velocity[1],
                old_position[2] + 0.5_f32 * config.dt_s * old_velocity[2],
            ];
            ensure_glaser_position_valid(
                validity_field,
                predicted_midpoint.map(f64::from),
                index,
                "float32 predicted midpoint",
            )?;
            let magnetic_t = field.magnetic_t(predicted_midpoint)?;
            let new_momentum = match integrator {
                Integrator::Boris => boris_momentum_update_f32(
                    old_momentum,
                    [0.0_f32; 3],
                    magnetic_t,
                    magnetic_rotation_prefactor,
                    config.mass_kg,
                ),
                Integrator::HigueraCary => higuera_cary_momentum_update_f32(
                    old_momentum,
                    [0.0_f32; 3],
                    magnetic_t,
                    magnetic_rotation_prefactor,
                    config.mass_kg,
                ),
            };
            let new_velocity = velocity_f32(new_momentum, config.mass_kg);
            let new_position = [
                old_position[0] + 0.5_f32 * config.dt_s * (old_velocity[0] + new_velocity[0]),
                old_position[1] + 0.5_f32 * config.dt_s * (old_velocity[1] + new_velocity[1]),
                old_position[2] + 0.5_f32 * config.dt_s * (old_velocity[2] + new_velocity[2]),
            ];
            ensure_glaser_position_valid(
                validity_field,
                new_position.map(f64::from),
                index,
                "float32 returned state",
            )
            .map_err(|error| {
                SimulationError::InvalidInput(format!(
                    "particle {index} left the Glaser validity domain after step {step}: {error}"
                ))
            })?;
            particles.px[index] = new_momentum[0];
            particles.py[index] = new_momentum[1];
            particles.pz[index] = new_momentum[2];
            particles.x[index] = new_position[0];
            particles.y[index] = new_position[1];
            particles.z[index] = new_position[2];
        }
    }
    Ok(())
}

fn ensure_glaser_position_valid(
    field: GlaserMagneticField,
    position_m: [f64; 3],
    particle_index: usize,
    sample: &str,
) -> Result<(), SimulationError> {
    if field.contains(position_m) {
        Ok(())
    } else {
        Err(SimulationError::InvalidInput(format!(
            "particle {particle_index} {sample} position [{:.17e}, {:.17e}, {:.17e}] m is outside the Glaser validity radius/global-z interval",
            position_m[0], position_m[1], position_m[2]
        )))
    }
}

#[inline(always)]
pub(crate) fn boris_momentum_update(
    momentum: [f64; 3],
    electric_half_impulse: [f64; 3],
    magnetic_t: [f64; 3],
    magnetic_rotation_prefactor: f64,
    mass_kg: f64,
) -> [f64; 3] {
    let p_minus = [
        momentum[0] + electric_half_impulse[0],
        momentum[1] + electric_half_impulse[1],
        momentum[2] + electric_half_impulse[2],
    ];
    let gamma_minus = gamma_from_momentum(p_minus, mass_kg);
    let t = [
        magnetic_rotation_prefactor * magnetic_t[0] / gamma_minus,
        magnetic_rotation_prefactor * magnetic_t[1] / gamma_minus,
        magnetic_rotation_prefactor * magnetic_t[2] / gamma_minus,
    ];
    let t_squared = dot(t, t);
    let s = [
        2.0 * t[0] / (1.0 + t_squared),
        2.0 * t[1] / (1.0 + t_squared),
        2.0 * t[2] / (1.0 + t_squared),
    ];
    let p_prime_cross = cross(p_minus, t);
    let p_prime = [
        p_minus[0] + p_prime_cross[0],
        p_minus[1] + p_prime_cross[1],
        p_minus[2] + p_prime_cross[2],
    ];
    let p_plus_cross = cross(p_prime, s);
    [
        p_minus[0] + p_plus_cross[0] + electric_half_impulse[0],
        p_minus[1] + p_plus_cross[1] + electric_half_impulse[1],
        p_minus[2] + p_plus_cross[2] + electric_half_impulse[2],
    ]
}

/// Higuera-Cary Eq. (20), expressed for mechanical momentum `p = m u`.
///
/// With `beta = q B dt / (2m)` and `p_minus = p + q E dt / 2`, the magnetic
/// rotation uses
///
/// `gamma_HC^2 = (a + sqrt(a^2 + 4b))/2`,
/// `a = gamma_minus^2 - |beta|^2`, and
/// `b = |beta|^2 + (beta dot p_minus / (m c))^2`.
///
/// The negative-`a` branch below evaluates the algebraically equivalent
/// positive root `2b/(sqrt(a^2+4b)-a)` to avoid cancellation in strong fields.
#[inline(always)]
pub(crate) fn higuera_cary_momentum_update(
    momentum: [f64; 3],
    electric_half_impulse: [f64; 3],
    magnetic_t: [f64; 3],
    magnetic_rotation_prefactor: f64,
    mass_kg: f64,
) -> [f64; 3] {
    let p_minus = [
        momentum[0] + electric_half_impulse[0],
        momentum[1] + electric_half_impulse[1],
        momentum[2] + electric_half_impulse[2],
    ];
    let beta = [
        magnetic_rotation_prefactor * magnetic_t[0],
        magnetic_rotation_prefactor * magnetic_t[1],
        magnetic_rotation_prefactor * magnetic_t[2],
    ];
    let beta_squared = dot(beta, beta);
    let gamma_minus = gamma_from_momentum(p_minus, mass_kg);
    let mass_times_c = mass_kg * SPEED_OF_LIGHT_M_PER_S;
    let normalized_p_minus = [
        p_minus[0] / mass_times_c,
        p_minus[1] / mass_times_c,
        p_minus[2] / mass_times_c,
    ];
    let beta_dot_u_over_c = dot(beta, normalized_p_minus);
    let a = gamma_minus * gamma_minus - beta_squared;
    let b = beta_squared + beta_dot_u_over_c * beta_dot_u_over_c;
    let discriminant_sqrt = a.hypot(2.0 * b.sqrt());
    let gamma_squared = if a >= 0.0 {
        0.5 * (a + discriminant_sqrt)
    } else {
        2.0 * b / (discriminant_sqrt - a)
    };
    let gamma_higuera_cary = gamma_squared.sqrt();
    let t = [
        beta[0] / gamma_higuera_cary,
        beta[1] / gamma_higuera_cary,
        beta[2] / gamma_higuera_cary,
    ];
    let t_squared = dot(t, t);
    let s = [
        2.0 * t[0] / (1.0 + t_squared),
        2.0 * t[1] / (1.0 + t_squared),
        2.0 * t[2] / (1.0 + t_squared),
    ];
    let p_prime_cross = cross(p_minus, t);
    let p_prime = [
        p_minus[0] + p_prime_cross[0],
        p_minus[1] + p_prime_cross[1],
        p_minus[2] + p_prime_cross[2],
    ];
    let p_plus_cross = cross(p_prime, s);
    [
        p_minus[0] + p_plus_cross[0] + electric_half_impulse[0],
        p_minus[1] + p_plus_cross[1] + electric_half_impulse[1],
        p_minus[2] + p_plus_cross[2] + electric_half_impulse[2],
    ]
}

#[inline(always)]
pub(crate) fn boris_momentum_update_f32(
    momentum: [f32; 3],
    electric_half_impulse: [f32; 3],
    magnetic_t: [f32; 3],
    magnetic_rotation_prefactor: f32,
    mass_kg: f32,
) -> [f32; 3] {
    let p_minus = [
        momentum[0] + electric_half_impulse[0],
        momentum[1] + electric_half_impulse[1],
        momentum[2] + electric_half_impulse[2],
    ];
    let gamma_minus = gamma_from_momentum_f32(p_minus, mass_kg);
    let t = [
        magnetic_rotation_prefactor * magnetic_t[0] / gamma_minus,
        magnetic_rotation_prefactor * magnetic_t[1] / gamma_minus,
        magnetic_rotation_prefactor * magnetic_t[2] / gamma_minus,
    ];
    let t_squared = dot_f32(t, t);
    let s = [
        2.0_f32 * t[0] / (1.0_f32 + t_squared),
        2.0_f32 * t[1] / (1.0_f32 + t_squared),
        2.0_f32 * t[2] / (1.0_f32 + t_squared),
    ];
    let p_prime_cross = cross_f32(p_minus, t);
    let p_prime = [
        p_minus[0] + p_prime_cross[0],
        p_minus[1] + p_prime_cross[1],
        p_minus[2] + p_prime_cross[2],
    ];
    let p_plus_cross = cross_f32(p_prime, s);
    [
        p_minus[0] + p_plus_cross[0] + electric_half_impulse[0],
        p_minus[1] + p_plus_cross[1] + electric_half_impulse[1],
        p_minus[2] + p_plus_cross[2] + electric_half_impulse[2],
    ]
}

#[inline(always)]
pub(crate) fn higuera_cary_momentum_update_f32(
    momentum: [f32; 3],
    electric_half_impulse: [f32; 3],
    magnetic_t: [f32; 3],
    magnetic_rotation_prefactor: f32,
    mass_kg: f32,
) -> [f32; 3] {
    let p_minus = [
        momentum[0] + electric_half_impulse[0],
        momentum[1] + electric_half_impulse[1],
        momentum[2] + electric_half_impulse[2],
    ];
    let beta = [
        magnetic_rotation_prefactor * magnetic_t[0],
        magnetic_rotation_prefactor * magnetic_t[1],
        magnetic_rotation_prefactor * magnetic_t[2],
    ];
    let beta_squared = dot_f32(beta, beta);
    let gamma_minus = gamma_from_momentum_f32(p_minus, mass_kg);
    let mass_times_c = mass_kg * SPEED_OF_LIGHT_M_PER_S as f32;
    let normalized_p_minus = [
        p_minus[0] / mass_times_c,
        p_minus[1] / mass_times_c,
        p_minus[2] / mass_times_c,
    ];
    let beta_dot_u_over_c = dot_f32(beta, normalized_p_minus);
    let a = gamma_minus * gamma_minus - beta_squared;
    let b = beta_squared + beta_dot_u_over_c * beta_dot_u_over_c;
    let discriminant_sqrt = a.hypot(2.0_f32 * b.sqrt());
    let gamma_squared = if a >= 0.0_f32 {
        0.5_f32 * (a + discriminant_sqrt)
    } else {
        2.0_f32 * b / (discriminant_sqrt - a)
    };
    let gamma_higuera_cary = gamma_squared.sqrt();
    let t = [
        beta[0] / gamma_higuera_cary,
        beta[1] / gamma_higuera_cary,
        beta[2] / gamma_higuera_cary,
    ];
    let t_squared = dot_f32(t, t);
    let s = [
        2.0_f32 * t[0] / (1.0_f32 + t_squared),
        2.0_f32 * t[1] / (1.0_f32 + t_squared),
        2.0_f32 * t[2] / (1.0_f32 + t_squared),
    ];
    let p_prime_cross = cross_f32(p_minus, t);
    let p_prime = [
        p_minus[0] + p_prime_cross[0],
        p_minus[1] + p_prime_cross[1],
        p_minus[2] + p_prime_cross[2],
    ];
    let p_plus_cross = cross_f32(p_prime, s);
    [
        p_minus[0] + p_plus_cross[0] + electric_half_impulse[0],
        p_minus[1] + p_plus_cross[1] + electric_half_impulse[1],
        p_minus[2] + p_plus_cross[2] + electric_half_impulse[2],
    ]
}

#[inline(always)]
fn gamma_from_momentum_f32(momentum: [f32; 3], mass_kg: f32) -> f32 {
    let mass_times_c = mass_kg * SPEED_OF_LIGHT_M_PER_S as f32;
    let scaled_norm = (momentum[0] / mass_times_c)
        .hypot(momentum[1] / mass_times_c)
        .hypot(momentum[2] / mass_times_c);
    1.0_f32.hypot(scaled_norm)
}

#[inline(always)]
pub(crate) fn velocity_f32(momentum: [f32; 3], mass_kg: f32) -> [f32; 3] {
    let inverse_relativistic_mass =
        1.0_f32 / (gamma_from_momentum_f32(momentum, mass_kg) * mass_kg);
    [
        momentum[0] * inverse_relativistic_mass,
        momentum[1] * inverse_relativistic_mass,
        momentum[2] * inverse_relativistic_mass,
    ]
}

#[inline(always)]
fn gamma_from_momentum(momentum: [f64; 3], mass_kg: f64) -> f64 {
    let mass_times_c = mass_kg * SPEED_OF_LIGHT_M_PER_S;
    let scaled_norm = (momentum[0] / mass_times_c)
        .hypot(momentum[1] / mass_times_c)
        .hypot(momentum[2] / mass_times_c);
    1.0_f64.hypot(scaled_norm)
}

#[inline(always)]
pub(crate) fn velocity(momentum: [f64; 3], mass_kg: f64) -> [f64; 3] {
    let inverse_relativistic_mass = 1.0 / (gamma_from_momentum(momentum, mass_kg) * mass_kg);
    [
        momentum[0] * inverse_relativistic_mass,
        momentum[1] * inverse_relativistic_mass,
        momentum[2] * inverse_relativistic_mass,
    ]
}

pub(crate) fn kinetic_energies(particles: &ParticleBatch, mass_kg: f64) -> Vec<f64> {
    (0..particles.len())
        .map(|index| {
            let momentum = [
                particles.px[index],
                particles.py[index],
                particles.pz[index],
            ];
            let mass_times_c = mass_kg * SPEED_OF_LIGHT_M_PER_S;
            let scaled_norm = (momentum[0] / mass_times_c)
                .hypot(momentum[1] / mass_times_c)
                .hypot(momentum[2] / mass_times_c);
            let gamma = 1.0_f64.hypot(scaled_norm);
            // Algebraically equivalent to (gamma - 1) m c^2, but stable for
            // non-relativistic momenta where gamma rounds close to one.
            (scaled_norm * scaled_norm / (gamma + 1.0))
                * mass_kg
                * SPEED_OF_LIGHT_M_PER_S
                * SPEED_OF_LIGHT_M_PER_S
        })
        .collect()
}

fn summarize(values: &[f64]) -> EnergySummary {
    let mut minimum = f64::INFINITY;
    let mut maximum = f64::NEG_INFINITY;
    let mut sum = 0.0;
    for value in values {
        minimum = minimum.min(*value);
        maximum = maximum.max(*value);
        sum += value;
    }
    EnergySummary {
        minimum_j: minimum,
        maximum_j: maximum,
        mean_j: sum / values.len() as f64,
    }
}

#[inline(always)]
fn dot(left: [f64; 3], right: [f64; 3]) -> f64 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}

#[inline(always)]
fn cross(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

#[inline(always)]
fn dot_f32(left: [f32; 3], right: [f32; 3]) -> f32 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}

#[inline(always)]
fn cross_f32(left: [f32; 3], right: [f32; 3]) -> [f32; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}
