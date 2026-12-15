//! Direct electrostatic Coulomb N-body validator.
//!
//! This is an isolated small-N collective reference, not a production beam
//! self-field model. It uses instantaneous lab-frame electrostatics with
//! relativistic particle kinematics and a second-order kick-drift-kick split.

use crate::core::{ParticleBatch, SimulationError, SPEED_OF_LIGHT_M_PER_S};

/// Coulomb constant in vacuum in N m^2 C^-2 (CODATA 2018 convention).
pub const COULOMB_CONSTANT_N_M2_PER_C2: f64 = 8.987_551_792_3e9;
/// Legacy packed CUDA-failure-key cohort ceiling.
///
/// CPU execution does not impose this ceiling. It remains exported so legacy
/// CUDA ABI validation and downstream compatibility checks can name the exact
/// representational boundary while the additive full-width CUDA ABI is used by
/// hardware-limited execution.
pub const DIRECT_COULOMB_MAX_PARTICLES_V1: usize = 4096;
/// Stable low-level contract identifier.
pub const DIRECT_COULOMB_NBODY_V1: &str = "direct_coulomb_nbody.v1";
/// Additive sampled-state diagnostic contract. Its physical model, controls,
/// and final-state integration semantics are inherited unchanged from v1.
pub const DIRECT_COULOMB_NBODY_V2: &str = "direct_coulomb_nbody.v2";

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DirectCoulombSofteningV1 {
    /// Exact point-charge denominator. Coincident pairs fail loudly.
    None,
    /// Explicit Plummer softening: (r^2 + epsilon^2)^(-3/2).
    Plummer { length_m: f64 },
}

impl DirectCoulombSofteningV1 {
    pub fn length_m(self) -> f64 {
        match self {
            Self::None => 0.0,
            Self::Plummer { length_m } => length_m,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Plummer { .. } => "plummer",
        }
    }

    fn validate(self) -> Result<(), SimulationError> {
        if let Self::Plummer { length_m } = self {
            if !length_m.is_finite() || length_m <= 0.0 {
                return Err(SimulationError::InvalidInput(
                    "direct Coulomb Plummer softening length_m must be finite and positive"
                        .to_owned(),
                ));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirectCoulombPrecisionV1 {
    Float64,
    Float32,
}

impl DirectCoulombPrecisionV1 {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Float64 => "float64",
            Self::Float32 => "float32",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DirectCoulombConfigV1 {
    pub charge_c: f64,
    pub mass_kg: f64,
    pub dt_s: f64,
    pub steps: u64,
    pub softening: DirectCoulombSofteningV1,
}

impl DirectCoulombConfigV1 {
    pub fn validate(self, particle_count: usize) -> Result<(), SimulationError> {
        if particle_count == 0 {
            return Err(SimulationError::InvalidInput(
                "direct Coulomb v1 requires at least one particle".to_owned(),
            ));
        }
        if !self.charge_c.is_finite() || self.charge_c == 0.0 {
            return Err(SimulationError::InvalidInput(
                "direct Coulomb charge_c must be finite and non-zero".to_owned(),
            ));
        }
        if !self.mass_kg.is_finite() || self.mass_kg <= 0.0 {
            return Err(SimulationError::InvalidInput(
                "direct Coulomb mass_kg must be finite and positive".to_owned(),
            ));
        }
        if !self.dt_s.is_finite() || self.dt_s <= 0.0 {
            return Err(SimulationError::InvalidInput(
                "direct Coulomb dt_s must be finite and positive".to_owned(),
            ));
        }
        if self.steps == 0 {
            return Err(SimulationError::InvalidInput(
                "direct Coulomb steps must be positive".to_owned(),
            ));
        }
        validate_direct_coulomb_work_counts(particle_count, self.steps)?;
        let simulated_time = self.dt_s * self.steps as f64;
        if !simulated_time.is_finite() {
            return Err(SimulationError::InvalidInput(
                "direct Coulomb dt_s * steps must be finite".to_owned(),
            ));
        }
        let mass_times_c = self.mass_kg * SPEED_OF_LIGHT_M_PER_S;
        if !mass_times_c.is_finite() || mass_times_c == 0.0 {
            return Err(SimulationError::InvalidInput(
                "direct Coulomb mass_kg * c must be representable".to_owned(),
            ));
        }
        self.softening.validate()
    }
}

fn validate_direct_coulomb_work_counts(
    particle_count: usize,
    steps: u64,
) -> Result<(), SimulationError> {
    let force_evaluation_count = steps.checked_add(1).ok_or_else(|| {
        SimulationError::InvalidInput(
            "direct Coulomb steps + 1 exceed the u64 diagnostic-counter representation".to_owned(),
        )
    })?;
    let count = particle_count as u128;
    count
        .checked_mul(count.saturating_sub(1))
        .and_then(|pairs| pairs.checked_mul(force_evaluation_count as u128))
        .ok_or_else(|| {
            SimulationError::InvalidInput(
                "direct Coulomb directed pair evaluation count exceeds the u128 result representation"
                    .to_owned(),
            )
        })?;
    Ok(())
}

#[cfg(feature = "cuda")]
#[allow(dead_code)] // Names the retained packed raw ABI, not normal execution.
pub(crate) fn validate_direct_coulomb_legacy_cuda_limits(
    particle_count: usize,
    steps: u64,
) -> Result<(), SimulationError> {
    if particle_count > DIRECT_COULOMB_MAX_PARTICLES_V1 || steps >= (1_u64 << 38) {
        return Err(SimulationError::InvalidInput(format!(
            "legacy direct Coulomb CUDA failure telemetry requires at most {DIRECT_COULOMB_MAX_PARTICLES_V1} particles and fewer than 2^38 steps"
        )));
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq)]
pub struct DirectCoulombDiagnosticsV1 {
    pub particle_count: usize,
    pub steps: u64,
    pub simulated_time_s: f64,
    pub initial_kinetic_energy_j: f64,
    pub final_kinetic_energy_j: f64,
    pub initial_pair_potential_energy_j: f64,
    pub final_pair_potential_energy_j: f64,
    pub initial_total_hamiltonian_j: f64,
    pub final_total_hamiltonian_j: f64,
    pub absolute_total_energy_drift_j: f64,
    pub relative_total_energy_drift: f64,
    pub initial_total_momentum_kg_m_per_s: [f64; 3],
    pub final_total_momentum_kg_m_per_s: [f64; 3],
    pub absolute_total_momentum_drift_kg_m_per_s: f64,
    pub initial_total_angular_momentum_kg_m2_per_s: [f64; 3],
    pub final_total_angular_momentum_kg_m2_per_s: [f64; 3],
    pub absolute_total_angular_momentum_drift_kg_m2_per_s: f64,
    pub initial_minimum_pair_separation_m: Option<f64>,
    pub final_minimum_pair_separation_m: Option<f64>,
    pub force_evaluation_count: u64,
    pub directed_pair_evaluation_count: u128,
    pub all_outputs_finite: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DirectCoulombMetadataV1 {
    pub contract_version: &'static str,
    pub backend: &'static str,
    pub precision: &'static str,
    pub state_precision: &'static str,
    pub diagnostics_precision: &'static str,
    pub physical_model: &'static str,
    pub numerical_method: &'static str,
    /// Caller-supplied common particle charge.
    pub requested_charge_c: f64,
    /// Caller-supplied common particle rest mass.
    pub requested_mass_kg: f64,
    /// Caller-supplied coordinate-time step.
    pub requested_dt_s: f64,
    pub softening: &'static str,
    pub softening_length_m: f64,
    /// Charge encoded in the selected execution precision.
    pub executed_charge_c: f64,
    /// Rest mass encoded in the selected execution precision.
    pub executed_mass_kg: f64,
    /// Time step encoded in the selected execution precision.
    pub executed_dt_s: f64,
    /// Softening length encoded in the selected execution precision.
    pub executed_softening_length_m: f64,
    pub deterministic: bool,
    pub state_upload_count: u64,
    pub state_download_count: u64,
    pub per_step_host_transfer_count: u64,
    pub kernel_launch_count: u64,
    pub resident_state_bytes: u64,
    pub resident_force_bytes: u64,
    pub device_index: Option<usize>,
    pub device_name: Option<String>,
    pub limitations: Vec<&'static str>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DirectCoulombOutcomeV1 {
    pub particles: ParticleBatch,
    pub diagnostics: DirectCoulombDiagnosticsV1,
    pub metadata: DirectCoulombMetadataV1,
}

/// V2 diagnostics retain the complete v1 endpoint evidence and add one
/// explicitly sampled, bounded-memory history statistic.
#[derive(Debug, Clone, PartialEq)]
pub struct DirectCoulombDiagnosticsV2 {
    pub endpoint: DirectCoulombDiagnosticsV1,
    /// Minimum pair separation over the initial state and every post-drift
    /// force-evaluation state. This is not a continuous drift-chord minimum.
    pub minimum_pair_separation_over_force_evaluation_states_m: Option<f64>,
    /// Number of complete particle states included in the minimum (`steps + 1`).
    pub pair_separation_state_sample_count: u64,
}

/// V2 execution metadata. V1 fields remain flat and unchanged while the two
/// new fields account for the bounded resident history accumulator.
#[derive(Debug, Clone, PartialEq)]
pub struct DirectCoulombMetadataV2 {
    pub contract_version: &'static str,
    pub backend: &'static str,
    pub precision: &'static str,
    pub state_precision: &'static str,
    pub diagnostics_precision: &'static str,
    pub physical_model: &'static str,
    pub numerical_method: &'static str,
    pub requested_charge_c: f64,
    pub requested_mass_kg: f64,
    pub requested_dt_s: f64,
    pub softening: &'static str,
    pub softening_length_m: f64,
    pub executed_charge_c: f64,
    pub executed_mass_kg: f64,
    pub executed_dt_s: f64,
    pub executed_softening_length_m: f64,
    pub deterministic: bool,
    pub state_upload_count: u64,
    pub state_download_count: u64,
    pub per_step_host_transfer_count: u64,
    pub kernel_launch_count: u64,
    pub resident_state_bytes: u64,
    pub resident_force_bytes: u64,
    pub diagnostic_download_count: u64,
    pub resident_diagnostic_bytes: u64,
    pub device_index: Option<usize>,
    pub device_name: Option<String>,
    pub limitations: Vec<&'static str>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DirectCoulombOutcomeV2 {
    pub particles: ParticleBatch,
    pub diagnostics: DirectCoulombDiagnosticsV2,
    pub metadata: DirectCoulombMetadataV2,
}

#[derive(Debug, Clone)]
pub(crate) struct DirectCoulombDiagnosticInputsV1 {
    kinetic_j: f64,
    potential_j: f64,
    momentum: [f64; 3],
    angular_momentum: [f64; 3],
    minimum_pair_separation_m: Option<f64>,
}

fn checked_state(particles: &ParticleBatch, context: &str) -> Result<(), SimulationError> {
    particles.validate()?;
    for index in 0..particles.len() {
        for (name, value) in [
            ("x", particles.x[index]),
            ("y", particles.y[index]),
            ("z", particles.z[index]),
            ("px", particles.px[index]),
            ("py", particles.py[index]),
            ("pz", particles.pz[index]),
        ] {
            if !value.is_finite() {
                return Err(SimulationError::NumericalFailure(format!(
                    "direct Coulomb {context} state `{name}` is non-finite for particle {index}"
                )));
            }
        }
    }
    Ok(())
}

fn gamma_from_components(px: f64, py: f64, pz: f64, mass_kg: f64) -> f64 {
    let scale = mass_kg * SPEED_OF_LIGHT_M_PER_S;
    hypot3(1.0, px / scale, (py / scale).hypot(pz / scale))
}

fn hypot3(x: f64, y: f64, z: f64) -> f64 {
    x.hypot(y).hypot(z)
}

fn kinetic_energy_j(particles: &ParticleBatch, mass_kg: f64) -> Result<f64, SimulationError> {
    let rest_energy = mass_kg * SPEED_OF_LIGHT_M_PER_S * SPEED_OF_LIGHT_M_PER_S;
    let momentum_scale = mass_kg * SPEED_OF_LIGHT_M_PER_S;
    let mut total = 0.0;
    for index in 0..particles.len() {
        let scaled_norm = hypot3(
            particles.px[index] / momentum_scale,
            particles.py[index] / momentum_scale,
            particles.pz[index] / momentum_scale,
        );
        let gamma = 1.0_f64.hypot(scaled_norm);
        // Algebraically (gamma-1)mc^2, but stable when gamma is close to one.
        let energy = rest_energy * scaled_norm * scaled_norm / (gamma + 1.0);
        total += energy;
        if !total.is_finite() {
            return Err(SimulationError::NumericalFailure(format!(
                "direct Coulomb kinetic energy became non-finite at particle {index}"
            )));
        }
    }
    Ok(total)
}

fn total_momentum(particles: &ParticleBatch) -> Result<[f64; 3], SimulationError> {
    let momentum: [f64; 3] = [
        particles.px.iter().sum(),
        particles.py.iter().sum(),
        particles.pz.iter().sum(),
    ];
    if !momentum.iter().all(|value| value.is_finite()) {
        return Err(SimulationError::NumericalFailure(
            "direct Coulomb total momentum is non-finite".to_owned(),
        ));
    }
    Ok(momentum)
}

fn total_angular_momentum(particles: &ParticleBatch) -> Result<[f64; 3], SimulationError> {
    let mut angular_momentum = [0.0_f64; 3];
    for index in 0..particles.len() {
        let contribution = [
            particles.y[index] * particles.pz[index] - particles.z[index] * particles.py[index],
            particles.z[index] * particles.px[index] - particles.x[index] * particles.pz[index],
            particles.x[index] * particles.py[index] - particles.y[index] * particles.px[index],
        ];
        for axis in 0..3 {
            angular_momentum[axis] += contribution[axis];
        }
        if !angular_momentum.iter().all(|value| value.is_finite()) {
            return Err(SimulationError::NumericalFailure(format!(
                "direct Coulomb total angular momentum became non-finite at particle {index}"
            )));
        }
    }
    Ok(angular_momentum)
}

fn potential_and_minimum_separation(
    particles: &ParticleBatch,
    config: DirectCoulombConfigV1,
) -> Result<(f64, Option<f64>), SimulationError> {
    if particles.len() < 2 {
        return Ok((0.0, None));
    }
    let epsilon = config.softening.length_m();
    let prefactor = COULOMB_CONSTANT_N_M2_PER_C2 * config.charge_c * config.charge_c;
    let mut potential = 0.0;
    let mut minimum_separation = f64::INFINITY;
    for i in 0..particles.len() - 1 {
        for j in i + 1..particles.len() {
            let dx = particles.x[i] - particles.x[j];
            let dy = particles.y[i] - particles.y[j];
            let dz = particles.z[i] - particles.z[j];
            let radius = hypot3(dx, dy, dz);
            if !radius.is_finite() {
                return Err(SimulationError::NumericalFailure(format!(
                    "direct Coulomb pair separation became non-finite for pair ({i}, {j})"
                )));
            }
            if radius == 0.0 && epsilon == 0.0 {
                return Err(SimulationError::NumericalFailure(format!(
                    "direct Coulomb unsoftened coincident pair ({i}, {j})"
                )));
            }
            minimum_separation = minimum_separation.min(radius);
            // Both norms use internally scaled hypot operations. This avoids
            // overflowing or underflowing an intermediate squared separation
            // when the separation and final interaction remain representable.
            let softened_radius = radius.hypot(epsilon);
            if !softened_radius.is_finite() || softened_radius <= 0.0 {
                return Err(SimulationError::NumericalFailure(format!(
                    "direct Coulomb softened pair radius is invalid for pair ({i}, {j})"
                )));
            }
            potential += prefactor / softened_radius;
            if !potential.is_finite() {
                return Err(SimulationError::NumericalFailure(format!(
                    "direct Coulomb pair potential became non-finite at pair ({i}, {j})"
                )));
            }
        }
    }
    Ok((potential, Some(minimum_separation)))
}

pub(crate) fn capture_direct_coulomb_diagnostics_v1(
    particles: &ParticleBatch,
    config: DirectCoulombConfigV1,
) -> Result<DirectCoulombDiagnosticInputsV1, SimulationError> {
    checked_state(particles, "initial")?;
    config.validate(particles.len())?;
    let kinetic_j = kinetic_energy_j(particles, config.mass_kg)?;
    let (potential_j, minimum_pair_separation_m) =
        potential_and_minimum_separation(particles, config)?;
    let total_hamiltonian_j = kinetic_j + potential_j;
    if !total_hamiltonian_j.is_finite() {
        return Err(SimulationError::NumericalFailure(
            "direct Coulomb initial total Hamiltonian is non-finite".to_owned(),
        ));
    }
    Ok(DirectCoulombDiagnosticInputsV1 {
        kinetic_j,
        potential_j,
        momentum: total_momentum(particles)?,
        angular_momentum: total_angular_momentum(particles)?,
        minimum_pair_separation_m,
    })
}

pub(crate) fn finish_direct_coulomb_diagnostics_v1(
    particles: &ParticleBatch,
    config: DirectCoulombConfigV1,
    initial: DirectCoulombDiagnosticInputsV1,
) -> Result<DirectCoulombDiagnosticsV1, SimulationError> {
    checked_state(particles, "final")?;
    let final_kinetic = kinetic_energy_j(particles, config.mass_kg)?;
    let (final_potential, final_minimum) = potential_and_minimum_separation(particles, config)?;
    let initial_total = initial.kinetic_j + initial.potential_j;
    let final_total = final_kinetic + final_potential;
    let absolute_energy_drift = (final_total - initial_total).abs();
    let energy_scale = initial.kinetic_j.abs() + initial.potential_j.abs();
    let relative_energy_drift = if energy_scale == 0.0 {
        0.0
    } else {
        absolute_energy_drift / energy_scale
    };
    let final_momentum = total_momentum(particles)?;
    let momentum_drift = hypot3(
        final_momentum[0] - initial.momentum[0],
        final_momentum[1] - initial.momentum[1],
        final_momentum[2] - initial.momentum[2],
    );
    let final_angular_momentum = total_angular_momentum(particles)?;
    let angular_momentum_drift = hypot3(
        final_angular_momentum[0] - initial.angular_momentum[0],
        final_angular_momentum[1] - initial.angular_momentum[1],
        final_angular_momentum[2] - initial.angular_momentum[2],
    );
    for (name, value) in [
        ("initial total Hamiltonian", initial_total),
        ("final total Hamiltonian", final_total),
        ("absolute total-energy drift", absolute_energy_drift),
        ("total-energy scale", energy_scale),
        ("relative total-energy drift", relative_energy_drift),
        ("absolute total-momentum drift", momentum_drift),
        (
            "absolute total-angular-momentum drift",
            angular_momentum_drift,
        ),
    ] {
        if !value.is_finite() {
            return Err(SimulationError::NumericalFailure(format!(
                "direct Coulomb diagnostic `{name}` is non-finite"
            )));
        }
    }
    let force_evaluation_count = config.steps.checked_add(1).ok_or_else(|| {
        SimulationError::InvalidInput("direct Coulomb force evaluation count overflow".to_owned())
    })?;
    let n = particles.len() as u128;
    let directed_pair_evaluation_count = n
        .checked_mul(n.saturating_sub(1))
        .and_then(|pairs| pairs.checked_mul(force_evaluation_count as u128))
        .ok_or_else(|| {
            SimulationError::InvalidInput(
                "direct Coulomb directed pair evaluation count overflow".to_owned(),
            )
        })?;
    Ok(DirectCoulombDiagnosticsV1 {
        particle_count: particles.len(),
        steps: config.steps,
        simulated_time_s: config.dt_s * config.steps as f64,
        initial_kinetic_energy_j: initial.kinetic_j,
        final_kinetic_energy_j: final_kinetic,
        initial_pair_potential_energy_j: initial.potential_j,
        final_pair_potential_energy_j: final_potential,
        initial_total_hamiltonian_j: initial_total,
        final_total_hamiltonian_j: final_total,
        absolute_total_energy_drift_j: absolute_energy_drift,
        relative_total_energy_drift: relative_energy_drift,
        initial_total_momentum_kg_m_per_s: initial.momentum,
        final_total_momentum_kg_m_per_s: final_momentum,
        absolute_total_momentum_drift_kg_m_per_s: momentum_drift,
        initial_total_angular_momentum_kg_m2_per_s: initial.angular_momentum,
        final_total_angular_momentum_kg_m2_per_s: final_angular_momentum,
        absolute_total_angular_momentum_drift_kg_m2_per_s: angular_momentum_drift,
        initial_minimum_pair_separation_m: initial.minimum_pair_separation_m,
        final_minimum_pair_separation_m: final_minimum,
        force_evaluation_count,
        directed_pair_evaluation_count,
        all_outputs_finite: true,
    })
}

pub(crate) fn evaluate_forces_f64(
    particles: &ParticleBatch,
    config: DirectCoulombConfigV1,
    force: &mut [[f64; 3]],
    evaluation_index: u64,
) -> Result<Option<f64>, SimulationError> {
    force.fill([0.0; 3]);
    let epsilon = config.softening.length_m();
    let prefactor = COULOMB_CONSTANT_N_M2_PER_C2 * config.charge_c * config.charge_c;
    let mut minimum_separation = if particles.len() < 2 {
        None
    } else {
        Some(f64::INFINITY)
    };
    // Visit each unordered pair once and apply equal/opposite increments. This
    // makes action-reaction exact in the arithmetic used for each pair.
    for i in 0..particles.len().saturating_sub(1) {
        for j in i + 1..particles.len() {
            let dx = particles.x[i] - particles.x[j];
            let dy = particles.y[i] - particles.y[j];
            let dz = particles.z[i] - particles.z[j];
            let radius = hypot3(dx, dy, dz);
            if radius == 0.0 && epsilon == 0.0 {
                return Err(SimulationError::NumericalFailure(format!(
                    "direct Coulomb unsoftened coincident pair ({i}, {j}) at force evaluation {evaluation_index}"
                )));
            }
            if let Some(current) = minimum_separation.as_mut() {
                *current = current.min(radius);
            }
            let softened_radius = radius.hypot(epsilon);
            if !softened_radius.is_finite() || softened_radius <= 0.0 {
                return Err(SimulationError::NumericalFailure(format!(
                    "direct Coulomb softened pair radius is invalid for pair ({i}, {j}) at force evaluation {evaluation_index}"
                )));
            }
            // Form q^2 k / s^2 before multiplying the bounded direction
            // component r/s. Computing s^-3 first can underflow to zero while
            // the physical force component is still representable.
            let radial_scale = (prefactor / softened_radius) / softened_radius;
            let pair = [
                radial_scale * (dx / softened_radius),
                radial_scale * (dy / softened_radius),
                radial_scale * (dz / softened_radius),
            ];
            if !pair.iter().all(|value| value.is_finite()) {
                return Err(SimulationError::NumericalFailure(format!(
                    "direct Coulomb force became non-finite for pair ({i}, {j}) at force evaluation {evaluation_index}"
                )));
            }
            for (axis, component) in pair.into_iter().enumerate() {
                force[i][axis] += component;
                force[j][axis] -= component;
            }
        }
    }
    for (index, value) in force.iter().enumerate() {
        if !value.iter().all(|component| component.is_finite()) {
            return Err(SimulationError::NumericalFailure(format!(
                "direct Coulomb accumulated force became non-finite for particle {index} at force evaluation {evaluation_index}"
            )));
        }
    }
    match minimum_separation {
        Some(value) if !value.is_finite() || value < 0.0 => {
            Err(SimulationError::NumericalFailure(format!(
                "direct Coulomb sampled minimum pair separation is invalid at force evaluation {evaluation_index}"
            )))
        }
        value => Ok(value),
    }
}

pub(crate) fn cpu_metadata(config: DirectCoulombConfigV1) -> DirectCoulombMetadataV1 {
    DirectCoulombMetadataV1 {
        contract_version: DIRECT_COULOMB_NBODY_V1,
        backend: "cpu",
        precision: "float64",
        state_precision: "float64",
        diagnostics_precision: "float64",
        physical_model: "instantaneous pairwise electrostatic Coulomb interaction in the lab frame with relativistic particle kinematics",
        numerical_method: "second-order kick-drift-kick splitting with deterministic unordered-pair force accumulation",
        requested_charge_c: config.charge_c,
        requested_mass_kg: config.mass_kg,
        requested_dt_s: config.dt_s,
        softening: config.softening.name(),
        softening_length_m: config.softening.length_m(),
        executed_charge_c: config.charge_c,
        executed_mass_kg: config.mass_kg,
        executed_dt_s: config.dt_s,
        executed_softening_length_m: config.softening.length_m(),
        deterministic: true,
        state_upload_count: 0,
        state_download_count: 0,
        per_step_host_transfer_count: 0,
        kernel_launch_count: 0,
        resident_state_bytes: 0,
        resident_force_bytes: 0,
        device_index: None,
        device_name: None,
        limitations: direct_coulomb_limitations_v1(),
    }
}

pub(crate) fn direct_coulomb_limitations_v1() -> Vec<&'static str> {
    vec![
        "instantaneous electrostatic interaction only; no retardation or interparticle magnetic field",
        "one common charge and mass only; weights and particle shapes are unrepresented, so any macroparticle interpretation is unqualified",
        "no external fields, conductors, image charges, collisions, radiation, wakefields, or material response",
        "fixed coordinate-time step and final state only; no adaptive stepping, geometry events, or trajectory history",
        "relativistic kinematics do not make the mutual interaction relativistically complete",
        "bounded O(N^2) validator, not a scalable collective solver or PIC implementation",
    ]
}

pub(crate) fn direct_coulomb_limitations_v2() -> Vec<&'static str> {
    vec![
        "instantaneous electrostatic interaction only; no retardation or interparticle magnetic field",
        "one common charge and mass only; weights and particle shapes are unrepresented, so any macroparticle interpretation is unqualified",
        "no external fields, conductors, image charges, collisions, radiation, wakefields, or material response",
        "fixed coordinate-time step and final particle state plus one force-evaluation-state minimum; no adaptive stepping, geometry events, continuous drift-chord guard, or trajectory history",
        "relativistic kinematics do not make the mutual interaction relativistically complete",
        "bounded O(N^2) validator, not a scalable collective solver or PIC implementation",
    ]
}

pub(crate) fn finish_direct_coulomb_diagnostics_v2(
    endpoint: DirectCoulombDiagnosticsV1,
    minimum_pair_separation_over_force_evaluation_states_m: Option<f64>,
) -> Result<DirectCoulombDiagnosticsV2, SimulationError> {
    let minimum = match (
        endpoint.particle_count,
        minimum_pair_separation_over_force_evaluation_states_m,
    ) {
        (1, None) => None,
        (1, Some(_)) => {
            return Err(SimulationError::BackendFailure(
                "direct Coulomb v2 reported a pair-separation sample for one particle".to_owned(),
            ));
        }
        (_, Some(value)) if value.is_finite() && value >= 0.0 => Some(value),
        (_, Some(_)) => {
            return Err(SimulationError::NumericalFailure(
                "direct Coulomb v2 sampled minimum pair separation is invalid".to_owned(),
            ));
        }
        (_, None) => {
            return Err(SimulationError::BackendFailure(
                "direct Coulomb v2 did not report a sampled minimum for a multi-particle cohort"
                    .to_owned(),
            ));
        }
    };
    let sample_count = endpoint.steps.checked_add(1).ok_or_else(|| {
        SimulationError::InvalidInput(
            "direct Coulomb v2 pair-separation sample count overflow".to_owned(),
        )
    })?;
    Ok(DirectCoulombDiagnosticsV2 {
        endpoint,
        minimum_pair_separation_over_force_evaluation_states_m: minimum,
        pair_separation_state_sample_count: sample_count,
    })
}

pub(crate) fn promote_direct_coulomb_metadata_v2(
    base: DirectCoulombMetadataV1,
    diagnostic_download_count: u64,
    resident_diagnostic_bytes: u64,
) -> DirectCoulombMetadataV2 {
    DirectCoulombMetadataV2 {
        contract_version: DIRECT_COULOMB_NBODY_V2,
        backend: base.backend,
        precision: base.precision,
        state_precision: base.state_precision,
        diagnostics_precision: base.diagnostics_precision,
        physical_model: base.physical_model,
        numerical_method: base.numerical_method,
        requested_charge_c: base.requested_charge_c,
        requested_mass_kg: base.requested_mass_kg,
        requested_dt_s: base.requested_dt_s,
        softening: base.softening,
        softening_length_m: base.softening_length_m,
        executed_charge_c: base.executed_charge_c,
        executed_mass_kg: base.executed_mass_kg,
        executed_dt_s: base.executed_dt_s,
        executed_softening_length_m: base.executed_softening_length_m,
        deterministic: base.deterministic,
        state_upload_count: base.state_upload_count,
        state_download_count: base.state_download_count,
        per_step_host_transfer_count: base.per_step_host_transfer_count,
        kernel_launch_count: base.kernel_launch_count,
        resident_state_bytes: base.resident_state_bytes,
        resident_force_bytes: base.resident_force_bytes,
        diagnostic_download_count,
        resident_diagnostic_bytes,
        device_index: base.device_index,
        device_name: base.device_name,
        limitations: direct_coulomb_limitations_v2(),
    }
}

/// Run the deterministic FP64 small-N electrostatic Coulomb oracle on CPU.
pub fn run_direct_coulomb_cpu_v1(
    mut particles: ParticleBatch,
    config: DirectCoulombConfigV1,
) -> Result<DirectCoulombOutcomeV1, SimulationError> {
    let initial = capture_direct_coulomb_diagnostics_v1(&particles, config)?;
    let mut force = vec![[0.0; 3]; particles.len()];
    let _ = evaluate_forces_f64(&particles, config, &mut force, 0)?;
    let half_dt = 0.5 * config.dt_s;
    for step in 0..config.steps {
        for (index, value) in force.iter().enumerate() {
            particles.px[index] += half_dt * value[0];
            particles.py[index] += half_dt * value[1];
            particles.pz[index] += half_dt * value[2];
            let gamma = gamma_from_components(
                particles.px[index],
                particles.py[index],
                particles.pz[index],
                config.mass_kg,
            );
            let inverse_relativistic_mass = 1.0 / (gamma * config.mass_kg);
            particles.x[index] += config.dt_s * particles.px[index] * inverse_relativistic_mass;
            particles.y[index] += config.dt_s * particles.py[index] * inverse_relativistic_mass;
            particles.z[index] += config.dt_s * particles.pz[index] * inverse_relativistic_mass;
            if !particles.x[index].is_finite()
                || !particles.y[index].is_finite()
                || !particles.z[index].is_finite()
                || !particles.px[index].is_finite()
                || !particles.py[index].is_finite()
                || !particles.pz[index].is_finite()
            {
                return Err(SimulationError::NumericalFailure(format!(
                    "direct Coulomb kick-drift became non-finite for particle {index} at step {step}"
                )));
            }
        }
        let _ = evaluate_forces_f64(&particles, config, &mut force, step + 1)?;
        for (index, value) in force.iter().enumerate() {
            particles.px[index] += half_dt * value[0];
            particles.py[index] += half_dt * value[1];
            particles.pz[index] += half_dt * value[2];
            if !particles.px[index].is_finite()
                || !particles.py[index].is_finite()
                || !particles.pz[index].is_finite()
            {
                return Err(SimulationError::NumericalFailure(format!(
                    "direct Coulomb final kick became non-finite for particle {index} at step {step}"
                )));
            }
        }
    }
    let diagnostics = finish_direct_coulomb_diagnostics_v1(&particles, config, initial)?;
    Ok(DirectCoulombOutcomeV1 {
        particles,
        diagnostics,
        metadata: cpu_metadata(config),
    })
}

/// Run the v1 CPU integrator while retaining the minimum pair separation over
/// every complete force-evaluation state in constant additional memory.
pub fn run_direct_coulomb_cpu_v2(
    mut particles: ParticleBatch,
    config: DirectCoulombConfigV1,
) -> Result<DirectCoulombOutcomeV2, SimulationError> {
    let initial = capture_direct_coulomb_diagnostics_v1(&particles, config)?;
    let mut force = vec![[0.0; 3]; particles.len()];
    let mut minimum_separation = evaluate_forces_f64(&particles, config, &mut force, 0)?;
    let half_dt = 0.5 * config.dt_s;
    for step in 0..config.steps {
        for (index, value) in force.iter().enumerate() {
            particles.px[index] += half_dt * value[0];
            particles.py[index] += half_dt * value[1];
            particles.pz[index] += half_dt * value[2];
            let gamma = gamma_from_components(
                particles.px[index],
                particles.py[index],
                particles.pz[index],
                config.mass_kg,
            );
            let inverse_relativistic_mass = 1.0 / (gamma * config.mass_kg);
            particles.x[index] += config.dt_s * particles.px[index] * inverse_relativistic_mass;
            particles.y[index] += config.dt_s * particles.py[index] * inverse_relativistic_mass;
            particles.z[index] += config.dt_s * particles.pz[index] * inverse_relativistic_mass;
            if !particles.x[index].is_finite()
                || !particles.y[index].is_finite()
                || !particles.z[index].is_finite()
                || !particles.px[index].is_finite()
                || !particles.py[index].is_finite()
                || !particles.pz[index].is_finite()
            {
                return Err(SimulationError::NumericalFailure(format!(
                    "direct Coulomb kick-drift became non-finite for particle {index} at step {step}"
                )));
            }
        }
        let state_minimum = evaluate_forces_f64(&particles, config, &mut force, step + 1)?;
        minimum_separation = match (minimum_separation, state_minimum) {
            (Some(left), Some(right)) => Some(left.min(right)),
            (None, None) => None,
            _ => {
                return Err(SimulationError::BackendFailure(
                    "direct Coulomb v2 pair-separation sampling changed cohort cardinality"
                        .to_owned(),
                ));
            }
        };
        for (index, value) in force.iter().enumerate() {
            particles.px[index] += half_dt * value[0];
            particles.py[index] += half_dt * value[1];
            particles.pz[index] += half_dt * value[2];
            if !particles.px[index].is_finite()
                || !particles.py[index].is_finite()
                || !particles.pz[index].is_finite()
            {
                return Err(SimulationError::NumericalFailure(format!(
                    "direct Coulomb final kick became non-finite for particle {index} at step {step}"
                )));
            }
        }
    }
    let endpoint = finish_direct_coulomb_diagnostics_v1(&particles, config, initial)?;
    let diagnostics = finish_direct_coulomb_diagnostics_v2(endpoint, minimum_separation)?;
    Ok(DirectCoulombOutcomeV2 {
        particles,
        diagnostics,
        metadata: promote_direct_coulomb_metadata_v2(cpu_metadata(config), 0, 0),
    })
}
