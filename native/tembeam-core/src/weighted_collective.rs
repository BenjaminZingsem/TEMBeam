//! Explicit weighted-point electrostatic Coulomb validator.
//!
//! This additive low-level research contract keeps representative one-particle
//! position and mechanical momentum separate from each marker's derived
//! macrocharge, macromass, and total momentum. It is not a PIC implementation
//! and does not qualify point markers as physical finite-size charge clouds.

use crate::core::{ParticleBatch, SimulationError, SPEED_OF_LIGHT_M_PER_S};

/// Coulomb constant in vacuum in N m^2 C^-2 (CODATA 2018 convention).
pub const WEIGHTED_POINT_COULOMB_CONSTANT_N_M2_PER_C2: f64 = 8.987_551_792_3e9;
/// Legacy packed CUDA-failure-key marker ceiling.
///
/// CPU execution does not impose this ceiling. It remains public compatibility
/// metadata for the legacy CUDA ABI while full-width execution is introduced.
pub const WEIGHTED_POINT_COULOMB_MAX_MARKERS_V1: usize = 4096;
/// Stable low-level contract identifier.
pub const WEIGHTED_POINT_COULOMB_V1: &str = "weighted_point_coulomb.v1";

/// Explicit pair kernel. Neither choice is a qualified PIC deposition shape.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WeightedPointPairKernelV1 {
    /// Point-Coulomb interaction. Coincident distinct markers fail loudly.
    Point,
    /// Plummer-regularized pair interaction with one common positive length.
    PlummerRegularized { length_m: f64 },
}

impl WeightedPointPairKernelV1 {
    pub fn length_m(self) -> f64 {
        match self {
            Self::Point => 0.0,
            Self::PlummerRegularized { length_m } => length_m,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Point => "point",
            Self::PlummerRegularized { .. } => "plummer_regularized",
        }
    }

    fn validate(self) -> Result<(), SimulationError> {
        if let Self::PlummerRegularized { length_m } = self {
            if !length_m.is_finite() || length_m <= 0.0 {
                return Err(SimulationError::InvalidInput(
                    "weighted-point Plummer regularization length_m must be finite and positive"
                        .to_owned(),
                ));
            }
        }
        Ok(())
    }
}

/// Arithmetic contract selected for the explicit CUDA implementation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightedPointCoulombPrecisionV1 {
    Float64,
    Float32,
}

impl WeightedPointCoulombPrecisionV1 {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Float64 => "float64",
            Self::Float32 => "float32",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeightedPointCoulombConfigV1 {
    /// Charge of one represented physical particle, in coulombs.
    pub base_charge_c: f64,
    /// Rest mass of one represented physical particle, in kilograms.
    pub base_mass_kg: f64,
    /// Fixed laboratory coordinate-time step, in seconds.
    pub dt_s: f64,
    pub steps: u64,
    pub pair_kernel: WeightedPointPairKernelV1,
}

impl WeightedPointCoulombConfigV1 {
    pub fn validate(self, marker_count: usize) -> Result<(), SimulationError> {
        if marker_count == 0 {
            return Err(SimulationError::InvalidInput(
                "weighted-point Coulomb v1 requires at least one marker".to_owned(),
            ));
        }
        if !self.base_charge_c.is_finite() || self.base_charge_c == 0.0 {
            return Err(SimulationError::InvalidInput(
                "weighted-point base_charge_c must be finite and non-zero".to_owned(),
            ));
        }
        if !self.base_mass_kg.is_finite() || self.base_mass_kg <= 0.0 {
            return Err(SimulationError::InvalidInput(
                "weighted-point base_mass_kg must be finite and positive".to_owned(),
            ));
        }
        if !self.dt_s.is_finite() || self.dt_s <= 0.0 {
            return Err(SimulationError::InvalidInput(
                "weighted-point dt_s must be finite and positive".to_owned(),
            ));
        }
        if self.steps == 0 {
            return Err(SimulationError::InvalidInput(
                "weighted-point steps must be positive".to_owned(),
            ));
        }
        validate_weighted_point_work_counts(marker_count, self.steps)?;
        if !(self.dt_s * self.steps as f64).is_finite() {
            return Err(SimulationError::InvalidInput(
                "weighted-point dt_s * steps must be finite".to_owned(),
            ));
        }
        let mass_times_c = self.base_mass_kg * SPEED_OF_LIGHT_M_PER_S;
        if !mass_times_c.is_finite() || mass_times_c == 0.0 {
            return Err(SimulationError::InvalidInput(
                "weighted-point base_mass_kg * c must be representable".to_owned(),
            ));
        }
        let pair_prefactor =
            WEIGHTED_POINT_COULOMB_CONSTANT_N_M2_PER_C2 * self.base_charge_c * self.base_charge_c;
        if !pair_prefactor.is_finite() || pair_prefactor == 0.0 {
            return Err(SimulationError::InvalidInput(
                "weighted-point Coulomb pair prefactor must be finite and non-zero".to_owned(),
            ));
        }
        self.pair_kernel.validate()
    }
}

fn validate_weighted_point_work_counts(
    marker_count: usize,
    steps: u64,
) -> Result<(), SimulationError> {
    let force_evaluation_count = steps.checked_add(1).ok_or_else(|| {
        SimulationError::InvalidInput(
            "weighted-point steps + 1 exceed the u64 diagnostic-counter representation".to_owned(),
        )
    })?;
    let count = marker_count as u128;
    count
        .checked_mul(count.saturating_sub(1))
        .and_then(|pairs| pairs.checked_mul(force_evaluation_count as u128))
        .ok_or_else(|| {
            SimulationError::InvalidInput(
                "weighted-point directed pair evaluation count exceeds the u128 result representation"
                    .to_owned(),
            )
        })?;
    Ok(())
}

#[cfg(feature = "cuda")]
#[allow(dead_code)] // Retained to name the frozen raw CUDA v1 ABI boundary.
pub(crate) fn validate_weighted_point_legacy_cuda_limits(
    marker_count: usize,
    steps: u64,
) -> Result<(), SimulationError> {
    if marker_count > WEIGHTED_POINT_COULOMB_MAX_MARKERS_V1 || steps >= (1_u64 << 38) {
        return Err(SimulationError::InvalidInput(format!(
            "legacy weighted-point CUDA failure telemetry requires at most {WEIGHTED_POINT_COULOMB_MAX_MARKERS_V1} markers and fewer than 2^38 steps"
        )));
    }
    Ok(())
}

/// Deterministic FP64 summaries of the explicitly supplied marker weights.
#[derive(Debug, Clone, PartialEq)]
pub struct WeightedPointWeightSummaryV1 {
    pub marker_count: usize,
    pub represented_physical_particle_count: f64,
    pub squared_weight_sum: f64,
    pub effective_marker_count: f64,
    pub minimum_weight: f64,
    pub maximum_weight: f64,
    pub maximum_weight_fraction: f64,
    pub uniform_weights: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct WeightedPointCoulombDiagnosticsV1 {
    pub marker_count: usize,
    pub steps: u64,
    pub simulated_time_s: f64,
    pub weight_summary: WeightedPointWeightSummaryV1,
    pub represented_total_charge_c: f64,
    pub represented_total_rest_mass_kg: f64,
    pub initial_represented_kinetic_energy_j: f64,
    pub final_represented_kinetic_energy_j: f64,
    pub initial_pair_potential_energy_j: f64,
    pub final_pair_potential_energy_j: f64,
    pub initial_total_hamiltonian_j: f64,
    pub final_total_hamiltonian_j: f64,
    pub absolute_total_energy_drift_j: f64,
    pub relative_total_energy_drift: f64,
    pub initial_weighted_total_momentum_kg_m_per_s: [f64; 3],
    pub final_weighted_total_momentum_kg_m_per_s: [f64; 3],
    pub absolute_weighted_total_momentum_drift_kg_m_per_s: f64,
    pub initial_weighted_total_angular_momentum_kg_m2_per_s: [f64; 3],
    pub final_weighted_total_angular_momentum_kg_m2_per_s: [f64; 3],
    pub absolute_weighted_total_angular_momentum_drift_kg_m2_per_s: f64,
    pub initial_minimum_pair_separation_m: Option<f64>,
    pub final_minimum_pair_separation_m: Option<f64>,
    pub force_evaluation_count: u64,
    pub directed_pair_evaluation_count: u128,
    pub all_outputs_finite: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct WeightedPointCoulombMetadataV1 {
    pub contract_version: &'static str,
    pub backend: &'static str,
    pub precision: &'static str,
    pub state_precision: &'static str,
    pub weight_precision: &'static str,
    pub diagnostics_precision: &'static str,
    /// Host FP64 diagnostics always use requested FP64 controls and the
    /// original explicit FP64 weights. The policy string also distinguishes a
    /// native FP64 terminal state from a widened CUDA FP32 terminal state.
    pub diagnostics_input_policy: &'static str,
    pub particle_representation: &'static str,
    pub state_momentum_interpretation: &'static str,
    pub weight_convention: &'static str,
    pub pair_kernel: &'static str,
    pub pair_kernel_length_m: f64,
    pub base_charge_c: f64,
    pub base_mass_kg: f64,
    pub requested_dt_s: f64,
    pub executed_base_charge_c: f64,
    pub executed_base_mass_kg: f64,
    pub executed_dt_s: f64,
    pub executed_pair_kernel_length_m: f64,
    pub self_source_policy: &'static str,
    pub external_field_coupling: &'static str,
    pub physical_model: &'static str,
    pub numerical_method: &'static str,
    pub deterministic: bool,
    pub state_upload_count: u64,
    pub weight_upload_count: u64,
    pub state_download_count: u64,
    pub per_step_host_transfer_count: u64,
    pub kernel_launch_count: u64,
    pub resident_state_bytes: u64,
    pub resident_weight_bytes: u64,
    pub resident_force_bytes: u64,
    pub device_index: Option<usize>,
    pub device_name: Option<String>,
    pub limitations: Vec<&'static str>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct WeightedPointCoulombOutcomeV1 {
    pub particles: ParticleBatch,
    /// The validated explicit weights, unchanged and in marker order.
    pub weights: Vec<f64>,
    pub diagnostics: WeightedPointCoulombDiagnosticsV1,
    pub metadata: WeightedPointCoulombMetadataV1,
}

#[derive(Debug, Clone)]
pub(crate) struct DiagnosticSnapshot {
    pub(crate) kinetic_j: f64,
    pub(crate) potential_j: f64,
    pub(crate) weighted_momentum: [f64; 3],
    pub(crate) weighted_angular_momentum: [f64; 3],
    pub(crate) minimum_pair_separation_m: Option<f64>,
}

fn hypot3(x: f64, y: f64, z: f64) -> f64 {
    x.hypot(y).hypot(z)
}

fn checked_add(accumulator: &mut f64, value: f64, context: &str) -> Result<(), SimulationError> {
    *accumulator += value;
    if !accumulator.is_finite() {
        return Err(SimulationError::NumericalFailure(format!(
            "weighted-point {context} accumulation became non-finite"
        )));
    }
    Ok(())
}

pub(crate) fn validate_weights(
    weights: &[f64],
    marker_count: usize,
    config: WeightedPointCoulombConfigV1,
) -> Result<WeightedPointWeightSummaryV1, SimulationError> {
    if weights.len() != marker_count {
        return Err(SimulationError::InvalidInput(format!(
            "weighted-point weights length {} does not match marker count {marker_count}",
            weights.len()
        )));
    }
    let mut sum = 0.0_f64;
    let mut squared_sum = 0.0_f64;
    let mut minimum = f64::INFINITY;
    let mut maximum = 0.0_f64;
    for (index, &weight) in weights.iter().enumerate() {
        if !weight.is_finite() || weight <= 0.0 {
            return Err(SimulationError::InvalidInput(format!(
                "weighted-point weight at index {index} must be finite and positive"
            )));
        }
        checked_add(&mut sum, weight, "weight sum")?;
        let squared = weight * weight;
        if !squared.is_finite() || squared == 0.0 {
            return Err(SimulationError::InvalidInput(format!(
                "weighted-point squared weight at index {index} must be representable"
            )));
        }
        checked_add(&mut squared_sum, squared, "squared-weight sum")?;
        minimum = minimum.min(weight);
        maximum = maximum.max(weight);
        for (name, value) in [
            ("derived macrocharge", config.base_charge_c * weight),
            ("derived macromass", config.base_mass_kg * weight),
        ] {
            if !value.is_finite() || value == 0.0 {
                return Err(SimulationError::InvalidInput(format!(
                    "weighted-point {name} at index {index} must be finite and non-zero"
                )));
            }
        }
    }
    let represented_charge = config.base_charge_c * sum;
    let represented_mass = config.base_mass_kg * sum;
    if !represented_charge.is_finite() || represented_charge == 0.0 {
        return Err(SimulationError::InvalidInput(
            "weighted-point represented total charge must be finite and non-zero".to_owned(),
        ));
    }
    if !represented_mass.is_finite() || represented_mass <= 0.0 {
        return Err(SimulationError::InvalidInput(
            "weighted-point represented total rest mass must be finite and positive".to_owned(),
        ));
    }
    let mut effective_marker_count = (sum / squared_sum.sqrt()).powi(2);
    let maximum_weight_fraction = maximum / sum;
    if !effective_marker_count.is_finite()
        || effective_marker_count < 1.0 - 8.0 * f64::EPSILON
        || effective_marker_count > marker_count as f64 * (1.0 + 8.0 * f64::EPSILON)
        || !maximum_weight_fraction.is_finite()
        || maximum_weight_fraction <= 0.0
        || maximum_weight_fraction > 1.0
    {
        return Err(SimulationError::NumericalFailure(
            "weighted-point normalized weight diagnostics are not representable".to_owned(),
        ));
    }
    effective_marker_count = effective_marker_count.clamp(1.0, marker_count as f64);
    Ok(WeightedPointWeightSummaryV1 {
        marker_count,
        represented_physical_particle_count: sum,
        squared_weight_sum: squared_sum,
        effective_marker_count,
        minimum_weight: minimum,
        maximum_weight: maximum,
        maximum_weight_fraction,
        uniform_weights: weights.iter().all(|weight| *weight == weights[0]),
    })
}

fn representative_kinetic_energy(
    particles: &ParticleBatch,
    weights: &[f64],
    base_mass_kg: f64,
) -> Result<f64, SimulationError> {
    let rest_energy = base_mass_kg * SPEED_OF_LIGHT_M_PER_S * SPEED_OF_LIGHT_M_PER_S;
    let momentum_scale = base_mass_kg * SPEED_OF_LIGHT_M_PER_S;
    let mut total = 0.0_f64;
    for (index, &weight) in weights.iter().enumerate() {
        let scaled_norm = hypot3(
            particles.px[index] / momentum_scale,
            particles.py[index] / momentum_scale,
            particles.pz[index] / momentum_scale,
        );
        let gamma = 1.0_f64.hypot(scaled_norm);
        // Algebraically gamma - 1, but arranged so a finite ultra-relativistic
        // momentum does not overflow by squaring its scaled norm first.
        let one_particle = rest_energy * scaled_norm * (scaled_norm / (gamma + 1.0));
        checked_add(
            &mut total,
            weight * one_particle,
            "represented kinetic energy",
        )?;
    }
    Ok(total)
}

fn pair_potential_and_minimum(
    particles: &ParticleBatch,
    weights: &[f64],
    config: WeightedPointCoulombConfigV1,
) -> Result<(f64, Option<f64>), SimulationError> {
    if particles.len() < 2 {
        return Ok((0.0, None));
    }
    let epsilon = config.pair_kernel.length_m();
    let prefactor =
        WEIGHTED_POINT_COULOMB_CONSTANT_N_M2_PER_C2 * config.base_charge_c * config.base_charge_c;
    let mut potential = 0.0_f64;
    let mut minimum_separation = f64::INFINITY;
    for i in 0..particles.len() - 1 {
        for j in i + 1..particles.len() {
            let dx = particles.x[i] - particles.x[j];
            let dy = particles.y[i] - particles.y[j];
            let dz = particles.z[i] - particles.z[j];
            let radius = hypot3(dx, dy, dz);
            if !radius.is_finite() {
                return Err(SimulationError::NumericalFailure(format!(
                    "weighted-point pair separation became non-finite for pair ({i}, {j})"
                )));
            }
            if radius == 0.0 && epsilon == 0.0 {
                return Err(SimulationError::NumericalFailure(format!(
                    "weighted-point Point-kernel coincident pair ({i}, {j})"
                )));
            }
            minimum_separation = minimum_separation.min(radius);
            let pair_weight = weights[i] * weights[j];
            let softened_radius = radius.hypot(epsilon);
            if !softened_radius.is_finite() || softened_radius <= 0.0 {
                return Err(SimulationError::NumericalFailure(format!(
                    "weighted-point softened pair radius is invalid for pair ({i}, {j})"
                )));
            }
            let pair_potential = (prefactor / softened_radius) * pair_weight;
            if !pair_weight.is_finite() || pair_weight == 0.0 || !pair_potential.is_finite() {
                return Err(SimulationError::NumericalFailure(format!(
                    "weighted-point pair potential became non-finite for pair ({i}, {j})"
                )));
            }
            checked_add(&mut potential, pair_potential, "pair potential")?;
        }
    }
    Ok((potential, Some(minimum_separation)))
}

fn weighted_momentum(
    particles: &ParticleBatch,
    weights: &[f64],
) -> Result<[f64; 3], SimulationError> {
    let mut total = [0.0_f64; 3];
    for (index, &weight) in weights.iter().enumerate() {
        for (axis, component) in [
            particles.px[index],
            particles.py[index],
            particles.pz[index],
        ]
        .into_iter()
        .enumerate()
        {
            checked_add(
                &mut total[axis],
                weight * component,
                "weighted total momentum",
            )?;
        }
    }
    Ok(total)
}

fn weighted_angular_momentum(
    particles: &ParticleBatch,
    weights: &[f64],
) -> Result<[f64; 3], SimulationError> {
    let mut total = [0.0_f64; 3];
    for (index, &weight) in weights.iter().enumerate() {
        let cross = [
            particles.y[index] * particles.pz[index] - particles.z[index] * particles.py[index],
            particles.z[index] * particles.px[index] - particles.x[index] * particles.pz[index],
            particles.x[index] * particles.py[index] - particles.y[index] * particles.px[index],
        ];
        for axis in 0..3 {
            checked_add(
                &mut total[axis],
                weight * cross[axis],
                "weighted total angular momentum",
            )?;
        }
    }
    Ok(total)
}

pub(crate) fn diagnostic_snapshot(
    particles: &ParticleBatch,
    weights: &[f64],
    config: WeightedPointCoulombConfigV1,
) -> Result<DiagnosticSnapshot, SimulationError> {
    let kinetic_j = representative_kinetic_energy(particles, weights, config.base_mass_kg)?;
    let (potential_j, minimum_pair_separation_m) =
        pair_potential_and_minimum(particles, weights, config)?;
    if !(kinetic_j + potential_j).is_finite() {
        return Err(SimulationError::NumericalFailure(
            "weighted-point total Hamiltonian became non-finite".to_owned(),
        ));
    }
    Ok(DiagnosticSnapshot {
        kinetic_j,
        potential_j,
        weighted_momentum: weighted_momentum(particles, weights)?,
        weighted_angular_momentum: weighted_angular_momentum(particles, weights)?,
        minimum_pair_separation_m,
    })
}

fn evaluate_representative_momentum_rates(
    particles: &ParticleBatch,
    weights: &[f64],
    config: WeightedPointCoulombConfigV1,
    rates: &mut [[f64; 3]],
    evaluation_index: u64,
) -> Result<(), SimulationError> {
    rates.fill([0.0; 3]);
    let epsilon = config.pair_kernel.length_m();
    let prefactor =
        WEIGHTED_POINT_COULOMB_CONSTANT_N_M2_PER_C2 * config.base_charge_c * config.base_charge_c;
    for i in 0..particles.len().saturating_sub(1) {
        for j in i + 1..particles.len() {
            let displacement = [
                particles.x[i] - particles.x[j],
                particles.y[i] - particles.y[j],
                particles.z[i] - particles.z[j],
            ];
            let radius = hypot3(displacement[0], displacement[1], displacement[2]);
            if !radius.is_finite() {
                return Err(SimulationError::NumericalFailure(format!(
                    "weighted-point pair separation became non-finite for pair ({i}, {j}) at force evaluation {evaluation_index}"
                )));
            }
            if radius == 0.0 && epsilon == 0.0 {
                return Err(SimulationError::NumericalFailure(format!(
                    "weighted-point Point-kernel coincident pair ({i}, {j}) at force evaluation {evaluation_index}"
                )));
            }
            let softened_radius = radius.hypot(epsilon);
            if !softened_radius.is_finite() || softened_radius <= 0.0 {
                return Err(SimulationError::NumericalFailure(format!(
                    "weighted-point softened pair radius is invalid for pair ({i}, {j}) at force evaluation {evaluation_index}"
                )));
            }
            // Keep q^2 k / s^2 representable before applying the bounded
            // direction component r/s. Forming s^-3 first can silently
            // underflow a representable large-separation force to zero.
            let radial_scale = (prefactor / softened_radius) / softened_radius;
            let base_pair =
                displacement.map(|component| radial_scale * (component / softened_radius));
            if !base_pair.iter().all(|value| value.is_finite()) {
                return Err(SimulationError::NumericalFailure(format!(
                    "weighted-point pair kernel became non-finite for pair ({i}, {j}) at force evaluation {evaluation_index}"
                )));
            }
            for (axis, &component) in base_pair.iter().enumerate() {
                // p_i is representative one-particle mechanical momentum. Its
                // response scales with source weight w_j, never target weight
                // w_i. The opposite equation analogously scales with w_i.
                rates[i][axis] += component * weights[j];
                rates[j][axis] -= component * weights[i];
            }
        }
    }
    for (index, rate) in rates.iter().enumerate() {
        if !rate.iter().all(|value| value.is_finite()) {
            return Err(SimulationError::NumericalFailure(format!(
                "weighted-point accumulated momentum rate became non-finite for marker {index} at force evaluation {evaluation_index}"
            )));
        }
    }
    Ok(())
}

pub(crate) fn weighted_point_limitations_v1() -> Vec<&'static str> {
    vec![
        "finite synchronized weighted-point cohort only; continuous-window weights are not simultaneous charges",
        "weights do not reproduce within-marker correlations, shot noise, collisions, or close binary encounters",
        "no marker self-energy; splitting or merging marker invariance is not claimed",
        "PlummerRegularized is a pair kernel, not a qualified PIC deposition shape or collision model",
        "self-field only; no external fields, magnetic self-field, retardation, boundaries, materials, or image charges",
        "homogeneous base charge and mass only; independent charge/mass weights and multiple species are unsupported",
        "bounded O(N^2) research validator, not a scalable tree, FMM, or PIC solver",
    ]
}

fn metadata(config: WeightedPointCoulombConfigV1) -> WeightedPointCoulombMetadataV1 {
    WeightedPointCoulombMetadataV1 {
        contract_version: WEIGHTED_POINT_COULOMB_V1,
        backend: "cpu",
        precision: "float64",
        state_precision: "float64",
        weight_precision: "float64",
        diagnostics_precision: "float64",
        diagnostics_input_policy:
            "requested_float64_controls_and_original_float64_weights_with_float64_terminal_state",
        particle_representation: "explicit_weighted_point_markers",
        state_momentum_interpretation: "representative_one_physical_particle_mechanical_momentum",
        weight_convention: "positive_number_of_represented_physical_particle_equivalents",
        pair_kernel: config.pair_kernel.name(),
        pair_kernel_length_m: config.pair_kernel.length_m(),
        base_charge_c: config.base_charge_c,
        base_mass_kg: config.base_mass_kg,
        requested_dt_s: config.dt_s,
        executed_base_charge_c: config.base_charge_c,
        executed_base_mass_kg: config.base_mass_kg,
        executed_dt_s: config.dt_s,
        executed_pair_kernel_length_m: config.pair_kernel.length_m(),
        self_source_policy: "exclude_same_marker_index_without_marker_self_energy",
        external_field_coupling: "unsupported_self_field_only",
        physical_model: "instantaneous_lab_frame_electrostatic_weighted_point_sources_with_one_homogeneous_base_species",
        numerical_method: "second_order_kick_drift_kick_with_lexicographic_unordered_pairs_and_source_only_weight_scaling",
        deterministic: true,
        state_upload_count: 0,
        weight_upload_count: 0,
        state_download_count: 0,
        per_step_host_transfer_count: 0,
        kernel_launch_count: 0,
        resident_state_bytes: 0,
        resident_weight_bytes: 0,
        resident_force_bytes: 0,
        device_index: None,
        device_name: None,
        limitations: weighted_point_limitations_v1(),
    }
}

pub(crate) fn finish_weighted_point_coulomb_v1(
    particles: ParticleBatch,
    weights: Vec<f64>,
    config: WeightedPointCoulombConfigV1,
    weight_summary: WeightedPointWeightSummaryV1,
    initial: DiagnosticSnapshot,
    metadata: WeightedPointCoulombMetadataV1,
) -> Result<WeightedPointCoulombOutcomeV1, SimulationError> {
    let final_state = diagnostic_snapshot(&particles, &weights, config)?;
    let initial_total = initial.kinetic_j + initial.potential_j;
    let final_total = final_state.kinetic_j + final_state.potential_j;
    let absolute_energy_drift = (final_total - initial_total).abs();
    let energy_scale = initial.kinetic_j.abs() + initial.potential_j.abs();
    let relative_energy_drift = if energy_scale == 0.0 {
        0.0
    } else {
        absolute_energy_drift / energy_scale
    };
    let momentum_drift = hypot3(
        final_state.weighted_momentum[0] - initial.weighted_momentum[0],
        final_state.weighted_momentum[1] - initial.weighted_momentum[1],
        final_state.weighted_momentum[2] - initial.weighted_momentum[2],
    );
    let angular_momentum_drift = hypot3(
        final_state.weighted_angular_momentum[0] - initial.weighted_angular_momentum[0],
        final_state.weighted_angular_momentum[1] - initial.weighted_angular_momentum[1],
        final_state.weighted_angular_momentum[2] - initial.weighted_angular_momentum[2],
    );
    if ![
        initial_total,
        final_total,
        absolute_energy_drift,
        relative_energy_drift,
        momentum_drift,
        angular_momentum_drift,
    ]
    .iter()
    .all(|value| value.is_finite())
    {
        return Err(SimulationError::NumericalFailure(
            "weighted-point final diagnostic drift became non-finite".to_owned(),
        ));
    }
    let force_evaluation_count = config.steps.checked_add(1).ok_or_else(|| {
        SimulationError::InvalidInput(
            "weighted-point force evaluation count exceeds the u64 result representation"
                .to_owned(),
        )
    })?;
    let marker_count = particles.len() as u128;
    let directed_pair_evaluation_count = marker_count
        .checked_mul(marker_count.saturating_sub(1))
        .and_then(|pairs| pairs.checked_mul(force_evaluation_count as u128))
        .ok_or_else(|| {
            SimulationError::InvalidInput(
                "weighted-point directed pair evaluation count overflow".to_owned(),
            )
        })?;
    let diagnostics = WeightedPointCoulombDiagnosticsV1 {
        marker_count: particles.len(),
        steps: config.steps,
        simulated_time_s: config.dt_s * config.steps as f64,
        represented_total_charge_c: config.base_charge_c
            * weight_summary.represented_physical_particle_count,
        represented_total_rest_mass_kg: config.base_mass_kg
            * weight_summary.represented_physical_particle_count,
        weight_summary,
        initial_represented_kinetic_energy_j: initial.kinetic_j,
        final_represented_kinetic_energy_j: final_state.kinetic_j,
        initial_pair_potential_energy_j: initial.potential_j,
        final_pair_potential_energy_j: final_state.potential_j,
        initial_total_hamiltonian_j: initial_total,
        final_total_hamiltonian_j: final_total,
        absolute_total_energy_drift_j: absolute_energy_drift,
        relative_total_energy_drift: relative_energy_drift,
        initial_weighted_total_momentum_kg_m_per_s: initial.weighted_momentum,
        final_weighted_total_momentum_kg_m_per_s: final_state.weighted_momentum,
        absolute_weighted_total_momentum_drift_kg_m_per_s: momentum_drift,
        initial_weighted_total_angular_momentum_kg_m2_per_s: initial.weighted_angular_momentum,
        final_weighted_total_angular_momentum_kg_m2_per_s: final_state.weighted_angular_momentum,
        absolute_weighted_total_angular_momentum_drift_kg_m2_per_s: angular_momentum_drift,
        initial_minimum_pair_separation_m: initial.minimum_pair_separation_m,
        final_minimum_pair_separation_m: final_state.minimum_pair_separation_m,
        force_evaluation_count,
        directed_pair_evaluation_count,
        all_outputs_finite: true,
    };
    Ok(WeightedPointCoulombOutcomeV1 {
        particles,
        weights,
        diagnostics,
        metadata,
    })
}

/// Run the deterministic CPU FP64 weighted-point electrostatic validator.
pub fn run_weighted_point_coulomb_cpu_v1(
    mut particles: ParticleBatch,
    weights: Vec<f64>,
    config: WeightedPointCoulombConfigV1,
) -> Result<WeightedPointCoulombOutcomeV1, SimulationError> {
    particles.validate()?;
    config.validate(particles.len())?;
    let weight_summary = validate_weights(&weights, particles.len(), config)?;
    let initial = diagnostic_snapshot(&particles, &weights, config)?;
    let mut rates = vec![[0.0_f64; 3]; particles.len()];
    evaluate_representative_momentum_rates(&particles, &weights, config, &mut rates, 0)?;
    let half_dt = 0.5 * config.dt_s;
    let momentum_scale = config.base_mass_kg * SPEED_OF_LIGHT_M_PER_S;
    for step in 0..config.steps {
        for (index, rate) in rates.iter().enumerate() {
            particles.px[index] += half_dt * rate[0];
            particles.py[index] += half_dt * rate[1];
            particles.pz[index] += half_dt * rate[2];
            let scaled_momentum = hypot3(
                particles.px[index] / momentum_scale,
                particles.py[index] / momentum_scale,
                particles.pz[index] / momentum_scale,
            );
            let gamma = 1.0_f64.hypot(scaled_momentum);
            let inverse_relativistic_mass = 1.0 / (gamma * config.base_mass_kg);
            particles.x[index] += config.dt_s * particles.px[index] * inverse_relativistic_mass;
            particles.y[index] += config.dt_s * particles.py[index] * inverse_relativistic_mass;
            particles.z[index] += config.dt_s * particles.pz[index] * inverse_relativistic_mass;
            if ![
                particles.x[index],
                particles.y[index],
                particles.z[index],
                particles.px[index],
                particles.py[index],
                particles.pz[index],
            ]
            .iter()
            .all(|value| value.is_finite())
            {
                return Err(SimulationError::NumericalFailure(format!(
                    "weighted-point kick-drift became non-finite for marker {index} at step {step}"
                )));
            }
        }
        evaluate_representative_momentum_rates(&particles, &weights, config, &mut rates, step + 1)?;
        for (index, rate) in rates.iter().enumerate() {
            particles.px[index] += half_dt * rate[0];
            particles.py[index] += half_dt * rate[1];
            particles.pz[index] += half_dt * rate[2];
            if ![
                particles.px[index],
                particles.py[index],
                particles.pz[index],
            ]
            .iter()
            .all(|value| value.is_finite())
            {
                return Err(SimulationError::NumericalFailure(format!(
                    "weighted-point final kick became non-finite for marker {index} at step {step}"
                )));
            }
        }
    }
    finish_weighted_point_coulomb_v1(
        particles,
        weights,
        config,
        weight_summary,
        initial,
        metadata(config),
    )
}
