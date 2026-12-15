//! Prescribed static-field coupling for the direct Coulomb small-N validator.
//!
//! This additive CPU oracle composes the established direct electrostatic
//! force with the established static-field-program v3 sampler. It remains a
//! low-level research contract and is not wired to the public Python surface.

use crate::collective::{
    capture_direct_coulomb_diagnostics_v1, evaluate_forces_f64,
    finish_direct_coulomb_diagnostics_v1, finish_direct_coulomb_diagnostics_v2,
    DirectCoulombConfigV1, DirectCoulombDiagnosticsV2,
};
use crate::core::{
    boris_momentum_update, higuera_cary_momentum_update, velocity, Integrator, ParticleBatch,
    SimulationError,
};
use crate::program_v3::{StaticFieldProgramV3, StaticFieldTermV3};

/// Stable low-level coupling contract identifier.
pub const DIRECT_COULOMB_STATIC_PROGRAM_V1: &str = "direct_coulomb_static_program.v1";

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DirectCoulombStaticProgramConfigV1 {
    pub coulomb: DirectCoulombConfigV1,
    pub external_integrator: Integrator,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DirectCoulombStaticProgramDiagnosticsV1 {
    /// Complete v2 self-model diagnostics. Endpoint momentum and angular
    /// momentum are observations, not conservation claims in an external field.
    pub direct_diagnostics: DirectCoulombDiagnosticsV2,
    pub external_electric_work_j: f64,
    /// `(K + U_pair)_final - (K + U_pair)_initial - W_external`.
    pub energy_work_residual_j: f64,
    /// Explicit denominator used by `relative_energy_work_residual`:
    /// `max(|H_initial|, |H_final|, |W_external|, f64::MIN_POSITIVE)`.
    pub energy_work_scale_j: f64,
    pub relative_energy_work_residual: f64,
    pub external_field_sample_count: u128,
    pub all_outputs_finite: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DirectCoulombStaticProgramMetadataV1 {
    pub contract_version: &'static str,
    pub self_model_contract_version: &'static str,
    pub backend: &'static str,
    pub precision: &'static str,
    pub state_precision: &'static str,
    pub field_precision: &'static str,
    pub diagnostics_precision: &'static str,
    pub physical_model: &'static str,
    pub numerical_method: &'static str,
    pub state_time_centering: &'static str,
    pub requested_charge_c: f64,
    pub requested_mass_kg: f64,
    pub requested_dt_s: f64,
    pub requested_steps: u64,
    pub requested_softening: &'static str,
    pub requested_softening_length_m: f64,
    pub executed_charge_c: f64,
    pub executed_mass_kg: f64,
    pub executed_dt_s: f64,
    pub executed_steps: u64,
    pub executed_softening: &'static str,
    pub executed_softening_length_m: f64,
    pub external_program_abi_version: u32,
    pub external_program_source_sha256: String,
    pub external_program_term_count: usize,
    pub external_program_map_count: usize,
    pub external_program_term_kinds: Vec<&'static str>,
    pub external_integrator: &'static str,
    pub coupling_order: &'static str,
    pub endpoint_observation_interpretation: &'static str,
    pub force_evaluation_count: u64,
    pub program_upload_count: u64,
    pub map_upload_count: u64,
    pub state_upload_count: u64,
    pub state_download_count: u64,
    pub per_step_host_transfer_count: u64,
    pub kernel_launch_count: u64,
    pub resident_force_bytes: u64,
    pub resident_diagnostic_bytes: u64,
    pub terminal_diagnostic_download_count: u64,
    pub device_index: Option<usize>,
    pub device_name: Option<String>,
    pub deterministic: bool,
    pub limitations: Vec<&'static str>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DirectCoulombStaticProgramOutcomeV1 {
    pub particles: ParticleBatch,
    pub diagnostics: DirectCoulombStaticProgramDiagnosticsV1,
    pub metadata: DirectCoulombStaticProgramMetadataV1,
}

fn checked_add_component(
    value: &mut f64,
    increment: f64,
    context: &str,
) -> Result<(), SimulationError> {
    *value += increment;
    if !value.is_finite() {
        return Err(SimulationError::NumericalFailure(format!(
            "direct Coulomb static-program {context} became non-finite"
        )));
    }
    Ok(())
}

fn ensure_finite_vector(
    value: [f64; 3],
    context: &str,
    particle_index: usize,
    step: u64,
) -> Result<[f64; 3], SimulationError> {
    if !value.iter().all(|component| component.is_finite()) {
        return Err(SimulationError::NumericalFailure(format!(
            "direct Coulomb static-program {context} became non-finite for particle {particle_index} at step {step}"
        )));
    }
    Ok(value)
}

/// Run the deterministic FP64 CPU coupling oracle.
///
/// Each coordinate-time step is the palindromic composition
/// `self half-kick -> external full step -> self half-kick`. The external full
/// step is the established second-order v3 predicted-midpoint/trapezoidal
/// approximation; the complete non-commuting map is therefore described as
/// Strang-style rather than claimed to be an exact symmetric flow. A failure
/// returns no outcome.
pub fn run_direct_coulomb_static_program_cpu_v1(
    mut particles: ParticleBatch,
    program: StaticFieldProgramV3,
    config: DirectCoulombStaticProgramConfigV1,
) -> Result<DirectCoulombStaticProgramOutcomeV1, SimulationError> {
    let initial = capture_direct_coulomb_diagnostics_v1(&particles, config.coulomb)?;
    program.validate()?;
    let program_sha256 = program.source_content_sha256()?;
    for index in 0..particles.len() {
        program.ensure_position_valid(
            [particles.x[index], particles.y[index], particles.z[index]],
            index,
            "initial state",
        )?;
    }

    let mut force = vec![[0.0; 3]; particles.len()];
    let mut minimum_separation = evaluate_forces_f64(&particles, config.coulomb, &mut force, 0)?;
    let half_dt = 0.5 * config.coulomb.dt_s;
    let magnetic_prefactor =
        config.coulomb.charge_c * config.coulomb.dt_s / (2.0 * config.coulomb.mass_kg);
    if !magnetic_prefactor.is_finite() {
        return Err(SimulationError::InvalidInput(
            "direct Coulomb static-program magnetic prefactor is not representable".to_owned(),
        ));
    }
    // Match the established v3 CPU diagnostic reduction: accumulate one work
    // value per particle, then reduce once in ascending particle order.
    let mut external_work_by_particle_j = vec![0.0_f64; particles.len()];

    for step in 0..config.coulomb.steps {
        for (index, self_force) in force.iter().enumerate() {
            let old_position = [particles.x[index], particles.y[index], particles.z[index]];
            let synchronized_momentum = [
                particles.px[index],
                particles.py[index],
                particles.pz[index],
            ];
            let split_momentum = ensure_finite_vector(
                [
                    synchronized_momentum[0] + half_dt * self_force[0],
                    synchronized_momentum[1] + half_dt * self_force[1],
                    synchronized_momentum[2] + half_dt * self_force[2],
                ],
                "initial self half-kick",
                index,
                step,
            )?;
            let old_velocity = ensure_finite_vector(
                velocity(split_momentum, config.coulomb.mass_kg),
                "pre-external velocity",
                index,
                step,
            )?;
            let midpoint = ensure_finite_vector(
                [
                    old_position[0] + 0.5 * config.coulomb.dt_s * old_velocity[0],
                    old_position[1] + 0.5 * config.coulomb.dt_s * old_velocity[1],
                    old_position[2] + 0.5 * config.coulomb.dt_s * old_velocity[2],
                ],
                "predicted external midpoint",
                index,
                step,
            )?;
            program.ensure_position_valid(midpoint, index, "predicted external midpoint")?;
            let fields = program.sample_fields_f64(midpoint)?;
            let electric_half_impulse = ensure_finite_vector(
                [
                    config.coulomb.charge_c
                        * fields.electric_v_per_m[0]
                        * config.coulomb.dt_s
                        * 0.5,
                    config.coulomb.charge_c
                        * fields.electric_v_per_m[1]
                        * config.coulomb.dt_s
                        * 0.5,
                    config.coulomb.charge_c
                        * fields.electric_v_per_m[2]
                        * config.coulomb.dt_s
                        * 0.5,
                ],
                "electric half-impulse",
                index,
                step,
            )?;
            let external_momentum = ensure_finite_vector(
                match config.external_integrator {
                    Integrator::Boris => boris_momentum_update(
                        split_momentum,
                        electric_half_impulse,
                        fields.magnetic_t,
                        magnetic_prefactor,
                        config.coulomb.mass_kg,
                    ),
                    Integrator::HigueraCary => higuera_cary_momentum_update(
                        split_momentum,
                        electric_half_impulse,
                        fields.magnetic_t,
                        magnetic_prefactor,
                        config.coulomb.mass_kg,
                    ),
                },
                "external momentum update",
                index,
                step,
            )?;
            let new_velocity = ensure_finite_vector(
                velocity(external_momentum, config.coulomb.mass_kg),
                "post-external velocity",
                index,
                step,
            )?;
            let displacement = ensure_finite_vector(
                [
                    half_dt * (old_velocity[0] + new_velocity[0]),
                    half_dt * (old_velocity[1] + new_velocity[1]),
                    half_dt * (old_velocity[2] + new_velocity[2]),
                ],
                "trapezoidal displacement",
                index,
                step,
            )?;
            let new_position = ensure_finite_vector(
                [
                    old_position[0] + displacement[0],
                    old_position[1] + displacement[1],
                    old_position[2] + displacement[2],
                ],
                "returned coupled position",
                index,
                step,
            )?;
            program
                .ensure_position_valid(new_position, index, "returned coupled state")
                .map_err(|error| {
                    SimulationError::InvalidInput(format!(
                        "particle {index} left the external static-program validity domain after coupled step {step}: {error}"
                    ))
                })?;
            let work_increment = config.coulomb.charge_c
                * (fields.electric_v_per_m[0] * displacement[0]
                    + fields.electric_v_per_m[1] * displacement[1]
                    + fields.electric_v_per_m[2] * displacement[2]);
            checked_add_component(
                &mut external_work_by_particle_j[index],
                work_increment,
                "external electric work",
            )?;
            particles.x[index] = new_position[0];
            particles.y[index] = new_position[1];
            particles.z[index] = new_position[2];
            particles.px[index] = external_momentum[0];
            particles.py[index] = external_momentum[1];
            particles.pz[index] = external_momentum[2];
        }

        let state_minimum = evaluate_forces_f64(&particles, config.coulomb, &mut force, step + 1)?;
        minimum_separation = match (minimum_separation, state_minimum) {
            (Some(left), Some(right)) => Some(left.min(right)),
            (None, None) => None,
            _ => {
                return Err(SimulationError::BackendFailure(
                    "direct Coulomb static-program pair-separation sampling changed cohort cardinality"
                        .to_owned(),
                ));
            }
        };
        for (index, self_force) in force.iter().enumerate() {
            checked_add_component(
                &mut particles.px[index],
                half_dt * self_force[0],
                "final self half-kick px",
            )?;
            checked_add_component(
                &mut particles.py[index],
                half_dt * self_force[1],
                "final self half-kick py",
            )?;
            checked_add_component(
                &mut particles.pz[index],
                half_dt * self_force[2],
                "final self half-kick pz",
            )?;
        }
    }

    let mut external_work_j = 0.0_f64;
    for work in external_work_by_particle_j {
        checked_add_component(
            &mut external_work_j,
            work,
            "external electric work reduction",
        )?;
    }
    let endpoint = finish_direct_coulomb_diagnostics_v1(&particles, config.coulomb, initial)?;
    let energy_change = endpoint.final_total_hamiltonian_j - endpoint.initial_total_hamiltonian_j;
    let residual = energy_change - external_work_j;
    let scale = endpoint
        .initial_total_hamiltonian_j
        .abs()
        .max(endpoint.final_total_hamiltonian_j.abs())
        .max(external_work_j.abs())
        .max(f64::MIN_POSITIVE);
    let relative_residual = residual.abs() / scale;
    if !energy_change.is_finite() || !residual.is_finite() || !relative_residual.is_finite() {
        return Err(SimulationError::NumericalFailure(
            "direct Coulomb static-program energy-work diagnostic became non-finite".to_owned(),
        ));
    }
    let particle_count = particles.len() as u128;
    let external_field_sample_count = particle_count
        .checked_mul(config.coulomb.steps as u128)
        .ok_or_else(|| {
            SimulationError::InvalidInput(
                "direct Coulomb static-program external sample count overflow".to_owned(),
            )
        })?;
    let term_count = program.terms.len();
    let map_count = program.map_count();
    let term_kinds = program
        .terms
        .iter()
        .map(StaticFieldTermV3::kind)
        .collect::<Vec<_>>();
    let direct_diagnostics = finish_direct_coulomb_diagnostics_v2(endpoint, minimum_separation)?;

    Ok(DirectCoulombStaticProgramOutcomeV1 {
        particles,
        diagnostics: DirectCoulombStaticProgramDiagnosticsV1 {
            direct_diagnostics,
            external_electric_work_j: external_work_j,
            energy_work_residual_j: residual,
            energy_work_scale_j: scale,
            relative_energy_work_residual: relative_residual,
            external_field_sample_count,
            all_outputs_finite: true,
        },
        metadata: DirectCoulombStaticProgramMetadataV1 {
            contract_version: DIRECT_COULOMB_STATIC_PROGRAM_V1,
            self_model_contract_version: crate::DIRECT_COULOMB_NBODY_V2,
            backend: "cpu",
            precision: "float64",
            state_precision: "float64",
            field_precision: "float64",
            diagnostics_precision: "float64",
            physical_model: "instantaneous pairwise electrostatic self interaction plus prescribed ordered static external electric and magnetic fields with relativistic particle kinematics",
            numerical_method: "palindromic self half-kick, second-order static-program v3 external full approximation, self half-kick",
            state_time_centering: "synchronized position and mechanical momentum at every published boundary",
            requested_charge_c: config.coulomb.charge_c,
            requested_mass_kg: config.coulomb.mass_kg,
            requested_dt_s: config.coulomb.dt_s,
            requested_steps: config.coulomb.steps,
            requested_softening: config.coulomb.softening.name(),
            requested_softening_length_m: config.coulomb.softening.length_m(),
            executed_charge_c: config.coulomb.charge_c,
            executed_mass_kg: config.coulomb.mass_kg,
            executed_dt_s: config.coulomb.dt_s,
            executed_steps: config.coulomb.steps,
            executed_softening: config.coulomb.softening.name(),
            executed_softening_length_m: config.coulomb.softening.length_m(),
            external_program_abi_version: program.abi_version,
            external_program_source_sha256: program_sha256,
            external_program_term_count: term_count,
            external_program_map_count: map_count,
            external_program_term_kinds: term_kinds,
            external_integrator: config.external_integrator.as_str(),
            coupling_order: "Strang-style palindromic composition: self half-kick, approximate external full step, self half-kick",
            endpoint_observation_interpretation: "self-model energy, momentum, and angular-momentum endpoint differences are observations under external forcing, not conservation invariants",
            force_evaluation_count: config.coulomb.steps + 1,
            program_upload_count: 0,
            map_upload_count: 0,
            state_upload_count: 0,
            state_download_count: 0,
            per_step_host_transfer_count: 0,
            kernel_launch_count: 0,
            resident_force_bytes: 0,
            resident_diagnostic_bytes: 0,
            terminal_diagnostic_download_count: 0,
            device_index: None,
            device_name: None,
            deterministic: true,
            limitations: vec![
                "prescribed static external fields only; no self-consistent field-program feedback",
                "instantaneous electrostatic self field; no magnetic self-field, retardation, or radiation",
                "fixed coordinate-time split; no adaptive coupling, subcycling, geometry events, or checkpoint",
                "common charge and mass only; weights and particle shapes are unrepresented",
                "bounded O(N^2) research validator, not a scalable collective solver or public simulation capability",
            ],
        },
    })
}
