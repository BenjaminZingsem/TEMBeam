//! Resident FP64 CUDA implementation of the direct-Coulomb/static-program
//! research contract.

use crate::collective::{
    capture_direct_coulomb_diagnostics_v1, finish_direct_coulomb_diagnostics_v1,
    finish_direct_coulomb_diagnostics_v2,
};
use crate::collective_static::{
    DirectCoulombStaticProgramConfigV1, DirectCoulombStaticProgramDiagnosticsV1,
    DirectCoulombStaticProgramMetadataV1, DirectCoulombStaticProgramOutcomeV1,
    DIRECT_COULOMB_STATIC_PROGRAM_V1,
};
use crate::core::{ParticleBatch, Precision, SimulationError};
use crate::cuda::{device_info, PreparedCudaStaticFieldProgramV3};
use crate::program_v3::{StaticFieldProgramV3, StaticFieldTermV3};

/// Run the FP64 direct-Coulomb/static-program coupling entirely on one
/// CUDA device between the initial upload and terminal download.
pub fn run_direct_coulomb_static_program_cuda_v1(
    particles: ParticleBatch,
    program: StaticFieldProgramV3,
    config: DirectCoulombStaticProgramConfigV1,
    device_index: usize,
) -> Result<DirectCoulombStaticProgramOutcomeV1, SimulationError> {
    let initial = capture_direct_coulomb_diagnostics_v1(&particles, config.coulomb)?;
    program.validate()?;
    let program_sha256 = program.source_content_sha256()?;
    let term_count = program.terms.len();
    let map_count = program.map_count();
    let term_kinds = program
        .terms
        .iter()
        .map(StaticFieldTermV3::kind)
        .collect::<Vec<_>>();

    let mut prepared = PreparedCudaStaticFieldProgramV3::new(
        program,
        Precision::Float64,
        config.external_integrator,
        device_index,
    )?;
    let prepared_info = prepared.info()?;
    prepared.load_resident_state(&particles)?;
    let resident_after_upload = prepared.resident_info()?;
    let cuda_info = prepared.advance_resident_direct_coulomb_static_f64(config.coulomb)?;
    let (particles, work_by_particle_j) = prepared.download_resident_state()?;
    let resident_after_download = prepared.resident_info()?;
    let device = device_info(device_index)?;

    let mut external_work_j = 0.0_f64;
    for work in work_by_particle_j {
        external_work_j += work;
        if !external_work_j.is_finite() {
            return Err(SimulationError::NumericalFailure(
                "direct Coulomb/static-program CUDA work reduction became non-finite".to_owned(),
            ));
        }
    }
    let endpoint = finish_direct_coulomb_diagnostics_v1(&particles, config.coulomb, initial)?;
    let minimum = if particles.len() > 1 {
        Some(cuda_info.minimum_pair_separation_m)
    } else {
        None
    };
    let direct_diagnostics = finish_direct_coulomb_diagnostics_v2(endpoint, minimum)?;
    let energy_change = direct_diagnostics.endpoint.final_total_hamiltonian_j
        - direct_diagnostics.endpoint.initial_total_hamiltonian_j;
    let residual = energy_change - external_work_j;
    let scale = direct_diagnostics
        .endpoint
        .initial_total_hamiltonian_j
        .abs()
        .max(direct_diagnostics.endpoint.final_total_hamiltonian_j.abs())
        .max(external_work_j.abs())
        .max(f64::MIN_POSITIVE);
    let relative_residual = residual.abs() / scale;
    if !(residual.is_finite() && relative_residual.is_finite()) {
        return Err(SimulationError::NumericalFailure(
            "direct Coulomb/static-program CUDA energy-work diagnostic became non-finite"
                .to_owned(),
        ));
    }
    let external_field_sample_count = (particles.len() as u128)
        .checked_mul(config.coulomb.steps as u128)
        .ok_or_else(|| {
            SimulationError::InvalidInput(
                "direct Coulomb/static-program CUDA sample count overflow".to_owned(),
            )
        })?;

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
            backend: "cuda",
            precision: "float64",
            state_precision: "float64",
            field_precision: "float64",
            diagnostics_precision: "float64",
            physical_model: "instantaneous pairwise electrostatic self interaction plus prescribed ordered static external electric and magnetic fields with relativistic particle kinematics",
            numerical_method: "resident CUDA palindromic self half-kick, second-order static-program v3 external full approximation, self half-kick",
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
            external_program_abi_version: 3,
            external_program_source_sha256: program_sha256,
            external_program_term_count: term_count,
            external_program_map_count: map_count,
            external_program_term_kinds: term_kinds,
            external_integrator: config.external_integrator.as_str(),
            coupling_order: "Strang-style palindromic composition: self half-kick, approximate external full step, self half-kick",
            endpoint_observation_interpretation: "self-model energy, momentum, and angular-momentum endpoint differences are observations under external forcing, not conservation invariants",
            force_evaluation_count: cuda_info.force_evaluation_count,
            program_upload_count: prepared_info.descriptor_upload_count,
            map_upload_count: prepared_info.map_upload_count,
            state_upload_count: resident_after_upload.state_upload_count,
            state_download_count: resident_after_download.state_download_count,
            per_step_host_transfer_count: cuda_info.per_step_host_transfer_count,
            kernel_launch_count: cuda_info.kernel_launch_count,
            resident_force_bytes: cuda_info.resident_force_bytes,
            resident_diagnostic_bytes: cuda_info.resident_diagnostic_bytes,
            terminal_diagnostic_download_count: cuda_info.terminal_diagnostic_download_count,
            device_index: Some(device.index),
            device_name: Some(device.name),
            deterministic: true,
            limitations: vec![
                "FP64 CUDA only in this first executable slice",
                "prescribed static external fields only; no self-consistent field-program feedback",
                "instantaneous electrostatic self field; no magnetic self-field, retardation, or radiation",
                "fixed coordinate-time split; no adaptive coupling, subcycling, geometry events, or checkpoint",
                "common charge and mass only; weights and particle shapes are unrepresented",
                "bounded O(N^2) research validator, not a scalable collective solver or public simulation capability",
            ],
        },
    })
}
