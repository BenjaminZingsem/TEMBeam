//! Internal weighted relativistic electrostatic PIC CPU runner.
//!
//! The runner composes the accepted FP64 CIC/grounded-Dirichlet mesh oracle
//! with a fixed-step relativistic kick-drift-kick update. It remains isolated
//! from public Python/schema dispatch and has no CUDA implementation.

use crate::core::{ParticleBatch, SimulationError, SPEED_OF_LIGHT_M_PER_S};
use crate::pic_mesh::{
    run_electrostatic_pic_mesh_cpu_v1, ElectrostaticPicMeshOutcomeV1, ElectrostaticPicMeshSpecV1,
    ElectrostaticPicPoissonConfigV1,
};

pub const ELECTROSTATIC_PIC_WEIGHTED_KDK_CPU_V1: &str = "electrostatic_pic_weighted_kdk_cpu.v1";

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElectrostaticPicRunnerConfigV1 {
    pub base_charge_c: f64,
    pub base_mass_kg: f64,
    pub dt_s: f64,
    pub steps: u64,
    pub mesh: ElectrostaticPicMeshSpecV1,
    pub poisson: ElectrostaticPicPoissonConfigV1,
}

impl ElectrostaticPicRunnerConfigV1 {
    fn validate(self, marker_count: usize, weights: &[f64]) -> Result<(), SimulationError> {
        self.mesh.validate()?;
        if !self.base_charge_c.is_finite() || self.base_charge_c == 0.0 {
            return Err(SimulationError::InvalidInput(
                "electrostatic PIC runner base_charge_c must be finite and non-zero".to_owned(),
            ));
        }
        if !self.base_mass_kg.is_finite() || self.base_mass_kg <= 0.0 {
            return Err(SimulationError::InvalidInput(
                "electrostatic PIC runner base_mass_kg must be finite and positive".to_owned(),
            ));
        }
        if !self.dt_s.is_finite() || self.dt_s <= 0.0 {
            return Err(SimulationError::InvalidInput(
                "electrostatic PIC runner dt_s must be finite and positive".to_owned(),
            ));
        }
        expected_work_counts(marker_count, self.steps)?;
        let simulated_time = self.dt_s * self.steps as f64;
        if !simulated_time.is_finite() {
            return Err(SimulationError::InvalidInput(
                "electrostatic PIC runner dt_s * steps must be finite".to_owned(),
            ));
        }
        let momentum_scale = self.base_mass_kg * SPEED_OF_LIGHT_M_PER_S;
        let rest_energy = momentum_scale * SPEED_OF_LIGHT_M_PER_S;
        if !momentum_scale.is_finite()
            || momentum_scale <= 0.0
            || !rest_energy.is_finite()
            || rest_energy <= 0.0
        {
            return Err(SimulationError::InvalidInput(
                "electrostatic PIC runner mass-derived relativistic scales must be representable"
                    .to_owned(),
            ));
        }
        if weights.len() != marker_count {
            return Err(SimulationError::InvalidInput(format!(
                "electrostatic PIC runner weights length {} does not match marker count {marker_count}",
                weights.len()
            )));
        }
        let mut weight_sum = 0.0;
        for (index, weight) in weights.iter().enumerate() {
            if !weight.is_finite() || *weight <= 0.0 {
                return Err(SimulationError::InvalidInput(format!(
                    "electrostatic PIC runner weight {index} must be finite and positive"
                )));
            }
            weight_sum += *weight;
            if !weight_sum.is_finite() {
                return Err(SimulationError::NumericalFailure(
                    "electrostatic PIC runner weight sum became non-finite".to_owned(),
                ));
            }
        }
        Ok(())
    }
}

fn expected_work_counts(marker_count: usize, steps: u64) -> Result<(u64, u64), SimulationError> {
    if steps == 0 {
        return Err(SimulationError::InvalidInput(
            "electrostatic PIC runner steps must be positive".to_owned(),
        ));
    }
    let force_evaluations = steps.checked_add(1).ok_or_else(|| {
        SimulationError::InvalidInput(
            "electrostatic PIC runner steps + 1 exceed the u64 diagnostic-counter representation"
                .to_owned(),
        )
    })?;
    let marker_count = u64::try_from(marker_count).map_err(|_| {
        SimulationError::InvalidInput(
            "electrostatic PIC marker count exceeds the u64 diagnostic-counter representation"
                .to_owned(),
        )
    })?;
    let vertex_contributions = marker_count
        .checked_mul(8)
        .and_then(|value| value.checked_mul(force_evaluations))
        .ok_or_else(|| {
            SimulationError::InvalidInput(
                "electrostatic PIC CIC contribution count exceeds the u64 diagnostic-counter representation"
                    .to_owned(),
            )
        })?;
    Ok((force_evaluations, vertex_contributions))
}

#[derive(Debug, Clone, PartialEq)]
pub struct ElectrostaticPicRunnerDiagnosticsV1 {
    pub marker_count: usize,
    pub represented_physical_particle_count: f64,
    pub represented_total_charge_c: f64,
    pub represented_total_rest_mass_kg: f64,
    pub simulated_time_s: f64,
    pub force_evaluation_count: u64,
    pub charge_deposition_count: u64,
    pub field_gather_count: u64,
    pub poisson_solve_count: u64,
    pub synchronized_energy_sample_count: u64,
    pub cic_deposit_vertex_contribution_count: u64,
    pub cic_gather_vertex_contribution_count: u64,
    pub total_poisson_v_cycles: u64,
    pub maximum_poisson_v_cycles: usize,
    pub maximum_absolute_charge_deposition_error_c: f64,
    pub maximum_poisson_residual_rms_c_per_m3: f64,
    pub maximum_poisson_residual_linf_c_per_m3: f64,
    pub maximum_normalized_poisson_residual_rms: f64,
    pub maximum_absolute_gauss_flux_charge_residual_c: f64,
    pub maximum_boundary_normal_electric_field_v_per_m: f64,
    pub initial_represented_kinetic_energy_j: f64,
    pub final_represented_kinetic_energy_j: f64,
    pub initial_mesh_electrostatic_energy_j: f64,
    pub final_mesh_electrostatic_energy_j: f64,
    pub initial_total_diagnostic_energy_j: f64,
    pub final_total_diagnostic_energy_j: f64,
    pub absolute_endpoint_total_diagnostic_energy_drift_j: f64,
    pub relative_endpoint_total_diagnostic_energy_drift: f64,
    pub maximum_absolute_total_diagnostic_energy_drift_j: f64,
    pub maximum_relative_total_diagnostic_energy_drift: f64,
    pub initial_weighted_total_momentum_kg_m_per_s: [f64; 3],
    pub final_weighted_total_momentum_kg_m_per_s: [f64; 3],
    pub absolute_weighted_total_momentum_drift_kg_m_per_s: f64,
    pub all_outputs_finite: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ElectrostaticPicRunnerMetadataV1 {
    pub contract_version: &'static str,
    pub backend: &'static str,
    pub precision: &'static str,
    pub particle_representation: &'static str,
    pub momentum_interpretation: &'static str,
    pub source_charge_interpretation: &'static str,
    pub response_weight_policy: &'static str,
    pub physical_model: &'static str,
    pub numerical_method: &'static str,
    pub boundary_condition: &'static str,
    pub limitations: [&'static str; 7],
}

#[derive(Debug, Clone, PartialEq)]
pub struct ElectrostaticPicRunnerOutcomeV1 {
    pub particles: ParticleBatch,
    pub weights: Vec<f64>,
    pub initial_representative_momentum_rates_kg_m_per_s2: Vec<[f64; 3]>,
    pub diagnostics: ElectrostaticPicRunnerDiagnosticsV1,
    pub metadata: ElectrostaticPicRunnerMetadataV1,
}

#[derive(Debug, Clone)]
struct MeshAggregates {
    force_evaluations: u64,
    total_v_cycles: u64,
    maximum_v_cycles: usize,
    maximum_charge_error_c: f64,
    maximum_residual_rms: f64,
    maximum_residual_linf: f64,
    maximum_normalized_residual: f64,
    maximum_gauss_residual_c: f64,
    maximum_boundary_field: f64,
}

impl MeshAggregates {
    fn new() -> Self {
        Self {
            force_evaluations: 0,
            total_v_cycles: 0,
            maximum_v_cycles: 0,
            maximum_charge_error_c: 0.0,
            maximum_residual_rms: 0.0,
            maximum_residual_linf: 0.0,
            maximum_normalized_residual: 0.0,
            maximum_gauss_residual_c: 0.0,
            maximum_boundary_field: 0.0,
        }
    }

    fn observe(&mut self, mesh: &ElectrostaticPicMeshOutcomeV1) -> Result<(), SimulationError> {
        self.force_evaluations = self.force_evaluations.checked_add(1).ok_or_else(|| {
            SimulationError::NumericalFailure(
                "electrostatic PIC force-evaluation count overflow".to_owned(),
            )
        })?;
        self.total_v_cycles = self
            .total_v_cycles
            .checked_add(mesh.diagnostics.poisson.v_cycle_count as u64)
            .ok_or_else(|| {
                SimulationError::NumericalFailure(
                    "electrostatic PIC V-cycle count overflow".to_owned(),
                )
            })?;
        self.maximum_v_cycles = self
            .maximum_v_cycles
            .max(mesh.diagnostics.poisson.v_cycle_count);
        self.maximum_charge_error_c = self
            .maximum_charge_error_c
            .max(mesh.diagnostics.absolute_charge_deposition_error_c);
        self.maximum_residual_rms = self
            .maximum_residual_rms
            .max(mesh.diagnostics.poisson.residual_rms_c_per_m3);
        self.maximum_residual_linf = self
            .maximum_residual_linf
            .max(mesh.diagnostics.poisson.residual_linf_c_per_m3);
        self.maximum_normalized_residual = self
            .maximum_normalized_residual
            .max(mesh.diagnostics.poisson.normalized_residual_rms);
        self.maximum_gauss_residual_c = self
            .maximum_gauss_residual_c
            .max(mesh.diagnostics.gauss_flux_charge_residual_c.abs());
        self.maximum_boundary_field = self.maximum_boundary_field.max(
            mesh.diagnostics
                .maximum_boundary_normal_electric_field_v_per_m,
        );
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
struct StateDiagnostics {
    kinetic_j: f64,
    mesh_energy_j: f64,
    total_j: f64,
    weighted_momentum: [f64; 3],
}

fn checked_add(total: &mut f64, value: f64, context: &str) -> Result<(), SimulationError> {
    *total += value;
    if !total.is_finite() {
        return Err(SimulationError::NumericalFailure(format!(
            "electrostatic PIC runner {context} accumulation became non-finite"
        )));
    }
    Ok(())
}

fn positions_aos(particles: &ParticleBatch) -> Result<Vec<[f64; 3]>, SimulationError> {
    let mut positions = Vec::new();
    positions
        .try_reserve_exact(particles.len())
        .map_err(|error| {
            SimulationError::BackendFailure(format!(
                "electrostatic PIC runner could not allocate {} particle positions: {error}",
                particles.len()
            ))
        })?;
    for index in 0..particles.len() {
        positions.push([particles.x[index], particles.y[index], particles.z[index]]);
    }
    Ok(positions)
}

fn evaluate_mesh(
    particles: &ParticleBatch,
    weights: &[f64],
    config: ElectrostaticPicRunnerConfigV1,
    aggregates: &mut MeshAggregates,
) -> Result<ElectrostaticPicMeshOutcomeV1, SimulationError> {
    let positions = positions_aos(particles)?;
    let mesh = run_electrostatic_pic_mesh_cpu_v1(
        config.mesh,
        &positions,
        weights,
        config.base_charge_c,
        config.poisson,
    )?;
    aggregates.observe(&mesh)?;
    Ok(mesh)
}

fn evaluate_mesh_with_context(
    particles: &ParticleBatch,
    weights: &[f64],
    config: ElectrostaticPicRunnerConfigV1,
    aggregates: &mut MeshAggregates,
    step: u64,
    stage: &str,
) -> Result<ElectrostaticPicMeshOutcomeV1, SimulationError> {
    evaluate_mesh(particles, weights, config, aggregates).map_err(|error| match error {
        SimulationError::InvalidInput(message) => SimulationError::InvalidInput(format!(
            "electrostatic PIC runner mesh evaluation failed at step {step}, stage {stage}: {message}"
        )),
        SimulationError::BackendUnavailable(message) => SimulationError::BackendUnavailable(
            format!("electrostatic PIC runner mesh evaluation failed at step {step}, stage {stage}: {message}"),
        ),
        SimulationError::BackendFailure(message) => SimulationError::BackendFailure(format!(
            "electrostatic PIC runner mesh evaluation failed at step {step}, stage {stage}: {message}"
        )),
        SimulationError::NumericalFailure(message) => SimulationError::NumericalFailure(format!(
            "electrostatic PIC runner mesh evaluation failed at step {step}, stage {stage}: {message}"
        )),
    })
}

fn represented_kinetic_energy(
    particles: &ParticleBatch,
    weights: &[f64],
    mass_kg: f64,
) -> Result<f64, SimulationError> {
    let momentum_scale = mass_kg * SPEED_OF_LIGHT_M_PER_S;
    let rest_energy = momentum_scale * SPEED_OF_LIGHT_M_PER_S;
    let mut total = 0.0;
    for (index, weight) in weights.iter().enumerate() {
        let sx = particles.px[index] / momentum_scale;
        let sy = particles.py[index] / momentum_scale;
        let sz = particles.pz[index] / momentum_scale;
        if !sx.is_finite() || !sy.is_finite() || !sz.is_finite() {
            return Err(SimulationError::NumericalFailure(format!(
                "electrostatic PIC runner scaled momentum is not representable for marker {index}"
            )));
        }
        let scaled_norm = sx.hypot(sy).hypot(sz);
        let gamma = 1.0_f64.hypot(scaled_norm);
        let kinetic = rest_energy * scaled_norm * (scaled_norm / (gamma + 1.0));
        checked_add(&mut total, *weight * kinetic, "represented kinetic energy")?;
    }
    Ok(total)
}

fn weighted_momentum(
    particles: &ParticleBatch,
    weights: &[f64],
) -> Result<[f64; 3], SimulationError> {
    let mut total = [0.0; 3];
    for (index, weight) in weights.iter().enumerate() {
        for (axis, momentum) in [
            particles.px[index],
            particles.py[index],
            particles.pz[index],
        ]
        .into_iter()
        .enumerate()
        {
            checked_add(&mut total[axis], *weight * momentum, "weighted momentum")?;
        }
    }
    Ok(total)
}

fn mesh_energy(
    mesh: &ElectrostaticPicMeshOutcomeV1,
    cell_volume_m3: f64,
) -> Result<f64, SimulationError> {
    let mut sum = 0.0;
    for (rho, phi) in mesh.charge_density_c_per_m3.iter().zip(&mesh.potential_v) {
        checked_add(&mut sum, rho * phi, "mesh rho-phi energy")?;
    }
    let energy = 0.5 * cell_volume_m3 * sum;
    if !energy.is_finite() {
        return Err(SimulationError::NumericalFailure(
            "electrostatic PIC mesh energy is not representable".to_owned(),
        ));
    }
    Ok(energy)
}

fn state_diagnostics(
    particles: &ParticleBatch,
    weights: &[f64],
    mesh: &ElectrostaticPicMeshOutcomeV1,
    config: ElectrostaticPicRunnerConfigV1,
) -> Result<StateDiagnostics, SimulationError> {
    let kinetic_j = represented_kinetic_energy(particles, weights, config.base_mass_kg)?;
    let mesh_energy_j = mesh_energy(mesh, config.mesh.cell_volume_m3()?)?;
    let total_j = kinetic_j + mesh_energy_j;
    if !total_j.is_finite() {
        return Err(SimulationError::NumericalFailure(
            "electrostatic PIC total diagnostic energy became non-finite".to_owned(),
        ));
    }
    Ok(StateDiagnostics {
        kinetic_j,
        mesh_energy_j,
        total_j,
        weighted_momentum: weighted_momentum(particles, weights)?,
    })
}

fn momentum_drift_norm(initial: [f64; 3], final_value: [f64; 3]) -> f64 {
    (final_value[0] - initial[0])
        .hypot(final_value[1] - initial[1])
        .hypot(final_value[2] - initial[2])
}

fn representative_velocity(
    momentum: [f64; 3],
    mass_kg: f64,
    marker: usize,
) -> Result<[f64; 3], SimulationError> {
    let momentum_scale = mass_kg * SPEED_OF_LIGHT_M_PER_S;
    let scaled = momentum.map(|value| value / momentum_scale);
    if scaled.iter().any(|value| !value.is_finite()) {
        return Err(SimulationError::NumericalFailure(format!(
            "electrostatic PIC scaled momentum is not representable for marker {marker}"
        )));
    }
    let gamma = 1.0_f64.hypot(scaled[0].hypot(scaled[1]).hypot(scaled[2]));
    let velocity = scaled.map(|value| SPEED_OF_LIGHT_M_PER_S * (value / gamma));
    if velocity.iter().any(|value| !value.is_finite()) {
        return Err(SimulationError::NumericalFailure(format!(
            "electrostatic PIC relativistic velocity became non-finite for marker {marker}"
        )));
    }
    Ok(velocity)
}

fn apply_half_kick(
    particles: &mut ParticleBatch,
    fields: &[[f64; 3]],
    config: ElectrostaticPicRunnerConfigV1,
    step: u64,
    stage: &str,
) -> Result<(), SimulationError> {
    let half_dt = 0.5 * config.dt_s;
    for (index, field) in fields.iter().enumerate() {
        let mut momentum = [
            particles.px[index],
            particles.py[index],
            particles.pz[index],
        ];
        for axis in 0..3 {
            let force = config.base_charge_c * field[axis];
            if !force.is_finite() || (field[axis] != 0.0 && force == 0.0) {
                return Err(SimulationError::NumericalFailure(format!(
                    "electrostatic PIC mesh force became unrepresentable for marker {index}, axis {axis}, step {step}, stage {stage}"
                )));
            }
            let impulse = half_dt * force;
            if !impulse.is_finite() || (force != 0.0 && impulse == 0.0) {
                return Err(SimulationError::NumericalFailure(format!(
                    "electrostatic PIC kick impulse became unrepresentable for marker {index}, axis {axis}, step {step}, stage {stage}"
                )));
            }
            let previous = momentum[axis];
            momentum[axis] += impulse;
            if !momentum[axis].is_finite() {
                return Err(SimulationError::NumericalFailure(format!(
                    "electrostatic PIC momentum became non-finite for marker {index}, axis {axis}, step {step}, stage {stage}"
                )));
            }
            if impulse != 0.0 && momentum[axis] == previous {
                return Err(SimulationError::NumericalFailure(format!(
                    "electrostatic PIC nonzero kick impulse disappeared in momentum addition for marker {index}, axis {axis}, step {step}, stage {stage}"
                )));
            }
        }
        particles.px[index] = momentum[0];
        particles.py[index] = momentum[1];
        particles.pz[index] = momentum[2];
    }
    Ok(())
}

fn representative_momentum_rates(
    fields: &[[f64; 3]],
    base_charge_c: f64,
) -> Result<Vec<[f64; 3]>, SimulationError> {
    let mut rates = Vec::new();
    rates.try_reserve_exact(fields.len()).map_err(|error| {
        SimulationError::BackendFailure(format!(
            "electrostatic PIC runner could not allocate {} representative momentum rates: {error}",
            fields.len()
        ))
    })?;
    for (marker, field) in fields.iter().enumerate() {
        let rate = field.map(|component| component * base_charge_c);
        if rate
            .iter()
            .zip(field)
            .any(|(value, source)| !value.is_finite() || (*source != 0.0 && *value == 0.0))
        {
            return Err(SimulationError::NumericalFailure(format!(
                "electrostatic PIC initial representative momentum rate is not representable for marker {marker}"
            )));
        }
        rates.push(rate);
    }
    Ok(rates)
}

fn drift(
    particles: &mut ParticleBatch,
    config: ElectrostaticPicRunnerConfigV1,
    step: u64,
) -> Result<(), SimulationError> {
    for index in 0..particles.len() {
        let velocity = representative_velocity(
            [
                particles.px[index],
                particles.py[index],
                particles.pz[index],
            ],
            config.base_mass_kg,
            index,
        )?;
        for (axis, component_velocity) in velocity.into_iter().enumerate() {
            let position = match axis {
                0 => &mut particles.x[index],
                1 => &mut particles.y[index],
                _ => &mut particles.z[index],
            };
            let displacement = config.dt_s * component_velocity;
            if !displacement.is_finite() || (component_velocity != 0.0 && displacement == 0.0) {
                return Err(SimulationError::NumericalFailure(format!(
                    "electrostatic PIC drift displacement became unrepresentable for marker {index}, axis {axis}, step {step}"
                )));
            }
            let previous = *position;
            *position += displacement;
            if !position.is_finite() {
                return Err(SimulationError::NumericalFailure(format!(
                    "electrostatic PIC position became non-finite for marker {index}, axis {axis}, step {step}"
                )));
            }
            if displacement != 0.0 && *position == previous {
                return Err(SimulationError::NumericalFailure(format!(
                    "electrostatic PIC nonzero drift displacement disappeared in position addition for marker {index}, axis {axis}, step {step}"
                )));
            }
        }
    }
    Ok(())
}

fn metadata() -> ElectrostaticPicRunnerMetadataV1 {
    ElectrostaticPicRunnerMetadataV1 {
        contract_version: ELECTROSTATIC_PIC_WEIGHTED_KDK_CPU_V1,
        backend: "cpu",
        precision: "float64",
        particle_representation: "explicit_weighted_cic_markers",
        momentum_interpretation: "representative_one_physical_particle_mechanical_momentum",
        source_charge_interpretation: "marker_source_charge_equals_weight_times_base_charge",
        response_weight_policy: "target_weight_cancels_dp_dt_equals_base_charge_times_gathered_electric_field",
        physical_model: "instantaneous_lab_frame_electrostatic_self_field_in_a_grounded_rectangular_box",
        numerical_method: "relativistic_second_order_kick_drift_kick_with_complete_cic_poisson_gather_at_each_force_state",
        boundary_condition: "homogeneous_dirichlet_grounded_rectangular_box",
        limitations: [
            "grounded-box image response and numerical self-force are not subtracted",
            "mesh diagnostic energy includes CIC self and grounded-boundary energy and is not an exactly conserved discrete Hamiltonian claim",
            "self-field only; no external fields, geometry events, collisions, or materials",
            "electrostatic only; no magnetic self-field, retardation, radiation, current deposition, or full Maxwell solve",
            "CPU FP64 internal research slice only; no CUDA, public dispatch, or production scaling claim",
            "finite synchronized cohort only; no continuous-window or steady-beam reinterpretation",
            "weighted total momentum is observational, not conserved; grounded boundaries exchange momentum",
        ],
    }
}

/// Run the internal CPU FP64 weighted electrostatic PIC KDK slice.
pub fn run_electrostatic_pic_weighted_kdk_cpu_v1(
    mut particles: ParticleBatch,
    weights: Vec<f64>,
    config: ElectrostaticPicRunnerConfigV1,
) -> Result<ElectrostaticPicRunnerOutcomeV1, SimulationError> {
    particles.validate()?;
    config.validate(particles.len(), &weights)?;
    let marker_count = particles.len();
    let (expected_force_evaluations, vertex_contributions) =
        expected_work_counts(marker_count, config.steps)?;

    let mut weight_sum = 0.0;
    for weight in &weights {
        checked_add(&mut weight_sum, *weight, "weight sum")?;
    }
    let represented_charge = config.base_charge_c * weight_sum;
    let represented_mass = config.base_mass_kg * weight_sum;
    if !represented_charge.is_finite()
        || represented_charge == 0.0
        || !represented_mass.is_finite()
        || represented_mass <= 0.0
    {
        return Err(SimulationError::NumericalFailure(
            "electrostatic PIC represented charge/mass is not finite and non-zero representable"
                .to_owned(),
        ));
    }

    let mut aggregates = MeshAggregates::new();
    let mut mesh = evaluate_mesh_with_context(
        &particles,
        &weights,
        config,
        &mut aggregates,
        0,
        "initial_force",
    )?;
    let initial_rates =
        representative_momentum_rates(&mesh.gathered_electric_field_v_per_m, config.base_charge_c)?;
    let initial = state_diagnostics(&particles, &weights, &mesh, config)?;
    let energy_scale = initial.kinetic_j.abs() + initial.mesh_energy_j.abs();
    let mut maximum_energy_drift = 0.0_f64;
    let mut maximum_relative_energy_drift = 0.0_f64;
    let mut final_state = initial;

    for step in 0..config.steps {
        apply_half_kick(
            &mut particles,
            &mesh.gathered_electric_field_v_per_m,
            config,
            step,
            "initial_half_kick",
        )?;
        drift(&mut particles, config, step)?;
        mesh = evaluate_mesh_with_context(
            &particles,
            &weights,
            config,
            &mut aggregates,
            step,
            "post_drift_force",
        )?;
        apply_half_kick(
            &mut particles,
            &mesh.gathered_electric_field_v_per_m,
            config,
            step,
            "final_half_kick",
        )?;
        final_state = state_diagnostics(&particles, &weights, &mesh, config)?;
        let drift = (final_state.total_j - initial.total_j).abs();
        maximum_energy_drift = maximum_energy_drift.max(drift);
        let relative = if energy_scale == 0.0 {
            if drift == 0.0 {
                0.0
            } else {
                f64::INFINITY
            }
        } else {
            drift / energy_scale
        };
        if !relative.is_finite() {
            return Err(SimulationError::NumericalFailure(
                "electrostatic PIC relative energy drift is not finite".to_owned(),
            ));
        }
        maximum_relative_energy_drift = maximum_relative_energy_drift.max(relative);
    }

    if aggregates.force_evaluations != expected_force_evaluations {
        return Err(SimulationError::NumericalFailure(format!(
            "electrostatic PIC force-evaluation count {} does not equal expected {expected_force_evaluations}",
            aggregates.force_evaluations
        )));
    }
    let endpoint_energy_drift = (final_state.total_j - initial.total_j).abs();
    let endpoint_relative_energy_drift = if energy_scale == 0.0 {
        if endpoint_energy_drift == 0.0 {
            0.0
        } else {
            f64::INFINITY
        }
    } else {
        endpoint_energy_drift / energy_scale
    };
    let momentum_drift =
        momentum_drift_norm(initial.weighted_momentum, final_state.weighted_momentum);
    if !endpoint_relative_energy_drift.is_finite() || !momentum_drift.is_finite() {
        return Err(SimulationError::NumericalFailure(
            "electrostatic PIC terminal diagnostics became non-finite".to_owned(),
        ));
    }

    Ok(ElectrostaticPicRunnerOutcomeV1 {
        particles,
        weights,
        initial_representative_momentum_rates_kg_m_per_s2: initial_rates,
        diagnostics: ElectrostaticPicRunnerDiagnosticsV1 {
            marker_count,
            represented_physical_particle_count: weight_sum,
            represented_total_charge_c: represented_charge,
            represented_total_rest_mass_kg: represented_mass,
            simulated_time_s: config.dt_s * config.steps as f64,
            force_evaluation_count: expected_force_evaluations,
            charge_deposition_count: expected_force_evaluations,
            field_gather_count: expected_force_evaluations,
            poisson_solve_count: expected_force_evaluations,
            synchronized_energy_sample_count: expected_force_evaluations,
            cic_deposit_vertex_contribution_count: vertex_contributions,
            cic_gather_vertex_contribution_count: vertex_contributions,
            total_poisson_v_cycles: aggregates.total_v_cycles,
            maximum_poisson_v_cycles: aggregates.maximum_v_cycles,
            maximum_absolute_charge_deposition_error_c: aggregates.maximum_charge_error_c,
            maximum_poisson_residual_rms_c_per_m3: aggregates.maximum_residual_rms,
            maximum_poisson_residual_linf_c_per_m3: aggregates.maximum_residual_linf,
            maximum_normalized_poisson_residual_rms: aggregates.maximum_normalized_residual,
            maximum_absolute_gauss_flux_charge_residual_c: aggregates.maximum_gauss_residual_c,
            maximum_boundary_normal_electric_field_v_per_m: aggregates.maximum_boundary_field,
            initial_represented_kinetic_energy_j: initial.kinetic_j,
            final_represented_kinetic_energy_j: final_state.kinetic_j,
            initial_mesh_electrostatic_energy_j: initial.mesh_energy_j,
            final_mesh_electrostatic_energy_j: final_state.mesh_energy_j,
            initial_total_diagnostic_energy_j: initial.total_j,
            final_total_diagnostic_energy_j: final_state.total_j,
            absolute_endpoint_total_diagnostic_energy_drift_j: endpoint_energy_drift,
            relative_endpoint_total_diagnostic_energy_drift: endpoint_relative_energy_drift,
            maximum_absolute_total_diagnostic_energy_drift_j: maximum_energy_drift,
            maximum_relative_total_diagnostic_energy_drift: maximum_relative_energy_drift,
            initial_weighted_total_momentum_kg_m_per_s: initial.weighted_momentum,
            final_weighted_total_momentum_kg_m_per_s: final_state.weighted_momentum,
            absolute_weighted_total_momentum_drift_kg_m_per_s: momentum_drift,
            all_outputs_finite: true,
        },
        metadata: metadata(),
    })
}
