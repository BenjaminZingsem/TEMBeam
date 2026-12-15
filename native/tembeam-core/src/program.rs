//! Versioned fused static-field programs.
//!
//! Program ABI v1 deliberately starts with the field combination already
//! backed by independently validated native kernels: one uniform E/B sum and
//! one or more source-free Glaser magnetic expansions.  The descriptor is
//! typed and versioned so later field opcodes can extend this execution path
//! without changing its particle-state contract.

use crate::core::{
    boris_momentum_update, boris_momentum_update_f32, capture_diagnostic_inputs, checked_f32,
    checked_nonzero_f32, finish_diagnostics, higuera_cary_momentum_update,
    higuera_cary_momentum_update_f32, quantize_uniform_fields_to_f32, quantize_vector_to_f32,
    velocity, velocity_f32, Backend, F32Config, F32GlaserField, F32ParticleBatch,
    GlaserMagneticField, Integrator, ParticleBatch, Precision, RunMetadata, SimulationConfig,
    SimulationError, SimulationOutcome, UniformFields,
};
use crate::map::validate_remainder;

pub const STATIC_FIELD_PROGRAM_ABI_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq)]
pub struct StaticFieldProgram {
    pub abi_version: u32,
    pub uniform: UniformFields,
    pub glaser_fields: Vec<GlaserMagneticField>,
}

impl StaticFieldProgram {
    pub fn new(uniform: UniformFields, glaser_fields: Vec<GlaserMagneticField>) -> Self {
        Self {
            abi_version: STATIC_FIELD_PROGRAM_ABI_VERSION,
            uniform,
            glaser_fields,
        }
    }

    pub fn validate(&self) -> Result<(), SimulationError> {
        if self.abi_version != STATIC_FIELD_PROGRAM_ABI_VERSION {
            return Err(SimulationError::InvalidInput(format!(
                "unsupported static field program ABI version {}; expected {}",
                self.abi_version, STATIC_FIELD_PROGRAM_ABI_VERSION
            )));
        }
        self.uniform.validate()?;
        if self.glaser_fields.is_empty() {
            return Err(SimulationError::InvalidInput(
                "static field program v1 requires at least one Glaser field; use the uniform entry point for a uniform-only scene"
                    .to_owned(),
            ));
        }
        for (index, field) in self.glaser_fields.iter().enumerate() {
            field.validate().map_err(|error| {
                SimulationError::InvalidInput(format!(
                    "static field program Glaser field {index} is invalid: {error}"
                ))
            })?;
        }
        Ok(())
    }

    pub fn field_count(&self) -> usize {
        1 + self.glaser_fields.len()
    }

    fn ensure_position_valid(
        &self,
        position_m: [f64; 3],
        particle_index: usize,
        sample: &str,
    ) -> Result<(), SimulationError> {
        for (field_index, field) in self.glaser_fields.iter().copied().enumerate() {
            if !field.contains(position_m) {
                return Err(SimulationError::InvalidInput(format!(
                    "particle {particle_index} {sample} position [{:.17e}, {:.17e}, {:.17e}] m is outside Glaser field {field_index} validity radius/global-z interval",
                    position_m[0], position_m[1], position_m[2]
                )));
            }
        }
        Ok(())
    }

    fn sample_fields(
        &self,
        position_m: [f64; 3],
        quantize_fields_to_f32: bool,
    ) -> Result<UniformFields, SimulationError> {
        let uniform = if quantize_fields_to_f32 {
            quantize_uniform_fields_to_f32(self.uniform)?
        } else {
            self.uniform
        };
        let mut magnetic_t = uniform.magnetic_t;
        for field in self.glaser_fields.iter().copied() {
            let mut sample = field.magnetic_t(position_m)?;
            if quantize_fields_to_f32 {
                sample = quantize_vector_to_f32("sampled program Glaser magnetic field", sample)?;
            }
            for component in 0..3 {
                magnetic_t[component] += sample[component];
            }
        }
        if magnetic_t.iter().any(|value| !value.is_finite()) {
            return Err(SimulationError::NumericalFailure(
                "static field program superposition produced a non-finite magnetic component"
                    .to_owned(),
            ));
        }
        Ok(UniformFields {
            electric_v_per_m: uniform.electric_v_per_m,
            magnetic_t,
        })
    }
}

pub fn run_static_field_program_cpu_with_precision(
    particles: ParticleBatch,
    program: StaticFieldProgram,
    config: SimulationConfig,
    integrator: Integrator,
    precision: Precision,
) -> Result<SimulationOutcome, SimulationError> {
    run_static_field_program_cpu_with_remainder(
        particles, program, config, 0.0, integrator, precision,
    )
}

pub fn run_static_field_program_cpu_with_remainder(
    mut particles: ParticleBatch,
    program: StaticFieldProgram,
    config: SimulationConfig,
    remainder_dt_s: f64,
    integrator: Integrator,
    precision: Precision,
) -> Result<SimulationOutcome, SimulationError> {
    particles.validate()?;
    program.validate()?;
    config.validate()?;
    validate_remainder(config.dt_s, remainder_dt_s)?;
    for index in 0..particles.len() {
        program.ensure_position_valid(
            [particles.x[index], particles.y[index], particles.z[index]],
            index,
            "initial",
        )?;
    }

    let diagnostic_inputs = capture_diagnostic_inputs(&particles, config.mass_kg);
    let quantize_fields_to_f32 = precision == Precision::MixedFloat32Fields;
    if precision == Precision::Float32 {
        particles = advance_program_f32(particles, &program, config, remainder_dt_s, integrator)?;
    } else {
        advance_program_f64(
            &mut particles,
            &program,
            config,
            remainder_dt_s,
            integrator,
            quantize_fields_to_f32,
        )?;
    }

    let mut diagnostics =
        finish_diagnostics(&particles, diagnostic_inputs, program.uniform, config)?;
    if remainder_dt_s > 0.0 {
        diagnostics.steps += 1;
        diagnostics.simulated_time_s += remainder_dt_s;
    }
    let mut approximations = vec![
        "static field program ABI v1 supports deterministic uniform plus Glaser superposition"
            .to_owned(),
        "each Glaser opcode uses a third-order near-axis expansion and hard validity domain"
            .to_owned(),
    ];
    match precision {
        Precision::Float64 => {}
        Precision::MixedFloat32Fields => approximations.push(
            "each uniform and Glaser field contribution is rounded float64-to-float32-to-float64 before deterministic float64 superposition"
                .to_owned(),
        ),
        Precision::Float32 => approximations.push(
            "boundary state, field parameters, charge, mass, and step sizes are rounded to float32; hard validity checks and diagnostics use float64"
                .to_owned(),
        ),
    }
    Ok(SimulationOutcome {
        particles,
        diagnostics,
        metadata: RunMetadata {
            backend_requested: "cpu".to_owned(),
            backend_used: match precision {
                Precision::Float64 => Backend::CpuF64,
                Precision::MixedFloat32Fields => Backend::CpuMixedFloat32Fields,
                Precision::Float32 => Backend::CpuF32,
            },
            precision: precision.as_str(),
            state_precision: precision.state_precision(),
            field_precision: precision.field_precision(),
            diagnostics_precision: "float64",
            precision_contract: precision.precision_contract(),
            integrator,
            physical_model:
                "relativistic Lorentz force in a fused static uniform/Glaser field program",
            numerical_method: match integrator {
                Integrator::Boris => "predicted-position midpoint field-program sampling with relativistic Boris momentum rotation and trapezoidal position drift",
                Integrator::HigueraCary => "predicted-position midpoint field-program sampling with Higuera-Cary relativistic momentum rotation and trapezoidal position drift",
            },
            state_time_centering: "synchronized position and mechanical momentum",
            field_representation:
                "static field program ABI v1: uniform SI E/B plus ordered Glaser magnetic opcodes",
            deterministic: true,
            approximations,
            selection_reason: format!(
                "CPU {} fused static field program selected for {} ordered fields ({} Glaser opcodes, remainder_dt_s={remainder_dt_s:.17e})",
                precision.as_str(),
                program.field_count(),
                program.glaser_fields.len()
            ),
        },
    })
}

fn total_steps(full_steps: u64, remainder_dt_s: f64) -> Result<u64, SimulationError> {
    full_steps
        .checked_add(u64::from(remainder_dt_s > 0.0))
        .ok_or_else(|| SimulationError::InvalidInput("step count overflows u64".to_owned()))
}

fn advance_program_f64(
    particles: &mut ParticleBatch,
    program: &StaticFieldProgram,
    config: SimulationConfig,
    remainder_dt_s: f64,
    integrator: Integrator,
    quantize_fields_to_f32: bool,
) -> Result<(), SimulationError> {
    for step in 0..total_steps(config.steps, remainder_dt_s)? {
        let dt_s = if step == config.steps {
            remainder_dt_s
        } else {
            config.dt_s
        };
        let magnetic_rotation_prefactor = config.charge_c * dt_s / (2.0 * config.mass_kg);
        for index in 0..particles.len() {
            let old_position = [particles.x[index], particles.y[index], particles.z[index]];
            let old_momentum = [
                particles.px[index],
                particles.py[index],
                particles.pz[index],
            ];
            let old_velocity = velocity(old_momentum, config.mass_kg);
            let predicted_midpoint = [
                old_position[0] + 0.5 * dt_s * old_velocity[0],
                old_position[1] + 0.5 * dt_s * old_velocity[1],
                old_position[2] + 0.5 * dt_s * old_velocity[2],
            ];
            program.ensure_position_valid(predicted_midpoint, index, "predicted midpoint")?;
            let fields = program.sample_fields(predicted_midpoint, quantize_fields_to_f32)?;
            let electric_half_impulse = [
                config.charge_c * fields.electric_v_per_m[0] * dt_s * 0.5,
                config.charge_c * fields.electric_v_per_m[1] * dt_s * 0.5,
                config.charge_c * fields.electric_v_per_m[2] * dt_s * 0.5,
            ];
            let new_momentum = match integrator {
                Integrator::Boris => boris_momentum_update(
                    old_momentum,
                    electric_half_impulse,
                    fields.magnetic_t,
                    magnetic_rotation_prefactor,
                    config.mass_kg,
                ),
                Integrator::HigueraCary => higuera_cary_momentum_update(
                    old_momentum,
                    electric_half_impulse,
                    fields.magnetic_t,
                    magnetic_rotation_prefactor,
                    config.mass_kg,
                ),
            };
            let new_velocity = velocity(new_momentum, config.mass_kg);
            let new_position = [
                old_position[0] + 0.5 * dt_s * (old_velocity[0] + new_velocity[0]),
                old_position[1] + 0.5 * dt_s * (old_velocity[1] + new_velocity[1]),
                old_position[2] + 0.5 * dt_s * (old_velocity[2] + new_velocity[2]),
            ];
            program
                .ensure_position_valid(new_position, index, "returned state")
                .map_err(|error| {
                    SimulationError::InvalidInput(format!(
                        "particle {index} left a static field program validity domain after step {step}: {error}"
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

fn advance_program_f32(
    particles: ParticleBatch,
    program: &StaticFieldProgram,
    config: SimulationConfig,
    remainder_dt_s: f64,
    integrator: Integrator,
) -> Result<ParticleBatch, SimulationError> {
    let mut state = F32ParticleBatch::from_f64(&particles)?;
    let f32_config = F32Config::from_f64(config)?;
    let uniform_electric = [
        checked_f32(
            "program uniform electric x",
            program.uniform.electric_v_per_m[0],
        )?,
        checked_f32(
            "program uniform electric y",
            program.uniform.electric_v_per_m[1],
        )?,
        checked_f32(
            "program uniform electric z",
            program.uniform.electric_v_per_m[2],
        )?,
    ];
    let uniform_magnetic = [
        checked_f32("program uniform magnetic x", program.uniform.magnetic_t[0])?,
        checked_f32("program uniform magnetic y", program.uniform.magnetic_t[1])?,
        checked_f32("program uniform magnetic z", program.uniform.magnetic_t[2])?,
    ];
    let glaser_fields = program
        .glaser_fields
        .iter()
        .copied()
        .map(F32GlaserField::from_f64)
        .collect::<Result<Vec<_>, _>>()?;
    let remainder_f32 = if remainder_dt_s > 0.0 {
        checked_nonzero_f32("remainder_dt_s", remainder_dt_s)?
    } else {
        0.0
    };
    for step in 0..total_steps(f32_config.steps, remainder_dt_s)? {
        let dt_s = if step == f32_config.steps {
            remainder_f32
        } else {
            f32_config.dt_s
        };
        let magnetic_rotation_prefactor =
            f32_config.charge_c * dt_s / (2.0_f32 * f32_config.mass_kg);
        let electric_half_impulse = [
            f32_config.charge_c * uniform_electric[0] * dt_s * 0.5_f32,
            f32_config.charge_c * uniform_electric[1] * dt_s * 0.5_f32,
            f32_config.charge_c * uniform_electric[2] * dt_s * 0.5_f32,
        ];
        for index in 0..state.len() {
            let old_position = [state.x[index], state.y[index], state.z[index]];
            let old_momentum = [state.px[index], state.py[index], state.pz[index]];
            let old_velocity = velocity_f32(old_momentum, f32_config.mass_kg);
            let predicted_midpoint = [
                old_position[0] + 0.5_f32 * dt_s * old_velocity[0],
                old_position[1] + 0.5_f32 * dt_s * old_velocity[1],
                old_position[2] + 0.5_f32 * dt_s * old_velocity[2],
            ];
            program.ensure_position_valid(
                predicted_midpoint.map(f64::from),
                index,
                "float32 predicted midpoint",
            )?;
            let mut magnetic_t = uniform_magnetic;
            for field in glaser_fields.iter().copied() {
                let sample = field.magnetic_t(predicted_midpoint)?;
                for component in 0..3 {
                    magnetic_t[component] += sample[component];
                }
            }
            if magnetic_t.iter().any(|value| !value.is_finite()) {
                return Err(SimulationError::NumericalFailure(
                    "float32 static field program superposition produced a non-finite magnetic component"
                        .to_owned(),
                ));
            }
            let new_momentum = match integrator {
                Integrator::Boris => boris_momentum_update_f32(
                    old_momentum,
                    electric_half_impulse,
                    magnetic_t,
                    magnetic_rotation_prefactor,
                    f32_config.mass_kg,
                ),
                Integrator::HigueraCary => higuera_cary_momentum_update_f32(
                    old_momentum,
                    electric_half_impulse,
                    magnetic_t,
                    magnetic_rotation_prefactor,
                    f32_config.mass_kg,
                ),
            };
            let new_velocity = velocity_f32(new_momentum, f32_config.mass_kg);
            let new_position = [
                old_position[0] + 0.5_f32 * dt_s * (old_velocity[0] + new_velocity[0]),
                old_position[1] + 0.5_f32 * dt_s * (old_velocity[1] + new_velocity[1]),
                old_position[2] + 0.5_f32 * dt_s * (old_velocity[2] + new_velocity[2]),
            ];
            program
                .ensure_position_valid(
                    new_position.map(f64::from),
                    index,
                    "float32 returned state",
                )
                .map_err(|error| {
                    SimulationError::InvalidInput(format!(
                        "particle {index} left a static field program validity domain after step {step}: {error}"
                    ))
                })?;
            state.px[index] = new_momentum[0];
            state.py[index] = new_momentum[1];
            state.pz[index] = new_momentum[2];
            state.x[index] = new_position[0];
            state.y[index] = new_position[1];
            state.z[index] = new_position[2];
        }
    }
    Ok(state.into_f64())
}
