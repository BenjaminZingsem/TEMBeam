//! CPU composition of placed static fields and imported electric phasor maps.
//!
//! This is deliberately an additive, stateless field/pusher API.  A caller
//! supplies the absolute midpoint time for each advance; particle clocks live
//! in the session layer rather than in this prepared field owner.

use crate::core::{Integrator, SimulationError, UniformFields};
use crate::phasor_map::{ElectricPhasorMapV1, PreparedElectricPhasorMapV1};
use crate::program_v3::StaticFieldProgramV3;
use crate::sha256::{hex, Sha256};

const ROTATION_TOLERANCE: f64 = 2.0e-15;

/// A proper active rigid transform from local coordinates into global ones.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RigidPlacementV1 {
    pub rotation_local_to_global: [[f64; 3]; 3],
    pub translation_global_m: [f64; 3],
}

impl RigidPlacementV1 {
    pub fn identity() -> Self {
        Self {
            rotation_local_to_global: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            translation_global_m: [0.0; 3],
        }
    }

    pub fn validate(&self) -> Result<(), SimulationError> {
        validate_rotation(self.rotation_local_to_global, "rigid placement")?;
        validate_vector(
            self.translation_global_m,
            "rigid placement translation_global_m",
        )
    }

    /// Convert a global position to this placement's local coordinates.
    pub fn to_local_position(
        &self,
        global_position_m: [f64; 3],
    ) -> Result<[f64; 3], SimulationError> {
        finite_vector(global_position_m, "global position")?;
        let mut displacement = [0.0; 3];
        for (axis, value) in displacement.iter_mut().enumerate() {
            *value = global_position_m[axis] - self.translation_global_m[axis];
            finite(*value, "global-to-local translation")?;
        }
        let mut local = [0.0; 3];
        for (axis, value) in local.iter_mut().enumerate() {
            *value = self.rotation_local_to_global[0][axis] * displacement[0]
                + self.rotation_local_to_global[1][axis] * displacement[1]
                + self.rotation_local_to_global[2][axis] * displacement[2];
            finite(*value, "global-to-local position transform")?;
        }
        Ok(local)
    }

    /// Rotate a local vector into the global Cartesian vector frame.
    pub fn to_global_vector(&self, local_vector: [f64; 3]) -> Result<[f64; 3], SimulationError> {
        finite_vector(local_vector, "local vector")?;
        let mut global = [0.0; 3];
        for (axis, value) in global.iter_mut().enumerate() {
            *value = self.rotation_local_to_global[axis][0] * local_vector[0]
                + self.rotation_local_to_global[axis][1] * local_vector[1]
                + self.rotation_local_to_global[axis][2] * local_vector[2];
            finite(*value, "local-to-global vector transform")?;
        }
        Ok(global)
    }
}

/// A static-program descriptor placed independently in the global frame.
#[derive(Debug, Clone, PartialEq)]
pub struct PlacedStaticFieldProgramV1 {
    pub program: StaticFieldProgramV3,
    pub placement: RigidPlacementV1,
}

/// One additive time-dependent field contribution.
#[derive(Debug, Clone, PartialEq)]
pub enum TimeDependentFieldTermV1 {
    Static(PlacedStaticFieldProgramV1),
    /// Its electric vectors are already global, so this term is never rotated
    /// by a surrounding static placement.
    ElectricPhasorMap(ElectricPhasorMapV1),
}

/// Ordered CPU descriptor for static and time-dependent field superposition.
#[derive(Debug, Clone, PartialEq)]
pub struct TimeDependentFieldProgramV1 {
    pub terms: Vec<TimeDependentFieldTermV1>,
}

impl TimeDependentFieldProgramV1 {
    pub fn new(terms: Vec<TimeDependentFieldTermV1>) -> Self {
        Self { terms }
    }

    pub fn validate(&self) -> Result<(), SimulationError> {
        if self.terms.is_empty() {
            return Err(invalid(
                "time-dependent field program requires at least one term",
            ));
        }
        for (index, term) in self.terms.iter().enumerate() {
            match term {
                TimeDependentFieldTermV1::Static(placed) => {
                    placed.placement.validate().map_err(|error| {
                        invalid(format!(
                            "time-dependent static term {index} placement is invalid: {error}"
                        ))
                    })?;
                    placed.program.validate().map_err(|error| {
                        invalid(format!(
                            "time-dependent static term {index} program is invalid: {error}"
                        ))
                    })?;
                }
                TimeDependentFieldTermV1::ElectricPhasorMap(map) => {
                    map.validate().map_err(|error| {
                        invalid(format!(
                            "time-dependent phasor term {index} is invalid: {error}"
                        ))
                    })?
                }
            }
        }
        Ok(())
    }

    /// Numerical program identity, independent of backend and particle state.
    pub fn source_content_sha256(&self) -> Result<String, SimulationError> {
        self.validate()?;
        source_digest(self)
    }

    /// Validate and consume the descriptor for repeated CPU sampling.
    pub fn prepare(self) -> Result<PreparedCpuTimeDependentFieldProgramV1, SimulationError> {
        self.validate()?;
        let source_content_sha256 = source_digest(&self)?;
        let mut terms = Vec::with_capacity(self.terms.len());
        for term in self.terms {
            match term {
                TimeDependentFieldTermV1::Static(placed) => terms.push(PreparedTerm::Static {
                    program: placed.program,
                    placement: placed.placement,
                }),
                TimeDependentFieldTermV1::ElectricPhasorMap(map) => {
                    terms.push(PreparedTerm::ElectricPhasorMap(map.prepare()?))
                }
            }
        }
        Ok(PreparedCpuTimeDependentFieldProgramV1 {
            terms,
            source_content_sha256,
        })
    }
}

#[derive(Debug, Clone)]
enum PreparedTerm {
    Static {
        program: StaticFieldProgramV3,
        placement: RigidPlacementV1,
    },
    ElectricPhasorMap(PreparedElectricPhasorMapV1),
}

/// Immutable, structurally validated owner for repeated CPU field samples.
#[derive(Debug, Clone)]
pub struct PreparedCpuTimeDependentFieldProgramV1 {
    terms: Vec<PreparedTerm>,
    source_content_sha256: String,
}

impl PreparedCpuTimeDependentFieldProgramV1 {
    pub fn source_content_sha256(&self) -> &str {
        &self.source_content_sha256
    }

    /// Validate a global position against all placed static-domain contracts.
    /// Phasor-map support is intentionally not a domain constraint: outside a
    /// map it contributes exact zero.
    pub fn validate_position(&self, global_position_m: [f64; 3]) -> Result<(), SimulationError> {
        finite_vector(global_position_m, "time-dependent global position")?;
        for (index, term) in self.terms.iter().enumerate() {
            if let PreparedTerm::Static { program, placement } = term {
                let local = placement.to_local_position(global_position_m)?;
                program
                    .ensure_position_valid(local, 0, "time-dependent field sample")
                    .map_err(|error| {
                        invalid(format!(
                            "time-dependent static term {index} domain failure: {error}"
                        ))
                    })?;
            }
        }
        Ok(())
    }

    /// Sample all terms in declaration order at a global position and absolute time.
    pub fn sample(
        &self,
        global_position_m: [f64; 3],
        absolute_time_s: f64,
    ) -> Result<UniformFields, SimulationError> {
        self.validate_position(global_position_m)?;
        if !absolute_time_s.is_finite() {
            return Err(numerical(
                "time-dependent absolute sample time must be finite",
            ));
        }
        let mut electric = [0.0; 3];
        let mut magnetic = [0.0; 3];
        for term in &self.terms {
            let fields = match term {
                PreparedTerm::Static { program, placement } => {
                    let local = placement.to_local_position(global_position_m)?;
                    let local_fields = program.sample_fields_f64(local)?;
                    UniformFields {
                        electric_v_per_m: placement
                            .to_global_vector(local_fields.electric_v_per_m)?,
                        magnetic_t: placement.to_global_vector(local_fields.magnetic_t)?,
                    }
                }
                PreparedTerm::ElectricPhasorMap(map) => {
                    let (electric_v_per_m, magnetic_t) =
                        map.sample(global_position_m, absolute_time_s)?;
                    UniformFields {
                        electric_v_per_m,
                        magnetic_t,
                    }
                }
            };
            add_vector(
                &mut electric,
                fields.electric_v_per_m,
                "electric field superposition",
            )?;
            add_vector(
                &mut magnetic,
                fields.magnetic_t,
                "magnetic field superposition",
            )?;
        }
        Ok(UniformFields {
            electric_v_per_m: electric,
            magnetic_t: magnetic,
        })
    }
}

/// Returned state from one stateless, time-dependent particle advance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimeDependentStepV1 {
    pub position_m: [f64; 3],
    pub momentum_kg_m_per_s: [f64; 3],
    pub electric_work_j: f64,
}

/// Actual intermediate values from the CPU candidate, before any session
/// acceptance or terminal-event decision. Kept crate-private so diagnostics
/// observe the production arithmetic rather than reconstructing it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TimeDependentCandidateTraceV1 {
    pub step: TimeDependentStepV1,
    pub predicted_midpoint_m: [f64; 3],
    pub fields: UniformFields,
}

/// Advance one particle using the supplied absolute temporal midpoint.
#[allow(clippy::too_many_arguments)]
pub fn advance_time_dependent_particle_f64(
    program: &PreparedCpuTimeDependentFieldProgramV1,
    position_m: [f64; 3],
    momentum_kg_m_per_s: [f64; 3],
    charge_c: f64,
    mass_kg: f64,
    dt_s: f64,
    midpoint_time_s: f64,
    integrator: Integrator,
) -> Result<TimeDependentStepV1, SimulationError> {
    let step = advance_time_dependent_candidate_f64(
        program,
        position_m,
        momentum_kg_m_per_s,
        charge_c,
        mass_kg,
        dt_s,
        midpoint_time_s,
        integrator,
    )?;
    program.validate_position(step.position_m)?;
    Ok(step)
}

/// The session must validate the actual accepted endpoint after terminal chord
/// localization. All field sampling stages are validated here; this does not
/// permit sampling or extrapolating any static field outside its validity.
#[allow(clippy::too_many_arguments)]
pub(crate) fn advance_time_dependent_candidate_f64(
    program: &PreparedCpuTimeDependentFieldProgramV1,
    position_m: [f64; 3],
    momentum_kg_m_per_s: [f64; 3],
    charge_c: f64,
    mass_kg: f64,
    dt_s: f64,
    midpoint_time_s: f64,
    integrator: Integrator,
) -> Result<TimeDependentStepV1, SimulationError> {
    Ok(advance_time_dependent_candidate_traced_f64(
        program,
        position_m,
        momentum_kg_m_per_s,
        charge_c,
        mass_kg,
        dt_s,
        midpoint_time_s,
        integrator,
    )?
    .step)
}

/// Shared candidate arithmetic for production and stateless CPU trials.
#[allow(clippy::too_many_arguments)]
pub(crate) fn advance_time_dependent_candidate_traced_f64(
    program: &PreparedCpuTimeDependentFieldProgramV1,
    position_m: [f64; 3],
    momentum_kg_m_per_s: [f64; 3],
    charge_c: f64,
    mass_kg: f64,
    dt_s: f64,
    midpoint_time_s: f64,
    integrator: Integrator,
) -> Result<TimeDependentCandidateTraceV1, SimulationError> {
    validate_vector(position_m, "particle position")?;
    validate_vector(momentum_kg_m_per_s, "particle momentum")?;
    for (name, value) in [
        ("particle charge_c", charge_c),
        ("particle mass_kg", mass_kg),
        ("particle dt_s", dt_s),
        ("particle midpoint_time_s", midpoint_time_s),
    ] {
        if !value.is_finite() {
            return Err(invalid(format!("{name} must be finite")));
        }
    }
    if charge_c == 0.0 {
        return Err(invalid("particle charge_c must be non-zero"));
    }
    if mass_kg <= 0.0 {
        return Err(invalid("particle mass_kg must be greater than zero"));
    }
    if dt_s <= 0.0 {
        return Err(invalid("particle dt_s must be greater than zero"));
    }
    let mass_times_c = mass_kg * crate::core::SPEED_OF_LIGHT_M_PER_S;
    if !mass_times_c.is_finite() || mass_times_c == 0.0 {
        return Err(invalid(
            "particle mass_kg is outside the numerically representable range",
        ));
    }

    program.validate_position(position_m)?;
    let old_velocity = checked_velocity(momentum_kg_m_per_s, mass_kg)?;
    let predicted_midpoint = scaled_add(
        position_m,
        old_velocity,
        0.5 * dt_s,
        "predicted spatial midpoint",
    )?;
    program.validate_position(predicted_midpoint)?;
    let fields = program.sample(predicted_midpoint, midpoint_time_s)?;
    let electric_half_impulse = scale_vector(
        fields.electric_v_per_m,
        0.5 * charge_c * dt_s,
        "electric half impulse",
    )?;
    let magnetic_rotation_prefactor = charge_c * dt_s / (2.0 * mass_kg);
    finite(magnetic_rotation_prefactor, "magnetic rotation prefactor")?;
    let new_momentum = checked_momentum_update(
        momentum_kg_m_per_s,
        electric_half_impulse,
        fields.magnetic_t,
        magnetic_rotation_prefactor,
        mass_kg,
        integrator,
    )?;
    let new_velocity = checked_velocity(new_momentum, mass_kg)?;
    let displacement = trapezoidal_displacement(old_velocity, new_velocity, dt_s)?;
    let new_position = add_positions(position_m, displacement, "returned particle position")?;
    let electric_work_j = charge_c
        * (fields.electric_v_per_m[0] * displacement[0]
            + fields.electric_v_per_m[1] * displacement[1]
            + fields.electric_v_per_m[2] * displacement[2]);
    finite(electric_work_j, "electric work")?;
    Ok(TimeDependentCandidateTraceV1 {
        step: TimeDependentStepV1 {
            position_m: new_position,
            momentum_kg_m_per_s: new_momentum,
            electric_work_j,
        },
        predicted_midpoint_m: predicted_midpoint,
        fields,
    })
}

fn checked_gamma(momentum: [f64; 3], mass: f64) -> Result<f64, SimulationError> {
    let mc = mass * crate::core::SPEED_OF_LIGHT_M_PER_S;
    let gamma = 1.0_f64.hypot(
        (momentum[0] / mc)
            .hypot(momentum[1] / mc)
            .hypot(momentum[2] / mc),
    );
    finite(gamma, "relativistic gamma")?;
    Ok(gamma)
}

fn checked_velocity(momentum: [f64; 3], mass: f64) -> Result<[f64; 3], SimulationError> {
    let relativistic_mass = checked_gamma(momentum, mass)? * mass;
    finite(relativistic_mass, "relativistic mass")?;
    let inverse_mass = 1.0 / relativistic_mass;
    finite(inverse_mass, "inverse relativistic mass")?;
    scale_vector(momentum, inverse_mass, "particle velocity")
}

/// Same Boris/HC operation order as the static CPU oracle, with explicit
/// intermediate checks so an infinite rotation norm cannot silently erase B.
fn checked_momentum_update(
    momentum: [f64; 3],
    impulse: [f64; 3],
    magnetic: [f64; 3],
    prefactor: f64,
    mass: f64,
    integrator: Integrator,
) -> Result<[f64; 3], SimulationError> {
    let minus = add_positions(momentum, impulse, "momentum after half electric kick")?;
    let beta = scale_vector(magnetic, prefactor, "magnetic rotation vector")?;
    let mut gamma = checked_gamma(minus, mass)?;
    if integrator == Integrator::HigueraCary {
        let beta_squared = checked_dot(beta, beta)?;
        let mc = mass * crate::core::SPEED_OF_LIGHT_M_PER_S;
        let normalized = minus.map(|value| value / mc);
        finite_vector(normalized, "normalized half-kick momentum")?;
        let projection = checked_dot(beta, normalized)?;
        let a = gamma * gamma - beta_squared;
        let b = beta_squared + projection * projection;
        finite(a, "Higuera-Cary invariant a")?;
        finite(b, "Higuera-Cary invariant b")?;
        let root = a.hypot(2.0 * b.sqrt());
        finite(root, "Higuera-Cary discriminant")?;
        let gamma_squared = if a >= 0.0 {
            0.5 * (a + root)
        } else {
            2.0 * b / (root - a)
        };
        finite(gamma_squared, "Higuera-Cary gamma squared")?;
        gamma = gamma_squared.sqrt();
    }
    if !gamma.is_finite() || gamma <= 0.0 {
        return Err(numerical("rotation gamma must be positive and finite"));
    }
    let t = beta.map(|value| value / gamma);
    finite_vector(t, "magnetic rotation")?;
    let squared = checked_dot(t, t)?;
    let s = t.map(|value| 2.0 * value / (1.0 + squared));
    finite_vector(s, "magnetic rotation correction")?;
    let prime = add_positions(minus, checked_cross(minus, t)?, "rotated prime momentum")?;
    let plus = add_positions(minus, checked_cross(prime, s)?, "rotated plus momentum")?;
    add_positions(plus, impulse, "updated particle momentum")
}

fn checked_dot(a: [f64; 3], b: [f64; 3]) -> Result<f64, SimulationError> {
    let result = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    finite(result, "pusher dot product")?;
    Ok(result)
}

fn checked_cross(a: [f64; 3], b: [f64; 3]) -> Result<[f64; 3], SimulationError> {
    let result = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
    finite_vector(result, "pusher cross product")?;
    Ok(result)
}

fn source_digest(program: &TimeDependentFieldProgramV1) -> Result<String, SimulationError> {
    let mut hasher = Sha256::new();
    hasher.update(b"tembeam.time-dependent-field-program.v1\0");
    update_len(&mut hasher, program.terms.len())?;
    for term in &program.terms {
        match term {
            TimeDependentFieldTermV1::Static(placed) => {
                hasher.update(&[0]);
                update_placement(&mut hasher, placed.placement);
                hasher.update(placed.program.source_content_sha256()?.as_bytes());
            }
            TimeDependentFieldTermV1::ElectricPhasorMap(map) => {
                hasher.update(&[1]);
                hasher.update(map.content_sha256()?.as_bytes());
            }
        }
    }
    Ok(hex(hasher.finalize()))
}

fn update_placement(hasher: &mut Sha256, placement: RigidPlacementV1) {
    for row in placement.rotation_local_to_global {
        for value in row {
            hasher.update(&value.to_bits().to_le_bytes());
        }
    }
    for value in placement.translation_global_m {
        hasher.update(&value.to_bits().to_le_bytes());
    }
}

fn update_len(hasher: &mut Sha256, length: usize) -> Result<(), SimulationError> {
    let length =
        u64::try_from(length).map_err(|_| invalid("time-dependent term count does not fit u64"))?;
    hasher.update(&length.to_le_bytes());
    Ok(())
}

fn add_vector(
    target: &mut [f64; 3],
    contribution: [f64; 3],
    operation: &str,
) -> Result<(), SimulationError> {
    for axis in 0..3 {
        target[axis] += contribution[axis];
        finite(target[axis], operation)?;
    }
    Ok(())
}

fn scale_vector(
    vector: [f64; 3],
    scale: f64,
    operation: &str,
) -> Result<[f64; 3], SimulationError> {
    let result = [vector[0] * scale, vector[1] * scale, vector[2] * scale];
    finite_vector(result, operation)?;
    Ok(result)
}

fn scaled_add(
    base: [f64; 3],
    vector: [f64; 3],
    scale: f64,
    operation: &str,
) -> Result<[f64; 3], SimulationError> {
    let result = [
        base[0] + scale * vector[0],
        base[1] + scale * vector[1],
        base[2] + scale * vector[2],
    ];
    finite_vector(result, operation)?;
    Ok(result)
}

fn add_positions(
    position: [f64; 3],
    displacement: [f64; 3],
    operation: &str,
) -> Result<[f64; 3], SimulationError> {
    let result = [
        position[0] + displacement[0],
        position[1] + displacement[1],
        position[2] + displacement[2],
    ];
    finite_vector(result, operation)?;
    Ok(result)
}

fn trapezoidal_displacement(
    old_velocity: [f64; 3],
    new_velocity: [f64; 3],
    dt_s: f64,
) -> Result<[f64; 3], SimulationError> {
    let result = [
        0.5 * dt_s * (old_velocity[0] + new_velocity[0]),
        0.5 * dt_s * (old_velocity[1] + new_velocity[1]),
        0.5 * dt_s * (old_velocity[2] + new_velocity[2]),
    ];
    finite_vector(result, "trapezoidal displacement")?;
    Ok(result)
}

fn validate_vector(vector: [f64; 3], label: &str) -> Result<(), SimulationError> {
    if let Some(axis) = vector.iter().position(|value| !value.is_finite()) {
        return Err(invalid(format!("{label} component {axis} must be finite")));
    }
    Ok(())
}

fn finite_vector(vector: [f64; 3], label: &str) -> Result<(), SimulationError> {
    if let Some(axis) = vector.iter().position(|value| !value.is_finite()) {
        return Err(numerical(format!(
            "{label} component {axis} was non-finite"
        )));
    }
    Ok(())
}

fn validate_rotation(rotation: [[f64; 3]; 3], label: &str) -> Result<(), SimulationError> {
    for (row, values) in rotation.iter().enumerate() {
        if let Some(column) = values.iter().position(|value| !value.is_finite()) {
            return Err(invalid(format!(
                "{label} rotation row {row} column {column} must be finite"
            )));
        }
    }
    for left in 0..3 {
        for right in 0..3 {
            let dot = rotation[0][left] * rotation[0][right]
                + rotation[1][left] * rotation[1][right]
                + rotation[2][left] * rotation[2][right];
            let expected = if left == right { 1.0 } else { 0.0 };
            if !dot.is_finite() || (dot - expected).abs() > ROTATION_TOLERANCE {
                return Err(invalid(format!(
                    "{label} rotation_local_to_global must be orthonormal within absolute tolerance 2e-15"
                )));
            }
        }
    }
    let determinant = rotation[0][0]
        * (rotation[1][1] * rotation[2][2] - rotation[1][2] * rotation[2][1])
        - rotation[0][1] * (rotation[1][0] * rotation[2][2] - rotation[1][2] * rotation[2][0])
        + rotation[0][2] * (rotation[1][0] * rotation[2][1] - rotation[1][1] * rotation[2][0]);
    if !determinant.is_finite() || (determinant - 1.0).abs() > ROTATION_TOLERANCE {
        return Err(invalid(format!(
            "{label} rotation_local_to_global must have determinant +1 within absolute tolerance 2e-15"
        )));
    }
    Ok(())
}

fn finite(value: f64, operation: &str) -> Result<(), SimulationError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(numerical(format!(
            "time-dependent field arithmetic was non-finite during {operation}"
        )))
    }
}

fn invalid(message: impl Into<String>) -> SimulationError {
    SimulationError::InvalidInput(message.into())
}

fn numerical(message: impl Into<String>) -> SimulationError {
    SimulationError::NumericalFailure(message.into())
}
