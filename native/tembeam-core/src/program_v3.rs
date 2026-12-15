//! Ordered static-field program ABI v3 CPU oracle.
//!
//! V3 is additive: ABI v2 remains unchanged and v3 adds immutable
//! rectilinear-map terms with deterministic source/encoded digests. The CUDA
//! packed-arena representation is specified separately and will consume these
//! exact CPU semantics.

use crate::core::{
    boris_momentum_update, boris_momentum_update_f32, capture_diagnostic_inputs, checked_f32,
    checked_nonzero_f32, finish_diagnostics_with_work, higuera_cary_momentum_update,
    higuera_cary_momentum_update_f32, quantize_vector_to_f32, velocity, velocity_f32, Backend,
    F32Config, F32ParticleBatch, Integrator, ParticleBatch, Precision, RunMetadata,
    SimulationConfig, SimulationError, SimulationOutcome, UniformFields,
};
use crate::map::{validate_remainder, F32Map, MapOutOfBoundsPolicy, RectilinearFieldMap};
use crate::program_v2::{F32StaticFieldTermV2, StaticFieldProgramV2, StaticFieldTermV2};
use crate::sha256::{hex, Sha256};

pub const STATIC_FIELD_PROGRAM_V3_ABI_VERSION: u32 = 3;
pub const STATIC_FIELD_PROGRAM_V3_MAX_OPCODE_COUNT: usize = (1 << 20) - 1;
pub const STATIC_FIELD_PROGRAM_V3_MAX_MAP_COUNT: usize = 65_535;
pub const STATIC_FIELD_PROGRAM_V3_MAX_MAP_BYTES: usize = 1 << 30;
pub const STATIC_FIELD_PROGRAM_V3_MAP_DESCRIPTOR_BYTES: usize = 112;

const KIND_UNIFORM: u32 = 0;
const KIND_GLASER: u32 = 1;
const KIND_GAP: u32 = 2;
const KIND_MULTIPOLE: u32 = 3;
const KIND_RECTILINEAR_MAP: u32 = 4;

#[derive(Debug, Clone, PartialEq)]
pub enum StaticFieldTermV3 {
    Analytical(StaticFieldTermV2),
    RectilinearMap(RectilinearFieldMap),
}

impl From<StaticFieldTermV2> for StaticFieldTermV3 {
    fn from(term: StaticFieldTermV2) -> Self {
        Self::Analytical(term)
    }
}

impl StaticFieldTermV3 {
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Analytical(term) => term.kind(),
            Self::RectilinearMap(_) => "rectilinear_map",
        }
    }

    fn kind_code(&self) -> u32 {
        match self {
            Self::Analytical(StaticFieldTermV2::Uniform(_)) => KIND_UNIFORM,
            Self::Analytical(StaticFieldTermV2::Glaser(_)) => KIND_GLASER,
            Self::Analytical(StaticFieldTermV2::ParallelPlateGap(_)) => KIND_GAP,
            Self::Analytical(StaticFieldTermV2::MagneticMultipole(_)) => KIND_MULTIPOLE,
            Self::RectilinearMap(_) => KIND_RECTILINEAR_MAP,
        }
    }

    fn validate(&self) -> Result<(), SimulationError> {
        match self {
            Self::Analytical(term) => term.validate(),
            Self::RectilinearMap(map) => map.validate(),
        }
    }

    fn position_is_valid(&self, position_m: [f64; 3]) -> bool {
        match self {
            Self::Analytical(term) => term.contains(position_m),
            Self::RectilinearMap(map) => {
                map.out_of_bounds != MapOutOfBoundsPolicy::Error || map.contains(position_m)
            }
        }
    }

    fn fields_f64(&self, position_m: [f64; 3]) -> Result<UniformFields, SimulationError> {
        match self {
            Self::Analytical(term) => term.fields_f64(position_m),
            Self::RectilinearMap(map) => {
                let (electric_v_per_m, magnetic_t) = map.sample(position_m)?;
                Ok(UniformFields {
                    electric_v_per_m,
                    magnetic_t,
                })
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct StaticFieldProgramV3 {
    pub abi_version: u32,
    pub terms: Vec<StaticFieldTermV3>,
}

impl StaticFieldProgramV3 {
    pub fn new(terms: Vec<StaticFieldTermV3>) -> Self {
        Self {
            abi_version: STATIC_FIELD_PROGRAM_V3_ABI_VERSION,
            terms,
        }
    }

    pub fn from_v2(program: StaticFieldProgramV2) -> Result<Self, SimulationError> {
        program.validate()?;
        Ok(Self::new(
            program
                .terms
                .into_iter()
                .map(StaticFieldTermV3::from)
                .collect(),
        ))
    }

    pub fn validate(&self) -> Result<(), SimulationError> {
        if self.abi_version != STATIC_FIELD_PROGRAM_V3_ABI_VERSION {
            return Err(SimulationError::InvalidInput(format!(
                "unsupported static field program ABI version {}; expected {}",
                self.abi_version, STATIC_FIELD_PROGRAM_V3_ABI_VERSION
            )));
        }
        if self.terms.is_empty() {
            return Err(SimulationError::InvalidInput(
                "static field program ABI v3 requires at least one field term".to_owned(),
            ));
        }
        if self.terms.len() > STATIC_FIELD_PROGRAM_V3_MAX_OPCODE_COUNT {
            return Err(SimulationError::InvalidInput(format!(
                "static field program ABI v3 has {} terms; the bounded contract permits at most {}",
                self.terms.len(),
                STATIC_FIELD_PROGRAM_V3_MAX_OPCODE_COUNT
            )));
        }
        let mut map_count = 0_usize;
        let mut map_bytes = 0_usize;
        for (index, term) in self.terms.iter().enumerate() {
            term.validate().map_err(|error| {
                SimulationError::InvalidInput(format!(
                    "static field program v3 term {index} ({}) is invalid: {error}",
                    term.kind()
                ))
            })?;
            if let StaticFieldTermV3::RectilinearMap(map) = term {
                map_count = map_count.checked_add(1).ok_or_else(|| {
                    SimulationError::InvalidInput("v3 map count overflowed usize".to_owned())
                })?;
                let owned_bytes = map
                    .resident_map_bytes(Precision::Float64)?
                    .checked_add(STATIC_FIELD_PROGRAM_V3_MAP_DESCRIPTOR_BYTES)
                    .ok_or_else(|| {
                        SimulationError::InvalidInput(
                            "v3 encoded map byte count overflowed usize".to_owned(),
                        )
                    })?;
                map_bytes = map_bytes.checked_add(owned_bytes).ok_or_else(|| {
                    SimulationError::InvalidInput(
                        "v3 aggregate encoded map byte count overflowed usize".to_owned(),
                    )
                })?;
            }
        }
        if map_count > STATIC_FIELD_PROGRAM_V3_MAX_MAP_COUNT {
            return Err(SimulationError::InvalidInput(format!(
                "static field program ABI v3 has {map_count} maps; the bounded contract permits at most {}",
                STATIC_FIELD_PROGRAM_V3_MAX_MAP_COUNT
            )));
        }
        if map_bytes > STATIC_FIELD_PROGRAM_V3_MAX_MAP_BYTES {
            return Err(SimulationError::InvalidInput(format!(
                "static field program ABI v3 requires {map_bytes} encoded map bytes; the bounded contract permits at most {}",
                STATIC_FIELD_PROGRAM_V3_MAX_MAP_BYTES
            )));
        }
        Ok(())
    }

    pub fn map_count(&self) -> usize {
        self.terms
            .iter()
            .filter(|term| matches!(term, StaticFieldTermV3::RectilinearMap(_)))
            .count()
    }

    pub fn source_content_sha256(&self) -> Result<String, SimulationError> {
        self.validate()?;
        let mut hasher = Sha256::new();
        hasher.update(b"tembeam.static-field-program.v3\0");
        update_u32(&mut hasher, self.abi_version);
        update_u64(&mut hasher, self.terms.len(), "v3 term count")?;
        for term in &self.terms {
            update_u32(&mut hasher, term.kind_code());
            match term {
                StaticFieldTermV3::Analytical(term) => update_analytical_term(&mut hasher, term),
                StaticFieldTermV3::RectilinearMap(map) => {
                    hasher.update(&rectilinear_map_source_digest(map)?);
                }
            }
        }
        Ok(hex(hasher.finalize()))
    }

    pub fn fields_at(&self, position_m: [f64; 3]) -> Result<UniformFields, SimulationError> {
        self.validate()?;
        self.ensure_position_valid(position_m, 0, "field sample")?;
        self.sample_fields_f64(position_m)
    }

    pub(crate) fn electric_is_zero(&self) -> bool {
        self.terms.iter().all(|term| match term {
            StaticFieldTermV3::Analytical(StaticFieldTermV2::Uniform(field)) => {
                field.electric_v_per_m == [0.0; 3]
            }
            StaticFieldTermV3::Analytical(StaticFieldTermV2::ParallelPlateGap(field)) => {
                field.gap_voltage_v == 0.0
            }
            StaticFieldTermV3::Analytical(
                StaticFieldTermV2::Glaser(_) | StaticFieldTermV2::MagneticMultipole(_),
            ) => true,
            StaticFieldTermV3::RectilinearMap(map) => map.electric_is_zero(),
        })
    }

    pub(crate) fn ensure_position_valid(
        &self,
        position_m: [f64; 3],
        particle_index: usize,
        sample: &str,
    ) -> Result<(), SimulationError> {
        for (term_index, term) in self.terms.iter().enumerate() {
            if !term.position_is_valid(position_m) {
                return Err(SimulationError::InvalidInput(format!(
                    "particle {particle_index} {sample} position [{:.17e}, {:.17e}, {:.17e}] m is outside static field program v3 term {term_index} ({}) validity domain",
                    position_m[0], position_m[1], position_m[2], term.kind()
                )));
            }
        }
        Ok(())
    }

    /// Sample a program that the caller has already validated. Coupled native
    /// solvers use this crate-private path inside their particle loops so
    /// structural validation is paid once at construction, while spatial
    /// validity remains an explicit per-sample check.
    pub(crate) fn sample_fields_f64(
        &self,
        position_m: [f64; 3],
    ) -> Result<UniformFields, SimulationError> {
        let mut electric = [0.0; 3];
        let mut magnetic = [0.0; 3];
        for term in &self.terms {
            let fields = term.fields_f64(position_m)?;
            accumulate_f64(&mut electric, fields.electric_v_per_m);
            accumulate_f64(&mut magnetic, fields.magnetic_t);
        }
        validate_superposition_f64(electric, magnetic)?;
        Ok(UniformFields {
            electric_v_per_m: electric,
            magnetic_t: magnetic,
        })
    }

    fn sample_fields_mixed(
        &self,
        encoded_terms: &[F32StaticFieldTermV3],
        position_m: [f64; 3],
    ) -> Result<UniformFields, SimulationError> {
        if encoded_terms.len() != self.terms.len() {
            return Err(SimulationError::NumericalFailure(
                "static field program v3 encoded-term count mismatch".to_owned(),
            ));
        }
        let mut electric = [0.0; 3];
        let mut magnetic = [0.0; 3];
        for (term, encoded) in self.terms.iter().zip(encoded_terms) {
            let (term_electric, term_magnetic) = match (term, encoded) {
                (StaticFieldTermV3::Analytical(term), F32StaticFieldTermV3::Analytical(_)) => {
                    let fields = term.fields_f64(position_m)?;
                    (
                        quantize_vector_to_f32(
                            "static program v3 electric analytical term",
                            fields.electric_v_per_m,
                        )?,
                        quantize_vector_to_f32(
                            "static program v3 magnetic analytical term",
                            fields.magnetic_t,
                        )?,
                    )
                }
                (StaticFieldTermV3::RectilinearMap(_), F32StaticFieldTermV3::Map(map)) => {
                    let (electric, magnetic) = map.sample_from_f64(position_m)?;
                    (electric.map(f64::from), magnetic.map(f64::from))
                }
                _ => {
                    return Err(SimulationError::NumericalFailure(
                        "static field program v3 encoded-term kind mismatch".to_owned(),
                    ))
                }
            };
            accumulate_f64(&mut electric, term_electric);
            accumulate_f64(&mut magnetic, term_magnetic);
        }
        validate_superposition_f64(electric, magnetic)?;
        Ok(UniformFields {
            electric_v_per_m: electric,
            magnetic_t: magnetic,
        })
    }
}

#[derive(Debug, Clone)]
enum F32StaticFieldTermV3 {
    /// Mixed precision keeps analytical descriptors in binary64 and rounds
    /// each sampled contribution. Full FP32 stores the encoded descriptor.
    Analytical(Option<F32StaticFieldTermV2>),
    Map(F32Map),
}

impl F32StaticFieldTermV3 {
    fn from_f64(
        term: &StaticFieldTermV3,
        encode_analytical: bool,
    ) -> Result<Self, SimulationError> {
        match term {
            StaticFieldTermV3::Analytical(term) => Ok(Self::Analytical(
                encode_analytical
                    .then(|| F32StaticFieldTermV2::from_f64(term))
                    .transpose()?,
            )),
            StaticFieldTermV3::RectilinearMap(map) => Ok(Self::Map(F32Map::from_f64(map)?)),
        }
    }

    fn fields_at(&self, position_m: [f32; 3]) -> Result<([f32; 3], [f32; 3]), SimulationError> {
        match self {
            Self::Analytical(Some(term)) => term.fields_at(position_m),
            Self::Analytical(None) => Err(SimulationError::NumericalFailure(
                "full-FP32 v3 execution received an unencoded analytical term".to_owned(),
            )),
            Self::Map(map) => map.sample(position_m),
        }
    }
}

/// CPU-side prepared ABI-v3 program. Map quantization is validated and
/// materialized once for mixed/full-FP32 execution.
#[derive(Debug)]
pub(crate) struct PreparedCpuStaticFieldProgramV3 {
    program: StaticFieldProgramV3,
    precision: Precision,
    integrator: Integrator,
    encoded_f32_terms: Option<Vec<F32StaticFieldTermV3>>,
}

impl PreparedCpuStaticFieldProgramV3 {
    pub(crate) fn new(
        program: StaticFieldProgramV3,
        precision: Precision,
        integrator: Integrator,
    ) -> Result<Self, SimulationError> {
        program.validate()?;
        let encoded_f32_terms = (precision != Precision::Float64)
            .then(|| {
                program
                    .terms
                    .iter()
                    .map(|term| {
                        F32StaticFieldTermV3::from_f64(term, precision == Precision::Float32)
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?;
        Ok(Self {
            program,
            precision,
            integrator,
            encoded_f32_terms,
        })
    }

    pub(crate) fn run(
        &self,
        particles: ParticleBatch,
        config: SimulationConfig,
        remainder_dt_s: f64,
    ) -> Result<SimulationOutcome, SimulationError> {
        run_static_field_program_v3_cpu_prepared(
            particles,
            &self.program,
            config,
            remainder_dt_s,
            self.integrator,
            self.precision,
            self.encoded_f32_terms.as_deref(),
            false,
        )
    }
}

pub fn rectilinear_map_source_sha256(map: &RectilinearFieldMap) -> Result<String, SimulationError> {
    Ok(hex(rectilinear_map_source_digest(map)?))
}

pub fn rectilinear_map_encoded_sha256(
    map: &RectilinearFieldMap,
    precision: Precision,
) -> Result<String, SimulationError> {
    map.validate()?;
    let mut hasher = Sha256::new();
    hasher.update(b"tembeam.rectilinear-map-encoded.v1\0");
    let scalar_bytes = if precision == Precision::Float64 {
        8_u32
    } else {
        4_u32
    };
    update_u32(&mut hasher, scalar_bytes);
    update_map_header(&mut hasher, map)?;
    for bounds in [
        [map.x_m[0], map.x_m[map.x_m.len() - 1]],
        [map.y_m[0], map.y_m[map.y_m.len() - 1]],
        [map.z_m[0], map.z_m[map.z_m.len() - 1]],
    ] {
        update_f64(&mut hasher, bounds[0]);
        update_f64(&mut hasher, bounds[1]);
    }
    if precision == Precision::Float64 {
        update_map_f64_values(&mut hasher, map);
    } else {
        let encoded = F32Map::from_f64(map)?;
        for axis in [&encoded.x, &encoded.y, &encoded.z] {
            for value in axis {
                update_f32(&mut hasher, *value);
            }
        }
        for values in [&encoded.electric, &encoded.magnetic] {
            for row in values {
                for value in row {
                    update_f32(&mut hasher, *value);
                }
            }
        }
    }
    Ok(hex(hasher.finalize()))
}

pub fn run_static_field_program_v3_cpu_with_precision(
    particles: ParticleBatch,
    program: StaticFieldProgramV3,
    config: SimulationConfig,
    remainder_dt_s: f64,
    integrator: Integrator,
    precision: Precision,
) -> Result<SimulationOutcome, SimulationError> {
    PreparedCpuStaticFieldProgramV3::new(program, precision, integrator)?.run(
        particles,
        config,
        remainder_dt_s,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_static_field_program_v3_cpu_prepared(
    mut particles: ParticleBatch,
    program: &StaticFieldProgramV3,
    config: SimulationConfig,
    remainder_dt_s: f64,
    integrator: Integrator,
    precision: Precision,
    prepared_f32_terms: Option<&[F32StaticFieldTermV3]>,
    validate_program: bool,
) -> Result<SimulationOutcome, SimulationError> {
    particles.validate()?;
    if validate_program {
        program.validate()?;
    }
    config.validate()?;
    validate_remainder(config.dt_s, remainder_dt_s)?;
    for index in 0..particles.len() {
        program.ensure_position_valid(
            [particles.x[index], particles.y[index], particles.z[index]],
            index,
            "initial",
        )?;
    }
    if precision == Precision::Float32 {
        for index in 0..particles.len() {
            program.ensure_position_valid(
                [
                    f64::from(checked_f32("particle x", particles.x[index])?),
                    f64::from(checked_f32("particle y", particles.y[index])?),
                    f64::from(checked_f32("particle z", particles.z[index])?),
                ],
                index,
                "float32-rounded initial",
            )?;
        }
    }
    let owned_f32_terms;
    let f32_terms = if precision == Precision::Float64 {
        None
    } else {
        match prepared_f32_terms {
            Some(terms) => Some(terms),
            None => {
                owned_f32_terms = program
                    .terms
                    .iter()
                    .map(|term| {
                        F32StaticFieldTermV3::from_f64(term, precision == Precision::Float32)
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Some(owned_f32_terms.as_slice())
            }
        }
    };
    let diagnostic_inputs = capture_diagnostic_inputs(&particles, config.mass_kg);
    let (next_particles, work_j) = match precision {
        Precision::Float64 | Precision::MixedFloat32Fields => {
            let mut work_j = vec![0.0; particles.len()];
            advance_program_v3_f64(
                &mut particles,
                program,
                config,
                remainder_dt_s,
                integrator,
                f32_terms,
                &mut work_j,
            )?;
            (particles, work_j)
        }
        Precision::Float32 => advance_program_v3_f32(
            particles,
            program,
            config,
            remainder_dt_s,
            integrator,
            f32_terms.expect("float32 v3 terms were materialized"),
        )?,
    };
    let mut diagnostics = finish_diagnostics_with_work(
        &next_particles,
        diagnostic_inputs,
        &work_j,
        program.electric_is_zero(),
        config,
    )?;
    if remainder_dt_s > 0.0 {
        diagnostics.steps += 1;
        diagnostics.simulated_time_s += remainder_dt_s;
    }
    let term_kinds = program
        .terms
        .iter()
        .map(StaticFieldTermV3::kind)
        .collect::<Vec<_>>()
        .join(",");
    let mut approximations = vec![
        "static field program ABI v3 evaluates an ordered static analytical/map opcode stream at one predicted midpoint"
            .to_owned(),
    ];
    if program.map_count() > 0 {
        approximations.push(
            "rectilinear maps use deterministic trilinear interpolation on immutable SI grids"
                .to_owned(),
        );
    }
    match precision {
        Precision::Float64 => {}
        Precision::MixedFloat32Fields => approximations.push(
            "analytical term contributions and map interpolation/storage are rounded through float32 before float64 declaration-order accumulation"
                .to_owned(),
        ),
        Precision::Float32 => approximations.push(
            "boundary state, encoded field terms, charge, mass, and step sizes use float32; hard validity remains binary64; diagnostics remain float64"
                .to_owned(),
        ),
    }
    Ok(SimulationOutcome {
        particles: next_particles,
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
            physical_model: "relativistic Lorentz force in an ordered static analytical/map field program",
            numerical_method: match integrator {
                Integrator::Boris => "predicted-position midpoint ABI-v3 field-program sampling with relativistic Boris momentum rotation and trapezoidal position drift",
                Integrator::HigueraCary => "predicted-position midpoint ABI-v3 field-program sampling with Higuera-Cary momentum rotation and trapezoidal position drift",
            },
            state_time_centering: "synchronized position and mechanical momentum",
            field_representation: "static field program ABI v3 ordered analytical and rectilinear-map opcodes",
            deterministic: true,
            approximations,
            selection_reason: format!(
                "CPU {} static field program ABI v3 selected for {} ordered terms [{}], {} maps, remainder_dt_s={remainder_dt_s:.17e}",
                precision.as_str(),
                program.terms.len(),
                term_kinds,
                program.map_count()
            ),
        },
    })
}

#[allow(clippy::too_many_arguments)]
fn advance_program_v3_f64(
    particles: &mut ParticleBatch,
    program: &StaticFieldProgramV3,
    config: SimulationConfig,
    remainder_dt_s: f64,
    integrator: Integrator,
    encoded_f32_terms: Option<&[F32StaticFieldTermV3]>,
    work_j: &mut [f64],
) -> Result<(), SimulationError> {
    let total_steps = config
        .steps
        .checked_add(u64::from(remainder_dt_s > 0.0))
        .ok_or_else(|| SimulationError::InvalidInput("step count overflows u64".to_owned()))?;
    for step in 0..total_steps {
        let dt_s = if step == config.steps {
            remainder_dt_s
        } else {
            config.dt_s
        };
        let magnetic_prefactor = config.charge_c * dt_s / (2.0 * config.mass_kg);
        for (index, work) in work_j.iter_mut().enumerate() {
            let old_position = [particles.x[index], particles.y[index], particles.z[index]];
            let old_momentum = [
                particles.px[index],
                particles.py[index],
                particles.pz[index],
            ];
            let old_velocity = velocity(old_momentum, config.mass_kg);
            let midpoint = [
                old_position[0] + 0.5 * dt_s * old_velocity[0],
                old_position[1] + 0.5 * dt_s * old_velocity[1],
                old_position[2] + 0.5 * dt_s * old_velocity[2],
            ];
            program.ensure_position_valid(midpoint, index, "predicted midpoint")?;
            let fields = match encoded_f32_terms {
                Some(terms) => program.sample_fields_mixed(terms, midpoint)?,
                None => program.sample_fields_f64(midpoint)?,
            };
            let impulse = [
                config.charge_c * fields.electric_v_per_m[0] * dt_s * 0.5,
                config.charge_c * fields.electric_v_per_m[1] * dt_s * 0.5,
                config.charge_c * fields.electric_v_per_m[2] * dt_s * 0.5,
            ];
            let new_momentum = match integrator {
                Integrator::Boris => boris_momentum_update(
                    old_momentum,
                    impulse,
                    fields.magnetic_t,
                    magnetic_prefactor,
                    config.mass_kg,
                ),
                Integrator::HigueraCary => higuera_cary_momentum_update(
                    old_momentum,
                    impulse,
                    fields.magnetic_t,
                    magnetic_prefactor,
                    config.mass_kg,
                ),
            };
            let new_velocity = velocity(new_momentum, config.mass_kg);
            let displacement = [
                0.5 * dt_s * (old_velocity[0] + new_velocity[0]),
                0.5 * dt_s * (old_velocity[1] + new_velocity[1]),
                0.5 * dt_s * (old_velocity[2] + new_velocity[2]),
            ];
            let new_position = [
                old_position[0] + displacement[0],
                old_position[1] + displacement[1],
                old_position[2] + displacement[2],
            ];
            program
                .ensure_position_valid(new_position, index, "returned state")
                .map_err(|error| {
                    SimulationError::InvalidInput(format!(
                        "particle {index} left a static field program v3 validity domain after step {step}: {error}"
                    ))
                })?;
            *work += config.charge_c
                * (fields.electric_v_per_m[0] * displacement[0]
                    + fields.electric_v_per_m[1] * displacement[1]
                    + fields.electric_v_per_m[2] * displacement[2]);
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

fn advance_program_v3_f32(
    particles: ParticleBatch,
    program: &StaticFieldProgramV3,
    config: SimulationConfig,
    remainder_dt_s: f64,
    integrator: Integrator,
    encoded_terms: &[F32StaticFieldTermV3],
) -> Result<(ParticleBatch, Vec<f64>), SimulationError> {
    if encoded_terms.len() != program.terms.len() {
        return Err(SimulationError::NumericalFailure(
            "static field program v3 encoded-term count mismatch".to_owned(),
        ));
    }
    let mut state = F32ParticleBatch::from_f64(&particles)?;
    let f32_config = F32Config::from_f64(config)?;
    let remainder_f32 = if remainder_dt_s > 0.0 {
        checked_nonzero_f32("remainder_dt_s", remainder_dt_s)?
    } else {
        0.0
    };
    if remainder_f32 > 0.0 && remainder_f32 >= f32_config.dt_s {
        return Err(SimulationError::InvalidInput(
            "remainder_dt_s is not smaller than dt_s after float32 conversion".to_owned(),
        ));
    }
    let total_steps = f32_config
        .steps
        .checked_add(u64::from(remainder_dt_s > 0.0))
        .ok_or_else(|| SimulationError::InvalidInput("step count overflows u64".to_owned()))?;
    let mut work_j = vec![0.0; state.len()];
    for step in 0..total_steps {
        let dt_s = if step == f32_config.steps {
            remainder_f32
        } else {
            f32_config.dt_s
        };
        let magnetic_prefactor = f32_config.charge_c * dt_s / (2.0 * f32_config.mass_kg);
        for (index, work) in work_j.iter_mut().enumerate() {
            let old_position = [state.x[index], state.y[index], state.z[index]];
            let old_momentum = [state.px[index], state.py[index], state.pz[index]];
            let old_velocity = velocity_f32(old_momentum, f32_config.mass_kg);
            let midpoint = [
                old_position[0] + 0.5 * dt_s * old_velocity[0],
                old_position[1] + 0.5 * dt_s * old_velocity[1],
                old_position[2] + 0.5 * dt_s * old_velocity[2],
            ];
            program.ensure_position_valid(
                midpoint.map(f64::from),
                index,
                "float32 predicted midpoint",
            )?;
            let mut electric = [0.0_f32; 3];
            let mut magnetic = [0.0_f32; 3];
            for term in encoded_terms {
                let (term_electric, term_magnetic) = term.fields_at(midpoint)?;
                accumulate_f32(&mut electric, term_electric);
                accumulate_f32(&mut magnetic, term_magnetic);
            }
            validate_superposition_f32(electric, magnetic)?;
            let impulse = [
                f32_config.charge_c * electric[0] * dt_s * 0.5,
                f32_config.charge_c * electric[1] * dt_s * 0.5,
                f32_config.charge_c * electric[2] * dt_s * 0.5,
            ];
            let new_momentum = match integrator {
                Integrator::Boris => boris_momentum_update_f32(
                    old_momentum,
                    impulse,
                    magnetic,
                    magnetic_prefactor,
                    f32_config.mass_kg,
                ),
                Integrator::HigueraCary => higuera_cary_momentum_update_f32(
                    old_momentum,
                    impulse,
                    magnetic,
                    magnetic_prefactor,
                    f32_config.mass_kg,
                ),
            };
            let new_velocity = velocity_f32(new_momentum, f32_config.mass_kg);
            let displacement = [
                0.5 * dt_s * (old_velocity[0] + new_velocity[0]),
                0.5 * dt_s * (old_velocity[1] + new_velocity[1]),
                0.5 * dt_s * (old_velocity[2] + new_velocity[2]),
            ];
            let new_position = [
                old_position[0] + displacement[0],
                old_position[1] + displacement[1],
                old_position[2] + displacement[2],
            ];
            program
                .ensure_position_valid(
                    new_position.map(f64::from),
                    index,
                    "float32 returned state",
                )
                .map_err(|error| {
                    SimulationError::InvalidInput(format!(
                        "particle {index} left a static field program v3 validity domain after step {step}: {error}"
                    ))
                })?;
            *work += f64::from(f32_config.charge_c)
                * (f64::from(electric[0]) * f64::from(displacement[0])
                    + f64::from(electric[1]) * f64::from(displacement[1])
                    + f64::from(electric[2]) * f64::from(displacement[2]));
            state.px[index] = new_momentum[0];
            state.py[index] = new_momentum[1];
            state.pz[index] = new_momentum[2];
            state.x[index] = new_position[0];
            state.y[index] = new_position[1];
            state.z[index] = new_position[2];
        }
    }
    Ok((state.into_f64(), work_j))
}

fn accumulate_f64(target: &mut [f64; 3], contribution: [f64; 3]) {
    for component in 0..3 {
        target[component] += contribution[component];
    }
}

fn accumulate_f32(target: &mut [f32; 3], contribution: [f32; 3]) {
    for component in 0..3 {
        target[component] += contribution[component];
    }
}

fn validate_superposition_f64(
    electric: [f64; 3],
    magnetic: [f64; 3],
) -> Result<(), SimulationError> {
    if electric
        .iter()
        .chain(magnetic.iter())
        .any(|value| !value.is_finite())
    {
        return Err(SimulationError::NumericalFailure(
            "static field program v3 superposition produced a non-finite component".to_owned(),
        ));
    }
    Ok(())
}

fn validate_superposition_f32(
    electric: [f32; 3],
    magnetic: [f32; 3],
) -> Result<(), SimulationError> {
    if electric
        .iter()
        .chain(magnetic.iter())
        .any(|value| !value.is_finite())
    {
        return Err(SimulationError::NumericalFailure(
            "float32 static field program v3 superposition produced a non-finite component"
                .to_owned(),
        ));
    }
    Ok(())
}

fn update_u32(hasher: &mut Sha256, value: u32) {
    hasher.update(&value.to_le_bytes());
}

fn update_u64(hasher: &mut Sha256, value: usize, label: &str) -> Result<(), SimulationError> {
    let value = u64::try_from(value).map_err(|_| {
        SimulationError::InvalidInput(format!("{label} does not fit the v3 u64 contract"))
    })?;
    hasher.update(&value.to_le_bytes());
    Ok(())
}

fn update_f64(hasher: &mut Sha256, value: f64) {
    hasher.update(&value.to_bits().to_le_bytes());
}

fn update_f32(hasher: &mut Sha256, value: f32) {
    hasher.update(&value.to_bits().to_le_bytes());
}

fn update_map_header(
    hasher: &mut Sha256,
    map: &RectilinearFieldMap,
) -> Result<(), SimulationError> {
    update_u64(hasher, map.x_m.len(), "map nx")?;
    update_u64(hasher, map.y_m.len(), "map ny")?;
    update_u64(hasher, map.z_m.len(), "map nz")?;
    update_u32(
        hasher,
        match map.out_of_bounds {
            MapOutOfBoundsPolicy::Error => 0,
            MapOutOfBoundsPolicy::Zero => 1,
            MapOutOfBoundsPolicy::Clamp => 2,
        },
    );
    Ok(())
}

fn update_map_f64_values(hasher: &mut Sha256, map: &RectilinearFieldMap) {
    for axis in [&map.x_m, &map.y_m, &map.z_m] {
        for value in axis {
            update_f64(hasher, *value);
        }
    }
    for values in [&map.electric_v_per_m, &map.magnetic_t] {
        for row in values {
            for value in row {
                update_f64(hasher, *value);
            }
        }
    }
}

fn rectilinear_map_source_digest(map: &RectilinearFieldMap) -> Result<[u8; 32], SimulationError> {
    map.validate()?;
    let mut hasher = Sha256::new();
    hasher.update(b"tembeam.rectilinear-map.v1\0");
    update_map_header(&mut hasher, map)?;
    update_map_f64_values(&mut hasher, map);
    Ok(hasher.finalize())
}

fn update_analytical_term(hasher: &mut Sha256, term: &StaticFieldTermV2) {
    match term {
        StaticFieldTermV2::Uniform(field) => {
            for value in field.electric_v_per_m.into_iter().chain(field.magnetic_t) {
                update_f64(hasher, value);
            }
        }
        StaticFieldTermV2::Glaser(field) => {
            for value in [
                field.peak_magnetic_t,
                field.center_m[0],
                field.center_m[1],
                field.center_m[2],
                field.characteristic_length_m,
                field.validity_radius_m,
                field.validity_z_m[0],
                field.validity_z_m[1],
            ] {
                update_f64(hasher, value);
            }
        }
        StaticFieldTermV2::ParallelPlateGap(field) => {
            update_u32(hasher, field.axis as u32);
            for value in field.center_m.into_iter().chain([
                field.gap_length_m,
                field.gap_voltage_v,
                field.validity_radius_m,
            ]) {
                update_f64(hasher, value);
            }
        }
        StaticFieldTermV2::MagneticMultipole(field) => {
            update_u32(hasher, field.order);
            for value in [
                field.strength_si,
                field.center_m[0],
                field.center_m[1],
                field.center_m[2],
                field.orientation_cos,
                field.orientation_sin,
                field.validity_radius_m,
                field.validity_z_m[0],
                field.validity_z_m[1],
            ] {
                update_f64(hasher, value);
            }
        }
    }
}
