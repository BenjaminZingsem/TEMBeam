//! Ordered static-field program ABI v2.
//!
//! V2 generalizes the first uniform/Glaser program to an ordered opcode stream
//! and adds the analytical hard-edge parallel-plate gap and ideal magnetic
//! multipole used by the canonical accelerator/deflector reference.

use crate::core::{
    boris_momentum_update, boris_momentum_update_f32, capture_diagnostic_inputs, checked_f32,
    checked_nonzero_f32, finish_diagnostics_with_work, higuera_cary_momentum_update,
    higuera_cary_momentum_update_f32, quantize_vector_to_f32, velocity, velocity_f32, Backend,
    F32Config, F32GlaserField, F32ParticleBatch, GlaserMagneticField, Integrator, ParticleBatch,
    Precision, RunMetadata, SimulationConfig, SimulationError, SimulationOutcome, UniformFields,
};
use crate::map::validate_remainder;

pub const STATIC_FIELD_PROGRAM_V2_ABI_VERSION: u32 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum CartesianAxis {
    X = 0,
    Y = 1,
    Z = 2,
}

impl CartesianAxis {
    pub fn index(self) -> usize {
        self as usize
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::X => "x",
            Self::Y => "y",
            Self::Z => "z",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParallelPlateGapField {
    pub axis: CartesianAxis,
    pub center_m: [f64; 3],
    pub gap_length_m: f64,
    pub gap_voltage_v: f64,
    pub validity_radius_m: f64,
}

impl ParallelPlateGapField {
    pub fn validate(self) -> Result<(), SimulationError> {
        if self.center_m.iter().any(|value| !value.is_finite()) {
            return Err(SimulationError::InvalidInput(
                "parallel-plate gap center must be finite".to_owned(),
            ));
        }
        if !self.gap_length_m.is_finite() || self.gap_length_m <= 0.0 {
            return Err(SimulationError::InvalidInput(
                "parallel-plate gap length must be finite and greater than zero".to_owned(),
            ));
        }
        if !self.gap_voltage_v.is_finite() {
            return Err(SimulationError::InvalidInput(
                "parallel-plate gap voltage must be finite".to_owned(),
            ));
        }
        if !self.validity_radius_m.is_finite() || self.validity_radius_m <= 0.0 {
            return Err(SimulationError::InvalidInput(
                "parallel-plate gap validity radius must be finite and greater than zero"
                    .to_owned(),
            ));
        }
        Ok(())
    }

    pub fn contains(self, position_m: [f64; 3]) -> bool {
        let axis = self.axis.index();
        let transverse = match axis {
            0 => [
                position_m[1] - self.center_m[1],
                position_m[2] - self.center_m[2],
            ],
            1 => [
                position_m[0] - self.center_m[0],
                position_m[2] - self.center_m[2],
            ],
            _ => [
                position_m[0] - self.center_m[0],
                position_m[1] - self.center_m[1],
            ],
        };
        transverse[0].hypot(transverse[1]) <= self.validity_radius_m
    }

    pub fn electric_v_per_m(self, position_m: [f64; 3]) -> [f64; 3] {
        let axis = self.axis.index();
        let local_axial = position_m[axis] - self.center_m[axis];
        let mut electric = [0.0; 3];
        if local_axial.abs() <= 0.5 * self.gap_length_m {
            electric[axis] = -self.gap_voltage_v / self.gap_length_m;
        }
        electric
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MagneticMultipoleField {
    pub order: u32,
    pub strength_si: f64,
    pub center_m: [f64; 3],
    pub orientation_cos: f64,
    pub orientation_sin: f64,
    pub validity_radius_m: f64,
    /// Inclusive local-z bounds relative to `center_m[2]`.
    pub validity_z_m: [f64; 2],
}

impl MagneticMultipoleField {
    #[allow(clippy::too_many_arguments)]
    pub fn from_orientation_radians(
        order: u32,
        strength_si: f64,
        center_m: [f64; 3],
        orientation_rad: f64,
        validity_radius_m: f64,
        validity_z_m: [f64; 2],
    ) -> Self {
        let (orientation_sin, orientation_cos) = orientation_rad.sin_cos();
        Self {
            order,
            strength_si,
            center_m,
            orientation_cos,
            orientation_sin,
            validity_radius_m,
            validity_z_m,
        }
    }

    pub fn validate(self) -> Result<(), SimulationError> {
        if self.order == 0 {
            return Err(SimulationError::InvalidInput(
                "magnetic multipole order must be at least one".to_owned(),
            ));
        }
        if !self.strength_si.is_finite()
            || self.center_m.iter().any(|value| !value.is_finite())
            || !self.orientation_cos.is_finite()
            || !self.orientation_sin.is_finite()
        {
            return Err(SimulationError::InvalidInput(
                "magnetic multipole parameters must be finite".to_owned(),
            ));
        }
        let rotation_norm = self.orientation_cos * self.orientation_cos
            + self.orientation_sin * self.orientation_sin;
        if (rotation_norm - 1.0).abs() > 32.0 * f64::EPSILON {
            return Err(SimulationError::InvalidInput(
                "magnetic multipole orientation cosine/sine must form a unit rotation".to_owned(),
            ));
        }
        if !self.validity_radius_m.is_finite() || self.validity_radius_m <= 0.0 {
            return Err(SimulationError::InvalidInput(
                "magnetic multipole validity radius must be finite and greater than zero"
                    .to_owned(),
            ));
        }
        if self.validity_z_m.iter().any(|value| !value.is_finite())
            || self.validity_z_m[0] >= self.validity_z_m[1]
        {
            return Err(SimulationError::InvalidInput(
                "magnetic multipole local-z validity bounds must be finite and increasing"
                    .to_owned(),
            ));
        }
        Ok(())
    }

    fn local_xy(self, position_m: [f64; 3]) -> [f64; 2] {
        let dx = position_m[0] - self.center_m[0];
        let dy = position_m[1] - self.center_m[1];
        [
            self.orientation_cos * dx + self.orientation_sin * dy,
            -self.orientation_sin * dx + self.orientation_cos * dy,
        ]
    }

    pub fn contains(self, position_m: [f64; 3]) -> bool {
        let local = self.local_xy(position_m);
        let local_z = position_m[2] - self.center_m[2];
        local[0].hypot(local[1]) <= self.validity_radius_m
            && local_z >= self.validity_z_m[0]
            && local_z <= self.validity_z_m[1]
    }

    pub fn magnetic_t(self, position_m: [f64; 3]) -> Result<[f64; 3], SimulationError> {
        let local = self.local_xy(position_m);
        let (real, imaginary) = complex_pow_f64(local[0], local[1], self.order - 1);
        let local_bx = self.strength_si * imaginary;
        let local_by = self.strength_si * real;
        let magnetic = [
            self.orientation_cos * local_bx - self.orientation_sin * local_by,
            self.orientation_sin * local_bx + self.orientation_cos * local_by,
            0.0,
        ];
        if magnetic.iter().any(|value| !value.is_finite()) {
            return Err(SimulationError::NumericalFailure(
                "magnetic multipole evaluation produced a non-finite component".to_owned(),
            ));
        }
        Ok(magnetic)
    }
}

fn complex_pow_f64(mut x: f64, mut y: f64, mut exponent: u32) -> (f64, f64) {
    let (mut real, mut imaginary) = (1.0, 0.0);
    while exponent > 0 {
        if exponent & 1 == 1 {
            (real, imaginary) = (real * x - imaginary * y, real * y + imaginary * x);
        }
        exponent >>= 1;
        if exponent > 0 {
            (x, y) = (x * x - y * y, 2.0 * x * y);
        }
    }
    (real, imaginary)
}

fn complex_pow_f32(mut x: f32, mut y: f32, mut exponent: u32) -> (f32, f32) {
    let (mut real, mut imaginary) = (1.0_f32, 0.0_f32);
    while exponent > 0 {
        if exponent & 1 == 1 {
            (real, imaginary) = (real * x - imaginary * y, real * y + imaginary * x);
        }
        exponent >>= 1;
        if exponent > 0 {
            (x, y) = (x * x - y * y, 2.0_f32 * x * y);
        }
    }
    (real, imaginary)
}

#[derive(Debug, Clone, PartialEq)]
pub enum StaticFieldTermV2 {
    Uniform(UniformFields),
    Glaser(GlaserMagneticField),
    ParallelPlateGap(ParallelPlateGapField),
    MagneticMultipole(MagneticMultipoleField),
}

impl StaticFieldTermV2 {
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Uniform(_) => "uniform",
            Self::Glaser(_) => "glaser_round_lens",
            Self::ParallelPlateGap(_) => "ideal_parallel_plate_gap",
            Self::MagneticMultipole(_) => "ideal_magnetic_multipole",
        }
    }

    pub(crate) fn validate(&self) -> Result<(), SimulationError> {
        match self {
            Self::Uniform(field) => field.validate(),
            Self::Glaser(field) => field.validate(),
            Self::ParallelPlateGap(field) => field.validate(),
            Self::MagneticMultipole(field) => field.validate(),
        }
    }

    pub(crate) fn contains(&self, position_m: [f64; 3]) -> bool {
        match self {
            Self::Uniform(_) => true,
            Self::Glaser(field) => field.contains(position_m),
            Self::ParallelPlateGap(field) => field.contains(position_m),
            Self::MagneticMultipole(field) => field.contains(position_m),
        }
    }

    pub(crate) fn fields_f64(
        &self,
        position_m: [f64; 3],
    ) -> Result<UniformFields, SimulationError> {
        match self {
            Self::Uniform(field) => Ok(*field),
            Self::Glaser(field) => Ok(UniformFields {
                electric_v_per_m: [0.0; 3],
                magnetic_t: field.magnetic_t(position_m)?,
            }),
            Self::ParallelPlateGap(field) => Ok(UniformFields {
                electric_v_per_m: field.electric_v_per_m(position_m),
                magnetic_t: [0.0; 3],
            }),
            Self::MagneticMultipole(field) => Ok(UniformFields {
                electric_v_per_m: [0.0; 3],
                magnetic_t: field.magnetic_t(position_m)?,
            }),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct StaticFieldProgramV2 {
    pub abi_version: u32,
    pub terms: Vec<StaticFieldTermV2>,
}

impl StaticFieldProgramV2 {
    pub fn new(terms: Vec<StaticFieldTermV2>) -> Self {
        Self {
            abi_version: STATIC_FIELD_PROGRAM_V2_ABI_VERSION,
            terms,
        }
    }

    pub fn validate(&self) -> Result<(), SimulationError> {
        if self.abi_version != STATIC_FIELD_PROGRAM_V2_ABI_VERSION {
            return Err(SimulationError::InvalidInput(format!(
                "unsupported static field program ABI version {}; expected {}",
                self.abi_version, STATIC_FIELD_PROGRAM_V2_ABI_VERSION
            )));
        }
        if self.terms.is_empty() {
            return Err(SimulationError::InvalidInput(
                "static field program ABI v2 requires at least one field term".to_owned(),
            ));
        }
        for (index, term) in self.terms.iter().enumerate() {
            term.validate().map_err(|error| {
                SimulationError::InvalidInput(format!(
                    "static field program term {index} ({}) is invalid: {error}",
                    term.kind()
                ))
            })?;
        }
        Ok(())
    }

    fn ensure_position_valid(
        &self,
        position_m: [f64; 3],
        particle_index: usize,
        sample: &str,
    ) -> Result<(), SimulationError> {
        for (term_index, term) in self.terms.iter().enumerate() {
            if !term.contains(position_m) {
                return Err(SimulationError::InvalidInput(format!(
                    "particle {particle_index} {sample} position [{:.17e}, {:.17e}, {:.17e}] m is outside static field program term {term_index} ({}) validity domain",
                    position_m[0], position_m[1], position_m[2], term.kind()
                )));
            }
        }
        Ok(())
    }

    pub fn fields_at(&self, position_m: [f64; 3]) -> Result<UniformFields, SimulationError> {
        self.ensure_position_valid(position_m, 0, "field sample")?;
        self.sample_fields_f64(position_m, false)
    }

    fn sample_fields_f64(
        &self,
        position_m: [f64; 3],
        quantize_terms_to_f32: bool,
    ) -> Result<UniformFields, SimulationError> {
        let mut electric = [0.0; 3];
        let mut magnetic = [0.0; 3];
        for term in &self.terms {
            let fields = term.fields_f64(position_m)?;
            let term_electric = if quantize_terms_to_f32 {
                quantize_vector_to_f32("static program v2 electric term", fields.electric_v_per_m)?
            } else {
                fields.electric_v_per_m
            };
            let term_magnetic = if quantize_terms_to_f32 {
                quantize_vector_to_f32("static program v2 magnetic term", fields.magnetic_t)?
            } else {
                fields.magnetic_t
            };
            for component in 0..3 {
                electric[component] += term_electric[component];
                magnetic[component] += term_magnetic[component];
            }
        }
        if electric
            .iter()
            .chain(magnetic.iter())
            .any(|value| !value.is_finite())
        {
            return Err(SimulationError::NumericalFailure(
                "static field program v2 superposition produced a non-finite component".to_owned(),
            ));
        }
        Ok(UniformFields {
            electric_v_per_m: electric,
            magnetic_t: magnetic,
        })
    }

    pub(crate) fn electric_is_zero(&self) -> bool {
        self.terms.iter().all(|term| match term {
            StaticFieldTermV2::Uniform(field) => field.electric_v_per_m == [0.0; 3],
            StaticFieldTermV2::ParallelPlateGap(field) => field.gap_voltage_v == 0.0,
            StaticFieldTermV2::Glaser(_) | StaticFieldTermV2::MagneticMultipole(_) => true,
        })
    }
}

#[derive(Debug, Clone)]
pub(crate) enum F32StaticFieldTermV2 {
    Uniform(UniformFieldsF32),
    Glaser(F32GlaserField),
    ParallelPlateGap(ParallelPlateGapFieldF32),
    MagneticMultipole(MagneticMultipoleFieldF32),
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct UniformFieldsF32 {
    electric: [f32; 3],
    magnetic: [f32; 3],
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ParallelPlateGapFieldF32 {
    axis: CartesianAxis,
    center_m: [f32; 3],
    gap_length_m: f32,
    gap_voltage_v: f32,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct MagneticMultipoleFieldF32 {
    order: u32,
    strength_si: f32,
    center_m: [f32; 3],
    orientation_cos: f32,
    orientation_sin: f32,
}

impl F32StaticFieldTermV2 {
    pub(crate) fn from_f64(term: &StaticFieldTermV2) -> Result<Self, SimulationError> {
        match term {
            StaticFieldTermV2::Uniform(field) => Ok(Self::Uniform(UniformFieldsF32 {
                electric: convert_vector_f32(
                    "program v2 uniform electric",
                    field.electric_v_per_m,
                )?,
                magnetic: convert_vector_f32("program v2 uniform magnetic", field.magnetic_t)?,
            })),
            StaticFieldTermV2::Glaser(field) => Ok(Self::Glaser(F32GlaserField::from_f64(*field)?)),
            StaticFieldTermV2::ParallelPlateGap(field) => {
                let center_m = convert_vector_f32("program v2 gap center", field.center_m)?;
                let gap_length_m =
                    checked_nonzero_f32("program v2 gap length", field.gap_length_m)?;
                let gap_voltage_v = checked_f32("program v2 gap voltage", field.gap_voltage_v)?;
                let center_axis_m = center_m[field.axis.index()];
                let half_gap_m = 0.5_f32 * gap_length_m;
                if !(center_axis_m - half_gap_m < center_axis_m
                    && center_axis_m < center_axis_m + half_gap_m)
                {
                    return Err(SimulationError::InvalidInput(
                        "program v2 gap faces collapse at float32 global-coordinate resolution"
                            .to_owned(),
                    ));
                }
                if (-gap_voltage_v / gap_length_m).is_infinite() {
                    return Err(SimulationError::InvalidInput(
                        "program v2 gap interior electric field overflows float32".to_owned(),
                    ));
                }
                Ok(Self::ParallelPlateGap(ParallelPlateGapFieldF32 {
                    axis: field.axis,
                    center_m,
                    gap_length_m,
                    gap_voltage_v,
                }))
            }
            StaticFieldTermV2::MagneticMultipole(field) => {
                Ok(Self::MagneticMultipole(MagneticMultipoleFieldF32 {
                    order: field.order,
                    strength_si: checked_f32("program v2 multipole strength", field.strength_si)?,
                    center_m: convert_vector_f32("program v2 multipole center", field.center_m)?,
                    orientation_cos: checked_f32(
                        "program v2 multipole orientation cosine",
                        field.orientation_cos,
                    )?,
                    orientation_sin: checked_f32(
                        "program v2 multipole orientation sine",
                        field.orientation_sin,
                    )?,
                }))
            }
        }
    }

    pub(crate) fn fields_at(
        &self,
        position_m: [f32; 3],
    ) -> Result<([f32; 3], [f32; 3]), SimulationError> {
        match self {
            Self::Uniform(field) => Ok((field.electric, field.magnetic)),
            Self::Glaser(field) => Ok(([0.0; 3], field.magnetic_t(position_m)?)),
            Self::ParallelPlateGap(field) => {
                let axis = field.axis.index();
                let local_axial = position_m[axis] - field.center_m[axis];
                let mut electric = [0.0_f32; 3];
                if local_axial.abs() <= 0.5_f32 * field.gap_length_m {
                    electric[axis] = -field.gap_voltage_v / field.gap_length_m;
                }
                Ok((electric, [0.0; 3]))
            }
            Self::MagneticMultipole(field) => {
                let dx = position_m[0] - field.center_m[0];
                let dy = position_m[1] - field.center_m[1];
                let local_x = field.orientation_cos * dx + field.orientation_sin * dy;
                let local_y = -field.orientation_sin * dx + field.orientation_cos * dy;
                let (real, imaginary) = complex_pow_f32(local_x, local_y, field.order - 1);
                let local_bx = field.strength_si * imaginary;
                let local_by = field.strength_si * real;
                let magnetic = [
                    field.orientation_cos * local_bx - field.orientation_sin * local_by,
                    field.orientation_sin * local_bx + field.orientation_cos * local_by,
                    0.0,
                ];
                if magnetic.iter().any(|value| !value.is_finite()) {
                    return Err(SimulationError::NumericalFailure(
                        "float32 multipole evaluation produced a non-finite component".to_owned(),
                    ));
                }
                Ok(([0.0; 3], magnetic))
            }
        }
    }
}

fn convert_vector_f32(name: &str, value: [f64; 3]) -> Result<[f32; 3], SimulationError> {
    Ok([
        checked_f32(&format!("{name} x"), value[0])?,
        checked_f32(&format!("{name} y"), value[1])?,
        checked_f32(&format!("{name} z"), value[2])?,
    ])
}

/// CPU-side prepared ABI-v2 program.  The descriptor is validated once and
/// the rounded field representation is materialized once for true-f32 runs.
/// Particle state is intentionally not retained between invocations.
#[derive(Debug)]
pub(crate) struct PreparedCpuStaticFieldProgramV2 {
    program: StaticFieldProgramV2,
    precision: Precision,
    integrator: Integrator,
    f32_terms: Option<Vec<F32StaticFieldTermV2>>,
}

impl PreparedCpuStaticFieldProgramV2 {
    pub(crate) fn new(
        program: StaticFieldProgramV2,
        precision: Precision,
        integrator: Integrator,
    ) -> Result<Self, SimulationError> {
        program.validate()?;
        let f32_terms = if precision == Precision::Float32 {
            Some(
                program
                    .terms
                    .iter()
                    .map(F32StaticFieldTermV2::from_f64)
                    .collect::<Result<Vec<_>, _>>()?,
            )
        } else {
            None
        };
        Ok(Self {
            program,
            precision,
            integrator,
            f32_terms,
        })
    }

    pub(crate) fn run(
        &self,
        particles: ParticleBatch,
        config: SimulationConfig,
        remainder_dt_s: f64,
    ) -> Result<SimulationOutcome, SimulationError> {
        run_static_field_program_v2_cpu_prepared(
            particles,
            &self.program,
            config,
            remainder_dt_s,
            self.integrator,
            self.precision,
            self.f32_terms.as_deref(),
            false,
        )
    }
}

pub fn run_static_field_program_v2_cpu_with_precision(
    particles: ParticleBatch,
    program: StaticFieldProgramV2,
    config: SimulationConfig,
    remainder_dt_s: f64,
    integrator: Integrator,
    precision: Precision,
) -> Result<SimulationOutcome, SimulationError> {
    run_static_field_program_v2_cpu_prepared(
        particles,
        &program,
        config,
        remainder_dt_s,
        integrator,
        precision,
        None,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_static_field_program_v2_cpu_prepared(
    mut particles: ParticleBatch,
    program: &StaticFieldProgramV2,
    config: SimulationConfig,
    remainder_dt_s: f64,
    integrator: Integrator,
    precision: Precision,
    prepared_f32_terms: Option<&[F32StaticFieldTermV2]>,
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
            let rounded_position = [
                checked_f32("particle x", particles.x[index])? as f64,
                checked_f32("particle y", particles.y[index])? as f64,
                checked_f32("particle z", particles.z[index])? as f64,
            ];
            program.ensure_position_valid(rounded_position, index, "float32-rounded initial")?;
        }
    }
    let diagnostic_inputs = capture_diagnostic_inputs(&particles, config.mass_kg);
    let (next_particles, work_j) = match precision {
        Precision::Float64 | Precision::MixedFloat32Fields => {
            let mut work_j = vec![0.0; particles.len()];
            advance_program_v2_f64(
                &mut particles,
                program,
                config,
                remainder_dt_s,
                integrator,
                precision == Precision::MixedFloat32Fields,
                &mut work_j,
            )?;
            (particles, work_j)
        }
        Precision::Float32 => advance_program_v2_f32(
            particles,
            program,
            config,
            remainder_dt_s,
            integrator,
            prepared_f32_terms,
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
        .map(StaticFieldTermV2::kind)
        .collect::<Vec<_>>()
        .join(",");
    let mut approximations = vec![
        "static field program ABI v2 evaluates an ordered static opcode stream at one predicted midpoint"
            .to_owned(),
    ];
    if program
        .terms
        .iter()
        .any(|term| matches!(term, StaticFieldTermV2::ParallelPlateGap(_)))
    {
        approximations.push(
            "parallel-plate gaps have abrupt closed-support faces and no fringe field".to_owned(),
        );
    }
    if program
        .terms
        .iter()
        .any(|term| matches!(term, StaticFieldTermV2::MagneticMultipole(_)))
    {
        approximations.push(
            "magnetic multipoles are ideal z-invariant current-free two-dimensional fields within hard validity domains"
                .to_owned(),
        );
    }
    match precision {
        Precision::Float64 => {}
        Precision::MixedFloat32Fields => approximations.push(
            "each ordered field-term contribution is rounded float64-to-float32-to-float64 before float64 accumulation"
                .to_owned(),
        ),
        Precision::Float32 => approximations.push(
            "boundary state, field parameters, charge, mass, and step sizes are rounded to float32; validity compares float32-rounded positions widened to float64 against float64 domains; diagnostics remain float64"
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
            physical_model: "relativistic Lorentz force in an ordered static field program",
            numerical_method: match integrator {
                Integrator::Boris => "predicted-position midpoint ABI-v2 field-program sampling with relativistic Boris momentum rotation and trapezoidal position drift",
                Integrator::HigueraCary => "predicted-position midpoint ABI-v2 field-program sampling with Higuera-Cary momentum rotation and trapezoidal position drift",
            },
            state_time_centering: "synchronized position and mechanical momentum",
            field_representation: "static field program ABI v2 ordered analytical opcodes",
            deterministic: true,
            approximations,
            selection_reason: format!(
                "CPU {} static field program ABI v2 selected for {} ordered terms [{}], remainder_dt_s={remainder_dt_s:.17e}",
                precision.as_str(),
                program.terms.len(),
                term_kinds
            ),
        },
    })
}

#[allow(clippy::too_many_arguments)]
fn advance_program_v2_f64(
    particles: &mut ParticleBatch,
    program: &StaticFieldProgramV2,
    config: SimulationConfig,
    remainder_dt_s: f64,
    integrator: Integrator,
    quantize_terms_to_f32: bool,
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
            let fields = program.sample_fields_f64(midpoint, quantize_terms_to_f32)?;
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
                        "particle {index} left a static field program v2 validity domain after step {step}: {error}"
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

fn advance_program_v2_f32(
    particles: ParticleBatch,
    program: &StaticFieldProgramV2,
    config: SimulationConfig,
    remainder_dt_s: f64,
    integrator: Integrator,
    prepared_terms: Option<&[F32StaticFieldTermV2]>,
) -> Result<(ParticleBatch, Vec<f64>), SimulationError> {
    let mut state = F32ParticleBatch::from_f64(&particles)?;
    let f32_config = F32Config::from_f64(config)?;
    let owned_terms;
    let f32_terms = match prepared_terms {
        Some(terms) => terms,
        None => {
            owned_terms = program
                .terms
                .iter()
                .map(F32StaticFieldTermV2::from_f64)
                .collect::<Result<Vec<_>, _>>()?;
            &owned_terms
        }
    };
    let remainder_f32 = if remainder_dt_s > 0.0 {
        checked_nonzero_f32("remainder_dt_s", remainder_dt_s)?
    } else {
        0.0
    };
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
        let magnetic_prefactor = f32_config.charge_c * dt_s / (2.0_f32 * f32_config.mass_kg);
        for (index, work) in work_j.iter_mut().enumerate() {
            let old_position = [state.x[index], state.y[index], state.z[index]];
            let old_momentum = [state.px[index], state.py[index], state.pz[index]];
            let old_velocity = velocity_f32(old_momentum, f32_config.mass_kg);
            let midpoint = [
                old_position[0] + 0.5_f32 * dt_s * old_velocity[0],
                old_position[1] + 0.5_f32 * dt_s * old_velocity[1],
                old_position[2] + 0.5_f32 * dt_s * old_velocity[2],
            ];
            program.ensure_position_valid(
                midpoint.map(f64::from),
                index,
                "float32 predicted midpoint",
            )?;
            let mut electric = [0.0_f32; 3];
            let mut magnetic = [0.0_f32; 3];
            for term in f32_terms {
                let (term_electric, term_magnetic) = term.fields_at(midpoint)?;
                for component in 0..3 {
                    electric[component] += term_electric[component];
                    magnetic[component] += term_magnetic[component];
                }
            }
            if electric
                .iter()
                .chain(magnetic.iter())
                .any(|value| !value.is_finite())
            {
                return Err(SimulationError::NumericalFailure(
                    "float32 static field program v2 superposition produced a non-finite component"
                        .to_owned(),
                ));
            }
            let impulse = [
                f32_config.charge_c * electric[0] * dt_s * 0.5_f32,
                f32_config.charge_c * electric[1] * dt_s * 0.5_f32,
                f32_config.charge_c * electric[2] * dt_s * 0.5_f32,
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
                0.5_f32 * dt_s * (old_velocity[0] + new_velocity[0]),
                0.5_f32 * dt_s * (old_velocity[1] + new_velocity[1]),
                0.5_f32 * dt_s * (old_velocity[2] + new_velocity[2]),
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
                        "particle {index} left a static field program v2 validity domain after step {step}: {error}"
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
