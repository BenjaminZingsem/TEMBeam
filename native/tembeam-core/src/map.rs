use std::str::FromStr;

use crate::core::{
    boris_momentum_update, boris_momentum_update_f32, capture_diagnostic_inputs, checked_f32,
    checked_nonzero_f32, finish_diagnostics_with_work, higuera_cary_momentum_update,
    higuera_cary_momentum_update_f32, velocity, velocity_f32, Backend, Integrator, ParticleBatch,
    Precision, RunMetadata, SimulationConfig, SimulationError, SimulationOutcome,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MapOutOfBoundsPolicy {
    Error,
    Zero,
    Clamp,
}

impl MapOutOfBoundsPolicy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::Zero => "zero",
            Self::Clamp => "clamp",
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn ffi_code(self) -> i32 {
        match self {
            Self::Error => 0,
            Self::Zero => 1,
            Self::Clamp => 2,
        }
    }
}

impl FromStr for MapOutOfBoundsPolicy {
    type Err = SimulationError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "error" => Ok(Self::Error),
            "zero" => Ok(Self::Zero),
            "clamp" => Ok(Self::Clamp),
            _ => Err(SimulationError::InvalidInput(format!(
                "unknown rectilinear-map out_of_bounds policy `{value}`; expected error, zero, or clamp"
            ))),
        }
    }
}

/// Static rectilinear electric/magnetic map in SI units.
///
/// Grid rows have C-order logical shape `(nx, ny, nz, 3)`: flat index
/// `((ix * ny) + iy) * nz + iz`, with `z` varying fastest.
#[derive(Debug, Clone, PartialEq)]
pub struct RectilinearFieldMap {
    pub x_m: Vec<f64>,
    pub y_m: Vec<f64>,
    pub z_m: Vec<f64>,
    pub electric_v_per_m: Vec<[f64; 3]>,
    pub magnetic_t: Vec<[f64; 3]>,
    pub out_of_bounds: MapOutOfBoundsPolicy,
}

impl RectilinearFieldMap {
    pub fn validate(&self) -> Result<(), SimulationError> {
        validate_axis("x", &self.x_m)?;
        validate_axis("y", &self.y_m)?;
        validate_axis("z", &self.z_m)?;
        let grid_len = self
            .x_m
            .len()
            .checked_mul(self.y_m.len())
            .and_then(|value| value.checked_mul(self.z_m.len()))
            .ok_or_else(|| {
                SimulationError::InvalidInput(
                    "rectilinear map grid shape overflows addressable length".to_owned(),
                )
            })?;
        for (name, values) in [
            ("electric_v_per_m", &self.electric_v_per_m),
            ("magnetic_t", &self.magnetic_t),
        ] {
            if values.len() != grid_len {
                return Err(SimulationError::InvalidInput(format!(
                    "rectilinear map `{name}` has {} rows, expected {grid_len} for shape ({}, {}, {})",
                    values.len(),
                    self.x_m.len(),
                    self.y_m.len(),
                    self.z_m.len()
                )));
            }
            for (row, vector) in values.iter().enumerate() {
                if let Some(component) = vector.iter().position(|value| !value.is_finite()) {
                    return Err(SimulationError::InvalidInput(format!(
                        "rectilinear map `{name}` row {row} component {component} is non-finite"
                    )));
                }
            }
        }
        Ok(())
    }

    pub fn grid_shape(&self) -> [usize; 3] {
        [self.x_m.len(), self.y_m.len(), self.z_m.len()]
    }

    pub(crate) fn resident_map_bytes(
        &self,
        precision: Precision,
    ) -> Result<usize, SimulationError> {
        let scalar_bytes = if precision == Precision::Float64 {
            8
        } else {
            4
        };
        let axis_scalars = self
            .x_m
            .len()
            .checked_add(self.y_m.len())
            .and_then(|value| value.checked_add(self.z_m.len()))
            .ok_or_else(|| {
                SimulationError::InvalidInput("map axis storage size overflow".to_owned())
            })?;
        let field_scalars = self.electric_v_per_m.len().checked_mul(6).ok_or_else(|| {
            SimulationError::InvalidInput("map field storage size overflow".to_owned())
        })?;
        axis_scalars
            .checked_add(field_scalars)
            .and_then(|value| value.checked_mul(scalar_bytes))
            .ok_or_else(|| {
                SimulationError::InvalidInput("map resident byte size overflow".to_owned())
            })
    }

    pub(crate) fn electric_is_zero(&self) -> bool {
        self.electric_v_per_m.iter().all(|value| *value == [0.0; 3])
    }

    pub(crate) fn contains(&self, position_m: [f64; 3]) -> bool {
        position_m[0] >= self.x_m[0]
            && position_m[0] <= self.x_m[self.x_m.len() - 1]
            && position_m[1] >= self.y_m[0]
            && position_m[1] <= self.y_m[self.y_m.len() - 1]
            && position_m[2] >= self.z_m[0]
            && position_m[2] <= self.z_m[self.z_m.len() - 1]
    }

    fn ensure_returned_position(
        &self,
        position_m: [f64; 3],
        particle: usize,
    ) -> Result<(), SimulationError> {
        if self.out_of_bounds != MapOutOfBoundsPolicy::Error || self.contains(position_m) {
            return Ok(());
        }
        Err(SimulationError::InvalidInput(format!(
            "particle {particle} returned position [{:.17e}, {:.17e}, {:.17e}] m is outside the rectilinear map domain under out_of_bounds=error",
            position_m[0], position_m[1], position_m[2]
        )))
    }

    pub fn sample(&self, position_m: [f64; 3]) -> Result<([f64; 3], [f64; 3]), SimulationError> {
        if position_m.iter().any(|value| !value.is_finite()) {
            return Err(SimulationError::NumericalFailure(
                "rectilinear map received a non-finite sample position".to_owned(),
            ));
        }
        let outside = !self.contains(position_m);
        match self.out_of_bounds {
            MapOutOfBoundsPolicy::Error if outside => {
                return Err(SimulationError::InvalidInput(format!(
                    "rectilinear map sample position [{:.17e}, {:.17e}, {:.17e}] m is outside the declared domain under out_of_bounds=error",
                    position_m[0], position_m[1], position_m[2]
                )))
            }
            MapOutOfBoundsPolicy::Zero if outside => return Ok(([0.0; 3], [0.0; 3])),
            _ => {}
        }
        let position = [
            position_m[0].clamp(self.x_m[0], self.x_m[self.x_m.len() - 1]),
            position_m[1].clamp(self.y_m[0], self.y_m[self.y_m.len() - 1]),
            position_m[2].clamp(self.z_m[0], self.z_m[self.z_m.len() - 1]),
        ];
        let (ix, tx) = interval_f64(&self.x_m, position[0]);
        let (iy, ty) = interval_f64(&self.y_m, position[1]);
        let (iz, tz) = interval_f64(&self.z_m, position[2]);
        Ok((
            interpolate_f64(self, &self.electric_v_per_m, ix, iy, iz, tx, ty, tz),
            interpolate_f64(self, &self.magnetic_t, ix, iy, iz, tx, ty, tz),
        ))
    }
}

fn validate_axis(name: &str, axis: &[f64]) -> Result<(), SimulationError> {
    if axis.len() < 2 {
        return Err(SimulationError::InvalidInput(format!(
            "rectilinear map `{name}` axis must contain at least two coordinates"
        )));
    }
    for (index, value) in axis.iter().enumerate() {
        if !value.is_finite() {
            return Err(SimulationError::InvalidInput(format!(
                "rectilinear map `{name}` axis coordinate {index} is non-finite"
            )));
        }
        if index > 0 && *value <= axis[index - 1] {
            return Err(SimulationError::InvalidInput(format!(
                "rectilinear map `{name}` axis must be strictly increasing; coordinate {index} is not greater than its predecessor"
            )));
        }
    }
    Ok(())
}

fn interval_f64(axis: &[f64], coordinate: f64) -> (usize, f64) {
    if coordinate >= axis[axis.len() - 1] {
        return (axis.len() - 2, 1.0);
    }
    let upper = axis.partition_point(|value| *value <= coordinate);
    let lower = upper.saturating_sub(1).min(axis.len() - 2);
    let fraction = (coordinate - axis[lower]) / (axis[lower + 1] - axis[lower]);
    (lower, fraction)
}

#[allow(clippy::too_many_arguments)]
fn interpolate_f64(
    map: &RectilinearFieldMap,
    values: &[[f64; 3]],
    ix: usize,
    iy: usize,
    iz: usize,
    tx: f64,
    ty: f64,
    tz: f64,
) -> [f64; 3] {
    let mut result = [0.0; 3];
    for dx in 0..=1 {
        let wx = if dx == 0 { 1.0 - tx } else { tx };
        for dy in 0..=1 {
            let wy = if dy == 0 { 1.0 - ty } else { ty };
            for dz in 0..=1 {
                let wz = if dz == 0 { 1.0 - tz } else { tz };
                let index = ((ix + dx) * map.y_m.len() + iy + dy) * map.z_m.len() + iz + dz;
                let weight = wx * wy * wz;
                for (result_component, value_component) in
                    result.iter_mut().zip(values[index].iter())
                {
                    *result_component += weight * value_component;
                }
            }
        }
    }
    result
}

pub fn run_rectilinear_map_cpu_with_precision(
    mut particles: ParticleBatch,
    map: RectilinearFieldMap,
    config: SimulationConfig,
    remainder_dt_s: f64,
    integrator: Integrator,
    precision: Precision,
) -> Result<SimulationOutcome, SimulationError> {
    particles.validate()?;
    map.validate()?;
    config.validate()?;
    validate_remainder(config.dt_s, remainder_dt_s)?;
    let diagnostic_inputs = capture_diagnostic_inputs(&particles, config.mass_kg);
    let electric_is_zero = map.electric_is_zero();
    let (particles, work_j) = match precision {
        Precision::Float64 => {
            let mut work_j = vec![0.0; particles.len()];
            for _ in 0..config.steps {
                advance_map_f64(
                    &mut particles,
                    &map,
                    config,
                    config.dt_s,
                    integrator,
                    precision,
                    &mut work_j,
                )?;
            }
            if remainder_dt_s > 0.0 {
                advance_map_f64(
                    &mut particles,
                    &map,
                    config,
                    remainder_dt_s,
                    integrator,
                    precision,
                    &mut work_j,
                )?;
            }
            (particles, work_j)
        }
        Precision::MixedFloat32Fields => {
            let f32_map = F32Map::from_f64(&map)?;
            let mut work_j = vec![0.0; particles.len()];
            for _ in 0..config.steps {
                advance_map_mixed(
                    &mut particles,
                    &map,
                    &f32_map,
                    config,
                    config.dt_s,
                    integrator,
                    &mut work_j,
                )?;
            }
            if remainder_dt_s > 0.0 {
                advance_map_mixed(
                    &mut particles,
                    &map,
                    &f32_map,
                    config,
                    remainder_dt_s,
                    integrator,
                    &mut work_j,
                )?;
            }
            (particles, work_j)
        }
        Precision::Float32 => run_map_f32(particles, &map, config, remainder_dt_s, integrator)?,
    };
    let mut diagnostics = finish_diagnostics_with_work(
        &particles,
        diagnostic_inputs,
        &work_j,
        electric_is_zero,
        config,
    )?;
    if remainder_dt_s > 0.0 {
        diagnostics.steps += 1;
        diagnostics.simulated_time_s += remainder_dt_s;
    }
    let resident_map_bytes = map.resident_map_bytes(precision)?;
    let mut approximations = vec![format!(
        "trilinear rectilinear-map interpolation; out_of_bounds={}",
        map.out_of_bounds.as_str()
    )];
    match precision {
        Precision::Float64 => {}
        Precision::Float32 => approximations.push("boundary state, axes, map values, charge, mass, and step sizes rounded to float32; output widened to float64".to_owned()),
        Precision::MixedFloat32Fields => approximations.push("map axes, payload, coordinate gather, and trilinear interpolation use float32; original-domain validity, particle state, and pusher use float64; gathered components widen float32-to-float64 before each update".to_owned()),
    }
    Ok(SimulationOutcome {
        particles,
        diagnostics,
        metadata: RunMetadata {
            backend_requested: "cpu".to_owned(),
            backend_used: match precision {
                Precision::Float64 => Backend::CpuF64,
                Precision::Float32 => Backend::CpuF32,
                Precision::MixedFloat32Fields => Backend::CpuMixedFloat32Fields,
            },
            precision: precision.as_str(),
            state_precision: precision.state_precision(),
            field_precision: precision.field_precision(),
            diagnostics_precision: "float64",
            precision_contract: precision.precision_contract(),
            integrator,
            physical_model: "relativistic Lorentz force in prescribed static rectilinear electric/magnetic field maps",
            numerical_method: match integrator {
                Integrator::Boris => "predicted-position midpoint trilinear map gather with relativistic Boris momentum rotation and trapezoidal position drift",
                Integrator::HigueraCary => "predicted-position midpoint trilinear map gather with Higuera-Cary momentum rotation and trapezoidal position drift",
            },
            state_time_centering: "synchronized position and mechanical momentum",
            field_representation: "static rectilinear SI E/B grids with trilinear interpolation",
            deterministic: true,
            approximations,
            selection_reason: format!(
                "CPU {} rectilinear-map backend explicitly selected for shape {:?}, out_of_bounds={}, resident_map_bytes={resident_map_bytes}",
                precision.as_str(), map.grid_shape(), map.out_of_bounds.as_str()
            ),
        },
    })
}

pub(crate) fn validate_remainder(dt_s: f64, remainder_dt_s: f64) -> Result<(), SimulationError> {
    if !remainder_dt_s.is_finite() || remainder_dt_s < 0.0 || remainder_dt_s >= dt_s {
        return Err(SimulationError::InvalidInput(format!(
            "remainder_dt_s must be finite and satisfy 0 <= remainder_dt_s < dt_s ({dt_s:.17e}); received {remainder_dt_s:.17e}"
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn advance_map_f64(
    particles: &mut ParticleBatch,
    map: &RectilinearFieldMap,
    config: SimulationConfig,
    dt_s: f64,
    integrator: Integrator,
    precision: Precision,
    work_j: &mut [f64],
) -> Result<(), SimulationError> {
    let magnetic_prefactor = config.charge_c * dt_s / (2.0 * config.mass_kg);
    for (index, work_j) in work_j.iter_mut().enumerate().take(particles.len()) {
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
        let (mut electric, mut magnetic) = map.sample(midpoint).map_err(|error| {
            SimulationError::InvalidInput(format!("particle {index} predicted midpoint: {error}"))
        })?;
        if precision == Precision::MixedFloat32Fields {
            for component in 0..3 {
                electric[component] =
                    f64::from(checked_f32("gathered electric field", electric[component])?);
                magnetic[component] =
                    f64::from(checked_f32("gathered magnetic field", magnetic[component])?);
            }
        }
        let half_impulse = [
            config.charge_c * electric[0] * dt_s * 0.5,
            config.charge_c * electric[1] * dt_s * 0.5,
            config.charge_c * electric[2] * dt_s * 0.5,
        ];
        let new_momentum = match integrator {
            Integrator::Boris => boris_momentum_update(
                old_momentum,
                half_impulse,
                magnetic,
                magnetic_prefactor,
                config.mass_kg,
            ),
            Integrator::HigueraCary => higuera_cary_momentum_update(
                old_momentum,
                half_impulse,
                magnetic,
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
        map.ensure_returned_position(new_position, index)?;
        *work_j += config.charge_c
            * (electric[0] * displacement[0]
                + electric[1] * displacement[1]
                + electric[2] * displacement[2]);
        particles.x[index] = new_position[0];
        particles.y[index] = new_position[1];
        particles.z[index] = new_position[2];
        particles.px[index] = new_momentum[0];
        particles.py[index] = new_momentum[1];
        particles.pz[index] = new_momentum[2];
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub(crate) struct F32Map {
    pub(crate) x: Vec<f32>,
    pub(crate) y: Vec<f32>,
    pub(crate) z: Vec<f32>,
    pub(crate) electric: Vec<[f32; 3]>,
    pub(crate) magnetic: Vec<[f32; 3]>,
    pub(crate) original_bounds: [[f64; 2]; 3],
    pub(crate) policy: MapOutOfBoundsPolicy,
}

impl F32Map {
    pub(crate) fn from_f64(map: &RectilinearFieldMap) -> Result<Self, SimulationError> {
        let convert_axis = |name: &str, axis: &[f64]| -> Result<Vec<f32>, SimulationError> {
            let converted: Vec<f32> = axis
                .iter()
                .enumerate()
                .map(|(index, value)| checked_f32(&format!("map {name}[{index}]"), *value))
                .collect::<Result<_, _>>()?;
            if converted.windows(2).any(|window| window[0] >= window[1]) {
                return Err(SimulationError::InvalidInput(format!(
                    "rectilinear map `{name}` axis is not strictly increasing after float32 conversion"
                )));
            }
            Ok(converted)
        };
        let convert_grid =
            |name: &str, values: &[[f64; 3]]| -> Result<Vec<[f32; 3]>, SimulationError> {
                values
                    .iter()
                    .enumerate()
                    .map(|(row, value)| {
                        Ok([
                            checked_f32(&format!("map {name}[{row},0]"), value[0])?,
                            checked_f32(&format!("map {name}[{row},1]"), value[1])?,
                            checked_f32(&format!("map {name}[{row},2]"), value[2])?,
                        ])
                    })
                    .collect()
            };
        Ok(Self {
            x: convert_axis("x", &map.x_m)?,
            y: convert_axis("y", &map.y_m)?,
            z: convert_axis("z", &map.z_m)?,
            electric: convert_grid("electric", &map.electric_v_per_m)?,
            magnetic: convert_grid("magnetic", &map.magnetic_t)?,
            original_bounds: [
                [map.x_m[0], map.x_m[map.x_m.len() - 1]],
                [map.y_m[0], map.y_m[map.y_m.len() - 1]],
                [map.z_m[0], map.z_m[map.z_m.len() - 1]],
            ],
            policy: map.out_of_bounds,
        })
    }

    fn contains_f64(&self, position: [f32; 3]) -> bool {
        (0..3).all(|axis| {
            let coordinate = f64::from(position[axis]);
            coordinate >= self.original_bounds[axis][0]
                && coordinate <= self.original_bounds[axis][1]
        })
    }

    pub(crate) fn sample(
        &self,
        position: [f32; 3],
    ) -> Result<([f32; 3], [f32; 3]), SimulationError> {
        let outside = !self.contains_f64(position);
        match self.policy {
            MapOutOfBoundsPolicy::Error if outside => {
                return Err(SimulationError::InvalidInput(
                    "float32 sample is outside the declared rectilinear map domain under out_of_bounds=error".to_owned(),
                ))
            }
            MapOutOfBoundsPolicy::Zero if outside => return Ok(([0.0; 3], [0.0; 3])),
            _ => {}
        }
        let position = [
            position[0].clamp(self.x[0], self.x[self.x.len() - 1]),
            position[1].clamp(self.y[0], self.y[self.y.len() - 1]),
            position[2].clamp(self.z[0], self.z[self.z.len() - 1]),
        ];
        let (ix, tx) = interval_f32(&self.x, position[0]);
        let (iy, ty) = interval_f32(&self.y, position[1]);
        let (iz, tz) = interval_f32(&self.z, position[2]);
        Ok((
            interpolate_f32(self, &self.electric, ix, iy, iz, tx, ty, tz),
            interpolate_f32(self, &self.magnetic, ix, iy, iz, tx, ty, tz),
        ))
    }

    pub(crate) fn sample_from_f64(
        &self,
        position: [f64; 3],
    ) -> Result<([f32; 3], [f32; 3]), SimulationError> {
        if position.iter().any(|value| !value.is_finite()) {
            return Err(SimulationError::NumericalFailure(
                "mixed-precision map received a non-finite sample position".to_owned(),
            ));
        }
        let outside = (0..3).any(|axis| {
            position[axis] < self.original_bounds[axis][0]
                || position[axis] > self.original_bounds[axis][1]
        });
        match self.policy {
            MapOutOfBoundsPolicy::Error if outside => {
                return Err(SimulationError::InvalidInput(
                    "mixed-precision sample is outside the declared rectilinear map domain under out_of_bounds=error".to_owned(),
                ))
            }
            MapOutOfBoundsPolicy::Zero if outside => return Ok(([0.0; 3], [0.0; 3])),
            _ => {}
        }
        let rounded = [
            checked_f32("mixed map sample x", position[0])?,
            checked_f32("mixed map sample y", position[1])?,
            checked_f32("mixed map sample z", position[2])?,
        ];
        let rounded = [
            rounded[0].clamp(self.x[0], self.x[self.x.len() - 1]),
            rounded[1].clamp(self.y[0], self.y[self.y.len() - 1]),
            rounded[2].clamp(self.z[0], self.z[self.z.len() - 1]),
        ];
        let (ix, tx) = interval_f32(&self.x, rounded[0]);
        let (iy, ty) = interval_f32(&self.y, rounded[1]);
        let (iz, tz) = interval_f32(&self.z, rounded[2]);
        Ok((
            interpolate_f32(self, &self.electric, ix, iy, iz, tx, ty, tz),
            interpolate_f32(self, &self.magnetic, ix, iy, iz, tx, ty, tz),
        ))
    }
}

#[allow(clippy::too_many_arguments)]
fn advance_map_mixed(
    particles: &mut ParticleBatch,
    original_map: &RectilinearFieldMap,
    map: &F32Map,
    config: SimulationConfig,
    dt_s: f64,
    integrator: Integrator,
    work_j: &mut [f64],
) -> Result<(), SimulationError> {
    let magnetic_prefactor = config.charge_c * dt_s / (2.0 * config.mass_kg);
    for (index, work_j) in work_j.iter_mut().enumerate().take(particles.len()) {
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
        let (electric_f32, magnetic_f32) = map.sample_from_f64(midpoint).map_err(|error| {
            SimulationError::InvalidInput(format!("particle {index} predicted midpoint: {error}"))
        })?;
        let electric = electric_f32.map(f64::from);
        let magnetic = magnetic_f32.map(f64::from);
        let impulse = [
            config.charge_c * electric[0] * dt_s * 0.5,
            config.charge_c * electric[1] * dt_s * 0.5,
            config.charge_c * electric[2] * dt_s * 0.5,
        ];
        let new_momentum = match integrator {
            Integrator::Boris => boris_momentum_update(
                old_momentum,
                impulse,
                magnetic,
                magnetic_prefactor,
                config.mass_kg,
            ),
            Integrator::HigueraCary => higuera_cary_momentum_update(
                old_momentum,
                impulse,
                magnetic,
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
        original_map.ensure_returned_position(new_position, index)?;
        *work_j += config.charge_c
            * (electric[0] * displacement[0]
                + electric[1] * displacement[1]
                + electric[2] * displacement[2]);
        particles.x[index] = new_position[0];
        particles.y[index] = new_position[1];
        particles.z[index] = new_position[2];
        particles.px[index] = new_momentum[0];
        particles.py[index] = new_momentum[1];
        particles.pz[index] = new_momentum[2];
    }
    Ok(())
}

fn interval_f32(axis: &[f32], coordinate: f32) -> (usize, f32) {
    if coordinate >= axis[axis.len() - 1] {
        return (axis.len() - 2, 1.0);
    }
    let upper = axis.partition_point(|value| *value <= coordinate);
    let lower = upper.saturating_sub(1).min(axis.len() - 2);
    (
        lower,
        (coordinate - axis[lower]) / (axis[lower + 1] - axis[lower]),
    )
}

#[allow(clippy::too_many_arguments)]
fn interpolate_f32(
    map: &F32Map,
    values: &[[f32; 3]],
    ix: usize,
    iy: usize,
    iz: usize,
    tx: f32,
    ty: f32,
    tz: f32,
) -> [f32; 3] {
    let mut result = [0.0_f32; 3];
    for dx in 0..=1 {
        let wx = if dx == 0 { 1.0 - tx } else { tx };
        for dy in 0..=1 {
            let wy = if dy == 0 { 1.0 - ty } else { ty };
            for dz in 0..=1 {
                let wz = if dz == 0 { 1.0 - tz } else { tz };
                let index = ((ix + dx) * map.y.len() + iy + dy) * map.z.len() + iz + dz;
                let weight = wx * wy * wz;
                for (result_component, value_component) in
                    result.iter_mut().zip(values[index].iter())
                {
                    *result_component += weight * value_component;
                }
            }
        }
    }
    result
}

fn run_map_f32(
    particles: ParticleBatch,
    map: &RectilinearFieldMap,
    config: SimulationConfig,
    remainder_dt_s: f64,
    integrator: Integrator,
) -> Result<(ParticleBatch, Vec<f64>), SimulationError> {
    let f32_map = F32Map::from_f64(map)?;
    let mut x: Vec<f32> = particles
        .x
        .iter()
        .map(|v| checked_f32("particle x", *v))
        .collect::<Result<_, _>>()?;
    let mut y: Vec<f32> = particles
        .y
        .iter()
        .map(|v| checked_f32("particle y", *v))
        .collect::<Result<_, _>>()?;
    let mut z: Vec<f32> = particles
        .z
        .iter()
        .map(|v| checked_f32("particle z", *v))
        .collect::<Result<_, _>>()?;
    let mut px: Vec<f32> = particles
        .px
        .iter()
        .map(|v| checked_f32("particle px", *v))
        .collect::<Result<_, _>>()?;
    let mut py: Vec<f32> = particles
        .py
        .iter()
        .map(|v| checked_f32("particle py", *v))
        .collect::<Result<_, _>>()?;
    let mut pz: Vec<f32> = particles
        .pz
        .iter()
        .map(|v| checked_f32("particle pz", *v))
        .collect::<Result<_, _>>()?;
    let charge = checked_nonzero_f32("charge_c", config.charge_c)?;
    let mass = checked_nonzero_f32("mass_kg", config.mass_kg)?;
    let dt = checked_nonzero_f32("dt_s", config.dt_s)?;
    let remainder = if remainder_dt_s > 0.0 {
        checked_nonzero_f32("remainder_dt_s", remainder_dt_s)?
    } else {
        0.0
    };
    if remainder >= dt && remainder > 0.0 {
        return Err(SimulationError::InvalidInput(
            "remainder_dt_s is not smaller than dt_s after float32 conversion".to_owned(),
        ));
    }
    let mut work = vec![0.0; particles.len()];
    for _ in 0..config.steps {
        advance_map_f32(
            &mut x, &mut y, &mut z, &mut px, &mut py, &mut pz, &f32_map, charge, mass, dt,
            integrator, &mut work,
        )?;
    }
    if remainder > 0.0 {
        advance_map_f32(
            &mut x, &mut y, &mut z, &mut px, &mut py, &mut pz, &f32_map, charge, mass, remainder,
            integrator, &mut work,
        )?;
    }
    Ok((
        ParticleBatch {
            x: x.into_iter().map(f64::from).collect(),
            y: y.into_iter().map(f64::from).collect(),
            z: z.into_iter().map(f64::from).collect(),
            px: px.into_iter().map(f64::from).collect(),
            py: py.into_iter().map(f64::from).collect(),
            pz: pz.into_iter().map(f64::from).collect(),
        },
        work,
    ))
}

#[allow(clippy::too_many_arguments)]
fn advance_map_f32(
    x: &mut [f32],
    y: &mut [f32],
    z: &mut [f32],
    px: &mut [f32],
    py: &mut [f32],
    pz: &mut [f32],
    map: &F32Map,
    charge: f32,
    mass: f32,
    dt: f32,
    integrator: Integrator,
    work: &mut [f64],
) -> Result<(), SimulationError> {
    let magnetic_prefactor = charge * dt / (2.0 * mass);
    for index in 0..x.len() {
        let old_position = [x[index], y[index], z[index]];
        let old_momentum = [px[index], py[index], pz[index]];
        let old_velocity = velocity_f32(old_momentum, mass);
        let midpoint = [
            old_position[0] + 0.5 * dt * old_velocity[0],
            old_position[1] + 0.5 * dt * old_velocity[1],
            old_position[2] + 0.5 * dt * old_velocity[2],
        ];
        let (electric, magnetic) = map.sample(midpoint).map_err(|error| {
            SimulationError::InvalidInput(format!("particle {index} predicted midpoint: {error}"))
        })?;
        let impulse = [
            charge * electric[0] * dt * 0.5,
            charge * electric[1] * dt * 0.5,
            charge * electric[2] * dt * 0.5,
        ];
        let new_momentum = match integrator {
            Integrator::Boris => {
                boris_momentum_update_f32(old_momentum, impulse, magnetic, magnetic_prefactor, mass)
            }
            Integrator::HigueraCary => higuera_cary_momentum_update_f32(
                old_momentum,
                impulse,
                magnetic,
                magnetic_prefactor,
                mass,
            ),
        };
        let new_velocity = velocity_f32(new_momentum, mass);
        let displacement = [
            0.5 * dt * (old_velocity[0] + new_velocity[0]),
            0.5 * dt * (old_velocity[1] + new_velocity[1]),
            0.5 * dt * (old_velocity[2] + new_velocity[2]),
        ];
        let new_position = [
            old_position[0] + displacement[0],
            old_position[1] + displacement[1],
            old_position[2] + displacement[2],
        ];
        if map.policy == MapOutOfBoundsPolicy::Error && !map.contains_f64(new_position) {
            return Err(SimulationError::InvalidInput(format!("particle {index} returned state is outside the rectilinear map domain under out_of_bounds=error")));
        }
        work[index] += f64::from(charge)
            * (f64::from(electric[0]) * f64::from(displacement[0])
                + f64::from(electric[1]) * f64::from(displacement[1])
                + f64::from(electric[2]) * f64::from(displacement[2]));
        x[index] = new_position[0];
        y[index] = new_position[1];
        z[index] = new_position[2];
        px[index] = new_momentum[0];
        py[index] = new_momentum[1];
        pz[index] = new_momentum[2];
    }
    Ok(())
}
