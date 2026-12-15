use crate::core::SimulationError;
use crate::sha256::{hex, Sha256};

const ROTATION_TOLERANCE: f64 = 2.0e-15;

/// Sign convention for the time dependence of a complex electric phasor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElectricPhasorSignV1 {
    /// `exp(-i omega (t - t0))`.
    Negative,
    /// `exp(+i omega (t - t0))`.
    Positive,
}

impl ElectricPhasorSignV1 {
    fn multiplier(self) -> f64 {
        match self {
            Self::Negative => -1.0,
            Self::Positive => 1.0,
        }
    }

    fn code(self) -> u8 {
        match self {
            Self::Negative => 0,
            Self::Positive => 1,
        }
    }
}

/// A rectilinear complex electric-phasor map in its import-confirmed form.
///
/// Field rows have C-order logical shape `(nx, ny, nz, 3)`, with `z` varying
/// fastest. The field components are already SI, peak-scaled, and expressed in
/// the global vector frame. Consequently, `rotation_local_to_global` is used
/// only to transform a global sample position into local grid coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct ElectricPhasorMapV1 {
    pub x_local_m: Vec<f64>,
    pub y_local_m: Vec<f64>,
    pub z_local_m: Vec<f64>,
    pub electric_real_global_v_per_m_peak: Vec<[f64; 3]>,
    pub electric_imag_global_v_per_m_peak: Vec<[f64; 3]>,
    pub rotation_local_to_global: [[f64; 3]; 3],
    pub translation_global_m: [f64; 3],
    pub frequency_hz: f64,
    pub phase_at_reference_rad: f64,
    pub reference_time_s: f64,
    pub phasor_sign: ElectricPhasorSignV1,
}

impl ElectricPhasorMapV1 {
    /// Validate all descriptor data and all sizes needed by the sampler.
    pub fn validate(&self) -> Result<(), SimulationError> {
        validate_axis("x_local_m", &self.x_local_m)?;
        validate_axis("y_local_m", &self.y_local_m)?;
        validate_axis("z_local_m", &self.z_local_m)?;

        let grid_len = self
            .x_local_m
            .len()
            .checked_mul(self.y_local_m.len())
            .and_then(|value| value.checked_mul(self.z_local_m.len()))
            .ok_or_else(|| {
                invalid("electric phasor map grid shape overflows addressable length")
            })?;
        validate_field(
            "electric_real_global_v_per_m_peak",
            &self.electric_real_global_v_per_m_peak,
            grid_len,
            self.grid_shape(),
        )?;
        validate_field(
            "electric_imag_global_v_per_m_peak",
            &self.electric_imag_global_v_per_m_peak,
            grid_len,
            self.grid_shape(),
        )?;
        validate_rotation(self.rotation_local_to_global)?;
        validate_vector("translation_global_m", self.translation_global_m)?;
        if !self.frequency_hz.is_finite() || self.frequency_hz <= 0.0 {
            return Err(invalid(
                "electric phasor map frequency_hz must be positive and finite",
            ));
        }
        for (name, value) in [
            ("phase_at_reference_rad", self.phase_at_reference_rad),
            ("reference_time_s", self.reference_time_s),
        ] {
            if !value.is_finite() {
                return Err(invalid(format!(
                    "electric phasor map {name} must be finite"
                )));
            }
        }
        Ok(())
    }

    pub fn grid_shape(&self) -> [usize; 3] {
        [
            self.x_local_m.len(),
            self.y_local_m.len(),
            self.z_local_m.len(),
        ]
    }

    /// Stable SHA-256 over every validated semantic field of this descriptor.
    pub fn content_sha256(&self) -> Result<String, SimulationError> {
        self.validate()?;
        Ok(hex(content_digest(self)))
    }

    /// Consume and validate this descriptor once for repeated hot sampling.
    pub fn prepare(self) -> Result<PreparedElectricPhasorMapV1, SimulationError> {
        self.validate()?;
        let content_sha256 = hex(content_digest(&self));
        Ok(PreparedElectricPhasorMapV1 {
            descriptor: self,
            content_sha256,
        })
    }
}

/// Immutable, validated owner used for repeated CPU sampling.
#[derive(Debug, Clone)]
pub struct PreparedElectricPhasorMapV1 {
    descriptor: ElectricPhasorMapV1,
    content_sha256: String,
}

impl PreparedElectricPhasorMapV1 {
    pub fn descriptor(&self) -> &ElectricPhasorMapV1 {
        &self.descriptor
    }

    pub fn content_sha256(&self) -> &str {
        &self.content_sha256
    }

    /// Sample electric and magnetic fields at a global position and time.
    ///
    /// The local map domain is closed. A point outside any axis returns exact
    /// electric and magnetic zero; no clamping, tolerance, or extrapolation is
    /// applied. The magnetic field is always exactly zero.
    pub fn sample(
        &self,
        global_position_m: [f64; 3],
        time_s: f64,
    ) -> Result<([f64; 3], [f64; 3]), SimulationError> {
        if global_position_m.iter().any(|value| !value.is_finite()) {
            return Err(numerical(
                "electric phasor map received a non-finite global sample position",
            ));
        }
        if !time_s.is_finite() {
            return Err(numerical(
                "electric phasor map received a non-finite sample time",
            ));
        }

        let map = &self.descriptor;
        let mut displacement = [0.0; 3];
        for component in 0..3 {
            displacement[component] =
                global_position_m[component] - map.translation_global_m[component];
            ensure_finite_arithmetic(displacement[component], "global-position translation")?;
        }
        let mut local = [0.0; 3];
        for (local_component, local_value) in local.iter_mut().enumerate() {
            *local_value = map.rotation_local_to_global[0][local_component] * displacement[0]
                + map.rotation_local_to_global[1][local_component] * displacement[1]
                + map.rotation_local_to_global[2][local_component] * displacement[2];
            ensure_finite_arithmetic(*local_value, "global-to-local position transform")?;
        }

        if outside(&map.x_local_m, local[0])
            || outside(&map.y_local_m, local[1])
            || outside(&map.z_local_m, local[2])
        {
            return Ok(([0.0; 3], [0.0; 3]));
        }

        let (ix, tx) = interval(&map.x_local_m, local[0])?;
        let (iy, ty) = interval(&map.y_local_m, local[1])?;
        let (iz, tz) = interval(&map.z_local_m, local[2])?;
        let (real, imag) = interpolate_complex(map, ix, iy, iz, tx, ty, tz)?;

        let elapsed_s = time_s - map.reference_time_s;
        ensure_finite_arithmetic(elapsed_s, "sample-time offset")?;
        let theta = map.phase_at_reference_rad
            + map.phasor_sign.multiplier() * std::f64::consts::TAU * map.frequency_hz * elapsed_s;
        ensure_finite_arithmetic(theta, "electric phasor phase evaluation")?;
        let cosine = theta.cos();
        let sine = theta.sin();
        ensure_finite_arithmetic(cosine, "electric phasor cosine")?;
        ensure_finite_arithmetic(sine, "electric phasor sine")?;

        let mut electric = [0.0; 3];
        for component in 0..3 {
            electric[component] = real[component] * cosine - imag[component] * sine;
            ensure_finite_arithmetic(electric[component], "electric phasor reconstruction")?;
        }
        Ok((electric, [0.0; 3]))
    }
}

fn invalid(message: impl Into<String>) -> SimulationError {
    SimulationError::InvalidInput(message.into())
}

fn numerical(message: impl Into<String>) -> SimulationError {
    SimulationError::NumericalFailure(message.into())
}

fn ensure_finite_arithmetic(value: f64, operation: &str) -> Result<(), SimulationError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(numerical(format!(
            "electric phasor map produced non-finite arithmetic during {operation}"
        )))
    }
}

fn validate_axis(name: &str, axis: &[f64]) -> Result<(), SimulationError> {
    if axis.len() < 2 {
        return Err(invalid(format!(
            "electric phasor map {name} axis must contain at least two coordinates"
        )));
    }
    for (index, value) in axis.iter().enumerate() {
        if !value.is_finite() {
            return Err(invalid(format!(
                "electric phasor map {name} coordinate {index} is non-finite"
            )));
        }
        if index > 0 {
            if *value <= axis[index - 1] {
                return Err(invalid(format!(
                    "electric phasor map {name} axis must be strictly increasing; coordinate {index} is not greater than its predecessor"
                )));
            }
            if !(*value - axis[index - 1]).is_finite() {
                return Err(invalid(format!(
                    "electric phasor map {name} interval ending at coordinate {index} has non-finite width"
                )));
            }
        }
    }
    Ok(())
}

fn validate_field(
    name: &str,
    values: &[[f64; 3]],
    expected_len: usize,
    shape: [usize; 3],
) -> Result<(), SimulationError> {
    if values.len() != expected_len {
        return Err(invalid(format!(
            "electric phasor map {name} has {} rows, expected {expected_len} for shape ({}, {}, {})",
            values.len(), shape[0], shape[1], shape[2]
        )));
    }
    for (row, vector) in values.iter().enumerate() {
        if let Some(component) = vector.iter().position(|value| !value.is_finite()) {
            return Err(invalid(format!(
                "electric phasor map {name} row {row} component {component} is non-finite"
            )));
        }
    }
    Ok(())
}

fn validate_vector(name: &str, vector: [f64; 3]) -> Result<(), SimulationError> {
    if let Some(component) = vector.iter().position(|value| !value.is_finite()) {
        return Err(invalid(format!(
            "electric phasor map {name} component {component} is non-finite"
        )));
    }
    Ok(())
}

fn validate_rotation(rotation: [[f64; 3]; 3]) -> Result<(), SimulationError> {
    for (row, vector) in rotation.iter().enumerate() {
        if let Some(column) = vector.iter().position(|value| !value.is_finite()) {
            return Err(invalid(format!(
                "electric phasor map rotation_local_to_global row {row} column {column} is non-finite"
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
                return Err(invalid(
                    "electric phasor map rotation_local_to_global must be orthonormal within absolute tolerance 2e-15",
                ));
            }
        }
    }
    let determinant = rotation[0][0]
        * (rotation[1][1] * rotation[2][2] - rotation[1][2] * rotation[2][1])
        - rotation[0][1] * (rotation[1][0] * rotation[2][2] - rotation[1][2] * rotation[2][0])
        + rotation[0][2] * (rotation[1][0] * rotation[2][1] - rotation[1][1] * rotation[2][0]);
    if !determinant.is_finite() || (determinant - 1.0).abs() > ROTATION_TOLERANCE {
        return Err(invalid(
            "electric phasor map rotation_local_to_global must have determinant +1 within absolute tolerance 2e-15",
        ));
    }
    Ok(())
}

fn outside(axis: &[f64], coordinate: f64) -> bool {
    coordinate < axis[0] || coordinate > axis[axis.len() - 1]
}

fn interval(axis: &[f64], coordinate: f64) -> Result<(usize, f64), SimulationError> {
    if coordinate == axis[axis.len() - 1] {
        return Ok((axis.len() - 2, 1.0));
    }
    let upper = axis.partition_point(|value| *value <= coordinate);
    let lower = upper.saturating_sub(1).min(axis.len() - 2);
    let fraction = (coordinate - axis[lower]) / (axis[lower + 1] - axis[lower]);
    ensure_finite_arithmetic(fraction, "grid-cell fraction")?;
    Ok((lower, fraction))
}

#[allow(clippy::too_many_arguments)]
fn interpolate_complex(
    map: &ElectricPhasorMapV1,
    ix: usize,
    iy: usize,
    iz: usize,
    tx: f64,
    ty: f64,
    tz: f64,
) -> Result<([f64; 3], [f64; 3]), SimulationError> {
    let mut real = [0.0; 3];
    let mut imag = [0.0; 3];
    let ny = map.y_local_m.len();
    let nz = map.z_local_m.len();
    for dx in 0..=1 {
        let wx = if dx == 0 { 1.0 - tx } else { tx };
        for dy in 0..=1 {
            let wy = if dy == 0 { 1.0 - ty } else { ty };
            for dz in 0..=1 {
                let wz = if dz == 0 { 1.0 - tz } else { tz };
                let weight = wx * wy * wz;
                let index = ((ix + dx) * ny + iy + dy) * nz + iz + dz;
                for component in 0..3 {
                    real[component] +=
                        weight * map.electric_real_global_v_per_m_peak[index][component];
                    imag[component] +=
                        weight * map.electric_imag_global_v_per_m_peak[index][component];
                }
            }
        }
    }
    for value in real.into_iter().chain(imag) {
        ensure_finite_arithmetic(value, "complex trilinear interpolation")?;
    }
    Ok((real, imag))
}

fn content_digest(map: &ElectricPhasorMapV1) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"tembeam.electric-phasor-map.v1\0");
    update_f64_slice(&mut hasher, &map.x_local_m);
    update_f64_slice(&mut hasher, &map.y_local_m);
    update_f64_slice(&mut hasher, &map.z_local_m);
    update_vectors(&mut hasher, &map.electric_real_global_v_per_m_peak);
    update_vectors(&mut hasher, &map.electric_imag_global_v_per_m_peak);
    for row in map.rotation_local_to_global {
        for value in row {
            update_f64(&mut hasher, value);
        }
    }
    for value in map.translation_global_m {
        update_f64(&mut hasher, value);
    }
    update_f64(&mut hasher, map.frequency_hz);
    update_f64(&mut hasher, map.phase_at_reference_rad);
    update_f64(&mut hasher, map.reference_time_s);
    hasher.update(&[map.phasor_sign.code()]);
    hasher.finalize()
}

fn update_len(hasher: &mut Sha256, length: usize) {
    hasher.update(&(length as u64).to_le_bytes());
}

fn update_f64(hasher: &mut Sha256, value: f64) {
    hasher.update(&value.to_bits().to_le_bytes());
}

fn update_f64_slice(hasher: &mut Sha256, values: &[f64]) {
    update_len(hasher, values.len());
    for value in values {
        update_f64(hasher, *value);
    }
}

fn update_vectors(hasher: &mut Sha256, values: &[[f64; 3]]) {
    update_len(hasher, values.len());
    for vector in values {
        for value in vector {
            update_f64(hasher, *value);
        }
    }
}
