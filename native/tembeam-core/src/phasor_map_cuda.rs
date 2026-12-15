//! Prepared CUDA field evaluation for import-canonical electric phasor maps.
//! This module does not yet dispatch particle trajectories through the map.

use crate::core::{checked_f32, SimulationError};
use crate::phasor_map::{ElectricPhasorMapV1, ElectricPhasorSignV1};
use crate::sha256::{hex, Sha256};
use std::ffi::c_void;
use std::ptr::NonNull;

/// Field-array storage only. Geometry, interpolation and RF phase use FP64.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElectricPhasorFieldPrecisionV1 {
    Float64,
    Float32,
}

impl ElectricPhasorFieldPrecisionV1 {
    pub fn scalar_bytes(self) -> u32 {
        match self {
            Self::Float64 => 8,
            Self::Float32 => 4,
        }
    }
}

#[derive(Debug, Clone, Copy)]
#[repr(C)]
struct HostDescriptorV1 {
    abi_version: u64,
    device_index: i32,
    field_scalar_bytes: u32,
    x: *const f64,
    y: *const f64,
    z: *const f64,
    nx: u64,
    ny: u64,
    nz: u64,
    electric_real_global_xyz: *const f64,
    electric_imag_global_xyz: *const f64,
    rotation_local_to_global: [f64; 9],
    translation_global_m: [f64; 3],
    frequency_hz: f64,
    phase_at_reference_rad: f64,
    reference_time_s: f64,
    phasor_sign: i32,
    reserved_zero: u32,
}

/// Cumulative counters for one prepared device owner. Query counters include
/// successful transfers from numerically failed queries; map uploads stay five.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct ElectricPhasorMapCudaInfoV1 {
    pub abi_version: u64,
    pub device_index: i32,
    pub field_scalar_bytes: u32,
    pub resident_map_bytes: u64,
    pub map_upload_count: u64,
    pub sample_call_count: u64,
    pub query_upload_count: u64,
    pub query_download_count: u64,
    pub query_upload_bytes: u64,
    pub query_download_bytes: u64,
}

#[derive(Debug, Default, Clone, Copy)]
#[repr(C)]
struct FailureV1 {
    present: u32,
    kind: u32,
    sample_index: u64,
}

extern "C" {
    fn tembeam_cuda_electric_phasor_map_create_v1(
        descriptor: *const HostDescriptorV1,
        output: *mut *mut c_void,
        info: *mut ElectricPhasorMapCudaInfoV1,
    ) -> i32;
    fn tembeam_cuda_electric_phasor_map_sample_v1(
        handle: *mut c_void,
        positions: *const f64,
        times: *const f64,
        count: u64,
        electric: *mut f64,
        failure: *mut FailureV1,
        info: *mut ElectricPhasorMapCudaInfoV1,
    ) -> i32;
    fn tembeam_cuda_electric_phasor_map_close_v1(handle: *mut c_void) -> i32;
}

fn backend_error(operation: &str, status: i32) -> SimulationError {
    SimulationError::BackendFailure(format!(
        "electric phasor CUDA {operation} failed with runtime status {status}"
    ))
}

fn invalid(message: &str) -> SimulationError {
    SimulationError::InvalidInput(message.to_owned())
}

fn expected_bytes(
    map: &ElectricPhasorMapV1,
    precision: ElectricPhasorFieldPrecisionV1,
) -> Result<u64, SimulationError> {
    let axes = map
        .x_local_m
        .len()
        .checked_add(map.y_local_m.len())
        .and_then(|count| count.checked_add(map.z_local_m.len()))
        .and_then(|count| count.checked_mul(8));
    let fields = map
        .electric_real_global_v_per_m_peak
        .len()
        .checked_mul(6)
        .and_then(|count| count.checked_mul(precision.scalar_bytes() as usize));
    let total = axes
        .zip(fields)
        .and_then(|(axes, fields)| axes.checked_add(fields))
        .ok_or_else(|| invalid("electric phasor CUDA map byte size overflow"))?;
    u64::try_from(total).map_err(|_| invalid("electric phasor CUDA byte size exceeds u64"))
}

fn storage_identity(
    map: &ElectricPhasorMapV1,
    source: &str,
    precision: ElectricPhasorFieldPrecisionV1,
) -> Result<String, SimulationError> {
    let mut hash = Sha256::new();
    hash.update(b"tembeam.electric-phasor-map.cuda-storage.v1\0");
    hash.update(source.as_bytes());
    hash.update(&precision.scalar_bytes().to_le_bytes());
    for values in [
        &map.electric_real_global_v_per_m_peak,
        &map.electric_imag_global_v_per_m_peak,
    ] {
        for row in values {
            for value in row {
                match precision {
                    ElectricPhasorFieldPrecisionV1::Float64 => hash.update(&value.to_le_bytes()),
                    ElectricPhasorFieldPrecisionV1::Float32 => hash.update(
                        &checked_f32("electric phasor field storage", *value)?.to_le_bytes(),
                    ),
                }
            }
        }
    }
    Ok(hex(hash.finalize()))
}

/// Unique device-map owner. Mutable sample access prevents concurrent close or
/// counter updates. CUDA failures invalidate sampling but retain cleanup ownership.
#[derive(Debug)]
pub struct PreparedCudaElectricPhasorMapV1 {
    handle: Option<NonNull<c_void>>,
    usable: bool,
    source_content_sha256: String,
    storage_identity_sha256: String,
    info: ElectricPhasorMapCudaInfoV1,
}

// The handle uniquely owns immutable device buffers. Every native operation
// selects the stored CUDA device, and mutable Rust access serializes sampling
// and close. Moving this owner to another host thread is therefore safe; shared
// unsynchronized access is deliberately not enabled (no Sync implementation).
unsafe impl Send for PreparedCudaElectricPhasorMapV1 {}

impl PreparedCudaElectricPhasorMapV1 {
    /// Borrowed only by an enclosing unique transport owner which retains this
    /// child until its transport handle is consumed. Never exposed to Python.
    pub(crate) fn borrowed_transport_handle(&self) -> Result<*const c_void, SimulationError> {
        self.handle
            .filter(|_| self.usable)
            .map(|handle| handle.as_ptr().cast_const())
            .ok_or_else(|| invalid("electric phasor CUDA owner is closed or failed"))
    }

    pub fn new(
        map: &ElectricPhasorMapV1,
        precision: ElectricPhasorFieldPrecisionV1,
        device_index: usize,
    ) -> Result<Self, SimulationError> {
        let source_content_sha256 = map.content_sha256()?;
        let storage_identity_sha256 = storage_identity(map, &source_content_sha256, precision)?;
        let resident_map_bytes = expected_bytes(map, precision)?;
        let device_index = i32::try_from(device_index)
            .map_err(|_| invalid("electric phasor CUDA device index exceeds i32"))?;
        if device_index as usize >= crate::cuda::device_count()? {
            return Err(SimulationError::BackendUnavailable(format!(
                "electric phasor CUDA device {device_index} is not available"
            )));
        }
        let descriptor = HostDescriptorV1 {
            abi_version: 1,
            device_index,
            field_scalar_bytes: precision.scalar_bytes(),
            x: map.x_local_m.as_ptr(),
            y: map.y_local_m.as_ptr(),
            z: map.z_local_m.as_ptr(),
            nx: map.x_local_m.len() as u64,
            ny: map.y_local_m.len() as u64,
            nz: map.z_local_m.len() as u64,
            electric_real_global_xyz: map.electric_real_global_v_per_m_peak.as_ptr().cast(),
            electric_imag_global_xyz: map.electric_imag_global_v_per_m_peak.as_ptr().cast(),
            rotation_local_to_global: std::array::from_fn(|index| {
                map.rotation_local_to_global[index / 3][index % 3]
            }),
            translation_global_m: map.translation_global_m,
            frequency_hz: map.frequency_hz,
            phase_at_reference_rad: map.phase_at_reference_rad,
            reference_time_s: map.reference_time_s,
            phasor_sign: match map.phasor_sign {
                ElectricPhasorSignV1::Negative => -1,
                ElectricPhasorSignV1::Positive => 1,
            },
            reserved_zero: 0,
        };
        let mut raw_handle = std::ptr::null_mut();
        let mut info = ElectricPhasorMapCudaInfoV1::default();
        // The validated descriptor arrays remain borrowed for the synchronous
        // create call; native code copies them into a unique device owner.
        let status = unsafe {
            tembeam_cuda_electric_phasor_map_create_v1(&descriptor, &mut raw_handle, &mut info)
        };
        let handle = NonNull::new(raw_handle);
        if status != 0 {
            if let Some(handle) = handle {
                unsafe { tembeam_cuda_electric_phasor_map_close_v1(handle.as_ptr()) };
            }
            return Err(backend_error("create", status));
        }
        let mut owner = Self {
            handle,
            usable: true,
            source_content_sha256,
            storage_identity_sha256,
            info,
        };
        if handle.is_none()
            || info.abi_version != 1
            || info.device_index != device_index
            || info.field_scalar_bytes != precision.scalar_bytes()
            || info.resident_map_bytes != resident_map_bytes
            || info.map_upload_count != 5
            || info.sample_call_count != 0
            || info.query_upload_count != 0
            || info.query_download_count != 0
            || info.query_upload_bytes != 0
            || info.query_download_bytes != 0
        {
            owner.usable = false;
            return Err(SimulationError::BackendFailure(
                "electric phasor CUDA create returned invalid owner telemetry".to_owned(),
            ));
        }
        Ok(owner)
    }

    pub fn source_content_sha256(&self) -> &str {
        &self.source_content_sha256
    }

    /// Binds source identity, selected storage width, and encoded field values.
    pub fn storage_identity_sha256(&self) -> &str {
        &self.storage_identity_sha256
    }

    pub fn info(&self) -> ElectricPhasorMapCudaInfoV1 {
        self.info
    }

    pub fn is_closed(&self) -> bool {
        self.handle.is_none()
    }

    /// Return global electric vectors. The magnetic contribution is exactly
    /// zero. Each position has an independent absolute query time.
    pub fn sample_electric(
        &mut self,
        positions_m: &[[f64; 3]],
        times_s: &[f64],
    ) -> Result<Vec<[f64; 3]>, SimulationError> {
        let handle = self
            .handle
            .filter(|_| self.usable)
            .ok_or_else(|| invalid("electric phasor CUDA owner is closed or failed"))?;
        if positions_m.len() != times_s.len() {
            return Err(invalid("electric phasor CUDA position/time lengths differ"));
        }
        let count = positions_m.len();
        if count == 0 {
            return Ok(Vec::new());
        }
        count
            .checked_mul(4)
            .and_then(|value| value.checked_mul(8))
            .ok_or_else(|| invalid("electric phasor CUDA query byte size overflow"))?;
        let mut output = Vec::new();
        output.try_reserve_exact(count).map_err(|error| {
            SimulationError::BackendFailure(format!(
                "electric phasor CUDA host result allocation failed: {error}"
            ))
        })?;
        output.resize(count, [0.0_f64; 3]);
        let mut failure = FailureV1::default();
        let mut next_info = self.info;
        // Array rows are contiguous triples. Output is private until CUDA and
        // numerical/telemetry checks all succeed; an Err discards it entirely.
        let status = unsafe {
            tembeam_cuda_electric_phasor_map_sample_v1(
                handle.as_ptr(),
                positions_m.as_ptr().cast(),
                times_s.as_ptr(),
                count as u64,
                output.as_mut_ptr().cast(),
                &mut failure,
                &mut next_info,
            )
        };
        if status != 0 {
            self.usable = false;
            return Err(backend_error("sample", status));
        }
        let query_count = count as u64;
        let expected_upload_bytes = query_count
            .checked_mul(32)
            .and_then(|bytes| self.info.query_upload_bytes.checked_add(bytes));
        let expected_download_bytes = query_count
            .checked_mul(if failure.present == 1 { 4 } else { 28 })
            .and_then(|bytes| self.info.query_download_bytes.checked_add(bytes));
        let expected_download_count = self
            .info
            .query_download_count
            .checked_add(if failure.present == 1 { 1 } else { 2 });
        if next_info.abi_version != self.info.abi_version
            || next_info.device_index != self.info.device_index
            || next_info.field_scalar_bytes != self.info.field_scalar_bytes
            || next_info.resident_map_bytes != self.info.resident_map_bytes
            || next_info.map_upload_count != self.info.map_upload_count
            || self.info.sample_call_count.checked_add(1) != Some(next_info.sample_call_count)
            || self.info.query_upload_count.checked_add(2) != Some(next_info.query_upload_count)
            || expected_download_count != Some(next_info.query_download_count)
            || expected_upload_bytes != Some(next_info.query_upload_bytes)
            || expected_download_bytes != Some(next_info.query_download_bytes)
            || failure.present > 1
            || (failure.present == 0 && (failure.kind != 0 || failure.sample_index != 0))
            || (failure.present == 1
                && (!(1..=6).contains(&failure.kind) || failure.sample_index >= count as u64))
        {
            self.usable = false;
            return Err(SimulationError::BackendFailure(
                "electric phasor CUDA sample returned invalid telemetry".to_owned(),
            ));
        }
        self.info = next_info;
        if failure.present != 0 {
            return Err(SimulationError::NumericalFailure(format!(
                "electric phasor CUDA sample {} failed at kind {}",
                failure.sample_index, failure.kind
            )));
        }
        if output.iter().flatten().any(|value| !value.is_finite()) {
            self.usable = false;
            return Err(SimulationError::BackendFailure(
                "electric phasor CUDA sample returned non-finite output without a failure record"
                    .to_owned(),
            ));
        }
        Ok(output)
    }

    pub fn close(&mut self) -> Result<(), SimulationError> {
        self.usable = false;
        if let Some(handle) = self.handle.take() {
            let status = unsafe { tembeam_cuda_electric_phasor_map_close_v1(handle.as_ptr()) };
            if status != 0 {
                return Err(backend_error("close", status));
            }
        }
        Ok(())
    }
}

impl Drop for PreparedCudaElectricPhasorMapV1 {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
