//! CUDA execution for the bounded direct electrostatic Coulomb N-body validator.

use crate::collective::{
    capture_direct_coulomb_diagnostics_v1, direct_coulomb_limitations_v1,
    finish_direct_coulomb_diagnostics_v1, finish_direct_coulomb_diagnostics_v2,
    promote_direct_coulomb_metadata_v2, DirectCoulombConfigV1, DirectCoulombMetadataV1,
    DirectCoulombOutcomeV1, DirectCoulombOutcomeV2, DirectCoulombPrecisionV1,
    DIRECT_COULOMB_NBODY_V1,
};
use crate::core::{checked_f32, checked_nonzero_f32, ParticleBatch, SimulationError};
use std::ffi::{c_char, c_int, c_void, CStr};

const FAILURE_NONE: u64 = u64::MAX;
#[allow(dead_code)] // Frozen legacy packed-key ABI constants.
const FAILURE_INDEX_BITS: u32 = 12;
#[allow(dead_code)]
const FAILURE_STAGE_BITS: u32 = 2;
#[allow(dead_code)]
const FAILURE_STAGE_SHIFT: u32 = 2 * FAILURE_INDEX_BITS;
#[allow(dead_code)]
const FAILURE_STEP_SHIFT: u32 = FAILURE_STAGE_SHIFT + FAILURE_STAGE_BITS;
#[allow(dead_code)]
const FAILURE_INDEX_MASK: u64 = (1_u64 << FAILURE_INDEX_BITS) - 1;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
struct DirectCoulombCudaInfoV1 {
    contract_version: u64,
    state_upload_count: u64,
    state_download_count: u64,
    force_evaluation_count: u64,
    kernel_launch_count: u64,
    resident_state_bytes: u64,
    resident_force_bytes: u64,
    failure_key: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[repr(C)]
#[allow(dead_code)] // Frozen raw CUDA v2 layout.
struct DirectCoulombCudaInfoV2 {
    contract_version: u64,
    state_upload_count: u64,
    state_download_count: u64,
    force_evaluation_count: u64,
    kernel_launch_count: u64,
    resident_state_bytes: u64,
    resident_force_bytes: u64,
    failure_key: u64,
    diagnostic_download_count: u64,
    resident_diagnostic_bytes: u64,
    minimum_pair_separation_m: f64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
struct CudaU128V1 {
    low: u64,
    high: u64,
}

impl CudaU128V1 {
    fn as_u128(self) -> u128 {
        u128::from(self.low) | (u128::from(self.high) << 64)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
struct CoulombFailureRecordV1 {
    present: u32,
    stage: u32,
    step_index: u64,
    first_index: u64,
    second_index: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[repr(C)]
struct DirectCoulombCudaInfoV3 {
    contract_version: u64,
    state_upload_count: u64,
    state_download_count: u64,
    force_evaluation_count: CudaU128V1,
    kernel_launch_count: CudaU128V1,
    resident_state_bytes: u64,
    resident_force_bytes: u64,
    failure: CoulombFailureRecordV1,
    diagnostic_download_count: u64,
    resident_diagnostic_bytes: u64,
    resident_failure_bytes: u64,
    failure_flag_download_count: u64,
    failure_candidate_download_count: u64,
    failure_candidate_download_bytes: u64,
    minimum_pair_separation_m: f64,
}

#[allow(dead_code)]
impl DirectCoulombCudaInfoV2 {
    fn v1_execution_fields(self) -> DirectCoulombCudaInfoV1 {
        DirectCoulombCudaInfoV1 {
            contract_version: 1,
            state_upload_count: self.state_upload_count,
            state_download_count: self.state_download_count,
            force_evaluation_count: self.force_evaluation_count,
            kernel_launch_count: self.kernel_launch_count,
            resident_state_bytes: self.resident_state_bytes,
            resident_force_bytes: self.resident_force_bytes,
            failure_key: self.failure_key,
        }
    }
}

impl DirectCoulombCudaInfoV3 {
    fn v1_execution_fields(self) -> Result<DirectCoulombCudaInfoV1, SimulationError> {
        Ok(DirectCoulombCudaInfoV1 {
            contract_version: 1,
            state_upload_count: self.state_upload_count,
            state_download_count: self.state_download_count,
            force_evaluation_count: u64::try_from(self.force_evaluation_count.as_u128()).map_err(
                |_| {
                    SimulationError::BackendFailure(
                        "direct Coulomb CUDA force-evaluation telemetry is not representable in the public v1 result"
                            .to_owned(),
                    )
                },
            )?,
            kernel_launch_count: u64::try_from(self.kernel_launch_count.as_u128()).map_err(
                |_| {
                    SimulationError::BackendFailure(
                        "direct Coulomb CUDA kernel-launch telemetry is not representable in the public v1 result"
                            .to_owned(),
                    )
                },
            )?,
            resident_state_bytes: self.resident_state_bytes,
            resident_force_bytes: self.resident_force_bytes,
            failure_key: FAILURE_NONE,
        })
    }
}

#[allow(dead_code)] // Legacy raw symbols remain declared for ABI review coverage.
extern "C" {
    fn tembeam_cuda_run_direct_coulomb_v1_f64(
        device_index: c_int,
        particle_count: usize,
        x: *mut f64,
        y: *mut f64,
        z: *mut f64,
        px: *mut f64,
        py: *mut f64,
        pz: *mut f64,
        charge_c: f64,
        mass_kg: f64,
        dt_s: f64,
        steps: u64,
        epsilon_m: f64,
        info: *mut DirectCoulombCudaInfoV1,
    ) -> c_int;
    fn tembeam_cuda_run_direct_coulomb_v1_f32(
        device_index: c_int,
        particle_count: usize,
        x: *mut f32,
        y: *mut f32,
        z: *mut f32,
        px: *mut f32,
        py: *mut f32,
        pz: *mut f32,
        charge_c: f64,
        mass_kg: f64,
        dt_s: f64,
        steps: u64,
        epsilon_m: f64,
        info: *mut DirectCoulombCudaInfoV1,
    ) -> c_int;
    fn tembeam_cuda_run_direct_coulomb_v2_f64(
        device_index: c_int,
        particle_count: usize,
        x: *mut f64,
        y: *mut f64,
        z: *mut f64,
        px: *mut f64,
        py: *mut f64,
        pz: *mut f64,
        charge_c: f64,
        mass_kg: f64,
        dt_s: f64,
        steps: u64,
        epsilon_m: f64,
        info: *mut DirectCoulombCudaInfoV2,
    ) -> c_int;
    fn tembeam_cuda_run_direct_coulomb_v2_f32(
        device_index: c_int,
        particle_count: usize,
        x: *mut f32,
        y: *mut f32,
        z: *mut f32,
        px: *mut f32,
        py: *mut f32,
        pz: *mut f32,
        charge_c: f64,
        mass_kg: f64,
        dt_s: f64,
        steps: u64,
        epsilon_m: f64,
        info: *mut DirectCoulombCudaInfoV2,
    ) -> c_int;
    fn tembeam_cuda_run_direct_coulomb_v3_f64(
        device_index: c_int,
        particle_count: u64,
        x: *mut f64,
        y: *mut f64,
        z: *mut f64,
        px: *mut f64,
        py: *mut f64,
        pz: *mut f64,
        charge_c: f64,
        mass_kg: f64,
        dt_s: f64,
        steps: u64,
        epsilon_m: f64,
        info: *mut DirectCoulombCudaInfoV3,
    ) -> c_int;
    fn tembeam_cuda_run_direct_coulomb_v3_f32(
        device_index: c_int,
        particle_count: u64,
        x: *mut f32,
        y: *mut f32,
        z: *mut f32,
        px: *mut f32,
        py: *mut f32,
        pz: *mut f32,
        charge_c: f64,
        mass_kg: f64,
        dt_s: f64,
        steps: u64,
        epsilon_m: f64,
        info: *mut DirectCoulombCudaInfoV3,
    ) -> c_int;
    fn cudaGetErrorString(error: c_int) -> *const c_char;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DirectCoulombCudaFailureStageV1 {
    InitialForce,
    KickDrift,
    UpdatedForce,
    FinalKick,
}

impl DirectCoulombCudaFailureStageV1 {
    fn from_code(value: u64) -> Result<Self, SimulationError> {
        match value {
            0 => Ok(Self::InitialForce),
            1 => Ok(Self::KickDrift),
            2 => Ok(Self::UpdatedForce),
            3 => Ok(Self::FinalKick),
            _ => Err(SimulationError::BackendFailure(format!(
                "direct Coulomb CUDA returned unknown failure stage {value}"
            ))),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::InitialForce => "initial_force",
            Self::KickDrift => "kick_drift",
            Self::UpdatedForce => "updated_force",
            Self::FinalKick => "final_kick",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DecodedDirectCoulombCudaFailureV1 {
    step_index: u64,
    stage: DirectCoulombCudaFailureStageV1,
    first_index: usize,
    second_index: usize,
}

#[allow(dead_code)]
fn decode_failure_key(
    key: u64,
) -> Result<Option<DecodedDirectCoulombCudaFailureV1>, SimulationError> {
    if key == FAILURE_NONE {
        return Ok(None);
    }
    let stage_code = (key >> FAILURE_STAGE_SHIFT) & ((1_u64 << FAILURE_STAGE_BITS) - 1);
    Ok(Some(DecodedDirectCoulombCudaFailureV1 {
        step_index: key >> FAILURE_STEP_SHIFT,
        stage: DirectCoulombCudaFailureStageV1::from_code(stage_code)?,
        first_index: usize::try_from((key >> FAILURE_INDEX_BITS) & FAILURE_INDEX_MASK).map_err(
            |_| {
                SimulationError::BackendFailure(
                    "direct Coulomb CUDA first failure index is not representable".to_owned(),
                )
            },
        )?,
        second_index: usize::try_from(key & FAILURE_INDEX_MASK).map_err(|_| {
            SimulationError::BackendFailure(
                "direct Coulomb CUDA second failure index is not representable".to_owned(),
            )
        })?,
    }))
}

fn decode_failure_record(
    record: CoulombFailureRecordV1,
    particle_count: usize,
) -> Result<Option<DecodedDirectCoulombCudaFailureV1>, SimulationError> {
    match record.present {
        0 => {
            if record.stage != 0
                || record.step_index != 0
                || record.first_index != 0
                || record.second_index != 0
            {
                return Err(SimulationError::BackendFailure(
                    "direct Coulomb CUDA returned a noncanonical absent failure record".to_owned(),
                ));
            }
            Ok(None)
        }
        1 => {
            let stage = DirectCoulombCudaFailureStageV1::from_code(u64::from(record.stage))?;
            if matches!(stage, DirectCoulombCudaFailureStageV1::InitialForce)
                && record.step_index != 0
            {
                return Err(SimulationError::BackendFailure(
                    "direct Coulomb CUDA returned initial-force failure at a nonzero step"
                        .to_owned(),
                ));
            }
            let first_index = usize::try_from(record.first_index).map_err(|_| {
                SimulationError::BackendFailure(
                    "direct Coulomb CUDA first failure index is not representable".to_owned(),
                )
            })?;
            let second_index = usize::try_from(record.second_index).map_err(|_| {
                SimulationError::BackendFailure(
                    "direct Coulomb CUDA second failure index is not representable".to_owned(),
                )
            })?;
            if first_index >= particle_count || second_index >= particle_count {
                return Err(SimulationError::BackendFailure(format!(
                    "direct Coulomb CUDA returned out-of-range failure pair ({first_index}, {second_index}) for {particle_count} particles"
                )));
            }
            Ok(Some(DecodedDirectCoulombCudaFailureV1 {
                step_index: record.step_index,
                stage,
                first_index,
                second_index,
            }))
        }
        value => Err(SimulationError::BackendFailure(format!(
            "direct Coulomb CUDA returned invalid failure presence value {value}"
        ))),
    }
}

fn check_cuda(status: c_int, operation: &str) -> Result<(), SimulationError> {
    if status == 0 {
        return Ok(());
    }
    // SAFETY: CUDA accepts every runtime error code and returns a pointer to a
    // static NUL-terminated string. Handle a defensive null result explicitly.
    let pointer = unsafe { cudaGetErrorString(status) };
    let description = if pointer.cast::<c_void>().is_null() {
        "unknown CUDA error".to_owned()
    } else {
        // SAFETY: non-null CUDA error descriptions are static C strings.
        unsafe { CStr::from_ptr(pointer) }
            .to_string_lossy()
            .into_owned()
    };
    Err(SimulationError::BackendFailure(format!(
        "failed to {operation}: CUDA error {status} ({description})"
    )))
}

fn vec_f32(name: &str, values: &[f64]) -> Result<Vec<f32>, SimulationError> {
    values
        .iter()
        .enumerate()
        .map(|(index, value)| checked_f32(&format!("{name}[{index}]"), *value))
        .collect()
}

fn validate_float32_contract(config: DirectCoulombConfigV1) -> Result<(), SimulationError> {
    let charge = checked_nonzero_f32("direct Coulomb charge_c", config.charge_c)?;
    let mass = checked_nonzero_f32("direct Coulomb mass_kg", config.mass_kg)?;
    let dt = checked_nonzero_f32("direct Coulomb dt_s", config.dt_s)?;
    let epsilon = checked_f32(
        "direct Coulomb softening length_m",
        config.softening.length_m(),
    )?;
    if config.softening.length_m() > 0.0 && epsilon <= 0.0 {
        return Err(SimulationError::InvalidInput(
            "direct Coulomb Plummer softening length collapses after float32 conversion".to_owned(),
        ));
    }
    let coulomb_charge_squared =
        (crate::collective::COULOMB_CONSTANT_N_M2_PER_C2 as f32 * charge) * charge;
    if !coulomb_charge_squared.is_finite() || coulomb_charge_squared <= 0.0 {
        return Err(SimulationError::InvalidInput(
            "direct Coulomb charge produces an unrepresentable float32 force prefactor".to_owned(),
        ));
    }
    if !mass.is_finite() || !dt.is_finite() {
        return Err(SimulationError::InvalidInput(
            "direct Coulomb mass or time step is unrepresentable in float32".to_owned(),
        ));
    }
    Ok(())
}

fn validate_public_cuda_telemetry(steps: u64) -> Result<(), SimulationError> {
    steps
        .checked_mul(3)
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| {
            SimulationError::InvalidInput(
                "direct Coulomb CUDA kernel-launch count exceeds the public u64 result representation"
                    .to_owned(),
            )
        })?;
    Ok(())
}

#[allow(dead_code)]
fn validate_success_info(
    info: DirectCoulombCudaInfoV1,
    particle_count: usize,
    steps: u64,
    scalar_bytes: u64,
) -> Result<(), SimulationError> {
    let expected_force_evaluations = steps.checked_add(1).ok_or_else(|| {
        SimulationError::BackendFailure(
            "direct Coulomb CUDA force-evaluation count overflowed".to_owned(),
        )
    })?;
    let expected_kernel_launches = steps
        .checked_mul(3)
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| {
            SimulationError::BackendFailure(
                "direct Coulomb CUDA kernel-launch count overflowed".to_owned(),
            )
        })?;
    let particle_count = u64::try_from(particle_count).map_err(|_| {
        SimulationError::BackendFailure(
            "direct Coulomb CUDA particle count is not representable".to_owned(),
        )
    })?;
    let expected_state_bytes = particle_count
        .checked_mul(6)
        .and_then(|value| value.checked_mul(scalar_bytes))
        .ok_or_else(|| {
            SimulationError::BackendFailure(
                "direct Coulomb CUDA resident-state byte count overflowed".to_owned(),
            )
        })?;
    let expected_force_bytes = particle_count
        .checked_mul(3)
        .and_then(|value| value.checked_mul(scalar_bytes))
        .ok_or_else(|| {
            SimulationError::BackendFailure(
                "direct Coulomb CUDA resident-force byte count overflowed".to_owned(),
            )
        })?;
    if info.contract_version != 1
        || info.state_upload_count != 1
        || info.state_download_count != 1
        || info.force_evaluation_count != expected_force_evaluations
        || info.kernel_launch_count != expected_kernel_launches
        || info.resident_state_bytes != expected_state_bytes
        || info.resident_force_bytes != expected_force_bytes
        || info.failure_key != FAILURE_NONE
    {
        return Err(SimulationError::BackendFailure(format!(
            "direct Coulomb CUDA returned inconsistent telemetry: {info:?}"
        )));
    }
    Ok(())
}

#[allow(dead_code)]
fn validate_success_info_v2(
    info: DirectCoulombCudaInfoV2,
    particle_count: usize,
    steps: u64,
    scalar_bytes: u64,
) -> Result<Option<f64>, SimulationError> {
    validate_success_info(
        info.v1_execution_fields(),
        particle_count,
        steps,
        scalar_bytes,
    )?;
    if info.contract_version != 2
        || info.diagnostic_download_count != 1
        || info.resident_diagnostic_bytes != 8
    {
        return Err(SimulationError::BackendFailure(format!(
            "direct Coulomb CUDA v2 returned inconsistent diagnostic telemetry: {info:?}"
        )));
    }
    if particle_count == 1 {
        if !info.minimum_pair_separation_m.is_infinite()
            || info.minimum_pair_separation_m.is_sign_negative()
        {
            return Err(SimulationError::BackendFailure(format!(
                "direct Coulomb CUDA v2 returned a pair minimum for one particle: {info:?}"
            )));
        }
        Ok(None)
    } else if info.minimum_pair_separation_m.is_finite() && info.minimum_pair_separation_m >= 0.0 {
        Ok(Some(info.minimum_pair_separation_m))
    } else {
        Err(SimulationError::BackendFailure(format!(
            "direct Coulomb CUDA v2 returned an invalid sampled pair minimum: {info:?}"
        )))
    }
}

fn validate_success_info_v3(
    info: DirectCoulombCudaInfoV3,
    particle_count: usize,
    steps: u64,
    scalar_bytes: u64,
) -> Result<Option<f64>, SimulationError> {
    let particle_count_u64 = u64::try_from(particle_count).map_err(|_| {
        SimulationError::BackendFailure(
            "direct Coulomb CUDA particle count is not representable".to_owned(),
        )
    })?;
    let expected_force_evaluations = u128::from(steps) + 1;
    let expected_kernel_launches = u128::from(steps) * 3 + 1;
    let expected_state_bytes = particle_count_u64
        .checked_mul(6)
        .and_then(|value| value.checked_mul(scalar_bytes))
        .ok_or_else(|| {
            SimulationError::BackendFailure(
                "direct Coulomb CUDA resident-state byte count overflowed".to_owned(),
            )
        })?;
    let expected_force_bytes = particle_count_u64
        .checked_mul(3)
        .and_then(|value| value.checked_mul(scalar_bytes))
        .ok_or_else(|| {
            SimulationError::BackendFailure(
                "direct Coulomb CUDA resident-force byte count overflowed".to_owned(),
            )
        })?;
    let expected_failure_bytes = particle_count_u64
        .checked_mul(24)
        .and_then(|value| value.checked_add(4))
        .ok_or_else(|| {
            SimulationError::BackendFailure(
                "direct Coulomb CUDA resident-failure byte count overflowed".to_owned(),
            )
        })?;
    if info.contract_version != 3
        || info.state_upload_count != 1
        || info.state_download_count != 1
        || info.force_evaluation_count.as_u128() != expected_force_evaluations
        || info.kernel_launch_count.as_u128() != expected_kernel_launches
        || info.resident_state_bytes != expected_state_bytes
        || info.resident_force_bytes != expected_force_bytes
        || info.resident_diagnostic_bytes != 8
        || info.resident_failure_bytes != expected_failure_bytes
        || info.failure_flag_download_count != 1
        || info.failure_candidate_download_count != 0
        || info.failure_candidate_download_bytes != 0
        || info.diagnostic_download_count != 1
        || decode_failure_record(info.failure, particle_count)?.is_some()
    {
        return Err(SimulationError::BackendFailure(format!(
            "direct Coulomb CUDA v3 returned inconsistent telemetry: {info:?}"
        )));
    }
    if particle_count == 1 {
        if !info.minimum_pair_separation_m.is_infinite()
            || info.minimum_pair_separation_m.is_sign_negative()
        {
            return Err(SimulationError::BackendFailure(format!(
                "direct Coulomb CUDA v3 returned a pair minimum for one particle: {info:?}"
            )));
        }
        Ok(None)
    } else if info.minimum_pair_separation_m.is_finite() && info.minimum_pair_separation_m >= 0.0 {
        Ok(Some(info.minimum_pair_separation_m))
    } else {
        Err(SimulationError::BackendFailure(format!(
            "direct Coulomb CUDA v3 returned an invalid sampled pair minimum: {info:?}"
        )))
    }
}

#[allow(dead_code)]
fn physics_failure(info: DirectCoulombCudaInfoV1) -> Result<(), SimulationError> {
    let Some(failure) = decode_failure_key(info.failure_key)? else {
        return Ok(());
    };
    Err(SimulationError::NumericalFailure(format!(
        "direct Coulomb CUDA {} became invalid at step {}, particle/pair ({}, {}); no partial state was published",
        failure.stage.as_str(),
        failure.step_index,
        failure.first_index,
        failure.second_index
    )))
}

#[allow(dead_code)]
fn physics_failure_v2(info: DirectCoulombCudaInfoV2) -> Result<(), SimulationError> {
    physics_failure(info.v1_execution_fields())
}

fn physics_failure_v3(
    info: DirectCoulombCudaInfoV3,
    particle_count: usize,
    steps: u64,
) -> Result<(), SimulationError> {
    let Some(failure) = decode_failure_record(info.failure, particle_count)? else {
        return Ok(());
    };
    if !matches!(failure.stage, DirectCoulombCudaFailureStageV1::InitialForce)
        && failure.step_index >= steps
    {
        return Err(SimulationError::BackendFailure(format!(
            "direct Coulomb CUDA returned failure step {} outside {steps} requested steps",
            failure.step_index
        )));
    }
    let expected_candidate_bytes = u64::try_from(particle_count)
        .ok()
        .and_then(|count| count.checked_mul(24));
    if info.failure_flag_download_count != 1
        || info.failure_candidate_download_count != 1
        || Some(info.failure_candidate_download_bytes) != expected_candidate_bytes
        || info.state_download_count != 0
        || info.diagnostic_download_count != 0
    {
        return Err(SimulationError::BackendFailure(format!(
            "direct Coulomb CUDA v3 returned inconsistent failure telemetry: {info:?}"
        )));
    }
    Err(SimulationError::NumericalFailure(format!(
        "direct Coulomb CUDA {} became invalid at step {}, particle/pair ({}, {}); no partial state was published",
        failure.stage.as_str(),
        failure.step_index,
        failure.first_index,
        failure.second_index
    )))
}

fn metadata(
    config: DirectCoulombConfigV1,
    precision: DirectCoulombPrecisionV1,
    device_index: usize,
    device_name: String,
    info: DirectCoulombCudaInfoV1,
) -> DirectCoulombMetadataV1 {
    let encoded = |value: f64| match precision {
        DirectCoulombPrecisionV1::Float64 => value,
        DirectCoulombPrecisionV1::Float32 => f64::from(value as f32),
    };
    DirectCoulombMetadataV1 {
        contract_version: DIRECT_COULOMB_NBODY_V1,
        backend: "cuda",
        precision: precision.as_str(),
        state_precision: precision.as_str(),
        diagnostics_precision: "float64",
        physical_model: "instantaneous pairwise electrostatic Coulomb interaction in the lab frame with relativistic particle kinematics",
        numerical_method: "second-order kick-drift-kick splitting with deterministic ascending-source tiled CUDA force accumulation",
        requested_charge_c: config.charge_c,
        requested_mass_kg: config.mass_kg,
        requested_dt_s: config.dt_s,
        softening: config.softening.name(),
        softening_length_m: config.softening.length_m(),
        executed_charge_c: encoded(config.charge_c),
        executed_mass_kg: encoded(config.mass_kg),
        executed_dt_s: encoded(config.dt_s),
        executed_softening_length_m: encoded(config.softening.length_m()),
        deterministic: true,
        state_upload_count: info.state_upload_count,
        state_download_count: info.state_download_count,
        per_step_host_transfer_count: 0,
        kernel_launch_count: info.kernel_launch_count,
        resident_state_bytes: info.resident_state_bytes,
        resident_force_bytes: info.resident_force_bytes,
        device_index: Some(device_index),
        device_name: Some(device_name),
        limitations: direct_coulomb_limitations_v1(),
    }
}

/// Run the bounded direct electrostatic Coulomb solver on one explicit CUDA
/// device. There is no CPU fallback. FP32 casts the complete boundary state and
/// physical controls before integration and widens only the terminal state.
pub fn run_direct_coulomb_cuda_v1(
    mut particles: ParticleBatch,
    config: DirectCoulombConfigV1,
    precision: DirectCoulombPrecisionV1,
    device_index: usize,
) -> Result<DirectCoulombOutcomeV1, SimulationError> {
    particles.validate()?;
    config.validate(particles.len())?;
    validate_public_cuda_telemetry(config.steps)?;
    let available_devices = crate::cuda::device_count()?;
    if available_devices == 0 {
        return Err(SimulationError::BackendUnavailable(
            "the CUDA runtime reported no visible device for direct Coulomb execution".to_owned(),
        ));
    }
    if device_index >= available_devices {
        return Err(SimulationError::InvalidInput(format!(
            "direct Coulomb CUDA device_index {device_index} is out of range; {available_devices} device(s) are visible"
        )));
    }
    let device = crate::cuda::device_info(device_index)?;
    let initial = capture_direct_coulomb_diagnostics_v1(&particles, config)?;
    let device_index_i32 = c_int::try_from(device_index).map_err(|_| {
        SimulationError::InvalidInput(format!(
            "direct Coulomb CUDA device index {device_index} is out of range"
        ))
    })?;
    let particle_count = u64::try_from(particles.len()).map_err(|_| {
        SimulationError::InvalidInput(
            "direct Coulomb particle count exceeds the full-width CUDA ABI".to_owned(),
        )
    })?;
    let mut info = DirectCoulombCudaInfoV3::default();
    let scalar_bytes = match precision {
        DirectCoulombPrecisionV1::Float64 => {
            // SAFETY: validation establishes six equally sized, non-empty f64
            // arrays. The C wrapper owns all device allocations, synchronizes
            // through its terminal copies, and writes state only on success.
            let status = unsafe {
                tembeam_cuda_run_direct_coulomb_v3_f64(
                    device_index_i32,
                    particle_count,
                    particles.x.as_mut_ptr(),
                    particles.y.as_mut_ptr(),
                    particles.z.as_mut_ptr(),
                    particles.px.as_mut_ptr(),
                    particles.py.as_mut_ptr(),
                    particles.pz.as_mut_ptr(),
                    config.charge_c,
                    config.mass_kg,
                    config.dt_s,
                    config.steps,
                    config.softening.length_m(),
                    &mut info,
                )
            };
            check_cuda(status, "run direct Coulomb full-width float64 kernels")?;
            8
        }
        DirectCoulombPrecisionV1::Float32 => {
            validate_float32_contract(config)?;
            let mut x = vec_f32("direct Coulomb particle x", &particles.x)?;
            let mut y = vec_f32("direct Coulomb particle y", &particles.y)?;
            let mut z = vec_f32("direct Coulomb particle z", &particles.z)?;
            let mut px = vec_f32("direct Coulomb particle px", &particles.px)?;
            let mut py = vec_f32("direct Coulomb particle py", &particles.py)?;
            let mut pz = vec_f32("direct Coulomb particle pz", &particles.pz)?;
            // SAFETY: all f32 vectors were checked from the validated f64 state
            // and have equal non-zero lengths. The C wrapper publishes them only
            // after the complete terminal state has been copied successfully.
            let status = unsafe {
                tembeam_cuda_run_direct_coulomb_v3_f32(
                    device_index_i32,
                    particle_count,
                    x.as_mut_ptr(),
                    y.as_mut_ptr(),
                    z.as_mut_ptr(),
                    px.as_mut_ptr(),
                    py.as_mut_ptr(),
                    pz.as_mut_ptr(),
                    config.charge_c,
                    config.mass_kg,
                    config.dt_s,
                    config.steps,
                    config.softening.length_m(),
                    &mut info,
                )
            };
            check_cuda(status, "run direct Coulomb full-width float32 kernels")?;
            physics_failure_v3(info, particles.len(), config.steps)?;
            particles.x = x.into_iter().map(f64::from).collect();
            particles.y = y.into_iter().map(f64::from).collect();
            particles.z = z.into_iter().map(f64::from).collect();
            particles.px = px.into_iter().map(f64::from).collect();
            particles.py = py.into_iter().map(f64::from).collect();
            particles.pz = pz.into_iter().map(f64::from).collect();
            4
        }
    };
    physics_failure_v3(info, particles.len(), config.steps)?;
    let _ = validate_success_info_v3(info, particles.len(), config.steps, scalar_bytes)?;
    let diagnostics = finish_direct_coulomb_diagnostics_v1(&particles, config, initial)?;
    Ok(DirectCoulombOutcomeV1 {
        particles,
        diagnostics,
        metadata: metadata(
            config,
            precision,
            device.index,
            device.name,
            info.v1_execution_fields()?,
        ),
    })
}

/// Run the additive v2 CUDA contract. The complete particle/force state and
/// sampled minimum remain device-resident until one terminal diagnostic copy
/// and one transactional terminal state copy succeed.
pub fn run_direct_coulomb_cuda_v2(
    mut particles: ParticleBatch,
    config: DirectCoulombConfigV1,
    precision: DirectCoulombPrecisionV1,
    device_index: usize,
) -> Result<DirectCoulombOutcomeV2, SimulationError> {
    particles.validate()?;
    config.validate(particles.len())?;
    validate_public_cuda_telemetry(config.steps)?;
    let available_devices = crate::cuda::device_count()?;
    if available_devices == 0 {
        return Err(SimulationError::BackendUnavailable(
            "the CUDA runtime reported no visible device for direct Coulomb execution".to_owned(),
        ));
    }
    if device_index >= available_devices {
        return Err(SimulationError::InvalidInput(format!(
            "direct Coulomb CUDA device_index {device_index} is out of range; {available_devices} device(s) are visible"
        )));
    }
    let device = crate::cuda::device_info(device_index)?;
    let initial = capture_direct_coulomb_diagnostics_v1(&particles, config)?;
    let device_index_i32 = c_int::try_from(device_index).map_err(|_| {
        SimulationError::InvalidInput(format!(
            "direct Coulomb CUDA device index {device_index} is out of range"
        ))
    })?;
    let particle_count = u64::try_from(particles.len()).map_err(|_| {
        SimulationError::InvalidInput(
            "direct Coulomb particle count exceeds the full-width CUDA ABI".to_owned(),
        )
    })?;
    let mut info = DirectCoulombCudaInfoV3::default();
    let scalar_bytes = match precision {
        DirectCoulombPrecisionV1::Float64 => {
            // SAFETY: validation establishes six equally sized, non-empty f64
            // arrays. V2 stages the contiguous terminal state and publishes it
            // only after its resident diagnostic has been validated.
            let status = unsafe {
                tembeam_cuda_run_direct_coulomb_v3_f64(
                    device_index_i32,
                    particle_count,
                    particles.x.as_mut_ptr(),
                    particles.y.as_mut_ptr(),
                    particles.z.as_mut_ptr(),
                    particles.px.as_mut_ptr(),
                    particles.py.as_mut_ptr(),
                    particles.pz.as_mut_ptr(),
                    config.charge_c,
                    config.mass_kg,
                    config.dt_s,
                    config.steps,
                    config.softening.length_m(),
                    &mut info,
                )
            };
            check_cuda(status, "run direct Coulomb full-width float64 kernels")?;
            8
        }
        DirectCoulombPrecisionV1::Float32 => {
            validate_float32_contract(config)?;
            let mut x = vec_f32("direct Coulomb particle x", &particles.x)?;
            let mut y = vec_f32("direct Coulomb particle y", &particles.y)?;
            let mut z = vec_f32("direct Coulomb particle z", &particles.z)?;
            let mut px = vec_f32("direct Coulomb particle px", &particles.px)?;
            let mut py = vec_f32("direct Coulomb particle py", &particles.py)?;
            let mut pz = vec_f32("direct Coulomb particle pz", &particles.pz)?;
            // SAFETY: the checked f32 vectors are equally sized and non-empty.
            // The C wrapper writes them only after diagnostic/state completion.
            let status = unsafe {
                tembeam_cuda_run_direct_coulomb_v3_f32(
                    device_index_i32,
                    particle_count,
                    x.as_mut_ptr(),
                    y.as_mut_ptr(),
                    z.as_mut_ptr(),
                    px.as_mut_ptr(),
                    py.as_mut_ptr(),
                    pz.as_mut_ptr(),
                    config.charge_c,
                    config.mass_kg,
                    config.dt_s,
                    config.steps,
                    config.softening.length_m(),
                    &mut info,
                )
            };
            check_cuda(status, "run direct Coulomb full-width float32 kernels")?;
            physics_failure_v3(info, particles.len(), config.steps)?;
            particles.x = x.into_iter().map(f64::from).collect();
            particles.y = y.into_iter().map(f64::from).collect();
            particles.z = z.into_iter().map(f64::from).collect();
            particles.px = px.into_iter().map(f64::from).collect();
            particles.py = py.into_iter().map(f64::from).collect();
            particles.pz = pz.into_iter().map(f64::from).collect();
            4
        }
    };
    physics_failure_v3(info, particles.len(), config.steps)?;
    let minimum_separation =
        validate_success_info_v3(info, particles.len(), config.steps, scalar_bytes)?;
    let endpoint = finish_direct_coulomb_diagnostics_v1(&particles, config, initial)?;
    let diagnostics = finish_direct_coulomb_diagnostics_v2(endpoint, minimum_separation)?;
    let base_metadata = metadata(
        config,
        precision,
        device.index,
        device.name,
        info.v1_execution_fields()?,
    );
    Ok(DirectCoulombOutcomeV2 {
        particles,
        diagnostics,
        metadata: promote_direct_coulomb_metadata_v2(
            base_metadata,
            info.diagnostic_download_count,
            info.resident_diagnostic_bytes,
        ),
    })
}
