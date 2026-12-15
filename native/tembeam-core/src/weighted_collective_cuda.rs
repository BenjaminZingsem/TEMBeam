//! Real-CUDA execution for the bounded explicit weighted-point contract.

use crate::core::{
    checked_f32, checked_nonzero_f32, F32ParticleBatch, ParticleBatch, SimulationError,
    SPEED_OF_LIGHT_M_PER_S,
};
use crate::weighted_collective::{
    diagnostic_snapshot, finish_weighted_point_coulomb_v1, validate_weights,
    weighted_point_limitations_v1, WeightedPointCoulombConfigV1, WeightedPointCoulombMetadataV1,
    WeightedPointCoulombOutcomeV1, WeightedPointCoulombPrecisionV1,
    WEIGHTED_POINT_COULOMB_CONSTANT_N_M2_PER_C2, WEIGHTED_POINT_COULOMB_V1,
};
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
struct WeightedPointCoulombCudaInfoV1 {
    contract_version: u64,
    state_upload_count: u64,
    weight_upload_count: u64,
    state_download_count: u64,
    force_evaluation_count: u64,
    kernel_launch_count: u64,
    resident_state_bytes: u64,
    resident_weight_bytes: u64,
    resident_force_bytes: u64,
    failure_key: u64,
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

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
struct WeightedPointCoulombCudaInfoV2 {
    contract_version: u64,
    state_upload_count: u64,
    weight_upload_count: u64,
    state_download_count: u64,
    force_evaluation_count: CudaU128V1,
    kernel_launch_count: CudaU128V1,
    resident_state_bytes: u64,
    resident_weight_bytes: u64,
    resident_force_bytes: u64,
    failure: CoulombFailureRecordV1,
    resident_failure_bytes: u64,
    failure_flag_download_count: u64,
    failure_candidate_download_count: u64,
    failure_candidate_download_bytes: u64,
}

impl WeightedPointCoulombCudaInfoV2 {
    fn v1_execution_fields(self) -> Result<WeightedPointCoulombCudaInfoV1, SimulationError> {
        Ok(WeightedPointCoulombCudaInfoV1 {
            contract_version: 1,
            state_upload_count: self.state_upload_count,
            weight_upload_count: self.weight_upload_count,
            state_download_count: self.state_download_count,
            force_evaluation_count: u64::try_from(self.force_evaluation_count.as_u128()).map_err(
                |_| {
                    SimulationError::BackendFailure(
                        "weighted-point CUDA force-evaluation telemetry is not representable in the public v1 result"
                            .to_owned(),
                    )
                },
            )?,
            kernel_launch_count: u64::try_from(self.kernel_launch_count.as_u128()).map_err(|_| {
                SimulationError::BackendFailure(
                    "weighted-point CUDA kernel-launch telemetry is not representable in the public v1 result"
                        .to_owned(),
                )
            })?,
            resident_state_bytes: self.resident_state_bytes,
            resident_weight_bytes: self.resident_weight_bytes,
            resident_force_bytes: self.resident_force_bytes,
            failure_key: FAILURE_NONE,
        })
    }
}

#[allow(dead_code)] // Legacy raw symbols remain declared for ABI review coverage.
extern "C" {
    fn tembeam_cuda_run_weighted_point_coulomb_v1_f64(
        device_index: c_int,
        marker_count: usize,
        x: *mut f64,
        y: *mut f64,
        z: *mut f64,
        px: *mut f64,
        py: *mut f64,
        pz: *mut f64,
        weights: *const f64,
        base_charge_c: f64,
        base_mass_kg: f64,
        dt_s: f64,
        steps: u64,
        epsilon_m: f64,
        info: *mut WeightedPointCoulombCudaInfoV1,
    ) -> c_int;
    fn tembeam_cuda_run_weighted_point_coulomb_v1_f32(
        device_index: c_int,
        marker_count: usize,
        x: *mut f32,
        y: *mut f32,
        z: *mut f32,
        px: *mut f32,
        py: *mut f32,
        pz: *mut f32,
        weights: *const f32,
        base_charge_c: f64,
        base_mass_kg: f64,
        dt_s: f64,
        steps: u64,
        epsilon_m: f64,
        info: *mut WeightedPointCoulombCudaInfoV1,
    ) -> c_int;
    fn tembeam_cuda_run_weighted_point_coulomb_v2_f64(
        device_index: c_int,
        marker_count: u64,
        x: *mut f64,
        y: *mut f64,
        z: *mut f64,
        px: *mut f64,
        py: *mut f64,
        pz: *mut f64,
        weights: *const f64,
        base_charge_c: f64,
        base_mass_kg: f64,
        dt_s: f64,
        steps: u64,
        epsilon_m: f64,
        info: *mut WeightedPointCoulombCudaInfoV2,
    ) -> c_int;
    fn tembeam_cuda_run_weighted_point_coulomb_v2_f32(
        device_index: c_int,
        marker_count: u64,
        x: *mut f32,
        y: *mut f32,
        z: *mut f32,
        px: *mut f32,
        py: *mut f32,
        pz: *mut f32,
        weights: *const f32,
        base_charge_c: f64,
        base_mass_kg: f64,
        dt_s: f64,
        steps: u64,
        epsilon_m: f64,
        info: *mut WeightedPointCoulombCudaInfoV2,
    ) -> c_int;
    fn cudaGetErrorString(error: c_int) -> *const c_char;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FailureStage {
    InitialForce,
    KickDrift,
    UpdatedForce,
    FinalKick,
}

impl FailureStage {
    fn from_code(value: u64) -> Result<Self, SimulationError> {
        match value {
            0 => Ok(Self::InitialForce),
            1 => Ok(Self::KickDrift),
            2 => Ok(Self::UpdatedForce),
            3 => Ok(Self::FinalKick),
            _ => Err(SimulationError::BackendFailure(format!(
                "weighted-point CUDA returned unknown failure stage {value}"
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
struct DecodedFailure {
    evaluation_or_step_index: u64,
    stage: FailureStage,
    first_index: usize,
    second_index: usize,
}

#[allow(dead_code)]
fn decode_failure(key: u64) -> Result<Option<DecodedFailure>, SimulationError> {
    if key == FAILURE_NONE {
        return Ok(None);
    }
    let stage_code = (key >> FAILURE_STAGE_SHIFT) & ((1_u64 << FAILURE_STAGE_BITS) - 1);
    Ok(Some(DecodedFailure {
        evaluation_or_step_index: key >> FAILURE_STEP_SHIFT,
        stage: FailureStage::from_code(stage_code)?,
        first_index: usize::try_from((key >> FAILURE_INDEX_BITS) & FAILURE_INDEX_MASK).map_err(
            |_| {
                SimulationError::BackendFailure(
                    "weighted-point CUDA first failure index is not representable".to_owned(),
                )
            },
        )?,
        second_index: usize::try_from(key & FAILURE_INDEX_MASK).map_err(|_| {
            SimulationError::BackendFailure(
                "weighted-point CUDA second failure index is not representable".to_owned(),
            )
        })?,
    }))
}

fn decode_failure_record(
    record: CoulombFailureRecordV1,
    marker_count: usize,
) -> Result<Option<DecodedFailure>, SimulationError> {
    match record.present {
        0 => {
            if record.stage != 0
                || record.step_index != 0
                || record.first_index != 0
                || record.second_index != 0
            {
                return Err(SimulationError::BackendFailure(
                    "weighted-point CUDA returned a noncanonical absent failure record".to_owned(),
                ));
            }
            Ok(None)
        }
        1 => {
            let stage = FailureStage::from_code(u64::from(record.stage))?;
            if matches!(stage, FailureStage::InitialForce) && record.step_index != 0 {
                return Err(SimulationError::BackendFailure(
                    "weighted-point CUDA returned initial-force failure at a nonzero step"
                        .to_owned(),
                ));
            }
            let first_index = usize::try_from(record.first_index).map_err(|_| {
                SimulationError::BackendFailure(
                    "weighted-point CUDA first failure index is not representable".to_owned(),
                )
            })?;
            let second_index = usize::try_from(record.second_index).map_err(|_| {
                SimulationError::BackendFailure(
                    "weighted-point CUDA second failure index is not representable".to_owned(),
                )
            })?;
            if first_index >= marker_count || second_index >= marker_count {
                return Err(SimulationError::BackendFailure(format!(
                    "weighted-point CUDA returned out-of-range failure pair ({first_index}, {second_index}) for {marker_count} markers"
                )));
            }
            Ok(Some(DecodedFailure {
                evaluation_or_step_index: record.step_index,
                stage,
                first_index,
                second_index,
            }))
        }
        value => Err(SimulationError::BackendFailure(format!(
            "weighted-point CUDA returned invalid failure presence value {value}"
        ))),
    }
}

fn check_cuda(status: c_int, operation: &str) -> Result<(), SimulationError> {
    if status == 0 {
        return Ok(());
    }
    // SAFETY: the CUDA runtime accepts every error code and returns a static
    // C string. A defensive null result is handled explicitly.
    let pointer = unsafe { cudaGetErrorString(status) };
    let description = if pointer.cast::<c_void>().is_null() {
        "unknown CUDA error".to_owned()
    } else {
        // SAFETY: a non-null CUDA error description is NUL terminated.
        unsafe { CStr::from_ptr(pointer) }
            .to_string_lossy()
            .into_owned()
    };
    Err(SimulationError::BackendFailure(format!(
        "failed to {operation}: CUDA error {status} ({description})"
    )))
}

#[allow(dead_code)]
fn physics_failure(info: WeightedPointCoulombCudaInfoV1) -> Result<(), SimulationError> {
    let Some(failure) = decode_failure(info.failure_key)? else {
        return Ok(());
    };
    Err(SimulationError::NumericalFailure(format!(
        "weighted-point CUDA {} became invalid at evaluation/step {}, marker/pair ({}, {}); no partial state was published",
        failure.stage.as_str(),
        failure.evaluation_or_step_index,
        failure.first_index,
        failure.second_index
    )))
}

fn physics_failure_v2(
    info: WeightedPointCoulombCudaInfoV2,
    marker_count: usize,
    steps: u64,
) -> Result<(), SimulationError> {
    let Some(failure) = decode_failure_record(info.failure, marker_count)? else {
        return Ok(());
    };
    if !matches!(failure.stage, FailureStage::InitialForce)
        && failure.evaluation_or_step_index >= steps
    {
        return Err(SimulationError::BackendFailure(format!(
            "weighted-point CUDA returned failure step {} outside {steps} requested steps",
            failure.evaluation_or_step_index
        )));
    }
    let expected_candidate_bytes = u64::try_from(marker_count)
        .ok()
        .and_then(|count| count.checked_mul(24));
    if info.failure_flag_download_count != 1
        || info.failure_candidate_download_count != 1
        || Some(info.failure_candidate_download_bytes) != expected_candidate_bytes
        || info.state_download_count != 0
    {
        return Err(SimulationError::BackendFailure(format!(
            "weighted-point CUDA v2 returned inconsistent failure telemetry: {info:?}"
        )));
    }
    Err(SimulationError::NumericalFailure(format!(
        "weighted-point CUDA {} became invalid at evaluation/step {}, marker/pair ({}, {}); no partial state was published",
        failure.stage.as_str(),
        failure.evaluation_or_step_index,
        failure.first_index,
        failure.second_index
    )))
}

#[allow(dead_code)]
fn validate_success_info(
    info: WeightedPointCoulombCudaInfoV1,
    marker_count: usize,
    steps: u64,
    scalar_bytes: u64,
) -> Result<(), SimulationError> {
    let force_evaluations = steps.checked_add(1).ok_or_else(|| {
        SimulationError::BackendFailure(
            "weighted-point CUDA force-evaluation count overflowed".to_owned(),
        )
    })?;
    let kernel_launches = steps
        .checked_mul(3)
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| {
            SimulationError::BackendFailure(
                "weighted-point CUDA kernel-launch count overflowed".to_owned(),
            )
        })?;
    let markers = u64::try_from(marker_count).map_err(|_| {
        SimulationError::BackendFailure(
            "weighted-point CUDA marker count is not representable".to_owned(),
        )
    })?;
    let bytes = |components: u64| {
        markers
            .checked_mul(components)
            .and_then(|value| value.checked_mul(scalar_bytes))
    };
    if info.contract_version != 1
        || info.state_upload_count != 1
        || info.weight_upload_count != 1
        || info.state_download_count != 1
        || info.force_evaluation_count != force_evaluations
        || info.kernel_launch_count != kernel_launches
        || Some(info.resident_state_bytes) != bytes(6)
        || Some(info.resident_weight_bytes) != bytes(1)
        || Some(info.resident_force_bytes) != bytes(3)
        || info.failure_key != FAILURE_NONE
    {
        return Err(SimulationError::BackendFailure(format!(
            "weighted-point CUDA returned inconsistent telemetry: {info:?}"
        )));
    }
    Ok(())
}

fn validate_success_info_v2(
    info: WeightedPointCoulombCudaInfoV2,
    marker_count: usize,
    steps: u64,
    scalar_bytes: u64,
) -> Result<(), SimulationError> {
    let marker_count_u64 = u64::try_from(marker_count).map_err(|_| {
        SimulationError::BackendFailure(
            "weighted-point CUDA marker count is not representable".to_owned(),
        )
    })?;
    let bytes = |components: u64| {
        marker_count_u64
            .checked_mul(components)
            .and_then(|value| value.checked_mul(scalar_bytes))
    };
    let expected_failure_bytes = marker_count_u64
        .checked_mul(24)
        .and_then(|value| value.checked_add(4));
    if info.contract_version != 2
        || info.state_upload_count != 1
        || info.weight_upload_count != 1
        || info.state_download_count != 1
        || info.force_evaluation_count.as_u128() != u128::from(steps) + 1
        || info.kernel_launch_count.as_u128() != u128::from(steps) * 3 + 1
        || Some(info.resident_state_bytes) != bytes(6)
        || Some(info.resident_weight_bytes) != bytes(1)
        || Some(info.resident_force_bytes) != bytes(3)
        || Some(info.resident_failure_bytes) != expected_failure_bytes
        || info.failure_flag_download_count != 1
        || info.failure_candidate_download_count != 0
        || info.failure_candidate_download_bytes != 0
        || decode_failure_record(info.failure, marker_count)?.is_some()
    {
        return Err(SimulationError::BackendFailure(format!(
            "weighted-point CUDA v2 returned inconsistent telemetry: {info:?}"
        )));
    }
    Ok(())
}

fn validate_float32_contract(
    particles: &ParticleBatch,
    weights: &[f64],
    config: WeightedPointCoulombConfigV1,
) -> Result<(F32ParticleBatch, Vec<f32>), SimulationError> {
    let charge = checked_nonzero_f32("weighted-point base_charge_c", config.base_charge_c)?;
    let mass = checked_nonzero_f32("weighted-point base_mass_kg", config.base_mass_kg)?;
    let dt = checked_nonzero_f32("weighted-point dt_s", config.dt_s)?;
    let epsilon = checked_f32(
        "weighted-point pair-kernel length_m",
        config.pair_kernel.length_m(),
    )?;
    if config.pair_kernel.length_m() > 0.0 && epsilon <= 0.0 {
        return Err(SimulationError::InvalidInput(
            "weighted-point Plummer regularization length collapses after float32 conversion"
                .to_owned(),
        ));
    }
    let pair_prefactor = (WEIGHTED_POINT_COULOMB_CONSTANT_N_M2_PER_C2 as f32 * charge) * charge;
    if !pair_prefactor.is_finite() || pair_prefactor <= 0.0 {
        return Err(SimulationError::InvalidInput(
            "weighted-point base charge produces an unrepresentable float32 pair prefactor"
                .to_owned(),
        ));
    }
    let mass_times_c = mass * SPEED_OF_LIGHT_M_PER_S as f32;
    if !mass_times_c.is_finite() || mass_times_c <= 0.0 {
        return Err(SimulationError::InvalidInput(
            "weighted-point base_mass_kg * c is unrepresentable in float32".to_owned(),
        ));
    }
    if !(f64::from(dt) * config.steps as f64).is_finite() {
        return Err(SimulationError::InvalidInput(
            "weighted-point executed float32 dt_s * steps is not finite".to_owned(),
        ));
    }
    let encoded_weights = weights
        .iter()
        .enumerate()
        .map(|(index, &weight)| {
            let encoded = checked_nonzero_f32(&format!("weighted-point weight[{index}]"), weight)?;
            if encoded <= 0.0 {
                return Err(SimulationError::InvalidInput(format!(
                    "weighted-point weight at index {index} must remain positive in float32"
                )));
            }
            for (name, value) in [
                ("macrocharge", charge * encoded),
                ("macromass", mass * encoded),
            ] {
                if !value.is_finite() || value == 0.0 {
                    return Err(SimulationError::InvalidInput(format!(
                        "weighted-point {name} at index {index} is unrepresentable in float32"
                    )));
                }
            }
            Ok(encoded)
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok((F32ParticleBatch::from_f64(particles)?, encoded_weights))
}

fn validate_public_cuda_telemetry(steps: u64) -> Result<(), SimulationError> {
    steps
        .checked_mul(3)
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| {
            SimulationError::InvalidInput(
                "weighted-point CUDA kernel-launch count exceeds the public u64 result representation"
                    .to_owned(),
            )
        })?;
    Ok(())
}

fn metadata(
    config: WeightedPointCoulombConfigV1,
    precision: WeightedPointCoulombPrecisionV1,
    device_index: usize,
    device_name: String,
    info: WeightedPointCoulombCudaInfoV1,
) -> WeightedPointCoulombMetadataV1 {
    let encoded = |value: f64| match precision {
        WeightedPointCoulombPrecisionV1::Float64 => value,
        WeightedPointCoulombPrecisionV1::Float32 => f64::from(value as f32),
    };
    WeightedPointCoulombMetadataV1 {
        contract_version: WEIGHTED_POINT_COULOMB_V1,
        backend: "cuda",
        precision: precision.as_str(),
        state_precision: precision.as_str(),
        weight_precision: precision.as_str(),
        diagnostics_precision: "float64",
        diagnostics_input_policy: match precision {
            WeightedPointCoulombPrecisionV1::Float64 => {
                "requested_float64_controls_and_original_float64_weights_with_float64_terminal_state"
            }
            WeightedPointCoulombPrecisionV1::Float32 => {
                "requested_float64_controls_and_original_float64_weights_with_widened_float32_terminal_state"
            }
        },
        particle_representation: "explicit_weighted_point_markers",
        state_momentum_interpretation: "representative_one_physical_particle_mechanical_momentum",
        weight_convention: "positive_number_of_represented_physical_particle_equivalents",
        pair_kernel: config.pair_kernel.name(),
        pair_kernel_length_m: config.pair_kernel.length_m(),
        base_charge_c: config.base_charge_c,
        base_mass_kg: config.base_mass_kg,
        requested_dt_s: config.dt_s,
        executed_base_charge_c: encoded(config.base_charge_c),
        executed_base_mass_kg: encoded(config.base_mass_kg),
        executed_dt_s: encoded(config.dt_s),
        executed_pair_kernel_length_m: encoded(config.pair_kernel.length_m()),
        self_source_policy: "exclude_same_marker_index_without_marker_self_energy",
        external_field_coupling: "unsupported_self_field_only",
        physical_model: "instantaneous_lab_frame_electrostatic_weighted_point_sources_with_one_homogeneous_base_species",
        numerical_method: "second_order_kick_drift_kick_with_deterministic_ascending_source_tiled_CUDA_accumulation_and_source_only_weight_scaling",
        deterministic: true,
        state_upload_count: info.state_upload_count,
        weight_upload_count: info.weight_upload_count,
        state_download_count: info.state_download_count,
        per_step_host_transfer_count: 0,
        kernel_launch_count: info.kernel_launch_count,
        resident_state_bytes: info.resident_state_bytes,
        resident_weight_bytes: info.resident_weight_bytes,
        resident_force_bytes: info.resident_force_bytes,
        device_index: Some(device_index),
        device_name: Some(device_name),
        limitations: weighted_point_limitations_v1(),
    }
}

/// Run weighted-point v1 on one explicitly selected CUDA device. State,
/// weights, and representative momentum rates remain resident for the whole
/// integration. There is no CPU fallback and terminal state is transactional.
pub fn run_weighted_point_coulomb_cuda_v1(
    mut particles: ParticleBatch,
    weights: Vec<f64>,
    config: WeightedPointCoulombConfigV1,
    precision: WeightedPointCoulombPrecisionV1,
    device_index: usize,
) -> Result<WeightedPointCoulombOutcomeV1, SimulationError> {
    particles.validate()?;
    config.validate(particles.len())?;
    validate_public_cuda_telemetry(config.steps)?;
    let weight_summary = validate_weights(&weights, particles.len(), config)?;
    let initial = diagnostic_snapshot(&particles, &weights, config)?;
    let available_devices = crate::cuda::device_count()?;
    if available_devices == 0 {
        return Err(SimulationError::BackendUnavailable(
            "the CUDA runtime reported no visible device for weighted-point execution".to_owned(),
        ));
    }
    if device_index >= available_devices {
        return Err(SimulationError::InvalidInput(format!(
            "weighted-point CUDA device_index {device_index} is out of range; {available_devices} device(s) are visible"
        )));
    }
    let device = crate::cuda::device_info(device_index)?;
    let device_index_i32 = c_int::try_from(device_index).map_err(|_| {
        SimulationError::InvalidInput(format!(
            "weighted-point CUDA device index {device_index} is out of range"
        ))
    })?;
    let marker_count = u64::try_from(particles.len()).map_err(|_| {
        SimulationError::InvalidInput(
            "weighted-point marker count exceeds the full-width CUDA ABI".to_owned(),
        )
    })?;
    let mut info = WeightedPointCoulombCudaInfoV2::default();
    let scalar_bytes = match precision {
        WeightedPointCoulombPrecisionV1::Float64 => {
            // SAFETY: all f64 arrays and weights are validated, equally sized,
            // and non-empty. The wrapper publishes host state only on success.
            let status = unsafe {
                tembeam_cuda_run_weighted_point_coulomb_v2_f64(
                    device_index_i32,
                    marker_count,
                    particles.x.as_mut_ptr(),
                    particles.y.as_mut_ptr(),
                    particles.z.as_mut_ptr(),
                    particles.px.as_mut_ptr(),
                    particles.py.as_mut_ptr(),
                    particles.pz.as_mut_ptr(),
                    weights.as_ptr(),
                    config.base_charge_c,
                    config.base_mass_kg,
                    config.dt_s,
                    config.steps,
                    config.pair_kernel.length_m(),
                    &mut info,
                )
            };
            check_cuda(status, "run weighted-point full-width float64 kernels")?;
            8
        }
        WeightedPointCoulombPrecisionV1::Float32 => {
            let (mut encoded, encoded_weights) =
                validate_float32_contract(&particles, &weights, config)?;
            // SAFETY: conversion validated six equal non-empty state vectors
            // and a same-length positive weight vector. Publication is atomic.
            let status = unsafe {
                tembeam_cuda_run_weighted_point_coulomb_v2_f32(
                    device_index_i32,
                    marker_count,
                    encoded.x.as_mut_ptr(),
                    encoded.y.as_mut_ptr(),
                    encoded.z.as_mut_ptr(),
                    encoded.px.as_mut_ptr(),
                    encoded.py.as_mut_ptr(),
                    encoded.pz.as_mut_ptr(),
                    encoded_weights.as_ptr(),
                    config.base_charge_c,
                    config.base_mass_kg,
                    config.dt_s,
                    config.steps,
                    config.pair_kernel.length_m(),
                    &mut info,
                )
            };
            check_cuda(status, "run weighted-point full-width float32 kernels")?;
            physics_failure_v2(info, particles.len(), config.steps)?;
            particles = encoded.into_f64();
            4
        }
    };
    physics_failure_v2(info, particles.len(), config.steps)?;
    validate_success_info_v2(info, particles.len(), config.steps, scalar_bytes)?;
    finish_weighted_point_coulomb_v1(
        particles,
        weights,
        config,
        weight_summary,
        initial,
        metadata(
            config,
            precision,
            device.index,
            device.name,
            info.v1_execution_fields()?,
        ),
    )
}
