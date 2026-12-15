//! Private reusable CUDA evaluator for CPU-authored time partitions.
//!
//! Prepared FP64 field owners remain resident between calls. Each evaluation
//! borrows their native handles only for one synchronous, stateless batch and
//! publishes the existing packed result only after every CUDA and diagnostic
//! check succeeds. No candidate is accepted into a resident session.

use crate::core::{Integrator, Precision, SimulationError};
use crate::cuda::PreparedCudaStaticFieldProgramV3;
use crate::phasor_map_cuda::{ElectricPhasorFieldPrecisionV1, PreparedCudaElectricPhasorMapV1};
use crate::time_fields::{RigidPlacementV1, TimeDependentFieldProgramV1, TimeDependentFieldTermV1};
use crate::time_partitions::{validate_packed_partition_schedule, PackedCpuTimePartitionResultV1};
use std::ffi::c_void;

const ABI_VERSION: u64 = 1;
const FIELD_STATIC: u32 = 0;
const FIELD_PHASOR: u32 = 1;
const MISSING_INDEX: u64 = u64::MAX;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct TimeFieldBindingRawV1 {
    kind: u32,
    reserved_zero: u32,
    owner: *const c_void,
    rotation_local_to_global: [f64; 9],
    translation_global_m: [f64; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct TimePartitionDescriptorRawV1 {
    abi_version: u64,
    device_index: i32,
    integrator: u32,
    fields: *const TimeFieldBindingRawV1,
    field_count: usize,
    particle_count: u64,
    boundary_count: u64,
    charge_c: f64,
    mass_kg: f64,
    reserved_grid_zero: u32,
    reserved_zero: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct TimePartitionResultRawV1 {
    abi_version: u64,
    particle_count: u64,
    boundary_count: u64,
    stage_count: u64,
    grid_blocks: u64,
    threads_per_block: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct TimePartitionFailureRawV1 {
    present: u32,
    category: u32,
    kind: u32,
    stage: u32,
    phasor_failure_kind: u32,
    reserved_zero: u32,
    particle_index: u64,
    local_interval_index: u64,
    packed_boundary_index: u64,
    field_term_index: u64,
    static_opcode_index: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct TimeCallStatusRawV1 {
    primary_cuda_error: i32,
    cleanup_cuda_error: i32,
    phase: u32,
    reserved_zero: u32,
}

extern "C" {
    fn tembeam_cuda_time_partition_evaluate_v1(
        descriptor: *const TimePartitionDescriptorRawV1,
        host_positions_aos_n3: *const f64,
        host_momenta_aos_n3: *const f64,
        host_boundary_times_s: *const f64,
        host_boundary_offsets_n1: *const u64,
        host_stage_offsets_n1: *const u64,
        host_stages_aos_s26: *mut f64,
        stage_capacity_rows: usize,
        host_endpoints_aos_n7: *mut f64,
        endpoint_capacity_rows: usize,
        result: *mut TimePartitionResultRawV1,
        failure: *mut TimePartitionFailureRawV1,
        call_status: *mut TimeCallStatusRawV1,
    ) -> i32;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CudaTimePartitionTelemetryV1 {
    pub grid_blocks: u64,
    pub threads_per_block: u64,
}

#[derive(Debug)]
enum FieldChild {
    Static {
        owner: PreparedCudaStaticFieldProgramV3,
        placement: RigidPlacementV1,
        opcode_count: usize,
    },
    Phasor(PreparedCudaElectricPhasorMapV1),
}

impl FieldChild {
    fn binding(&self) -> Result<TimeFieldBindingRawV1, SimulationError> {
        match self {
            Self::Static {
                owner, placement, ..
            } => Ok(TimeFieldBindingRawV1 {
                kind: FIELD_STATIC,
                reserved_zero: 0,
                owner: owner.borrowed_time_transport_handle()?,
                rotation_local_to_global: flatten_rotation(placement.rotation_local_to_global),
                translation_global_m: placement.translation_global_m,
            }),
            Self::Phasor(owner) => Ok(TimeFieldBindingRawV1 {
                kind: FIELD_PHASOR,
                reserved_zero: 0,
                owner: owner.borrowed_transport_handle()?,
                rotation_local_to_global: flatten_rotation(
                    RigidPlacementV1::identity().rotation_local_to_global,
                ),
                translation_global_m: [0.0; 3],
            }),
        }
    }

    fn close(&mut self) -> Result<(), SimulationError> {
        match self {
            Self::Static { owner, .. } => owner.close(),
            Self::Phasor(owner) => owner.close(),
        }
    }
}

/// Unique reusable owner for stateless FP64 CUDA partition diagnostics.
///
/// Evaluation and explicit close both require `&mut self`. The child owners are
/// movable between host threads, but this type deliberately has no `Sync`
/// implementation and cannot evaluate concurrently with child destruction.
#[derive(Debug)]
pub(crate) struct PreparedCudaTimePartitionEvaluatorV1 {
    device_index: usize,
    device_index_i32: i32,
    integrator: Integrator,
    source_content_sha256: String,
    children: Vec<FieldChild>,
    last_successful_telemetry: Option<CudaTimePartitionTelemetryV1>,
}

impl PreparedCudaTimePartitionEvaluatorV1 {
    pub(crate) fn new(
        program: TimeDependentFieldProgramV1,
        integrator: Integrator,
        device_index: usize,
    ) -> Result<Self, SimulationError> {
        program.validate()?;
        let source_content_sha256 = program.source_content_sha256()?;
        let device_index_i32 =
            i32::try_from(device_index).map_err(|_| invalid("device index exceeds i32"))?;
        let available = crate::cuda::device_count()?;
        if available == 0 {
            return Err(SimulationError::BackendUnavailable(
                "CUDA time partition: the CUDA runtime reported no visible device".into(),
            ));
        }
        if device_index >= available {
            return Err(invalid(format!(
                "device index {device_index} is out of range; {available} device(s) are visible"
            )));
        }

        let mut children = Vec::new();
        children
            .try_reserve_exact(program.terms.len())
            .map_err(|error| allocation("field-child table", error))?;
        for term in program.terms {
            let child = match term {
                TimeDependentFieldTermV1::Static(placed) => {
                    let opcode_count = placed.program.terms.len();
                    PreparedCudaStaticFieldProgramV3::new(
                        placed.program,
                        Precision::Float64,
                        integrator,
                        device_index,
                    )
                    .map(|owner| FieldChild::Static {
                        owner,
                        placement: placed.placement,
                        opcode_count,
                    })
                }
                TimeDependentFieldTermV1::ElectricPhasorMap(map) => {
                    PreparedCudaElectricPhasorMapV1::new(
                        &map,
                        ElectricPhasorFieldPrecisionV1::Float64,
                        device_index,
                    )
                    .map(FieldChild::Phasor)
                }
            };
            match child {
                Ok(child) => children.push(child),
                Err(primary) => {
                    return Err(close_after_error(primary, &mut children));
                }
            }
        }

        Ok(Self {
            device_index,
            device_index_i32,
            integrator,
            source_content_sha256,
            children,
            last_successful_telemetry: None,
        })
    }

    pub(crate) fn device_index(&self) -> usize {
        self.device_index
    }

    pub(crate) fn source_content_sha256(&self) -> &str {
        &self.source_content_sha256
    }

    pub(crate) fn last_successful_telemetry(&self) -> Option<CudaTimePartitionTelemetryV1> {
        self.last_successful_telemetry
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn evaluate(
        &mut self,
        positions: &[[f64; 3]],
        momenta: &[[f64; 3]],
        charge_c: f64,
        mass_kg: f64,
        boundaries: &[f64],
        offsets: &[u64],
    ) -> Result<PackedCpuTimePartitionResultV1, SimulationError> {
        if self.children.is_empty() {
            return Err(invalid("evaluator is closed"));
        }
        if positions.len() != momenta.len() || positions.is_empty() {
            return Err(invalid(
                "positions and momenta must be nonempty equal-length N-by-3 arrays",
            ));
        }
        checked_array_bytes(
            positions.len(),
            std::mem::size_of::<[f64; 3]>(),
            "positions",
        )?;
        checked_array_bytes(momenta.len(), std::mem::size_of::<[f64; 3]>(), "momenta")?;

        // This validates every represented clock and the full CSR/digest before
        // any child handle is borrowed or any field can be sampled.
        let plan = validate_packed_partition_schedule(positions.len(), boundaries, offsets)?;
        if !charge_c.is_finite() || charge_c == 0.0 {
            return Err(invalid("charge_c must be finite and non-zero"));
        }
        if !mass_kg.is_finite() || mass_kg <= 0.0 {
            return Err(invalid("mass_kg must be positive and finite"));
        }
        let mass_times_c = mass_kg * crate::core::SPEED_OF_LIGHT_M_PER_S;
        if !mass_times_c.is_finite() || mass_times_c == 0.0 {
            return Err(invalid(
                "mass_kg is outside the numerically representable range",
            ));
        }
        let particle_count =
            u64::try_from(positions.len()).map_err(|_| backend("particle count exceeds u64"))?;
        let boundary_count =
            u64::try_from(boundaries.len()).map_err(|_| backend("boundary count exceeds u64"))?;
        let expected_stage_count =
            u64::try_from(plan.stage_count).map_err(|_| backend("stage count exceeds u64"))?;

        let mut bindings = Vec::new();
        bindings
            .try_reserve_exact(self.children.len())
            .map_err(|error| allocation("field-binding table", error))?;
        for child in &self.children {
            bindings.push(child.binding()?);
        }

        let mut stages = zeroed_rows::<26>(plan.stage_count, "packed stages")?;
        let mut endpoints = zeroed_rows::<7>(positions.len(), "packed endpoints")?;
        let descriptor = TimePartitionDescriptorRawV1 {
            abi_version: ABI_VERSION,
            device_index: self.device_index_i32,
            integrator: match self.integrator {
                Integrator::Boris => 0,
                Integrator::HigueraCary => 1,
            },
            fields: bindings.as_ptr(),
            field_count: bindings.len(),
            particle_count,
            boundary_count,
            charge_c,
            mass_kg,
            reserved_grid_zero: 0,
            reserved_zero: 0,
        };
        let mut raw_result = TimePartitionResultRawV1::default();
        let mut failure = TimePartitionFailureRawV1::default();
        let mut status = TimeCallStatusRawV1::default();
        let code = unsafe {
            tembeam_cuda_time_partition_evaluate_v1(
                &descriptor,
                positions.as_ptr().cast(),
                momenta.as_ptr().cast(),
                boundaries.as_ptr(),
                offsets.as_ptr(),
                plan.stage_offsets.as_ptr(),
                stages.as_mut_ptr().cast(),
                stages.len(),
                endpoints.as_mut_ptr().cast(),
                endpoints.len(),
                &mut raw_result,
                &mut failure,
                &mut status,
            )
        };

        if code != 0 || !status_is_success(status) {
            return Err(raw_backend_failure(code, status, failure));
        }
        validate_failure_payload(failure, offsets, &self.children)?;
        if failure.present != 0 {
            return Err(decode_diagnostic_failure(failure));
        }
        validate_success_result(
            raw_result,
            particle_count,
            boundary_count,
            expected_stage_count,
        )?;
        if stages
            .iter()
            .flatten()
            .chain(endpoints.iter().flatten())
            .any(|value| !value.is_finite())
        {
            return Err(backend(
                "native success returned a non-finite packed result without a diagnostic failure",
            ));
        }

        self.last_successful_telemetry = Some(CudaTimePartitionTelemetryV1 {
            grid_blocks: raw_result.grid_blocks,
            threads_per_block: raw_result.threads_per_block,
        });
        Ok(PackedCpuTimePartitionResultV1 {
            stages,
            endpoints,
            stage_offsets: plan.stage_offsets,
            schedule_sha256: plan.schedule_sha256,
        })
    }

    pub(crate) fn close(&mut self) -> Result<(), SimulationError> {
        let cleanup = close_children(&mut self.children);
        if cleanup.is_none() {
            self.children.clear();
        }
        cleanup.map_or(Ok(()), Err)
    }
}

impl Drop for PreparedCudaTimePartitionEvaluatorV1 {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

fn flatten_rotation(value: [[f64; 3]; 3]) -> [f64; 9] {
    std::array::from_fn(|index| value[index / 3][index % 3])
}

fn checked_array_bytes(
    count: usize,
    element_bytes: usize,
    label: &str,
) -> Result<(), SimulationError> {
    count
        .checked_mul(element_bytes)
        .filter(|bytes| *bytes <= isize::MAX as usize)
        .map(|_| ())
        .ok_or_else(|| backend(format!("{label} exceed addressable byte capacity")))
}

fn zeroed_rows<const WIDTH: usize>(
    count: usize,
    label: &str,
) -> Result<Vec<[f64; WIDTH]>, SimulationError> {
    checked_array_bytes(count, WIDTH * std::mem::size_of::<f64>(), label)?;
    let mut rows = Vec::new();
    rows.try_reserve_exact(count)
        .map_err(|error| allocation(label, error))?;
    rows.resize(count, [0.0; WIDTH]);
    Ok(rows)
}

fn status_is_success(status: TimeCallStatusRawV1) -> bool {
    status.primary_cuda_error == 0
        && status.cleanup_cuda_error == 0
        && status.phase == 0
        && status.reserved_zero == 0
}

fn validate_failure_payload(
    failure: TimePartitionFailureRawV1,
    offsets: &[u64],
    children: &[FieldChild],
) -> Result<(), SimulationError> {
    if failure.reserved_zero != 0 || failure.present > 1 {
        return Err(backend("native failure payload has invalid flags"));
    }
    if failure.present == 0 {
        if failure.category != 0
            || failure.kind != 0
            || failure.stage != 0
            || failure.phasor_failure_kind != 0
            || [
                failure.particle_index,
                failure.local_interval_index,
                failure.packed_boundary_index,
                failure.field_term_index,
                failure.static_opcode_index,
            ]
            .iter()
            .any(|value| *value != 0)
        {
            return Err(backend(
                "native success returned a noncanonical failure payload",
            ));
        }
        return Ok(());
    }
    if !(1..=2).contains(&failure.category)
        || !(1..=5).contains(&failure.kind)
        || !matches!(failure.stage, 0 | 1 | 2 | 3 | 5)
        || failure.particle_index == MISSING_INDEX
        || failure.local_interval_index == MISSING_INDEX
        || failure.packed_boundary_index == MISSING_INDEX
    {
        return Err(backend("native diagnostic failure payload is malformed"));
    }
    let row = usize::try_from(failure.particle_index)
        .map_err(|_| backend("native failure particle index exceeds usize"))?;
    if row + 1 >= offsets.len() {
        return Err(backend("native failure particle index is out of range"));
    }
    let row_stage_count = offsets[row + 1] - offsets[row] - 1;
    if failure.local_interval_index >= row_stage_count
        || failure.packed_boundary_index
            != offsets[row]
                .checked_add(failure.local_interval_index)
                .ok_or_else(|| backend("native failure boundary index overflowed"))?
    {
        return Err(backend("native failure interval indices are inconsistent"));
    }
    let field = if failure.field_term_index == MISSING_INDEX {
        None
    } else {
        let index = usize::try_from(failure.field_term_index)
            .map_err(|_| backend("native failure field-term index exceeds usize"))?;
        Some(
            children
                .get(index)
                .ok_or_else(|| backend("native failure field-term index is out of range"))?,
        )
    };
    if field.is_none() && failure.static_opcode_index != MISSING_INDEX {
        return Err(backend(
            "native failure omitted the field for its static opcode",
        ));
    }
    if let (Some(FieldChild::Static { opcode_count, .. }), opcode) =
        (field, failure.static_opcode_index)
    {
        if opcode != MISSING_INDEX
            && opcode
                >= u64::try_from(*opcode_count)
                    .map_err(|_| backend("static opcode count exceeds u64"))?
        {
            return Err(backend(
                "native failure static-opcode index is out of range",
            ));
        }
    }

    let no_field = field.is_none() && failure.static_opcode_index == MISSING_INDEX;
    let valid_shape = match (failure.kind, failure.category, failure.stage) {
        (1, 1 | 2, 1) => no_field && failure.phasor_failure_kind == 0,
        (2, 1, 0 | 2 | 3) => {
            matches!(field, Some(FieldChild::Static { .. }))
                && failure.static_opcode_index != MISSING_INDEX
                && failure.phasor_failure_kind == 0
        }
        (2, 2, 0 | 2 | 3) => {
            matches!(field, Some(FieldChild::Static { .. })) && failure.phasor_failure_kind == 0
        }
        (3, 2, 2) => {
            matches!(field, Some(FieldChild::Phasor(_)))
                && failure.static_opcode_index == MISSING_INDEX
                && (1..=6).contains(&failure.phasor_failure_kind)
        }
        (4, 1, 0) => no_field && failure.phasor_failure_kind == 0,
        (4, 2, 2) => {
            failure.phasor_failure_kind == 0
                && (no_field
                    || matches!(field, Some(FieldChild::Phasor(_)))
                        && failure.static_opcode_index == MISSING_INDEX)
        }
        (4, 2, 3 | 5) => no_field && failure.phasor_failure_kind == 0,
        (5, 2, 5) => no_field && failure.phasor_failure_kind == 0,
        _ => false,
    };
    if !valid_shape {
        return Err(backend(
            "native diagnostic category/kind/stage/field combination is impossible",
        ));
    }
    Ok(())
}

fn validate_success_result(
    result: TimePartitionResultRawV1,
    particle_count: u64,
    boundary_count: u64,
    stage_count: u64,
) -> Result<(), SimulationError> {
    let needed_blocks = particle_count / 256 + u64::from(particle_count % 256 != 0);
    if result.abi_version != ABI_VERSION
        || result.particle_count != particle_count
        || result.boundary_count != boundary_count
        || result.stage_count != stage_count
        || result.grid_blocks == 0
        || result.grid_blocks > needed_blocks
        || result.threads_per_block != 256
    {
        return Err(backend(
            "native success returned inconsistent launch telemetry",
        ));
    }
    Ok(())
}

fn decode_diagnostic_failure(failure: TimePartitionFailureRawV1) -> SimulationError {
    let message = format!(
        "partition row {} interval {} packed boundary {}: CUDA diagnostic failure kind {}, stage {}, field term {}, static opcode {}, phasor kind {}",
        failure.particle_index,
        failure.local_interval_index,
        failure.packed_boundary_index,
        failure.kind,
        failure.stage,
        display_index(failure.field_term_index),
        display_index(failure.static_opcode_index),
        failure.phasor_failure_kind,
    );
    match failure.category {
        1 => SimulationError::InvalidInput(message),
        2 => SimulationError::NumericalFailure(message),
        _ => backend("native diagnostic failure category is invalid"),
    }
}

fn display_index(value: u64) -> String {
    if value == MISSING_INDEX {
        "none".into()
    } else {
        value.to_string()
    }
}

fn raw_backend_failure(
    code: i32,
    status: TimeCallStatusRawV1,
    failure: TimePartitionFailureRawV1,
) -> SimulationError {
    SimulationError::BackendFailure(format!(
        "CUDA time partition evaluate failed (status {code}, phase {}, primary {}, cleanup {}, diagnostic present {}, category {}, kind {}, stage {}, row {}, interval {})",
        status.phase,
        status.primary_cuda_error,
        status.cleanup_cuda_error,
        failure.present,
        failure.category,
        failure.kind,
        failure.stage,
        display_index(failure.particle_index),
        display_index(failure.local_interval_index),
    ))
}

fn close_children(children: &mut [FieldChild]) -> Option<SimulationError> {
    let mut primary = None;
    for child in children.iter_mut().rev() {
        if let Err(error) = child.close() {
            primary = Some(match primary {
                None => error,
                Some(previous) => append_cleanup(previous, &error),
            });
        }
    }
    primary
}

fn close_after_error(primary: SimulationError, children: &mut [FieldChild]) -> SimulationError {
    match close_children(children) {
        Some(cleanup) => append_cleanup(primary, &cleanup),
        None => primary,
    }
}

fn append_cleanup(primary: SimulationError, cleanup: &SimulationError) -> SimulationError {
    let suffix = format!("; cleanup also failed: {cleanup}");
    match primary {
        SimulationError::InvalidInput(message) => SimulationError::InvalidInput(message + &suffix),
        SimulationError::NumericalFailure(message) => {
            SimulationError::NumericalFailure(message + &suffix)
        }
        SimulationError::BackendUnavailable(message) => {
            SimulationError::BackendUnavailable(message + &suffix)
        }
        SimulationError::BackendFailure(message) => {
            SimulationError::BackendFailure(message + &suffix)
        }
    }
}

fn invalid(message: impl Into<String>) -> SimulationError {
    SimulationError::InvalidInput(format!("CUDA time partition: {}", message.into()))
}

fn backend(message: impl Into<String>) -> SimulationError {
    SimulationError::BackendFailure(format!("CUDA time partition: {}", message.into()))
}

fn allocation(label: &str, error: std::collections::TryReserveError) -> SimulationError {
    backend(format!("cannot allocate {label}: {error}"))
}
