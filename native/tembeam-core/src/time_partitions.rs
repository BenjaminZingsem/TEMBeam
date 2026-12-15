//! Private packed schedules for stateless CPU time-partition diagnostics.
//!
//! This module validates every represented clock before any field evaluation.
//! It does not own a resident session or choose/accept a schedule.

use crate::core::{Integrator, SimulationError};
use crate::sha256::{hex, Sha256};
use crate::time_fields::PreparedCpuTimeDependentFieldProgramV1;
use crate::time_step_trials::{diagnose_time_dependent_partition_f64, TimeDependentStepStageV1};

const SCHEDULE_DOMAIN: &[u8] = b"tembeam.time-partition-schedule.v1\0";

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PackedPartitionScheduleV1 {
    pub stage_offsets: Vec<u64>,
    pub stage_count: usize,
    pub schedule_sha256: String,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PackedCpuTimePartitionResultV1 {
    pub stages: Vec<[f64; 26]>,
    pub endpoints: Vec<[f64; 7]>,
    pub stage_offsets: Vec<u64>,
    pub schedule_sha256: String,
}

fn invalid(message: impl Into<String>) -> SimulationError {
    SimulationError::InvalidInput(message.into())
}

fn backend(message: impl Into<String>) -> SimulationError {
    SimulationError::BackendFailure(message.into())
}

/// Addressability is a representation check, not a policy quota.
fn checked_array_bytes(
    count: usize,
    element_bytes: usize,
    label: &str,
) -> Result<(), SimulationError> {
    count
        .checked_mul(element_bytes)
        .filter(|bytes| *bytes <= isize::MAX as usize)
        .map(|_| ())
        .ok_or_else(|| backend(format!("{label} exceeds addressable byte capacity")))
}

fn indexed_clock_error(
    error: SimulationError,
    row: usize,
    interval: usize,
    packed: usize,
) -> SimulationError {
    let context = format!("partition row {row} interval {interval} packed boundary {packed}: ");
    match error {
        SimulationError::InvalidInput(message) => invalid(format!("{context}{message}")),
        SimulationError::NumericalFailure(message) => {
            SimulationError::NumericalFailure(format!("{context}{message}"))
        }
        SimulationError::BackendFailure(message) => backend(format!("{context}{message}")),
        SimulationError::BackendUnavailable(message) => {
            SimulationError::BackendUnavailable(format!("{context}{message}"))
        }
    }
}

fn represented_interval(start: f64, end: f64) -> Result<(), SimulationError> {
    if !start.is_finite() || !end.is_finite() || start >= end {
        return Err(invalid("boundaries must be finite and strictly increasing"));
    }
    let dt = end - start;
    if !dt.is_finite() || dt <= 0.0 {
        return Err(SimulationError::NumericalFailure(
            "interval duration is not representable".into(),
        ));
    }
    let midpoint = start + 0.5 * dt;
    if !midpoint.is_finite() || midpoint <= start || midpoint >= end {
        return Err(SimulationError::NumericalFailure(
            "interval midpoint is not representable".into(),
        ));
    }
    Ok(())
}

fn schedule_hash(
    particle_count: usize,
    boundaries: &[f64],
    offsets: &[u64],
) -> Result<String, SimulationError> {
    let n = u64::try_from(particle_count).map_err(|_| backend("particle count exceeds u64"))?;
    let b = u64::try_from(boundaries.len()).map_err(|_| backend("boundary count exceeds u64"))?;
    let o = u64::try_from(offsets.len()).map_err(|_| backend("offset count exceeds u64"))?;
    // Sha256's streaming length is counted in u64 bytes and finalized in u64 bits.
    let scalar_count = 3_u64
        .checked_add(o)
        .and_then(|value| value.checked_add(b))
        .ok_or_else(|| backend("schedule digest length overflows u64"))?;
    let digest_bytes = scalar_count
        .checked_mul(8)
        .and_then(|value| value.checked_add(u64::try_from(SCHEDULE_DOMAIN.len()).ok()?))
        .ok_or_else(|| backend("schedule digest byte length overflows u64"))?;
    if digest_bytes > u64::MAX / 8 {
        return Err(backend("schedule digest bit length overflows u64"));
    }
    let mut hasher = Sha256::new();
    hasher.update(SCHEDULE_DOMAIN);
    for value in [n, b, o] {
        hasher.update(&value.to_le_bytes());
    }
    for value in offsets {
        hasher.update(&value.to_le_bytes());
    }
    for value in boundaries {
        hasher.update(&value.to_bits().to_le_bytes());
    }
    Ok(hex(hasher.finalize()))
}

/// Validate CSR-like row offsets and all clocks without sampling a field.
pub(crate) fn validate_packed_partition_schedule(
    particle_count: usize,
    boundaries: &[f64],
    offsets: &[u64],
) -> Result<PackedPartitionScheduleV1, SimulationError> {
    if particle_count == 0 {
        return Err(invalid("partition batch requires at least one particle"));
    }
    let expected_offsets = particle_count
        .checked_add(1)
        .ok_or_else(|| backend("partition offset count overflows usize"))?;
    if offsets.len() != expected_offsets {
        return Err(invalid(format!(
            "boundary_offsets requires {expected_offsets} entries for {particle_count} particles"
        )));
    }
    let boundary_count =
        u64::try_from(boundaries.len()).map_err(|_| backend("boundary count exceeds u64"))?;
    if offsets[0] != 0 || offsets[particle_count] != boundary_count {
        return Err(invalid(
            "boundary_offsets must begin at zero and end at boundary count",
        ));
    }
    let stage_count = boundaries
        .len()
        .checked_sub(particle_count)
        .ok_or_else(|| invalid("partition rows require at least two boundaries each"))?;
    checked_array_bytes(
        boundaries.len(),
        std::mem::size_of::<f64>(),
        "boundary payload",
    )?;
    checked_array_bytes(
        offsets.len(),
        std::mem::size_of::<u64>(),
        "boundary offsets",
    )?;
    checked_array_bytes(
        expected_offsets,
        std::mem::size_of::<u64>(),
        "stage offsets",
    )?;
    checked_array_bytes(
        stage_count,
        std::mem::size_of::<[f64; 26]>(),
        "packed stages",
    )?;
    checked_array_bytes(
        particle_count,
        std::mem::size_of::<[f64; 7]>(),
        "packed endpoints",
    )?;
    // Also check the published shape products independently of Vec's element size.
    checked_array_bytes(stage_count, 26 * std::mem::size_of::<f64>(), "stage shape")?;
    checked_array_bytes(
        particle_count,
        7 * std::mem::size_of::<f64>(),
        "endpoint shape",
    )?;

    let mut stage_offsets = Vec::<u64>::new();
    stage_offsets
        .try_reserve_exact(expected_offsets)
        .map_err(|error| backend(format!("cannot allocate partition stage offsets: {error}")))?;
    stage_offsets.push(0);
    for row in 0..particle_count {
        let first = offsets[row];
        let last = offsets[row + 1];
        if first > boundary_count || last > boundary_count || last < first || last - first < 2 {
            return Err(invalid(format!(
                "partition row {row} requires at least two ordered in-range boundary offsets"
            )));
        }
        let row_stages = last - first - 1;
        let after = stage_offsets[row]
            .checked_add(row_stages)
            .ok_or_else(|| backend("partition stage offsets overflow u64"))?;
        stage_offsets.push(after);
    }
    if stage_offsets[particle_count]
        != u64::try_from(stage_count).map_err(|_| backend("stage count exceeds u64"))?
    {
        return Err(invalid(
            "partition stage offset total does not match boundary count",
        ));
    }
    // Every clock is checked before any row can call the actual candidate.
    for row in 0..particle_count {
        let first =
            usize::try_from(offsets[row]).map_err(|_| backend("boundary offset exceeds usize"))?;
        let last = usize::try_from(offsets[row + 1])
            .map_err(|_| backend("boundary offset exceeds usize"))?;
        for (interval, pair) in boundaries[first..last].windows(2).enumerate() {
            represented_interval(pair[0], pair[1])
                .map_err(|error| indexed_clock_error(error, row, interval, first + interval))?;
        }
    }
    let schedule_sha256 = schedule_hash(particle_count, boundaries, offsets)?;
    Ok(PackedPartitionScheduleV1 {
        stage_offsets,
        stage_count,
        schedule_sha256,
    })
}

fn stage_row(stage: TimeDependentStepStageV1) -> [f64; 26] {
    let mut row = [0.0; 26];
    row[..4].copy_from_slice(&[
        stage.start_time_s,
        stage.end_time_s,
        stage.midpoint_time_s,
        stage.dt_s,
    ]);
    for (offset, vector) in [
        (4, stage.before_position_m),
        (7, stage.before_momentum_kg_m_per_s),
        (10, stage.predicted_midpoint_m),
        (13, stage.electric_v_per_m),
        (16, stage.magnetic_t),
        (19, stage.after_position_m),
        (22, stage.after_momentum_kg_m_per_s),
    ] {
        row[offset..offset + 3].copy_from_slice(&vector);
    }
    row[25] = stage.electric_work_j;
    row
}

/// Evaluate rows serially from immutable starts and publish only a complete result.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_cpu_packed_time_partitions(
    program: &PreparedCpuTimeDependentFieldProgramV1,
    positions: &[[f64; 3]],
    momenta: &[[f64; 3]],
    charge_c: f64,
    mass_kg: f64,
    boundaries: &[f64],
    offsets: &[u64],
    integrator: Integrator,
) -> Result<PackedCpuTimePartitionResultV1, SimulationError> {
    if positions.len() != momenta.len() || positions.is_empty() {
        return Err(invalid(
            "partition positions and momenta must be nonempty equal-length N-by-3 arrays",
        ));
    }
    let plan = validate_packed_partition_schedule(positions.len(), boundaries, offsets)?;
    let mut stages = Vec::new();
    stages
        .try_reserve_exact(plan.stage_count)
        .map_err(|error| backend(format!("cannot allocate packed partition stages: {error}")))?;
    let mut endpoints = Vec::new();
    endpoints
        .try_reserve_exact(positions.len())
        .map_err(|error| {
            backend(format!(
                "cannot allocate packed partition endpoints: {error}"
            ))
        })?;
    for row in 0..positions.len() {
        let first =
            usize::try_from(offsets[row]).map_err(|_| backend("boundary offset exceeds usize"))?;
        let last = usize::try_from(offsets[row + 1])
            .map_err(|_| backend("boundary offset exceeds usize"))?;
        let trial = diagnose_time_dependent_partition_f64(
            program,
            positions[row],
            momenta[row],
            charge_c,
            mass_kg,
            &boundaries[first..last],
            integrator,
        )
        .map_err(|error| {
            let context = format!("partition row {row}: ");
            match error {
                SimulationError::InvalidInput(message) => invalid(format!("{context}{message}")),
                SimulationError::NumericalFailure(message) => {
                    SimulationError::NumericalFailure(format!("{context}{message}"))
                }
                SimulationError::BackendFailure(message) => backend(format!("{context}{message}")),
                SimulationError::BackendUnavailable(message) => {
                    SimulationError::BackendUnavailable(format!("{context}{message}"))
                }
            }
        })?;
        for stage in trial.stages {
            stages.push(stage_row(stage));
        }
        let end = trial.endpoint;
        endpoints.push([
            end.position_m[0],
            end.position_m[1],
            end.position_m[2],
            end.momentum_kg_m_per_s[0],
            end.momentum_kg_m_per_s[1],
            end.momentum_kg_m_per_s[2],
            end.electric_work_j,
        ]);
    }
    Ok(PackedCpuTimePartitionResultV1 {
        stages,
        endpoints,
        stage_offsets: plan.stage_offsets,
        schedule_sha256: plan.schedule_sha256,
    })
}
