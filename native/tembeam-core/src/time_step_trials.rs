//! Stateless CPU step-doubling diagnostics for the existing time-field pusher.
//!
//! These are independent unconstrained candidates, not accepted session steps
//! or a local/global error bound. Geometry and terminal events are absent.

use crate::core::{Integrator, SimulationError};
use crate::time_fields::{
    advance_time_dependent_candidate_traced_f64, PreparedCpuTimeDependentFieldProgramV1,
    TimeDependentStepV1,
};

/// One actual CPU pusher sampling stage, before session acceptance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimeDependentStepStageV1 {
    pub start_time_s: f64,
    pub end_time_s: f64,
    pub midpoint_time_s: f64,
    pub dt_s: f64,
    pub before_position_m: [f64; 3],
    pub before_momentum_kg_m_per_s: [f64; 3],
    pub predicted_midpoint_m: [f64; 3],
    pub electric_v_per_m: [f64; 3],
    pub magnetic_t: [f64; 3],
    pub after_position_m: [f64; 3],
    pub after_momentum_kg_m_per_s: [f64; 3],
    pub electric_work_j: f64,
}

/// Seven stages in full, two-half, four-quarter order, and three path ends.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimeDependentStepTrialV1 {
    pub stages: [TimeDependentStepStageV1; 7],
    pub endpoints: [TimeDependentStepV1; 3],
}

/// One stateless, explicitly partitioned candidate from an immutable start.
/// The stages are in boundary order; no stage is accepted by a session.
#[derive(Debug, Clone, PartialEq)]
pub struct TimeDependentPartitionTrialV1 {
    pub stages: Vec<TimeDependentStepStageV1>,
    pub endpoint: TimeDependentStepV1,
}

fn invalid(message: &str) -> SimulationError {
    SimulationError::InvalidInput(message.into())
}

fn nonrepresentable(message: &str) -> SimulationError {
    SimulationError::NumericalFailure(message.into())
}

/// Compute a represented sub-interval duration and its strictly interior
/// midpoint. The returned duration is always the difference of its endpoints.
fn interval(start: f64, end: f64) -> Result<(f64, f64), SimulationError> {
    if !start.is_finite() || !end.is_finite() || start >= end {
        return Err(invalid(
            "step-trial interval must have finite, increasing endpoints",
        ));
    }
    let dt = end - start;
    if !dt.is_finite() || dt <= 0.0 {
        return Err(nonrepresentable(
            "step-trial interval duration is not representable",
        ));
    }
    let midpoint = start + 0.5 * dt;
    if !midpoint.is_finite() || midpoint <= start || midpoint >= end {
        return Err(nonrepresentable("step-trial midpoint is not representable"));
    }
    Ok((dt, midpoint))
}

fn endpoint_at_fraction(start: f64, dt: f64, fraction: f64) -> Result<f64, SimulationError> {
    let value = start + fraction * dt;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(nonrepresentable("step-trial sub-boundary is not finite"))
    }
}

#[allow(clippy::too_many_arguments)]
fn stage(
    program: &PreparedCpuTimeDependentFieldProgramV1,
    position_m: [f64; 3],
    momentum_kg_m_per_s: [f64; 3],
    charge_c: f64,
    mass_kg: f64,
    start_time_s: f64,
    end_time_s: f64,
    dt_s: f64,
    midpoint_time_s: f64,
    integrator: Integrator,
) -> Result<(TimeDependentStepStageV1, TimeDependentStepV1), SimulationError> {
    let traced = advance_time_dependent_candidate_traced_f64(
        program,
        position_m,
        momentum_kg_m_per_s,
        charge_c,
        mass_kg,
        dt_s,
        midpoint_time_s,
        integrator,
    )?;
    // Stateless trial paths have no geometry clip: every unconstrained endpoint
    // must itself satisfy each placed static field's domain contract.
    program.validate_position(traced.step.position_m)?;
    let recorded = TimeDependentStepStageV1 {
        start_time_s,
        end_time_s,
        midpoint_time_s,
        dt_s,
        before_position_m: position_m,
        before_momentum_kg_m_per_s: momentum_kg_m_per_s,
        predicted_midpoint_m: traced.predicted_midpoint_m,
        electric_v_per_m: traced.fields.electric_v_per_m,
        magnetic_t: traced.fields.magnetic_t,
        after_position_m: traced.step.position_m,
        after_momentum_kg_m_per_s: traced.step.momentum_kg_m_per_s,
        electric_work_j: traced.step.electric_work_j,
    };
    Ok((recorded, traced.step))
}

fn sum_work(current: f64, contribution: f64) -> Result<f64, SimulationError> {
    let total = current + contribution;
    if total.is_finite() {
        Ok(total)
    } else {
        Err(nonrepresentable(
            "step-trial composite electric work is non-finite",
        ))
    }
}

/// Evaluate full, two-half and four-quarter candidates from the same initial
/// state. No candidate is accepted into a transport session.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_time_dependent_step_f64(
    program: &PreparedCpuTimeDependentFieldProgramV1,
    position_m: [f64; 3],
    momentum_kg_m_per_s: [f64; 3],
    charge_c: f64,
    mass_kg: f64,
    start_time_s: f64,
    end_time_s: f64,
    integrator: Integrator,
) -> Result<TimeDependentStepTrialV1, SimulationError> {
    let (outer_dt, outer_mid) = interval(start_time_s, end_time_s)?;
    let quarter_one = endpoint_at_fraction(start_time_s, outer_dt, 0.25)?;
    let half = outer_mid;
    let quarter_three = endpoint_at_fraction(start_time_s, outer_dt, 0.75)?;
    if !(start_time_s < quarter_one
        && quarter_one < half
        && half < quarter_three
        && quarter_three < end_time_s)
    {
        return Err(nonrepresentable(
            "step-trial subdivision is not representable",
        ));
    }
    let (half_dt_1, half_mid_1) = interval(start_time_s, half)?;
    let (half_dt_2, half_mid_2) = interval(half, end_time_s)?;
    let (quarter_dt_1, quarter_mid_1) = interval(start_time_s, quarter_one)?;
    let (quarter_dt_2, quarter_mid_2) = interval(quarter_one, half)?;
    let (quarter_dt_3, quarter_mid_3) = interval(half, quarter_three)?;
    let (quarter_dt_4, quarter_mid_4) = interval(quarter_three, end_time_s)?;

    let (full_stage, full) = stage(
        program,
        position_m,
        momentum_kg_m_per_s,
        charge_c,
        mass_kg,
        start_time_s,
        end_time_s,
        outer_dt,
        outer_mid,
        integrator,
    )?;
    let (half_stage_1, half_1) = stage(
        program,
        position_m,
        momentum_kg_m_per_s,
        charge_c,
        mass_kg,
        start_time_s,
        half,
        half_dt_1,
        half_mid_1,
        integrator,
    )?;
    let (half_stage_2, half_2) = stage(
        program,
        half_1.position_m,
        half_1.momentum_kg_m_per_s,
        charge_c,
        mass_kg,
        half,
        end_time_s,
        half_dt_2,
        half_mid_2,
        integrator,
    )?;
    let half_work = sum_work(half_1.electric_work_j, half_2.electric_work_j)?;
    let (quarter_stage_1, quarter_1) = stage(
        program,
        position_m,
        momentum_kg_m_per_s,
        charge_c,
        mass_kg,
        start_time_s,
        quarter_one,
        quarter_dt_1,
        quarter_mid_1,
        integrator,
    )?;
    let (quarter_stage_2, quarter_2) = stage(
        program,
        quarter_1.position_m,
        quarter_1.momentum_kg_m_per_s,
        charge_c,
        mass_kg,
        quarter_one,
        half,
        quarter_dt_2,
        quarter_mid_2,
        integrator,
    )?;
    let quarter_work_2 = sum_work(quarter_1.electric_work_j, quarter_2.electric_work_j)?;
    let (quarter_stage_3, quarter_3) = stage(
        program,
        quarter_2.position_m,
        quarter_2.momentum_kg_m_per_s,
        charge_c,
        mass_kg,
        half,
        quarter_three,
        quarter_dt_3,
        quarter_mid_3,
        integrator,
    )?;
    let quarter_work_3 = sum_work(quarter_work_2, quarter_3.electric_work_j)?;
    let (quarter_stage_4, quarter_4) = stage(
        program,
        quarter_3.position_m,
        quarter_3.momentum_kg_m_per_s,
        charge_c,
        mass_kg,
        quarter_three,
        end_time_s,
        quarter_dt_4,
        quarter_mid_4,
        integrator,
    )?;
    let quarter_work = sum_work(quarter_work_3, quarter_4.electric_work_j)?;

    Ok(TimeDependentStepTrialV1 {
        stages: [
            full_stage,
            half_stage_1,
            half_stage_2,
            quarter_stage_1,
            quarter_stage_2,
            quarter_stage_3,
            quarter_stage_4,
        ],
        endpoints: [
            full,
            TimeDependentStepV1 {
                electric_work_j: half_work,
                ..half_2
            },
            TimeDependentStepV1 {
                electric_work_j: quarter_work,
                ..quarter_4
            },
        ],
    })
}

/// Evaluate one candidate through caller-supplied absolute FP64 boundaries.
///
/// Every clock is preflighted before any field is sampled. Each interval uses
/// the same traced pusher and fresh field sample as the fixed step trial, but
/// no geometry, session state, event, history, or accepted step is changed.
/// There is no in-call cancellation token or artificial stage-count limit.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_time_dependent_partition_f64(
    program: &PreparedCpuTimeDependentFieldProgramV1,
    position_m: [f64; 3],
    momentum_kg_m_per_s: [f64; 3],
    charge_c: f64,
    mass_kg: f64,
    boundaries_s: &[f64],
    integrator: Integrator,
) -> Result<TimeDependentPartitionTrialV1, SimulationError> {
    if boundaries_s.len() < 2 {
        return Err(invalid("step partition requires at least two boundaries"));
    }
    // Validate the entire clock schedule before any allocation or sampling.
    // A second identical calculation below passes the represented differences
    // and midpoints to the existing stage helper without storing another array.
    for pair in boundaries_s.windows(2) {
        interval(pair[0], pair[1])?;
    }

    let stage_count = boundaries_s.len() - 1;
    checked_stage_capacity(stage_count)?;
    let mut stages = Vec::new();
    stages.try_reserve_exact(stage_count).map_err(|error| {
        SimulationError::BackendFailure(format!("cannot allocate step partition stages: {error}"))
    })?;

    let first = [boundaries_s[0], boundaries_s[1]];
    let (first_dt, first_midpoint) = interval(first[0], first[1])?;
    let (first_stage, mut endpoint) = stage(
        program,
        position_m,
        momentum_kg_m_per_s,
        charge_c,
        mass_kg,
        first[0],
        first[1],
        first_dt,
        first_midpoint,
        integrator,
    )?;
    stages.push(first_stage);

    for pair in boundaries_s.windows(2).skip(1) {
        let (dt, midpoint) = interval(pair[0], pair[1])?;
        let (recorded, next) = stage(
            program,
            endpoint.position_m,
            endpoint.momentum_kg_m_per_s,
            charge_c,
            mass_kg,
            pair[0],
            pair[1],
            dt,
            midpoint,
            integrator,
        )?;
        let electric_work_j = sum_work(endpoint.electric_work_j, next.electric_work_j)?;
        endpoint = TimeDependentStepV1 {
            electric_work_j,
            ..next
        };
        stages.push(recorded);
    }

    Ok(TimeDependentPartitionTrialV1 { stages, endpoint })
}

fn checked_stage_capacity(stage_count: usize) -> Result<(), SimulationError> {
    stage_count
        .checked_mul(std::mem::size_of::<TimeDependentStepStageV1>())
        .filter(|bytes| *bytes <= isize::MAX as usize)
        .map(|_| ())
        .ok_or_else(|| {
            SimulationError::BackendFailure(
                "step partition stage storage exceeds addressable size".into(),
            )
        })
}
