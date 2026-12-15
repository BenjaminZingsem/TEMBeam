//! Absolute emission-anchored clocks for prescribed time-dependent transport.
//!
//! The requested step is a canonical time-grid spacing. Actual integration
//! duration is the difference of adjacent representable boundaries, including
//! a possible final clip to an absolute stop. No clock is accumulated across
//! calls, so changing advance partitions cannot reset or drift the RF phase.

use crate::core::SimulationError;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmissionClockV1 {
    pub emission_time_s: f64,
    pub step_dt_s: f64,
    pub absolute_stop_time_s: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmissionIntervalV1 {
    pub start_time_s: f64,
    pub midpoint_time_s: f64,
    pub end_time_s: f64,
    pub dt_s: f64,
    pub reaches_stop: bool,
}

impl EmissionClockV1 {
    pub fn validate(self) -> Result<(), SimulationError> {
        if !self.emission_time_s.is_finite() {
            return Err(SimulationError::InvalidInput(
                "emission time must be finite".to_owned(),
            ));
        }
        if !self.step_dt_s.is_finite() || self.step_dt_s <= 0.0 {
            return Err(SimulationError::InvalidInput(
                "emission clock step_dt_s must be positive and finite".to_owned(),
            ));
        }
        if let Some(stop) = self.absolute_stop_time_s {
            if !stop.is_finite() || stop < self.emission_time_s {
                return Err(SimulationError::InvalidInput(
                    "absolute stop must be finite and not precede emission".to_owned(),
                ));
            }
        }
        Ok(())
    }

    /// Resolve one relative step into absolute times. `None` means the
    /// configured stop has already been reached; it does not signal failure.
    pub fn interval(self, step_index: u64) -> Result<Option<EmissionIntervalV1>, SimulationError> {
        self.validate()?;
        let elapsed = self.step_dt_s * step_index as f64;
        let start = self.emission_time_s + elapsed;
        if !elapsed.is_finite() || !start.is_finite() {
            return Err(numerical("start-time arithmetic is non-finite"));
        }
        if self.absolute_stop_time_s.is_some_and(|stop| start >= stop) {
            return Ok(None);
        }
        let next_index = step_index
            .checked_add(1)
            .ok_or_else(|| numerical("relative step index cannot advance without u64 overflow"))?;
        let next_elapsed = self.step_dt_s * next_index as f64;
        let nominal_end = self.emission_time_s + next_elapsed;
        if !next_elapsed.is_finite() || !nominal_end.is_finite() {
            return Err(numerical("end-time arithmetic is non-finite"));
        }
        let end = self
            .absolute_stop_time_s
            .map_or(nominal_end, |stop| nominal_end.min(stop));
        let dt = end - start;
        let midpoint = start + 0.5 * dt;
        if !dt.is_finite() || dt <= 0.0 || !midpoint.is_finite() {
            return Err(numerical("time interval is non-finite or does not advance"));
        }
        if midpoint <= start || midpoint >= end {
            return Err(numerical(
                "temporal midpoint cannot be represented strictly within the interval",
            ));
        }
        Ok(Some(EmissionIntervalV1 {
            start_time_s: start,
            midpoint_time_s: midpoint,
            end_time_s: end,
            dt_s: dt,
            reaches_stop: self.absolute_stop_time_s.is_some_and(|stop| end == stop),
        }))
    }
}

fn numerical(message: &str) -> SimulationError {
    SimulationError::NumericalFailure(format!("emission clock: {message}"))
}
