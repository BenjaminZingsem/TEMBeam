//! Continuous drift-chord close-approach guard for the direct Coulomb oracle.
//!
//! Kick-drift-kick advances every particle along one exact straight coordinate-
//! time chord during each drift. This additive CPU contract evaluates the
//! analytical pair minimum on every such chord and fails transactionally when
//! the declared closed separation threshold is reached. It is not a collision
//! model and does not cover curved motion between force evaluations.

use crate::collective::{
    capture_direct_coulomb_diagnostics_v1, cpu_metadata, evaluate_forces_f64,
    finish_direct_coulomb_diagnostics_v1, finish_direct_coulomb_diagnostics_v2,
    promote_direct_coulomb_metadata_v2, DirectCoulombConfigV1, DirectCoulombDiagnosticsV2,
    DirectCoulombMetadataV2,
};
use crate::core::{velocity, ParticleBatch, SimulationError};

pub const DIRECT_COULOMB_CLOSE_APPROACH_GUARD_V1: &str = "direct_coulomb_close_approach_guard.v1";

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DirectCoulombCloseApproachConfigV1 {
    pub coulomb: DirectCoulombConfigV1,
    /// Closed guard threshold. A chord minimum less than or equal to this
    /// value fails without publishing a partial outcome.
    pub minimum_allowed_pair_separation_m: f64,
}

impl DirectCoulombCloseApproachConfigV1 {
    fn validate(self, particle_count: usize) -> Result<(), SimulationError> {
        self.coulomb.validate(particle_count)?;
        let threshold = self.minimum_allowed_pair_separation_m;
        if !threshold.is_finite() || threshold <= 0.0 {
            return Err(SimulationError::InvalidInput(
                "direct Coulomb close-approach threshold must be finite and positive".to_owned(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DirectCoulombDriftChordMinimumV1 {
    pub separation_m: f64,
    pub step_index: u64,
    pub first_particle_index: usize,
    pub second_particle_index: usize,
    /// Fraction in the closed interval `[0, 1]` along the straight drift.
    pub drift_fraction: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DirectCoulombCloseApproachDiagnosticsV1 {
    pub direct_diagnostics: DirectCoulombDiagnosticsV2,
    pub minimum_drift_chord: Option<DirectCoulombDriftChordMinimumV1>,
    pub minimum_allowed_pair_separation_m: f64,
    pub drift_chord_pair_evaluation_count: u128,
    pub all_outputs_finite: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DirectCoulombCloseApproachMetadataV1 {
    pub contract_version: &'static str,
    pub base_execution: DirectCoulombMetadataV2,
    pub chord_model: &'static str,
    pub threshold_policy: &'static str,
    pub deterministic_tie_policy: &'static str,
    pub base_limitations_interpretation: &'static str,
    pub transactional_failure: bool,
    pub limitations: Vec<&'static str>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DirectCoulombCloseApproachOutcomeV1 {
    pub particles: ParticleBatch,
    pub diagnostics: DirectCoulombCloseApproachDiagnosticsV1,
    pub metadata: DirectCoulombCloseApproachMetadataV1,
}

fn hypot3(value: [f64; 3]) -> f64 {
    value[0].hypot(value[1]).hypot(value[2])
}

fn checked_difference(left: f64, right: f64, context: &str) -> Result<f64, SimulationError> {
    let value = left - right;
    if !value.is_finite() {
        return Err(SimulationError::NumericalFailure(format!(
            "direct Coulomb close-approach {context} became non-finite"
        )));
    }
    Ok(value)
}

/// Return the clamped minimizer of `|r0 + alpha * delta|` without forming
/// unscaled squared norms. The scaled comparison avoids overflowing a quotient
/// whose only relevant information would be that the minimizer lies past one.
fn closest_fraction(r0: [f64; 3], delta: [f64; 3]) -> Result<f64, SimulationError> {
    let delta_scale = delta
        .iter()
        .fold(0.0_f64, |scale, value| scale.max(value.abs()));
    if delta_scale == 0.0 {
        return Ok(0.0);
    }
    let r_scale = r0
        .iter()
        .fold(0.0_f64, |scale, value| scale.max(value.abs()));
    if r_scale == 0.0 {
        return Ok(0.0);
    }
    if !delta_scale.is_finite() || !r_scale.is_finite() {
        return Err(SimulationError::NumericalFailure(
            "direct Coulomb close-approach scaling became non-finite".to_owned(),
        ));
    }
    let d = delta.map(|value| value / delta_scale);
    let r = r0.map(|value| value / r_scale);
    let denominator = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    let projection = -(r[0] * d[0] + r[1] * d[1] + r[2] * d[2]) / denominator;
    if !denominator.is_finite() || denominator <= 0.0 || !projection.is_finite() {
        return Err(SimulationError::NumericalFailure(
            "direct Coulomb close-approach projection became invalid".to_owned(),
        ));
    }
    if projection <= 0.0 {
        return Ok(0.0);
    }
    let endpoint_threshold = delta_scale / projection;
    if endpoint_threshold.is_finite() && r_scale >= endpoint_threshold {
        return Ok(1.0);
    }
    let fraction = (r_scale * projection) / delta_scale;
    if !fraction.is_finite() || !(0.0..=1.0).contains(&fraction) {
        return Err(SimulationError::NumericalFailure(
            "direct Coulomb close-approach fraction became invalid".to_owned(),
        ));
    }
    Ok(fraction)
}

fn drift_chord_minimum(
    start: &[[f64; 3]],
    end: &ParticleBatch,
    step_index: u64,
) -> Result<Option<DirectCoulombDriftChordMinimumV1>, SimulationError> {
    let mut minimum: Option<DirectCoulombDriftChordMinimumV1> = None;
    for first in 0..start.len().saturating_sub(1) {
        for second in first + 1..start.len() {
            let r0 = [
                checked_difference(start[first][0], start[second][0], "initial x separation")?,
                checked_difference(start[first][1], start[second][1], "initial y separation")?,
                checked_difference(start[first][2], start[second][2], "initial z separation")?,
            ];
            let first_delta = [
                checked_difference(end.x[first], start[first][0], "first x displacement")?,
                checked_difference(end.y[first], start[first][1], "first y displacement")?,
                checked_difference(end.z[first], start[first][2], "first z displacement")?,
            ];
            let second_delta = [
                checked_difference(end.x[second], start[second][0], "second x displacement")?,
                checked_difference(end.y[second], start[second][1], "second y displacement")?,
                checked_difference(end.z[second], start[second][2], "second z displacement")?,
            ];
            let relative_delta = [
                checked_difference(first_delta[0], second_delta[0], "relative x displacement")?,
                checked_difference(first_delta[1], second_delta[1], "relative y displacement")?,
                checked_difference(first_delta[2], second_delta[2], "relative z displacement")?,
            ];
            let fraction = closest_fraction(r0, relative_delta)?;
            let separation_vector = [
                relative_delta[0].mul_add(fraction, r0[0]),
                relative_delta[1].mul_add(fraction, r0[1]),
                relative_delta[2].mul_add(fraction, r0[2]),
            ];
            let separation = hypot3(separation_vector);
            if !separation.is_finite() {
                return Err(SimulationError::NumericalFailure(format!(
                    "direct Coulomb drift-chord separation became non-finite for pair ({first}, {second}) at step {step_index}"
                )));
            }
            let candidate = DirectCoulombDriftChordMinimumV1 {
                separation_m: separation,
                step_index,
                first_particle_index: first,
                second_particle_index: second,
                drift_fraction: fraction,
            };
            if minimum.as_ref().map_or(true, |current| {
                candidate.separation_m < current.separation_m
            }) {
                minimum = Some(candidate);
            }
        }
    }
    Ok(minimum)
}

/// Run the deterministic FP64 CPU direct oracle with an exact per-drift chord
/// minimum and a closed fail-fast separation threshold.
pub fn run_direct_coulomb_close_approach_guard_cpu_v1(
    mut particles: ParticleBatch,
    config: DirectCoulombCloseApproachConfigV1,
) -> Result<DirectCoulombCloseApproachOutcomeV1, SimulationError> {
    config.validate(particles.len())?;
    let initial = capture_direct_coulomb_diagnostics_v1(&particles, config.coulomb)?;
    let mut force = vec![[0.0; 3]; particles.len()];
    let mut sampled_minimum = evaluate_forces_f64(&particles, config.coulomb, &mut force, 0)?;
    let half_dt = 0.5 * config.coulomb.dt_s;
    let mut chord_minimum: Option<DirectCoulombDriftChordMinimumV1> = None;

    for step in 0..config.coulomb.steps {
        let start = particles.positions_aos();
        for (index, value) in force.iter().enumerate() {
            particles.px[index] += half_dt * value[0];
            particles.py[index] += half_dt * value[1];
            particles.pz[index] += half_dt * value[2];
            let drift_velocity = velocity(
                [
                    particles.px[index],
                    particles.py[index],
                    particles.pz[index],
                ],
                config.coulomb.mass_kg,
            );
            particles.x[index] += config.coulomb.dt_s * drift_velocity[0];
            particles.y[index] += config.coulomb.dt_s * drift_velocity[1];
            particles.z[index] += config.coulomb.dt_s * drift_velocity[2];
            if ![
                particles.x[index],
                particles.y[index],
                particles.z[index],
                particles.px[index],
                particles.py[index],
                particles.pz[index],
            ]
            .iter()
            .all(|value| value.is_finite())
            {
                return Err(SimulationError::NumericalFailure(format!(
                    "direct Coulomb guarded kick-drift became non-finite for particle {index} at step {step}"
                )));
            }
        }

        let step_minimum = drift_chord_minimum(&start, &particles, step)?;
        if let Some(candidate) = step_minimum {
            if candidate.separation_m <= config.minimum_allowed_pair_separation_m {
                return Err(SimulationError::NumericalFailure(format!(
                    "direct Coulomb close-approach guard reached the closed threshold for pair ({}, {}) at step {} and drift fraction {:.17e}: separation {:.17e} m <= threshold {:.17e} m; no partial outcome was published",
                    candidate.first_particle_index,
                    candidate.second_particle_index,
                    candidate.step_index,
                    candidate.drift_fraction,
                    candidate.separation_m,
                    config.minimum_allowed_pair_separation_m,
                )));
            }
            if chord_minimum.as_ref().map_or(true, |current| {
                candidate.separation_m < current.separation_m
            }) {
                chord_minimum = Some(candidate);
            }
        }

        let state_minimum = evaluate_forces_f64(&particles, config.coulomb, &mut force, step + 1)?;
        sampled_minimum = match (sampled_minimum, state_minimum) {
            (Some(left), Some(right)) => Some(left.min(right)),
            (None, None) => None,
            _ => {
                return Err(SimulationError::BackendFailure(
                    "direct Coulomb guarded pair-separation sampling changed cohort cardinality"
                        .to_owned(),
                ));
            }
        };
        for (index, value) in force.iter().enumerate() {
            particles.px[index] += half_dt * value[0];
            particles.py[index] += half_dt * value[1];
            particles.pz[index] += half_dt * value[2];
            if !particles.px[index].is_finite()
                || !particles.py[index].is_finite()
                || !particles.pz[index].is_finite()
            {
                return Err(SimulationError::NumericalFailure(format!(
                    "direct Coulomb guarded final kick became non-finite for particle {index} at step {step}"
                )));
            }
        }
    }

    let endpoint = finish_direct_coulomb_diagnostics_v1(&particles, config.coulomb, initial)?;
    let direct_diagnostics = finish_direct_coulomb_diagnostics_v2(endpoint, sampled_minimum)?;
    let n = particles.len() as u128;
    let drift_chord_pair_evaluation_count = n
        .checked_mul(n.saturating_sub(1))
        .and_then(|value| value.checked_div(2))
        .and_then(|value| value.checked_mul(config.coulomb.steps as u128))
        .ok_or_else(|| {
            SimulationError::InvalidInput(
                "direct Coulomb drift-chord pair evaluation count overflow".to_owned(),
            )
        })?;
    Ok(DirectCoulombCloseApproachOutcomeV1 {
        particles,
        diagnostics: DirectCoulombCloseApproachDiagnosticsV1 {
            direct_diagnostics,
            minimum_drift_chord: chord_minimum,
            minimum_allowed_pair_separation_m: config.minimum_allowed_pair_separation_m,
            drift_chord_pair_evaluation_count,
            all_outputs_finite: true,
        },
        metadata: DirectCoulombCloseApproachMetadataV1 {
            contract_version: DIRECT_COULOMB_CLOSE_APPROACH_GUARD_V1,
            base_execution: promote_direct_coulomb_metadata_v2(cpu_metadata(config.coulomb), 0, 0),
            chord_model: "exact analytical minimum of each pair's straight KDK drift chord in coordinate time",
            threshold_policy: "closed: separation less than or equal to the declared threshold fails transactionally",
            deterministic_tie_policy: "ascending step then ascending unordered particle pair; equal minima retain the first",
            base_limitations_interpretation: "the embedded direct-v2 limitations describe the unguarded base integrator; this wrapper replaces only its no-drift-chord-guard limitation",
            transactional_failure: true,
            limitations: vec![
                "CPU FP64 only; CUDA chord reduction remains unimplemented",
                "guards straight KDK drift chords only; it is not a collision, scattering, or adaptive event model",
                "no collision response, step rejection, retry, subcycling, or trajectory history",
                "instantaneous electrostatic direct model limitations remain unchanged",
                "bounded O(N^2) validator, not scalable collective transport",
            ],
        },
    })
}
