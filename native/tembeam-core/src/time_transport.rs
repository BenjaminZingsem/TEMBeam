//! Emission-anchored CPU transport for ordered prescribed time-dependent fields.
//!
//! Geometry uses the existing accepted-endpoint-chord contract, not continuous
//! collision detection or a fractional physical replay. All exposed times are
//! absolute. Event sequences are presentation ranks in the current sorted
//! snapshot: late relative rounds can insert earlier absolute-time events.

use crate::core::{Integrator, ParticleBatch, SimulationConfig, SimulationError};
use crate::emission_clock::{EmissionClockV1, EmissionIntervalV1};
use crate::time_fields::{
    advance_time_dependent_candidate_f64, PreparedCpuTimeDependentFieldProgramV1,
    TimeDependentFieldProgramV1,
};
use crate::transport_session::NativeTransportObservationPlane;
use crate::transport_session_v2::{
    chord_fraction, direction, event_order, observation_contains, signed_distance,
    strict_later_bracket, NativeTransportApertureOutcomeV2, NativeTransportApertureV2,
    NativeTransportEventKindV2, NativeTransportEventLocalizationV2, NativeTransportEventV2,
    NativeTransportParticleStatusV2, NativeTransportSessionV2State,
    NativeTransportTrackingDomainV2,
};
use std::collections::HashSet;

#[derive(Debug, Clone)]
pub struct TimeDependentTransportDescriptorV1 {
    pub program: TimeDependentFieldProgramV1,
    pub particles: ParticleBatch,
    pub emission_times_s: Vec<f64>,
    pub config: SimulationConfig,
    pub absolute_stop_time_s: Option<f64>,
    pub integrator: Integrator,
    pub observation_planes: Vec<NativeTransportObservationPlane>,
    pub apertures: Vec<NativeTransportApertureV2>,
    pub tracking_domains: Vec<NativeTransportTrackingDomainV2>,
    /// Positive display/output retention stride; never changes integration.
    pub trajectory_stride: u64,
}

impl TimeDependentTransportDescriptorV1 {
    /// Shared host validation and stable geometry indexing for both backends.
    pub(crate) fn canonicalize(&mut self) -> Result<(), SimulationError> {
        self.config.validate()?;
        self.particles.validate()?;
        if self.emission_times_s.len() != self.particles.len() || self.trajectory_stride == 0 {
            return Err(invalid(
                "emission-time length must match particles and trajectory stride must be positive",
            ));
        }
        for &epoch in &self.emission_times_s {
            EmissionClockV1 {
                emission_time_s: epoch,
                step_dt_s: self.config.dt_s,
                absolute_stop_time_s: self.absolute_stop_time_s,
            }
            .validate()?;
        }
        self.observation_planes.sort_by(|a, b| a.name.cmp(&b.name));
        self.apertures.sort_by(|a, b| a.name.cmp(&b.name));
        self.tracking_domains.sort_by(|a, b| a.name.cmp(&b.name));
        let mut names = HashSet::new();
        for plane in &self.observation_planes {
            plane.validate()?;
            if !names.insert(plane.name.as_str()) {
                return Err(invalid("geometry names must be unique"));
            }
        }
        for aperture in &self.apertures {
            aperture.validate()?;
            if !names.insert(aperture.name.as_str()) {
                return Err(invalid("geometry names must be unique"));
            }
        }
        for domain in &self.tracking_domains {
            domain.validate()?;
            if !names.insert(domain.name.as_str()) {
                return Err(invalid("geometry names must be unique"));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AbsoluteTimeLimitReasonV1 {
    AbsoluteStop,
    MaximumRelativeSteps,
}

/// Same geometry provenance as v2, but the wrapped `time_s` is absolute.
#[derive(Debug, Clone, PartialEq)]
pub struct AbsoluteTransportEventV1 {
    pub event: NativeTransportEventV2,
    pub time_limit_reason: Option<AbsoluteTimeLimitReasonV1>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AbsoluteTrajectorySampleV1 {
    pub completed_steps: u64,
    pub time_s: f64,
    pub position_m: [f64; 3],
    pub momentum_kg_m_s: [f64; 3],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimeDependentTransportAdvanceV1 {
    pub advanced_steps: u64,
    pub particle_steps: u128,
    pub events_added: usize,
    pub active_particle_count: usize,
    pub completed: bool,
}

#[derive(Debug)]
struct ParticleState {
    particles: ParticleBatch,
    times_s: Vec<f64>,
    statuses: Vec<NativeTransportParticleStatusV2>,
    work_j: Vec<f64>,
}

/// Transactional fixed-grid CPU oracle; CUDA and preview dispatch are separate.
#[derive(Debug)]
pub struct CpuTimeDependentTransportSessionV1 {
    program: Option<PreparedCpuTimeDependentFieldProgramV1>,
    source_content_sha256: String,
    data: Option<ParticleState>,
    emission_times_s: Vec<f64>,
    config: SimulationConfig,
    absolute_stop_time_s: Option<f64>,
    integrator: Integrator,
    observation_planes: Vec<NativeTransportObservationPlane>,
    apertures: Vec<NativeTransportApertureV2>,
    tracking_domains: Vec<NativeTransportTrackingDomainV2>,
    trajectory_stride: u64,
    trajectories: Vec<Vec<AbsoluteTrajectorySampleV1>>,
    events: Vec<AbsoluteTransportEventV1>,
    advanced_steps: u64,
    particle_steps: u128,
    phase: NativeTransportSessionV2State,
}

impl CpuTimeDependentTransportSessionV1 {
    pub fn new(
        mut descriptor: TimeDependentTransportDescriptorV1,
    ) -> Result<Self, SimulationError> {
        descriptor.canonicalize()?;
        let count = descriptor.particles.len();
        let program = descriptor.program.prepare()?;
        let source_content_sha256 = program.source_content_sha256().to_owned();
        let mut data = ParticleState {
            particles: descriptor.particles,
            times_s: copy_slice(&descriptor.emission_times_s)?,
            statuses: filled(count, NativeTransportParticleStatusV2::Active)?,
            work_j: filled(count, 0.0)?,
        };
        let mut events = Vec::new();
        let mut trajectories = empty_rows(count)?;
        for (index, trajectory) in trajectories.iter_mut().enumerate() {
            let position = position(&data.particles, index);
            let momentum = momentum(&data.particles, index);
            program.validate_position(position)?;
            for (domain_index, domain) in descriptor.tracking_domains.iter().enumerate() {
                if !domain.contains_closed(position)? {
                    data.statuses[index] = NativeTransportParticleStatusV2::DomainExited;
                    push(
                        &mut events,
                        event(
                            index,
                            data.times_s[index],
                            position,
                            momentum,
                            NativeTransportEventKindV2::DomainExit {
                                domain_index,
                                policy: domain.policy,
                            },
                            NativeTransportEventLocalizationV2::InitialStateOwnership,
                            None,
                        ),
                    )?;
                }
            }
            for (plane_index, plane) in descriptor.observation_planes.iter().enumerate() {
                if signed_distance("plane", &plane.name, plane.origin_m, plane.normal, position)?
                    == 0.0
                    && observation_contains(plane, position)?
                {
                    push(
                        &mut events,
                        event(
                            index,
                            data.times_s[index],
                            position,
                            momentum,
                            NativeTransportEventKindV2::ObservationPlane {
                                plane_index,
                                direction: direction(momentum, plane.normal)?,
                            },
                            NativeTransportEventLocalizationV2::InitialStateOwnership,
                            None,
                        ),
                    )?;
                }
            }
            for (aperture_index, aperture) in descriptor.apertures.iter().enumerate() {
                if signed_distance(
                    "aperture",
                    &aperture.name,
                    aperture.origin_m,
                    aperture.normal,
                    position,
                )? == 0.0
                {
                    let outcome = if aperture.opening_contains(position)? {
                        NativeTransportApertureOutcomeV2::Transmitted
                    } else {
                        NativeTransportApertureOutcomeV2::Blocked
                    };
                    push(
                        &mut events,
                        event(
                            index,
                            data.times_s[index],
                            position,
                            momentum,
                            NativeTransportEventKindV2::Aperture {
                                aperture_index,
                                direction: direction(momentum, aperture.normal)?,
                                outcome,
                                policy: aperture.policy,
                            },
                            NativeTransportEventLocalizationV2::InitialStateOwnership,
                            None,
                        ),
                    )?;
                    if outcome == NativeTransportApertureOutcomeV2::Blocked {
                        data.statuses[index] = NativeTransportParticleStatusV2::ApertureAbsorbed;
                    }
                }
            }
            if data.statuses[index] == NativeTransportParticleStatusV2::Active
                && descriptor.absolute_stop_time_s == Some(data.times_s[index])
            {
                data.statuses[index] = NativeTransportParticleStatusV2::TimeLimit;
                push(
                    &mut events,
                    event(
                        index,
                        data.times_s[index],
                        position,
                        momentum,
                        NativeTransportEventKindV2::TimeLimit,
                        NativeTransportEventLocalizationV2::FixedTimeLimit { completed_steps: 0 },
                        Some(AbsoluteTimeLimitReasonV1::AbsoluteStop),
                    ),
                )?;
            }
            push(
                trajectory,
                AbsoluteTrajectorySampleV1 {
                    completed_steps: 0,
                    time_s: data.times_s[index],
                    position_m: position,
                    momentum_kg_m_s: momentum,
                },
            )?;
        }
        let phase = if active_count(&data) == 0 {
            NativeTransportSessionV2State::Completed
        } else {
            NativeTransportSessionV2State::Ready
        };
        sort_events(
            &mut events,
            &descriptor.observation_planes,
            &descriptor.apertures,
            &descriptor.tracking_domains,
        )?;
        Ok(Self {
            program: Some(program),
            source_content_sha256,
            data: Some(data),
            emission_times_s: descriptor.emission_times_s,
            config: descriptor.config,
            absolute_stop_time_s: descriptor.absolute_stop_time_s,
            integrator: descriptor.integrator,
            observation_planes: descriptor.observation_planes,
            apertures: descriptor.apertures,
            tracking_domains: descriptor.tracking_domains,
            trajectory_stride: descriptor.trajectory_stride,
            trajectories,
            events,
            advanced_steps: 0,
            particle_steps: 0,
            phase,
        })
    }

    pub fn source_content_sha256(&self) -> &str {
        &self.source_content_sha256
    }
    pub fn state(&self) -> NativeTransportSessionV2State {
        self.phase
    }
    pub fn advanced_steps(&self) -> u64 {
        self.advanced_steps
    }
    pub fn particle_steps(&self) -> u128 {
        self.particle_steps
    }
    pub fn particles(&self) -> Result<&ParticleBatch, SimulationError> {
        Ok(&self.data()?.particles)
    }
    pub fn times_s(&self) -> Result<&[f64], SimulationError> {
        Ok(&self.data()?.times_s)
    }
    pub fn statuses(&self) -> Result<&[NativeTransportParticleStatusV2], SimulationError> {
        Ok(&self.data()?.statuses)
    }
    pub fn electric_work_j(&self) -> Result<&[f64], SimulationError> {
        Ok(&self.data()?.work_j)
    }
    pub fn events(&self) -> &[AbsoluteTransportEventV1] {
        &self.events
    }
    pub fn trajectories(&self) -> &[Vec<AbsoluteTrajectorySampleV1>] {
        &self.trajectories
    }
    pub fn observation_planes(&self) -> &[NativeTransportObservationPlane] {
        &self.observation_planes
    }
    pub fn apertures(&self) -> &[NativeTransportApertureV2] {
        &self.apertures
    }
    pub fn tracking_domains(&self) -> &[NativeTransportTrackingDomainV2] {
        &self.tracking_domains
    }

    fn data(&self) -> Result<&ParticleState, SimulationError> {
        self.data
            .as_ref()
            .ok_or_else(|| invalid("time-dependent session is closed"))
    }

    pub fn close(&mut self) {
        self.program = None;
        self.data = None;
        self.trajectories = Vec::new();
        self.events = Vec::new();
        self.emission_times_s = Vec::new();
        self.observation_planes = Vec::new();
        self.apertures = Vec::new();
        self.tracking_domains = Vec::new();
        self.phase = NativeTransportSessionV2State::Closed;
    }

    /// Advance a transactional prefix. An already completed session returns
    /// a successful zero-work result; a closed or failed session rejects work.
    pub fn advance(
        &mut self,
        requested_steps: u64,
    ) -> Result<TimeDependentTransportAdvanceV1, SimulationError> {
        if requested_steps == 0 {
            return Err(invalid("advance requires positive requested_steps"));
        }
        if matches!(
            self.phase,
            NativeTransportSessionV2State::Failed | NativeTransportSessionV2State::Closed
        ) {
            return Err(invalid("time-dependent session is failed or closed"));
        }
        match self.advance_transaction(requested_steps) {
            Ok(result) => Ok(result),
            Err(error) => {
                self.phase = NativeTransportSessionV2State::Failed;
                Err(error)
            }
        }
    }

    fn advance_transaction(
        &mut self,
        requested_steps: u64,
    ) -> Result<TimeDependentTransportAdvanceV1, SimulationError> {
        let original = self.data()?;
        if active_count(original) == 0 {
            return Ok(TimeDependentTransportAdvanceV1 {
                advanced_steps: 0,
                particle_steps: 0,
                events_added: 0,
                active_particle_count: 0,
                completed: true,
            });
        }
        let mut staged = copy_state(original)?;
        let count = staged.particles.len();
        let mut new_samples = empty_rows(count)?;
        let mut new_events = Vec::new();
        let limit = requested_steps.min(self.config.steps - self.advanced_steps);
        let program = self
            .program
            .as_ref()
            .ok_or_else(|| invalid("time-dependent session is closed"))?;
        let mut rounds = 0;
        let mut particle_steps = 0_u128;
        for offset in 0..limit {
            let step = self.advanced_steps + offset;
            for (index, retained) in new_samples.iter_mut().enumerate() {
                if staged.statuses[index] != NativeTransportParticleStatusV2::Active {
                    continue;
                }
                let clock = EmissionClockV1 {
                    emission_time_s: self.emission_times_s[index],
                    step_dt_s: self.config.dt_s,
                    absolute_stop_time_s: self.absolute_stop_time_s,
                };
                let interval = clock
                    .interval(step)?
                    .ok_or_else(|| numerical("active particle has no advancing time interval"))?;
                // Signed zero is the same physical epoch. Every nonzero
                // boundary must otherwise match exactly, without a tolerance.
                if interval.start_time_s != staged.times_s[index] {
                    return Err(numerical(
                        "committed particle time does not match canonical emission clock",
                    ));
                }
                let before_position = position(&staged.particles, index);
                let before_momentum = momentum(&staged.particles, index);
                let next = advance_time_dependent_candidate_f64(
                    program,
                    before_position,
                    before_momentum,
                    self.config.charge_c,
                    self.config.mass_kg,
                    interval.dt_s,
                    interval.midpoint_time_s,
                    self.integrator,
                )?;
                let mut candidates = self.chord_events(
                    index,
                    step,
                    interval,
                    before_position,
                    before_momentum,
                    next.position_m,
                    next.momentum_kg_m_per_s,
                )?;
                candidates.sort_by(|a, b| {
                    a.0.total_cmp(&b.0).then_with(|| {
                        event_order(
                            &a.1.event,
                            &b.1.event,
                            &self.observation_planes,
                            &self.apertures,
                            &self.tracking_domains,
                        )
                    })
                });
                let terminal = candidates
                    .iter()
                    .find(|(_, _, status)| status.is_some())
                    .map(|(fraction, candidate, status)| {
                        (*fraction, candidate.clone(), status.unwrap())
                    });
                let cutoff = terminal.as_ref().map_or(1.0, |item| item.0);
                for (fraction, candidate, _) in candidates {
                    if fraction <= cutoff {
                        push(&mut new_events, candidate)?;
                    }
                }
                let (after_position, after_momentum, after_time, status) = match terminal {
                    Some((_, terminal, status)) => (
                        terminal.event.position_m,
                        terminal.event.momentum_kg_m_s,
                        terminal.event.time_s,
                        status,
                    ),
                    None => (
                        next.position_m,
                        next.momentum_kg_m_per_s,
                        interval.end_time_s,
                        NativeTransportParticleStatusV2::Active,
                    ),
                };
                program.validate_position(after_position)?;
                set_particle(&mut staged.particles, index, after_position, after_momentum);
                staged.times_s[index] = after_time;
                staged.statuses[index] = status;
                staged.work_j[index] += cutoff * next.electric_work_j;
                if !staged.work_j[index].is_finite() {
                    return Err(numerical("electric-work accumulation is non-finite"));
                }
                if status == NativeTransportParticleStatusV2::Active
                    && (interval.reaches_stop || step + 1 == self.config.steps)
                {
                    staged.statuses[index] = NativeTransportParticleStatusV2::TimeLimit;
                    let reason = if interval.reaches_stop {
                        AbsoluteTimeLimitReasonV1::AbsoluteStop
                    } else {
                        AbsoluteTimeLimitReasonV1::MaximumRelativeSteps
                    };
                    push(
                        &mut new_events,
                        event(
                            index,
                            after_time,
                            after_position,
                            after_momentum,
                            NativeTransportEventKindV2::TimeLimit,
                            NativeTransportEventLocalizationV2::FixedTimeLimit {
                                completed_steps: step + 1,
                            },
                            Some(reason),
                        ),
                    )?;
                }
                if (step + 1) % self.trajectory_stride == 0
                    || staged.statuses[index] != NativeTransportParticleStatusV2::Active
                {
                    push(
                        retained,
                        AbsoluteTrajectorySampleV1 {
                            completed_steps: step + 1,
                            time_s: after_time,
                            position_m: after_position,
                            momentum_kg_m_s: after_momentum,
                        },
                    )?;
                }
                particle_steps = particle_steps
                    .checked_add(1)
                    .ok_or_else(|| numerical("particle-step accounting overflow"))?;
            }
            rounds += 1;
            if active_count(&staged) == 0 {
                break;
            }
        }
        let next_particle_steps = self
            .particle_steps
            .checked_add(particle_steps)
            .ok_or_else(|| numerical("total particle-step accounting overflow"))?;
        let added = new_events.len();
        let mut merged_events = copy_slice(&self.events)?;
        reserve(&mut merged_events, added)?;
        merged_events.extend(new_events);
        sort_events(
            &mut merged_events,
            &self.observation_planes,
            &self.apertures,
            &self.tracking_domains,
        )?;
        // Reserve every history before publishing any new sample/state. An
        // allocation failure may change capacity only, never observable data.
        for (history, added) in self.trajectories.iter_mut().zip(&new_samples) {
            reserve(history, added.len())?;
        }
        let active_particle_count = active_count(&staged);
        let completed = active_particle_count == 0;
        self.data = Some(staged);
        self.events = merged_events;
        for (history, added) in self.trajectories.iter_mut().zip(new_samples) {
            history.extend(added);
        }
        self.advanced_steps += rounds;
        self.particle_steps = next_particle_steps;
        self.phase = if completed {
            NativeTransportSessionV2State::Completed
        } else {
            NativeTransportSessionV2State::Active
        };
        Ok(TimeDependentTransportAdvanceV1 {
            advanced_steps: rounds,
            particle_steps,
            events_added: added,
            active_particle_count,
            completed,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn chord_events(
        &self,
        index: usize,
        step: u64,
        interval: EmissionIntervalV1,
        before_position: [f64; 3],
        before_momentum: [f64; 3],
        after_position: [f64; 3],
        after_momentum: [f64; 3],
    ) -> Result<Vec<ChordEvent>, SimulationError> {
        let mut candidates = Vec::new();
        for (plane_index, plane) in self.observation_planes.iter().enumerate() {
            if let Some(fraction) = crossing_fraction(
                &plane.name,
                plane.origin_m,
                plane.normal,
                before_position,
                after_position,
            )? {
                let p = interpolate(before_position, after_position, fraction)?;
                if observation_contains(plane, p)? {
                    let m = interpolate(before_momentum, after_momentum, fraction)?;
                    push(
                        &mut candidates,
                        (
                            fraction,
                            chord_event(
                                index,
                                step,
                                interval,
                                fraction,
                                p,
                                m,
                                NativeTransportEventKindV2::ObservationPlane {
                                    plane_index,
                                    direction: direction(m, plane.normal)?,
                                },
                            )?,
                            None,
                        ),
                    )?;
                }
            }
        }
        for (aperture_index, aperture) in self.apertures.iter().enumerate() {
            if let Some(fraction) = crossing_fraction(
                &aperture.name,
                aperture.origin_m,
                aperture.normal,
                before_position,
                after_position,
            )? {
                let p = interpolate(before_position, after_position, fraction)?;
                let m = interpolate(before_momentum, after_momentum, fraction)?;
                let outcome = if aperture.opening_contains(p)? {
                    NativeTransportApertureOutcomeV2::Transmitted
                } else {
                    NativeTransportApertureOutcomeV2::Blocked
                };
                let status = (outcome == NativeTransportApertureOutcomeV2::Blocked)
                    .then_some(NativeTransportParticleStatusV2::ApertureAbsorbed);
                push(
                    &mut candidates,
                    (
                        fraction,
                        chord_event(
                            index,
                            step,
                            interval,
                            fraction,
                            p,
                            m,
                            NativeTransportEventKindV2::Aperture {
                                aperture_index,
                                direction: direction(m, aperture.normal)?,
                                outcome,
                                policy: aperture.policy,
                            },
                        )?,
                        status,
                    ),
                )?;
            }
        }
        for (domain_index, domain) in self.tracking_domains.iter().enumerate() {
            if !domain.contains_closed(after_position)? {
                let fraction = domain.shape.first_exit_fraction(
                    &domain.name,
                    before_position,
                    after_position,
                )?;
                let p = interpolate(before_position, after_position, fraction)?;
                let m = interpolate(before_momentum, after_momentum, fraction)?;
                push(
                    &mut candidates,
                    (
                        fraction,
                        chord_event(
                            index,
                            step,
                            interval,
                            fraction,
                            p,
                            m,
                            NativeTransportEventKindV2::DomainExit {
                                domain_index,
                                policy: domain.policy,
                            },
                        )?,
                        Some(NativeTransportParticleStatusV2::DomainExited),
                    ),
                )?;
            }
        }
        Ok(candidates)
    }
}

type ChordEvent = (
    f64,
    AbsoluteTransportEventV1,
    Option<NativeTransportParticleStatusV2>,
);

fn crossing_fraction(
    name: &str,
    origin: [f64; 3],
    normal: [f64; 3],
    before: [f64; 3],
    after: [f64; 3],
) -> Result<Option<f64>, SimulationError> {
    let a = signed_distance("plane", name, origin, normal, before)?;
    let b = signed_distance("plane", name, origin, normal, after)?;
    if strict_later_bracket(a, b) {
        Ok(Some(chord_fraction(a, b)?))
    } else {
        Ok(None)
    }
}

#[allow(clippy::too_many_arguments)]
fn event(
    index: usize,
    time_s: f64,
    position_m: [f64; 3],
    momentum_kg_m_s: [f64; 3],
    kind: NativeTransportEventKindV2,
    localization: NativeTransportEventLocalizationV2,
    time_limit_reason: Option<AbsoluteTimeLimitReasonV1>,
) -> AbsoluteTransportEventV1 {
    AbsoluteTransportEventV1 {
        event: NativeTransportEventV2 {
            sequence: 0,
            particle_index: index,
            kind,
            localization,
            time_s,
            position_m,
            momentum_kg_m_s,
        },
        time_limit_reason,
    }
}

#[allow(clippy::too_many_arguments)]
fn chord_event(
    index: usize,
    step: u64,
    interval: EmissionIntervalV1,
    fraction: f64,
    position: [f64; 3],
    momentum: [f64; 3],
    kind: NativeTransportEventKindV2,
) -> Result<AbsoluteTransportEventV1, SimulationError> {
    let time = if fraction == 0.0 {
        interval.start_time_s
    } else if fraction == 1.0 {
        interval.end_time_s
    } else {
        interval.start_time_s + fraction * interval.dt_s
    };
    if !time.is_finite() || time < interval.start_time_s || time > interval.end_time_s {
        return Err(numerical("absolute chord-event time is invalid"));
    }
    Ok(event(
        index,
        time,
        position,
        momentum,
        kind,
        NativeTransportEventLocalizationV2::AcceptedStepChord {
            step_index: step,
            fraction,
        },
        None,
    ))
}

pub(crate) fn sort_events(
    events: &mut [AbsoluteTransportEventV1],
    planes: &[NativeTransportObservationPlane],
    apertures: &[NativeTransportApertureV2],
    domains: &[NativeTransportTrackingDomainV2],
) -> Result<(), SimulationError> {
    events.sort_by(|a, b| event_order(&a.event, &b.event, planes, apertures, domains));
    for (sequence, value) in events.iter_mut().enumerate() {
        value.event.sequence = u64::try_from(sequence)
            .map_err(|_| numerical("event presentation sequence is not addressable"))?;
    }
    Ok(())
}

fn interpolate(
    before: [f64; 3],
    after: [f64; 3],
    fraction: f64,
) -> Result<[f64; 3], SimulationError> {
    if fraction == 0.0 {
        return Ok(before);
    }
    if fraction == 1.0 {
        return Ok(after);
    }
    let result = std::array::from_fn(|axis| before[axis] + fraction * (after[axis] - before[axis]));
    if result.iter().any(|value| !value.is_finite()) {
        return Err(numerical("chord interpolation is non-finite"));
    }
    Ok(result)
}
fn position(p: &ParticleBatch, i: usize) -> [f64; 3] {
    [p.x[i], p.y[i], p.z[i]]
}
fn momentum(p: &ParticleBatch, i: usize) -> [f64; 3] {
    [p.px[i], p.py[i], p.pz[i]]
}
fn set_particle(p: &mut ParticleBatch, i: usize, x: [f64; 3], m: [f64; 3]) {
    p.x[i] = x[0];
    p.y[i] = x[1];
    p.z[i] = x[2];
    p.px[i] = m[0];
    p.py[i] = m[1];
    p.pz[i] = m[2];
}
fn active_count(data: &ParticleState) -> usize {
    data.statuses
        .iter()
        .filter(|status| **status == NativeTransportParticleStatusV2::Active)
        .count()
}
fn copy_state(data: &ParticleState) -> Result<ParticleState, SimulationError> {
    let p = &data.particles;
    Ok(ParticleState {
        particles: ParticleBatch {
            x: copy_slice(&p.x)?,
            y: copy_slice(&p.y)?,
            z: copy_slice(&p.z)?,
            px: copy_slice(&p.px)?,
            py: copy_slice(&p.py)?,
            pz: copy_slice(&p.pz)?,
        },
        times_s: copy_slice(&data.times_s)?,
        statuses: copy_slice(&data.statuses)?,
        work_j: copy_slice(&data.work_j)?,
    })
}
fn reserve<T>(values: &mut Vec<T>, count: usize) -> Result<(), SimulationError> {
    values.try_reserve(count).map_err(|error| {
        SimulationError::BackendFailure(format!(
            "time-dependent transport allocation failed: {error}"
        ))
    })
}
fn push<T>(values: &mut Vec<T>, value: T) -> Result<(), SimulationError> {
    reserve(values, 1)?;
    values.push(value);
    Ok(())
}
fn copy_slice<T: Clone>(source: &[T]) -> Result<Vec<T>, SimulationError> {
    let mut result = Vec::new();
    reserve(&mut result, source.len())?;
    result.extend_from_slice(source);
    Ok(result)
}
fn filled<T: Clone>(count: usize, value: T) -> Result<Vec<T>, SimulationError> {
    let mut result = Vec::new();
    reserve(&mut result, count)?;
    result.resize(count, value);
    Ok(result)
}
fn empty_rows<T>(count: usize) -> Result<Vec<Vec<T>>, SimulationError> {
    let mut result = Vec::new();
    reserve(&mut result, count)?;
    result.resize_with(count, Vec::new);
    Ok(result)
}
fn invalid(message: &str) -> SimulationError {
    SimulationError::InvalidInput(format!("time-dependent transport: {message}"))
}
fn numerical(message: &str) -> SimulationError {
    SimulationError::NumericalFailure(format!("time-dependent transport: {message}"))
}
