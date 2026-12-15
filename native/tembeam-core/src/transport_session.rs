//! Bounded CPU foundation for a resident native transport session.
//!
//! This internal contract deliberately has a smaller surface than the Python
//! runtime: it binds one immutable static-field ABI-v2 program, one SoA particle
//! batch, a fixed time step, and one terminal time limit.  It owns the mutable
//! particle state across calls. CPU and CUDA sessions may additionally bind
//! finite passive observation planes. Apertures and adaptive stepping are not claimed
//! by this bounded slice.

use crate::core::{
    F32ParticleBatch, Integrator, ParticleBatch, Precision, SimulationConfig, SimulationError,
};
use crate::program_v2::{run_static_field_program_v2_cpu_with_precision, StaticFieldProgramV2};
use std::cmp::Ordering;

#[cfg(feature = "cuda")]
use crate::cuda::{
    PreparedCudaStaticFieldProgramV2, ResidentCudaEventV1Info, ResidentCudaPlaneEventV1,
    ResidentCudaPlaneV1, ResidentCudaStaticProgramV2Info,
};

/// Internal contract marker.  This is intentionally separate from prepared
/// ABI-v2 contract v1, whose particle-call semantics remain stateless.
pub const NATIVE_TRANSPORT_SESSION_VERSION: &str = "native_transport_session.v1";

/// Explicit execution backend.  There is no `Auto` variant: a resident session
/// never changes placement or precision after construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeTransportSessionBackend {
    Cpu,
    Cuda { device_index: usize },
}

/// Immutable construction input for a fixed-step, time-limit-only session.
#[derive(Debug, Clone)]
pub struct NativeTransportSessionDescriptor {
    pub program: StaticFieldProgramV2,
    pub backend: NativeTransportSessionBackend,
    pub precision: Precision,
    pub integrator: Integrator,
    pub particles: ParticleBatch,
    /// `steps` is the sole terminal time limit for this bounded contract.
    pub config: SimulationConfig,
}

/// One named finite passive observation plane in a right-handed orthonormal
/// frame. The closed rectangle spans `u_axis * [-half_extent_m[0], +...]` and
/// `v_axis * [-half_extent_m[1], +...]` about `origin_m`.
#[derive(Debug, Clone, PartialEq)]
pub struct NativeTransportObservationPlane {
    pub name: String,
    pub origin_m: [f64; 3],
    pub normal: [f64; 3],
    pub u_axis: [f64; 3],
    pub v_axis: [f64; 3],
    pub half_extent_m: [f64; 2],
}

impl NativeTransportObservationPlane {
    const FRAME_TOLERANCE: f64 = 1.0e-12;

    pub fn validate(&self) -> Result<(), SimulationError> {
        if self.name.trim().is_empty() {
            return Err(SimulationError::InvalidInput(
                "native transport observation-plane name must be non-empty".to_owned(),
            ));
        }
        for (label, vector) in [
            ("origin_m", self.origin_m),
            ("normal", self.normal),
            ("u_axis", self.u_axis),
            ("v_axis", self.v_axis),
        ] {
            if vector.iter().any(|value| !value.is_finite()) {
                return Err(SimulationError::InvalidInput(format!(
                    "native transport observation plane `{}` {label} must be finite",
                    self.name
                )));
            }
        }
        if self
            .half_extent_m
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
        {
            return Err(SimulationError::InvalidInput(format!(
                "native transport observation plane `{}` half extents must be finite and positive",
                self.name
            )));
        }
        for (label, axis) in [
            ("normal", self.normal),
            ("u_axis", self.u_axis),
            ("v_axis", self.v_axis),
        ] {
            let norm = dot(axis, axis).sqrt();
            if !norm.is_finite() || (norm - 1.0).abs() > Self::FRAME_TOLERANCE {
                return Err(SimulationError::InvalidInput(format!(
                    "native transport observation plane `{}` {label} must have unit norm within {:.1e}",
                    self.name,
                    Self::FRAME_TOLERANCE
                )));
            }
        }
        for (left_name, left, right_name, right) in [
            ("normal", self.normal, "u_axis", self.u_axis),
            ("normal", self.normal, "v_axis", self.v_axis),
            ("u_axis", self.u_axis, "v_axis", self.v_axis),
        ] {
            if dot(left, right).abs() > Self::FRAME_TOLERANCE {
                return Err(SimulationError::InvalidInput(format!(
                    "native transport observation plane `{}` {left_name} and {right_name} must be orthogonal within {:.1e}",
                    self.name,
                    Self::FRAME_TOLERANCE
                )));
            }
        }
        let handedness = dot(cross(self.u_axis, self.v_axis), self.normal);
        if !handedness.is_finite() || (handedness - 1.0).abs() > Self::FRAME_TOLERANCE {
            return Err(SimulationError::InvalidInput(format!(
                "native transport observation plane `{}` frame must be right-handed with u_axis cross v_axis equal to normal",
                self.name
            )));
        }
        Ok(())
    }
}

/// Explicit lifecycle of the owned state.  There is no global handle registry
/// in this crate yet, so Rust ownership is the handle/lifetime authority.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeTransportSessionState {
    Ready,
    Active,
    Completed,
    Failed,
    Closed,
}

/// Extensible event kind. Variant order intentionally matches the public
/// same-time event priority: passive observations precede terminal limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum NativeTransportEventKind {
    ObservationPlane { plane_index: usize },
    TimeLimit,
}

/// Compact terminal event record using SI state at the event time.
#[derive(Debug, Clone, PartialEq)]
pub struct NativeTransportEvent {
    pub sequence: u64,
    pub particle_index: usize,
    pub kind: NativeTransportEventKind,
    pub time_s: f64,
    pub position_m: [f64; 3],
    pub momentum_kg_m_s: [f64; 3],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeTransportAdvance {
    pub advanced_steps: u64,
    pub completed: bool,
}

/// Transfer and residency counters suitable for tests and provenance.  CPU
/// sessions own host state and therefore report no device transfers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeTransportSessionInfo {
    pub backend: NativeTransportSessionBackend,
    pub precision: Precision,
    pub particle_count: usize,
    pub resident_state_bytes: usize,
    pub state_upload_count: u64,
    pub state_download_count: u64,
    pub advance_call_count: u64,
    pub advanced_steps: u64,
    /// Device bytes owned only by the additive observation-event workspace.
    pub resident_event_bytes: usize,
    pub event_descriptor_upload_count: u64,
    pub event_download_count: u64,
    pub event_overflow_count: u64,
}

#[derive(Debug)]
enum NativeTransportBackendState {
    Cpu(ParticleBatch),
    #[cfg(feature = "cuda")]
    Cuda {
        prepared: PreparedCudaStaticFieldProgramV2,
        terminal_particles: Option<ParticleBatch>,
    },
}

/// CPU-owned state for one fixed-step static-field transport cohort.
#[derive(Debug)]
pub struct NativeTransportSession {
    program: StaticFieldProgramV2,
    backend: NativeTransportSessionBackend,
    precision: Precision,
    integrator: Integrator,
    terminal_config: SimulationConfig,
    particle_count: usize,
    backend_state: NativeTransportBackendState,
    advanced_steps: u64,
    advance_call_count: u64,
    state: NativeTransportSessionState,
    events: Vec<NativeTransportEvent>,
    observation_planes: Vec<NativeTransportObservationPlane>,
    event_capacity: usize,
    /// Number of cumulative device records already appended to `events`.
    /// Initial ownership and terminal records are host-owned and excluded.
    #[cfg(feature = "cuda")]
    cuda_downloaded_plane_event_count: usize,
}

#[derive(Debug)]
struct PendingPlaneEvent {
    alpha: f64,
    plane_index: usize,
    event: NativeTransportEvent,
}

fn event_kind_order_key(kind: NativeTransportEventKind) -> u8 {
    match kind {
        NativeTransportEventKind::ObservationPlane { .. } => 0,
        NativeTransportEventKind::TimeLimit => 1,
    }
}

fn event_plane_order_key(kind: NativeTransportEventKind) -> usize {
    match kind {
        NativeTransportEventKind::ObservationPlane { plane_index } => plane_index,
        NativeTransportEventKind::TimeLimit => 0,
    }
}

/// Canonical deterministic host ordering used for every event cohort. CUDA
/// event downloads must use the same key before appending a cohort.
pub(crate) fn native_transport_event_order(
    left: &NativeTransportEvent,
    right: &NativeTransportEvent,
) -> Ordering {
    left.time_s
        .total_cmp(&right.time_s)
        .then_with(|| event_kind_order_key(left.kind).cmp(&event_kind_order_key(right.kind)))
        .then_with(|| left.particle_index.cmp(&right.particle_index))
        .then_with(|| event_plane_order_key(left.kind).cmp(&event_plane_order_key(right.kind)))
}

fn sort_and_resequence_events(
    events: &mut [NativeTransportEvent],
    sequence_base: usize,
) -> Result<(), SimulationError> {
    events.sort_by(native_transport_event_order);
    for (offset, event) in events.iter_mut().enumerate() {
        let sequence = sequence_base.checked_add(offset).ok_or_else(|| {
            SimulationError::BackendFailure(
                "native transport event sequence accounting overflowed".to_owned(),
            )
        })?;
        event.sequence = u64::try_from(sequence).map_err(|_| {
            SimulationError::BackendFailure(
                "native transport event sequence exceeded the u64 range".to_owned(),
            )
        })?;
    }
    Ok(())
}

fn event_state_particles(
    particles: &ParticleBatch,
    precision: Precision,
) -> Result<ParticleBatch, SimulationError> {
    if precision == Precision::Float32 {
        Ok(F32ParticleBatch::from_f64(particles)?.into_f64())
    } else {
        Ok(particles.clone())
    }
}

fn dot(left: [f64; 3], right: [f64; 3]) -> f64 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}

fn cross(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

fn subtract(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [left[0] - right[0], left[1] - right[1], left[2] - right[2]]
}

fn interpolate(before: [f64; 3], after: [f64; 3], alpha: f64) -> [f64; 3] {
    [
        before[0] + alpha * (after[0] - before[0]),
        before[1] + alpha * (after[1] - before[1]),
        before[2] + alpha * (after[2] - before[2]),
    ]
}

fn particle_position(particles: &ParticleBatch, index: usize) -> [f64; 3] {
    [particles.x[index], particles.y[index], particles.z[index]]
}

fn particle_momentum(particles: &ParticleBatch, index: usize) -> [f64; 3] {
    [
        particles.px[index],
        particles.py[index],
        particles.pz[index],
    ]
}

fn plane_distance(
    plane: &NativeTransportObservationPlane,
    position_m: [f64; 3],
) -> Result<f64, SimulationError> {
    let distance = dot(subtract(position_m, plane.origin_m), plane.normal);
    if !distance.is_finite() {
        return Err(SimulationError::NumericalFailure(format!(
            "native transport observation plane `{}` produced a non-finite signed distance",
            plane.name
        )));
    }
    Ok(distance)
}

fn plane_contains(
    plane: &NativeTransportObservationPlane,
    position_m: [f64; 3],
) -> Result<bool, SimulationError> {
    let offset = subtract(position_m, plane.origin_m);
    let u = dot(offset, plane.u_axis);
    let v = dot(offset, plane.v_axis);
    if !u.is_finite() || !v.is_finite() {
        return Err(SimulationError::NumericalFailure(format!(
            "native transport observation plane `{}` produced non-finite in-plane coordinates",
            plane.name
        )));
    }
    Ok(u.abs() <= plane.half_extent_m[0] && v.abs() <= plane.half_extent_m[1])
}

fn push_event(
    events: &mut Vec<NativeTransportEvent>,
    sequence_base: usize,
    event_capacity: usize,
    mut event: NativeTransportEvent,
) -> Result<(), SimulationError> {
    let sequence_index = sequence_base.checked_add(events.len()).ok_or_else(|| {
        SimulationError::BackendFailure(
            "native transport event sequence accounting overflowed".to_owned(),
        )
    })?;
    if sequence_index >= event_capacity {
        return Err(SimulationError::BackendFailure(format!(
            "native transport event capacity {event_capacity} was exceeded"
        )));
    }
    event.sequence = u64::try_from(sequence_index).map_err(|_| {
        SimulationError::BackendFailure(
            "native transport event sequence exceeded the u64 range".to_owned(),
        )
    })?;
    events.try_reserve(1).map_err(|error| {
        SimulationError::BackendFailure(format!(
            "native transport event allocation failed: {error}"
        ))
    })?;
    events.push(event);
    Ok(())
}

impl NativeTransportSession {
    pub fn new(descriptor: NativeTransportSessionDescriptor) -> Result<Self, SimulationError> {
        Self::new_internal(descriptor, Vec::new(), usize::MAX)
    }

    pub fn new_with_observation_planes(
        descriptor: NativeTransportSessionDescriptor,
        observation_planes: Vec<NativeTransportObservationPlane>,
        event_capacity: usize,
    ) -> Result<Self, SimulationError> {
        if observation_planes.is_empty() {
            if event_capacity != 0 {
                return Err(SimulationError::InvalidInput(
                    "native transport event capacity must be zero when observation planes are empty"
                        .to_owned(),
                ));
            }
            return Self::new(descriptor);
        }
        if event_capacity == 0 {
            return Err(SimulationError::InvalidInput(
                "native transport observation planes require a positive event capacity".to_owned(),
            ));
        }
        Self::new_internal(descriptor, observation_planes, event_capacity)
    }

    fn new_internal(
        descriptor: NativeTransportSessionDescriptor,
        observation_planes: Vec<NativeTransportObservationPlane>,
        event_capacity: usize,
    ) -> Result<Self, SimulationError> {
        descriptor.program.validate()?;
        descriptor.particles.validate()?;
        descriptor.config.validate()?;
        for plane in &observation_planes {
            plane.validate()?;
        }
        for (index, plane) in observation_planes.iter().enumerate() {
            if observation_planes[..index]
                .iter()
                .any(|previous| previous.name == plane.name)
            {
                return Err(SimulationError::InvalidInput(format!(
                    "native transport observation-plane name `{}` is duplicated",
                    plane.name
                )));
            }
        }
        let particle_count = descriptor.particles.len();
        let mut events = Vec::new();
        if !observation_planes.is_empty() {
            let event_particles =
                event_state_particles(&descriptor.particles, descriptor.precision)?;
            for particle_index in 0..particle_count {
                let position_m = particle_position(&event_particles, particle_index);
                let momentum_kg_m_s = particle_momentum(&event_particles, particle_index);
                for (plane_index, plane) in observation_planes.iter().enumerate() {
                    let distance = plane_distance(plane, position_m)?;
                    if distance == 0.0 && plane_contains(plane, position_m)? {
                        push_event(
                            &mut events,
                            0,
                            event_capacity,
                            NativeTransportEvent {
                                sequence: 0,
                                particle_index,
                                kind: NativeTransportEventKind::ObservationPlane { plane_index },
                                time_s: 0.0,
                                position_m,
                                momentum_kg_m_s,
                            },
                        )?;
                    }
                }
            }
            sort_and_resequence_events(&mut events, 0)?;
        }
        let backend_state = match descriptor.backend {
            NativeTransportSessionBackend::Cpu => {
                NativeTransportBackendState::Cpu(descriptor.particles)
            }
            NativeTransportSessionBackend::Cuda { device_index } => {
                #[cfg(feature = "cuda")]
                {
                    let mut prepared = PreparedCudaStaticFieldProgramV2::new(
                        descriptor.program.clone(),
                        descriptor.precision,
                        descriptor.integrator,
                        device_index,
                    )?;
                    prepared.load_resident_state(&descriptor.particles)?;
                    if !observation_planes.is_empty() {
                        // The public capacity covers initial, crossing, and
                        // terminal records. CUDA requires a nonzero append
                        // allocation even when initial ownership has already
                        // consumed that total capacity; host commit checks
                        // still reject every record beyond the public bound.
                        let crossing_capacity = event_capacity
                            .checked_sub(events.len())
                            .ok_or_else(|| {
                                SimulationError::InvalidInput(
                                    "native transport initial observation events exceed event capacity"
                                        .to_owned(),
                                )
                            })?
                            .max(1);
                        let cuda_planes = observation_planes
                            .iter()
                            .map(|plane| ResidentCudaPlaneV1 {
                                origin_m: plane.origin_m,
                                tangent_u: plane.u_axis,
                                tangent_v: plane.v_axis,
                                normal: plane.normal,
                                half_extent_m: plane.half_extent_m,
                            })
                            .collect::<Vec<_>>();
                        prepared
                            .configure_resident_plane_events(&cuda_planes, crossing_capacity)?;
                    }
                    NativeTransportBackendState::Cuda {
                        prepared,
                        terminal_particles: None,
                    }
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = device_index;
                    return Err(SimulationError::BackendUnavailable(
                        "CUDA support was not compiled; rebuild with Cargo feature `cuda`"
                            .to_owned(),
                    ));
                }
            }
        };
        Ok(Self {
            program: descriptor.program,
            backend: descriptor.backend,
            precision: descriptor.precision,
            integrator: descriptor.integrator,
            terminal_config: descriptor.config,
            particle_count,
            backend_state,
            advanced_steps: 0,
            advance_call_count: 0,
            state: NativeTransportSessionState::Ready,
            events,
            observation_planes,
            event_capacity,
            #[cfg(feature = "cuda")]
            cuda_downloaded_plane_event_count: 0,
        })
    }

    pub fn version(&self) -> &'static str {
        NATIVE_TRANSPORT_SESSION_VERSION
    }

    pub fn state(&self) -> NativeTransportSessionState {
        self.state
    }

    pub fn advanced_steps(&self) -> u64 {
        self.advanced_steps
    }

    /// Return host state without causing an intermediate CUDA transfer.
    ///
    /// CPU state is always available. CUDA state is available only after the
    /// terminal extraction performed when the session reaches `Completed`.
    pub fn particles(&self) -> Result<ParticleBatch, SimulationError> {
        match &self.backend_state {
            NativeTransportBackendState::Cpu(particles) => Ok(particles.clone()),
            #[cfg(feature = "cuda")]
            NativeTransportBackendState::Cuda {
                terminal_particles: Some(particles),
                ..
            } => Ok(particles.clone()),
            #[cfg(feature = "cuda")]
            NativeTransportBackendState::Cuda {
                terminal_particles: None,
                ..
            } => Err(SimulationError::BackendFailure(
                "CUDA particle state remains device-resident until terminal completion".to_owned(),
            )),
        }
    }

    pub fn events(&self) -> &[NativeTransportEvent] {
        &self.events
    }

    pub fn info(&self) -> Result<NativeTransportSessionInfo, SimulationError> {
        match &self.backend_state {
            NativeTransportBackendState::Cpu(_) => Ok(NativeTransportSessionInfo {
                backend: self.backend,
                precision: self.precision,
                particle_count: self.particle_count,
                resident_state_bytes: self
                    .particle_count
                    .checked_mul(6 * std::mem::size_of::<f64>())
                    .ok_or_else(|| {
                        SimulationError::BackendFailure(
                            "CPU resident-state byte count overflowed".to_owned(),
                        )
                    })?,
                state_upload_count: 0,
                state_download_count: 0,
                advance_call_count: self.advance_call_count,
                advanced_steps: self.advanced_steps,
                resident_event_bytes: 0,
                event_descriptor_upload_count: 0,
                event_download_count: 0,
                event_overflow_count: 0,
            }),
            #[cfg(feature = "cuda")]
            NativeTransportBackendState::Cuda { prepared, .. } => {
                let cuda: ResidentCudaStaticProgramV2Info = prepared.resident_info()?;
                let event: ResidentCudaEventV1Info = prepared.resident_event_info()?;
                Ok(NativeTransportSessionInfo {
                    backend: self.backend,
                    precision: self.precision,
                    particle_count: cuda.particle_count,
                    resident_state_bytes: cuda.resident_state_bytes,
                    state_upload_count: cuda.state_upload_count,
                    state_download_count: cuda.state_download_count,
                    advance_call_count: cuda.advance_call_count,
                    advanced_steps: cuda.completed_steps,
                    resident_event_bytes: event.resident_event_bytes,
                    event_descriptor_upload_count: event.descriptor_upload_count,
                    event_download_count: event.event_download_count,
                    event_overflow_count: event.overflow_count,
                })
            }
        }
    }

    /// Advance exactly `steps` fixed steps, without an implicit remainder.
    ///
    /// Crossing the terminal time limit is rejected instead of silently
    /// truncating the request.  This keeps batch ownership and event timing
    /// explicit for future CUDA and event-cohort implementations.
    pub fn advance(&mut self, steps: u64) -> Result<NativeTransportAdvance, SimulationError> {
        match self.state {
            NativeTransportSessionState::Closed => {
                return Err(SimulationError::BackendFailure(
                    "native transport session is closed".to_owned(),
                ))
            }
            NativeTransportSessionState::Completed => {
                return Err(SimulationError::InvalidInput(
                    "native transport session already reached its terminal time limit".to_owned(),
                ))
            }
            NativeTransportSessionState::Failed => {
                return Err(SimulationError::BackendFailure(
                    "native transport session is failed and cannot be advanced".to_owned(),
                ))
            }
            NativeTransportSessionState::Ready | NativeTransportSessionState::Active => {}
        }
        if steps == 0 {
            return Err(SimulationError::InvalidInput(
                "native transport session advance steps must be greater than zero".to_owned(),
            ));
        }
        let remaining = self
            .terminal_config
            .steps
            .checked_sub(self.advanced_steps)
            .ok_or_else(|| {
                SimulationError::BackendFailure(
                    "native transport session step accounting underflowed".to_owned(),
                )
            })?;
        if steps > remaining {
            return Err(SimulationError::InvalidInput(format!(
                "native transport session advance of {steps} steps exceeds {remaining} steps remaining"
            )));
        }
        let config = SimulationConfig {
            steps,
            ..self.terminal_config
        };
        self.advance_call_count = self.advance_call_count.checked_add(1).ok_or_else(|| {
            SimulationError::BackendFailure(
                "native transport session advance-call counter overflowed".to_owned(),
            )
        })?;
        let next_advanced_steps = self.advanced_steps.checked_add(steps).ok_or_else(|| {
            SimulationError::BackendFailure(
                "native transport session step accounting overflowed".to_owned(),
            )
        })?;
        if !self.observation_planes.is_empty() {
            match &self.backend_state {
                NativeTransportBackendState::Cpu(particles) => {
                    let transaction = self.advance_cpu_with_observation_planes(
                        particles.clone(),
                        steps,
                        next_advanced_steps == self.terminal_config.steps,
                    );
                    let (particles, pending_events) = match transaction {
                        Ok(result) => result,
                        Err(error) => {
                            self.state = NativeTransportSessionState::Failed;
                            return Err(error);
                        }
                    };
                    if let Err(error) = self.events.try_reserve(pending_events.len()) {
                        self.state = NativeTransportSessionState::Failed;
                        return Err(SimulationError::BackendFailure(format!(
                            "native transport event allocation failed: {error}"
                        )));
                    }
                    match &mut self.backend_state {
                        NativeTransportBackendState::Cpu(resident_particles) => {
                            *resident_particles = particles;
                        }
                        #[cfg(feature = "cuda")]
                        NativeTransportBackendState::Cuda { .. } => unreachable!(),
                    }
                    self.events.extend(pending_events);
                    self.advanced_steps = next_advanced_steps;
                }
                #[cfg(feature = "cuda")]
                NativeTransportBackendState::Cuda { .. } => {
                    let advance_result = match &mut self.backend_state {
                        NativeTransportBackendState::Cuda { prepared, .. } => {
                            prepared.advance_resident(config, steps)
                        }
                        NativeTransportBackendState::Cpu(_) => unreachable!(),
                    };
                    if let Err(error) = advance_result {
                        self.state = NativeTransportSessionState::Failed;
                        return Err(error);
                    }
                    let (downloaded_count, pending_events) =
                        match self.download_new_cuda_plane_events() {
                            Ok(result) => result,
                            Err(error) => {
                                self.state = NativeTransportSessionState::Failed;
                                return Err(error);
                            }
                        };
                    if let Err(error) = self.events.try_reserve(pending_events.len()) {
                        self.state = NativeTransportSessionState::Failed;
                        return Err(SimulationError::BackendFailure(format!(
                            "native transport event allocation failed: {error}"
                        )));
                    }
                    self.events.extend(pending_events);
                    self.cuda_downloaded_plane_event_count = downloaded_count;
                    self.advanced_steps = next_advanced_steps;
                    if next_advanced_steps == self.terminal_config.steps {
                        if let Err(error) = self.record_terminal_events() {
                            self.state = NativeTransportSessionState::Failed;
                            return Err(error);
                        }
                    }
                }
            }
            self.state = if next_advanced_steps == self.terminal_config.steps {
                NativeTransportSessionState::Completed
            } else {
                NativeTransportSessionState::Active
            };
            return Ok(NativeTransportAdvance {
                advanced_steps: steps,
                completed: self.state == NativeTransportSessionState::Completed,
            });
        }
        let advance_result = match &mut self.backend_state {
            NativeTransportBackendState::Cpu(particles) => {
                // Commit host-resident state only after the whole bounded call
                // succeeds. This mirrors the terminal semantics of the CUDA
                // resident owner while keeping the CPU implementation simple.
                run_static_field_program_v2_cpu_with_precision(
                    particles.clone(),
                    self.program.clone(),
                    config,
                    0.0,
                    self.integrator,
                    self.precision,
                )
                .map(|outcome| *particles = outcome.particles)
            }
            #[cfg(feature = "cuda")]
            NativeTransportBackendState::Cuda { prepared, .. } => {
                prepared.advance_resident(config, steps)
            }
        };
        if let Err(error) = advance_result {
            self.state = NativeTransportSessionState::Failed;
            return Err(error);
        }
        self.advanced_steps = next_advanced_steps;
        if self.advanced_steps == self.terminal_config.steps {
            if let Err(error) = self.record_terminal_events() {
                self.state = NativeTransportSessionState::Failed;
                return Err(error);
            }
            self.state = NativeTransportSessionState::Completed;
        } else {
            self.state = NativeTransportSessionState::Active;
        }
        Ok(NativeTransportAdvance {
            advanced_steps: steps,
            completed: self.state == NativeTransportSessionState::Completed,
        })
    }

    #[cfg(feature = "cuda")]
    fn download_new_cuda_plane_events(
        &mut self,
    ) -> Result<(usize, Vec<NativeTransportEvent>), SimulationError> {
        let downloaded: Vec<ResidentCudaPlaneEventV1> = match &mut self.backend_state {
            NativeTransportBackendState::Cuda { prepared, .. } => {
                prepared.download_resident_plane_events()?
            }
            NativeTransportBackendState::Cpu(_) => {
                return Err(SimulationError::BackendFailure(
                    "CPU transport session attempted a CUDA event download".to_owned(),
                ))
            }
        };
        if downloaded.len() < self.cuda_downloaded_plane_event_count {
            return Err(SimulationError::BackendFailure(format!(
                "resident CUDA plane-event history shrank from {} to {} records",
                self.cuda_downloaded_plane_event_count,
                downloaded.len()
            )));
        }
        let sequence_base = self.events.len();
        let mut pending = Vec::new();
        for raw in &downloaded[self.cuda_downloaded_plane_event_count..] {
            let particle_index = usize::try_from(raw.particle_index).map_err(|_| {
                SimulationError::BackendFailure(
                    "resident CUDA plane-event particle index exceeds host range".to_owned(),
                )
            })?;
            let plane_index = usize::try_from(raw.plane_index).map_err(|_| {
                SimulationError::BackendFailure(
                    "resident CUDA plane-event plane index exceeds host range".to_owned(),
                )
            })?;
            if particle_index >= self.particle_count || plane_index >= self.observation_planes.len()
            {
                return Err(SimulationError::BackendFailure(
                    "resident CUDA plane-event record references an unknown particle or plane"
                        .to_owned(),
                ));
            }
            let step_time = self.terminal_config.dt_s * raw.step_index as f64;
            let time_s = step_time + raw.fraction * self.terminal_config.dt_s;
            if !step_time.is_finite() || !time_s.is_finite() {
                return Err(SimulationError::NumericalFailure(
                    "resident CUDA plane-event time became non-finite".to_owned(),
                ));
            }
            push_event(
                &mut pending,
                sequence_base,
                self.event_capacity,
                NativeTransportEvent {
                    sequence: 0,
                    particle_index,
                    kind: NativeTransportEventKind::ObservationPlane { plane_index },
                    time_s,
                    position_m: raw.position_m,
                    momentum_kg_m_s: raw.momentum_kg_m_s,
                },
            )?;
        }
        sort_and_resequence_events(&mut pending, sequence_base)?;
        Ok((downloaded.len(), pending))
    }

    fn advance_cpu_with_observation_planes(
        &self,
        mut particles: ParticleBatch,
        steps: u64,
        reaches_terminal_limit: bool,
    ) -> Result<(ParticleBatch, Vec<NativeTransportEvent>), SimulationError> {
        let sequence_base = self.events.len();
        let mut pending_events = Vec::new();
        let one_step_config = SimulationConfig {
            steps: 1,
            ..self.terminal_config
        };
        for local_step in 0..steps {
            let global_step = self.advanced_steps.checked_add(local_step).ok_or_else(|| {
                SimulationError::BackendFailure(
                    "native transport observation step accounting overflowed".to_owned(),
                )
            })?;
            // Float32 execution rounds the particle state before evaluating the
            // first accepted step. Event geometry must observe that same state
            // so CPU and CUDA make identical boundary decisions.
            let before = event_state_particles(&particles, self.precision)?;
            particles = run_static_field_program_v2_cpu_with_precision(
                particles,
                self.program.clone(),
                one_step_config,
                0.0,
                self.integrator,
                self.precision,
            )?
            .particles;
            self.stage_plane_events_for_step(
                &before,
                &particles,
                global_step,
                sequence_base,
                &mut pending_events,
            )?;
        }
        if reaches_terminal_limit {
            let time_s = self.terminal_config.dt_s * self.terminal_config.steps as f64;
            if !time_s.is_finite() {
                return Err(SimulationError::NumericalFailure(
                    "native transport session terminal time is non-finite".to_owned(),
                ));
            }
            for particle_index in 0..particles.len() {
                push_event(
                    &mut pending_events,
                    sequence_base,
                    self.event_capacity,
                    NativeTransportEvent {
                        sequence: 0,
                        particle_index,
                        kind: NativeTransportEventKind::TimeLimit,
                        time_s,
                        position_m: particle_position(&particles, particle_index),
                        momentum_kg_m_s: particle_momentum(&particles, particle_index),
                    },
                )?;
            }
        }
        sort_and_resequence_events(&mut pending_events, sequence_base)?;
        Ok((particles, pending_events))
    }

    fn stage_plane_events_for_step(
        &self,
        before: &ParticleBatch,
        after: &ParticleBatch,
        global_step: u64,
        sequence_base: usize,
        pending_events: &mut Vec<NativeTransportEvent>,
    ) -> Result<(), SimulationError> {
        let mut step_events = Vec::new();
        for particle_index in 0..before.len() {
            let before_position = particle_position(before, particle_index);
            let after_position = particle_position(after, particle_index);
            let before_momentum = particle_momentum(before, particle_index);
            let after_momentum = particle_momentum(after, particle_index);
            for (plane_index, plane) in self.observation_planes.iter().enumerate() {
                let before_distance = plane_distance(plane, before_position)?;
                let after_distance = plane_distance(plane, after_position)?;
                let crosses = before_distance != 0.0
                    && (after_distance == 0.0
                        || (before_distance < 0.0 && after_distance > 0.0)
                        || (before_distance > 0.0 && after_distance < 0.0));
                if !crosses {
                    continue;
                }
                let alpha = before_distance / (before_distance - after_distance);
                if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
                    return Err(SimulationError::NumericalFailure(format!(
                        "native transport observation plane `{}` produced invalid chord interpolation fraction {alpha}",
                        plane.name
                    )));
                }
                // Passive observation uses the accepted integrator step's
                // endpoint chord; it does not split or replay a fractional
                // physical step and therefore cannot change resident state.
                let position_m = interpolate(before_position, after_position, alpha);
                if !position_m.iter().all(|value| value.is_finite()) {
                    return Err(SimulationError::NumericalFailure(format!(
                        "native transport observation plane `{}` produced a non-finite interpolated position",
                        plane.name
                    )));
                }
                if !plane_contains(plane, position_m)? {
                    continue;
                }
                let momentum_kg_m_s = interpolate(before_momentum, after_momentum, alpha);
                if !momentum_kg_m_s.iter().all(|value| value.is_finite()) {
                    return Err(SimulationError::NumericalFailure(format!(
                        "native transport observation plane `{}` produced a non-finite interpolated momentum",
                        plane.name
                    )));
                }
                let time_s = self.terminal_config.dt_s * global_step as f64
                    + alpha * self.terminal_config.dt_s;
                if !time_s.is_finite() {
                    return Err(SimulationError::NumericalFailure(
                        "native transport observation event time is non-finite".to_owned(),
                    ));
                }
                step_events.try_reserve(1).map_err(|error| {
                    SimulationError::BackendFailure(format!(
                        "native transport event allocation failed: {error}"
                    ))
                })?;
                step_events.push(PendingPlaneEvent {
                    alpha,
                    plane_index,
                    event: NativeTransportEvent {
                        sequence: 0,
                        particle_index,
                        kind: NativeTransportEventKind::ObservationPlane { plane_index },
                        time_s,
                        position_m,
                        momentum_kg_m_s,
                    },
                });
            }
        }
        step_events.sort_by(|left, right| {
            left.alpha
                .total_cmp(&right.alpha)
                .then_with(|| left.event.particle_index.cmp(&right.event.particle_index))
                .then_with(|| left.plane_index.cmp(&right.plane_index))
        });
        for pending in step_events {
            push_event(
                pending_events,
                sequence_base,
                self.event_capacity,
                pending.event,
            )?;
        }
        Ok(())
    }

    /// Close the session without mutating its final state.  It is idempotent so
    /// future opaque-handle wrappers can safely call it during cleanup paths.
    pub fn close(&mut self) -> Result<bool, SimulationError> {
        let already_closed = self.state == NativeTransportSessionState::Closed;
        #[cfg(feature = "cuda")]
        if let NativeTransportBackendState::Cuda { prepared, .. } = &mut self.backend_state {
            prepared.close()?;
        }
        self.state = NativeTransportSessionState::Closed;
        Ok(already_closed)
    }

    fn record_terminal_events(&mut self) -> Result<(), SimulationError> {
        let time_s = self.terminal_config.dt_s * self.terminal_config.steps as f64;
        if !time_s.is_finite() {
            return Err(SimulationError::NumericalFailure(
                "native transport session terminal time is non-finite".to_owned(),
            ));
        }
        #[cfg(feature = "cuda")]
        if let NativeTransportBackendState::Cuda {
            prepared,
            terminal_particles,
        } = &mut self.backend_state
        {
            let (particles, _) = prepared.download_resident_state()?;
            *terminal_particles = Some(particles);
        }
        let particles = match &self.backend_state {
            NativeTransportBackendState::Cpu(particles) => particles.clone(),
            #[cfg(feature = "cuda")]
            NativeTransportBackendState::Cuda {
                terminal_particles: Some(particles),
                ..
            } => particles.clone(),
            #[cfg(feature = "cuda")]
            NativeTransportBackendState::Cuda {
                terminal_particles: None,
                ..
            } => {
                return Err(SimulationError::BackendFailure(
                    "CUDA terminal state extraction did not return particle state".to_owned(),
                ))
            }
        };
        for particle_index in 0..particles.len() {
            push_event(
                &mut self.events,
                0,
                self.event_capacity,
                NativeTransportEvent {
                    sequence: 0,
                    particle_index,
                    kind: NativeTransportEventKind::TimeLimit,
                    time_s,
                    position_m: particle_position(&particles, particle_index),
                    momentum_kg_m_s: particle_momentum(&particles, particle_index),
                },
            )?;
        }
        Ok(())
    }
}
