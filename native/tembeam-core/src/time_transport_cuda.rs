//! Unique CUDA owner for emission-anchored time-dependent transport.
//!
//! The C++ owner retains device state between advances.  Rust retains every
//! child field owner until the transport owner has been consumed, so raw field
//! bindings can never outlive the resources they borrow.

use crate::core::{Integrator, ParticleBatch, Precision, SimulationError};
use crate::cuda::{
    PreparedCudaStaticFieldProgramV3, ResidentCudaApertureV2, ResidentCudaPlaneV1,
    ResidentCudaTrackingDomainV2, RESIDENT_CUDA_APERTURE_POLICY_ABSORB_V2,
    RESIDENT_CUDA_APERTURE_POLICY_RECORD_AND_ABSORB_V2, RESIDENT_CUDA_APERTURE_SHAPE_ANNULAR_V2,
    RESIDENT_CUDA_APERTURE_SHAPE_CIRCULAR_V2, RESIDENT_CUDA_APERTURE_SHAPE_RECTANGULAR_V2,
    RESIDENT_CUDA_DOMAIN_AABB_V2, RESIDENT_CUDA_DOMAIN_CYLINDER_V2,
    RESIDENT_CUDA_DOMAIN_POLICY_RECORD_EXIT_AND_REMOVE_V2,
    RESIDENT_CUDA_DOMAIN_POLICY_TERMINATE_V2,
};
use crate::emission_clock::EmissionClockV1;
use crate::phasor_map_cuda::{
    ElectricPhasorFieldPrecisionV1, ElectricPhasorMapCudaInfoV1, PreparedCudaElectricPhasorMapV1,
};
use crate::time_fields::{PlacedStaticFieldProgramV1, TimeDependentFieldTermV1};
use crate::time_transport::{
    sort_events, AbsoluteTimeLimitReasonV1, AbsoluteTrajectorySampleV1, AbsoluteTransportEventV1,
    TimeDependentTransportAdvanceV1, TimeDependentTransportDescriptorV1,
};
use crate::transport_session::NativeTransportObservationPlane;
use crate::transport_session_v2::{
    NativeTransportApertureOutcomeV2, NativeTransportAperturePolicyV2,
    NativeTransportApertureShapeV2, NativeTransportCrossingDirectionV2, NativeTransportEventKindV2,
    NativeTransportEventLocalizationV2, NativeTransportEventV2, NativeTransportParticleStatusV2,
    NativeTransportSessionV2State, NativeTransportTrackingDomainAxisV2,
    NativeTransportTrackingDomainPolicyV2, NativeTransportTrackingDomainShapeV2,
};
use std::ffi::c_void;
use std::ptr::NonNull;

const ABI_VERSION: u64 = 1;
const NONE_INDEX: u64 = u64::MAX;

const FIELD_STATIC: u32 = 0;
const FIELD_PHASOR: u32 = 1;
const EVENT_OBSERVATION: u32 = 0;
const EVENT_APERTURE: u32 = 1;
const EVENT_DOMAIN_EXIT: u32 = 2;
const EVENT_TIME_LIMIT: u32 = 3;
const LOCALIZATION_INITIAL: u32 = 0;
const LOCALIZATION_CHORD: u32 = 1;
const LOCALIZATION_FIXED_LIMIT: u32 = 2;
const LIMIT_NONE: u32 = 0;
const LIMIT_ABSOLUTE_STOP: u32 = 1;
const LIMIT_MAXIMUM_STEPS: u32 = 2;
const STATUS_ACTIVE: u32 = 0;
const STATUS_APERTURE_ABSORBED: u32 = 1;
const STATUS_DOMAIN_EXITED: u32 = 2;
const STATUS_TIME_LIMIT: u32 = 3;

#[repr(C)]
#[derive(Clone, Copy)]
struct TimeFieldBindingV1 {
    kind: u32,
    reserved_zero: u32,
    owner: *const c_void,
    rotation_local_to_global: [f64; 9],
    translation_global_m: [f64; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TimeTransportDescriptorRawV1 {
    abi_version: u64,
    device_index: i32,
    integrator: u32,
    fields: *const TimeFieldBindingV1,
    field_count: usize,
    planes: *const ResidentCudaPlaneV1,
    plane_count: usize,
    apertures: *const ResidentCudaApertureV2,
    aperture_count: usize,
    domains: *const ResidentCudaTrackingDomainV2,
    domain_count: usize,
    charge_c: f64,
    mass_kg: f64,
    step_dt_s: f64,
    absolute_stop_time_s: f64,
    has_absolute_stop: u32,
    reserved_zero: u32,
    maximum_relative_steps: u64,
    trajectory_stride: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TimeEventRawV1 {
    particle_index: u64,
    descriptor_index: u64,
    step_or_completed_steps: u64,
    kind: u32,
    localization: u32,
    direction: i32,
    outcome: u32,
    policy: u32,
    time_limit_reason: u32,
    fraction: f64,
    time_s: f64,
    position_m: [f64; 3],
    momentum_kg_m_s: [f64; 3],
    local_position_m: [f64; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TimeTraceRawV1 {
    particle_index: u64,
    completed_steps: u64,
    time_s: f64,
    position_m: [f64; 3],
    momentum_kg_m_s: [f64; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TimeFailureRawV1 {
    present: u32,
    kind: u32,
    stage: u32,
    phasor_failure_kind: u32,
    relative_step: u64,
    particle_index: u64,
    field_term_index: u64,
    static_opcode_index: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TimeAdvanceRawV1 {
    advanced_steps: u64,
    particle_steps_low: u64,
    particle_steps_high: u64,
    events_added: u64,
    traces_added: u64,
    active_particle_count: u64,
    completed: u32,
    reserved_zero: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TimeCallStatusRawV1 {
    primary_cuda_error: i32,
    cleanup_cuda_error: i32,
    phase: u32,
    reserved_zero: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TimeInfoRawV1 {
    abi_version: u64,
    device_index: i32,
    state: u32,
    particle_count: u64,
    active_particle_count: u64,
    aperture_absorbed_count: u64,
    domain_exited_count: u64,
    time_limit_count: u64,
    maximum_relative_steps: u64,
    advanced_steps: u64,
    particle_steps_low: u64,
    particle_steps_high: u64,
    field_count: u64,
    resident_field_binding_bytes: u64,
    resident_state_bytes: u64,
    event_count: u64,
    trace_count: u64,
    scratch_capacity: u64,
    descriptor_upload_count: u64,
    state_upload_count: u64,
    state_download_count: u64,
    advance_call_count: u64,
    kernel_launch_count: u64,
    retry_count: u64,
    rollback_copy_count: u64,
    failure_download_count: u64,
    event_download_count: u64,
    event_record_download_count: u64,
    event_download_bytes: u64,
    trace_download_count: u64,
    trace_record_download_count: u64,
    trace_download_bytes: u64,
}

extern "C" {
    fn tembeam_cuda_time_transport_create_v1(
        descriptor: *const TimeTransportDescriptorRawV1,
        particle_count: usize,
        host_x: *const f64,
        host_y: *const f64,
        host_z: *const f64,
        host_px: *const f64,
        host_py: *const f64,
        host_pz: *const f64,
        host_emission_times_s: *const f64,
        output_owner: *mut *mut c_void,
        failure: *mut TimeFailureRawV1,
        call_status: *mut TimeCallStatusRawV1,
    ) -> i32;
    fn tembeam_cuda_time_transport_advance_v1(
        owner: *mut c_void,
        requested_steps: u64,
        result: *mut TimeAdvanceRawV1,
        failure: *mut TimeFailureRawV1,
        call_status: *mut TimeCallStatusRawV1,
    ) -> i32;
    fn tembeam_cuda_time_transport_copy_state_v1(
        owner: *mut c_void,
        capacity: usize,
        host_x: *mut f64,
        host_y: *mut f64,
        host_z: *mut f64,
        host_px: *mut f64,
        host_py: *mut f64,
        host_pz: *mut f64,
        host_times_s: *mut f64,
        host_statuses: *mut u32,
        host_work_j: *mut f64,
        output_count: *mut usize,
        call_status: *mut TimeCallStatusRawV1,
    ) -> i32;
    fn tembeam_cuda_time_transport_copy_events_v1(
        owner: *mut c_void,
        offset: usize,
        host_events: *mut TimeEventRawV1,
        capacity: usize,
        output_count: *mut usize,
        call_status: *mut TimeCallStatusRawV1,
    ) -> i32;
    fn tembeam_cuda_time_transport_copy_traces_v1(
        owner: *mut c_void,
        offset: usize,
        host_traces: *mut TimeTraceRawV1,
        capacity: usize,
        output_count: *mut usize,
        call_status: *mut TimeCallStatusRawV1,
    ) -> i32;
    fn tembeam_cuda_time_transport_info_v1(owner: *const c_void, info: *mut TimeInfoRawV1) -> i32;
    fn tembeam_cuda_time_transport_close_v1(
        owner: *mut c_void,
        call_status: *mut TimeCallStatusRawV1,
    ) -> i32;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaTimeDependentTransportInfoV1 {
    pub device_index: usize,
    pub state: NativeTransportSessionV2State,
    pub particle_count: usize,
    pub active_particle_count: usize,
    pub aperture_absorbed_particle_count: usize,
    pub domain_exited_particle_count: usize,
    pub time_limit_particle_count: usize,
    pub advanced_steps: u64,
    pub maximum_relative_steps: u64,
    pub particle_steps: u128,
    pub event_count: usize,
    pub trace_count: usize,
    pub field_count: usize,
    pub resident_field_binding_bytes: u64,
    pub resident_state_bytes: u64,
    pub descriptor_upload_count: u64,
    pub state_upload_count: u64,
    pub state_download_count: u64,
    pub advance_call_count: u64,
    pub kernel_launch_count: u64,
    pub event_download_count: u64,
    pub trace_download_count: u64,
    pub trajectory_stride: u64,
    pub phasor_field_precision: ElectricPhasorFieldPrecisionV1,
    /// Each child is bound directly into the transport owner: its five map
    /// uploads are retained while its standalone query transfers stay zero.
    pub phasor_map_infos: Vec<ElectricPhasorMapCudaInfoV1>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CudaTimeDependentTransportSnapshotV1 {
    pub particles: ParticleBatch,
    pub times_s: Vec<f64>,
    pub statuses: Vec<NativeTransportParticleStatusV2>,
    pub electric_work_j: Vec<f64>,
    pub events: Vec<AbsoluteTransportEventV1>,
    pub trajectories: Vec<Vec<AbsoluteTrajectorySampleV1>>,
}

#[derive(Debug)]
enum FieldChild {
    Static(PreparedCudaStaticFieldProgramV3),
    Phasor(PreparedCudaElectricPhasorMapV1),
}

impl FieldChild {
    fn close(&mut self) -> Result<(), SimulationError> {
        match self {
            Self::Static(owner) => owner.close(),
            Self::Phasor(owner) => owner.close(),
        }
    }
}

#[derive(Debug)]
pub struct CudaTimeDependentTransportSessionV1 {
    handle: Option<NonNull<c_void>>,
    readable: bool,
    phase: NativeTransportSessionV2State,
    device_index: usize,
    source_content_sha256: String,
    phasor_field_precision: ElectricPhasorFieldPrecisionV1,
    children: Vec<FieldChild>,
    observation_planes: Vec<NativeTransportObservationPlane>,
    apertures: Vec<crate::transport_session_v2::NativeTransportApertureV2>,
    tracking_domains: Vec<crate::transport_session_v2::NativeTransportTrackingDomainV2>,
    particle_count: usize,
    emission_times_s: Vec<f64>,
    nominal_step_dt_s: f64,
    absolute_stop_time_s: Option<f64>,
    maximum_relative_steps: u64,
    trajectory_stride: u64,
}

// The unique C++ owner serializes all device interaction behind `&mut self`.
// No Sync implementation is provided.
unsafe impl Send for CudaTimeDependentTransportSessionV1 {}

impl CudaTimeDependentTransportSessionV1 {
    pub fn new(
        mut descriptor: TimeDependentTransportDescriptorV1,
        phasor_field_precision: ElectricPhasorFieldPrecisionV1,
        device_index: usize,
    ) -> Result<Self, SimulationError> {
        descriptor.canonicalize()?;
        let source_content_sha256 = descriptor.program.source_content_sha256()?;
        let device_index_i32 =
            i32::try_from(device_index).map_err(|_| invalid("CUDA device index exceeds i32"))?;
        if device_index >= crate::cuda::device_count()? {
            return Err(SimulationError::BackendUnavailable(format!(
                "CUDA device {device_index} is not available"
            )));
        }
        let particle_count = descriptor.particles.len();
        let mut children = Vec::new();
        let mut bindings = Vec::new();
        for term in descriptor.program.terms {
            match term {
                TimeDependentFieldTermV1::Static(PlacedStaticFieldProgramV1 {
                    program,
                    placement,
                }) => {
                    let child = PreparedCudaStaticFieldProgramV3::new(
                        program,
                        Precision::Float64,
                        descriptor.integrator,
                        device_index,
                    )?;
                    let owner = child.borrowed_time_transport_handle()?;
                    push(
                        &mut bindings,
                        TimeFieldBindingV1 {
                            kind: FIELD_STATIC,
                            reserved_zero: 0,
                            owner,
                            rotation_local_to_global: flatten_rotation(
                                placement.rotation_local_to_global,
                            ),
                            translation_global_m: placement.translation_global_m,
                        },
                    )?;
                    push(&mut children, FieldChild::Static(child))?;
                }
                TimeDependentFieldTermV1::ElectricPhasorMap(map) => {
                    let child = PreparedCudaElectricPhasorMapV1::new(
                        &map,
                        phasor_field_precision,
                        device_index,
                    )?;
                    let owner = child.borrowed_transport_handle()?;
                    push(
                        &mut bindings,
                        TimeFieldBindingV1 {
                            kind: FIELD_PHASOR,
                            reserved_zero: 0,
                            owner,
                            rotation_local_to_global: flatten_rotation([
                                [1.0, 0.0, 0.0],
                                [0.0, 1.0, 0.0],
                                [0.0, 0.0, 1.0],
                            ]),
                            translation_global_m: [0.0; 3],
                        },
                    )?;
                    push(&mut children, FieldChild::Phasor(child))?;
                }
            }
        }
        let mut planes = Vec::new();
        planes
            .try_reserve_exact(descriptor.observation_planes.len())
            .map_err(allocation)?;
        for plane in &descriptor.observation_planes {
            push(&mut planes, encode_plane(plane))?;
        }
        let mut apertures = Vec::new();
        apertures
            .try_reserve_exact(descriptor.apertures.len())
            .map_err(allocation)?;
        for aperture in &descriptor.apertures {
            push(&mut apertures, encode_aperture(aperture))?;
        }
        let mut domains = Vec::new();
        domains
            .try_reserve_exact(descriptor.tracking_domains.len())
            .map_err(allocation)?;
        for domain in &descriptor.tracking_domains {
            push(&mut domains, encode_domain(domain))?;
        }
        let raw_descriptor = TimeTransportDescriptorRawV1 {
            abi_version: ABI_VERSION,
            device_index: device_index_i32,
            integrator: integrator_code(descriptor.integrator),
            fields: bindings.as_ptr(),
            field_count: bindings.len(),
            planes: planes.as_ptr(),
            plane_count: planes.len(),
            apertures: apertures.as_ptr(),
            aperture_count: apertures.len(),
            domains: domains.as_ptr(),
            domain_count: domains.len(),
            charge_c: descriptor.config.charge_c,
            mass_kg: descriptor.config.mass_kg,
            step_dt_s: descriptor.config.dt_s,
            absolute_stop_time_s: descriptor.absolute_stop_time_s.unwrap_or(0.0),
            has_absolute_stop: u32::from(descriptor.absolute_stop_time_s.is_some()),
            reserved_zero: 0,
            maximum_relative_steps: descriptor.config.steps,
            trajectory_stride: descriptor.trajectory_stride,
        };
        let mut raw_handle = std::ptr::null_mut();
        let mut failure = TimeFailureRawV1::default();
        let mut status = TimeCallStatusRawV1::default();
        let code = unsafe {
            tembeam_cuda_time_transport_create_v1(
                &raw_descriptor,
                particle_count,
                descriptor.particles.x.as_ptr(),
                descriptor.particles.y.as_ptr(),
                descriptor.particles.z.as_ptr(),
                descriptor.particles.px.as_ptr(),
                descriptor.particles.py.as_ptr(),
                descriptor.particles.pz.as_ptr(),
                descriptor.emission_times_s.as_ptr(),
                &mut raw_handle,
                &mut failure,
                &mut status,
            )
        };
        let handle = NonNull::new(raw_handle);
        let failure_valid = validate_failure(failure);
        if code != 0
            || !valid_call_status(status)
            || failure_valid.is_err()
            || failure.present != 0
            || handle.is_none()
        {
            if let Some(handle) = handle {
                consume_close(handle);
            }
            return Err(creation_failure(code, status, failure));
        }
        let owner = Self {
            handle,
            readable: true,
            phase: NativeTransportSessionV2State::Ready,
            device_index,
            source_content_sha256,
            phasor_field_precision,
            children,
            observation_planes: descriptor.observation_planes,
            apertures: descriptor.apertures,
            tracking_domains: descriptor.tracking_domains,
            particle_count,
            emission_times_s: descriptor.emission_times_s,
            nominal_step_dt_s: descriptor.config.dt_s,
            absolute_stop_time_s: descriptor.absolute_stop_time_s,
            maximum_relative_steps: descriptor.config.steps,
            trajectory_stride: descriptor.trajectory_stride,
        };
        let initial = owner.checked_raw_info()?;
        if initial.state == NativeTransportSessionV2State::Failed {
            return Err(backend(
                "CUDA time transport create published a failed owner",
            ));
        }
        let mut owner = owner;
        owner.phase = initial.state;
        Ok(owner)
    }

    pub fn source_content_sha256(&self) -> &str {
        &self.source_content_sha256
    }
    pub fn phasor_field_precision(&self) -> ElectricPhasorFieldPrecisionV1 {
        self.phasor_field_precision
    }
    pub fn phasor_infos(&self) -> Result<Vec<ElectricPhasorMapCudaInfoV1>, SimulationError> {
        let mut infos = Vec::new();
        infos.try_reserve(self.children.len()).map_err(allocation)?;
        for child in &self.children {
            if let FieldChild::Phasor(map) = child {
                push(&mut infos, map.info())?;
            }
        }
        Ok(infos)
    }
    /// Immutable phasor children are transport bindings, not standalone
    /// queries: successful construction therefore reports five map uploads and
    /// zero query transfers for each returned child info.
    pub fn phasor_map_infos(&self) -> Result<Vec<ElectricPhasorMapCudaInfoV1>, SimulationError> {
        self.phasor_infos()
    }
    pub fn state(&self) -> NativeTransportSessionV2State {
        self.phase
    }

    pub fn advance(
        &mut self,
        requested_steps: u64,
    ) -> Result<TimeDependentTransportAdvanceV1, SimulationError> {
        if requested_steps == 0 {
            return Err(invalid("advance requires positive requested_steps"));
        }
        if !matches!(
            self.phase,
            NativeTransportSessionV2State::Ready
                | NativeTransportSessionV2State::Active
                | NativeTransportSessionV2State::Completed
        ) {
            return Err(invalid("CUDA time transport session is not advanceable"));
        }
        let handle = self.live_handle()?;
        let before = match self.checked_raw_info() {
            Ok(value) => value,
            Err(error) => {
                self.poison();
                return Err(error);
            }
        };
        let mut result = TimeAdvanceRawV1::default();
        let mut failure = TimeFailureRawV1::default();
        let mut status = TimeCallStatusRawV1::default();
        let code = unsafe {
            tembeam_cuda_time_transport_advance_v1(
                handle.as_ptr(),
                requested_steps,
                &mut result,
                &mut failure,
                &mut status,
            )
        };
        if code != 0 || !valid_call_status(status) {
            self.poison();
            return Err(raw_failure("advance", code, status, failure));
        }
        if let Err(error) = validate_failure(failure) {
            self.poison();
            return Err(error);
        }
        if failure.present == 1 {
            let after = match self.checked_raw_info() {
                Ok(value) => value,
                Err(error) => {
                    self.poison();
                    return Err(error);
                }
            };
            if after.state != NativeTransportSessionV2State::Failed
                || after.advanced_steps != before.advanced_steps
                || after.particle_steps != before.particle_steps
                || after.event_count != before.event_count
                || after.trace_count != before.trace_count
            {
                self.poison();
                return Err(backend(
                    "numerical CUDA failure did not preserve the committed snapshot",
                ));
            }
            self.phase = after.state;
            return Err(numerical_failure(failure));
        }
        let after = match self.checked_raw_info() {
            Ok(value) => value,
            Err(error) => {
                self.poison();
                return Err(error);
            }
        };
        let particle_steps =
            u128::from(result.particle_steps_low) | (u128::from(result.particle_steps_high) << 64);
        let events_added = match usize_from(result.events_added, "events added") {
            Ok(value) => value,
            Err(error) => {
                self.poison();
                return Err(error);
            }
        };
        let traces_added = match usize_from(result.traces_added, "traces added") {
            Ok(value) => value,
            Err(error) => {
                self.poison();
                return Err(error);
            }
        };
        let active_particle_count =
            match usize_from(result.active_particle_count, "active particle count") {
                Ok(value) => value,
                Err(error) => {
                    self.poison();
                    return Err(error);
                }
            };
        if result.reserved_zero != 0
            || result.completed > 1
            || result.advanced_steps > requested_steps
            || active_particle_count != after.active_particle_count
            || result.advanced_steps.checked_add(before.advanced_steps)
                != Some(after.advanced_steps)
            || before.particle_steps.checked_add(particle_steps) != Some(after.particle_steps)
            || events_added.checked_add(before.event_count) != Some(after.event_count)
            || traces_added.checked_add(before.trace_count) != Some(after.trace_count)
            || result.completed
                != u32::from(after.state == NativeTransportSessionV2State::Completed)
        {
            self.poison();
            return Err(backend("advance returned inconsistent telemetry"));
        }
        self.phase = after.state;
        Ok(TimeDependentTransportAdvanceV1 {
            advanced_steps: result.advanced_steps,
            particle_steps,
            events_added,
            active_particle_count,
            completed: result.completed != 0,
        })
    }

    pub fn info(&mut self) -> Result<CudaTimeDependentTransportInfoV1, SimulationError> {
        if self.phase == NativeTransportSessionV2State::Closed {
            return Err(invalid("CUDA time transport session is closed"));
        }
        match self.checked_raw_info() {
            Ok(info) => Ok(info),
            Err(error) => {
                self.poison();
                Err(error)
            }
        }
    }

    pub fn snapshot(&mut self) -> Result<CudaTimeDependentTransportSnapshotV1, SimulationError> {
        let handle = self.readable_handle()?;
        let info = match self.checked_raw_info() {
            Ok(info) => info,
            Err(error) => {
                self.poison();
                return Err(error);
            }
        };
        let count = info.particle_count;
        let mut x = zeros(count)?;
        let mut y = zeros(count)?;
        let mut z = zeros(count)?;
        let mut px = zeros(count)?;
        let mut py = zeros(count)?;
        let mut pz = zeros(count)?;
        let mut times = zeros(count)?;
        let mut statuses = zeros_u32(count)?;
        let mut work = zeros(count)?;
        let mut output_count = 0usize;
        let mut call = TimeCallStatusRawV1::default();
        let code = unsafe {
            tembeam_cuda_time_transport_copy_state_v1(
                handle.as_ptr(),
                count,
                x.as_mut_ptr(),
                y.as_mut_ptr(),
                z.as_mut_ptr(),
                px.as_mut_ptr(),
                py.as_mut_ptr(),
                pz.as_mut_ptr(),
                times.as_mut_ptr(),
                statuses.as_mut_ptr(),
                work.as_mut_ptr(),
                &mut output_count,
                &mut call,
            )
        };
        if code != 0 || !valid_call_status(call) || output_count != count {
            self.poison();
            return Err(raw_failure(
                "copy state",
                code,
                call,
                TimeFailureRawV1::default(),
            ));
        }
        if x.iter()
            .chain(&y)
            .chain(&z)
            .chain(&px)
            .chain(&py)
            .chain(&pz)
            .chain(&times)
            .chain(&work)
            .any(|v| !v.is_finite())
        {
            self.poison();
            return Err(backend("state download contained non-finite values"));
        }
        let decoded_statuses = match statuses
            .into_iter()
            .map(decode_status)
            .collect::<Result<Vec<_>, _>>()
        {
            Ok(statuses) => statuses,
            Err(error) => {
                self.poison();
                return Err(error);
            }
        };
        let active = decoded_statuses
            .iter()
            .filter(|status| **status == NativeTransportParticleStatusV2::Active)
            .count();
        let absorbed = decoded_statuses
            .iter()
            .filter(|status| **status == NativeTransportParticleStatusV2::ApertureAbsorbed)
            .count();
        let exited = decoded_statuses
            .iter()
            .filter(|status| **status == NativeTransportParticleStatusV2::DomainExited)
            .count();
        let limited = decoded_statuses
            .iter()
            .filter(|status| **status == NativeTransportParticleStatusV2::TimeLimit)
            .count();
        if active != info.active_particle_count
            || absorbed != info.aperture_absorbed_particle_count
            || exited != info.domain_exited_particle_count
            || limited != info.time_limit_particle_count
        {
            self.poison();
            return Err(backend(
                "state download lifecycle counts disagreed with CUDA telemetry",
            ));
        }
        let particles = ParticleBatch {
            x,
            y,
            z,
            px,
            py,
            pz,
        };
        if let Err(error) = particles.validate() {
            self.poison();
            return Err(backend(&format!(
                "state download did not form valid particles: {error}"
            )));
        }
        if let Err(error) =
            self.validate_snapshot_clock(&times, &decoded_statuses, info.advanced_steps)
        {
            self.poison();
            return Err(error);
        }
        let events = match self.download_events(handle, info.event_count) {
            Ok(events) => events,
            Err(error) => {
                self.poison();
                return Err(error);
            }
        };
        let trajectories = match self.download_traces(
            handle,
            info.trace_count,
            info.advanced_steps,
            &particles,
            &times,
            &decoded_statuses,
        ) {
            Ok(trajectories) => trajectories,
            Err(error) => {
                self.poison();
                return Err(error);
            }
        };
        Ok(CudaTimeDependentTransportSnapshotV1 {
            particles,
            times_s: times,
            statuses: decoded_statuses,
            electric_work_j: work,
            events,
            trajectories,
        })
    }

    pub fn close(&mut self) -> Result<(), SimulationError> {
        self.readable = false;
        self.phase = NativeTransportSessionV2State::Closed;
        let mut first_error = self
            .handle
            .take()
            .and_then(|handle| close_checked(handle).err());
        for child in &mut self.children {
            if let Err(error) = child.close() {
                if first_error.is_none() {
                    first_error = Some(error);
                }
            }
        }
        self.children = Vec::new();
        self.observation_planes = Vec::new();
        self.apertures = Vec::new();
        self.tracking_domains = Vec::new();
        self.emission_times_s = Vec::new();
        if let Some(error) = first_error {
            Err(error)
        } else {
            Ok(())
        }
    }

    fn live_handle(&self) -> Result<NonNull<c_void>, SimulationError> {
        self.handle
            .filter(|_| self.readable)
            .ok_or_else(|| invalid("CUDA time transport session is closed or poisoned"))
    }
    fn readable_handle(&self) -> Result<NonNull<c_void>, SimulationError> {
        self.live_handle()
    }
    fn poison(&mut self) {
        self.readable = false;
        self.phase = NativeTransportSessionV2State::Failed;
    }
    fn checked_raw_info(&self) -> Result<CudaTimeDependentTransportInfoV1, SimulationError> {
        let handle = self.live_handle()?;
        let mut raw = TimeInfoRawV1::default();
        let code =
            unsafe { tembeam_cuda_time_transport_info_v1(handle.as_ptr().cast_const(), &mut raw) };
        if code != 0 {
            return Err(backend("info call failed"));
        }
        decode_info(
            raw,
            self.device_index,
            self.particle_count,
            self.children.len(),
            self.phasor_field_precision,
            self.maximum_relative_steps,
            self.trajectory_stride,
            self.phasor_infos()?,
        )
    }

    fn download_events(
        &mut self,
        handle: NonNull<c_void>,
        count: usize,
    ) -> Result<Vec<AbsoluteTransportEventV1>, SimulationError> {
        let mut raw = vec_default::<TimeEventRawV1>(count)?;
        let mut output = 0usize;
        let mut call = TimeCallStatusRawV1::default();
        let code = unsafe {
            tembeam_cuda_time_transport_copy_events_v1(
                handle.as_ptr(),
                0,
                raw.as_mut_ptr(),
                count,
                &mut output,
                &mut call,
            )
        };
        if code != 0 || !valid_call_status(call) || output != count {
            self.poison();
            return Err(raw_failure(
                "copy events",
                code,
                call,
                TimeFailureRawV1::default(),
            ));
        }
        let mut events = raw
            .into_iter()
            .map(|event| self.decode_event(event))
            .collect::<Result<Vec<_>, _>>()?;
        sort_events(
            &mut events,
            &self.observation_planes,
            &self.apertures,
            &self.tracking_domains,
        )?;
        Ok(events)
    }
    fn download_traces(
        &mut self,
        handle: NonNull<c_void>,
        count: usize,
        committed_advanced_steps: u64,
        particles: &ParticleBatch,
        times_s: &[f64],
        statuses: &[NativeTransportParticleStatusV2],
    ) -> Result<Vec<Vec<AbsoluteTrajectorySampleV1>>, SimulationError> {
        let mut raw = vec_default::<TimeTraceRawV1>(count)?;
        let mut output = 0usize;
        let mut call = TimeCallStatusRawV1::default();
        let code = unsafe {
            tembeam_cuda_time_transport_copy_traces_v1(
                handle.as_ptr(),
                0,
                raw.as_mut_ptr(),
                count,
                &mut output,
                &mut call,
            )
        };
        if code != 0 || !valid_call_status(call) || output != count {
            self.poison();
            return Err(raw_failure(
                "copy traces",
                code,
                call,
                TimeFailureRawV1::default(),
            ));
        }
        let mut rows = Vec::new();
        rows.try_reserve_exact(self.particle_count)
            .map_err(allocation)?;
        for _ in 0..self.particle_count {
            push(&mut rows, Vec::new())?;
        }
        for trace in raw {
            let index = usize_from(trace.particle_index, "trace particle index")?;
            if index >= rows.len()
                || !finite_slice(&trace.position_m)
                || !finite_slice(&trace.momentum_kg_m_s)
                || !trace.time_s.is_finite()
            {
                self.poison();
                return Err(backend("trace payload was invalid"));
            }
            let clock = EmissionClockV1 {
                emission_time_s: self.emission_times_s[index],
                step_dt_s: self.nominal_step_dt_s,
                absolute_stop_time_s: self.absolute_stop_time_s,
            };
            if trace.completed_steps > committed_advanced_steps
                || trace.completed_steps > self.maximum_relative_steps
            {
                self.poison();
                return Err(backend(
                    "trace completed-step index exceeded the configured maximum",
                ));
            }
            if trace.completed_steps == 0 {
                if trace.time_s != clock.emission_time_s {
                    self.poison();
                    return Err(backend(
                        "initial trace time disagreed with the emission clock",
                    ));
                }
            } else {
                let interval = match clock
                    .interval(trace.completed_steps - 1)
                    .map_err(|_| backend("trace emission-clock arithmetic was invalid"))?
                {
                    Some(interval) => interval,
                    None => {
                        self.poison();
                        return Err(backend("trace completed step has no clock interval"));
                    }
                };
                if trace.time_s < interval.start_time_s || trace.time_s > interval.end_time_s {
                    self.poison();
                    return Err(backend(
                        "trace time was outside its emission-clock interval",
                    ));
                }
            }
            push(
                &mut rows[index],
                AbsoluteTrajectorySampleV1 {
                    completed_steps: trace.completed_steps,
                    time_s: trace.time_s,
                    position_m: trace.position_m,
                    momentum_kg_m_s: trace.momentum_kg_m_s,
                },
            )?;
        }
        for row in &mut rows {
            row.sort_by_key(|sample| sample.completed_steps);
            if row
                .windows(2)
                .any(|pair| pair[0].completed_steps == pair[1].completed_steps)
            {
                self.poison();
                return Err(backend("duplicate trace completed-step record"));
            }
        }
        for (index, row) in rows.iter().enumerate() {
            let first = row
                .first()
                .ok_or_else(|| backend("trace row omitted its initial sample"))?;
            if first.completed_steps != 0 || first.time_s != self.emission_times_s[index] {
                self.poison();
                return Err(backend(
                    "trace row initial sample disagreed with its emission epoch",
                ));
            }
            let last_step = row.last().expect("nonempty trace row").completed_steps;
            let terminal = statuses[index] != NativeTransportParticleStatusV2::Active;
            if !terminal
                && last_step
                    != (committed_advanced_steps / self.trajectory_stride) * self.trajectory_stride
            {
                return Err(backend(
                    "active trace row omitted its latest configured stride sample",
                ));
            }
            // Linear validation is essential for arbitrarily long histories.
            // A terminal sample may replace a stride endpoint with a fractional
            // contact at that same completed-step index.
            for sample_index in 1..row.len() {
                let sample = &row[sample_index];
                let next_stride = row[sample_index - 1]
                    .completed_steps
                    .checked_add(self.trajectory_stride)
                    .ok_or_else(|| backend("trace stride accounting overflowed"))?;
                let final_terminal = terminal && sample_index + 1 == row.len();
                if (final_terminal && sample.completed_steps > next_stride)
                    || (!final_terminal && sample.completed_steps != next_stride)
                {
                    return Err(backend(
                        "trace row omitted or added a configured stride sample",
                    ));
                }
                if !final_terminal {
                    let interval = self.clock_interval(index, sample.completed_steps - 1)?;
                    if sample.time_s != interval.end_time_s {
                        self.poison();
                        return Err(backend(
                            "intermediate stride trace was not at its exact clock endpoint",
                        ));
                    }
                }
            }
            if statuses[index] != NativeTransportParticleStatusV2::Active {
                let last = row.last().expect("nonempty trace row");
                if last.time_s != times_s[index]
                    || last.position_m
                        != [particles.x[index], particles.y[index], particles.z[index]]
                    || last.momentum_kg_m_s
                        != [
                            particles.px[index],
                            particles.py[index],
                            particles.pz[index],
                        ]
                {
                    self.poison();
                    return Err(backend(
                        "terminal trace did not match frozen snapshot state",
                    ));
                }
            }
        }
        Ok(rows)
    }
    fn decode_event(
        &self,
        raw: TimeEventRawV1,
    ) -> Result<AbsoluteTransportEventV1, SimulationError> {
        let particle_index = usize_from(raw.particle_index, "event particle index")?;
        if particle_index >= self.particle_count
            || !raw.time_s.is_finite()
            || !raw.fraction.is_finite()
            || !(0.0..=1.0).contains(&raw.fraction)
            || !finite_slice(&raw.position_m)
            || !finite_slice(&raw.momentum_kg_m_s)
            || !finite_slice(&raw.local_position_m)
        {
            return Err(backend("event payload was invalid"));
        }
        let (kind, reason) = match raw.kind {
            EVENT_OBSERVATION => {
                if raw.outcome != 0 || raw.policy != 0 {
                    return Err(backend(
                        "observation event carried nonzero unrelated enum payload",
                    ));
                }
                (
                    NativeTransportEventKindV2::ObservationPlane {
                        plane_index: checked_index(
                            raw.descriptor_index,
                            self.observation_planes.len(),
                            "plane",
                        )?,
                        direction: decode_direction(raw.direction)?,
                    },
                    none_reason(raw.time_limit_reason)?,
                )
            }
            EVENT_APERTURE => {
                let aperture_index =
                    checked_index(raw.descriptor_index, self.apertures.len(), "aperture")?;
                let policy = decode_aperture_policy(raw.policy)?;
                if policy != self.apertures[aperture_index].policy {
                    return Err(backend(
                        "aperture event policy did not match its descriptor",
                    ));
                }
                (
                    NativeTransportEventKindV2::Aperture {
                        aperture_index,
                        direction: decode_direction(raw.direction)?,
                        outcome: decode_outcome(raw.outcome)?,
                        policy,
                    },
                    none_reason(raw.time_limit_reason)?,
                )
            }
            EVENT_DOMAIN_EXIT => {
                if raw.direction != 0 || raw.outcome != 0 {
                    return Err(backend(
                        "domain-exit event carried nonzero unrelated enum payload",
                    ));
                }
                let domain_index =
                    checked_index(raw.descriptor_index, self.tracking_domains.len(), "domain")?;
                let policy = decode_domain_policy(raw.policy)?;
                if policy != self.tracking_domains[domain_index].policy {
                    return Err(backend(
                        "domain-exit event policy did not match its descriptor",
                    ));
                }
                (
                    NativeTransportEventKindV2::DomainExit {
                        domain_index,
                        policy,
                    },
                    none_reason(raw.time_limit_reason)?,
                )
            }
            EVENT_TIME_LIMIT => {
                if raw.descriptor_index != NONE_INDEX
                    || raw.direction != 0
                    || raw.outcome != 0
                    || raw.policy != 0
                {
                    return Err(backend(
                        "time-limit event carried invalid descriptor or unrelated enum payload",
                    ));
                }
                (
                    NativeTransportEventKindV2::TimeLimit,
                    decode_reason(raw.time_limit_reason)?
                        .ok_or_else(|| backend("time-limit event lacks a reason"))?
                        .into(),
                )
            }
            _ => return Err(backend("event kind enum was invalid")),
        };
        let localization = match raw.localization {
            LOCALIZATION_INITIAL => {
                if raw.step_or_completed_steps != NONE_INDEX || raw.fraction != 0.0 {
                    return Err(backend("initial event payload was invalid"));
                }
                NativeTransportEventLocalizationV2::InitialStateOwnership
            }
            LOCALIZATION_CHORD => {
                if raw.step_or_completed_steps == NONE_INDEX
                    || raw.fraction == 0.0 && raw.kind != EVENT_DOMAIN_EXIT
                {
                    return Err(backend("chord event payload was invalid"));
                }
                NativeTransportEventLocalizationV2::AcceptedStepChord {
                    step_index: raw.step_or_completed_steps,
                    fraction: raw.fraction,
                }
            }
            LOCALIZATION_FIXED_LIMIT => {
                if raw.kind != EVENT_TIME_LIMIT || raw.fraction != 1.0 {
                    return Err(backend("fixed-limit event payload was invalid"));
                }
                NativeTransportEventLocalizationV2::FixedTimeLimit {
                    completed_steps: raw.step_or_completed_steps,
                }
            }
            _ => return Err(backend("event localization enum was invalid")),
        };
        let time_limit_reason = match reason {
            ReasonValue::None => None,
            ReasonValue::Some(value) => Some(value),
        };
        self.validate_event_time(particle_index, &localization, raw.time_s, time_limit_reason)?;
        Ok(AbsoluteTransportEventV1 {
            event: NativeTransportEventV2 {
                sequence: 0,
                particle_index,
                kind,
                localization,
                time_s: raw.time_s,
                position_m: raw.position_m,
                momentum_kg_m_s: raw.momentum_kg_m_s,
            },
            time_limit_reason,
        })
    }

    fn validate_event_time(
        &self,
        particle_index: usize,
        localization: &NativeTransportEventLocalizationV2,
        actual_time_s: f64,
        reason: Option<AbsoluteTimeLimitReasonV1>,
    ) -> Result<(), SimulationError> {
        let clock = EmissionClockV1 {
            emission_time_s: self.emission_times_s[particle_index],
            step_dt_s: self.nominal_step_dt_s,
            absolute_stop_time_s: self.absolute_stop_time_s,
        };
        let expected = match *localization {
            NativeTransportEventLocalizationV2::InitialStateOwnership => clock.emission_time_s,
            NativeTransportEventLocalizationV2::AcceptedStepChord {
                step_index,
                fraction,
            } => {
                let interval = self.clock_interval(particle_index, step_index)?;
                if fraction == 0.0 {
                    interval.start_time_s
                } else if fraction == 1.0 {
                    interval.end_time_s
                } else {
                    interval.start_time_s + fraction * interval.dt_s
                }
            }
            NativeTransportEventLocalizationV2::FixedTimeLimit { completed_steps } => {
                match reason {
                    Some(AbsoluteTimeLimitReasonV1::AbsoluteStop) if completed_steps == 0 => {
                        let stop = self.absolute_stop_time_s.ok_or_else(|| {
                            backend("absolute-stop event lacks a configured stop")
                        })?;
                        if stop != clock.emission_time_s {
                            return Err(backend("zero-step absolute stop was not at emission"));
                        }
                        stop
                    }
                    Some(AbsoluteTimeLimitReasonV1::AbsoluteStop) => {
                        let stop = self.absolute_stop_time_s.ok_or_else(|| {
                            backend("absolute-stop event lacks a configured stop")
                        })?;
                        let interval = self.clock_interval(particle_index, completed_steps - 1)?;
                        if !interval.reaches_stop || interval.end_time_s != stop {
                            return Err(backend(
                                "absolute-stop event did not reach the configured stop",
                            ));
                        }
                        stop
                    }
                    Some(AbsoluteTimeLimitReasonV1::MaximumRelativeSteps)
                        if completed_steps == self.maximum_relative_steps
                            && self.absolute_stop_time_s.is_none() =>
                    {
                        self.clock_interval(particle_index, completed_steps - 1)?
                            .end_time_s
                    }
                    _ => return Err(backend("fixed-limit event clock provenance was invalid")),
                }
            }
        };
        if actual_time_s != expected {
            return Err(backend(
                "event absolute time disagreed with the emission clock",
            ));
        }
        Ok(())
    }

    fn clock_interval(
        &self,
        particle_index: usize,
        step_index: u64,
    ) -> Result<crate::emission_clock::EmissionIntervalV1, SimulationError> {
        EmissionClockV1 {
            emission_time_s: self.emission_times_s[particle_index],
            step_dt_s: self.nominal_step_dt_s,
            absolute_stop_time_s: self.absolute_stop_time_s,
        }
        .interval(step_index)
        .map_err(|_| backend("emission-clock arithmetic was invalid"))?
        .ok_or_else(|| backend("emission-clock interval was absent"))
    }

    fn validate_snapshot_clock(
        &self,
        times_s: &[f64],
        statuses: &[NativeTransportParticleStatusV2],
        advanced_steps: u64,
    ) -> Result<(), SimulationError> {
        for (index, status) in statuses.iter().enumerate() {
            if *status == NativeTransportParticleStatusV2::Active {
                let expected = if advanced_steps == 0 {
                    self.emission_times_s[index]
                } else {
                    self.clock_interval(index, advanced_steps - 1)?.end_time_s
                };
                if times_s[index] != expected {
                    return Err(backend(
                        "active particle time disagreed with its canonical emission-clock endpoint",
                    ));
                }
            }
        }
        Ok(())
    }
}

impl Drop for CudaTimeDependentTransportSessionV1 {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

#[derive(Clone, Copy)]
enum ReasonValue {
    None,
    Some(AbsoluteTimeLimitReasonV1),
}
impl From<AbsoluteTimeLimitReasonV1> for ReasonValue {
    fn from(value: AbsoluteTimeLimitReasonV1) -> Self {
        Self::Some(value)
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_info(
    raw: TimeInfoRawV1,
    device_index: usize,
    particle_count: usize,
    field_count: usize,
    phasor_field_precision: ElectricPhasorFieldPrecisionV1,
    maximum_relative_steps: u64,
    trajectory_stride: u64,
    phasor_map_infos: Vec<ElectricPhasorMapCudaInfoV1>,
) -> Result<CudaTimeDependentTransportInfoV1, SimulationError> {
    let state = decode_session_state(raw.state)?;
    let particle_steps =
        u128::from(raw.particle_steps_low) | (u128::from(raw.particle_steps_high) << 64);
    let maximum_particle_steps = u128::from(raw.particle_count) * u128::from(raw.advanced_steps);
    let expected_resident_state_bytes = raw.particle_count.checked_mul(144);
    if raw.abi_version != ABI_VERSION
        || raw.device_index
            != i32::try_from(device_index).map_err(|_| invalid("CUDA device index exceeds i32"))?
        || raw.state > 3
        || raw.particle_count != particle_count as u64
        || raw.field_count != field_count as u64
        || raw.maximum_relative_steps != maximum_relative_steps
        || raw.advanced_steps > maximum_relative_steps
        || raw.state_upload_count != 1
        || expected_resident_state_bytes != Some(raw.resident_state_bytes)
        || raw.trace_count < raw.particle_count
        || particle_steps > maximum_particle_steps
        || raw.active_particle_count > raw.particle_count
        || raw.aperture_absorbed_count > raw.particle_count
        || raw.domain_exited_count > raw.particle_count
        || raw.time_limit_count > raw.particle_count
        || raw
            .active_particle_count
            .checked_add(raw.aperture_absorbed_count)
            .and_then(|sum| sum.checked_add(raw.domain_exited_count))
            .and_then(|sum| sum.checked_add(raw.time_limit_count))
            != Some(raw.particle_count)
        || state == NativeTransportSessionV2State::Ready
            && (raw.advanced_steps != 0 || raw.active_particle_count == 0)
        || state == NativeTransportSessionV2State::Active && raw.active_particle_count == 0
        || state == NativeTransportSessionV2State::Completed && raw.active_particle_count != 0
    {
        return Err(backend("CUDA time transport info telemetry was invalid"));
    }
    Ok(CudaTimeDependentTransportInfoV1 {
        device_index,
        state,
        particle_count,
        active_particle_count: usize_from(raw.active_particle_count, "active count")?,
        aperture_absorbed_particle_count: usize_from(
            raw.aperture_absorbed_count,
            "absorbed count",
        )?,
        domain_exited_particle_count: usize_from(raw.domain_exited_count, "domain count")?,
        time_limit_particle_count: usize_from(raw.time_limit_count, "time-limit count")?,
        advanced_steps: raw.advanced_steps,
        maximum_relative_steps,
        particle_steps,
        event_count: usize_from(raw.event_count, "event count")?,
        trace_count: usize_from(raw.trace_count, "trace count")?,
        field_count,
        resident_field_binding_bytes: raw.resident_field_binding_bytes,
        resident_state_bytes: raw.resident_state_bytes,
        descriptor_upload_count: raw.descriptor_upload_count,
        state_upload_count: raw.state_upload_count,
        state_download_count: raw.state_download_count,
        advance_call_count: raw.advance_call_count,
        kernel_launch_count: raw.kernel_launch_count,
        event_download_count: raw.event_download_count,
        trace_download_count: raw.trace_download_count,
        trajectory_stride,
        phasor_field_precision,
        phasor_map_infos,
    })
}

fn decode_status(value: u32) -> Result<NativeTransportParticleStatusV2, SimulationError> {
    match value {
        STATUS_ACTIVE => Ok(NativeTransportParticleStatusV2::Active),
        STATUS_APERTURE_ABSORBED => Ok(NativeTransportParticleStatusV2::ApertureAbsorbed),
        STATUS_DOMAIN_EXITED => Ok(NativeTransportParticleStatusV2::DomainExited),
        STATUS_TIME_LIMIT => Ok(NativeTransportParticleStatusV2::TimeLimit),
        _ => Err(backend("particle status enum was invalid")),
    }
}
fn decode_session_state(value: u32) -> Result<NativeTransportSessionV2State, SimulationError> {
    match value {
        0 => Ok(NativeTransportSessionV2State::Ready),
        1 => Ok(NativeTransportSessionV2State::Active),
        2 => Ok(NativeTransportSessionV2State::Completed),
        3 => Ok(NativeTransportSessionV2State::Failed),
        _ => Err(backend("session state enum was invalid")),
    }
}
fn decode_direction(value: i32) -> Result<NativeTransportCrossingDirectionV2, SimulationError> {
    match value {
        1 => Ok(NativeTransportCrossingDirectionV2::PositiveNormal),
        -1 => Ok(NativeTransportCrossingDirectionV2::NegativeNormal),
        0 => Ok(NativeTransportCrossingDirectionV2::Tangential),
        _ => Err(backend("crossing direction enum was invalid")),
    }
}
fn decode_outcome(value: u32) -> Result<NativeTransportApertureOutcomeV2, SimulationError> {
    match value {
        0 => Ok(NativeTransportApertureOutcomeV2::Transmitted),
        1 => Ok(NativeTransportApertureOutcomeV2::Blocked),
        _ => Err(backend("aperture outcome enum was invalid")),
    }
}
fn decode_aperture_policy(value: u32) -> Result<NativeTransportAperturePolicyV2, SimulationError> {
    match value {
        0 => Ok(NativeTransportAperturePolicyV2::Absorb),
        1 => Ok(NativeTransportAperturePolicyV2::RecordAndAbsorb),
        _ => Err(backend("aperture policy enum was invalid")),
    }
}
fn decode_domain_policy(
    value: u32,
) -> Result<NativeTransportTrackingDomainPolicyV2, SimulationError> {
    match value {
        0 => Ok(NativeTransportTrackingDomainPolicyV2::Terminate),
        1 => Ok(NativeTransportTrackingDomainPolicyV2::RecordExitAndRemove),
        _ => Err(backend("domain policy enum was invalid")),
    }
}
fn decode_reason(value: u32) -> Result<Option<AbsoluteTimeLimitReasonV1>, SimulationError> {
    match value {
        LIMIT_NONE => Ok(None),
        LIMIT_ABSOLUTE_STOP => Ok(Some(AbsoluteTimeLimitReasonV1::AbsoluteStop)),
        LIMIT_MAXIMUM_STEPS => Ok(Some(AbsoluteTimeLimitReasonV1::MaximumRelativeSteps)),
        _ => Err(backend("time-limit reason enum was invalid")),
    }
}
fn none_reason(value: u32) -> Result<ReasonValue, SimulationError> {
    if value == LIMIT_NONE {
        Ok(ReasonValue::None)
    } else {
        Err(backend("non-time-limit event carried a time-limit reason"))
    }
}
fn checked_index(value: u64, len: usize, label: &str) -> Result<usize, SimulationError> {
    let value = usize_from(value, label)?;
    if value < len {
        Ok(value)
    } else {
        Err(backend("event descriptor index was out of range"))
    }
}
fn integrator_code(value: Integrator) -> u32 {
    match value {
        Integrator::Boris => 0,
        Integrator::HigueraCary => 1,
    }
}
fn flatten_rotation(value: [[f64; 3]; 3]) -> [f64; 9] {
    std::array::from_fn(|index| value[index / 3][index % 3])
}
fn finite_slice(values: &[f64]) -> bool {
    values.iter().all(|value| value.is_finite())
}
fn valid_call_status(value: TimeCallStatusRawV1) -> bool {
    value.primary_cuda_error == 0
        && value.cleanup_cuda_error == 0
        && value.reserved_zero == 0
        && value.phase <= 3
}
fn validate_failure(value: TimeFailureRawV1) -> Result<(), SimulationError> {
    if value.present > 1
        || value.present == 0
            && (value.kind != 0
                || value.stage != 0
                || value.phasor_failure_kind != 0
                || value.relative_step != 0
                || value.particle_index != 0
                || value.field_term_index != 0
                || value.static_opcode_index != 0)
        || value.present == 1 && (!(1..=6).contains(&value.kind) || value.stage > 5)
    {
        Err(backend("CUDA failure payload was invalid"))
    } else {
        Ok(())
    }
}
fn numerical_failure(value: TimeFailureRawV1) -> SimulationError {
    SimulationError::NumericalFailure(format!(
        "CUDA time transport numerical failure: kind {}, stage {}, relative step {}, particle {}",
        value.kind, value.stage, value.relative_step, value.particle_index
    ))
}
fn creation_failure(
    code: i32,
    status: TimeCallStatusRawV1,
    failure: TimeFailureRawV1,
) -> SimulationError {
    // A numerical failure can coexist with a runtime error during cleanup.
    // Preserve the runtime/cleanup diagnostics instead of hiding them behind
    // the numerical payload when the consuming native constructor fails.
    if code != 0 || !valid_call_status(status) {
        raw_failure("create", code, status, failure)
    } else if let Err(error) = validate_failure(failure) {
        error
    } else if failure.present != 0 {
        numerical_failure(failure)
    } else {
        raw_failure("create", code, status, failure)
    }
}
fn raw_failure(
    operation: &str,
    code: i32,
    status: TimeCallStatusRawV1,
    failure: TimeFailureRawV1,
) -> SimulationError {
    SimulationError::BackendFailure(format!("CUDA time transport {operation} failed (status {code}, phase {}, primary {}, cleanup {}, failure present {})", status.phase, status.primary_cuda_error, status.cleanup_cuda_error, failure.present))
}
fn invalid(message: &str) -> SimulationError {
    SimulationError::InvalidInput(format!("CUDA time transport: {message}"))
}
fn backend(message: &str) -> SimulationError {
    SimulationError::BackendFailure(format!("CUDA time transport: {message}"))
}
fn allocation(error: std::collections::TryReserveError) -> SimulationError {
    backend(&format!("host allocation failed: {error}"))
}
fn usize_from(value: u64, label: &str) -> Result<usize, SimulationError> {
    usize::try_from(value).map_err(|_| backend(&format!("{label} exceeds usize")))
}
fn zeros(count: usize) -> Result<Vec<f64>, SimulationError> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(count)
        .map_err(|error| backend(&format!("host allocation failed: {error}")))?;
    result.resize(count, 0.0);
    Ok(result)
}
fn zeros_u32(count: usize) -> Result<Vec<u32>, SimulationError> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(count)
        .map_err(|error| backend(&format!("host allocation failed: {error}")))?;
    result.resize(count, 0);
    Ok(result)
}
fn vec_default<T: Default + Clone>(count: usize) -> Result<Vec<T>, SimulationError> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(count)
        .map_err(|error| backend(&format!("host allocation failed: {error}")))?;
    result.resize(count, T::default());
    Ok(result)
}
fn push<T>(values: &mut Vec<T>, value: T) -> Result<(), SimulationError> {
    values
        .try_reserve(1)
        .map_err(|error| backend(&format!("host allocation failed: {error}")))?;
    values.push(value);
    Ok(())
}
fn consume_close(handle: NonNull<c_void>) {
    let mut status = TimeCallStatusRawV1::default();
    unsafe {
        let _ = tembeam_cuda_time_transport_close_v1(handle.as_ptr(), &mut status);
    }
}
fn close_checked(handle: NonNull<c_void>) -> Result<(), SimulationError> {
    let mut status = TimeCallStatusRawV1::default();
    let code = unsafe { tembeam_cuda_time_transport_close_v1(handle.as_ptr(), &mut status) };
    if code != 0 || !valid_call_status(status) {
        Err(raw_failure(
            "close",
            code,
            status,
            TimeFailureRawV1::default(),
        ))
    } else {
        Ok(())
    }
}

fn encode_plane(plane: &NativeTransportObservationPlane) -> ResidentCudaPlaneV1 {
    ResidentCudaPlaneV1 {
        origin_m: plane.origin_m,
        tangent_u: plane.u_axis,
        tangent_v: plane.v_axis,
        normal: plane.normal,
        half_extent_m: plane.half_extent_m,
    }
}
fn encode_aperture(
    aperture: &crate::transport_session_v2::NativeTransportApertureV2,
) -> ResidentCudaApertureV2 {
    let (shape, opening_m) = match aperture.shape {
        NativeTransportApertureShapeV2::Circular { radius_m } => {
            (RESIDENT_CUDA_APERTURE_SHAPE_CIRCULAR_V2, [radius_m, 0.0])
        }
        NativeTransportApertureShapeV2::Rectangular { half_extent_m } => {
            (RESIDENT_CUDA_APERTURE_SHAPE_RECTANGULAR_V2, half_extent_m)
        }
        NativeTransportApertureShapeV2::Annular {
            inner_radius_m,
            outer_radius_m,
        } => (
            RESIDENT_CUDA_APERTURE_SHAPE_ANNULAR_V2,
            [inner_radius_m, outer_radius_m],
        ),
    };
    ResidentCudaApertureV2 {
        origin_m: aperture.origin_m,
        tangent_u: aperture.u_axis,
        tangent_v: aperture.v_axis,
        normal: aperture.normal,
        shape,
        policy: match aperture.policy {
            NativeTransportAperturePolicyV2::Absorb => RESIDENT_CUDA_APERTURE_POLICY_ABSORB_V2,
            NativeTransportAperturePolicyV2::RecordAndAbsorb => {
                RESIDENT_CUDA_APERTURE_POLICY_RECORD_AND_ABSORB_V2
            }
        },
        opening_m,
    }
}
fn encode_domain(
    domain: &crate::transport_session_v2::NativeTransportTrackingDomainV2,
) -> ResidentCudaTrackingDomainV2 {
    let policy = match domain.policy {
        NativeTransportTrackingDomainPolicyV2::Terminate => {
            RESIDENT_CUDA_DOMAIN_POLICY_TERMINATE_V2
        }
        NativeTransportTrackingDomainPolicyV2::RecordExitAndRemove => {
            RESIDENT_CUDA_DOMAIN_POLICY_RECORD_EXIT_AND_REMOVE_V2
        }
    };
    match domain.shape {
        NativeTransportTrackingDomainShapeV2::AxisAlignedBox {
            minimum_m,
            maximum_m,
        } => ResidentCudaTrackingDomainV2 {
            minimum_m,
            maximum_m,
            center_transverse_m: [0.0; 2],
            axial_min_m: 0.0,
            axial_max_m: 0.0,
            radius_m: 0.0,
            kind: RESIDENT_CUDA_DOMAIN_AABB_V2,
            axis: 0,
            policy,
            reserved: 0,
        },
        NativeTransportTrackingDomainShapeV2::Cylinder {
            axis,
            axial_min_m,
            axial_max_m,
            radius_m,
            center_transverse_m,
        } => ResidentCudaTrackingDomainV2 {
            minimum_m: [0.0; 3],
            maximum_m: [0.0; 3],
            center_transverse_m,
            axial_min_m,
            axial_max_m,
            radius_m,
            kind: RESIDENT_CUDA_DOMAIN_CYLINDER_V2,
            axis: match axis {
                NativeTransportTrackingDomainAxisV2::X => 0,
                NativeTransportTrackingDomainAxisV2::Y => 1,
                NativeTransportTrackingDomainAxisV2::Z => 2,
            },
            policy,
            reserved: 0,
        },
    }
}
