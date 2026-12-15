use std::ffi::{c_char, c_double, c_float, c_int, c_void, CStr};

use crate::core::{
    capture_diagnostic_inputs, checked_f32, checked_nonzero_f32, finish_diagnostics,
    finish_diagnostics_with_work, quantize_uniform_fields_to_f32, validate_inputs, Backend,
    GlaserMagneticField, Integrator, ParticleBatch, Precision, RunMetadata, SimulationConfig,
    SimulationError, SimulationOutcome, UniformFields,
};
use crate::map::{validate_remainder, F32Map, RectilinearFieldMap};
use crate::program::StaticFieldProgram;
use crate::program_v2::{StaticFieldProgramV2, StaticFieldTermV2};
use crate::program_v3::{
    StaticFieldProgramV3, StaticFieldTermV3, STATIC_FIELD_PROGRAM_V3_MAX_OPCODE_COUNT,
};

const V2_KIND_UNIFORM: u32 = 0;
const V2_KIND_GLASER: u32 = 1;
const V2_KIND_GAP: u32 = 2;
const V2_KIND_MULTIPOLE: u32 = 3;
const V2_MAX_OPCODE_COUNT: usize = (1 << 20) - 1;
const V3_KIND_RECTILINEAR_MAP: u32 = 4;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CudaStaticOpcodeV2 {
    kind: u32,
    typed_index: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct CudaStaticUniformF64 {
    electric: [c_double; 3],
    magnetic: [c_double; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct CudaStaticUniformF32 {
    electric: [c_float; 3],
    magnetic: [c_float; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct CudaStaticGapF64 {
    axis: u32,
    reserved_u32: u32,
    center: [c_double; 3],
    gap_length: c_double,
    gap_voltage: c_double,
    validity_radius: c_double,
    reserved_f64: c_double,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct CudaStaticGapF32 {
    axis: u32,
    reserved_u32: u32,
    center: [c_float; 3],
    gap_length: c_float,
    gap_voltage: c_float,
    reserved_padding: u32,
    validity_center: [c_double; 3],
    validity_radius: c_double,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct CudaStaticMultipoleF64 {
    order: u32,
    reserved_u32: u32,
    strength: c_double,
    center: [c_double; 3],
    orientation_cos: c_double,
    orientation_sin: c_double,
    validity_radius: c_double,
    validity_z_min: c_double,
    validity_z_max: c_double,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct CudaStaticMultipoleF32 {
    order: u32,
    reserved_u32: u32,
    strength: c_float,
    center: [c_float; 3],
    orientation_cos: c_float,
    orientation_sin: c_float,
    validity_center: [c_double; 3],
    validity_orientation_cos: c_double,
    validity_orientation_sin: c_double,
    validity_radius: c_double,
    validity_z_min: c_double,
    validity_z_max: c_double,
}

#[repr(C)]
struct CudaStaticProgramV2F64View {
    opcodes: *const CudaStaticOpcodeV2,
    opcode_count: usize,
    uniforms: *const CudaStaticUniformF64,
    uniform_count: usize,
    glasers: *const CudaStaticGlaserF64,
    glaser_count: usize,
    gaps: *const CudaStaticGapF64,
    gap_count: usize,
    multipoles: *const CudaStaticMultipoleF64,
    multipole_count: usize,
}

#[repr(C)]
struct CudaStaticProgramV2F32View {
    opcodes: *const CudaStaticOpcodeV2,
    opcode_count: usize,
    uniforms: *const CudaStaticUniformF32,
    uniform_count: usize,
    glasers: *const CudaStaticGlaserF32,
    glaser_count: usize,
    gaps: *const CudaStaticGapF32,
    gap_count: usize,
    multipoles: *const CudaStaticMultipoleF32,
    multipole_count: usize,
}

/// Canonical immutable ABI-v3 map descriptor. Offsets count scalars in the
/// corresponding packed arena; field components are Ex/Ey/Ez/Bx/By/Bz.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
struct CudaRectilinearMapV3 {
    x_offset: u64,
    y_offset: u64,
    z_offset: u64,
    field_offset: u64,
    nx: u64,
    ny: u64,
    nz: u64,
    out_of_bounds_policy: u32,
    reserved_zero: u32,
    bounds: [c_double; 6],
}

/// Binary64-state v3 view. `map_axes` and `map_fields` address binary64
/// scalars for FP64 or binary32 scalars for mixed-field execution; the
/// separate call argument fixes that interpretation before launch.
#[repr(C)]
struct CudaStaticProgramV3F64View {
    opcodes: *const CudaStaticOpcodeV2,
    opcode_count: usize,
    uniforms: *const CudaStaticUniformF64,
    uniform_count: usize,
    glasers: *const CudaStaticGlaserF64,
    glaser_count: usize,
    gaps: *const CudaStaticGapF64,
    gap_count: usize,
    multipoles: *const CudaStaticMultipoleF64,
    multipole_count: usize,
    maps: *const CudaRectilinearMapV3,
    map_count: usize,
    map_axes: *const c_void,
    map_axis_scalar_count: usize,
    map_fields: *const c_void,
    map_field_scalar_count: usize,
}

#[repr(C)]
struct CudaStaticProgramV3F32View {
    opcodes: *const CudaStaticOpcodeV2,
    opcode_count: usize,
    uniforms: *const CudaStaticUniformF32,
    uniform_count: usize,
    glasers: *const CudaStaticGlaserF32,
    glaser_count: usize,
    gaps: *const CudaStaticGapF32,
    gap_count: usize,
    multipoles: *const CudaStaticMultipoleF32,
    multipole_count: usize,
    maps: *const CudaRectilinearMapV3,
    map_count: usize,
    map_axes: *const c_float,
    map_axis_scalar_count: usize,
    map_fields: *const c_float,
    map_field_scalar_count: usize,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
struct CudaPreparedV2CallStatus {
    primary_cuda_error: i32,
    cleanup_cuda_error: i32,
    phase: u32,
    reserved: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct PreparedCudaStaticProgramV2Info {
    pub contract_version: u32,
    pub descriptor_precision: u32,
    pub device_index: i32,
    pub reserved: u32,
    pub opcode_count: usize,
    pub uniform_count: usize,
    pub glaser_count: usize,
    pub gap_count: usize,
    pub multipole_count: usize,
    pub descriptor_resident_bytes: usize,
    pub workspace_capacity: usize,
    pub descriptor_upload_count: u64,
    pub invocation_count: u64,
    pub workspace_growth_count: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PreparedCudaStaticProgramV3Info {
    pub contract_version: u32,
    pub state_precision: u32,
    pub device_index: i32,
    pub map_precision: u32,
    pub opcode_count: usize,
    pub uniform_count: usize,
    pub glaser_count: usize,
    pub gap_count: usize,
    pub multipole_count: usize,
    pub map_count: usize,
    pub descriptor_resident_bytes: usize,
    pub map_descriptor_bytes: usize,
    pub map_axis_bytes: usize,
    pub map_field_bytes: usize,
    pub workspace_capacity: usize,
    pub descriptor_upload_count: u64,
    pub map_upload_count: u64,
    pub invocation_count: u64,
    pub workspace_growth_count: u64,
}

/// Telemetry for particle state owned by a prepared CUDA ABI-v3 program.
/// Descriptor and map-residency counters remain available through
/// [`PreparedCudaStaticFieldProgramV3::info`].
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ResidentCudaStaticProgramV3Info {
    pub contract_version: u32,
    pub state_precision: u32,
    pub device_index: i32,
    pub state_loaded: u32,
    pub particle_count: usize,
    pub workspace_capacity: usize,
    pub resident_state_bytes: usize,
    pub state_upload_count: u64,
    pub state_download_count: u64,
    pub advance_call_count: u64,
    pub completed_steps: u64,
}

/// Telemetry for one resident FP64 direct-Coulomb/static-program coupling.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct DirectCoulombStaticCudaInfoV1 {
    pub contract_version: u64,
    pub force_evaluation_count: u64,
    pub kernel_launch_count: u64,
    pub per_step_host_transfer_count: u64,
    pub resident_force_bytes: u64,
    pub resident_diagnostic_bytes: u64,
    pub terminal_diagnostic_download_count: u64,
    pub direct_failure_key: u64,
    pub external_failure_key: u64,
    pub failure_step: u64,
    pub minimum_pair_separation_m: f64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
struct CoupledCudaU128 {
    low: u64,
    high: u64,
}

impl CoupledCudaU128 {
    fn value(self) -> u128 {
        u128::from(self.low) | (u128::from(self.high) << 64)
    }
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct CoupledDirectFailure {
    present: u32,
    stage: u32,
    step_index: u64,
    first_index: u64,
    second_index: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct CoupledExternalFailure {
    present: u32,
    kind: u32,
    stage: u32,
    reserved_zero: u32,
    step_index: u64,
    particle_index: u64,
    opcode_index: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
struct DirectCoulombStaticCudaInfoV2 {
    contract_version: u64,
    force_evaluation_count: CoupledCudaU128,
    kernel_launch_count: CoupledCudaU128,
    per_step_host_transfer_count: u64,
    resident_force_bytes: u64,
    resident_diagnostic_bytes: u64,
    terminal_diagnostic_download_count: u64,
    direct_failure: CoupledDirectFailure,
    external_failure: CoupledExternalFailure,
    minimum_pair_separation_m: f64,
}

impl DirectCoulombStaticCudaInfoV2 {
    fn validate_and_decode(
        self,
        count: usize,
        step_base: u64,
        steps: u64,
        opcode_count: usize,
    ) -> Result<DirectCoulombStaticCudaInfoV1, SimulationError> {
        let invalid = || {
            SimulationError::BackendFailure(
                "direct Coulomb/static-program CUDA returned invalid full-width telemetry"
                    .to_owned(),
            )
        };
        let end_step = step_base.checked_add(steps).ok_or_else(invalid)?;
        if self.contract_version != 2
            || self.force_evaluation_count.value() != u128::from(steps) + 1
            || self.kernel_launch_count.value() != 3 * u128::from(steps) + 1
            || self.per_step_host_transfer_count != 0
            || u128::from(self.resident_force_bytes) != count as u128 * 24
            || u128::from(self.resident_diagnostic_bytes) != count as u128 * 56 + 12
        {
            return Err(invalid());
        }
        let direct = self.direct_failure;
        let external = self.external_failure;
        let direct_present = match direct.present {
            0 if direct == CoupledDirectFailure::default() => false,
            1 if direct.stage <= 3
                && direct.step_index >= step_base
                && direct.step_index < end_step
                && (direct.stage != 0 || direct.step_index == step_base)
                && direct.first_index < count as u64
                && direct.second_index < count as u64 =>
            {
                true
            }
            _ => return Err(invalid()),
        };
        let external_present = match external.present {
            0 if external == CoupledExternalFailure::default() => false,
            1 if external.kind == 0
                && external.reserved_zero == 0
                && external.stage <= 3
                && external.step_index >= step_base
                && external.step_index < end_step
                && external.particle_index < count as u64
                && (external.opcode_index < opcode_count as u64
                    || external.opcode_index == (1_u64 << 20) - 1) =>
            {
                true
            }
            _ => return Err(invalid()),
        };
        if direct_present || external_present {
            // Mirrors TEMBEAM_STATIC_FAILURE_STAGING_COUNT in the CUDA
            // contract header; each chunk is one completed D2H copy.
            let external_chunks = if external_present {
                1 + (count as u64 - 1) / 4096
            } else {
                0
            };
            if self.terminal_diagnostic_download_count
                != 2 + u64::from(direct_present) + external_chunks
            {
                return Err(invalid());
            }
            // Coupling chronology: initial force, self half-kick, external
            // full transport, updated force, final self half-kick.
            let direct_phase = match direct.stage {
                0 => 0,
                1 => 1,
                2 => 3,
                _ => 4,
            };
            if external_present
                && (!direct_present || (external.step_index, 2) < (direct.step_index, direct_phase))
            {
                return Err(SimulationError::NumericalFailure(format!(
                    "direct Coulomb/static-program CUDA failed at coupled step {}, external stage {}, particle {}, opcode {}",
                    external.step_index, external.stage, external.particle_index, external.opcode_index,
                )));
            }
            let stage = [
                "initial_force",
                "self_half_kick",
                "updated_force",
                "final_kick",
            ][direct.stage as usize];
            return Err(SimulationError::NumericalFailure(format!(
                "direct Coulomb/static-program CUDA failed at coupled step {}, {stage}, pair ({}, {})",
                direct.step_index, direct.first_index, direct.second_index,
            )));
        }
        if self.terminal_diagnostic_download_count != 3
            || (count == 1 && self.minimum_pair_separation_m != f64::INFINITY)
            || (count > 1
                && (!self.minimum_pair_separation_m.is_finite()
                    || self.minimum_pair_separation_m < 0.0))
        {
            return Err(invalid());
        }
        Ok(DirectCoulombStaticCudaInfoV1 {
            contract_version: 1,
            force_evaluation_count: u64::try_from(self.force_evaluation_count.value())
                .map_err(|_| invalid())?,
            kernel_launch_count: u64::try_from(self.kernel_launch_count.value())
                .map_err(|_| invalid())?,
            per_step_host_transfer_count: 0,
            resident_force_bytes: self.resident_force_bytes,
            resident_diagnostic_bytes: self.resident_diagnostic_bytes,
            terminal_diagnostic_download_count: self.terminal_diagnostic_download_count,
            direct_failure_key: u64::MAX,
            external_failure_key: u64::MAX,
            failure_step: u64::MAX,
            minimum_pair_separation_m: self.minimum_pair_separation_m,
        })
    }
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResidentCudaStaticProgramV2Info {
    pub contract_version: u32,
    pub state_precision: u32,
    pub device_index: i32,
    pub state_loaded: u32,
    pub particle_count: usize,
    pub workspace_capacity: usize,
    pub resident_state_bytes: usize,
    pub state_upload_count: u64,
    pub state_download_count: u64,
    pub advance_call_count: u64,
    pub completed_steps: u64,
}

/// Binary64 finite-plane descriptor shared by float64, mixed, and float32
/// resident CUDA sessions. The tangent basis is right-handed: `u x v = normal`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub(crate) struct ResidentCudaPlaneV1 {
    pub origin_m: [f64; 3],
    pub tangent_u: [f64; 3],
    pub tangent_v: [f64; 3],
    pub normal: [f64; 3],
    pub half_extent_m: [f64; 2],
}

/// Raw device-appended plane event. Atomic append order is not contractual;
/// `download_resident_plane_events` returns these in deterministic step order.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub(crate) struct ResidentCudaPlaneEventV1 {
    pub particle_index: u64,
    pub plane_index: u64,
    /// Zero-based accepted resident step containing the crossing.
    pub step_index: u64,
    /// `1` is negative-to-positive normal direction, `-1` the reverse.
    pub direction: i32,
    reserved: u32,
    pub fraction: f64,
    pub position_m: [f64; 3],
    pub momentum_kg_m_s: [f64; 3],
    pub local_position_m: [f64; 3],
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResidentCudaEventV1Info {
    pub contract_version: u32,
    pub state_precision: u32,
    pub device_index: i32,
    pub configured: u32,
    pub plane_count: usize,
    pub event_capacity: usize,
    pub event_count: usize,
    pub resident_event_bytes: usize,
    pub descriptor_upload_count: u64,
    pub event_download_count: u64,
    pub overflow_count: u64,
}

pub(crate) const RESIDENT_CUDA_APERTURE_SHAPE_CIRCULAR_V2: u32 = 0;
pub(crate) const RESIDENT_CUDA_APERTURE_SHAPE_RECTANGULAR_V2: u32 = 1;
pub(crate) const RESIDENT_CUDA_APERTURE_SHAPE_ANNULAR_V2: u32 = 2;
pub(crate) const RESIDENT_CUDA_APERTURE_POLICY_ABSORB_V2: u32 = 0;
pub(crate) const RESIDENT_CUDA_APERTURE_POLICY_RECORD_AND_ABSORB_V2: u32 = 1;
pub(crate) const RESIDENT_CUDA_PARTICLE_ACTIVE_V2: u32 = 0;
pub(crate) const RESIDENT_CUDA_PARTICLE_APERTURE_ABSORBED_V2: u32 = 1;
pub(crate) const RESIDENT_CUDA_APERTURE_INITIAL_OWNERSHIP_V2: u32 = 0;
pub(crate) const RESIDENT_CUDA_APERTURE_ACCEPTED_CHORD_V2: u32 = 1;
pub(crate) const RESIDENT_CUDA_APERTURE_TRANSMITTED_V2: u32 = 0;
pub(crate) const RESIDENT_CUDA_APERTURE_BLOCKED_V2: u32 = 1;
pub(crate) const RESIDENT_CUDA_GEOMETRY_PLANE_V2: u32 = 0;
pub(crate) const RESIDENT_CUDA_GEOMETRY_APERTURE_V2: u32 = 1;
pub(crate) const RESIDENT_CUDA_GEOMETRY_DOMAIN_V2: u32 = 2;
pub(crate) const RESIDENT_CUDA_DOMAIN_AABB_V2: u32 = 0;
pub(crate) const RESIDENT_CUDA_DOMAIN_CYLINDER_V2: u32 = 1;
pub(crate) const RESIDENT_CUDA_DOMAIN_POLICY_TERMINATE_V2: u32 = 0;
pub(crate) const RESIDENT_CUDA_DOMAIN_POLICY_RECORD_EXIT_AND_REMOVE_V2: u32 = 1;
pub(crate) const RESIDENT_CUDA_PARTICLE_DOMAIN_EXIT_V2: u32 = 2;
pub(crate) const RESIDENT_CUDA_DOMAIN_EXITED_V2: u32 = 2;

/// Versioned binary64 zero-thickness aperture descriptor. `opening_m` is
/// radius/zero, half-u/half-v, or inner/outer radius according to `shape`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub(crate) struct ResidentCudaApertureV2 {
    pub origin_m: [f64; 3],
    pub tangent_u: [f64; 3],
    pub tangent_v: [f64; 3],
    pub normal: [f64; 3],
    pub shape: u32,
    pub policy: u32,
    pub opening_m: [f64; 2],
}

/// Binary64 tracking domain matching the public global AABB / finite
/// global-axis cylinder coordinate convention. Unused fields are finite zero.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub(crate) struct ResidentCudaTrackingDomainV2 {
    pub minimum_m: [f64; 3],
    pub maximum_m: [f64; 3],
    pub center_transverse_m: [f64; 2],
    pub axial_min_m: f64,
    pub axial_max_m: f64,
    pub radius_m: f64,
    pub kind: u32,
    pub axis: u32,
    pub policy: u32,
    pub(crate) reserved: u32,
}

/// Tagged device-appended event shared by every v2 geometry kind.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub(crate) struct ResidentCudaGeometryEventV2 {
    pub particle_index: u64,
    pub descriptor_index: u64,
    pub step_index: u64,
    pub kind: u32,
    pub localization: u32,
    pub direction: i32,
    pub outcome: u32,
    pub policy: u32,
    reserved: u32,
    pub fraction: f64,
    pub position_m: [f64; 3],
    pub momentum_kg_m_s: [f64; 3],
    pub local_position_m: [f64; 3],
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub(crate) struct ResidentCudaGeometryParticleStatusV2 {
    pub status: u32,
    pub terminal_kind: u32,
    pub descriptor_index: u64,
    pub step_index: u64,
    pub fraction: f64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResidentCudaGeometryV2Info {
    pub contract_version: u32,
    pub state_precision: u32,
    pub device_index: i32,
    pub configured: u32,
    pub plane_count: usize,
    pub aperture_count: usize,
    pub domain_count: usize,
    pub event_capacity: usize,
    pub event_count: usize,
    pub particle_count: usize,
    pub resident_geometry_bytes: usize,
    pub resident_conservation_bytes: usize,
    pub descriptor_upload_count: u64,
    pub event_download_count: u64,
    pub event_record_download_count: u64,
    pub event_download_bytes: u64,
    pub status_download_count: u64,
    pub status_record_download_count: u64,
    pub status_download_bytes: u64,
    pub conservation_download_count: u64,
    pub overflow_count: u64,
    pub active_count: u64,
    pub absorbed_count: u64,
    pub exited_count: u64,
    pub last_terminal_step: u64,
    pub failed: u32,
    pub failure_kind: u32,
    pub failure_particle: u64,
    pub failure_step: u64,
    pub failure_opcode: u64,
    pub conservation_tracked: u32,
    pub reserved: u32,
}

#[derive(Debug)]
struct EncodedStaticProgramV2F64 {
    opcodes: Vec<CudaStaticOpcodeV2>,
    uniforms: Vec<CudaStaticUniformF64>,
    glasers: Vec<CudaStaticGlaserF64>,
    gaps: Vec<CudaStaticGapF64>,
    multipoles: Vec<CudaStaticMultipoleF64>,
}

impl EncodedStaticProgramV2F64 {
    fn view(&self) -> CudaStaticProgramV2F64View {
        CudaStaticProgramV2F64View {
            opcodes: self.opcodes.as_ptr(),
            opcode_count: self.opcodes.len(),
            uniforms: if self.uniforms.is_empty() {
                std::ptr::null()
            } else {
                self.uniforms.as_ptr()
            },
            uniform_count: self.uniforms.len(),
            glasers: if self.glasers.is_empty() {
                std::ptr::null()
            } else {
                self.glasers.as_ptr()
            },
            glaser_count: self.glasers.len(),
            gaps: if self.gaps.is_empty() {
                std::ptr::null()
            } else {
                self.gaps.as_ptr()
            },
            gap_count: self.gaps.len(),
            multipoles: if self.multipoles.is_empty() {
                std::ptr::null()
            } else {
                self.multipoles.as_ptr()
            },
            multipole_count: self.multipoles.len(),
        }
    }
}

#[derive(Debug)]
struct EncodedStaticProgramV2F32 {
    opcodes: Vec<CudaStaticOpcodeV2>,
    uniforms: Vec<CudaStaticUniformF32>,
    glasers: Vec<CudaStaticGlaserF32>,
    gaps: Vec<CudaStaticGapF32>,
    multipoles: Vec<CudaStaticMultipoleF32>,
}

impl EncodedStaticProgramV2F32 {
    fn view(&self) -> CudaStaticProgramV2F32View {
        CudaStaticProgramV2F32View {
            opcodes: self.opcodes.as_ptr(),
            opcode_count: self.opcodes.len(),
            uniforms: if self.uniforms.is_empty() {
                std::ptr::null()
            } else {
                self.uniforms.as_ptr()
            },
            uniform_count: self.uniforms.len(),
            glasers: if self.glasers.is_empty() {
                std::ptr::null()
            } else {
                self.glasers.as_ptr()
            },
            glaser_count: self.glasers.len(),
            gaps: if self.gaps.is_empty() {
                std::ptr::null()
            } else {
                self.gaps.as_ptr()
            },
            gap_count: self.gaps.len(),
            multipoles: if self.multipoles.is_empty() {
                std::ptr::null()
            } else {
                self.multipoles.as_ptr()
            },
            multipole_count: self.multipoles.len(),
        }
    }
}

#[derive(Debug)]
enum EncodedMapScalarsV3F64State {
    Float64 {
        axes: Vec<c_double>,
        fields: Vec<c_double>,
    },
    Float32 {
        axes: Vec<c_float>,
        fields: Vec<c_float>,
    },
}

impl EncodedMapScalarsV3F64State {
    fn axis_pointer(&self) -> *const c_void {
        match self {
            Self::Float64 { axes, .. } if !axes.is_empty() => axes.as_ptr().cast(),
            Self::Float32 { axes, .. } if !axes.is_empty() => axes.as_ptr().cast(),
            _ => std::ptr::null(),
        }
    }

    fn field_pointer(&self) -> *const c_void {
        match self {
            Self::Float64 { fields, .. } if !fields.is_empty() => fields.as_ptr().cast(),
            Self::Float32 { fields, .. } if !fields.is_empty() => fields.as_ptr().cast(),
            _ => std::ptr::null(),
        }
    }

    fn axis_scalar_count(&self) -> usize {
        match self {
            Self::Float64 { axes, .. } => axes.len(),
            Self::Float32 { axes, .. } => axes.len(),
        }
    }

    fn field_scalar_count(&self) -> usize {
        match self {
            Self::Float64 { fields, .. } => fields.len(),
            Self::Float32 { fields, .. } => fields.len(),
        }
    }
}

#[derive(Debug)]
struct EncodedStaticProgramV3F64 {
    opcodes: Vec<CudaStaticOpcodeV2>,
    uniforms: Vec<CudaStaticUniformF64>,
    glasers: Vec<CudaStaticGlaserF64>,
    gaps: Vec<CudaStaticGapF64>,
    multipoles: Vec<CudaStaticMultipoleF64>,
    maps: Vec<CudaRectilinearMapV3>,
    map_scalars: EncodedMapScalarsV3F64State,
}

impl EncodedStaticProgramV3F64 {
    fn view(&self) -> CudaStaticProgramV3F64View {
        CudaStaticProgramV3F64View {
            opcodes: self.opcodes.as_ptr(),
            opcode_count: self.opcodes.len(),
            uniforms: if self.uniforms.is_empty() {
                std::ptr::null()
            } else {
                self.uniforms.as_ptr()
            },
            uniform_count: self.uniforms.len(),
            glasers: if self.glasers.is_empty() {
                std::ptr::null()
            } else {
                self.glasers.as_ptr()
            },
            glaser_count: self.glasers.len(),
            gaps: if self.gaps.is_empty() {
                std::ptr::null()
            } else {
                self.gaps.as_ptr()
            },
            gap_count: self.gaps.len(),
            multipoles: if self.multipoles.is_empty() {
                std::ptr::null()
            } else {
                self.multipoles.as_ptr()
            },
            multipole_count: self.multipoles.len(),
            maps: if self.maps.is_empty() {
                std::ptr::null()
            } else {
                self.maps.as_ptr()
            },
            map_count: self.maps.len(),
            map_axes: self.map_scalars.axis_pointer(),
            map_axis_scalar_count: self.map_scalars.axis_scalar_count(),
            map_fields: self.map_scalars.field_pointer(),
            map_field_scalar_count: self.map_scalars.field_scalar_count(),
        }
    }
}

#[derive(Debug)]
struct EncodedStaticProgramV3F32 {
    opcodes: Vec<CudaStaticOpcodeV2>,
    uniforms: Vec<CudaStaticUniformF32>,
    glasers: Vec<CudaStaticGlaserF32>,
    gaps: Vec<CudaStaticGapF32>,
    multipoles: Vec<CudaStaticMultipoleF32>,
    maps: Vec<CudaRectilinearMapV3>,
    map_axes: Vec<c_float>,
    map_fields: Vec<c_float>,
}

impl EncodedStaticProgramV3F32 {
    fn view(&self) -> CudaStaticProgramV3F32View {
        CudaStaticProgramV3F32View {
            opcodes: self.opcodes.as_ptr(),
            opcode_count: self.opcodes.len(),
            uniforms: if self.uniforms.is_empty() {
                std::ptr::null()
            } else {
                self.uniforms.as_ptr()
            },
            uniform_count: self.uniforms.len(),
            glasers: if self.glasers.is_empty() {
                std::ptr::null()
            } else {
                self.glasers.as_ptr()
            },
            glaser_count: self.glasers.len(),
            gaps: if self.gaps.is_empty() {
                std::ptr::null()
            } else {
                self.gaps.as_ptr()
            },
            gap_count: self.gaps.len(),
            multipoles: if self.multipoles.is_empty() {
                std::ptr::null()
            } else {
                self.multipoles.as_ptr()
            },
            multipole_count: self.multipoles.len(),
            maps: if self.maps.is_empty() {
                std::ptr::null()
            } else {
                self.maps.as_ptr()
            },
            map_count: self.maps.len(),
            map_axes: if self.map_axes.is_empty() {
                std::ptr::null()
            } else {
                self.map_axes.as_ptr()
            },
            map_axis_scalar_count: self.map_axes.len(),
            map_fields: if self.map_fields.is_empty() {
                std::ptr::null()
            } else {
                self.map_fields.as_ptr()
            },
            map_field_scalar_count: self.map_fields.len(),
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct CudaStaticGlaserF64 {
    peak_magnetic: c_double,
    center_x: c_double,
    center_y: c_double,
    center_z: c_double,
    characteristic_length: c_double,
    validity_radius: c_double,
    validity_z_min: c_double,
    validity_z_max: c_double,
}

impl From<GlaserMagneticField> for CudaStaticGlaserF64 {
    fn from(field: GlaserMagneticField) -> Self {
        Self {
            peak_magnetic: field.peak_magnetic_t,
            center_x: field.center_m[0],
            center_y: field.center_m[1],
            center_z: field.center_m[2],
            characteristic_length: field.characteristic_length_m,
            validity_radius: field.validity_radius_m,
            validity_z_min: field.validity_z_m[0],
            validity_z_max: field.validity_z_m[1],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct CudaStaticGlaserF32 {
    peak_magnetic: c_float,
    center_x: c_float,
    center_y: c_float,
    center_z: c_float,
    characteristic_length: c_float,
    validity_center_x: c_double,
    validity_center_y: c_double,
    validity_radius: c_double,
    validity_z_min: c_double,
    validity_z_max: c_double,
}

impl CudaStaticGlaserF32 {
    fn from_f64(field: GlaserMagneticField) -> Result<Self, SimulationError> {
        Ok(Self {
            peak_magnetic: checked_f32("program Glaser peak_magnetic_t", field.peak_magnetic_t)?,
            center_x: checked_f32("program Glaser center_m x", field.center_m[0])?,
            center_y: checked_f32("program Glaser center_m y", field.center_m[1])?,
            center_z: checked_f32("program Glaser center_m z", field.center_m[2])?,
            characteristic_length: checked_nonzero_f32(
                "program Glaser characteristic_length_m",
                field.characteristic_length_m,
            )?,
            validity_center_x: field.center_m[0],
            validity_center_y: field.center_m[1],
            validity_radius: field.validity_radius_m,
            validity_z_min: field.validity_z_m[0],
            validity_z_max: field.validity_z_m[1],
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CudaDeviceInfo {
    pub index: usize,
    pub name: String,
    pub compute_major: i32,
    pub compute_minor: i32,
    pub total_global_memory_bytes: usize,
}

extern "C" {
    fn tembeam_cuda_device_count(count: *mut c_int) -> c_int;
    fn tembeam_cuda_device_info(
        device_index: c_int,
        name: *mut c_char,
        name_capacity: usize,
        compute_major: *mut c_int,
        compute_minor: *mut c_int,
        total_global_memory: *mut usize,
    ) -> c_int;
    fn tembeam_cuda_run_uniform_f64(
        device_index: c_int,
        particle_count: usize,
        host_x: *mut c_double,
        host_y: *mut c_double,
        host_z: *mut c_double,
        host_px: *mut c_double,
        host_py: *mut c_double,
        host_pz: *mut c_double,
        electric_x: c_double,
        electric_y: c_double,
        electric_z: c_double,
        magnetic_x: c_double,
        magnetic_y: c_double,
        magnetic_z: c_double,
        charge_c: c_double,
        mass_kg: c_double,
        dt_s: c_double,
        step_count: u64,
        integrator: c_int,
    ) -> c_int;
    fn tembeam_cuda_run_uniform_f32(
        device_index: c_int,
        particle_count: usize,
        host_x: *mut c_float,
        host_y: *mut c_float,
        host_z: *mut c_float,
        host_px: *mut c_float,
        host_py: *mut c_float,
        host_pz: *mut c_float,
        electric_x: c_float,
        electric_y: c_float,
        electric_z: c_float,
        magnetic_x: c_float,
        magnetic_y: c_float,
        magnetic_z: c_float,
        charge_c: c_float,
        mass_kg: c_float,
        dt_s: c_float,
        step_count: u64,
        integrator: c_int,
    ) -> c_int;
    fn tembeam_cuda_run_glaser_f64(
        device_index: c_int,
        particle_count: usize,
        host_x: *mut c_double,
        host_y: *mut c_double,
        host_z: *mut c_double,
        host_px: *mut c_double,
        host_py: *mut c_double,
        host_pz: *mut c_double,
        peak_magnetic: c_double,
        center_x: c_double,
        center_y: c_double,
        center_z: c_double,
        characteristic_length: c_double,
        validity_radius: c_double,
        validity_z_min: c_double,
        validity_z_max: c_double,
        charge_c: c_double,
        mass_kg: c_double,
        dt_s: c_double,
        step_count: u64,
        integrator: c_int,
        quantize_field_to_f32: c_int,
        invalid_particle_index: *mut u64,
    ) -> c_int;
    fn tembeam_cuda_run_glaser_f32(
        device_index: c_int,
        particle_count: usize,
        host_x: *mut c_float,
        host_y: *mut c_float,
        host_z: *mut c_float,
        host_px: *mut c_float,
        host_py: *mut c_float,
        host_pz: *mut c_float,
        peak_magnetic: c_float,
        center_x: c_float,
        center_y: c_float,
        center_z: c_float,
        characteristic_length: c_float,
        validity_center_x: c_double,
        validity_center_y: c_double,
        validity_radius: c_double,
        validity_z_min: c_double,
        validity_z_max: c_double,
        charge_c: c_float,
        mass_kg: c_float,
        dt_s: c_float,
        step_count: u64,
        integrator: c_int,
        invalid_particle_index: *mut u64,
    ) -> c_int;
    fn tembeam_cuda_run_static_program_f64(
        device_index: c_int,
        particle_count: usize,
        host_x: *mut c_double,
        host_y: *mut c_double,
        host_z: *mut c_double,
        host_px: *mut c_double,
        host_py: *mut c_double,
        host_pz: *mut c_double,
        glaser_fields: *const CudaStaticGlaserF64,
        glaser_count: usize,
        uniform_electric: *const c_double,
        uniform_magnetic: *const c_double,
        charge_c: c_double,
        mass_kg: c_double,
        dt_s: c_double,
        step_count: u64,
        remainder_dt_s: c_double,
        integrator: c_int,
        mixed_fields: c_int,
        invalid_particle_index: *mut u64,
    ) -> c_int;
    fn tembeam_cuda_run_static_program_f32(
        device_index: c_int,
        particle_count: usize,
        host_x: *mut c_float,
        host_y: *mut c_float,
        host_z: *mut c_float,
        host_px: *mut c_float,
        host_py: *mut c_float,
        host_pz: *mut c_float,
        glaser_fields: *const CudaStaticGlaserF32,
        glaser_count: usize,
        uniform_electric: *const c_float,
        uniform_magnetic: *const c_float,
        charge_c: c_float,
        mass_kg: c_float,
        dt_s: c_float,
        step_count: u64,
        remainder_dt_s: c_float,
        integrator: c_int,
        invalid_particle_index: *mut u64,
    ) -> c_int;
    fn tembeam_cuda_run_static_program_v2_f64(
        device_index: c_int,
        particle_count: usize,
        host_x: *mut c_double,
        host_y: *mut c_double,
        host_z: *mut c_double,
        host_px: *mut c_double,
        host_py: *mut c_double,
        host_pz: *mut c_double,
        program: *const CudaStaticProgramV2F64View,
        charge_c: c_double,
        mass_kg: c_double,
        dt_s: c_double,
        step_count: u64,
        remainder_dt_s: c_double,
        integrator: c_int,
        mixed_fields: c_int,
        host_work_j: *mut c_double,
        failure_particle: *mut u64,
        failure_step: *mut u64,
        failure_opcode: *mut u64,
        failure_stage: *mut u32,
    ) -> c_int;
    fn tembeam_cuda_run_static_program_v2_f32(
        device_index: c_int,
        particle_count: usize,
        host_x: *mut c_float,
        host_y: *mut c_float,
        host_z: *mut c_float,
        host_px: *mut c_float,
        host_py: *mut c_float,
        host_pz: *mut c_float,
        program: *const CudaStaticProgramV2F32View,
        charge_c: c_float,
        mass_kg: c_float,
        dt_s: c_float,
        step_count: u64,
        remainder_dt_s: c_float,
        integrator: c_int,
        host_work_j: *mut c_double,
        failure_particle: *mut u64,
        failure_step: *mut u64,
        failure_opcode: *mut u64,
        failure_stage: *mut u32,
    ) -> c_int;
    fn tembeam_cuda_run_static_program_v3_f64(
        device_index: c_int,
        particle_count: usize,
        host_x: *mut c_double,
        host_y: *mut c_double,
        host_z: *mut c_double,
        host_px: *mut c_double,
        host_py: *mut c_double,
        host_pz: *mut c_double,
        program: *const CudaStaticProgramV3F64View,
        charge_c: c_double,
        mass_kg: c_double,
        dt_s: c_double,
        step_count: u64,
        remainder_dt_s: c_double,
        integrator: c_int,
        mixed_fields: c_int,
        host_work_j: *mut c_double,
        failure_particle: *mut u64,
        failure_step: *mut u64,
        failure_opcode: *mut u64,
        failure_stage: *mut u32,
    ) -> c_int;
    fn tembeam_cuda_run_static_program_v3_f32(
        device_index: c_int,
        particle_count: usize,
        host_x: *mut c_float,
        host_y: *mut c_float,
        host_z: *mut c_float,
        host_px: *mut c_float,
        host_py: *mut c_float,
        host_pz: *mut c_float,
        program: *const CudaStaticProgramV3F32View,
        charge_c: c_float,
        mass_kg: c_float,
        dt_s: c_float,
        step_count: u64,
        remainder_dt_s: c_float,
        integrator: c_int,
        host_work_j: *mut c_double,
        failure_particle: *mut u64,
        failure_step: *mut u64,
        failure_opcode: *mut u64,
        failure_stage: *mut u32,
    ) -> c_int;
    fn tembeam_cuda_prepare_static_program_v2_f64(
        device_index: c_int,
        program: *const CudaStaticProgramV2F64View,
        out_handle: *mut *mut c_void,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_prepare_static_program_v2_f32(
        device_index: c_int,
        program: *const CudaStaticProgramV2F32View,
        out_handle: *mut *mut c_void,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_prepare_static_program_v3_f64(
        device_index: c_int,
        program: *const CudaStaticProgramV3F64View,
        mixed_fields: c_int,
        out_handle: *mut *mut c_void,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_prepare_static_program_v3_f32(
        device_index: c_int,
        program: *const CudaStaticProgramV3F32View,
        out_handle: *mut *mut c_void,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_run_prepared_static_program_v2_f64(
        handle: *mut c_void,
        particle_count: usize,
        host_x: *mut c_double,
        host_y: *mut c_double,
        host_z: *mut c_double,
        host_px: *mut c_double,
        host_py: *mut c_double,
        host_pz: *mut c_double,
        charge_c: c_double,
        mass_kg: c_double,
        dt_s: c_double,
        step_count: u64,
        remainder_dt_s: c_double,
        integrator: c_int,
        mixed_fields: c_int,
        host_work_j: *mut c_double,
        failure_particle: *mut u64,
        failure_step: *mut u64,
        failure_opcode: *mut u64,
        failure_stage: *mut u32,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_run_prepared_static_program_v2_f32(
        handle: *mut c_void,
        particle_count: usize,
        host_x: *mut c_float,
        host_y: *mut c_float,
        host_z: *mut c_float,
        host_px: *mut c_float,
        host_py: *mut c_float,
        host_pz: *mut c_float,
        charge_c: c_float,
        mass_kg: c_float,
        dt_s: c_float,
        step_count: u64,
        remainder_dt_s: c_float,
        integrator: c_int,
        host_work_j: *mut c_double,
        failure_particle: *mut u64,
        failure_step: *mut u64,
        failure_opcode: *mut u64,
        failure_stage: *mut u32,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_run_prepared_static_program_v3_f64(
        handle: *mut c_void,
        particle_count: usize,
        host_x: *mut c_double,
        host_y: *mut c_double,
        host_z: *mut c_double,
        host_px: *mut c_double,
        host_py: *mut c_double,
        host_pz: *mut c_double,
        charge_c: c_double,
        mass_kg: c_double,
        dt_s: c_double,
        step_count: u64,
        remainder_dt_s: c_double,
        integrator: c_int,
        host_work_j: *mut c_double,
        failure_particle: *mut u64,
        failure_step: *mut u64,
        failure_opcode: *mut u64,
        failure_stage: *mut u32,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_run_prepared_static_program_v3_f32(
        handle: *mut c_void,
        particle_count: usize,
        host_x: *mut c_float,
        host_y: *mut c_float,
        host_z: *mut c_float,
        host_px: *mut c_float,
        host_py: *mut c_float,
        host_pz: *mut c_float,
        charge_c: c_float,
        mass_kg: c_float,
        dt_s: c_float,
        step_count: u64,
        remainder_dt_s: c_float,
        integrator: c_int,
        host_work_j: *mut c_double,
        failure_particle: *mut u64,
        failure_step: *mut u64,
        failure_opcode: *mut u64,
        failure_stage: *mut u32,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_load_resident_static_program_v2_f64(
        handle: *mut c_void,
        particle_count: usize,
        host_x: *const c_double,
        host_y: *const c_double,
        host_z: *const c_double,
        host_px: *const c_double,
        host_py: *const c_double,
        host_pz: *const c_double,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_load_resident_static_program_v2_f32(
        handle: *mut c_void,
        particle_count: usize,
        host_x: *const c_float,
        host_y: *const c_float,
        host_z: *const c_float,
        host_px: *const c_float,
        host_py: *const c_float,
        host_pz: *const c_float,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_load_resident_static_program_v3_f64(
        handle: *mut c_void,
        particle_count: usize,
        host_x: *const c_double,
        host_y: *const c_double,
        host_z: *const c_double,
        host_px: *const c_double,
        host_py: *const c_double,
        host_pz: *const c_double,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_load_resident_static_program_v3_f32(
        handle: *mut c_void,
        particle_count: usize,
        host_x: *const c_float,
        host_y: *const c_float,
        host_z: *const c_float,
        host_px: *const c_float,
        host_py: *const c_float,
        host_pz: *const c_float,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_configure_resident_static_program_v2_events_f64(
        handle: *mut c_void,
        planes: *const ResidentCudaPlaneV1,
        plane_count: usize,
        event_capacity: usize,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_configure_resident_static_program_v2_events_f32(
        handle: *mut c_void,
        planes: *const ResidentCudaPlaneV1,
        plane_count: usize,
        event_capacity: usize,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_configure_resident_static_program_v2_geometry_f64(
        handle: *mut c_void,
        planes: *const ResidentCudaPlaneV1,
        plane_count: usize,
        apertures: *const ResidentCudaApertureV2,
        aperture_count: usize,
        domains: *const ResidentCudaTrackingDomainV2,
        domain_count: usize,
        event_capacity: usize,
        track_energy_drift: c_int,
        diagnostic_mass_kg: c_double,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_configure_resident_static_program_v2_geometry_f32(
        handle: *mut c_void,
        planes: *const ResidentCudaPlaneV1,
        plane_count: usize,
        apertures: *const ResidentCudaApertureV2,
        aperture_count: usize,
        domains: *const ResidentCudaTrackingDomainV2,
        domain_count: usize,
        event_capacity: usize,
        track_energy_drift: c_int,
        diagnostic_mass_kg: c_double,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_configure_resident_static_program_v3_geometry_f64(
        handle: *mut c_void,
        planes: *const ResidentCudaPlaneV1,
        plane_count: usize,
        apertures: *const ResidentCudaApertureV2,
        aperture_count: usize,
        domains: *const ResidentCudaTrackingDomainV2,
        domain_count: usize,
        event_capacity: usize,
        track_energy_drift: c_int,
        diagnostic_mass_kg: c_double,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_configure_resident_static_program_v3_geometry_f32(
        handle: *mut c_void,
        planes: *const ResidentCudaPlaneV1,
        plane_count: usize,
        apertures: *const ResidentCudaApertureV2,
        aperture_count: usize,
        domains: *const ResidentCudaTrackingDomainV2,
        domain_count: usize,
        event_capacity: usize,
        track_energy_drift: c_int,
        diagnostic_mass_kg: c_double,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_advance_resident_static_program_v2_f64(
        handle: *mut c_void,
        charge_c: c_double,
        mass_kg: c_double,
        dt_s: c_double,
        step_count: u64,
        integrator: c_int,
        mixed_fields: c_int,
        failure_particle: *mut u64,
        failure_step: *mut u64,
        failure_opcode: *mut u64,
        failure_stage: *mut u32,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_advance_resident_static_program_v2_f32(
        handle: *mut c_void,
        charge_c: c_float,
        mass_kg: c_float,
        dt_s: c_float,
        step_count: u64,
        integrator: c_int,
        failure_particle: *mut u64,
        failure_step: *mut u64,
        failure_opcode: *mut u64,
        failure_stage: *mut u32,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_advance_resident_static_program_v3_f64(
        handle: *mut c_void,
        charge_c: c_double,
        mass_kg: c_double,
        dt_s: c_double,
        step_count: u64,
        integrator: c_int,
        failure_particle: *mut u64,
        failure_step: *mut u64,
        failure_opcode: *mut u64,
        failure_stage: *mut u32,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_advance_resident_direct_coulomb_static_v4_f64(
        handle: *mut c_void,
        charge_c: c_double,
        mass_kg: c_double,
        dt_s: c_double,
        step_count: u64,
        integrator: c_int,
        epsilon_m: c_double,
        info: *mut DirectCoulombStaticCudaInfoV2,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_fail_resident_static_program_v3_f64(handle: *mut c_void) -> c_int;
    fn tembeam_cuda_advance_resident_static_program_v3_f32(
        handle: *mut c_void,
        charge_c: c_float,
        mass_kg: c_float,
        dt_s: c_float,
        step_count: u64,
        integrator: c_int,
        failure_particle: *mut u64,
        failure_step: *mut u64,
        failure_opcode: *mut u64,
        failure_stage: *mut u32,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_advance_resident_static_program_v3_geometry_f64(
        handle: *mut c_void,
        charge_c: c_double,
        mass_kg: c_double,
        dt_s: c_double,
        step_count: u64,
        integrator: c_int,
        out_advanced_steps: *mut u64,
        failure_particle: *mut u64,
        failure_step: *mut u64,
        failure_opcode: *mut u64,
        failure_stage: *mut u32,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_advance_resident_static_program_v3_geometry_f32(
        handle: *mut c_void,
        charge_c: c_float,
        mass_kg: c_float,
        dt_s: c_float,
        step_count: u64,
        integrator: c_int,
        out_advanced_steps: *mut u64,
        failure_particle: *mut u64,
        failure_step: *mut u64,
        failure_opcode: *mut u64,
        failure_stage: *mut u32,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_advance_resident_static_program_v2_apertures_f64(
        handle: *mut c_void,
        charge_c: c_double,
        mass_kg: c_double,
        dt_s: c_double,
        step_count: u64,
        integrator: c_int,
        mixed_fields: c_int,
        out_advanced_steps: *mut u64,
        failure_particle: *mut u64,
        failure_step: *mut u64,
        failure_opcode: *mut u64,
        failure_stage: *mut u32,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_advance_resident_static_program_v2_apertures_f32(
        handle: *mut c_void,
        charge_c: c_float,
        mass_kg: c_float,
        dt_s: c_float,
        step_count: u64,
        integrator: c_int,
        out_advanced_steps: *mut u64,
        failure_particle: *mut u64,
        failure_step: *mut u64,
        failure_opcode: *mut u64,
        failure_stage: *mut u32,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_download_resident_static_program_v2_f64(
        handle: *mut c_void,
        particle_count: usize,
        host_x: *mut c_double,
        host_y: *mut c_double,
        host_z: *mut c_double,
        host_px: *mut c_double,
        host_py: *mut c_double,
        host_pz: *mut c_double,
        host_work_j: *mut c_double,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_download_resident_static_program_v2_f32(
        handle: *mut c_void,
        particle_count: usize,
        host_x: *mut c_float,
        host_y: *mut c_float,
        host_z: *mut c_float,
        host_px: *mut c_float,
        host_py: *mut c_float,
        host_pz: *mut c_float,
        host_work_j: *mut c_double,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_download_resident_static_program_v3_f64(
        handle: *mut c_void,
        particle_count: usize,
        host_x: *mut c_double,
        host_y: *mut c_double,
        host_z: *mut c_double,
        host_px: *mut c_double,
        host_py: *mut c_double,
        host_pz: *mut c_double,
        host_work_j: *mut c_double,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_download_resident_static_program_v3_f32(
        handle: *mut c_void,
        particle_count: usize,
        host_x: *mut c_float,
        host_y: *mut c_float,
        host_z: *mut c_float,
        host_px: *mut c_float,
        host_py: *mut c_float,
        host_pz: *mut c_float,
        host_work_j: *mut c_double,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_download_resident_static_program_v2_events_f64(
        handle: *mut c_void,
        host_events: *mut ResidentCudaPlaneEventV1,
        host_event_capacity: usize,
        out_event_count: *mut usize,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_download_resident_static_program_v2_events_f32(
        handle: *mut c_void,
        host_events: *mut ResidentCudaPlaneEventV1,
        host_event_capacity: usize,
        out_event_count: *mut usize,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_download_resident_static_program_v2_geometry_events_f64(
        handle: *mut c_void,
        event_offset: usize,
        host_events: *mut ResidentCudaGeometryEventV2,
        host_event_capacity: usize,
        out_event_count: *mut usize,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_download_resident_static_program_v2_geometry_events_f32(
        handle: *mut c_void,
        event_offset: usize,
        host_events: *mut ResidentCudaGeometryEventV2,
        host_event_capacity: usize,
        out_event_count: *mut usize,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_download_resident_static_program_v2_geometry_statuses_f64(
        handle: *mut c_void,
        host_statuses: *mut ResidentCudaGeometryParticleStatusV2,
        host_status_capacity: usize,
        out_status_count: *mut usize,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_download_resident_static_program_v2_geometry_statuses_f32(
        handle: *mut c_void,
        host_statuses: *mut ResidentCudaGeometryParticleStatusV2,
        host_status_capacity: usize,
        out_status_count: *mut usize,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_download_resident_static_program_v2_geometry_energy_drift_f64(
        handle: *mut c_void,
        host_maximum_relative_drift: *mut c_double,
        host_capacity: usize,
        out_count: *mut usize,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_download_resident_static_program_v2_geometry_energy_drift_f32(
        handle: *mut c_void,
        host_maximum_relative_drift: *mut c_double,
        host_capacity: usize,
        out_count: *mut usize,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_download_resident_static_program_v3_geometry_events_f64(
        handle: *mut c_void,
        event_offset: usize,
        host_events: *mut ResidentCudaGeometryEventV2,
        host_event_capacity: usize,
        out_event_count: *mut usize,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_download_resident_static_program_v3_geometry_events_f32(
        handle: *mut c_void,
        event_offset: usize,
        host_events: *mut ResidentCudaGeometryEventV2,
        host_event_capacity: usize,
        out_event_count: *mut usize,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_download_resident_static_program_v3_geometry_statuses_f64(
        handle: *mut c_void,
        host_statuses: *mut ResidentCudaGeometryParticleStatusV2,
        host_status_capacity: usize,
        out_status_count: *mut usize,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_download_resident_static_program_v3_geometry_statuses_f32(
        handle: *mut c_void,
        host_statuses: *mut ResidentCudaGeometryParticleStatusV2,
        host_status_capacity: usize,
        out_status_count: *mut usize,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_download_resident_static_program_v3_geometry_energy_drift_f64(
        handle: *mut c_void,
        host_maximum_relative_drift: *mut c_double,
        host_capacity: usize,
        out_count: *mut usize,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_download_resident_static_program_v3_geometry_energy_drift_f32(
        handle: *mut c_void,
        host_maximum_relative_drift: *mut c_double,
        host_capacity: usize,
        out_count: *mut usize,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_resident_static_program_v2_event_info_f64(
        handle: *const c_void,
        info: *mut ResidentCudaEventV1Info,
    ) -> c_int;
    fn tembeam_cuda_resident_static_program_v2_event_info_f32(
        handle: *const c_void,
        info: *mut ResidentCudaEventV1Info,
    ) -> c_int;
    fn tembeam_cuda_resident_static_program_v2_geometry_info_f64(
        handle: *const c_void,
        info: *mut ResidentCudaGeometryV2Info,
    ) -> c_int;
    fn tembeam_cuda_resident_static_program_v2_geometry_info_f32(
        handle: *const c_void,
        info: *mut ResidentCudaGeometryV2Info,
    ) -> c_int;
    fn tembeam_cuda_resident_static_program_v3_geometry_info_f64(
        handle: *const c_void,
        info: *mut ResidentCudaGeometryV2Info,
    ) -> c_int;
    fn tembeam_cuda_resident_static_program_v3_geometry_info_f32(
        handle: *const c_void,
        info: *mut ResidentCudaGeometryV2Info,
    ) -> c_int;
    fn tembeam_cuda_resident_static_program_v2_f64_info(
        handle: *const c_void,
        info: *mut ResidentCudaStaticProgramV2Info,
    ) -> c_int;
    fn tembeam_cuda_resident_static_program_v2_f32_info(
        handle: *const c_void,
        info: *mut ResidentCudaStaticProgramV2Info,
    ) -> c_int;
    fn tembeam_cuda_resident_static_program_v3_f64_info(
        handle: *const c_void,
        info: *mut ResidentCudaStaticProgramV3Info,
    ) -> c_int;
    fn tembeam_cuda_resident_static_program_v3_f32_info(
        handle: *const c_void,
        info: *mut ResidentCudaStaticProgramV3Info,
    ) -> c_int;
    fn tembeam_cuda_prepared_static_program_v2_f64_info(
        handle: *const c_void,
        info: *mut PreparedCudaStaticProgramV2Info,
    ) -> c_int;
    fn tembeam_cuda_prepared_static_program_v2_f32_info(
        handle: *const c_void,
        info: *mut PreparedCudaStaticProgramV2Info,
    ) -> c_int;
    fn tembeam_cuda_prepared_static_program_v3_f64_info(
        handle: *const c_void,
        info: *mut PreparedCudaStaticProgramV3Info,
    ) -> c_int;
    fn tembeam_cuda_prepared_static_program_v3_f32_info(
        handle: *const c_void,
        info: *mut PreparedCudaStaticProgramV3Info,
    ) -> c_int;
    fn tembeam_cuda_destroy_prepared_static_program_v2_f64(
        handle: *mut *mut c_void,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_destroy_prepared_static_program_v2_f32(
        handle: *mut *mut c_void,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_destroy_prepared_static_program_v3_f64(
        handle: *mut *mut c_void,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_destroy_prepared_static_program_v3_f32(
        handle: *mut *mut c_void,
        call_status: *mut CudaPreparedV2CallStatus,
    ) -> c_int;
    fn tembeam_cuda_run_map_f64(
        device_index: c_int,
        particle_count: usize,
        x: *mut c_double,
        y: *mut c_double,
        z: *mut c_double,
        px: *mut c_double,
        py: *mut c_double,
        pz: *mut c_double,
        axis_x: *const c_double,
        nx: usize,
        axis_y: *const c_double,
        ny: usize,
        axis_z: *const c_double,
        nz: usize,
        ex: *const c_double,
        ey: *const c_double,
        ez: *const c_double,
        bx: *const c_double,
        by: *const c_double,
        bz: *const c_double,
        policy: c_int,
        mixed_fields: c_int,
        charge: c_double,
        mass: c_double,
        dt: c_double,
        steps: u64,
        remainder_dt: c_double,
        integrator: c_int,
        work: *mut c_double,
        invalid_index: *mut u64,
    ) -> c_int;
    fn tembeam_cuda_run_map_f32(
        device_index: c_int,
        particle_count: usize,
        x: *mut c_float,
        y: *mut c_float,
        z: *mut c_float,
        px: *mut c_float,
        py: *mut c_float,
        pz: *mut c_float,
        axis_x: *const c_float,
        nx: usize,
        axis_y: *const c_float,
        ny: usize,
        axis_z: *const c_float,
        nz: usize,
        ex: *const c_float,
        ey: *const c_float,
        ez: *const c_float,
        bx: *const c_float,
        by: *const c_float,
        bz: *const c_float,
        bounds: *const c_double,
        policy: c_int,
        charge: c_float,
        mass: c_float,
        dt: c_float,
        steps: u64,
        remainder_dt: c_float,
        integrator: c_int,
        work: *mut c_double,
        invalid_index: *mut u64,
    ) -> c_int;
    fn tembeam_cuda_run_map_mixed_f32_fields(
        device_index: c_int,
        particle_count: usize,
        x: *mut c_double,
        y: *mut c_double,
        z: *mut c_double,
        px: *mut c_double,
        py: *mut c_double,
        pz: *mut c_double,
        axis_x: *const c_float,
        nx: usize,
        axis_y: *const c_float,
        ny: usize,
        axis_z: *const c_float,
        nz: usize,
        ex: *const c_float,
        ey: *const c_float,
        ez: *const c_float,
        bx: *const c_float,
        by: *const c_float,
        bz: *const c_float,
        bounds: *const c_double,
        policy: c_int,
        charge: c_double,
        mass: c_double,
        dt: c_double,
        steps: u64,
        remainder_dt: c_double,
        integrator: c_int,
        work: *mut c_double,
        invalid_index: *mut u64,
    ) -> c_int;
    fn cudaGetErrorString(error: c_int) -> *const c_char;
}

pub(crate) fn device_count() -> Result<usize, SimulationError> {
    let mut count: c_int = 0;
    // SAFETY: `count` is a valid writable pointer for the duration of the call.
    let status = unsafe { tembeam_cuda_device_count(&mut count) };
    check_cuda(status, "query CUDA device count")?;
    usize::try_from(count).map_err(|_| {
        SimulationError::BackendFailure(format!(
            "CUDA returned an invalid negative device count ({count})"
        ))
    })
}

pub(crate) fn device_info(index: usize) -> Result<CudaDeviceInfo, SimulationError> {
    let device_index = c_int::try_from(index).map_err(|_| {
        SimulationError::InvalidInput(format!("CUDA device index {index} is out of range"))
    })?;
    let mut name = [0_i8; 256];
    let mut compute_major = 0;
    let mut compute_minor = 0;
    let mut total_global_memory_bytes = 0;
    // SAFETY: all output pointers refer to live writable storage, and the name
    // capacity exactly matches the provided buffer.
    let status = unsafe {
        tembeam_cuda_device_info(
            device_index,
            name.as_mut_ptr(),
            name.len(),
            &mut compute_major,
            &mut compute_minor,
            &mut total_global_memory_bytes,
        )
    };
    check_cuda(status, "query CUDA device properties")?;
    // SAFETY: the CUDA wrapper always writes a NUL-terminated string with snprintf.
    let name = unsafe { CStr::from_ptr(name.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    Ok(CudaDeviceInfo {
        index,
        name,
        compute_major,
        compute_minor,
        total_global_memory_bytes,
    })
}

pub(crate) fn run_uniform_cuda(
    particles: ParticleBatch,
    fields: UniformFields,
    config: SimulationConfig,
    integrator: Integrator,
    device_index: usize,
) -> Result<SimulationOutcome, SimulationError> {
    run_uniform_cuda_with_precision(
        particles,
        fields,
        config,
        integrator,
        Precision::Float64,
        device_index,
    )
}

pub(crate) fn run_uniform_cuda_with_precision(
    mut particles: ParticleBatch,
    fields: UniformFields,
    config: SimulationConfig,
    integrator: Integrator,
    precision: Precision,
    device_index: usize,
) -> Result<SimulationOutcome, SimulationError> {
    validate_inputs(&particles, &fields, &config)?;
    let available_devices = device_count()?;
    if available_devices == 0 {
        return Err(SimulationError::BackendUnavailable(
            "the CUDA runtime reported no visible device".to_owned(),
        ));
    }
    if device_index >= available_devices {
        return Err(SimulationError::InvalidInput(format!(
            "CUDA device_index {device_index} is out of range; {available_devices} device(s) are visible"
        )));
    }
    let device = device_info(device_index)?;
    let diagnostic_inputs = capture_diagnostic_inputs(&particles, config.mass_kg);
    let device_index_i32 = c_int::try_from(device_index).map_err(|_| {
        SimulationError::InvalidInput(format!("CUDA device index {device_index} is out of range"))
    })?;
    match precision {
        Precision::Float64 | Precision::MixedFloat32Fields => {
            let pusher_fields = if precision == Precision::MixedFloat32Fields {
                quantize_uniform_fields_to_f32(fields)?
            } else {
                fields
            };
            // SAFETY: validation establishes six equally sized, non-empty f64
            // arrays. The CUDA wrapper completes all copies before returning.
            let status = unsafe {
                tembeam_cuda_run_uniform_f64(
                    device_index_i32,
                    particles.len(),
                    particles.x.as_mut_ptr(),
                    particles.y.as_mut_ptr(),
                    particles.z.as_mut_ptr(),
                    particles.px.as_mut_ptr(),
                    particles.py.as_mut_ptr(),
                    particles.pz.as_mut_ptr(),
                    pusher_fields.electric_v_per_m[0],
                    pusher_fields.electric_v_per_m[1],
                    pusher_fields.electric_v_per_m[2],
                    pusher_fields.magnetic_t[0],
                    pusher_fields.magnetic_t[1],
                    pusher_fields.magnetic_t[2],
                    config.charge_c,
                    config.mass_kg,
                    config.dt_s,
                    config.steps,
                    integrator.ffi_code(),
                )
            };
            check_cuda(status, "run uniform-field f64-state kernel")?;
        }
        Precision::Float32 => {
            let mut x = vec_f32("particle x", &particles.x)?;
            let mut y = vec_f32("particle y", &particles.y)?;
            let mut z = vec_f32("particle z", &particles.z)?;
            let mut px = vec_f32("particle px", &particles.px)?;
            let mut py = vec_f32("particle py", &particles.py)?;
            let mut pz = vec_f32("particle pz", &particles.pz)?;
            let electric = [
                checked_f32("uniform electric field x", fields.electric_v_per_m[0])?,
                checked_f32("uniform electric field y", fields.electric_v_per_m[1])?,
                checked_f32("uniform electric field z", fields.electric_v_per_m[2])?,
            ];
            let magnetic = [
                checked_f32("uniform magnetic field x", fields.magnetic_t[0])?,
                checked_f32("uniform magnetic field y", fields.magnetic_t[1])?,
                checked_f32("uniform magnetic field z", fields.magnetic_t[2])?,
            ];
            // SAFETY: all f32 vectors were converted from the already validated
            // batch and retain equal non-zero lengths. The wrapper synchronizes
            // and copies the complete state back before returning.
            let status = unsafe {
                tembeam_cuda_run_uniform_f32(
                    device_index_i32,
                    particles.len(),
                    x.as_mut_ptr(),
                    y.as_mut_ptr(),
                    z.as_mut_ptr(),
                    px.as_mut_ptr(),
                    py.as_mut_ptr(),
                    pz.as_mut_ptr(),
                    electric[0],
                    electric[1],
                    electric[2],
                    magnetic[0],
                    magnetic[1],
                    magnetic[2],
                    checked_nonzero_f32("charge_c", config.charge_c)?,
                    checked_nonzero_f32("mass_kg", config.mass_kg)?,
                    checked_nonzero_f32("dt_s", config.dt_s)?,
                    config.steps,
                    integrator.ffi_code(),
                )
            };
            check_cuda(status, "run uniform-field f32 kernel")?;
            particles.x = x.into_iter().map(f64::from).collect();
            particles.y = y.into_iter().map(f64::from).collect();
            particles.z = z.into_iter().map(f64::from).collect();
            particles.px = px.into_iter().map(f64::from).collect();
            particles.py = py.into_iter().map(f64::from).collect();
            particles.pz = pz.into_iter().map(f64::from).collect();
        }
    }
    let diagnostics = finish_diagnostics(&particles, diagnostic_inputs, fields, config)?;
    Ok(SimulationOutcome {
        particles,
        diagnostics,
        metadata: RunMetadata {
            backend_requested: "cuda".to_owned(),
            backend_used: match precision {
                Precision::Float64 => Backend::CudaF64,
                Precision::Float32 => Backend::CudaF32,
                Precision::MixedFloat32Fields => Backend::CudaMixedFloat32Fields,
            },
            precision: precision.as_str(),
            state_precision: precision.state_precision(),
            field_precision: precision.field_precision(),
            diagnostics_precision: "float64",
            precision_contract: precision.precision_contract(),
            integrator,
            physical_model: "relativistic Lorentz force dp/dt = q(E + v cross B)",
            numerical_method: match integrator {
                Integrator::Boris => {
                    "relativistic Boris momentum rotation with trapezoidal position drift"
                }
                Integrator::HigueraCary => {
                    "Higuera-Cary relativistic momentum rotation with trapezoidal position drift"
                }
            },
            state_time_centering: "synchronized position and mechanical momentum",
            field_representation: "uniform 3D electric and magnetic fields",
            // No atomics or inter-particle reductions are used. Repeated runs on
            // one fixed GPU/toolchain are deterministic, though CPU/GPU rounding
            // can differ because CUDA may contract multiply-add expressions.
            deterministic: true,
            approximations: match precision {
                Precision::Float64 => Vec::new(),
                Precision::Float32 => vec!["boundary state, uniform fields, charge, mass, and step size rounded to float32 before integration; output state widened to float64".to_owned()],
                Precision::MixedFloat32Fields => vec!["uniform field components rounded float64-to-float32-to-float64 before every f64 momentum update".to_owned()],
            },
            selection_reason: format!(
                "CUDA {} explicitly selected on device {} ({}, compute {}.{})",
                precision.as_str(), device.index, device.name, device.compute_major, device.compute_minor
            ),
        },
    })
}

pub(crate) fn run_glaser_cuda(
    particles: ParticleBatch,
    field: GlaserMagneticField,
    config: SimulationConfig,
    integrator: Integrator,
    device_index: usize,
) -> Result<SimulationOutcome, SimulationError> {
    run_glaser_cuda_with_precision(
        particles,
        field,
        config,
        integrator,
        Precision::Float64,
        device_index,
    )
}

pub(crate) fn run_glaser_cuda_with_precision(
    mut particles: ParticleBatch,
    field: GlaserMagneticField,
    config: SimulationConfig,
    integrator: Integrator,
    precision: Precision,
    device_index: usize,
) -> Result<SimulationOutcome, SimulationError> {
    particles.validate()?;
    field.validate()?;
    config.validate()?;
    for index in 0..particles.len() {
        let position = [particles.x[index], particles.y[index], particles.z[index]];
        if !field.contains(position) {
            return Err(SimulationError::InvalidInput(format!(
                "particle {index} initial position is outside the Glaser validity radius/global-z interval"
            )));
        }
    }
    let available_devices = device_count()?;
    if available_devices == 0 {
        return Err(SimulationError::BackendUnavailable(
            "the CUDA runtime reported no visible device".to_owned(),
        ));
    }
    if device_index >= available_devices {
        return Err(SimulationError::InvalidInput(format!(
            "CUDA device_index {device_index} is out of range; {available_devices} device(s) are visible"
        )));
    }
    let device = device_info(device_index)?;
    let diagnostic_inputs = capture_diagnostic_inputs(&particles, config.mass_kg);
    let device_index_i32 = c_int::try_from(device_index).map_err(|_| {
        SimulationError::InvalidInput(format!("CUDA device index {device_index} is out of range"))
    })?;
    let mut invalid_particle_index = u64::MAX;
    match precision {
        Precision::Float64 | Precision::MixedFloat32Fields => {
            // SAFETY: validation establishes equally sized, non-empty f64 SoA
            // arrays. State remains resident through all launch chunks.
            let status = unsafe {
                tembeam_cuda_run_glaser_f64(
                    device_index_i32,
                    particles.len(),
                    particles.x.as_mut_ptr(),
                    particles.y.as_mut_ptr(),
                    particles.z.as_mut_ptr(),
                    particles.px.as_mut_ptr(),
                    particles.py.as_mut_ptr(),
                    particles.pz.as_mut_ptr(),
                    field.peak_magnetic_t,
                    field.center_m[0],
                    field.center_m[1],
                    field.center_m[2],
                    field.characteristic_length_m,
                    field.validity_radius_m,
                    field.validity_z_m[0],
                    field.validity_z_m[1],
                    config.charge_c,
                    config.mass_kg,
                    config.dt_s,
                    config.steps,
                    integrator.ffi_code(),
                    i32::from(precision == Precision::MixedFloat32Fields),
                    &mut invalid_particle_index,
                )
            };
            check_cuda(status, "run spatial Glaser-field f64-state kernel")?;
        }
        Precision::Float32 => {
            let mut x = vec_f32("particle x", &particles.x)?;
            let mut y = vec_f32("particle y", &particles.y)?;
            let mut z = vec_f32("particle z", &particles.z)?;
            let mut px = vec_f32("particle px", &particles.px)?;
            let mut py = vec_f32("particle py", &particles.py)?;
            let mut pz = vec_f32("particle pz", &particles.pz)?;
            // SAFETY: vectors retain the validated common particle count. The
            // exact f64 validity parameters are passed separately from the f32
            // analytic-field parameters and the wrapper synchronizes on return.
            let status = unsafe {
                tembeam_cuda_run_glaser_f32(
                    device_index_i32,
                    particles.len(),
                    x.as_mut_ptr(),
                    y.as_mut_ptr(),
                    z.as_mut_ptr(),
                    px.as_mut_ptr(),
                    py.as_mut_ptr(),
                    pz.as_mut_ptr(),
                    checked_f32("Glaser peak_magnetic_t", field.peak_magnetic_t)?,
                    checked_f32("Glaser center_m x", field.center_m[0])?,
                    checked_f32("Glaser center_m y", field.center_m[1])?,
                    checked_f32("Glaser center_m z", field.center_m[2])?,
                    checked_nonzero_f32(
                        "Glaser characteristic_length_m",
                        field.characteristic_length_m,
                    )?,
                    field.center_m[0],
                    field.center_m[1],
                    field.validity_radius_m,
                    field.validity_z_m[0],
                    field.validity_z_m[1],
                    checked_nonzero_f32("charge_c", config.charge_c)?,
                    checked_nonzero_f32("mass_kg", config.mass_kg)?,
                    checked_nonzero_f32("dt_s", config.dt_s)?,
                    config.steps,
                    integrator.ffi_code(),
                    &mut invalid_particle_index,
                )
            };
            check_cuda(status, "run spatial Glaser-field f32 kernel")?;
            particles.x = x.into_iter().map(f64::from).collect();
            particles.y = y.into_iter().map(f64::from).collect();
            particles.z = z.into_iter().map(f64::from).collect();
            particles.px = px.into_iter().map(f64::from).collect();
            particles.py = py.into_iter().map(f64::from).collect();
            particles.pz = pz.into_iter().map(f64::from).collect();
        }
    }
    if invalid_particle_index != u64::MAX {
        return Err(SimulationError::InvalidInput(format!(
            "particle {invalid_particle_index} reached a predicted midpoint or returned state outside the Glaser validity radius/global-z interval; extrapolation is disabled"
        )));
    }
    let diagnostics = finish_diagnostics(
        &particles,
        diagnostic_inputs,
        UniformFields {
            electric_v_per_m: [0.0; 3],
            magnetic_t: [0.0; 3],
        },
        config,
    )?;
    let mut approximations = vec![
        "third-order near-axis field: omits O(r^4) axial and O(r^5) radial terms".to_owned(),
        "hard validity cylinder/global-z interval; extrapolation disabled".to_owned(),
    ];
    match precision {
        Precision::Float64 => {}
        Precision::Float32 => approximations.push("state, analytic Glaser field, and physical step arithmetic use float32; hard validity checks and diagnostics use float64".to_owned()),
        Precision::MixedFloat32Fields => approximations.push("Glaser coordinates, analytic derivatives, and validity use float64; each sampled B component is rounded float64-to-float32-to-float64 before the f64 momentum update".to_owned()),
    }
    Ok(SimulationOutcome {
        particles,
        diagnostics,
        metadata: RunMetadata {
            backend_requested: "cuda".to_owned(),
            backend_used: match precision {
                Precision::Float64 => Backend::CudaF64,
                Precision::Float32 => Backend::CudaF32,
                Precision::MixedFloat32Fields => Backend::CudaMixedFloat32Fields,
            },
            precision: precision.as_str(),
            state_precision: precision.state_precision(),
            field_precision: precision.field_precision(),
            diagnostics_precision: "float64",
            precision_contract: precision.precision_contract(),
            integrator,
            physical_model: "relativistic Lorentz force in a prescribed source-free Glaser round-lens magnetic expansion",
            numerical_method: match integrator {
                Integrator::Boris => "predicted-position midpoint Glaser sampling with relativistic Boris momentum rotation and trapezoidal position drift",
                Integrator::HigueraCary => "predicted-position midpoint Glaser sampling with Higuera-Cary relativistic momentum rotation and trapezoidal position drift",
            },
            state_time_centering: "synchronized position and mechanical momentum",
            field_representation: "source-free third-order near-axis Maxwell expansion of a static Glaser axial magnetic field",
            deterministic: true,
            approximations,
            selection_reason: format!(
                "CUDA {} spatial Glaser backend explicitly selected on device {} ({}, compute {}.{})",
                precision.as_str(), device.index, device.name, device.compute_major, device.compute_minor
            ),
        },
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_static_field_program_cuda_with_precision(
    mut particles: ParticleBatch,
    program: StaticFieldProgram,
    config: SimulationConfig,
    remainder_dt_s: f64,
    integrator: Integrator,
    precision: Precision,
    device_index: usize,
) -> Result<SimulationOutcome, SimulationError> {
    particles.validate()?;
    program.validate()?;
    config.validate()?;
    validate_remainder(config.dt_s, remainder_dt_s)?;
    for particle_index in 0..particles.len() {
        let position = [
            particles.x[particle_index],
            particles.y[particle_index],
            particles.z[particle_index],
        ];
        for (field_index, field) in program.glaser_fields.iter().copied().enumerate() {
            if !field.contains(position) {
                return Err(SimulationError::InvalidInput(format!(
                    "particle {particle_index} initial position is outside static field program Glaser field {field_index} validity radius/global-z interval"
                )));
            }
        }
    }
    let available_devices = device_count()?;
    if available_devices == 0 {
        return Err(SimulationError::BackendUnavailable(
            "the CUDA runtime reported no visible device".to_owned(),
        ));
    }
    if device_index >= available_devices {
        return Err(SimulationError::InvalidInput(format!(
            "CUDA device_index {device_index} is out of range; {available_devices} device(s) are visible"
        )));
    }
    let device = device_info(device_index)?;
    let device_index_i32 = c_int::try_from(device_index).map_err(|_| {
        SimulationError::InvalidInput(format!("CUDA device index {device_index} is out of range"))
    })?;
    let diagnostic_inputs = capture_diagnostic_inputs(&particles, config.mass_kg);
    let mut invalid_particle_index = u64::MAX;

    match precision {
        Precision::Float64 | Precision::MixedFloat32Fields => {
            let glaser_fields = program
                .glaser_fields
                .iter()
                .copied()
                .map(CudaStaticGlaserF64::from)
                .collect::<Vec<_>>();
            // SAFETY: validation establishes equally sized, non-empty state
            // arrays and at least one valid descriptor. The C wrapper uploads
            // both once, keeps them resident through full and remainder launch
            // chunks, synchronizes, and copies the state back before return.
            let status = unsafe {
                tembeam_cuda_run_static_program_f64(
                    device_index_i32,
                    particles.len(),
                    particles.x.as_mut_ptr(),
                    particles.y.as_mut_ptr(),
                    particles.z.as_mut_ptr(),
                    particles.px.as_mut_ptr(),
                    particles.py.as_mut_ptr(),
                    particles.pz.as_mut_ptr(),
                    glaser_fields.as_ptr(),
                    glaser_fields.len(),
                    program.uniform.electric_v_per_m.as_ptr(),
                    program.uniform.magnetic_t.as_ptr(),
                    config.charge_c,
                    config.mass_kg,
                    config.dt_s,
                    config.steps,
                    remainder_dt_s,
                    integrator.ffi_code(),
                    i32::from(precision == Precision::MixedFloat32Fields),
                    &mut invalid_particle_index,
                )
            };
            check_cuda(status, "run fused static field program f64-state kernel")?;
        }
        Precision::Float32 => {
            let mut x = vec_f32("particle x", &particles.x)?;
            let mut y = vec_f32("particle y", &particles.y)?;
            let mut z = vec_f32("particle z", &particles.z)?;
            let mut px = vec_f32("particle px", &particles.px)?;
            let mut py = vec_f32("particle py", &particles.py)?;
            let mut pz = vec_f32("particle pz", &particles.pz)?;
            let glaser_fields = program
                .glaser_fields
                .iter()
                .copied()
                .map(CudaStaticGlaserF32::from_f64)
                .collect::<Result<Vec<_>, _>>()?;
            let uniform_electric = [
                checked_f32(
                    "program uniform electric x",
                    program.uniform.electric_v_per_m[0],
                )?,
                checked_f32(
                    "program uniform electric y",
                    program.uniform.electric_v_per_m[1],
                )?,
                checked_f32(
                    "program uniform electric z",
                    program.uniform.electric_v_per_m[2],
                )?,
            ];
            let uniform_magnetic = [
                checked_f32("program uniform magnetic x", program.uniform.magnetic_t[0])?,
                checked_f32("program uniform magnetic y", program.uniform.magnetic_t[1])?,
                checked_f32("program uniform magnetic z", program.uniform.magnetic_t[2])?,
            ];
            let remainder_f32 = if remainder_dt_s > 0.0 {
                checked_nonzero_f32("remainder_dt_s", remainder_dt_s)?
            } else {
                0.0
            };
            // SAFETY: the f32 state vectors retain the validated common
            // particle count. Descriptor field arithmetic is f32 while exact
            // f64 validity geometry is embedded in each repr(C) descriptor.
            let status = unsafe {
                tembeam_cuda_run_static_program_f32(
                    device_index_i32,
                    particles.len(),
                    x.as_mut_ptr(),
                    y.as_mut_ptr(),
                    z.as_mut_ptr(),
                    px.as_mut_ptr(),
                    py.as_mut_ptr(),
                    pz.as_mut_ptr(),
                    glaser_fields.as_ptr(),
                    glaser_fields.len(),
                    uniform_electric.as_ptr(),
                    uniform_magnetic.as_ptr(),
                    checked_nonzero_f32("charge_c", config.charge_c)?,
                    checked_nonzero_f32("mass_kg", config.mass_kg)?,
                    checked_nonzero_f32("dt_s", config.dt_s)?,
                    config.steps,
                    remainder_f32,
                    integrator.ffi_code(),
                    &mut invalid_particle_index,
                )
            };
            check_cuda(status, "run fused static field program f32 kernel")?;
            particles.x = x.into_iter().map(f64::from).collect();
            particles.y = y.into_iter().map(f64::from).collect();
            particles.z = z.into_iter().map(f64::from).collect();
            particles.px = px.into_iter().map(f64::from).collect();
            particles.py = py.into_iter().map(f64::from).collect();
            particles.pz = pz.into_iter().map(f64::from).collect();
        }
    }

    if invalid_particle_index != u64::MAX {
        return Err(SimulationError::InvalidInput(format!(
            "particle {invalid_particle_index} reached a predicted midpoint or returned state outside a static field program Glaser validity domain, or produced a non-finite field superposition; extrapolation is disabled"
        )));
    }
    let mut diagnostics =
        finish_diagnostics(&particles, diagnostic_inputs, program.uniform, config)?;
    if remainder_dt_s > 0.0 {
        diagnostics.steps += 1;
        diagnostics.simulated_time_s += remainder_dt_s;
    }
    let mut approximations = vec![
        "static field program ABI v1 supports deterministic uniform plus Glaser superposition"
            .to_owned(),
        "each Glaser opcode uses a third-order near-axis expansion and hard validity domain"
            .to_owned(),
    ];
    match precision {
        Precision::Float64 => {}
        Precision::MixedFloat32Fields => approximations.push(
            "each uniform and Glaser field contribution is rounded float64-to-float32-to-float64 before deterministic float64 superposition"
                .to_owned(),
        ),
        Precision::Float32 => approximations.push(
            "boundary state, field parameters, charge, mass, and step sizes are rounded to float32; hard validity checks and diagnostics use float64"
                .to_owned(),
        ),
    }
    Ok(SimulationOutcome {
        particles,
        diagnostics,
        metadata: RunMetadata {
            backend_requested: "cuda".to_owned(),
            backend_used: match precision {
                Precision::Float64 => Backend::CudaF64,
                Precision::MixedFloat32Fields => Backend::CudaMixedFloat32Fields,
                Precision::Float32 => Backend::CudaF32,
            },
            precision: precision.as_str(),
            state_precision: precision.state_precision(),
            field_precision: precision.field_precision(),
            diagnostics_precision: "float64",
            precision_contract: precision.precision_contract(),
            integrator,
            physical_model:
                "relativistic Lorentz force in a fused static uniform/Glaser field program",
            numerical_method: match integrator {
                Integrator::Boris => "predicted-position midpoint field-program sampling with relativistic Boris momentum rotation and trapezoidal position drift",
                Integrator::HigueraCary => "predicted-position midpoint field-program sampling with Higuera-Cary relativistic momentum rotation and trapezoidal position drift",
            },
            state_time_centering: "synchronized position and mechanical momentum",
            field_representation:
                "static field program ABI v1: uniform SI E/B plus ordered Glaser magnetic opcodes",
            deterministic: true,
            approximations,
            selection_reason: format!(
                "CUDA {} fused static field program selected on device {} ({}, compute {}.{}) for {} ordered fields ({} Glaser opcodes, remainder_dt_s={remainder_dt_s:.17e}); descriptors uploaded once and state copied once",
                precision.as_str(),
                device.index,
                device.name,
                device.compute_major,
                device.compute_minor,
                program.field_count(),
                program.glaser_fields.len(),
            ),
        },
    })
}

fn v2_term_contains(term: &StaticFieldTermV2, position_m: [f64; 3]) -> bool {
    match term {
        StaticFieldTermV2::Uniform(_) => true,
        StaticFieldTermV2::Glaser(field) => field.contains(position_m),
        StaticFieldTermV2::ParallelPlateGap(field) => field.contains(position_m),
        StaticFieldTermV2::MagneticMultipole(field) => field.contains(position_m),
    }
}

fn v2_electric_is_zero(program: &StaticFieldProgramV2) -> bool {
    program.terms.iter().all(|term| match term {
        StaticFieldTermV2::Uniform(field) => field.electric_v_per_m == [0.0; 3],
        StaticFieldTermV2::ParallelPlateGap(field) => field.gap_voltage_v == 0.0,
        StaticFieldTermV2::Glaser(_) | StaticFieldTermV2::MagneticMultipole(_) => true,
    })
}

fn checked_array_f32(name: &str, values: [f64; 3]) -> Result<[f32; 3], SimulationError> {
    Ok([
        checked_f32(&format!("{name} x"), values[0])?,
        checked_f32(&format!("{name} y"), values[1])?,
        checked_f32(&format!("{name} z"), values[2])?,
    ])
}

fn encode_static_program_v2_f64(
    program: &StaticFieldProgramV2,
) -> Result<EncodedStaticProgramV2F64, SimulationError> {
    if program.terms.len() > V2_MAX_OPCODE_COUNT {
        return Err(SimulationError::InvalidInput(format!(
            "static field program v2 has {} terms; CUDA ABI supports at most {V2_MAX_OPCODE_COUNT}",
            program.terms.len()
        )));
    }
    let mut encoded = EncodedStaticProgramV2F64 {
        opcodes: Vec::with_capacity(program.terms.len()),
        uniforms: Vec::new(),
        glasers: Vec::new(),
        gaps: Vec::new(),
        multipoles: Vec::new(),
    };
    for term in &program.terms {
        let (kind, typed_index) = match term {
            StaticFieldTermV2::Uniform(field) => {
                let index = encoded.uniforms.len();
                encoded.uniforms.push(CudaStaticUniformF64 {
                    electric: field.electric_v_per_m,
                    magnetic: field.magnetic_t,
                });
                (V2_KIND_UNIFORM, index)
            }
            StaticFieldTermV2::Glaser(field) => {
                let index = encoded.glasers.len();
                encoded.glasers.push(CudaStaticGlaserF64::from(*field));
                (V2_KIND_GLASER, index)
            }
            StaticFieldTermV2::ParallelPlateGap(field) => {
                let index = encoded.gaps.len();
                encoded.gaps.push(CudaStaticGapF64 {
                    axis: field.axis as u32,
                    reserved_u32: 0,
                    center: field.center_m,
                    gap_length: field.gap_length_m,
                    gap_voltage: field.gap_voltage_v,
                    validity_radius: field.validity_radius_m,
                    reserved_f64: 0.0,
                });
                (V2_KIND_GAP, index)
            }
            StaticFieldTermV2::MagneticMultipole(field) => {
                let index = encoded.multipoles.len();
                encoded.multipoles.push(CudaStaticMultipoleF64 {
                    order: field.order,
                    reserved_u32: 0,
                    strength: field.strength_si,
                    center: field.center_m,
                    orientation_cos: field.orientation_cos,
                    orientation_sin: field.orientation_sin,
                    validity_radius: field.validity_radius_m,
                    validity_z_min: field.validity_z_m[0],
                    validity_z_max: field.validity_z_m[1],
                });
                (V2_KIND_MULTIPOLE, index)
            }
        };
        encoded.opcodes.push(CudaStaticOpcodeV2 {
            kind,
            typed_index: u32::try_from(typed_index).map_err(|_| {
                SimulationError::InvalidInput(
                    "static program v2 typed index exceeds u32".to_owned(),
                )
            })?,
        });
    }
    Ok(encoded)
}

fn encode_static_program_v2_f32(
    program: &StaticFieldProgramV2,
) -> Result<EncodedStaticProgramV2F32, SimulationError> {
    if program.terms.len() > V2_MAX_OPCODE_COUNT {
        return Err(SimulationError::InvalidInput(format!(
            "static field program v2 has {} terms; CUDA ABI supports at most {V2_MAX_OPCODE_COUNT}",
            program.terms.len()
        )));
    }
    let mut encoded = EncodedStaticProgramV2F32 {
        opcodes: Vec::with_capacity(program.terms.len()),
        uniforms: Vec::new(),
        glasers: Vec::new(),
        gaps: Vec::new(),
        multipoles: Vec::new(),
    };
    for term in &program.terms {
        let (kind, typed_index) = match term {
            StaticFieldTermV2::Uniform(field) => {
                let index = encoded.uniforms.len();
                encoded.uniforms.push(CudaStaticUniformF32 {
                    electric: checked_array_f32(
                        "program v2 uniform electric",
                        field.electric_v_per_m,
                    )?,
                    magnetic: checked_array_f32("program v2 uniform magnetic", field.magnetic_t)?,
                });
                (V2_KIND_UNIFORM, index)
            }
            StaticFieldTermV2::Glaser(field) => {
                let index = encoded.glasers.len();
                encoded.glasers.push(CudaStaticGlaserF32::from_f64(*field)?);
                (V2_KIND_GLASER, index)
            }
            StaticFieldTermV2::ParallelPlateGap(field) => {
                let index = encoded.gaps.len();
                let gap_length = checked_nonzero_f32("program v2 gap length", field.gap_length_m)?;
                let center = checked_array_f32("program v2 gap center", field.center_m)?;
                let half_gap = 0.5_f32 * gap_length;
                let center_axis = center[field.axis.index()];
                if half_gap == 0.0
                    || !(center_axis - half_gap < center_axis
                        && center_axis < center_axis + half_gap)
                {
                    return Err(SimulationError::InvalidInput(format!(
                        "program v2 gap support faces collapse at float32 center/length ({:.17e} m, {:.17e} m)",
                        field.center_m[field.axis.index()], field.gap_length_m
                    )));
                }
                let gap_voltage = checked_f32("program v2 gap voltage", field.gap_voltage_v)?;
                if !(-gap_voltage / gap_length).is_finite() {
                    return Err(SimulationError::InvalidInput(format!(
                        "program v2 gap interior electric field overflows float32 for voltage {:.17e} V and length {:.17e} m",
                        field.gap_voltage_v, field.gap_length_m
                    )));
                }
                encoded.gaps.push(CudaStaticGapF32 {
                    axis: field.axis as u32,
                    reserved_u32: 0,
                    center,
                    gap_length,
                    gap_voltage,
                    reserved_padding: 0,
                    validity_center: field.center_m,
                    validity_radius: field.validity_radius_m,
                });
                (V2_KIND_GAP, index)
            }
            StaticFieldTermV2::MagneticMultipole(field) => {
                let index = encoded.multipoles.len();
                encoded.multipoles.push(CudaStaticMultipoleF32 {
                    order: field.order,
                    reserved_u32: 0,
                    strength: checked_f32("program v2 multipole strength", field.strength_si)?,
                    center: checked_array_f32("program v2 multipole center", field.center_m)?,
                    orientation_cos: checked_f32(
                        "program v2 multipole orientation cosine",
                        field.orientation_cos,
                    )?,
                    orientation_sin: checked_f32(
                        "program v2 multipole orientation sine",
                        field.orientation_sin,
                    )?,
                    validity_center: field.center_m,
                    validity_orientation_cos: field.orientation_cos,
                    validity_orientation_sin: field.orientation_sin,
                    validity_radius: field.validity_radius_m,
                    validity_z_min: field.validity_z_m[0],
                    validity_z_max: field.validity_z_m[1],
                });
                (V2_KIND_MULTIPOLE, index)
            }
        };
        encoded.opcodes.push(CudaStaticOpcodeV2 {
            kind,
            typed_index: u32::try_from(typed_index).map_err(|_| {
                SimulationError::InvalidInput(
                    "static program v2 typed index exceeds u32".to_owned(),
                )
            })?,
        });
    }
    Ok(encoded)
}

fn checked_v3_offset(name: &str, value: usize) -> Result<u64, SimulationError> {
    u64::try_from(value).map_err(|_| {
        SimulationError::InvalidInput(format!(
            "static field program v3 {name} exceeds the u64 descriptor range"
        ))
    })
}

fn v3_map_bounds(map: &RectilinearFieldMap) -> [f64; 6] {
    [
        map.x_m[0],
        map.x_m[map.x_m.len() - 1],
        map.y_m[0],
        map.y_m[map.y_m.len() - 1],
        map.z_m[0],
        map.z_m[map.z_m.len() - 1],
    ]
}

fn append_v3_map_f64(
    map: &RectilinearFieldMap,
    maps: &mut Vec<CudaRectilinearMapV3>,
    axes: &mut Vec<f64>,
    fields: &mut Vec<f64>,
) -> Result<usize, SimulationError> {
    let map_index = maps.len();
    let x_offset = axes.len();
    axes.extend_from_slice(&map.x_m);
    let y_offset = axes.len();
    axes.extend_from_slice(&map.y_m);
    let z_offset = axes.len();
    axes.extend_from_slice(&map.z_m);
    let field_offset = fields.len();
    for component in 0..3 {
        fields.extend(map.electric_v_per_m.iter().map(|row| row[component]));
    }
    for component in 0..3 {
        fields.extend(map.magnetic_t.iter().map(|row| row[component]));
    }
    maps.push(CudaRectilinearMapV3 {
        x_offset: checked_v3_offset("x-axis scalar offset", x_offset)?,
        y_offset: checked_v3_offset("y-axis scalar offset", y_offset)?,
        z_offset: checked_v3_offset("z-axis scalar offset", z_offset)?,
        field_offset: checked_v3_offset("field scalar offset", field_offset)?,
        nx: checked_v3_offset("x-axis length", map.x_m.len())?,
        ny: checked_v3_offset("y-axis length", map.y_m.len())?,
        nz: checked_v3_offset("z-axis length", map.z_m.len())?,
        out_of_bounds_policy: map.out_of_bounds.ffi_code() as u32,
        reserved_zero: 0,
        bounds: v3_map_bounds(map),
    });
    Ok(map_index)
}

fn append_v3_map_f32(
    map: &RectilinearFieldMap,
    maps: &mut Vec<CudaRectilinearMapV3>,
    axes: &mut Vec<f32>,
    fields: &mut Vec<f32>,
) -> Result<usize, SimulationError> {
    let encoded = F32Map::from_f64(map)?;
    let map_index = maps.len();
    let x_offset = axes.len();
    axes.extend_from_slice(&encoded.x);
    let y_offset = axes.len();
    axes.extend_from_slice(&encoded.y);
    let z_offset = axes.len();
    axes.extend_from_slice(&encoded.z);
    let field_offset = fields.len();
    for component in 0..3 {
        fields.extend(encoded.electric.iter().map(|row| row[component]));
    }
    for component in 0..3 {
        fields.extend(encoded.magnetic.iter().map(|row| row[component]));
    }
    maps.push(CudaRectilinearMapV3 {
        x_offset: checked_v3_offset("x-axis scalar offset", x_offset)?,
        y_offset: checked_v3_offset("y-axis scalar offset", y_offset)?,
        z_offset: checked_v3_offset("z-axis scalar offset", z_offset)?,
        field_offset: checked_v3_offset("field scalar offset", field_offset)?,
        nx: checked_v3_offset("x-axis length", encoded.x.len())?,
        ny: checked_v3_offset("y-axis length", encoded.y.len())?,
        nz: checked_v3_offset("z-axis length", encoded.z.len())?,
        out_of_bounds_policy: encoded.policy.ffi_code() as u32,
        reserved_zero: 0,
        bounds: [
            encoded.original_bounds[0][0],
            encoded.original_bounds[0][1],
            encoded.original_bounds[1][0],
            encoded.original_bounds[1][1],
            encoded.original_bounds[2][0],
            encoded.original_bounds[2][1],
        ],
    });
    Ok(map_index)
}

fn encode_static_program_v3_f64(
    program: &StaticFieldProgramV3,
    precision: Precision,
) -> Result<EncodedStaticProgramV3F64, SimulationError> {
    program.validate()?;
    if !matches!(
        precision,
        Precision::Float64 | Precision::MixedFloat32Fields
    ) {
        return Err(SimulationError::InvalidInput(
            "binary64-state v3 CUDA encoding requires float64 or mixed_float32_fields".to_owned(),
        ));
    }
    let mut encoded = EncodedStaticProgramV3F64 {
        opcodes: Vec::with_capacity(program.terms.len()),
        uniforms: Vec::new(),
        glasers: Vec::new(),
        gaps: Vec::new(),
        multipoles: Vec::new(),
        maps: Vec::with_capacity(program.map_count()),
        map_scalars: if precision == Precision::Float64 {
            EncodedMapScalarsV3F64State::Float64 {
                axes: Vec::new(),
                fields: Vec::new(),
            }
        } else {
            EncodedMapScalarsV3F64State::Float32 {
                axes: Vec::new(),
                fields: Vec::new(),
            }
        },
    };
    for term in &program.terms {
        let (kind, typed_index) = match term {
            StaticFieldTermV3::Analytical(StaticFieldTermV2::Uniform(field)) => {
                let index = encoded.uniforms.len();
                encoded.uniforms.push(CudaStaticUniformF64 {
                    electric: field.electric_v_per_m,
                    magnetic: field.magnetic_t,
                });
                (V2_KIND_UNIFORM, index)
            }
            StaticFieldTermV3::Analytical(StaticFieldTermV2::Glaser(field)) => {
                let index = encoded.glasers.len();
                encoded.glasers.push(CudaStaticGlaserF64::from(*field));
                (V2_KIND_GLASER, index)
            }
            StaticFieldTermV3::Analytical(StaticFieldTermV2::ParallelPlateGap(field)) => {
                let index = encoded.gaps.len();
                encoded.gaps.push(CudaStaticGapF64 {
                    axis: field.axis as u32,
                    reserved_u32: 0,
                    center: field.center_m,
                    gap_length: field.gap_length_m,
                    gap_voltage: field.gap_voltage_v,
                    validity_radius: field.validity_radius_m,
                    reserved_f64: 0.0,
                });
                (V2_KIND_GAP, index)
            }
            StaticFieldTermV3::Analytical(StaticFieldTermV2::MagneticMultipole(field)) => {
                let index = encoded.multipoles.len();
                encoded.multipoles.push(CudaStaticMultipoleF64 {
                    order: field.order,
                    reserved_u32: 0,
                    strength: field.strength_si,
                    center: field.center_m,
                    orientation_cos: field.orientation_cos,
                    orientation_sin: field.orientation_sin,
                    validity_radius: field.validity_radius_m,
                    validity_z_min: field.validity_z_m[0],
                    validity_z_max: field.validity_z_m[1],
                });
                (V2_KIND_MULTIPOLE, index)
            }
            StaticFieldTermV3::RectilinearMap(map) => {
                let index = match &mut encoded.map_scalars {
                    EncodedMapScalarsV3F64State::Float64 { axes, fields } => {
                        append_v3_map_f64(map, &mut encoded.maps, axes, fields)?
                    }
                    EncodedMapScalarsV3F64State::Float32 { axes, fields } => {
                        append_v3_map_f32(map, &mut encoded.maps, axes, fields)?
                    }
                };
                (V3_KIND_RECTILINEAR_MAP, index)
            }
        };
        encoded.opcodes.push(CudaStaticOpcodeV2 {
            kind,
            typed_index: u32::try_from(typed_index).map_err(|_| {
                SimulationError::InvalidInput(
                    "static field program v3 typed index exceeds u32".to_owned(),
                )
            })?,
        });
    }
    Ok(encoded)
}

fn encode_static_program_v3_f32(
    program: &StaticFieldProgramV3,
) -> Result<EncodedStaticProgramV3F32, SimulationError> {
    program.validate()?;
    let mut encoded = EncodedStaticProgramV3F32 {
        opcodes: Vec::with_capacity(program.terms.len()),
        uniforms: Vec::new(),
        glasers: Vec::new(),
        gaps: Vec::new(),
        multipoles: Vec::new(),
        maps: Vec::with_capacity(program.map_count()),
        map_axes: Vec::new(),
        map_fields: Vec::new(),
    };
    for term in &program.terms {
        let (kind, typed_index) = match term {
            StaticFieldTermV3::Analytical(StaticFieldTermV2::Uniform(field)) => {
                let index = encoded.uniforms.len();
                encoded.uniforms.push(CudaStaticUniformF32 {
                    electric: checked_array_f32(
                        "program v3 uniform electric",
                        field.electric_v_per_m,
                    )?,
                    magnetic: checked_array_f32("program v3 uniform magnetic", field.magnetic_t)?,
                });
                (V2_KIND_UNIFORM, index)
            }
            StaticFieldTermV3::Analytical(StaticFieldTermV2::Glaser(field)) => {
                let index = encoded.glasers.len();
                encoded.glasers.push(CudaStaticGlaserF32::from_f64(*field)?);
                (V2_KIND_GLASER, index)
            }
            StaticFieldTermV3::Analytical(StaticFieldTermV2::ParallelPlateGap(field)) => {
                let index = encoded.gaps.len();
                let gap_length = checked_nonzero_f32("program v3 gap length", field.gap_length_m)?;
                let center = checked_array_f32("program v3 gap center", field.center_m)?;
                let half_gap = 0.5_f32 * gap_length;
                let center_axis = center[field.axis.index()];
                if half_gap == 0.0
                    || !(center_axis - half_gap < center_axis
                        && center_axis < center_axis + half_gap)
                {
                    return Err(SimulationError::InvalidInput(format!(
                        "program v3 gap support faces collapse at float32 center/length ({:.17e} m, {:.17e} m)",
                        field.center_m[field.axis.index()], field.gap_length_m
                    )));
                }
                let gap_voltage = checked_f32("program v3 gap voltage", field.gap_voltage_v)?;
                if !(-gap_voltage / gap_length).is_finite() {
                    return Err(SimulationError::InvalidInput(format!(
                        "program v3 gap interior electric field overflows float32 for voltage {:.17e} V and length {:.17e} m",
                        field.gap_voltage_v, field.gap_length_m
                    )));
                }
                encoded.gaps.push(CudaStaticGapF32 {
                    axis: field.axis as u32,
                    reserved_u32: 0,
                    center,
                    gap_length,
                    gap_voltage,
                    reserved_padding: 0,
                    validity_center: field.center_m,
                    validity_radius: field.validity_radius_m,
                });
                (V2_KIND_GAP, index)
            }
            StaticFieldTermV3::Analytical(StaticFieldTermV2::MagneticMultipole(field)) => {
                let index = encoded.multipoles.len();
                encoded.multipoles.push(CudaStaticMultipoleF32 {
                    order: field.order,
                    reserved_u32: 0,
                    strength: checked_f32("program v3 multipole strength", field.strength_si)?,
                    center: checked_array_f32("program v3 multipole center", field.center_m)?,
                    orientation_cos: checked_f32(
                        "program v3 multipole orientation cosine",
                        field.orientation_cos,
                    )?,
                    orientation_sin: checked_f32(
                        "program v3 multipole orientation sine",
                        field.orientation_sin,
                    )?,
                    validity_center: field.center_m,
                    validity_orientation_cos: field.orientation_cos,
                    validity_orientation_sin: field.orientation_sin,
                    validity_radius: field.validity_radius_m,
                    validity_z_min: field.validity_z_m[0],
                    validity_z_max: field.validity_z_m[1],
                });
                (V2_KIND_MULTIPOLE, index)
            }
            StaticFieldTermV3::RectilinearMap(map) => (
                V3_KIND_RECTILINEAR_MAP,
                append_v3_map_f32(
                    map,
                    &mut encoded.maps,
                    &mut encoded.map_axes,
                    &mut encoded.map_fields,
                )?,
            ),
        };
        encoded.opcodes.push(CudaStaticOpcodeV2 {
            kind,
            typed_index: u32::try_from(typed_index).map_err(|_| {
                SimulationError::InvalidInput(
                    "static field program v3 typed index exceeds u32".to_owned(),
                )
            })?,
        });
    }
    Ok(encoded)
}

/// Owning CUDA prepared-program handle.  The opaque CUDA allocation is
/// accessed only through the PyO3/Rust mutex which owns this value.
#[derive(Debug)]
pub(crate) struct PreparedCudaStaticFieldProgramV2 {
    handle: *mut c_void,
    program: StaticFieldProgramV2,
    precision: Precision,
    integrator: Integrator,
    device: CudaDeviceInfo,
}

// CUDA Runtime handles are device-ordinal affine rather than host-thread
// affine. Every C ABI entry point calls cudaSetDevice, and callers serialize a
// handle, so moving this owner between Python worker threads is safe.
unsafe impl Send for PreparedCudaStaticFieldProgramV2 {}

impl PreparedCudaStaticFieldProgramV2 {
    pub(crate) fn new(
        program: StaticFieldProgramV2,
        precision: Precision,
        integrator: Integrator,
        device_index: usize,
    ) -> Result<Self, SimulationError> {
        program.validate()?;
        let available_devices = device_count()?;
        if available_devices == 0 {
            return Err(SimulationError::BackendUnavailable(
                "the CUDA runtime reported no visible device".to_owned(),
            ));
        }
        if device_index >= available_devices {
            return Err(SimulationError::InvalidInput(format!(
                "CUDA device_index {device_index} is out of range; {available_devices} device(s) are visible"
            )));
        }
        let device = device_info(device_index)?;
        let device_index_i32 = c_int::try_from(device_index).map_err(|_| {
            SimulationError::InvalidInput(format!(
                "CUDA device index {device_index} is out of range"
            ))
        })?;
        let mut handle = std::ptr::null_mut();
        let mut call_status = CudaPreparedV2CallStatus::default();
        let status = match precision {
            Precision::Float64 | Precision::MixedFloat32Fields => {
                let encoded = encode_static_program_v2_f64(&program)?;
                let view = encoded.view();
                // SAFETY: the C function synchronously copies the complete
                // descriptor before returning and initializes `handle`.
                unsafe {
                    tembeam_cuda_prepare_static_program_v2_f64(
                        device_index_i32,
                        &view,
                        &mut handle,
                        &mut call_status,
                    )
                }
            }
            Precision::Float32 => {
                // Encoding here deliberately performs every exact f32
                // representability, face-collapse and field-overflow check.
                let encoded = encode_static_program_v2_f32(&program)?;
                let view = encoded.view();
                unsafe {
                    tembeam_cuda_prepare_static_program_v2_f32(
                        device_index_i32,
                        &view,
                        &mut handle,
                        &mut call_status,
                    )
                }
            }
        };
        check_prepared_cuda(status, call_status, "prepare static field program v2")?;
        if handle.is_null() {
            return Err(SimulationError::BackendFailure(
                "CUDA prepared-program creation succeeded without returning a handle".to_owned(),
            ));
        }
        Ok(Self {
            handle,
            program,
            precision,
            integrator,
            device,
        })
    }

    pub(crate) fn info(&self) -> Result<PreparedCudaStaticProgramV2Info, SimulationError> {
        if self.handle.is_null() {
            return Err(SimulationError::BackendFailure(
                "prepared CUDA static field program v2 is closed".to_owned(),
            ));
        }
        let mut info = PreparedCudaStaticProgramV2Info::default();
        let status = unsafe {
            match self.precision {
                Precision::Float32 => {
                    tembeam_cuda_prepared_static_program_v2_f32_info(self.handle, &mut info)
                }
                Precision::Float64 | Precision::MixedFloat32Fields => {
                    tembeam_cuda_prepared_static_program_v2_f64_info(self.handle, &mut info)
                }
            }
        };
        check_cuda(status, "query prepared static field program v2")?;
        Ok(info)
    }

    pub(crate) fn device(&self) -> &CudaDeviceInfo {
        &self.device
    }

    pub(crate) fn resident_info(&self) -> Result<ResidentCudaStaticProgramV2Info, SimulationError> {
        if self.handle.is_null() {
            return Err(SimulationError::BackendFailure(
                "resident CUDA static field program v2 is closed".to_owned(),
            ));
        }
        let mut info = ResidentCudaStaticProgramV2Info::default();
        let status = unsafe {
            match self.precision {
                Precision::Float32 => {
                    tembeam_cuda_resident_static_program_v2_f32_info(self.handle, &mut info)
                }
                Precision::Float64 | Precision::MixedFloat32Fields => {
                    tembeam_cuda_resident_static_program_v2_f64_info(self.handle, &mut info)
                }
            }
        };
        check_cuda(status, "query resident static field program v2")?;
        Ok(info)
    }

    pub(crate) fn resident_event_info(&self) -> Result<ResidentCudaEventV1Info, SimulationError> {
        if self.handle.is_null() {
            return Err(SimulationError::BackendFailure(
                "resident CUDA static field program v2 is closed".to_owned(),
            ));
        }
        let mut info = ResidentCudaEventV1Info::default();
        let status = unsafe {
            match self.precision {
                Precision::Float32 => {
                    tembeam_cuda_resident_static_program_v2_event_info_f32(self.handle, &mut info)
                }
                Precision::Float64 | Precision::MixedFloat32Fields => {
                    tembeam_cuda_resident_static_program_v2_event_info_f64(self.handle, &mut info)
                }
            }
        };
        check_cuda(status, "query resident static field program v2 event info")?;
        Ok(info)
    }

    pub(crate) fn resident_geometry_info_v2(
        &self,
    ) -> Result<ResidentCudaGeometryV2Info, SimulationError> {
        if self.handle.is_null() {
            return Err(SimulationError::BackendFailure(
                "resident CUDA static field program v2 is closed".to_owned(),
            ));
        }
        let mut info = ResidentCudaGeometryV2Info::default();
        let status = unsafe {
            match self.precision {
                Precision::Float32 => tembeam_cuda_resident_static_program_v2_geometry_info_f32(
                    self.handle,
                    &mut info,
                ),
                Precision::Float64 | Precision::MixedFloat32Fields => {
                    tembeam_cuda_resident_static_program_v2_geometry_info_f64(
                        self.handle,
                        &mut info,
                    )
                }
            }
        };
        check_cuda(
            status,
            "query resident static field program v2 geometry info",
        )?;
        if info.device_index != self.device.index as i32 {
            return Err(SimulationError::BackendFailure(format!(
                "resident CUDA geometry-v2 telemetry reported device {} for handle device {}",
                info.device_index, self.device.index
            )));
        }
        Ok(info)
    }

    pub(crate) fn load_resident_state(
        &mut self,
        particles: &ParticleBatch,
    ) -> Result<(), SimulationError> {
        if self.handle.is_null() {
            return Err(SimulationError::BackendFailure(
                "resident CUDA static field program v2 is closed".to_owned(),
            ));
        }
        particles.validate()?;
        for particle_index in 0..particles.len() {
            let position = [
                particles.x[particle_index],
                particles.y[particle_index],
                particles.z[particle_index],
            ];
            for (term_index, term) in self.program.terms.iter().enumerate() {
                if !v2_term_contains(term, position) {
                    return Err(SimulationError::InvalidInput(format!(
                        "particle {particle_index} initial position is outside resident static field program v2 term {term_index} ({}) validity domain",
                        term.kind()
                    )));
                }
            }
        }
        let mut call_status = CudaPreparedV2CallStatus::default();
        let status = match self.precision {
            Precision::Float64 | Precision::MixedFloat32Fields => unsafe {
                tembeam_cuda_load_resident_static_program_v2_f64(
                    self.handle,
                    particles.len(),
                    particles.x.as_ptr(),
                    particles.y.as_ptr(),
                    particles.z.as_ptr(),
                    particles.px.as_ptr(),
                    particles.py.as_ptr(),
                    particles.pz.as_ptr(),
                    &mut call_status,
                )
            },
            Precision::Float32 => {
                let x = vec_f32("particle x", &particles.x)?;
                let y = vec_f32("particle y", &particles.y)?;
                let z = vec_f32("particle z", &particles.z)?;
                let px = vec_f32("particle px", &particles.px)?;
                let py = vec_f32("particle py", &particles.py)?;
                let pz = vec_f32("particle pz", &particles.pz)?;
                for particle_index in 0..particles.len() {
                    let position = [
                        f64::from(x[particle_index]),
                        f64::from(y[particle_index]),
                        f64::from(z[particle_index]),
                    ];
                    for (term_index, term) in self.program.terms.iter().enumerate() {
                        if !v2_term_contains(term, position) {
                            return Err(SimulationError::InvalidInput(format!(
                                "particle {particle_index} float32-rounded initial position is outside resident static field program v2 term {term_index} ({}) validity domain",
                                term.kind()
                            )));
                        }
                    }
                }
                unsafe {
                    tembeam_cuda_load_resident_static_program_v2_f32(
                        self.handle,
                        particles.len(),
                        x.as_ptr(),
                        y.as_ptr(),
                        z.as_ptr(),
                        px.as_ptr(),
                        py.as_ptr(),
                        pz.as_ptr(),
                        &mut call_status,
                    )
                }
            }
        };
        check_prepared_cuda(status, call_status, "load resident static field program v2")
    }

    /// Configure the device crossing queue after resident state upload and
    /// before the first advance. Start-on-plane suppression observes the
    /// uploaded execution-precision state; a caller that records ownership
    /// from unrounded host f64 state must handle possible float32 rounding
    /// differences explicitly.
    pub(crate) fn configure_resident_plane_events(
        &mut self,
        planes: &[ResidentCudaPlaneV1],
        event_capacity: usize,
    ) -> Result<(), SimulationError> {
        if self.handle.is_null() {
            return Err(SimulationError::BackendFailure(
                "resident CUDA static field program v2 is closed".to_owned(),
            ));
        }
        if planes.is_empty() {
            return Err(SimulationError::InvalidInput(
                "resident CUDA event configuration requires at least one plane".to_owned(),
            ));
        }
        if event_capacity == 0 {
            return Err(SimulationError::InvalidInput(
                "resident CUDA event capacity must be greater than zero".to_owned(),
            ));
        }
        let mut call_status = CudaPreparedV2CallStatus::default();
        let status = unsafe {
            match self.precision {
                Precision::Float32 => tembeam_cuda_configure_resident_static_program_v2_events_f32(
                    self.handle,
                    planes.as_ptr(),
                    planes.len(),
                    event_capacity,
                    &mut call_status,
                ),
                Precision::Float64 | Precision::MixedFloat32Fields => {
                    tembeam_cuda_configure_resident_static_program_v2_events_f64(
                        self.handle,
                        planes.as_ptr(),
                        planes.len(),
                        event_capacity,
                        &mut call_status,
                    )
                }
            }
        };
        check_prepared_cuda(
            status,
            call_status,
            "configure resident static field program v2 plane events",
        )
    }

    /// Configure the single WP-032 v2 geometry owner. The three immutable
    /// descriptor arrays share one tagged bounded event queue and one status
    /// array; the legacy v1 passive-plane queue remains mutually exclusive.
    pub(crate) fn configure_resident_geometry_v2(
        &mut self,
        planes: &[ResidentCudaPlaneV1],
        apertures: &[ResidentCudaApertureV2],
        domains: &[ResidentCudaTrackingDomainV2],
        event_capacity: usize,
        track_energy_drift: bool,
        diagnostic_mass_kg: f64,
    ) -> Result<(), SimulationError> {
        if self.handle.is_null() {
            return Err(SimulationError::BackendFailure(
                "resident CUDA static field program v2 is closed".to_owned(),
            ));
        }
        if planes.is_empty() && apertures.is_empty() && domains.is_empty() {
            return Err(SimulationError::InvalidInput(
                "resident CUDA geometry-v2 configuration requires at least one descriptor"
                    .to_owned(),
            ));
        }
        if event_capacity == 0 {
            return Err(SimulationError::InvalidInput(
                "resident CUDA geometry-v2 event capacity must be greater than zero".to_owned(),
            ));
        }
        if !diagnostic_mass_kg.is_finite() || diagnostic_mass_kg <= 0.0 {
            return Err(SimulationError::InvalidInput(
                "resident CUDA geometry-v2 diagnostic mass must be finite and positive".to_owned(),
            ));
        }
        let plane_ptr = if planes.is_empty() {
            std::ptr::null()
        } else {
            planes.as_ptr()
        };
        let aperture_ptr = if apertures.is_empty() {
            std::ptr::null()
        } else {
            apertures.as_ptr()
        };
        let domain_ptr = if domains.is_empty() {
            std::ptr::null()
        } else {
            domains.as_ptr()
        };
        let mut call_status = CudaPreparedV2CallStatus::default();
        let status = unsafe {
            match self.precision {
                Precision::Float32 => {
                    tembeam_cuda_configure_resident_static_program_v2_geometry_f32(
                        self.handle,
                        plane_ptr,
                        planes.len(),
                        aperture_ptr,
                        apertures.len(),
                        domain_ptr,
                        domains.len(),
                        event_capacity,
                        i32::from(track_energy_drift),
                        diagnostic_mass_kg,
                        &mut call_status,
                    )
                }
                Precision::Float64 | Precision::MixedFloat32Fields => {
                    tembeam_cuda_configure_resident_static_program_v2_geometry_f64(
                        self.handle,
                        plane_ptr,
                        planes.len(),
                        aperture_ptr,
                        apertures.len(),
                        domain_ptr,
                        domains.len(),
                        event_capacity,
                        i32::from(track_energy_drift),
                        diagnostic_mass_kg,
                        &mut call_status,
                    )
                }
            }
        };
        check_prepared_cuda(
            status,
            call_status,
            "configure resident static field program v2 geometry",
        )?;
        let info = self.resident_geometry_info_v2()?;
        if info.contract_version != 2
            || info.configured == 0
            || info.plane_count != planes.len()
            || info.aperture_count != apertures.len()
            || info.domain_count != domains.len()
            || (info.conservation_tracked != 0) != track_energy_drift
        {
            return Err(SimulationError::BackendFailure(
                "resident CUDA geometry-v2 configuration returned invalid telemetry".to_owned(),
            ));
        }
        if info.failed != 0 {
            if info.failure_kind == 3 || info.overflow_count > 0 {
                return Err(SimulationError::BackendFailure(format!(
                    "resident CUDA geometry-v2 event capacity {} overflowed by {} event(s) during initial ownership",
                    info.event_capacity, info.overflow_count
                )));
            }
            return Err(SimulationError::NumericalFailure(format!(
                "resident CUDA geometry-v2 initial ownership failed for particle {}",
                info.failure_particle
            )));
        }
        Ok(())
    }

    pub(crate) fn advance_resident(
        &mut self,
        config: SimulationConfig,
        steps: u64,
    ) -> Result<(), SimulationError> {
        if self.handle.is_null() {
            return Err(SimulationError::BackendFailure(
                "resident CUDA static field program v2 is closed".to_owned(),
            ));
        }
        config.validate()?;
        if steps == 0 {
            return Err(SimulationError::InvalidInput(
                "resident CUDA advance steps must be greater than zero".to_owned(),
            ));
        }
        let mut failure_particle = u64::MAX;
        let mut failure_step = u64::MAX;
        let mut failure_opcode = u64::MAX;
        let mut failure_stage = u32::MAX;
        let mut call_status = CudaPreparedV2CallStatus::default();
        let status = match self.precision {
            Precision::Float64 | Precision::MixedFloat32Fields => unsafe {
                tembeam_cuda_advance_resident_static_program_v2_f64(
                    self.handle,
                    config.charge_c,
                    config.mass_kg,
                    config.dt_s,
                    steps,
                    self.integrator.ffi_code(),
                    i32::from(self.precision == Precision::MixedFloat32Fields),
                    &mut failure_particle,
                    &mut failure_step,
                    &mut failure_opcode,
                    &mut failure_stage,
                    &mut call_status,
                )
            },
            Precision::Float32 => unsafe {
                tembeam_cuda_advance_resident_static_program_v2_f32(
                    self.handle,
                    checked_nonzero_f32("charge_c", config.charge_c)?,
                    checked_nonzero_f32("mass_kg", config.mass_kg)?,
                    checked_nonzero_f32("dt_s", config.dt_s)?,
                    steps,
                    self.integrator.ffi_code(),
                    &mut failure_particle,
                    &mut failure_step,
                    &mut failure_opcode,
                    &mut failure_stage,
                    &mut call_status,
                )
            },
        };
        check_prepared_cuda(
            status,
            call_status,
            "advance resident static field program v2",
        )?;
        if failure_particle != u64::MAX {
            let context = format!(
                "particle {failure_particle}, global step {failure_step}, opcode {failure_opcode}"
            );
            if failure_stage == 4 {
                let event_info = self.resident_event_info()?;
                if event_info.configured == 0 || event_info.overflow_count == 0 {
                    return Err(SimulationError::BackendFailure(format!(
                        "{context}: resident CUDA returned an event-overflow failure without matching event telemetry"
                    )));
                }
                return Err(SimulationError::BackendFailure(format!(
                    "{context}: resident CUDA plane-event capacity {} overflowed by {} event(s)",
                    event_info.event_capacity, event_info.overflow_count
                )));
            }
            if failure_stage == 3 {
                let event_info = self.resident_event_info()?;
                if event_info.configured != 0 {
                    return Err(SimulationError::NumericalFailure(format!(
                        "{context}: particle state, electric-work accumulation, or resident plane-event interpolation became non-finite"
                    )));
                }
            }
            return match failure_stage {
                0 => Err(SimulationError::InvalidInput(format!(
                    "{context}: predicted midpoint is outside the opcode hard validity domain"
                ))),
                1 => Err(SimulationError::InvalidInput(format!(
                    "{context}: returned state is outside the opcode hard validity domain"
                ))),
                2 => Err(SimulationError::NumericalFailure(format!(
                    "{context}: field term or ordered superposition produced a non-finite value"
                ))),
                _ => Err(SimulationError::NumericalFailure(format!(
                    "{context}: particle state or electric-work accumulation became non-finite"
                ))),
            };
        }
        Ok(())
    }

    pub(crate) fn advance_resident_geometry_v2(
        &mut self,
        config: SimulationConfig,
        steps: u64,
    ) -> Result<u64, SimulationError> {
        if self.handle.is_null() {
            return Err(SimulationError::BackendFailure(
                "resident CUDA static field program v2 is closed".to_owned(),
            ));
        }
        config.validate()?;
        if steps == 0 {
            return Err(SimulationError::InvalidInput(
                "resident CUDA geometry-v2 advance steps must be greater than zero".to_owned(),
            ));
        }
        let before = self.resident_geometry_info_v2()?;
        if before.configured == 0 {
            return Err(SimulationError::InvalidInput(
                "resident CUDA geometry v2 is not configured".to_owned(),
            ));
        }
        if before.failed != 0 {
            return Err(SimulationError::BackendFailure(
                "resident CUDA geometry-v2 owner is failed and cannot be advanced".to_owned(),
            ));
        }
        if before.active_count == 0 {
            return Err(SimulationError::InvalidInput(
                "resident CUDA geometry-v2 cohort has no active particles".to_owned(),
            ));
        }
        let mut advanced_steps = 0_u64;
        let mut failure_particle = u64::MAX;
        let mut failure_step = u64::MAX;
        let mut failure_opcode = u64::MAX;
        let mut failure_stage = u32::MAX;
        let mut call_status = CudaPreparedV2CallStatus::default();
        let status = match self.precision {
            Precision::Float64 | Precision::MixedFloat32Fields => unsafe {
                tembeam_cuda_advance_resident_static_program_v2_apertures_f64(
                    self.handle,
                    config.charge_c,
                    config.mass_kg,
                    config.dt_s,
                    steps,
                    self.integrator.ffi_code(),
                    i32::from(self.precision == Precision::MixedFloat32Fields),
                    &mut advanced_steps,
                    &mut failure_particle,
                    &mut failure_step,
                    &mut failure_opcode,
                    &mut failure_stage,
                    &mut call_status,
                )
            },
            Precision::Float32 => unsafe {
                tembeam_cuda_advance_resident_static_program_v2_apertures_f32(
                    self.handle,
                    checked_nonzero_f32("charge_c", config.charge_c)?,
                    checked_nonzero_f32("mass_kg", config.mass_kg)?,
                    checked_nonzero_f32("dt_s", config.dt_s)?,
                    steps,
                    self.integrator.ffi_code(),
                    &mut advanced_steps,
                    &mut failure_particle,
                    &mut failure_step,
                    &mut failure_opcode,
                    &mut failure_stage,
                    &mut call_status,
                )
            },
        };
        check_prepared_cuda(
            status,
            call_status,
            "advance resident static field program v2 geometry",
        )?;
        if failure_particle != u64::MAX || failure_stage != u32::MAX {
            let context = format!(
                "particle {failure_particle}, global step {failure_step}, opcode {failure_opcode}"
            );
            if failure_stage == 4 {
                let info = self.resident_geometry_info_v2()?;
                return Err(SimulationError::BackendFailure(format!(
                    "{context}: resident CUDA geometry-v2 event capacity {} overflowed by {} event(s)",
                    info.event_capacity, info.overflow_count
                )));
            }
            if failure_stage == 3 {
                return Err(SimulationError::NumericalFailure(format!(
                    "{context}: particle state, electric-work accumulation, or geometry-v2 localization became non-finite"
                )));
            }
            return match failure_stage {
                0 => Err(SimulationError::InvalidInput(format!(
                    "{context}: predicted midpoint is outside the opcode hard validity domain"
                ))),
                1 => Err(SimulationError::InvalidInput(format!(
                    "{context}: returned state is outside the opcode hard validity domain"
                ))),
                2 => Err(SimulationError::NumericalFailure(format!(
                    "{context}: field term or ordered superposition produced a non-finite value"
                ))),
                _ => Err(SimulationError::NumericalFailure(format!(
                    "{context}: resident CUDA geometry-v2 execution failed"
                ))),
            };
        }
        if advanced_steps == 0 || advanced_steps > steps {
            return Err(SimulationError::BackendFailure(format!(
                "resident CUDA geometry-v2 advance committed {advanced_steps} steps for a {steps}-step request"
            )));
        }
        Ok(advanced_steps)
    }

    pub(crate) fn download_resident_plane_events(
        &mut self,
    ) -> Result<Vec<ResidentCudaPlaneEventV1>, SimulationError> {
        let info = self.resident_event_info()?;
        let resident = self.resident_info()?;
        if info.configured == 0 {
            return Err(SimulationError::InvalidInput(
                "resident CUDA plane events are not configured".to_owned(),
            ));
        }
        if info.overflow_count > 0 {
            return Err(SimulationError::BackendFailure(format!(
                "resident CUDA plane-event capacity {} overflowed by {} event(s)",
                info.event_capacity, info.overflow_count
            )));
        }
        let mut events = vec![ResidentCudaPlaneEventV1::default(); info.event_count];
        let mut event_count = 0usize;
        let mut call_status = CudaPreparedV2CallStatus::default();
        let status = unsafe {
            match self.precision {
                Precision::Float32 => tembeam_cuda_download_resident_static_program_v2_events_f32(
                    self.handle,
                    events.as_mut_ptr(),
                    events.len(),
                    &mut event_count,
                    &mut call_status,
                ),
                Precision::Float64 | Precision::MixedFloat32Fields => {
                    tembeam_cuda_download_resident_static_program_v2_events_f64(
                        self.handle,
                        events.as_mut_ptr(),
                        events.len(),
                        &mut event_count,
                        &mut call_status,
                    )
                }
            }
        };
        check_prepared_cuda(
            status,
            call_status,
            "download resident static field program v2 plane events",
        )?;
        if event_count > events.len() {
            return Err(SimulationError::BackendFailure(format!(
                "resident CUDA plane-event download returned {event_count} records into capacity {}",
                events.len()
            )));
        }
        events.truncate(event_count);
        for event in &events {
            let indices_valid = event.particle_index < resident.particle_count as u64
                && event.plane_index < info.plane_count as u64;
            let values_finite = event.fraction.is_finite()
                && event.position_m.iter().all(|value| value.is_finite())
                && event.momentum_kg_m_s.iter().all(|value| value.is_finite())
                && event.local_position_m.iter().all(|value| value.is_finite());
            if !(indices_valid
                && values_finite
                && event.fraction > 0.0
                && event.fraction <= 1.0
                && matches!(event.direction, -1 | 1))
            {
                return Err(SimulationError::BackendFailure(
                    "resident CUDA plane-event download contained an invalid record".to_owned(),
                ));
            }
        }
        events.sort_by(|left, right| {
            left.step_index
                .cmp(&right.step_index)
                .then_with(|| left.fraction.total_cmp(&right.fraction))
                .then_with(|| left.particle_index.cmp(&right.particle_index))
                .then_with(|| left.plane_index.cmp(&right.plane_index))
        });
        Ok(events)
    }

    pub(crate) fn download_resident_geometry_events_v2(
        &mut self,
    ) -> Result<Vec<ResidentCudaGeometryEventV2>, SimulationError> {
        self.download_resident_geometry_events_v2_from(0)
    }

    /// Download only the append-only device queue tail beginning at
    /// `event_offset`. The returned records are validated and deterministically
    /// ordered exactly like a full queue download.
    pub(crate) fn download_resident_geometry_events_v2_from(
        &mut self,
        event_offset: usize,
    ) -> Result<Vec<ResidentCudaGeometryEventV2>, SimulationError> {
        let info = self.resident_geometry_info_v2()?;
        if info.configured == 0 {
            return Err(SimulationError::InvalidInput(
                "resident CUDA geometry v2 is not configured".to_owned(),
            ));
        }
        if info.failed != 0 || info.overflow_count > 0 {
            return Err(SimulationError::BackendFailure(
                "resident CUDA geometry-v2 events are unavailable after terminal failure"
                    .to_owned(),
            ));
        }
        let tail_count = info.event_count.checked_sub(event_offset).ok_or_else(|| {
            SimulationError::BackendFailure(format!(
                "resident CUDA geometry-v2 event offset {event_offset} exceeds device queue length {}",
                info.event_count
            ))
        })?;
        let mut events = vec![ResidentCudaGeometryEventV2::default(); tail_count];
        let mut event_count = 0usize;
        let mut call_status = CudaPreparedV2CallStatus::default();
        let status = unsafe {
            match self.precision {
                Precision::Float32 => {
                    tembeam_cuda_download_resident_static_program_v2_geometry_events_f32(
                        self.handle,
                        event_offset,
                        events.as_mut_ptr(),
                        events.len(),
                        &mut event_count,
                        &mut call_status,
                    )
                }
                Precision::Float64 | Precision::MixedFloat32Fields => {
                    tembeam_cuda_download_resident_static_program_v2_geometry_events_f64(
                        self.handle,
                        event_offset,
                        events.as_mut_ptr(),
                        events.len(),
                        &mut event_count,
                        &mut call_status,
                    )
                }
            }
        };
        check_prepared_cuda(
            status,
            call_status,
            "download resident static field program v2 geometry events",
        )?;
        if event_count != events.len() {
            return Err(SimulationError::BackendFailure(format!(
                "resident CUDA geometry-v2 tail download returned {event_count} records, expected {}",
                events.len()
            )));
        }
        for event in &events {
            let index_valid = event.particle_index < info.particle_count as u64
                && match event.kind {
                    RESIDENT_CUDA_GEOMETRY_PLANE_V2 => {
                        event.descriptor_index < info.plane_count as u64
                            && event.outcome == 0
                            && event.policy == 0
                            && matches!(event.direction, -1..=1)
                    }
                    RESIDENT_CUDA_GEOMETRY_APERTURE_V2 => {
                        event.descriptor_index < info.aperture_count as u64
                            && matches!(
                                event.outcome,
                                RESIDENT_CUDA_APERTURE_TRANSMITTED_V2
                                    | RESIDENT_CUDA_APERTURE_BLOCKED_V2
                            )
                            && matches!(
                                event.policy,
                                RESIDENT_CUDA_APERTURE_POLICY_ABSORB_V2
                                    | RESIDENT_CUDA_APERTURE_POLICY_RECORD_AND_ABSORB_V2
                            )
                            && matches!(event.direction, -1..=1)
                    }
                    RESIDENT_CUDA_GEOMETRY_DOMAIN_V2 => {
                        event.descriptor_index < info.domain_count as u64
                            && event.outcome == RESIDENT_CUDA_DOMAIN_EXITED_V2
                            && matches!(
                                event.policy,
                                RESIDENT_CUDA_DOMAIN_POLICY_TERMINATE_V2
                                    | RESIDENT_CUDA_DOMAIN_POLICY_RECORD_EXIT_AND_REMOVE_V2
                            )
                            && event.direction == 0
                    }
                    _ => false,
                };
            let initial = event.localization == RESIDENT_CUDA_APERTURE_INITIAL_OWNERSHIP_V2
                && event.step_index == u64::MAX
                && event.fraction == 0.0;
            let later = event.localization == RESIDENT_CUDA_APERTURE_ACCEPTED_CHORD_V2
                && event.step_index != u64::MAX
                && event.fraction.is_finite()
                && event.fraction >= 0.0
                && event.fraction <= 1.0
                && (event.kind == RESIDENT_CUDA_GEOMETRY_DOMAIN_V2 || event.fraction > 0.0);
            let finite = event.position_m.iter().all(|value| value.is_finite())
                && event.momentum_kg_m_s.iter().all(|value| value.is_finite())
                && event.local_position_m.iter().all(|value| value.is_finite());
            if !(index_valid && (initial || later) && finite) {
                return Err(SimulationError::BackendFailure(
                    "resident CUDA geometry-v2 download contained an invalid record".to_owned(),
                ));
            }
        }
        let priority = |event: &ResidentCudaGeometryEventV2| match event.kind {
            RESIDENT_CUDA_GEOMETRY_PLANE_V2 => 0_u8,
            RESIDENT_CUDA_GEOMETRY_APERTURE_V2
                if event.outcome == RESIDENT_CUDA_APERTURE_TRANSMITTED_V2 =>
            {
                1
            }
            RESIDENT_CUDA_GEOMETRY_APERTURE_V2 => 2,
            RESIDENT_CUDA_GEOMETRY_DOMAIN_V2 => 3,
            _ => u8::MAX,
        };
        events.sort_by(|left, right| {
            left.localization
                .cmp(&right.localization)
                .then_with(|| left.step_index.cmp(&right.step_index))
                .then_with(|| left.fraction.total_cmp(&right.fraction))
                .then_with(|| priority(left).cmp(&priority(right)))
                .then_with(|| left.particle_index.cmp(&right.particle_index))
                .then_with(|| left.descriptor_index.cmp(&right.descriptor_index))
        });
        Ok(events)
    }

    pub(crate) fn download_resident_geometry_statuses_v2(
        &mut self,
    ) -> Result<Vec<ResidentCudaGeometryParticleStatusV2>, SimulationError> {
        let info = self.resident_geometry_info_v2()?;
        if info.configured == 0 {
            return Err(SimulationError::InvalidInput(
                "resident CUDA geometry v2 is not configured".to_owned(),
            ));
        }
        if info.failed != 0 {
            return Err(SimulationError::BackendFailure(
                "resident CUDA geometry-v2 statuses are unavailable after terminal failure"
                    .to_owned(),
            ));
        }
        let mut statuses =
            vec![ResidentCudaGeometryParticleStatusV2::default(); info.particle_count];
        let mut status_count = 0usize;
        let mut call_status = CudaPreparedV2CallStatus::default();
        let status = unsafe {
            match self.precision {
                Precision::Float32 => {
                    tembeam_cuda_download_resident_static_program_v2_geometry_statuses_f32(
                        self.handle,
                        statuses.as_mut_ptr(),
                        statuses.len(),
                        &mut status_count,
                        &mut call_status,
                    )
                }
                Precision::Float64 | Precision::MixedFloat32Fields => {
                    tembeam_cuda_download_resident_static_program_v2_geometry_statuses_f64(
                        self.handle,
                        statuses.as_mut_ptr(),
                        statuses.len(),
                        &mut status_count,
                        &mut call_status,
                    )
                }
            }
        };
        check_prepared_cuda(
            status,
            call_status,
            "download resident static field program v2 geometry statuses",
        )?;
        if status_count != statuses.len() {
            return Err(SimulationError::BackendFailure(format!(
                "resident CUDA geometry-v2 status download returned {status_count} records for {} particles",
                statuses.len()
            )));
        }
        let mut active_count = 0_u64;
        let mut absorbed_count = 0_u64;
        let mut exited_count = 0_u64;
        for status in &statuses {
            match status.status {
                RESIDENT_CUDA_PARTICLE_ACTIVE_V2 => {
                    active_count += 1;
                    if status.terminal_kind != u32::MAX
                        || status.descriptor_index != u64::MAX
                        || status.step_index != u64::MAX
                        || status.fraction != 0.0
                    {
                        return Err(SimulationError::BackendFailure(
                            "resident CUDA geometry-v2 active status contained terminal metadata"
                                .to_owned(),
                        ));
                    }
                }
                RESIDENT_CUDA_PARTICLE_APERTURE_ABSORBED_V2 => {
                    absorbed_count += 1;
                    if status.terminal_kind != RESIDENT_CUDA_GEOMETRY_APERTURE_V2
                        || status.descriptor_index >= info.aperture_count as u64
                    {
                        return Err(SimulationError::BackendFailure(
                            "resident CUDA geometry-v2 aperture status contained invalid metadata"
                                .to_owned(),
                        ));
                    }
                }
                RESIDENT_CUDA_PARTICLE_DOMAIN_EXIT_V2 => {
                    exited_count += 1;
                    if status.terminal_kind != RESIDENT_CUDA_GEOMETRY_DOMAIN_V2
                        || status.descriptor_index >= info.domain_count as u64
                    {
                        return Err(SimulationError::BackendFailure(
                            "resident CUDA geometry-v2 domain status contained invalid metadata"
                                .to_owned(),
                        ));
                    }
                }
                _ => {
                    return Err(SimulationError::BackendFailure(
                        "resident CUDA geometry-v2 status used an unknown lifecycle code"
                            .to_owned(),
                    ));
                }
            }
            if status.status != RESIDENT_CUDA_PARTICLE_ACTIVE_V2 {
                let initial = status.step_index == u64::MAX && status.fraction == 0.0;
                let later = status.step_index != u64::MAX
                    && status.fraction.is_finite()
                    && status.fraction >= 0.0
                    && status.fraction <= 1.0
                    && (status.status == RESIDENT_CUDA_PARTICLE_DOMAIN_EXIT_V2
                        || status.fraction > 0.0);
                if !(initial || later) {
                    return Err(SimulationError::BackendFailure(
                        "resident CUDA geometry-v2 terminal status had invalid localization"
                            .to_owned(),
                    ));
                }
            }
        }
        if active_count != info.active_count
            || absorbed_count != info.absorbed_count
            || exited_count != info.exited_count
        {
            return Err(SimulationError::BackendFailure(
                "resident CUDA geometry-v2 status counts disagree with device telemetry".to_owned(),
            ));
        }
        Ok(statuses)
    }

    pub(crate) fn download_resident_geometry_energy_drift_v2(
        &mut self,
    ) -> Result<Vec<f64>, SimulationError> {
        let info = self.resident_geometry_info_v2()?;
        if info.configured == 0 || info.conservation_tracked == 0 {
            return Err(SimulationError::InvalidInput(
                "resident CUDA geometry-v2 kinetic-energy drift is not configured".to_owned(),
            ));
        }
        if info.failed != 0 {
            return Err(SimulationError::BackendFailure(
                "resident CUDA geometry-v2 kinetic-energy drift is unavailable after terminal failure"
                    .to_owned(),
            ));
        }
        let mut maximum_relative_drift = vec![0.0_f64; info.particle_count];
        let mut count = 0usize;
        let mut call_status = CudaPreparedV2CallStatus::default();
        let status = unsafe {
            match self.precision {
                Precision::Float32 => {
                    tembeam_cuda_download_resident_static_program_v2_geometry_energy_drift_f32(
                        self.handle,
                        maximum_relative_drift.as_mut_ptr(),
                        maximum_relative_drift.len(),
                        &mut count,
                        &mut call_status,
                    )
                }
                Precision::Float64 | Precision::MixedFloat32Fields => {
                    tembeam_cuda_download_resident_static_program_v2_geometry_energy_drift_f64(
                        self.handle,
                        maximum_relative_drift.as_mut_ptr(),
                        maximum_relative_drift.len(),
                        &mut count,
                        &mut call_status,
                    )
                }
            }
        };
        check_prepared_cuda(
            status,
            call_status,
            "download resident static field program v2 geometry kinetic-energy drift",
        )?;
        if count != maximum_relative_drift.len()
            || maximum_relative_drift
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0)
        {
            return Err(SimulationError::BackendFailure(
                "resident CUDA geometry-v2 kinetic-energy drift download was invalid".to_owned(),
            ));
        }
        Ok(maximum_relative_drift)
    }

    pub(crate) fn download_resident_state(
        &mut self,
    ) -> Result<(ParticleBatch, Vec<f64>), SimulationError> {
        let info = self.resident_info()?;
        if info.state_loaded == 0 || info.particle_count == 0 {
            return Err(SimulationError::BackendFailure(
                "resident CUDA particle state is not loaded".to_owned(),
            ));
        }
        let particle_count = info.particle_count;
        let mut particles = ParticleBatch {
            x: vec![0.0; particle_count],
            y: vec![0.0; particle_count],
            z: vec![0.0; particle_count],
            px: vec![0.0; particle_count],
            py: vec![0.0; particle_count],
            pz: vec![0.0; particle_count],
        };
        let mut work_j = vec![0.0; particle_count];
        let mut call_status = CudaPreparedV2CallStatus::default();
        let status = match self.precision {
            Precision::Float64 | Precision::MixedFloat32Fields => unsafe {
                tembeam_cuda_download_resident_static_program_v2_f64(
                    self.handle,
                    particle_count,
                    particles.x.as_mut_ptr(),
                    particles.y.as_mut_ptr(),
                    particles.z.as_mut_ptr(),
                    particles.px.as_mut_ptr(),
                    particles.py.as_mut_ptr(),
                    particles.pz.as_mut_ptr(),
                    work_j.as_mut_ptr(),
                    &mut call_status,
                )
            },
            Precision::Float32 => {
                let mut x = vec![0.0_f32; particle_count];
                let mut y = vec![0.0_f32; particle_count];
                let mut z = vec![0.0_f32; particle_count];
                let mut px = vec![0.0_f32; particle_count];
                let mut py = vec![0.0_f32; particle_count];
                let mut pz = vec![0.0_f32; particle_count];
                let status = unsafe {
                    tembeam_cuda_download_resident_static_program_v2_f32(
                        self.handle,
                        particle_count,
                        x.as_mut_ptr(),
                        y.as_mut_ptr(),
                        z.as_mut_ptr(),
                        px.as_mut_ptr(),
                        py.as_mut_ptr(),
                        pz.as_mut_ptr(),
                        work_j.as_mut_ptr(),
                        &mut call_status,
                    )
                };
                if status == 0 {
                    particles.x = x.into_iter().map(f64::from).collect();
                    particles.y = y.into_iter().map(f64::from).collect();
                    particles.z = z.into_iter().map(f64::from).collect();
                    particles.px = px.into_iter().map(f64::from).collect();
                    particles.py = py.into_iter().map(f64::from).collect();
                    particles.pz = pz.into_iter().map(f64::from).collect();
                }
                status
            }
        };
        check_prepared_cuda(
            status,
            call_status,
            "download resident static field program v2",
        )?;
        particles.validate()?;
        Ok((particles, work_j))
    }

    pub(crate) fn is_closed(&self) -> bool {
        self.handle.is_null()
    }

    pub(crate) fn run(
        &mut self,
        mut particles: ParticleBatch,
        config: SimulationConfig,
        remainder_dt_s: f64,
    ) -> Result<SimulationOutcome, SimulationError> {
        if self.handle.is_null() {
            return Err(SimulationError::BackendFailure(
                "prepared CUDA static field program v2 is closed".to_owned(),
            ));
        }
        particles.validate()?;
        config.validate()?;
        validate_remainder(config.dt_s, remainder_dt_s)?;
        for particle_index in 0..particles.len() {
            let position = [
                particles.x[particle_index],
                particles.y[particle_index],
                particles.z[particle_index],
            ];
            for (term_index, term) in self.program.terms.iter().enumerate() {
                if !v2_term_contains(term, position) {
                    return Err(SimulationError::InvalidInput(format!(
                        "particle {particle_index} initial position is outside static field program v2 term {term_index} ({}) validity domain", term.kind()
                    )));
                }
            }
        }
        if self.precision == Precision::Float32 {
            for particle_index in 0..particles.len() {
                let position = [
                    checked_f32("particle x", particles.x[particle_index])? as f64,
                    checked_f32("particle y", particles.y[particle_index])? as f64,
                    checked_f32("particle z", particles.z[particle_index])? as f64,
                ];
                for (term_index, term) in self.program.terms.iter().enumerate() {
                    if !v2_term_contains(term, position) {
                        return Err(SimulationError::InvalidInput(format!(
                            "particle {particle_index} float32-rounded initial position is outside static field program v2 term {term_index} ({}) validity domain", term.kind()
                        )));
                    }
                }
            }
        }
        let diagnostic_inputs = capture_diagnostic_inputs(&particles, config.mass_kg);
        let mut work_j = vec![0.0; particles.len()];
        let mut failure_particle = u64::MAX;
        let mut failure_step = u64::MAX;
        let mut failure_opcode = u64::MAX;
        let mut failure_stage = u32::MAX;
        let mut call_status = CudaPreparedV2CallStatus::default();
        let status = match self.precision {
            Precision::Float64 | Precision::MixedFloat32Fields => unsafe {
                tembeam_cuda_run_prepared_static_program_v2_f64(
                    self.handle,
                    particles.len(),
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
                    remainder_dt_s,
                    self.integrator.ffi_code(),
                    i32::from(self.precision == Precision::MixedFloat32Fields),
                    work_j.as_mut_ptr(),
                    &mut failure_particle,
                    &mut failure_step,
                    &mut failure_opcode,
                    &mut failure_stage,
                    &mut call_status,
                )
            },
            Precision::Float32 => {
                let mut x = vec_f32("particle x", &particles.x)?;
                let mut y = vec_f32("particle y", &particles.y)?;
                let mut z = vec_f32("particle z", &particles.z)?;
                let mut px = vec_f32("particle px", &particles.px)?;
                let mut py = vec_f32("particle py", &particles.py)?;
                let mut pz = vec_f32("particle pz", &particles.pz)?;
                let remainder_f32 = if remainder_dt_s > 0.0 {
                    checked_nonzero_f32("remainder_dt_s", remainder_dt_s)?
                } else {
                    0.0
                };
                let status = unsafe {
                    tembeam_cuda_run_prepared_static_program_v2_f32(
                        self.handle,
                        particles.len(),
                        x.as_mut_ptr(),
                        y.as_mut_ptr(),
                        z.as_mut_ptr(),
                        px.as_mut_ptr(),
                        py.as_mut_ptr(),
                        pz.as_mut_ptr(),
                        checked_nonzero_f32("charge_c", config.charge_c)?,
                        checked_nonzero_f32("mass_kg", config.mass_kg)?,
                        checked_nonzero_f32("dt_s", config.dt_s)?,
                        config.steps,
                        remainder_f32,
                        self.integrator.ffi_code(),
                        work_j.as_mut_ptr(),
                        &mut failure_particle,
                        &mut failure_step,
                        &mut failure_opcode,
                        &mut failure_stage,
                        &mut call_status,
                    )
                };
                if status == 0 && failure_particle == u64::MAX {
                    particles.x = x.into_iter().map(f64::from).collect();
                    particles.y = y.into_iter().map(f64::from).collect();
                    particles.z = z.into_iter().map(f64::from).collect();
                    particles.px = px.into_iter().map(f64::from).collect();
                    particles.py = py.into_iter().map(f64::from).collect();
                    particles.pz = pz.into_iter().map(f64::from).collect();
                }
                status
            }
        };
        check_prepared_cuda(status, call_status, "run prepared static field program v2")?;
        if failure_particle != u64::MAX {
            let context = format!(
                "particle {failure_particle}, global step {failure_step}, opcode {failure_opcode}"
            );
            return match failure_stage {
                0 => Err(SimulationError::InvalidInput(format!("{context}: predicted midpoint is outside the opcode hard validity domain"))),
                1 => Err(SimulationError::InvalidInput(format!("{context}: returned state is outside the opcode hard validity domain"))),
                2 => Err(SimulationError::NumericalFailure(format!("{context}: field term or ordered superposition produced a non-finite value"))),
                _ => Err(SimulationError::NumericalFailure(format!("{context}: particle state or discrete electric-work accumulation became non-finite"))),
            };
        }
        finish_prepared_v2_cuda_outcome(
            particles,
            diagnostic_inputs,
            work_j,
            &self.program,
            config,
            remainder_dt_s,
            self.integrator,
            self.precision,
            &self.device,
        )
    }

    pub(crate) fn close(&mut self) -> Result<(), SimulationError> {
        if self.handle.is_null() {
            return Ok(());
        }
        let mut call_status = CudaPreparedV2CallStatus::default();
        let status = unsafe {
            match self.precision {
                Precision::Float32 => tembeam_cuda_destroy_prepared_static_program_v2_f32(
                    &mut self.handle,
                    &mut call_status,
                ),
                Precision::Float64 | Precision::MixedFloat32Fields => {
                    tembeam_cuda_destroy_prepared_static_program_v2_f64(
                        &mut self.handle,
                        &mut call_status,
                    )
                }
            }
        };
        check_prepared_cuda(
            status,
            call_status,
            "release prepared static field program v2",
        )
    }
}

impl Drop for PreparedCudaStaticFieldProgramV2 {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

/// Owning stateless CUDA ABI-v3 program. Analytical descriptors, map
/// descriptors, and packed map arenas remain immutable and device-resident
/// across calls; logical particle state is overwritten for every invocation.
#[derive(Debug)]
pub struct PreparedCudaStaticFieldProgramV3 {
    handle: *mut c_void,
    program: StaticFieldProgramV3,
    precision: Precision,
    integrator: Integrator,
    device: CudaDeviceInfo,
}

// The handle is device-ordinal affine. Each ABI call selects that device and
// callers must serialize mutable access to this owner.
unsafe impl Send for PreparedCudaStaticFieldProgramV3 {}

impl PreparedCudaStaticFieldProgramV3 {
    /// An enclosing time-transport owner keeps this child alive and private
    /// until its borrowing transport handle has been consumed.
    pub(crate) fn borrowed_time_transport_handle(&self) -> Result<*const c_void, SimulationError> {
        if self.handle.is_null() || self.precision != Precision::Float64 {
            return Err(SimulationError::InvalidInput(
                "time transport requires a live FP64 prepared static owner".to_owned(),
            ));
        }
        Ok(self.handle.cast_const())
    }

    /// Advance already-uploaded FP64 state with the resident v3 program and
    /// the direct electrostatic self force. Device state is published only by
    /// a subsequent successful resident download.
    pub fn advance_resident_direct_coulomb_static_f64(
        &mut self,
        config: crate::collective::DirectCoulombConfigV1,
    ) -> Result<DirectCoulombStaticCudaInfoV1, SimulationError> {
        if self.handle.is_null() {
            return Err(SimulationError::BackendFailure(
                "resident CUDA static field program v3 is closed".to_owned(),
            ));
        }
        if self.precision != Precision::Float64 {
            return Err(SimulationError::InvalidInput(
                "direct Coulomb/static-program CUDA v1 requires FP64 state and FP64 fields"
                    .to_owned(),
            ));
        }
        let resident = self.resident_info()?;
        config.validate(resident.particle_count)?;
        let mut info = DirectCoulombStaticCudaInfoV2::default();
        let mut call_status = CudaPreparedV2CallStatus::default();
        let status = unsafe {
            tembeam_cuda_advance_resident_direct_coulomb_static_v4_f64(
                self.handle,
                config.charge_c,
                config.mass_kg,
                config.dt_s,
                config.steps,
                self.integrator.ffi_code(),
                config.softening.length_m(),
                &mut info,
                &mut call_status,
            )
        };
        let result = check_prepared_cuda(
            status,
            call_status,
            "advance resident direct Coulomb/static field program v3",
        )
        .and_then(|_| {
            info.validate_and_decode(
                resident.particle_count,
                resident.completed_steps,
                config.steps,
                self.program.terms.len(),
            )
        });
        if result.is_err() {
            // SAFETY: this method checked and owns a live FP64 v3 handle.
            // Invalidation only changes its host lifecycle flag and cannot
            // fail due to device cleanup. Preserve the original error.
            unsafe {
                tembeam_cuda_fail_resident_static_program_v3_f64(self.handle);
            }
        }
        result
    }

    pub fn new(
        program: StaticFieldProgramV3,
        precision: Precision,
        integrator: Integrator,
        device_index: usize,
    ) -> Result<Self, SimulationError> {
        program.validate()?;
        let available_devices = device_count()?;
        if available_devices == 0 {
            return Err(SimulationError::BackendUnavailable(
                "the CUDA runtime reported no visible device".to_owned(),
            ));
        }
        if device_index >= available_devices {
            return Err(SimulationError::InvalidInput(format!(
                "CUDA device_index {device_index} is out of range; {available_devices} device(s) are visible"
            )));
        }
        let device = device_info(device_index)?;
        let device_index_i32 = c_int::try_from(device_index).map_err(|_| {
            SimulationError::InvalidInput(format!(
                "CUDA device index {device_index} is out of range"
            ))
        })?;
        let mut handle = std::ptr::null_mut();
        let mut call_status = CudaPreparedV2CallStatus::default();
        let status = match precision {
            Precision::Float64 | Precision::MixedFloat32Fields => {
                let encoded = encode_static_program_v3_f64(&program, precision)?;
                let view = encoded.view();
                // SAFETY: creation validates and synchronously deep-copies all
                // tables and packed arenas before publishing the handle.
                unsafe {
                    tembeam_cuda_prepare_static_program_v3_f64(
                        device_index_i32,
                        &view,
                        i32::from(precision == Precision::MixedFloat32Fields),
                        &mut handle,
                        &mut call_status,
                    )
                }
            }
            Precision::Float32 => {
                let encoded = encode_static_program_v3_f32(&program)?;
                let view = encoded.view();
                unsafe {
                    tembeam_cuda_prepare_static_program_v3_f32(
                        device_index_i32,
                        &view,
                        &mut handle,
                        &mut call_status,
                    )
                }
            }
        };
        check_prepared_cuda(status, call_status, "prepare static field program v3")?;
        if handle.is_null() {
            return Err(SimulationError::BackendFailure(
                "CUDA prepared-program v3 creation succeeded without returning a handle".to_owned(),
            ));
        }
        Ok(Self {
            handle,
            program,
            precision,
            integrator,
            device,
        })
    }

    pub fn info(&self) -> Result<PreparedCudaStaticProgramV3Info, SimulationError> {
        if self.handle.is_null() {
            return Err(SimulationError::BackendFailure(
                "prepared CUDA static field program v3 is closed".to_owned(),
            ));
        }
        let mut info = PreparedCudaStaticProgramV3Info::default();
        // SAFETY: a non-null owned handle is queried through the symbol matching
        // its immutable state precision.
        let status = unsafe {
            match self.precision {
                Precision::Float32 => {
                    tembeam_cuda_prepared_static_program_v3_f32_info(self.handle, &mut info)
                }
                Precision::Float64 | Precision::MixedFloat32Fields => {
                    tembeam_cuda_prepared_static_program_v3_f64_info(self.handle, &mut info)
                }
            }
        };
        check_cuda(status, "query prepared static field program v3")?;
        Ok(info)
    }

    /// Query device-resident particle-state ownership and transfer counters.
    pub fn resident_info(&self) -> Result<ResidentCudaStaticProgramV3Info, SimulationError> {
        if self.handle.is_null() {
            return Err(SimulationError::BackendFailure(
                "resident CUDA static field program v3 is closed".to_owned(),
            ));
        }
        let mut info = ResidentCudaStaticProgramV3Info::default();
        // SAFETY: a non-null owned handle is queried through the symbol matching
        // its immutable state precision.
        let status = unsafe {
            match self.precision {
                Precision::Float32 => {
                    tembeam_cuda_resident_static_program_v3_f32_info(self.handle, &mut info)
                }
                Precision::Float64 | Precision::MixedFloat32Fields => {
                    tembeam_cuda_resident_static_program_v3_f64_info(self.handle, &mut info)
                }
            }
        };
        check_cuda(status, "query resident static field program v3")?;
        if info.contract_version != 1 || info.device_index != self.device.index as i32 {
            return Err(SimulationError::BackendFailure(
                "resident CUDA static field program v3 returned invalid telemetry".to_owned(),
            ));
        }
        Ok(info)
    }

    pub(crate) fn resident_geometry_info_v2(
        &self,
    ) -> Result<ResidentCudaGeometryV2Info, SimulationError> {
        if self.handle.is_null() {
            return Err(SimulationError::BackendFailure(
                "resident CUDA static field program v3 is closed".to_owned(),
            ));
        }
        let mut info = ResidentCudaGeometryV2Info::default();
        let status = unsafe {
            match self.precision {
                Precision::Float32 => tembeam_cuda_resident_static_program_v3_geometry_info_f32(
                    self.handle,
                    &mut info,
                ),
                Precision::Float64 | Precision::MixedFloat32Fields => {
                    tembeam_cuda_resident_static_program_v3_geometry_info_f64(
                        self.handle,
                        &mut info,
                    )
                }
            }
        };
        check_cuda(
            status,
            "query resident static field program v3 geometry-v2 info",
        )?;
        if info.device_index != self.device.index as i32 {
            return Err(SimulationError::BackendFailure(format!(
                "resident CUDA v3 geometry-v2 telemetry reported device {} for handle device {}",
                info.device_index, self.device.index
            )));
        }
        Ok(info)
    }

    /// Upload particle state once for one or more device-only advances.
    pub fn load_resident_state(
        &mut self,
        particles: &ParticleBatch,
    ) -> Result<(), SimulationError> {
        if self.handle.is_null() {
            return Err(SimulationError::BackendFailure(
                "resident CUDA static field program v3 is closed".to_owned(),
            ));
        }
        particles.validate()?;
        for particle_index in 0..particles.len() {
            self.program.ensure_position_valid(
                [
                    particles.x[particle_index],
                    particles.y[particle_index],
                    particles.z[particle_index],
                ],
                particle_index,
                "initial",
            )?;
        }
        let mut call_status = CudaPreparedV2CallStatus::default();
        let status = match self.precision {
            Precision::Float64 | Precision::MixedFloat32Fields => unsafe {
                tembeam_cuda_load_resident_static_program_v3_f64(
                    self.handle,
                    particles.len(),
                    particles.x.as_ptr(),
                    particles.y.as_ptr(),
                    particles.z.as_ptr(),
                    particles.px.as_ptr(),
                    particles.py.as_ptr(),
                    particles.pz.as_ptr(),
                    &mut call_status,
                )
            },
            Precision::Float32 => {
                let x = vec_f32("particle x", &particles.x)?;
                let y = vec_f32("particle y", &particles.y)?;
                let z = vec_f32("particle z", &particles.z)?;
                let px = vec_f32("particle px", &particles.px)?;
                let py = vec_f32("particle py", &particles.py)?;
                let pz = vec_f32("particle pz", &particles.pz)?;
                for particle_index in 0..particles.len() {
                    self.program.ensure_position_valid(
                        [
                            f64::from(x[particle_index]),
                            f64::from(y[particle_index]),
                            f64::from(z[particle_index]),
                        ],
                        particle_index,
                        "float32-rounded initial",
                    )?;
                }
                unsafe {
                    tembeam_cuda_load_resident_static_program_v3_f32(
                        self.handle,
                        particles.len(),
                        x.as_ptr(),
                        y.as_ptr(),
                        z.as_ptr(),
                        px.as_ptr(),
                        py.as_ptr(),
                        pz.as_ptr(),
                        &mut call_status,
                    )
                }
            }
        };
        check_prepared_cuda(status, call_status, "load resident static field program v3")
    }

    /// Configure the shared tagged geometry-v2 queue on map-aware resident
    /// state. This must occur after upload and before the first advance.
    pub(crate) fn configure_resident_geometry_v2(
        &mut self,
        planes: &[ResidentCudaPlaneV1],
        apertures: &[ResidentCudaApertureV2],
        domains: &[ResidentCudaTrackingDomainV2],
        event_capacity: usize,
        track_energy_drift: bool,
        diagnostic_mass_kg: f64,
    ) -> Result<(), SimulationError> {
        if self.handle.is_null() {
            return Err(SimulationError::BackendFailure(
                "resident CUDA static field program v3 is closed".to_owned(),
            ));
        }
        if planes.is_empty() && apertures.is_empty() && domains.is_empty() {
            return Err(SimulationError::InvalidInput(
                "resident CUDA v3 geometry-v2 configuration requires at least one descriptor"
                    .to_owned(),
            ));
        }
        if event_capacity == 0 {
            return Err(SimulationError::InvalidInput(
                "resident CUDA v3 geometry-v2 event capacity must be greater than zero".to_owned(),
            ));
        }
        if !diagnostic_mass_kg.is_finite() || diagnostic_mass_kg <= 0.0 {
            return Err(SimulationError::InvalidInput(
                "resident CUDA v3 geometry-v2 diagnostic mass must be finite and positive"
                    .to_owned(),
            ));
        }
        let plane_ptr = if planes.is_empty() {
            std::ptr::null()
        } else {
            planes.as_ptr()
        };
        let aperture_ptr = if apertures.is_empty() {
            std::ptr::null()
        } else {
            apertures.as_ptr()
        };
        let domain_ptr = if domains.is_empty() {
            std::ptr::null()
        } else {
            domains.as_ptr()
        };
        let mut call_status = CudaPreparedV2CallStatus::default();
        let status = unsafe {
            match self.precision {
                Precision::Float32 => {
                    tembeam_cuda_configure_resident_static_program_v3_geometry_f32(
                        self.handle,
                        plane_ptr,
                        planes.len(),
                        aperture_ptr,
                        apertures.len(),
                        domain_ptr,
                        domains.len(),
                        event_capacity,
                        i32::from(track_energy_drift),
                        diagnostic_mass_kg,
                        &mut call_status,
                    )
                }
                Precision::Float64 | Precision::MixedFloat32Fields => {
                    tembeam_cuda_configure_resident_static_program_v3_geometry_f64(
                        self.handle,
                        plane_ptr,
                        planes.len(),
                        aperture_ptr,
                        apertures.len(),
                        domain_ptr,
                        domains.len(),
                        event_capacity,
                        i32::from(track_energy_drift),
                        diagnostic_mass_kg,
                        &mut call_status,
                    )
                }
            }
        };
        check_prepared_cuda(
            status,
            call_status,
            "configure resident static field program v3 geometry-v2",
        )?;
        let info = self.resident_geometry_info_v2()?;
        if info.contract_version != 2
            || info.configured == 0
            || info.plane_count != planes.len()
            || info.aperture_count != apertures.len()
            || info.domain_count != domains.len()
            || (info.conservation_tracked != 0) != track_energy_drift
        {
            return Err(SimulationError::BackendFailure(
                "resident CUDA v3 geometry-v2 configuration returned invalid telemetry".to_owned(),
            ));
        }
        if info.failed != 0 {
            if info.failure_kind == 3 || info.overflow_count > 0 {
                return Err(SimulationError::BackendFailure(format!(
                    "resident CUDA v3 geometry-v2 event capacity {} overflowed by {} event(s) during initial ownership",
                    info.event_capacity, info.overflow_count
                )));
            }
            return Err(SimulationError::NumericalFailure(format!(
                "resident CUDA v3 geometry-v2 initial ownership failed for particle {}",
                info.failure_particle
            )));
        }
        Ok(())
    }

    /// Advance resident state without host particle transfers. `config.steps`
    /// is validated for consistency but `steps` controls this call.
    pub fn advance_resident(
        &mut self,
        config: SimulationConfig,
        steps: u64,
    ) -> Result<(), SimulationError> {
        if self.handle.is_null() {
            return Err(SimulationError::BackendFailure(
                "resident CUDA static field program v3 is closed".to_owned(),
            ));
        }
        config.validate()?;
        if steps == 0 {
            return Err(SimulationError::InvalidInput(
                "resident CUDA advance steps must be greater than zero".to_owned(),
            ));
        }
        let mut failure_particle = u64::MAX;
        let mut failure_step = u64::MAX;
        let mut failure_opcode = u64::MAX;
        let mut failure_stage = u32::MAX;
        let mut call_status = CudaPreparedV2CallStatus::default();
        let status = match self.precision {
            Precision::Float64 | Precision::MixedFloat32Fields => unsafe {
                tembeam_cuda_advance_resident_static_program_v3_f64(
                    self.handle,
                    config.charge_c,
                    config.mass_kg,
                    config.dt_s,
                    steps,
                    self.integrator.ffi_code(),
                    &mut failure_particle,
                    &mut failure_step,
                    &mut failure_opcode,
                    &mut failure_stage,
                    &mut call_status,
                )
            },
            Precision::Float32 => unsafe {
                tembeam_cuda_advance_resident_static_program_v3_f32(
                    self.handle,
                    checked_nonzero_f32("charge_c", config.charge_c)?,
                    checked_nonzero_f32("mass_kg", config.mass_kg)?,
                    checked_nonzero_f32("dt_s", config.dt_s)?,
                    steps,
                    self.integrator.ffi_code(),
                    &mut failure_particle,
                    &mut failure_step,
                    &mut failure_opcode,
                    &mut failure_stage,
                    &mut call_status,
                )
            },
        };
        check_prepared_cuda(
            status,
            call_status,
            "advance resident static field program v3",
        )?;
        if failure_particle == u64::MAX {
            return Ok(());
        }
        let context = format!(
            "particle {failure_particle}, global step {failure_step}, opcode {failure_opcode}"
        );
        match failure_stage {
            0 => Err(SimulationError::InvalidInput(format!(
                "{context}: predicted midpoint is outside the opcode hard validity domain"
            ))),
            1 => Err(SimulationError::InvalidInput(format!(
                "{context}: returned state is outside the opcode hard validity domain"
            ))),
            2 => Err(SimulationError::NumericalFailure(format!(
                "{context}: field term or ordered superposition produced a non-finite value"
            ))),
            _ => Err(SimulationError::NumericalFailure(format!(
                "{context}: particle state or electric-work accumulation became non-finite"
            ))),
        }
    }

    pub(crate) fn advance_resident_geometry_v2(
        &mut self,
        config: SimulationConfig,
        steps: u64,
    ) -> Result<u64, SimulationError> {
        if self.handle.is_null() {
            return Err(SimulationError::BackendFailure(
                "resident CUDA static field program v3 is closed".to_owned(),
            ));
        }
        config.validate()?;
        if steps == 0 {
            return Err(SimulationError::InvalidInput(
                "resident CUDA v3 geometry-v2 advance steps must be greater than zero".to_owned(),
            ));
        }
        let before = self.resident_geometry_info_v2()?;
        if before.configured == 0 {
            return Err(SimulationError::InvalidInput(
                "resident CUDA v3 geometry v2 is not configured".to_owned(),
            ));
        }
        if before.failed != 0 {
            return Err(SimulationError::BackendFailure(
                "resident CUDA v3 geometry-v2 owner is failed and cannot be advanced".to_owned(),
            ));
        }
        if before.active_count == 0 {
            return Err(SimulationError::InvalidInput(
                "resident CUDA v3 geometry-v2 cohort has no active particles".to_owned(),
            ));
        }
        let mut advanced_steps = 0_u64;
        let mut failure_particle = u64::MAX;
        let mut failure_step = u64::MAX;
        let mut failure_opcode = u64::MAX;
        let mut failure_stage = u32::MAX;
        let mut call_status = CudaPreparedV2CallStatus::default();
        let status = match self.precision {
            Precision::Float64 | Precision::MixedFloat32Fields => unsafe {
                tembeam_cuda_advance_resident_static_program_v3_geometry_f64(
                    self.handle,
                    config.charge_c,
                    config.mass_kg,
                    config.dt_s,
                    steps,
                    self.integrator.ffi_code(),
                    &mut advanced_steps,
                    &mut failure_particle,
                    &mut failure_step,
                    &mut failure_opcode,
                    &mut failure_stage,
                    &mut call_status,
                )
            },
            Precision::Float32 => unsafe {
                tembeam_cuda_advance_resident_static_program_v3_geometry_f32(
                    self.handle,
                    checked_nonzero_f32("charge_c", config.charge_c)?,
                    checked_nonzero_f32("mass_kg", config.mass_kg)?,
                    checked_nonzero_f32("dt_s", config.dt_s)?,
                    steps,
                    self.integrator.ffi_code(),
                    &mut advanced_steps,
                    &mut failure_particle,
                    &mut failure_step,
                    &mut failure_opcode,
                    &mut failure_stage,
                    &mut call_status,
                )
            },
        };
        check_prepared_cuda(
            status,
            call_status,
            "advance resident static field program v3 geometry-v2",
        )?;
        if failure_particle != u64::MAX || failure_stage != u32::MAX {
            let context = format!(
                "particle {failure_particle}, global step {failure_step}, opcode {failure_opcode}"
            );
            if failure_stage == 4 {
                let info = self.resident_geometry_info_v2()?;
                return Err(SimulationError::BackendFailure(format!(
                    "{context}: resident CUDA v3 geometry-v2 event capacity {} overflowed by {} event(s)",
                    info.event_capacity, info.overflow_count
                )));
            }
            if failure_stage == 3 {
                return Err(SimulationError::NumericalFailure(format!(
                    "{context}: particle state, electric-work accumulation, or geometry-v2 localization became non-finite"
                )));
            }
            return match failure_stage {
                0 => Err(SimulationError::InvalidInput(format!(
                    "{context}: predicted midpoint is outside the opcode hard validity domain"
                ))),
                1 => Err(SimulationError::InvalidInput(format!(
                    "{context}: returned state is outside the opcode hard validity domain"
                ))),
                2 => Err(SimulationError::NumericalFailure(format!(
                    "{context}: field term or ordered superposition produced a non-finite value"
                ))),
                _ => Err(SimulationError::NumericalFailure(format!(
                    "{context}: resident CUDA v3 geometry-v2 execution failed"
                ))),
            };
        }
        if advanced_steps == 0 || advanced_steps > steps {
            return Err(SimulationError::BackendFailure(format!(
                "resident CUDA v3 geometry-v2 advance committed {advanced_steps} steps for a {steps}-step request"
            )));
        }
        Ok(advanced_steps)
    }

    /// Download the currently resident particle state and accumulated electric
    /// work. This does not release device ownership.
    pub fn download_resident_state(
        &mut self,
    ) -> Result<(ParticleBatch, Vec<f64>), SimulationError> {
        let info = self.resident_info()?;
        if info.state_loaded == 0 || info.particle_count == 0 {
            return Err(SimulationError::BackendFailure(
                "resident CUDA particle state is not loaded".to_owned(),
            ));
        }
        let particle_count = info.particle_count;
        let mut particles = ParticleBatch {
            x: vec![0.0; particle_count],
            y: vec![0.0; particle_count],
            z: vec![0.0; particle_count],
            px: vec![0.0; particle_count],
            py: vec![0.0; particle_count],
            pz: vec![0.0; particle_count],
        };
        let mut work_j = vec![0.0; particle_count];
        let mut call_status = CudaPreparedV2CallStatus::default();
        let status = match self.precision {
            Precision::Float64 | Precision::MixedFloat32Fields => unsafe {
                tembeam_cuda_download_resident_static_program_v3_f64(
                    self.handle,
                    particle_count,
                    particles.x.as_mut_ptr(),
                    particles.y.as_mut_ptr(),
                    particles.z.as_mut_ptr(),
                    particles.px.as_mut_ptr(),
                    particles.py.as_mut_ptr(),
                    particles.pz.as_mut_ptr(),
                    work_j.as_mut_ptr(),
                    &mut call_status,
                )
            },
            Precision::Float32 => {
                let mut x = vec![0.0_f32; particle_count];
                let mut y = vec![0.0_f32; particle_count];
                let mut z = vec![0.0_f32; particle_count];
                let mut px = vec![0.0_f32; particle_count];
                let mut py = vec![0.0_f32; particle_count];
                let mut pz = vec![0.0_f32; particle_count];
                let status = unsafe {
                    tembeam_cuda_download_resident_static_program_v3_f32(
                        self.handle,
                        particle_count,
                        x.as_mut_ptr(),
                        y.as_mut_ptr(),
                        z.as_mut_ptr(),
                        px.as_mut_ptr(),
                        py.as_mut_ptr(),
                        pz.as_mut_ptr(),
                        work_j.as_mut_ptr(),
                        &mut call_status,
                    )
                };
                if status == 0 {
                    particles.x = x.into_iter().map(f64::from).collect();
                    particles.y = y.into_iter().map(f64::from).collect();
                    particles.z = z.into_iter().map(f64::from).collect();
                    particles.px = px.into_iter().map(f64::from).collect();
                    particles.py = py.into_iter().map(f64::from).collect();
                    particles.pz = pz.into_iter().map(f64::from).collect();
                }
                status
            }
        };
        check_prepared_cuda(
            status,
            call_status,
            "download resident static field program v3",
        )?;
        particles.validate()?;
        Ok((particles, work_j))
    }

    pub(crate) fn download_resident_geometry_events_v2_from(
        &mut self,
        event_offset: usize,
    ) -> Result<Vec<ResidentCudaGeometryEventV2>, SimulationError> {
        let info = self.resident_geometry_info_v2()?;
        if info.configured == 0 {
            return Err(SimulationError::InvalidInput(
                "resident CUDA v3 geometry v2 is not configured".to_owned(),
            ));
        }
        if info.failed != 0 || info.overflow_count > 0 {
            return Err(SimulationError::BackendFailure(
                "resident CUDA v3 geometry-v2 events are unavailable after terminal failure"
                    .to_owned(),
            ));
        }
        let tail_count = info.event_count.checked_sub(event_offset).ok_or_else(|| {
            SimulationError::BackendFailure(format!(
                "resident CUDA v3 geometry-v2 event offset {event_offset} exceeds device queue length {}",
                info.event_count
            ))
        })?;
        let mut events = vec![ResidentCudaGeometryEventV2::default(); tail_count];
        let mut event_count = 0usize;
        let mut call_status = CudaPreparedV2CallStatus::default();
        let status = unsafe {
            match self.precision {
                Precision::Float32 => {
                    tembeam_cuda_download_resident_static_program_v3_geometry_events_f32(
                        self.handle,
                        event_offset,
                        events.as_mut_ptr(),
                        events.len(),
                        &mut event_count,
                        &mut call_status,
                    )
                }
                Precision::Float64 | Precision::MixedFloat32Fields => {
                    tembeam_cuda_download_resident_static_program_v3_geometry_events_f64(
                        self.handle,
                        event_offset,
                        events.as_mut_ptr(),
                        events.len(),
                        &mut event_count,
                        &mut call_status,
                    )
                }
            }
        };
        check_prepared_cuda(
            status,
            call_status,
            "download resident static field program v3 geometry-v2 events",
        )?;
        if event_count != events.len() {
            return Err(SimulationError::BackendFailure(format!(
                "resident CUDA v3 geometry-v2 tail download returned {event_count} records, expected {}",
                events.len()
            )));
        }
        validate_and_sort_geometry_v2_events(&info, &mut events)?;
        Ok(events)
    }

    pub(crate) fn download_resident_geometry_events_v2(
        &mut self,
    ) -> Result<Vec<ResidentCudaGeometryEventV2>, SimulationError> {
        self.download_resident_geometry_events_v2_from(0)
    }

    pub(crate) fn download_resident_geometry_statuses_v2(
        &mut self,
    ) -> Result<Vec<ResidentCudaGeometryParticleStatusV2>, SimulationError> {
        let info = self.resident_geometry_info_v2()?;
        if info.configured == 0 {
            return Err(SimulationError::InvalidInput(
                "resident CUDA v3 geometry v2 is not configured".to_owned(),
            ));
        }
        if info.failed != 0 {
            return Err(SimulationError::BackendFailure(
                "resident CUDA v3 geometry-v2 statuses are unavailable after terminal failure"
                    .to_owned(),
            ));
        }
        let mut statuses =
            vec![ResidentCudaGeometryParticleStatusV2::default(); info.particle_count];
        let mut status_count = 0usize;
        let mut call_status = CudaPreparedV2CallStatus::default();
        let status = unsafe {
            match self.precision {
                Precision::Float32 => {
                    tembeam_cuda_download_resident_static_program_v3_geometry_statuses_f32(
                        self.handle,
                        statuses.as_mut_ptr(),
                        statuses.len(),
                        &mut status_count,
                        &mut call_status,
                    )
                }
                Precision::Float64 | Precision::MixedFloat32Fields => {
                    tembeam_cuda_download_resident_static_program_v3_geometry_statuses_f64(
                        self.handle,
                        statuses.as_mut_ptr(),
                        statuses.len(),
                        &mut status_count,
                        &mut call_status,
                    )
                }
            }
        };
        check_prepared_cuda(
            status,
            call_status,
            "download resident static field program v3 geometry-v2 statuses",
        )?;
        if status_count != statuses.len() {
            return Err(SimulationError::BackendFailure(format!(
                "resident CUDA v3 geometry-v2 status download returned {status_count} records for {} particles",
                statuses.len()
            )));
        }
        validate_geometry_v2_statuses(&info, &statuses)?;
        Ok(statuses)
    }

    pub(crate) fn download_resident_geometry_energy_drift_v2(
        &mut self,
    ) -> Result<Vec<f64>, SimulationError> {
        let info = self.resident_geometry_info_v2()?;
        if info.configured == 0 || info.conservation_tracked == 0 {
            return Err(SimulationError::InvalidInput(
                "resident CUDA v3 geometry-v2 kinetic-energy drift is not configured".to_owned(),
            ));
        }
        if info.failed != 0 {
            return Err(SimulationError::BackendFailure(
                "resident CUDA v3 geometry-v2 kinetic-energy drift is unavailable after terminal failure"
                    .to_owned(),
            ));
        }
        let mut maximum_relative_drift = vec![0.0_f64; info.particle_count];
        let mut count = 0usize;
        let mut call_status = CudaPreparedV2CallStatus::default();
        let status = unsafe {
            match self.precision {
                Precision::Float32 => {
                    tembeam_cuda_download_resident_static_program_v3_geometry_energy_drift_f32(
                        self.handle,
                        maximum_relative_drift.as_mut_ptr(),
                        maximum_relative_drift.len(),
                        &mut count,
                        &mut call_status,
                    )
                }
                Precision::Float64 | Precision::MixedFloat32Fields => {
                    tembeam_cuda_download_resident_static_program_v3_geometry_energy_drift_f64(
                        self.handle,
                        maximum_relative_drift.as_mut_ptr(),
                        maximum_relative_drift.len(),
                        &mut count,
                        &mut call_status,
                    )
                }
            }
        };
        check_prepared_cuda(
            status,
            call_status,
            "download resident static field program v3 geometry-v2 kinetic-energy drift",
        )?;
        if count != maximum_relative_drift.len()
            || maximum_relative_drift
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0)
        {
            return Err(SimulationError::BackendFailure(
                "resident CUDA v3 geometry-v2 kinetic-energy drift download was invalid".to_owned(),
            ));
        }
        Ok(maximum_relative_drift)
    }

    pub fn is_closed(&self) -> bool {
        self.handle.is_null()
    }

    pub fn run(
        &mut self,
        mut particles: ParticleBatch,
        config: SimulationConfig,
        remainder_dt_s: f64,
    ) -> Result<SimulationOutcome, SimulationError> {
        if self.handle.is_null() {
            return Err(SimulationError::BackendFailure(
                "prepared CUDA static field program v3 is closed".to_owned(),
            ));
        }
        particles.validate()?;
        config.validate()?;
        validate_remainder(config.dt_s, remainder_dt_s)?;
        for particle_index in 0..particles.len() {
            self.program.ensure_position_valid(
                [
                    particles.x[particle_index],
                    particles.y[particle_index],
                    particles.z[particle_index],
                ],
                particle_index,
                "initial",
            )?;
        }
        if self.precision == Precision::Float32 {
            for particle_index in 0..particles.len() {
                self.program.ensure_position_valid(
                    [
                        f64::from(checked_f32("particle x", particles.x[particle_index])?),
                        f64::from(checked_f32("particle y", particles.y[particle_index])?),
                        f64::from(checked_f32("particle z", particles.z[particle_index])?),
                    ],
                    particle_index,
                    "float32-rounded initial",
                )?;
            }
        }
        let diagnostic_inputs = capture_diagnostic_inputs(&particles, config.mass_kg);
        let mut work_j = vec![0.0; particles.len()];
        let mut failure_particle = u64::MAX;
        let mut failure_step = u64::MAX;
        let mut failure_opcode = u64::MAX;
        let mut failure_stage = u32::MAX;
        let mut call_status = CudaPreparedV2CallStatus::default();
        let status = match self.precision {
            Precision::Float64 | Precision::MixedFloat32Fields => unsafe {
                tembeam_cuda_run_prepared_static_program_v3_f64(
                    self.handle,
                    particles.len(),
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
                    remainder_dt_s,
                    self.integrator.ffi_code(),
                    work_j.as_mut_ptr(),
                    &mut failure_particle,
                    &mut failure_step,
                    &mut failure_opcode,
                    &mut failure_stage,
                    &mut call_status,
                )
            },
            Precision::Float32 => {
                let mut x = vec_f32("particle x", &particles.x)?;
                let mut y = vec_f32("particle y", &particles.y)?;
                let mut z = vec_f32("particle z", &particles.z)?;
                let mut px = vec_f32("particle px", &particles.px)?;
                let mut py = vec_f32("particle py", &particles.py)?;
                let mut pz = vec_f32("particle pz", &particles.pz)?;
                let remainder_f32 = if remainder_dt_s > 0.0 {
                    checked_nonzero_f32("remainder_dt_s", remainder_dt_s)?
                } else {
                    0.0
                };
                let status = unsafe {
                    tembeam_cuda_run_prepared_static_program_v3_f32(
                        self.handle,
                        particles.len(),
                        x.as_mut_ptr(),
                        y.as_mut_ptr(),
                        z.as_mut_ptr(),
                        px.as_mut_ptr(),
                        py.as_mut_ptr(),
                        pz.as_mut_ptr(),
                        checked_nonzero_f32("charge_c", config.charge_c)?,
                        checked_nonzero_f32("mass_kg", config.mass_kg)?,
                        checked_nonzero_f32("dt_s", config.dt_s)?,
                        config.steps,
                        remainder_f32,
                        self.integrator.ffi_code(),
                        work_j.as_mut_ptr(),
                        &mut failure_particle,
                        &mut failure_step,
                        &mut failure_opcode,
                        &mut failure_stage,
                        &mut call_status,
                    )
                };
                if status == 0 && failure_particle == u64::MAX {
                    particles.x = x.into_iter().map(f64::from).collect();
                    particles.y = y.into_iter().map(f64::from).collect();
                    particles.z = z.into_iter().map(f64::from).collect();
                    particles.px = px.into_iter().map(f64::from).collect();
                    particles.py = py.into_iter().map(f64::from).collect();
                    particles.pz = pz.into_iter().map(f64::from).collect();
                }
                status
            }
        };
        check_prepared_cuda(status, call_status, "run prepared static field program v3")?;
        if failure_particle != u64::MAX {
            let context = format!(
                "particle {failure_particle}, global step {failure_step}, opcode {failure_opcode}"
            );
            return match failure_stage {
                0 => Err(SimulationError::InvalidInput(format!(
                    "{context}: predicted midpoint is outside the opcode hard validity domain"
                ))),
                1 => Err(SimulationError::InvalidInput(format!(
                    "{context}: returned state is outside the opcode hard validity domain"
                ))),
                2 => Err(SimulationError::NumericalFailure(format!(
                    "{context}: field term or ordered superposition produced a non-finite value"
                ))),
                _ => Err(SimulationError::NumericalFailure(format!(
                    "{context}: particle state or discrete electric-work accumulation became non-finite"
                ))),
            };
        }
        finish_prepared_v3_cuda_outcome(
            particles,
            diagnostic_inputs,
            work_j,
            &self.program,
            config,
            remainder_dt_s,
            self.integrator,
            self.precision,
            &self.device,
        )
    }

    pub fn close(&mut self) -> Result<(), SimulationError> {
        if self.handle.is_null() {
            return Ok(());
        }
        let mut call_status = CudaPreparedV2CallStatus::default();
        // SAFETY: the symbol matches the immutable handle precision and sets
        // the pointer to null only after complete cleanup.
        let status = unsafe {
            match self.precision {
                Precision::Float32 => tembeam_cuda_destroy_prepared_static_program_v3_f32(
                    &mut self.handle,
                    &mut call_status,
                ),
                Precision::Float64 | Precision::MixedFloat32Fields => {
                    tembeam_cuda_destroy_prepared_static_program_v3_f64(
                        &mut self.handle,
                        &mut call_status,
                    )
                }
            }
        };
        check_prepared_cuda(
            status,
            call_status,
            "release prepared static field program v3",
        )
    }
}

impl Drop for PreparedCudaStaticFieldProgramV3 {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

fn validate_and_sort_geometry_v2_events(
    info: &ResidentCudaGeometryV2Info,
    events: &mut [ResidentCudaGeometryEventV2],
) -> Result<(), SimulationError> {
    for event in events.iter() {
        let index_valid = event.particle_index < info.particle_count as u64
            && match event.kind {
                RESIDENT_CUDA_GEOMETRY_PLANE_V2 => {
                    event.descriptor_index < info.plane_count as u64
                        && event.outcome == 0
                        && event.policy == 0
                        && matches!(event.direction, -1..=1)
                }
                RESIDENT_CUDA_GEOMETRY_APERTURE_V2 => {
                    event.descriptor_index < info.aperture_count as u64
                        && matches!(
                            event.outcome,
                            RESIDENT_CUDA_APERTURE_TRANSMITTED_V2
                                | RESIDENT_CUDA_APERTURE_BLOCKED_V2
                        )
                        && matches!(
                            event.policy,
                            RESIDENT_CUDA_APERTURE_POLICY_ABSORB_V2
                                | RESIDENT_CUDA_APERTURE_POLICY_RECORD_AND_ABSORB_V2
                        )
                        && matches!(event.direction, -1..=1)
                }
                RESIDENT_CUDA_GEOMETRY_DOMAIN_V2 => {
                    event.descriptor_index < info.domain_count as u64
                        && event.outcome == RESIDENT_CUDA_DOMAIN_EXITED_V2
                        && matches!(
                            event.policy,
                            RESIDENT_CUDA_DOMAIN_POLICY_TERMINATE_V2
                                | RESIDENT_CUDA_DOMAIN_POLICY_RECORD_EXIT_AND_REMOVE_V2
                        )
                        && event.direction == 0
                }
                _ => false,
            };
        let initial = event.localization == RESIDENT_CUDA_APERTURE_INITIAL_OWNERSHIP_V2
            && event.step_index == u64::MAX
            && event.fraction == 0.0;
        let later = event.localization == RESIDENT_CUDA_APERTURE_ACCEPTED_CHORD_V2
            && event.step_index != u64::MAX
            && event.fraction.is_finite()
            && event.fraction >= 0.0
            && event.fraction <= 1.0
            && (event.kind == RESIDENT_CUDA_GEOMETRY_DOMAIN_V2 || event.fraction > 0.0);
        let finite = event.position_m.iter().all(|value| value.is_finite())
            && event.momentum_kg_m_s.iter().all(|value| value.is_finite())
            && event.local_position_m.iter().all(|value| value.is_finite());
        if !(index_valid && (initial || later) && finite) {
            return Err(SimulationError::BackendFailure(
                "resident CUDA geometry-v2 download contained an invalid record".to_owned(),
            ));
        }
    }
    let priority = |event: &ResidentCudaGeometryEventV2| match event.kind {
        RESIDENT_CUDA_GEOMETRY_PLANE_V2 => 0_u8,
        RESIDENT_CUDA_GEOMETRY_APERTURE_V2
            if event.outcome == RESIDENT_CUDA_APERTURE_TRANSMITTED_V2 =>
        {
            1
        }
        RESIDENT_CUDA_GEOMETRY_APERTURE_V2 => 2,
        RESIDENT_CUDA_GEOMETRY_DOMAIN_V2 => 3,
        _ => u8::MAX,
    };
    events.sort_by(|left, right| {
        left.localization
            .cmp(&right.localization)
            .then_with(|| left.step_index.cmp(&right.step_index))
            .then_with(|| left.fraction.total_cmp(&right.fraction))
            .then_with(|| priority(left).cmp(&priority(right)))
            .then_with(|| left.particle_index.cmp(&right.particle_index))
            .then_with(|| left.descriptor_index.cmp(&right.descriptor_index))
    });
    Ok(())
}

fn validate_geometry_v2_statuses(
    info: &ResidentCudaGeometryV2Info,
    statuses: &[ResidentCudaGeometryParticleStatusV2],
) -> Result<(), SimulationError> {
    let mut active_count = 0_u64;
    let mut absorbed_count = 0_u64;
    let mut exited_count = 0_u64;
    for status in statuses {
        match status.status {
            RESIDENT_CUDA_PARTICLE_ACTIVE_V2 => {
                active_count += 1;
                if status.terminal_kind != u32::MAX
                    || status.descriptor_index != u64::MAX
                    || status.step_index != u64::MAX
                    || status.fraction != 0.0
                {
                    return Err(SimulationError::BackendFailure(
                        "resident CUDA geometry-v2 active status contained terminal metadata"
                            .to_owned(),
                    ));
                }
            }
            RESIDENT_CUDA_PARTICLE_APERTURE_ABSORBED_V2 => {
                absorbed_count += 1;
                if status.terminal_kind != RESIDENT_CUDA_GEOMETRY_APERTURE_V2
                    || status.descriptor_index >= info.aperture_count as u64
                {
                    return Err(SimulationError::BackendFailure(
                        "resident CUDA geometry-v2 aperture status contained invalid metadata"
                            .to_owned(),
                    ));
                }
            }
            RESIDENT_CUDA_PARTICLE_DOMAIN_EXIT_V2 => {
                exited_count += 1;
                if status.terminal_kind != RESIDENT_CUDA_GEOMETRY_DOMAIN_V2
                    || status.descriptor_index >= info.domain_count as u64
                {
                    return Err(SimulationError::BackendFailure(
                        "resident CUDA geometry-v2 domain status contained invalid metadata"
                            .to_owned(),
                    ));
                }
            }
            _ => {
                return Err(SimulationError::BackendFailure(
                    "resident CUDA geometry-v2 status used an unknown lifecycle code".to_owned(),
                ));
            }
        }
        if status.status != RESIDENT_CUDA_PARTICLE_ACTIVE_V2 {
            let initial = status.step_index == u64::MAX && status.fraction == 0.0;
            let later = status.step_index != u64::MAX
                && status.fraction.is_finite()
                && status.fraction >= 0.0
                && status.fraction <= 1.0
                && (status.status == RESIDENT_CUDA_PARTICLE_DOMAIN_EXIT_V2
                    || status.fraction > 0.0);
            if !(initial || later) {
                return Err(SimulationError::BackendFailure(
                    "resident CUDA geometry-v2 terminal status had invalid localization".to_owned(),
                ));
            }
        }
    }
    if active_count != info.active_count
        || absorbed_count != info.absorbed_count
        || exited_count != info.exited_count
    {
        return Err(SimulationError::BackendFailure(
            "resident CUDA geometry-v2 status counts disagree with device telemetry".to_owned(),
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn finish_prepared_v2_cuda_outcome(
    particles: ParticleBatch,
    diagnostic_inputs: crate::core::DiagnosticInputs,
    work_j: Vec<f64>,
    program: &StaticFieldProgramV2,
    config: SimulationConfig,
    remainder_dt_s: f64,
    integrator: Integrator,
    precision: Precision,
    device: &CudaDeviceInfo,
) -> Result<SimulationOutcome, SimulationError> {
    let mut diagnostics = finish_diagnostics_with_work(
        &particles,
        diagnostic_inputs,
        &work_j,
        v2_electric_is_zero(program),
        config,
    )?;
    if remainder_dt_s > 0.0 {
        diagnostics.steps += 1;
        diagnostics.simulated_time_s += remainder_dt_s;
    }
    let term_kinds = program
        .terms
        .iter()
        .map(StaticFieldTermV2::kind)
        .collect::<Vec<_>>();
    let mut approximations = vec![
        "static field program ABI v2 evaluates ordered static opcodes at one predicted midpoint"
            .to_owned(),
    ];
    if program
        .terms
        .iter()
        .any(|term| matches!(term, StaticFieldTermV2::ParallelPlateGap(_)))
    {
        approximations.push(
            "parallel-plate gaps have abrupt closed-support faces and no fringe field".to_owned(),
        );
    }
    if program
        .terms
        .iter()
        .any(|term| matches!(term, StaticFieldTermV2::MagneticMultipole(_)))
    {
        approximations.push("magnetic multipoles are ideal z-invariant current-free two-dimensional fields within hard validity domains".to_owned());
    }
    match precision {
        Precision::Float64 => {}
        Precision::MixedFloat32Fields => approximations.push("each ordered field-term contribution is rounded float64-to-float32-to-float64 before float64 accumulation".to_owned()),
        Precision::Float32 => approximations.push("state, field parameters, charge, mass, and steps use float32; f32 positions are widened for checks against binary64 declared validity domains".to_owned()),
    }
    Ok(SimulationOutcome {
        particles,
        diagnostics,
        metadata: RunMetadata {
            backend_requested: "cuda".to_owned(),
            backend_used: match precision {
                Precision::Float64 => Backend::CudaF64,
                Precision::MixedFloat32Fields => Backend::CudaMixedFloat32Fields,
                Precision::Float32 => Backend::CudaF32,
            },
            precision: precision.as_str(), state_precision: precision.state_precision(),
            field_precision: precision.field_precision(), diagnostics_precision: "float64",
            precision_contract: precision.precision_contract(), integrator,
            physical_model: "relativistic Lorentz force in an ordered static field program",
            numerical_method: match integrator {
                Integrator::Boris => "predicted-position midpoint ABI-v2 CUDA field-program sampling with relativistic Boris momentum rotation and trapezoidal position drift",
                Integrator::HigueraCary => "predicted-position midpoint ABI-v2 CUDA field-program sampling with Higuera-Cary relativistic momentum rotation and trapezoidal position drift",
            },
            state_time_centering: "synchronized position and mechanical momentum",
            field_representation: "static field program ABI v2 ordered analytical opcodes",
            deterministic: true, approximations,
            selection_reason: format!(
                "CUDA {} prepared static field program ABI v2 selected on device {} ({}, compute {}.{}) for {} ordered terms [{}], remainder_dt_s={remainder_dt_s:.17e}; immutable descriptors and grow-only scratch allocations remained resident while logical particle state was overwritten",
                precision.as_str(), device.index, device.name, device.compute_major,
                device.compute_minor, program.terms.len(), term_kinds.join(","),
            ),
        },
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_static_field_program_v2_cuda_with_precision(
    mut particles: ParticleBatch,
    program: StaticFieldProgramV2,
    config: SimulationConfig,
    remainder_dt_s: f64,
    integrator: Integrator,
    precision: Precision,
    device_index: usize,
) -> Result<SimulationOutcome, SimulationError> {
    particles.validate()?;
    program.validate()?;
    config.validate()?;
    validate_remainder(config.dt_s, remainder_dt_s)?;
    for particle_index in 0..particles.len() {
        let position = [
            particles.x[particle_index],
            particles.y[particle_index],
            particles.z[particle_index],
        ];
        for (term_index, term) in program.terms.iter().enumerate() {
            if !v2_term_contains(term, position) {
                return Err(SimulationError::InvalidInput(format!(
                    "particle {particle_index} initial position is outside static field program v2 term {term_index} ({}) validity domain",
                    term.kind()
                )));
            }
        }
    }
    if precision == Precision::Float32 {
        for particle_index in 0..particles.len() {
            let position = [
                checked_f32("particle x", particles.x[particle_index])? as f64,
                checked_f32("particle y", particles.y[particle_index])? as f64,
                checked_f32("particle z", particles.z[particle_index])? as f64,
            ];
            for (term_index, term) in program.terms.iter().enumerate() {
                if !v2_term_contains(term, position) {
                    return Err(SimulationError::InvalidInput(format!(
                        "particle {particle_index} float32-rounded initial position is outside static field program v2 term {term_index} ({}) validity domain",
                        term.kind()
                    )));
                }
            }
        }
    }

    let available_devices = device_count()?;
    if available_devices == 0 {
        return Err(SimulationError::BackendUnavailable(
            "the CUDA runtime reported no visible device".to_owned(),
        ));
    }
    if device_index >= available_devices {
        return Err(SimulationError::InvalidInput(format!(
            "CUDA device_index {device_index} is out of range; {available_devices} device(s) are visible"
        )));
    }
    let device = device_info(device_index)?;
    let device_index_i32 = c_int::try_from(device_index).map_err(|_| {
        SimulationError::InvalidInput(format!("CUDA device index {device_index} is out of range"))
    })?;
    let diagnostic_inputs = capture_diagnostic_inputs(&particles, config.mass_kg);
    let mut work_j = vec![0.0; particles.len()];
    let mut failure_particle = u64::MAX;
    let mut failure_step = u64::MAX;
    let mut failure_opcode = u64::MAX;
    let mut failure_stage = u32::MAX;

    match precision {
        Precision::Float64 | Precision::MixedFloat32Fields => {
            let encoded = encode_static_program_v2_f64(&program)?;
            let view = encoded.view();
            // SAFETY: all state arrays are validated, non-empty, and have the
            // same particle count. `view` points into owned vectors that live
            // through this synchronous call. The wrapper uploads every array,
            // keeps state/descriptors/work resident, then copies outputs back.
            let status = unsafe {
                tembeam_cuda_run_static_program_v2_f64(
                    device_index_i32,
                    particles.len(),
                    particles.x.as_mut_ptr(),
                    particles.y.as_mut_ptr(),
                    particles.z.as_mut_ptr(),
                    particles.px.as_mut_ptr(),
                    particles.py.as_mut_ptr(),
                    particles.pz.as_mut_ptr(),
                    &view,
                    config.charge_c,
                    config.mass_kg,
                    config.dt_s,
                    config.steps,
                    remainder_dt_s,
                    integrator.ffi_code(),
                    i32::from(precision == Precision::MixedFloat32Fields),
                    work_j.as_mut_ptr(),
                    &mut failure_particle,
                    &mut failure_step,
                    &mut failure_opcode,
                    &mut failure_stage,
                )
            };
            check_cuda(status, "run static field program v2 f64-state kernel")?;
        }
        Precision::Float32 => {
            let mut x = vec_f32("particle x", &particles.x)?;
            let mut y = vec_f32("particle y", &particles.y)?;
            let mut z = vec_f32("particle z", &particles.z)?;
            let mut px = vec_f32("particle px", &particles.px)?;
            let mut py = vec_f32("particle py", &particles.py)?;
            let mut pz = vec_f32("particle pz", &particles.pz)?;
            let encoded = encode_static_program_v2_f32(&program)?;
            let view = encoded.view();
            let remainder_f32 = if remainder_dt_s > 0.0 {
                checked_nonzero_f32("remainder_dt_s", remainder_dt_s)?
            } else {
                0.0
            };
            // SAFETY: the f32 state and typed descriptor arrays remain live
            // through the synchronous wrapper call. Each descriptor embeds
            // original f64 geometry for validity decisions.
            let status = unsafe {
                tembeam_cuda_run_static_program_v2_f32(
                    device_index_i32,
                    particles.len(),
                    x.as_mut_ptr(),
                    y.as_mut_ptr(),
                    z.as_mut_ptr(),
                    px.as_mut_ptr(),
                    py.as_mut_ptr(),
                    pz.as_mut_ptr(),
                    &view,
                    checked_nonzero_f32("charge_c", config.charge_c)?,
                    checked_nonzero_f32("mass_kg", config.mass_kg)?,
                    checked_nonzero_f32("dt_s", config.dt_s)?,
                    config.steps,
                    remainder_f32,
                    integrator.ffi_code(),
                    work_j.as_mut_ptr(),
                    &mut failure_particle,
                    &mut failure_step,
                    &mut failure_opcode,
                    &mut failure_stage,
                )
            };
            check_cuda(status, "run static field program v2 f32 kernel")?;
            particles.x = x.into_iter().map(f64::from).collect();
            particles.y = y.into_iter().map(f64::from).collect();
            particles.z = z.into_iter().map(f64::from).collect();
            particles.px = px.into_iter().map(f64::from).collect();
            particles.py = py.into_iter().map(f64::from).collect();
            particles.pz = pz.into_iter().map(f64::from).collect();
        }
    }

    if failure_particle != u64::MAX {
        let context = format!(
            "particle {failure_particle}, global step {failure_step}, opcode {failure_opcode}"
        );
        return match failure_stage {
            0 => Err(SimulationError::InvalidInput(format!(
                "{context}: predicted midpoint is outside the opcode hard validity domain"
            ))),
            1 => Err(SimulationError::InvalidInput(format!(
                "{context}: returned state is outside the opcode hard validity domain"
            ))),
            2 => Err(SimulationError::NumericalFailure(format!(
                "{context}: field term or ordered superposition produced a non-finite value"
            ))),
            _ => Err(SimulationError::NumericalFailure(format!(
                "{context}: particle state or discrete electric-work accumulation became non-finite"
            ))),
        };
    }

    let mut diagnostics = finish_diagnostics_with_work(
        &particles,
        diagnostic_inputs,
        &work_j,
        v2_electric_is_zero(&program),
        config,
    )?;
    if remainder_dt_s > 0.0 {
        diagnostics.steps += 1;
        diagnostics.simulated_time_s += remainder_dt_s;
    }
    let term_kinds = program
        .terms
        .iter()
        .map(StaticFieldTermV2::kind)
        .collect::<Vec<_>>();
    let mut approximations = vec![
        "static field program ABI v2 evaluates ordered static opcodes at one predicted midpoint"
            .to_owned(),
    ];
    if program
        .terms
        .iter()
        .any(|term| matches!(term, StaticFieldTermV2::ParallelPlateGap(_)))
    {
        approximations.push(
            "parallel-plate gaps have abrupt closed-support faces and no fringe field".to_owned(),
        );
    }
    if program
        .terms
        .iter()
        .any(|term| matches!(term, StaticFieldTermV2::MagneticMultipole(_)))
    {
        approximations.push(
            "magnetic multipoles are ideal z-invariant current-free two-dimensional fields within hard validity domains"
                .to_owned(),
        );
    }
    match precision {
        Precision::Float64 => {}
        Precision::MixedFloat32Fields => approximations.push(
            "each ordered field-term contribution is rounded float64-to-float32-to-float64 before float64 accumulation"
                .to_owned(),
        ),
        Precision::Float32 => approximations.push(
            "state, field parameters, charge, mass, and steps use float32; f32 positions are widened for checks against binary64 declared validity domains"
                .to_owned(),
        ),
    }
    Ok(SimulationOutcome {
        particles,
        diagnostics,
        metadata: RunMetadata {
            backend_requested: "cuda".to_owned(),
            backend_used: match precision {
                Precision::Float64 => Backend::CudaF64,
                Precision::MixedFloat32Fields => Backend::CudaMixedFloat32Fields,
                Precision::Float32 => Backend::CudaF32,
            },
            precision: precision.as_str(),
            state_precision: precision.state_precision(),
            field_precision: precision.field_precision(),
            diagnostics_precision: "float64",
            precision_contract: precision.precision_contract(),
            integrator,
            physical_model: "relativistic Lorentz force in an ordered static field program",
            numerical_method: match integrator {
                Integrator::Boris => "predicted-position midpoint ABI-v2 CUDA field-program sampling with relativistic Boris momentum rotation and trapezoidal position drift",
                Integrator::HigueraCary => "predicted-position midpoint ABI-v2 CUDA field-program sampling with Higuera-Cary relativistic momentum rotation and trapezoidal position drift",
            },
            state_time_centering: "synchronized position and mechanical momentum",
            field_representation: "static field program ABI v2 ordered analytical opcodes",
            deterministic: true,
            approximations,
            selection_reason: format!(
                "CUDA {} static field program ABI v2 selected on device {} ({}, compute {}.{}) for {} ordered terms [{}], remainder_dt_s={remainder_dt_s:.17e}; typed descriptors, state, and double work remained resident across launch chunks",
                precision.as_str(),
                device.index,
                device.name,
                device.compute_major,
                device.compute_minor,
                program.terms.len(),
                term_kinds.join(","),
            ),
        },
    })
}

#[allow(clippy::too_many_arguments)]
fn finish_prepared_v3_cuda_outcome(
    particles: ParticleBatch,
    diagnostic_inputs: crate::core::DiagnosticInputs,
    work_j: Vec<f64>,
    program: &StaticFieldProgramV3,
    config: SimulationConfig,
    remainder_dt_s: f64,
    integrator: Integrator,
    precision: Precision,
    device: &CudaDeviceInfo,
) -> Result<SimulationOutcome, SimulationError> {
    let mut diagnostics = finish_diagnostics_with_work(
        &particles,
        diagnostic_inputs,
        &work_j,
        program.electric_is_zero(),
        config,
    )?;
    if remainder_dt_s > 0.0 {
        diagnostics.steps += 1;
        diagnostics.simulated_time_s += remainder_dt_s;
    }
    let term_kinds = program
        .terms
        .iter()
        .map(StaticFieldTermV3::kind)
        .collect::<Vec<_>>();
    let mut approximations = vec![
        "static field program ABI v3 evaluates ordered analytical and rectilinear-map opcodes at one predicted midpoint"
            .to_owned(),
    ];
    if program
        .terms
        .iter()
        .any(|term| matches!(term, StaticFieldTermV3::RectilinearMap(_)))
    {
        approximations.push(
            "rectilinear maps use component-wise trilinear interpolation and explicit error/zero/clamp out-of-bounds behavior"
                .to_owned(),
        );
    }
    if program.terms.iter().any(|term| {
        matches!(
            term,
            StaticFieldTermV3::Analytical(StaticFieldTermV2::ParallelPlateGap(_))
        )
    }) {
        approximations.push(
            "parallel-plate gaps have abrupt closed-support faces and no fringe field".to_owned(),
        );
    }
    if program.terms.iter().any(|term| {
        matches!(
            term,
            StaticFieldTermV3::Analytical(StaticFieldTermV2::MagneticMultipole(_))
        )
    }) {
        approximations.push(
            "magnetic multipoles are ideal z-invariant current-free two-dimensional fields within hard validity domains"
                .to_owned(),
        );
    }
    match precision {
        Precision::Float64 => {}
        Precision::MixedFloat32Fields => approximations.push(
            "analytical contributions are sampled from binary64 descriptors then rounded float64-to-float32-to-float64; map axes, fields, and interpolation are binary32; accumulation and state remain binary64"
                .to_owned(),
        ),
        Precision::Float32 => approximations.push(
            "state, analytical descriptors, map arenas, charge, mass, and steps use float32; hard validity remains binary64"
                .to_owned(),
        ),
    }
    let source_digest = program.source_content_sha256()?;
    Ok(SimulationOutcome {
        particles,
        diagnostics,
        metadata: RunMetadata {
            backend_requested: "cuda".to_owned(),
            backend_used: match precision {
                Precision::Float64 => Backend::CudaF64,
                Precision::MixedFloat32Fields => Backend::CudaMixedFloat32Fields,
                Precision::Float32 => Backend::CudaF32,
            },
            precision: precision.as_str(),
            state_precision: precision.state_precision(),
            field_precision: precision.field_precision(),
            diagnostics_precision: "float64",
            precision_contract: precision.precision_contract(),
            integrator,
            physical_model:
                "relativistic Lorentz force in an ordered static analytical/map field program",
            numerical_method: match integrator {
                Integrator::Boris => "predicted-position midpoint ABI-v3 CUDA field-program sampling with relativistic Boris momentum rotation and trapezoidal position drift",
                Integrator::HigueraCary => "predicted-position midpoint ABI-v3 CUDA field-program sampling with Higuera-Cary relativistic momentum rotation and trapezoidal position drift",
            },
            state_time_centering: "synchronized position and mechanical momentum",
            field_representation:
                "static field program ABI v3 ordered analytical and rectilinear-map opcodes",
            deterministic: true,
            approximations,
            selection_reason: format!(
                "prepared CUDA {} static field program ABI v3 selected on device {} ({}, compute {}.{}) for {} ordered terms [{}], {} packed maps, source_sha256={source_digest}, remainder_dt_s={remainder_dt_s:.17e}; immutable descriptors and map arenas remained device-resident across invocations while state and double work remained resident across launch chunks",
                precision.as_str(),
                device.index,
                device.name,
                device.compute_major,
                device.compute_minor,
                program.terms.len(),
                term_kinds.join(","),
                program.map_count(),
            ),
        },
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_static_field_program_v3_cuda_with_precision(
    mut particles: ParticleBatch,
    program: StaticFieldProgramV3,
    config: SimulationConfig,
    remainder_dt_s: f64,
    integrator: Integrator,
    precision: Precision,
    device_index: usize,
) -> Result<SimulationOutcome, SimulationError> {
    particles.validate()?;
    program.validate()?;
    config.validate()?;
    validate_remainder(config.dt_s, remainder_dt_s)?;
    if program.terms.len() > STATIC_FIELD_PROGRAM_V3_MAX_OPCODE_COUNT {
        return Err(SimulationError::InvalidInput(format!(
            "static field program v3 has {} terms; CUDA failure ABI supports at most {}",
            program.terms.len(),
            STATIC_FIELD_PROGRAM_V3_MAX_OPCODE_COUNT
        )));
    }
    for particle_index in 0..particles.len() {
        program.ensure_position_valid(
            [
                particles.x[particle_index],
                particles.y[particle_index],
                particles.z[particle_index],
            ],
            particle_index,
            "initial",
        )?;
    }
    if precision == Precision::Float32 {
        for particle_index in 0..particles.len() {
            program.ensure_position_valid(
                [
                    f64::from(checked_f32("particle x", particles.x[particle_index])?),
                    f64::from(checked_f32("particle y", particles.y[particle_index])?),
                    f64::from(checked_f32("particle z", particles.z[particle_index])?),
                ],
                particle_index,
                "float32-rounded initial",
            )?;
        }
    }

    let available_devices = device_count()?;
    if available_devices == 0 {
        return Err(SimulationError::BackendUnavailable(
            "the CUDA runtime reported no visible device".to_owned(),
        ));
    }
    if device_index >= available_devices {
        return Err(SimulationError::InvalidInput(format!(
            "CUDA device_index {device_index} is out of range; {available_devices} device(s) are visible"
        )));
    }
    let device = device_info(device_index)?;
    let device_index_i32 = c_int::try_from(device_index).map_err(|_| {
        SimulationError::InvalidInput(format!("CUDA device index {device_index} is out of range"))
    })?;
    let diagnostic_inputs = capture_diagnostic_inputs(&particles, config.mass_kg);
    let mut work_j = vec![0.0; particles.len()];
    let mut failure_particle = u64::MAX;
    let mut failure_step = u64::MAX;
    let mut failure_opcode = u64::MAX;
    let mut failure_stage = u32::MAX;

    match precision {
        Precision::Float64 | Precision::MixedFloat32Fields => {
            let encoded = encode_static_program_v3_f64(&program, precision)?;
            let view = encoded.view();
            // SAFETY: every host vector and packed descriptor arena is owned by
            // `encoded` for the duration of this synchronous call. The CUDA
            // wrapper validates and deep-copies the complete v3 view before
            // publishing any output state.
            let status = unsafe {
                tembeam_cuda_run_static_program_v3_f64(
                    device_index_i32,
                    particles.len(),
                    particles.x.as_mut_ptr(),
                    particles.y.as_mut_ptr(),
                    particles.z.as_mut_ptr(),
                    particles.px.as_mut_ptr(),
                    particles.py.as_mut_ptr(),
                    particles.pz.as_mut_ptr(),
                    &view,
                    config.charge_c,
                    config.mass_kg,
                    config.dt_s,
                    config.steps,
                    remainder_dt_s,
                    integrator.ffi_code(),
                    i32::from(precision == Precision::MixedFloat32Fields),
                    work_j.as_mut_ptr(),
                    &mut failure_particle,
                    &mut failure_step,
                    &mut failure_opcode,
                    &mut failure_stage,
                )
            };
            check_cuda(status, "run static field program v3 f64-state kernel")?;
        }
        Precision::Float32 => {
            let mut x = vec_f32("particle x", &particles.x)?;
            let mut y = vec_f32("particle y", &particles.y)?;
            let mut z = vec_f32("particle z", &particles.z)?;
            let mut px = vec_f32("particle px", &particles.px)?;
            let mut py = vec_f32("particle py", &particles.py)?;
            let mut pz = vec_f32("particle pz", &particles.pz)?;
            let encoded = encode_static_program_v3_f32(&program)?;
            let view = encoded.view();
            let remainder_f32 = if remainder_dt_s > 0.0 {
                checked_nonzero_f32("remainder_dt_s", remainder_dt_s)?
            } else {
                0.0
            };
            // SAFETY: the f32 state, analytical tables, common map descriptors,
            // and packed f32 arenas remain live through the synchronous call.
            let status = unsafe {
                tembeam_cuda_run_static_program_v3_f32(
                    device_index_i32,
                    particles.len(),
                    x.as_mut_ptr(),
                    y.as_mut_ptr(),
                    z.as_mut_ptr(),
                    px.as_mut_ptr(),
                    py.as_mut_ptr(),
                    pz.as_mut_ptr(),
                    &view,
                    checked_nonzero_f32("charge_c", config.charge_c)?,
                    checked_nonzero_f32("mass_kg", config.mass_kg)?,
                    checked_nonzero_f32("dt_s", config.dt_s)?,
                    config.steps,
                    remainder_f32,
                    integrator.ffi_code(),
                    work_j.as_mut_ptr(),
                    &mut failure_particle,
                    &mut failure_step,
                    &mut failure_opcode,
                    &mut failure_stage,
                )
            };
            check_cuda(status, "run static field program v3 f32 kernel")?;
            particles.x = x.into_iter().map(f64::from).collect();
            particles.y = y.into_iter().map(f64::from).collect();
            particles.z = z.into_iter().map(f64::from).collect();
            particles.px = px.into_iter().map(f64::from).collect();
            particles.py = py.into_iter().map(f64::from).collect();
            particles.pz = pz.into_iter().map(f64::from).collect();
        }
    }

    if failure_particle != u64::MAX {
        let context = format!(
            "particle {failure_particle}, global step {failure_step}, opcode {failure_opcode}"
        );
        return match failure_stage {
            0 => Err(SimulationError::InvalidInput(format!(
                "{context}: predicted midpoint is outside the opcode hard validity domain"
            ))),
            1 => Err(SimulationError::InvalidInput(format!(
                "{context}: returned state is outside the opcode hard validity domain"
            ))),
            2 => Err(SimulationError::NumericalFailure(format!(
                "{context}: field term or ordered superposition produced a non-finite value"
            ))),
            _ => Err(SimulationError::NumericalFailure(format!(
                "{context}: particle state or discrete electric-work accumulation became non-finite"
            ))),
        };
    }

    let mut diagnostics = finish_diagnostics_with_work(
        &particles,
        diagnostic_inputs,
        &work_j,
        program.electric_is_zero(),
        config,
    )?;
    if remainder_dt_s > 0.0 {
        diagnostics.steps += 1;
        diagnostics.simulated_time_s += remainder_dt_s;
    }
    let term_kinds = program
        .terms
        .iter()
        .map(StaticFieldTermV3::kind)
        .collect::<Vec<_>>();
    let mut approximations = vec![
        "static field program ABI v3 evaluates ordered analytical and rectilinear-map opcodes at one predicted midpoint"
            .to_owned(),
    ];
    if program
        .terms
        .iter()
        .any(|term| matches!(term, StaticFieldTermV3::RectilinearMap(_)))
    {
        approximations.push(
            "rectilinear maps use component-wise trilinear interpolation and explicit error/zero/clamp out-of-bounds behavior"
                .to_owned(),
        );
    }
    if program.terms.iter().any(|term| {
        matches!(
            term,
            StaticFieldTermV3::Analytical(StaticFieldTermV2::ParallelPlateGap(_))
        )
    }) {
        approximations.push(
            "parallel-plate gaps have abrupt closed-support faces and no fringe field".to_owned(),
        );
    }
    if program.terms.iter().any(|term| {
        matches!(
            term,
            StaticFieldTermV3::Analytical(StaticFieldTermV2::MagneticMultipole(_))
        )
    }) {
        approximations.push(
            "magnetic multipoles are ideal z-invariant current-free two-dimensional fields within hard validity domains"
                .to_owned(),
        );
    }
    match precision {
        Precision::Float64 => {}
        Precision::MixedFloat32Fields => approximations.push(
            "analytical contributions are sampled from binary64 descriptors then rounded float64-to-float32-to-float64; map axes, fields, and interpolation are binary32; accumulation and state remain binary64"
                .to_owned(),
        ),
        Precision::Float32 => approximations.push(
            "state, analytical descriptors, map arenas, charge, mass, and steps use float32; hard validity remains binary64"
                .to_owned(),
        ),
    }
    let source_digest = program.source_content_sha256()?;
    Ok(SimulationOutcome {
        particles,
        diagnostics,
        metadata: RunMetadata {
            backend_requested: "cuda".to_owned(),
            backend_used: match precision {
                Precision::Float64 => Backend::CudaF64,
                Precision::MixedFloat32Fields => Backend::CudaMixedFloat32Fields,
                Precision::Float32 => Backend::CudaF32,
            },
            precision: precision.as_str(),
            state_precision: precision.state_precision(),
            field_precision: precision.field_precision(),
            diagnostics_precision: "float64",
            precision_contract: precision.precision_contract(),
            integrator,
            physical_model:
                "relativistic Lorentz force in an ordered static analytical/map field program",
            numerical_method: match integrator {
                Integrator::Boris => "predicted-position midpoint ABI-v3 CUDA field-program sampling with relativistic Boris momentum rotation and trapezoidal position drift",
                Integrator::HigueraCary => "predicted-position midpoint ABI-v3 CUDA field-program sampling with Higuera-Cary relativistic momentum rotation and trapezoidal position drift",
            },
            state_time_centering: "synchronized position and mechanical momentum",
            field_representation:
                "static field program ABI v3 ordered analytical and rectilinear-map opcodes",
            deterministic: true,
            approximations,
            selection_reason: format!(
                "CUDA {} static field program ABI v3 selected on device {} ({}, compute {}.{}) for {} ordered terms [{}], {} packed maps, source_sha256={source_digest}, remainder_dt_s={remainder_dt_s:.17e}; descriptors, map arenas, state, and double work remained resident across launch chunks",
                precision.as_str(),
                device.index,
                device.name,
                device.compute_major,
                device.compute_minor,
                program.terms.len(),
                term_kinds.join(","),
                program.map_count(),
            ),
        },
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_rectilinear_map_cuda_with_precision(
    mut particles: ParticleBatch,
    map: RectilinearFieldMap,
    config: SimulationConfig,
    remainder_dt_s: f64,
    integrator: Integrator,
    precision: Precision,
    device_index: usize,
) -> Result<SimulationOutcome, SimulationError> {
    particles.validate()?;
    map.validate()?;
    config.validate()?;
    validate_remainder(config.dt_s, remainder_dt_s)?;
    let available_devices = device_count()?;
    if available_devices == 0 {
        return Err(SimulationError::BackendUnavailable(
            "the CUDA runtime reported no visible device".to_owned(),
        ));
    }
    if device_index >= available_devices {
        return Err(SimulationError::InvalidInput(format!(
            "CUDA device_index {device_index} is out of range; {available_devices} device(s) are visible"
        )));
    }
    let device = device_info(device_index)?;
    let device_index_i32 = c_int::try_from(device_index).map_err(|_| {
        SimulationError::InvalidInput(format!("CUDA device index {device_index} is out of range"))
    })?;
    let diagnostic_inputs = capture_diagnostic_inputs(&particles, config.mass_kg);
    let electric_is_zero = map.electric_is_zero();
    let mut work_j = vec![0.0; particles.len()];
    let mut invalid_index = u64::MAX;
    let bounds = [
        map.x_m[0],
        map.x_m[map.x_m.len() - 1],
        map.y_m[0],
        map.y_m[map.y_m.len() - 1],
        map.z_m[0],
        map.z_m[map.z_m.len() - 1],
    ];
    let (ex64, ey64, ez64) = split_grid_f64(&map.electric_v_per_m);
    let (bx64, by64, bz64) = split_grid_f64(&map.magnetic_t);
    match precision {
        Precision::Float64 => {
            // SAFETY: all particle, axis, and component arrays have been fully
            // validated. The C++ wrapper uploads each once, retains them for
            // every full/remainder launch, synchronizes, then copies back.
            let status = unsafe {
                tembeam_cuda_run_map_f64(
                    device_index_i32,
                    particles.len(),
                    particles.x.as_mut_ptr(),
                    particles.y.as_mut_ptr(),
                    particles.z.as_mut_ptr(),
                    particles.px.as_mut_ptr(),
                    particles.py.as_mut_ptr(),
                    particles.pz.as_mut_ptr(),
                    map.x_m.as_ptr(),
                    map.x_m.len(),
                    map.y_m.as_ptr(),
                    map.y_m.len(),
                    map.z_m.as_ptr(),
                    map.z_m.len(),
                    ex64.as_ptr(),
                    ey64.as_ptr(),
                    ez64.as_ptr(),
                    bx64.as_ptr(),
                    by64.as_ptr(),
                    bz64.as_ptr(),
                    map.out_of_bounds.ffi_code(),
                    0,
                    config.charge_c,
                    config.mass_kg,
                    config.dt_s,
                    config.steps,
                    remainder_dt_s,
                    integrator.ffi_code(),
                    work_j.as_mut_ptr(),
                    &mut invalid_index,
                )
            };
            check_cuda(status, "run rectilinear-map f64 kernel")?;
        }
        Precision::Float32 | Precision::MixedFloat32Fields => {
            let x_axis = axis_f32("x", &map.x_m)?;
            let y_axis = axis_f32("y", &map.y_m)?;
            let z_axis = axis_f32("z", &map.z_m)?;
            let (ex, ey, ez) = split_grid_f32("electric", &map.electric_v_per_m)?;
            let (bx, by, bz) = split_grid_f32("magnetic", &map.magnetic_t)?;
            if precision == Precision::MixedFloat32Fields {
                // SAFETY: state/config remain f64. Axes and payload are strict
                // finite f32 arrays; original f64 bounds are passed separately.
                let status = unsafe {
                    tembeam_cuda_run_map_mixed_f32_fields(
                        device_index_i32,
                        particles.len(),
                        particles.x.as_mut_ptr(),
                        particles.y.as_mut_ptr(),
                        particles.z.as_mut_ptr(),
                        particles.px.as_mut_ptr(),
                        particles.py.as_mut_ptr(),
                        particles.pz.as_mut_ptr(),
                        x_axis.as_ptr(),
                        x_axis.len(),
                        y_axis.as_ptr(),
                        y_axis.len(),
                        z_axis.as_ptr(),
                        z_axis.len(),
                        ex.as_ptr(),
                        ey.as_ptr(),
                        ez.as_ptr(),
                        bx.as_ptr(),
                        by.as_ptr(),
                        bz.as_ptr(),
                        bounds.as_ptr(),
                        map.out_of_bounds.ffi_code(),
                        config.charge_c,
                        config.mass_kg,
                        config.dt_s,
                        config.steps,
                        remainder_dt_s,
                        integrator.ffi_code(),
                        work_j.as_mut_ptr(),
                        &mut invalid_index,
                    )
                };
                check_cuda(status, "run rectilinear-map mixed f32-map/f64-state kernel")?;
            } else {
                let mut x = vec_f32("particle x", &particles.x)?;
                let mut y = vec_f32("particle y", &particles.y)?;
                let mut z = vec_f32("particle z", &particles.z)?;
                let mut px = vec_f32("particle px", &particles.px)?;
                let mut py = vec_f32("particle py", &particles.py)?;
                let mut pz = vec_f32("particle pz", &particles.pz)?;
                let remainder = if remainder_dt_s > 0.0 {
                    checked_nonzero_f32("remainder_dt_s", remainder_dt_s)?
                } else {
                    0.0
                };
                let dt_f32 = checked_nonzero_f32("dt_s", config.dt_s)?;
                if remainder > 0.0 && remainder >= dt_f32 {
                    return Err(SimulationError::InvalidInput(
                        "remainder_dt_s is not smaller than dt_s after float32 conversion"
                            .to_owned(),
                    ));
                }
                // SAFETY: all arrays retain their validated common lengths.
                // Original f64 bounds remain a separate hard-policy contract.
                let status = unsafe {
                    tembeam_cuda_run_map_f32(
                        device_index_i32,
                        particles.len(),
                        x.as_mut_ptr(),
                        y.as_mut_ptr(),
                        z.as_mut_ptr(),
                        px.as_mut_ptr(),
                        py.as_mut_ptr(),
                        pz.as_mut_ptr(),
                        x_axis.as_ptr(),
                        x_axis.len(),
                        y_axis.as_ptr(),
                        y_axis.len(),
                        z_axis.as_ptr(),
                        z_axis.len(),
                        ex.as_ptr(),
                        ey.as_ptr(),
                        ez.as_ptr(),
                        bx.as_ptr(),
                        by.as_ptr(),
                        bz.as_ptr(),
                        bounds.as_ptr(),
                        map.out_of_bounds.ffi_code(),
                        checked_nonzero_f32("charge_c", config.charge_c)?,
                        checked_nonzero_f32("mass_kg", config.mass_kg)?,
                        dt_f32,
                        config.steps,
                        remainder,
                        integrator.ffi_code(),
                        work_j.as_mut_ptr(),
                        &mut invalid_index,
                    )
                };
                check_cuda(status, "run rectilinear-map f32 kernel")?;
                particles.x = x.into_iter().map(f64::from).collect();
                particles.y = y.into_iter().map(f64::from).collect();
                particles.z = z.into_iter().map(f64::from).collect();
                particles.px = px.into_iter().map(f64::from).collect();
                particles.py = py.into_iter().map(f64::from).collect();
                particles.pz = pz.into_iter().map(f64::from).collect();
            }
        }
    }
    if invalid_index != u64::MAX {
        return Err(SimulationError::InvalidInput(format!(
            "particle {invalid_index} reached a predicted midpoint or returned state outside the rectilinear map domain under out_of_bounds=error"
        )));
    }
    let mut diagnostics = finish_diagnostics_with_work(
        &particles,
        diagnostic_inputs,
        &work_j,
        electric_is_zero,
        config,
    )?;
    if remainder_dt_s > 0.0 {
        diagnostics.steps += 1;
        diagnostics.simulated_time_s += remainder_dt_s;
    }
    let resident_map_bytes = map.resident_map_bytes(precision)?;
    let mut approximations = vec![format!(
        "trilinear rectilinear-map interpolation; out_of_bounds={}",
        map.out_of_bounds.as_str()
    )];
    match precision {
        Precision::Float64 => {}
        Precision::Float32 => approximations.push("state, map axes/payload, coordinate gather, and pusher use float32; original f64 domain bounds and diagnostics remain float64".to_owned()),
        Precision::MixedFloat32Fields => approximations.push("map axes/payload, coordinate gather, and trilinear interpolation use float32; original-domain validity, particle state, and pusher use float64".to_owned()),
    }
    Ok(SimulationOutcome {
        particles,
        diagnostics,
        metadata: RunMetadata {
            backend_requested: "cuda".to_owned(),
            backend_used: match precision {
                Precision::Float64 => Backend::CudaF64,
                Precision::Float32 => Backend::CudaF32,
                Precision::MixedFloat32Fields => Backend::CudaMixedFloat32Fields,
            },
            precision: precision.as_str(),
            state_precision: precision.state_precision(),
            field_precision: precision.field_precision(),
            diagnostics_precision: "float64",
            precision_contract: precision.precision_contract(),
            integrator,
            physical_model: "relativistic Lorentz force in prescribed static rectilinear electric/magnetic field maps",
            numerical_method: match integrator {
                Integrator::Boris => "predicted-position midpoint trilinear map gather with relativistic Boris momentum rotation and trapezoidal position drift",
                Integrator::HigueraCary => "predicted-position midpoint trilinear map gather with Higuera-Cary momentum rotation and trapezoidal position drift",
            },
            state_time_centering: "synchronized position and mechanical momentum",
            field_representation: "static rectilinear SI E/B grids with trilinear interpolation",
            deterministic: true,
            approximations,
            selection_reason: format!(
                "CUDA {} rectilinear-map backend selected on device {} ({}, compute {}.{}), shape {:?}, out_of_bounds={}, resident_map_bytes={resident_map_bytes}",
                precision.as_str(), device.index, device.name, device.compute_major,
                device.compute_minor, map.grid_shape(), map.out_of_bounds.as_str()
            ),
        },
    })
}

fn split_grid_f64(values: &[[f64; 3]]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    (
        values.iter().map(|value| value[0]).collect(),
        values.iter().map(|value| value[1]).collect(),
        values.iter().map(|value| value[2]).collect(),
    )
}

type GridComponentsF32 = (Vec<f32>, Vec<f32>, Vec<f32>);

fn split_grid_f32(name: &str, values: &[[f64; 3]]) -> Result<GridComponentsF32, SimulationError> {
    let mut x = Vec::with_capacity(values.len());
    let mut y = Vec::with_capacity(values.len());
    let mut z = Vec::with_capacity(values.len());
    for (index, value) in values.iter().enumerate() {
        x.push(checked_f32(&format!("{name}[{index},0]"), value[0])?);
        y.push(checked_f32(&format!("{name}[{index},1]"), value[1])?);
        z.push(checked_f32(&format!("{name}[{index},2]"), value[2])?);
    }
    Ok((x, y, z))
}

fn axis_f32(name: &str, values: &[f64]) -> Result<Vec<f32>, SimulationError> {
    let converted: Vec<f32> = values
        .iter()
        .enumerate()
        .map(|(index, value)| checked_f32(&format!("map axis {name}[{index}]"), *value))
        .collect::<Result<_, _>>()?;
    if converted.windows(2).any(|window| window[0] >= window[1]) {
        return Err(SimulationError::InvalidInput(format!(
            "rectilinear map `{name}` axis is not strictly increasing after float32 conversion"
        )));
    }
    Ok(converted)
}

fn vec_f32(name: &str, values: &[f64]) -> Result<Vec<f32>, SimulationError> {
    values
        .iter()
        .enumerate()
        .map(|(index, value)| checked_f32(&format!("{name}[{index}]"), *value))
        .collect()
}

fn check_cuda(status: c_int, operation: &str) -> Result<(), SimulationError> {
    if status == 0 {
        return Ok(());
    }
    // SAFETY: cudaGetErrorString accepts every CUDA error code. Defensively
    // handle a null pointer in case a non-runtime code reaches this boundary.
    let pointer = unsafe { cudaGetErrorString(status) };
    let description = if pointer.cast::<c_void>().is_null() {
        "unknown CUDA error".to_owned()
    } else {
        // SAFETY: CUDA documents this as a pointer to a NUL-terminated static string.
        unsafe { CStr::from_ptr(pointer) }
            .to_string_lossy()
            .into_owned()
    };
    Err(SimulationError::BackendFailure(format!(
        "failed to {operation}: CUDA error {status} ({description})"
    )))
}

fn check_prepared_cuda(
    status: c_int,
    detail: CudaPreparedV2CallStatus,
    operation: &str,
) -> Result<(), SimulationError> {
    if status == 0 {
        return Ok(());
    }
    let pointer = unsafe { cudaGetErrorString(status) };
    let description = if pointer.cast::<c_void>().is_null() {
        "unknown CUDA error".to_owned()
    } else {
        unsafe { CStr::from_ptr(pointer) }
            .to_string_lossy()
            .into_owned()
    };
    Err(SimulationError::BackendFailure(format!(
        "failed to {operation}: CUDA error {status} ({description}); phase={}, primary_cuda_error={}, cleanup_cuda_error={}",
        detail.phase, detail.primary_cuda_error, detail.cleanup_cuda_error
    )))
}
