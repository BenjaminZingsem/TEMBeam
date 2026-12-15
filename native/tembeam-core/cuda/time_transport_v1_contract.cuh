#pragma once

#include <cstddef>
#include <cstdint>

// Additive ABI for the emission-anchored FP64 CUDA transport session.  It does
// not alter any prepared-static-program or resident-v2/v3 layout.
constexpr std::uint64_t TEMBEAM_CUDA_TIME_TRANSPORT_ABI_V1 = 1;

enum TembeamCudaTimeFieldKindV1 : std::uint32_t {
    TEMBEAM_CUDA_TIME_FIELD_STATIC_V3_F64 = 0,
    TEMBEAM_CUDA_TIME_FIELD_ELECTRIC_PHASOR = 1,
};

enum TembeamCudaTimeEventKindV1 : std::uint32_t {
    TEMBEAM_CUDA_TIME_EVENT_OBSERVATION = 0,
    TEMBEAM_CUDA_TIME_EVENT_APERTURE = 1,
    TEMBEAM_CUDA_TIME_EVENT_DOMAIN_EXIT = 2,
    TEMBEAM_CUDA_TIME_EVENT_TIME_LIMIT = 3,
};

enum TembeamCudaTimeEventLocalizationV1 : std::uint32_t {
    TEMBEAM_CUDA_TIME_EVENT_INITIAL = 0,
    TEMBEAM_CUDA_TIME_EVENT_CHORD = 1,
    TEMBEAM_CUDA_TIME_EVENT_FIXED_LIMIT = 2,
};

enum TembeamCudaTimeLimitReasonV1 : std::uint32_t {
    TEMBEAM_CUDA_TIME_LIMIT_NONE = 0,
    TEMBEAM_CUDA_TIME_LIMIT_ABSOLUTE_STOP = 1,
    TEMBEAM_CUDA_TIME_LIMIT_MAXIMUM_STEPS = 2,
};

enum TembeamCudaTimeParticleStatusV1 : std::uint32_t {
    TEMBEAM_CUDA_TIME_PARTICLE_ACTIVE = 0,
    TEMBEAM_CUDA_TIME_PARTICLE_APERTURE_ABSORBED = 1,
    TEMBEAM_CUDA_TIME_PARTICLE_DOMAIN_EXITED = 2,
    TEMBEAM_CUDA_TIME_PARTICLE_TIME_LIMIT = 3,
};

// `owner` is borrowed.  Kind 0 requires an immutable prepared-v3 FP64 owner;
// kind 1 requires an electric-phasor-map-v1 owner.  Placement is used only by
// kind 0 and is row-major local-to-global R plus global translation.
struct TembeamCudaTimeFieldBindingV1 {
    std::uint32_t kind;
    std::uint32_t reserved_zero;
    const void* owner;
    double rotation_local_to_global[9];
    double translation_global_m[3];
};

struct TembeamCudaTimePlaneV1 {
    double origin_m[3];
    double tangent_u[3];
    double tangent_v[3];
    double normal[3];
    double half_extent_m[2];
};

struct TembeamCudaTimeApertureV1 {
    double origin_m[3];
    double tangent_u[3];
    double tangent_v[3];
    double normal[3];
    std::uint32_t shape;
    std::uint32_t policy;
    double opening_m[2];
};

struct TembeamCudaTimeDomainV1 {
    double minimum_m[3];
    double maximum_m[3];
    double center_transverse_m[2];
    double axial_min_m;
    double axial_max_m;
    double radius_m;
    std::uint32_t kind;
    std::uint32_t axis;
    std::uint32_t policy;
    std::uint32_t reserved_zero;
};

struct TembeamCudaTimeTransportDescriptorV1 {
    std::uint64_t abi_version;
    std::int32_t device_index;
    std::uint32_t integrator;  // 0 Boris, 1 Higuera-Cary.
    const TembeamCudaTimeFieldBindingV1* fields;
    std::size_t field_count;
    const TembeamCudaTimePlaneV1* planes;
    std::size_t plane_count;
    const TembeamCudaTimeApertureV1* apertures;
    std::size_t aperture_count;
    const TembeamCudaTimeDomainV1* domains;
    std::size_t domain_count;
    double charge_c;
    double mass_kg;
    double step_dt_s;
    double absolute_stop_time_s;
    std::uint32_t has_absolute_stop;
    std::uint32_t reserved_zero;
    std::uint64_t maximum_relative_steps;
    std::uint64_t trajectory_stride;
};

// Names are deliberately absent: Rust canonicalizes descriptors by name and
// assigns presentation sequence ranks after sorting the complete snapshot.
struct TembeamCudaTimeEventV1 {
    std::uint64_t particle_index;
    std::uint64_t descriptor_index;
    std::uint64_t step_or_completed_steps;
    std::uint32_t kind;
    std::uint32_t localization;
    std::int32_t direction;
    std::uint32_t outcome;
    std::uint32_t policy;
    std::uint32_t time_limit_reason;
    double fraction;
    double time_s;
    double position_m[3];
    double momentum_kg_m_s[3];
    double local_position_m[3];
};

struct TembeamCudaTimeTraceV1 {
    std::uint64_t particle_index;
    std::uint64_t completed_steps;
    double time_s;
    double position_m[3];
    double momentum_kg_m_s[3];
};

// First deterministic numerical failure.  kind: 1 clock, 2 transform/static,
// 3 phasor, 4 superposition/pusher, 5 geometry/event, 6 accounting.
// stage: 0 initial/start, 1 clock, 2 midpoint, 3 returned, 4 geometry,
// 5 work/accounting.  Indices not applicable to a failure are UINT64_MAX.
struct TembeamCudaTimeFailureV1 {
    std::uint32_t present;
    std::uint32_t kind;
    std::uint32_t stage;
    std::uint32_t phasor_failure_kind;
    std::uint64_t relative_step;
    std::uint64_t particle_index;
    std::uint64_t field_term_index;
    std::uint64_t static_opcode_index;
};

struct TembeamCudaTimeAdvanceV1 {
    std::uint64_t advanced_steps;
    std::uint64_t particle_steps_low;
    std::uint64_t particle_steps_high;
    std::uint64_t events_added;
    std::uint64_t traces_added;
    std::uint64_t active_particle_count;
    std::uint32_t completed;
    std::uint32_t reserved_zero;
};

struct TembeamCudaTimeCallStatusV1 {
    std::int32_t primary_cuda_error;
    std::int32_t cleanup_cuda_error;
    std::uint32_t phase;
    std::uint32_t reserved_zero;
};

struct TembeamCudaTimeInfoV1 {
    std::uint64_t abi_version;
    std::int32_t device_index;
    std::uint32_t state;  // 0 ready, 1 active, 2 completed, 3 failed.
    std::uint64_t particle_count;
    std::uint64_t active_particle_count;
    std::uint64_t aperture_absorbed_count;
    std::uint64_t domain_exited_count;
    std::uint64_t time_limit_count;
    std::uint64_t maximum_relative_steps;
    std::uint64_t advanced_steps;
    std::uint64_t particle_steps_low;
    std::uint64_t particle_steps_high;
    std::uint64_t field_count;
    std::uint64_t resident_field_binding_bytes;
    std::uint64_t resident_state_bytes;
    std::uint64_t event_count;
    std::uint64_t trace_count;
    std::uint64_t scratch_capacity;
    std::uint64_t descriptor_upload_count;
    std::uint64_t state_upload_count;
    std::uint64_t state_download_count;
    std::uint64_t advance_call_count;
    std::uint64_t kernel_launch_count;
    std::uint64_t retry_count;
    std::uint64_t rollback_copy_count;
    std::uint64_t failure_download_count;
    std::uint64_t event_download_count;
    std::uint64_t event_record_download_count;
    std::uint64_t event_download_bytes;
    std::uint64_t trace_download_count;
    std::uint64_t trace_record_download_count;
    std::uint64_t trace_download_bytes;
};

static_assert(sizeof(TembeamCudaTimeFieldBindingV1) == 112, "time field binding ABI changed");
static_assert(sizeof(TembeamCudaTimePlaneV1) == 112, "time plane ABI changed");
static_assert(sizeof(TembeamCudaTimeApertureV1) == 120, "time aperture ABI changed");
static_assert(sizeof(TembeamCudaTimeDomainV1) == 104, "time domain ABI changed");
static_assert(sizeof(TembeamCudaTimeTransportDescriptorV1) == 136, "time descriptor ABI changed");
static_assert(sizeof(TembeamCudaTimeEventV1) == 136, "time event ABI changed");
static_assert(sizeof(TembeamCudaTimeTraceV1) == 72, "time trace ABI changed");
static_assert(sizeof(TembeamCudaTimeFailureV1) == 48, "time failure ABI changed");
static_assert(sizeof(TembeamCudaTimeAdvanceV1) == 56, "time advance ABI changed");
static_assert(sizeof(TembeamCudaTimeCallStatusV1) == 16, "time call-status ABI changed");
static_assert(sizeof(TembeamCudaTimeInfoV1) == 248, "time info ABI changed");

extern "C" int tembeam_cuda_time_transport_create_v1(
    const TembeamCudaTimeTransportDescriptorV1* descriptor,
    std::size_t particle_count,
    const double* host_x, const double* host_y, const double* host_z,
    const double* host_px, const double* host_py, const double* host_pz,
    const double* host_emission_times_s,
    void** output_owner, TembeamCudaTimeFailureV1* failure,
    TembeamCudaTimeCallStatusV1* call_status);

extern "C" int tembeam_cuda_time_transport_advance_v1(
    void* owner, std::uint64_t requested_steps,
    TembeamCudaTimeAdvanceV1* result, TembeamCudaTimeFailureV1* failure,
    TembeamCudaTimeCallStatusV1* call_status);

extern "C" int tembeam_cuda_time_transport_copy_state_v1(
    void* owner, std::size_t capacity,
    double* host_x, double* host_y, double* host_z,
    double* host_px, double* host_py, double* host_pz,
    double* host_times_s, std::uint32_t* host_statuses, double* host_work_j,
    std::size_t* output_count, TembeamCudaTimeCallStatusV1* call_status);

extern "C" int tembeam_cuda_time_transport_copy_events_v1(
    void* owner, std::size_t offset, TembeamCudaTimeEventV1* host_events,
    std::size_t capacity, std::size_t* output_count,
    TembeamCudaTimeCallStatusV1* call_status);

extern "C" int tembeam_cuda_time_transport_copy_traces_v1(
    void* owner, std::size_t offset, TembeamCudaTimeTraceV1* host_traces,
    std::size_t capacity, std::size_t* output_count,
    TembeamCudaTimeCallStatusV1* call_status);

extern "C" int tembeam_cuda_time_transport_info_v1(
    const void* owner, TembeamCudaTimeInfoV1* info);

// Consuming close. A valid owner is consumed even when device selection or a
// release reports an error; callers clear their unique handle before calling.
extern "C" int tembeam_cuda_time_transport_close_v1(
    void* owner, TembeamCudaTimeCallStatusV1* call_status);
