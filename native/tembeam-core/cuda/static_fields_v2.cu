#include <cuda_runtime.h>

#include <cfloat>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <new>

#include "direct_coulomb_static_contract.cuh"
#include "static_failure_record.cuh"
#include "coulomb_failure_record.cuh"

namespace {

constexpr double SPEED_OF_LIGHT_M_PER_S = 299792458.0;
constexpr unsigned int THREADS_PER_BLOCK = 256;
constexpr unsigned int STEPS_PER_LAUNCH = 1024;
constexpr std::uint32_t KIND_UNIFORM = 0;
constexpr std::uint32_t KIND_GLASER = 1;
constexpr std::uint32_t KIND_GAP = 2;
constexpr std::uint32_t KIND_MULTIPOLE = 3;
constexpr std::uint32_t KIND_RECTILINEAR_MAP = 4;
constexpr std::uint64_t NO_FAILURE = ULLONG_MAX;
constexpr std::uint64_t OPCODE_MASK = (1ULL << 20) - 1;
constexpr std::uint32_t STATIC_FAILURE_PHYSICS = 0U;
constexpr std::uint32_t STATIC_FAILURE_OVERFLOW = 1U;
constexpr std::uint32_t STATIC_FAILURE_EVENT = 2U;
constexpr unsigned int COUPLED_DIRECT_INDEX_BITS = 12;
constexpr unsigned int COUPLED_DIRECT_STAGE_SHIFT =
    2 * COUPLED_DIRECT_INDEX_BITS;
constexpr unsigned int COUPLED_DIRECT_STEP_SHIFT =
    COUPLED_DIRECT_STAGE_SHIFT + 2;

struct StaticOpcodeV2 {
    std::uint32_t kind;
    std::uint32_t typed_index;
};

struct StaticUniformF64 {
    double electric[3];
    double magnetic[3];
};

struct StaticUniformF32 {
    float electric[3];
    float magnetic[3];
};

struct StaticGlaserF64 {
    double peak_magnetic;
    double center_x;
    double center_y;
    double center_z;
    double characteristic_length;
    double validity_radius;
    double validity_z_min;
    double validity_z_max;
};

struct StaticGlaserF32 {
    float peak_magnetic;
    float center_x;
    float center_y;
    float center_z;
    float characteristic_length;
    double validity_center_x;
    double validity_center_y;
    double validity_radius;
    double validity_z_min;
    double validity_z_max;
};

struct StaticGapF64 {
    std::uint32_t axis;
    std::uint32_t reserved_u32;
    double center[3];
    double gap_length;
    double gap_voltage;
    double validity_radius;
    double reserved_f64;
};

struct StaticGapF32 {
    std::uint32_t axis;
    std::uint32_t reserved_u32;
    float center[3];
    float gap_length;
    float gap_voltage;
    std::uint32_t reserved_padding;
    double validity_center[3];
    double validity_radius;
};

struct StaticMultipoleF64 {
    std::uint32_t order;
    std::uint32_t reserved_u32;
    double strength;
    double center[3];
    double orientation_cos;
    double orientation_sin;
    double validity_radius;
    double validity_z_min;
    double validity_z_max;
};

struct StaticMultipoleF32 {
    std::uint32_t order;
    std::uint32_t reserved_u32;
    float strength;
    float center[3];
    float orientation_cos;
    float orientation_sin;
    double validity_center[3];
    double validity_orientation_cos;
    double validity_orientation_sin;
    double validity_radius;
    double validity_z_min;
    double validity_z_max;
};

struct StaticProgramV2F64View {
    const StaticOpcodeV2* opcodes;
    std::size_t opcode_count;
    const StaticUniformF64* uniforms;
    std::size_t uniform_count;
    const StaticGlaserF64* glasers;
    std::size_t glaser_count;
    const StaticGapF64* gaps;
    std::size_t gap_count;
    const StaticMultipoleF64* multipoles;
    std::size_t multipole_count;
};

struct StaticProgramV2F32View {
    const StaticOpcodeV2* opcodes;
    std::size_t opcode_count;
    const StaticUniformF32* uniforms;
    std::size_t uniform_count;
    const StaticGlaserF32* glasers;
    std::size_t glaser_count;
    const StaticGapF32* gaps;
    std::size_t gap_count;
    const StaticMultipoleF32* multipoles;
    std::size_t multipole_count;
};

struct RectilinearMapV3 {
    std::uint64_t x_offset;
    std::uint64_t y_offset;
    std::uint64_t z_offset;
    std::uint64_t field_offset;
    std::uint64_t nx;
    std::uint64_t ny;
    std::uint64_t nz;
    std::uint32_t out_of_bounds_policy;
    std::uint32_t reserved_zero;
    double bounds[6];
};

// Map scalar pointers are untyped in the binary64-state view because FP64
// uses binary64 arenas while mixed-field execution uses binary32 arenas. The
// explicit mixed_fields call argument selects the only legal interpretation.
struct StaticProgramV3F64View {
    const StaticOpcodeV2* opcodes;
    std::size_t opcode_count;
    const StaticUniformF64* uniforms;
    std::size_t uniform_count;
    const StaticGlaserF64* glasers;
    std::size_t glaser_count;
    const StaticGapF64* gaps;
    std::size_t gap_count;
    const StaticMultipoleF64* multipoles;
    std::size_t multipole_count;
    const RectilinearMapV3* maps;
    std::size_t map_count;
    const void* map_axes;
    std::size_t map_axis_scalar_count;
    const void* map_fields;
    std::size_t map_field_scalar_count;
};

struct StaticProgramV3F32View {
    const StaticOpcodeV2* opcodes;
    std::size_t opcode_count;
    const StaticUniformF32* uniforms;
    std::size_t uniform_count;
    const StaticGlaserF32* glasers;
    std::size_t glaser_count;
    const StaticGapF32* gaps;
    std::size_t gap_count;
    const StaticMultipoleF32* multipoles;
    std::size_t multipole_count;
    const RectilinearMapV3* maps;
    std::size_t map_count;
    const float* map_axes;
    std::size_t map_axis_scalar_count;
    const float* map_fields;
    std::size_t map_field_scalar_count;
};

// Additive resident event ABI. Plane geometry and event payloads remain
// binary64 even when particle state is binary32. These definitions live next
// to the pusher-visible types because event-enabled kernels record crossings
// directly from their per-step register state.
struct TembeamCudaResidentPlaneV1 {
    double origin[3];
    double tangent_u[3];
    double tangent_v[3];
    double normal[3];
    double half_extent[2];
};

struct TembeamCudaResidentPlaneEventV1 {
    std::uint64_t particle_index;
    std::uint64_t plane_index;
    std::uint64_t step_index;
    std::int32_t direction;
    std::uint32_t reserved;
    double fraction;
    double position[3];
    double momentum[3];
    double local_position[3];
};

struct ResidentEventCountersV1 {
    unsigned long long attempted;
    unsigned long long overflow;
};

// Additive WP-032a aperture ABI. Geometry and event payloads are binary64 in
// every execution-precision mode. Shape: 0=circular, 1=rectangular,
// 2=annular. Policy: 0=absorb, 1=record_and_absorb. Opening parameters are
// radius/unused, half_u/half_v, or inner_radius/outer_radius respectively.
struct TembeamCudaResidentApertureV2 {
    double origin[3];
    double tangent_u[3];
    double tangent_v[3];
    double normal[3];
    std::uint32_t shape;
    std::uint32_t policy;
    double opening[2];
};

struct TembeamCudaResidentApertureEventV2 {
    std::uint64_t particle_index;
    std::uint64_t aperture_index;
    std::uint64_t step_index;
    // 0=initial_state_ownership, 1=accepted_step_chord.
    std::uint32_t localization;
    // 1=positive normal, -1=negative normal, 0=tangential.
    std::int32_t direction;
    // 0=transmitted, 1=blocked.
    std::uint32_t outcome;
    std::uint32_t policy;
    double fraction;
    double position[3];
    double momentum[3];
    double local_position[3];
};

struct TembeamCudaResidentApertureParticleStatusV2 {
    // 0=active, 1=aperture_absorbed.
    std::uint32_t status;
    std::uint32_t reserved;
    // UINT64_MAX while active.
    std::uint64_t aperture_index;
    // Zero-based accepted step, or UINT64_MAX for initial ownership/active.
    std::uint64_t step_index;
    // 0 for initial ownership/active, otherwise the accepted chord fraction.
    double fraction;
};

// Additive WP-032b tracking-domain descriptors.  Domains use the public
// TrackingDomain coordinate convention: global AABBs and finite cylinders
// whose axis is one global Cartesian axis.  Kind: 0=AABB, 1=cylinder.
// Axis: 0=x, 1=y, 2=z.  Policy: 0=terminate,
// 1=record_exit_and_remove.  Unused fields are required to be finite zeroes.
struct TembeamCudaResidentTrackingDomainV2 {
    double minimum[3];
    double maximum[3];
    double center_transverse[2];
    double axial_min;
    double axial_max;
    double radius;
    std::uint32_t kind;
    std::uint32_t axis;
    std::uint32_t policy;
    std::uint32_t reserved;
};

// One tagged WP-032 geometry event buffer is shared by passive planes,
// apertures, and tracking domains.  Kind: 0=plane, 1=aperture, 2=domain.
// Localization: 0=initial ownership, 1=accepted endpoint chord.  Outcome:
// 0=record/transmitted, 1=blocked, 2=domain_exit.
struct TembeamCudaResidentGeometryEventV2 {
    std::uint64_t particle_index;
    std::uint64_t descriptor_index;
    std::uint64_t step_index;
    std::uint32_t kind;
    std::uint32_t localization;
    std::int32_t direction;
    std::uint32_t outcome;
    std::uint32_t policy;
    std::uint32_t reserved;
    double fraction;
    double position[3];
    double momentum[3];
    double local_position[3];
};

struct TembeamCudaResidentGeometryParticleStatusV2 {
    // 0=active, 1=aperture_absorbed, 2=domain_exit.
    std::uint32_t status;
    std::uint32_t terminal_kind;
    // UINT64_MAX while active.
    std::uint64_t descriptor_index;
    // Zero-based accepted step, or UINT64_MAX for initial ownership/active.
    std::uint64_t step_index;
    double fraction;
};

struct ResidentApertureCountersV2 {
    unsigned long long attempted;
    unsigned long long overflow;
    unsigned long long active_count;
    unsigned long long absorbed_count;
    unsigned long long exited_count;
    // One plus the global accepted step of the latest later absorption; zero
    // if all absorptions so far were initial-ownership decisions. The biased
    // representation permits atomicMax while preserving a no-later-event
    // sentinel.
    unsigned long long last_terminal_step_plus_one;
};

struct StaticFailureSinkV1 {
    TembeamStaticFailureCandidateV1* candidates;
    unsigned long long* legacy_packed;
    std::uint64_t step_base;

    __host__ __device__ StaticFailureSinkV1(
        TembeamStaticFailureCandidateV1* value, std::uint64_t base = 0)
        : candidates(value), legacy_packed(nullptr), step_base(base) {}
    __host__ __device__ StaticFailureSinkV1(unsigned long long* value)
        : candidates(nullptr), legacy_packed(value), step_base(0) {}
};

static_assert(sizeof(StaticOpcodeV2) == 8 && alignof(StaticOpcodeV2) == 4,
              "StaticOpcodeV2 ABI layout changed");
static_assert(sizeof(StaticUniformF64) == 48 && alignof(StaticUniformF64) == 8,
              "StaticUniformF64 ABI layout changed");
static_assert(sizeof(StaticUniformF32) == 24 && alignof(StaticUniformF32) == 4,
              "StaticUniformF32 ABI layout changed");
static_assert(sizeof(StaticGlaserF64) == 64 && alignof(StaticGlaserF64) == 8,
              "StaticGlaserF64 ABI layout changed");
static_assert(sizeof(StaticGlaserF32) == 64 && alignof(StaticGlaserF32) == 8,
              "StaticGlaserF32 ABI layout changed");
static_assert(sizeof(StaticGapF64) == 64 && alignof(StaticGapF64) == 8,
              "StaticGapF64 ABI layout changed");
static_assert(sizeof(StaticGapF32) == 64 && alignof(StaticGapF32) == 8,
              "StaticGapF32 ABI layout changed");
static_assert(sizeof(StaticMultipoleF64) == 80 && alignof(StaticMultipoleF64) == 8,
              "StaticMultipoleF64 ABI layout changed");
static_assert(sizeof(StaticMultipoleF32) == 96 && alignof(StaticMultipoleF32) == 8,
              "StaticMultipoleF32 ABI layout changed");
static_assert(sizeof(StaticProgramV2F64View) == 80 &&
                  alignof(StaticProgramV2F64View) == 8,
              "StaticProgramV2F64View ABI layout changed");
static_assert(sizeof(StaticProgramV2F32View) == 80 &&
                  alignof(StaticProgramV2F32View) == 8,
              "StaticProgramV2F32View ABI layout changed");
static_assert(sizeof(RectilinearMapV3) == 112 &&
                  alignof(RectilinearMapV3) == 8,
              "RectilinearMapV3 ABI layout changed");
static_assert(sizeof(StaticProgramV3F64View) == 128 &&
                  alignof(StaticProgramV3F64View) == 8,
              "StaticProgramV3F64View ABI layout changed");
static_assert(sizeof(StaticProgramV3F32View) == 128 &&
                  alignof(StaticProgramV3F32View) == 8,
              "StaticProgramV3F32View ABI layout changed");

__device__ __forceinline__ double gamma_f64(
    double px, double py, double pz, double mass) {
    const double mc = mass * SPEED_OF_LIGHT_M_PER_S;
    return hypot(1.0, hypot(hypot(px / mc, py / mc), pz / mc));
}

__device__ __forceinline__ float gamma_f32(
    float px, float py, float pz, float mass) {
    const float mc = mass * 299792458.0f;
    return hypotf(1.0f, hypotf(hypotf(px / mc, py / mc), pz / mc));
}

template <typename Momentum>
__device__ __forceinline__ double kinetic_energy_j(
    Momentum px, Momentum py, Momentum pz, double mass) {
    const double mc = mass * SPEED_OF_LIGHT_M_PER_S;
    const double scaled_norm = hypot(
        hypot(static_cast<double>(px) / mc, static_cast<double>(py) / mc),
        static_cast<double>(pz) / mc);
    const double gamma = hypot(1.0, scaled_norm);
    return (scaled_norm * scaled_norm / (gamma + 1.0)) * mass *
        SPEED_OF_LIGHT_M_PER_S * SPEED_OF_LIGHT_M_PER_S;
}

template <typename Momentum>
__device__ __forceinline__ void update_resident_energy_drift_v2(
    std::size_t index, Momentum px, Momentum py, Momentum pz,
    double diagnostic_mass, const double* initial_kinetic_energy_j,
    double* maximum_relative_drift) {
    if (maximum_relative_drift == nullptr) return;
    const double current = kinetic_energy_j(px, py, pz, diagnostic_mass);
    const double initial = initial_kinetic_energy_j[index];
    const double scale = fmax(fabs(initial), DBL_MIN);
    maximum_relative_drift[index] = fmax(
        maximum_relative_drift[index], fabs(current - initial) / scale);
}

__device__ __forceinline__ std::uint64_t failure_key(
    std::size_t particle, unsigned int step, unsigned int stage,
    std::size_t opcode) {
    return (static_cast<std::uint64_t>(particle) << 32) |
        (static_cast<std::uint64_t>(step) << 22) |
        (static_cast<std::uint64_t>(stage) << 20) |
        (static_cast<std::uint64_t>(opcode) & OPCODE_MASK);
}

__device__ __forceinline__ std::uint64_t coupled_direct_failure_key(
    std::uint64_t step, unsigned int stage, std::size_t particle) {
    return (step << COUPLED_DIRECT_STEP_SHIFT) |
        (static_cast<std::uint64_t>(stage) << COUPLED_DIRECT_STAGE_SHIFT) |
        (static_cast<std::uint64_t>(particle) << COUPLED_DIRECT_INDEX_BITS) |
        static_cast<std::uint64_t>(particle);
}


__device__ __forceinline__ bool static_failure_pending(
    StaticFailureSinkV1 target) {
    return (target.candidates != nullptr &&
            target.candidates[0].any_failure != 0U) ||
        (target.legacy_packed != nullptr &&
         *target.legacy_packed != NO_FAILURE);
}

__device__ __forceinline__ void record_failure(
    StaticFailureSinkV1 target, std::size_t particle, unsigned int step,
    unsigned int stage, std::size_t opcode,
    std::uint32_t kind = STATIC_FAILURE_PHYSICS) {
    if (target.candidates != nullptr) {
        TembeamStaticFailureCandidateV1& current = target.candidates[particle];
        if (tembeam_static_candidate_less(
                target.step_base + static_cast<std::uint64_t>(step), kind, stage,
                static_cast<std::uint64_t>(opcode), current)) {
            current.present = 1U;
            current.kind = kind;
            current.stage = stage;
            current.step_index = target.step_base + static_cast<std::uint64_t>(step);
            current.opcode_index = static_cast<std::uint64_t>(opcode);
        }
        atomicExch(&target.candidates[0].any_failure, 1U);
    }
    if (target.legacy_packed != nullptr) {
        atomicMin(target.legacy_packed, static_cast<unsigned long long>(
                    failure_key(particle, step, stage, opcode)));
    }
}


template <bool RECORD_EVENTS, bool RECORD_APERTURES>
__device__ __forceinline__ void record_pusher_failure(
    StaticFailureSinkV1 target, ResidentEventCountersV1* event_counters,
    ResidentApertureCountersV2* aperture_counters,
    std::size_t particle, unsigned int step, unsigned int stage,
    std::size_t opcode) {
    record_failure(target, particle, step, stage, opcode);
    (void)event_counters;
    (void)aperture_counters;
}

__device__ __forceinline__ void record_resident_event_failure(
    StaticFailureSinkV1 target, ResidentEventCountersV1* event_counters,
    std::size_t particle, unsigned int step) {
    record_failure(
        target, particle, step, 3, OPCODE_MASK, STATIC_FAILURE_EVENT);
    (void)event_counters;
}

__device__ __forceinline__ void record_resident_aperture_failure(
    StaticFailureSinkV1 target, ResidentApertureCountersV2* counters,
    std::size_t particle, unsigned int step) {
    record_failure(
        target, particle, step, 3, OPCODE_MASK, STATIC_FAILURE_EVENT);
    (void)counters;
}

__device__ __forceinline__ double resident_plane_dot(
    const double axis[3], double x, double y, double z,
    const double origin[3]) {
    const double dx = x - origin[0];
    const double dy = y - origin[1];
    const double dz = z - origin[2];
    return fma(axis[2], dz, fma(axis[1], dy, axis[0] * dx));
}

__device__ __forceinline__ double resident_plane_alpha(
    double start_distance, double end_distance) {
    if (end_distance == 0.0) return 1.0;
    const double a = fabs(start_distance);
    const double b = fabs(end_distance);
    if (a >= b) return 1.0 / (1.0 + b / a);
    const double ratio = a / b;
    return ratio / (1.0 + ratio);
}

__device__ __forceinline__ double resident_plane_lerp(
    double start, double end, double alpha) {
    return fma(alpha, end, (1.0 - alpha) * start);
}

template <typename State>
__device__ __forceinline__ bool record_resident_plane_events_v1(
    std::size_t particle, unsigned int local_step, std::uint64_t step_base,
    State x0_state, State y0_state, State z0_state,
    State px0_state, State py0_state, State pz0_state,
    State x1_state, State y1_state, State z1_state,
    State px1_state, State py1_state, State pz1_state,
    const TembeamCudaResidentPlaneV1* planes, std::size_t plane_count,
    TembeamCudaResidentPlaneEventV1* events, std::size_t event_capacity,
    ResidentEventCountersV1* counters, StaticFailureSinkV1 failure) {
    const double x0 = static_cast<double>(x0_state);
    const double y0 = static_cast<double>(y0_state);
    const double z0 = static_cast<double>(z0_state);
    const double x1 = static_cast<double>(x1_state);
    const double y1 = static_cast<double>(y1_state);
    const double z1 = static_cast<double>(z1_state);
    bool event_failed = false;

    for (std::size_t plane_index = 0; plane_index < plane_count;
         ++plane_index) {
        const TembeamCudaResidentPlaneV1 plane = planes[plane_index];
        const double d0 = resident_plane_dot(
            plane.normal, x0, y0, z0, plane.origin);
        const double d1 = resident_plane_dot(
            plane.normal, x1, y1, z1, plane.origin);
        if (!(isfinite(d0) && isfinite(d1))) {
            record_resident_event_failure(
                failure, counters, particle, local_step);
            event_failed = true;
            continue;
        }
        // Starting on a plane is suppressed to prevent duplicate endpoint
        // hits. Arrival exactly on it counts; otherwise require a strict
        // endpoint sign bracket for the accepted-step chord.
        if (d0 == 0.0 ||
            !(d1 == 0.0 || (d0 < 0.0 && d1 > 0.0) ||
              (d0 > 0.0 && d1 < 0.0))) {
            continue;
        }
        const double alpha = resident_plane_alpha(d0, d1);
        if (!(isfinite(alpha) && alpha > 0.0 && alpha <= 1.0)) {
            record_resident_event_failure(
                failure, counters, particle, local_step);
            event_failed = true;
            continue;
        }

        const double local_u0 = resident_plane_dot(
            plane.tangent_u, x0, y0, z0, plane.origin);
        const double local_u1 = resident_plane_dot(
            plane.tangent_u, x1, y1, z1, plane.origin);
        const double local_v0 = resident_plane_dot(
            plane.tangent_v, x0, y0, z0, plane.origin);
        const double local_v1 = resident_plane_dot(
            plane.tangent_v, x1, y1, z1, plane.origin);
        const double local_u = resident_plane_lerp(local_u0, local_u1, alpha);
        const double local_v = resident_plane_lerp(local_v0, local_v1, alpha);
        const double local_n = resident_plane_lerp(d0, d1, alpha);
        if (!(isfinite(local_u) && isfinite(local_v) && isfinite(local_n))) {
            record_resident_event_failure(
                failure, counters, particle, local_step);
            event_failed = true;
            continue;
        }
        if (fabs(local_u) > plane.half_extent[0] ||
            fabs(local_v) > plane.half_extent[1]) {
            continue;
        }

        TembeamCudaResidentPlaneEventV1 event{};
        event.particle_index = static_cast<std::uint64_t>(particle);
        event.plane_index = static_cast<std::uint64_t>(plane_index);
        event.step_index = step_base + static_cast<std::uint64_t>(local_step);
        event.direction = d0 < 0.0 ? 1 : -1;
        event.fraction = alpha;
        event.position[0] = resident_plane_lerp(x0, x1, alpha);
        event.position[1] = resident_plane_lerp(y0, y1, alpha);
        event.position[2] = resident_plane_lerp(z0, z1, alpha);
        event.momentum[0] = resident_plane_lerp(
            static_cast<double>(px0_state),
            static_cast<double>(px1_state), alpha);
        event.momentum[1] = resident_plane_lerp(
            static_cast<double>(py0_state),
            static_cast<double>(py1_state), alpha);
        event.momentum[2] = resident_plane_lerp(
            static_cast<double>(pz0_state),
            static_cast<double>(pz1_state), alpha);
        event.local_position[0] = local_u;
        event.local_position[1] = local_v;
        event.local_position[2] = local_n;
        if (!(isfinite(event.position[0]) && isfinite(event.position[1]) &&
              isfinite(event.position[2]) && isfinite(event.momentum[0]) &&
              isfinite(event.momentum[1]) && isfinite(event.momentum[2]))) {
            record_resident_event_failure(
                failure, counters, particle, local_step);
            event_failed = true;
            continue;
        }

        const unsigned long long slot = atomicAdd(&counters->attempted, 1ULL);
        if (slot >= static_cast<unsigned long long>(event_capacity)) {
            atomicAdd(&counters->overflow, 1ULL);
            record_failure(
                failure, particle, local_step, 3, OPCODE_MASK,
                STATIC_FAILURE_OVERFLOW);
            event_failed = true;
            continue;
        }
        events[slot] = event;
    }
    return !event_failed;
}

struct ResidentApertureCandidateV2 {
    bool crossed;
    bool blocked;
    bool finite;
    double alpha;
    double position[3];
    double momentum[3];
    double local_position[3];
    std::int32_t direction;
};

struct ResidentDomainCandidateV2 {
    bool exited;
    bool finite;
    double alpha;
    double position[3];
    double momentum[3];
    double local_position[3];
};

__device__ __forceinline__ bool resident_aperture_opening_contains_v2(
    const TembeamCudaResidentApertureV2& aperture, double u, double v) {
    if (aperture.shape == 0U)
        return hypot(u, v) <= aperture.opening[0];
    if (aperture.shape == 1U)
        return fabs(u) <= aperture.opening[0] &&
            fabs(v) <= aperture.opening[1];
    const double radius = hypot(u, v);
    return radius >= aperture.opening[0] &&
        radius <= aperture.opening[1];
}

template <typename State>
__device__ __forceinline__ ResidentApertureCandidateV2
resident_aperture_candidate_v2(
    State x0_state, State y0_state, State z0_state,
    State px0_state, State py0_state, State pz0_state,
    State x1_state, State y1_state, State z1_state,
    State px1_state, State py1_state, State pz1_state,
    const TembeamCudaResidentApertureV2& aperture) {
    ResidentApertureCandidateV2 candidate{};
    candidate.finite = true;
    const double x0 = static_cast<double>(x0_state);
    const double y0 = static_cast<double>(y0_state);
    const double z0 = static_cast<double>(z0_state);
    const double x1 = static_cast<double>(x1_state);
    const double y1 = static_cast<double>(y1_state);
    const double z1 = static_cast<double>(z1_state);
    const double d0 = resident_plane_dot(
        aperture.normal, x0, y0, z0, aperture.origin);
    const double d1 = resident_plane_dot(
        aperture.normal, x1, y1, z1, aperture.origin);
    if (!(isfinite(d0) && isfinite(d1))) {
        candidate.finite = false;
        return candidate;
    }
    // Initial ownership is handled by the configuration kernel. Later steps
    // suppress start-on contacts and accept exact arrival or a strict sign
    // bracket only.
    if (d0 == 0.0 ||
        !(d1 == 0.0 || (d0 < 0.0 && d1 > 0.0) ||
          (d0 > 0.0 && d1 < 0.0))) {
        return candidate;
    }
    candidate.alpha = resident_plane_alpha(d0, d1);
    if (!(isfinite(candidate.alpha) && candidate.alpha > 0.0 &&
          candidate.alpha <= 1.0)) {
        candidate.finite = false;
        return candidate;
    }
    candidate.position[0] = resident_plane_lerp(x0, x1, candidate.alpha);
    candidate.position[1] = resident_plane_lerp(y0, y1, candidate.alpha);
    candidate.position[2] = resident_plane_lerp(z0, z1, candidate.alpha);
    candidate.momentum[0] = resident_plane_lerp(
        static_cast<double>(px0_state), static_cast<double>(px1_state),
        candidate.alpha);
    candidate.momentum[1] = resident_plane_lerp(
        static_cast<double>(py0_state), static_cast<double>(py1_state),
        candidate.alpha);
    candidate.momentum[2] = resident_plane_lerp(
        static_cast<double>(pz0_state), static_cast<double>(pz1_state),
        candidate.alpha);
    candidate.local_position[0] = resident_plane_dot(
        aperture.tangent_u, candidate.position[0], candidate.position[1],
        candidate.position[2], aperture.origin);
    candidate.local_position[1] = resident_plane_dot(
        aperture.tangent_v, candidate.position[0], candidate.position[1],
        candidate.position[2], aperture.origin);
    candidate.local_position[2] = resident_plane_dot(
        aperture.normal, candidate.position[0], candidate.position[1],
        candidate.position[2], aperture.origin);
    const double momentum_normal =
        aperture.normal[0] * candidate.momentum[0] +
        aperture.normal[1] * candidate.momentum[1] +
        aperture.normal[2] * candidate.momentum[2];
    candidate.finite =
        isfinite(candidate.position[0]) && isfinite(candidate.position[1]) &&
        isfinite(candidate.position[2]) && isfinite(candidate.momentum[0]) &&
        isfinite(candidate.momentum[1]) && isfinite(candidate.momentum[2]) &&
        isfinite(candidate.local_position[0]) &&
        isfinite(candidate.local_position[1]) &&
        isfinite(candidate.local_position[2]) && isfinite(momentum_normal);
    if (!candidate.finite) return candidate;
    candidate.direction = momentum_normal > 0.0 ? 1 :
        (momentum_normal < 0.0 ? -1 : 0);
    candidate.blocked = !resident_aperture_opening_contains_v2(
        aperture, candidate.local_position[0], candidate.local_position[1]);
    candidate.crossed = true;
    return candidate;
}

__device__ __forceinline__ bool resident_domain_contains_closed_v2(
    const TembeamCudaResidentTrackingDomainV2& domain,
    double x, double y, double z) {
    const double position[3] = {x, y, z};
    if (domain.kind == 0U) {
        return position[0] >= domain.minimum[0] &&
            position[0] <= domain.maximum[0] &&
            position[1] >= domain.minimum[1] &&
            position[1] <= domain.maximum[1] &&
            position[2] >= domain.minimum[2] &&
            position[2] <= domain.maximum[2];
    }
    const unsigned int axis = domain.axis;
    const unsigned int transverse0 = axis == 0U ? 1U : 0U;
    const unsigned int transverse1 = axis == 2U ? 1U : 2U;
    const double q0 = position[transverse0] - domain.center_transverse[0];
    const double q1 = position[transverse1] - domain.center_transverse[1];
    return position[axis] >= domain.axial_min &&
        position[axis] <= domain.axial_max &&
        hypot(q0, q1) <= domain.radius;
}

template <typename State>
__device__ __forceinline__ ResidentDomainCandidateV2
resident_domain_candidate_v2(
    State x0_state, State y0_state, State z0_state,
    State px0_state, State py0_state, State pz0_state,
    State x1_state, State y1_state, State z1_state,
    State px1_state, State py1_state, State pz1_state,
    const TembeamCudaResidentTrackingDomainV2& domain) {
    ResidentDomainCandidateV2 candidate{};
    candidate.finite = true;
    const double p0[3] = {static_cast<double>(x0_state),
        static_cast<double>(y0_state), static_cast<double>(z0_state)};
    const double p1[3] = {static_cast<double>(x1_state),
        static_cast<double>(y1_state), static_cast<double>(z1_state)};
    for (unsigned int axis = 0; axis < 3; ++axis) {
        if (!(isfinite(p0[axis]) && isfinite(p1[axis]))) {
            candidate.finite = false;
            return candidate;
        }
    }
    if (!resident_domain_contains_closed_v2(domain, p0[0], p0[1], p0[2])) {
        candidate.finite = false;
        return candidate;
    }
    if (resident_domain_contains_closed_v2(domain, p1[0], p1[1], p1[2]))
        return candidate;

    double alpha = 2.0;
    if (domain.kind == 0U) {
        for (unsigned int axis = 0; axis < 3; ++axis) {
            const double delta = p1[axis] - p0[axis];
            double face_alpha = 2.0;
            if (p1[axis] < domain.minimum[axis])
                face_alpha = (domain.minimum[axis] - p0[axis]) / delta;
            else if (p1[axis] > domain.maximum[axis])
                face_alpha = (domain.maximum[axis] - p0[axis]) / delta;
            if (face_alpha < alpha) alpha = face_alpha;
        }
        for (unsigned int axis = 0; axis < 3; ++axis)
            candidate.local_position[axis] = resident_plane_lerp(
                p0[axis], p1[axis], alpha);
    } else {
        const unsigned int axis = domain.axis;
        const unsigned int transverse0 = axis == 0U ? 1U : 0U;
        const unsigned int transverse1 = axis == 2U ? 1U : 2U;
        if (p1[axis] < domain.axial_min) {
            alpha = (domain.axial_min - p0[axis]) /
                (p1[axis] - p0[axis]);
        } else if (p1[axis] > domain.axial_max) {
            alpha = (domain.axial_max - p0[axis]) /
                (p1[axis] - p0[axis]);
        }
        const double q00 = p0[transverse0] - domain.center_transverse[0];
        const double q01 = p0[transverse1] - domain.center_transverse[1];
        const double dq0 = p1[transverse0] - p0[transverse0];
        const double dq1 = p1[transverse1] - p0[transverse1];
        const double q10 = q00 + dq0;
        const double q11 = q01 + dq1;
        if (hypot(q10, q11) > domain.radius) {
            // Normalize before forming squares and the discriminant. This
            // keeps every quadratic term bounded even when a finite chord
            // spans an extreme dynamic range.
            const double scale = fmax(
                fmax(fabs(q00), fabs(q01)),
                fmax(fmax(fabs(dq0), fabs(dq1)), domain.radius));
            const double nq00 = q00 / scale;
            const double nq01 = q01 / scale;
            const double ndq0 = dq0 / scale;
            const double ndq1 = dq1 / scale;
            const double nradius = domain.radius / scale;
            const double nradius_squared = nradius * nradius;
            if (nradius_squared == 0.0) {
                candidate.finite = false;
                return candidate;
            }
            const double quadratic = fma(ndq0, ndq0, ndq1 * ndq1);
            const double linear = 2.0 * fma(nq00, ndq0, nq01 * ndq1);
            const double constant =
                fma(nq00, nq00, nq01 * nq01) - nradius_squared;
            const double discriminant =
                fma(linear, linear, -4.0 * quadratic * constant);
            if (!(quadratic > 0.0 && isfinite(quadratic) &&
                  discriminant >= 0.0 && isfinite(discriminant))) {
                candidate.finite = false;
                return candidate;
            }
            const double root = sqrt(discriminant);
            double radial_alpha;
            if (linear >= 0.0) {
                const double denominator = linear + root;
                radial_alpha = denominator == 0.0 ? 0.0 :
                    (-2.0 * constant) / denominator;
            } else {
                radial_alpha = (-linear + root) / (2.0 * quadratic);
            }
            if (!(isfinite(radial_alpha) && radial_alpha >= 0.0 &&
                  radial_alpha <= 1.0) ||
                (radial_alpha == 0.0 && linear < 0.0)) {
                candidate.finite = false;
                return candidate;
            }
            const double localized0 = fma(radial_alpha, dq0, q00);
            const double localized1 = fma(radial_alpha, dq1, q01);
            const double localized_radius = hypot(localized0, localized1);
            const double residual_tolerance = 64.0 * DBL_EPSILON *
                fmax(fabs(localized_radius), domain.radius);
            if (!(isfinite(localized_radius) &&
                  fabs(localized_radius - domain.radius) <=
                      residual_tolerance)) {
                candidate.finite = false;
                return candidate;
            }
            if (radial_alpha < alpha) alpha = radial_alpha;
        }
        if (alpha == 0.0) alpha = 0.0;
        candidate.local_position[0] = resident_plane_lerp(
            p0[transverse0] - domain.center_transverse[0],
            p1[transverse0] - domain.center_transverse[0], alpha);
        candidate.local_position[1] = resident_plane_lerp(
            p0[transverse1] - domain.center_transverse[1],
            p1[transverse1] - domain.center_transverse[1], alpha);
        candidate.local_position[2] = resident_plane_lerp(
            p0[axis], p1[axis], alpha);
    }
    if (!(isfinite(alpha) && alpha >= 0.0 && alpha <= 1.0)) {
        candidate.finite = false;
        return candidate;
    }
    candidate.alpha = alpha;
    const double momentum0[3] = {static_cast<double>(px0_state),
        static_cast<double>(py0_state), static_cast<double>(pz0_state)};
    const double momentum1[3] = {static_cast<double>(px1_state),
        static_cast<double>(py1_state), static_cast<double>(pz1_state)};
    for (unsigned int axis = 0; axis < 3; ++axis) {
        candidate.position[axis] = resident_plane_lerp(
            p0[axis], p1[axis], alpha);
        candidate.momentum[axis] = resident_plane_lerp(
            momentum0[axis], momentum1[axis], alpha);
        if (!(isfinite(candidate.position[axis]) &&
              isfinite(candidate.momentum[axis]) &&
              isfinite(candidate.local_position[axis]))) {
            candidate.finite = false;
            return candidate;
        }
    }
    candidate.exited = true;
    return candidate;
}

__device__ __forceinline__ bool append_resident_geometry_event_v2(
    const TembeamCudaResidentGeometryEventV2& event,
    unsigned int local_step, std::size_t particle,
    TembeamCudaResidentGeometryEventV2* events,
    std::size_t event_capacity, ResidentApertureCountersV2* counters,
    StaticFailureSinkV1 failure) {
    const unsigned long long slot = atomicAdd(&counters->attempted, 1ULL);
    if (slot < static_cast<unsigned long long>(event_capacity)) {
        events[slot] = event;
        return true;
    }
    atomicAdd(&counters->overflow, 1ULL);
    record_failure(
        failure, particle, local_step, 3, OPCODE_MASK,
        STATIC_FAILURE_OVERFLOW);
    return false;
}

template <typename State>
__device__ __forceinline__ bool record_resident_geometry_events_v2(
    std::size_t particle, unsigned int local_step, std::uint64_t step_base,
    State x0, State y0, State z0, State px0, State py0, State pz0,
    State x1, State y1, State z1, State px1, State py1, State pz1,
    double work0, double work1,
    const TembeamCudaResidentPlaneV1* planes, std::size_t plane_count,
    const TembeamCudaResidentApertureV2* apertures,
    std::size_t aperture_count,
    const TembeamCudaResidentTrackingDomainV2* domains,
    std::size_t domain_count,
    TembeamCudaResidentGeometryEventV2* events,
    std::size_t event_capacity,
    TembeamCudaResidentGeometryParticleStatusV2* statuses,
    ResidentApertureCountersV2* counters, StaticFailureSinkV1 failure,
    State* committed_x, State* committed_y, State* committed_z,
    State* committed_px, State* committed_py, State* committed_pz,
    double* committed_work, bool* terminally_removed) {
    double terminal_alpha = 2.0;
    std::uint32_t terminal_kind = UINT_MAX;
    std::size_t terminal_aperture = SIZE_MAX;
    std::size_t terminal_domain = SIZE_MAX;
    bool event_failed = false;
    // Apertures are inspected before domains so an exact-time blocked
    // aperture has the documented lifecycle priority over domain_exit.
    for (std::size_t aperture_index = 0; aperture_index < aperture_count;
         ++aperture_index) {
        const ResidentApertureCandidateV2 candidate =
            resident_aperture_candidate_v2(
                x0, y0, z0, px0, py0, pz0, x1, y1, z1, px1, py1, pz1,
                apertures[aperture_index]);
        if (!candidate.finite) {
            record_resident_aperture_failure(
                failure, counters, particle, local_step);
            event_failed = true;
            continue;
        }
        if (candidate.crossed && candidate.blocked &&
            candidate.alpha < terminal_alpha) {
            terminal_alpha = candidate.alpha;
            terminal_kind = 1U;
            terminal_aperture = aperture_index;
        }
    }
    for (std::size_t domain_index = 0; domain_index < domain_count;
         ++domain_index) {
        const ResidentDomainCandidateV2 candidate =
            resident_domain_candidate_v2(
                x0, y0, z0, px0, py0, pz0, x1, y1, z1,
                px1, py1, pz1, domains[domain_index]);
        if (!candidate.finite) {
            record_resident_aperture_failure(
                failure, counters, particle, local_step);
            event_failed = true;
            continue;
        }
        if (candidate.exited && candidate.alpha < terminal_alpha) {
            terminal_alpha = candidate.alpha;
            terminal_kind = 2U;
            terminal_domain = domain_index;
        }
    }
    if (event_failed) return false;

    for (std::size_t plane_index = 0; plane_index < plane_count;
         ++plane_index) {
        TembeamCudaResidentApertureV2 plane_as_aperture{};
        for (unsigned int axis = 0; axis < 3; ++axis) {
            plane_as_aperture.origin[axis] = planes[plane_index].origin[axis];
            plane_as_aperture.tangent_u[axis] =
                planes[plane_index].tangent_u[axis];
            plane_as_aperture.tangent_v[axis] =
                planes[plane_index].tangent_v[axis];
            plane_as_aperture.normal[axis] = planes[plane_index].normal[axis];
        }
        plane_as_aperture.shape = 1U;
        plane_as_aperture.opening[0] = planes[plane_index].half_extent[0];
        plane_as_aperture.opening[1] = planes[plane_index].half_extent[1];
        const ResidentApertureCandidateV2 candidate =
            resident_aperture_candidate_v2(
                x0, y0, z0, px0, py0, pz0, x1, y1, z1,
                px1, py1, pz1, plane_as_aperture);
        if (!candidate.finite) {
            record_resident_aperture_failure(
                failure, counters, particle, local_step);
            event_failed = true;
            continue;
        }
        if (!candidate.crossed || candidate.blocked ||
            candidate.alpha > terminal_alpha) continue;
        TembeamCudaResidentGeometryEventV2 event{};
        event.particle_index = static_cast<std::uint64_t>(particle);
        event.descriptor_index = static_cast<std::uint64_t>(plane_index);
        event.step_index = step_base + static_cast<std::uint64_t>(local_step);
        event.kind = 0U;
        event.localization = 1U;
        event.direction = candidate.direction;
        event.outcome = 0U;
        event.fraction = candidate.alpha;
        for (unsigned int axis = 0; axis < 3; ++axis) {
            event.position[axis] = candidate.position[axis];
            event.momentum[axis] = candidate.momentum[axis];
            event.local_position[axis] = candidate.local_position[axis];
        }
        if (!append_resident_geometry_event_v2(
                event, local_step, particle, events, event_capacity,
                counters, failure)) event_failed = true;
    }
    for (std::size_t aperture_index = 0; aperture_index < aperture_count;
         ++aperture_index) {
        const TembeamCudaResidentApertureV2 aperture =
            apertures[aperture_index];
        const ResidentApertureCandidateV2 candidate =
            resident_aperture_candidate_v2(
                x0, y0, z0, px0, py0, pz0, x1, y1, z1, px1, py1, pz1,
                aperture);
        if (!candidate.crossed || candidate.alpha > terminal_alpha) continue;
        TembeamCudaResidentGeometryEventV2 event{};
        event.particle_index = static_cast<std::uint64_t>(particle);
        event.descriptor_index = static_cast<std::uint64_t>(aperture_index);
        event.step_index = step_base + static_cast<std::uint64_t>(local_step);
        event.kind = 1U;
        event.localization = 1U;
        event.direction = candidate.direction;
        event.outcome = candidate.blocked ? 1U : 0U;
        event.policy = aperture.policy;
        event.fraction = candidate.alpha;
        for (unsigned int axis = 0; axis < 3; ++axis) {
            event.position[axis] = candidate.position[axis];
            event.momentum[axis] = candidate.momentum[axis];
            event.local_position[axis] = candidate.local_position[axis];
        }
        if (!append_resident_geometry_event_v2(
                event, local_step, particle, events, event_capacity,
                counters, failure)) event_failed = true;
    }
    for (std::size_t domain_index = 0; domain_index < domain_count;
         ++domain_index) {
        const TembeamCudaResidentTrackingDomainV2 domain =
            domains[domain_index];
        const ResidentDomainCandidateV2 candidate =
            resident_domain_candidate_v2(
                x0, y0, z0, px0, py0, pz0, x1, y1, z1,
                px1, py1, pz1, domain);
        if (!candidate.exited || candidate.alpha > terminal_alpha) continue;
        TembeamCudaResidentGeometryEventV2 event{};
        event.particle_index = static_cast<std::uint64_t>(particle);
        event.descriptor_index = static_cast<std::uint64_t>(domain_index);
        event.step_index = step_base + static_cast<std::uint64_t>(local_step);
        event.kind = 2U;
        event.localization = 1U;
        event.outcome = 2U;
        event.policy = domain.policy;
        event.fraction = candidate.alpha;
        for (unsigned int axis = 0; axis < 3; ++axis) {
            event.position[axis] = candidate.position[axis];
            event.momentum[axis] = candidate.momentum[axis];
            event.local_position[axis] = candidate.local_position[axis];
        }
        if (!append_resident_geometry_event_v2(
                event, local_step, particle, events, event_capacity,
                counters, failure)) event_failed = true;
    }
    if (event_failed) return false;
    if (terminal_kind == UINT_MAX) {
        *terminally_removed = false;
        return true;
    }
    double terminal_position[3]{};
    double terminal_momentum[3]{};
    if (terminal_kind == 1U) {
        const ResidentApertureCandidateV2 terminal =
            resident_aperture_candidate_v2(
                x0, y0, z0, px0, py0, pz0, x1, y1, z1,
                px1, py1, pz1, apertures[terminal_aperture]);
        for (unsigned int axis = 0; axis < 3; ++axis) {
            terminal_position[axis] = terminal.position[axis];
            terminal_momentum[axis] = terminal.momentum[axis];
        }
    } else {
        const ResidentDomainCandidateV2 terminal =
            resident_domain_candidate_v2(
                x0, y0, z0, px0, py0, pz0, x1, y1, z1,
                px1, py1, pz1, domains[terminal_domain]);
        for (unsigned int axis = 0; axis < 3; ++axis) {
            terminal_position[axis] = terminal.position[axis];
            terminal_momentum[axis] = terminal.momentum[axis];
        }
    }
    *committed_x = static_cast<State>(terminal_position[0]);
    *committed_y = static_cast<State>(terminal_position[1]);
    *committed_z = static_cast<State>(terminal_position[2]);
    *committed_px = static_cast<State>(terminal_momentum[0]);
    *committed_py = static_cast<State>(terminal_momentum[1]);
    *committed_pz = static_cast<State>(terminal_momentum[2]);
    *committed_work = resident_plane_lerp(work0, work1, terminal_alpha);
    TembeamCudaResidentGeometryParticleStatusV2 status{};
    status.status = terminal_kind == 1U ? 1U : 2U;
    status.terminal_kind = terminal_kind;
    status.descriptor_index = static_cast<std::uint64_t>(
        terminal_kind == 1U ? terminal_aperture : terminal_domain);
    status.step_index = step_base + static_cast<std::uint64_t>(local_step);
    status.fraction = terminal_alpha;
    statuses[particle] = status;
    atomicAdd(&counters->active_count, ULLONG_MAX);
    if (terminal_kind == 1U)
        atomicAdd(&counters->absorbed_count, 1ULL);
    else
        atomicAdd(&counters->exited_count, 1ULL);
    atomicMax(&counters->last_terminal_step_plus_one,
              static_cast<unsigned long long>(status.step_index + 1));
    *terminally_removed = true;
    return true;
}

__device__ __forceinline__ bool valid_glaser(
    double x, double y, double z, const StaticGlaserF64& field) {
    return hypot(x - field.center_x, y - field.center_y) <=
               field.validity_radius &&
        z >= field.validity_z_min && z <= field.validity_z_max;
}

__device__ __forceinline__ bool valid_glaser_f32(
    double x, double y, double z, const StaticGlaserF32& field) {
    return hypot(x - field.validity_center_x,
                 y - field.validity_center_y) <= field.validity_radius &&
        z >= field.validity_z_min && z <= field.validity_z_max;
}

__device__ __forceinline__ bool valid_gap(
    double x, double y, double z, const StaticGapF64& field) {
    const double position[3] = {x, y, z};
    const unsigned int first = (field.axis + 1U) % 3U;
    const unsigned int second = (field.axis + 2U) % 3U;
    return hypot(position[first] - field.center[first],
                 position[second] - field.center[second]) <=
        field.validity_radius;
}

__device__ __forceinline__ bool valid_gap_f32(
    double x, double y, double z, const StaticGapF32& field) {
    const double position[3] = {x, y, z};
    const unsigned int first = (field.axis + 1U) % 3U;
    const unsigned int second = (field.axis + 2U) % 3U;
    return hypot(position[first] - field.validity_center[first],
                 position[second] - field.validity_center[second]) <=
        field.validity_radius;
}

__device__ __forceinline__ bool valid_multipole(
    double x, double y, double z, const StaticMultipoleF64& field) {
    const double dx = x - field.center[0];
    const double dy = y - field.center[1];
    const double local_x = field.orientation_cos * dx + field.orientation_sin * dy;
    const double local_y = -field.orientation_sin * dx + field.orientation_cos * dy;
    const double local_z = z - field.center[2];
    return hypot(local_x, local_y) <= field.validity_radius &&
        local_z >= field.validity_z_min && local_z <= field.validity_z_max;
}

__device__ __forceinline__ bool valid_multipole_f32(
    double x, double y, double z, const StaticMultipoleF32& field) {
    const double dx = x - field.validity_center[0];
    const double dy = y - field.validity_center[1];
    const double local_x = field.validity_orientation_cos * dx +
        field.validity_orientation_sin * dy;
    const double local_y = -field.validity_orientation_sin * dx +
        field.validity_orientation_cos * dy;
    const double local_z = z - field.validity_center[2];
    return hypot(local_x, local_y) <= field.validity_radius &&
        local_z >= field.validity_z_min && local_z <= field.validity_z_max;
}

__device__ __forceinline__ void sample_glaser(
    double x, double y, double z, const StaticGlaserF64& field,
    double* bx, double* by, double* bz) {
    const double lx = x - field.center_x;
    const double ly = y - field.center_y;
    const double u = (z - field.center_z) / field.characteristic_length;
    const double d = 1.0 + u * u;
    const double d3 = d * d * d;
    const double l2 = field.characteristic_length * field.characteristic_length;
    const double axial = field.peak_magnetic / d;
    const double first = -2.0 * field.peak_magnetic * u /
        (field.characteristic_length * d * d);
    const double second = field.peak_magnetic * (-2.0 + 6.0 * u * u) /
        (l2 * d3);
    const double third = 24.0 * field.peak_magnetic * u * (1.0 - u * u) /
        (l2 * field.characteristic_length * d3 * d);
    const double r2 = lx * lx + ly * ly;
    const double radial = -0.5 * first + 0.0625 * r2 * third;
    *bx = lx * radial;
    *by = ly * radial;
    *bz = axial - 0.25 * r2 * second;
}

__device__ __forceinline__ void sample_glaser_f32(
    float x, float y, float z, const StaticGlaserF32& field,
    float* bx, float* by, float* bz) {
    const float lx = x - field.center_x;
    const float ly = y - field.center_y;
    const float u = (z - field.center_z) / field.characteristic_length;
    const float d = 1.0f + u * u;
    const float d3 = d * d * d;
    const float l2 = field.characteristic_length * field.characteristic_length;
    const float axial = field.peak_magnetic / d;
    const float first = -2.0f * field.peak_magnetic * u /
        (field.characteristic_length * d * d);
    const float second = field.peak_magnetic * (-2.0f + 6.0f * u * u) /
        (l2 * d3);
    const float third = 24.0f * field.peak_magnetic * u * (1.0f - u * u) /
        (l2 * field.characteristic_length * d3 * d);
    const float r2 = lx * lx + ly * ly;
    const float radial = -0.5f * first + 0.0625f * r2 * third;
    *bx = lx * radial;
    *by = ly * radial;
    *bz = axial - 0.25f * r2 * second;
}

__device__ __forceinline__ void complex_pow_f64(
    double x, double y, std::uint32_t exponent, double* real, double* imaginary) {
    double rr = 1.0;
    double ri = 0.0;
    while (exponent > 0) {
        if ((exponent & 1U) != 0) {
            const double next_real = rr * x - ri * y;
            ri = rr * y + ri * x;
            rr = next_real;
        }
        exponent >>= 1U;
        if (exponent > 0) {
            const double next_x = x * x - y * y;
            y = 2.0 * x * y;
            x = next_x;
        }
    }
    *real = rr;
    *imaginary = ri;
}

__device__ __forceinline__ void complex_pow_f32(
    float x, float y, std::uint32_t exponent, float* real, float* imaginary) {
    float rr = 1.0f;
    float ri = 0.0f;
    while (exponent > 0) {
        if ((exponent & 1U) != 0) {
            const float next_real = rr * x - ri * y;
            ri = rr * y + ri * x;
            rr = next_real;
        }
        exponent >>= 1U;
        if (exponent > 0) {
            const float next_x = x * x - y * y;
            y = 2.0f * x * y;
            x = next_x;
        }
    }
    *real = rr;
    *imaginary = ri;
}

__device__ __forceinline__ void sample_multipole(
    double x, double y, const StaticMultipoleF64& field,
    double* bx, double* by) {
    const double dx = x - field.center[0];
    const double dy = y - field.center[1];
    const double lx = field.orientation_cos * dx + field.orientation_sin * dy;
    const double ly = -field.orientation_sin * dx + field.orientation_cos * dy;
    double real;
    double imaginary;
    complex_pow_f64(lx, ly, field.order - 1U, &real, &imaginary);
    const double local_bx = field.strength * imaginary;
    const double local_by = field.strength * real;
    *bx = field.orientation_cos * local_bx - field.orientation_sin * local_by;
    *by = field.orientation_sin * local_bx + field.orientation_cos * local_by;
}

__device__ __forceinline__ void sample_multipole_f32(
    float x, float y, const StaticMultipoleF32& field,
    float* bx, float* by) {
    const float dx = x - field.center[0];
    const float dy = y - field.center[1];
    const float lx = field.orientation_cos * dx + field.orientation_sin * dy;
    const float ly = -field.orientation_sin * dx + field.orientation_cos * dy;
    float real;
    float imaginary;
    complex_pow_f32(lx, ly, field.order - 1U, &real, &imaginary);
    const float local_bx = field.strength * imaginary;
    const float local_by = field.strength * real;
    *bx = field.orientation_cos * local_bx - field.orientation_sin * local_by;
    *by = field.orientation_sin * local_bx + field.orientation_cos * local_by;
}

__device__ __forceinline__ bool map_v3_contains(
    double x, double y, double z, const RectilinearMapV3& map) {
    return isfinite(x) && isfinite(y) && isfinite(z) &&
        x >= map.bounds[0] && x <= map.bounds[1] &&
        y >= map.bounds[2] && y <= map.bounds[3] &&
        z >= map.bounds[4] && z <= map.bounds[5];
}

template <typename Real>
__device__ __forceinline__ void map_v3_interval(
    const Real* axis, std::size_t count, Real coordinate,
    std::size_t* lower, Real* fraction) {
    if (coordinate >= axis[count - 1]) {
        *lower = count - 2;
        *fraction = static_cast<Real>(1);
        return;
    }
    std::size_t low = 0;
    std::size_t high = count - 1;
    while (high - low > 1) {
        const std::size_t middle = low + (high - low) / 2;
        if (axis[middle] <= coordinate)
            low = middle;
        else
            high = middle;
    }
    *lower = low;
    *fraction = (coordinate - axis[low]) / (axis[low + 1] - axis[low]);
}

template <typename Real>
__device__ __forceinline__ Real map_v3_interpolate(
    const Real* values, std::size_t ny, std::size_t nz,
    std::size_t ix, std::size_t iy, std::size_t iz,
    Real tx, Real ty, Real tz) {
    Real result = static_cast<Real>(0);
    for (unsigned int dx = 0; dx <= 1; ++dx) {
        const Real wx = dx == 0 ? static_cast<Real>(1) - tx : tx;
        for (unsigned int dy = 0; dy <= 1; ++dy) {
            const Real wy = dy == 0 ? static_cast<Real>(1) - ty : ty;
            for (unsigned int dz = 0; dz <= 1; ++dz) {
                const Real wz = dz == 0 ? static_cast<Real>(1) - tz : tz;
                const std::size_t node =
                    ((ix + dx) * ny + iy + dy) * nz + iz + dz;
                result += wx * wy * wz * values[node];
            }
        }
    }
    return result;
}

// Return 1 on success, 0 for an out-of-bounds=error validity failure, and -1
// when a finite binary64 position cannot be represented by a reduced map or a
// sampled component becomes non-finite.
template <typename MapReal>
__device__ __forceinline__ int sample_map_v3_f64(
    const RectilinearMapV3& map, const MapReal* axes,
    const MapReal* fields, double x, double y, double z,
    double* ex, double* ey, double* ez,
    double* bx, double* by, double* bz) {
    if (!(isfinite(x) && isfinite(y) && isfinite(z))) return -1;
    const bool inside = map_v3_contains(x, y, z, map);
    if (!inside && map.out_of_bounds_policy == 0U) return 0;
    if (!inside && map.out_of_bounds_policy == 1U) {
        *ex = *ey = *ez = *bx = *by = *bz = 0.0;
        return 1;
    }
    MapReal rx = static_cast<MapReal>(x);
    MapReal ry = static_cast<MapReal>(y);
    MapReal rz = static_cast<MapReal>(z);
    if (!(isfinite(static_cast<double>(rx)) &&
          isfinite(static_cast<double>(ry)) &&
          isfinite(static_cast<double>(rz)))) return -1;
    const std::size_t nx = static_cast<std::size_t>(map.nx);
    const std::size_t ny = static_cast<std::size_t>(map.ny);
    const std::size_t nz = static_cast<std::size_t>(map.nz);
    const MapReal* axis_x = axes + static_cast<std::size_t>(map.x_offset);
    const MapReal* axis_y = axes + static_cast<std::size_t>(map.y_offset);
    const MapReal* axis_z = axes + static_cast<std::size_t>(map.z_offset);
    rx = min(max(rx, axis_x[0]), axis_x[nx - 1]);
    ry = min(max(ry, axis_y[0]), axis_y[ny - 1]);
    rz = min(max(rz, axis_z[0]), axis_z[nz - 1]);
    std::size_t ix, iy, iz;
    MapReal tx, ty, tz;
    map_v3_interval(axis_x, nx, rx, &ix, &tx);
    map_v3_interval(axis_y, ny, ry, &iy, &ty);
    map_v3_interval(axis_z, nz, rz, &iz, &tz);
    const std::size_t nodes = nx * ny * nz;
    const MapReal* map_fields =
        fields + static_cast<std::size_t>(map.field_offset);
    const MapReal values[6] = {
        map_v3_interpolate(map_fields + 0 * nodes, ny, nz,
                           ix, iy, iz, tx, ty, tz),
        map_v3_interpolate(map_fields + 1 * nodes, ny, nz,
                           ix, iy, iz, tx, ty, tz),
        map_v3_interpolate(map_fields + 2 * nodes, ny, nz,
                           ix, iy, iz, tx, ty, tz),
        map_v3_interpolate(map_fields + 3 * nodes, ny, nz,
                           ix, iy, iz, tx, ty, tz),
        map_v3_interpolate(map_fields + 4 * nodes, ny, nz,
                           ix, iy, iz, tx, ty, tz),
        map_v3_interpolate(map_fields + 5 * nodes, ny, nz,
                           ix, iy, iz, tx, ty, tz)};
    for (unsigned int component = 0; component < 6; ++component)
        if (!isfinite(static_cast<double>(values[component]))) return -1;
    *ex = static_cast<double>(values[0]);
    *ey = static_cast<double>(values[1]);
    *ez = static_cast<double>(values[2]);
    *bx = static_cast<double>(values[3]);
    *by = static_cast<double>(values[4]);
    *bz = static_cast<double>(values[5]);
    return 1;
}

template <bool HIGUERA_CARY, bool QUANTIZE_FIELDS, bool RECORD_EVENTS,
          bool RECORD_APERTURES>
__device__ __forceinline__ void push_v2_f64_impl(
    std::size_t index, double* x, double* y, double* z,
    double* px, double* py, double* pz,
    std::size_t particle_count, const StaticOpcodeV2* opcodes,
    std::size_t opcode_count, const StaticUniformF64* uniforms,
    const StaticGlaserF64* glasers, const StaticGapF64* gaps,
    const StaticMultipoleF64* multipoles, double charge, double mass,
    double dt, unsigned int step_count, double* work,
    StaticFailureSinkV1 failure,
    const TembeamCudaResidentPlaneV1* event_planes,
    std::size_t event_plane_count, std::uint64_t event_step_base,
    TembeamCudaResidentPlaneEventV1* event_records,
    std::size_t event_capacity, ResidentEventCountersV1* event_counters,
    const TembeamCudaResidentPlaneV1* geometry_planes,
    std::size_t geometry_plane_count,
    const TembeamCudaResidentApertureV2* apertures,
    std::size_t aperture_count,
    const TembeamCudaResidentTrackingDomainV2* domains,
    std::size_t domain_count, std::uint64_t aperture_step_base,
    TembeamCudaResidentGeometryEventV2* aperture_events,
    std::size_t aperture_event_capacity,
    TembeamCudaResidentGeometryParticleStatusV2* aperture_statuses,
    ResidentApertureCountersV2* aperture_counters,
    double diagnostic_mass, const double* initial_kinetic_energy_j,
    double* maximum_relative_energy_drift) {
    if (RECORD_APERTURES && aperture_statuses[index].status != 0U) return;
    double lx = x[index], ly = y[index], lz = z[index];
    double lpx = px[index], lpy = py[index], lpz = pz[index];
    double local_work = work[index];

    for (unsigned int step = 0; step < step_count; ++step) {
        const double old_gamma = gamma_f64(lpx, lpy, lpz, mass);
        const double inv_old_mass = 1.0 / (old_gamma * mass);
        const double ovx = lpx * inv_old_mass;
        const double ovy = lpy * inv_old_mass;
        const double ovz = lpz * inv_old_mass;
        const double mx = lx + 0.5 * dt * ovx;
        const double my = ly + 0.5 * dt * ovy;
        const double mz = lz + 0.5 * dt * ovz;
        double ex = 0.0, ey = 0.0, ez = 0.0;
        double bx = 0.0, by = 0.0, bz = 0.0;

        for (std::size_t op_index = 0; op_index < opcode_count; ++op_index) {
            const StaticOpcodeV2 op = opcodes[op_index];
            double tex = 0.0, tey = 0.0, tez = 0.0;
            double tbx = 0.0, tby = 0.0, tbz = 0.0;
            if (op.kind == KIND_UNIFORM) {
                const StaticUniformF64 field = uniforms[op.typed_index];
                tex = field.electric[0]; tey = field.electric[1];
                tez = field.electric[2]; tbx = field.magnetic[0];
                tby = field.magnetic[1]; tbz = field.magnetic[2];
            } else if (op.kind == KIND_GLASER) {
                const StaticGlaserF64 field = glasers[op.typed_index];
                if (!valid_glaser(mx, my, mz, field)) {
                    record_pusher_failure<RECORD_EVENTS, RECORD_APERTURES>(
                        failure, event_counters, aperture_counters, index,
                        step, 0, op_index);
                    return;
                }
                sample_glaser(mx, my, mz, field, &tbx, &tby, &tbz);
            } else if (op.kind == KIND_GAP) {
                const StaticGapF64 field = gaps[op.typed_index];
                if (!valid_gap(mx, my, mz, field)) {
                    record_pusher_failure<RECORD_EVENTS, RECORD_APERTURES>(
                        failure, event_counters, aperture_counters, index,
                        step, 0, op_index);
                    return;
                }
                const double position[3] = {mx, my, mz};
                if (fabs(position[field.axis] - field.center[field.axis]) <=
                    0.5 * field.gap_length) {
                    const double electric = -field.gap_voltage / field.gap_length;
                    if (field.axis == 0) tex = electric;
                    else if (field.axis == 1) tey = electric;
                    else tez = electric;
                }
            } else {
                const StaticMultipoleF64 field = multipoles[op.typed_index];
                if (!valid_multipole(mx, my, mz, field)) {
                    record_pusher_failure<RECORD_EVENTS, RECORD_APERTURES>(
                        failure, event_counters, aperture_counters, index,
                        step, 0, op_index);
                    return;
                }
                sample_multipole(mx, my, field, &tbx, &tby);
            }
            if (QUANTIZE_FIELDS) {
                tex = static_cast<double>(static_cast<float>(tex));
                tey = static_cast<double>(static_cast<float>(tey));
                tez = static_cast<double>(static_cast<float>(tez));
                tbx = static_cast<double>(static_cast<float>(tbx));
                tby = static_cast<double>(static_cast<float>(tby));
                tbz = static_cast<double>(static_cast<float>(tbz));
            }
            ex += tex; ey += tey; ez += tez;
            bx += tbx; by += tby; bz += tbz;
            if (!(isfinite(ex) && isfinite(ey) && isfinite(ez) &&
                  isfinite(bx) && isfinite(by) && isfinite(bz))) {
                record_pusher_failure<RECORD_EVENTS, RECORD_APERTURES>(
                    failure, event_counters, aperture_counters, index,
                    step, 2, op_index);
                return;
            }
        }

        const double half = charge * dt * 0.5;
        const double pmx = lpx + half * ex;
        const double pmy = lpy + half * ey;
        const double pmz = lpz + half * ez;
        const double prefactor = charge * dt / (2.0 * mass);
        const double betax = prefactor * bx;
        const double betay = prefactor * by;
        const double betaz = prefactor * bz;
        double rotation_gamma = gamma_f64(pmx, pmy, pmz, mass);
        if (HIGUERA_CARY) {
            const double beta2 = betax * betax + betay * betay + betaz * betaz;
            const double mc = mass * SPEED_OF_LIGHT_M_PER_S;
            const double dot = betax * (pmx / mc) + betay * (pmy / mc) +
                betaz * (pmz / mc);
            const double a = rotation_gamma * rotation_gamma - beta2;
            const double b = beta2 + dot * dot;
            const double root = hypot(a, 2.0 * sqrt(b));
            const double gamma2 = a >= 0.0 ? 0.5 * (a + root) :
                2.0 * b / (root - a);
            rotation_gamma = sqrt(gamma2);
        }
        const double tx = betax / rotation_gamma;
        const double ty = betay / rotation_gamma;
        const double tz = betaz / rotation_gamma;
        const double inv = 1.0 / (1.0 + tx * tx + ty * ty + tz * tz);
        const double sx = 2.0 * tx * inv;
        const double sy = 2.0 * ty * inv;
        const double sz = 2.0 * tz * inv;
        const double ppx = pmx + pmy * tz - pmz * ty;
        const double ppy = pmy + pmz * tx - pmx * tz;
        const double ppz = pmz + pmx * ty - pmy * tx;
        const double npx = pmx + ppy * sz - ppz * sy + half * ex;
        const double npy = pmy + ppz * sx - ppx * sz + half * ey;
        const double npz = pmz + ppx * sy - ppy * sx + half * ez;
        const double new_gamma = gamma_f64(npx, npy, npz, mass);
        const double inv_new_mass = 1.0 / (new_gamma * mass);
        const double dx = 0.5 * dt * (ovx + npx * inv_new_mass);
        const double dy = 0.5 * dt * (ovy + npy * inv_new_mass);
        const double dz = 0.5 * dt * (ovz + npz * inv_new_mass);
        const double nx = lx + dx, ny = ly + dy, nz = lz + dz;

        for (std::size_t op_index = 0; op_index < opcode_count; ++op_index) {
            const StaticOpcodeV2 op = opcodes[op_index];
            bool valid = true;
            if (op.kind == KIND_GLASER)
                valid = valid_glaser(nx, ny, nz, glasers[op.typed_index]);
            else if (op.kind == KIND_GAP)
                valid = valid_gap(nx, ny, nz, gaps[op.typed_index]);
            else if (op.kind == KIND_MULTIPOLE)
                valid = valid_multipole(nx, ny, nz, multipoles[op.typed_index]);
            if (!valid) {
                record_pusher_failure<RECORD_EVENTS, RECORD_APERTURES>(
                    failure, event_counters, aperture_counters, index,
                    step, 1, op_index);
                return;
            }
        }
        const double next_work =
            local_work + charge * (ex * dx + ey * dy + ez * dz);
        if (!(isfinite(nx) && isfinite(ny) && isfinite(nz) &&
              isfinite(npx) && isfinite(npy) && isfinite(npz) &&
              isfinite(next_work))) {
            record_pusher_failure<RECORD_EVENTS, RECORD_APERTURES>(
                failure, event_counters, aperture_counters, index,
                step, 3, OPCODE_MASK);
            return;
        }
        if (RECORD_APERTURES) {
            double committed_x = nx, committed_y = ny, committed_z = nz;
            double committed_px = npx, committed_py = npy,
                   committed_pz = npz;
            double committed_work = next_work;
            bool absorbed = false;
            if (!record_resident_geometry_events_v2(
                index, step, aperture_step_base,
                lx, ly, lz, lpx, lpy, lpz,
                nx, ny, nz, npx, npy, npz,
                local_work, next_work, geometry_planes,
                geometry_plane_count, apertures, aperture_count,
                domains, domain_count,
                aperture_events, aperture_event_capacity,
                    aperture_statuses, aperture_counters, failure,
                    &committed_x, &committed_y, &committed_z,
                    &committed_px, &committed_py, &committed_pz,
                    &committed_work, &absorbed)) {
                return;
            }
            if (absorbed) {
                update_resident_energy_drift_v2(
                    index, committed_px, committed_py, committed_pz,
                    diagnostic_mass, initial_kinetic_energy_j,
                    maximum_relative_energy_drift);
                x[index] = committed_x; y[index] = committed_y;
                z[index] = committed_z; px[index] = committed_px;
                py[index] = committed_py; pz[index] = committed_pz;
                work[index] = committed_work;
                return;
            }
        }
        update_resident_energy_drift_v2(
            index, npx, npy, npz, diagnostic_mass,
            initial_kinetic_energy_j, maximum_relative_energy_drift);
        if (RECORD_EVENTS && !record_resident_plane_events_v1(
                index, step, event_step_base,
                lx, ly, lz, lpx, lpy, lpz,
                nx, ny, nz, npx, npy, npz,
                event_planes, event_plane_count, event_records,
                event_capacity, event_counters, failure)) {
            return;
        }
        lx = nx; ly = ny; lz = nz;
        lpx = npx; lpy = npy; lpz = npz;
        local_work = next_work;
    }
    x[index] = lx; y[index] = ly; z[index] = lz;
    px[index] = lpx; py[index] = lpy; pz[index] = lpz;
    work[index] = local_work;
}

template <bool HIGUERA_CARY, bool QUANTIZE_FIELDS>
__global__ void push_v2_f64(
    double* x, double* y, double* z, double* px, double* py, double* pz,
    std::size_t particle_count, const StaticOpcodeV2* opcodes,
    std::size_t opcode_count, const StaticUniformF64* uniforms,
    const StaticGlaserF64* glasers, const StaticGapF64* gaps,
    const StaticMultipoleF64* multipoles, double charge, double mass,
    double dt, unsigned int step_count, double* work,
    StaticFailureSinkV1 failure) {
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t index =
             static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < particle_count; index += stride) {
        push_v2_f64_impl<HIGUERA_CARY, QUANTIZE_FIELDS, false, false>(
            index, x, y, z, px, py, pz, particle_count, opcodes, opcode_count,
            uniforms, glasers, gaps, multipoles, charge, mass, dt, step_count,
            work, failure, nullptr, 0, 0, nullptr, 0, nullptr,
            nullptr, 0, nullptr, 0, nullptr, 0, 0, nullptr, 0,
            nullptr, nullptr, 0.0, nullptr, nullptr);
        if (particle_count - index <= stride) break;
    }
}

template <bool HIGUERA_CARY, bool QUANTIZE_FIELDS>
__global__ void push_v2_f64_events(
    double* x, double* y, double* z, double* px, double* py, double* pz,
    std::size_t particle_count, const StaticOpcodeV2* opcodes,
    std::size_t opcode_count, const StaticUniformF64* uniforms,
    const StaticGlaserF64* glasers, const StaticGapF64* gaps,
    const StaticMultipoleF64* multipoles, double charge, double mass,
    double dt, unsigned int step_count, double* work,
    StaticFailureSinkV1 failure,
    const TembeamCudaResidentPlaneV1* event_planes,
    std::size_t event_plane_count, std::uint64_t event_step_base,
    TembeamCudaResidentPlaneEventV1* event_records,
    std::size_t event_capacity, ResidentEventCountersV1* event_counters) {
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t index =
             static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < particle_count; index += stride) {
        push_v2_f64_impl<HIGUERA_CARY, QUANTIZE_FIELDS, true, false>(
            index, x, y, z, px, py, pz, particle_count, opcodes, opcode_count,
            uniforms, glasers, gaps, multipoles, charge, mass, dt, step_count,
            work, failure, event_planes, event_plane_count, event_step_base,
            event_records, event_capacity, event_counters,
            nullptr, 0, nullptr, 0, nullptr, 0, 0, nullptr, 0,
            nullptr, nullptr, 0.0, nullptr, nullptr);
        if (particle_count - index <= stride) break;
    }
}

template <bool HIGUERA_CARY, bool QUANTIZE_FIELDS>
__global__ void push_v2_f64_apertures(
    double* x, double* y, double* z, double* px, double* py, double* pz,
    std::size_t particle_count, const StaticOpcodeV2* opcodes,
    std::size_t opcode_count, const StaticUniformF64* uniforms,
    const StaticGlaserF64* glasers, const StaticGapF64* gaps,
    const StaticMultipoleF64* multipoles, double charge, double mass,
    double dt, unsigned int step_count, double* work,
    StaticFailureSinkV1 failure,
    const TembeamCudaResidentPlaneV1* planes,
    std::size_t plane_count,
    const TembeamCudaResidentApertureV2* apertures,
    std::size_t aperture_count,
    const TembeamCudaResidentTrackingDomainV2* domains,
    std::size_t domain_count, std::uint64_t step_base,
    TembeamCudaResidentGeometryEventV2* events,
    std::size_t event_capacity,
    TembeamCudaResidentGeometryParticleStatusV2* statuses,
    ResidentApertureCountersV2* counters,
    double diagnostic_mass, const double* initial_kinetic_energy_j,
    double* maximum_relative_energy_drift) {
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t index =
             static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < particle_count; index += stride) {
        push_v2_f64_impl<HIGUERA_CARY, QUANTIZE_FIELDS, false, true>(
            index, x, y, z, px, py, pz, particle_count, opcodes, opcode_count,
            uniforms, glasers, gaps, multipoles, charge, mass, dt, step_count,
            work, failure, nullptr, 0, 0, nullptr, 0, nullptr,
            planes, plane_count, apertures, aperture_count, domains,
            domain_count, step_base, events, event_capacity,
            statuses, counters, diagnostic_mass, initial_kinetic_energy_j,
            maximum_relative_energy_drift);
        if (particle_count - index <= stride) break;
    }
}

template <bool HIGUERA_CARY, bool RECORD_EVENTS, bool RECORD_APERTURES>
__device__ __forceinline__ void push_v2_f32_impl(
    std::size_t index, float* x, float* y, float* z,
    float* px, float* py, float* pz,
    std::size_t particle_count, const StaticOpcodeV2* opcodes,
    std::size_t opcode_count, const StaticUniformF32* uniforms,
    const StaticGlaserF32* glasers, const StaticGapF32* gaps,
    const StaticMultipoleF32* multipoles, float charge, float mass,
    float dt, unsigned int step_count, double* work,
    StaticFailureSinkV1 failure,
    const TembeamCudaResidentPlaneV1* event_planes,
    std::size_t event_plane_count, std::uint64_t event_step_base,
    TembeamCudaResidentPlaneEventV1* event_records,
    std::size_t event_capacity, ResidentEventCountersV1* event_counters,
    const TembeamCudaResidentPlaneV1* geometry_planes,
    std::size_t geometry_plane_count,
    const TembeamCudaResidentApertureV2* apertures,
    std::size_t aperture_count,
    const TembeamCudaResidentTrackingDomainV2* domains,
    std::size_t domain_count, std::uint64_t aperture_step_base,
    TembeamCudaResidentGeometryEventV2* aperture_events,
    std::size_t aperture_event_capacity,
    TembeamCudaResidentGeometryParticleStatusV2* aperture_statuses,
    ResidentApertureCountersV2* aperture_counters,
    double diagnostic_mass, const double* initial_kinetic_energy_j,
    double* maximum_relative_energy_drift) {
    if (RECORD_APERTURES && aperture_statuses[index].status != 0U) return;
    float lx = x[index], ly = y[index], lz = z[index];
    float lpx = px[index], lpy = py[index], lpz = pz[index];
    double local_work = work[index];

    for (unsigned int step = 0; step < step_count; ++step) {
        const float old_gamma = gamma_f32(lpx, lpy, lpz, mass);
        const float inv_old_mass = 1.0f / (old_gamma * mass);
        const float ovx = lpx * inv_old_mass;
        const float ovy = lpy * inv_old_mass;
        const float ovz = lpz * inv_old_mass;
        const float mx = lx + 0.5f * dt * ovx;
        const float my = ly + 0.5f * dt * ovy;
        const float mz = lz + 0.5f * dt * ovz;
        float ex = 0.0f, ey = 0.0f, ez = 0.0f;
        float bx = 0.0f, by = 0.0f, bz = 0.0f;

        for (std::size_t op_index = 0; op_index < opcode_count; ++op_index) {
            const StaticOpcodeV2 op = opcodes[op_index];
            float tex = 0.0f, tey = 0.0f, tez = 0.0f;
            float tbx = 0.0f, tby = 0.0f, tbz = 0.0f;
            if (op.kind == KIND_UNIFORM) {
                const StaticUniformF32 field = uniforms[op.typed_index];
                tex = field.electric[0]; tey = field.electric[1];
                tez = field.electric[2]; tbx = field.magnetic[0];
                tby = field.magnetic[1]; tbz = field.magnetic[2];
            } else if (op.kind == KIND_GLASER) {
                const StaticGlaserF32 field = glasers[op.typed_index];
                if (!valid_glaser_f32(static_cast<double>(mx),
                                      static_cast<double>(my),
                                      static_cast<double>(mz), field)) {
                    record_pusher_failure<RECORD_EVENTS, RECORD_APERTURES>(
                        failure, event_counters, aperture_counters, index,
                        step, 0, op_index);
                    return;
                }
                sample_glaser_f32(mx, my, mz, field, &tbx, &tby, &tbz);
            } else if (op.kind == KIND_GAP) {
                const StaticGapF32 field = gaps[op.typed_index];
                if (!valid_gap_f32(static_cast<double>(mx),
                                   static_cast<double>(my),
                                   static_cast<double>(mz), field)) {
                    record_pusher_failure<RECORD_EVENTS, RECORD_APERTURES>(
                        failure, event_counters, aperture_counters, index,
                        step, 0, op_index);
                    return;
                }
                const float position[3] = {mx, my, mz};
                if (fabsf(position[field.axis] - field.center[field.axis]) <=
                    0.5f * field.gap_length) {
                    const float electric = -field.gap_voltage / field.gap_length;
                    if (field.axis == 0) tex = electric;
                    else if (field.axis == 1) tey = electric;
                    else tez = electric;
                }
            } else {
                const StaticMultipoleF32 field = multipoles[op.typed_index];
                if (!valid_multipole_f32(static_cast<double>(mx),
                                         static_cast<double>(my),
                                         static_cast<double>(mz), field)) {
                    record_pusher_failure<RECORD_EVENTS, RECORD_APERTURES>(
                        failure, event_counters, aperture_counters, index,
                        step, 0, op_index);
                    return;
                }
                sample_multipole_f32(mx, my, field, &tbx, &tby);
            }
            ex += tex; ey += tey; ez += tez;
            bx += tbx; by += tby; bz += tbz;
            if (!(isfinite(ex) && isfinite(ey) && isfinite(ez) &&
                  isfinite(bx) && isfinite(by) && isfinite(bz))) {
                record_pusher_failure<RECORD_EVENTS, RECORD_APERTURES>(
                    failure, event_counters, aperture_counters, index,
                    step, 2, op_index);
                return;
            }
        }

        const float half = charge * dt * 0.5f;
        const float pmx = lpx + half * ex;
        const float pmy = lpy + half * ey;
        const float pmz = lpz + half * ez;
        const float prefactor = charge * dt / (2.0f * mass);
        const float betax = prefactor * bx;
        const float betay = prefactor * by;
        const float betaz = prefactor * bz;
        float rotation_gamma = gamma_f32(pmx, pmy, pmz, mass);
        if (HIGUERA_CARY) {
            const float beta2 = betax * betax + betay * betay + betaz * betaz;
            const float mc = mass * 299792458.0f;
            const float dot = betax * (pmx / mc) + betay * (pmy / mc) +
                betaz * (pmz / mc);
            const float a = rotation_gamma * rotation_gamma - beta2;
            const float b = beta2 + dot * dot;
            const float root = hypotf(a, 2.0f * sqrtf(b));
            const float gamma2 = a >= 0.0f ? 0.5f * (a + root) :
                2.0f * b / (root - a);
            rotation_gamma = sqrtf(gamma2);
        }
        const float tx = betax / rotation_gamma;
        const float ty = betay / rotation_gamma;
        const float tz = betaz / rotation_gamma;
        const float inv = 1.0f / (1.0f + tx * tx + ty * ty + tz * tz);
        const float sx = 2.0f * tx * inv;
        const float sy = 2.0f * ty * inv;
        const float sz = 2.0f * tz * inv;
        const float ppx = pmx + pmy * tz - pmz * ty;
        const float ppy = pmy + pmz * tx - pmx * tz;
        const float ppz = pmz + pmx * ty - pmy * tx;
        const float npx = pmx + ppy * sz - ppz * sy + half * ex;
        const float npy = pmy + ppz * sx - ppx * sz + half * ey;
        const float npz = pmz + ppx * sy - ppy * sx + half * ez;
        const float new_gamma = gamma_f32(npx, npy, npz, mass);
        const float inv_new_mass = 1.0f / (new_gamma * mass);
        const float dx = 0.5f * dt * (ovx + npx * inv_new_mass);
        const float dy = 0.5f * dt * (ovy + npy * inv_new_mass);
        const float dz = 0.5f * dt * (ovz + npz * inv_new_mass);
        const float nx = lx + dx, ny = ly + dy, nz = lz + dz;

        for (std::size_t op_index = 0; op_index < opcode_count; ++op_index) {
            const StaticOpcodeV2 op = opcodes[op_index];
            bool valid = true;
            if (op.kind == KIND_GLASER)
                valid = valid_glaser_f32(static_cast<double>(nx),
                                         static_cast<double>(ny),
                                         static_cast<double>(nz),
                                         glasers[op.typed_index]);
            else if (op.kind == KIND_GAP)
                valid = valid_gap_f32(static_cast<double>(nx),
                                      static_cast<double>(ny),
                                      static_cast<double>(nz),
                                      gaps[op.typed_index]);
            else if (op.kind == KIND_MULTIPOLE)
                valid = valid_multipole_f32(static_cast<double>(nx),
                                            static_cast<double>(ny),
                                            static_cast<double>(nz),
                                            multipoles[op.typed_index]);
            if (!valid) {
                record_pusher_failure<RECORD_EVENTS, RECORD_APERTURES>(
                    failure, event_counters, aperture_counters, index,
                    step, 1, op_index);
                return;
            }
        }
        const double next_work = local_work + static_cast<double>(charge) *
            (static_cast<double>(ex) * static_cast<double>(dx) +
             static_cast<double>(ey) * static_cast<double>(dy) +
             static_cast<double>(ez) * static_cast<double>(dz));
        if (!(isfinite(nx) && isfinite(ny) && isfinite(nz) &&
              isfinite(npx) && isfinite(npy) && isfinite(npz) &&
              isfinite(next_work))) {
            record_pusher_failure<RECORD_EVENTS, RECORD_APERTURES>(
                failure, event_counters, aperture_counters, index,
                step, 3, OPCODE_MASK);
            return;
        }
        if (RECORD_APERTURES) {
            float committed_x = nx, committed_y = ny, committed_z = nz;
            float committed_px = npx, committed_py = npy,
                  committed_pz = npz;
            double committed_work = next_work;
            bool absorbed = false;
            if (!record_resident_geometry_events_v2(
                index, step, aperture_step_base,
                lx, ly, lz, lpx, lpy, lpz,
                nx, ny, nz, npx, npy, npz,
                local_work, next_work, geometry_planes,
                geometry_plane_count, apertures, aperture_count,
                domains, domain_count,
                aperture_events, aperture_event_capacity,
                    aperture_statuses, aperture_counters, failure,
                    &committed_x, &committed_y, &committed_z,
                    &committed_px, &committed_py, &committed_pz,
                    &committed_work, &absorbed)) {
                return;
            }
            if (absorbed) {
                update_resident_energy_drift_v2(
                    index, committed_px, committed_py, committed_pz,
                    diagnostic_mass, initial_kinetic_energy_j,
                    maximum_relative_energy_drift);
                x[index] = committed_x; y[index] = committed_y;
                z[index] = committed_z; px[index] = committed_px;
                py[index] = committed_py; pz[index] = committed_pz;
                work[index] = committed_work;
                return;
            }
        }
        update_resident_energy_drift_v2(
            index, npx, npy, npz, diagnostic_mass,
            initial_kinetic_energy_j, maximum_relative_energy_drift);
        if (RECORD_EVENTS && !record_resident_plane_events_v1(
                index, step, event_step_base,
                lx, ly, lz, lpx, lpy, lpz,
                nx, ny, nz, npx, npy, npz,
                event_planes, event_plane_count, event_records,
                event_capacity, event_counters, failure)) {
            return;
        }
        lx = nx; ly = ny; lz = nz;
        lpx = npx; lpy = npy; lpz = npz;
        local_work = next_work;
    }
    x[index] = lx; y[index] = ly; z[index] = lz;
    px[index] = lpx; py[index] = lpy; pz[index] = lpz;
    work[index] = local_work;
}

template <bool HIGUERA_CARY>
__global__ void push_v2_f32(
    float* x, float* y, float* z, float* px, float* py, float* pz,
    std::size_t particle_count, const StaticOpcodeV2* opcodes,
    std::size_t opcode_count, const StaticUniformF32* uniforms,
    const StaticGlaserF32* glasers, const StaticGapF32* gaps,
    const StaticMultipoleF32* multipoles, float charge, float mass,
    float dt, unsigned int step_count, double* work,
    StaticFailureSinkV1 failure) {
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t index =
             static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < particle_count; index += stride) {
        push_v2_f32_impl<HIGUERA_CARY, false, false>(
            index, x, y, z, px, py, pz, particle_count, opcodes, opcode_count,
            uniforms, glasers, gaps, multipoles, charge, mass, dt, step_count,
            work, failure, nullptr, 0, 0, nullptr, 0, nullptr,
            nullptr, 0, nullptr, 0, nullptr, 0, 0, nullptr, 0,
            nullptr, nullptr, 0.0, nullptr, nullptr);
        if (particle_count - index <= stride) break;
    }
}

template <bool HIGUERA_CARY>
__global__ void push_v2_f32_events(
    float* x, float* y, float* z, float* px, float* py, float* pz,
    std::size_t particle_count, const StaticOpcodeV2* opcodes,
    std::size_t opcode_count, const StaticUniformF32* uniforms,
    const StaticGlaserF32* glasers, const StaticGapF32* gaps,
    const StaticMultipoleF32* multipoles, float charge, float mass,
    float dt, unsigned int step_count, double* work,
    StaticFailureSinkV1 failure,
    const TembeamCudaResidentPlaneV1* event_planes,
    std::size_t event_plane_count, std::uint64_t event_step_base,
    TembeamCudaResidentPlaneEventV1* event_records,
    std::size_t event_capacity, ResidentEventCountersV1* event_counters) {
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t index =
             static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < particle_count; index += stride) {
        push_v2_f32_impl<HIGUERA_CARY, true, false>(
            index, x, y, z, px, py, pz, particle_count, opcodes, opcode_count,
            uniforms, glasers, gaps, multipoles, charge, mass, dt, step_count,
            work, failure, event_planes, event_plane_count, event_step_base,
            event_records, event_capacity, event_counters,
            nullptr, 0, nullptr, 0, nullptr, 0, 0, nullptr, 0,
            nullptr, nullptr, 0.0, nullptr, nullptr);
        if (particle_count - index <= stride) break;
    }
}

template <bool HIGUERA_CARY>
__global__ void push_v2_f32_apertures(
    float* x, float* y, float* z, float* px, float* py, float* pz,
    std::size_t particle_count, const StaticOpcodeV2* opcodes,
    std::size_t opcode_count, const StaticUniformF32* uniforms,
    const StaticGlaserF32* glasers, const StaticGapF32* gaps,
    const StaticMultipoleF32* multipoles, float charge, float mass,
    float dt, unsigned int step_count, double* work,
    StaticFailureSinkV1 failure,
    const TembeamCudaResidentPlaneV1* planes,
    std::size_t plane_count,
    const TembeamCudaResidentApertureV2* apertures,
    std::size_t aperture_count,
    const TembeamCudaResidentTrackingDomainV2* domains,
    std::size_t domain_count, std::uint64_t step_base,
    TembeamCudaResidentGeometryEventV2* events,
    std::size_t event_capacity,
    TembeamCudaResidentGeometryParticleStatusV2* statuses,
    ResidentApertureCountersV2* counters,
    double diagnostic_mass, const double* initial_kinetic_energy_j,
    double* maximum_relative_energy_drift) {
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t index =
             static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < particle_count; index += stride) {
        push_v2_f32_impl<HIGUERA_CARY, false, true>(
            index, x, y, z, px, py, pz, particle_count, opcodes, opcode_count,
            uniforms, glasers, gaps, multipoles, charge, mass, dt, step_count,
            work, failure, nullptr, 0, 0, nullptr, 0, nullptr,
            planes, plane_count, apertures, aperture_count, domains,
            domain_count, step_base, events, event_capacity,
            statuses, counters, diagnostic_mass, initial_kinetic_energy_j,
            maximum_relative_energy_drift);
        if (particle_count - index <= stride) break;
    }
}

template <bool RECORD_GEOMETRY>
__device__ __forceinline__ void record_v3_pusher_failure(
    StaticFailureSinkV1 failure,
    ResidentApertureCountersV2* geometry_counters,
    std::size_t particle, unsigned int step, unsigned int stage,
    std::size_t opcode) {
    record_pusher_failure<false, RECORD_GEOMETRY>(
        failure, nullptr, geometry_counters, particle, step, stage, opcode);
}

template <bool HIGUERA_CARY, bool QUANTIZE_FIELDS,
          bool RECORD_GEOMETRY, typename MapReal>
__device__ __forceinline__ void push_v3_f64_impl(
    std::size_t index,     double* x, double* y, double* z, double* px, double* py, double* pz,
    std::size_t particle_count, const StaticOpcodeV2* opcodes,
    std::size_t opcode_count, const StaticUniformF64* uniforms,
    const StaticGlaserF64* glasers, const StaticGapF64* gaps,
    const StaticMultipoleF64* multipoles, const RectilinearMapV3* maps,
    const MapReal* map_axes, const MapReal* map_fields,
    double charge, double mass, double dt, unsigned int step_count,
    double* work, StaticFailureSinkV1 failure,
    const TembeamCudaResidentPlaneV1* geometry_planes,
    std::size_t geometry_plane_count,
    const TembeamCudaResidentApertureV2* apertures,
    std::size_t aperture_count,
    const TembeamCudaResidentTrackingDomainV2* domains,
    std::size_t domain_count, std::uint64_t geometry_step_base,
    TembeamCudaResidentGeometryEventV2* geometry_events,
    std::size_t geometry_event_capacity,
    TembeamCudaResidentGeometryParticleStatusV2* geometry_statuses,
    ResidentApertureCountersV2* geometry_counters,
    double diagnostic_mass, const double* initial_kinetic_energy_j,
    double* maximum_relative_energy_drift,
    const double* coupled_force_x, const double* coupled_force_y,
    const double* coupled_force_z,
    unsigned long long* coupled_direct_failure,
    std::uint64_t coupled_step,
    TembeamCoulombFailureCandidateV1* coupled_candidates,
    unsigned int* coupled_any_failure) {
    // General pushes must let every particle report its own candidate.
    // The legacy coupled runner retains its packed-failure launch guard.
    if (coupled_candidates == nullptr && coupled_direct_failure != nullptr &&
        (static_failure_pending(failure) ||
         *coupled_direct_failure != NO_FAILURE)) return;
    if (RECORD_GEOMETRY && geometry_statuses[index].status != 0U) return;
    double lx=x[index], ly=y[index], lz=z[index];
    double lpx=px[index], lpy=py[index], lpz=pz[index];
    double local_work=work[index];
    if (coupled_force_x != nullptr) {
        const double half_dt = 0.5 * dt;
        lpx += half_dt * coupled_force_x[index];
        lpy += half_dt * coupled_force_y[index];
        lpz += half_dt * coupled_force_z[index];
        if (!(isfinite(lpx) && isfinite(lpy) && isfinite(lpz))) {
            if (coupled_candidates != nullptr) {
                TembeamCoulombFailureCandidateV1& candidate =
                    coupled_candidates[index];
                if (candidate.present == 0U ||
                    coupled_step < candidate.step_index ||
                    (coupled_step == candidate.step_index &&
                     (1U < candidate.stage ||
                      (candidate.stage == 1U &&
                       index < candidate.second_index)))) {
                    candidate.present = 1U;
                    candidate.stage = 1U;
                    candidate.step_index = coupled_step;
                    candidate.second_index = static_cast<std::uint64_t>(index);
                }
                atomicExch(coupled_any_failure, 1U);
            } else {
                atomicMin(coupled_direct_failure,
                          static_cast<unsigned long long>(
                              coupled_direct_failure_key(
                                  coupled_step, 1U, index)));
                record_v3_pusher_failure<RECORD_GEOMETRY>(
                    failure, geometry_counters, index, 0, 3, OPCODE_MASK);
            }
            return;
        }
    }
    for (unsigned int step=0; step<step_count; ++step) {
        const double old_gamma=gamma_f64(lpx,lpy,lpz,mass);
        const double inv_old_mass=1.0/(old_gamma*mass);
        const double ovx=lpx*inv_old_mass, ovy=lpy*inv_old_mass,
                     ovz=lpz*inv_old_mass;
        const double mx=lx+0.5*dt*ovx, my=ly+0.5*dt*ovy,
                     mz=lz+0.5*dt*ovz;
        double ex=0.0, ey=0.0, ez=0.0, bx=0.0, by=0.0, bz=0.0;
        for (std::size_t op_index=0; op_index<opcode_count; ++op_index) {
            const StaticOpcodeV2 op=opcodes[op_index];
            double tex=0.0, tey=0.0, tez=0.0,
                   tbx=0.0, tby=0.0, tbz=0.0;
            if (op.kind==KIND_UNIFORM) {
                const StaticUniformF64 field=uniforms[op.typed_index];
                tex=field.electric[0]; tey=field.electric[1];
                tez=field.electric[2]; tbx=field.magnetic[0];
                tby=field.magnetic[1]; tbz=field.magnetic[2];
            } else if (op.kind==KIND_GLASER) {
                const StaticGlaserF64 field=glasers[op.typed_index];
                if (!valid_glaser(mx,my,mz,field)) {
                    record_v3_pusher_failure<RECORD_GEOMETRY>(
                        failure, geometry_counters, index, step, 0, op_index);
                    return;
                }
                sample_glaser(mx,my,mz,field,&tbx,&tby,&tbz);
            } else if (op.kind==KIND_GAP) {
                const StaticGapF64 field=gaps[op.typed_index];
                if (!valid_gap(mx,my,mz,field)) {
                    record_v3_pusher_failure<RECORD_GEOMETRY>(
                        failure, geometry_counters, index, step, 0, op_index);
                    return;
                }
                const double position[3]={mx,my,mz};
                if (fabs(position[field.axis]-field.center[field.axis]) <=
                    0.5*field.gap_length) {
                    const double electric=-field.gap_voltage/field.gap_length;
                    if (field.axis==0) tex=electric;
                    else if (field.axis==1) tey=electric;
                    else tez=electric;
                }
            } else if (op.kind==KIND_MULTIPOLE) {
                const StaticMultipoleF64 field=multipoles[op.typed_index];
                if (!valid_multipole(mx,my,mz,field)) {
                    record_v3_pusher_failure<RECORD_GEOMETRY>(
                        failure, geometry_counters, index, step, 0, op_index);
                    return;
                }
                sample_multipole(mx,my,field,&tbx,&tby);
            } else {
                const int map_status=sample_map_v3_f64(
                    maps[op.typed_index],map_axes,map_fields,mx,my,mz,
                    &tex,&tey,&tez,&tbx,&tby,&tbz);
                if (map_status==0) {
                    record_v3_pusher_failure<RECORD_GEOMETRY>(
                        failure, geometry_counters, index, step, 0, op_index);
                    return;
                }
                if (map_status<0) {
                    record_v3_pusher_failure<RECORD_GEOMETRY>(
                        failure, geometry_counters, index, step, 2, op_index);
                    return;
                }
            }
            if (QUANTIZE_FIELDS) {
                tex=static_cast<double>(static_cast<float>(tex));
                tey=static_cast<double>(static_cast<float>(tey));
                tez=static_cast<double>(static_cast<float>(tez));
                tbx=static_cast<double>(static_cast<float>(tbx));
                tby=static_cast<double>(static_cast<float>(tby));
                tbz=static_cast<double>(static_cast<float>(tbz));
            }
            ex+=tex; ey+=tey; ez+=tez; bx+=tbx; by+=tby; bz+=tbz;
            if (!(isfinite(ex)&&isfinite(ey)&&isfinite(ez)&&
                  isfinite(bx)&&isfinite(by)&&isfinite(bz))) {
                record_v3_pusher_failure<RECORD_GEOMETRY>(
                    failure, geometry_counters, index, step, 2, op_index);
                return;
            }
        }
        const double half=charge*dt*0.5;
        const double pmx=lpx+half*ex, pmy=lpy+half*ey, pmz=lpz+half*ez;
        const double prefactor=charge*dt/(2.0*mass);
        const double betax=prefactor*bx, betay=prefactor*by,
                     betaz=prefactor*bz;
        double rotation_gamma=gamma_f64(pmx,pmy,pmz,mass);
        if (HIGUERA_CARY) {
            const double beta2=betax*betax+betay*betay+betaz*betaz;
            const double mc=mass*SPEED_OF_LIGHT_M_PER_S;
            const double dot=betax*(pmx/mc)+betay*(pmy/mc)+betaz*(pmz/mc);
            const double a=rotation_gamma*rotation_gamma-beta2;
            const double b=beta2+dot*dot;
            const double root=hypot(a,2.0*sqrt(b));
            const double gamma2=a>=0.0 ? 0.5*(a+root) : 2.0*b/(root-a);
            rotation_gamma=sqrt(gamma2);
        }
        const double tx=betax/rotation_gamma, ty=betay/rotation_gamma,
                     tz=betaz/rotation_gamma;
        const double inv=1.0/(1.0+tx*tx+ty*ty+tz*tz);
        const double sx=2.0*tx*inv, sy=2.0*ty*inv, sz=2.0*tz*inv;
        const double ppx=pmx+pmy*tz-pmz*ty,
                     ppy=pmy+pmz*tx-pmx*tz,
                     ppz=pmz+pmx*ty-pmy*tx;
        const double npx=pmx+ppy*sz-ppz*sy+half*ex,
                     npy=pmy+ppz*sx-ppx*sz+half*ey,
                     npz=pmz+ppx*sy-ppy*sx+half*ez;
        const double new_gamma=gamma_f64(npx,npy,npz,mass);
        const double inv_new_mass=1.0/(new_gamma*mass);
        const double dx=0.5*dt*(ovx+npx*inv_new_mass),
                     dy=0.5*dt*(ovy+npy*inv_new_mass),
                     dz=0.5*dt*(ovz+npz*inv_new_mass);
        const double nx=lx+dx, ny=ly+dy, nz=lz+dz;
        for (std::size_t op_index=0; op_index<opcode_count; ++op_index) {
            const StaticOpcodeV2 op=opcodes[op_index];
            bool valid=true;
            if (op.kind==KIND_GLASER)
                valid=valid_glaser(nx,ny,nz,glasers[op.typed_index]);
            else if (op.kind==KIND_GAP)
                valid=valid_gap(nx,ny,nz,gaps[op.typed_index]);
            else if (op.kind==KIND_MULTIPOLE)
                valid=valid_multipole(nx,ny,nz,multipoles[op.typed_index]);
            else if (op.kind==KIND_RECTILINEAR_MAP &&
                     maps[op.typed_index].out_of_bounds_policy==0U)
                valid=map_v3_contains(nx,ny,nz,maps[op.typed_index]);
            if (!valid) {
                record_v3_pusher_failure<RECORD_GEOMETRY>(
                    failure, geometry_counters, index, step, 1, op_index);
                return;
            }
        }
        const double next_work=local_work+charge*(ex*dx+ey*dy+ez*dz);
        if (!(isfinite(nx)&&isfinite(ny)&&isfinite(nz)&&
              isfinite(npx)&&isfinite(npy)&&isfinite(npz)&&
              isfinite(next_work))) {
            record_v3_pusher_failure<RECORD_GEOMETRY>(
                failure, geometry_counters, index, step, 3, OPCODE_MASK);
            return;
        }
        if (RECORD_GEOMETRY) {
            double committed_x=nx, committed_y=ny, committed_z=nz;
            double committed_px=npx, committed_py=npy, committed_pz=npz;
            double committed_work=next_work;
            bool terminal=false;
            if (!record_resident_geometry_events_v2(
                    index,step,geometry_step_base,
                    lx,ly,lz,lpx,lpy,lpz,nx,ny,nz,npx,npy,npz,
                    local_work,next_work,geometry_planes,
                    geometry_plane_count,apertures,aperture_count,
                    domains,domain_count,geometry_events,
                    geometry_event_capacity,geometry_statuses,
                    geometry_counters,failure,&committed_x,&committed_y,
                    &committed_z,&committed_px,&committed_py,&committed_pz,
                    &committed_work,&terminal)) {
                return;
            }
            if (terminal) {
                update_resident_energy_drift_v2(
                    index,committed_px,committed_py,committed_pz,
                    diagnostic_mass,initial_kinetic_energy_j,
                    maximum_relative_energy_drift);
                x[index]=committed_x; y[index]=committed_y;
                z[index]=committed_z; px[index]=committed_px;
                py[index]=committed_py; pz[index]=committed_pz;
                work[index]=committed_work;
                return;
            }
            update_resident_energy_drift_v2(
                index,npx,npy,npz,diagnostic_mass,
                initial_kinetic_energy_j,maximum_relative_energy_drift);
        }
        lx=nx; ly=ny; lz=nz; lpx=npx; lpy=npy; lpz=npz;
        local_work=next_work;
    }
    x[index]=lx; y[index]=ly; z[index]=lz;
    px[index]=lpx; py[index]=lpy; pz[index]=lpz; work[index]=local_work;
}

template <bool HIGUERA_CARY, bool QUANTIZE_FIELDS,
          bool RECORD_GEOMETRY, typename MapReal>
__global__ void push_v3_f64(
    double* x, double* y, double* z, double* px, double* py, double* pz,
    std::size_t particle_count, const StaticOpcodeV2* opcodes,
    std::size_t opcode_count, const StaticUniformF64* uniforms,
    const StaticGlaserF64* glasers, const StaticGapF64* gaps,
    const StaticMultipoleF64* multipoles, const RectilinearMapV3* maps,
    const MapReal* map_axes, const MapReal* map_fields,
    double charge, double mass, double dt, unsigned int step_count,
    double* work, StaticFailureSinkV1 failure,
    const TembeamCudaResidentPlaneV1* geometry_planes,
    std::size_t geometry_plane_count,
    const TembeamCudaResidentApertureV2* apertures,
    std::size_t aperture_count,
    const TembeamCudaResidentTrackingDomainV2* domains,
    std::size_t domain_count, std::uint64_t geometry_step_base,
    TembeamCudaResidentGeometryEventV2* geometry_events,
    std::size_t geometry_event_capacity,
    TembeamCudaResidentGeometryParticleStatusV2* geometry_statuses,
    ResidentApertureCountersV2* geometry_counters,
    double diagnostic_mass, const double* initial_kinetic_energy_j,
    double* maximum_relative_energy_drift,
    const double* coupled_force_x, const double* coupled_force_y,
    const double* coupled_force_z,
    unsigned long long* coupled_direct_failure,
    std::uint64_t coupled_step,
    TembeamCoulombFailureCandidateV1* coupled_candidates = nullptr,
    unsigned int* coupled_any_failure = nullptr) {
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t index =
             static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < particle_count; index += stride) {
        push_v3_f64_impl<HIGUERA_CARY, QUANTIZE_FIELDS, RECORD_GEOMETRY, MapReal>(
            index,
            x, y, z, px, py,
            pz, particle_count, opcodes, opcode_count, uniforms,
            glasers, gaps, multipoles, maps, map_axes,
            map_fields, charge, mass, dt, step_count,
            work, failure, geometry_planes, geometry_plane_count, apertures,
            aperture_count, domains, domain_count, geometry_step_base, geometry_events,
            geometry_event_capacity, geometry_statuses, geometry_counters, diagnostic_mass, initial_kinetic_energy_j,
            maximum_relative_energy_drift, coupled_force_x, coupled_force_y, coupled_force_z, coupled_direct_failure,
            coupled_step, coupled_candidates, coupled_any_failure);
        if (particle_count - index <= stride) break;
    }
}

template <bool HIGUERA_CARY, bool RECORD_GEOMETRY>
__device__ __forceinline__ void push_v3_f32_impl(
    std::size_t index,     float* x, float* y, float* z, float* px, float* py, float* pz,
    std::size_t particle_count, const StaticOpcodeV2* opcodes,
    std::size_t opcode_count, const StaticUniformF32* uniforms,
    const StaticGlaserF32* glasers, const StaticGapF32* gaps,
    const StaticMultipoleF32* multipoles, const RectilinearMapV3* maps,
    const float* map_axes, const float* map_fields,
    float charge, float mass, float dt, unsigned int step_count,
    double* work, StaticFailureSinkV1 failure,
    const TembeamCudaResidentPlaneV1* geometry_planes,
    std::size_t geometry_plane_count,
    const TembeamCudaResidentApertureV2* apertures,
    std::size_t aperture_count,
    const TembeamCudaResidentTrackingDomainV2* domains,
    std::size_t domain_count, std::uint64_t geometry_step_base,
    TembeamCudaResidentGeometryEventV2* geometry_events,
    std::size_t geometry_event_capacity,
    TembeamCudaResidentGeometryParticleStatusV2* geometry_statuses,
    ResidentApertureCountersV2* geometry_counters,
    double diagnostic_mass, const double* initial_kinetic_energy_j,
    double* maximum_relative_energy_drift) {
    if (RECORD_GEOMETRY && geometry_statuses[index].status != 0U) return;
    float lx=x[index], ly=y[index], lz=z[index];
    float lpx=px[index], lpy=py[index], lpz=pz[index];
    double local_work=work[index];
    for (unsigned int step=0; step<step_count; ++step) {
        const float old_gamma=gamma_f32(lpx,lpy,lpz,mass);
        const float inv_old_mass=1.0f/(old_gamma*mass);
        const float ovx=lpx*inv_old_mass, ovy=lpy*inv_old_mass,
                    ovz=lpz*inv_old_mass;
        const float mx=lx+0.5f*dt*ovx, my=ly+0.5f*dt*ovy,
                    mz=lz+0.5f*dt*ovz;
        float ex=0.0f, ey=0.0f, ez=0.0f,
              bx=0.0f, by=0.0f, bz=0.0f;
        for (std::size_t op_index=0; op_index<opcode_count; ++op_index) {
            const StaticOpcodeV2 op=opcodes[op_index];
            float tex=0.0f, tey=0.0f, tez=0.0f,
                  tbx=0.0f, tby=0.0f, tbz=0.0f;
            if (op.kind==KIND_UNIFORM) {
                const StaticUniformF32 field=uniforms[op.typed_index];
                tex=field.electric[0]; tey=field.electric[1];
                tez=field.electric[2]; tbx=field.magnetic[0];
                tby=field.magnetic[1]; tbz=field.magnetic[2];
            } else if (op.kind==KIND_GLASER) {
                const StaticGlaserF32 field=glasers[op.typed_index];
                if (!valid_glaser_f32(static_cast<double>(mx),
                                      static_cast<double>(my),
                                      static_cast<double>(mz),field)) {
                    record_v3_pusher_failure<RECORD_GEOMETRY>(
                        failure, geometry_counters, index, step, 0, op_index);
                    return;
                }
                sample_glaser_f32(mx,my,mz,field,&tbx,&tby,&tbz);
            } else if (op.kind==KIND_GAP) {
                const StaticGapF32 field=gaps[op.typed_index];
                if (!valid_gap_f32(static_cast<double>(mx),
                                   static_cast<double>(my),
                                   static_cast<double>(mz),field)) {
                    record_v3_pusher_failure<RECORD_GEOMETRY>(
                        failure, geometry_counters, index, step, 0, op_index);
                    return;
                }
                const float position[3]={mx,my,mz};
                if (fabsf(position[field.axis]-field.center[field.axis]) <=
                    0.5f*field.gap_length) {
                    const float electric=-field.gap_voltage/field.gap_length;
                    if (field.axis==0) tex=electric;
                    else if (field.axis==1) tey=electric;
                    else tez=electric;
                }
            } else if (op.kind==KIND_MULTIPOLE) {
                const StaticMultipoleF32 field=multipoles[op.typed_index];
                if (!valid_multipole_f32(static_cast<double>(mx),
                                         static_cast<double>(my),
                                         static_cast<double>(mz),field)) {
                    record_v3_pusher_failure<RECORD_GEOMETRY>(
                        failure, geometry_counters, index, step, 0, op_index);
                    return;
                }
                sample_multipole_f32(mx,my,field,&tbx,&tby);
            } else {
                double dex,dey,dez,dbx,dby,dbz;
                const int map_status=sample_map_v3_f64(
                    maps[op.typed_index],map_axes,map_fields,
                    static_cast<double>(mx),static_cast<double>(my),
                    static_cast<double>(mz),&dex,&dey,&dez,&dbx,&dby,&dbz);
                if (map_status==0) {
                    record_v3_pusher_failure<RECORD_GEOMETRY>(
                        failure, geometry_counters, index, step, 0, op_index);
                    return;
                }
                if (map_status<0) {
                    record_v3_pusher_failure<RECORD_GEOMETRY>(
                        failure, geometry_counters, index, step, 2, op_index);
                    return;
                }
                tex=static_cast<float>(dex); tey=static_cast<float>(dey);
                tez=static_cast<float>(dez); tbx=static_cast<float>(dbx);
                tby=static_cast<float>(dby); tbz=static_cast<float>(dbz);
            }
            ex+=tex; ey+=tey; ez+=tez; bx+=tbx; by+=tby; bz+=tbz;
            if (!(isfinite(ex)&&isfinite(ey)&&isfinite(ez)&&
                  isfinite(bx)&&isfinite(by)&&isfinite(bz))) {
                record_v3_pusher_failure<RECORD_GEOMETRY>(
                    failure, geometry_counters, index, step, 2, op_index);
                return;
            }
        }
        const float half=charge*dt*0.5f;
        const float pmx=lpx+half*ex, pmy=lpy+half*ey, pmz=lpz+half*ez;
        const float prefactor=charge*dt/(2.0f*mass);
        const float betax=prefactor*bx, betay=prefactor*by,
                    betaz=prefactor*bz;
        float rotation_gamma=gamma_f32(pmx,pmy,pmz,mass);
        if (HIGUERA_CARY) {
            const float beta2=betax*betax+betay*betay+betaz*betaz;
            const float mc=mass*299792458.0f;
            const float dot=betax*(pmx/mc)+betay*(pmy/mc)+betaz*(pmz/mc);
            const float a=rotation_gamma*rotation_gamma-beta2;
            const float b=beta2+dot*dot;
            const float root=hypotf(a,2.0f*sqrtf(b));
            const float gamma2=a>=0.0f ? 0.5f*(a+root) : 2.0f*b/(root-a);
            rotation_gamma=sqrtf(gamma2);
        }
        const float tx=betax/rotation_gamma, ty=betay/rotation_gamma,
                    tz=betaz/rotation_gamma;
        const float inv=1.0f/(1.0f+tx*tx+ty*ty+tz*tz);
        const float sx=2.0f*tx*inv, sy=2.0f*ty*inv, sz=2.0f*tz*inv;
        const float ppx=pmx+pmy*tz-pmz*ty,
                    ppy=pmy+pmz*tx-pmx*tz,
                    ppz=pmz+pmx*ty-pmy*tx;
        const float npx=pmx+ppy*sz-ppz*sy+half*ex,
                    npy=pmy+ppz*sx-ppx*sz+half*ey,
                    npz=pmz+ppx*sy-ppy*sx+half*ez;
        const float new_gamma=gamma_f32(npx,npy,npz,mass);
        const float inv_new_mass=1.0f/(new_gamma*mass);
        const float dx=0.5f*dt*(ovx+npx*inv_new_mass),
                    dy=0.5f*dt*(ovy+npy*inv_new_mass),
                    dz=0.5f*dt*(ovz+npz*inv_new_mass);
        const float nx=lx+dx, ny=ly+dy, nz=lz+dz;
        for (std::size_t op_index=0; op_index<opcode_count; ++op_index) {
            const StaticOpcodeV2 op=opcodes[op_index];
            bool valid=true;
            if (op.kind==KIND_GLASER)
                valid=valid_glaser_f32(static_cast<double>(nx),
                    static_cast<double>(ny),static_cast<double>(nz),
                    glasers[op.typed_index]);
            else if (op.kind==KIND_GAP)
                valid=valid_gap_f32(static_cast<double>(nx),
                    static_cast<double>(ny),static_cast<double>(nz),
                    gaps[op.typed_index]);
            else if (op.kind==KIND_MULTIPOLE)
                valid=valid_multipole_f32(static_cast<double>(nx),
                    static_cast<double>(ny),static_cast<double>(nz),
                    multipoles[op.typed_index]);
            else if (op.kind==KIND_RECTILINEAR_MAP &&
                     maps[op.typed_index].out_of_bounds_policy==0U)
                valid=map_v3_contains(static_cast<double>(nx),
                    static_cast<double>(ny),static_cast<double>(nz),
                    maps[op.typed_index]);
            if (!valid) {
                record_v3_pusher_failure<RECORD_GEOMETRY>(
                    failure, geometry_counters, index, step, 1, op_index);
                return;
            }
        }
        const double next_work=local_work+static_cast<double>(charge)*(
            static_cast<double>(ex)*static_cast<double>(dx)+
            static_cast<double>(ey)*static_cast<double>(dy)+
            static_cast<double>(ez)*static_cast<double>(dz));
        if (!(isfinite(nx)&&isfinite(ny)&&isfinite(nz)&&
              isfinite(npx)&&isfinite(npy)&&isfinite(npz)&&
              isfinite(next_work))) {
            record_v3_pusher_failure<RECORD_GEOMETRY>(
                failure, geometry_counters, index, step, 3, OPCODE_MASK);
            return;
        }
        if (RECORD_GEOMETRY) {
            float committed_x=nx, committed_y=ny, committed_z=nz;
            float committed_px=npx, committed_py=npy, committed_pz=npz;
            double committed_work=next_work;
            bool terminal=false;
            if (!record_resident_geometry_events_v2(
                    index,step,geometry_step_base,
                    lx,ly,lz,lpx,lpy,lpz,nx,ny,nz,npx,npy,npz,
                    local_work,next_work,geometry_planes,
                    geometry_plane_count,apertures,aperture_count,
                    domains,domain_count,geometry_events,
                    geometry_event_capacity,geometry_statuses,
                    geometry_counters,failure,&committed_x,&committed_y,
                    &committed_z,&committed_px,&committed_py,&committed_pz,
                    &committed_work,&terminal)) {
                return;
            }
            if (terminal) {
                update_resident_energy_drift_v2(
                    index,committed_px,committed_py,committed_pz,
                    diagnostic_mass,initial_kinetic_energy_j,
                    maximum_relative_energy_drift);
                x[index]=committed_x; y[index]=committed_y;
                z[index]=committed_z; px[index]=committed_px;
                py[index]=committed_py; pz[index]=committed_pz;
                work[index]=committed_work;
                return;
            }
            update_resident_energy_drift_v2(
                index,npx,npy,npz,diagnostic_mass,
                initial_kinetic_energy_j,maximum_relative_energy_drift);
        }
        lx=nx; ly=ny; lz=nz; lpx=npx; lpy=npy; lpz=npz;
        local_work=next_work;
    }
    x[index]=lx; y[index]=ly; z[index]=lz;
    px[index]=lpx; py[index]=lpy; pz[index]=lpz; work[index]=local_work;
}

template <bool HIGUERA_CARY, bool RECORD_GEOMETRY>
__global__ void push_v3_f32(
    float* x, float* y, float* z, float* px, float* py, float* pz,
    std::size_t particle_count, const StaticOpcodeV2* opcodes,
    std::size_t opcode_count, const StaticUniformF32* uniforms,
    const StaticGlaserF32* glasers, const StaticGapF32* gaps,
    const StaticMultipoleF32* multipoles, const RectilinearMapV3* maps,
    const float* map_axes, const float* map_fields,
    float charge, float mass, float dt, unsigned int step_count,
    double* work, StaticFailureSinkV1 failure,
    const TembeamCudaResidentPlaneV1* geometry_planes,
    std::size_t geometry_plane_count,
    const TembeamCudaResidentApertureV2* apertures,
    std::size_t aperture_count,
    const TembeamCudaResidentTrackingDomainV2* domains,
    std::size_t domain_count, std::uint64_t geometry_step_base,
    TembeamCudaResidentGeometryEventV2* geometry_events,
    std::size_t geometry_event_capacity,
    TembeamCudaResidentGeometryParticleStatusV2* geometry_statuses,
    ResidentApertureCountersV2* geometry_counters,
    double diagnostic_mass, const double* initial_kinetic_energy_j,
    double* maximum_relative_energy_drift) {
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t index =
             static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < particle_count; index += stride) {
        push_v3_f32_impl<HIGUERA_CARY, RECORD_GEOMETRY>(
            index,
            x, y, z, px, py,
            pz, particle_count, opcodes, opcode_count, uniforms,
            glasers, gaps, multipoles, maps, map_axes,
            map_fields, charge, mass, dt, step_count,
            work, failure, geometry_planes, geometry_plane_count, apertures,
            aperture_count, domains, domain_count, geometry_step_base, geometry_events,
            geometry_event_capacity, geometry_statuses, geometry_counters, diagnostic_mass, initial_kinetic_energy_j,
            maximum_relative_energy_drift);
        if (particle_count - index <= stride) break;
    }
}

cudaError_t launch_f64(
    int integrator, int mixed, dim3 blocks, double* x, double* y, double* z,
    double* px, double* py, double* pz, std::size_t particle_count,
    const StaticOpcodeV2* opcodes, std::size_t opcode_count,
    const StaticUniformF64* uniforms, const StaticGlaserF64* glasers,
    const StaticGapF64* gaps, const StaticMultipoleF64* multipoles,
    double charge, double mass, double dt, unsigned int steps, double* work,
    StaticFailureSinkV1 failure) {
    if (integrator == 0 && mixed == 0)
        push_v2_f64<false, false><<<blocks, THREADS_PER_BLOCK>>>(
            x,y,z,px,py,pz,particle_count,opcodes,opcode_count,uniforms,glasers,
            gaps,multipoles,charge,mass,dt,steps,work,failure);
    else if (integrator == 1 && mixed == 0)
        push_v2_f64<true, false><<<blocks, THREADS_PER_BLOCK>>>(
            x,y,z,px,py,pz,particle_count,opcodes,opcode_count,uniforms,glasers,
            gaps,multipoles,charge,mass,dt,steps,work,failure);
    else if (integrator == 0 && mixed == 1)
        push_v2_f64<false, true><<<blocks, THREADS_PER_BLOCK>>>(
            x,y,z,px,py,pz,particle_count,opcodes,opcode_count,uniforms,glasers,
            gaps,multipoles,charge,mass,dt,steps,work,failure);
    else if (integrator == 1 && mixed == 1)
        push_v2_f64<true, true><<<blocks, THREADS_PER_BLOCK>>>(
            x,y,z,px,py,pz,particle_count,opcodes,opcode_count,uniforms,glasers,
            gaps,multipoles,charge,mass,dt,steps,work,failure);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

cudaError_t launch_f32(
    int integrator, dim3 blocks, float* x, float* y, float* z,
    float* px, float* py, float* pz, std::size_t particle_count,
    const StaticOpcodeV2* opcodes, std::size_t opcode_count,
    const StaticUniformF32* uniforms, const StaticGlaserF32* glasers,
    const StaticGapF32* gaps, const StaticMultipoleF32* multipoles,
    float charge, float mass, float dt, unsigned int steps, double* work,
    StaticFailureSinkV1 failure) {
    if (integrator == 0)
        push_v2_f32<false><<<blocks, THREADS_PER_BLOCK>>>(
            x,y,z,px,py,pz,particle_count,opcodes,opcode_count,uniforms,glasers,
            gaps,multipoles,charge,mass,dt,steps,work,failure);
    else if (integrator == 1)
        push_v2_f32<true><<<blocks, THREADS_PER_BLOCK>>>(
            x,y,z,px,py,pz,particle_count,opcodes,opcode_count,uniforms,glasers,
            gaps,multipoles,charge,mass,dt,steps,work,failure);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

cudaError_t launch_v3_f64(
    int integrator, int mixed, dim3 blocks, double* x, double* y, double* z,
    double* px, double* py, double* pz, std::size_t particle_count,
    const StaticOpcodeV2* opcodes, std::size_t opcode_count,
    const StaticUniformF64* uniforms, const StaticGlaserF64* glasers,
    const StaticGapF64* gaps, const StaticMultipoleF64* multipoles,
    const RectilinearMapV3* maps, const void* map_axes,
    const void* map_fields, double charge, double mass, double dt,
    unsigned int steps, double* work, StaticFailureSinkV1 failure) {
    if (integrator == 0 && mixed == 0)
        push_v3_f64<false, false, false, double><<<blocks, THREADS_PER_BLOCK>>>(
            x,y,z,px,py,pz,particle_count,opcodes,opcode_count,uniforms,glasers,
            gaps,multipoles,maps,static_cast<const double*>(map_axes),
            static_cast<const double*>(map_fields),charge,mass,dt,steps,work,
            failure,nullptr,0,nullptr,0,nullptr,0,0,nullptr,0,nullptr,
            nullptr,0.0,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,0);
    else if (integrator == 1 && mixed == 0)
        push_v3_f64<true, false, false, double><<<blocks, THREADS_PER_BLOCK>>>(
            x,y,z,px,py,pz,particle_count,opcodes,opcode_count,uniforms,glasers,
            gaps,multipoles,maps,static_cast<const double*>(map_axes),
            static_cast<const double*>(map_fields),charge,mass,dt,steps,work,
            failure,nullptr,0,nullptr,0,nullptr,0,0,nullptr,0,nullptr,
            nullptr,0.0,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,0);
    else if (integrator == 0 && mixed == 1)
        push_v3_f64<false, true, false, float><<<blocks, THREADS_PER_BLOCK>>>(
            x,y,z,px,py,pz,particle_count,opcodes,opcode_count,uniforms,glasers,
            gaps,multipoles,maps,static_cast<const float*>(map_axes),
            static_cast<const float*>(map_fields),charge,mass,dt,steps,work,
            failure,nullptr,0,nullptr,0,nullptr,0,0,nullptr,0,nullptr,
            nullptr,0.0,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,0);
    else if (integrator == 1 && mixed == 1)
        push_v3_f64<true, true, false, float><<<blocks, THREADS_PER_BLOCK>>>(
            x,y,z,px,py,pz,particle_count,opcodes,opcode_count,uniforms,glasers,
            gaps,multipoles,maps,static_cast<const float*>(map_axes),
            static_cast<const float*>(map_fields),charge,mass,dt,steps,work,
            failure,nullptr,0,nullptr,0,nullptr,0,0,nullptr,0,nullptr,
            nullptr,0.0,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,0);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

cudaError_t launch_v3_f64_coupled(
    int integrator, dim3 blocks, double* x, double* y, double* z,
    double* px, double* py, double* pz, std::size_t particle_count,
    const StaticOpcodeV2* opcodes, std::size_t opcode_count,
    const StaticUniformF64* uniforms, const StaticGlaserF64* glasers,
    const StaticGapF64* gaps, const StaticMultipoleF64* multipoles,
    const RectilinearMapV3* maps, const double* map_axes,
    const double* map_fields, double charge, double mass, double dt,
    double* work, unsigned long long* failure,
    const double* force_x, const double* force_y, const double* force_z,
    unsigned long long* direct_failure, std::uint64_t step) {
    if (integrator == 0)
        push_v3_f64<false, false, false, double>
            <<<blocks, THREADS_PER_BLOCK>>>(
                x,y,z,px,py,pz,particle_count,opcodes,opcode_count,uniforms,
                glasers,gaps,multipoles,maps,map_axes,map_fields,charge,mass,
                dt,1,work,failure,nullptr,0,nullptr,0,nullptr,0,0,nullptr,0,
                nullptr,nullptr,0.0,nullptr,nullptr,force_x,force_y,force_z,
                direct_failure,step);
    else if (integrator == 1)
        push_v3_f64<true, false, false, double>
            <<<blocks, THREADS_PER_BLOCK>>>(
                x,y,z,px,py,pz,particle_count,opcodes,opcode_count,uniforms,
                glasers,gaps,multipoles,maps,map_axes,map_fields,charge,mass,
                dt,1,work,failure,nullptr,0,nullptr,0,nullptr,0,0,nullptr,0,
                nullptr,nullptr,0.0,nullptr,nullptr,force_x,force_y,force_z,
                direct_failure,step);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

cudaError_t launch_v3_f64_coupled_full_width(
    int integrator, dim3 blocks, double* x, double* y, double* z,
    double* px, double* py, double* pz, std::size_t particle_count,
    const StaticOpcodeV2* opcodes, std::size_t opcode_count,
    const StaticUniformF64* uniforms, const StaticGlaserF64* glasers,
    const StaticGapF64* gaps, const StaticMultipoleF64* multipoles,
    const RectilinearMapV3* maps, const double* map_axes,
    const double* map_fields, double charge, double mass, double dt,
    double* work, TembeamStaticFailureCandidateV1* external_candidates,
    const double* force_x, const double* force_y, const double* force_z,
    TembeamCoulombFailureCandidateV1* direct_candidates,
    unsigned int* direct_any_failure, std::uint64_t step) {
    const StaticFailureSinkV1 failure(external_candidates, step);
    if (integrator == 0)
        push_v3_f64<false, false, false, double>
            <<<blocks, THREADS_PER_BLOCK>>>(
                x,y,z,px,py,pz,particle_count,opcodes,opcode_count,uniforms,
                glasers,gaps,multipoles,maps,map_axes,map_fields,charge,mass,
                dt,1,work,failure,nullptr,0,nullptr,0,nullptr,0,0,nullptr,0,
                nullptr,nullptr,0.0,nullptr,nullptr,force_x,force_y,force_z,
                nullptr,step,direct_candidates,direct_any_failure);
    else if (integrator == 1)
        push_v3_f64<true, false, false, double>
            <<<blocks, THREADS_PER_BLOCK>>>(
                x,y,z,px,py,pz,particle_count,opcodes,opcode_count,uniforms,
                glasers,gaps,multipoles,maps,map_axes,map_fields,charge,mass,
                dt,1,work,failure,nullptr,0,nullptr,0,nullptr,0,0,nullptr,0,
                nullptr,nullptr,0.0,nullptr,nullptr,force_x,force_y,force_z,
                nullptr,step,direct_candidates,direct_any_failure);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

cudaError_t launch_v3_f32(
    int integrator, dim3 blocks, float* x, float* y, float* z,
    float* px, float* py, float* pz, std::size_t particle_count,
    const StaticOpcodeV2* opcodes, std::size_t opcode_count,
    const StaticUniformF32* uniforms, const StaticGlaserF32* glasers,
    const StaticGapF32* gaps, const StaticMultipoleF32* multipoles,
    const RectilinearMapV3* maps, const float* map_axes,
    const float* map_fields, float charge, float mass, float dt,
    unsigned int steps, double* work, StaticFailureSinkV1 failure) {
    if (integrator == 0)
        push_v3_f32<false, false><<<blocks, THREADS_PER_BLOCK>>>(
            x,y,z,px,py,pz,particle_count,opcodes,opcode_count,uniforms,glasers,
            gaps,multipoles,maps,map_axes,map_fields,charge,mass,dt,steps,work,
            failure,nullptr,0,nullptr,0,nullptr,0,0,nullptr,0,nullptr,
            nullptr,0.0,nullptr,nullptr);
    else if (integrator == 1)
        push_v3_f32<true, false><<<blocks, THREADS_PER_BLOCK>>>(
            x,y,z,px,py,pz,particle_count,opcodes,opcode_count,uniforms,glasers,
            gaps,multipoles,maps,map_axes,map_fields,charge,mass,dt,steps,work,
            failure,nullptr,0,nullptr,0,nullptr,0,0,nullptr,0,nullptr,
            nullptr,0.0,nullptr,nullptr);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

cudaError_t launch_v3_f64_geometry(
    int integrator, int mixed, dim3 blocks, double* x, double* y, double* z,
    double* px, double* py, double* pz, std::size_t particle_count,
    const StaticOpcodeV2* opcodes, std::size_t opcode_count,
    const StaticUniformF64* uniforms, const StaticGlaserF64* glasers,
    const StaticGapF64* gaps, const StaticMultipoleF64* multipoles,
    const RectilinearMapV3* maps, const void* map_axes,
    const void* map_fields, double charge, double mass, double dt,
    unsigned int steps, double* work, StaticFailureSinkV1 failure,
    const TembeamCudaResidentPlaneV1* planes, std::size_t plane_count,
    const TembeamCudaResidentApertureV2* apertures,
    std::size_t aperture_count,
    const TembeamCudaResidentTrackingDomainV2* domains,
    std::size_t domain_count, std::uint64_t step_base,
    TembeamCudaResidentGeometryEventV2* events,
    std::size_t event_capacity,
    TembeamCudaResidentGeometryParticleStatusV2* statuses,
    ResidentApertureCountersV2* counters, double diagnostic_mass,
    const double* initial_kinetic_energy_j,
    double* maximum_relative_energy_drift) {
#define TEMBEAM_LAUNCH_V3_F64_GEOMETRY(hc, quantized, map_real, axes, fields) \
    push_v3_f64<hc, quantized, true, map_real>                            \
        <<<blocks, THREADS_PER_BLOCK>>>(                                  \
            x,y,z,px,py,pz,particle_count,opcodes,opcode_count,uniforms,   \
            glasers,gaps,multipoles,maps,axes,fields,charge,mass,dt,steps,\
            work,failure,planes,plane_count,apertures,aperture_count,      \
            domains,domain_count,step_base,events,event_capacity,statuses,\
            counters,diagnostic_mass,initial_kinetic_energy_j,             \
            maximum_relative_energy_drift,nullptr,nullptr,nullptr,nullptr,0)
    if (integrator == 0 && mixed == 0)
        TEMBEAM_LAUNCH_V3_F64_GEOMETRY(
            false, false, double, static_cast<const double*>(map_axes),
            static_cast<const double*>(map_fields));
    else if (integrator == 1 && mixed == 0)
        TEMBEAM_LAUNCH_V3_F64_GEOMETRY(
            true, false, double, static_cast<const double*>(map_axes),
            static_cast<const double*>(map_fields));
    else if (integrator == 0 && mixed == 1)
        TEMBEAM_LAUNCH_V3_F64_GEOMETRY(
            false, true, float, static_cast<const float*>(map_axes),
            static_cast<const float*>(map_fields));
    else if (integrator == 1 && mixed == 1)
        TEMBEAM_LAUNCH_V3_F64_GEOMETRY(
            true, true, float, static_cast<const float*>(map_axes),
            static_cast<const float*>(map_fields));
    else return cudaErrorInvalidValue;
#undef TEMBEAM_LAUNCH_V3_F64_GEOMETRY
    return cudaGetLastError();
}

cudaError_t launch_v3_f32_geometry(
    int integrator, dim3 blocks, float* x, float* y, float* z,
    float* px, float* py, float* pz, std::size_t particle_count,
    const StaticOpcodeV2* opcodes, std::size_t opcode_count,
    const StaticUniformF32* uniforms, const StaticGlaserF32* glasers,
    const StaticGapF32* gaps, const StaticMultipoleF32* multipoles,
    const RectilinearMapV3* maps, const float* map_axes,
    const float* map_fields, float charge, float mass, float dt,
    unsigned int steps, double* work, StaticFailureSinkV1 failure,
    const TembeamCudaResidentPlaneV1* planes, std::size_t plane_count,
    const TembeamCudaResidentApertureV2* apertures,
    std::size_t aperture_count,
    const TembeamCudaResidentTrackingDomainV2* domains,
    std::size_t domain_count, std::uint64_t step_base,
    TembeamCudaResidentGeometryEventV2* events,
    std::size_t event_capacity,
    TembeamCudaResidentGeometryParticleStatusV2* statuses,
    ResidentApertureCountersV2* counters, double diagnostic_mass,
    const double* initial_kinetic_energy_j,
    double* maximum_relative_energy_drift) {
    if (integrator == 0)
        push_v3_f32<false, true><<<blocks, THREADS_PER_BLOCK>>>(
            x,y,z,px,py,pz,particle_count,opcodes,opcode_count,uniforms,
            glasers,gaps,multipoles,maps,map_axes,map_fields,charge,mass,dt,
            steps,work,failure,planes,plane_count,apertures,aperture_count,
            domains,domain_count,step_base,events,event_capacity,statuses,
            counters,diagnostic_mass,initial_kinetic_energy_j,
            maximum_relative_energy_drift);
    else if (integrator == 1)
        push_v3_f32<true, true><<<blocks, THREADS_PER_BLOCK>>>(
            x,y,z,px,py,pz,particle_count,opcodes,opcode_count,uniforms,
            glasers,gaps,multipoles,maps,map_axes,map_fields,charge,mass,dt,
            steps,work,failure,planes,plane_count,apertures,aperture_count,
            domains,domain_count,step_base,events,event_capacity,statuses,
            counters,diagnostic_mass,initial_kinetic_energy_j,
            maximum_relative_energy_drift);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

cudaError_t launch_f64_events(
    int integrator, int mixed, dim3 blocks, double* x, double* y, double* z,
    double* px, double* py, double* pz, std::size_t particle_count,
    const StaticOpcodeV2* opcodes, std::size_t opcode_count,
    const StaticUniformF64* uniforms, const StaticGlaserF64* glasers,
    const StaticGapF64* gaps, const StaticMultipoleF64* multipoles,
    double charge, double mass, double dt, unsigned int steps, double* work,
    StaticFailureSinkV1 failure,
    const TembeamCudaResidentPlaneV1* planes, std::size_t plane_count,
    std::uint64_t step_base, TembeamCudaResidentPlaneEventV1* events,
    std::size_t event_capacity, ResidentEventCountersV1* counters) {
    if (integrator == 0 && mixed == 0)
        push_v2_f64_events<false, false><<<blocks, THREADS_PER_BLOCK>>>(
            x,y,z,px,py,pz,particle_count,opcodes,opcode_count,uniforms,glasers,
            gaps,multipoles,charge,mass,dt,steps,work,failure,
            planes,plane_count,step_base,events,event_capacity,counters);
    else if (integrator == 1 && mixed == 0)
        push_v2_f64_events<true, false><<<blocks, THREADS_PER_BLOCK>>>(
            x,y,z,px,py,pz,particle_count,opcodes,opcode_count,uniforms,glasers,
            gaps,multipoles,charge,mass,dt,steps,work,failure,
            planes,plane_count,step_base,events,event_capacity,counters);
    else if (integrator == 0 && mixed == 1)
        push_v2_f64_events<false, true><<<blocks, THREADS_PER_BLOCK>>>(
            x,y,z,px,py,pz,particle_count,opcodes,opcode_count,uniforms,glasers,
            gaps,multipoles,charge,mass,dt,steps,work,failure,
            planes,plane_count,step_base,events,event_capacity,counters);
    else if (integrator == 1 && mixed == 1)
        push_v2_f64_events<true, true><<<blocks, THREADS_PER_BLOCK>>>(
            x,y,z,px,py,pz,particle_count,opcodes,opcode_count,uniforms,glasers,
            gaps,multipoles,charge,mass,dt,steps,work,failure,
            planes,plane_count,step_base,events,event_capacity,counters);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

cudaError_t launch_f32_events(
    int integrator, dim3 blocks, float* x, float* y, float* z,
    float* px, float* py, float* pz, std::size_t particle_count,
    const StaticOpcodeV2* opcodes, std::size_t opcode_count,
    const StaticUniformF32* uniforms, const StaticGlaserF32* glasers,
    const StaticGapF32* gaps, const StaticMultipoleF32* multipoles,
    float charge, float mass, float dt, unsigned int steps, double* work,
    StaticFailureSinkV1 failure,
    const TembeamCudaResidentPlaneV1* planes, std::size_t plane_count,
    std::uint64_t step_base, TembeamCudaResidentPlaneEventV1* events,
    std::size_t event_capacity, ResidentEventCountersV1* counters) {
    if (integrator == 0)
        push_v2_f32_events<false><<<blocks, THREADS_PER_BLOCK>>>(
            x,y,z,px,py,pz,particle_count,opcodes,opcode_count,uniforms,glasers,
            gaps,multipoles,charge,mass,dt,steps,work,failure,
            planes,plane_count,step_base,events,event_capacity,counters);
    else if (integrator == 1)
        push_v2_f32_events<true><<<blocks, THREADS_PER_BLOCK>>>(
            x,y,z,px,py,pz,particle_count,opcodes,opcode_count,uniforms,glasers,
            gaps,multipoles,charge,mass,dt,steps,work,failure,
            planes,plane_count,step_base,events,event_capacity,counters);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

cudaError_t launch_f64_apertures(
    int integrator, int mixed, dim3 blocks, double* x, double* y, double* z,
    double* px, double* py, double* pz, std::size_t particle_count,
    const StaticOpcodeV2* opcodes, std::size_t opcode_count,
    const StaticUniformF64* uniforms, const StaticGlaserF64* glasers,
    const StaticGapF64* gaps, const StaticMultipoleF64* multipoles,
    double charge, double mass, double dt, unsigned int steps, double* work,
    StaticFailureSinkV1 failure,
    const TembeamCudaResidentPlaneV1* planes, std::size_t plane_count,
    const TembeamCudaResidentApertureV2* apertures,
    std::size_t aperture_count,
    const TembeamCudaResidentTrackingDomainV2* domains,
    std::size_t domain_count, std::uint64_t step_base,
    TembeamCudaResidentGeometryEventV2* events,
    std::size_t event_capacity,
    TembeamCudaResidentGeometryParticleStatusV2* statuses,
    ResidentApertureCountersV2* counters,
    double diagnostic_mass, const double* initial_kinetic_energy_j,
    double* maximum_relative_energy_drift) {
    if (integrator == 0 && mixed == 0)
        push_v2_f64_apertures<false, false><<<blocks, THREADS_PER_BLOCK>>>(
            x,y,z,px,py,pz,particle_count,opcodes,opcode_count,uniforms,glasers,
            gaps,multipoles,charge,mass,dt,steps,work,failure,planes,
            plane_count,apertures,aperture_count,domains,domain_count,
            step_base,events,event_capacity,statuses,counters,
            diagnostic_mass,initial_kinetic_energy_j,
            maximum_relative_energy_drift);
    else if (integrator == 1 && mixed == 0)
        push_v2_f64_apertures<true, false><<<blocks, THREADS_PER_BLOCK>>>(
            x,y,z,px,py,pz,particle_count,opcodes,opcode_count,uniforms,glasers,
            gaps,multipoles,charge,mass,dt,steps,work,failure,planes,
            plane_count,apertures,aperture_count,domains,domain_count,
            step_base,events,event_capacity,statuses,counters,
            diagnostic_mass,initial_kinetic_energy_j,
            maximum_relative_energy_drift);
    else if (integrator == 0 && mixed == 1)
        push_v2_f64_apertures<false, true><<<blocks, THREADS_PER_BLOCK>>>(
            x,y,z,px,py,pz,particle_count,opcodes,opcode_count,uniforms,glasers,
            gaps,multipoles,charge,mass,dt,steps,work,failure,planes,
            plane_count,apertures,aperture_count,domains,domain_count,
            step_base,events,event_capacity,statuses,counters,
            diagnostic_mass,initial_kinetic_energy_j,
            maximum_relative_energy_drift);
    else if (integrator == 1 && mixed == 1)
        push_v2_f64_apertures<true, true><<<blocks, THREADS_PER_BLOCK>>>(
            x,y,z,px,py,pz,particle_count,opcodes,opcode_count,uniforms,glasers,
            gaps,multipoles,charge,mass,dt,steps,work,failure,planes,
            plane_count,apertures,aperture_count,domains,domain_count,
            step_base,events,event_capacity,statuses,counters,
            diagnostic_mass,initial_kinetic_energy_j,
            maximum_relative_energy_drift);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

cudaError_t launch_f32_apertures(
    int integrator, dim3 blocks, float* x, float* y, float* z,
    float* px, float* py, float* pz, std::size_t particle_count,
    const StaticOpcodeV2* opcodes, std::size_t opcode_count,
    const StaticUniformF32* uniforms, const StaticGlaserF32* glasers,
    const StaticGapF32* gaps, const StaticMultipoleF32* multipoles,
    float charge, float mass, float dt, unsigned int steps, double* work,
    StaticFailureSinkV1 failure,
    const TembeamCudaResidentPlaneV1* planes, std::size_t plane_count,
    const TembeamCudaResidentApertureV2* apertures,
    std::size_t aperture_count,
    const TembeamCudaResidentTrackingDomainV2* domains,
    std::size_t domain_count, std::uint64_t step_base,
    TembeamCudaResidentGeometryEventV2* events,
    std::size_t event_capacity,
    TembeamCudaResidentGeometryParticleStatusV2* statuses,
    ResidentApertureCountersV2* counters,
    double diagnostic_mass, const double* initial_kinetic_energy_j,
    double* maximum_relative_energy_drift) {
    if (integrator == 0)
        push_v2_f32_apertures<false><<<blocks, THREADS_PER_BLOCK>>>(
            x,y,z,px,py,pz,particle_count,opcodes,opcode_count,uniforms,glasers,
            gaps,multipoles,charge,mass,dt,steps,work,failure,planes,
            plane_count,apertures,aperture_count,domains,domain_count,
            step_base,events,event_capacity,statuses,counters,
            diagnostic_mass,initial_kinetic_energy_j,
            maximum_relative_energy_drift);
    else if (integrator == 1)
        push_v2_f32_apertures<true><<<blocks, THREADS_PER_BLOCK>>>(
            x,y,z,px,py,pz,particle_count,opcodes,opcode_count,uniforms,glasers,
            gaps,multipoles,charge,mass,dt,steps,work,failure,planes,
            plane_count,apertures,aperture_count,domains,domain_count,
            step_base,events,event_capacity,statuses,counters,
            diagnostic_mass,initial_kinetic_energy_j,
            maximum_relative_energy_drift);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

template <typename State>
__device__ __forceinline__ void initialize_resident_geometry_v2_impl(
    std::size_t particle,     const State* x, const State* y, const State* z,
    const State* px, const State* py, const State* pz,
    std::size_t particle_count,
    const TembeamCudaResidentPlaneV1* planes, std::size_t plane_count,
    const TembeamCudaResidentApertureV2* apertures,
    std::size_t aperture_count,
    const TembeamCudaResidentTrackingDomainV2* domains,
    std::size_t domain_count,
    TembeamCudaResidentGeometryEventV2* events,
    std::size_t event_capacity,
    TembeamCudaResidentGeometryParticleStatusV2* statuses,
    ResidentApertureCountersV2* counters,
    StaticFailureSinkV1 failure, double diagnostic_mass,
    double* initial_kinetic_energy_j,
    double* maximum_relative_energy_drift) {
    if (maximum_relative_energy_drift != nullptr) {
        initial_kinetic_energy_j[particle] = kinetic_energy_j(
            px[particle], py[particle], pz[particle], diagnostic_mass);
        maximum_relative_energy_drift[particle] = 0.0;
    }
    TembeamCudaResidentGeometryParticleStatusV2 initial_status{};
    initial_status.terminal_kind = UINT_MAX;
    initial_status.descriptor_index = NO_FAILURE;
    initial_status.step_index = NO_FAILURE;
    statuses[particle] = initial_status;
    const double position[3] = {
        static_cast<double>(x[particle]), static_cast<double>(y[particle]),
        static_cast<double>(z[particle])};
    const double momentum[3] = {
        static_cast<double>(px[particle]), static_cast<double>(py[particle]),
        static_cast<double>(pz[particle])};
    std::size_t first_blocked_aperture = SIZE_MAX;
    std::size_t first_exterior_domain = SIZE_MAX;
    bool event_failed = false;
    for (std::size_t plane_index = 0; plane_index < plane_count;
         ++plane_index) {
        const TembeamCudaResidentPlaneV1 plane = planes[plane_index];
        const double distance = resident_plane_dot(
            plane.normal, position[0], position[1], position[2],
            plane.origin);
        const double local_u = resident_plane_dot(
            plane.tangent_u, position[0], position[1], position[2],
            plane.origin);
        const double local_v = resident_plane_dot(
            plane.tangent_v, position[0], position[1], position[2],
            plane.origin);
        if (!(isfinite(distance) && isfinite(local_u) && isfinite(local_v))) {
            record_resident_aperture_failure(failure, counters, particle, 0);
            event_failed = true;
            continue;
        }
        if (distance != 0.0 || fabs(local_u) > plane.half_extent[0] ||
            fabs(local_v) > plane.half_extent[1]) continue;
        const double momentum_normal = plane.normal[0] * momentum[0] +
            plane.normal[1] * momentum[1] + plane.normal[2] * momentum[2];
        if (!isfinite(momentum_normal)) {
            record_resident_aperture_failure(failure, counters, particle, 0);
            event_failed = true;
            continue;
        }
        TembeamCudaResidentGeometryEventV2 event{};
        event.particle_index = static_cast<std::uint64_t>(particle);
        event.descriptor_index = static_cast<std::uint64_t>(plane_index);
        event.step_index = NO_FAILURE;
        event.kind = 0U;
        event.localization = 0U;
        event.direction = momentum_normal > 0.0 ? 1 :
            (momentum_normal < 0.0 ? -1 : 0);
        event.outcome = 0U;
        for (unsigned int axis = 0; axis < 3; ++axis) {
            event.position[axis] = position[axis];
            event.momentum[axis] = momentum[axis];
        }
        event.local_position[0] = local_u;
        event.local_position[1] = local_v;
        event.local_position[2] = distance;
        if (!append_resident_geometry_event_v2(
                event, 0, particle, events, event_capacity, counters,
                failure)) event_failed = true;
    }
    for (std::size_t aperture_index = 0; aperture_index < aperture_count;
         ++aperture_index) {
        const TembeamCudaResidentApertureV2 aperture =
            apertures[aperture_index];
        const double distance = resident_plane_dot(
            aperture.normal, position[0], position[1], position[2],
            aperture.origin);
        if (!isfinite(distance)) {
            record_resident_aperture_failure(failure, counters, particle, 0);
            event_failed = true;
            continue;
        }
        if (distance != 0.0) continue;
        const double local_u = resident_plane_dot(
            aperture.tangent_u, position[0], position[1], position[2],
            aperture.origin);
        const double local_v = resident_plane_dot(
            aperture.tangent_v, position[0], position[1], position[2],
            aperture.origin);
        const double momentum_normal = aperture.normal[0] * momentum[0] +
            aperture.normal[1] * momentum[1] +
            aperture.normal[2] * momentum[2];
        if (!(isfinite(local_u) && isfinite(local_v) &&
              isfinite(momentum_normal))) {
            record_resident_aperture_failure(failure, counters, particle, 0);
            event_failed = true;
            continue;
        }
        const bool blocked = !resident_aperture_opening_contains_v2(
            aperture, local_u, local_v);
        if (blocked && first_blocked_aperture == SIZE_MAX)
            first_blocked_aperture = aperture_index;
        TembeamCudaResidentGeometryEventV2 event{};
        event.particle_index = static_cast<std::uint64_t>(particle);
        event.descriptor_index = static_cast<std::uint64_t>(aperture_index);
        event.step_index = NO_FAILURE;
        event.kind = 1U;
        event.localization = 0U;
        event.direction = momentum_normal > 0.0 ? 1 :
            (momentum_normal < 0.0 ? -1 : 0);
        event.outcome = blocked ? 1U : 0U;
        event.policy = aperture.policy;
        event.fraction = 0.0;
        for (unsigned int axis = 0; axis < 3; ++axis) {
            event.position[axis] = position[axis];
            event.momentum[axis] = momentum[axis];
        }
        event.local_position[0] = local_u;
        event.local_position[1] = local_v;
        event.local_position[2] = distance;
        if (!append_resident_geometry_event_v2(
                event, 0, particle, events, event_capacity, counters,
                failure)) event_failed = true;
    }
    for (std::size_t domain_index = 0; domain_index < domain_count;
         ++domain_index) {
        const TembeamCudaResidentTrackingDomainV2 domain =
            domains[domain_index];
        if (resident_domain_contains_closed_v2(
                domain, position[0], position[1], position[2])) continue;
        if (first_exterior_domain == SIZE_MAX)
            first_exterior_domain = domain_index;
        TembeamCudaResidentGeometryEventV2 event{};
        event.particle_index = static_cast<std::uint64_t>(particle);
        event.descriptor_index = static_cast<std::uint64_t>(domain_index);
        event.step_index = NO_FAILURE;
        event.kind = 2U;
        event.localization = 0U;
        event.outcome = 2U;
        event.policy = domain.policy;
        for (unsigned int axis = 0; axis < 3; ++axis) {
            event.position[axis] = position[axis];
            event.momentum[axis] = momentum[axis];
            event.local_position[axis] = position[axis];
        }
        if (!append_resident_geometry_event_v2(
                event, 0, particle, events, event_capacity, counters,
                failure)) event_failed = true;
    }
    if (event_failed || (first_blocked_aperture == SIZE_MAX &&
                         first_exterior_domain == SIZE_MAX)) return;
    TembeamCudaResidentGeometryParticleStatusV2 status{};
    status.status = first_blocked_aperture != SIZE_MAX ? 1U : 2U;
    status.terminal_kind = first_blocked_aperture != SIZE_MAX ? 1U : 2U;
    status.descriptor_index = static_cast<std::uint64_t>(
        first_blocked_aperture != SIZE_MAX ? first_blocked_aperture :
        first_exterior_domain);
    status.step_index = NO_FAILURE;
    status.fraction = 0.0;
    statuses[particle] = status;
    atomicAdd(&counters->active_count, ULLONG_MAX);
    if (first_blocked_aperture != SIZE_MAX)
        atomicAdd(&counters->absorbed_count, 1ULL);
    else
        atomicAdd(&counters->exited_count, 1ULL);
}

template <typename State>
__global__ void initialize_resident_geometry_v2(
    const State* x, const State* y, const State* z,
    const State* px, const State* py, const State* pz,
    std::size_t particle_count,
    const TembeamCudaResidentPlaneV1* planes, std::size_t plane_count,
    const TembeamCudaResidentApertureV2* apertures,
    std::size_t aperture_count,
    const TembeamCudaResidentTrackingDomainV2* domains,
    std::size_t domain_count,
    TembeamCudaResidentGeometryEventV2* events,
    std::size_t event_capacity,
    TembeamCudaResidentGeometryParticleStatusV2* statuses,
    ResidentApertureCountersV2* counters,
    StaticFailureSinkV1 failure, double diagnostic_mass,
    double* initial_kinetic_energy_j,
    double* maximum_relative_energy_drift) {
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t particle =
             static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         particle < particle_count; particle += stride) {
        initialize_resident_geometry_v2_impl<State>(
            particle,
            x, y, z, px, py,
            pz, particle_count, planes, plane_count, apertures,
            aperture_count, domains, domain_count, events, event_capacity,
            statuses, counters, failure, diagnostic_mass, initial_kinetic_energy_j,
            maximum_relative_energy_drift);
        if (particle_count - particle <= stride) break;
    }
}

template <typename T>
bool pointer_count_valid(const T* pointer, std::size_t count) {
    return count == 0 ? pointer == nullptr : pointer != nullptr;
}

bool validate_opcodes(const StaticOpcodeV2* opcodes, std::size_t count,
                      std::size_t uniforms, std::size_t glasers,
                      std::size_t gaps, std::size_t multipoles) {
    if (opcodes == nullptr || count == 0 || count > OPCODE_MASK) return false;
    for (std::size_t i = 0; i < count; ++i) {
        const StaticOpcodeV2 op = opcodes[i];
        if ((op.kind == KIND_UNIFORM && op.typed_index >= uniforms) ||
            (op.kind == KIND_GLASER && op.typed_index >= glasers) ||
            (op.kind == KIND_GAP && op.typed_index >= gaps) ||
            (op.kind == KIND_MULTIPOLE && op.typed_index >= multipoles) ||
            op.kind > KIND_MULTIPOLE) return false;
    }
    return true;
}

bool validate_opcodes_v3(
    const StaticOpcodeV2* opcodes, std::size_t count,
    std::size_t uniforms, std::size_t glasers, std::size_t gaps,
    std::size_t multipoles, std::size_t maps) {
    if (opcodes == nullptr || count == 0 || count > OPCODE_MASK) return false;
    std::size_t expected[5]={0,0,0,0,0};
    for (std::size_t i=0; i<count; ++i) {
        const StaticOpcodeV2 op=opcodes[i];
        if ((op.kind==KIND_UNIFORM && op.typed_index>=uniforms) ||
            (op.kind==KIND_GLASER && op.typed_index>=glasers) ||
            (op.kind==KIND_GAP && op.typed_index>=gaps) ||
            (op.kind==KIND_MULTIPOLE && op.typed_index>=multipoles) ||
            (op.kind==KIND_RECTILINEAR_MAP && op.typed_index>=maps) ||
            op.kind>KIND_RECTILINEAR_MAP) return false;
        if (op.typed_index!=expected[op.kind]) return false;
        ++expected[op.kind];
    }
    return expected[KIND_UNIFORM]==uniforms &&
        expected[KIND_GLASER]==glasers && expected[KIND_GAP]==gaps &&
        expected[KIND_MULTIPOLE]==multipoles &&
        expected[KIND_RECTILINEAR_MAP]==maps;
}

template <typename MapReal>
bool validate_maps_v3(
    const RectilinearMapV3* maps, std::size_t map_count,
    const MapReal* axes, std::size_t axis_count,
    const MapReal* fields, std::size_t field_count) {
    if (map_count>65535) return false;
    if (!pointer_count_valid(maps,map_count) ||
        !pointer_count_valid(axes,axis_count) ||
        !pointer_count_valid(fields,field_count)) return false;
    if (map_count==0)
        return axis_count==0 && field_count==0;
    std::size_t expected_axis=0;
    std::size_t expected_field=0;
    for (std::size_t map_index=0; map_index<map_count; ++map_index) {
        const RectilinearMapV3& map=maps[map_index];
        if (map.reserved_zero!=0 || map.out_of_bounds_policy>2 ||
            map.nx<2 || map.ny<2 || map.nz<2 ||
            map.nx>SIZE_MAX || map.ny>SIZE_MAX || map.nz>SIZE_MAX ||
            map.x_offset!=expected_axis) return false;
        const std::size_t nx=static_cast<std::size_t>(map.nx);
        const std::size_t ny=static_cast<std::size_t>(map.ny);
        const std::size_t nz=static_cast<std::size_t>(map.nz);
        if (expected_axis>SIZE_MAX-nx) return false;
        expected_axis+=nx;
        if (map.y_offset!=expected_axis || expected_axis>SIZE_MAX-ny)
            return false;
        expected_axis+=ny;
        if (map.z_offset!=expected_axis || expected_axis>SIZE_MAX-nz)
            return false;
        expected_axis+=nz;
        if (nx>SIZE_MAX/ny || nx*ny>SIZE_MAX/nz) return false;
        const std::size_t nodes=nx*ny*nz;
        if (nodes>SIZE_MAX/6 || expected_field>SIZE_MAX-6*nodes ||
            map.field_offset!=expected_field) return false;
        expected_field+=6*nodes;
        for (unsigned int bound=0; bound<6; ++bound)
            if (!isfinite(map.bounds[bound])) return false;
        if (!(map.bounds[0]<map.bounds[1] &&
              map.bounds[2]<map.bounds[3] &&
              map.bounds[4]<map.bounds[5])) return false;
        const std::size_t offsets[3]={
            static_cast<std::size_t>(map.x_offset),
            static_cast<std::size_t>(map.y_offset),
            static_cast<std::size_t>(map.z_offset)};
        const std::size_t counts[3]={nx,ny,nz};
        for (unsigned int axis=0; axis<3; ++axis) {
            const MapReal* values=axes+offsets[axis];
            for (std::size_t coordinate=0; coordinate<counts[axis];
                 ++coordinate) {
                if (!isfinite(static_cast<double>(values[coordinate])) ||
                    (coordinate>0 &&
                     !(values[coordinate-1]<values[coordinate]))) return false;
            }
        }
        for (std::size_t scalar=static_cast<std::size_t>(map.field_offset);
             scalar<expected_field; ++scalar)
            if (!isfinite(static_cast<double>(fields[scalar]))) return false;
    }
    if (expected_axis!=axis_count || expected_field!=field_count) return false;
    const std::size_t scalar_count=axis_count+field_count;
    if (scalar_count<axis_count || scalar_count>SIZE_MAX/sizeof(MapReal) ||
        map_count>SIZE_MAX/sizeof(RectilinearMapV3)) return false;
    const std::size_t scalar_bytes=scalar_count*sizeof(MapReal);
    const std::size_t descriptor_bytes=map_count*sizeof(RectilinearMapV3);
    return descriptor_bytes<=static_cast<std::size_t>(1ULL<<30) &&
        scalar_bytes<=static_cast<std::size_t>(1ULL<<30)-descriptor_bytes;
}

bool validate_program_view(const StaticProgramV3F64View* program,
                           int mixed_fields) {
    if (program==nullptr || (mixed_fields!=0 && mixed_fields!=1) ||
        !pointer_count_valid(program->uniforms,program->uniform_count) ||
        !pointer_count_valid(program->glasers,program->glaser_count) ||
        !pointer_count_valid(program->gaps,program->gap_count) ||
        !pointer_count_valid(program->multipoles,program->multipole_count) ||
        !validate_opcodes_v3(program->opcodes,program->opcode_count,
            program->uniform_count,program->glaser_count,program->gap_count,
            program->multipole_count,program->map_count) ||
        program->opcode_count>SIZE_MAX/sizeof(StaticOpcodeV2) ||
        program->uniform_count>SIZE_MAX/sizeof(StaticUniformF64) ||
        program->glaser_count>SIZE_MAX/sizeof(StaticGlaserF64) ||
        program->gap_count>SIZE_MAX/sizeof(StaticGapF64) ||
        program->multipole_count>SIZE_MAX/sizeof(StaticMultipoleF64))
        return false;
    if (mixed_fields==0)
        return validate_maps_v3(program->maps,program->map_count,
            static_cast<const double*>(program->map_axes),
            program->map_axis_scalar_count,
            static_cast<const double*>(program->map_fields),
            program->map_field_scalar_count);
    return validate_maps_v3(program->maps,program->map_count,
        static_cast<const float*>(program->map_axes),
        program->map_axis_scalar_count,
        static_cast<const float*>(program->map_fields),
        program->map_field_scalar_count);
}

bool validate_program_view(const StaticProgramV3F32View* program) {
    return program!=nullptr &&
        pointer_count_valid(program->uniforms,program->uniform_count) &&
        pointer_count_valid(program->glasers,program->glaser_count) &&
        pointer_count_valid(program->gaps,program->gap_count) &&
        pointer_count_valid(program->multipoles,program->multipole_count) &&
        validate_opcodes_v3(program->opcodes,program->opcode_count,
            program->uniform_count,program->glaser_count,program->gap_count,
            program->multipole_count,program->map_count) &&
        program->opcode_count<=SIZE_MAX/sizeof(StaticOpcodeV2) &&
        program->uniform_count<=SIZE_MAX/sizeof(StaticUniformF32) &&
        program->glaser_count<=SIZE_MAX/sizeof(StaticGlaserF32) &&
        program->gap_count<=SIZE_MAX/sizeof(StaticGapF32) &&
        program->multipole_count<=SIZE_MAX/sizeof(StaticMultipoleF32) &&
        validate_maps_v3(program->maps,program->map_count,program->map_axes,
            program->map_axis_scalar_count,program->map_fields,
            program->map_field_scalar_count);
}

void decode_failure(std::uint64_t key, std::uint64_t completed_steps,
                    std::uint64_t* particle, std::uint64_t* step,
                    std::uint64_t* opcode, std::uint32_t* stage) {
    *particle = key >> 32;
    *step = completed_steps + ((key >> 22) & 0x3ffULL);
    *stage = static_cast<std::uint32_t>((key >> 20) & 0x3ULL);
    *opcode = key & OPCODE_MASK;
}



cudaError_t static_launch_blocks(std::size_t particle_count, dim3* blocks) {
    if (particle_count == 0 || blocks == nullptr) return cudaErrorInvalidValue;
    int device = 0;
    cudaError_t error = cudaGetDevice(&device);
    if (error != cudaSuccess) return error;
    int maximum_grid_x = 0;
    error = cudaDeviceGetAttribute(
        &maximum_grid_x, cudaDevAttrMaxGridDimX, device);
    if (error != cudaSuccess) return error;
    if (maximum_grid_x <= 0) return cudaErrorInvalidConfiguration;
    const std::size_t bounded = tembeam_static_grid_blocks(
        particle_count, THREADS_PER_BLOCK,
        static_cast<unsigned int>(maximum_grid_x));
    *blocks = dim3(static_cast<unsigned int>(bounded));
    return cudaSuccess;
}

cudaError_t reset_static_failure_candidates(
    TembeamStaticFailureCandidateV1* candidates, std::size_t particle_count) {
    if (candidates == nullptr || particle_count == 0 ||
        particle_count >
            SIZE_MAX / sizeof(TembeamStaticFailureCandidateV1)) {
        return cudaErrorInvalidValue;
    }
    return cudaMemset(
        candidates, 0,
        particle_count * sizeof(TembeamStaticFailureCandidateV1));
}


cudaError_t download_static_failure(
    const TembeamStaticFailureCandidateV1* device_candidates,
    std::size_t particle_count, bool chronological,
    TembeamStaticFailureRecordV1* result,
    std::uint64_t* download_count = nullptr) {
    if (device_candidates == nullptr || particle_count == 0 || result == nullptr ||
        particle_count >
            SIZE_MAX / sizeof(TembeamStaticFailureCandidateV1)) {
        return cudaErrorInvalidValue;
    }
    *result = TembeamStaticFailureRecordV1{};
    std::uint32_t any_failure = 0;
    cudaError_t error = cudaMemcpy(
        &any_failure, &device_candidates[0].any_failure,
        sizeof(any_failure), cudaMemcpyDeviceToHost);
    if (error == cudaSuccess && download_count != nullptr) ++*download_count;
    if (error != cudaSuccess || any_failure == 0U) return error;
    // Bound only staging memory, never the number or width of particle IDs.
    const std::size_t staging_count =
        particle_count < TEMBEAM_STATIC_FAILURE_STAGING_COUNT ?
            particle_count : TEMBEAM_STATIC_FAILURE_STAGING_COUNT;
    TembeamStaticFailureCandidateV1* host_candidates =
        new (std::nothrow) TembeamStaticFailureCandidateV1[staging_count];
    if (host_candidates == nullptr) return cudaErrorMemoryAllocation;
    for (std::size_t base = 0; base < particle_count;) {
        const std::size_t count = particle_count - base < staging_count ?
            particle_count - base : staging_count;
        error = cudaMemcpy(
            host_candidates, device_candidates + base,
            count * sizeof(TembeamStaticFailureCandidateV1),
            cudaMemcpyDeviceToHost);
        if (error != cudaSuccess) break;
        if (download_count != nullptr) ++*download_count;
        for (std::size_t offset = 0; offset < count; ++offset) {
            const TembeamStaticFailureCandidateV1 candidate =
                host_candidates[offset];
            if (candidate.present == 0U) continue;
            if (candidate.present != 1U || candidate.kind > STATIC_FAILURE_EVENT ||
                candidate.stage > 3U || candidate.opcode_index > OPCODE_MASK) {
                error = cudaErrorInvalidValue;
                break;
            }
            const std::uint64_t particle = static_cast<std::uint64_t>(base + offset);
            if (tembeam_static_record_less(
                    candidate, particle, *result, chronological)) {
                result->present = 1U;
                result->kind = candidate.kind;
                result->stage = candidate.stage;
                result->reserved_zero = 0U;
                result->step_index = candidate.step_index;
                result->particle_index = particle;
                result->opcode_index = candidate.opcode_index;
            }
        }
        if (error != cudaSuccess) break;
        base += count;
    }
    if (error == cudaSuccess && result->present == 0U)
        error = cudaErrorInvalidValue;
    delete[] host_candidates;
    return error;
}

void export_static_failure(
    const TembeamStaticFailureRecordV1& failure,
    std::uint64_t step_base, std::uint64_t* particle,
    std::uint64_t* step, std::uint64_t* opcode, std::uint32_t* stage) {
    *particle = failure.particle_index;
    *step = step_base + failure.step_index;
    *opcode = failure.opcode_index;
    *stage = failure.kind == STATIC_FAILURE_OVERFLOW ? 4U : failure.stage;
}

}  // namespace

extern "C" int tembeam_cuda_run_static_program_v2_f64(
    int device_index, std::size_t particle_count,
    double* host_x, double* host_y, double* host_z,
    double* host_px, double* host_py, double* host_pz,
    const StaticProgramV2F64View* program, double charge, double mass,
    double dt, std::uint64_t step_count, double remainder_dt,
    int integrator, int mixed_fields, double* host_work,
    std::uint64_t* failure_particle, std::uint64_t* failure_step,
    std::uint64_t* failure_opcode, std::uint32_t* failure_stage) {
    if (particle_count == 0 || host_x == nullptr ||
        host_y == nullptr || host_z == nullptr || host_px == nullptr ||
        host_py == nullptr || host_pz == nullptr || host_work == nullptr ||
        program == nullptr || failure_particle == nullptr ||
        failure_step == nullptr || failure_opcode == nullptr ||
        failure_stage == nullptr || !isfinite(charge) || !isfinite(mass) ||
        !isfinite(dt) || !isfinite(remainder_dt) || mass == 0.0 || dt <= 0.0 ||
        remainder_dt < 0.0 || remainder_dt >= dt ||
        (integrator != 0 && integrator != 1) ||
        (mixed_fields != 0 && mixed_fields != 1) ||
        !pointer_count_valid(program->uniforms, program->uniform_count) ||
        !pointer_count_valid(program->glasers, program->glaser_count) ||
        !pointer_count_valid(program->gaps, program->gap_count) ||
        !pointer_count_valid(program->multipoles, program->multipole_count) ||
        !validate_opcodes(program->opcodes, program->opcode_count,
                          program->uniform_count, program->glaser_count,
                          program->gap_count, program->multipole_count)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (particle_count > SIZE_MAX / sizeof(double) ||
        particle_count >
            SIZE_MAX / sizeof(TembeamStaticFailureCandidateV1) ||
        program->opcode_count > SIZE_MAX / sizeof(StaticOpcodeV2) ||
        program->uniform_count > SIZE_MAX / sizeof(StaticUniformF64) ||
        program->glaser_count > SIZE_MAX / sizeof(StaticGlaserF64) ||
        program->gap_count > SIZE_MAX / sizeof(StaticGapF64) ||
        program->multipole_count > SIZE_MAX / sizeof(StaticMultipoleF64)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    *failure_particle = NO_FAILURE;
    *failure_step = NO_FAILURE;
    *failure_opcode = NO_FAILURE;
    *failure_stage = UINT_MAX;
    cudaError_t status = cudaSetDevice(device_index);
    if (status != cudaSuccess) return static_cast<int>(status);

    double *dx = nullptr, *dy = nullptr, *dz = nullptr;
    double *dpx = nullptr, *dpy = nullptr, *dpz = nullptr, *dwork = nullptr;
    StaticOpcodeV2* dopcodes = nullptr;
    StaticUniformF64* duniforms = nullptr;
    StaticGlaserF64* dglasers = nullptr;
    StaticGapF64* dgaps = nullptr;
    StaticMultipoleF64* dmultipoles = nullptr;
    TembeamStaticFailureCandidateV1* dfailure = nullptr;
    const std::size_t state_bytes = particle_count * sizeof(double);
    const std::size_t opcode_bytes = program->opcode_count * sizeof(StaticOpcodeV2);
    std::uint64_t completed_steps = 0;
    bool simulation_failed = false;

#define TEMBEAM_V2_CHECK(call) do { status = (call); if (status != cudaSuccess) goto cleanup_f64; } while (0)
    TEMBEAM_V2_CHECK(cudaMalloc(reinterpret_cast<void**>(&dx), state_bytes));
    TEMBEAM_V2_CHECK(cudaMalloc(reinterpret_cast<void**>(&dy), state_bytes));
    TEMBEAM_V2_CHECK(cudaMalloc(reinterpret_cast<void**>(&dz), state_bytes));
    TEMBEAM_V2_CHECK(cudaMalloc(reinterpret_cast<void**>(&dpx), state_bytes));
    TEMBEAM_V2_CHECK(cudaMalloc(reinterpret_cast<void**>(&dpy), state_bytes));
    TEMBEAM_V2_CHECK(cudaMalloc(reinterpret_cast<void**>(&dpz), state_bytes));
    TEMBEAM_V2_CHECK(cudaMalloc(reinterpret_cast<void**>(&dwork), state_bytes));
    TEMBEAM_V2_CHECK(cudaMalloc(reinterpret_cast<void**>(&dopcodes), opcode_bytes));
    TEMBEAM_V2_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&dfailure),
        particle_count * sizeof(TembeamStaticFailureCandidateV1)));
    if (program->uniform_count > 0)
        TEMBEAM_V2_CHECK(cudaMalloc(reinterpret_cast<void**>(&duniforms),
            program->uniform_count * sizeof(StaticUniformF64)));
    if (program->glaser_count > 0)
        TEMBEAM_V2_CHECK(cudaMalloc(reinterpret_cast<void**>(&dglasers),
            program->glaser_count * sizeof(StaticGlaserF64)));
    if (program->gap_count > 0)
        TEMBEAM_V2_CHECK(cudaMalloc(reinterpret_cast<void**>(&dgaps),
            program->gap_count * sizeof(StaticGapF64)));
    if (program->multipole_count > 0)
        TEMBEAM_V2_CHECK(cudaMalloc(reinterpret_cast<void**>(&dmultipoles),
            program->multipole_count * sizeof(StaticMultipoleF64)));

    TEMBEAM_V2_CHECK(cudaMemcpy(dx, host_x, state_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_V2_CHECK(cudaMemcpy(dy, host_y, state_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_V2_CHECK(cudaMemcpy(dz, host_z, state_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_V2_CHECK(cudaMemcpy(dpx, host_px, state_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_V2_CHECK(cudaMemcpy(dpy, host_py, state_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_V2_CHECK(cudaMemcpy(dpz, host_pz, state_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_V2_CHECK(cudaMemcpy(dwork, host_work, state_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_V2_CHECK(cudaMemcpy(dopcodes, program->opcodes, opcode_bytes,
                                 cudaMemcpyHostToDevice));
    if (program->uniform_count > 0)
        TEMBEAM_V2_CHECK(cudaMemcpy(duniforms, program->uniforms,
            program->uniform_count * sizeof(StaticUniformF64), cudaMemcpyHostToDevice));
    if (program->glaser_count > 0)
        TEMBEAM_V2_CHECK(cudaMemcpy(dglasers, program->glasers,
            program->glaser_count * sizeof(StaticGlaserF64), cudaMemcpyHostToDevice));
    if (program->gap_count > 0)
        TEMBEAM_V2_CHECK(cudaMemcpy(dgaps, program->gaps,
            program->gap_count * sizeof(StaticGapF64), cudaMemcpyHostToDevice));
    if (program->multipole_count > 0)
        TEMBEAM_V2_CHECK(cudaMemcpy(dmultipoles, program->multipoles,
            program->multipole_count * sizeof(StaticMultipoleF64), cudaMemcpyHostToDevice));

    {
        TEMBEAM_V2_CHECK(
            reset_static_failure_candidates(dfailure, particle_count));
        dim3 blocks;
        TEMBEAM_V2_CHECK(static_launch_blocks(particle_count, &blocks));
        std::uint64_t remaining = step_count;
        while (remaining > 0) {
            const unsigned int launch_steps = remaining > STEPS_PER_LAUNCH ?
                STEPS_PER_LAUNCH : static_cast<unsigned int>(remaining);
            status = launch_f64(integrator, mixed_fields, blocks,
                dx,dy,dz,dpx,dpy,dpz,particle_count,dopcodes,program->opcode_count,
                duniforms,dglasers,dgaps,dmultipoles,charge,mass,dt,launch_steps,
                dwork,dfailure);
            if (status != cudaSuccess) goto cleanup_f64;
            TembeamStaticFailureRecordV1 failure{};
            TEMBEAM_V2_CHECK(download_static_failure(
                dfailure, particle_count, false, &failure));
            if (failure.present != 0U) {
                export_static_failure(
                    failure, completed_steps, failure_particle, failure_step,
                    failure_opcode, failure_stage);
                simulation_failed = true; break;
            }
            completed_steps += launch_steps;
            remaining -= launch_steps;
        }
        if (!simulation_failed && remainder_dt > 0.0) {
            status = launch_f64(integrator, mixed_fields, blocks,
                dx,dy,dz,dpx,dpy,dpz,particle_count,dopcodes,program->opcode_count,
                duniforms,dglasers,dgaps,dmultipoles,charge,mass,remainder_dt,1,
                dwork,dfailure);
            if (status != cudaSuccess) goto cleanup_f64;
            TembeamStaticFailureRecordV1 failure{};
            TEMBEAM_V2_CHECK(download_static_failure(
                dfailure, particle_count, false, &failure));
            if (failure.present != 0U) {
                export_static_failure(
                    failure, completed_steps, failure_particle, failure_step,
                    failure_opcode, failure_stage);
                simulation_failed = true;
            }
        }
    }
    if (!simulation_failed) {
        TEMBEAM_V2_CHECK(cudaMemcpy(host_x, dx, state_bytes, cudaMemcpyDeviceToHost));
        TEMBEAM_V2_CHECK(cudaMemcpy(host_y, dy, state_bytes, cudaMemcpyDeviceToHost));
        TEMBEAM_V2_CHECK(cudaMemcpy(host_z, dz, state_bytes, cudaMemcpyDeviceToHost));
        TEMBEAM_V2_CHECK(cudaMemcpy(host_px, dpx, state_bytes, cudaMemcpyDeviceToHost));
        TEMBEAM_V2_CHECK(cudaMemcpy(host_py, dpy, state_bytes, cudaMemcpyDeviceToHost));
        TEMBEAM_V2_CHECK(cudaMemcpy(host_pz, dpz, state_bytes, cudaMemcpyDeviceToHost));
        TEMBEAM_V2_CHECK(cudaMemcpy(host_work, dwork, state_bytes, cudaMemcpyDeviceToHost));
    }

cleanup_f64:
    if (dfailure != nullptr) cudaFree(dfailure);
    if (dmultipoles != nullptr) cudaFree(dmultipoles);
    if (dgaps != nullptr) cudaFree(dgaps);
    if (dglasers != nullptr) cudaFree(dglasers);
    if (duniforms != nullptr) cudaFree(duniforms);
    if (dopcodes != nullptr) cudaFree(dopcodes);
    if (dwork != nullptr) cudaFree(dwork);
    if (dpz != nullptr) cudaFree(dpz);
    if (dpy != nullptr) cudaFree(dpy);
    if (dpx != nullptr) cudaFree(dpx);
    if (dz != nullptr) cudaFree(dz);
    if (dy != nullptr) cudaFree(dy);
    if (dx != nullptr) cudaFree(dx);
#undef TEMBEAM_V2_CHECK
    return static_cast<int>(status);
}

extern "C" int tembeam_cuda_run_static_program_v2_f32(
    int device_index, std::size_t particle_count,
    float* host_x, float* host_y, float* host_z,
    float* host_px, float* host_py, float* host_pz,
    const StaticProgramV2F32View* program, float charge, float mass,
    float dt, std::uint64_t step_count, float remainder_dt,
    int integrator, double* host_work,
    std::uint64_t* failure_particle, std::uint64_t* failure_step,
    std::uint64_t* failure_opcode, std::uint32_t* failure_stage) {
    if (particle_count == 0 || host_x == nullptr ||
        host_y == nullptr || host_z == nullptr || host_px == nullptr ||
        host_py == nullptr || host_pz == nullptr || host_work == nullptr ||
        program == nullptr || failure_particle == nullptr ||
        failure_step == nullptr || failure_opcode == nullptr ||
        failure_stage == nullptr || !isfinite(charge) || !isfinite(mass) ||
        !isfinite(dt) || !isfinite(remainder_dt) || mass == 0.0f || dt <= 0.0f ||
        remainder_dt < 0.0f || remainder_dt >= dt ||
        (integrator != 0 && integrator != 1) ||
        !pointer_count_valid(program->uniforms, program->uniform_count) ||
        !pointer_count_valid(program->glasers, program->glaser_count) ||
        !pointer_count_valid(program->gaps, program->gap_count) ||
        !pointer_count_valid(program->multipoles, program->multipole_count) ||
        !validate_opcodes(program->opcodes, program->opcode_count,
                          program->uniform_count, program->glaser_count,
                          program->gap_count, program->multipole_count)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (particle_count > SIZE_MAX / sizeof(float) ||
        particle_count > SIZE_MAX / sizeof(double) ||
        particle_count >
            SIZE_MAX / sizeof(TembeamStaticFailureCandidateV1) ||
        program->opcode_count > SIZE_MAX / sizeof(StaticOpcodeV2) ||
        program->uniform_count > SIZE_MAX / sizeof(StaticUniformF32) ||
        program->glaser_count > SIZE_MAX / sizeof(StaticGlaserF32) ||
        program->gap_count > SIZE_MAX / sizeof(StaticGapF32) ||
        program->multipole_count > SIZE_MAX / sizeof(StaticMultipoleF32)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    *failure_particle = NO_FAILURE;
    *failure_step = NO_FAILURE;
    *failure_opcode = NO_FAILURE;
    *failure_stage = UINT_MAX;
    cudaError_t status = cudaSetDevice(device_index);
    if (status != cudaSuccess) return static_cast<int>(status);

    float *dx = nullptr, *dy = nullptr, *dz = nullptr;
    float *dpx = nullptr, *dpy = nullptr, *dpz = nullptr;
    double* dwork = nullptr;
    StaticOpcodeV2* dopcodes = nullptr;
    StaticUniformF32* duniforms = nullptr;
    StaticGlaserF32* dglasers = nullptr;
    StaticGapF32* dgaps = nullptr;
    StaticMultipoleF32* dmultipoles = nullptr;
    TembeamStaticFailureCandidateV1* dfailure = nullptr;
    const std::size_t state_bytes = particle_count * sizeof(float);
    const std::size_t work_bytes = particle_count * sizeof(double);
    const std::size_t opcode_bytes = program->opcode_count * sizeof(StaticOpcodeV2);
    std::uint64_t completed_steps = 0;
    bool simulation_failed = false;

#define TEMBEAM_V2_CHECK_F32(call) do { status = (call); if (status != cudaSuccess) goto cleanup_f32; } while (0)
    TEMBEAM_V2_CHECK_F32(cudaMalloc(reinterpret_cast<void**>(&dx), state_bytes));
    TEMBEAM_V2_CHECK_F32(cudaMalloc(reinterpret_cast<void**>(&dy), state_bytes));
    TEMBEAM_V2_CHECK_F32(cudaMalloc(reinterpret_cast<void**>(&dz), state_bytes));
    TEMBEAM_V2_CHECK_F32(cudaMalloc(reinterpret_cast<void**>(&dpx), state_bytes));
    TEMBEAM_V2_CHECK_F32(cudaMalloc(reinterpret_cast<void**>(&dpy), state_bytes));
    TEMBEAM_V2_CHECK_F32(cudaMalloc(reinterpret_cast<void**>(&dpz), state_bytes));
    TEMBEAM_V2_CHECK_F32(cudaMalloc(reinterpret_cast<void**>(&dwork), work_bytes));
    TEMBEAM_V2_CHECK_F32(cudaMalloc(reinterpret_cast<void**>(&dopcodes), opcode_bytes));
    TEMBEAM_V2_CHECK_F32(cudaMalloc(
        reinterpret_cast<void**>(&dfailure),
        particle_count * sizeof(TembeamStaticFailureCandidateV1)));
    if (program->uniform_count > 0)
        TEMBEAM_V2_CHECK_F32(cudaMalloc(reinterpret_cast<void**>(&duniforms),
            program->uniform_count * sizeof(StaticUniformF32)));
    if (program->glaser_count > 0)
        TEMBEAM_V2_CHECK_F32(cudaMalloc(reinterpret_cast<void**>(&dglasers),
            program->glaser_count * sizeof(StaticGlaserF32)));
    if (program->gap_count > 0)
        TEMBEAM_V2_CHECK_F32(cudaMalloc(reinterpret_cast<void**>(&dgaps),
            program->gap_count * sizeof(StaticGapF32)));
    if (program->multipole_count > 0)
        TEMBEAM_V2_CHECK_F32(cudaMalloc(reinterpret_cast<void**>(&dmultipoles),
            program->multipole_count * sizeof(StaticMultipoleF32)));

    TEMBEAM_V2_CHECK_F32(cudaMemcpy(dx, host_x, state_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_V2_CHECK_F32(cudaMemcpy(dy, host_y, state_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_V2_CHECK_F32(cudaMemcpy(dz, host_z, state_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_V2_CHECK_F32(cudaMemcpy(dpx, host_px, state_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_V2_CHECK_F32(cudaMemcpy(dpy, host_py, state_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_V2_CHECK_F32(cudaMemcpy(dpz, host_pz, state_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_V2_CHECK_F32(cudaMemcpy(dwork, host_work, work_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_V2_CHECK_F32(cudaMemcpy(dopcodes, program->opcodes, opcode_bytes,
                                     cudaMemcpyHostToDevice));
    if (program->uniform_count > 0)
        TEMBEAM_V2_CHECK_F32(cudaMemcpy(duniforms, program->uniforms,
            program->uniform_count * sizeof(StaticUniformF32), cudaMemcpyHostToDevice));
    if (program->glaser_count > 0)
        TEMBEAM_V2_CHECK_F32(cudaMemcpy(dglasers, program->glasers,
            program->glaser_count * sizeof(StaticGlaserF32), cudaMemcpyHostToDevice));
    if (program->gap_count > 0)
        TEMBEAM_V2_CHECK_F32(cudaMemcpy(dgaps, program->gaps,
            program->gap_count * sizeof(StaticGapF32), cudaMemcpyHostToDevice));
    if (program->multipole_count > 0)
        TEMBEAM_V2_CHECK_F32(cudaMemcpy(dmultipoles, program->multipoles,
            program->multipole_count * sizeof(StaticMultipoleF32), cudaMemcpyHostToDevice));

    {
        TEMBEAM_V2_CHECK_F32(
            reset_static_failure_candidates(dfailure, particle_count));
        dim3 blocks;
        TEMBEAM_V2_CHECK_F32(static_launch_blocks(particle_count, &blocks));
        std::uint64_t remaining = step_count;
        while (remaining > 0) {
            const unsigned int launch_steps = remaining > STEPS_PER_LAUNCH ?
                STEPS_PER_LAUNCH : static_cast<unsigned int>(remaining);
            status = launch_f32(integrator, blocks, dx,dy,dz,dpx,dpy,dpz,
                particle_count,dopcodes,program->opcode_count,duniforms,dglasers,
                dgaps,dmultipoles,charge,mass,dt,launch_steps,dwork,dfailure);
            if (status != cudaSuccess) goto cleanup_f32;
            TembeamStaticFailureRecordV1 failure{};
            TEMBEAM_V2_CHECK_F32(download_static_failure(
                dfailure, particle_count, false, &failure));
            if (failure.present != 0U) {
                export_static_failure(
                    failure, completed_steps, failure_particle, failure_step,
                    failure_opcode, failure_stage);
                simulation_failed = true; break;
            }
            completed_steps += launch_steps;
            remaining -= launch_steps;
        }
        if (!simulation_failed && remainder_dt > 0.0f) {
            status = launch_f32(integrator, blocks, dx,dy,dz,dpx,dpy,dpz,
                particle_count,dopcodes,program->opcode_count,duniforms,dglasers,
                dgaps,dmultipoles,charge,mass,remainder_dt,1,dwork,dfailure);
            if (status != cudaSuccess) goto cleanup_f32;
            TembeamStaticFailureRecordV1 failure{};
            TEMBEAM_V2_CHECK_F32(download_static_failure(
                dfailure, particle_count, false, &failure));
            if (failure.present != 0U) {
                export_static_failure(
                    failure, completed_steps, failure_particle, failure_step,
                    failure_opcode, failure_stage);
                simulation_failed = true;
            }
        }
    }
    if (!simulation_failed) {
        TEMBEAM_V2_CHECK_F32(cudaMemcpy(host_x, dx, state_bytes, cudaMemcpyDeviceToHost));
        TEMBEAM_V2_CHECK_F32(cudaMemcpy(host_y, dy, state_bytes, cudaMemcpyDeviceToHost));
        TEMBEAM_V2_CHECK_F32(cudaMemcpy(host_z, dz, state_bytes, cudaMemcpyDeviceToHost));
        TEMBEAM_V2_CHECK_F32(cudaMemcpy(host_px, dpx, state_bytes, cudaMemcpyDeviceToHost));
        TEMBEAM_V2_CHECK_F32(cudaMemcpy(host_py, dpy, state_bytes, cudaMemcpyDeviceToHost));
        TEMBEAM_V2_CHECK_F32(cudaMemcpy(host_pz, dpz, state_bytes, cudaMemcpyDeviceToHost));
        TEMBEAM_V2_CHECK_F32(cudaMemcpy(host_work, dwork, work_bytes, cudaMemcpyDeviceToHost));
    }

cleanup_f32:
    if (dfailure != nullptr) cudaFree(dfailure);
    if (dmultipoles != nullptr) cudaFree(dmultipoles);
    if (dgaps != nullptr) cudaFree(dgaps);
    if (dglasers != nullptr) cudaFree(dglasers);
    if (duniforms != nullptr) cudaFree(duniforms);
    if (dopcodes != nullptr) cudaFree(dopcodes);
    if (dwork != nullptr) cudaFree(dwork);
    if (dpz != nullptr) cudaFree(dpz);
    if (dpy != nullptr) cudaFree(dpy);
    if (dpx != nullptr) cudaFree(dpx);
    if (dz != nullptr) cudaFree(dz);
    if (dy != nullptr) cudaFree(dy);
    if (dx != nullptr) cudaFree(dx);
#undef TEMBEAM_V2_CHECK_F32
    return static_cast<int>(status);
}

extern "C" int tembeam_cuda_run_static_program_v3_f64(
    int device_index, std::size_t particle_count,
    double* host_x, double* host_y, double* host_z,
    double* host_px, double* host_py, double* host_pz,
    const StaticProgramV3F64View* program, double charge, double mass,
    double dt, std::uint64_t step_count, double remainder_dt,
    int integrator, int mixed_fields, double* host_work,
    std::uint64_t* failure_particle, std::uint64_t* failure_step,
    std::uint64_t* failure_opcode, std::uint32_t* failure_stage) {
    if (particle_count==0 || host_x==nullptr ||
        host_y==nullptr || host_z==nullptr || host_px==nullptr ||
        host_py==nullptr || host_pz==nullptr || host_work==nullptr ||
        failure_particle==nullptr || failure_step==nullptr ||
        failure_opcode==nullptr || failure_stage==nullptr ||
        !isfinite(charge) || !isfinite(mass) || !isfinite(dt) ||
        !isfinite(remainder_dt) || mass==0.0 || dt<=0.0 || step_count==0 ||
        remainder_dt<0.0 || remainder_dt>=dt ||
        (integrator!=0 && integrator!=1) ||
        !validate_program_view(program,mixed_fields) ||
        particle_count>SIZE_MAX/sizeof(double) ||
        particle_count>
            SIZE_MAX/sizeof(TembeamStaticFailureCandidateV1) ||
        program->opcode_count>SIZE_MAX/sizeof(StaticOpcodeV2) ||
        program->uniform_count>SIZE_MAX/sizeof(StaticUniformF64) ||
        program->glaser_count>SIZE_MAX/sizeof(StaticGlaserF64) ||
        program->gap_count>SIZE_MAX/sizeof(StaticGapF64) ||
        program->multipole_count>SIZE_MAX/sizeof(StaticMultipoleF64) ||
        program->map_count>SIZE_MAX/sizeof(RectilinearMapV3))
        return static_cast<int>(cudaErrorInvalidValue);
    const std::size_t map_scalar_size=
        mixed_fields==0 ? sizeof(double) : sizeof(float);
    if (program->map_axis_scalar_count>SIZE_MAX/map_scalar_size ||
        program->map_field_scalar_count>SIZE_MAX/map_scalar_size)
        return static_cast<int>(cudaErrorInvalidValue);

    *failure_particle=NO_FAILURE; *failure_step=NO_FAILURE;
    *failure_opcode=NO_FAILURE; *failure_stage=UINT_MAX;
    cudaError_t status=cudaSetDevice(device_index);
    if (status!=cudaSuccess) return static_cast<int>(status);
    double *dx=nullptr,*dy=nullptr,*dz=nullptr,*dpx=nullptr,*dpy=nullptr,
           *dpz=nullptr,*dwork=nullptr;
    StaticOpcodeV2* dopcodes=nullptr;
    StaticUniformF64* duniforms=nullptr;
    StaticGlaserF64* dglasers=nullptr;
    StaticGapF64* dgaps=nullptr;
    StaticMultipoleF64* dmultipoles=nullptr;
    RectilinearMapV3* dmaps=nullptr;
    void *dmap_axes=nullptr,*dmap_fields=nullptr;
    TembeamStaticFailureCandidateV1* dfailure=nullptr;
    const std::size_t state_bytes=particle_count*sizeof(double);
    const std::size_t opcode_bytes=program->opcode_count*sizeof(StaticOpcodeV2);
    const std::size_t map_bytes=program->map_count*sizeof(RectilinearMapV3);
    const std::size_t axis_bytes=program->map_axis_scalar_count*map_scalar_size;
    const std::size_t field_bytes=program->map_field_scalar_count*map_scalar_size;
    std::uint64_t completed_steps=0;
    bool simulation_failed=false;
#define TEMBEAM_V3_CHECK(call) do { status=(call); if(status!=cudaSuccess) goto cleanup_v3_f64; } while(0)
    TEMBEAM_V3_CHECK(cudaMalloc(reinterpret_cast<void**>(&dx),state_bytes));
    TEMBEAM_V3_CHECK(cudaMalloc(reinterpret_cast<void**>(&dy),state_bytes));
    TEMBEAM_V3_CHECK(cudaMalloc(reinterpret_cast<void**>(&dz),state_bytes));
    TEMBEAM_V3_CHECK(cudaMalloc(reinterpret_cast<void**>(&dpx),state_bytes));
    TEMBEAM_V3_CHECK(cudaMalloc(reinterpret_cast<void**>(&dpy),state_bytes));
    TEMBEAM_V3_CHECK(cudaMalloc(reinterpret_cast<void**>(&dpz),state_bytes));
    TEMBEAM_V3_CHECK(cudaMalloc(reinterpret_cast<void**>(&dwork),state_bytes));
    TEMBEAM_V3_CHECK(cudaMalloc(reinterpret_cast<void**>(&dopcodes),opcode_bytes));
    TEMBEAM_V3_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&dfailure),
        particle_count*sizeof(TembeamStaticFailureCandidateV1)));
    if (program->uniform_count>0)
        TEMBEAM_V3_CHECK(cudaMalloc(reinterpret_cast<void**>(&duniforms),
            program->uniform_count*sizeof(StaticUniformF64)));
    if (program->glaser_count>0)
        TEMBEAM_V3_CHECK(cudaMalloc(reinterpret_cast<void**>(&dglasers),
            program->glaser_count*sizeof(StaticGlaserF64)));
    if (program->gap_count>0)
        TEMBEAM_V3_CHECK(cudaMalloc(reinterpret_cast<void**>(&dgaps),
            program->gap_count*sizeof(StaticGapF64)));
    if (program->multipole_count>0)
        TEMBEAM_V3_CHECK(cudaMalloc(reinterpret_cast<void**>(&dmultipoles),
            program->multipole_count*sizeof(StaticMultipoleF64)));
    if (program->map_count>0) {
        TEMBEAM_V3_CHECK(cudaMalloc(reinterpret_cast<void**>(&dmaps),map_bytes));
        TEMBEAM_V3_CHECK(cudaMalloc(&dmap_axes,axis_bytes));
        TEMBEAM_V3_CHECK(cudaMalloc(&dmap_fields,field_bytes));
    }
    TEMBEAM_V3_CHECK(cudaMemcpy(dx,host_x,state_bytes,cudaMemcpyHostToDevice));
    TEMBEAM_V3_CHECK(cudaMemcpy(dy,host_y,state_bytes,cudaMemcpyHostToDevice));
    TEMBEAM_V3_CHECK(cudaMemcpy(dz,host_z,state_bytes,cudaMemcpyHostToDevice));
    TEMBEAM_V3_CHECK(cudaMemcpy(dpx,host_px,state_bytes,cudaMemcpyHostToDevice));
    TEMBEAM_V3_CHECK(cudaMemcpy(dpy,host_py,state_bytes,cudaMemcpyHostToDevice));
    TEMBEAM_V3_CHECK(cudaMemcpy(dpz,host_pz,state_bytes,cudaMemcpyHostToDevice));
    TEMBEAM_V3_CHECK(cudaMemcpy(dwork,host_work,state_bytes,
                                cudaMemcpyHostToDevice));
    TEMBEAM_V3_CHECK(cudaMemcpy(dopcodes,program->opcodes,opcode_bytes,
                                cudaMemcpyHostToDevice));
    if (program->uniform_count>0)
        TEMBEAM_V3_CHECK(cudaMemcpy(duniforms,program->uniforms,
            program->uniform_count*sizeof(StaticUniformF64),cudaMemcpyHostToDevice));
    if (program->glaser_count>0)
        TEMBEAM_V3_CHECK(cudaMemcpy(dglasers,program->glasers,
            program->glaser_count*sizeof(StaticGlaserF64),cudaMemcpyHostToDevice));
    if (program->gap_count>0)
        TEMBEAM_V3_CHECK(cudaMemcpy(dgaps,program->gaps,
            program->gap_count*sizeof(StaticGapF64),cudaMemcpyHostToDevice));
    if (program->multipole_count>0)
        TEMBEAM_V3_CHECK(cudaMemcpy(dmultipoles,program->multipoles,
            program->multipole_count*sizeof(StaticMultipoleF64),cudaMemcpyHostToDevice));
    if (program->map_count>0) {
        TEMBEAM_V3_CHECK(cudaMemcpy(dmaps,program->maps,map_bytes,
                                    cudaMemcpyHostToDevice));
        TEMBEAM_V3_CHECK(cudaMemcpy(dmap_axes,program->map_axes,axis_bytes,
                                    cudaMemcpyHostToDevice));
        TEMBEAM_V3_CHECK(cudaMemcpy(dmap_fields,program->map_fields,field_bytes,
                                    cudaMemcpyHostToDevice));
    }
    {
        TEMBEAM_V3_CHECK(
            reset_static_failure_candidates(dfailure,particle_count));
        dim3 blocks;
        TEMBEAM_V3_CHECK(static_launch_blocks(particle_count,&blocks));
        std::uint64_t remaining=step_count;
        while (remaining>0) {
            const unsigned int launch_steps=remaining>STEPS_PER_LAUNCH ?
                STEPS_PER_LAUNCH : static_cast<unsigned int>(remaining);
            status=launch_v3_f64(integrator,mixed_fields,blocks,
                dx,dy,dz,dpx,dpy,dpz,particle_count,dopcodes,
                program->opcode_count,duniforms,dglasers,dgaps,dmultipoles,
                dmaps,dmap_axes,dmap_fields,charge,mass,dt,launch_steps,dwork,
                dfailure);
            if (status!=cudaSuccess) goto cleanup_v3_f64;
            TembeamStaticFailureRecordV1 failure{};
            TEMBEAM_V3_CHECK(download_static_failure(
                dfailure,particle_count,false,&failure));
            if (failure.present!=0U) {
                export_static_failure(
                    failure,completed_steps,failure_particle,failure_step,
                    failure_opcode,failure_stage);
                simulation_failed=true; break;
            }
            completed_steps+=launch_steps;
            remaining-=launch_steps;
        }
        if (!simulation_failed && remainder_dt>0.0) {
            status=launch_v3_f64(integrator,mixed_fields,blocks,
                dx,dy,dz,dpx,dpy,dpz,particle_count,dopcodes,
                program->opcode_count,duniforms,dglasers,dgaps,dmultipoles,
                dmaps,dmap_axes,dmap_fields,charge,mass,remainder_dt,1,dwork,
                dfailure);
            if (status!=cudaSuccess) goto cleanup_v3_f64;
            TembeamStaticFailureRecordV1 failure{};
            TEMBEAM_V3_CHECK(download_static_failure(
                dfailure,particle_count,false,&failure));
            if (failure.present!=0U) {
                export_static_failure(
                    failure,completed_steps,failure_particle,failure_step,
                    failure_opcode,failure_stage);
                simulation_failed=true;
            }
        }
    }
    if (!simulation_failed) {
        TEMBEAM_V3_CHECK(cudaMemcpy(host_x,dx,state_bytes,cudaMemcpyDeviceToHost));
        TEMBEAM_V3_CHECK(cudaMemcpy(host_y,dy,state_bytes,cudaMemcpyDeviceToHost));
        TEMBEAM_V3_CHECK(cudaMemcpy(host_z,dz,state_bytes,cudaMemcpyDeviceToHost));
        TEMBEAM_V3_CHECK(cudaMemcpy(host_px,dpx,state_bytes,cudaMemcpyDeviceToHost));
        TEMBEAM_V3_CHECK(cudaMemcpy(host_py,dpy,state_bytes,cudaMemcpyDeviceToHost));
        TEMBEAM_V3_CHECK(cudaMemcpy(host_pz,dpz,state_bytes,cudaMemcpyDeviceToHost));
        TEMBEAM_V3_CHECK(cudaMemcpy(host_work,dwork,state_bytes,cudaMemcpyDeviceToHost));
    }
cleanup_v3_f64:
    if (dfailure!=nullptr) cudaFree(dfailure);
    if (dmap_fields!=nullptr) cudaFree(dmap_fields);
    if (dmap_axes!=nullptr) cudaFree(dmap_axes);
    if (dmaps!=nullptr) cudaFree(dmaps);
    if (dmultipoles!=nullptr) cudaFree(dmultipoles);
    if (dgaps!=nullptr) cudaFree(dgaps);
    if (dglasers!=nullptr) cudaFree(dglasers);
    if (duniforms!=nullptr) cudaFree(duniforms);
    if (dopcodes!=nullptr) cudaFree(dopcodes);
    if (dwork!=nullptr) cudaFree(dwork);
    if (dpz!=nullptr) cudaFree(dpz); if (dpy!=nullptr) cudaFree(dpy);
    if (dpx!=nullptr) cudaFree(dpx); if (dz!=nullptr) cudaFree(dz);
    if (dy!=nullptr) cudaFree(dy); if (dx!=nullptr) cudaFree(dx);
#undef TEMBEAM_V3_CHECK
    return static_cast<int>(status);
}

extern "C" int tembeam_cuda_run_static_program_v3_f32(
    int device_index, std::size_t particle_count,
    float* host_x, float* host_y, float* host_z,
    float* host_px, float* host_py, float* host_pz,
    const StaticProgramV3F32View* program, float charge, float mass,
    float dt, std::uint64_t step_count, float remainder_dt,
    int integrator, double* host_work,
    std::uint64_t* failure_particle, std::uint64_t* failure_step,
    std::uint64_t* failure_opcode, std::uint32_t* failure_stage) {
    if (particle_count==0 || host_x==nullptr ||
        host_y==nullptr || host_z==nullptr || host_px==nullptr ||
        host_py==nullptr || host_pz==nullptr || host_work==nullptr ||
        failure_particle==nullptr || failure_step==nullptr ||
        failure_opcode==nullptr || failure_stage==nullptr ||
        !isfinite(charge) || !isfinite(mass) || !isfinite(dt) ||
        !isfinite(remainder_dt) || mass==0.0f || dt<=0.0f || step_count==0 ||
        remainder_dt<0.0f || remainder_dt>=dt ||
        (integrator!=0 && integrator!=1) || !validate_program_view(program) ||
        particle_count>SIZE_MAX/sizeof(float) ||
        particle_count>SIZE_MAX/sizeof(double) ||
        particle_count>
            SIZE_MAX/sizeof(TembeamStaticFailureCandidateV1) ||
        program->opcode_count>SIZE_MAX/sizeof(StaticOpcodeV2) ||
        program->uniform_count>SIZE_MAX/sizeof(StaticUniformF32) ||
        program->glaser_count>SIZE_MAX/sizeof(StaticGlaserF32) ||
        program->gap_count>SIZE_MAX/sizeof(StaticGapF32) ||
        program->multipole_count>SIZE_MAX/sizeof(StaticMultipoleF32) ||
        program->map_count>SIZE_MAX/sizeof(RectilinearMapV3) ||
        program->map_axis_scalar_count>SIZE_MAX/sizeof(float) ||
        program->map_field_scalar_count>SIZE_MAX/sizeof(float))
        return static_cast<int>(cudaErrorInvalidValue);
    *failure_particle=NO_FAILURE; *failure_step=NO_FAILURE;
    *failure_opcode=NO_FAILURE; *failure_stage=UINT_MAX;
    cudaError_t status=cudaSetDevice(device_index);
    if (status!=cudaSuccess) return static_cast<int>(status);
    float *dx=nullptr,*dy=nullptr,*dz=nullptr,*dpx=nullptr,*dpy=nullptr,
          *dpz=nullptr,*dmap_axes=nullptr,*dmap_fields=nullptr;
    double* dwork=nullptr;
    StaticOpcodeV2* dopcodes=nullptr;
    StaticUniformF32* duniforms=nullptr;
    StaticGlaserF32* dglasers=nullptr;
    StaticGapF32* dgaps=nullptr;
    StaticMultipoleF32* dmultipoles=nullptr;
    RectilinearMapV3* dmaps=nullptr;
    TembeamStaticFailureCandidateV1* dfailure=nullptr;
    const std::size_t state_bytes=particle_count*sizeof(float);
    const std::size_t work_bytes=particle_count*sizeof(double);
    const std::size_t opcode_bytes=program->opcode_count*sizeof(StaticOpcodeV2);
    const std::size_t map_bytes=program->map_count*sizeof(RectilinearMapV3);
    const std::size_t axis_bytes=program->map_axis_scalar_count*sizeof(float);
    const std::size_t field_bytes=program->map_field_scalar_count*sizeof(float);
    std::uint64_t completed_steps=0;
    bool simulation_failed=false;
#define TEMBEAM_V3_CHECK_F32(call) do { status=(call); if(status!=cudaSuccess) goto cleanup_v3_f32; } while(0)
    TEMBEAM_V3_CHECK_F32(cudaMalloc(reinterpret_cast<void**>(&dx),state_bytes));
    TEMBEAM_V3_CHECK_F32(cudaMalloc(reinterpret_cast<void**>(&dy),state_bytes));
    TEMBEAM_V3_CHECK_F32(cudaMalloc(reinterpret_cast<void**>(&dz),state_bytes));
    TEMBEAM_V3_CHECK_F32(cudaMalloc(reinterpret_cast<void**>(&dpx),state_bytes));
    TEMBEAM_V3_CHECK_F32(cudaMalloc(reinterpret_cast<void**>(&dpy),state_bytes));
    TEMBEAM_V3_CHECK_F32(cudaMalloc(reinterpret_cast<void**>(&dpz),state_bytes));
    TEMBEAM_V3_CHECK_F32(cudaMalloc(reinterpret_cast<void**>(&dwork),work_bytes));
    TEMBEAM_V3_CHECK_F32(cudaMalloc(reinterpret_cast<void**>(&dopcodes),opcode_bytes));
    TEMBEAM_V3_CHECK_F32(cudaMalloc(
        reinterpret_cast<void**>(&dfailure),
        particle_count*sizeof(TembeamStaticFailureCandidateV1)));
    if (program->uniform_count>0)
        TEMBEAM_V3_CHECK_F32(cudaMalloc(reinterpret_cast<void**>(&duniforms),
            program->uniform_count*sizeof(StaticUniformF32)));
    if (program->glaser_count>0)
        TEMBEAM_V3_CHECK_F32(cudaMalloc(reinterpret_cast<void**>(&dglasers),
            program->glaser_count*sizeof(StaticGlaserF32)));
    if (program->gap_count>0)
        TEMBEAM_V3_CHECK_F32(cudaMalloc(reinterpret_cast<void**>(&dgaps),
            program->gap_count*sizeof(StaticGapF32)));
    if (program->multipole_count>0)
        TEMBEAM_V3_CHECK_F32(cudaMalloc(reinterpret_cast<void**>(&dmultipoles),
            program->multipole_count*sizeof(StaticMultipoleF32)));
    if (program->map_count>0) {
        TEMBEAM_V3_CHECK_F32(cudaMalloc(reinterpret_cast<void**>(&dmaps),map_bytes));
        TEMBEAM_V3_CHECK_F32(cudaMalloc(reinterpret_cast<void**>(&dmap_axes),axis_bytes));
        TEMBEAM_V3_CHECK_F32(cudaMalloc(reinterpret_cast<void**>(&dmap_fields),field_bytes));
    }
    TEMBEAM_V3_CHECK_F32(cudaMemcpy(dx,host_x,state_bytes,cudaMemcpyHostToDevice));
    TEMBEAM_V3_CHECK_F32(cudaMemcpy(dy,host_y,state_bytes,cudaMemcpyHostToDevice));
    TEMBEAM_V3_CHECK_F32(cudaMemcpy(dz,host_z,state_bytes,cudaMemcpyHostToDevice));
    TEMBEAM_V3_CHECK_F32(cudaMemcpy(dpx,host_px,state_bytes,cudaMemcpyHostToDevice));
    TEMBEAM_V3_CHECK_F32(cudaMemcpy(dpy,host_py,state_bytes,cudaMemcpyHostToDevice));
    TEMBEAM_V3_CHECK_F32(cudaMemcpy(dpz,host_pz,state_bytes,cudaMemcpyHostToDevice));
    TEMBEAM_V3_CHECK_F32(cudaMemcpy(dwork,host_work,work_bytes,cudaMemcpyHostToDevice));
    TEMBEAM_V3_CHECK_F32(cudaMemcpy(dopcodes,program->opcodes,opcode_bytes,
                                    cudaMemcpyHostToDevice));
    if (program->uniform_count>0)
        TEMBEAM_V3_CHECK_F32(cudaMemcpy(duniforms,program->uniforms,
            program->uniform_count*sizeof(StaticUniformF32),cudaMemcpyHostToDevice));
    if (program->glaser_count>0)
        TEMBEAM_V3_CHECK_F32(cudaMemcpy(dglasers,program->glasers,
            program->glaser_count*sizeof(StaticGlaserF32),cudaMemcpyHostToDevice));
    if (program->gap_count>0)
        TEMBEAM_V3_CHECK_F32(cudaMemcpy(dgaps,program->gaps,
            program->gap_count*sizeof(StaticGapF32),cudaMemcpyHostToDevice));
    if (program->multipole_count>0)
        TEMBEAM_V3_CHECK_F32(cudaMemcpy(dmultipoles,program->multipoles,
            program->multipole_count*sizeof(StaticMultipoleF32),cudaMemcpyHostToDevice));
    if (program->map_count>0) {
        TEMBEAM_V3_CHECK_F32(cudaMemcpy(dmaps,program->maps,map_bytes,
                                        cudaMemcpyHostToDevice));
        TEMBEAM_V3_CHECK_F32(cudaMemcpy(dmap_axes,program->map_axes,axis_bytes,
                                        cudaMemcpyHostToDevice));
        TEMBEAM_V3_CHECK_F32(cudaMemcpy(dmap_fields,program->map_fields,field_bytes,
                                        cudaMemcpyHostToDevice));
    }
    {
        TEMBEAM_V3_CHECK_F32(
            reset_static_failure_candidates(dfailure,particle_count));
        dim3 blocks;
        TEMBEAM_V3_CHECK_F32(static_launch_blocks(particle_count,&blocks));
        std::uint64_t remaining=step_count;
        while (remaining>0) {
            const unsigned int launch_steps=remaining>STEPS_PER_LAUNCH ?
                STEPS_PER_LAUNCH : static_cast<unsigned int>(remaining);
            status=launch_v3_f32(integrator,blocks,dx,dy,dz,dpx,dpy,dpz,
                particle_count,dopcodes,program->opcode_count,duniforms,dglasers,
                dgaps,dmultipoles,dmaps,dmap_axes,dmap_fields,charge,mass,dt,
                launch_steps,dwork,dfailure);
            if (status!=cudaSuccess) goto cleanup_v3_f32;
            TembeamStaticFailureRecordV1 failure{};
            TEMBEAM_V3_CHECK_F32(download_static_failure(
                dfailure,particle_count,false,&failure));
            if (failure.present!=0U) {
                export_static_failure(
                    failure,completed_steps,failure_particle,failure_step,
                    failure_opcode,failure_stage);
                simulation_failed=true; break;
            }
            completed_steps+=launch_steps;
            remaining-=launch_steps;
        }
        if (!simulation_failed && remainder_dt>0.0f) {
            status=launch_v3_f32(integrator,blocks,dx,dy,dz,dpx,dpy,dpz,
                particle_count,dopcodes,program->opcode_count,duniforms,dglasers,
                dgaps,dmultipoles,dmaps,dmap_axes,dmap_fields,charge,mass,
                remainder_dt,1,dwork,dfailure);
            if (status!=cudaSuccess) goto cleanup_v3_f32;
            TembeamStaticFailureRecordV1 failure{};
            TEMBEAM_V3_CHECK_F32(download_static_failure(
                dfailure,particle_count,false,&failure));
            if (failure.present!=0U) {
                export_static_failure(
                    failure,completed_steps,failure_particle,failure_step,
                    failure_opcode,failure_stage);
                simulation_failed=true;
            }
        }
    }
    if (!simulation_failed) {
        TEMBEAM_V3_CHECK_F32(cudaMemcpy(host_x,dx,state_bytes,cudaMemcpyDeviceToHost));
        TEMBEAM_V3_CHECK_F32(cudaMemcpy(host_y,dy,state_bytes,cudaMemcpyDeviceToHost));
        TEMBEAM_V3_CHECK_F32(cudaMemcpy(host_z,dz,state_bytes,cudaMemcpyDeviceToHost));
        TEMBEAM_V3_CHECK_F32(cudaMemcpy(host_px,dpx,state_bytes,cudaMemcpyDeviceToHost));
        TEMBEAM_V3_CHECK_F32(cudaMemcpy(host_py,dpy,state_bytes,cudaMemcpyDeviceToHost));
        TEMBEAM_V3_CHECK_F32(cudaMemcpy(host_pz,dpz,state_bytes,cudaMemcpyDeviceToHost));
        TEMBEAM_V3_CHECK_F32(cudaMemcpy(host_work,dwork,work_bytes,cudaMemcpyDeviceToHost));
    }
cleanup_v3_f32:
    if (dfailure!=nullptr) cudaFree(dfailure);
    if (dmap_fields!=nullptr) cudaFree(dmap_fields);
    if (dmap_axes!=nullptr) cudaFree(dmap_axes);
    if (dmaps!=nullptr) cudaFree(dmaps);
    if (dmultipoles!=nullptr) cudaFree(dmultipoles);
    if (dgaps!=nullptr) cudaFree(dgaps);
    if (dglasers!=nullptr) cudaFree(dglasers);
    if (duniforms!=nullptr) cudaFree(duniforms);
    if (dopcodes!=nullptr) cudaFree(dopcodes);
    if (dwork!=nullptr) cudaFree(dwork);
    if (dpz!=nullptr) cudaFree(dpz); if (dpy!=nullptr) cudaFree(dpy);
    if (dpx!=nullptr) cudaFree(dpx); if (dz!=nullptr) cudaFree(dz);
    if (dy!=nullptr) cudaFree(dy); if (dx!=nullptr) cudaFree(dx);
#undef TEMBEAM_V3_CHECK_F32
    return static_cast<int>(status);
}

// Additive prepared-program ABI.  Descriptor allocations and a grow-only
// state workspace survive calls, but every run overwrites all logical state
// from the supplied host arrays before launching a kernel.
namespace {

constexpr std::uint64_t PREPARED_V2_MAGIC_F64 = 0x54454d5632463634ULL;
constexpr std::uint64_t PREPARED_V2_MAGIC_F32 = 0x54454d5632463332ULL;
constexpr std::uint64_t PREPARED_V3_MAGIC_F64 = 0x54454d5633463634ULL;
constexpr std::uint64_t PREPARED_V3_MAGIC_F32 = 0x54454d5633463332ULL;

struct TembeamCudaV2CallStatus {
    std::int32_t primary_cuda_error;
    std::int32_t cleanup_cuda_error;
    std::uint32_t phase;
    std::uint32_t reserved;
};

struct TembeamCudaPreparedV2Info {
    std::uint32_t contract_version;
    std::uint32_t descriptor_precision;
    std::int32_t device_index;
    std::uint32_t reserved;
    std::size_t opcode_count;
    std::size_t uniform_count;
    std::size_t glaser_count;
    std::size_t gap_count;
    std::size_t multipole_count;
    std::size_t descriptor_resident_bytes;
    std::size_t workspace_capacity;
    std::uint64_t descriptor_upload_count;
    std::uint64_t invocation_count;
    std::uint64_t workspace_growth_count;
};

struct TembeamCudaPreparedV3Info {
    std::uint32_t contract_version;
    std::uint32_t state_precision;
    std::int32_t device_index;
    std::uint32_t map_precision;
    std::size_t opcode_count;
    std::size_t uniform_count;
    std::size_t glaser_count;
    std::size_t gap_count;
    std::size_t multipole_count;
    std::size_t map_count;
    std::size_t descriptor_resident_bytes;
    std::size_t map_descriptor_bytes;
    std::size_t map_axis_bytes;
    std::size_t map_field_bytes;
    std::size_t workspace_capacity;
    std::uint64_t descriptor_upload_count;
    std::uint64_t map_upload_count;
    std::uint64_t invocation_count;
    std::uint64_t workspace_growth_count;
};

// Additive resident-session telemetry.  This is deliberately separate from
// TembeamCudaPreparedV2Info so the existing stateless prepared-program ABI and
// its attestation remain unchanged.
struct TembeamCudaResidentV2Info {
    std::uint32_t contract_version;
    std::uint32_t state_precision;
    std::int32_t device_index;
    std::uint32_t state_loaded;
    std::size_t particle_count;
    std::size_t workspace_capacity;
    std::size_t resident_state_bytes;
    std::uint64_t state_upload_count;
    std::uint64_t state_download_count;
    std::uint64_t advance_call_count;
    std::uint64_t completed_steps;
};

struct TembeamCudaDirectCoulombStaticInfoV1 {
    std::uint64_t contract_version;
    std::uint64_t force_evaluation_count;
    std::uint64_t kernel_launch_count;
    std::uint64_t per_step_host_transfer_count;
    std::uint64_t resident_force_bytes;
    std::uint64_t resident_diagnostic_bytes;
    std::uint64_t terminal_diagnostic_download_count;
    std::uint64_t direct_failure_key;
    std::uint64_t external_failure_key;
    std::uint64_t failure_step;
    double minimum_pair_separation_m;
};

struct TembeamCudaResidentEventV1Info {
    std::uint32_t contract_version;
    std::uint32_t state_precision;
    std::int32_t device_index;
    std::uint32_t configured;
    std::size_t plane_count;
    std::size_t event_capacity;
    std::size_t event_count;
    std::size_t resident_event_bytes;
    std::uint64_t descriptor_upload_count;
    std::uint64_t event_download_count;
    std::uint64_t overflow_count;
};

struct TembeamCudaResidentApertureV2Info {
    std::uint32_t contract_version;
    std::uint32_t state_precision;
    std::int32_t device_index;
    std::uint32_t configured;
    std::size_t aperture_count;
    std::size_t event_capacity;
    std::size_t event_count;
    std::size_t particle_count;
    std::size_t resident_aperture_bytes;
    std::uint64_t descriptor_upload_count;
    std::uint64_t event_download_count;
    std::uint64_t status_download_count;
    std::uint64_t overflow_count;
    std::uint64_t active_count;
    std::uint64_t absorbed_count;
    std::uint64_t last_absorption_step;
    std::uint32_t failed;
    // 0=none, 1=physics, 2=event numerical, 3=capacity overflow.
    std::uint32_t failure_kind;
    std::uint64_t failure_particle;
    std::uint64_t failure_step;
    std::uint64_t failure_opcode;
};

struct TembeamCudaResidentGeometryV2Info {
    std::uint32_t contract_version;
    std::uint32_t state_precision;
    std::int32_t device_index;
    std::uint32_t configured;
    std::size_t plane_count;
    std::size_t aperture_count;
    std::size_t domain_count;
    std::size_t event_capacity;
    std::size_t event_count;
    std::size_t particle_count;
    std::size_t resident_geometry_bytes;
    std::size_t resident_conservation_bytes;
    std::uint64_t descriptor_upload_count;
    std::uint64_t event_download_count;
    std::uint64_t event_record_download_count;
    std::uint64_t event_download_bytes;
    std::uint64_t status_download_count;
    std::uint64_t status_record_download_count;
    std::uint64_t status_download_bytes;
    std::uint64_t conservation_download_count;
    std::uint64_t overflow_count;
    std::uint64_t active_count;
    std::uint64_t absorbed_count;
    std::uint64_t exited_count;
    std::uint64_t last_terminal_step;
    std::uint32_t failed;
    std::uint32_t failure_kind;
    std::uint64_t failure_particle;
    std::uint64_t failure_step;
    std::uint64_t failure_opcode;
    std::uint32_t conservation_tracked;
    std::uint32_t reserved;
};

static_assert(sizeof(TembeamCudaV2CallStatus) == 16,
              "prepared CUDA call-status ABI changed");
static_assert(sizeof(TembeamCudaPreparedV2Info) == 96,
              "prepared CUDA info ABI changed");
static_assert(sizeof(TembeamCudaPreparedV3Info) == 136,
              "prepared CUDA v3 info ABI changed");
static_assert(sizeof(TembeamCudaResidentV2Info) == 72,
              "resident CUDA info ABI changed");
static_assert(sizeof(TembeamCudaDirectCoulombStaticInfoV1) == 88,
              "coupled direct/static CUDA info ABI changed");
static_assert(sizeof(TembeamCudaResidentPlaneV1) == 112 &&
                  alignof(TembeamCudaResidentPlaneV1) == 8,
              "resident CUDA plane ABI changed");
static_assert(sizeof(TembeamCudaResidentPlaneEventV1) == 112 &&
                  alignof(TembeamCudaResidentPlaneEventV1) == 8,
              "resident CUDA plane-event ABI changed");
static_assert(sizeof(TembeamCudaResidentEventV1Info) == 72,
              "resident CUDA event-info ABI changed");
static_assert(sizeof(ResidentEventCountersV1) == 16,
               "resident CUDA event-counter layout changed");
static_assert(sizeof(TembeamCudaResidentApertureV2) == 120 &&
                  alignof(TembeamCudaResidentApertureV2) == 8,
              "resident CUDA aperture-v2 ABI changed");
static_assert(sizeof(TembeamCudaResidentApertureEventV2) == 120 &&
                  alignof(TembeamCudaResidentApertureEventV2) == 8,
              "resident CUDA aperture-event-v2 ABI changed");
static_assert(sizeof(TembeamCudaResidentApertureParticleStatusV2) == 32 &&
                  alignof(TembeamCudaResidentApertureParticleStatusV2) == 8,
              "resident CUDA aperture-status-v2 ABI changed");
static_assert(sizeof(TembeamCudaResidentTrackingDomainV2) == 104 &&
                  alignof(TembeamCudaResidentTrackingDomainV2) == 8,
              "resident CUDA tracking-domain-v2 ABI changed");
static_assert(sizeof(TembeamCudaResidentGeometryEventV2) == 128 &&
                  alignof(TembeamCudaResidentGeometryEventV2) == 8,
              "resident CUDA geometry-event-v2 ABI changed");
static_assert(sizeof(TembeamCudaResidentGeometryParticleStatusV2) == 32 &&
                  alignof(TembeamCudaResidentGeometryParticleStatusV2) == 8,
              "resident CUDA geometry-status-v2 ABI changed");
static_assert(sizeof(ResidentApertureCountersV2) == 48,
              "resident CUDA aperture-counter-v2 layout changed");
static_assert(sizeof(TembeamCudaResidentApertureV2Info) == 144,
              "resident CUDA aperture-info-v2 ABI changed");
static_assert(sizeof(TembeamCudaResidentGeometryV2Info) == 224,
              "resident CUDA geometry-info-v2 ABI changed");

enum PreparedPhase : std::uint32_t {
    PHASE_NONE = 0,
    PHASE_VALIDATE = 1,
    PHASE_SELECT_DEVICE = 2,
    PHASE_ALLOCATE_PROGRAM = 3,
    PHASE_UPLOAD_PROGRAM = 4,
    PHASE_ALLOCATE_WORKSPACE = 5,
    PHASE_UPLOAD_STATE = 6,
    PHASE_LAUNCH = 7,
    PHASE_COPY_FAILURE = 8,
    PHASE_DOWNLOAD_STATE = 9,
    PHASE_CLEANUP = 10,
};

void reset_call_status(TembeamCudaV2CallStatus* status) {
    if (status != nullptr) {
        status->primary_cuda_error = static_cast<std::int32_t>(cudaSuccess);
        status->cleanup_cuda_error = static_cast<std::int32_t>(cudaSuccess);
        status->phase = PHASE_NONE;
        status->reserved = 0;
    }
}

void record_primary(TembeamCudaV2CallStatus* status, cudaError_t error,
                    PreparedPhase phase) {
    if (status != nullptr && error != cudaSuccess &&
        status->primary_cuda_error == static_cast<std::int32_t>(cudaSuccess)) {
        status->primary_cuda_error = static_cast<std::int32_t>(error);
        status->phase = phase;
    }
}

void record_cleanup(TembeamCudaV2CallStatus* status, cudaError_t error) {
    if (status != nullptr && error != cudaSuccess &&
        status->cleanup_cuda_error == static_cast<std::int32_t>(cudaSuccess)) {
        status->cleanup_cuda_error = static_cast<std::int32_t>(error);
        if (status->phase == PHASE_NONE) status->phase = PHASE_CLEANUP;
    }
}

int status_code(const TembeamCudaV2CallStatus* status) {
    if (status == nullptr) return static_cast<int>(cudaSuccess);
    if (status->primary_cuda_error != static_cast<std::int32_t>(cudaSuccess))
        return status->primary_cuda_error;
    return status->cleanup_cuda_error;
}

template <typename T>
void cleanup_pointer(T*& pointer, TembeamCudaV2CallStatus* status) {
    if (pointer != nullptr) {
        const cudaError_t error = cudaFree(pointer);
        record_cleanup(status, error);
        if (error == cudaSuccess) pointer = nullptr;
    }
}

template <typename State>
struct PreparedWorkspace {
    State *x = nullptr, *y = nullptr, *z = nullptr;
    State *px = nullptr, *py = nullptr, *pz = nullptr;
    double* work = nullptr;
    unsigned long long* failure = nullptr;
    TembeamStaticFailureCandidateV1* static_failures = nullptr;
    std::size_t capacity = 0;
};

template <typename State>
bool workspace_empty(const PreparedWorkspace<State>& workspace) {
    return workspace.x == nullptr && workspace.y == nullptr &&
        workspace.z == nullptr && workspace.px == nullptr &&
        workspace.py == nullptr && workspace.pz == nullptr &&
        workspace.work == nullptr && workspace.failure == nullptr &&
        workspace.static_failures == nullptr;
}

template <typename State>
void cleanup_workspace(PreparedWorkspace<State>& workspace,
                       TembeamCudaV2CallStatus* status) {
    cleanup_pointer(workspace.static_failures, status);
    cleanup_pointer(workspace.failure, status);
    cleanup_pointer(workspace.work, status);
    cleanup_pointer(workspace.pz, status);
    cleanup_pointer(workspace.py, status);
    cleanup_pointer(workspace.px, status);
    cleanup_pointer(workspace.z, status);
    cleanup_pointer(workspace.y, status);
    cleanup_pointer(workspace.x, status);
    if (workspace_empty(workspace)) workspace.capacity = 0;
}

template <typename State>
struct ResidentEventWorkspaceV1 {
    TembeamCudaResidentPlaneV1* planes = nullptr;
    TembeamCudaResidentPlaneEventV1* events = nullptr;
    ResidentEventCountersV1* counters = nullptr;
    std::size_t plane_count = 0;
    std::size_t event_capacity = 0;
    std::size_t event_count = 0;
    std::size_t resident_bytes = 0;
    std::uint64_t descriptor_upload_count = 0;
    std::uint64_t event_download_count = 0;
    std::uint64_t overflow_count = 0;
    bool configured = false;
};

template <typename State>
bool resident_event_workspace_empty(
    const ResidentEventWorkspaceV1<State>& workspace) {
    return workspace.planes == nullptr && workspace.events == nullptr &&
        workspace.counters == nullptr;
}

template <typename State>
void cleanup_resident_event_workspace(
    ResidentEventWorkspaceV1<State>& workspace,
    TembeamCudaV2CallStatus* status) {
    cleanup_pointer(workspace.counters, status);
    cleanup_pointer(workspace.events, status);
    cleanup_pointer(workspace.planes, status);
    if (resident_event_workspace_empty(workspace)) {
        workspace = ResidentEventWorkspaceV1<State>{};
    }
}

template <typename State>
struct ResidentApertureWorkspaceV2 {
    TembeamCudaResidentPlaneV1* planes = nullptr;
    TembeamCudaResidentApertureV2* apertures = nullptr;
    TembeamCudaResidentTrackingDomainV2* domains = nullptr;
    TembeamCudaResidentGeometryEventV2* events = nullptr;
    TembeamCudaResidentGeometryParticleStatusV2* statuses = nullptr;
    ResidentApertureCountersV2* counters = nullptr;
    double* initial_kinetic_energy_j = nullptr;
    double* maximum_relative_energy_drift = nullptr;
    std::size_t plane_count = 0;
    std::size_t aperture_count = 0;
    std::size_t domain_count = 0;
    std::size_t event_capacity = 0;
    std::size_t event_count = 0;
    std::size_t particle_count = 0;
    std::size_t resident_bytes = 0;
    std::size_t resident_conservation_bytes = 0;
    std::uint64_t descriptor_upload_count = 0;
    std::uint64_t event_download_count = 0;
    std::uint64_t event_record_download_count = 0;
    std::uint64_t event_download_bytes = 0;
    std::uint64_t status_download_count = 0;
    std::uint64_t status_record_download_count = 0;
    std::uint64_t status_download_bytes = 0;
    std::uint64_t conservation_download_count = 0;
    std::uint64_t overflow_count = 0;
    std::uint64_t active_count = 0;
    std::uint64_t absorbed_count = 0;
    std::uint64_t exited_count = 0;
    std::uint64_t last_terminal_step = NO_FAILURE;
    std::uint64_t failure_particle = NO_FAILURE;
    std::uint64_t failure_step = NO_FAILURE;
    std::uint64_t failure_opcode = NO_FAILURE;
    std::uint32_t failure_kind = 0;
    double diagnostic_mass = 0.0;
    bool conservation_tracked = false;
    bool configured = false;
    bool failed = false;
};

template <typename State>
bool resident_aperture_workspace_empty(
    const ResidentApertureWorkspaceV2<State>& workspace) {
    return workspace.planes == nullptr && workspace.apertures == nullptr &&
        workspace.domains == nullptr && workspace.events == nullptr &&
        workspace.statuses == nullptr && workspace.counters == nullptr &&
        workspace.initial_kinetic_energy_j == nullptr &&
        workspace.maximum_relative_energy_drift == nullptr;
}

template <typename State>
void cleanup_resident_aperture_workspace(
    ResidentApertureWorkspaceV2<State>& workspace,
    TembeamCudaV2CallStatus* status) {
    cleanup_pointer(workspace.counters, status);
    cleanup_pointer(workspace.maximum_relative_energy_drift, status);
    cleanup_pointer(workspace.initial_kinetic_energy_j, status);
    cleanup_pointer(workspace.statuses, status);
    cleanup_pointer(workspace.events, status);
    cleanup_pointer(workspace.domains, status);
    cleanup_pointer(workspace.apertures, status);
    cleanup_pointer(workspace.planes, status);
    if (resident_aperture_workspace_empty(workspace)) {
        workspace = ResidentApertureWorkspaceV2<State>{};
    }
}

double host_dot3(const double a[3], const double b[3]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

bool valid_resident_plane(const TembeamCudaResidentPlaneV1& plane) {
    for (double value : plane.origin)
        if (!isfinite(value)) return false;
    for (double value : plane.tangent_u)
        if (!isfinite(value)) return false;
    for (double value : plane.tangent_v)
        if (!isfinite(value)) return false;
    for (double value : plane.normal)
        if (!isfinite(value)) return false;
    if (!(isfinite(plane.half_extent[0]) &&
          isfinite(plane.half_extent[1]) && plane.half_extent[0] > 0.0 &&
          plane.half_extent[1] > 0.0)) return false;
    constexpr double tolerance = 1.0e-12;
    const double uu = host_dot3(plane.tangent_u, plane.tangent_u);
    const double vv = host_dot3(plane.tangent_v, plane.tangent_v);
    const double nn = host_dot3(plane.normal, plane.normal);
    const double uv = host_dot3(plane.tangent_u, plane.tangent_v);
    const double un = host_dot3(plane.tangent_u, plane.normal);
    const double vn = host_dot3(plane.tangent_v, plane.normal);
    const double cross[3] = {
        plane.tangent_u[1] * plane.tangent_v[2] -
            plane.tangent_u[2] * plane.tangent_v[1],
        plane.tangent_u[2] * plane.tangent_v[0] -
            plane.tangent_u[0] * plane.tangent_v[2],
        plane.tangent_u[0] * plane.tangent_v[1] -
            plane.tangent_u[1] * plane.tangent_v[0]};
    const double handedness = host_dot3(cross, plane.normal);
    return isfinite(uu) && isfinite(vv) && isfinite(nn) &&
        isfinite(uv) && isfinite(un) && isfinite(vn) &&
        isfinite(handedness) && fabs(uu - 1.0) <= tolerance &&
        fabs(vv - 1.0) <= tolerance && fabs(nn - 1.0) <= tolerance &&
        fabs(uv) <= tolerance && fabs(un) <= tolerance &&
        fabs(vn) <= tolerance && fabs(handedness - 1.0) <= tolerance;
}

bool valid_resident_aperture(
    const TembeamCudaResidentApertureV2& aperture) {
    TembeamCudaResidentPlaneV1 plane{};
    for (unsigned int axis = 0; axis < 3; ++axis) {
        plane.origin[axis] = aperture.origin[axis];
        plane.tangent_u[axis] = aperture.tangent_u[axis];
        plane.tangent_v[axis] = aperture.tangent_v[axis];
        plane.normal[axis] = aperture.normal[axis];
    }
    plane.half_extent[0] = 1.0;
    plane.half_extent[1] = 1.0;
    if (!valid_resident_plane(plane) || aperture.shape > 2U ||
        aperture.policy > 1U || !isfinite(aperture.opening[0]) ||
        !isfinite(aperture.opening[1])) return false;
    if (aperture.shape == 0U)
        return aperture.opening[0] > 0.0 && aperture.opening[1] == 0.0;
    if (aperture.shape == 1U)
        return aperture.opening[0] > 0.0 && aperture.opening[1] > 0.0;
    return aperture.opening[0] >= 0.0 &&
        aperture.opening[0] < aperture.opening[1];
}

bool valid_resident_tracking_domain(
    const TembeamCudaResidentTrackingDomainV2& domain) {
    if (domain.policy > 1U || domain.reserved != 0U || domain.kind > 1U)
        return false;
    for (double value : domain.minimum)
        if (!isfinite(value)) return false;
    for (double value : domain.maximum)
        if (!isfinite(value)) return false;
    for (double value : domain.center_transverse)
        if (!isfinite(value)) return false;
    if (!(isfinite(domain.axial_min) && isfinite(domain.axial_max) &&
          isfinite(domain.radius))) return false;
    if (domain.kind == 0U) {
        return domain.minimum[0] < domain.maximum[0] &&
            domain.minimum[1] < domain.maximum[1] &&
            domain.minimum[2] < domain.maximum[2] && domain.axis == 0U &&
            domain.center_transverse[0] == 0.0 &&
            domain.center_transverse[1] == 0.0 &&
            domain.axial_min == 0.0 && domain.axial_max == 0.0 &&
            domain.radius == 0.0;
    }
    return domain.axis <= 2U && domain.axial_min < domain.axial_max &&
        domain.radius > 0.0 && domain.minimum[0] == 0.0 &&
        domain.minimum[1] == 0.0 && domain.minimum[2] == 0.0 &&
        domain.maximum[0] == 0.0 && domain.maximum[1] == 0.0 &&
        domain.maximum[2] == 0.0;
}

template <typename State>
cudaError_t grow_workspace(PreparedWorkspace<State>& workspace,
                           PreparedWorkspace<State>& retired,
                           std::size_t required,
                           TembeamCudaV2CallStatus* call_status,
                           std::uint64_t* growth_count) {
    cleanup_workspace(retired, call_status);
    if (!workspace_empty(retired)) {
        return static_cast<cudaError_t>(call_status->cleanup_cuda_error);
    }
    if (required <= workspace.capacity) return cudaSuccess;
    constexpr std::size_t bytes_per_particle =
        6 * sizeof(State) + sizeof(double) +
        sizeof(TembeamStaticFailureCandidateV1);
    constexpr std::size_t maximum_capacity =
        (SIZE_MAX - sizeof(unsigned long long)) / bytes_per_particle;
    if (required > maximum_capacity) {
        record_primary(call_status, cudaErrorInvalidValue,
                       PHASE_ALLOCATE_WORKSPACE);
        return cudaErrorInvalidValue;
    }
    PreparedWorkspace<State> next;
    std::size_t next_capacity = workspace.capacity == 0 ? 1 : workspace.capacity;
    while (next_capacity < required) {
        if (next_capacity > SIZE_MAX / 2) {
            next_capacity = required;
            break;
        }
        next_capacity *= 2;
    }
    if (next_capacity > maximum_capacity) {
        // Geometric growth is an optimization, not an allocation-size limit.
        next_capacity = required;
    }
    next.capacity = next_capacity;
    const std::size_t state_bytes = next_capacity * sizeof(State);
    const std::size_t work_bytes = next_capacity * sizeof(double);
    cudaError_t error = cudaMalloc(reinterpret_cast<void**>(&next.x), state_bytes);
    if (error == cudaSuccess) error = cudaMalloc(reinterpret_cast<void**>(&next.y), state_bytes);
    if (error == cudaSuccess) error = cudaMalloc(reinterpret_cast<void**>(&next.z), state_bytes);
    if (error == cudaSuccess) error = cudaMalloc(reinterpret_cast<void**>(&next.px), state_bytes);
    if (error == cudaSuccess) error = cudaMalloc(reinterpret_cast<void**>(&next.py), state_bytes);
    if (error == cudaSuccess) error = cudaMalloc(reinterpret_cast<void**>(&next.pz), state_bytes);
    if (error == cudaSuccess) error = cudaMalloc(reinterpret_cast<void**>(&next.work), work_bytes);
    if (error == cudaSuccess) error = cudaMalloc(reinterpret_cast<void**>(&next.failure),
                                                  sizeof(unsigned long long));
    if (error == cudaSuccess) error = cudaMalloc(
        reinterpret_cast<void**>(&next.static_failures),
        next_capacity * sizeof(TembeamStaticFailureCandidateV1));
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_ALLOCATE_WORKSPACE);
        cleanup_workspace(next, call_status);
        retired = next;
        return error;
    }
    PreparedWorkspace<State> old = workspace;
    workspace = next;
    if (growth_count != nullptr) ++*growth_count;
    cleanup_workspace(old, call_status);
    retired = old;
    if (!workspace_empty(retired)) {
        return static_cast<cudaError_t>(call_status->cleanup_cuda_error);
    }
    return cudaSuccess;
}

struct PreparedProgramF64 {
    std::uint64_t magic = PREPARED_V2_MAGIC_F64;
    int device_index = 0;
    std::size_t opcode_count = 0, uniform_count = 0, glaser_count = 0;
    std::size_t gap_count = 0, multipole_count = 0, resident_bytes = 0;
    StaticOpcodeV2* opcodes = nullptr;
    StaticUniformF64* uniforms = nullptr;
    StaticGlaserF64* glasers = nullptr;
    StaticGapF64* gaps = nullptr;
    StaticMultipoleF64* multipoles = nullptr;
    PreparedWorkspace<double> workspace;
    PreparedWorkspace<double> retired_workspace;
    ResidentEventWorkspaceV1<double> resident_events;
    ResidentApertureWorkspaceV2<double> resident_apertures;
    std::uint64_t invocation_count = 0;
    std::uint64_t workspace_growth_count = 0;
    std::size_t resident_particle_count = 0;
    bool resident_state_loaded = false;
    bool resident_state_failed = false;
    std::uint64_t resident_state_upload_count = 0;
    std::uint64_t resident_state_download_count = 0;
    std::uint64_t resident_advance_call_count = 0;
    std::uint64_t resident_completed_steps = 0;
};

struct PreparedProgramF32 {
    std::uint64_t magic = PREPARED_V2_MAGIC_F32;
    int device_index = 0;
    std::size_t opcode_count = 0, uniform_count = 0, glaser_count = 0;
    std::size_t gap_count = 0, multipole_count = 0, resident_bytes = 0;
    StaticOpcodeV2* opcodes = nullptr;
    StaticUniformF32* uniforms = nullptr;
    StaticGlaserF32* glasers = nullptr;
    StaticGapF32* gaps = nullptr;
    StaticMultipoleF32* multipoles = nullptr;
    PreparedWorkspace<float> workspace;
    PreparedWorkspace<float> retired_workspace;
    ResidentEventWorkspaceV1<float> resident_events;
    ResidentApertureWorkspaceV2<float> resident_apertures;
    std::uint64_t invocation_count = 0;
    std::uint64_t workspace_growth_count = 0;
    std::size_t resident_particle_count = 0;
    bool resident_state_loaded = false;
    bool resident_state_failed = false;
    std::uint64_t resident_state_upload_count = 0;
    std::uint64_t resident_state_download_count = 0;
    std::uint64_t resident_advance_call_count = 0;
    std::uint64_t resident_completed_steps = 0;
};

struct PreparedProgramV3F64 {
    std::uint64_t magic = PREPARED_V3_MAGIC_F64;
    int device_index = 0;
    int mixed_fields = 0;
    std::size_t opcode_count = 0, uniform_count = 0, glaser_count = 0;
    std::size_t gap_count = 0, multipole_count = 0, map_count = 0;
    std::size_t map_axis_scalar_count = 0, map_field_scalar_count = 0;
    std::size_t resident_bytes = 0, map_descriptor_bytes = 0;
    std::size_t map_axis_bytes = 0, map_field_bytes = 0;
    StaticOpcodeV2* opcodes = nullptr;
    StaticUniformF64* uniforms = nullptr;
    StaticGlaserF64* glasers = nullptr;
    StaticGapF64* gaps = nullptr;
    StaticMultipoleF64* multipoles = nullptr;
    RectilinearMapV3* maps = nullptr;
    void* map_axes = nullptr;
    void* map_fields = nullptr;
    PreparedWorkspace<double> workspace;
    PreparedWorkspace<double> retired_workspace;
    ResidentApertureWorkspaceV2<double> resident_apertures;
    std::uint64_t invocation_count = 0;
    std::uint64_t workspace_growth_count = 0;
    std::size_t resident_particle_count = 0;
    bool resident_state_loaded = false;
    bool resident_state_failed = false;
    std::uint64_t resident_state_upload_count = 0;
    std::uint64_t resident_state_download_count = 0;
    std::uint64_t resident_advance_call_count = 0;
    std::uint64_t resident_completed_steps = 0;
};

struct PreparedProgramV3F32 {
    std::uint64_t magic = PREPARED_V3_MAGIC_F32;
    int device_index = 0;
    std::size_t opcode_count = 0, uniform_count = 0, glaser_count = 0;
    std::size_t gap_count = 0, multipole_count = 0, map_count = 0;
    std::size_t map_axis_scalar_count = 0, map_field_scalar_count = 0;
    std::size_t resident_bytes = 0, map_descriptor_bytes = 0;
    std::size_t map_axis_bytes = 0, map_field_bytes = 0;
    StaticOpcodeV2* opcodes = nullptr;
    StaticUniformF32* uniforms = nullptr;
    StaticGlaserF32* glasers = nullptr;
    StaticGapF32* gaps = nullptr;
    StaticMultipoleF32* multipoles = nullptr;
    RectilinearMapV3* maps = nullptr;
    float* map_axes = nullptr;
    float* map_fields = nullptr;
    PreparedWorkspace<float> workspace;
    PreparedWorkspace<float> retired_workspace;
    ResidentApertureWorkspaceV2<float> resident_apertures;
    std::uint64_t invocation_count = 0;
    std::uint64_t workspace_growth_count = 0;
    std::size_t resident_particle_count = 0;
    bool resident_state_loaded = false;
    bool resident_state_failed = false;
    std::uint64_t resident_state_upload_count = 0;
    std::uint64_t resident_state_download_count = 0;
    std::uint64_t resident_advance_call_count = 0;
    std::uint64_t resident_completed_steps = 0;
};

template <typename Handle>
void cleanup_descriptors(Handle* handle, TembeamCudaV2CallStatus* status) {
    cleanup_pointer(handle->multipoles, status);
    cleanup_pointer(handle->gaps, status);
    cleanup_pointer(handle->glasers, status);
    cleanup_pointer(handle->uniforms, status);
    cleanup_pointer(handle->opcodes, status);
}

template <typename Handle>
void cleanup_descriptors_v3(Handle* handle, TembeamCudaV2CallStatus* status) {
    cleanup_pointer(handle->map_fields, status);
    cleanup_pointer(handle->map_axes, status);
    cleanup_pointer(handle->maps, status);
    cleanup_pointer(handle->multipoles, status);
    cleanup_pointer(handle->gaps, status);
    cleanup_pointer(handle->glasers, status);
    cleanup_pointer(handle->uniforms, status);
    cleanup_pointer(handle->opcodes, status);
}

bool validate_program_view(const StaticProgramV2F64View* program) {
    return program != nullptr &&
        pointer_count_valid(program->uniforms, program->uniform_count) &&
        pointer_count_valid(program->glasers, program->glaser_count) &&
        pointer_count_valid(program->gaps, program->gap_count) &&
        pointer_count_valid(program->multipoles, program->multipole_count) &&
        validate_opcodes(program->opcodes, program->opcode_count,
                         program->uniform_count, program->glaser_count,
                         program->gap_count, program->multipole_count) &&
        program->opcode_count <= SIZE_MAX / sizeof(StaticOpcodeV2) &&
        program->uniform_count <= SIZE_MAX / sizeof(StaticUniformF64) &&
        program->glaser_count <= SIZE_MAX / sizeof(StaticGlaserF64) &&
        program->gap_count <= SIZE_MAX / sizeof(StaticGapF64) &&
        program->multipole_count <= SIZE_MAX / sizeof(StaticMultipoleF64);
}

bool validate_program_view(const StaticProgramV2F32View* program) {
    return program != nullptr &&
        pointer_count_valid(program->uniforms, program->uniform_count) &&
        pointer_count_valid(program->glasers, program->glaser_count) &&
        pointer_count_valid(program->gaps, program->gap_count) &&
        pointer_count_valid(program->multipoles, program->multipole_count) &&
        validate_opcodes(program->opcodes, program->opcode_count,
                         program->uniform_count, program->glaser_count,
                         program->gap_count, program->multipole_count) &&
        program->opcode_count <= SIZE_MAX / sizeof(StaticOpcodeV2) &&
        program->uniform_count <= SIZE_MAX / sizeof(StaticUniformF32) &&
        program->glaser_count <= SIZE_MAX / sizeof(StaticGlaserF32) &&
        program->gap_count <= SIZE_MAX / sizeof(StaticGapF32) &&
        program->multipole_count <= SIZE_MAX / sizeof(StaticMultipoleF32);
}

template <typename T>
cudaError_t allocate_and_upload(T*& device, const T* host, std::size_t count) {
    if (count == 0) return cudaSuccess;
    cudaError_t error = cudaMalloc(reinterpret_cast<void**>(&device), count * sizeof(T));
    if (error == cudaSuccess)
        error = cudaMemcpy(device, host, count * sizeof(T), cudaMemcpyHostToDevice);
    return error;
}

cudaError_t allocate_and_upload_bytes(void*& device, const void* host,
                                      std::size_t bytes) {
    if (bytes == 0) return cudaSuccess;
    cudaError_t error = cudaMalloc(&device, bytes);
    if (error == cudaSuccess)
        error = cudaMemcpy(device, host, bytes, cudaMemcpyHostToDevice);
    return error;
}

cudaError_t allocate_prepared_v3(void** device, std::size_t bytes) {
    if (bytes == 0) return cudaSuccess;
    return cudaMalloc(device, bytes);
}

cudaError_t upload_prepared_v3(void* device, const void* host,
                               std::size_t bytes) {
    if (bytes == 0) return cudaSuccess;
    return cudaMemcpy(device, host, bytes, cudaMemcpyHostToDevice);
}

template <typename T>
cudaError_t allocate_and_upload_prepared_v3(T*& device, const T* host,
                                            std::size_t count) {
    if (count == 0) return cudaSuccess;
    cudaError_t error = allocate_prepared_v3(
        reinterpret_cast<void**>(&device), count * sizeof(T));
    if (error == cudaSuccess)
        error = upload_prepared_v3(device, host, count * sizeof(T));
    return error;
}

cudaError_t allocate_and_upload_prepared_v3_bytes(
    void*& device, const void* host, std::size_t bytes) {
    if (bytes == 0) return cudaSuccess;
    cudaError_t error = allocate_prepared_v3(&device, bytes);
    if (error == cudaSuccess)
        error = upload_prepared_v3(device, host, bytes);
    return error;
}

bool add_resident_bytes(std::size_t count, std::size_t item_size,
                        std::size_t* total) {
    if (total == nullptr || (count != 0 && item_size > (SIZE_MAX-*total)/count))
        return false;
    *total += count*item_size;
    return true;
}

template <typename State>
bool valid_run_inputs(std::size_t particle_count, State* x, State* y, State* z,
                      State* px, State* py, State* pz, double* work,
                      std::uint64_t* failure_particle,
                      std::uint64_t* failure_step,
                      std::uint64_t* failure_opcode,
                      std::uint32_t* failure_stage) {
    return particle_count > 0 && x != nullptr &&
        y != nullptr && z != nullptr && px != nullptr && py != nullptr &&
        pz != nullptr && work != nullptr && failure_particle != nullptr &&
        failure_step != nullptr && failure_opcode != nullptr &&
        failure_stage != nullptr;
}

template <typename State>
cudaError_t configure_resident_events_v1(
    ResidentEventWorkspaceV1<State>& destination,
    std::size_t particle_count,
    const TembeamCudaResidentPlaneV1* host_planes,
    std::size_t plane_count, std::size_t event_capacity,
    TembeamCudaV2CallStatus* call_status) {
    if (destination.configured || host_planes == nullptr || plane_count == 0 ||
        event_capacity == 0 || particle_count == 0 ||
        plane_count > SIZE_MAX / sizeof(TembeamCudaResidentPlaneV1) ||
        event_capacity >
            SIZE_MAX / sizeof(TembeamCudaResidentPlaneEventV1)) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return cudaErrorInvalidValue;
    }
    const unsigned long long particle_count_u64 =
        static_cast<unsigned long long>(particle_count);
    const unsigned long long plane_count_u64 =
        static_cast<unsigned long long>(plane_count);
    if (plane_count_u64 > ULLONG_MAX / particle_count_u64) {
        record_primary(call_status, cudaErrorInvalidConfiguration,
                       PHASE_VALIDATE);
        return cudaErrorInvalidConfiguration;
    }
    const unsigned long long pairs_per_step =
        particle_count_u64 * plane_count_u64;
    if (pairs_per_step > ULLONG_MAX / STEPS_PER_LAUNCH) {
        record_primary(call_status, cudaErrorInvalidConfiguration,
                       PHASE_VALIDATE);
        return cudaErrorInvalidConfiguration;
    }
    const unsigned long long attempts_per_launch =
        pairs_per_step * STEPS_PER_LAUNCH;
    if (static_cast<unsigned long long>(event_capacity) >
        ULLONG_MAX - attempts_per_launch) {
        record_primary(call_status, cudaErrorInvalidConfiguration,
                       PHASE_VALIDATE);
        return cudaErrorInvalidConfiguration;
    }
    for (std::size_t index = 0; index < plane_count; ++index) {
        if (!valid_resident_plane(host_planes[index])) {
            record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
            return cudaErrorInvalidValue;
        }
    }
    const std::size_t plane_bytes =
        plane_count * sizeof(TembeamCudaResidentPlaneV1);
    const std::size_t event_bytes =
        event_capacity * sizeof(TembeamCudaResidentPlaneEventV1);
    if (plane_bytes > SIZE_MAX - event_bytes ||
        plane_bytes + event_bytes >
            SIZE_MAX - sizeof(ResidentEventCountersV1)) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return cudaErrorInvalidValue;
    }

    ResidentEventWorkspaceV1<State> next;
    cudaError_t error = cudaMalloc(
        reinterpret_cast<void**>(&next.planes), plane_bytes);
    if (error == cudaSuccess) error = cudaMalloc(
        reinterpret_cast<void**>(&next.events), event_bytes);
    if (error == cudaSuccess) error = cudaMalloc(
        reinterpret_cast<void**>(&next.counters),
        sizeof(ResidentEventCountersV1));
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_ALLOCATE_WORKSPACE);
        cleanup_resident_event_workspace(next, call_status);
        return error;
    }
    error = cudaMemcpy(next.planes, host_planes, plane_bytes,
                       cudaMemcpyHostToDevice);
    if (error == cudaSuccess)
        error = cudaMemset(next.events, 0, event_bytes);
    if (error == cudaSuccess) {
        const ResidentEventCountersV1 initial_counters{};
        error = cudaMemcpy(next.counters, &initial_counters,
                           sizeof(initial_counters), cudaMemcpyHostToDevice);
    }
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_UPLOAD_PROGRAM);
        cleanup_resident_event_workspace(next, call_status);
        return error;
    }
    next.plane_count = plane_count;
    next.event_capacity = event_capacity;
    next.resident_bytes = plane_bytes + event_bytes +
        sizeof(ResidentEventCountersV1);
    next.descriptor_upload_count = 1;
    next.configured = true;
    destination = next;
    return cudaSuccess;
}

template <typename State>
cudaError_t configure_resident_apertures_v2(
    ResidentApertureWorkspaceV2<State>& destination,
    PreparedWorkspace<State>& state,
    std::size_t particle_count,
    const TembeamCudaResidentPlaneV1* host_planes,
    std::size_t plane_count,
    const TembeamCudaResidentApertureV2* host_apertures,
    std::size_t aperture_count,
    const TembeamCudaResidentTrackingDomainV2* host_domains,
    std::size_t domain_count, std::size_t event_capacity,
    bool track_energy_drift, double diagnostic_mass,
    TembeamCudaV2CallStatus* call_status) {
    if (destination.configured ||
        !pointer_count_valid(host_planes, plane_count) ||
        !pointer_count_valid(host_apertures, aperture_count) ||
        !pointer_count_valid(host_domains, domain_count) ||
        (plane_count == 0 && aperture_count == 0 && domain_count == 0) ||
        event_capacity == 0 || particle_count == 0 ||
        plane_count > SIZE_MAX / sizeof(TembeamCudaResidentPlaneV1) ||
        aperture_count > SIZE_MAX / sizeof(TembeamCudaResidentApertureV2) ||
        domain_count >
            SIZE_MAX / sizeof(TembeamCudaResidentTrackingDomainV2) ||
        event_capacity >
            SIZE_MAX / sizeof(TembeamCudaResidentGeometryEventV2) ||
        particle_count >
            SIZE_MAX / sizeof(TembeamCudaResidentGeometryParticleStatusV2) ||
        (track_energy_drift &&
         (!isfinite(diagnostic_mass) || diagnostic_mass <= 0.0 ||
          particle_count > SIZE_MAX / (2 * sizeof(double))))) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return cudaErrorInvalidValue;
    }
    const unsigned long long particles =
        static_cast<unsigned long long>(particle_count);
    const unsigned long long descriptors =
        static_cast<unsigned long long>(plane_count) +
        static_cast<unsigned long long>(aperture_count) +
        static_cast<unsigned long long>(domain_count);
    if (descriptors > ULLONG_MAX / particles ||
        descriptors * particles > ULLONG_MAX / STEPS_PER_LAUNCH ||
        static_cast<unsigned long long>(event_capacity) >
            ULLONG_MAX - descriptors * particles * STEPS_PER_LAUNCH) {
        record_primary(call_status, cudaErrorInvalidConfiguration,
                       PHASE_VALIDATE);
        return cudaErrorInvalidConfiguration;
    }
    for (std::size_t index = 0; index < plane_count; ++index) {
        if (!valid_resident_plane(host_planes[index])) {
            record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
            return cudaErrorInvalidValue;
        }
    }
    for (std::size_t index = 0; index < aperture_count; ++index) {
        if (!valid_resident_aperture(host_apertures[index])) {
            record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
            return cudaErrorInvalidValue;
        }
    }
    for (std::size_t index = 0; index < domain_count; ++index) {
        if (!valid_resident_tracking_domain(host_domains[index])) {
            record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
            return cudaErrorInvalidValue;
        }
    }
    const std::size_t plane_bytes =
        plane_count * sizeof(TembeamCudaResidentPlaneV1);
    const std::size_t aperture_bytes =
        aperture_count * sizeof(TembeamCudaResidentApertureV2);
    const std::size_t domain_bytes =
        domain_count * sizeof(TembeamCudaResidentTrackingDomainV2);
    const std::size_t event_bytes =
        event_capacity * sizeof(TembeamCudaResidentGeometryEventV2);
    const std::size_t status_bytes = particle_count *
        sizeof(TembeamCudaResidentGeometryParticleStatusV2);
    const std::size_t conservation_bytes = track_energy_drift ?
        particle_count * 2 * sizeof(double) : 0;
    if (plane_bytes > SIZE_MAX - aperture_bytes ||
        plane_bytes + aperture_bytes > SIZE_MAX - domain_bytes ||
        plane_bytes + aperture_bytes + domain_bytes > SIZE_MAX - event_bytes ||
        plane_bytes + aperture_bytes + domain_bytes + event_bytes >
            SIZE_MAX - status_bytes ||
        plane_bytes + aperture_bytes + domain_bytes + event_bytes +
            status_bytes > SIZE_MAX - conservation_bytes ||
        plane_bytes + aperture_bytes + domain_bytes + event_bytes +
            status_bytes + conservation_bytes >
            SIZE_MAX - sizeof(ResidentApertureCountersV2)) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return cudaErrorInvalidValue;
    }

    ResidentApertureWorkspaceV2<State> next;
    cudaError_t error = cudaSuccess;
    if (plane_bytes > 0) error = cudaMalloc(
        reinterpret_cast<void**>(&next.planes), plane_bytes);
    if (error == cudaSuccess && aperture_bytes > 0) error = cudaMalloc(
        reinterpret_cast<void**>(&next.apertures), aperture_bytes);
    if (error == cudaSuccess && domain_bytes > 0) error = cudaMalloc(
        reinterpret_cast<void**>(&next.domains), domain_bytes);
    if (error == cudaSuccess) error = cudaMalloc(
        reinterpret_cast<void**>(&next.events), event_bytes);
    if (error == cudaSuccess) error = cudaMalloc(
        reinterpret_cast<void**>(&next.statuses), status_bytes);
    if (error == cudaSuccess && track_energy_drift) error = cudaMalloc(
        reinterpret_cast<void**>(&next.initial_kinetic_energy_j),
        particle_count * sizeof(double));
    if (error == cudaSuccess && track_energy_drift) error = cudaMalloc(
        reinterpret_cast<void**>(&next.maximum_relative_energy_drift),
        particle_count * sizeof(double));
    if (error == cudaSuccess) error = cudaMalloc(
        reinterpret_cast<void**>(&next.counters),
        sizeof(ResidentApertureCountersV2));
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_ALLOCATE_WORKSPACE);
        cleanup_resident_aperture_workspace(next, call_status);
        return error;
    }
    if (plane_bytes > 0) error = cudaMemcpy(
        next.planes, host_planes, plane_bytes, cudaMemcpyHostToDevice);
    if (error == cudaSuccess && aperture_bytes > 0) error = cudaMemcpy(
        next.apertures, host_apertures, aperture_bytes,
        cudaMemcpyHostToDevice);
    if (error == cudaSuccess && domain_bytes > 0) error = cudaMemcpy(
        next.domains, host_domains, domain_bytes, cudaMemcpyHostToDevice);
    if (error == cudaSuccess) error = cudaMemset(next.events, 0, event_bytes);
    if (error == cudaSuccess) error = cudaMemset(
        next.statuses, 0, status_bytes);
    const ResidentApertureCountersV2 initial_counters{
        0, 0, static_cast<unsigned long long>(particle_count), 0, 0, 0};
    if (error == cudaSuccess) error = cudaMemcpy(
        next.counters, &initial_counters, sizeof(initial_counters),
        cudaMemcpyHostToDevice);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_UPLOAD_PROGRAM);
        cleanup_resident_aperture_workspace(next, call_status);
        return error;
    }
    error = reset_static_failure_candidates(
        state.static_failures, particle_count);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_UPLOAD_STATE);
        cleanup_resident_aperture_workspace(next, call_status);
        return error;
    }
    dim3 blocks;
    error = static_launch_blocks(particle_count, &blocks);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_LAUNCH);
        cleanup_resident_aperture_workspace(next, call_status);
        return error;
    }
    initialize_resident_geometry_v2<State>
        <<<blocks, THREADS_PER_BLOCK>>>(
            state.x, state.y, state.z, state.px, state.py, state.pz,
            particle_count, next.planes, plane_count,
            next.apertures, aperture_count, next.domains, domain_count,
            next.events,
            event_capacity, next.statuses, next.counters, state.static_failures,
            diagnostic_mass, next.initial_kinetic_energy_j,
            next.maximum_relative_energy_drift);
    error = cudaGetLastError();
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_LAUNCH);
        cleanup_resident_aperture_workspace(next, call_status);
        return error;
    }
    ResidentApertureCountersV2 counters{};
    error = cudaMemcpy(&counters, next.counters, sizeof(counters),
                       cudaMemcpyDeviceToHost);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_COPY_FAILURE);
        cleanup_resident_aperture_workspace(next, call_status);
        return error;
    }
    TembeamStaticFailureRecordV1 failure{};
    error = download_static_failure(
        state.static_failures, particle_count, true, &failure);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_COPY_FAILURE);
        cleanup_resident_aperture_workspace(next, call_status);
        return error;
    }
    next.plane_count = plane_count;
    next.aperture_count = aperture_count;
    next.domain_count = domain_count;
    next.event_capacity = event_capacity;
    next.event_count = static_cast<std::size_t>(
        counters.attempted < event_capacity ? counters.attempted :
        static_cast<unsigned long long>(event_capacity));
    next.particle_count = particle_count;
    next.resident_bytes = plane_bytes + aperture_bytes + domain_bytes +
        event_bytes + status_bytes + conservation_bytes +
        sizeof(ResidentApertureCountersV2);
    next.resident_conservation_bytes = conservation_bytes;
    next.diagnostic_mass = track_energy_drift ? diagnostic_mass : 0.0;
    next.conservation_tracked = track_energy_drift;
    next.descriptor_upload_count = 1;
    next.overflow_count = counters.overflow;
    next.active_count = counters.active_count;
    next.absorbed_count = counters.absorbed_count;
    next.exited_count = counters.exited_count;
    next.last_terminal_step = counters.last_terminal_step_plus_one == 0 ?
        NO_FAILURE : counters.last_terminal_step_plus_one - 1;
    if (failure.present != 0U) {
        next.failed = true;
        next.failure_kind =
            failure.kind == STATIC_FAILURE_OVERFLOW ? 3U : 2U;
        next.failure_particle = failure.particle_index;
        next.failure_step = NO_FAILURE;
        next.failure_opcode = NO_FAILURE;
    }
    next.configured = true;
    destination = next;
    return cudaSuccess;
}

}  // namespace

extern "C" int tembeam_cuda_prepare_static_program_v2_f64(
    int device_index, const StaticProgramV2F64View* program,
    void** out_handle, TembeamCudaV2CallStatus* call_status) {
    if (out_handle != nullptr) *out_handle = nullptr;
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    if (out_handle == nullptr || !validate_program_view(program)) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(device_index);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_SELECT_DEVICE); return static_cast<int>(error);
    }
    PreparedProgramF64* handle = new (std::nothrow) PreparedProgramF64();
    if (handle == nullptr) {
        record_primary(call_status, cudaErrorMemoryAllocation, PHASE_ALLOCATE_PROGRAM);
        return static_cast<int>(cudaErrorMemoryAllocation);
    }
    handle->device_index = device_index;
    handle->opcode_count = program->opcode_count;
    handle->uniform_count = program->uniform_count;
    handle->glaser_count = program->glaser_count;
    handle->gap_count = program->gap_count;
    handle->multipole_count = program->multipole_count;
#define TEMBEAM_PREPARE_UPLOAD_F64(member, count_member) do { \
    error = allocate_and_upload(handle->member, program->member, program->count_member); \
    if (error != cudaSuccess) { record_primary(call_status, error, PHASE_UPLOAD_PROGRAM); goto fail_prepare_f64; } \
} while (0)
    TEMBEAM_PREPARE_UPLOAD_F64(opcodes, opcode_count);
    TEMBEAM_PREPARE_UPLOAD_F64(uniforms, uniform_count);
    TEMBEAM_PREPARE_UPLOAD_F64(glasers, glaser_count);
    TEMBEAM_PREPARE_UPLOAD_F64(gaps, gap_count);
    TEMBEAM_PREPARE_UPLOAD_F64(multipoles, multipole_count);
#undef TEMBEAM_PREPARE_UPLOAD_F64
    handle->resident_bytes = program->opcode_count * sizeof(StaticOpcodeV2) +
        program->uniform_count * sizeof(StaticUniformF64) +
        program->glaser_count * sizeof(StaticGlaserF64) +
        program->gap_count * sizeof(StaticGapF64) +
        program->multipole_count * sizeof(StaticMultipoleF64);
    *out_handle = handle;
    return status_code(call_status);
fail_prepare_f64:
    cleanup_descriptors(handle, call_status);
    delete handle;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_prepare_static_program_v2_f32(
    int device_index, const StaticProgramV2F32View* program,
    void** out_handle, TembeamCudaV2CallStatus* call_status) {
    if (out_handle != nullptr) *out_handle = nullptr;
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    if (out_handle == nullptr || !validate_program_view(program)) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(device_index);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_SELECT_DEVICE); return static_cast<int>(error);
    }
    PreparedProgramF32* handle = new (std::nothrow) PreparedProgramF32();
    if (handle == nullptr) {
        record_primary(call_status, cudaErrorMemoryAllocation, PHASE_ALLOCATE_PROGRAM);
        return static_cast<int>(cudaErrorMemoryAllocation);
    }
    handle->device_index = device_index;
    handle->opcode_count = program->opcode_count;
    handle->uniform_count = program->uniform_count;
    handle->glaser_count = program->glaser_count;
    handle->gap_count = program->gap_count;
    handle->multipole_count = program->multipole_count;
#define TEMBEAM_PREPARE_UPLOAD_F32(member, count_member) do { \
    error = allocate_and_upload(handle->member, program->member, program->count_member); \
    if (error != cudaSuccess) { record_primary(call_status, error, PHASE_UPLOAD_PROGRAM); goto fail_prepare_f32; } \
} while (0)
    TEMBEAM_PREPARE_UPLOAD_F32(opcodes, opcode_count);
    TEMBEAM_PREPARE_UPLOAD_F32(uniforms, uniform_count);
    TEMBEAM_PREPARE_UPLOAD_F32(glasers, glaser_count);
    TEMBEAM_PREPARE_UPLOAD_F32(gaps, gap_count);
    TEMBEAM_PREPARE_UPLOAD_F32(multipoles, multipole_count);
#undef TEMBEAM_PREPARE_UPLOAD_F32
    handle->resident_bytes = program->opcode_count * sizeof(StaticOpcodeV2) +
        program->uniform_count * sizeof(StaticUniformF32) +
        program->glaser_count * sizeof(StaticGlaserF32) +
        program->gap_count * sizeof(StaticGapF32) +
        program->multipole_count * sizeof(StaticMultipoleF32);
    *out_handle = handle;
    return status_code(call_status);
fail_prepare_f32:
    cleanup_descriptors(handle, call_status);
    delete handle;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_prepare_static_program_v3_f64(
    int device_index, const StaticProgramV3F64View* program,
    int mixed_fields, void** out_handle,
    TembeamCudaV2CallStatus* call_status) {
    if (out_handle != nullptr) *out_handle = nullptr;
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    if (out_handle == nullptr || !validate_program_view(program,mixed_fields)) {
        record_primary(call_status,cudaErrorInvalidValue,PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const std::size_t map_scalar_size = mixed_fields==0 ?
        sizeof(double) : sizeof(float);
    std::size_t resident_bytes=0;
    if (!add_resident_bytes(program->opcode_count,sizeof(StaticOpcodeV2),
                            &resident_bytes) ||
        !add_resident_bytes(program->uniform_count,sizeof(StaticUniformF64),
                            &resident_bytes) ||
        !add_resident_bytes(program->glaser_count,sizeof(StaticGlaserF64),
                            &resident_bytes) ||
        !add_resident_bytes(program->gap_count,sizeof(StaticGapF64),
                            &resident_bytes) ||
        !add_resident_bytes(program->multipole_count,
                            sizeof(StaticMultipoleF64),&resident_bytes) ||
        !add_resident_bytes(program->map_count,sizeof(RectilinearMapV3),
                            &resident_bytes) ||
        !add_resident_bytes(program->map_axis_scalar_count,map_scalar_size,
                            &resident_bytes) ||
        !add_resident_bytes(program->map_field_scalar_count,map_scalar_size,
                            &resident_bytes)) {
        record_primary(call_status,cudaErrorInvalidValue,PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error=cudaSetDevice(device_index);
    if (error!=cudaSuccess) {
        record_primary(call_status,error,PHASE_SELECT_DEVICE);
        return static_cast<int>(error);
    }
    PreparedProgramV3F64* handle=new (std::nothrow) PreparedProgramV3F64();
    if (handle==nullptr) {
        record_primary(call_status,cudaErrorMemoryAllocation,
                       PHASE_ALLOCATE_PROGRAM);
        return static_cast<int>(cudaErrorMemoryAllocation);
    }
    handle->device_index=device_index;
    handle->mixed_fields=mixed_fields;
    handle->opcode_count=program->opcode_count;
    handle->uniform_count=program->uniform_count;
    handle->glaser_count=program->glaser_count;
    handle->gap_count=program->gap_count;
    handle->multipole_count=program->multipole_count;
    handle->map_count=program->map_count;
    handle->map_axis_scalar_count=program->map_axis_scalar_count;
    handle->map_field_scalar_count=program->map_field_scalar_count;
    handle->resident_bytes=resident_bytes;
    handle->map_descriptor_bytes=program->map_count*sizeof(RectilinearMapV3);
    handle->map_axis_bytes=program->map_axis_scalar_count*map_scalar_size;
    handle->map_field_bytes=program->map_field_scalar_count*map_scalar_size;
#define TEMBEAM_PREPARE_UPLOAD_V3_F64(member,count_member) do { \
    error=allocate_and_upload_prepared_v3(handle->member,program->member,program->count_member); \
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_UPLOAD_PROGRAM);goto fail_prepare_v3_f64;} \
} while(0)
    TEMBEAM_PREPARE_UPLOAD_V3_F64(opcodes,opcode_count);
    TEMBEAM_PREPARE_UPLOAD_V3_F64(uniforms,uniform_count);
    TEMBEAM_PREPARE_UPLOAD_V3_F64(glasers,glaser_count);
    TEMBEAM_PREPARE_UPLOAD_V3_F64(gaps,gap_count);
    TEMBEAM_PREPARE_UPLOAD_V3_F64(multipoles,multipole_count);
    TEMBEAM_PREPARE_UPLOAD_V3_F64(maps,map_count);
#undef TEMBEAM_PREPARE_UPLOAD_V3_F64
    error=allocate_and_upload_prepared_v3_bytes(
        handle->map_axes,program->map_axes,handle->map_axis_bytes);
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_UPLOAD_PROGRAM);goto fail_prepare_v3_f64;}
    error=allocate_and_upload_prepared_v3_bytes(
        handle->map_fields,program->map_fields,handle->map_field_bytes);
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_UPLOAD_PROGRAM);goto fail_prepare_v3_f64;}
    *out_handle=handle;
    return status_code(call_status);
fail_prepare_v3_f64:
    cleanup_descriptors_v3(handle,call_status);
    delete handle;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_prepare_static_program_v3_f32(
    int device_index, const StaticProgramV3F32View* program,
    void** out_handle, TembeamCudaV2CallStatus* call_status) {
    if (out_handle != nullptr) *out_handle = nullptr;
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    if (out_handle == nullptr || !validate_program_view(program)) {
        record_primary(call_status,cudaErrorInvalidValue,PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    std::size_t resident_bytes=0;
    if (!add_resident_bytes(program->opcode_count,sizeof(StaticOpcodeV2),
                            &resident_bytes) ||
        !add_resident_bytes(program->uniform_count,sizeof(StaticUniformF32),
                            &resident_bytes) ||
        !add_resident_bytes(program->glaser_count,sizeof(StaticGlaserF32),
                            &resident_bytes) ||
        !add_resident_bytes(program->gap_count,sizeof(StaticGapF32),
                            &resident_bytes) ||
        !add_resident_bytes(program->multipole_count,
                            sizeof(StaticMultipoleF32),&resident_bytes) ||
        !add_resident_bytes(program->map_count,sizeof(RectilinearMapV3),
                            &resident_bytes) ||
        !add_resident_bytes(program->map_axis_scalar_count,sizeof(float),
                            &resident_bytes) ||
        !add_resident_bytes(program->map_field_scalar_count,sizeof(float),
                            &resident_bytes)) {
        record_primary(call_status,cudaErrorInvalidValue,PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error=cudaSetDevice(device_index);
    if (error!=cudaSuccess) {
        record_primary(call_status,error,PHASE_SELECT_DEVICE);
        return static_cast<int>(error);
    }
    PreparedProgramV3F32* handle=new (std::nothrow) PreparedProgramV3F32();
    if (handle==nullptr) {
        record_primary(call_status,cudaErrorMemoryAllocation,
                       PHASE_ALLOCATE_PROGRAM);
        return static_cast<int>(cudaErrorMemoryAllocation);
    }
    handle->device_index=device_index;
    handle->opcode_count=program->opcode_count;
    handle->uniform_count=program->uniform_count;
    handle->glaser_count=program->glaser_count;
    handle->gap_count=program->gap_count;
    handle->multipole_count=program->multipole_count;
    handle->map_count=program->map_count;
    handle->map_axis_scalar_count=program->map_axis_scalar_count;
    handle->map_field_scalar_count=program->map_field_scalar_count;
    handle->resident_bytes=resident_bytes;
    handle->map_descriptor_bytes=program->map_count*sizeof(RectilinearMapV3);
    handle->map_axis_bytes=program->map_axis_scalar_count*sizeof(float);
    handle->map_field_bytes=program->map_field_scalar_count*sizeof(float);
#define TEMBEAM_PREPARE_UPLOAD_V3_F32(member,count_member) do { \
    error=allocate_and_upload_prepared_v3(handle->member,program->member,program->count_member); \
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_UPLOAD_PROGRAM);goto fail_prepare_v3_f32;} \
} while(0)
    TEMBEAM_PREPARE_UPLOAD_V3_F32(opcodes,opcode_count);
    TEMBEAM_PREPARE_UPLOAD_V3_F32(uniforms,uniform_count);
    TEMBEAM_PREPARE_UPLOAD_V3_F32(glasers,glaser_count);
    TEMBEAM_PREPARE_UPLOAD_V3_F32(gaps,gap_count);
    TEMBEAM_PREPARE_UPLOAD_V3_F32(multipoles,multipole_count);
    TEMBEAM_PREPARE_UPLOAD_V3_F32(maps,map_count);
    TEMBEAM_PREPARE_UPLOAD_V3_F32(map_axes,map_axis_scalar_count);
    TEMBEAM_PREPARE_UPLOAD_V3_F32(map_fields,map_field_scalar_count);
#undef TEMBEAM_PREPARE_UPLOAD_V3_F32
    *out_handle=handle;
    return status_code(call_status);
fail_prepare_v3_f32:
    cleanup_descriptors_v3(handle,call_status);
    delete handle;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_run_prepared_static_program_v2_f64(
    void* opaque, std::size_t particle_count,
    double* host_x, double* host_y, double* host_z,
    double* host_px, double* host_py, double* host_pz,
    double charge, double mass, double dt, std::uint64_t step_count,
    double remainder_dt, int integrator, int mixed_fields, double* host_work,
    std::uint64_t* failure_particle, std::uint64_t* failure_step,
    std::uint64_t* failure_opcode, std::uint32_t* failure_stage,
    TembeamCudaV2CallStatus* call_status) {
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    if (failure_particle != nullptr) *failure_particle = NO_FAILURE;
    if (failure_step != nullptr) *failure_step = NO_FAILURE;
    if (failure_opcode != nullptr) *failure_opcode = NO_FAILURE;
    if (failure_stage != nullptr) *failure_stage = UINT_MAX;
    PreparedProgramF64* handle = static_cast<PreparedProgramF64*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V2_MAGIC_F64 ||
        handle->resident_state_loaded ||
        !valid_run_inputs(particle_count, host_x,host_y,host_z,host_px,host_py,host_pz,
                          host_work,failure_particle,failure_step,failure_opcode,failure_stage) ||
        !isfinite(charge) || !isfinite(mass) || !isfinite(dt) ||
        !isfinite(remainder_dt) || mass == 0.0 || dt <= 0.0 ||
        remainder_dt < 0.0 || remainder_dt >= dt ||
        (integrator != 0 && integrator != 1) ||
        (mixed_fields != 0 && mixed_fields != 1)) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(handle->device_index);
    if (error != cudaSuccess) {
        record_primary(call_status,error,PHASE_SELECT_DEVICE); return static_cast<int>(error);
    }
    error = grow_workspace(handle->workspace, handle->retired_workspace,
                           particle_count, call_status,
                           &handle->workspace_growth_count);
    if (error != cudaSuccess) return status_code(call_status);
    auto& w = handle->workspace;
    const std::size_t bytes = particle_count * sizeof(double);
#define TEMBEAM_COPY_H2D_F64(member) do { error = cudaMemcpy(w.member, host_##member, bytes, cudaMemcpyHostToDevice); if (error != cudaSuccess) { record_primary(call_status,error,PHASE_UPLOAD_STATE); return status_code(call_status); } } while (0)
    TEMBEAM_COPY_H2D_F64(x); TEMBEAM_COPY_H2D_F64(y); TEMBEAM_COPY_H2D_F64(z);
    TEMBEAM_COPY_H2D_F64(px); TEMBEAM_COPY_H2D_F64(py); TEMBEAM_COPY_H2D_F64(pz);
#undef TEMBEAM_COPY_H2D_F64
    error = cudaMemcpy(w.work, host_work, bytes, cudaMemcpyHostToDevice);
    if (error != cudaSuccess) { record_primary(call_status,error,PHASE_UPLOAD_STATE); return status_code(call_status); }
    error = reset_static_failure_candidates(w.static_failures,particle_count);
    if (error != cudaSuccess) { record_primary(call_status,error,PHASE_UPLOAD_STATE); return status_code(call_status); }
    dim3 blocks;
    error = static_launch_blocks(particle_count,&blocks);
    if (error != cudaSuccess) { record_primary(call_status,error,PHASE_LAUNCH); return status_code(call_status); }
    std::uint64_t completed = 0, remaining = step_count;
    bool failed = false;
    while (remaining > 0) {
        const unsigned int count = remaining > STEPS_PER_LAUNCH ? STEPS_PER_LAUNCH : static_cast<unsigned int>(remaining);
        error = launch_f64(integrator,mixed_fields,blocks,w.x,w.y,w.z,w.px,w.py,w.pz,
            particle_count,handle->opcodes,handle->opcode_count,handle->uniforms,
            handle->glasers,handle->gaps,handle->multipoles,charge,mass,dt,count,w.work,w.static_failures);
        if (error != cudaSuccess) { record_primary(call_status,error,PHASE_LAUNCH); return status_code(call_status); }
        TembeamStaticFailureRecordV1 failure{};
        error=download_static_failure(w.static_failures,particle_count,false,&failure);
        if (error != cudaSuccess) { record_primary(call_status,error,PHASE_COPY_FAILURE); return status_code(call_status); }
        if (failure.present != 0U) { export_static_failure(failure,completed,failure_particle,failure_step,failure_opcode,failure_stage); failed=true; break; }
        completed += count; remaining -= count;
    }
    if (!failed && remainder_dt > 0.0) {
        error = launch_f64(integrator,mixed_fields,blocks,w.x,w.y,w.z,w.px,w.py,w.pz,
            particle_count,handle->opcodes,handle->opcode_count,handle->uniforms,
            handle->glasers,handle->gaps,handle->multipoles,charge,mass,remainder_dt,1,w.work,w.static_failures);
        if (error != cudaSuccess) { record_primary(call_status,error,PHASE_LAUNCH); return status_code(call_status); }
        TembeamStaticFailureRecordV1 failure{};
        error=download_static_failure(w.static_failures,particle_count,false,&failure);
        if (error != cudaSuccess) { record_primary(call_status,error,PHASE_COPY_FAILURE); return status_code(call_status); }
        if (failure.present != 0U) { export_static_failure(failure,completed,failure_particle,failure_step,failure_opcode,failure_stage); failed=true; }
    }
    if (!failed) {
#define TEMBEAM_COPY_D2H_F64(member) do { error = cudaMemcpy(host_##member,w.member,bytes,cudaMemcpyDeviceToHost); if (error != cudaSuccess) { record_primary(call_status,error,PHASE_DOWNLOAD_STATE); return status_code(call_status); } } while (0)
        TEMBEAM_COPY_D2H_F64(x); TEMBEAM_COPY_D2H_F64(y); TEMBEAM_COPY_D2H_F64(z);
        TEMBEAM_COPY_D2H_F64(px); TEMBEAM_COPY_D2H_F64(py); TEMBEAM_COPY_D2H_F64(pz);
#undef TEMBEAM_COPY_D2H_F64
        error = cudaMemcpy(host_work,w.work,bytes,cudaMemcpyDeviceToHost);
        if (error != cudaSuccess) { record_primary(call_status,error,PHASE_DOWNLOAD_STATE); return status_code(call_status); }
    }
    ++handle->invocation_count;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_run_prepared_static_program_v2_f32(
    void* opaque, std::size_t particle_count,
    float* host_x, float* host_y, float* host_z,
    float* host_px, float* host_py, float* host_pz,
    float charge, float mass, float dt, std::uint64_t step_count,
    float remainder_dt, int integrator, double* host_work,
    std::uint64_t* failure_particle, std::uint64_t* failure_step,
    std::uint64_t* failure_opcode, std::uint32_t* failure_stage,
    TembeamCudaV2CallStatus* call_status) {
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    if (failure_particle != nullptr) *failure_particle = NO_FAILURE;
    if (failure_step != nullptr) *failure_step = NO_FAILURE;
    if (failure_opcode != nullptr) *failure_opcode = NO_FAILURE;
    if (failure_stage != nullptr) *failure_stage = UINT_MAX;
    PreparedProgramF32* handle = static_cast<PreparedProgramF32*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V2_MAGIC_F32 ||
        handle->resident_state_loaded ||
        !valid_run_inputs(particle_count,host_x,host_y,host_z,host_px,host_py,host_pz,
                          host_work,failure_particle,failure_step,failure_opcode,failure_stage) ||
        !isfinite(charge) || !isfinite(mass) || !isfinite(dt) ||
        !isfinite(remainder_dt) || mass == 0.0f || dt <= 0.0f ||
        remainder_dt < 0.0f || remainder_dt >= dt ||
        (integrator != 0 && integrator != 1)) {
        record_primary(call_status,cudaErrorInvalidValue,PHASE_VALIDATE); return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(handle->device_index);
    if (error != cudaSuccess) { record_primary(call_status,error,PHASE_SELECT_DEVICE); return static_cast<int>(error); }
    error = grow_workspace(handle->workspace,handle->retired_workspace,
                           particle_count,call_status,
                           &handle->workspace_growth_count);
    if (error != cudaSuccess) return status_code(call_status);
    auto& w = handle->workspace;
    const std::size_t state_bytes = particle_count * sizeof(float);
    const std::size_t work_bytes = particle_count * sizeof(double);
#define TEMBEAM_COPY_H2D_F32(member) do { error=cudaMemcpy(w.member,host_##member,state_bytes,cudaMemcpyHostToDevice); if(error!=cudaSuccess){record_primary(call_status,error,PHASE_UPLOAD_STATE);return status_code(call_status);} } while(0)
    TEMBEAM_COPY_H2D_F32(x); TEMBEAM_COPY_H2D_F32(y); TEMBEAM_COPY_H2D_F32(z);
    TEMBEAM_COPY_H2D_F32(px); TEMBEAM_COPY_H2D_F32(py); TEMBEAM_COPY_H2D_F32(pz);
#undef TEMBEAM_COPY_H2D_F32
    error=cudaMemcpy(w.work,host_work,work_bytes,cudaMemcpyHostToDevice);
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_UPLOAD_STATE);return status_code(call_status);}
    error=reset_static_failure_candidates(w.static_failures,particle_count);
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_UPLOAD_STATE);return status_code(call_status);}
    dim3 blocks;
    error=static_launch_blocks(particle_count,&blocks);
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_LAUNCH);return status_code(call_status);}
    std::uint64_t completed=0,remaining=step_count; bool failed=false;
    while(remaining>0){
        const unsigned int count=remaining>STEPS_PER_LAUNCH?STEPS_PER_LAUNCH:static_cast<unsigned int>(remaining);
        error=launch_f32(integrator,blocks,w.x,w.y,w.z,w.px,w.py,w.pz,particle_count,
            handle->opcodes,handle->opcode_count,handle->uniforms,handle->glasers,
            handle->gaps,handle->multipoles,charge,mass,dt,count,w.work,w.static_failures);
        if(error!=cudaSuccess){record_primary(call_status,error,PHASE_LAUNCH);return status_code(call_status);}
        TembeamStaticFailureRecordV1 failure{}; error=download_static_failure(w.static_failures,particle_count,false,&failure);
        if(error!=cudaSuccess){record_primary(call_status,error,PHASE_COPY_FAILURE);return status_code(call_status);}
        if(failure.present!=0U){export_static_failure(failure,completed,failure_particle,failure_step,failure_opcode,failure_stage);failed=true;break;}
        completed+=count;remaining-=count;
    }
    if(!failed&&remainder_dt>0.0f){
        error=launch_f32(integrator,blocks,w.x,w.y,w.z,w.px,w.py,w.pz,particle_count,
            handle->opcodes,handle->opcode_count,handle->uniforms,handle->glasers,
            handle->gaps,handle->multipoles,charge,mass,remainder_dt,1,w.work,w.static_failures);
        if(error!=cudaSuccess){record_primary(call_status,error,PHASE_LAUNCH);return status_code(call_status);}
        TembeamStaticFailureRecordV1 failure{};error=download_static_failure(w.static_failures,particle_count,false,&failure);
        if(error!=cudaSuccess){record_primary(call_status,error,PHASE_COPY_FAILURE);return status_code(call_status);}
        if(failure.present!=0U){export_static_failure(failure,completed,failure_particle,failure_step,failure_opcode,failure_stage);failed=true;}
    }
    if(!failed){
#define TEMBEAM_COPY_D2H_F32(member) do { error=cudaMemcpy(host_##member,w.member,state_bytes,cudaMemcpyDeviceToHost);if(error!=cudaSuccess){record_primary(call_status,error,PHASE_DOWNLOAD_STATE);return status_code(call_status);} } while(0)
        TEMBEAM_COPY_D2H_F32(x); TEMBEAM_COPY_D2H_F32(y); TEMBEAM_COPY_D2H_F32(z);
        TEMBEAM_COPY_D2H_F32(px); TEMBEAM_COPY_D2H_F32(py); TEMBEAM_COPY_D2H_F32(pz);
#undef TEMBEAM_COPY_D2H_F32
        error=cudaMemcpy(host_work,w.work,work_bytes,cudaMemcpyDeviceToHost);
        if(error!=cudaSuccess){record_primary(call_status,error,PHASE_DOWNLOAD_STATE);return status_code(call_status);}
    }
    ++handle->invocation_count;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_run_prepared_static_program_v3_f64(
    void* opaque, std::size_t particle_count,
    double* host_x, double* host_y, double* host_z,
    double* host_px, double* host_py, double* host_pz,
    double charge, double mass, double dt, std::uint64_t step_count,
    double remainder_dt, int integrator, double* host_work,
    std::uint64_t* failure_particle, std::uint64_t* failure_step,
    std::uint64_t* failure_opcode, std::uint32_t* failure_stage,
    TembeamCudaV2CallStatus* call_status) {
    if (call_status==nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    if (failure_particle!=nullptr) *failure_particle=NO_FAILURE;
    if (failure_step!=nullptr) *failure_step=NO_FAILURE;
    if (failure_opcode!=nullptr) *failure_opcode=NO_FAILURE;
    if (failure_stage!=nullptr) *failure_stage=UINT_MAX;
    PreparedProgramV3F64* handle=static_cast<PreparedProgramV3F64*>(opaque);
    if (handle==nullptr || handle->magic!=PREPARED_V3_MAGIC_F64 ||
        handle->resident_state_loaded ||
        !valid_run_inputs(particle_count,host_x,host_y,host_z,host_px,host_py,
                          host_pz,host_work,failure_particle,failure_step,
                          failure_opcode,failure_stage) ||
        !isfinite(charge) || !isfinite(mass) || !isfinite(dt) ||
        !isfinite(remainder_dt) || mass==0.0 || dt<=0.0 || step_count==0 ||
        remainder_dt<0.0 || remainder_dt>=dt ||
        (integrator!=0 && integrator!=1)) {
        record_primary(call_status,cudaErrorInvalidValue,PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error=cudaSetDevice(handle->device_index);
    if (error!=cudaSuccess) {
        record_primary(call_status,error,PHASE_SELECT_DEVICE);
        return status_code(call_status);
    }
    error=grow_workspace(handle->workspace,handle->retired_workspace,
                         particle_count,call_status,
                         &handle->workspace_growth_count);
    if (error!=cudaSuccess) return status_code(call_status);
    auto& w=handle->workspace;
    const std::size_t bytes=particle_count*sizeof(double);
#define TEMBEAM_COPY_H2D_V3_F64(member) do { \
    error=cudaMemcpy(w.member,host_##member,bytes,cudaMemcpyHostToDevice); \
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_UPLOAD_STATE);return status_code(call_status);} \
} while(0)
    TEMBEAM_COPY_H2D_V3_F64(x); TEMBEAM_COPY_H2D_V3_F64(y);
    TEMBEAM_COPY_H2D_V3_F64(z); TEMBEAM_COPY_H2D_V3_F64(px);
    TEMBEAM_COPY_H2D_V3_F64(py); TEMBEAM_COPY_H2D_V3_F64(pz);
#undef TEMBEAM_COPY_H2D_V3_F64
    error=cudaMemcpy(w.work,host_work,bytes,cudaMemcpyHostToDevice);
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_UPLOAD_STATE);return status_code(call_status);}
    error=reset_static_failure_candidates(w.static_failures,particle_count);
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_UPLOAD_STATE);return status_code(call_status);}
    dim3 blocks;
    error=static_launch_blocks(particle_count,&blocks);
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_LAUNCH);return status_code(call_status);}
    std::uint64_t completed=0,remaining=step_count;
    bool failed=false;
    while(remaining>0) {
        const unsigned int count=remaining>STEPS_PER_LAUNCH ?
            STEPS_PER_LAUNCH : static_cast<unsigned int>(remaining);
        error=launch_v3_f64(integrator,handle->mixed_fields,blocks,
            w.x,w.y,w.z,w.px,w.py,w.pz,particle_count,handle->opcodes,
            handle->opcode_count,handle->uniforms,handle->glasers,handle->gaps,
            handle->multipoles,handle->maps,handle->map_axes,
            handle->map_fields,charge,mass,dt,count,w.work,w.static_failures);
        if(error!=cudaSuccess){record_primary(call_status,error,PHASE_LAUNCH);return status_code(call_status);}
        TembeamStaticFailureRecordV1 failure{};
        error=download_static_failure(w.static_failures,particle_count,false,&failure);
        if(error!=cudaSuccess){record_primary(call_status,error,PHASE_COPY_FAILURE);return status_code(call_status);}
        if(failure.present!=0U){export_static_failure(failure,completed,failure_particle,failure_step,failure_opcode,failure_stage);failed=true;break;}
        completed+=count; remaining-=count;
    }
    if(!failed && remainder_dt>0.0) {
        error=launch_v3_f64(integrator,handle->mixed_fields,blocks,
            w.x,w.y,w.z,w.px,w.py,w.pz,particle_count,handle->opcodes,
            handle->opcode_count,handle->uniforms,handle->glasers,handle->gaps,
            handle->multipoles,handle->maps,handle->map_axes,
            handle->map_fields,charge,mass,remainder_dt,1,w.work,w.static_failures);
        if(error!=cudaSuccess){record_primary(call_status,error,PHASE_LAUNCH);return status_code(call_status);}
        TembeamStaticFailureRecordV1 failure{};
        error=download_static_failure(w.static_failures,particle_count,false,&failure);
        if(error!=cudaSuccess){record_primary(call_status,error,PHASE_COPY_FAILURE);return status_code(call_status);}
        if(failure.present!=0U){export_static_failure(failure,completed,failure_particle,failure_step,failure_opcode,failure_stage);failed=true;}
    }
    if(!failed) {
#define TEMBEAM_COPY_D2H_V3_F64(member) do { \
    error=cudaMemcpy(host_##member,w.member,bytes,cudaMemcpyDeviceToHost); \
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_DOWNLOAD_STATE);return status_code(call_status);} \
} while(0)
        TEMBEAM_COPY_D2H_V3_F64(x); TEMBEAM_COPY_D2H_V3_F64(y);
        TEMBEAM_COPY_D2H_V3_F64(z); TEMBEAM_COPY_D2H_V3_F64(px);
        TEMBEAM_COPY_D2H_V3_F64(py); TEMBEAM_COPY_D2H_V3_F64(pz);
#undef TEMBEAM_COPY_D2H_V3_F64
        error=cudaMemcpy(host_work,w.work,bytes,cudaMemcpyDeviceToHost);
        if(error!=cudaSuccess){record_primary(call_status,error,PHASE_DOWNLOAD_STATE);return status_code(call_status);}
    }
    ++handle->invocation_count;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_run_prepared_static_program_v3_f32(
    void* opaque, std::size_t particle_count,
    float* host_x, float* host_y, float* host_z,
    float* host_px, float* host_py, float* host_pz,
    float charge, float mass, float dt, std::uint64_t step_count,
    float remainder_dt, int integrator, double* host_work,
    std::uint64_t* failure_particle, std::uint64_t* failure_step,
    std::uint64_t* failure_opcode, std::uint32_t* failure_stage,
    TembeamCudaV2CallStatus* call_status) {
    if (call_status==nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    if (failure_particle!=nullptr) *failure_particle=NO_FAILURE;
    if (failure_step!=nullptr) *failure_step=NO_FAILURE;
    if (failure_opcode!=nullptr) *failure_opcode=NO_FAILURE;
    if (failure_stage!=nullptr) *failure_stage=UINT_MAX;
    PreparedProgramV3F32* handle=static_cast<PreparedProgramV3F32*>(opaque);
    if (handle==nullptr || handle->magic!=PREPARED_V3_MAGIC_F32 ||
        handle->resident_state_loaded ||
        !valid_run_inputs(particle_count,host_x,host_y,host_z,host_px,host_py,
                          host_pz,host_work,failure_particle,failure_step,
                          failure_opcode,failure_stage) ||
        !isfinite(charge) || !isfinite(mass) || !isfinite(dt) ||
        !isfinite(remainder_dt) || mass==0.0f || dt<=0.0f || step_count==0 ||
        remainder_dt<0.0f || remainder_dt>=dt ||
        (integrator!=0 && integrator!=1)) {
        record_primary(call_status,cudaErrorInvalidValue,PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error=cudaSetDevice(handle->device_index);
    if (error!=cudaSuccess) {
        record_primary(call_status,error,PHASE_SELECT_DEVICE);
        return status_code(call_status);
    }
    error=grow_workspace(handle->workspace,handle->retired_workspace,
                         particle_count,call_status,
                         &handle->workspace_growth_count);
    if (error!=cudaSuccess) return status_code(call_status);
    auto& w=handle->workspace;
    const std::size_t state_bytes=particle_count*sizeof(float);
    const std::size_t work_bytes=particle_count*sizeof(double);
#define TEMBEAM_COPY_H2D_V3_F32(member) do { \
    error=cudaMemcpy(w.member,host_##member,state_bytes,cudaMemcpyHostToDevice); \
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_UPLOAD_STATE);return status_code(call_status);} \
} while(0)
    TEMBEAM_COPY_H2D_V3_F32(x); TEMBEAM_COPY_H2D_V3_F32(y);
    TEMBEAM_COPY_H2D_V3_F32(z); TEMBEAM_COPY_H2D_V3_F32(px);
    TEMBEAM_COPY_H2D_V3_F32(py); TEMBEAM_COPY_H2D_V3_F32(pz);
#undef TEMBEAM_COPY_H2D_V3_F32
    error=cudaMemcpy(w.work,host_work,work_bytes,cudaMemcpyHostToDevice);
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_UPLOAD_STATE);return status_code(call_status);}
    error=reset_static_failure_candidates(w.static_failures,particle_count);
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_UPLOAD_STATE);return status_code(call_status);}
    dim3 blocks;
    error=static_launch_blocks(particle_count,&blocks);
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_LAUNCH);return status_code(call_status);}
    std::uint64_t completed=0,remaining=step_count;
    bool failed=false;
    while(remaining>0) {
        const unsigned int count=remaining>STEPS_PER_LAUNCH ?
            STEPS_PER_LAUNCH : static_cast<unsigned int>(remaining);
        error=launch_v3_f32(integrator,blocks,w.x,w.y,w.z,w.px,w.py,w.pz,
            particle_count,handle->opcodes,handle->opcode_count,
            handle->uniforms,handle->glasers,handle->gaps,handle->multipoles,
            handle->maps,handle->map_axes,handle->map_fields,charge,mass,dt,
            count,w.work,w.static_failures);
        if(error!=cudaSuccess){record_primary(call_status,error,PHASE_LAUNCH);return status_code(call_status);}
        TembeamStaticFailureRecordV1 failure{};
        error=download_static_failure(w.static_failures,particle_count,false,&failure);
        if(error!=cudaSuccess){record_primary(call_status,error,PHASE_COPY_FAILURE);return status_code(call_status);}
        if(failure.present!=0U){export_static_failure(failure,completed,failure_particle,failure_step,failure_opcode,failure_stage);failed=true;break;}
        completed+=count; remaining-=count;
    }
    if(!failed && remainder_dt>0.0f) {
        error=launch_v3_f32(integrator,blocks,w.x,w.y,w.z,w.px,w.py,w.pz,
            particle_count,handle->opcodes,handle->opcode_count,
            handle->uniforms,handle->glasers,handle->gaps,handle->multipoles,
            handle->maps,handle->map_axes,handle->map_fields,charge,mass,
            remainder_dt,1,w.work,w.static_failures);
        if(error!=cudaSuccess){record_primary(call_status,error,PHASE_LAUNCH);return status_code(call_status);}
        TembeamStaticFailureRecordV1 failure{};
        error=download_static_failure(w.static_failures,particle_count,false,&failure);
        if(error!=cudaSuccess){record_primary(call_status,error,PHASE_COPY_FAILURE);return status_code(call_status);}
        if(failure.present!=0U){export_static_failure(failure,completed,failure_particle,failure_step,failure_opcode,failure_stage);failed=true;}
    }
    if(!failed) {
#define TEMBEAM_COPY_D2H_V3_F32(member) do { \
    error=cudaMemcpy(host_##member,w.member,state_bytes,cudaMemcpyDeviceToHost); \
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_DOWNLOAD_STATE);return status_code(call_status);} \
} while(0)
        TEMBEAM_COPY_D2H_V3_F32(x); TEMBEAM_COPY_D2H_V3_F32(y);
        TEMBEAM_COPY_D2H_V3_F32(z); TEMBEAM_COPY_D2H_V3_F32(px);
        TEMBEAM_COPY_D2H_V3_F32(py); TEMBEAM_COPY_D2H_V3_F32(pz);
#undef TEMBEAM_COPY_D2H_V3_F32
        error=cudaMemcpy(host_work,w.work,work_bytes,cudaMemcpyDeviceToHost);
        if(error!=cudaSuccess){record_primary(call_status,error,PHASE_DOWNLOAD_STATE);return status_code(call_status);}
    }
    ++handle->invocation_count;
    return status_code(call_status);
}

// Resident transport-session primitives.  A session uploads logical particle
// state once, advances it in-place for one or more fixed-step calls, and only
// downloads it at explicit terminal extraction.  These calls intentionally
// reuse the prepared descriptor allocation while remaining a distinct ABI.
extern "C" int tembeam_cuda_load_resident_static_program_v2_f64(
    void* opaque, std::size_t particle_count,
    const double* host_x, const double* host_y, const double* host_z,
    const double* host_px, const double* host_py, const double* host_pz,
    TembeamCudaV2CallStatus* call_status) {
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    PreparedProgramF64* handle = static_cast<PreparedProgramF64*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V2_MAGIC_F64 ||
        handle->resident_state_loaded || particle_count == 0 ||
        host_x == nullptr || host_y == nullptr ||
        host_z == nullptr || host_px == nullptr || host_py == nullptr ||
        host_pz == nullptr) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(handle->device_index);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_SELECT_DEVICE);
        return status_code(call_status);
    }
    error = grow_workspace(handle->workspace, handle->retired_workspace,
                           particle_count, call_status,
                           &handle->workspace_growth_count);
    if (error != cudaSuccess) return status_code(call_status);
    auto& w = handle->workspace;
    const std::size_t state_bytes = particle_count * sizeof(double);
#define TEMBEAM_RESIDENT_UPLOAD_F64(member) do { \
    error = cudaMemcpy(w.member, host_##member, state_bytes, cudaMemcpyHostToDevice); \
    if (error != cudaSuccess) { record_primary(call_status, error, PHASE_UPLOAD_STATE); return status_code(call_status); } \
} while (0)
    TEMBEAM_RESIDENT_UPLOAD_F64(x); TEMBEAM_RESIDENT_UPLOAD_F64(y);
    TEMBEAM_RESIDENT_UPLOAD_F64(z); TEMBEAM_RESIDENT_UPLOAD_F64(px);
    TEMBEAM_RESIDENT_UPLOAD_F64(py); TEMBEAM_RESIDENT_UPLOAD_F64(pz);
#undef TEMBEAM_RESIDENT_UPLOAD_F64
    error = cudaMemset(w.work, 0, particle_count * sizeof(double));
    if (error == cudaSuccess) error = cudaMemset(w.failure, 0xff, sizeof(unsigned long long));
    if (error == cudaSuccess) error = reset_static_failure_candidates(
        w.static_failures, particle_count);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_UPLOAD_STATE);
        return status_code(call_status);
    }
    handle->resident_particle_count = particle_count;
    handle->resident_state_loaded = true;
    handle->resident_state_failed = false;
    handle->resident_completed_steps = 0;
    ++handle->resident_state_upload_count;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_load_resident_static_program_v2_f32(
    void* opaque, std::size_t particle_count,
    const float* host_x, const float* host_y, const float* host_z,
    const float* host_px, const float* host_py, const float* host_pz,
    TembeamCudaV2CallStatus* call_status) {
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    PreparedProgramF32* handle = static_cast<PreparedProgramF32*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V2_MAGIC_F32 ||
        handle->resident_state_loaded || particle_count == 0 ||
        host_x == nullptr || host_y == nullptr ||
        host_z == nullptr || host_px == nullptr || host_py == nullptr ||
        host_pz == nullptr) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(handle->device_index);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_SELECT_DEVICE);
        return status_code(call_status);
    }
    error = grow_workspace(handle->workspace, handle->retired_workspace,
                           particle_count, call_status,
                           &handle->workspace_growth_count);
    if (error != cudaSuccess) return status_code(call_status);
    auto& w = handle->workspace;
    const std::size_t state_bytes = particle_count * sizeof(float);
#define TEMBEAM_RESIDENT_UPLOAD_F32(member) do { \
    error = cudaMemcpy(w.member, host_##member, state_bytes, cudaMemcpyHostToDevice); \
    if (error != cudaSuccess) { record_primary(call_status, error, PHASE_UPLOAD_STATE); return status_code(call_status); } \
} while (0)
    TEMBEAM_RESIDENT_UPLOAD_F32(x); TEMBEAM_RESIDENT_UPLOAD_F32(y);
    TEMBEAM_RESIDENT_UPLOAD_F32(z); TEMBEAM_RESIDENT_UPLOAD_F32(px);
    TEMBEAM_RESIDENT_UPLOAD_F32(py); TEMBEAM_RESIDENT_UPLOAD_F32(pz);
#undef TEMBEAM_RESIDENT_UPLOAD_F32
    error = cudaMemset(w.work, 0, particle_count * sizeof(double));
    if (error == cudaSuccess) error = cudaMemset(w.failure, 0xff, sizeof(unsigned long long));
    if (error == cudaSuccess) error = reset_static_failure_candidates(
        w.static_failures, particle_count);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_UPLOAD_STATE);
        return status_code(call_status);
    }
    handle->resident_particle_count = particle_count;
    handle->resident_state_loaded = true;
    handle->resident_state_failed = false;
    handle->resident_completed_steps = 0;
    ++handle->resident_state_upload_count;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_load_resident_static_program_v3_f64(
    void* opaque, std::size_t particle_count,
    const double* host_x, const double* host_y, const double* host_z,
    const double* host_px, const double* host_py, const double* host_pz,
    TembeamCudaV2CallStatus* call_status) {
    if(call_status==nullptr)return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    PreparedProgramV3F64* handle=static_cast<PreparedProgramV3F64*>(opaque);
    if(handle==nullptr || handle->magic!=PREPARED_V3_MAGIC_F64 ||
       handle->resident_state_loaded || particle_count==0 ||
       host_x==nullptr || host_y==nullptr ||
       host_z==nullptr || host_px==nullptr || host_py==nullptr ||
       host_pz==nullptr) {
        record_primary(call_status,cudaErrorInvalidValue,PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error=cudaSetDevice(handle->device_index);
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_SELECT_DEVICE);return status_code(call_status);}
    error=grow_workspace(handle->workspace,handle->retired_workspace,
                         particle_count,call_status,
                         &handle->workspace_growth_count);
    if(error!=cudaSuccess)return status_code(call_status);
    auto& w=handle->workspace;
    const std::size_t state_bytes=particle_count*sizeof(double);
#define TEMBEAM_RESIDENT_V3_UPLOAD_F64(member) do { \
    error=cudaMemcpy(w.member,host_##member,state_bytes,cudaMemcpyHostToDevice); \
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_UPLOAD_STATE);return status_code(call_status);} \
} while(0)
    TEMBEAM_RESIDENT_V3_UPLOAD_F64(x); TEMBEAM_RESIDENT_V3_UPLOAD_F64(y);
    TEMBEAM_RESIDENT_V3_UPLOAD_F64(z); TEMBEAM_RESIDENT_V3_UPLOAD_F64(px);
    TEMBEAM_RESIDENT_V3_UPLOAD_F64(py); TEMBEAM_RESIDENT_V3_UPLOAD_F64(pz);
#undef TEMBEAM_RESIDENT_V3_UPLOAD_F64
    error=cudaMemset(w.work,0,particle_count*sizeof(double));
    if(error==cudaSuccess)error=cudaMemset(w.failure,0xff,sizeof(unsigned long long));
    if(error==cudaSuccess)error=reset_static_failure_candidates(
        w.static_failures,particle_count);
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_UPLOAD_STATE);return status_code(call_status);}
    handle->resident_particle_count=particle_count;
    handle->resident_state_loaded=true;
    handle->resident_state_failed=false;
    handle->resident_completed_steps=0;
    ++handle->resident_state_upload_count;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_load_resident_static_program_v3_f32(
    void* opaque, std::size_t particle_count,
    const float* host_x, const float* host_y, const float* host_z,
    const float* host_px, const float* host_py, const float* host_pz,
    TembeamCudaV2CallStatus* call_status) {
    if(call_status==nullptr)return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    PreparedProgramV3F32* handle=static_cast<PreparedProgramV3F32*>(opaque);
    if(handle==nullptr || handle->magic!=PREPARED_V3_MAGIC_F32 ||
       handle->resident_state_loaded || particle_count==0 ||
       host_x==nullptr || host_y==nullptr ||
       host_z==nullptr || host_px==nullptr || host_py==nullptr ||
       host_pz==nullptr) {
        record_primary(call_status,cudaErrorInvalidValue,PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error=cudaSetDevice(handle->device_index);
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_SELECT_DEVICE);return status_code(call_status);}
    error=grow_workspace(handle->workspace,handle->retired_workspace,
                         particle_count,call_status,
                         &handle->workspace_growth_count);
    if(error!=cudaSuccess)return status_code(call_status);
    auto& w=handle->workspace;
    const std::size_t state_bytes=particle_count*sizeof(float);
#define TEMBEAM_RESIDENT_V3_UPLOAD_F32(member) do { \
    error=cudaMemcpy(w.member,host_##member,state_bytes,cudaMemcpyHostToDevice); \
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_UPLOAD_STATE);return status_code(call_status);} \
} while(0)
    TEMBEAM_RESIDENT_V3_UPLOAD_F32(x); TEMBEAM_RESIDENT_V3_UPLOAD_F32(y);
    TEMBEAM_RESIDENT_V3_UPLOAD_F32(z); TEMBEAM_RESIDENT_V3_UPLOAD_F32(px);
    TEMBEAM_RESIDENT_V3_UPLOAD_F32(py); TEMBEAM_RESIDENT_V3_UPLOAD_F32(pz);
#undef TEMBEAM_RESIDENT_V3_UPLOAD_F32
    error=cudaMemset(w.work,0,particle_count*sizeof(double));
    if(error==cudaSuccess)error=cudaMemset(w.failure,0xff,sizeof(unsigned long long));
    if(error==cudaSuccess)error=reset_static_failure_candidates(
        w.static_failures,particle_count);
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_UPLOAD_STATE);return status_code(call_status);}
    handle->resident_particle_count=particle_count;
    handle->resident_state_loaded=true;
    handle->resident_state_failed=false;
    handle->resident_completed_steps=0;
    ++handle->resident_state_upload_count;
    return status_code(call_status);
}

namespace {

template <typename State>
cudaError_t refresh_resident_event_counters(
    ResidentEventWorkspaceV1<State>& events) {
    ResidentEventCountersV1 counters{};
    const cudaError_t error = cudaMemcpy(
        &counters, events.counters, sizeof(counters), cudaMemcpyDeviceToHost);
    if (error == cudaSuccess) {
        const unsigned long long bounded =
            counters.attempted >
                    static_cast<unsigned long long>(events.event_capacity)
                ? static_cast<unsigned long long>(events.event_capacity)
                : counters.attempted;
        events.event_count = static_cast<std::size_t>(bounded);
        events.overflow_count = static_cast<std::uint64_t>(counters.overflow);
    }
    return error;
}


}  // namespace

extern "C" int tembeam_cuda_configure_resident_static_program_v2_events_f64(
    void* opaque, const TembeamCudaResidentPlaneV1* host_planes,
    std::size_t plane_count, std::size_t event_capacity,
    TembeamCudaV2CallStatus* call_status) {
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    PreparedProgramF64* handle = static_cast<PreparedProgramF64*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V2_MAGIC_F64 ||
        !handle->resident_state_loaded || handle->resident_state_failed ||
        handle->resident_apertures.configured ||
        handle->resident_completed_steps != 0 ||
        handle->resident_advance_call_count != 0) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(handle->device_index);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_SELECT_DEVICE);
        return status_code(call_status);
    }
    configure_resident_events_v1(
        handle->resident_events, handle->resident_particle_count, host_planes,
        plane_count, event_capacity, call_status);
    return status_code(call_status);
}

extern "C" int tembeam_cuda_configure_resident_static_program_v2_events_f32(
    void* opaque, const TembeamCudaResidentPlaneV1* host_planes,
    std::size_t plane_count, std::size_t event_capacity,
    TembeamCudaV2CallStatus* call_status) {
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    PreparedProgramF32* handle = static_cast<PreparedProgramF32*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V2_MAGIC_F32 ||
        !handle->resident_state_loaded || handle->resident_state_failed ||
        handle->resident_apertures.configured ||
        handle->resident_completed_steps != 0 ||
        handle->resident_advance_call_count != 0) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(handle->device_index);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_SELECT_DEVICE);
        return status_code(call_status);
    }
    configure_resident_events_v1(
        handle->resident_events, handle->resident_particle_count, host_planes,
        plane_count, event_capacity, call_status);
    return status_code(call_status);
}

extern "C" int tembeam_cuda_configure_resident_static_program_v2_apertures_f64(
    void* opaque, const TembeamCudaResidentApertureV2* host_apertures,
    std::size_t aperture_count, std::size_t event_capacity,
    TembeamCudaV2CallStatus* call_status) {
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    PreparedProgramF64* handle = static_cast<PreparedProgramF64*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V2_MAGIC_F64 ||
        !handle->resident_state_loaded || handle->resident_state_failed ||
        handle->resident_events.configured ||
        handle->resident_completed_steps != 0 ||
        handle->resident_advance_call_count != 0) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(handle->device_index);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_SELECT_DEVICE);
        return status_code(call_status);
    }
    error = configure_resident_apertures_v2(
        handle->resident_apertures, handle->workspace,
        handle->resident_particle_count, nullptr, 0,
        host_apertures, aperture_count, nullptr, 0, event_capacity,
        false, 0.0, call_status);
    if (error == cudaSuccess && handle->resident_apertures.failed)
        handle->resident_state_failed = true;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_configure_resident_static_program_v2_apertures_f32(
    void* opaque, const TembeamCudaResidentApertureV2* host_apertures,
    std::size_t aperture_count, std::size_t event_capacity,
    TembeamCudaV2CallStatus* call_status) {
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    PreparedProgramF32* handle = static_cast<PreparedProgramF32*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V2_MAGIC_F32 ||
        !handle->resident_state_loaded || handle->resident_state_failed ||
        handle->resident_events.configured ||
        handle->resident_completed_steps != 0 ||
        handle->resident_advance_call_count != 0) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(handle->device_index);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_SELECT_DEVICE);
        return status_code(call_status);
    }
    error = configure_resident_apertures_v2(
        handle->resident_apertures, handle->workspace,
        handle->resident_particle_count, nullptr, 0,
        host_apertures, aperture_count, nullptr, 0, event_capacity,
        false, 0.0, call_status);
    if (error == cudaSuccess && handle->resident_apertures.failed)
        handle->resident_state_failed = true;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_configure_resident_static_program_v2_geometry_f64(
    void* opaque, const TembeamCudaResidentPlaneV1* host_planes,
    std::size_t plane_count,
    const TembeamCudaResidentApertureV2* host_apertures,
    std::size_t aperture_count,
    const TembeamCudaResidentTrackingDomainV2* host_domains,
    std::size_t domain_count, std::size_t event_capacity,
    int track_energy_drift, double diagnostic_mass,
    TembeamCudaV2CallStatus* call_status) {
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    PreparedProgramF64* handle = static_cast<PreparedProgramF64*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V2_MAGIC_F64 ||
        !handle->resident_state_loaded || handle->resident_state_failed ||
        handle->resident_events.configured ||
        handle->resident_completed_steps != 0 ||
        handle->resident_advance_call_count != 0 ||
        (track_energy_drift != 0 && track_energy_drift != 1)) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(handle->device_index);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_SELECT_DEVICE);
        return status_code(call_status);
    }
    error = configure_resident_apertures_v2(
        handle->resident_apertures, handle->workspace,
        handle->resident_particle_count, host_planes, plane_count,
        host_apertures, aperture_count, host_domains, domain_count,
        event_capacity, track_energy_drift != 0, diagnostic_mass,
        call_status);
    if (error == cudaSuccess && handle->resident_apertures.failed)
        handle->resident_state_failed = true;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_configure_resident_static_program_v2_geometry_f32(
    void* opaque, const TembeamCudaResidentPlaneV1* host_planes,
    std::size_t plane_count,
    const TembeamCudaResidentApertureV2* host_apertures,
    std::size_t aperture_count,
    const TembeamCudaResidentTrackingDomainV2* host_domains,
    std::size_t domain_count, std::size_t event_capacity,
    int track_energy_drift, double diagnostic_mass,
    TembeamCudaV2CallStatus* call_status) {
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    PreparedProgramF32* handle = static_cast<PreparedProgramF32*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V2_MAGIC_F32 ||
        !handle->resident_state_loaded || handle->resident_state_failed ||
        handle->resident_events.configured ||
        handle->resident_completed_steps != 0 ||
        handle->resident_advance_call_count != 0 ||
        (track_energy_drift != 0 && track_energy_drift != 1)) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(handle->device_index);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_SELECT_DEVICE);
        return status_code(call_status);
    }
    error = configure_resident_apertures_v2(
        handle->resident_apertures, handle->workspace,
        handle->resident_particle_count, host_planes, plane_count,
        host_apertures, aperture_count, host_domains, domain_count,
        event_capacity, track_energy_drift != 0, diagnostic_mass,
        call_status);
    if (error == cudaSuccess && handle->resident_apertures.failed)
        handle->resident_state_failed = true;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_configure_resident_static_program_v3_geometry_f64(
    void* opaque, const TembeamCudaResidentPlaneV1* host_planes,
    std::size_t plane_count,
    const TembeamCudaResidentApertureV2* host_apertures,
    std::size_t aperture_count,
    const TembeamCudaResidentTrackingDomainV2* host_domains,
    std::size_t domain_count, std::size_t event_capacity,
    int track_energy_drift, double diagnostic_mass,
    TembeamCudaV2CallStatus* call_status) {
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    PreparedProgramV3F64* handle =
        static_cast<PreparedProgramV3F64*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V3_MAGIC_F64 ||
        !handle->resident_state_loaded || handle->resident_state_failed ||
        handle->resident_completed_steps != 0 ||
        handle->resident_advance_call_count != 0 ||
        (track_energy_drift != 0 && track_energy_drift != 1)) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(handle->device_index);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_SELECT_DEVICE);
        return status_code(call_status);
    }
    error = configure_resident_apertures_v2(
        handle->resident_apertures, handle->workspace,
        handle->resident_particle_count, host_planes, plane_count,
        host_apertures, aperture_count, host_domains, domain_count,
        event_capacity, track_energy_drift != 0, diagnostic_mass,
        call_status);
    if (error == cudaSuccess && handle->resident_apertures.failed)
        handle->resident_state_failed = true;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_configure_resident_static_program_v3_geometry_f32(
    void* opaque, const TembeamCudaResidentPlaneV1* host_planes,
    std::size_t plane_count,
    const TembeamCudaResidentApertureV2* host_apertures,
    std::size_t aperture_count,
    const TembeamCudaResidentTrackingDomainV2* host_domains,
    std::size_t domain_count, std::size_t event_capacity,
    int track_energy_drift, double diagnostic_mass,
    TembeamCudaV2CallStatus* call_status) {
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    PreparedProgramV3F32* handle =
        static_cast<PreparedProgramV3F32*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V3_MAGIC_F32 ||
        !handle->resident_state_loaded || handle->resident_state_failed ||
        handle->resident_completed_steps != 0 ||
        handle->resident_advance_call_count != 0 ||
        (track_energy_drift != 0 && track_energy_drift != 1)) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(handle->device_index);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_SELECT_DEVICE);
        return status_code(call_status);
    }
    error = configure_resident_apertures_v2(
        handle->resident_apertures, handle->workspace,
        handle->resident_particle_count, host_planes, plane_count,
        host_apertures, aperture_count, host_domains, domain_count,
        event_capacity, track_energy_drift != 0, diagnostic_mass,
        call_status);
    if (error == cudaSuccess && handle->resident_apertures.failed)
        handle->resident_state_failed = true;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_advance_resident_static_program_v2_f64(
    void* opaque, double charge, double mass, double dt,
    std::uint64_t step_count, int integrator, int mixed_fields,
    std::uint64_t* failure_particle, std::uint64_t* failure_step,
    std::uint64_t* failure_opcode, std::uint32_t* failure_stage,
    TembeamCudaV2CallStatus* call_status) {
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    if (failure_particle != nullptr) *failure_particle = NO_FAILURE;
    if (failure_step != nullptr) *failure_step = NO_FAILURE;
    if (failure_opcode != nullptr) *failure_opcode = NO_FAILURE;
    if (failure_stage != nullptr) *failure_stage = UINT_MAX;
    PreparedProgramF64* handle = static_cast<PreparedProgramF64*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V2_MAGIC_F64 ||
        !handle->resident_state_loaded || handle->resident_state_failed ||
        handle->resident_apertures.configured ||
        step_count == 0 || !isfinite(charge) || !isfinite(mass) ||
        !isfinite(dt) || mass == 0.0 || dt <= 0.0 ||
        (integrator != 0 && integrator != 1) ||
        (mixed_fields != 0 && mixed_fields != 1) ||
        failure_particle == nullptr || failure_step == nullptr ||
        failure_opcode == nullptr || failure_stage == nullptr ||
        step_count > UINT64_MAX - handle->resident_completed_steps) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(handle->device_index);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_SELECT_DEVICE);
        return status_code(call_status);
    }
    auto& w = handle->workspace;
    error = reset_static_failure_candidates(
        w.static_failures, handle->resident_particle_count);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_UPLOAD_STATE);
        return status_code(call_status);
    }
    dim3 blocks;
    error = static_launch_blocks(handle->resident_particle_count, &blocks);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_LAUNCH);
        return status_code(call_status);
    }
    std::uint64_t completed = 0, remaining = step_count;
    const bool detect_events = handle->resident_events.configured;
    ++handle->resident_advance_call_count;
    while (remaining > 0) {
        const unsigned int count = remaining > STEPS_PER_LAUNCH ?
            STEPS_PER_LAUNCH : static_cast<unsigned int>(remaining);
        if (detect_events) {
            auto& events = handle->resident_events;
            error = launch_f64_events(
                integrator, mixed_fields, blocks, w.x, w.y, w.z,
                w.px, w.py, w.pz, handle->resident_particle_count,
                handle->opcodes, handle->opcode_count, handle->uniforms,
                handle->glasers, handle->gaps, handle->multipoles,
                charge, mass, dt, count, w.work, w.static_failures,
                events.planes, events.plane_count,
                handle->resident_completed_steps + completed,
                events.events, events.event_capacity, events.counters);
        } else {
            error = launch_f64(
                integrator, mixed_fields, blocks, w.x, w.y, w.z,
                w.px, w.py, w.pz, handle->resident_particle_count,
                handle->opcodes, handle->opcode_count, handle->uniforms,
                handle->glasers, handle->gaps, handle->multipoles,
                charge, mass, dt, count, w.work, w.static_failures);
        }
        if (error != cudaSuccess) {
            handle->resident_state_failed = true;
            record_primary(call_status, error, PHASE_LAUNCH);
            return status_code(call_status);
        }
        if (detect_events) {
            error = refresh_resident_event_counters(handle->resident_events);
            if (error != cudaSuccess) {
                handle->resident_state_failed = true;
                record_primary(call_status, error, PHASE_COPY_FAILURE);
                return status_code(call_status);
            }
        }
        TembeamStaticFailureRecordV1 failure{};
        error = download_static_failure(
            w.static_failures, handle->resident_particle_count,
            detect_events, &failure);
        if (error != cudaSuccess) {
            handle->resident_state_failed = true;
            record_primary(call_status, error, PHASE_COPY_FAILURE);
            return status_code(call_status);
        }
        if (failure.present != 0U) {
            export_static_failure(
                failure, handle->resident_completed_steps + completed,
                failure_particle, failure_step, failure_opcode,
                failure_stage);
            handle->resident_state_failed = true;
            return status_code(call_status);
        }
        completed += count;
        remaining -= count;
    }
    handle->resident_completed_steps += completed;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_advance_resident_static_program_v2_f32(
    void* opaque, float charge, float mass, float dt,
    std::uint64_t step_count, int integrator,
    std::uint64_t* failure_particle, std::uint64_t* failure_step,
    std::uint64_t* failure_opcode, std::uint32_t* failure_stage,
    TembeamCudaV2CallStatus* call_status) {
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    if (failure_particle != nullptr) *failure_particle = NO_FAILURE;
    if (failure_step != nullptr) *failure_step = NO_FAILURE;
    if (failure_opcode != nullptr) *failure_opcode = NO_FAILURE;
    if (failure_stage != nullptr) *failure_stage = UINT_MAX;
    PreparedProgramF32* handle = static_cast<PreparedProgramF32*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V2_MAGIC_F32 ||
        !handle->resident_state_loaded || handle->resident_state_failed ||
        handle->resident_apertures.configured ||
        step_count == 0 || !isfinite(charge) || !isfinite(mass) ||
        !isfinite(dt) || mass == 0.0f || dt <= 0.0f ||
        (integrator != 0 && integrator != 1) ||
        failure_particle == nullptr || failure_step == nullptr ||
        failure_opcode == nullptr || failure_stage == nullptr ||
        step_count > UINT64_MAX - handle->resident_completed_steps) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(handle->device_index);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_SELECT_DEVICE);
        return status_code(call_status);
    }
    auto& w = handle->workspace;
    error = reset_static_failure_candidates(
        w.static_failures, handle->resident_particle_count);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_UPLOAD_STATE);
        return status_code(call_status);
    }
    dim3 blocks;
    error = static_launch_blocks(handle->resident_particle_count, &blocks);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_LAUNCH);
        return status_code(call_status);
    }
    std::uint64_t completed = 0, remaining = step_count;
    const bool detect_events = handle->resident_events.configured;
    ++handle->resident_advance_call_count;
    while (remaining > 0) {
        const unsigned int count = remaining > STEPS_PER_LAUNCH ?
            STEPS_PER_LAUNCH : static_cast<unsigned int>(remaining);
        if (detect_events) {
            auto& events = handle->resident_events;
            error = launch_f32_events(
                integrator, blocks, w.x, w.y, w.z, w.px, w.py, w.pz,
                handle->resident_particle_count, handle->opcodes,
                handle->opcode_count, handle->uniforms, handle->glasers,
                handle->gaps, handle->multipoles, charge, mass, dt, count,
                w.work, w.static_failures, events.planes, events.plane_count,
                handle->resident_completed_steps + completed,
                events.events, events.event_capacity, events.counters);
        } else {
            error = launch_f32(
                integrator, blocks, w.x, w.y, w.z, w.px, w.py, w.pz,
                handle->resident_particle_count, handle->opcodes,
                handle->opcode_count, handle->uniforms, handle->glasers,
                handle->gaps, handle->multipoles, charge, mass, dt, count,
                w.work, w.static_failures);
        }
        if (error != cudaSuccess) {
            handle->resident_state_failed = true;
            record_primary(call_status, error, PHASE_LAUNCH);
            return status_code(call_status);
        }
        if (detect_events) {
            error = refresh_resident_event_counters(handle->resident_events);
            if (error != cudaSuccess) {
                handle->resident_state_failed = true;
                record_primary(call_status, error, PHASE_COPY_FAILURE);
                return status_code(call_status);
            }
        }
        TembeamStaticFailureRecordV1 failure{};
        error = download_static_failure(
            w.static_failures, handle->resident_particle_count,
            detect_events, &failure);
        if (error != cudaSuccess) {
            handle->resident_state_failed = true;
            record_primary(call_status, error, PHASE_COPY_FAILURE);
            return status_code(call_status);
        }
        if (failure.present != 0U) {
            export_static_failure(
                failure, handle->resident_completed_steps + completed,
                failure_particle, failure_step, failure_opcode,
                failure_stage);
            handle->resident_state_failed = true;
            return status_code(call_status);
        }
        completed += count;
        remaining -= count;
    }
    handle->resident_completed_steps += completed;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_advance_resident_static_program_v3_f64(
    void* opaque, double charge, double mass, double dt,
    std::uint64_t step_count, int integrator,
    std::uint64_t* failure_particle, std::uint64_t* failure_step,
    std::uint64_t* failure_opcode, std::uint32_t* failure_stage,
    TembeamCudaV2CallStatus* call_status) {
    if(call_status==nullptr)return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    if(failure_particle!=nullptr)*failure_particle=NO_FAILURE;
    if(failure_step!=nullptr)*failure_step=NO_FAILURE;
    if(failure_opcode!=nullptr)*failure_opcode=NO_FAILURE;
    if(failure_stage!=nullptr)*failure_stage=UINT_MAX;
    PreparedProgramV3F64* handle=static_cast<PreparedProgramV3F64*>(opaque);
    if(handle==nullptr || handle->magic!=PREPARED_V3_MAGIC_F64 ||
       !handle->resident_state_loaded || handle->resident_state_failed ||
       handle->resident_apertures.configured ||
       step_count==0 || !isfinite(charge) || !isfinite(mass) ||
       !isfinite(dt) || mass==0.0 || dt<=0.0 ||
       (integrator!=0 && integrator!=1) || failure_particle==nullptr ||
       failure_step==nullptr || failure_opcode==nullptr ||
       failure_stage==nullptr ||
       step_count>UINT64_MAX-handle->resident_completed_steps) {
        record_primary(call_status,cudaErrorInvalidValue,PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error=cudaSetDevice(handle->device_index);
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_SELECT_DEVICE);return status_code(call_status);}
    auto& w=handle->workspace;
    error=reset_static_failure_candidates(
        w.static_failures,handle->resident_particle_count);
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_UPLOAD_STATE);return status_code(call_status);}
    dim3 blocks;
    error=static_launch_blocks(handle->resident_particle_count,&blocks);
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_LAUNCH);return status_code(call_status);}
    std::uint64_t completed=0,remaining=step_count;
    ++handle->resident_advance_call_count;
    while(remaining>0) {
        const unsigned int count=remaining>STEPS_PER_LAUNCH ?
            STEPS_PER_LAUNCH : static_cast<unsigned int>(remaining);
        error=launch_v3_f64(integrator,handle->mixed_fields,blocks,
            w.x,w.y,w.z,w.px,w.py,w.pz,handle->resident_particle_count,
            handle->opcodes,handle->opcode_count,handle->uniforms,
            handle->glasers,handle->gaps,handle->multipoles,handle->maps,
            handle->map_axes,handle->map_fields,charge,mass,dt,count,w.work,
            w.static_failures);
        if(error!=cudaSuccess){handle->resident_state_failed=true;record_primary(call_status,error,PHASE_LAUNCH);return status_code(call_status);}
        TembeamStaticFailureRecordV1 failure{};
        error=download_static_failure(w.static_failures,
            handle->resident_particle_count,false,&failure);
        if(error!=cudaSuccess){handle->resident_state_failed=true;record_primary(call_status,error,PHASE_COPY_FAILURE);return status_code(call_status);}
        if(failure.present!=0U){export_static_failure(failure,handle->resident_completed_steps+completed,failure_particle,failure_step,failure_opcode,failure_stage);handle->resident_state_failed=true;return status_code(call_status);}
        completed+=count; remaining-=count;
    }
    handle->resident_completed_steps+=completed;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_advance_resident_static_program_v3_f32(
    void* opaque, float charge, float mass, float dt,
    std::uint64_t step_count, int integrator,
    std::uint64_t* failure_particle, std::uint64_t* failure_step,
    std::uint64_t* failure_opcode, std::uint32_t* failure_stage,
    TembeamCudaV2CallStatus* call_status) {
    if(call_status==nullptr)return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    if(failure_particle!=nullptr)*failure_particle=NO_FAILURE;
    if(failure_step!=nullptr)*failure_step=NO_FAILURE;
    if(failure_opcode!=nullptr)*failure_opcode=NO_FAILURE;
    if(failure_stage!=nullptr)*failure_stage=UINT_MAX;
    PreparedProgramV3F32* handle=static_cast<PreparedProgramV3F32*>(opaque);
    if(handle==nullptr || handle->magic!=PREPARED_V3_MAGIC_F32 ||
       !handle->resident_state_loaded || handle->resident_state_failed ||
       handle->resident_apertures.configured ||
       step_count==0 || !isfinite(charge) || !isfinite(mass) ||
       !isfinite(dt) || mass==0.0f || dt<=0.0f ||
       (integrator!=0 && integrator!=1) || failure_particle==nullptr ||
       failure_step==nullptr || failure_opcode==nullptr ||
       failure_stage==nullptr ||
       step_count>UINT64_MAX-handle->resident_completed_steps) {
        record_primary(call_status,cudaErrorInvalidValue,PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error=cudaSetDevice(handle->device_index);
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_SELECT_DEVICE);return status_code(call_status);}
    auto& w=handle->workspace;
    error=reset_static_failure_candidates(
        w.static_failures,handle->resident_particle_count);
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_UPLOAD_STATE);return status_code(call_status);}
    dim3 blocks;
    error=static_launch_blocks(handle->resident_particle_count,&blocks);
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_LAUNCH);return status_code(call_status);}
    std::uint64_t completed=0,remaining=step_count;
    ++handle->resident_advance_call_count;
    while(remaining>0) {
        const unsigned int count=remaining>STEPS_PER_LAUNCH ?
            STEPS_PER_LAUNCH : static_cast<unsigned int>(remaining);
        error=launch_v3_f32(integrator,blocks,w.x,w.y,w.z,w.px,w.py,w.pz,
            handle->resident_particle_count,handle->opcodes,
            handle->opcode_count,handle->uniforms,handle->glasers,handle->gaps,
            handle->multipoles,handle->maps,handle->map_axes,
            handle->map_fields,charge,mass,dt,count,w.work,w.static_failures);
        if(error!=cudaSuccess){handle->resident_state_failed=true;record_primary(call_status,error,PHASE_LAUNCH);return status_code(call_status);}
        TembeamStaticFailureRecordV1 failure{};
        error=download_static_failure(w.static_failures,
            handle->resident_particle_count,false,&failure);
        if(error!=cudaSuccess){handle->resident_state_failed=true;record_primary(call_status,error,PHASE_COPY_FAILURE);return status_code(call_status);}
        if(failure.present!=0U){export_static_failure(failure,handle->resident_completed_steps+completed,failure_particle,failure_step,failure_opcode,failure_stage);handle->resident_state_failed=true;return status_code(call_status);}
        completed+=count; remaining-=count;
    }
    handle->resident_completed_steps+=completed;
    return status_code(call_status);
}

namespace {

template <typename State>
cudaError_t refresh_resident_aperture_counters(
    ResidentApertureWorkspaceV2<State>& apertures) {
    ResidentApertureCountersV2 counters{};
    const cudaError_t error = cudaMemcpy(
        &counters, apertures.counters, sizeof(counters),
        cudaMemcpyDeviceToHost);
    if (error == cudaSuccess) {
        const unsigned long long bounded =
            counters.attempted >
                    static_cast<unsigned long long>(apertures.event_capacity)
                ? static_cast<unsigned long long>(apertures.event_capacity)
                : counters.attempted;
        apertures.event_count = static_cast<std::size_t>(bounded);
        apertures.overflow_count = counters.overflow;
        apertures.active_count = counters.active_count;
        apertures.absorbed_count = counters.absorbed_count;
        apertures.exited_count = counters.exited_count;
        apertures.last_terminal_step =
            counters.last_terminal_step_plus_one == 0 ? NO_FAILURE :
            counters.last_terminal_step_plus_one - 1;
    }
    return error;
}

template <typename State>
bool select_resident_aperture_failure(
    ResidentApertureWorkspaceV2<State>& apertures,
    const TembeamStaticFailureRecordV1& failure,
    std::uint64_t completed_steps, std::uint64_t* particle,
    std::uint64_t* step, std::uint64_t* opcode, std::uint32_t* stage) {
    if (failure.present == 0U) return false;
    export_static_failure(
        failure, completed_steps, particle, step, opcode, stage);
    apertures.failure_kind = failure.kind == STATIC_FAILURE_PHYSICS ? 1U :
        (failure.kind == STATIC_FAILURE_OVERFLOW ? 3U : 2U);
    apertures.failed = true;
    apertures.failure_particle = *particle;
    apertures.failure_step = *step;
    apertures.failure_opcode = *opcode;
    return true;
}

}  // namespace

extern "C" int tembeam_cuda_advance_resident_static_program_v3_geometry_f64(
    void* opaque, double charge, double mass, double dt,
    std::uint64_t step_count, int integrator,
    std::uint64_t* out_advanced_steps,
    std::uint64_t* failure_particle, std::uint64_t* failure_step,
    std::uint64_t* failure_opcode, std::uint32_t* failure_stage,
    TembeamCudaV2CallStatus* call_status) {
    if (out_advanced_steps != nullptr) *out_advanced_steps = 0;
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    if (failure_particle != nullptr) *failure_particle = NO_FAILURE;
    if (failure_step != nullptr) *failure_step = NO_FAILURE;
    if (failure_opcode != nullptr) *failure_opcode = NO_FAILURE;
    if (failure_stage != nullptr) *failure_stage = UINT_MAX;
    PreparedProgramV3F64* handle =
        static_cast<PreparedProgramV3F64*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V3_MAGIC_F64 ||
        !handle->resident_state_loaded || handle->resident_state_failed ||
        !handle->resident_apertures.configured ||
        handle->resident_apertures.active_count == 0 || step_count == 0 ||
        !isfinite(charge) || !isfinite(mass) || !isfinite(dt) ||
        mass == 0.0 || dt <= 0.0 ||
        (integrator != 0 && integrator != 1) ||
        out_advanced_steps == nullptr || failure_particle == nullptr ||
        failure_step == nullptr || failure_opcode == nullptr ||
        failure_stage == nullptr ||
        step_count > UINT64_MAX - handle->resident_completed_steps) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(handle->device_index);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_SELECT_DEVICE);
        return status_code(call_status);
    }
    auto& w = handle->workspace;
    auto& geometry = handle->resident_apertures;
    error = reset_static_failure_candidates(
        w.static_failures, handle->resident_particle_count);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_UPLOAD_STATE);
        return status_code(call_status);
    }
    dim3 blocks;
    error = static_launch_blocks(handle->resident_particle_count, &blocks);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_LAUNCH);
        return status_code(call_status);
    }
    std::uint64_t completed = 0, remaining = step_count;
    ++handle->resident_advance_call_count;
    while (remaining > 0) {
        const unsigned int count = remaining > STEPS_PER_LAUNCH ?
            STEPS_PER_LAUNCH : static_cast<unsigned int>(remaining);
        const std::uint64_t launch_base =
            handle->resident_completed_steps + completed;
        error = launch_v3_f64_geometry(
            integrator, handle->mixed_fields, blocks,
            w.x, w.y, w.z, w.px, w.py, w.pz,
            handle->resident_particle_count, handle->opcodes,
            handle->opcode_count, handle->uniforms, handle->glasers,
            handle->gaps, handle->multipoles, handle->maps,
            handle->map_axes, handle->map_fields, charge, mass, dt, count,
            w.work, w.static_failures, geometry.planes, geometry.plane_count,
            geometry.apertures, geometry.aperture_count, geometry.domains,
            geometry.domain_count, launch_base, geometry.events,
            geometry.event_capacity, geometry.statuses, geometry.counters,
            geometry.diagnostic_mass, geometry.initial_kinetic_energy_j,
            geometry.maximum_relative_energy_drift);
        if (error != cudaSuccess) {
            geometry.failed = true;
            handle->resident_state_failed = true;
            record_primary(call_status, error, PHASE_LAUNCH);
            return status_code(call_status);
        }
        error = refresh_resident_aperture_counters(geometry);
        if (error != cudaSuccess) {
            geometry.failed = true;
            handle->resident_state_failed = true;
            record_primary(call_status, error, PHASE_COPY_FAILURE);
            return status_code(call_status);
        }
        TembeamStaticFailureRecordV1 failure{};
        error = download_static_failure(
            w.static_failures, handle->resident_particle_count, true, &failure);
        if (error != cudaSuccess) {
            geometry.failed = true;
            handle->resident_state_failed = true;
            record_primary(call_status, error, PHASE_COPY_FAILURE);
            return status_code(call_status);
        }
        if (select_resident_aperture_failure(
                geometry, failure, launch_base, failure_particle, failure_step,
                failure_opcode, failure_stage)) {
            handle->resident_state_failed = true;
            return status_code(call_status);
        }
        if (geometry.active_count == 0) {
            if (geometry.last_terminal_step == NO_FAILURE ||
                geometry.last_terminal_step < launch_base ||
                geometry.last_terminal_step >= launch_base + count) {
                geometry.failed = true;
                geometry.failure_kind = 2U;
                handle->resident_state_failed = true;
                *failure_particle = NO_FAILURE;
                *failure_step = launch_base;
                *failure_opcode = NO_FAILURE;
                *failure_stage = 3U;
                return status_code(call_status);
            }
            completed += geometry.last_terminal_step - launch_base + 1;
            remaining = 0;
            break;
        }
        completed += count;
        remaining -= count;
    }
    handle->resident_completed_steps += completed;
    *out_advanced_steps = completed;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_advance_resident_static_program_v3_geometry_f32(
    void* opaque, float charge, float mass, float dt,
    std::uint64_t step_count, int integrator,
    std::uint64_t* out_advanced_steps,
    std::uint64_t* failure_particle, std::uint64_t* failure_step,
    std::uint64_t* failure_opcode, std::uint32_t* failure_stage,
    TembeamCudaV2CallStatus* call_status) {
    if (out_advanced_steps != nullptr) *out_advanced_steps = 0;
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    if (failure_particle != nullptr) *failure_particle = NO_FAILURE;
    if (failure_step != nullptr) *failure_step = NO_FAILURE;
    if (failure_opcode != nullptr) *failure_opcode = NO_FAILURE;
    if (failure_stage != nullptr) *failure_stage = UINT_MAX;
    PreparedProgramV3F32* handle =
        static_cast<PreparedProgramV3F32*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V3_MAGIC_F32 ||
        !handle->resident_state_loaded || handle->resident_state_failed ||
        !handle->resident_apertures.configured ||
        handle->resident_apertures.active_count == 0 || step_count == 0 ||
        !isfinite(charge) || !isfinite(mass) || !isfinite(dt) ||
        mass == 0.0f || dt <= 0.0f ||
        (integrator != 0 && integrator != 1) ||
        out_advanced_steps == nullptr || failure_particle == nullptr ||
        failure_step == nullptr || failure_opcode == nullptr ||
        failure_stage == nullptr ||
        step_count > UINT64_MAX - handle->resident_completed_steps) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(handle->device_index);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_SELECT_DEVICE);
        return status_code(call_status);
    }
    auto& w = handle->workspace;
    auto& geometry = handle->resident_apertures;
    error = reset_static_failure_candidates(
        w.static_failures, handle->resident_particle_count);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_UPLOAD_STATE);
        return status_code(call_status);
    }
    dim3 blocks;
    error = static_launch_blocks(handle->resident_particle_count, &blocks);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_LAUNCH);
        return status_code(call_status);
    }
    std::uint64_t completed = 0, remaining = step_count;
    ++handle->resident_advance_call_count;
    while (remaining > 0) {
        const unsigned int count = remaining > STEPS_PER_LAUNCH ?
            STEPS_PER_LAUNCH : static_cast<unsigned int>(remaining);
        const std::uint64_t launch_base =
            handle->resident_completed_steps + completed;
        error = launch_v3_f32_geometry(
            integrator, blocks, w.x, w.y, w.z, w.px, w.py, w.pz,
            handle->resident_particle_count, handle->opcodes,
            handle->opcode_count, handle->uniforms, handle->glasers,
            handle->gaps, handle->multipoles, handle->maps,
            handle->map_axes, handle->map_fields, charge, mass, dt, count,
            w.work, w.static_failures, geometry.planes, geometry.plane_count,
            geometry.apertures, geometry.aperture_count, geometry.domains,
            geometry.domain_count, launch_base, geometry.events,
            geometry.event_capacity, geometry.statuses, geometry.counters,
            geometry.diagnostic_mass, geometry.initial_kinetic_energy_j,
            geometry.maximum_relative_energy_drift);
        if (error != cudaSuccess) {
            geometry.failed = true;
            handle->resident_state_failed = true;
            record_primary(call_status, error, PHASE_LAUNCH);
            return status_code(call_status);
        }
        error = refresh_resident_aperture_counters(geometry);
        if (error != cudaSuccess) {
            geometry.failed = true;
            handle->resident_state_failed = true;
            record_primary(call_status, error, PHASE_COPY_FAILURE);
            return status_code(call_status);
        }
        TembeamStaticFailureRecordV1 failure{};
        error = download_static_failure(
            w.static_failures, handle->resident_particle_count, true, &failure);
        if (error != cudaSuccess) {
            geometry.failed = true;
            handle->resident_state_failed = true;
            record_primary(call_status, error, PHASE_COPY_FAILURE);
            return status_code(call_status);
        }
        if (select_resident_aperture_failure(
                geometry, failure, launch_base, failure_particle, failure_step,
                failure_opcode, failure_stage)) {
            handle->resident_state_failed = true;
            return status_code(call_status);
        }
        if (geometry.active_count == 0) {
            if (geometry.last_terminal_step == NO_FAILURE ||
                geometry.last_terminal_step < launch_base ||
                geometry.last_terminal_step >= launch_base + count) {
                geometry.failed = true;
                geometry.failure_kind = 2U;
                handle->resident_state_failed = true;
                *failure_particle = NO_FAILURE;
                *failure_step = launch_base;
                *failure_opcode = NO_FAILURE;
                *failure_stage = 3U;
                return status_code(call_status);
            }
            completed += geometry.last_terminal_step - launch_base + 1;
            remaining = 0;
            break;
        }
        completed += count;
        remaining -= count;
    }
    handle->resident_completed_steps += completed;
    *out_advanced_steps = completed;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_advance_resident_static_program_v2_apertures_f64(
    void* opaque, double charge, double mass, double dt,
    std::uint64_t step_count, int integrator, int mixed_fields,
    std::uint64_t* out_advanced_steps,
    std::uint64_t* failure_particle, std::uint64_t* failure_step,
    std::uint64_t* failure_opcode, std::uint32_t* failure_stage,
    TembeamCudaV2CallStatus* call_status) {
    if (out_advanced_steps != nullptr) *out_advanced_steps = 0;
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    if (failure_particle != nullptr) *failure_particle = NO_FAILURE;
    if (failure_step != nullptr) *failure_step = NO_FAILURE;
    if (failure_opcode != nullptr) *failure_opcode = NO_FAILURE;
    if (failure_stage != nullptr) *failure_stage = UINT_MAX;
    PreparedProgramF64* handle = static_cast<PreparedProgramF64*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V2_MAGIC_F64 ||
        !handle->resident_state_loaded || handle->resident_state_failed ||
        !handle->resident_apertures.configured ||
        handle->resident_events.configured ||
        handle->resident_apertures.active_count == 0 || step_count == 0 ||
        !isfinite(charge) || !isfinite(mass) || !isfinite(dt) ||
        mass == 0.0 || dt <= 0.0 ||
        (integrator != 0 && integrator != 1) ||
        (mixed_fields != 0 && mixed_fields != 1) ||
        out_advanced_steps == nullptr || failure_particle == nullptr ||
        failure_step == nullptr || failure_opcode == nullptr ||
        failure_stage == nullptr ||
        step_count > UINT64_MAX - handle->resident_completed_steps) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(handle->device_index);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_SELECT_DEVICE);
        return status_code(call_status);
    }
    auto& w = handle->workspace;
    auto& apertures = handle->resident_apertures;
    error = reset_static_failure_candidates(
        w.static_failures, handle->resident_particle_count);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_UPLOAD_STATE);
        return status_code(call_status);
    }
    dim3 blocks;
    error = static_launch_blocks(handle->resident_particle_count, &blocks);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_LAUNCH);
        return status_code(call_status);
    }
    std::uint64_t completed = 0, remaining = step_count;
    ++handle->resident_advance_call_count;
    while (remaining > 0) {
        const unsigned int count = remaining > STEPS_PER_LAUNCH ?
            STEPS_PER_LAUNCH : static_cast<unsigned int>(remaining);
        const std::uint64_t launch_base =
            handle->resident_completed_steps + completed;
        error = launch_f64_apertures(
            integrator, mixed_fields, blocks, w.x, w.y, w.z,
            w.px, w.py, w.pz, handle->resident_particle_count,
            handle->opcodes, handle->opcode_count, handle->uniforms,
            handle->glasers, handle->gaps, handle->multipoles,
            charge, mass, dt, count, w.work, w.static_failures,
            apertures.planes, apertures.plane_count,
            apertures.apertures, apertures.aperture_count,
            apertures.domains, apertures.domain_count, launch_base,
            apertures.events, apertures.event_capacity, apertures.statuses,
            apertures.counters, apertures.diagnostic_mass,
            apertures.initial_kinetic_energy_j,
            apertures.maximum_relative_energy_drift);
        if (error != cudaSuccess) {
            apertures.failed = true;
            handle->resident_state_failed = true;
            record_primary(call_status, error, PHASE_LAUNCH);
            return status_code(call_status);
        }
        error = refresh_resident_aperture_counters(apertures);
        if (error != cudaSuccess) {
            apertures.failed = true;
            handle->resident_state_failed = true;
            record_primary(call_status, error, PHASE_COPY_FAILURE);
            return status_code(call_status);
        }
        TembeamStaticFailureRecordV1 failure{};
        error = download_static_failure(
            w.static_failures, handle->resident_particle_count, true, &failure);
        if (error != cudaSuccess) {
            apertures.failed = true;
            handle->resident_state_failed = true;
            record_primary(call_status, error, PHASE_COPY_FAILURE);
            return status_code(call_status);
        }
        if (select_resident_aperture_failure(
                apertures, failure, launch_base, failure_particle, failure_step,
                failure_opcode, failure_stage)) {
            handle->resident_state_failed = true;
            return status_code(call_status);
        }
        if (apertures.active_count == 0) {
            if (apertures.last_terminal_step == NO_FAILURE ||
                apertures.last_terminal_step < launch_base ||
                apertures.last_terminal_step >= launch_base + count) {
                apertures.failed = true;
                apertures.failure_kind = 2U;
                handle->resident_state_failed = true;
                *failure_particle = NO_FAILURE;
                *failure_step = launch_base;
                *failure_opcode = NO_FAILURE;
                *failure_stage = 3U;
                return status_code(call_status);
            }
            completed += apertures.last_terminal_step - launch_base + 1;
            remaining = 0;
            break;
        }
        completed += count;
        remaining -= count;
    }
    handle->resident_completed_steps += completed;
    *out_advanced_steps = completed;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_advance_resident_static_program_v2_apertures_f32(
    void* opaque, float charge, float mass, float dt,
    std::uint64_t step_count, int integrator,
    std::uint64_t* out_advanced_steps,
    std::uint64_t* failure_particle, std::uint64_t* failure_step,
    std::uint64_t* failure_opcode, std::uint32_t* failure_stage,
    TembeamCudaV2CallStatus* call_status) {
    if (out_advanced_steps != nullptr) *out_advanced_steps = 0;
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    if (failure_particle != nullptr) *failure_particle = NO_FAILURE;
    if (failure_step != nullptr) *failure_step = NO_FAILURE;
    if (failure_opcode != nullptr) *failure_opcode = NO_FAILURE;
    if (failure_stage != nullptr) *failure_stage = UINT_MAX;
    PreparedProgramF32* handle = static_cast<PreparedProgramF32*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V2_MAGIC_F32 ||
        !handle->resident_state_loaded || handle->resident_state_failed ||
        !handle->resident_apertures.configured ||
        handle->resident_events.configured ||
        handle->resident_apertures.active_count == 0 || step_count == 0 ||
        !isfinite(charge) || !isfinite(mass) || !isfinite(dt) ||
        mass == 0.0f || dt <= 0.0f ||
        (integrator != 0 && integrator != 1) ||
        out_advanced_steps == nullptr || failure_particle == nullptr ||
        failure_step == nullptr || failure_opcode == nullptr ||
        failure_stage == nullptr ||
        step_count > UINT64_MAX - handle->resident_completed_steps) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(handle->device_index);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_SELECT_DEVICE);
        return status_code(call_status);
    }
    auto& w = handle->workspace;
    auto& apertures = handle->resident_apertures;
    error = reset_static_failure_candidates(
        w.static_failures, handle->resident_particle_count);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_UPLOAD_STATE);
        return status_code(call_status);
    }
    dim3 blocks;
    error = static_launch_blocks(handle->resident_particle_count, &blocks);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_LAUNCH);
        return status_code(call_status);
    }
    std::uint64_t completed = 0, remaining = step_count;
    ++handle->resident_advance_call_count;
    while (remaining > 0) {
        const unsigned int count = remaining > STEPS_PER_LAUNCH ?
            STEPS_PER_LAUNCH : static_cast<unsigned int>(remaining);
        const std::uint64_t launch_base =
            handle->resident_completed_steps + completed;
        error = launch_f32_apertures(
            integrator, blocks, w.x, w.y, w.z, w.px, w.py, w.pz,
            handle->resident_particle_count, handle->opcodes,
            handle->opcode_count, handle->uniforms, handle->glasers,
            handle->gaps, handle->multipoles, charge, mass, dt, count,
            w.work, w.static_failures, apertures.planes, apertures.plane_count,
            apertures.apertures, apertures.aperture_count,
            apertures.domains, apertures.domain_count, launch_base,
            apertures.events,
            apertures.event_capacity, apertures.statuses,
            apertures.counters, apertures.diagnostic_mass,
            apertures.initial_kinetic_energy_j,
            apertures.maximum_relative_energy_drift);
        if (error != cudaSuccess) {
            apertures.failed = true;
            handle->resident_state_failed = true;
            record_primary(call_status, error, PHASE_LAUNCH);
            return status_code(call_status);
        }
        error = refresh_resident_aperture_counters(apertures);
        if (error != cudaSuccess) {
            apertures.failed = true;
            handle->resident_state_failed = true;
            record_primary(call_status, error, PHASE_COPY_FAILURE);
            return status_code(call_status);
        }
        TembeamStaticFailureRecordV1 failure{};
        error = download_static_failure(
            w.static_failures, handle->resident_particle_count, true, &failure);
        if (error != cudaSuccess) {
            apertures.failed = true;
            handle->resident_state_failed = true;
            record_primary(call_status, error, PHASE_COPY_FAILURE);
            return status_code(call_status);
        }
        if (select_resident_aperture_failure(
                apertures, failure, launch_base, failure_particle, failure_step,
                failure_opcode, failure_stage)) {
            handle->resident_state_failed = true;
            return status_code(call_status);
        }
        if (apertures.active_count == 0) {
            if (apertures.last_terminal_step == NO_FAILURE ||
                apertures.last_terminal_step < launch_base ||
                apertures.last_terminal_step >= launch_base + count) {
                apertures.failed = true;
                apertures.failure_kind = 2U;
                handle->resident_state_failed = true;
                *failure_particle = NO_FAILURE;
                *failure_step = launch_base;
                *failure_opcode = NO_FAILURE;
                *failure_stage = 3U;
                return status_code(call_status);
            }
            completed += apertures.last_terminal_step - launch_base + 1;
            remaining = 0;
            break;
        }
        completed += count;
        remaining -= count;
    }
    handle->resident_completed_steps += completed;
    *out_advanced_steps = completed;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_download_resident_static_program_v2_f64(
    void* opaque, std::size_t particle_count,
    double* host_x, double* host_y, double* host_z,
    double* host_px, double* host_py, double* host_pz, double* host_work,
    TembeamCudaV2CallStatus* call_status) {
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    PreparedProgramF64* handle = static_cast<PreparedProgramF64*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V2_MAGIC_F64 ||
        !handle->resident_state_loaded || handle->resident_state_failed ||
        particle_count != handle->resident_particle_count || host_x == nullptr ||
        host_y == nullptr || host_z == nullptr || host_px == nullptr ||
        host_py == nullptr || host_pz == nullptr || host_work == nullptr) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(handle->device_index);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_SELECT_DEVICE);
        return status_code(call_status);
    }
    auto& w = handle->workspace;
    const std::size_t bytes = particle_count * sizeof(double);
#define TEMBEAM_RESIDENT_DOWNLOAD_F64(member) do { \
    error = cudaMemcpy(host_##member, w.member, bytes, cudaMemcpyDeviceToHost); \
    if (error != cudaSuccess) { record_primary(call_status, error, PHASE_DOWNLOAD_STATE); return status_code(call_status); } \
} while (0)
    TEMBEAM_RESIDENT_DOWNLOAD_F64(x); TEMBEAM_RESIDENT_DOWNLOAD_F64(y);
    TEMBEAM_RESIDENT_DOWNLOAD_F64(z); TEMBEAM_RESIDENT_DOWNLOAD_F64(px);
    TEMBEAM_RESIDENT_DOWNLOAD_F64(py); TEMBEAM_RESIDENT_DOWNLOAD_F64(pz);
#undef TEMBEAM_RESIDENT_DOWNLOAD_F64
    error = cudaMemcpy(host_work, w.work, bytes, cudaMemcpyDeviceToHost);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_DOWNLOAD_STATE);
        return status_code(call_status);
    }
    ++handle->resident_state_download_count;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_download_resident_static_program_v2_f32(
    void* opaque, std::size_t particle_count,
    float* host_x, float* host_y, float* host_z,
    float* host_px, float* host_py, float* host_pz, double* host_work,
    TembeamCudaV2CallStatus* call_status) {
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    PreparedProgramF32* handle = static_cast<PreparedProgramF32*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V2_MAGIC_F32 ||
        !handle->resident_state_loaded || handle->resident_state_failed ||
        particle_count != handle->resident_particle_count || host_x == nullptr ||
        host_y == nullptr || host_z == nullptr || host_px == nullptr ||
        host_py == nullptr || host_pz == nullptr || host_work == nullptr) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(handle->device_index);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_SELECT_DEVICE);
        return status_code(call_status);
    }
    auto& w = handle->workspace;
    const std::size_t state_bytes = particle_count * sizeof(float);
#define TEMBEAM_RESIDENT_DOWNLOAD_F32(member) do { \
    error = cudaMemcpy(host_##member, w.member, state_bytes, cudaMemcpyDeviceToHost); \
    if (error != cudaSuccess) { record_primary(call_status, error, PHASE_DOWNLOAD_STATE); return status_code(call_status); } \
} while (0)
    TEMBEAM_RESIDENT_DOWNLOAD_F32(x); TEMBEAM_RESIDENT_DOWNLOAD_F32(y);
    TEMBEAM_RESIDENT_DOWNLOAD_F32(z); TEMBEAM_RESIDENT_DOWNLOAD_F32(px);
    TEMBEAM_RESIDENT_DOWNLOAD_F32(py); TEMBEAM_RESIDENT_DOWNLOAD_F32(pz);
#undef TEMBEAM_RESIDENT_DOWNLOAD_F32
    error = cudaMemcpy(host_work, w.work, particle_count * sizeof(double),
                       cudaMemcpyDeviceToHost);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_DOWNLOAD_STATE);
        return status_code(call_status);
    }
    ++handle->resident_state_download_count;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_advance_resident_direct_coulomb_static_v3_f64(
    void* opaque, double charge, double mass, double dt,
    std::uint64_t step_count, int integrator, double epsilon_m,
    TembeamCudaDirectCoulombStaticInfoV1* info,
    TembeamCudaV2CallStatus* call_status) {
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    if (info != nullptr) {
        *info = {1,0,0,0,0,0,0,NO_FAILURE,NO_FAILURE,NO_FAILURE,INFINITY};
    }
    PreparedProgramV3F64* handle =
        static_cast<PreparedProgramV3F64*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V3_MAGIC_F64 ||
        handle->mixed_fields != 0 || !handle->resident_state_loaded ||
        handle->resident_state_failed || handle->resident_apertures.configured ||
        handle->resident_particle_count == 0 ||
        handle->resident_particle_count > 4096 || step_count == 0 ||
        !isfinite(charge) || !isfinite(mass) || !(mass > 0.0) ||
        !isfinite(dt) || !(dt > 0.0) || !isfinite(epsilon_m) ||
        epsilon_m < 0.0 || (integrator != 0 && integrator != 1) ||
        info == nullptr || step_count > UINT64_MAX - 1 ||
        step_count > UINT64_MAX - handle->resident_completed_steps) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return status_code(call_status);
    }

    cudaError_t error = cudaSetDevice(handle->device_index);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_SELECT_DEVICE);
        return status_code(call_status);
    }
    const std::size_t count = handle->resident_particle_count;
    if (count > SIZE_MAX / (3 * sizeof(double))) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return status_code(call_status);
    }
    const std::size_t force_bytes = 3 * count * sizeof(double);
    double* force_arena = nullptr;
    unsigned long long* direct_failure = nullptr;
    unsigned long long* coupled_failure_step = nullptr;
    unsigned long long* minimum_key = nullptr;
    unsigned long long host_direct = NO_FAILURE;
    unsigned long long host_external = NO_FAILURE;
    unsigned long long host_failure_step = NO_FAILURE;
    unsigned long long host_minimum = 0x7ff0000000000000ULL;
    const unsigned long long no_failure = NO_FAILURE;
    const unsigned long long infinity_key = 0x7ff0000000000000ULL;
    auto& w = handle->workspace;

    error = cudaMalloc(reinterpret_cast<void**>(&force_arena), force_bytes);
    if (error == cudaSuccess)
        error = cudaMalloc(reinterpret_cast<void**>(&direct_failure),
                           sizeof(unsigned long long));
    if (error == cudaSuccess)
        error = cudaMalloc(reinterpret_cast<void**>(&coupled_failure_step),
                           sizeof(unsigned long long));
    if (error == cudaSuccess)
        error = cudaMalloc(reinterpret_cast<void**>(&minimum_key),
                           sizeof(unsigned long long));
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_ALLOCATE_WORKSPACE);
        goto coupled_cleanup;
    }
    error = cudaMemcpy(direct_failure, &no_failure, sizeof(no_failure),
                       cudaMemcpyHostToDevice);
    if (error == cudaSuccess)
        error = cudaMemcpy(coupled_failure_step, &no_failure,
                           sizeof(no_failure), cudaMemcpyHostToDevice);
    if (error == cudaSuccess)
        error = cudaMemcpy(minimum_key, &infinity_key, sizeof(infinity_key),
                           cudaMemcpyHostToDevice);
    if (error == cudaSuccess)
        error = cudaMemcpy(w.failure, &no_failure, sizeof(no_failure),
                           cudaMemcpyHostToDevice);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_UPLOAD_STATE);
        goto coupled_cleanup;
    }

    {
        const double coulomb_charge_squared =
            (8.9875517923e9 * charge) * charge;
        if (!isfinite(coulomb_charge_squared)) {
            record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
            goto coupled_cleanup;
        }
        double* force_x = force_arena;
        double* force_y = force_x + count;
        double* force_z = force_y + count;
        const dim3 blocks(static_cast<unsigned int>(
            (count + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK));
        error = tembeam_cuda_launch_direct_coulomb_force_v2_f64(
            w.x,w.y,w.z,force_x,force_y,force_z,count,
            coulomb_charge_squared,epsilon_m,0,0,direct_failure,w.failure,
            coupled_failure_step,minimum_key);
        if (error != cudaSuccess) {
            record_primary(call_status, error, PHASE_LAUNCH);
            handle->resident_state_failed = true;
            goto coupled_cleanup;
        }
        info->force_evaluation_count = 1;
        info->kernel_launch_count = 1;
        ++handle->resident_advance_call_count;
        for (std::uint64_t step = 0; step < step_count; ++step) {
            error = launch_v3_f64_coupled(
                integrator,blocks,w.x,w.y,w.z,w.px,w.py,w.pz,count,
                handle->opcodes,handle->opcode_count,handle->uniforms,
                handle->glasers,handle->gaps,handle->multipoles,handle->maps,
                static_cast<const double*>(handle->map_axes),
                static_cast<const double*>(handle->map_fields),charge,mass,dt,
                w.work,w.failure,force_x,force_y,force_z,direct_failure,step);
            if (error == cudaSuccess)
                error = tembeam_cuda_launch_direct_coulomb_force_v2_f64(
                    w.x,w.y,w.z,force_x,force_y,force_z,count,
                    coulomb_charge_squared,epsilon_m,step+1,2,direct_failure,
                    w.failure,coupled_failure_step,minimum_key);
            if (error == cudaSuccess)
                error = tembeam_cuda_launch_direct_coulomb_final_kick_f64(
                    w.px,w.py,w.pz,force_x,force_y,force_z,count,dt,step,
                    direct_failure,w.failure);
            if (error != cudaSuccess) {
                record_primary(call_status, error, PHASE_LAUNCH);
                handle->resident_state_failed = true;
                goto coupled_cleanup;
            }
            ++info->force_evaluation_count;
            info->kernel_launch_count += 3;
        }
    }

    error = cudaMemcpy(&host_direct, direct_failure, sizeof(host_direct),
                       cudaMemcpyDeviceToHost);
    if (error == cudaSuccess)
        error = cudaMemcpy(&host_external, w.failure, sizeof(host_external),
                           cudaMemcpyDeviceToHost);
    if (error == cudaSuccess)
        error = cudaMemcpy(&host_failure_step, coupled_failure_step,
                           sizeof(host_failure_step), cudaMemcpyDeviceToHost);
    if (error == cudaSuccess)
        error = cudaMemcpy(&host_minimum, minimum_key, sizeof(host_minimum),
                           cudaMemcpyDeviceToHost);
    info->terminal_diagnostic_download_count = 4;
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_COPY_FAILURE);
        handle->resident_state_failed = true;
        goto coupled_cleanup;
    }
    info->direct_failure_key = host_direct;
    info->external_failure_key = host_external;
    if (host_failure_step == NO_FAILURE && host_direct != NO_FAILURE) {
        host_failure_step = host_direct >> COUPLED_DIRECT_STEP_SHIFT;
    }
    info->failure_step = host_failure_step;
    {
        union { unsigned long long bits; double value; } minimum{};
        minimum.bits = host_minimum;
        info->minimum_pair_separation_m = minimum.value;
    }
    if (host_direct != NO_FAILURE || host_external != NO_FAILURE) {
        handle->resident_state_failed = true;
    } else {
        handle->resident_completed_steps += step_count;
    }

coupled_cleanup:
    info->resident_force_bytes = force_bytes;
    info->resident_diagnostic_bytes = 4 * sizeof(unsigned long long);
    if (minimum_key != nullptr) record_cleanup(call_status, cudaFree(minimum_key));
    if (coupled_failure_step != nullptr)
        record_cleanup(call_status, cudaFree(coupled_failure_step));
    if (direct_failure != nullptr)
        record_cleanup(call_status, cudaFree(direct_failure));
    if (force_arena != nullptr) record_cleanup(call_status, cudaFree(force_arena));
    return status_code(call_status);
}

extern "C" int tembeam_cuda_advance_resident_direct_coulomb_static_v4_f64(
    void* opaque, double charge, double mass, double dt,
    std::uint64_t step_count, int integrator, double epsilon_m,
    TembeamCudaDirectCoulombStaticInfoV2* info,
    TembeamCudaV2CallStatus* call_status) {
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    if (info != nullptr) {
        *info = TembeamCudaDirectCoulombStaticInfoV2{};
        info->contract_version = 2;
        info->minimum_pair_separation_m = INFINITY;
    }
    auto* handle = static_cast<PreparedProgramV3F64*>(opaque);
    if (info == nullptr || handle == nullptr ||
        handle->magic != PREPARED_V3_MAGIC_F64 || handle->mixed_fields != 0 ||
        !handle->resident_state_loaded || handle->resident_state_failed ||
        handle->resident_apertures.configured ||
        handle->resident_particle_count == 0 || step_count == 0 ||
        step_count == UINT64_MAX ||
        step_count > UINT64_MAX - handle->resident_completed_steps ||
        !isfinite(charge) || charge == 0.0 || !isfinite(mass) || mass <= 0.0 ||
        !isfinite(dt) || dt <= 0.0 || !isfinite(epsilon_m) || epsilon_m < 0.0 ||
        !isfinite(dt * static_cast<double>(step_count)) ||
        (integrator != 0 && integrator != 1)) {
        record_primary(call_status,cudaErrorInvalidValue,PHASE_VALIDATE);
        return status_code(call_status);
    }
    const std::size_t count = handle->resident_particle_count;
    const std::size_t failure_bytes_per_particle =
        sizeof(TembeamCoulombFailureCandidateV1) +
        sizeof(TembeamStaticFailureCandidateV1);
    if (count > SIZE_MAX / (3 * sizeof(double)) ||
        count > (SIZE_MAX - sizeof(unsigned int) - sizeof(unsigned long long)) /
                    failure_bytes_per_particle) {
        record_primary(call_status,cudaErrorInvalidValue,PHASE_VALIDATE);
        return status_code(call_status);
    }
    const double prefactor = (8.9875517923e9 * charge) * charge;
    if (!isfinite(prefactor) || prefactor <= 0.0) {
        record_primary(call_status,cudaErrorInvalidValue,PHASE_VALIDATE);
        return status_code(call_status);
    }
    cudaError_t error = cudaSetDevice(handle->device_index);
    if (error != cudaSuccess) {
        record_primary(call_status,error,PHASE_SELECT_DEVICE);
        return status_code(call_status);
    }
    dim3 blocks;
    error = static_launch_blocks(count, &blocks);
    if (error != cudaSuccess) {
        record_primary(call_status,error,PHASE_VALIDATE);
        return status_code(call_status);
    }
    const std::size_t force_bytes = 3 * count * sizeof(double);
    const std::size_t candidate_bytes =
        count * sizeof(TembeamCoulombFailureCandidateV1);
    double* forces = nullptr;
    TembeamCoulombFailureCandidateV1* candidates = nullptr;
    unsigned int* any_failure = nullptr;
    unsigned long long* minimum_key = nullptr;
    unsigned long long host_minimum = NO_FAILURE;
    std::uint64_t downloads = 0;
    auto& w = handle->workspace;
    info->force_evaluation_count = tembeam_force_evaluation_count(step_count);
    info->kernel_launch_count = tembeam_kernel_launch_count(step_count);
    info->resident_force_bytes = force_bytes;
    info->resident_diagnostic_bytes = count * failure_bytes_per_particle +
        sizeof(unsigned int) + sizeof(unsigned long long);

#define TEMBEAM_COUPLED_V2_CHECK(operation, phase) do { \
    error = (operation); \
    if (error != cudaSuccess) { \
        record_primary(call_status,error,phase); \
        handle->resident_state_failed = true; \
        goto coupled_v2_cleanup; \
    } \
} while (0)
    TEMBEAM_COUPLED_V2_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&forces),force_bytes),PHASE_ALLOCATE_WORKSPACE);
    TEMBEAM_COUPLED_V2_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&candidates),candidate_bytes),PHASE_ALLOCATE_WORKSPACE);
    TEMBEAM_COUPLED_V2_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&any_failure),sizeof(unsigned int)),PHASE_ALLOCATE_WORKSPACE);
    TEMBEAM_COUPLED_V2_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&minimum_key),sizeof(unsigned long long)),PHASE_ALLOCATE_WORKSPACE);
    TEMBEAM_COUPLED_V2_CHECK(cudaMemset(candidates,0,candidate_bytes),PHASE_UPLOAD_STATE);
    TEMBEAM_COUPLED_V2_CHECK(cudaMemset(any_failure,0,sizeof(unsigned int)),PHASE_UPLOAD_STATE);
    TEMBEAM_COUPLED_V2_CHECK(cudaMemcpy(minimum_key,&host_minimum,
        sizeof(host_minimum),cudaMemcpyHostToDevice),PHASE_UPLOAD_STATE);
    TEMBEAM_COUPLED_V2_CHECK(reset_static_failure_candidates(
        w.static_failures,count),PHASE_UPLOAD_STATE);
    TEMBEAM_COUPLED_V2_CHECK(tembeam_cuda_launch_direct_coulomb_force_v3_f64(
        blocks.x,w.x,w.y,w.z,forces,forces+count,forces+2*count,count,
        prefactor,epsilon_m,handle->resident_completed_steps,0,candidates,
        any_failure,minimum_key),PHASE_LAUNCH);
    ++handle->resident_advance_call_count;
    for (std::uint64_t local_step = 0; local_step < step_count; ++local_step) {
        const std::uint64_t step = handle->resident_completed_steps + local_step;
        TEMBEAM_COUPLED_V2_CHECK(launch_v3_f64_coupled_full_width(
            integrator,blocks,w.x,w.y,w.z,w.px,w.py,w.pz,count,
            handle->opcodes,handle->opcode_count,handle->uniforms,handle->glasers,
            handle->gaps,handle->multipoles,handle->maps,
            static_cast<const double*>(handle->map_axes),
            static_cast<const double*>(handle->map_fields),charge,mass,dt,w.work,
            w.static_failures,forces,forces+count,forces+2*count,
            candidates,any_failure,step),PHASE_LAUNCH);
        TEMBEAM_COUPLED_V2_CHECK(tembeam_cuda_launch_direct_coulomb_force_v3_f64(
            blocks.x,w.x,w.y,w.z,forces,forces+count,forces+2*count,count,
            prefactor,epsilon_m,step,2,candidates,any_failure,minimum_key),PHASE_LAUNCH);
        TEMBEAM_COUPLED_V2_CHECK(tembeam_cuda_launch_direct_coulomb_final_kick_v3_f64(
            blocks.x,w.px,w.py,w.pz,forces,forces+count,forces+2*count,count,
            dt,step,candidates,any_failure),PHASE_LAUNCH);
    }
    TEMBEAM_COUPLED_V2_CHECK(tembeam_cuda_download_direct_coulomb_failure_v1(
        candidates,any_failure,count,&info->direct_failure,&downloads),PHASE_COPY_FAILURE);
    info->terminal_diagnostic_download_count += downloads;
    downloads = 0;
    TEMBEAM_COUPLED_V2_CHECK(download_static_failure(
        w.static_failures,count,true,&info->external_failure,&downloads),PHASE_COPY_FAILURE);
    info->terminal_diagnostic_download_count += downloads;
    if (info->direct_failure.present != 0U || info->external_failure.present != 0U) {
        handle->resident_state_failed = true;
        goto coupled_v2_cleanup;
    }
    TEMBEAM_COUPLED_V2_CHECK(cudaMemcpy(&host_minimum,minimum_key,
        sizeof(host_minimum),cudaMemcpyDeviceToHost),PHASE_COPY_FAILURE);
    ++info->terminal_diagnostic_download_count;
    if (count == 1) {
        if (host_minimum != NO_FAILURE) {
            record_primary(call_status,cudaErrorInvalidValue,PHASE_COPY_FAILURE);
            handle->resident_state_failed = true;
            goto coupled_v2_cleanup;
        }
    } else {
        union { unsigned long long bits; double value; } minimum{};
        minimum.bits = host_minimum;
        if (!isfinite(minimum.value) || minimum.value < 0.0) {
            record_primary(call_status,cudaErrorInvalidValue,PHASE_COPY_FAILURE);
            handle->resident_state_failed = true;
            goto coupled_v2_cleanup;
        }
        info->minimum_pair_separation_m = minimum.value;
    }
coupled_v2_cleanup:
    if (minimum_key != nullptr) record_cleanup(call_status,cudaFree(minimum_key));
    if (any_failure != nullptr) record_cleanup(call_status,cudaFree(any_failure));
    if (candidates != nullptr) record_cleanup(call_status,cudaFree(candidates));
    if (forces != nullptr) record_cleanup(call_status,cudaFree(forces));
#undef TEMBEAM_COUPLED_V2_CHECK
    if (status_code(call_status) != static_cast<int>(cudaSuccess))
        handle->resident_state_failed = true;
    if (!handle->resident_state_failed)
        handle->resident_completed_steps += step_count;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_fail_resident_static_program_v3_f64(void* opaque) {
    auto* handle = static_cast<PreparedProgramV3F64*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V3_MAGIC_F64)
        return static_cast<int>(cudaErrorInvalidValue);
    handle->resident_state_failed = true;
    return static_cast<int>(cudaSuccess);
}

extern "C" int tembeam_cuda_download_resident_static_program_v3_f64(
    void* opaque, std::size_t particle_count,
    double* host_x, double* host_y, double* host_z,
    double* host_px, double* host_py, double* host_pz, double* host_work,
    TembeamCudaV2CallStatus* call_status) {
    if(call_status==nullptr)return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    PreparedProgramV3F64* handle=static_cast<PreparedProgramV3F64*>(opaque);
    if(handle==nullptr || handle->magic!=PREPARED_V3_MAGIC_F64 ||
       !handle->resident_state_loaded || handle->resident_state_failed ||
       particle_count!=handle->resident_particle_count || host_x==nullptr ||
       host_y==nullptr || host_z==nullptr || host_px==nullptr ||
       host_py==nullptr || host_pz==nullptr || host_work==nullptr) {
        record_primary(call_status,cudaErrorInvalidValue,PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error=cudaSetDevice(handle->device_index);
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_SELECT_DEVICE);return status_code(call_status);}
    auto& w=handle->workspace;
    const std::size_t bytes=particle_count*sizeof(double);
#define TEMBEAM_RESIDENT_V3_DOWNLOAD_F64(member) do { \
    error=cudaMemcpy(host_##member,w.member,bytes,cudaMemcpyDeviceToHost); \
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_DOWNLOAD_STATE);return status_code(call_status);} \
} while(0)
    TEMBEAM_RESIDENT_V3_DOWNLOAD_F64(x); TEMBEAM_RESIDENT_V3_DOWNLOAD_F64(y);
    TEMBEAM_RESIDENT_V3_DOWNLOAD_F64(z); TEMBEAM_RESIDENT_V3_DOWNLOAD_F64(px);
    TEMBEAM_RESIDENT_V3_DOWNLOAD_F64(py); TEMBEAM_RESIDENT_V3_DOWNLOAD_F64(pz);
#undef TEMBEAM_RESIDENT_V3_DOWNLOAD_F64
    error=cudaMemcpy(host_work,w.work,bytes,cudaMemcpyDeviceToHost);
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_DOWNLOAD_STATE);return status_code(call_status);}
    ++handle->resident_state_download_count;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_download_resident_static_program_v3_f32(
    void* opaque, std::size_t particle_count,
    float* host_x, float* host_y, float* host_z,
    float* host_px, float* host_py, float* host_pz, double* host_work,
    TembeamCudaV2CallStatus* call_status) {
    if(call_status==nullptr)return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    PreparedProgramV3F32* handle=static_cast<PreparedProgramV3F32*>(opaque);
    if(handle==nullptr || handle->magic!=PREPARED_V3_MAGIC_F32 ||
       !handle->resident_state_loaded || handle->resident_state_failed ||
       particle_count!=handle->resident_particle_count || host_x==nullptr ||
       host_y==nullptr || host_z==nullptr || host_px==nullptr ||
       host_py==nullptr || host_pz==nullptr || host_work==nullptr) {
        record_primary(call_status,cudaErrorInvalidValue,PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error=cudaSetDevice(handle->device_index);
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_SELECT_DEVICE);return status_code(call_status);}
    auto& w=handle->workspace;
    const std::size_t state_bytes=particle_count*sizeof(float);
#define TEMBEAM_RESIDENT_V3_DOWNLOAD_F32(member) do { \
    error=cudaMemcpy(host_##member,w.member,state_bytes,cudaMemcpyDeviceToHost); \
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_DOWNLOAD_STATE);return status_code(call_status);} \
} while(0)
    TEMBEAM_RESIDENT_V3_DOWNLOAD_F32(x); TEMBEAM_RESIDENT_V3_DOWNLOAD_F32(y);
    TEMBEAM_RESIDENT_V3_DOWNLOAD_F32(z); TEMBEAM_RESIDENT_V3_DOWNLOAD_F32(px);
    TEMBEAM_RESIDENT_V3_DOWNLOAD_F32(py); TEMBEAM_RESIDENT_V3_DOWNLOAD_F32(pz);
#undef TEMBEAM_RESIDENT_V3_DOWNLOAD_F32
    error=cudaMemcpy(host_work,w.work,particle_count*sizeof(double),
                     cudaMemcpyDeviceToHost);
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_DOWNLOAD_STATE);return status_code(call_status);}
    ++handle->resident_state_download_count;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_download_resident_static_program_v2_events_f64(
    void* opaque, TembeamCudaResidentPlaneEventV1* host_events,
    std::size_t host_event_capacity, std::size_t* out_event_count,
    TembeamCudaV2CallStatus* call_status) {
    if (out_event_count != nullptr) *out_event_count = 0;
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    PreparedProgramF64* handle = static_cast<PreparedProgramF64*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V2_MAGIC_F64 ||
        !handle->resident_state_loaded || handle->resident_state_failed ||
        !handle->resident_events.configured || out_event_count == nullptr ||
        host_event_capacity < handle->resident_events.event_count ||
        (handle->resident_events.event_count > 0 && host_events == nullptr)) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(handle->device_index);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_SELECT_DEVICE);
        return status_code(call_status);
    }
    error = refresh_resident_event_counters(handle->resident_events);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_COPY_FAILURE);
        return status_code(call_status);
    }
    const std::size_t count = handle->resident_events.event_count;
    if (host_event_capacity < count || (count > 0 && host_events == nullptr)) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return status_code(call_status);
    }
    if (count > 0) {
        error = cudaMemcpy(
            host_events, handle->resident_events.events,
            count * sizeof(TembeamCudaResidentPlaneEventV1),
            cudaMemcpyDeviceToHost);
        if (error != cudaSuccess) {
            record_primary(call_status, error, PHASE_DOWNLOAD_STATE);
            return status_code(call_status);
        }
    }
    *out_event_count = count;
    ++handle->resident_events.event_download_count;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_download_resident_static_program_v2_events_f32(
    void* opaque, TembeamCudaResidentPlaneEventV1* host_events,
    std::size_t host_event_capacity, std::size_t* out_event_count,
    TembeamCudaV2CallStatus* call_status) {
    if (out_event_count != nullptr) *out_event_count = 0;
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    PreparedProgramF32* handle = static_cast<PreparedProgramF32*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V2_MAGIC_F32 ||
        !handle->resident_state_loaded || handle->resident_state_failed ||
        !handle->resident_events.configured || out_event_count == nullptr ||
        host_event_capacity < handle->resident_events.event_count ||
        (handle->resident_events.event_count > 0 && host_events == nullptr)) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(handle->device_index);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_SELECT_DEVICE);
        return status_code(call_status);
    }
    error = refresh_resident_event_counters(handle->resident_events);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_COPY_FAILURE);
        return status_code(call_status);
    }
    const std::size_t count = handle->resident_events.event_count;
    if (host_event_capacity < count || (count > 0 && host_events == nullptr)) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return status_code(call_status);
    }
    if (count > 0) {
        error = cudaMemcpy(
            host_events, handle->resident_events.events,
            count * sizeof(TembeamCudaResidentPlaneEventV1),
            cudaMemcpyDeviceToHost);
        if (error != cudaSuccess) {
            record_primary(call_status, error, PHASE_DOWNLOAD_STATE);
            return status_code(call_status);
        }
    }
    *out_event_count = count;
    ++handle->resident_events.event_download_count;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_download_resident_static_program_v2_aperture_events_f64(
    void* opaque, TembeamCudaResidentApertureEventV2* host_events,
    std::size_t host_event_capacity, std::size_t* out_event_count,
    TembeamCudaV2CallStatus* call_status) {
    if (out_event_count != nullptr) *out_event_count = 0;
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    PreparedProgramF64* handle = static_cast<PreparedProgramF64*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V2_MAGIC_F64 ||
        !handle->resident_state_loaded || handle->resident_state_failed ||
        !handle->resident_apertures.configured ||
        handle->resident_apertures.failed || out_event_count == nullptr ||
        host_event_capacity < handle->resident_apertures.event_count ||
        (handle->resident_apertures.event_count > 0 && host_events == nullptr)) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(handle->device_index);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_SELECT_DEVICE);
        return status_code(call_status);
    }
    const std::size_t count = handle->resident_apertures.event_count;
    TembeamCudaResidentGeometryEventV2* geometry_events = count == 0 ?
        nullptr : new (std::nothrow) TembeamCudaResidentGeometryEventV2[count];
    if (count > 0 && geometry_events == nullptr)
        error = cudaErrorMemoryAllocation;
    if (error == cudaSuccess && count > 0) error = cudaMemcpy(
        geometry_events, handle->resident_apertures.events,
        count * sizeof(TembeamCudaResidentGeometryEventV2),
        cudaMemcpyDeviceToHost);
    if (error == cudaSuccess) {
        for (std::size_t index = 0; index < count; ++index) {
            if (geometry_events[index].kind != 1U) {
                error = cudaErrorInvalidValue;
                break;
            }
            TembeamCudaResidentApertureEventV2 event{};
            event.particle_index = geometry_events[index].particle_index;
            event.aperture_index = geometry_events[index].descriptor_index;
            event.step_index = geometry_events[index].step_index;
            event.localization = geometry_events[index].localization;
            event.direction = geometry_events[index].direction;
            event.outcome = geometry_events[index].outcome;
            event.policy = geometry_events[index].policy;
            event.fraction = geometry_events[index].fraction;
            for (unsigned int axis = 0; axis < 3; ++axis) {
                event.position[axis] = geometry_events[index].position[axis];
                event.momentum[axis] = geometry_events[index].momentum[axis];
                event.local_position[axis] =
                    geometry_events[index].local_position[axis];
            }
            host_events[index] = event;
        }
    }
    delete[] geometry_events;
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_DOWNLOAD_STATE);
        return status_code(call_status);
    }
    *out_event_count = count;
    ++handle->resident_apertures.event_download_count;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_download_resident_static_program_v2_aperture_events_f32(
    void* opaque, TembeamCudaResidentApertureEventV2* host_events,
    std::size_t host_event_capacity, std::size_t* out_event_count,
    TembeamCudaV2CallStatus* call_status) {
    if (out_event_count != nullptr) *out_event_count = 0;
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    PreparedProgramF32* handle = static_cast<PreparedProgramF32*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V2_MAGIC_F32 ||
        !handle->resident_state_loaded || handle->resident_state_failed ||
        !handle->resident_apertures.configured ||
        handle->resident_apertures.failed || out_event_count == nullptr ||
        host_event_capacity < handle->resident_apertures.event_count ||
        (handle->resident_apertures.event_count > 0 && host_events == nullptr)) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(handle->device_index);
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_SELECT_DEVICE);
        return status_code(call_status);
    }
    const std::size_t count = handle->resident_apertures.event_count;
    TembeamCudaResidentGeometryEventV2* geometry_events = count == 0 ?
        nullptr : new (std::nothrow) TembeamCudaResidentGeometryEventV2[count];
    if (count > 0 && geometry_events == nullptr)
        error = cudaErrorMemoryAllocation;
    if (error == cudaSuccess && count > 0) error = cudaMemcpy(
        geometry_events, handle->resident_apertures.events,
        count * sizeof(TembeamCudaResidentGeometryEventV2),
        cudaMemcpyDeviceToHost);
    if (error == cudaSuccess) {
        for (std::size_t index = 0; index < count; ++index) {
            if (geometry_events[index].kind != 1U) {
                error = cudaErrorInvalidValue;
                break;
            }
            TembeamCudaResidentApertureEventV2 event{};
            event.particle_index = geometry_events[index].particle_index;
            event.aperture_index = geometry_events[index].descriptor_index;
            event.step_index = geometry_events[index].step_index;
            event.localization = geometry_events[index].localization;
            event.direction = geometry_events[index].direction;
            event.outcome = geometry_events[index].outcome;
            event.policy = geometry_events[index].policy;
            event.fraction = geometry_events[index].fraction;
            for (unsigned int axis = 0; axis < 3; ++axis) {
                event.position[axis] = geometry_events[index].position[axis];
                event.momentum[axis] = geometry_events[index].momentum[axis];
                event.local_position[axis] =
                    geometry_events[index].local_position[axis];
            }
            host_events[index] = event;
        }
    }
    delete[] geometry_events;
    if (error != cudaSuccess) {
        record_primary(call_status, error, PHASE_DOWNLOAD_STATE);
        return status_code(call_status);
    }
    *out_event_count = count;
    ++handle->resident_apertures.event_download_count;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_download_resident_static_program_v2_aperture_statuses_f64(
    void* opaque, TembeamCudaResidentApertureParticleStatusV2* host_statuses,
    std::size_t host_status_capacity, std::size_t* out_status_count,
    TembeamCudaV2CallStatus* call_status) {
    if (out_status_count != nullptr) *out_status_count = 0;
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    PreparedProgramF64* handle = static_cast<PreparedProgramF64*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V2_MAGIC_F64 ||
        !handle->resident_state_loaded || handle->resident_state_failed ||
        !handle->resident_apertures.configured ||
        handle->resident_apertures.failed || host_statuses == nullptr ||
        out_status_count == nullptr ||
        host_status_capacity < handle->resident_particle_count) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(handle->device_index);
    TembeamCudaResidentGeometryParticleStatusV2* geometry_statuses =
        new (std::nothrow) TembeamCudaResidentGeometryParticleStatusV2[
            handle->resident_particle_count];
    if (geometry_statuses == nullptr) error = cudaErrorMemoryAllocation;
    if (error == cudaSuccess) error = cudaMemcpy(
        geometry_statuses, handle->resident_apertures.statuses,
        handle->resident_particle_count *
            sizeof(TembeamCudaResidentGeometryParticleStatusV2),
        cudaMemcpyDeviceToHost);
    if (error == cudaSuccess) {
        for (std::size_t index = 0; index < handle->resident_particle_count;
             ++index) {
            if (geometry_statuses[index].status > 1U) {
                error = cudaErrorInvalidValue;
                break;
            }
            TembeamCudaResidentApertureParticleStatusV2 status{};
            status.status = geometry_statuses[index].status;
            status.aperture_index = geometry_statuses[index].descriptor_index;
            status.step_index = geometry_statuses[index].step_index;
            status.fraction = geometry_statuses[index].fraction;
            host_statuses[index] = status;
        }
    }
    delete[] geometry_statuses;
    if (error != cudaSuccess) {
        record_primary(call_status, error,
                       error == cudaErrorInvalidDevice ? PHASE_SELECT_DEVICE :
                       PHASE_DOWNLOAD_STATE);
        return status_code(call_status);
    }
    *out_status_count = handle->resident_particle_count;
    ++handle->resident_apertures.status_download_count;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_download_resident_static_program_v2_aperture_statuses_f32(
    void* opaque, TembeamCudaResidentApertureParticleStatusV2* host_statuses,
    std::size_t host_status_capacity, std::size_t* out_status_count,
    TembeamCudaV2CallStatus* call_status) {
    if (out_status_count != nullptr) *out_status_count = 0;
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    PreparedProgramF32* handle = static_cast<PreparedProgramF32*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V2_MAGIC_F32 ||
        !handle->resident_state_loaded || handle->resident_state_failed ||
        !handle->resident_apertures.configured ||
        handle->resident_apertures.failed || host_statuses == nullptr ||
        out_status_count == nullptr ||
        host_status_capacity < handle->resident_particle_count) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(handle->device_index);
    TembeamCudaResidentGeometryParticleStatusV2* geometry_statuses =
        new (std::nothrow) TembeamCudaResidentGeometryParticleStatusV2[
            handle->resident_particle_count];
    if (geometry_statuses == nullptr) error = cudaErrorMemoryAllocation;
    if (error == cudaSuccess) error = cudaMemcpy(
        geometry_statuses, handle->resident_apertures.statuses,
        handle->resident_particle_count *
            sizeof(TembeamCudaResidentGeometryParticleStatusV2),
        cudaMemcpyDeviceToHost);
    if (error == cudaSuccess) {
        for (std::size_t index = 0; index < handle->resident_particle_count;
             ++index) {
            if (geometry_statuses[index].status > 1U) {
                error = cudaErrorInvalidValue;
                break;
            }
            TembeamCudaResidentApertureParticleStatusV2 status{};
            status.status = geometry_statuses[index].status;
            status.aperture_index = geometry_statuses[index].descriptor_index;
            status.step_index = geometry_statuses[index].step_index;
            status.fraction = geometry_statuses[index].fraction;
            host_statuses[index] = status;
        }
    }
    delete[] geometry_statuses;
    if (error != cudaSuccess) {
        record_primary(call_status, error,
                       error == cudaErrorInvalidDevice ? PHASE_SELECT_DEVICE :
                       PHASE_DOWNLOAD_STATE);
        return status_code(call_status);
    }
    *out_status_count = handle->resident_particle_count;
    ++handle->resident_apertures.status_download_count;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_download_resident_static_program_v2_geometry_events_f64(
    void* opaque, std::size_t event_offset,
    TembeamCudaResidentGeometryEventV2* host_events,
    std::size_t host_event_capacity, std::size_t* out_event_count,
    TembeamCudaV2CallStatus* call_status) {
    if (out_event_count != nullptr) *out_event_count = 0;
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    PreparedProgramF64* handle = static_cast<PreparedProgramF64*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V2_MAGIC_F64 ||
        !handle->resident_state_loaded || handle->resident_state_failed ||
        !handle->resident_apertures.configured ||
        handle->resident_apertures.failed || out_event_count == nullptr) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto& geometry = handle->resident_apertures;
    if (event_offset > geometry.event_count) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const std::size_t count = geometry.event_count - event_offset;
    const std::uint64_t record_count = static_cast<std::uint64_t>(count);
    if (host_event_capacity < count || (count > 0 && host_events == nullptr) ||
        geometry.event_download_count == ULLONG_MAX ||
        record_count > ULLONG_MAX - geometry.event_record_download_count ||
        record_count > ULLONG_MAX /
            sizeof(TembeamCudaResidentGeometryEventV2)) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const std::uint64_t transfer_bytes =
        record_count * sizeof(TembeamCudaResidentGeometryEventV2);
    if (transfer_bytes > ULLONG_MAX - geometry.event_download_bytes) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(handle->device_index);
    if (error == cudaSuccess && count > 0) error = cudaMemcpy(
        host_events, geometry.events + event_offset,
        count * sizeof(TembeamCudaResidentGeometryEventV2),
        cudaMemcpyDeviceToHost);
    if (error != cudaSuccess) {
        record_primary(call_status, error,
            error == cudaErrorInvalidDevice ? PHASE_SELECT_DEVICE :
            PHASE_DOWNLOAD_STATE);
        return status_code(call_status);
    }
    *out_event_count = count;
    ++geometry.event_download_count;
    geometry.event_record_download_count += record_count;
    geometry.event_download_bytes += transfer_bytes;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_download_resident_static_program_v2_geometry_events_f32(
    void* opaque, std::size_t event_offset,
    TembeamCudaResidentGeometryEventV2* host_events,
    std::size_t host_event_capacity, std::size_t* out_event_count,
    TembeamCudaV2CallStatus* call_status) {
    if (out_event_count != nullptr) *out_event_count = 0;
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    PreparedProgramF32* handle = static_cast<PreparedProgramF32*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V2_MAGIC_F32 ||
        !handle->resident_state_loaded || handle->resident_state_failed ||
        !handle->resident_apertures.configured ||
        handle->resident_apertures.failed || out_event_count == nullptr) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto& geometry = handle->resident_apertures;
    if (event_offset > geometry.event_count) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const std::size_t count = geometry.event_count - event_offset;
    const std::uint64_t record_count = static_cast<std::uint64_t>(count);
    if (host_event_capacity < count || (count > 0 && host_events == nullptr) ||
        geometry.event_download_count == ULLONG_MAX ||
        record_count > ULLONG_MAX - geometry.event_record_download_count ||
        record_count > ULLONG_MAX /
            sizeof(TembeamCudaResidentGeometryEventV2)) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const std::uint64_t transfer_bytes =
        record_count * sizeof(TembeamCudaResidentGeometryEventV2);
    if (transfer_bytes > ULLONG_MAX - geometry.event_download_bytes) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(handle->device_index);
    if (error == cudaSuccess && count > 0) error = cudaMemcpy(
        host_events, geometry.events + event_offset,
        count * sizeof(TembeamCudaResidentGeometryEventV2),
        cudaMemcpyDeviceToHost);
    if (error != cudaSuccess) {
        record_primary(call_status, error,
            error == cudaErrorInvalidDevice ? PHASE_SELECT_DEVICE :
            PHASE_DOWNLOAD_STATE);
        return status_code(call_status);
    }
    *out_event_count = count;
    ++geometry.event_download_count;
    geometry.event_record_download_count += record_count;
    geometry.event_download_bytes += transfer_bytes;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_download_resident_static_program_v2_geometry_statuses_f64(
    void* opaque, TembeamCudaResidentGeometryParticleStatusV2* host_statuses,
    std::size_t host_status_capacity, std::size_t* out_status_count,
    TembeamCudaV2CallStatus* call_status) {
    if (out_status_count != nullptr) *out_status_count = 0;
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    PreparedProgramF64* handle = static_cast<PreparedProgramF64*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V2_MAGIC_F64 ||
        !handle->resident_state_loaded || handle->resident_state_failed ||
        !handle->resident_apertures.configured ||
        handle->resident_apertures.failed || host_statuses == nullptr ||
        out_status_count == nullptr ||
        host_status_capacity < handle->resident_particle_count) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto& geometry = handle->resident_apertures;
    const std::uint64_t record_count =
        static_cast<std::uint64_t>(handle->resident_particle_count);
    if (geometry.status_download_count == ULLONG_MAX ||
        record_count > ULLONG_MAX - geometry.status_record_download_count ||
        record_count > ULLONG_MAX /
            sizeof(TembeamCudaResidentGeometryParticleStatusV2)) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const std::uint64_t transfer_bytes = record_count *
        sizeof(TembeamCudaResidentGeometryParticleStatusV2);
    if (transfer_bytes > ULLONG_MAX - geometry.status_download_bytes) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(handle->device_index);
    if (error == cudaSuccess) error = cudaMemcpy(
        host_statuses, geometry.statuses,
        handle->resident_particle_count *
            sizeof(TembeamCudaResidentGeometryParticleStatusV2),
        cudaMemcpyDeviceToHost);
    if (error != cudaSuccess) {
        record_primary(call_status, error,
            error == cudaErrorInvalidDevice ? PHASE_SELECT_DEVICE :
            PHASE_DOWNLOAD_STATE);
        return status_code(call_status);
    }
    *out_status_count = handle->resident_particle_count;
    ++geometry.status_download_count;
    geometry.status_record_download_count += record_count;
    geometry.status_download_bytes += transfer_bytes;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_download_resident_static_program_v2_geometry_statuses_f32(
    void* opaque, TembeamCudaResidentGeometryParticleStatusV2* host_statuses,
    std::size_t host_status_capacity, std::size_t* out_status_count,
    TembeamCudaV2CallStatus* call_status) {
    if (out_status_count != nullptr) *out_status_count = 0;
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    PreparedProgramF32* handle = static_cast<PreparedProgramF32*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V2_MAGIC_F32 ||
        !handle->resident_state_loaded || handle->resident_state_failed ||
        !handle->resident_apertures.configured ||
        handle->resident_apertures.failed || host_statuses == nullptr ||
        out_status_count == nullptr ||
        host_status_capacity < handle->resident_particle_count) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto& geometry = handle->resident_apertures;
    const std::uint64_t record_count =
        static_cast<std::uint64_t>(handle->resident_particle_count);
    if (geometry.status_download_count == ULLONG_MAX ||
        record_count > ULLONG_MAX - geometry.status_record_download_count ||
        record_count > ULLONG_MAX /
            sizeof(TembeamCudaResidentGeometryParticleStatusV2)) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const std::uint64_t transfer_bytes = record_count *
        sizeof(TembeamCudaResidentGeometryParticleStatusV2);
    if (transfer_bytes > ULLONG_MAX - geometry.status_download_bytes) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(handle->device_index);
    if (error == cudaSuccess) error = cudaMemcpy(
        host_statuses, geometry.statuses,
        handle->resident_particle_count *
            sizeof(TembeamCudaResidentGeometryParticleStatusV2),
        cudaMemcpyDeviceToHost);
    if (error != cudaSuccess) {
        record_primary(call_status, error,
            error == cudaErrorInvalidDevice ? PHASE_SELECT_DEVICE :
            PHASE_DOWNLOAD_STATE);
        return status_code(call_status);
    }
    *out_status_count = handle->resident_particle_count;
    ++geometry.status_download_count;
    geometry.status_record_download_count += record_count;
    geometry.status_download_bytes += transfer_bytes;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_download_resident_static_program_v2_geometry_energy_drift_f64(
    void* opaque, double* host_maximum_relative_drift,
    std::size_t host_capacity, std::size_t* out_count,
    TembeamCudaV2CallStatus* call_status) {
    if (out_count != nullptr) *out_count = 0;
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    PreparedProgramF64* handle = static_cast<PreparedProgramF64*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V2_MAGIC_F64 ||
        !handle->resident_state_loaded || handle->resident_state_failed ||
        !handle->resident_apertures.configured ||
        handle->resident_apertures.failed ||
        !handle->resident_apertures.conservation_tracked ||
        host_maximum_relative_drift == nullptr || out_count == nullptr ||
        host_capacity < handle->resident_particle_count) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(handle->device_index);
    if (error == cudaSuccess) error = cudaMemcpy(
        host_maximum_relative_drift,
        handle->resident_apertures.maximum_relative_energy_drift,
        handle->resident_particle_count * sizeof(double),
        cudaMemcpyDeviceToHost);
    if (error != cudaSuccess) {
        record_primary(call_status, error,
            error == cudaErrorInvalidDevice ? PHASE_SELECT_DEVICE :
            PHASE_DOWNLOAD_STATE);
        return status_code(call_status);
    }
    *out_count = handle->resident_particle_count;
    ++handle->resident_apertures.conservation_download_count;
    return status_code(call_status);
}

extern "C" int tembeam_cuda_download_resident_static_program_v2_geometry_energy_drift_f32(
    void* opaque, double* host_maximum_relative_drift,
    std::size_t host_capacity, std::size_t* out_count,
    TembeamCudaV2CallStatus* call_status) {
    if (out_count != nullptr) *out_count = 0;
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    PreparedProgramF32* handle = static_cast<PreparedProgramF32*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V2_MAGIC_F32 ||
        !handle->resident_state_loaded || handle->resident_state_failed ||
        !handle->resident_apertures.configured ||
        handle->resident_apertures.failed ||
        !handle->resident_apertures.conservation_tracked ||
        host_maximum_relative_drift == nullptr || out_count == nullptr ||
        host_capacity < handle->resident_particle_count) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(handle->device_index);
    if (error == cudaSuccess) error = cudaMemcpy(
        host_maximum_relative_drift,
        handle->resident_apertures.maximum_relative_energy_drift,
        handle->resident_particle_count * sizeof(double),
        cudaMemcpyDeviceToHost);
    if (error != cudaSuccess) {
        record_primary(call_status, error,
            error == cudaErrorInvalidDevice ? PHASE_SELECT_DEVICE :
            PHASE_DOWNLOAD_STATE);
        return status_code(call_status);
    }
    *out_count = handle->resident_particle_count;
    ++handle->resident_apertures.conservation_download_count;
    return status_code(call_status);
}

namespace {

template <typename Handle>
int download_resident_geometry_events_v3(
    Handle* handle, std::size_t event_offset,
    TembeamCudaResidentGeometryEventV2* host_events,
    std::size_t host_event_capacity, std::size_t* out_event_count,
    TembeamCudaV2CallStatus* call_status) {
    if (!handle->resident_state_loaded || handle->resident_state_failed ||
        !handle->resident_apertures.configured ||
        handle->resident_apertures.failed || out_event_count == nullptr) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto& geometry = handle->resident_apertures;
    if (event_offset > geometry.event_count) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const std::size_t count = geometry.event_count - event_offset;
    const std::uint64_t record_count = static_cast<std::uint64_t>(count);
    if (host_event_capacity < count || (count > 0 && host_events == nullptr) ||
        geometry.event_download_count == ULLONG_MAX ||
        record_count > ULLONG_MAX - geometry.event_record_download_count ||
        record_count > ULLONG_MAX /
            sizeof(TembeamCudaResidentGeometryEventV2)) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const std::uint64_t transfer_bytes =
        record_count * sizeof(TembeamCudaResidentGeometryEventV2);
    if (transfer_bytes > ULLONG_MAX - geometry.event_download_bytes) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(handle->device_index);
    if (error == cudaSuccess && count > 0) error = cudaMemcpy(
        host_events, geometry.events + event_offset,
        count * sizeof(TembeamCudaResidentGeometryEventV2),
        cudaMemcpyDeviceToHost);
    if (error != cudaSuccess) {
        record_primary(call_status, error,
            error == cudaErrorInvalidDevice ? PHASE_SELECT_DEVICE :
            PHASE_DOWNLOAD_STATE);
        return status_code(call_status);
    }
    *out_event_count = count;
    ++geometry.event_download_count;
    geometry.event_record_download_count += record_count;
    geometry.event_download_bytes += transfer_bytes;
    return status_code(call_status);
}

template <typename Handle>
int download_resident_geometry_statuses_v3(
    Handle* handle,
    TembeamCudaResidentGeometryParticleStatusV2* host_statuses,
    std::size_t host_status_capacity, std::size_t* out_status_count,
    TembeamCudaV2CallStatus* call_status) {
    if (!handle->resident_state_loaded || handle->resident_state_failed ||
        !handle->resident_apertures.configured ||
        handle->resident_apertures.failed || host_statuses == nullptr ||
        out_status_count == nullptr ||
        host_status_capacity < handle->resident_particle_count) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto& geometry = handle->resident_apertures;
    const std::uint64_t record_count =
        static_cast<std::uint64_t>(handle->resident_particle_count);
    if (geometry.status_download_count == ULLONG_MAX ||
        record_count > ULLONG_MAX - geometry.status_record_download_count ||
        record_count > ULLONG_MAX /
            sizeof(TembeamCudaResidentGeometryParticleStatusV2)) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const std::uint64_t transfer_bytes = record_count *
        sizeof(TembeamCudaResidentGeometryParticleStatusV2);
    if (transfer_bytes > ULLONG_MAX - geometry.status_download_bytes) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(handle->device_index);
    if (error == cudaSuccess) error = cudaMemcpy(
        host_statuses, geometry.statuses,
        handle->resident_particle_count *
            sizeof(TembeamCudaResidentGeometryParticleStatusV2),
        cudaMemcpyDeviceToHost);
    if (error != cudaSuccess) {
        record_primary(call_status, error,
            error == cudaErrorInvalidDevice ? PHASE_SELECT_DEVICE :
            PHASE_DOWNLOAD_STATE);
        return status_code(call_status);
    }
    *out_status_count = handle->resident_particle_count;
    ++geometry.status_download_count;
    geometry.status_record_download_count += record_count;
    geometry.status_download_bytes += transfer_bytes;
    return status_code(call_status);
}

template <typename Handle>
int download_resident_geometry_energy_drift_v3(
    Handle* handle, double* host_maximum_relative_drift,
    std::size_t host_capacity, std::size_t* out_count,
    TembeamCudaV2CallStatus* call_status) {
    if (!handle->resident_state_loaded || handle->resident_state_failed ||
        !handle->resident_apertures.configured ||
        handle->resident_apertures.failed ||
        !handle->resident_apertures.conservation_tracked ||
        host_maximum_relative_drift == nullptr || out_count == nullptr ||
        host_capacity < handle->resident_particle_count) {
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t error = cudaSetDevice(handle->device_index);
    if (error == cudaSuccess) error = cudaMemcpy(
        host_maximum_relative_drift,
        handle->resident_apertures.maximum_relative_energy_drift,
        handle->resident_particle_count * sizeof(double),
        cudaMemcpyDeviceToHost);
    if (error != cudaSuccess) {
        record_primary(call_status, error,
            error == cudaErrorInvalidDevice ? PHASE_SELECT_DEVICE :
            PHASE_DOWNLOAD_STATE);
        return status_code(call_status);
    }
    *out_count = handle->resident_particle_count;
    ++handle->resident_apertures.conservation_download_count;
    return status_code(call_status);
}

}  // namespace

#define TEMBEAM_DEFINE_V3_GEOMETRY_DOWNLOADS(suffix, Handle, expected_magic)    \
extern "C" int tembeam_cuda_download_resident_static_program_v3_geometry_events_##suffix( \
    void* opaque, std::size_t event_offset,                                    \
    TembeamCudaResidentGeometryEventV2* host_events,                           \
    std::size_t host_event_capacity, std::size_t* out_event_count,             \
    TembeamCudaV2CallStatus* call_status) {                                    \
    if (out_event_count != nullptr) *out_event_count = 0;                      \
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);\
    reset_call_status(call_status);                                            \
    Handle* handle = static_cast<Handle*>(opaque);                             \
    if (handle == nullptr || handle->magic != expected_magic) {                \
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);    \
        return static_cast<int>(cudaErrorInvalidValue);                        \
    }                                                                          \
    return download_resident_geometry_events_v3(                               \
        handle, event_offset, host_events, host_event_capacity,                \
        out_event_count, call_status);                                         \
}                                                                              \
extern "C" int tembeam_cuda_download_resident_static_program_v3_geometry_statuses_##suffix( \
    void* opaque, TembeamCudaResidentGeometryParticleStatusV2* host_statuses,  \
    std::size_t host_status_capacity, std::size_t* out_status_count,           \
    TembeamCudaV2CallStatus* call_status) {                                    \
    if (out_status_count != nullptr) *out_status_count = 0;                    \
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);\
    reset_call_status(call_status);                                            \
    Handle* handle = static_cast<Handle*>(opaque);                             \
    if (handle == nullptr || handle->magic != expected_magic) {                \
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);    \
        return static_cast<int>(cudaErrorInvalidValue);                        \
    }                                                                          \
    return download_resident_geometry_statuses_v3(                             \
        handle, host_statuses, host_status_capacity, out_status_count,         \
        call_status);                                                          \
}                                                                              \
extern "C" int tembeam_cuda_download_resident_static_program_v3_geometry_energy_drift_##suffix( \
    void* opaque, double* host_maximum_relative_drift,                         \
    std::size_t host_capacity, std::size_t* out_count,                         \
    TembeamCudaV2CallStatus* call_status) {                                    \
    if (out_count != nullptr) *out_count = 0;                                  \
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);\
    reset_call_status(call_status);                                            \
    Handle* handle = static_cast<Handle*>(opaque);                             \
    if (handle == nullptr || handle->magic != expected_magic) {                \
        record_primary(call_status, cudaErrorInvalidValue, PHASE_VALIDATE);    \
        return static_cast<int>(cudaErrorInvalidValue);                        \
    }                                                                          \
    return download_resident_geometry_energy_drift_v3(                         \
        handle, host_maximum_relative_drift, host_capacity, out_count,         \
        call_status);                                                          \
}

TEMBEAM_DEFINE_V3_GEOMETRY_DOWNLOADS(
    f64, PreparedProgramV3F64, PREPARED_V3_MAGIC_F64)
TEMBEAM_DEFINE_V3_GEOMETRY_DOWNLOADS(
    f32, PreparedProgramV3F32, PREPARED_V3_MAGIC_F32)
#undef TEMBEAM_DEFINE_V3_GEOMETRY_DOWNLOADS

extern "C" int tembeam_cuda_resident_static_program_v2_aperture_info_f64(
    const void* opaque, TembeamCudaResidentApertureV2Info* info) {
    const PreparedProgramF64* handle =
        static_cast<const PreparedProgramF64*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V2_MAGIC_F64 ||
        info == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    const auto& apertures = handle->resident_apertures;
    *info = {2, 0, handle->device_index, apertures.configured ? 1U : 0U,
        apertures.aperture_count, apertures.event_capacity,
        apertures.event_count, apertures.particle_count,
        apertures.resident_bytes, apertures.descriptor_upload_count,
        apertures.event_download_count, apertures.status_download_count,
        apertures.overflow_count, apertures.active_count,
        apertures.absorbed_count, apertures.last_terminal_step,
        apertures.failed ? 1U : 0U, apertures.failure_kind,
        apertures.failure_particle, apertures.failure_step,
        apertures.failure_opcode};
    return static_cast<int>(cudaSuccess);
}

extern "C" int tembeam_cuda_resident_static_program_v2_aperture_info_f32(
    const void* opaque, TembeamCudaResidentApertureV2Info* info) {
    const PreparedProgramF32* handle =
        static_cast<const PreparedProgramF32*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V2_MAGIC_F32 ||
        info == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    const auto& apertures = handle->resident_apertures;
    *info = {2, 1, handle->device_index, apertures.configured ? 1U : 0U,
        apertures.aperture_count, apertures.event_capacity,
        apertures.event_count, apertures.particle_count,
        apertures.resident_bytes, apertures.descriptor_upload_count,
        apertures.event_download_count, apertures.status_download_count,
        apertures.overflow_count, apertures.active_count,
        apertures.absorbed_count, apertures.last_terminal_step,
        apertures.failed ? 1U : 0U, apertures.failure_kind,
        apertures.failure_particle, apertures.failure_step,
        apertures.failure_opcode};
    return static_cast<int>(cudaSuccess);
}

extern "C" int tembeam_cuda_resident_static_program_v2_geometry_info_f64(
    const void* opaque, TembeamCudaResidentGeometryV2Info* info) {
    const PreparedProgramF64* handle =
        static_cast<const PreparedProgramF64*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V2_MAGIC_F64 ||
        info == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    const auto& geometry = handle->resident_apertures;
    *info = {2, 0, handle->device_index, geometry.configured ? 1U : 0U,
        geometry.plane_count, geometry.aperture_count,
        geometry.domain_count, geometry.event_capacity,
        geometry.event_count, geometry.particle_count,
        geometry.resident_bytes, geometry.resident_conservation_bytes,
        geometry.descriptor_upload_count,
        geometry.event_download_count, geometry.event_record_download_count,
        geometry.event_download_bytes, geometry.status_download_count,
        geometry.status_record_download_count, geometry.status_download_bytes,
        geometry.conservation_download_count,
        geometry.overflow_count, geometry.active_count,
        geometry.absorbed_count, geometry.exited_count,
        geometry.last_terminal_step, geometry.failed ? 1U : 0U,
        geometry.failure_kind, geometry.failure_particle,
        geometry.failure_step, geometry.failure_opcode,
        geometry.conservation_tracked ? 1U : 0U, 0U};
    return static_cast<int>(cudaSuccess);
}

extern "C" int tembeam_cuda_resident_static_program_v2_geometry_info_f32(
    const void* opaque, TembeamCudaResidentGeometryV2Info* info) {
    const PreparedProgramF32* handle =
        static_cast<const PreparedProgramF32*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V2_MAGIC_F32 ||
        info == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    const auto& geometry = handle->resident_apertures;
    *info = {2, 1, handle->device_index, geometry.configured ? 1U : 0U,
        geometry.plane_count, geometry.aperture_count,
        geometry.domain_count, geometry.event_capacity,
        geometry.event_count, geometry.particle_count,
        geometry.resident_bytes, geometry.resident_conservation_bytes,
        geometry.descriptor_upload_count,
        geometry.event_download_count, geometry.event_record_download_count,
        geometry.event_download_bytes, geometry.status_download_count,
        geometry.status_record_download_count, geometry.status_download_bytes,
        geometry.conservation_download_count,
        geometry.overflow_count, geometry.active_count,
        geometry.absorbed_count, geometry.exited_count,
        geometry.last_terminal_step, geometry.failed ? 1U : 0U,
        geometry.failure_kind, geometry.failure_particle,
        geometry.failure_step, geometry.failure_opcode,
        geometry.conservation_tracked ? 1U : 0U, 0U};
    return static_cast<int>(cudaSuccess);
}

extern "C" int tembeam_cuda_resident_static_program_v3_geometry_info_f64(
    const void* opaque, TembeamCudaResidentGeometryV2Info* info) {
    const PreparedProgramV3F64* handle =
        static_cast<const PreparedProgramV3F64*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V3_MAGIC_F64 ||
        info == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    const auto& geometry = handle->resident_apertures;
    *info = {2, 0, handle->device_index, geometry.configured ? 1U : 0U,
        geometry.plane_count, geometry.aperture_count,
        geometry.domain_count, geometry.event_capacity,
        geometry.event_count, geometry.particle_count,
        geometry.resident_bytes, geometry.resident_conservation_bytes,
        geometry.descriptor_upload_count,
        geometry.event_download_count, geometry.event_record_download_count,
        geometry.event_download_bytes, geometry.status_download_count,
        geometry.status_record_download_count, geometry.status_download_bytes,
        geometry.conservation_download_count,
        geometry.overflow_count, geometry.active_count,
        geometry.absorbed_count, geometry.exited_count,
        geometry.last_terminal_step, geometry.failed ? 1U : 0U,
        geometry.failure_kind, geometry.failure_particle,
        geometry.failure_step, geometry.failure_opcode,
        geometry.conservation_tracked ? 1U : 0U, 0U};
    return static_cast<int>(cudaSuccess);
}

extern "C" int tembeam_cuda_resident_static_program_v3_geometry_info_f32(
    const void* opaque, TembeamCudaResidentGeometryV2Info* info) {
    const PreparedProgramV3F32* handle =
        static_cast<const PreparedProgramV3F32*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V3_MAGIC_F32 ||
        info == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    const auto& geometry = handle->resident_apertures;
    *info = {2, 1, handle->device_index, geometry.configured ? 1U : 0U,
        geometry.plane_count, geometry.aperture_count,
        geometry.domain_count, geometry.event_capacity,
        geometry.event_count, geometry.particle_count,
        geometry.resident_bytes, geometry.resident_conservation_bytes,
        geometry.descriptor_upload_count,
        geometry.event_download_count, geometry.event_record_download_count,
        geometry.event_download_bytes, geometry.status_download_count,
        geometry.status_record_download_count, geometry.status_download_bytes,
        geometry.conservation_download_count,
        geometry.overflow_count, geometry.active_count,
        geometry.absorbed_count, geometry.exited_count,
        geometry.last_terminal_step, geometry.failed ? 1U : 0U,
        geometry.failure_kind, geometry.failure_particle,
        geometry.failure_step, geometry.failure_opcode,
        geometry.conservation_tracked ? 1U : 0U, 0U};
    return static_cast<int>(cudaSuccess);
}

extern "C" int tembeam_cuda_resident_static_program_v2_event_info_f64(
    const void* opaque, TembeamCudaResidentEventV1Info* info) {
    const PreparedProgramF64* handle =
        static_cast<const PreparedProgramF64*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V2_MAGIC_F64 ||
        info == nullptr)
        return static_cast<int>(cudaErrorInvalidValue);
    const auto& events = handle->resident_events;
    *info = {1, 0, handle->device_index, events.configured ? 1U : 0U,
        events.plane_count, events.event_capacity, events.event_count,
        events.resident_bytes, events.descriptor_upload_count,
        events.event_download_count, events.overflow_count};
    return static_cast<int>(cudaSuccess);
}

extern "C" int tembeam_cuda_resident_static_program_v2_event_info_f32(
    const void* opaque, TembeamCudaResidentEventV1Info* info) {
    const PreparedProgramF32* handle =
        static_cast<const PreparedProgramF32*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V2_MAGIC_F32 ||
        info == nullptr)
        return static_cast<int>(cudaErrorInvalidValue);
    const auto& events = handle->resident_events;
    *info = {1, 1, handle->device_index, events.configured ? 1U : 0U,
        events.plane_count, events.event_capacity, events.event_count,
        events.resident_bytes, events.descriptor_upload_count,
        events.event_download_count, events.overflow_count};
    return static_cast<int>(cudaSuccess);
}

extern "C" int tembeam_cuda_resident_static_program_v2_f64_info(
    const void* opaque, TembeamCudaResidentV2Info* info) {
    const PreparedProgramF64* handle = static_cast<const PreparedProgramF64*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V2_MAGIC_F64 || info == nullptr)
        return static_cast<int>(cudaErrorInvalidValue);
    const std::size_t bytes = handle->resident_particle_count *
        (6 * sizeof(double) + sizeof(double));
    *info = {1, 0, handle->device_index,
        handle->resident_state_loaded ? 1U : 0U,
        handle->resident_particle_count, handle->workspace.capacity, bytes,
        handle->resident_state_upload_count,
        handle->resident_state_download_count,
        handle->resident_advance_call_count,
        handle->resident_completed_steps};
    return static_cast<int>(cudaSuccess);
}

extern "C" int tembeam_cuda_resident_static_program_v2_f32_info(
    const void* opaque, TembeamCudaResidentV2Info* info) {
    const PreparedProgramF32* handle = static_cast<const PreparedProgramF32*>(opaque);
    if (handle == nullptr || handle->magic != PREPARED_V2_MAGIC_F32 || info == nullptr)
        return static_cast<int>(cudaErrorInvalidValue);
    const std::size_t bytes = handle->resident_particle_count *
        (6 * sizeof(float) + sizeof(double));
    *info = {1, 1, handle->device_index,
        handle->resident_state_loaded ? 1U : 0U,
        handle->resident_particle_count, handle->workspace.capacity, bytes,
        handle->resident_state_upload_count,
        handle->resident_state_download_count,
        handle->resident_advance_call_count,
        handle->resident_completed_steps};
    return static_cast<int>(cudaSuccess);
}

extern "C" int tembeam_cuda_resident_static_program_v3_f64_info(
    const void* opaque, TembeamCudaResidentV2Info* info) {
    const PreparedProgramV3F64* handle=
        static_cast<const PreparedProgramV3F64*>(opaque);
    if(handle==nullptr || handle->magic!=PREPARED_V3_MAGIC_F64 || info==nullptr)
        return static_cast<int>(cudaErrorInvalidValue);
    const std::size_t bytes=handle->resident_particle_count*
        (6*sizeof(double)+sizeof(double));
    *info={1,0,handle->device_index,handle->resident_state_loaded?1U:0U,
        handle->resident_particle_count,handle->workspace.capacity,bytes,
        handle->resident_state_upload_count,handle->resident_state_download_count,
        handle->resident_advance_call_count,handle->resident_completed_steps};
    return static_cast<int>(cudaSuccess);
}

extern "C" int tembeam_cuda_resident_static_program_v3_f32_info(
    const void* opaque, TembeamCudaResidentV2Info* info) {
    const PreparedProgramV3F32* handle=
        static_cast<const PreparedProgramV3F32*>(opaque);
    if(handle==nullptr || handle->magic!=PREPARED_V3_MAGIC_F32 || info==nullptr)
        return static_cast<int>(cudaErrorInvalidValue);
    const std::size_t bytes=handle->resident_particle_count*
        (6*sizeof(float)+sizeof(double));
    *info={1,1,handle->device_index,handle->resident_state_loaded?1U:0U,
        handle->resident_particle_count,handle->workspace.capacity,bytes,
        handle->resident_state_upload_count,handle->resident_state_download_count,
        handle->resident_advance_call_count,handle->resident_completed_steps};
    return static_cast<int>(cudaSuccess);
}

extern "C" int tembeam_cuda_prepared_static_program_v2_f64_info(
    const void* opaque, TembeamCudaPreparedV2Info* info) {
    const PreparedProgramF64* handle=static_cast<const PreparedProgramF64*>(opaque);
    if(handle==nullptr||handle->magic!=PREPARED_V2_MAGIC_F64||info==nullptr)return static_cast<int>(cudaErrorInvalidValue);
    *info={1,0,handle->device_index,0,handle->opcode_count,handle->uniform_count,
        handle->glaser_count,handle->gap_count,handle->multipole_count,
        handle->resident_bytes,handle->workspace.capacity,1,handle->invocation_count,
        handle->workspace_growth_count};
    return static_cast<int>(cudaSuccess);
}

extern "C" int tembeam_cuda_prepared_static_program_v2_f32_info(
    const void* opaque, TembeamCudaPreparedV2Info* info) {
    const PreparedProgramF32* handle=static_cast<const PreparedProgramF32*>(opaque);
    if(handle==nullptr||handle->magic!=PREPARED_V2_MAGIC_F32||info==nullptr)return static_cast<int>(cudaErrorInvalidValue);
    *info={1,1,handle->device_index,0,handle->opcode_count,handle->uniform_count,
        handle->glaser_count,handle->gap_count,handle->multipole_count,
        handle->resident_bytes,handle->workspace.capacity,1,handle->invocation_count,
        handle->workspace_growth_count};
    return static_cast<int>(cudaSuccess);
}

extern "C" int tembeam_cuda_prepared_static_program_v3_f64_info(
    const void* opaque, TembeamCudaPreparedV3Info* info) {
    const PreparedProgramV3F64* handle=
        static_cast<const PreparedProgramV3F64*>(opaque);
    if(handle==nullptr || handle->magic!=PREPARED_V3_MAGIC_F64 || info==nullptr)
        return static_cast<int>(cudaErrorInvalidValue);
    *info={1,0,handle->device_index,
        static_cast<std::uint32_t>(handle->mixed_fields),
        handle->opcode_count,handle->uniform_count,handle->glaser_count,
        handle->gap_count,handle->multipole_count,handle->map_count,
        handle->resident_bytes,handle->map_descriptor_bytes,
        handle->map_axis_bytes,handle->map_field_bytes,
        handle->workspace.capacity,1,handle->map_count>0 ? 1ULL : 0ULL,
        handle->invocation_count,handle->workspace_growth_count};
    return static_cast<int>(cudaSuccess);
}

extern "C" int tembeam_cuda_prepared_static_program_v3_f32_info(
    const void* opaque, TembeamCudaPreparedV3Info* info) {
    const PreparedProgramV3F32* handle=
        static_cast<const PreparedProgramV3F32*>(opaque);
    if(handle==nullptr || handle->magic!=PREPARED_V3_MAGIC_F32 || info==nullptr)
        return static_cast<int>(cudaErrorInvalidValue);
    *info={1,1,handle->device_index,1,
        handle->opcode_count,handle->uniform_count,handle->glaser_count,
        handle->gap_count,handle->multipole_count,handle->map_count,
        handle->resident_bytes,handle->map_descriptor_bytes,
        handle->map_axis_bytes,handle->map_field_bytes,
        handle->workspace.capacity,1,handle->map_count>0 ? 1ULL : 0ULL,
        handle->invocation_count,handle->workspace_growth_count};
    return static_cast<int>(cudaSuccess);
}

extern "C" int tembeam_cuda_destroy_prepared_static_program_v2_f64(
    void** handle_io, TembeamCudaV2CallStatus* call_status) {
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    if(handle_io==nullptr){record_primary(call_status,cudaErrorInvalidValue,PHASE_VALIDATE);return static_cast<int>(cudaErrorInvalidValue);}
    if(*handle_io==nullptr)return static_cast<int>(cudaSuccess);
    PreparedProgramF64* handle=static_cast<PreparedProgramF64*>(*handle_io);
    if(handle->magic!=PREPARED_V2_MAGIC_F64){record_primary(call_status,cudaErrorInvalidValue,PHASE_VALIDATE);return static_cast<int>(cudaErrorInvalidValue);}
    cudaError_t error=cudaSetDevice(handle->device_index);
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_SELECT_DEVICE);return status_code(call_status);}
    cleanup_resident_aperture_workspace(handle->resident_apertures, call_status);
    cleanup_resident_event_workspace(handle->resident_events, call_status);
    cleanup_workspace(handle->retired_workspace, call_status);
    cleanup_workspace(handle->workspace, call_status);
    cleanup_descriptors(handle, call_status);
    if (call_status->cleanup_cuda_error !=
        static_cast<std::int32_t>(cudaSuccess)) {
        return status_code(call_status);
    }
    handle->magic = 0;
    delete handle;
    *handle_io = nullptr;
    return static_cast<int>(cudaSuccess);
}

extern "C" int tembeam_cuda_destroy_prepared_static_program_v2_f32(
    void** handle_io, TembeamCudaV2CallStatus* call_status) {
    if (call_status == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    if(handle_io==nullptr){record_primary(call_status,cudaErrorInvalidValue,PHASE_VALIDATE);return static_cast<int>(cudaErrorInvalidValue);}
    if(*handle_io==nullptr)return static_cast<int>(cudaSuccess);
    PreparedProgramF32* handle=static_cast<PreparedProgramF32*>(*handle_io);
    if(handle->magic!=PREPARED_V2_MAGIC_F32){record_primary(call_status,cudaErrorInvalidValue,PHASE_VALIDATE);return static_cast<int>(cudaErrorInvalidValue);}
    cudaError_t error=cudaSetDevice(handle->device_index);
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_SELECT_DEVICE);return status_code(call_status);}
    cleanup_resident_aperture_workspace(handle->resident_apertures, call_status);
    cleanup_resident_event_workspace(handle->resident_events, call_status);
    cleanup_workspace(handle->retired_workspace, call_status);
    cleanup_workspace(handle->workspace, call_status);
    cleanup_descriptors(handle, call_status);
    if (call_status->cleanup_cuda_error !=
        static_cast<std::int32_t>(cudaSuccess)) {
        return status_code(call_status);
    }
    handle->magic = 0;
    delete handle;
    *handle_io = nullptr;
    return static_cast<int>(cudaSuccess);
}

extern "C" int tembeam_cuda_destroy_prepared_static_program_v3_f64(
    void** handle_io, TembeamCudaV2CallStatus* call_status) {
    if(call_status==nullptr)return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    if(handle_io==nullptr){record_primary(call_status,cudaErrorInvalidValue,PHASE_VALIDATE);return static_cast<int>(cudaErrorInvalidValue);}
    if(*handle_io==nullptr)return static_cast<int>(cudaSuccess);
    PreparedProgramV3F64* handle=static_cast<PreparedProgramV3F64*>(*handle_io);
    if(handle->magic!=PREPARED_V3_MAGIC_F64){record_primary(call_status,cudaErrorInvalidValue,PHASE_VALIDATE);return static_cast<int>(cudaErrorInvalidValue);}
    cudaError_t error=cudaSetDevice(handle->device_index);
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_SELECT_DEVICE);return status_code(call_status);}
    cleanup_resident_aperture_workspace(handle->resident_apertures,call_status);
    cleanup_workspace(handle->retired_workspace,call_status);
    cleanup_workspace(handle->workspace,call_status);
    cleanup_descriptors_v3(handle,call_status);
    if(call_status->cleanup_cuda_error!=static_cast<std::int32_t>(cudaSuccess))
        return status_code(call_status);
    handle->magic=0;
    delete handle;
    *handle_io=nullptr;
    return static_cast<int>(cudaSuccess);
}

extern "C" int tembeam_cuda_destroy_prepared_static_program_v3_f32(
    void** handle_io, TembeamCudaV2CallStatus* call_status) {
    if(call_status==nullptr)return static_cast<int>(cudaErrorInvalidValue);
    reset_call_status(call_status);
    if(handle_io==nullptr){record_primary(call_status,cudaErrorInvalidValue,PHASE_VALIDATE);return static_cast<int>(cudaErrorInvalidValue);}
    if(*handle_io==nullptr)return static_cast<int>(cudaSuccess);
    PreparedProgramV3F32* handle=static_cast<PreparedProgramV3F32*>(*handle_io);
    if(handle->magic!=PREPARED_V3_MAGIC_F32){record_primary(call_status,cudaErrorInvalidValue,PHASE_VALIDATE);return static_cast<int>(cudaErrorInvalidValue);}
    cudaError_t error=cudaSetDevice(handle->device_index);
    if(error!=cudaSuccess){record_primary(call_status,error,PHASE_SELECT_DEVICE);return status_code(call_status);}
    cleanup_resident_aperture_workspace(handle->resident_apertures,call_status);
    cleanup_workspace(handle->retired_workspace,call_status);
    cleanup_workspace(handle->workspace,call_status);
    cleanup_descriptors_v3(handle,call_status);
    if(call_status->cleanup_cuda_error!=static_cast<std::int32_t>(cudaSuccess))
        return status_code(call_status);
    handle->magic=0;
    delete handle;
    *handle_io=nullptr;
    return static_cast<int>(cudaSuccess);
}

// The additive emission-anchored time-transport ABI is compiled in this
// translation unit so it can reuse the private static-program device views and
// samplers without duplicating this large source or requiring relocatable
// device code. Existing v2/v3 entry points and layouts above remain unchanged.
#include "time_transport_v1_impl.cuh"

// Separate, one-shot packed time-partition diagnostic. This additive include
// borrows the unchanged time-field sampler/candidate above; it does not alter
// any resident transport or static-field production entry point.
#include "time_partition_v1_impl.cuh"
