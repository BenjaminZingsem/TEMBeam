#pragma once

#include <cstddef>
#include <cstdint>

constexpr std::size_t TEMBEAM_STATIC_FAILURE_STAGING_COUNT = 4096;

// Full-width static-program physics/event failure returned after deterministic
// host reduction. Kind: 0=physics, 1=event-capacity overflow,
// 2=event/geometry numerical failure.
struct TembeamStaticFailureRecordV1 {
    std::uint32_t present;
    std::uint32_t kind;
    std::uint32_t stage;
    std::uint32_t reserved_zero;
    std::uint64_t step_index;
    std::uint64_t particle_index;
    std::uint64_t opcode_index;
};

// Device-private per-particle reduction storage. Each particle has exactly one
// owning pusher thread. `any_failure` is used only in element zero as the
// launch-wide polling flag, avoiding a second diagnostic allocation.
struct TembeamStaticFailureCandidateV1 {
    std::uint32_t present;
    std::uint32_t kind;
    std::uint32_t stage;
    std::uint32_t any_failure;
    std::uint64_t step_index;
    std::uint64_t opcode_index;
};

static_assert(sizeof(TembeamStaticFailureRecordV1) == 40,
              "static failure-record ABI size changed");
static_assert(alignof(TembeamStaticFailureRecordV1) == 8,
              "static failure-record ABI alignment changed");
static_assert(sizeof(TembeamStaticFailureCandidateV1) == 32,
              "static failure-candidate size changed");
static_assert(alignof(TembeamStaticFailureCandidateV1) == 8,
              "static failure-candidate alignment changed");

#ifdef __CUDACC__
#define TEMBEAM_STATIC_HOST_DEVICE __host__ __device__
#else
#define TEMBEAM_STATIC_HOST_DEVICE
#endif

// One candidate per particle preserves chronological failure ordering locally.
// Host reduction then chooses particle-major physics ordering for ordinary
// pushes, or step/kind/particle ordering for event-enabled pushes. Kind order
// preserves physics-before-overflow-before-event priority on exact step ties.
TEMBEAM_STATIC_HOST_DEVICE inline bool tembeam_static_candidate_less(
    std::uint64_t step, std::uint32_t kind, std::uint32_t stage,
    std::uint64_t opcode, const TembeamStaticFailureCandidateV1& current) {
    return current.present == 0U || step < current.step_index ||
        (step == current.step_index &&
         (kind < current.kind ||
          (kind == current.kind &&
           (stage < current.stage ||
            (stage == current.stage && opcode < current.opcode_index)))));
}

inline bool tembeam_static_record_less(
    const TembeamStaticFailureCandidateV1& candidate,
    std::uint64_t particle, const TembeamStaticFailureRecordV1& current,
    bool chronological) {
    if (current.present == 0U) return true;
    if (!chronological && particle != current.particle_index)
        return particle < current.particle_index;
    return candidate.step_index < current.step_index ||
        (candidate.step_index == current.step_index &&
         (candidate.kind < current.kind ||
          (candidate.kind == current.kind &&
           (particle < current.particle_index ||
            (particle == current.particle_index &&
             (candidate.stage < current.stage ||
              (candidate.stage == current.stage &&
               candidate.opcode_index < current.opcode_index)))))));
}

inline std::size_t tembeam_static_grid_blocks(
    std::size_t particle_count, unsigned int threads_per_block,
    unsigned int maximum_grid_x) {
    if (particle_count == 0 || threads_per_block == 0 || maximum_grid_x == 0)
        return 0;
    const std::size_t desired = 1 + (particle_count - 1) / threads_per_block;
    return desired < maximum_grid_x ? desired : maximum_grid_x;
}

#undef TEMBEAM_STATIC_HOST_DEVICE
