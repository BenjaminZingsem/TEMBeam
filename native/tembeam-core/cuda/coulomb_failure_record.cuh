#pragma once

#include <cstddef>
#include <cstdint>

struct TembeamCudaU128V1 {
    std::uint64_t low;
    std::uint64_t high;
};

struct TembeamCoulombFailureRecordV1 {
    std::uint32_t present;
    std::uint32_t stage;
    std::uint64_t step_index;
    std::uint64_t first_index;
    std::uint64_t second_index;
};

// Device-private reduction storage. The target/first index is the array index.
struct TembeamCoulombFailureCandidateV1 {
    std::uint32_t present;
    std::uint32_t stage;
    std::uint64_t step_index;
    std::uint64_t second_index;
};

static_assert(sizeof(TembeamCudaU128V1) == 16,
              "CUDA u128 ABI size changed");
static_assert(alignof(TembeamCudaU128V1) == 8,
              "CUDA u128 ABI alignment changed");
static_assert(offsetof(TembeamCudaU128V1, low) == 0,
              "CUDA u128 low-limb offset changed");
static_assert(offsetof(TembeamCudaU128V1, high) == 8,
              "CUDA u128 high-limb offset changed");

static_assert(sizeof(TembeamCoulombFailureRecordV1) == 32,
              "Coulomb failure-record ABI size changed");
static_assert(alignof(TembeamCoulombFailureRecordV1) == 8,
              "Coulomb failure-record ABI alignment changed");
static_assert(offsetof(TembeamCoulombFailureRecordV1, present) == 0,
              "Coulomb failure present offset changed");
static_assert(offsetof(TembeamCoulombFailureRecordV1, stage) == 4,
              "Coulomb failure stage offset changed");
static_assert(offsetof(TembeamCoulombFailureRecordV1, step_index) == 8,
              "Coulomb failure step offset changed");
static_assert(offsetof(TembeamCoulombFailureRecordV1, first_index) == 16,
              "Coulomb failure first-index offset changed");
static_assert(offsetof(TembeamCoulombFailureRecordV1, second_index) == 24,
              "Coulomb failure second-index offset changed");

static_assert(sizeof(TembeamCoulombFailureCandidateV1) == 24,
              "Coulomb failure-candidate size changed");
static_assert(alignof(TembeamCoulombFailureCandidateV1) == 8,
              "Coulomb failure-candidate alignment changed");

inline TembeamCudaU128V1 tembeam_u128_add_u64(
    TembeamCudaU128V1 value, std::uint64_t increment) {
    const std::uint64_t previous = value.low;
    value.low += increment;
    value.high += value.low < previous ? 1U : 0U;
    return value;
}

inline TembeamCudaU128V1 tembeam_force_evaluation_count(
    std::uint64_t step_count) {
    return tembeam_u128_add_u64({step_count, 0}, 1);
}

inline TembeamCudaU128V1 tembeam_kernel_launch_count(
    std::uint64_t step_count) {
    TembeamCudaU128V1 result{step_count, 0};
    result = tembeam_u128_add_u64(result, step_count);
    result = tembeam_u128_add_u64(result, step_count);
    return tembeam_u128_add_u64(result, 1);
}
