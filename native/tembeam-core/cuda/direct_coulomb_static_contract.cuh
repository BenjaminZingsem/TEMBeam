#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include "coulomb_failure_record.cuh"
#include "static_failure_record.cuh"

// Additive full-width coupling telemetry. The legacy V1 layout below and its
// raw entry point remain binary-compatible.
struct TembeamCudaDirectCoulombStaticInfoV2 {
    std::uint64_t contract_version;
    TembeamCudaU128V1 force_evaluation_count;
    TembeamCudaU128V1 kernel_launch_count;
    std::uint64_t per_step_host_transfer_count;
    std::uint64_t resident_force_bytes;
    std::uint64_t resident_diagnostic_bytes;
    std::uint64_t terminal_diagnostic_download_count;
    TembeamCoulombFailureRecordV1 direct_failure;
    TembeamStaticFailureRecordV1 external_failure;
    double minimum_pair_separation_m;
};

static_assert(sizeof(TembeamCudaDirectCoulombStaticInfoV2) == 152,
              "full-width coupled telemetry size changed");
static_assert(alignof(TembeamCudaDirectCoulombStaticInfoV2) == 8,
              "full-width coupled telemetry alignment changed");

extern "C" cudaError_t tembeam_cuda_launch_direct_coulomb_force_v3_f64(
    unsigned int blocks, const double* x, const double* y, const double* z,
    double* force_x, double* force_y, double* force_z,
    std::size_t particle_count, double coulomb_charge_squared,
    double epsilon_m, std::uint64_t step_index, unsigned int failure_stage,
    TembeamCoulombFailureCandidateV1* candidates, unsigned int* any_failure,
    unsigned long long* minimum_pair_separation_key);

extern "C" cudaError_t tembeam_cuda_launch_direct_coulomb_final_kick_v3_f64(
    unsigned int blocks, double* px, double* py, double* pz,
    const double* force_x, const double* force_y, const double* force_z,
    std::size_t particle_count, double dt_s, std::uint64_t step_index,
    TembeamCoulombFailureCandidateV1* candidates, unsigned int* any_failure);

extern "C" cudaError_t tembeam_cuda_download_direct_coulomb_failure_v1(
    const TembeamCoulombFailureCandidateV1* candidates,
    const unsigned int* any_failure, std::size_t particle_count,
    TembeamCoulombFailureRecordV1* result, std::uint64_t* download_count);

struct TembeamDirectCoulombStaticFailureRecordV1 {
    std::uint64_t step;
    std::uint64_t detail;
    std::uint32_t stage;
    std::uint32_t reserved_zero;
};

static_assert(sizeof(TembeamDirectCoulombStaticFailureRecordV1) == 24,
              "coupled failure-record ABI size changed");
static_assert(alignof(TembeamDirectCoulombStaticFailureRecordV1) == 8,
              "coupled failure-record ABI alignment changed");

extern "C" cudaError_t tembeam_cuda_launch_direct_coulomb_force_v2_f64(
    const double* x, const double* y, const double* z,
    double* force_x, double* force_y, double* force_z,
    std::size_t particle_count, double coulomb_charge_squared,
    double epsilon_m, std::uint64_t step_index, unsigned int failure_stage,
    unsigned long long* direct_failure,
    const unsigned long long* external_failure,
    unsigned long long* coupled_failure_step,
    unsigned long long* minimum_pair_separation_key);

extern "C" cudaError_t tembeam_cuda_launch_direct_coulomb_final_kick_f64(
    double* px, double* py, double* pz,
    const double* force_x, const double* force_y, const double* force_z,
    std::size_t particle_count, double dt_s, std::uint64_t step_index,
    unsigned long long* direct_failure,
    const unsigned long long* external_failure);
