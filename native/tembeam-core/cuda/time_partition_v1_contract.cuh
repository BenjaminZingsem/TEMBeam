#pragma once

#include "time_transport_v1_contract.cuh"

#include <cstddef>
#include <cstdint>

// Private, additive, one-shot CPU-authored-schedule CUDA diagnostic. The field
// owners in `fields` are borrowed prepared FP64 static-v3/phasor-v1 owners and
// must remain alive for this call. No resident transport owner is created.
constexpr std::uint64_t TEMBEAM_CUDA_TIME_PARTITION_ABI_V1 = 1;

struct TembeamCudaTimePartitionDescriptorV1 {
    std::uint64_t abi_version;
    std::int32_t device_index;
    std::uint32_t integrator; // 0 Boris, 1 Higuera-Cary.
    const TembeamCudaTimeFieldBindingV1* fields;
    std::size_t field_count;
    std::uint64_t particle_count;
    std::uint64_t boundary_count;
    double charge_c;
    double mass_kg;
    std::uint32_t reserved_grid_zero;
    std::uint32_t reserved_zero;
};

// Returned only on complete success. Counts describe the submitted one-shot
// batch, not accepted particle steps or resident-session telemetry.
struct TembeamCudaTimePartitionResultV1 {
    std::uint64_t abi_version;
    std::uint64_t particle_count;
    std::uint64_t boundary_count;
    std::uint64_t stage_count;
    std::uint64_t grid_blocks;
    std::uint64_t threads_per_block;
};

// When present=1, CUDA status may still be cudaSuccess: this is a diagnostic
// input/numerical failure, not a CUDA API failure. Category: 1 InvalidInput,
// 2 NumericalFailure. Kind: 1 clock, 2 transform/static, 3 phasor,
// 4 pusher/work, 5 accounting. Stage: 0 start, 1 clock, 2 predicted midpoint,
// 3 unconstrained endpoint, 5 work/composition. Missing indices are UINT64_MAX.
// The deterministic first failure is minimum particle_index, then minimum
// local_interval_index. In a row, the natural stage check order wins.
struct TembeamCudaTimePartitionFailureV1 {
    std::uint32_t present;
    std::uint32_t category;
    std::uint32_t kind;
    std::uint32_t stage;
    std::uint32_t phasor_failure_kind;
    std::uint32_t reserved_zero;
    std::uint64_t particle_index;
    std::uint64_t local_interval_index;
    std::uint64_t packed_boundary_index;
    std::uint64_t field_term_index;
    std::uint64_t static_opcode_index;
};

static_assert(sizeof(TembeamCudaTimePartitionDescriptorV1) == 72,
              "time partition descriptor ABI changed");
static_assert(alignof(TembeamCudaTimePartitionDescriptorV1) == 8,
              "time partition descriptor alignment changed");
static_assert(sizeof(TembeamCudaTimePartitionResultV1) == 48,
              "time partition result ABI changed");
static_assert(alignof(TembeamCudaTimePartitionResultV1) == 8,
              "time partition result alignment changed");
static_assert(sizeof(TembeamCudaTimePartitionFailureV1) == 64,
              "time partition failure ABI changed");
static_assert(alignof(TembeamCudaTimePartitionFailureV1) == 8,
              "time partition failure alignment changed");

// Inputs: AoS FP64 positions/momenta [N,3], represented absolute FP64 boundary
// times [B], u64 boundary and stage offsets [N+1]. Each row spans >=2 clock
// values; stage_offsets[i] must equal boundary_offsets[i]-i. Outputs are AoS
// FP64 stages [B-N,26] and endpoints [N,7], with capacities in rows. The
// function stages both outputs internally and writes neither caller output
// unless every numerical check, transfer and device release succeeds.
extern "C" int tembeam_cuda_time_partition_evaluate_v1(
    const TembeamCudaTimePartitionDescriptorV1* descriptor,
    const double* host_positions_aos_n3,
    const double* host_momenta_aos_n3,
    const double* host_boundary_times_s,
    const std::uint64_t* host_boundary_offsets_n1,
    const std::uint64_t* host_stage_offsets_n1,
    double* host_stages_aos_s26,
    std::size_t stage_capacity_rows,
    double* host_endpoints_aos_n7,
    std::size_t endpoint_capacity_rows,
    TembeamCudaTimePartitionResultV1* result,
    TembeamCudaTimePartitionFailureV1* failure,
    TembeamCudaTimeCallStatusV1* call_status);
