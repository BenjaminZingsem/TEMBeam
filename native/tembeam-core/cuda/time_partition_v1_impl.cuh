#pragma once

#include "time_partition_v1_contract.cuh"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

// Included after time_transport_v1_impl.cuh in the same translation unit. This
// diagnostic reuses its immutable field views, actual sampler and candidate;
// no production candidate, resident state, event or work body is changed.
namespace tembeam_time_partition_v1_detail {

using namespace tembeam_time_transport_v1_detail;

// The containing legacy translation unit has other unscoped PHASE_* names.
// Bind the existing time-transport status phases locally and unambiguously.
constexpr auto PHASE_VALIDATE =
    tembeam_time_transport_v1_detail::PHASE_VALIDATE;
constexpr auto PHASE_SELECT_DEVICE =
    tembeam_time_transport_v1_detail::PHASE_SELECT_DEVICE;
constexpr auto PHASE_ALLOCATE =
    tembeam_time_transport_v1_detail::PHASE_ALLOCATE;
constexpr auto PHASE_UPLOAD =
    tembeam_time_transport_v1_detail::PHASE_UPLOAD;
constexpr auto PHASE_LAUNCH =
    tembeam_time_transport_v1_detail::PHASE_LAUNCH;
constexpr auto PHASE_DIAGNOSTIC =
    tembeam_time_transport_v1_detail::PHASE_DIAGNOSTIC;
constexpr auto PHASE_DOWNLOAD =
    tembeam_time_transport_v1_detail::PHASE_DOWNLOAD;
constexpr auto PHASE_CLEANUP =
    tembeam_time_transport_v1_detail::PHASE_CLEANUP;

constexpr std::uint64_t MISSING = UINT64_MAX;
constexpr unsigned int PARTITION_THREADS = 256;
constexpr std::uint32_t INPUT_FAILURE = 1;
constexpr std::uint32_t NUMERICAL_FAILURE = 2;
constexpr std::uint32_t CLOCK_FAILURE = 1;
constexpr std::uint32_t STATIC_FAILURE = 2;
constexpr std::uint32_t PHASOR_FAILURE = 3;
constexpr std::uint32_t CANDIDATE_FAILURE = 4;
constexpr std::uint32_t ACCOUNTING_FAILURE = 5;

struct DeviceBuffers {
    DeviceField* fields = nullptr;
    double* positions = nullptr;
    double* momenta = nullptr;
    double* boundaries = nullptr;
    std::uint64_t* offsets = nullptr;
    std::uint64_t* stage_offsets = nullptr;
    double* stages = nullptr;
    double* endpoints = nullptr;
    TembeamCudaTimePartitionFailureV1* failures = nullptr;
    unsigned int* any_failure = nullptr;
};

inline void release_one_partition(void* pointer,
                                  TembeamCudaTimeCallStatusV1* status) {
    if (!pointer) return;
    cleanup_error(status, cudaFree(pointer));
}

inline void clear_partition_failure(TembeamCudaTimePartitionFailureV1* failure) {
    if (failure) std::memset(failure, 0, sizeof(*failure));
}

inline void host_failure(TembeamCudaTimePartitionFailureV1* failure,
                         std::uint32_t category, std::uint32_t kind,
                         std::uint32_t stage, std::uint64_t row,
                         std::uint64_t interval, std::uint64_t packed) {
    *failure = {1U, category, kind, stage, 0U, 0U, row, interval,
                packed, MISSING, MISSING};
}

__device__ __forceinline__ void device_failure(
    TembeamCudaTimePartitionFailureV1* failures, unsigned int* any,
    std::uint64_t row, std::uint64_t interval, std::uint64_t packed,
    std::uint32_t category, std::uint32_t kind, std::uint32_t stage,
    std::uint64_t field = MISSING, std::uint64_t opcode = MISSING,
    std::uint32_t phasor_kind = 0) {
    TembeamCudaTimePartitionFailureV1& failure = failures[row];
    if (failure.present == 0U) {
        failure = {1U, category, kind, stage, phasor_kind, 0U, row,
                   interval, packed, field, opcode};
        atomicExch(any, 1U);
    }
}

__device__ __forceinline__ bool all_static_valid(
    const DeviceField* fields, std::size_t field_count,
    const double position[3], std::uint64_t row,
    std::uint64_t interval, std::uint64_t packed, std::uint32_t stage,
    TembeamCudaTimePartitionFailureV1* failures, unsigned int* any) {
    for (std::size_t field = 0; field < field_count; ++field) {
        if (fields[field].kind != TEMBEAM_CUDA_TIME_FIELD_STATIC_V3_F64)
            continue;
        double local[3];
        if (!transform_position(fields[field], position, local)) {
            device_failure(failures, any, row, interval, packed,
                           NUMERICAL_FAILURE, STATIC_FAILURE, stage, field);
            return false;
        }
        std::uint64_t opcode = MISSING;
        if (!static_valid(fields[field].static_program,
                          local[0], local[1], local[2], &opcode)) {
            device_failure(failures, any, row, interval, packed,
                           INPUT_FAILURE, STATIC_FAILURE, stage, field, opcode);
            return false;
        }
    }
    return true;
}

// Mirror only the candidate's pre-sample arithmetic to identify its actual
// predicted midpoint. The unchanged candidate still performs the field sample
// and pusher; this prepass prevents any phasor sample preceding static-domain
// checks in another field term.
__device__ __forceinline__ bool candidate_midpoint(
    const double x[3], const double p[3], double mass, double h,
    double midpoint[3]) {
    const double old_gamma = gamma_f64(p[0], p[1], p[2], mass);
    const double old_relativistic_mass = old_gamma * mass;
    const double old_inv_mass = 1.0 / old_relativistic_mass;
    const double old_v[3] = {p[0] * old_inv_mass, p[1] * old_inv_mass,
                             p[2] * old_inv_mass};
    bool finite = isfinite(old_gamma) && isfinite(old_relativistic_mass) &&
                  isfinite(old_inv_mass);
    for (int c = 0; c < 3; ++c) {
        finite = finite && isfinite(old_v[c]);
        midpoint[c] = x[c] + 0.5 * h * old_v[c];
        finite = finite && isfinite(midpoint[c]);
    }
    return finite;
}

__global__ void partition_kernel(
    const DeviceField* fields, std::size_t field_count,
    const double* positions, const double* momenta,
    const double* boundaries, const std::uint64_t* offsets,
    const std::uint64_t* stage_offsets, std::uint64_t particle_count,
    double charge, double mass, int integrator,
    double* stages, double* endpoints,
    TembeamCudaTimePartitionFailureV1* failures, unsigned int* any) {
    const std::uint64_t stride =
        static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
    for (std::uint64_t row =
             static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < particle_count;) {
        double x[3], p[3];
        bool finite = true;
        for (int c = 0; c < 3; ++c) {
            x[c] = positions[row * 3U + c];
            p[c] = momenta[row * 3U + c];
            finite = finite && isfinite(x[c]) && isfinite(p[c]);
        }
        const std::uint64_t first = offsets[row];
        const std::uint64_t last = offsets[row + 1U];
        const std::uint64_t intervals = last - first - 1U;
        if (!finite) {
            device_failure(failures, any, row, 0, first, INPUT_FAILURE,
                           CANDIDATE_FAILURE, 0);
        } else {
            double total_work = 0.0;
            for (std::uint64_t local = 0; local < intervals; ++local) {
                const std::uint64_t packed = first + local;
                const double start = boundaries[packed];
                const double end = boundaries[packed + 1U];
                const double h = __dsub_rn(end, start);
                const double midpoint_time =
                    __dadd_rn(start, __dmul_rn(0.5, h));
                if (!(isfinite(start) && isfinite(end) && start < end &&
                      isfinite(h) && h > 0.0 && isfinite(midpoint_time) &&
                      midpoint_time > start && midpoint_time < end)) {
                    device_failure(failures, any, row, local, packed,
                                   NUMERICAL_FAILURE, CLOCK_FAILURE, 1);
                    break;
                }
                if (!all_static_valid(fields, field_count, x, row, local, packed,
                                      0, failures, any))
                    break;
                double predicted[3];
                if (!candidate_midpoint(x, p, mass, h, predicted)) {
                    device_failure(failures, any, row, local, packed,
                                   NUMERICAL_FAILURE, CANDIDATE_FAILURE, 2);
                    break;
                }
                if (!all_static_valid(fields, field_count, predicted, row, local,
                                      packed, 2, failures, any))
                    break;
                TimeCandidateV1 candidate{};
                TimeCandidateFailureV1 candidate_failure{};
                if (!advance_time_candidate(fields, field_count, x, p, charge,
                                            mass, h, midpoint_time, integrator,
                                            &candidate, &candidate_failure)) {
                    const bool failed_static =
                        candidate_failure.field_term < field_count &&
                        fields[candidate_failure.field_term].kind ==
                            TEMBEAM_CUDA_TIME_FIELD_STATIC_V3_F64;
                    const std::uint32_t kind =
                        candidate_failure.kind == 3U ? PHASOR_FAILURE :
                        candidate_failure.kind == 2U && failed_static ?
                            STATIC_FAILURE :
                        CANDIDATE_FAILURE;
                    device_failure(failures, any, row, local, packed,
                                   NUMERICAL_FAILURE, kind,
                                   candidate_failure.stage,
                                   candidate_failure.field_term,
                                   candidate_failure.static_opcode,
                                   kind == PHASOR_FAILURE ?
                                       candidate_failure.phasor_kind : 0U);
                    break;
                }
                // The diagnostic differs from event-first resident transport:
                // check candidate work before the unconstrained endpoint.
                const double step_work = charge *
                    (candidate.electric[0] * candidate.displacement[0] +
                     candidate.electric[1] * candidate.displacement[1] +
                     candidate.electric[2] * candidate.displacement[2]);
                if (!isfinite(step_work)) {
                    device_failure(failures, any, row, local, packed,
                                   NUMERICAL_FAILURE, CANDIDATE_FAILURE, 5);
                    break;
                }
                if (!all_static_valid(fields, field_count, candidate.position,
                                      row, local, packed, 3, failures, any))
                    break;
                const double next_work = local == 0 ? step_work :
                    total_work + step_work;
                if (!isfinite(next_work)) {
                    device_failure(failures, any, row, local, packed,
                                   NUMERICAL_FAILURE, ACCOUNTING_FAILURE, 5);
                    break;
                }
                double* out = stages + (stage_offsets[row] + local) * 26U;
                out[0] = start; out[1] = end; out[2] = midpoint_time;
                out[3] = h;
                for (int c = 0; c < 3; ++c) {
                    out[4 + c] = x[c]; out[7 + c] = p[c];
                    out[10 + c] = candidate.predicted_midpoint[c];
                    out[13 + c] = candidate.electric[c];
                    out[16 + c] = candidate.magnetic[c];
                    out[19 + c] = candidate.position[c];
                    out[22 + c] = candidate.momentum[c];
                    x[c] = candidate.position[c];
                    p[c] = candidate.momentum[c];
                }
                out[25] = step_work;
                total_work = next_work;
            }
            if (failures[row].present == 0U) {
                double* end = endpoints + row * 7U;
                for (int c = 0; c < 3; ++c) {
                    end[c] = x[c]; end[3 + c] = p[c];
                }
                end[6] = total_work;
            }
        }
        if (particle_count - row <= stride) break;
        row += stride;
    }
}

inline bool checked_bytes(std::size_t count, std::size_t width,
                          std::size_t* bytes) {
    if (!mul_size(count, width, bytes)) return false;
    return *bytes <= static_cast<std::size_t>(
        std::numeric_limits<std::ptrdiff_t>::max());
}

inline void release_buffers(DeviceBuffers& b,
                            TembeamCudaTimeCallStatusV1* status) {
    release_one_partition(b.fields, status);
    release_one_partition(b.positions, status);
    release_one_partition(b.momenta, status);
    release_one_partition(b.boundaries, status);
    release_one_partition(b.offsets, status);
    release_one_partition(b.stage_offsets, status);
    release_one_partition(b.stages, status);
    release_one_partition(b.endpoints, status);
    release_one_partition(b.failures, status);
    release_one_partition(b.any_failure, status);
    if (status->primary_cuda_error == 0 && status->cleanup_cuda_error != 0)
        status->phase = PHASE_CLEANUP;
}

inline int evaluate(
    const TembeamCudaTimePartitionDescriptorV1* descriptor,
    const double* host_positions, const double* host_momenta,
    const double* host_boundaries, const std::uint64_t* host_offsets,
    const std::uint64_t* host_stage_offsets, double* host_stages,
    std::size_t stage_capacity, double* host_endpoints,
    std::size_t endpoint_capacity, TembeamCudaTimePartitionResultV1* result,
    TembeamCudaTimePartitionFailureV1* failure,
    TembeamCudaTimeCallStatusV1* status) {
    if (!status) return static_cast<int>(cudaErrorInvalidValue);
    clear_status(status);
    if (result) std::memset(result, 0, sizeof(*result));
    clear_partition_failure(failure);
    if (!descriptor || !result || !failure || !host_positions ||
        !host_momenta || !host_boundaries || !host_offsets ||
        !host_stage_offsets || !host_stages || !host_endpoints ||
        descriptor->abi_version != TEMBEAM_CUDA_TIME_PARTITION_ABI_V1 ||
        descriptor->reserved_zero || descriptor->reserved_grid_zero ||
        descriptor->integrator > 1U || !descriptor->fields ||
        descriptor->field_count == 0 || descriptor->particle_count == 0 ||
        !std::isfinite(descriptor->charge_c) || descriptor->charge_c == 0.0 ||
        !std::isfinite(descriptor->mass_kg) || descriptor->mass_kg <= 0.0 ||
        !std::isfinite(descriptor->mass_kg * SPEED_OF_LIGHT_M_PER_S) ||
        descriptor->mass_kg * SPEED_OF_LIGHT_M_PER_S == 0.0 ||
        descriptor->particle_count > SIZE_MAX ||
        descriptor->boundary_count > SIZE_MAX) {
        primary(status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return status_code(status);
    }
    const std::size_t n = static_cast<std::size_t>(descriptor->particle_count);
    const std::size_t boundary_count =
        static_cast<std::size_t>(descriptor->boundary_count);
    if (n == SIZE_MAX || boundary_count < n + 1U ||
        stage_capacity < boundary_count - n || endpoint_capacity < n) {
        primary(status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return status_code(status);
    }
    const std::size_t stage_count = boundary_count - n;
    const std::size_t offset_count = n + 1U;
    std::size_t state_items, stage_items, endpoint_items;
    std::size_t state_bytes, boundary_bytes, offset_bytes, stage_bytes;
    std::size_t endpoint_bytes, field_bytes, failure_bytes;
    if (!mul_size(n, 3U, &state_items) ||
        !mul_size(stage_count, 26U, &stage_items) ||
        !mul_size(n, 7U, &endpoint_items) ||
        !checked_bytes(state_items, sizeof(double), &state_bytes) ||
        !checked_bytes(boundary_count, sizeof(double), &boundary_bytes) ||
        !checked_bytes(offset_count, sizeof(std::uint64_t), &offset_bytes) ||
        !checked_bytes(stage_items, sizeof(double), &stage_bytes) ||
        !checked_bytes(endpoint_items, sizeof(double), &endpoint_bytes) ||
        !checked_bytes(descriptor->field_count, sizeof(DeviceField), &field_bytes) ||
        !checked_bytes(n, sizeof(TembeamCudaTimePartitionFailureV1),
                       &failure_bytes)) {
        primary(status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return status_code(status);
    }
    std::vector<double> positions, momenta, boundaries, staged_stages;
    std::vector<double> staged_endpoints;
    std::vector<std::uint64_t> offsets, stage_offsets;
    std::vector<DeviceField> host_fields;
    std::vector<TembeamCudaTimePartitionFailureV1> host_failures;
    try {
        positions.assign(host_positions, host_positions + state_items);
        momenta.assign(host_momenta, host_momenta + state_items);
        boundaries.assign(host_boundaries, host_boundaries + boundary_count);
        offsets.assign(host_offsets, host_offsets + offset_count);
        stage_offsets.assign(host_stage_offsets,
                             host_stage_offsets + offset_count);
    } catch (...) {
        primary(status, cudaErrorMemoryAllocation, PHASE_ALLOCATE);
        return status_code(status);
    }
    if (offsets[0] != 0U || offsets[n] != boundary_count ||
        stage_offsets[0] != 0U || stage_offsets[n] != stage_count) {
        primary(status, cudaErrorInvalidValue, PHASE_VALIDATE);
        return status_code(status);
    }
    // Admit the entire CSR shape before considering any individual clock, as
    // the packed CPU validator does. Neither pass samples a field.
    for (std::size_t row = 0; row < n; ++row) {
        const std::uint64_t first = offsets[row];
        const std::uint64_t last = offsets[row + 1U];
        if (first > boundary_count || last > boundary_count || last < first ||
            last - first < 2U || first < row || last < row + 1U ||
            stage_offsets[row] != first - row ||
            stage_offsets[row + 1U] != last - row - 1U) {
            host_failure(failure, INPUT_FAILURE, CLOCK_FAILURE, 1, row, 0,
                         first <= boundary_count ? first : MISSING);
            return static_cast<int>(cudaSuccess);
        }
    }
    // Whole-batch row-major clock preflight precedes output allocation, every
    // field evaluation and CUDA launch. Host x64 arithmetic uses represented
    // FP64 values; device stage columns use explicit RN clock intrinsics.
    for (std::size_t row = 0; row < n; ++row) {
        const std::uint64_t first = offsets[row];
        const std::uint64_t last = offsets[row + 1U];
        for (std::uint64_t local = 0; local < last - first - 1U; ++local) {
            const std::uint64_t packed = first + local;
            const double a = boundaries[packed], b = boundaries[packed + 1U];
            if (!std::isfinite(a) || !std::isfinite(b) || !(a < b)) {
                host_failure(failure, INPUT_FAILURE, CLOCK_FAILURE, 1,
                             row, local, packed);
                return static_cast<int>(cudaSuccess);
            }
            const double h = b - a;
            const double half = 0.5 * h;
            const double midpoint = a + half;
            if (!std::isfinite(h) || !(h > 0.0) ||
                !std::isfinite(midpoint) ||
                !(midpoint > a && midpoint < b)) {
                host_failure(failure, NUMERICAL_FAILURE, CLOCK_FAILURE, 1,
                             row, local, packed);
                return static_cast<int>(cudaSuccess);
            }
        }
    }
    try {
        staged_stages.resize(stage_items);
        staged_endpoints.resize(endpoint_items);
        host_fields.resize(descriptor->field_count);
        host_failures.resize(n);
    } catch (...) {
        primary(status, cudaErrorMemoryAllocation, PHASE_ALLOCATE);
        return status_code(status);
    }

    cudaError_t error = cudaSetDevice(descriptor->device_index);
    if (error != cudaSuccess) {
        primary(status, error, PHASE_SELECT_DEVICE);
        return status_code(status);
    }
    for (std::size_t field = 0; field < descriptor->field_count; ++field) {
        const TembeamCudaTimeFieldBindingV1& in = descriptor->fields[field];
        DeviceField& out = host_fields[field];
        if (in.reserved_zero || !in.owner ||
            in.kind > TEMBEAM_CUDA_TIME_FIELD_ELECTRIC_PHASOR) {
            primary(status, cudaErrorInvalidValue, PHASE_VALIDATE);
            return status_code(status);
        }
        out.kind = in.kind;
        out.reserved_zero = 0;
        std::memcpy(out.rotation, in.rotation_local_to_global,
                    sizeof(out.rotation));
        std::memcpy(out.translation, in.translation_global_m,
                    sizeof(out.translation));
        if (in.kind == TEMBEAM_CUDA_TIME_FIELD_STATIC_V3_F64) {
            if (!tt_finite_rotation(out.rotation, out.translation)) {
                primary(status, cudaErrorInvalidValue, PHASE_VALIDATE);
                return status_code(status);
            }
            const auto* owner =
                static_cast<const PreparedProgramV3F64*>(in.owner);
            if (owner->magic != PREPARED_V3_MAGIC_F64 ||
                owner->device_index != descriptor->device_index ||
                owner->mixed_fields != 0 || owner->resident_state_loaded) {
                primary(status, cudaErrorInvalidValue, PHASE_VALIDATE);
                return status_code(status);
            }
            out.static_program = {
                owner->opcodes, owner->opcode_count, owner->uniforms,
                owner->uniform_count, owner->glasers, owner->glaser_count,
                owner->gaps, owner->gap_count, owner->multipoles,
                owner->multipole_count, owner->maps, owner->map_count,
                owner->map_axes, owner->map_axis_scalar_count,
                owner->map_fields, owner->map_field_scalar_count};
        } else {
            error = static_cast<cudaError_t>(
                tembeam_cuda_electric_phasor_map_device_view_v1(
                    in.owner, &out.phasor));
            if (error != cudaSuccess) {
                primary(status, error, PHASE_VALIDATE);
                return status_code(status);
            }
            if (out.phasor.abi_version !=
                    TEMBEAM_ELECTRIC_PHASOR_MAP_ABI_VERSION_V1 ||
                out.phasor.device_index != descriptor->device_index ||
                out.phasor.field_scalar_bytes !=
                    TEMBEAM_ELECTRIC_PHASOR_FIELD_F64) {
                primary(status, cudaErrorInvalidValue, PHASE_VALIDATE);
                return status_code(status);
            }
        }
    }
    cudaDeviceProp props{};
    error = cudaGetDeviceProperties(&props, descriptor->device_index);
    if (error != cudaSuccess || props.maxGridSize[0] <= 0) {
        primary(status, error == cudaSuccess ? cudaErrorInvalidConfiguration : error,
                PHASE_LAUNCH);
        return status_code(status);
    }
    const std::uint64_t needed_blocks =
        descriptor->particle_count / PARTITION_THREADS +
        (descriptor->particle_count % PARTITION_THREADS != 0U);
    const std::uint64_t block_count =
        std::min(needed_blocks, static_cast<std::uint64_t>(props.maxGridSize[0]));
    if (block_count == 0U || block_count > UINT_MAX) {
        primary(status, cudaErrorInvalidConfiguration, PHASE_LAUNCH);
        return status_code(status);
    }

    DeviceBuffers device{};
    do {
#define TP_ALLOC(member, bytes) do { \
    error = cudaMalloc(reinterpret_cast<void**>(&device.member), bytes); \
    if (error != cudaSuccess) { primary(status, error, PHASE_ALLOCATE); break; } \
} while (0)
        TP_ALLOC(fields, field_bytes);
        if (status_code(status) != 0) break;
        TP_ALLOC(positions, state_bytes);
        if (status_code(status) != 0) break;
        TP_ALLOC(momenta, state_bytes);
        if (status_code(status) != 0) break;
        TP_ALLOC(boundaries, boundary_bytes);
        if (status_code(status) != 0) break;
        TP_ALLOC(offsets, offset_bytes);
        if (status_code(status) != 0) break;
        TP_ALLOC(stage_offsets, offset_bytes);
        if (status_code(status) != 0) break;
        TP_ALLOC(stages, stage_bytes);
        if (status_code(status) != 0) break;
        TP_ALLOC(endpoints, endpoint_bytes);
        if (status_code(status) != 0) break;
        TP_ALLOC(failures, failure_bytes);
        if (status_code(status) != 0) break;
        TP_ALLOC(any_failure, sizeof(unsigned int));
        if (status_code(status) != 0) break;
#undef TP_ALLOC
        // Stable H2D order matches allocation order for the six inputs.
#define TP_UPLOAD(member, source, bytes) do { \
    error = cudaMemcpy(device.member, source, bytes, cudaMemcpyHostToDevice); \
    if (error != cudaSuccess) { primary(status, error, PHASE_UPLOAD); break; } \
} while (0)
        TP_UPLOAD(fields, host_fields.data(), field_bytes);
        if (status_code(status) != 0) break;
        TP_UPLOAD(positions, positions.data(), state_bytes);
        if (status_code(status) != 0) break;
        TP_UPLOAD(momenta, momenta.data(), state_bytes);
        if (status_code(status) != 0) break;
        TP_UPLOAD(boundaries, boundaries.data(), boundary_bytes);
        if (status_code(status) != 0) break;
        TP_UPLOAD(offsets, offsets.data(), offset_bytes);
        if (status_code(status) != 0) break;
        TP_UPLOAD(stage_offsets, stage_offsets.data(), offset_bytes);
        if (status_code(status) != 0) break;
#undef TP_UPLOAD
        error = cudaMemset(device.failures, 0, failure_bytes);
        if (error == cudaSuccess)
            error = cudaMemset(device.any_failure, 0,
                                   sizeof(unsigned int));
        if (error != cudaSuccess) {
            primary(status, error, PHASE_UPLOAD);
            break;
        }
        partition_kernel<<<static_cast<unsigned int>(block_count),
                           PARTITION_THREADS>>>(
            device.fields, descriptor->field_count, device.positions,
            device.momenta, device.boundaries, device.offsets,
            device.stage_offsets, descriptor->particle_count,
            descriptor->charge_c, descriptor->mass_kg,
            static_cast<int>(descriptor->integrator), device.stages,
            device.endpoints, device.failures, device.any_failure);
        error = cudaGetLastError();
        if (error != cudaSuccess) {
            primary(status, error, PHASE_LAUNCH);
            break;
        }
        // Stable D2H order: any flag, all per-row failures, then the two
        // numerical output arrays only if every row succeeded.
        unsigned int any = 0;
        error = cudaMemcpy(&any, device.any_failure, sizeof(any),
                               cudaMemcpyDeviceToHost);
        if (error == cudaSuccess)
            error = cudaMemcpy(host_failures.data(), device.failures,
                                   failure_bytes, cudaMemcpyDeviceToHost);
        if (error != cudaSuccess) {
            primary(status, error, PHASE_DIAGNOSTIC);
            break;
        }
        for (std::size_t row = 0; row < n; ++row) {
            if (host_failures[row].present == 0U) continue;
            *failure = host_failures[row];
            break;
        }
        if ((any != 0U) != (failure->present != 0U)) {
            primary(status, cudaErrorUnknown, PHASE_DIAGNOSTIC);
            break;
        }
        if (failure->present != 0U) break;
        error = cudaMemcpy(staged_stages.data(), device.stages,
                               stage_bytes, cudaMemcpyDeviceToHost);
        if (error == cudaSuccess)
            error = cudaMemcpy(staged_endpoints.data(), device.endpoints,
                                   endpoint_bytes, cudaMemcpyDeviceToHost);
        if (error != cudaSuccess) {
            primary(status, error, PHASE_DOWNLOAD);
            break;
        }
    } while (false);
    release_buffers(device, status);
    if (status_code(status) != 0 || failure->present != 0U)
        return status_code(status);
    std::memcpy(host_stages, staged_stages.data(), stage_bytes);
    std::memcpy(host_endpoints, staged_endpoints.data(), endpoint_bytes);
    *result = {TEMBEAM_CUDA_TIME_PARTITION_ABI_V1,
               descriptor->particle_count, descriptor->boundary_count,
               static_cast<std::uint64_t>(stage_count), block_count,
               PARTITION_THREADS};
    return static_cast<int>(cudaSuccess);
}

} // namespace tembeam_time_partition_v1_detail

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
    TembeamCudaTimeCallStatusV1* call_status) {
    try {
        return tembeam_time_partition_v1_detail::evaluate(
            descriptor, host_positions_aos_n3, host_momenta_aos_n3,
            host_boundary_times_s, host_boundary_offsets_n1,
            host_stage_offsets_n1, host_stages_aos_s26, stage_capacity_rows,
            host_endpoints_aos_n7, endpoint_capacity_rows, result, failure,
            call_status);
    } catch (...) {
        if (call_status) {
            tembeam_time_transport_v1_detail::primary(
                call_status, cudaErrorUnknown,
                tembeam_time_transport_v1_detail::PHASE_CLEANUP);
            return tembeam_time_transport_v1_detail::status_code(call_status);
        }
        return static_cast<int>(cudaErrorUnknown);
    }
}
