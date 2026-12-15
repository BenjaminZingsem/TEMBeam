#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>

#include "coulomb_failure_record.cuh"

namespace {

constexpr double SPEED_OF_LIGHT_M_PER_S = 299792458.0;
constexpr double COULOMB_CONSTANT_N_M2_PER_C2 = 8.9875517923e9;
constexpr unsigned int THREADS_PER_BLOCK = 128;
constexpr std::size_t MAX_MARKERS = 4096;
constexpr unsigned long long FAILURE_NONE =
    std::numeric_limits<unsigned long long>::max();
constexpr unsigned int FAILURE_INDEX_BITS = 12;
constexpr unsigned int FAILURE_STAGE_BITS = 2;
constexpr unsigned int FAILURE_STAGE_SHIFT = 2 * FAILURE_INDEX_BITS;
constexpr unsigned int FAILURE_STEP_SHIFT =
    FAILURE_STAGE_SHIFT + FAILURE_STAGE_BITS;
constexpr unsigned int FAILURE_INDEX_MASK =
    (1u << FAILURE_INDEX_BITS) - 1u;

enum FailureStage : unsigned int {
    FAILURE_INITIAL_FORCE = 0,
    FAILURE_KICK_DRIFT = 1,
    FAILURE_UPDATED_FORCE = 2,
    FAILURE_FINAL_KICK = 3,
};

struct WeightedPointCoulombCudaInfoV1 {
    std::uint64_t contract_version;
    std::uint64_t state_upload_count;
    std::uint64_t weight_upload_count;
    std::uint64_t state_download_count;
    std::uint64_t force_evaluation_count;
    std::uint64_t kernel_launch_count;
    std::uint64_t resident_state_bytes;
    std::uint64_t resident_weight_bytes;
    std::uint64_t resident_force_bytes;
    std::uint64_t failure_key;
};

struct WeightedPointCoulombCudaInfoV2 {
    std::uint64_t contract_version;
    std::uint64_t state_upload_count;
    std::uint64_t weight_upload_count;
    std::uint64_t state_download_count;
    TembeamCudaU128V1 force_evaluation_count;
    TembeamCudaU128V1 kernel_launch_count;
    std::uint64_t resident_state_bytes;
    std::uint64_t resident_weight_bytes;
    std::uint64_t resident_force_bytes;
    TembeamCoulombFailureRecordV1 failure;
    std::uint64_t resident_failure_bytes;
    std::uint64_t failure_flag_download_count;
    std::uint64_t failure_candidate_download_count;
    std::uint64_t failure_candidate_download_bytes;
};

static_assert(sizeof(WeightedPointCoulombCudaInfoV1) == 80,
              "weighted-point CUDA info v1 ABI size changed");
static_assert(alignof(WeightedPointCoulombCudaInfoV1) == 8,
              "weighted-point CUDA info v1 ABI alignment changed");
static_assert(sizeof(WeightedPointCoulombCudaInfoV2) == 152,
              "weighted-point CUDA info v2 ABI size changed");
static_assert(alignof(WeightedPointCoulombCudaInfoV2) == 8,
              "weighted-point CUDA info v2 ABI alignment changed");

__host__ __device__ __forceinline__ unsigned long long encode_failure_key(
    std::uint64_t step_index,
    unsigned int stage,
    unsigned int first_index,
    unsigned int second_index) {
    return (static_cast<unsigned long long>(step_index) << FAILURE_STEP_SHIFT) |
        (static_cast<unsigned long long>(stage) << FAILURE_STAGE_SHIFT) |
        (static_cast<unsigned long long>(first_index & FAILURE_INDEX_MASK)
         << FAILURE_INDEX_BITS) |
        static_cast<unsigned long long>(second_index & FAILURE_INDEX_MASK);
}

__device__ __forceinline__ bool full_width_candidate_less(
    std::uint64_t step_index, unsigned int stage, std::uint64_t second_index,
    const TembeamCoulombFailureCandidateV1& current) {
    return current.present == 0U || step_index < current.step_index ||
        (step_index == current.step_index &&
         (stage < current.stage ||
          (stage == current.stage && second_index < current.second_index)));
}

__device__ __forceinline__ void publish_full_width_failure(
    TembeamCoulombFailureCandidateV1* candidates,
    unsigned int* any_failure, std::size_t first_index,
    std::uint64_t step_index, unsigned int stage,
    std::uint64_t second_index) {
    auto& current = candidates[first_index];
    if (full_width_candidate_less(step_index, stage, second_index, current)) {
        current.present = 1U;
        current.stage = stage;
        current.step_index = step_index;
        current.second_index = second_index;
    }
    atomicExch(any_failure, 1U);
}

__device__ __forceinline__ void retain_local_failure(
    bool* present, std::uint64_t* second_index, std::uint64_t candidate) {
    if (!*present || candidate < *second_index) {
        *present = true;
        *second_index = candidate;
    }
}

template <typename Real>
__device__ __forceinline__ Real gamma_from_momentum(
    Real px, Real py, Real pz, Real mass_kg) {
    const Real mass_times_c =
        mass_kg * static_cast<Real>(SPEED_OF_LIGHT_M_PER_S);
    const Real scaled_x = px / mass_times_c;
    const Real scaled_y = py / mass_times_c;
    const Real scaled_z = pz / mass_times_c;
    const Real scaled_norm = hypot(hypot(scaled_x, scaled_y), scaled_z);
    return hypot(static_cast<Real>(1), scaled_norm);
}

template <typename Real>
__global__ void weighted_point_force(
    const Real* __restrict__ x,
    const Real* __restrict__ y,
    const Real* __restrict__ z,
    const Real* __restrict__ weights,
    Real* __restrict__ rate_x,
    Real* __restrict__ rate_y,
    Real* __restrict__ rate_z,
    std::size_t marker_count,
    Real pair_prefactor,
    Real epsilon_m,
    std::uint64_t evaluation_index,
    unsigned int failure_stage,
    unsigned long long* failure_key) {
    __shared__ Real tile_x[THREADS_PER_BLOCK];
    __shared__ Real tile_y[THREADS_PER_BLOCK];
    __shared__ Real tile_z[THREADS_PER_BLOCK];
    __shared__ Real tile_weight[THREADS_PER_BLOCK];

    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    // A failure written by another block is not a block-uniform predicate.
    // Gate only by target ownership and keep every lane on the barrier path.
    // Subsequent atomicMin calls cannot replace an earlier encoded failure.
    const bool active = index < marker_count;
    const Real local_x = active ? x[index] : static_cast<Real>(0);
    const Real local_y = active ? y[index] : static_cast<Real>(0);
    const Real local_z = active ? z[index] : static_cast<Real>(0);
    Real accumulated_x = static_cast<Real>(0);
    Real accumulated_y = static_cast<Real>(0);
    Real accumulated_z = static_cast<Real>(0);

    // Every active target traverses source markers in ascending index order.
    // This is deterministic and matches the CPU pair loop's per-target order.
    for (std::size_t tile_begin = 0; tile_begin < marker_count;
         tile_begin += THREADS_PER_BLOCK) {
        const std::size_t source_index = tile_begin + threadIdx.x;
        if (source_index < marker_count) {
            tile_x[threadIdx.x] = x[source_index];
            tile_y[threadIdx.x] = y[source_index];
            tile_z[threadIdx.x] = z[source_index];
            tile_weight[threadIdx.x] = weights[source_index];
        }
        __syncthreads();
        const std::size_t tile_count =
            marker_count - tile_begin < THREADS_PER_BLOCK
            ? marker_count - tile_begin
            : THREADS_PER_BLOCK;
        if (active) {
            for (std::size_t offset = 0; offset < tile_count; ++offset) {
                const std::size_t other = tile_begin + offset;
                if (other == index) {
                    continue;
                }
                const Real dx = local_x - tile_x[offset];
                const Real dy = local_y - tile_y[offset];
                const Real dz = local_z - tile_z[offset];
                const Real radius = hypot(hypot(dx, dy), dz);
                const Real softened_radius = hypot(radius, epsilon_m);
                if (!isfinite(radius) || !isfinite(softened_radius) ||
                    !(softened_radius > static_cast<Real>(0))) {
                    atomicMin(
                        failure_key,
                        encode_failure_key(
                            evaluation_index,
                            failure_stage,
                            static_cast<unsigned int>(index),
                            static_cast<unsigned int>(other)));
                    continue;
                }
                // Preserve inverse-square forces at extreme finite scales:
                // form q^2 k / s^2 before applying r/s and source weight.
                const Real radial_scale =
                    (pair_prefactor / softened_radius) / softened_radius;
                const Real contribution_x =
                    (radial_scale * (dx / softened_radius)) * tile_weight[offset];
                const Real contribution_y =
                    (radial_scale * (dy / softened_radius)) * tile_weight[offset];
                const Real contribution_z =
                    (radial_scale * (dz / softened_radius)) * tile_weight[offset];
                if (!isfinite(radial_scale) || !isfinite(contribution_x) ||
                    !isfinite(contribution_y) || !isfinite(contribution_z)) {
                    atomicMin(
                        failure_key,
                        encode_failure_key(
                            evaluation_index,
                            failure_stage,
                            static_cast<unsigned int>(index),
                            static_cast<unsigned int>(other)));
                    continue;
                }
                accumulated_x += contribution_x;
                accumulated_y += contribution_y;
                accumulated_z += contribution_z;
            }
        }
        __syncthreads();
    }
    if (!active) {
        return;
    }
    if (!isfinite(accumulated_x) || !isfinite(accumulated_y) ||
        !isfinite(accumulated_z)) {
        atomicMin(
            failure_key,
            encode_failure_key(
                evaluation_index,
                failure_stage,
                static_cast<unsigned int>(index),
                static_cast<unsigned int>(index)));
    }
    rate_x[index] = accumulated_x;
    rate_y[index] = accumulated_y;
    rate_z[index] = accumulated_z;
}

template <typename Real>
__global__ void weighted_point_kick_drift(
    Real* __restrict__ x,
    Real* __restrict__ y,
    Real* __restrict__ z,
    Real* __restrict__ px,
    Real* __restrict__ py,
    Real* __restrict__ pz,
    const Real* __restrict__ rate_x,
    const Real* __restrict__ rate_y,
    const Real* __restrict__ rate_z,
    std::size_t marker_count,
    Real base_mass_kg,
    Real dt_s,
    std::uint64_t step_index,
    unsigned long long* failure_key) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= marker_count || *failure_key != FAILURE_NONE) {
        return;
    }
    const Real half_dt = static_cast<Real>(0.5) * dt_s;
    const Real next_px = px[index] + half_dt * rate_x[index];
    const Real next_py = py[index] + half_dt * rate_y[index];
    const Real next_pz = pz[index] + half_dt * rate_z[index];
    const Real gamma = gamma_from_momentum(
        next_px, next_py, next_pz, base_mass_kg);
    const Real inverse_relativistic_mass =
        static_cast<Real>(1) / (gamma * base_mass_kg);
    const Real next_x =
        x[index] + dt_s * next_px * inverse_relativistic_mass;
    const Real next_y =
        y[index] + dt_s * next_py * inverse_relativistic_mass;
    const Real next_z =
        z[index] + dt_s * next_pz * inverse_relativistic_mass;
    if (!isfinite(next_x) || !isfinite(next_y) || !isfinite(next_z) ||
        !isfinite(next_px) || !isfinite(next_py) || !isfinite(next_pz) ||
        !isfinite(gamma) || !(gamma >= static_cast<Real>(1)) ||
        !isfinite(inverse_relativistic_mass)) {
        atomicMin(
            failure_key,
            encode_failure_key(
                step_index,
                FAILURE_KICK_DRIFT,
                static_cast<unsigned int>(index),
                static_cast<unsigned int>(index)));
        return;
    }
    x[index] = next_x;
    y[index] = next_y;
    z[index] = next_z;
    px[index] = next_px;
    py[index] = next_py;
    pz[index] = next_pz;
}

template <typename Real>
__global__ void weighted_point_final_kick(
    Real* __restrict__ px,
    Real* __restrict__ py,
    Real* __restrict__ pz,
    const Real* __restrict__ rate_x,
    const Real* __restrict__ rate_y,
    const Real* __restrict__ rate_z,
    std::size_t marker_count,
    Real dt_s,
    std::uint64_t step_index,
    unsigned long long* failure_key) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= marker_count || *failure_key != FAILURE_NONE) {
        return;
    }
    const Real half_dt = static_cast<Real>(0.5) * dt_s;
    const Real next_px = px[index] + half_dt * rate_x[index];
    const Real next_py = py[index] + half_dt * rate_y[index];
    const Real next_pz = pz[index] + half_dt * rate_z[index];
    if (!isfinite(next_px) || !isfinite(next_py) || !isfinite(next_pz)) {
        atomicMin(
            failure_key,
            encode_failure_key(
                step_index,
                FAILURE_FINAL_KICK,
                static_cast<unsigned int>(index),
                static_cast<unsigned int>(index)));
        return;
    }
    px[index] = next_px;
    py[index] = next_py;
    pz[index] = next_pz;
}

template <typename Real>
__global__ void weighted_point_force_v2(
    const Real* __restrict__ x, const Real* __restrict__ y,
    const Real* __restrict__ z, const Real* __restrict__ weights,
    Real* __restrict__ rate_x, Real* __restrict__ rate_y,
    Real* __restrict__ rate_z, std::size_t marker_count,
    Real pair_prefactor, Real epsilon_m, std::uint64_t step_index,
    unsigned int failure_stage,
    TembeamCoulombFailureCandidateV1* failure_candidates,
    unsigned int* any_failure) {
    __shared__ Real tile_x[THREADS_PER_BLOCK];
    __shared__ Real tile_y[THREADS_PER_BLOCK];
    __shared__ Real tile_z[THREADS_PER_BLOCK];
    __shared__ Real tile_weight[THREADS_PER_BLOCK];

    const std::size_t lane = threadIdx.x;
    std::size_t target_begin =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x;
    const std::size_t target_stride =
        static_cast<std::size_t>(gridDim.x) * blockDim.x;
    while (target_begin < marker_count) {
        const bool active = lane < marker_count - target_begin;
        const std::size_t index = active ? target_begin + lane : 0;
        const Real local_x = active ? x[index] : static_cast<Real>(0);
        const Real local_y = active ? y[index] : static_cast<Real>(0);
        const Real local_z = active ? z[index] : static_cast<Real>(0);
        Real accumulated_x = static_cast<Real>(0);
        Real accumulated_y = static_cast<Real>(0);
        Real accumulated_z = static_cast<Real>(0);
        bool local_failure = false;
        std::uint64_t local_second = 0;

        std::size_t tile_begin = 0;
        while (tile_begin < marker_count) {
            const bool source_active = lane < marker_count - tile_begin;
            const std::size_t source_index =
                source_active ? tile_begin + lane : 0;
            if (source_active) {
                tile_x[lane] = x[source_index];
                tile_y[lane] = y[source_index];
                tile_z[lane] = z[source_index];
                tile_weight[lane] = weights[source_index];
            }
            __syncthreads();
            const std::size_t remaining = marker_count - tile_begin;
            const std::size_t tile_count =
                remaining < THREADS_PER_BLOCK ? remaining : THREADS_PER_BLOCK;
            if (active) {
                for (std::size_t offset = 0; offset < tile_count; ++offset) {
                    const std::size_t other = tile_begin + offset;
                    if (other == index) continue;
                    const Real dx = local_x - tile_x[offset];
                    const Real dy = local_y - tile_y[offset];
                    const Real dz = local_z - tile_z[offset];
                    const Real radius = hypot(hypot(dx, dy), dz);
                    const Real softened_radius = hypot(radius, epsilon_m);
                    if (!isfinite(radius) || !isfinite(softened_radius) ||
                        !(softened_radius > static_cast<Real>(0))) {
                        retain_local_failure(
                            &local_failure, &local_second,
                            static_cast<std::uint64_t>(other));
                        continue;
                    }
                    const Real radial_scale =
                        (pair_prefactor / softened_radius) / softened_radius;
                    const Real contribution_x =
                        (radial_scale * (dx / softened_radius)) *
                        tile_weight[offset];
                    const Real contribution_y =
                        (radial_scale * (dy / softened_radius)) *
                        tile_weight[offset];
                    const Real contribution_z =
                        (radial_scale * (dz / softened_radius)) *
                        tile_weight[offset];
                    if (!isfinite(radial_scale) || !isfinite(contribution_x) ||
                        !isfinite(contribution_y) || !isfinite(contribution_z)) {
                        retain_local_failure(
                            &local_failure, &local_second,
                            static_cast<std::uint64_t>(other));
                        continue;
                    }
                    accumulated_x += contribution_x;
                    accumulated_y += contribution_y;
                    accumulated_z += contribution_z;
                }
            }
            __syncthreads();
            if (remaining <= THREADS_PER_BLOCK) break;
            tile_begin += THREADS_PER_BLOCK;
        }
        if (active) {
            if (!isfinite(accumulated_x) || !isfinite(accumulated_y) ||
                !isfinite(accumulated_z)) {
                retain_local_failure(
                    &local_failure, &local_second,
                    static_cast<std::uint64_t>(index));
            }
            if (local_failure) {
                publish_full_width_failure(
                    failure_candidates, any_failure, index, step_index,
                    failure_stage, local_second);
            }
            rate_x[index] = accumulated_x;
            rate_y[index] = accumulated_y;
            rate_z[index] = accumulated_z;
        }
        __syncthreads();
        if (marker_count - target_begin <= target_stride) break;
        target_begin += target_stride;
    }
}

template <typename Real>
__global__ void weighted_point_kick_drift_v2(
    Real* __restrict__ x, Real* __restrict__ y, Real* __restrict__ z,
    Real* __restrict__ px, Real* __restrict__ py, Real* __restrict__ pz,
    const Real* __restrict__ rate_x, const Real* __restrict__ rate_y,
    const Real* __restrict__ rate_z, std::size_t marker_count,
    Real base_mass_kg, Real dt_s, std::uint64_t step_index,
    TembeamCoulombFailureCandidateV1* failure_candidates,
    unsigned int* any_failure) {
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * blockDim.x;
    std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    while (index < marker_count) {
        const Real half_dt = static_cast<Real>(0.5) * dt_s;
        const Real next_px = px[index] + half_dt * rate_x[index];
        const Real next_py = py[index] + half_dt * rate_y[index];
        const Real next_pz = pz[index] + half_dt * rate_z[index];
        const Real gamma = gamma_from_momentum(
            next_px, next_py, next_pz, base_mass_kg);
        const Real inverse_relativistic_mass =
            static_cast<Real>(1) / (gamma * base_mass_kg);
        const Real next_x =
            x[index] + dt_s * next_px * inverse_relativistic_mass;
        const Real next_y =
            y[index] + dt_s * next_py * inverse_relativistic_mass;
        const Real next_z =
            z[index] + dt_s * next_pz * inverse_relativistic_mass;
        if (!isfinite(next_x) || !isfinite(next_y) || !isfinite(next_z) ||
            !isfinite(next_px) || !isfinite(next_py) || !isfinite(next_pz) ||
            !isfinite(gamma) || !(gamma >= static_cast<Real>(1)) ||
            !isfinite(inverse_relativistic_mass)) {
            publish_full_width_failure(
                failure_candidates, any_failure, index, step_index,
                FAILURE_KICK_DRIFT, static_cast<std::uint64_t>(index));
        } else {
            x[index] = next_x;
            y[index] = next_y;
            z[index] = next_z;
            px[index] = next_px;
            py[index] = next_py;
            pz[index] = next_pz;
        }
        if (marker_count - index <= stride) break;
        index += stride;
    }
}

template <typename Real>
__global__ void weighted_point_final_kick_v2(
    Real* __restrict__ px, Real* __restrict__ py, Real* __restrict__ pz,
    const Real* __restrict__ rate_x, const Real* __restrict__ rate_y,
    const Real* __restrict__ rate_z, std::size_t marker_count, Real dt_s,
    std::uint64_t step_index,
    TembeamCoulombFailureCandidateV1* failure_candidates,
    unsigned int* any_failure) {
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * blockDim.x;
    std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    while (index < marker_count) {
        const Real half_dt = static_cast<Real>(0.5) * dt_s;
        const Real next_px = px[index] + half_dt * rate_x[index];
        const Real next_py = py[index] + half_dt * rate_y[index];
        const Real next_pz = pz[index] + half_dt * rate_z[index];
        if (!isfinite(next_px) || !isfinite(next_py) || !isfinite(next_pz)) {
            publish_full_width_failure(
                failure_candidates, any_failure, index, step_index,
                FAILURE_FINAL_KICK, static_cast<std::uint64_t>(index));
        } else {
            px[index] = next_px;
            py[index] = next_py;
            pz[index] = next_pz;
        }
        if (marker_count - index <= stride) break;
        index += stride;
    }
}

template <typename Real>
bool finite_scalar(Real value) {
    return std::isfinite(static_cast<double>(value));
}

bool checked_size_product(
    std::size_t left, std::size_t right, std::size_t* product) {
    if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
        return false;
    }
    *product = left * right;
    return true;
}

bool failure_record_less(
    std::uint64_t step_index, unsigned int stage, std::uint64_t first_index,
    std::uint64_t second_index,
    const TembeamCoulombFailureRecordV1& current) {
    return current.present == 0U || step_index < current.step_index ||
        (step_index == current.step_index &&
         (stage < current.stage ||
          (stage == current.stage &&
           (first_index < current.first_index ||
            (first_index == current.first_index &&
             second_index < current.second_index)))));
}

bool reduce_failure_candidates(
    const TembeamCoulombFailureCandidateV1* candidates,
    std::size_t marker_count, TembeamCoulombFailureRecordV1* result) {
    *result = TembeamCoulombFailureRecordV1{};
    for (std::size_t first = 0; first < marker_count; ++first) {
        const auto& candidate = candidates[first];
        if (candidate.present == 0U) {
            if (candidate.stage != 0U || candidate.step_index != 0U ||
                candidate.second_index != 0U) {
                return false;
            }
            continue;
        }
        if (candidate.present != 1U || candidate.stage > FAILURE_FINAL_KICK ||
            candidate.second_index >= marker_count) {
            return false;
        }
        const auto first_index = static_cast<std::uint64_t>(first);
        if (failure_record_less(
                candidate.step_index, candidate.stage, first_index,
                candidate.second_index, *result)) {
            result->present = 1U;
            result->stage = candidate.stage;
            result->step_index = candidate.step_index;
            result->first_index = first_index;
            result->second_index = candidate.second_index;
        }
    }
    return result->present == 1U;
}

template <typename Real>
int run_weighted_point_coulomb_v1(
    int device_index,
    std::size_t marker_count,
    Real* host_x,
    Real* host_y,
    Real* host_z,
    Real* host_px,
    Real* host_py,
    Real* host_pz,
    const Real* host_weights,
    double base_charge_c,
    double base_mass_kg,
    double dt_s,
    std::uint64_t step_count,
    double epsilon_m,
    WeightedPointCoulombCudaInfoV1* info) {
    if (info == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    *info = WeightedPointCoulombCudaInfoV1{};
    info->contract_version = 1;
    info->failure_key = FAILURE_NONE;
    if (marker_count == 0 || marker_count > MAX_MARKERS ||
        host_x == nullptr || host_y == nullptr || host_z == nullptr ||
        host_px == nullptr || host_py == nullptr || host_pz == nullptr ||
        host_weights == nullptr || step_count == 0 ||
        step_count >= (std::uint64_t{1} << 38) ||
        !std::isfinite(base_charge_c) || base_charge_c == 0.0 ||
        !std::isfinite(base_mass_kg) || base_mass_kg <= 0.0 ||
        !std::isfinite(dt_s) || dt_s <= 0.0 ||
        !std::isfinite(epsilon_m) || epsilon_m < 0.0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    for (std::size_t index = 0; index < marker_count; ++index) {
        if (!finite_scalar(host_x[index]) || !finite_scalar(host_y[index]) ||
            !finite_scalar(host_z[index]) || !finite_scalar(host_px[index]) ||
            !finite_scalar(host_py[index]) || !finite_scalar(host_pz[index]) ||
            !finite_scalar(host_weights[index]) ||
            !(host_weights[index] > static_cast<Real>(0))) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
    }

    const Real executed_charge = static_cast<Real>(base_charge_c);
    const Real executed_mass = static_cast<Real>(base_mass_kg);
    const Real executed_dt = static_cast<Real>(dt_s);
    const Real executed_epsilon = static_cast<Real>(epsilon_m);
    const Real pair_prefactor =
        (static_cast<Real>(COULOMB_CONSTANT_N_M2_PER_C2) * executed_charge) *
        executed_charge;
    const Real mass_times_c =
        executed_mass * static_cast<Real>(SPEED_OF_LIGHT_M_PER_S);
    if (!finite_scalar(executed_charge) ||
        executed_charge == static_cast<Real>(0) ||
        !finite_scalar(executed_mass) ||
        !(executed_mass > static_cast<Real>(0)) ||
        !finite_scalar(mass_times_c) ||
        !(mass_times_c > static_cast<Real>(0)) ||
        !finite_scalar(executed_dt) || !(executed_dt > static_cast<Real>(0)) ||
        (epsilon_m > 0.0 && !(executed_epsilon > static_cast<Real>(0))) ||
        !finite_scalar(pair_prefactor) ||
        !(pair_prefactor > static_cast<Real>(0)) ||
        !std::isfinite(static_cast<double>(executed_dt) *
                       static_cast<double>(step_count))) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    cudaError_t status = cudaSetDevice(device_index);
    if (status != cudaSuccess) {
        return static_cast<int>(status);
    }
    Real* device_arena = nullptr;
    unsigned long long* device_failure_key = nullptr;
    Real* terminal_state = nullptr;
    Real* device_x = nullptr;
    Real* device_y = nullptr;
    Real* device_z = nullptr;
    Real* device_px = nullptr;
    Real* device_py = nullptr;
    Real* device_pz = nullptr;
    Real* device_weights = nullptr;
    Real* device_rate_x = nullptr;
    Real* device_rate_y = nullptr;
    Real* device_rate_z = nullptr;
    const std::size_t scalar_bytes = marker_count * sizeof(Real);
    const std::size_t arena_bytes = 10 * scalar_bytes;

#define TEMBEAM_WEIGHTED_POINT_CUDA_CHECK(operation) \
    do {                                               \
        status = (operation);                          \
        if (status != cudaSuccess) goto cleanup;       \
    } while (false)

    TEMBEAM_WEIGHTED_POINT_CUDA_CHECK(cudaMalloc(&device_arena, arena_bytes));
    TEMBEAM_WEIGHTED_POINT_CUDA_CHECK(
        cudaMalloc(&device_failure_key, sizeof(unsigned long long)));
    terminal_state = new (std::nothrow) Real[6 * marker_count];
    if (terminal_state == nullptr) {
        status = cudaErrorMemoryAllocation;
        goto cleanup;
    }
    device_x = device_arena;
    device_y = device_x + marker_count;
    device_z = device_y + marker_count;
    device_px = device_z + marker_count;
    device_py = device_px + marker_count;
    device_pz = device_py + marker_count;
    device_weights = device_pz + marker_count;
    device_rate_x = device_weights + marker_count;
    device_rate_y = device_rate_x + marker_count;
    device_rate_z = device_rate_y + marker_count;

    TEMBEAM_WEIGHTED_POINT_CUDA_CHECK(
        cudaMemcpy(device_x, host_x, scalar_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_WEIGHTED_POINT_CUDA_CHECK(
        cudaMemcpy(device_y, host_y, scalar_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_WEIGHTED_POINT_CUDA_CHECK(
        cudaMemcpy(device_z, host_z, scalar_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_WEIGHTED_POINT_CUDA_CHECK(
        cudaMemcpy(device_px, host_px, scalar_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_WEIGHTED_POINT_CUDA_CHECK(
        cudaMemcpy(device_py, host_py, scalar_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_WEIGHTED_POINT_CUDA_CHECK(
        cudaMemcpy(device_pz, host_pz, scalar_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_WEIGHTED_POINT_CUDA_CHECK(cudaMemcpy(
        device_weights,
        host_weights,
        scalar_bytes,
        cudaMemcpyHostToDevice));
    TEMBEAM_WEIGHTED_POINT_CUDA_CHECK(cudaMemcpy(
        device_failure_key,
        &info->failure_key,
        sizeof(unsigned long long),
        cudaMemcpyHostToDevice));
    info->state_upload_count = 1;
    info->weight_upload_count = 1;
    info->resident_state_bytes = static_cast<std::uint64_t>(6 * scalar_bytes);
    info->resident_weight_bytes = static_cast<std::uint64_t>(scalar_bytes);
    info->resident_force_bytes = static_cast<std::uint64_t>(3 * scalar_bytes);

    {
        const unsigned int block_count = static_cast<unsigned int>(
            (marker_count + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK);
        weighted_point_force<Real><<<block_count, THREADS_PER_BLOCK>>>(
            device_x,
            device_y,
            device_z,
            device_weights,
            device_rate_x,
            device_rate_y,
            device_rate_z,
            marker_count,
            pair_prefactor,
            executed_epsilon,
            0,
            FAILURE_INITIAL_FORCE,
            device_failure_key);
        status = cudaGetLastError();
        if (status != cudaSuccess) goto cleanup;
        info->force_evaluation_count = 1;
        info->kernel_launch_count = 1;
        for (std::uint64_t step = 0; step < step_count; ++step) {
            weighted_point_kick_drift<Real><<<block_count, THREADS_PER_BLOCK>>>(
                device_x,
                device_y,
                device_z,
                device_px,
                device_py,
                device_pz,
                device_rate_x,
                device_rate_y,
                device_rate_z,
                marker_count,
                executed_mass,
                executed_dt,
                step,
                device_failure_key);
            status = cudaGetLastError();
            if (status != cudaSuccess) goto cleanup;
            weighted_point_force<Real><<<block_count, THREADS_PER_BLOCK>>>(
                device_x,
                device_y,
                device_z,
                device_weights,
                device_rate_x,
                device_rate_y,
                device_rate_z,
                marker_count,
                pair_prefactor,
                executed_epsilon,
                step + 1,
                FAILURE_UPDATED_FORCE,
                device_failure_key);
            status = cudaGetLastError();
            if (status != cudaSuccess) goto cleanup;
            weighted_point_final_kick<Real><<<block_count, THREADS_PER_BLOCK>>>(
                device_px,
                device_py,
                device_pz,
                device_rate_x,
                device_rate_y,
                device_rate_z,
                marker_count,
                executed_dt,
                step,
                device_failure_key);
            status = cudaGetLastError();
            if (status != cudaSuccess) goto cleanup;
            ++info->force_evaluation_count;
            info->kernel_launch_count += 3;
        }
    }

    TEMBEAM_WEIGHTED_POINT_CUDA_CHECK(cudaMemcpy(
        &info->failure_key,
        device_failure_key,
        sizeof(unsigned long long),
        cudaMemcpyDeviceToHost));
    if (info->failure_key != FAILURE_NONE) {
        goto cleanup;
    }
    for (std::size_t component = 0; component < 6; ++component) {
        TEMBEAM_WEIGHTED_POINT_CUDA_CHECK(cudaMemcpy(
            terminal_state + component * marker_count,
            device_arena + component * marker_count,
            scalar_bytes,
            cudaMemcpyDeviceToHost));
    }
    std::memcpy(host_x, terminal_state, scalar_bytes);
    std::memcpy(host_y, terminal_state + marker_count, scalar_bytes);
    std::memcpy(host_z, terminal_state + 2 * marker_count, scalar_bytes);
    std::memcpy(host_px, terminal_state + 3 * marker_count, scalar_bytes);
    std::memcpy(host_py, terminal_state + 4 * marker_count, scalar_bytes);
    std::memcpy(host_pz, terminal_state + 5 * marker_count, scalar_bytes);
    info->state_download_count = 1;

cleanup:
    if (device_failure_key != nullptr) cudaFree(device_failure_key);
    if (device_arena != nullptr) cudaFree(device_arena);
    delete[] terminal_state;
#undef TEMBEAM_WEIGHTED_POINT_CUDA_CHECK
    return static_cast<int>(status);
}

template <typename Real>
int run_weighted_point_coulomb_v2(
    int device_index, std::uint64_t marker_count_u64, Real* host_x,
    Real* host_y, Real* host_z, Real* host_px, Real* host_py, Real* host_pz,
    const Real* host_weights, double base_charge_c, double base_mass_kg,
    double dt_s, std::uint64_t step_count, double epsilon_m,
    WeightedPointCoulombCudaInfoV2* info) {
    static_assert(sizeof(std::size_t) <= sizeof(std::uint64_t),
                  "full-width Coulomb ABI requires size_t no wider than u64");
    if (info == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    *info = WeightedPointCoulombCudaInfoV2{};
    info->contract_version = 2;
    if (marker_count_u64 == 0 ||
        marker_count_u64 >
            static_cast<std::uint64_t>(
                std::numeric_limits<std::size_t>::max()) ||
        host_x == nullptr || host_y == nullptr || host_z == nullptr ||
        host_px == nullptr || host_py == nullptr || host_pz == nullptr ||
        host_weights == nullptr || step_count == 0 ||
        !std::isfinite(base_charge_c) || base_charge_c == 0.0 ||
        !std::isfinite(base_mass_kg) || base_mass_kg <= 0.0 ||
        !std::isfinite(dt_s) || dt_s <= 0.0 ||
        !std::isfinite(epsilon_m) || epsilon_m < 0.0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const std::size_t marker_count =
        static_cast<std::size_t>(marker_count_u64);
    // Reject unrepresentable buffer sizes before traversing any input pointer.
    std::size_t scalar_bytes = 0;
    std::size_t state_scalars = 0;
    std::size_t state_bytes = 0;
    std::size_t arena_scalars = 0;
    std::size_t arena_bytes = 0;
    std::size_t candidate_bytes = 0;
    if (!checked_size_product(marker_count, sizeof(Real), &scalar_bytes) ||
        !checked_size_product(marker_count, 6, &state_scalars) ||
        !checked_size_product(state_scalars, sizeof(Real), &state_bytes) ||
        !checked_size_product(marker_count, 10, &arena_scalars) ||
        !checked_size_product(arena_scalars, sizeof(Real), &arena_bytes) ||
        !checked_size_product(
            marker_count, sizeof(TembeamCoulombFailureCandidateV1),
            &candidate_bytes) ||
        candidate_bytes > std::numeric_limits<std::uint64_t>::max() -
                sizeof(unsigned int)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    for (std::size_t index = 0; index < marker_count; ++index) {
        if (!finite_scalar(host_x[index]) || !finite_scalar(host_y[index]) ||
            !finite_scalar(host_z[index]) || !finite_scalar(host_px[index]) ||
            !finite_scalar(host_py[index]) || !finite_scalar(host_pz[index]) ||
            !finite_scalar(host_weights[index]) ||
            !(host_weights[index] > static_cast<Real>(0))) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
    }

    const Real executed_charge = static_cast<Real>(base_charge_c);
    const Real executed_mass = static_cast<Real>(base_mass_kg);
    const Real executed_dt = static_cast<Real>(dt_s);
    const Real executed_epsilon = static_cast<Real>(epsilon_m);
    const Real pair_prefactor =
        (static_cast<Real>(COULOMB_CONSTANT_N_M2_PER_C2) * executed_charge) *
        executed_charge;
    const Real mass_times_c =
        executed_mass * static_cast<Real>(SPEED_OF_LIGHT_M_PER_S);
    if (!finite_scalar(executed_charge) ||
        executed_charge == static_cast<Real>(0) ||
        !finite_scalar(executed_mass) ||
        !(executed_mass > static_cast<Real>(0)) ||
        !finite_scalar(mass_times_c) ||
        !(mass_times_c > static_cast<Real>(0)) ||
        !finite_scalar(executed_dt) ||
        !(executed_dt > static_cast<Real>(0)) ||
        (epsilon_m > 0.0 && !(executed_epsilon > static_cast<Real>(0))) ||
        !finite_scalar(pair_prefactor) ||
        !(pair_prefactor > static_cast<Real>(0)) ||
        !std::isfinite(static_cast<double>(executed_dt) *
                       static_cast<double>(step_count))) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    cudaError_t status = cudaSetDevice(device_index);
    if (status != cudaSuccess) return static_cast<int>(status);
    cudaDeviceProp properties{};
    status = cudaGetDeviceProperties(&properties, device_index);
    if (status != cudaSuccess) return static_cast<int>(status);
    if (properties.maxGridSize[0] <= 0) {
        return static_cast<int>(cudaErrorInvalidConfiguration);
    }
    const std::size_t required_blocks =
        marker_count / THREADS_PER_BLOCK +
        (marker_count % THREADS_PER_BLOCK == 0 ? 0 : 1);
    const std::size_t block_limit =
        static_cast<std::size_t>(properties.maxGridSize[0]);
    const unsigned int block_count = static_cast<unsigned int>(
        required_blocks < block_limit ? required_blocks : block_limit);
    if (block_count == 0) {
        return static_cast<int>(cudaErrorInvalidConfiguration);
    }

    Real* device_arena = nullptr;
    TembeamCoulombFailureCandidateV1* device_candidates = nullptr;
    unsigned int* device_any_failure = nullptr;
    Real* terminal_state = nullptr;
    TembeamCoulombFailureCandidateV1* host_candidates = nullptr;
    unsigned int host_any_failure = 0;
    Real* device_x = nullptr;
    Real* device_y = nullptr;
    Real* device_z = nullptr;
    Real* device_px = nullptr;
    Real* device_py = nullptr;
    Real* device_pz = nullptr;
    Real* device_weights = nullptr;
    Real* device_rate_x = nullptr;
    Real* device_rate_y = nullptr;
    Real* device_rate_z = nullptr;

    info->force_evaluation_count =
        tembeam_force_evaluation_count(step_count);
    info->kernel_launch_count = tembeam_kernel_launch_count(step_count);
    info->resident_state_bytes = static_cast<std::uint64_t>(state_bytes);
    info->resident_weight_bytes = static_cast<std::uint64_t>(scalar_bytes);
    info->resident_force_bytes =
        static_cast<std::uint64_t>(3 * scalar_bytes);
    info->resident_failure_bytes =
        static_cast<std::uint64_t>(candidate_bytes) + sizeof(unsigned int);

#define TEMBEAM_WEIGHTED_POINT_CUDA_V2_CHECK(operation) \
    do {                                                   \
        status = (operation);                              \
        if (status != cudaSuccess) goto cleanup_v2;        \
    } while (false)

    terminal_state = new (std::nothrow) Real[state_scalars];
    if (terminal_state == nullptr) {
        status = cudaErrorMemoryAllocation;
        goto cleanup_v2;
    }
    TEMBEAM_WEIGHTED_POINT_CUDA_V2_CHECK(cudaMalloc(&device_arena, arena_bytes));
    TEMBEAM_WEIGHTED_POINT_CUDA_V2_CHECK(
        cudaMalloc(&device_candidates, candidate_bytes));
    TEMBEAM_WEIGHTED_POINT_CUDA_V2_CHECK(
        cudaMalloc(&device_any_failure, sizeof(unsigned int)));
    device_x = device_arena;
    device_y = device_x + marker_count;
    device_z = device_y + marker_count;
    device_px = device_z + marker_count;
    device_py = device_px + marker_count;
    device_pz = device_py + marker_count;
    device_weights = device_pz + marker_count;
    device_rate_x = device_weights + marker_count;
    device_rate_y = device_rate_x + marker_count;
    device_rate_z = device_rate_y + marker_count;

    TEMBEAM_WEIGHTED_POINT_CUDA_V2_CHECK(
        cudaMemcpy(device_x, host_x, scalar_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_WEIGHTED_POINT_CUDA_V2_CHECK(
        cudaMemcpy(device_y, host_y, scalar_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_WEIGHTED_POINT_CUDA_V2_CHECK(
        cudaMemcpy(device_z, host_z, scalar_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_WEIGHTED_POINT_CUDA_V2_CHECK(
        cudaMemcpy(device_px, host_px, scalar_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_WEIGHTED_POINT_CUDA_V2_CHECK(
        cudaMemcpy(device_py, host_py, scalar_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_WEIGHTED_POINT_CUDA_V2_CHECK(
        cudaMemcpy(device_pz, host_pz, scalar_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_WEIGHTED_POINT_CUDA_V2_CHECK(cudaMemcpy(
        device_weights, host_weights, scalar_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_WEIGHTED_POINT_CUDA_V2_CHECK(
        cudaMemset(device_candidates, 0, candidate_bytes));
    TEMBEAM_WEIGHTED_POINT_CUDA_V2_CHECK(
        cudaMemset(device_any_failure, 0, sizeof(unsigned int)));
    info->state_upload_count = 1;
    info->weight_upload_count = 1;

    weighted_point_force_v2<Real><<<block_count, THREADS_PER_BLOCK>>>(
        device_x, device_y, device_z, device_weights, device_rate_x,
        device_rate_y, device_rate_z, marker_count, pair_prefactor,
        executed_epsilon, 0, FAILURE_INITIAL_FORCE, device_candidates,
        device_any_failure);
    status = cudaGetLastError();
    if (status != cudaSuccess) goto cleanup_v2;
    for (std::uint64_t step = 0; step < step_count; ++step) {
        weighted_point_kick_drift_v2<Real>
            <<<block_count, THREADS_PER_BLOCK>>>(
                device_x, device_y, device_z, device_px, device_py, device_pz,
                device_rate_x, device_rate_y, device_rate_z, marker_count,
                executed_mass, executed_dt, step, device_candidates,
                device_any_failure);
        status = cudaGetLastError();
        if (status != cudaSuccess) goto cleanup_v2;
        weighted_point_force_v2<Real><<<block_count, THREADS_PER_BLOCK>>>(
            device_x, device_y, device_z, device_weights, device_rate_x,
            device_rate_y, device_rate_z, marker_count, pair_prefactor,
            executed_epsilon, step, FAILURE_UPDATED_FORCE, device_candidates,
            device_any_failure);
        status = cudaGetLastError();
        if (status != cudaSuccess) goto cleanup_v2;
        weighted_point_final_kick_v2<Real>
            <<<block_count, THREADS_PER_BLOCK>>>(
                device_px, device_py, device_pz, device_rate_x, device_rate_y,
                device_rate_z, marker_count, executed_dt, step,
                device_candidates, device_any_failure);
        status = cudaGetLastError();
        if (status != cudaSuccess) goto cleanup_v2;
    }

    TEMBEAM_WEIGHTED_POINT_CUDA_V2_CHECK(cudaMemcpy(
        &host_any_failure, device_any_failure, sizeof(host_any_failure),
        cudaMemcpyDeviceToHost));
    info->failure_flag_download_count = 1;
    if (host_any_failure != 0U) {
        if (host_any_failure != 1U) {
            status = cudaErrorInvalidValue;
            goto cleanup_v2;
        }
        host_candidates = new (std::nothrow)
            TembeamCoulombFailureCandidateV1[marker_count];
        if (host_candidates == nullptr) {
            status = cudaErrorMemoryAllocation;
            goto cleanup_v2;
        }
        TEMBEAM_WEIGHTED_POINT_CUDA_V2_CHECK(cudaMemcpy(
            host_candidates, device_candidates, candidate_bytes,
            cudaMemcpyDeviceToHost));
        info->failure_candidate_download_count = 1;
        info->failure_candidate_download_bytes =
            static_cast<std::uint64_t>(candidate_bytes);
        if (!reduce_failure_candidates(
                host_candidates, marker_count, &info->failure)) {
            status = cudaErrorInvalidValue;
        }
        goto cleanup_v2;
    }

    TEMBEAM_WEIGHTED_POINT_CUDA_V2_CHECK(cudaMemcpy(
        terminal_state, device_x, state_bytes, cudaMemcpyDeviceToHost));
    std::memcpy(host_x, terminal_state, scalar_bytes);
    std::memcpy(host_y, terminal_state + marker_count, scalar_bytes);
    std::memcpy(host_z, terminal_state + 2 * marker_count, scalar_bytes);
    std::memcpy(host_px, terminal_state + 3 * marker_count, scalar_bytes);
    std::memcpy(host_py, terminal_state + 4 * marker_count, scalar_bytes);
    std::memcpy(host_pz, terminal_state + 5 * marker_count, scalar_bytes);
    info->state_download_count = 1;

cleanup_v2:
    if (device_any_failure != nullptr) cudaFree(device_any_failure);
    if (device_candidates != nullptr) cudaFree(device_candidates);
    if (device_arena != nullptr) cudaFree(device_arena);
    delete[] host_candidates;
    delete[] terminal_state;
#undef TEMBEAM_WEIGHTED_POINT_CUDA_V2_CHECK
    return static_cast<int>(status);
}

}  // namespace

extern "C" int tembeam_cuda_run_weighted_point_coulomb_v1_f64(
    int device_index,
    std::size_t marker_count,
    double* host_x,
    double* host_y,
    double* host_z,
    double* host_px,
    double* host_py,
    double* host_pz,
    const double* host_weights,
    double base_charge_c,
    double base_mass_kg,
    double dt_s,
    std::uint64_t step_count,
    double epsilon_m,
    WeightedPointCoulombCudaInfoV1* info) {
    return run_weighted_point_coulomb_v1(
        device_index,
        marker_count,
        host_x,
        host_y,
        host_z,
        host_px,
        host_py,
        host_pz,
        host_weights,
        base_charge_c,
        base_mass_kg,
        dt_s,
        step_count,
        epsilon_m,
        info);
}

extern "C" int tembeam_cuda_run_weighted_point_coulomb_v1_f32(
    int device_index,
    std::size_t marker_count,
    float* host_x,
    float* host_y,
    float* host_z,
    float* host_px,
    float* host_py,
    float* host_pz,
    const float* host_weights,
    double base_charge_c,
    double base_mass_kg,
    double dt_s,
    std::uint64_t step_count,
    double epsilon_m,
    WeightedPointCoulombCudaInfoV1* info) {
    return run_weighted_point_coulomb_v1(
        device_index,
        marker_count,
        host_x,
        host_y,
        host_z,
        host_px,
        host_py,
        host_pz,
        host_weights,
        base_charge_c,
        base_mass_kg,
        dt_s,
        step_count,
        epsilon_m,
        info);
}

extern "C" int tembeam_cuda_run_weighted_point_coulomb_v2_f64(
    int device_index, std::uint64_t marker_count, double* host_x,
    double* host_y, double* host_z, double* host_px, double* host_py,
    double* host_pz, const double* host_weights, double base_charge_c,
    double base_mass_kg, double dt_s, std::uint64_t step_count,
    double epsilon_m, WeightedPointCoulombCudaInfoV2* info) {
    return run_weighted_point_coulomb_v2(
        device_index, marker_count, host_x, host_y, host_z, host_px, host_py,
        host_pz, host_weights, base_charge_c, base_mass_kg, dt_s, step_count,
        epsilon_m, info);
}

extern "C" int tembeam_cuda_run_weighted_point_coulomb_v2_f32(
    int device_index, std::uint64_t marker_count, float* host_x,
    float* host_y, float* host_z, float* host_px, float* host_py,
    float* host_pz, const float* host_weights, double base_charge_c,
    double base_mass_kg, double dt_s, std::uint64_t step_count,
    double epsilon_m, WeightedPointCoulombCudaInfoV2* info) {
    return run_weighted_point_coulomb_v2(
        device_index, marker_count, host_x, host_y, host_z, host_px, host_py,
        host_pz, host_weights, base_charge_c, base_mass_kg, dt_s, step_count,
        epsilon_m, info);
}
