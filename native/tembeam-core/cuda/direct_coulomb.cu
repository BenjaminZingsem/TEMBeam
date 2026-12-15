#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>

#include "coulomb_failure_record.cuh"
#include "direct_coulomb_static_contract.cuh"

namespace {

constexpr double SPEED_OF_LIGHT_M_PER_S = 299792458.0;
constexpr double COULOMB_CONSTANT_N_M2_PER_C2 = 8.9875517923e9;
constexpr unsigned int THREADS_PER_BLOCK = 128;
constexpr std::size_t MAX_PARTICLES = 4096;
constexpr unsigned long long FAILURE_NONE =
    std::numeric_limits<unsigned long long>::max();
constexpr unsigned int FAILURE_INDEX_BITS = 12;
constexpr unsigned int FAILURE_STAGE_BITS = 2;
constexpr unsigned int FAILURE_PAIR_BITS = 2 * FAILURE_INDEX_BITS;
constexpr unsigned int FAILURE_STEP_SHIFT =
    FAILURE_STAGE_BITS + FAILURE_PAIR_BITS;
constexpr unsigned int FAILURE_STAGE_SHIFT = FAILURE_PAIR_BITS;
constexpr unsigned int FAILURE_INDEX_MASK = (1u << FAILURE_INDEX_BITS) - 1u;

enum FailureStage : unsigned int {
    FAILURE_INITIAL_FORCE = 0,
    FAILURE_KICK_DRIFT = 1,
    FAILURE_UPDATED_FORCE = 2,
    FAILURE_FINAL_KICK = 3,
};

struct DirectCoulombCudaInfoV1 {
    std::uint64_t contract_version;
    std::uint64_t state_upload_count;
    std::uint64_t state_download_count;
    std::uint64_t force_evaluation_count;
    std::uint64_t kernel_launch_count;
    std::uint64_t resident_state_bytes;
    std::uint64_t resident_force_bytes;
    std::uint64_t failure_key;
};

struct DirectCoulombCudaInfoV2 {
    std::uint64_t contract_version;
    std::uint64_t state_upload_count;
    std::uint64_t state_download_count;
    std::uint64_t force_evaluation_count;
    std::uint64_t kernel_launch_count;
    std::uint64_t resident_state_bytes;
    std::uint64_t resident_force_bytes;
    std::uint64_t failure_key;
    std::uint64_t diagnostic_download_count;
    std::uint64_t resident_diagnostic_bytes;
    double minimum_pair_separation_m;
};

struct DirectCoulombCudaInfoV3 {
    std::uint64_t contract_version;
    std::uint64_t state_upload_count;
    std::uint64_t state_download_count;
    TembeamCudaU128V1 force_evaluation_count;
    TembeamCudaU128V1 kernel_launch_count;
    std::uint64_t resident_state_bytes;
    std::uint64_t resident_force_bytes;
    TembeamCoulombFailureRecordV1 failure;
    std::uint64_t diagnostic_download_count;
    std::uint64_t resident_diagnostic_bytes;
    std::uint64_t resident_failure_bytes;
    std::uint64_t failure_flag_download_count;
    std::uint64_t failure_candidate_download_count;
    std::uint64_t failure_candidate_download_bytes;
    double minimum_pair_separation_m;
};

static_assert(sizeof(DirectCoulombCudaInfoV1) == 64,
              "direct Coulomb CUDA info v1 ABI size changed");
static_assert(alignof(DirectCoulombCudaInfoV1) == 8,
              "direct Coulomb CUDA info v1 ABI alignment changed");
static_assert(sizeof(DirectCoulombCudaInfoV2) == 88,
              "direct Coulomb CUDA info v2 ABI size changed");
static_assert(alignof(DirectCoulombCudaInfoV2) == 8,
              "direct Coulomb CUDA info v2 ABI alignment changed");
static_assert(sizeof(DirectCoulombCudaInfoV3) == 160,
              "direct Coulomb CUDA info v3 ABI size changed");
static_assert(alignof(DirectCoulombCudaInfoV3) == 8,
              "direct Coulomb CUDA info v3 ABI alignment changed");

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
    TembeamCoulombFailureCandidateV1& current = candidates[first_index];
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
    const Real speed_of_light = static_cast<Real>(SPEED_OF_LIGHT_M_PER_S);
    const Real mass_times_c = mass_kg * speed_of_light;
    const Real scaled_x = px / mass_times_c;
    const Real scaled_y = py / mass_times_c;
    const Real scaled_z = pz / mass_times_c;
    const Real scaled_norm = hypot(hypot(scaled_x, scaled_y), scaled_z);
    return hypot(static_cast<Real>(1), scaled_norm);
}

template <typename Real, bool TrackMinimum>
__global__ void direct_coulomb_force(
    const Real* __restrict__ x,
    const Real* __restrict__ y,
    const Real* __restrict__ z,
    Real* __restrict__ force_x,
    Real* __restrict__ force_y,
    Real* __restrict__ force_z,
    std::size_t particle_count,
    Real coulomb_charge_squared,
    Real epsilon_m,
    std::uint64_t step_index,
    unsigned int failure_stage,
    unsigned long long* failure_key,
    const unsigned long long* external_failure_key,
    unsigned long long* coupled_failure_step,
    unsigned long long* minimum_pair_separation_key) {
    __shared__ Real tile_x[THREADS_PER_BLOCK];
    __shared__ Real tile_y[THREADS_PER_BLOCK];
    __shared__ Real tile_z[THREADS_PER_BLOCK];

    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    // A failure flag can change while other blocks in this launch are still
    // entering the kernel. Never branch around the barriers on that flag.
    // The external flag is written only by an earlier stream-ordered kernel,
    // so it may gate arithmetic and publication while every lane still walks
    // the complete barrier path. The direct flag is deliberately not used as
    // a computation gate: this preserves the standalone kernel's deterministic
    // failure selection when one block discovers a bad pair before another.
    const bool external_clear =
        external_failure_key == nullptr ||
        *external_failure_key == FAILURE_NONE;
    if (!external_clear && coupled_failure_step != nullptr && index == 0) {
        atomicMin(coupled_failure_step,
                  static_cast<unsigned long long>(
                      step_index == 0 ? 0 : step_index - 1));
    }
    const bool active = index < particle_count;
    const Real local_x = active ? x[index] : static_cast<Real>(0);
    const Real local_y = active ? y[index] : static_cast<Real>(0);
    const Real local_z = active ? z[index] : static_cast<Real>(0);
    Real accumulated_x = static_cast<Real>(0);
    Real accumulated_y = static_cast<Real>(0);
    Real accumulated_z = static_cast<Real>(0);
    double local_minimum_separation =
        __longlong_as_double(0x7ff0000000000000LL);

    // Every thread traverses source indices in exactly ascending global order.
    // Inactive lanes still participate in both barriers.
    for (std::size_t tile_begin = 0; tile_begin < particle_count;
         tile_begin += THREADS_PER_BLOCK) {
        const std::size_t source_index = tile_begin + threadIdx.x;
        if (source_index < particle_count) {
            tile_x[threadIdx.x] = x[source_index];
            tile_y[threadIdx.x] = y[source_index];
            tile_z[threadIdx.x] = z[source_index];
        }
        __syncthreads();

        const std::size_t tile_count =
            particle_count - tile_begin < THREADS_PER_BLOCK
            ? particle_count - tile_begin
            : THREADS_PER_BLOCK;
        if (active && external_clear) {
            for (std::size_t tile_offset = 0; tile_offset < tile_count;
                 ++tile_offset) {
                const std::size_t other_index = tile_begin + tile_offset;
                if (other_index == index) {
                    continue;
                }
                const Real dx = local_x - tile_x[tile_offset];
                const Real dy = local_y - tile_y[tile_offset];
                const Real dz = local_z - tile_z[tile_offset];
                const Real radius = hypot(hypot(dx, dy), dz);
                const Real softened_radius = hypot(radius, epsilon_m);
                if (!isfinite(radius) || !isfinite(softened_radius) ||
                    !(softened_radius > static_cast<Real>(0))) {
                    atomicMin(
                        failure_key,
                        encode_failure_key(
                            step_index,
                            failure_stage,
                            static_cast<unsigned int>(index),
                            static_cast<unsigned int>(other_index)));
                    continue;
                }
                if (TrackMinimum) {
                    local_minimum_separation = fmin(
                        local_minimum_separation,
                        static_cast<double>(radius));
                }
                // Keep the inverse-square radial magnitude representable
                // before applying the bounded direction component. Forming
                // inverse-radius cubed first can underflow an otherwise
                // representable FP64 force to zero.
                const Real radial_scale =
                    (coulomb_charge_squared / softened_radius) / softened_radius;
                const Real contribution_x = radial_scale * (dx / softened_radius);
                const Real contribution_y = radial_scale * (dy / softened_radius);
                const Real contribution_z = radial_scale * (dz / softened_radius);
                if (!isfinite(radial_scale) || !isfinite(contribution_x) ||
                    !isfinite(contribution_y) || !isfinite(contribution_z)) {
                    atomicMin(
                        failure_key,
                        encode_failure_key(
                            step_index,
                            failure_stage,
                            static_cast<unsigned int>(index),
                            static_cast<unsigned int>(other_index)));
                    continue;
                }
                accumulated_x += contribution_x;
                accumulated_y += contribution_y;
                accumulated_z += contribution_z;
            }
        }
        __syncthreads();
    }

    if (!active || !external_clear) {
        return;
    }
    if (!isfinite(accumulated_x) || !isfinite(accumulated_y) ||
        !isfinite(accumulated_z)) {
        atomicMin(
            failure_key,
            encode_failure_key(
                step_index,
                failure_stage,
                static_cast<unsigned int>(index),
                static_cast<unsigned int>(index)));
    }
    if (TrackMinimum && particle_count > 1 &&
        isfinite(local_minimum_separation) &&
        local_minimum_separation >= 0.0) {
        atomicMin(
            minimum_pair_separation_key,
            static_cast<unsigned long long>(
                __double_as_longlong(local_minimum_separation)));
    }
    force_x[index] = accumulated_x;
    force_y[index] = accumulated_y;
    force_z[index] = accumulated_z;
}

template <typename Real>
__global__ void direct_coulomb_kick_drift_v1(
    Real* __restrict__ x,
    Real* __restrict__ y,
    Real* __restrict__ z,
    Real* __restrict__ px,
    Real* __restrict__ py,
    Real* __restrict__ pz,
    const Real* __restrict__ force_x,
    const Real* __restrict__ force_y,
    const Real* __restrict__ force_z,
    std::size_t particle_count,
    Real mass_kg,
    Real dt_s,
    std::uint64_t step_index,
    unsigned long long* failure_key) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= particle_count || *failure_key != FAILURE_NONE) {
        return;
    }
    const Real half_dt = static_cast<Real>(0.5) * dt_s;
    const Real next_px = px[index] + half_dt * force_x[index];
    const Real next_py = py[index] + half_dt * force_y[index];
    const Real next_pz = pz[index] + half_dt * force_z[index];
    const Real gamma = gamma_from_momentum(next_px, next_py, next_pz, mass_kg);
    const Real inverse_relativistic_mass =
        static_cast<Real>(1) / (gamma * mass_kg);
    const Real next_x = x[index] + dt_s * next_px * inverse_relativistic_mass;
    const Real next_y = y[index] + dt_s * next_py * inverse_relativistic_mass;
    const Real next_z = z[index] + dt_s * next_pz * inverse_relativistic_mass;
    if (!isfinite(next_x) || !isfinite(next_y) || !isfinite(next_z) ||
        !isfinite(next_px) || !isfinite(next_py) || !isfinite(next_pz) ||
        !isfinite(gamma) || !(gamma >= static_cast<Real>(1))) {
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
__global__ void direct_coulomb_final_kick_v1(
    Real* __restrict__ px,
    Real* __restrict__ py,
    Real* __restrict__ pz,
    const Real* __restrict__ force_x,
    const Real* __restrict__ force_y,
    const Real* __restrict__ force_z,
    std::size_t particle_count,
    Real dt_s,
    std::uint64_t step_index,
    unsigned long long* failure_key,
    const unsigned long long* external_failure_key) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= particle_count || *failure_key != FAILURE_NONE ||
        (external_failure_key != nullptr &&
         *external_failure_key != FAILURE_NONE)) {
        return;
    }
    const Real half_dt = static_cast<Real>(0.5) * dt_s;
    const Real next_px = px[index] + half_dt * force_x[index];
    const Real next_py = py[index] + half_dt * force_y[index];
    const Real next_pz = pz[index] + half_dt * force_z[index];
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
__global__ void direct_coulomb_force_v3(
    const Real* __restrict__ x, const Real* __restrict__ y,
    const Real* __restrict__ z, Real* __restrict__ force_x,
    Real* __restrict__ force_y, Real* __restrict__ force_z,
    std::size_t particle_count, Real coulomb_charge_squared, Real epsilon_m,
    std::uint64_t step_index, unsigned int failure_stage,
    TembeamCoulombFailureCandidateV1* failure_candidates,
    unsigned int* any_failure,
    unsigned long long* minimum_pair_separation_key) {
    __shared__ Real tile_x[THREADS_PER_BLOCK];
    __shared__ Real tile_y[THREADS_PER_BLOCK];
    __shared__ Real tile_z[THREADS_PER_BLOCK];

    const std::size_t lane = threadIdx.x;
    std::size_t target_begin =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x;
    const std::size_t target_stride =
        static_cast<std::size_t>(gridDim.x) * blockDim.x;
    while (target_begin < particle_count) {
        const bool active = lane < particle_count - target_begin;
        const std::size_t index = active ? target_begin + lane : 0;
        const Real local_x = active ? x[index] : static_cast<Real>(0);
        const Real local_y = active ? y[index] : static_cast<Real>(0);
        const Real local_z = active ? z[index] : static_cast<Real>(0);
        Real accumulated_x = static_cast<Real>(0);
        Real accumulated_y = static_cast<Real>(0);
        Real accumulated_z = static_cast<Real>(0);
        double local_minimum_separation =
            __longlong_as_double(0x7ff0000000000000LL);
        bool local_failure = false;
        std::uint64_t local_second = 0;

        std::size_t tile_begin = 0;
        while (tile_begin < particle_count) {
            const bool source_active = lane < particle_count - tile_begin;
            const std::size_t source_index =
                source_active ? tile_begin + lane : 0;
            if (source_active) {
                tile_x[lane] = x[source_index];
                tile_y[lane] = y[source_index];
                tile_z[lane] = z[source_index];
            }
            __syncthreads();

            const std::size_t remaining = particle_count - tile_begin;
            const std::size_t tile_count =
                remaining < THREADS_PER_BLOCK ? remaining : THREADS_PER_BLOCK;
            if (active) {
                for (std::size_t offset = 0; offset < tile_count; ++offset) {
                    const std::size_t other_index = tile_begin + offset;
                    if (other_index == index) continue;
                    const Real dx = local_x - tile_x[offset];
                    const Real dy = local_y - tile_y[offset];
                    const Real dz = local_z - tile_z[offset];
                    const Real radius = hypot(hypot(dx, dy), dz);
                    const Real softened_radius = hypot(radius, epsilon_m);
                    if (!isfinite(radius) || !isfinite(softened_radius) ||
                        !(softened_radius > static_cast<Real>(0))) {
                        retain_local_failure(
                            &local_failure, &local_second,
                            static_cast<std::uint64_t>(other_index));
                        continue;
                    }
                    local_minimum_separation = fmin(
                        local_minimum_separation, static_cast<double>(radius));
                    const Real radial_scale =
                        (coulomb_charge_squared / softened_radius) /
                        softened_radius;
                    const Real contribution_x =
                        radial_scale * (dx / softened_radius);
                    const Real contribution_y =
                        radial_scale * (dy / softened_radius);
                    const Real contribution_z =
                        radial_scale * (dz / softened_radius);
                    if (!isfinite(radial_scale) || !isfinite(contribution_x) ||
                        !isfinite(contribution_y) || !isfinite(contribution_z)) {
                        retain_local_failure(
                            &local_failure, &local_second,
                            static_cast<std::uint64_t>(other_index));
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
            if (particle_count > 1 && isfinite(local_minimum_separation) &&
                local_minimum_separation >= 0.0) {
                atomicMin(
                    minimum_pair_separation_key,
                    static_cast<unsigned long long>(
                        __double_as_longlong(local_minimum_separation)));
            }
            force_x[index] = accumulated_x;
            force_y[index] = accumulated_y;
            force_z[index] = accumulated_z;
        }
        __syncthreads();
        if (particle_count - target_begin <= target_stride) break;
        target_begin += target_stride;
    }
}

template <typename Real>
__global__ void direct_coulomb_kick_drift_v3(
    Real* __restrict__ x, Real* __restrict__ y, Real* __restrict__ z,
    Real* __restrict__ px, Real* __restrict__ py, Real* __restrict__ pz,
    const Real* __restrict__ force_x, const Real* __restrict__ force_y,
    const Real* __restrict__ force_z, std::size_t particle_count,
    Real mass_kg, Real dt_s, std::uint64_t step_index,
    TembeamCoulombFailureCandidateV1* failure_candidates,
    unsigned int* any_failure) {
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * blockDim.x;
    std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    while (index < particle_count) {
        const Real half_dt = static_cast<Real>(0.5) * dt_s;
        const Real next_px = px[index] + half_dt * force_x[index];
        const Real next_py = py[index] + half_dt * force_y[index];
        const Real next_pz = pz[index] + half_dt * force_z[index];
        const Real gamma = gamma_from_momentum(next_px, next_py, next_pz, mass_kg);
        const Real inverse_relativistic_mass =
            static_cast<Real>(1) / (gamma * mass_kg);
        const Real next_x = x[index] + dt_s * next_px * inverse_relativistic_mass;
        const Real next_y = y[index] + dt_s * next_py * inverse_relativistic_mass;
        const Real next_z = z[index] + dt_s * next_pz * inverse_relativistic_mass;
        if (!isfinite(next_x) || !isfinite(next_y) || !isfinite(next_z) ||
            !isfinite(next_px) || !isfinite(next_py) || !isfinite(next_pz) ||
            !isfinite(gamma) || !(gamma >= static_cast<Real>(1))) {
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
        if (particle_count - index <= stride) break;
        index += stride;
    }
}

template <typename Real>
__global__ void direct_coulomb_final_kick_v3(
    Real* __restrict__ px, Real* __restrict__ py, Real* __restrict__ pz,
    const Real* __restrict__ force_x, const Real* __restrict__ force_y,
    const Real* __restrict__ force_z, std::size_t particle_count, Real dt_s,
    std::uint64_t step_index,
    TembeamCoulombFailureCandidateV1* failure_candidates,
    unsigned int* any_failure) {
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * blockDim.x;
    std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    while (index < particle_count) {
        const Real half_dt = static_cast<Real>(0.5) * dt_s;
        const Real next_px = px[index] + half_dt * force_x[index];
        const Real next_py = py[index] + half_dt * force_y[index];
        const Real next_pz = pz[index] + half_dt * force_z[index];
        if (!isfinite(next_px) || !isfinite(next_py) || !isfinite(next_pz)) {
            publish_full_width_failure(
                failure_candidates, any_failure, index, step_index,
                FAILURE_FINAL_KICK, static_cast<std::uint64_t>(index));
        } else {
            px[index] = next_px;
            py[index] = next_py;
            pz[index] = next_pz;
        }
        if (particle_count - index <= stride) break;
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
    std::size_t particle_count, TembeamCoulombFailureRecordV1* result) {
    *result = TembeamCoulombFailureRecordV1{};
    for (std::size_t first = 0; first < particle_count; ++first) {
        const auto& candidate = candidates[first];
        if (candidate.present == 0U) {
            if (candidate.stage != 0U || candidate.step_index != 0U ||
                candidate.second_index != 0U) {
                return false;
            }
            continue;
        }
        if (candidate.present != 1U || candidate.stage > FAILURE_FINAL_KICK ||
            candidate.second_index >= particle_count) {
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
int run_direct_coulomb_v1(
    int device_index,
    std::size_t particle_count,
    Real* host_x,
    Real* host_y,
    Real* host_z,
    Real* host_px,
    Real* host_py,
    Real* host_pz,
    double charge_c,
    double mass_kg,
    double dt_s,
    std::uint64_t step_count,
    double epsilon_m,
    DirectCoulombCudaInfoV1* info) {
    if (info == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    *info = DirectCoulombCudaInfoV1{};
    info->contract_version = 1;
    info->failure_key = FAILURE_NONE;
    if (particle_count == 0 || particle_count > MAX_PARTICLES ||
        host_x == nullptr || host_y == nullptr || host_z == nullptr ||
        host_px == nullptr || host_py == nullptr || host_pz == nullptr ||
        step_count == 0 || step_count >= (std::uint64_t{1} << 38) ||
        !std::isfinite(charge_c) || charge_c == 0.0 ||
        !std::isfinite(mass_kg) || mass_kg <= 0.0 ||
        !std::isfinite(dt_s) || dt_s <= 0.0 ||
        !std::isfinite(epsilon_m) || epsilon_m < 0.0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    for (std::size_t index = 0; index < particle_count; ++index) {
        if (!finite_scalar(host_x[index]) || !finite_scalar(host_y[index]) ||
            !finite_scalar(host_z[index]) || !finite_scalar(host_px[index]) ||
            !finite_scalar(host_py[index]) || !finite_scalar(host_pz[index])) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
    }

    const Real executed_mass = static_cast<Real>(mass_kg);
    const Real executed_dt = static_cast<Real>(dt_s);
    const Real executed_epsilon = static_cast<Real>(epsilon_m);
    const Real executed_charge = static_cast<Real>(charge_c);
    // This order keeps the electron-charge FP32 product representable while
    // still performing the complete physical prefactor calculation in the
    // selected arithmetic contract.
    const Real coulomb_charge_squared =
        (static_cast<Real>(COULOMB_CONSTANT_N_M2_PER_C2) * executed_charge) *
        executed_charge;
    if (!finite_scalar(executed_mass) || !(executed_mass > static_cast<Real>(0)) ||
        !finite_scalar(executed_dt) || !(executed_dt > static_cast<Real>(0)) ||
        !finite_scalar(executed_charge) || executed_charge == static_cast<Real>(0) ||
        (epsilon_m > 0.0 && !(executed_epsilon > static_cast<Real>(0))) ||
        (epsilon_m > 0.0 && !(executed_epsilon > static_cast<Real>(0))) ||
        !finite_scalar(coulomb_charge_squared) ||
        !(coulomb_charge_squared > static_cast<Real>(0)) ||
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
    const std::size_t scalar_bytes = particle_count * sizeof(Real);
    const std::size_t arena_bytes = 9 * scalar_bytes;
    Real* device_x = nullptr;
    Real* device_y = nullptr;
    Real* device_z = nullptr;
    Real* device_px = nullptr;
    Real* device_py = nullptr;
    Real* device_pz = nullptr;
    Real* device_force_x = nullptr;
    Real* device_force_y = nullptr;
    Real* device_force_z = nullptr;

#define TEMBEAM_DIRECT_COULOMB_CUDA_CHECK(operation) \
    do {                                               \
        status = (operation);                          \
        if (status != cudaSuccess) goto cleanup;       \
    } while (false)

    TEMBEAM_DIRECT_COULOMB_CUDA_CHECK(cudaMalloc(&device_arena, arena_bytes));
    TEMBEAM_DIRECT_COULOMB_CUDA_CHECK(
        cudaMalloc(&device_failure_key, sizeof(unsigned long long)));
    device_x = device_arena;
    device_y = device_x + particle_count;
    device_z = device_y + particle_count;
    device_px = device_z + particle_count;
    device_py = device_px + particle_count;
    device_pz = device_py + particle_count;
    device_force_x = device_pz + particle_count;
    device_force_y = device_force_x + particle_count;
    device_force_z = device_force_y + particle_count;
    TEMBEAM_DIRECT_COULOMB_CUDA_CHECK(
        cudaMemcpy(device_x, host_x, scalar_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_DIRECT_COULOMB_CUDA_CHECK(
        cudaMemcpy(device_y, host_y, scalar_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_DIRECT_COULOMB_CUDA_CHECK(
        cudaMemcpy(device_z, host_z, scalar_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_DIRECT_COULOMB_CUDA_CHECK(
        cudaMemcpy(device_px, host_px, scalar_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_DIRECT_COULOMB_CUDA_CHECK(
        cudaMemcpy(device_py, host_py, scalar_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_DIRECT_COULOMB_CUDA_CHECK(
        cudaMemcpy(device_pz, host_pz, scalar_bytes, cudaMemcpyHostToDevice));
    info->state_upload_count = 1;
    info->resident_state_bytes = static_cast<std::uint64_t>(6 * scalar_bytes);
    info->resident_force_bytes = static_cast<std::uint64_t>(3 * scalar_bytes);
    TEMBEAM_DIRECT_COULOMB_CUDA_CHECK(cudaMemcpy(
        device_failure_key,
        &info->failure_key,
        sizeof(unsigned long long),
        cudaMemcpyHostToDevice));

    {
        const unsigned int block_count = static_cast<unsigned int>(
            (particle_count + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK);
        direct_coulomb_force<Real, false><<<block_count, THREADS_PER_BLOCK>>>(
            device_x,
            device_y,
            device_z,
            device_force_x,
            device_force_y,
            device_force_z,
            particle_count,
            coulomb_charge_squared,
            executed_epsilon,
            0,
            FAILURE_INITIAL_FORCE,
            device_failure_key,
            nullptr,
            nullptr,
            nullptr);
        status = cudaGetLastError();
        if (status != cudaSuccess) goto cleanup;
        info->force_evaluation_count = 1;
        info->kernel_launch_count = 1;

        for (std::uint64_t step = 0; step < step_count; ++step) {
            direct_coulomb_kick_drift_v1<Real><<<block_count, THREADS_PER_BLOCK>>>(
                device_x,
                device_y,
                device_z,
                device_px,
                device_py,
                device_pz,
                device_force_x,
                device_force_y,
                device_force_z,
                particle_count,
                executed_mass,
                executed_dt,
                step + 1,
                device_failure_key);
            status = cudaGetLastError();
            if (status != cudaSuccess) goto cleanup;
            direct_coulomb_force<Real, false><<<block_count, THREADS_PER_BLOCK>>>(
                device_x,
                device_y,
                device_z,
                device_force_x,
                device_force_y,
                device_force_z,
                particle_count,
                coulomb_charge_squared,
                executed_epsilon,
                step + 1,
                FAILURE_UPDATED_FORCE,
                device_failure_key,
                nullptr,
                nullptr,
                nullptr);
            status = cudaGetLastError();
            if (status != cudaSuccess) goto cleanup;
            direct_coulomb_final_kick_v1<Real><<<block_count, THREADS_PER_BLOCK>>>(
                device_px,
                device_py,
                device_pz,
                device_force_x,
                device_force_y,
                device_force_z,
                particle_count,
                executed_dt,
                step,
                device_failure_key,
                nullptr);
            status = cudaGetLastError();
            if (status != cudaSuccess) goto cleanup;
            ++info->force_evaluation_count;
            info->kernel_launch_count += 3;
        }
    }

    TEMBEAM_DIRECT_COULOMB_CUDA_CHECK(cudaMemcpy(
        &info->failure_key,
        device_failure_key,
        sizeof(unsigned long long),
        cudaMemcpyDeviceToHost));
    if (info->failure_key != FAILURE_NONE) {
        goto cleanup;
    }
    TEMBEAM_DIRECT_COULOMB_CUDA_CHECK(
        cudaMemcpy(host_x, device_x, scalar_bytes, cudaMemcpyDeviceToHost));
    TEMBEAM_DIRECT_COULOMB_CUDA_CHECK(
        cudaMemcpy(host_y, device_y, scalar_bytes, cudaMemcpyDeviceToHost));
    TEMBEAM_DIRECT_COULOMB_CUDA_CHECK(
        cudaMemcpy(host_z, device_z, scalar_bytes, cudaMemcpyDeviceToHost));
    TEMBEAM_DIRECT_COULOMB_CUDA_CHECK(
        cudaMemcpy(host_px, device_px, scalar_bytes, cudaMemcpyDeviceToHost));
    TEMBEAM_DIRECT_COULOMB_CUDA_CHECK(
        cudaMemcpy(host_py, device_py, scalar_bytes, cudaMemcpyDeviceToHost));
    TEMBEAM_DIRECT_COULOMB_CUDA_CHECK(
        cudaMemcpy(host_pz, device_pz, scalar_bytes, cudaMemcpyDeviceToHost));
    info->state_download_count = 1;

cleanup:
    // Preserve the first CUDA or physics failure. Cleanup never publishes state.
    if (device_failure_key != nullptr) cudaFree(device_failure_key);
    if (device_arena != nullptr) cudaFree(device_arena);
#undef TEMBEAM_DIRECT_COULOMB_CUDA_CHECK
    return static_cast<int>(status);
}

template <typename Real>
int run_direct_coulomb_v2(
    int device_index,
    std::size_t particle_count,
    Real* host_x,
    Real* host_y,
    Real* host_z,
    Real* host_px,
    Real* host_py,
    Real* host_pz,
    double charge_c,
    double mass_kg,
    double dt_s,
    std::uint64_t step_count,
    double epsilon_m,
    DirectCoulombCudaInfoV2* info) {
    if (info == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    *info = DirectCoulombCudaInfoV2{};
    info->contract_version = 2;
    info->failure_key = FAILURE_NONE;
    info->minimum_pair_separation_m =
        std::numeric_limits<double>::infinity();
    if (particle_count == 0 || particle_count > MAX_PARTICLES ||
        host_x == nullptr || host_y == nullptr || host_z == nullptr ||
        host_px == nullptr || host_py == nullptr || host_pz == nullptr ||
        step_count == 0 || step_count >= (std::uint64_t{1} << 38) ||
        !std::isfinite(charge_c) || charge_c == 0.0 ||
        !std::isfinite(mass_kg) || mass_kg <= 0.0 ||
        !std::isfinite(dt_s) || dt_s <= 0.0 ||
        !std::isfinite(epsilon_m) || epsilon_m < 0.0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    for (std::size_t index = 0; index < particle_count; ++index) {
        if (!finite_scalar(host_x[index]) || !finite_scalar(host_y[index]) ||
            !finite_scalar(host_z[index]) || !finite_scalar(host_px[index]) ||
            !finite_scalar(host_py[index]) || !finite_scalar(host_pz[index])) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
    }

    const Real executed_mass = static_cast<Real>(mass_kg);
    const Real executed_dt = static_cast<Real>(dt_s);
    const Real executed_epsilon = static_cast<Real>(epsilon_m);
    const Real executed_charge = static_cast<Real>(charge_c);
    const Real coulomb_charge_squared =
        (static_cast<Real>(COULOMB_CONSTANT_N_M2_PER_C2) * executed_charge) *
        executed_charge;
    if (!finite_scalar(executed_mass) || !(executed_mass > static_cast<Real>(0)) ||
        !finite_scalar(executed_dt) || !(executed_dt > static_cast<Real>(0)) ||
        !finite_scalar(executed_charge) || executed_charge == static_cast<Real>(0) ||
        (epsilon_m > 0.0 && !(executed_epsilon > static_cast<Real>(0))) ||
        (epsilon_m > 0.0 && !(executed_epsilon > static_cast<Real>(0))) ||
        !finite_scalar(coulomb_charge_squared) ||
        !(coulomb_charge_squared > static_cast<Real>(0)) ||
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
    unsigned long long* device_minimum_separation_key = nullptr;
    Real* terminal_state = nullptr;
    const std::size_t scalar_bytes = particle_count * sizeof(Real);
    const std::size_t state_bytes = 6 * scalar_bytes;
    const std::size_t arena_bytes = 9 * scalar_bytes;
    Real* device_x = nullptr;
    Real* device_y = nullptr;
    Real* device_z = nullptr;
    Real* device_px = nullptr;
    Real* device_py = nullptr;
    Real* device_pz = nullptr;
    Real* device_force_x = nullptr;
    Real* device_force_y = nullptr;
    Real* device_force_z = nullptr;
    unsigned long long minimum_separation_key = FAILURE_NONE;

#define TEMBEAM_DIRECT_COULOMB_CUDA_V2_CHECK(operation) \
    do {                                                  \
        status = (operation);                             \
        if (status != cudaSuccess) goto cleanup_v2;       \
    } while (false)

    terminal_state = new (std::nothrow) Real[6 * particle_count];
    if (terminal_state == nullptr) {
        status = cudaErrorMemoryAllocation;
        goto cleanup_v2;
    }
    TEMBEAM_DIRECT_COULOMB_CUDA_V2_CHECK(cudaMalloc(&device_arena, arena_bytes));
    TEMBEAM_DIRECT_COULOMB_CUDA_V2_CHECK(
        cudaMalloc(&device_failure_key, sizeof(unsigned long long)));
    TEMBEAM_DIRECT_COULOMB_CUDA_V2_CHECK(
        cudaMalloc(&device_minimum_separation_key, sizeof(unsigned long long)));
    device_x = device_arena;
    device_y = device_x + particle_count;
    device_z = device_y + particle_count;
    device_px = device_z + particle_count;
    device_py = device_px + particle_count;
    device_pz = device_py + particle_count;
    device_force_x = device_pz + particle_count;
    device_force_y = device_force_x + particle_count;
    device_force_z = device_force_y + particle_count;
    TEMBEAM_DIRECT_COULOMB_CUDA_V2_CHECK(
        cudaMemcpy(device_x, host_x, scalar_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_DIRECT_COULOMB_CUDA_V2_CHECK(
        cudaMemcpy(device_y, host_y, scalar_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_DIRECT_COULOMB_CUDA_V2_CHECK(
        cudaMemcpy(device_z, host_z, scalar_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_DIRECT_COULOMB_CUDA_V2_CHECK(
        cudaMemcpy(device_px, host_px, scalar_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_DIRECT_COULOMB_CUDA_V2_CHECK(
        cudaMemcpy(device_py, host_py, scalar_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_DIRECT_COULOMB_CUDA_V2_CHECK(
        cudaMemcpy(device_pz, host_pz, scalar_bytes, cudaMemcpyHostToDevice));
    info->state_upload_count = 1;
    info->resident_state_bytes = static_cast<std::uint64_t>(state_bytes);
    info->resident_force_bytes = static_cast<std::uint64_t>(3 * scalar_bytes);
    info->resident_diagnostic_bytes = sizeof(unsigned long long);
    TEMBEAM_DIRECT_COULOMB_CUDA_V2_CHECK(cudaMemcpy(
        device_failure_key,
        &info->failure_key,
        sizeof(unsigned long long),
        cudaMemcpyHostToDevice));
    TEMBEAM_DIRECT_COULOMB_CUDA_V2_CHECK(cudaMemcpy(
        device_minimum_separation_key,
        &minimum_separation_key,
        sizeof(unsigned long long),
        cudaMemcpyHostToDevice));

    {
        const unsigned int block_count = static_cast<unsigned int>(
            (particle_count + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK);
        direct_coulomb_force<Real, true><<<block_count, THREADS_PER_BLOCK>>>(
            device_x,
            device_y,
            device_z,
            device_force_x,
            device_force_y,
            device_force_z,
            particle_count,
            coulomb_charge_squared,
            executed_epsilon,
            0,
            FAILURE_INITIAL_FORCE,
            device_failure_key,
            nullptr,
            nullptr,
            device_minimum_separation_key);
        status = cudaGetLastError();
        if (status != cudaSuccess) goto cleanup_v2;
        info->force_evaluation_count = 1;
        info->kernel_launch_count = 1;

        for (std::uint64_t step = 0; step < step_count; ++step) {
            direct_coulomb_kick_drift_v1<Real><<<block_count, THREADS_PER_BLOCK>>>(
                device_x,
                device_y,
                device_z,
                device_px,
                device_py,
                device_pz,
                device_force_x,
                device_force_y,
                device_force_z,
                particle_count,
                executed_mass,
                executed_dt,
                step,
                device_failure_key);
            status = cudaGetLastError();
            if (status != cudaSuccess) goto cleanup_v2;
            direct_coulomb_force<Real, true><<<block_count, THREADS_PER_BLOCK>>>(
                device_x,
                device_y,
                device_z,
                device_force_x,
                device_force_y,
                device_force_z,
                particle_count,
                coulomb_charge_squared,
                executed_epsilon,
                step,
                FAILURE_UPDATED_FORCE,
                device_failure_key,
                nullptr,
                nullptr,
                device_minimum_separation_key);
            status = cudaGetLastError();
            if (status != cudaSuccess) goto cleanup_v2;
            direct_coulomb_final_kick_v1<Real><<<block_count, THREADS_PER_BLOCK>>>(
                device_px,
                device_py,
                device_pz,
                device_force_x,
                device_force_y,
                device_force_z,
                particle_count,
                executed_dt,
                step,
                device_failure_key,
                nullptr);
            status = cudaGetLastError();
            if (status != cudaSuccess) goto cleanup_v2;
            ++info->force_evaluation_count;
            info->kernel_launch_count += 3;
        }
    }

    TEMBEAM_DIRECT_COULOMB_CUDA_V2_CHECK(cudaMemcpy(
        &info->failure_key,
        device_failure_key,
        sizeof(unsigned long long),
        cudaMemcpyDeviceToHost));
    if (info->failure_key != FAILURE_NONE) {
        goto cleanup_v2;
    }
    TEMBEAM_DIRECT_COULOMB_CUDA_V2_CHECK(cudaMemcpy(
        &minimum_separation_key,
        device_minimum_separation_key,
        sizeof(unsigned long long),
        cudaMemcpyDeviceToHost));
    info->diagnostic_download_count = 1;
    if (particle_count == 1) {
        if (minimum_separation_key != FAILURE_NONE) {
            status = cudaErrorInvalidValue;
            goto cleanup_v2;
        }
    } else {
        if (minimum_separation_key == FAILURE_NONE) {
            status = cudaErrorInvalidValue;
            goto cleanup_v2;
        }
        std::memcpy(
            &info->minimum_pair_separation_m,
            &minimum_separation_key,
            sizeof(double));
        if (!std::isfinite(info->minimum_pair_separation_m) ||
            info->minimum_pair_separation_m < 0.0) {
            status = cudaErrorInvalidValue;
            goto cleanup_v2;
        }
    }
    TEMBEAM_DIRECT_COULOMB_CUDA_V2_CHECK(cudaMemcpy(
        terminal_state,
        device_x,
        state_bytes,
        cudaMemcpyDeviceToHost));
    std::memcpy(host_x, terminal_state, scalar_bytes);
    std::memcpy(host_y, terminal_state + particle_count, scalar_bytes);
    std::memcpy(host_z, terminal_state + 2 * particle_count, scalar_bytes);
    std::memcpy(host_px, terminal_state + 3 * particle_count, scalar_bytes);
    std::memcpy(host_py, terminal_state + 4 * particle_count, scalar_bytes);
    std::memcpy(host_pz, terminal_state + 5 * particle_count, scalar_bytes);
    info->state_download_count = 1;

cleanup_v2:
    if (device_minimum_separation_key != nullptr) {
        cudaFree(device_minimum_separation_key);
    }
    if (device_failure_key != nullptr) cudaFree(device_failure_key);
    if (device_arena != nullptr) cudaFree(device_arena);
    delete[] terminal_state;
#undef TEMBEAM_DIRECT_COULOMB_CUDA_V2_CHECK
    return static_cast<int>(status);
}

template <typename Real>
int run_direct_coulomb_v3(
    int device_index, std::uint64_t particle_count_u64, Real* host_x,
    Real* host_y, Real* host_z, Real* host_px, Real* host_py, Real* host_pz,
    double charge_c, double mass_kg, double dt_s, std::uint64_t step_count,
    double epsilon_m, DirectCoulombCudaInfoV3* info) {
    static_assert(sizeof(std::size_t) <= sizeof(std::uint64_t),
                  "full-width Coulomb ABI requires size_t no wider than u64");
    if (info == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    *info = DirectCoulombCudaInfoV3{};
    info->contract_version = 3;
    info->minimum_pair_separation_m =
        std::numeric_limits<double>::infinity();
    if (particle_count_u64 == 0 ||
        particle_count_u64 >
            static_cast<std::uint64_t>(
                std::numeric_limits<std::size_t>::max()) ||
        host_x == nullptr || host_y == nullptr || host_z == nullptr ||
        host_px == nullptr || host_py == nullptr || host_pz == nullptr ||
        step_count == 0 || !std::isfinite(charge_c) || charge_c == 0.0 ||
        !std::isfinite(mass_kg) || mass_kg <= 0.0 ||
        !std::isfinite(dt_s) || dt_s <= 0.0 ||
        !std::isfinite(epsilon_m) || epsilon_m < 0.0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const std::size_t particle_count =
        static_cast<std::size_t>(particle_count_u64);
    // Reject unrepresentable buffer sizes before traversing any input pointer.
    std::size_t scalar_bytes = 0;
    std::size_t state_scalars = 0;
    std::size_t state_bytes = 0;
    std::size_t arena_scalars = 0;
    std::size_t arena_bytes = 0;
    std::size_t candidate_bytes = 0;
    if (!checked_size_product(particle_count, sizeof(Real), &scalar_bytes) ||
        !checked_size_product(particle_count, 6, &state_scalars) ||
        !checked_size_product(state_scalars, sizeof(Real), &state_bytes) ||
        !checked_size_product(particle_count, 9, &arena_scalars) ||
        !checked_size_product(arena_scalars, sizeof(Real), &arena_bytes) ||
        !checked_size_product(
            particle_count, sizeof(TembeamCoulombFailureCandidateV1),
            &candidate_bytes) ||
        candidate_bytes > std::numeric_limits<std::uint64_t>::max() -
                sizeof(unsigned int)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    for (std::size_t index = 0; index < particle_count; ++index) {
        if (!finite_scalar(host_x[index]) || !finite_scalar(host_y[index]) ||
            !finite_scalar(host_z[index]) || !finite_scalar(host_px[index]) ||
            !finite_scalar(host_py[index]) || !finite_scalar(host_pz[index])) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
    }

    const Real executed_mass = static_cast<Real>(mass_kg);
    const Real executed_dt = static_cast<Real>(dt_s);
    const Real executed_epsilon = static_cast<Real>(epsilon_m);
    const Real executed_charge = static_cast<Real>(charge_c);
    const Real coulomb_charge_squared =
        (static_cast<Real>(COULOMB_CONSTANT_N_M2_PER_C2) * executed_charge) *
        executed_charge;
    if (!finite_scalar(executed_mass) ||
        !(executed_mass > static_cast<Real>(0)) ||
        !finite_scalar(executed_dt) ||
        !(executed_dt > static_cast<Real>(0)) ||
        !finite_scalar(executed_charge) ||
        executed_charge == static_cast<Real>(0) ||
        (epsilon_m > 0.0 && !(executed_epsilon > static_cast<Real>(0))) ||
        !finite_scalar(coulomb_charge_squared) ||
        !(coulomb_charge_squared > static_cast<Real>(0)) ||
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
        particle_count / THREADS_PER_BLOCK +
        (particle_count % THREADS_PER_BLOCK == 0 ? 0 : 1);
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
    unsigned long long* device_minimum_separation_key = nullptr;
    Real* terminal_state = nullptr;
    TembeamCoulombFailureCandidateV1* host_candidates = nullptr;
    unsigned int host_any_failure = 0;
    unsigned long long minimum_separation_key = FAILURE_NONE;
    Real* device_x = nullptr;
    Real* device_y = nullptr;
    Real* device_z = nullptr;
    Real* device_px = nullptr;
    Real* device_py = nullptr;
    Real* device_pz = nullptr;
    Real* device_force_x = nullptr;
    Real* device_force_y = nullptr;
    Real* device_force_z = nullptr;

    info->force_evaluation_count =
        tembeam_force_evaluation_count(step_count);
    info->kernel_launch_count = tembeam_kernel_launch_count(step_count);
    info->resident_state_bytes = static_cast<std::uint64_t>(state_bytes);
    info->resident_force_bytes = static_cast<std::uint64_t>(
        arena_bytes - state_bytes);
    info->resident_diagnostic_bytes = sizeof(unsigned long long);
    info->resident_failure_bytes =
        static_cast<std::uint64_t>(candidate_bytes) + sizeof(unsigned int);

#define TEMBEAM_DIRECT_COULOMB_CUDA_V3_CHECK(operation) \
    do {                                                  \
        status = (operation);                             \
        if (status != cudaSuccess) goto cleanup_v3;       \
    } while (false)

    terminal_state = new (std::nothrow) Real[state_scalars];
    if (terminal_state == nullptr) {
        status = cudaErrorMemoryAllocation;
        goto cleanup_v3;
    }
    TEMBEAM_DIRECT_COULOMB_CUDA_V3_CHECK(cudaMalloc(&device_arena, arena_bytes));
    TEMBEAM_DIRECT_COULOMB_CUDA_V3_CHECK(
        cudaMalloc(&device_candidates, candidate_bytes));
    TEMBEAM_DIRECT_COULOMB_CUDA_V3_CHECK(
        cudaMalloc(&device_any_failure, sizeof(unsigned int)));
    TEMBEAM_DIRECT_COULOMB_CUDA_V3_CHECK(cudaMalloc(
        &device_minimum_separation_key, sizeof(unsigned long long)));
    device_x = device_arena;
    device_y = device_x + particle_count;
    device_z = device_y + particle_count;
    device_px = device_z + particle_count;
    device_py = device_px + particle_count;
    device_pz = device_py + particle_count;
    device_force_x = device_pz + particle_count;
    device_force_y = device_force_x + particle_count;
    device_force_z = device_force_y + particle_count;

    TEMBEAM_DIRECT_COULOMB_CUDA_V3_CHECK(
        cudaMemcpy(device_x, host_x, scalar_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_DIRECT_COULOMB_CUDA_V3_CHECK(
        cudaMemcpy(device_y, host_y, scalar_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_DIRECT_COULOMB_CUDA_V3_CHECK(
        cudaMemcpy(device_z, host_z, scalar_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_DIRECT_COULOMB_CUDA_V3_CHECK(
        cudaMemcpy(device_px, host_px, scalar_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_DIRECT_COULOMB_CUDA_V3_CHECK(
        cudaMemcpy(device_py, host_py, scalar_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_DIRECT_COULOMB_CUDA_V3_CHECK(
        cudaMemcpy(device_pz, host_pz, scalar_bytes, cudaMemcpyHostToDevice));
    TEMBEAM_DIRECT_COULOMB_CUDA_V3_CHECK(
        cudaMemset(device_candidates, 0, candidate_bytes));
    TEMBEAM_DIRECT_COULOMB_CUDA_V3_CHECK(
        cudaMemset(device_any_failure, 0, sizeof(unsigned int)));
    TEMBEAM_DIRECT_COULOMB_CUDA_V3_CHECK(cudaMemcpy(
        device_minimum_separation_key, &minimum_separation_key,
        sizeof(minimum_separation_key), cudaMemcpyHostToDevice));
    info->state_upload_count = 1;

    direct_coulomb_force_v3<Real><<<block_count, THREADS_PER_BLOCK>>>(
        device_x, device_y, device_z, device_force_x, device_force_y,
        device_force_z, particle_count, coulomb_charge_squared,
        executed_epsilon, 0, FAILURE_INITIAL_FORCE, device_candidates,
        device_any_failure, device_minimum_separation_key);
    status = cudaGetLastError();
    if (status != cudaSuccess) goto cleanup_v3;
    for (std::uint64_t step = 0; step < step_count; ++step) {
        direct_coulomb_kick_drift_v3<Real>
            <<<block_count, THREADS_PER_BLOCK>>>(
                device_x, device_y, device_z, device_px, device_py, device_pz,
                device_force_x, device_force_y, device_force_z,
                particle_count, executed_mass, executed_dt, step,
                device_candidates, device_any_failure);
        status = cudaGetLastError();
        if (status != cudaSuccess) goto cleanup_v3;
        direct_coulomb_force_v3<Real><<<block_count, THREADS_PER_BLOCK>>>(
            device_x, device_y, device_z, device_force_x, device_force_y,
            device_force_z, particle_count, coulomb_charge_squared,
            executed_epsilon, step, FAILURE_UPDATED_FORCE, device_candidates,
            device_any_failure, device_minimum_separation_key);
        status = cudaGetLastError();
        if (status != cudaSuccess) goto cleanup_v3;
        direct_coulomb_final_kick_v3<Real>
            <<<block_count, THREADS_PER_BLOCK>>>(
                device_px, device_py, device_pz, device_force_x,
                device_force_y, device_force_z, particle_count, executed_dt,
                step, device_candidates, device_any_failure);
        status = cudaGetLastError();
        if (status != cudaSuccess) goto cleanup_v3;
    }

    TEMBEAM_DIRECT_COULOMB_CUDA_V3_CHECK(cudaMemcpy(
        &host_any_failure, device_any_failure, sizeof(host_any_failure),
        cudaMemcpyDeviceToHost));
    info->failure_flag_download_count = 1;
    if (host_any_failure != 0U) {
        if (host_any_failure != 1U) {
            status = cudaErrorInvalidValue;
            goto cleanup_v3;
        }
        host_candidates = new (std::nothrow)
            TembeamCoulombFailureCandidateV1[particle_count];
        if (host_candidates == nullptr) {
            status = cudaErrorMemoryAllocation;
            goto cleanup_v3;
        }
        TEMBEAM_DIRECT_COULOMB_CUDA_V3_CHECK(cudaMemcpy(
            host_candidates, device_candidates, candidate_bytes,
            cudaMemcpyDeviceToHost));
        info->failure_candidate_download_count = 1;
        info->failure_candidate_download_bytes =
            static_cast<std::uint64_t>(candidate_bytes);
        if (!reduce_failure_candidates(
                host_candidates, particle_count, &info->failure)) {
            status = cudaErrorInvalidValue;
        }
        goto cleanup_v3;
    }

    TEMBEAM_DIRECT_COULOMB_CUDA_V3_CHECK(cudaMemcpy(
        &minimum_separation_key, device_minimum_separation_key,
        sizeof(minimum_separation_key), cudaMemcpyDeviceToHost));
    info->diagnostic_download_count = 1;
    if (particle_count == 1) {
        if (minimum_separation_key != FAILURE_NONE) {
            status = cudaErrorInvalidValue;
            goto cleanup_v3;
        }
    } else {
        if (minimum_separation_key == FAILURE_NONE) {
            status = cudaErrorInvalidValue;
            goto cleanup_v3;
        }
        std::memcpy(
            &info->minimum_pair_separation_m, &minimum_separation_key,
            sizeof(double));
        if (!std::isfinite(info->minimum_pair_separation_m) ||
            info->minimum_pair_separation_m < 0.0) {
            status = cudaErrorInvalidValue;
            goto cleanup_v3;
        }
    }
    TEMBEAM_DIRECT_COULOMB_CUDA_V3_CHECK(cudaMemcpy(
        terminal_state, device_x, state_bytes, cudaMemcpyDeviceToHost));
    std::memcpy(host_x, terminal_state, scalar_bytes);
    std::memcpy(host_y, terminal_state + particle_count, scalar_bytes);
    std::memcpy(host_z, terminal_state + 2 * particle_count, scalar_bytes);
    std::memcpy(host_px, terminal_state + 3 * particle_count, scalar_bytes);
    std::memcpy(host_py, terminal_state + 4 * particle_count, scalar_bytes);
    std::memcpy(host_pz, terminal_state + 5 * particle_count, scalar_bytes);
    info->state_download_count = 1;

cleanup_v3:
    if (device_minimum_separation_key != nullptr)
        cudaFree(device_minimum_separation_key);
    if (device_any_failure != nullptr) cudaFree(device_any_failure);
    if (device_candidates != nullptr) cudaFree(device_candidates);
    if (device_arena != nullptr) cudaFree(device_arena);
    delete[] host_candidates;
    delete[] terminal_state;
#undef TEMBEAM_DIRECT_COULOMB_CUDA_V3_CHECK
    return static_cast<int>(status);
}

}  // namespace

extern "C" cudaError_t tembeam_cuda_launch_direct_coulomb_force_v3_f64(
    unsigned int blocks, const double* x, const double* y, const double* z,
    double* force_x, double* force_y, double* force_z,
    std::size_t particle_count, double coulomb_charge_squared,
    double epsilon_m, std::uint64_t step_index, unsigned int failure_stage,
    TembeamCoulombFailureCandidateV1* candidates, unsigned int* any_failure,
    unsigned long long* minimum_pair_separation_key) {
    if (blocks == 0 || particle_count == 0 || x == nullptr || y == nullptr ||
        z == nullptr || force_x == nullptr || force_y == nullptr ||
        force_z == nullptr || candidates == nullptr || any_failure == nullptr ||
        minimum_pair_separation_key == nullptr ||
        (failure_stage != FAILURE_INITIAL_FORCE &&
         failure_stage != FAILURE_UPDATED_FORCE)) return cudaErrorInvalidValue;
    direct_coulomb_force_v3<double><<<blocks, THREADS_PER_BLOCK>>>(
        x,y,z,force_x,force_y,force_z,particle_count,coulomb_charge_squared,
        epsilon_m,step_index,failure_stage,candidates,any_failure,
        minimum_pair_separation_key);
    return cudaGetLastError();
}

extern "C" cudaError_t tembeam_cuda_launch_direct_coulomb_final_kick_v3_f64(
    unsigned int blocks, double* px, double* py, double* pz,
    const double* force_x, const double* force_y, const double* force_z,
    std::size_t particle_count, double dt_s, std::uint64_t step_index,
    TembeamCoulombFailureCandidateV1* candidates, unsigned int* any_failure) {
    if (blocks == 0 || particle_count == 0 || px == nullptr || py == nullptr ||
        pz == nullptr || force_x == nullptr || force_y == nullptr ||
        force_z == nullptr || candidates == nullptr || any_failure == nullptr)
        return cudaErrorInvalidValue;
    direct_coulomb_final_kick_v3<double><<<blocks, THREADS_PER_BLOCK>>>(
        px,py,pz,force_x,force_y,force_z,particle_count,dt_s,step_index,
        candidates,any_failure);
    return cudaGetLastError();
}

extern "C" cudaError_t tembeam_cuda_download_direct_coulomb_failure_v1(
    const TembeamCoulombFailureCandidateV1* candidates,
    const unsigned int* any_failure, std::size_t particle_count,
    TembeamCoulombFailureRecordV1* result, std::uint64_t* download_count) {
    std::size_t bytes = 0;
    if (candidates == nullptr || any_failure == nullptr || result == nullptr ||
        download_count == nullptr || particle_count == 0 ||
        !checked_size_product(particle_count,
            sizeof(TembeamCoulombFailureCandidateV1), &bytes))
        return cudaErrorInvalidValue;
    *result = TembeamCoulombFailureRecordV1{};
    *download_count = 0;
    unsigned int present = 0;
    cudaError_t error = cudaMemcpy(
        &present, any_failure, sizeof(present), cudaMemcpyDeviceToHost);
    if (error != cudaSuccess) return error;
    ++*download_count;
    if (present == 0U) return cudaSuccess;
    if (present != 1U) return cudaErrorInvalidValue;
    auto* host = new (std::nothrow)
        TembeamCoulombFailureCandidateV1[particle_count];
    if (host == nullptr) return cudaErrorMemoryAllocation;
    error = cudaMemcpy(host, candidates, bytes, cudaMemcpyDeviceToHost);
    if (error == cudaSuccess) {
        ++*download_count;
        if (!reduce_failure_candidates(host, particle_count, result))
            error = cudaErrorInvalidValue;
    }
    delete[] host;
    return error;
}

extern "C" cudaError_t tembeam_cuda_launch_direct_coulomb_force_v2_f64(
    const double* x, const double* y, const double* z,
    double* force_x, double* force_y, double* force_z,
    std::size_t particle_count, double coulomb_charge_squared,
    double epsilon_m, std::uint64_t step_index, unsigned int failure_stage,
    unsigned long long* direct_failure,
    const unsigned long long* external_failure,
    unsigned long long* coupled_failure_step,
    unsigned long long* minimum_pair_separation_key) {
    if (particle_count == 0 || particle_count > MAX_PARTICLES || x == nullptr ||
        y == nullptr || z == nullptr || force_x == nullptr ||
        force_y == nullptr || force_z == nullptr || direct_failure == nullptr ||
        minimum_pair_separation_key == nullptr) {
        return cudaErrorInvalidValue;
    }
    const unsigned int blocks = static_cast<unsigned int>(
        (particle_count + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK);
    direct_coulomb_force<double, true><<<blocks, THREADS_PER_BLOCK>>>(
        x, y, z, force_x, force_y, force_z, particle_count,
        coulomb_charge_squared, epsilon_m, step_index, failure_stage,
        direct_failure, external_failure, coupled_failure_step,
        minimum_pair_separation_key);
    return cudaGetLastError();
}

extern "C" cudaError_t tembeam_cuda_launch_direct_coulomb_final_kick_f64(
    double* px, double* py, double* pz,
    const double* force_x, const double* force_y, const double* force_z,
    std::size_t particle_count, double dt_s, std::uint64_t step_index,
    unsigned long long* direct_failure,
    const unsigned long long* external_failure) {
    if (particle_count == 0 || particle_count > MAX_PARTICLES || px == nullptr ||
        py == nullptr || pz == nullptr || force_x == nullptr ||
        force_y == nullptr || force_z == nullptr || direct_failure == nullptr) {
        return cudaErrorInvalidValue;
    }
    const unsigned int blocks = static_cast<unsigned int>(
        (particle_count + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK);
    direct_coulomb_final_kick_v1<double><<<blocks, THREADS_PER_BLOCK>>>(
        px, py, pz, force_x, force_y, force_z, particle_count, dt_s,
        step_index, direct_failure, external_failure);
    return cudaGetLastError();
}

extern "C" int tembeam_cuda_run_direct_coulomb_v1_f64(
    int device_index,
    std::size_t particle_count,
    double* host_x,
    double* host_y,
    double* host_z,
    double* host_px,
    double* host_py,
    double* host_pz,
    double charge_c,
    double mass_kg,
    double dt_s,
    std::uint64_t step_count,
    double epsilon_m,
    DirectCoulombCudaInfoV1* info) {
    return run_direct_coulomb_v1(
        device_index,
        particle_count,
        host_x,
        host_y,
        host_z,
        host_px,
        host_py,
        host_pz,
        charge_c,
        mass_kg,
        dt_s,
        step_count,
        epsilon_m,
        info);
}

extern "C" int tembeam_cuda_run_direct_coulomb_v1_f32(
    int device_index,
    std::size_t particle_count,
    float* host_x,
    float* host_y,
    float* host_z,
    float* host_px,
    float* host_py,
    float* host_pz,
    double charge_c,
    double mass_kg,
    double dt_s,
    std::uint64_t step_count,
    double epsilon_m,
    DirectCoulombCudaInfoV1* info) {
    return run_direct_coulomb_v1(
        device_index,
        particle_count,
        host_x,
        host_y,
        host_z,
        host_px,
        host_py,
        host_pz,
        charge_c,
        mass_kg,
        dt_s,
        step_count,
        epsilon_m,
        info);
}

extern "C" int tembeam_cuda_run_direct_coulomb_v2_f64(
    int device_index,
    std::size_t particle_count,
    double* host_x,
    double* host_y,
    double* host_z,
    double* host_px,
    double* host_py,
    double* host_pz,
    double charge_c,
    double mass_kg,
    double dt_s,
    std::uint64_t step_count,
    double epsilon_m,
    DirectCoulombCudaInfoV2* info) {
    return run_direct_coulomb_v2(
        device_index,
        particle_count,
        host_x,
        host_y,
        host_z,
        host_px,
        host_py,
        host_pz,
        charge_c,
        mass_kg,
        dt_s,
        step_count,
        epsilon_m,
        info);
}

extern "C" int tembeam_cuda_run_direct_coulomb_v2_f32(
    int device_index,
    std::size_t particle_count,
    float* host_x,
    float* host_y,
    float* host_z,
    float* host_px,
    float* host_py,
    float* host_pz,
    double charge_c,
    double mass_kg,
    double dt_s,
    std::uint64_t step_count,
    double epsilon_m,
    DirectCoulombCudaInfoV2* info) {
    return run_direct_coulomb_v2(
        device_index,
        particle_count,
        host_x,
        host_y,
        host_z,
        host_px,
        host_py,
        host_pz,
        charge_c,
        mass_kg,
        dt_s,
        step_count,
        epsilon_m,
        info);
}

extern "C" int tembeam_cuda_run_direct_coulomb_v3_f64(
    int device_index, std::uint64_t particle_count, double* host_x,
    double* host_y, double* host_z, double* host_px, double* host_py,
    double* host_pz, double charge_c, double mass_kg, double dt_s,
    std::uint64_t step_count, double epsilon_m,
    DirectCoulombCudaInfoV3* info) {
    return run_direct_coulomb_v3(
        device_index, particle_count, host_x, host_y, host_z, host_px, host_py,
        host_pz, charge_c, mass_kg, dt_s, step_count, epsilon_m, info);
}

extern "C" int tembeam_cuda_run_direct_coulomb_v3_f32(
    int device_index, std::uint64_t particle_count, float* host_x,
    float* host_y, float* host_z, float* host_px, float* host_py,
    float* host_pz, double charge_c, double mass_kg, double dt_s,
    std::uint64_t step_count, double epsilon_m,
    DirectCoulombCudaInfoV3* info) {
    return run_direct_coulomb_v3(
        device_index, particle_count, host_x, host_y, host_z, host_px, host_py,
        host_pz, charge_c, mass_kg, dt_s, step_count, epsilon_m, info);
}
