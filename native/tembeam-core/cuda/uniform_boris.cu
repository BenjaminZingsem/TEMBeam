#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace {

constexpr double SPEED_OF_LIGHT_M_PER_S = 299792458.0;
constexpr unsigned int THREADS_PER_BLOCK = 256;
// Bounding each launch limits Windows watchdog exposure without moving state.
constexpr unsigned int STEPS_PER_LAUNCH = 1024;

__device__ __forceinline__ double gamma_from_momentum(
    double px, double py, double pz, double mass_kg) {
    const double mass_times_c = mass_kg * SPEED_OF_LIGHT_M_PER_S;
    const double scaled_norm = hypot(hypot(px / mass_times_c, py / mass_times_c),
                                     pz / mass_times_c);
    return hypot(1.0, scaled_norm);
}

template <bool HIGUERA_CARY>
__global__ void uniform_push_f64(
    double* __restrict__ x,
    double* __restrict__ y,
    double* __restrict__ z,
    double* __restrict__ px,
    double* __restrict__ py,
    double* __restrict__ pz,
    std::size_t particle_count,
    double electric_x,
    double electric_y,
    double electric_z,
    double magnetic_x,
    double magnetic_y,
    double magnetic_z,
    double charge_c,
    double mass_kg,
    double dt_s,
    unsigned int step_count) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= particle_count) {
        return;
    }

    double local_x = x[index];
    double local_y = y[index];
    double local_z = z[index];
    double local_px = px[index];
    double local_py = py[index];
    double local_pz = pz[index];

    const double electric_half_x = charge_c * electric_x * dt_s * 0.5;
    const double electric_half_y = charge_c * electric_y * dt_s * 0.5;
    const double electric_half_z = charge_c * electric_z * dt_s * 0.5;
    const double magnetic_prefactor = charge_c * dt_s / (2.0 * mass_kg);

    for (unsigned int step = 0; step < step_count; ++step) {
        const double old_gamma =
            gamma_from_momentum(local_px, local_py, local_pz, mass_kg);
        const double old_inverse_relativistic_mass = 1.0 / (old_gamma * mass_kg);
        const double old_vx = local_px * old_inverse_relativistic_mass;
        const double old_vy = local_py * old_inverse_relativistic_mass;
        const double old_vz = local_pz * old_inverse_relativistic_mass;

        const double p_minus_x = local_px + electric_half_x;
        const double p_minus_y = local_py + electric_half_y;
        const double p_minus_z = local_pz + electric_half_z;
        const double beta_x = magnetic_prefactor * magnetic_x;
        const double beta_y = magnetic_prefactor * magnetic_y;
        const double beta_z = magnetic_prefactor * magnetic_z;
        double rotation_gamma =
            gamma_from_momentum(p_minus_x, p_minus_y, p_minus_z, mass_kg);
        if (HIGUERA_CARY) {
            // Higuera and Cary, Phys. Plasmas 24, 052104 (2017), Eq. (20).
            // This is their proper-velocity formula rewritten for p = m u.
            const double beta_squared =
                beta_x * beta_x + beta_y * beta_y + beta_z * beta_z;
            const double mass_times_c = mass_kg * SPEED_OF_LIGHT_M_PER_S;
            const double beta_dot_u_over_c =
                beta_x * (p_minus_x / mass_times_c) +
                beta_y * (p_minus_y / mass_times_c) +
                beta_z * (p_minus_z / mass_times_c);
            const double a =
                rotation_gamma * rotation_gamma - beta_squared;
            const double b = beta_squared +
                beta_dot_u_over_c * beta_dot_u_over_c;
            const double discriminant_sqrt = hypot(a, 2.0 * sqrt(b));
            // The alternative negative-a form avoids cancellation for strong B.
            const double gamma_squared = a >= 0.0
                ? 0.5 * (a + discriminant_sqrt)
                : 2.0 * b / (discriminant_sqrt - a);
            rotation_gamma = sqrt(gamma_squared);
        }
        const double tx = beta_x / rotation_gamma;
        const double ty = beta_y / rotation_gamma;
        const double tz = beta_z / rotation_gamma;
        const double inverse_rotation_denominator =
            1.0 / (1.0 + tx * tx + ty * ty + tz * tz);
        const double sx = 2.0 * tx * inverse_rotation_denominator;
        const double sy = 2.0 * ty * inverse_rotation_denominator;
        const double sz = 2.0 * tz * inverse_rotation_denominator;

        const double p_prime_x = p_minus_x + p_minus_y * tz - p_minus_z * ty;
        const double p_prime_y = p_minus_y + p_minus_z * tx - p_minus_x * tz;
        const double p_prime_z = p_minus_z + p_minus_x * ty - p_minus_y * tx;
        local_px = p_minus_x + p_prime_y * sz - p_prime_z * sy + electric_half_x;
        local_py = p_minus_y + p_prime_z * sx - p_prime_x * sz + electric_half_y;
        local_pz = p_minus_z + p_prime_x * sy - p_prime_y * sx + electric_half_z;

        const double new_gamma =
            gamma_from_momentum(local_px, local_py, local_pz, mass_kg);
        const double new_inverse_relativistic_mass = 1.0 / (new_gamma * mass_kg);
        const double new_vx = local_px * new_inverse_relativistic_mass;
        const double new_vy = local_py * new_inverse_relativistic_mass;
        const double new_vz = local_pz * new_inverse_relativistic_mass;
        local_x += 0.5 * dt_s * (old_vx + new_vx);
        local_y += 0.5 * dt_s * (old_vy + new_vy);
        local_z += 0.5 * dt_s * (old_vz + new_vz);
    }

    x[index] = local_x;
    y[index] = local_y;
    z[index] = local_z;
    px[index] = local_px;
    py[index] = local_py;
    pz[index] = local_pz;
}

__device__ __forceinline__ float gamma_from_momentum_f32(
    float px, float py, float pz, float mass_kg) {
    const float mass_times_c = mass_kg * 299792458.0f;
    const float scaled_norm = hypotf(hypotf(px / mass_times_c, py / mass_times_c),
                                     pz / mass_times_c);
    return hypotf(1.0f, scaled_norm);
}

template <bool HIGUERA_CARY>
__global__ void uniform_push_f32(
    float* __restrict__ x,
    float* __restrict__ y,
    float* __restrict__ z,
    float* __restrict__ px,
    float* __restrict__ py,
    float* __restrict__ pz,
    std::size_t particle_count,
    float electric_x,
    float electric_y,
    float electric_z,
    float magnetic_x,
    float magnetic_y,
    float magnetic_z,
    float charge_c,
    float mass_kg,
    float dt_s,
    unsigned int step_count) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= particle_count) {
        return;
    }

    float local_x = x[index];
    float local_y = y[index];
    float local_z = z[index];
    float local_px = px[index];
    float local_py = py[index];
    float local_pz = pz[index];

    const float electric_half_x = charge_c * electric_x * dt_s * 0.5f;
    const float electric_half_y = charge_c * electric_y * dt_s * 0.5f;
    const float electric_half_z = charge_c * electric_z * dt_s * 0.5f;
    const float magnetic_prefactor = charge_c * dt_s / (2.0f * mass_kg);

    for (unsigned int step = 0; step < step_count; ++step) {
        const float old_gamma =
            gamma_from_momentum_f32(local_px, local_py, local_pz, mass_kg);
        const float old_inverse_relativistic_mass = 1.0f / (old_gamma * mass_kg);
        const float old_vx = local_px * old_inverse_relativistic_mass;
        const float old_vy = local_py * old_inverse_relativistic_mass;
        const float old_vz = local_pz * old_inverse_relativistic_mass;

        const float p_minus_x = local_px + electric_half_x;
        const float p_minus_y = local_py + electric_half_y;
        const float p_minus_z = local_pz + electric_half_z;
        const float beta_x = magnetic_prefactor * magnetic_x;
        const float beta_y = magnetic_prefactor * magnetic_y;
        const float beta_z = magnetic_prefactor * magnetic_z;
        float rotation_gamma =
            gamma_from_momentum_f32(p_minus_x, p_minus_y, p_minus_z, mass_kg);
        if (HIGUERA_CARY) {
            const float beta_squared =
                beta_x * beta_x + beta_y * beta_y + beta_z * beta_z;
            const float mass_times_c = mass_kg * 299792458.0f;
            const float beta_dot_u_over_c =
                beta_x * (p_minus_x / mass_times_c) +
                beta_y * (p_minus_y / mass_times_c) +
                beta_z * (p_minus_z / mass_times_c);
            const float a = rotation_gamma * rotation_gamma - beta_squared;
            const float b = beta_squared +
                beta_dot_u_over_c * beta_dot_u_over_c;
            const float discriminant_sqrt = hypotf(a, 2.0f * sqrtf(b));
            const float gamma_squared = a >= 0.0f
                ? 0.5f * (a + discriminant_sqrt)
                : 2.0f * b / (discriminant_sqrt - a);
            rotation_gamma = sqrtf(gamma_squared);
        }
        const float tx = beta_x / rotation_gamma;
        const float ty = beta_y / rotation_gamma;
        const float tz = beta_z / rotation_gamma;
        const float inverse_rotation_denominator =
            1.0f / (1.0f + tx * tx + ty * ty + tz * tz);
        const float sx = 2.0f * tx * inverse_rotation_denominator;
        const float sy = 2.0f * ty * inverse_rotation_denominator;
        const float sz = 2.0f * tz * inverse_rotation_denominator;

        const float p_prime_x = p_minus_x + p_minus_y * tz - p_minus_z * ty;
        const float p_prime_y = p_minus_y + p_minus_z * tx - p_minus_x * tz;
        const float p_prime_z = p_minus_z + p_minus_x * ty - p_minus_y * tx;
        local_px = p_minus_x + p_prime_y * sz - p_prime_z * sy + electric_half_x;
        local_py = p_minus_y + p_prime_z * sx - p_prime_x * sz + electric_half_y;
        local_pz = p_minus_z + p_prime_x * sy - p_prime_y * sx + electric_half_z;

        const float new_gamma =
            gamma_from_momentum_f32(local_px, local_py, local_pz, mass_kg);
        const float new_inverse_relativistic_mass = 1.0f / (new_gamma * mass_kg);
        const float new_vx = local_px * new_inverse_relativistic_mass;
        const float new_vy = local_py * new_inverse_relativistic_mass;
        const float new_vz = local_pz * new_inverse_relativistic_mass;
        local_x += 0.5f * dt_s * (old_vx + new_vx);
        local_y += 0.5f * dt_s * (old_vy + new_vy);
        local_z += 0.5f * dt_s * (old_vz + new_vz);
    }

    x[index] = local_x;
    y[index] = local_y;
    z[index] = local_z;
    px[index] = local_px;
    py[index] = local_py;
    pz[index] = local_pz;
}

}  // namespace

extern "C" int tembeam_cuda_device_count(int* count) {
    if (count == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(cudaGetDeviceCount(count));
}

extern "C" int tembeam_cuda_device_info(
    int device_index,
    char* name,
    std::size_t name_capacity,
    int* compute_major,
    int* compute_minor,
    std::size_t* total_global_memory) {
    if (name == nullptr || name_capacity == 0 || compute_major == nullptr ||
        compute_minor == nullptr || total_global_memory == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaDeviceProp properties{};
    const cudaError_t status = cudaGetDeviceProperties(&properties, device_index);
    if (status != cudaSuccess) {
        return static_cast<int>(status);
    }
    std::snprintf(name, name_capacity, "%s", properties.name);
    *compute_major = properties.major;
    *compute_minor = properties.minor;
    *total_global_memory = properties.totalGlobalMem;
    return static_cast<int>(cudaSuccess);
}

extern "C" int tembeam_cuda_run_uniform_f64(
    int device_index,
    std::size_t particle_count,
    double* host_x,
    double* host_y,
    double* host_z,
    double* host_px,
    double* host_py,
    double* host_pz,
    double electric_x,
    double electric_y,
    double electric_z,
    double magnetic_x,
    double magnetic_y,
    double magnetic_z,
    double charge_c,
    double mass_kg,
    double dt_s,
    std::uint64_t step_count,
    int integrator) {
    if (particle_count == 0 || host_x == nullptr || host_y == nullptr ||
        host_z == nullptr || host_px == nullptr || host_py == nullptr ||
        host_pz == nullptr || step_count == 0 ||
        (integrator != 0 && integrator != 1)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    cudaError_t status = cudaSetDevice(device_index);
    if (status != cudaSuccess) {
        return static_cast<int>(status);
    }

    double* device_x = nullptr;
    double* device_y = nullptr;
    double* device_z = nullptr;
    double* device_px = nullptr;
    double* device_py = nullptr;
    double* device_pz = nullptr;
    const std::size_t bytes = particle_count * sizeof(double);

#define TEMBEAM_CUDA_CHECK(operation)       \
    do {                                    \
        status = (operation);               \
        if (status != cudaSuccess) goto end; \
    } while (false)

    TEMBEAM_CUDA_CHECK(cudaMalloc(&device_x, bytes));
    TEMBEAM_CUDA_CHECK(cudaMalloc(&device_y, bytes));
    TEMBEAM_CUDA_CHECK(cudaMalloc(&device_z, bytes));
    TEMBEAM_CUDA_CHECK(cudaMalloc(&device_px, bytes));
    TEMBEAM_CUDA_CHECK(cudaMalloc(&device_py, bytes));
    TEMBEAM_CUDA_CHECK(cudaMalloc(&device_pz, bytes));
    TEMBEAM_CUDA_CHECK(cudaMemcpy(device_x, host_x, bytes, cudaMemcpyHostToDevice));
    TEMBEAM_CUDA_CHECK(cudaMemcpy(device_y, host_y, bytes, cudaMemcpyHostToDevice));
    TEMBEAM_CUDA_CHECK(cudaMemcpy(device_z, host_z, bytes, cudaMemcpyHostToDevice));
    TEMBEAM_CUDA_CHECK(cudaMemcpy(device_px, host_px, bytes, cudaMemcpyHostToDevice));
    TEMBEAM_CUDA_CHECK(cudaMemcpy(device_py, host_py, bytes, cudaMemcpyHostToDevice));
    TEMBEAM_CUDA_CHECK(cudaMemcpy(device_pz, host_pz, bytes, cudaMemcpyHostToDevice));

    {
        const std::size_t block_count_size =
            (particle_count + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
        if (block_count_size > static_cast<std::size_t>(UINT32_MAX)) {
            status = cudaErrorInvalidConfiguration;
            goto end;
        }
        const unsigned int block_count = static_cast<unsigned int>(block_count_size);
        std::uint64_t remaining_steps = step_count;
        while (remaining_steps > 0) {
            const unsigned int launch_steps = remaining_steps > STEPS_PER_LAUNCH
                ? STEPS_PER_LAUNCH
                : static_cast<unsigned int>(remaining_steps);
            if (integrator == 0) {
                uniform_push_f64<false><<<block_count, THREADS_PER_BLOCK>>>(
                    device_x, device_y, device_z, device_px, device_py, device_pz,
                    particle_count, electric_x, electric_y, electric_z, magnetic_x,
                    magnetic_y, magnetic_z, charge_c, mass_kg, dt_s, launch_steps);
            } else {
                uniform_push_f64<true><<<block_count, THREADS_PER_BLOCK>>>(
                    device_x, device_y, device_z, device_px, device_py, device_pz,
                    particle_count, electric_x, electric_y, electric_z, magnetic_x,
                    magnetic_y, magnetic_z, charge_c, mass_kg, dt_s, launch_steps);
            }
            status = cudaGetLastError();
            if (status != cudaSuccess) {
                goto end;
            }
            remaining_steps -= launch_steps;
        }
    }

    TEMBEAM_CUDA_CHECK(cudaMemcpy(host_x, device_x, bytes, cudaMemcpyDeviceToHost));
    TEMBEAM_CUDA_CHECK(cudaMemcpy(host_y, device_y, bytes, cudaMemcpyDeviceToHost));
    TEMBEAM_CUDA_CHECK(cudaMemcpy(host_z, device_z, bytes, cudaMemcpyDeviceToHost));
    TEMBEAM_CUDA_CHECK(cudaMemcpy(host_px, device_px, bytes, cudaMemcpyDeviceToHost));
    TEMBEAM_CUDA_CHECK(cudaMemcpy(host_py, device_py, bytes, cudaMemcpyDeviceToHost));
    TEMBEAM_CUDA_CHECK(cudaMemcpy(host_pz, device_pz, bytes, cudaMemcpyDeviceToHost));

end:
    // Preserve the first failure. Cleanup failures cannot make an invalid result valid.
    if (device_x != nullptr) cudaFree(device_x);
    if (device_y != nullptr) cudaFree(device_y);
    if (device_z != nullptr) cudaFree(device_z);
    if (device_px != nullptr) cudaFree(device_px);
    if (device_py != nullptr) cudaFree(device_py);
    if (device_pz != nullptr) cudaFree(device_pz);
#undef TEMBEAM_CUDA_CHECK
    return static_cast<int>(status);
}

extern "C" int tembeam_cuda_run_uniform_f32(
    int device_index,
    std::size_t particle_count,
    float* host_x,
    float* host_y,
    float* host_z,
    float* host_px,
    float* host_py,
    float* host_pz,
    float electric_x,
    float electric_y,
    float electric_z,
    float magnetic_x,
    float magnetic_y,
    float magnetic_z,
    float charge_c,
    float mass_kg,
    float dt_s,
    std::uint64_t step_count,
    int integrator) {
    if (particle_count == 0 || host_x == nullptr || host_y == nullptr ||
        host_z == nullptr || host_px == nullptr || host_py == nullptr ||
        host_pz == nullptr || step_count == 0 ||
        (integrator != 0 && integrator != 1)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    cudaError_t status = cudaSetDevice(device_index);
    if (status != cudaSuccess) {
        return static_cast<int>(status);
    }

    float* device_x = nullptr;
    float* device_y = nullptr;
    float* device_z = nullptr;
    float* device_px = nullptr;
    float* device_py = nullptr;
    float* device_pz = nullptr;
    const std::size_t bytes = particle_count * sizeof(float);

#define TEMBEAM_CUDA_CHECK_F32(operation)   \
    do {                                    \
        status = (operation);               \
        if (status != cudaSuccess) goto end_f32; \
    } while (false)

    TEMBEAM_CUDA_CHECK_F32(cudaMalloc(&device_x, bytes));
    TEMBEAM_CUDA_CHECK_F32(cudaMalloc(&device_y, bytes));
    TEMBEAM_CUDA_CHECK_F32(cudaMalloc(&device_z, bytes));
    TEMBEAM_CUDA_CHECK_F32(cudaMalloc(&device_px, bytes));
    TEMBEAM_CUDA_CHECK_F32(cudaMalloc(&device_py, bytes));
    TEMBEAM_CUDA_CHECK_F32(cudaMalloc(&device_pz, bytes));
    TEMBEAM_CUDA_CHECK_F32(cudaMemcpy(device_x, host_x, bytes, cudaMemcpyHostToDevice));
    TEMBEAM_CUDA_CHECK_F32(cudaMemcpy(device_y, host_y, bytes, cudaMemcpyHostToDevice));
    TEMBEAM_CUDA_CHECK_F32(cudaMemcpy(device_z, host_z, bytes, cudaMemcpyHostToDevice));
    TEMBEAM_CUDA_CHECK_F32(cudaMemcpy(device_px, host_px, bytes, cudaMemcpyHostToDevice));
    TEMBEAM_CUDA_CHECK_F32(cudaMemcpy(device_py, host_py, bytes, cudaMemcpyHostToDevice));
    TEMBEAM_CUDA_CHECK_F32(cudaMemcpy(device_pz, host_pz, bytes, cudaMemcpyHostToDevice));

    {
        const std::size_t block_count_size =
            (particle_count + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
        if (block_count_size > static_cast<std::size_t>(UINT32_MAX)) {
            status = cudaErrorInvalidConfiguration;
            goto end_f32;
        }
        const unsigned int block_count = static_cast<unsigned int>(block_count_size);
        std::uint64_t remaining_steps = step_count;
        while (remaining_steps > 0) {
            const unsigned int launch_steps = remaining_steps > STEPS_PER_LAUNCH
                ? STEPS_PER_LAUNCH
                : static_cast<unsigned int>(remaining_steps);
            if (integrator == 0) {
                uniform_push_f32<false><<<block_count, THREADS_PER_BLOCK>>>(
                    device_x, device_y, device_z, device_px, device_py, device_pz,
                    particle_count, electric_x, electric_y, electric_z, magnetic_x,
                    magnetic_y, magnetic_z, charge_c, mass_kg, dt_s, launch_steps);
            } else {
                uniform_push_f32<true><<<block_count, THREADS_PER_BLOCK>>>(
                    device_x, device_y, device_z, device_px, device_py, device_pz,
                    particle_count, electric_x, electric_y, electric_z, magnetic_x,
                    magnetic_y, magnetic_z, charge_c, mass_kg, dt_s, launch_steps);
            }
            status = cudaGetLastError();
            if (status != cudaSuccess) {
                goto end_f32;
            }
            remaining_steps -= launch_steps;
        }
    }

    TEMBEAM_CUDA_CHECK_F32(cudaMemcpy(host_x, device_x, bytes, cudaMemcpyDeviceToHost));
    TEMBEAM_CUDA_CHECK_F32(cudaMemcpy(host_y, device_y, bytes, cudaMemcpyDeviceToHost));
    TEMBEAM_CUDA_CHECK_F32(cudaMemcpy(host_z, device_z, bytes, cudaMemcpyDeviceToHost));
    TEMBEAM_CUDA_CHECK_F32(cudaMemcpy(host_px, device_px, bytes, cudaMemcpyDeviceToHost));
    TEMBEAM_CUDA_CHECK_F32(cudaMemcpy(host_py, device_py, bytes, cudaMemcpyDeviceToHost));
    TEMBEAM_CUDA_CHECK_F32(cudaMemcpy(host_pz, device_pz, bytes, cudaMemcpyDeviceToHost));

end_f32:
    if (device_x != nullptr) cudaFree(device_x);
    if (device_y != nullptr) cudaFree(device_y);
    if (device_z != nullptr) cudaFree(device_z);
    if (device_px != nullptr) cudaFree(device_px);
    if (device_py != nullptr) cudaFree(device_py);
    if (device_pz != nullptr) cudaFree(device_pz);
#undef TEMBEAM_CUDA_CHECK_F32
    return static_cast<int>(status);
}
